/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.apache.iceberg.shaded.org.apache.parquet.hadoop;

import java.io.Closeable;
import java.io.IOException;
import java.lang.reflect.Field;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.iceberg.parquet.converter.ToIcebergShaded;
import com.nvidia.spark.rapids.parquet.HMBInputFile;
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils;
import org.apache.hadoop.fs.Path;
import org.apache.iceberg.parquet.GpuParquetIO;
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.FileMetaData.EncryptionType;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ParquetMetadata;
import org.apache.iceberg.shaded.org.apache.parquet.io.InputFile;
import org.apache.iceberg.shaded.org.apache.parquet.io.ParquetDecodingException;
import org.apache.iceberg.shaded.org.apache.parquet.io.SeekableInputStream;

/** Loads footer bytes through FileCache and lets Parquet own the parsed metadata cache. */
public class GpuParquetFileReader extends ParquetFileReader {
  private static final Field FOOTER_FIELD = parentField("footer");
  private static final Field FILE_FIELD = parentField("file");
  private static final Field STREAM_FIELD = parentField("f");

  private final IcebergInputFile inputFile;
  private final ParquetReadOptions options;
  private final scala.collection.immutable.Map<String, GpuMetric> metrics;

  private GpuParquetFileReader(IcebergInputFile inputFile, ParquetReadOptions options,
      scala.collection.immutable.Map<String, GpuMetric> metrics,
      InputFile footerFile, SeekableInputStream footerStream) throws IOException {
    // This Parquet version calls static readFooter, not getFooter, from its constructor.
    // Initialize its metadata, split selection and caches from the prefetched bytes.
    super(footerFile, options, footerStream);
    this.inputFile = inputFile;
    this.options = options;
    this.metrics = metrics;
  }

  private static Field parentField(String name) {
    try {
      Field field = ParquetFileReader.class.getDeclaredField(name);
      field.setAccessible(true);
      return field;
    } catch (ReflectiveOperationException e) {
      throw new IllegalStateException("Cannot access ParquetFileReader." + name, e);
    }
  }

  private static HostMemoryBuffer footerBuffer(IcebergInputFile inputFile,
      scala.collection.immutable.Map<String, GpuMetric> metrics) throws IOException {
    return ParquetFooterUtils.getFooterBuffer(inputFile, metrics,
        () -> ParquetFooterUtils.readFooterBufferFromInputFile(
            inputFile, new Path(inputFile.path())));
  }

  @Override
  public ParquetMetadata getFooter() {
    try {
      ParquetMetadata footer = (ParquetMetadata) FOOTER_FIELD.get(this);
      if (footer == null) {
        try (HostMemoryBuffer buffer = footerBuffer(inputFile, metrics)) {
          InputFile footerFile = ToIcebergShaded.shade(new HMBInputFile(buffer));
          try (SeekableInputStream stream = footerFile.newStream()) {
            footer = ParquetFileReader.readFooter(footerFile, options, stream);
          }
        }
        FOOTER_FIELD.set(this, footer);
      }
      return footer;
    } catch (IOException e) {
      throw new ParquetDecodingException("Unable to read file footer", e);
    } catch (IllegalAccessException e) {
      throw new IllegalStateException("Cannot access ParquetFileReader.footer", e);
    }
  }

  public static ParquetFileReader openReader(
      IcebergInputFile inputFile,
      ParquetReadOptions options,
      scala.collection.immutable.Map<String, GpuMetric> metrics) throws IOException {
    GpuParquetFileReader reader = null;
    try {
      try (HostMemoryBuffer buffer = footerBuffer(inputFile, metrics)) {
        InputFile footerFile = ToIcebergShaded.shade(new HMBInputFile(buffer));
        try (SeekableInputStream footerStream = footerFile.newStream()) {
          reader = new GpuParquetFileReader(inputFile, options, metrics, footerFile, footerStream);
          if (reader.getFileMetaData().getEncryptionType() != EncryptionType.UNENCRYPTED) {
            throw new UnsupportedOperationException("GPU Iceberg does not support encrypted Parquet");
          }
          // Iceberg 1.9's Parquet has no InputFile constructor accepting a parsed footer.
          // Restore the original file and stream before returning the initialized reader so
          // inherited dictionary/bloom reads and close() operate on the source, not freed memory.
          InputFile source = GpuParquetIO.file(inputFile.getDelegate());
          try {
            FILE_FIELD.set(reader, source);
            SeekableInputStream sourceStream = source.newStream();
            try {
              STREAM_FIELD.set(reader, sourceStream);
            } catch (Throwable failure) {
              try (SeekableInputStream failedStream = sourceStream) {
                throw failure;
              }
            }
          } catch (IllegalAccessException e) {
            throw new IllegalStateException("Cannot initialize ParquetFileReader source", e);
          }
        }
      }
      return reader;
    } catch (Throwable failure) {
      if (reader == null) {
        try (Closeable codecs = () -> options.getCodecFactory().release()) {
          throw failure;
        }
      }
      try (GpuParquetFileReader failedReader = reader) {
        throw failure;
      }
    }
  }
}
