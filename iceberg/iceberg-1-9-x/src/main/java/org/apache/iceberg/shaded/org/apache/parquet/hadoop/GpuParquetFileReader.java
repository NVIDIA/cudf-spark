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

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils;
import org.apache.hadoop.fs.Path;
import org.apache.iceberg.parquet.GpuParquetIO;
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.FileMetaData.EncryptionType;

/** Loads footer bytes through FileCache and lets Parquet own the parsed metadata cache. */
public class GpuParquetFileReader extends ParquetFileReader {
  private GpuParquetFileReader(IcebergInputFile inputFile, ParquetReadOptions options,
      GpuParquetFooterInputStream stream) throws IOException {
    super(GpuParquetIO.file(inputFile.getDelegate()), options, stream);
    // The parent has cached the parsed footer and initialized its split-selected row groups.
    stream.releaseFooter();
  }

  public static ParquetFileReader openReader(
      IcebergInputFile inputFile,
      ParquetReadOptions options,
      scala.collection.immutable.Map<String, GpuMetric> metrics) throws IOException {
    GpuParquetFileReader reader = null;
    try {
      try (HostMemoryBuffer buffer = ParquetFooterUtils.getFooterBuffer(inputFile, metrics,
          () -> ParquetFooterUtils.readFooterBufferFromInputFile(
              inputFile, new Path(inputFile.path())))) {
        GpuParquetFooterInputStream stream = new GpuParquetFooterInputStream(inputFile, buffer);
        try {
          reader = new GpuParquetFileReader(inputFile, options, stream);
        } catch (Throwable failure) {
          try (GpuParquetFooterInputStream failedStream = stream) {
            throw failure;
          }
        }
      }
      if (reader.getFileMetaData().getEncryptionType() != EncryptionType.UNENCRYPTED) {
        throw new UnsupportedOperationException("GPU Iceberg does not support encrypted Parquet");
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
