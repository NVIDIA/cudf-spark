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

package com.nvidia.spark.rapids.iceberg.parquet;

import java.io.IOException;
import java.util.Objects;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.fileio.BaseColumnarInputFile;
import com.nvidia.spark.rapids.fileio.ParquetColumnarInputFile;
import com.nvidia.spark.rapids.iceberg.parquet.converter.ToIcebergShaded;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.parquet.HMBInputFile;
import org.apache.hadoop.fs.Path;
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.FileMetaData.EncryptionType;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ParquetMetadata;
import org.apache.iceberg.shaded.org.apache.parquet.io.InputFile;
import org.apache.iceberg.shaded.org.apache.parquet.io.SeekableInputStream;
import scala.collection.immutable.Map;

/** Uncached {@code ColumnarInputFile} for Iceberg-shaded Parquet files. */
public final class IcebergParquetColumnarInputFile extends BaseColumnarInputFile<ParquetMetadata> {

  private final Path filePath;
  private final ParquetReadOptions options;

  public IcebergParquetColumnarInputFile(
      RapidsInputFile inputFile,
      Path filePath,
      ParquetReadOptions options,
      Map<String, GpuMetric> metrics) {
    super(inputFile, metrics);
    this.filePath = Objects.requireNonNull(filePath, "filePath can't be null");
    this.options = Objects.requireNonNull(options, "options can't be null");
  }

  @Override
  public HostMemoryBuffer readFooterBuffer() throws IOException {
    return ParquetColumnarInputFile.readFooterBufferFromInputFile(inputFile, filePath);
  }

  @Override
  public ParquetMetadata parseFooter(HostMemoryBuffer footerBuffer) throws IOException {
    InputFile footerFile = ToIcebergShaded.shade(new HMBInputFile(footerBuffer));
    try (SeekableInputStream stream = footerFile.newStream()) {
      // The public parser preserves schema, key-value metadata and the options' split filter.
      ParquetMetadata parsed = ParquetFileReader.readFooter(footerFile, options, stream);
      if (parsed.getFileMetaData().getEncryptionType() != EncryptionType.UNENCRYPTED) {
        throw new UnsupportedOperationException("GPU Iceberg does not support encrypted Parquet");
      }
      return parsed;
    }
  }
}
