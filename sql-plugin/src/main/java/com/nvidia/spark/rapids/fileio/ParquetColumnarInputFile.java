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

package com.nvidia.spark.rapids.fileio;

import java.io.IOException;
import java.util.Objects;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.parquet.HMBInputFile;
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils;
import org.apache.hadoop.fs.Path;
import org.apache.parquet.ParquetReadOptions;
import org.apache.parquet.hadoop.ParquetFileReader;
import org.apache.parquet.hadoop.metadata.ParquetMetadata;
import scala.collection.immutable.Map;

/** Uncached {@code ColumnarInputFile} for Spark Parquet files. */
public class ParquetColumnarInputFile extends BaseColumnarInputFile<ParquetMetadata> {

  private static final ParquetReadOptions DEFAULT_OPTIONS = ParquetReadOptions.builder().build();

  private final Path filePath;
  private final ParquetReadOptions options;

  public ParquetColumnarInputFile(
      RapidsInputFile inputFile,
      Path filePath,
      Map<String, GpuMetric> metrics) {
    this(inputFile, filePath, DEFAULT_OPTIONS, metrics);
  }

  public ParquetColumnarInputFile(
      RapidsInputFile inputFile,
      Path filePath,
      ParquetReadOptions options,
      Map<String, GpuMetric> metrics) {
    super(inputFile, metrics);
    this.filePath = Objects.requireNonNull(filePath, "filePath can't be null");
    this.options = Objects.requireNonNull(options, "options can't be null");
  }

  @Override
  public HostMemoryBuffer readFooterBuffer() {
    return ParquetFooterUtils.readFooterBufferFromInputFile(inputFile, filePath);
  }

  @Override
  public ParquetMetadata parseFooter(HostMemoryBuffer footerBuffer) throws IOException {
    try (ParquetFileReader reader =
        ParquetFileReader.open(new HMBInputFile(footerBuffer), options)) {
      return reader.getFooter();
    }
  }
}
