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

import java.io.Closeable;
import java.io.IOException;
import java.util.List;
import java.util.function.Function;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.fileio.CachedRapidsInputFile;
import com.nvidia.spark.rapids.iceberg.parquet.converter.ToIcebergShaded;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.parquet.HMBInputFile;
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils;
import org.apache.hadoop.fs.Path;
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.BloomFilterReader;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.FileMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.FileMetaData.EncryptionType;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ParquetMetadata;
import org.apache.iceberg.shaded.org.apache.parquet.io.InputFile;
import org.apache.iceberg.shaded.org.apache.parquet.io.ParquetDecodingException;
import org.apache.iceberg.shaded.org.apache.parquet.io.SeekableInputStream;

/**
 * Metadata needed by GPU Iceberg scans. Footer bytes come from FileCache or PerfIO readTail;
 * the parsed footer is retained by this reader. Iceberg evaluates row-group predicates using
 * the direct metadata providers below backed by {@link CachedRapidsInputFile}, without opening
 * a CPU ParquetFileReader.
 * Each scan task owns a reader and its codec factory; dictionary stores must close before the reader.
 */
public final class GpuParquetFileReader implements Closeable {
  private final RapidsInputFile inputFile;
  private final RapidsInputFile cachedInputFile;
  private final Path filePath;
  private final ParquetReadOptions options;
  private final scala.collection.immutable.Map<String, GpuMetric> metrics;
  private ParquetMetadata footer;

  public GpuParquetFileReader(RapidsInputFile inputFile, ParquetReadOptions options,
      scala.collection.immutable.Map<String, GpuMetric> metrics) {
    this(inputFile, new Path(inputFile.path()), options, metrics);
  }

  public GpuParquetFileReader(RapidsInputFile inputFile, Path filePath,
      ParquetReadOptions options, scala.collection.immutable.Map<String, GpuMetric> metrics) {
    this.inputFile = inputFile;
    this.cachedInputFile = CachedRapidsInputFile.wrap(inputFile, metrics);
    this.filePath = filePath;
    this.options = options;
    this.metrics = metrics;
  }

  public ParquetMetadata getFooter() {
    if (footer == null) {
      try (HostMemoryBuffer buffer = ParquetFooterUtils.getFooterBuffer(inputFile, metrics,
          () -> ParquetFooterUtils.readFooterBufferFromInputFile(inputFile, filePath))) {
        InputFile footerFile = ToIcebergShaded.shade(new HMBInputFile(buffer));
        try (SeekableInputStream stream = footerFile.newStream()) {
          // The public parser preserves schema, key-value metadata and the options' split filter.
          ParquetMetadata parsed = ParquetFileReader.readFooter(footerFile, options, stream);
          if (parsed.getFileMetaData().getEncryptionType() != EncryptionType.UNENCRYPTED) {
            throw new UnsupportedOperationException("GPU Iceberg does not support encrypted Parquet");
          }
          footer = parsed;
        }
      } catch (IOException failure) {
        throw new ParquetDecodingException("Unable to read file footer: " + inputFile.path(), failure);
      }
    }
    return footer;
  }

  public FileMetaData getFileMetaData() {
    return getFooter().getFileMetaData();
  }

  public List<BlockMetaData> getRowGroups() {
    return getFooter().getBlocks();
  }

  /** Each returned store owns its decoded pages and must be closed after that row group's filtering. */
  public Function<BlockMetaData, GpuParquetDictionaryPageReadStore> getDictionaryReaders() {
    return GpuParquetDictionaryPageReadStore.factory(cachedInputFile, options);
  }

  public Function<BlockMetaData, GpuParquetDictionaryPageReadStore> getDictionaryReaders(
      GpuMetric localDictLoadTime) {
    return GpuParquetDictionaryPageReadStore.factory(cachedInputFile, options, localDictLoadTime);
  }

  public Function<BlockMetaData, BloomFilterReader> getBloomFilterReaders() {
    return GpuParquetBloomFilterReader.factory(cachedInputFile);
  }

  public Function<BlockMetaData, BloomFilterReader> getBloomFilterReaders(
      GpuMetric localBloomLoadTime) {
    return GpuParquetBloomFilterReader.factory(cachedInputFile, localBloomLoadTime);
  }

  @Override
  public void close() {
    options.getCodecFactory().release();
  }
}
