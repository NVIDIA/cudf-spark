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

import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.fileio.CachedColumnarInputFile;
import com.nvidia.spark.rapids.fileio.ColumnarInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import org.apache.hadoop.fs.Path;
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.BloomFilterReader;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.FileMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ParquetMetadata;
import org.apache.iceberg.shaded.org.apache.parquet.io.ParquetDecodingException;

/**
 * Metadata needed by GPU Iceberg scans. Footers, dictionaries, and bloom filters are served
 * transparently through {@link ColumnarInputFile} (wrapped with {@link CachedColumnarInputFile})
 * without opening a CPU ParquetFileReader. The parsed footer is retained by this reader.
 * Each scan task owns a reader and its codec factory; dictionary stores must close before the reader.
 */
public final class GpuParquetFileReader implements Closeable {
  private final ColumnarInputFile<ParquetMetadata> inputFile;
  private final ParquetReadOptions options;
  private ParquetMetadata footer;

  public GpuParquetFileReader(RapidsInputFile inputFile, ParquetReadOptions options,
      scala.collection.immutable.Map<String, GpuMetric> metrics) {
    this(inputFile, new Path(inputFile.path()), options, metrics);
  }

  public GpuParquetFileReader(RapidsInputFile inputFile, Path filePath,
      ParquetReadOptions options, scala.collection.immutable.Map<String, GpuMetric> metrics) {
    this(CachedColumnarInputFile.wrap(
        new IcebergParquetColumnarInputFile(inputFile, filePath, options, metrics), metrics),
        options);
  }

  public GpuParquetFileReader(ColumnarInputFile<ParquetMetadata> inputFile,
      ParquetReadOptions options) {
    this.inputFile = inputFile;
    this.options = options;
  }

  public ParquetMetadata getFooter() {
    if (footer == null) {
      try {
        footer = inputFile.readFooter();
      } catch (IOException failure) {
        throw new ParquetDecodingException(
            "Unable to read file footer: " + inputFile.path(), failure);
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
  public Function<BlockMetaData, GpuParquetDictionaryPageReadStore> getDictionaryReaders(
      GpuMetric localDictLoadTime, int headerReadBytes, int maxInitialReadBytes,
      int maxPageBytes) {
    return GpuParquetDictionaryPageReadStore.factory(inputFile, options, localDictLoadTime,
        headerReadBytes, maxInitialReadBytes, maxPageBytes);
  }

  public Function<BlockMetaData, BloomFilterReader> getBloomFilterReaders() {
    return GpuParquetBloomFilterReader.factory(inputFile);
  }

  public Function<BlockMetaData, BloomFilterReader> getBloomFilterReaders(
      GpuMetric localBloomLoadTime) {
    return GpuParquetBloomFilterReader.factory(inputFile, localBloomLoadTime);
  }

  @Override
  public void close() {
    options.getCodecFactory().release();
  }
}
