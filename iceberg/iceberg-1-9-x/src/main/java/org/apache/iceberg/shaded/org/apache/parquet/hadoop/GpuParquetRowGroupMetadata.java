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

import java.io.IOException;

import org.apache.iceberg.shaded.org.apache.parquet.bytes.ByteBufferAllocator;
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPage;
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BloomFilter;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;

/** Owns one row group's metadata reads and native decoded caches. */
final class GpuParquetRowGroupMetadata implements AutoCloseable {
  private final GpuParquetFileReader reader;
  private final BlockMetaData block;
  private final ByteBufferAllocator allocator;
  private final GpuParquetMetadataReader reads;
  private GpuParquetDictionaryPageReader dictionaries;
  private GpuParquetBloomFilterReader blooms;
  private boolean released;

  GpuParquetRowGroupMetadata(GpuParquetFileReader reader, BlockMetaData block,
      ByteBufferAllocator allocator, GpuParquetMetadataReader reads) {
    this.reader = reader;
    this.block = block;
    this.allocator = allocator;
    this.reads = reads;
  }

  DictionaryPageReader dictionaryReader() {
    if (dictionaries == null || dictionaries.isClosed()) {
      dictionaries = new GpuParquetDictionaryPageReader(reader, block, allocator);
    }
    return dictionaries;
  }

  BloomFilterReader bloomReader() {
    if (blooms == null) {
      blooms = new GpuParquetBloomFilterReader(reader, block, this);
    }
    return blooms;
  }

  DictionaryPage readDictionary(ColumnChunkMetaData column) throws IOException {
    return reads.readDictionary(column);
  }

  BloomFilter readBloomFilter(ColumnChunkMetaData column) throws IOException {
    return reads.readBloomFilter(column);
  }

  boolean isReleased() {
    return released;
  }

  @Override
  public void close() {
    released = true;
    try (GpuParquetDictionaryPageReader ignored = dictionaries) {
      dictionaries = null;
      blooms = null;
      reads.clear();
    }
  }
}
