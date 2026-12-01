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

import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BloomFilter;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;

/** Keeps Parquet's decoded bloom cache within the owning row group's lifetime. */
final class GpuParquetBloomFilterReader extends BloomFilterReader {
  private final GpuParquetFileReader reader;
  private final GpuParquetRowGroupMetadata rowGroup;

  GpuParquetBloomFilterReader(GpuParquetFileReader reader, BlockMetaData block,
      GpuParquetRowGroupMetadata rowGroup) {
    super(reader, block);
    this.reader = reader;
    this.rowGroup = rowGroup;
  }

  @Override
  public BloomFilter readBloomFilter(ColumnChunkMetaData column) {
    reader.checkOpen();
    if (rowGroup.isReleased()) {
      throw new IllegalArgumentException("Parquet row-group metadata is released");
    }
    return super.readBloomFilter(column);
  }
}
