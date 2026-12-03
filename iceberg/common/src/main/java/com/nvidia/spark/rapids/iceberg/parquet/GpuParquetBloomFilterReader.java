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
import java.util.function.Function;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.HostMemoryInputStream;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.iceberg.ShimUtils;
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BlockSplitBloomFilter;
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BloomFilter;
import org.apache.iceberg.shaded.org.apache.parquet.format.BloomFilterHeader;
import org.apache.iceberg.shaded.org.apache.parquet.format.Util;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.BloomFilterReader;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** Supplies Iceberg's bloom filter with metadata read directly through PerfIO. */
public final class GpuParquetBloomFilterReader extends BloomFilterReader {
  private static final Logger LOG = LoggerFactory.getLogger(GpuParquetBloomFilterReader.class);
  private static final int HEADER_READ_SIZE = 4096;
  private static final int MAX_INITIAL_READ_BYTES =
      BlockSplitBloomFilter.UPPER_BOUND_BYTES + HEADER_READ_SIZE;
  private final GpuParquetRangeReader ranges;

  private GpuParquetBloomFilterReader(GpuParquetRangeReader ranges, BlockMetaData block) {
    // Iceberg requires this concrete type. Its constructor only stores the reader;
    // our readBloomFilter override owns all I/O and never calls the superclass reader.
    super(null, block);
    this.ranges = ranges;
  }

  @Override
  public BloomFilter readBloomFilter(ColumnChunkMetaData column) {
    if (column.getBloomFilterOffset() < 0) {
      return null;
    }
    try {
      return loadBloomFilter(column);
    } catch (IOException failure) {
      // Match BloomFilterReader's error contract; Iceberg decides whether the bloom is required.
      LOG.error("Failed to read Bloom filter data", failure);
      return null;
    }
  }

  private BloomFilter loadBloomFilter(ColumnChunkMetaData column) throws IOException {
    long offset = column.getBloomFilterOffset();
    int length = ShimUtils.bloomFilterLength(column);
    long limit = length > 0 ? ranges.rangeEnd(offset, length) :
        ranges.rangeEnd(offset, ranges.getFileLength() - offset);
    int initialSize = length > 0 && length <= MAX_INITIAL_READ_BYTES ? length :
        (int) Math.min(HEADER_READ_SIZE, limit - offset);

    try (HostMemoryBuffer initial = ranges.readRange(offset, initialSize);
         HostMemoryInputStream in = new HostMemoryInputStream(initial, initial.getLength())) {
      BloomFilterHeader header = Util.readBloomFilterHeader(in);
      int numBytes = header.getNumBytes();
      if (numBytes <= 0 || numBytes > BlockSplitBloomFilter.UPPER_BOUND_BYTES ||
          numBytes % 32 != 0 || !header.getHash().isSetXXHASH() ||
          !header.getAlgorithm().isSetBLOCK() || !header.getCompression().isSetUNCOMPRESSED()) {
        return null;
      }
      int headerSize = (int) in.getPos();
      long totalLength = (long) headerSize + numBytes;
      if (totalLength > limit - offset) {
        throw new IOException("Parquet bloom filter exceeds its range at " + offset);
      }

      byte[] bitset = new byte[numBytes];
      int have = Math.min(numBytes, initialSize - headerSize);
      initial.getBytes(bitset, 0, headerSize, have);
      if (have < numBytes) {
        try (HostMemoryBuffer rest = ranges.readRange(offset + initialSize, numBytes - have)) {
          rest.getBytes(bitset, have, 0, numBytes - have);
        }
      }
      return new BlockSplitBloomFilter(bitset);
    }
  }

  public static Function<BlockMetaData, BloomFilterReader> factory(IcebergInputFile inputFile) {
    return factory(new GpuParquetRangeReader(inputFile));
  }

  static Function<BlockMetaData, BloomFilterReader> factory(GpuParquetRangeReader ranges) {
    return block -> new GpuParquetBloomFilterReader(ranges, block);
  }
}
