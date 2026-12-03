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

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.function.Function;

import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.iceberg.ShimUtils;
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BlockSplitBloomFilter;
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BloomFilter;
import org.apache.iceberg.shaded.org.apache.parquet.format.BloomFilterHeader;
import org.apache.iceberg.shaded.org.apache.parquet.format.Util;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.BloomFilterReader;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnPath;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** Supplies Iceberg's bloom filter with metadata read directly through PerfIO. */
public final class GpuParquetBloomFilterReader extends BloomFilterReader {
  private static final Logger LOG = LoggerFactory.getLogger(GpuParquetBloomFilterReader.class);
  private static final int HEADER_READ_SIZE = 4096;
  private static final int MAX_INITIAL_READ_BYTES =
      BlockSplitBloomFilter.UPPER_BOUND_BYTES + HEADER_READ_SIZE;
  private final Factory factory;
  private final Map<ColumnPath, BloomFilter> cache = new HashMap<>();

  private GpuParquetBloomFilterReader(Factory factory, BlockMetaData block) {
    // Iceberg requires this concrete type. Its constructor only stores the reader;
    // our readBloomFilter override owns all I/O and never calls the superclass reader.
    super(null, block);
    this.factory = factory;
  }

  @Override
  public BloomFilter readBloomFilter(ColumnChunkMetaData column) {
    BloomFilter cached = cache.get(column.getPath());
    if (cached != null || column.getBloomFilterOffset() < 0) {
      return cached;
    }
    try {
      BloomFilter bloom = loadBloomFilter(column);
      if (bloom != null) {
        cache.put(column.getPath(), bloom);
      }
      return bloom;
    } catch (IOException failure) {
      // Match BloomFilterReader's error contract; Iceberg decides whether the bloom is required.
      LOG.error("Failed to read Bloom filter data", failure);
      return null;
    }
  }

  private BloomFilter loadBloomFilter(ColumnChunkMetaData column) throws IOException {
    long offset = column.getBloomFilterOffset();
    int length = ShimUtils.bloomFilterLength(column);
    long limit = length > 0 ? factory.ranges.rangeEnd(offset, length) :
        factory.ranges.rangeEnd(offset, factory.ranges.getFileLength() - offset);
    int initialSize = length > 0 && length <= MAX_INITIAL_READ_BYTES ? length :
        (int) Math.min(HEADER_READ_SIZE, limit - offset);

    byte[] initial = factory.readRange(offset, initialSize);
    ByteArrayInputStream in = new ByteArrayInputStream(initial);
    BloomFilterHeader header = Util.readBloomFilterHeader(in);
    int numBytes = header.getNumBytes();
    if (numBytes <= 0 || numBytes > BlockSplitBloomFilter.UPPER_BOUND_BYTES || numBytes % 32 != 0 ||
        !header.getHash().isSetXXHASH() || !header.getAlgorithm().isSetBLOCK() ||
        !header.getCompression().isSetUNCOMPRESSED()) {
      return null;
    }
    int headerSize = initial.length - in.available();
    long totalLength = (long) headerSize + numBytes;
    if (totalLength > limit - offset) {
      throw new IOException("Parquet bloom filter exceeds its range at " + offset);
    }

    byte[] bitset;
    if (totalLength <= initial.length) {
      bitset = Arrays.copyOfRange(initial, headerSize, headerSize + numBytes);
    } else {
      bitset = new byte[numBytes];
      int have = initial.length - headerSize;
      System.arraycopy(initial, headerSize, bitset, 0, have);
      byte[] rest = factory.readRange(offset + initial.length, numBytes - have);
      System.arraycopy(rest, 0, bitset, have, rest.length);
    }
    return new BlockSplitBloomFilter(bitset);
  }

  public static Function<BlockMetaData, BloomFilterReader> factory(IcebergInputFile inputFile) {
    return factory(new GpuParquetRangeReader(inputFile));
  }

  static Function<BlockMetaData, BloomFilterReader> factory(GpuParquetRangeReader ranges) {
    return new Factory(ranges);
  }

  /** Shares a bounded read-ahead window across this file's row-group evaluations. */
  private static final class Factory implements Function<BlockMetaData, BloomFilterReader> {
    private static final int READ_AHEAD_BYTES = 32 * 1024;
    private final GpuParquetRangeReader ranges;
    private long windowStart;
    private byte[] window = new byte[0];

    Factory(GpuParquetRangeReader ranges) {
      this.ranges = ranges;
    }

    @Override
    public BloomFilterReader apply(BlockMetaData block) {
      return new GpuParquetBloomFilterReader(this, block);
    }

    byte[] readRange(long offset, int length) throws IOException {
      long end = ranges.rangeEnd(offset, length);
      if (length > READ_AHEAD_BYTES) {
        return ranges.readRange(offset, length);
      }
      if (offset < windowStart || end > windowStart + window.length) {
        int readLen = (int) Math.min(READ_AHEAD_BYTES, ranges.getFileLength() - offset);
        window = ranges.readRange(offset, readLen);
        windowStart = offset;
      }
      int pos = (int) (offset - windowStart);
      return Arrays.copyOfRange(window, pos, pos + length);
    }
  }
}
