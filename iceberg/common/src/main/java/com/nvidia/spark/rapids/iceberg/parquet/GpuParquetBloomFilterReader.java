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
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;

import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.iceberg.ShimUtils;
import com.nvidia.spark.rapids.iceberg.parquet.GpuParquetMetadataPrefetch.Header;
import com.nvidia.spark.rapids.iceberg.parquet.GpuParquetMetadataPrefetch.Record;
import com.nvidia.spark.rapids.iceberg.parquet.GpuParquetMetadataPrefetch.Request;
import com.nvidia.spark.rapids.iceberg.parquet.GpuParquetRangeReader.Range;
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
  private final GpuParquetMetadataPrefetch<BloomFilterHeader> prefetch;
  private final Map<ColumnPath, BloomFilter> cache = new HashMap<>();

  private GpuParquetBloomFilterReader(Factory factory, BlockMetaData block) {
    // Iceberg requires this concrete type. Its constructor only stores the reader;
    // our readBloomFilter override owns all I/O and never calls the superclass reader.
    super(null, block);
    prefetch = new GpuParquetMetadataPrefetch<>(block, factory.predicateColumns,
        column -> column.getBloomFilterOffset() >= 0,
        column -> {
          long start = column.getBloomFilterOffset();
          int length = ShimUtils.bloomFilterLength(column);
          long limit = length > 0 ? factory.ranges.rangeEnd(start, length) :
              factory.ranges.getFileLength();
          factory.ranges.rangeEnd(start, limit - start);
          int initial = length > 0 && length <= GpuParquetRangeReader.MAX_BATCH_BYTES ? length :
              (int) Math.min(HEADER_READ_SIZE, limit - start);
          return new Request(column, start, limit, initial);
        }, GpuParquetBloomFilterReader::header, factory::readRanges);
  }

  private static Header<BloomFilterHeader> header(ByteArrayInputStream in) throws IOException {
    int available = in.available();
    BloomFilterHeader header = Util.readBloomFilterHeader(in);
    int size = header.getNumBytes();
    if (size <= 0 || size > BlockSplitBloomFilter.UPPER_BOUND_BYTES || size % 32 != 0 ||
        !header.getHash().isSetXXHASH() || !header.getAlgorithm().isSetBLOCK() ||
        !header.getCompression().isSetUNCOMPRESSED()) {
      return null;
    }
    return new Header<>(header, available - in.available(), size);
  }

  @Override
  public BloomFilter readBloomFilter(ColumnChunkMetaData column) {
    BloomFilter cached = cache.get(column.getPath());
    if (cached != null || column.getBloomFilterOffset() < 0) {
      return cached;
    }
    try {
      Record<BloomFilterHeader> record = prefetch.take(column);
      if (record == null) {
        return null;
      }
      BloomFilter bloom = new BlockSplitBloomFilter(record.body);
      cache.put(column.getPath(), bloom);
      return bloom;
    } catch (IOException failure) {
      // Match BloomFilterReader's error contract; Iceberg decides whether the bloom is required.
      LOG.error("Failed to read Bloom filter data", failure);
      return null;
    }
  }

  public static Function<BlockMetaData, BloomFilterReader> factory(IcebergInputFile inputFile,
      Set<ColumnPath> predicateColumns) {
    return new Factory(inputFile, predicateColumns);
  }

  /** Shares a bounded read-ahead window across this file's row-group evaluations. */
  private static final class Factory implements Function<BlockMetaData, BloomFilterReader> {
    private static final int READ_AHEAD_BYTES = 32 * 1024;
    private final GpuParquetRangeReader ranges;
    private final Set<ColumnPath> predicateColumns;
    private long start;
    private byte[] bytes = new byte[0];

    Factory(IcebergInputFile inputFile, Set<ColumnPath> predicateColumns) {
      this.ranges = new GpuParquetRangeReader(inputFile);
      this.predicateColumns = predicateColumns;
    }

    @Override
    public BloomFilterReader apply(BlockMetaData block) {
      return new GpuParquetBloomFilterReader(this, block);
    }

    List<byte[]> readRanges(List<Range> requested) throws IOException {
      if (requested.isEmpty()) {
        return Collections.emptyList();
      }
      long first = Long.MAX_VALUE;
      long last = 0;
      for (Range range : requested) {
        first = Math.min(first, range.offset);
        last = Math.max(last, ranges.rangeEnd(range.offset, range.length));
      }
      if (last - first > READ_AHEAD_BYTES) {
        return ranges.readRanges(requested);
      }
      if (first < start || last > start + bytes.length) {
        byte[] fetched = ranges.readRanges(Collections.singletonList(new Range(first,
            (int) Math.min(READ_AHEAD_BYTES, ranges.getFileLength() - first)))).get(0);
        start = first;
        bytes = fetched;
      }
      List<byte[]> result = new ArrayList<>(requested.size());
      for (Range range : requested) {
        int offset = (int) (range.offset - start);
        result.add(Arrays.copyOfRange(bytes, offset, offset + range.length));
      }
      return result;
    }
  }
}
