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
import java.util.Collections;
import java.util.function.Function;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.HostMemoryInputStream;
import com.nvidia.spark.rapids.NoopMetric$;
import com.nvidia.spark.rapids.fileio.ColumnarInputFile;
import com.nvidia.spark.rapids.iceberg.ShimUtils;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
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
  private final ColumnarInputFile<?> inputFile;
  private final GpuMetric localBloomLoadTime;

  private GpuParquetBloomFilterReader(ColumnarInputFile<?> inputFile, BlockMetaData block,
      GpuMetric localBloomLoadTime) {
    // Iceberg requires this concrete type. Its constructor only stores the reader;
    // our readBloomFilter override owns all I/O and never calls the superclass reader.
    super(null, block);
    this.inputFile = inputFile;
    this.localBloomLoadTime = localBloomLoadTime;
  }

  @Override
  public BloomFilter readBloomFilter(ColumnChunkMetaData column) {
    if (column.getBloomFilterOffset() < 0) {
      return null;
    }
    long startNs = System.nanoTime();
    try {
      return loadBloomFilter(column);
    } catch (IOException failure) {
      // Match BloomFilterReader's error contract; Iceberg decides whether the bloom is required.
      LOG.error("Failed to read Bloom filter data", failure);
      return null;
    } finally {
      localBloomLoadTime.add(System.nanoTime() - startNs);
    }
  }

  private BloomFilter loadBloomFilter(ColumnChunkMetaData column) throws IOException {
    long offset = column.getBloomFilterOffset();
    long fileSize = inputFile.getLength();
    int length = ShimUtils.bloomFilterLength(column);
    long limit = length > 0 ? rangeEnd(fileSize, offset, length) :
        rangeEnd(fileSize, offset, fileSize - offset);
    int initialSize = length > 0 && length <= MAX_INITIAL_READ_BYTES ? length :
        (int) Math.min(HEADER_READ_SIZE, limit - offset);

    try (HostMemoryBuffer initial = readRange(fileSize, offset, initialSize);
         HostMemoryInputStream in = new HostMemoryInputStream(initial, initial.getLength())) {
      BloomFilterHeader header = Util.readBloomFilterHeader(in);
      int numBytes = header.getNumBytes();
      if (numBytes <= 0 || numBytes > BlockSplitBloomFilter.UPPER_BOUND_BYTES ||
          numBytes % 32 != 0 || !header.isSetHash() || !header.getHash().isSetXXHASH() ||
          !header.isSetAlgorithm() || !header.getAlgorithm().isSetBLOCK() ||
          !header.isSetCompression() || !header.getCompression().isSetUNCOMPRESSED()) {
        LOG.warn("Ignoring unsupported or invalid Parquet bloom filter header at {}: {}",
            offset, header);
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
        try (HostMemoryBuffer rest = readRange(fileSize, offset + initialSize, numBytes - have)) {
          rest.getBytes(bitset, have, 0, numBytes - have);
        }
      }
      return new BlockSplitBloomFilter(bitset);
    }
  }

  private static long rangeEnd(long size, long offset, long length) throws IOException {
    if (offset < 0 || length <= 0 || length > size || offset > size - length) {
      throw new IOException("Invalid Parquet metadata range: " + offset + " + " + length +
          " in " + size + " bytes");
    }
    return offset + length;
  }

  private HostMemoryBuffer readRange(long size, long offset, int length) throws IOException {
    rangeEnd(size, offset, length);
    HostMemoryBuffer output = HostMemoryBuffer.allocate(length, false);
    try {
      inputFile.readChunks(output, Collections.singletonList(new CopyRange(offset, length, 0)));
      return output;
    } catch (Throwable failure) {
      output.close();
      throw failure;
    }
  }

  public static Function<BlockMetaData, BloomFilterReader> factory(ColumnarInputFile<?> inputFile) {
    return factory(inputFile, NoopMetric$.MODULE$);
  }

  /** Uses a per-file LocalGpuMetric so multithreaded scan workers do not share timer state. */
  public static Function<BlockMetaData, BloomFilterReader> factory(ColumnarInputFile<?> inputFile,
      GpuMetric localBloomLoadTime) {
    return block -> new GpuParquetBloomFilterReader(inputFile, block, localBloomLoadTime);
  }
}
