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
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.HostMemoryInputStream;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions;
import org.apache.iceberg.shaded.org.apache.parquet.bytes.BytesInput;
import org.apache.iceberg.shaded.org.apache.parquet.column.ColumnDescriptor;
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPage;
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPageReadStore;
import org.apache.iceberg.shaded.org.apache.parquet.format.DictionaryPageHeader;
import org.apache.iceberg.shaded.org.apache.parquet.format.PageHeader;
import org.apache.iceberg.shaded.org.apache.parquet.format.Util;
import org.apache.iceberg.shaded.org.apache.parquet.format.converter.ParquetMetadataConverter;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnPath;
import org.apache.iceberg.shaded.org.apache.parquet.io.ParquetDecodingException;

/** Owns decoded dictionary pages loaded directly through PerfIO for one row group. */
public final class GpuParquetDictionaryPageReadStore implements DictionaryPageReadStore, Closeable {
  /** Thrown before any page allocation when a dictionary page header exceeds maxPageBytes. */
  public static final class OversizedDictionaryException extends RuntimeException {
    OversizedDictionaryException(String message) {
      super(message);
    }
  }

  private final IcebergInputFile inputFile;
  private final ParquetReadOptions options;
  private final ParquetMetadataConverter converter;
  private final GpuMetric localDictLoadTime;
  private final int headerReadBytes;
  private final int maxInitialReadBytes;
  private final int maxPageBytes;
  // Decompressed dictionary pages allocated from the options' allocator. Returned DictionaryPages
  // reference these buffers, so the store keeps them until close() releases them.
  private final List<ByteBuffer> buffers = new ArrayList<>();
  private final Map<ColumnPath, ColumnChunkMetaData> columns = new HashMap<>();

  private GpuParquetDictionaryPageReadStore(IcebergInputFile inputFile,
      ParquetReadOptions options, BlockMetaData block, GpuMetric localDictLoadTime,
      int headerReadBytes, int maxInitialReadBytes, int maxPageBytes) {
    this.inputFile = inputFile;
    this.options = options;
    this.converter = new ParquetMetadataConverter(options);
    this.localDictLoadTime = localDictLoadTime;
    this.headerReadBytes = headerReadBytes;
    this.maxInitialReadBytes = maxInitialReadBytes;
    this.maxPageBytes = maxPageBytes;
    for (ColumnChunkMetaData column : block.getColumns()) {
      columns.put(column.getPath(), column);
    }
  }

  @Override
  public DictionaryPage readDictionaryPage(ColumnDescriptor descriptor) {
    ColumnPath path = ColumnPath.get(descriptor.getPath());
    ColumnChunkMetaData column = columns.get(path);
    if (column == null) {
      throw new ParquetDecodingException("Failed to load dictionary, unknown column: " + path);
    }
    if (!column.hasDictionaryPage()) {
      return null;
    }
    long startNs = System.nanoTime();
    try {
      return loadDictionaryPage(column);
    } catch (IOException failure) {
      throw new ParquetDecodingException("Failed to read dictionary", failure);
    } finally {
      localDictLoadTime.add(System.nanoTime() - startNs);
    }
  }

  private DictionaryPage loadDictionaryPage(ColumnChunkMetaData column) throws IOException {
    // Match Parquet's starting-position workaround for old writers' dictionary offsets.
    long fileSize = inputFile.getLength();
    long start = column.getStartingPos();
    long limit = rangeEnd(fileSize, start, column.getTotalSize());
    int initialSize = initialReadSize(column, start, limit);

    byte[] compressedBody;
    int uncompressedSize;
    DictionaryPageHeader dictHeader;
    try (HostMemoryBuffer initial = readRange(fileSize, start, initialSize);
         HostMemoryInputStream in = new HostMemoryInputStream(initial, initial.getLength())) {
      PageHeader pageHeader = Util.readPageHeader(in);
      if (!pageHeader.isSetDictionary_page_header()) {
        return null;
      }
      int headerSize = (int) in.getPos();
      int compressedSize = pageHeader.getCompressed_page_size();
      uncompressedSize = pageHeader.getUncompressed_page_size();
      dictHeader = pageHeader.getDictionary_page_header();
      validatePageSizes(start, limit, headerSize, compressedSize, uncompressedSize, dictHeader);
      if (compressedSize > maxPageBytes || uncompressedSize > maxPageBytes) {
        throw new OversizedDictionaryException("Parquet dictionary page for " + column.getPath() +
            " declares " + compressedSize + " compressed and " + uncompressedSize +
            " uncompressed bytes, above the " + maxPageBytes + " byte limit");
      }
      compressedBody = readCompressedBody(initial, fileSize, start, headerSize, compressedSize);
    }
    return decodeDictionaryPage(column, compressedBody, uncompressedSize, dictHeader);
  }

  private int initialReadSize(ColumnChunkMetaData column, long start, long limit) {
    long available = limit - start;
    long span = column.getFirstDataPageOffset() - start;
    if (span > 0 && span <= available) {
      // [start, firstDataPageOffset) holds the full dictionary page, so never read past it.
      available = span;
      if (span <= maxInitialReadBytes) {
        return (int) span;
      }
    }
    return (int) Math.min(headerReadBytes, available);
  }

  private static void validatePageSizes(long start, long limit, int headerSize, int compressedSize,
      int uncompressedSize, DictionaryPageHeader dictionary) throws IOException {
    if (compressedSize < 0 || uncompressedSize < 0 || dictionary.getNum_values() < 0) {
      throw new IOException("Negative Parquet dictionary size");
    }
    if ((long) headerSize + compressedSize > limit - start) {
      throw new IOException("Parquet dictionary page exceeds column chunk at " + start);
    }
  }

  private byte[] readCompressedBody(HostMemoryBuffer initial, long fileSize, long start,
      int headerSize, int compressedSize) throws IOException {
    byte[] body = new byte[compressedSize];
    int initialLen = (int) initial.getLength();
    int have = Math.min(compressedSize, initialLen - headerSize);
    initial.getBytes(body, 0, headerSize, have);
    if (have < compressedSize) {
      try (HostMemoryBuffer rest = readRange(fileSize, start + initialLen, compressedSize - have)) {
        rest.getBytes(body, have, 0, compressedSize - have);
      }
    }
    return body;
  }

  private DictionaryPage decodeDictionaryPage(ColumnChunkMetaData column, byte[] compressedBody,
      int uncompressedSize, DictionaryPageHeader dictionary) throws IOException {
    BytesInput decoded = options.getCodecFactory().getDecompressor(column.getCodec())
        .decompress(BytesInput.from(compressedBody), uncompressedSize);
    // Decompressors may reuse their output; the store owns a copy until close, like Parquet.
    ByteBuffer buffer = options.getAllocator().allocate(Math.toIntExact(decoded.size()));
    try {
      for (ByteBuffer part : decoded.toInputStream().remainingBuffers()) {
        buffer.put(part);
      }
      buffer.flip();
      DictionaryPage page = new DictionaryPage(BytesInput.from(buffer),
          dictionary.getNum_values(), converter.getEncoding(dictionary.getEncoding()));
      buffers.add(buffer);
      return page;
    } catch (Throwable failure) {
      options.getAllocator().release(buffer);
      throw failure;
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
      inputFile.readVectored(output, Collections.singletonList(new CopyRange(offset, length, 0)));
      return output;
    } catch (Throwable failure) {
      output.close();
      throw failure;
    }
  }

  @Override
  public void close() {
    RuntimeException firstFailure = null;
    for (ByteBuffer buffer : buffers) {
      try {
        options.getAllocator().release(buffer);
      } catch (RuntimeException failure) {
        if (firstFailure == null) {
          firstFailure = failure;
        } else {
          firstFailure.addSuppressed(failure);
        }
      }
    }
    buffers.clear();
    if (firstFailure != null) {
      throw firstFailure;
    }
  }

  /**
   * Borrows the file reader's codec factory; each returned store owns its page buffers.
   * Uses a per-file LocalGpuMetric so multithreaded scan workers do not share timer state.
   */
  public static Function<BlockMetaData, GpuParquetDictionaryPageReadStore> factory(
      IcebergInputFile inputFile, ParquetReadOptions options, GpuMetric localDictLoadTime,
      int headerReadBytes, int maxInitialReadBytes, int maxPageBytes) {
    if (headerReadBytes <= 0) {
      throw new IllegalArgumentException(
          "Dictionary header read size must be positive: " + headerReadBytes);
    }
    if (maxInitialReadBytes < 0) {
      throw new IllegalArgumentException(
          "Dictionary initial read size must not be negative: " + maxInitialReadBytes);
    }
    if (maxPageBytes <= 0) {
      throw new IllegalArgumentException(
          "Dictionary page size limit must be positive: " + maxPageBytes);
    }
    return block -> new GpuParquetDictionaryPageReadStore(inputFile, options, block,
        localDictLoadTime, headerReadBytes, maxInitialReadBytes, maxPageBytes);
  }
}
