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
import java.io.EOFException;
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
import com.nvidia.spark.rapids.NoopMetric$;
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
  private static final int INITIAL_HEADER_READ_SIZE = 4096;
  private static final int MAX_HEADER_READ_SIZE = 8 * 1024 * 1024;
  private final IcebergInputFile inputFile;
  private final ParquetReadOptions options;
  private final ParquetMetadataConverter converter;
  private final GpuMetric localDictLoadTime;
  private final List<ByteBuffer> buffers = new ArrayList<>();
  private final Map<ColumnPath, ColumnChunkMetaData> columns = new HashMap<>();

  private GpuParquetDictionaryPageReadStore(IcebergInputFile inputFile,
      ParquetReadOptions options, BlockMetaData block, GpuMetric localDictLoadTime) {
    this.inputFile = inputFile;
    this.options = options;
    this.converter = new ParquetMetadataConverter(options);
    this.localDictLoadTime = localDictLoadTime;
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
    try (HeaderRead headerRead = readPageHeader(fileSize, start, limit, initialSize)) {
      PageHeader pageHeader = headerRead.pageHeader;
      if (!pageHeader.isSetDictionary_page_header()) {
        return null;
      }
      int compressedSize = pageHeader.getCompressed_page_size();
      uncompressedSize = pageHeader.getUncompressed_page_size();
      dictHeader = pageHeader.getDictionary_page_header();
      validatePageSizes(start, limit, headerRead.headerSize, compressedSize, uncompressedSize,
          dictHeader);
      compressedBody = readCompressedBody(headerRead, fileSize, start, compressedSize);
    }
    return decodeDictionaryPage(column, compressedBody, uncompressedSize, dictHeader);
  }

  private static int initialReadSize(ColumnChunkMetaData column, long start, long limit) {
    // When firstDataPageOffset follows start, that span usually holds the entire dictionary page.
    long span = column.getFirstDataPageOffset() - start;
    if (span > 0 && span <= limit - start && span <= MAX_HEADER_READ_SIZE) {
      return (int) span;
    }
    return (int) Math.min(INITIAL_HEADER_READ_SIZE, limit - start);
  }

  private HeaderRead readPageHeader(long fileSize, long start, long limit, int initialSize)
      throws IOException {
    HostMemoryBuffer buf = readRange(fileSize, start, initialSize);
    try {
      while (true) {
        HostMemoryInputStream in = new HostMemoryInputStream(buf, buf.getLength());
        try {
          PageHeader pageHeader = Util.readPageHeader(in);
          return new HeaderRead(buf, pageHeader, (int) in.getPos());
        } catch (IOException failure) {
          if (in.available() != 0) {
            throw failure;
          }
          // Header did not fit in the initial buffer; double the read window up to the column cap.
          int currentLen = (int) buf.getLength();
          long maxHeader = Math.min(limit - start, MAX_HEADER_READ_SIZE);
          int next = (int) Math.min(maxHeader, (long) currentLen * 2);
          if (next <= currentLen) {
            throw new EOFException("Truncated Parquet dictionary header at " + start);
          }
          HostMemoryBuffer grown = growHeaderBuffer(buf, fileSize, start, currentLen, next);
          buf.close();
          buf = grown;
        }
      }
    } catch (Throwable failure) {
      buf.close();
      throw failure;
    }
  }

  private HostMemoryBuffer growHeaderBuffer(HostMemoryBuffer buf, long fileSize, long start,
      int currentLen, int nextLen) throws IOException {
    try (HostMemoryBuffer extra = readRange(fileSize, start + currentLen, nextLen - currentLen)) {
      HostMemoryBuffer combined = HostMemoryBuffer.allocate(nextLen, false);
      try {
        combined.copyFromHostBuffer(0, buf, 0, currentLen);
        combined.copyFromHostBuffer(currentLen, extra, 0, nextLen - currentLen);
        return combined;
      } catch (Throwable failure) {
        combined.close();
        throw failure;
      }
    }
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

  private byte[] readCompressedBody(HeaderRead headerRead, long fileSize, long start,
      int compressedSize) throws IOException {
    byte[] body = new byte[compressedSize];
    int currentLen = (int) headerRead.buf.getLength();
    int have = Math.min(compressedSize, currentLen - headerRead.headerSize);
    headerRead.buf.getBytes(body, 0, headerRead.headerSize, have);
    if (have < compressedSize) {
      try (HostMemoryBuffer rest = readRange(fileSize, start + currentLen, compressedSize - have)) {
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

  private static final class HeaderRead implements Closeable {
    final HostMemoryBuffer buf;
    final PageHeader pageHeader;
    final int headerSize;

    HeaderRead(HostMemoryBuffer buf, PageHeader pageHeader, int headerSize) {
      this.buf = buf;
      this.pageHeader = pageHeader;
      this.headerSize = headerSize;
    }

    @Override
    public void close() {
      buf.close();
    }
  }

  /** Borrows the file reader's codec factory; each returned store owns its page buffers. */
  public static Function<BlockMetaData, GpuParquetDictionaryPageReadStore> factory(
      IcebergInputFile inputFile, ParquetReadOptions options) {
    return factory(inputFile, options, NoopMetric$.MODULE$);
  }

  /** Uses a per-file LocalGpuMetric so multithreaded scan workers do not share timer state. */
  public static Function<BlockMetaData, GpuParquetDictionaryPageReadStore> factory(
      IcebergInputFile inputFile, ParquetReadOptions options, GpuMetric localDictLoadTime) {
    return block -> new GpuParquetDictionaryPageReadStore(
        inputFile, options, block, localDictLoadTime);
  }
}
