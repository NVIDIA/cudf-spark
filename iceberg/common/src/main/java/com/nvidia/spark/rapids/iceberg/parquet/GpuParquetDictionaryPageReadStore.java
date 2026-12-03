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
import java.util.Optional;
import java.util.function.Function;

import ai.rapids.cudf.HostMemoryBuffer;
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

/** Owns reusable dictionary pages loaded directly through PerfIO for one row group. */
public final class GpuParquetDictionaryPageReadStore implements DictionaryPageReadStore, Closeable {
  private static final int INITIAL_HEADER_READ_SIZE = 4096;
  private static final int MAX_HEADER_READ_SIZE = 8 * 1024 * 1024;
  private final IcebergInputFile inputFile;
  private final ParquetReadOptions options;
  private final ParquetMetadataConverter converter;
  private final List<ByteBuffer> buffers = new ArrayList<>();
  private final Map<ColumnPath, ColumnChunkMetaData> columns = new HashMap<>();
  private final Map<ColumnPath, Optional<DictionaryPage>> cache = new HashMap<>();

  private GpuParquetDictionaryPageReadStore(IcebergInputFile inputFile,
      ParquetReadOptions options, BlockMetaData block) {
    this.inputFile = inputFile;
    this.options = options;
    this.converter = new ParquetMetadataConverter(options);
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
    return cache.computeIfAbsent(path, key -> {
      try {
        if (!column.hasDictionaryPage()) {
          return Optional.empty();
        }
        return Optional.ofNullable(loadDictionaryPage(column));
      } catch (IOException failure) {
        throw new ParquetDecodingException("Failed to read dictionary", failure);
      }
    }).orElse(null);
  }

  private DictionaryPage loadDictionaryPage(ColumnChunkMetaData column) throws IOException {
    // Match Parquet's starting-position workaround for old writers' dictionary offsets.
    long fileSize = inputFile.getLength();
    long start = column.getStartingPos();
    long limit = rangeEnd(fileSize, start, column.getTotalSize());
    long span = column.getFirstDataPageOffset() - start;
    int initialSize = span > 0 && span <= limit - start && span <= MAX_HEADER_READ_SIZE ?
        (int) span : (int) Math.min(INITIAL_HEADER_READ_SIZE, limit - start);

    HostMemoryBuffer buf = readRange(fileSize, start, initialSize);
    byte[] body;
    int uncompressedSize;
    DictionaryPageHeader dictionary;
    try {
      PageHeader pageHeader;
      int headerSize;
      while (true) {
        HostMemoryInputStream in = new HostMemoryInputStream(buf, buf.getLength());
        try {
          pageHeader = Util.readPageHeader(in);
          headerSize = (int) in.getPos();
          break;
        } catch (IOException failure) {
          if (in.available() != 0) {
            throw failure;
          }
          int currentLen = (int) buf.getLength();
          long maxHeader = Math.min(limit - start, MAX_HEADER_READ_SIZE);
          int next = (int) Math.min(maxHeader, (long) currentLen * 2);
          if (next <= currentLen) {
            throw new EOFException("Truncated Parquet dictionary header at " + start);
          }
          try (HostMemoryBuffer extra = readRange(fileSize, start + currentLen,
              next - currentLen)) {
            HostMemoryBuffer combined = HostMemoryBuffer.allocate(next);
            combined.copyFromHostBuffer(0, buf, 0, currentLen);
            combined.copyFromHostBuffer(currentLen, extra, 0, next - currentLen);
            buf.close();
            buf = combined;
          }
        }
      }

      if (!pageHeader.isSetDictionary_page_header()) {
        return null;
      }
      int compressedSize = pageHeader.getCompressed_page_size();
      uncompressedSize = pageHeader.getUncompressed_page_size();
      dictionary = pageHeader.getDictionary_page_header();
      if (compressedSize < 0 || uncompressedSize < 0 || dictionary.getNum_values() < 0) {
        throw new IOException("Negative Parquet dictionary size");
      }
      long totalLength = (long) headerSize + compressedSize;
      if (totalLength > limit - start) {
        throw new IOException("Parquet dictionary page exceeds column chunk at " + start);
      }

      body = new byte[compressedSize];
      int currentLen = (int) buf.getLength();
      int have = Math.min(compressedSize, currentLen - headerSize);
      buf.getBytes(body, 0, headerSize, have);
      if (have < compressedSize) {
        try (HostMemoryBuffer rest = readRange(fileSize, start + currentLen,
            compressedSize - have)) {
          rest.getBytes(body, have, 0, compressedSize - have);
        }
      }
    } finally {
      buf.close();
    }

    BytesInput decoded = options.getCodecFactory().getDecompressor(column.getCodec())
        .decompress(BytesInput.from(body), uncompressedSize);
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
    HostMemoryBuffer output = HostMemoryBuffer.allocate(length);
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
    cache.clear();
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

  /** Borrows the file reader's codec factory; each returned store owns its page buffers. */
  public static Function<BlockMetaData, GpuParquetDictionaryPageReadStore> factory(
      IcebergInputFile inputFile, ParquetReadOptions options) {
    return block -> new GpuParquetDictionaryPageReadStore(inputFile, options, block);
  }
}
