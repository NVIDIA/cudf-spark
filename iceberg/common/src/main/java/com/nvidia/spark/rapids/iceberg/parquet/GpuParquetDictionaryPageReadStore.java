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
import java.io.Closeable;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Function;

import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.iceberg.parquet.GpuParquetMetadataPrefetch.Header;
import com.nvidia.spark.rapids.iceberg.parquet.GpuParquetMetadataPrefetch.Record;
import com.nvidia.spark.rapids.iceberg.parquet.GpuParquetMetadataPrefetch.Request;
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
  private static final int HEADER_READ_SIZE = 4096;
  private final ParquetReadOptions options;
  private final ParquetMetadataConverter converter;
  private final List<ByteBuffer> buffers = new ArrayList<>();
  private final Map<ColumnPath, ColumnChunkMetaData> columns = new HashMap<>();
  private final Map<ColumnPath, Optional<DictionaryPage>> cache = new HashMap<>();
  private final GpuParquetMetadataPrefetch<PageHeader> prefetch;

  private GpuParquetDictionaryPageReadStore(GpuParquetRangeReader ranges,
      ParquetReadOptions options, BlockMetaData block, Set<ColumnPath> predicateColumns) {
    this.options = options;
    this.converter = new ParquetMetadataConverter(options);
    for (ColumnChunkMetaData column : block.getColumns()) {
      columns.put(column.getPath(), column);
    }
    prefetch = new GpuParquetMetadataPrefetch<>(block, predicateColumns,
        ColumnChunkMetaData::hasDictionaryPage, column -> {
          // Match Parquet's starting-position workaround for old writers' dictionary offsets.
          long start = column.getStartingPos();
          long limit = ranges.rangeEnd(start, column.getTotalSize());
          long span = column.getFirstDataPageOffset() - start;
          int initial = span > 0 && span <= limit - start &&
              span <= GpuParquetRangeReader.MAX_BATCH_BYTES ? (int) span :
              (int) Math.min(HEADER_READ_SIZE, limit - start);
          return new Request(column, start, limit, initial);
        }, GpuParquetDictionaryPageReadStore::header, ranges::readRanges);
  }

  private static Header<PageHeader> header(ByteArrayInputStream in) throws IOException {
    int available = in.available();
    PageHeader page = Util.readPageHeader(in);
    if (!page.isSetDictionary_page_header()) {
      return null;
    }
    if (page.getCompressed_page_size() < 0 || page.getUncompressed_page_size() < 0 ||
        page.getDictionary_page_header().getNum_values() < 0) {
      throw new IOException("Negative Parquet dictionary size");
    }
    return new Header<>(page, available - in.available(), page.getCompressed_page_size());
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
        Record<PageHeader> record = prefetch.take(column);
        if (record == null) {
          return Optional.empty();
        }
        DictionaryPageHeader dictionary = record.header.getDictionary_page_header();
        BytesInput decoded = options.getCodecFactory().getDecompressor(column.getCodec())
            .decompress(BytesInput.from(record.body), record.header.getUncompressed_page_size());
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
          return Optional.of(page);
        } catch (Throwable failure) {
          options.getAllocator().release(buffer);
          throw failure;
        }
      } catch (IOException failure) {
        throw new ParquetDecodingException("Failed to read dictionary", failure);
      }
    }).orElse(null);
  }

  @Override
  public void close() {
    cache.clear();
    prefetch.clear();
    for (ByteBuffer buffer : buffers) {
      options.getAllocator().release(buffer);
    }
    buffers.clear();
  }

  /** Borrows the file reader's codec factory; each returned store owns its page buffers. */
  public static Function<BlockMetaData, GpuParquetDictionaryPageReadStore> factory(
      IcebergInputFile inputFile, ParquetReadOptions options, Set<ColumnPath> predicateColumns) {
    GpuParquetRangeReader ranges = new GpuParquetRangeReader(inputFile);
    return block -> new GpuParquetDictionaryPageReadStore(ranges, options, block, predicateColumns);
  }
}
