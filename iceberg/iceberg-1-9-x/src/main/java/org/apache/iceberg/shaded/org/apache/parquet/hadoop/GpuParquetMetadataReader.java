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

import java.io.ByteArrayInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Predicate;
import java.util.function.Supplier;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils;
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions;
import org.apache.iceberg.shaded.org.apache.parquet.bytes.BytesInput;
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPage;
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BlockSplitBloomFilter;
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BloomFilter;
import org.apache.iceberg.shaded.org.apache.parquet.format.BloomFilterHeader;
import org.apache.iceberg.shaded.org.apache.parquet.format.DictionaryPageHeader;
import org.apache.iceberg.shaded.org.apache.parquet.format.PageHeader;
import org.apache.iceberg.shaded.org.apache.parquet.format.Util;
import org.apache.iceberg.shaded.org.apache.parquet.format.converter.ParquetMetadataConverter;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnPath;

/** Bounded, batched metadata reads and prefetched bytes for one row group. */
final class GpuParquetMetadataReader {
  private static final int HEADER_READ_SIZE = 4096;
  private static final int MAX_BATCH_BYTES = 8 * 1024 * 1024;
  private static final int MAX_BATCH_RANGES = 32;

  @FunctionalInterface
  interface FileLength {
    long get() throws IOException;
  }

  @FunctionalInterface
  private interface RangeReader {
    List<byte[]> read(List<Range> ranges) throws IOException;
  }

  @FunctionalInterface
  private interface RequestPlanner {
    Request plan(ColumnChunkMetaData column) throws IOException;
  }

  @FunctionalInterface
  private interface HeaderParser<T> {
    Header<T> parse(HeaderInput input) throws IOException;
  }

  private static final class Range {
    private final long offset;
    private final int length;

    private Range(long offset, int length) {
      this.offset = offset;
      this.length = length;
    }
  }

  /** Bloom sections are often adjacent across row groups. Retain one bounded response. */
  static final class BloomReadAhead {
    private static final int READ_AHEAD_BYTES = 32 * 1024;
    private final FileLength fileLength;
    private long start;
    private byte[] bytes = new byte[0];

    BloomReadAhead(FileLength fileLength) {
      this.fileLength = fileLength;
    }

    private List<byte[]> read(List<Range> ranges, RangeReader fallback) throws IOException {
      if (ranges.isEmpty()) {
        return Collections.emptyList();
      }
      long first = Long.MAX_VALUE;
      long last = 0;
      long size = fileLength.get();
      for (Range range : ranges) {
        if (range.offset < 0 || range.length <= 0 || range.offset > size - range.length) {
          throw new IOException("Invalid Parquet bloom range");
        }
        first = Math.min(first, range.offset);
        last = Math.max(last, range.offset + range.length);
      }
      if (last - first > READ_AHEAD_BYTES) {
        return fallback.read(ranges);
      }
      if (first < start || last > start + bytes.length) {
        List<byte[]> fetched = fallback.read(Collections.singletonList(
            new Range(first, (int) Math.min(READ_AHEAD_BYTES, size - first))));
        start = first;
        bytes = fetched.get(0);
      }
      List<byte[]> result = new ArrayList<>(ranges.size());
      for (Range range : ranges) {
        int offset = (int) (range.offset - start);
        result.add(Arrays.copyOfRange(bytes, offset, offset + range.length));
      }
      return result;
    }

    void clear() {
      bytes = new byte[0];
    }
  }

  private final RapidsInputFile input;
  private final FileLength fileLength;
  private final ParquetReadOptions options;
  private final BlockMetaData block;
  private final Supplier<Set<ColumnPath>> predicateColumns;
  private final ParquetMetadataConverter converter;
  private final Prefetch<PageHeader> dictionaries;
  private final Prefetch<BloomFilterHeader> blooms;

  GpuParquetMetadataReader(
      RapidsInputFile input,
      FileLength fileLength,
      ParquetReadOptions options,
      BlockMetaData block,
      Supplier<Set<ColumnPath>> predicateColumns,
      BloomReadAhead bloomReadAhead) {
    this.input = input;
    this.fileLength = fileLength;
    this.options = options;
    this.block = block;
    this.predicateColumns = predicateColumns;
    converter = new ParquetMetadataConverter(options);
    dictionaries = new Prefetch<>(ColumnChunkMetaData::hasDictionaryPage,
        this::dictionaryRequest, this::dictionaryHeader, this::readRanges);
    blooms = new Prefetch<>(column -> column.getBloomFilterOffset() >= 0,
        this::bloomRequest, this::bloomHeader,
        ranges -> bloomReadAhead.read(ranges, this::readRanges));
  }

  private static final class Request {
    private final ColumnChunkMetaData column;
    private final long offset;
    private final long limit;
    private final int initial;

    private Request(ColumnChunkMetaData column, long offset, long limit, int initial) {
      this.column = column;
      this.offset = offset;
      this.limit = limit;
      this.initial = initial;
    }
  }

  private static final class Header<T> {
    private final T value;
    private final int size;
    private final int bodySize;

    private Header(T value, int size, int bodySize) {
      this.value = value;
      this.size = size;
      this.bodySize = bodySize;
    }
  }

  private static final class MetadataRecord<T> {
    private final T header;
    private final byte[] body;

    private MetadataRecord(T header, byte[] body) {
      this.header = header;
      this.body = body;
    }
  }

  private static final class HeaderInput extends ByteArrayInputStream {
    private boolean exhausted;

    private HeaderInput(byte[] bytes) {
      super(bytes);
    }

    private int position() {
      return pos;
    }

    @Override
    public int read() {
      int result = super.read();
      if (result < 0) {
        exhausted = true;
      }
      return result;
    }

    @Override
    public int read(byte[] out, int offset, int length) {
      int result = super.read(out, offset, length);
      if (result < 0 && length > 0) {
        exhausted = true;
      }
      return result;
    }
  }

  private long end(long offset, long length) throws IOException {
    long size = fileLength.get();
    if (offset < 0 || length <= 0 || length > size || offset > size - length) {
      throw new IOException("Invalid Parquet metadata range: " + offset + " + " + length +
          " in " + size + " bytes");
    }
    return offset + length;
  }

  private Request request(ColumnChunkMetaData column, long offset, long limit, long knownLength)
      throws IOException {
    end(offset, limit - offset);
    long initial = knownLength > 0 && knownLength <= MAX_BATCH_BYTES ? knownLength :
        Math.min(HEADER_READ_SIZE, limit - offset);
    return new Request(column, offset, limit, (int) initial);
  }

  private Request dictionaryRequest(ColumnChunkMetaData column) throws IOException {
    // Match Parquet's starting-position workaround for old writers' dictionary offsets.
    long start = column.getStartingPos();
    long limit = end(start, column.getTotalSize());
    long span = column.getFirstDataPageOffset() - start;
    return request(column, start, limit, span > 0 && span <= limit - start ? span : 0);
  }

  private Request bloomRequest(ColumnChunkMetaData column) throws IOException {
    long start = column.getBloomFilterOffset();
    int length = column.getBloomFilterLength();
    long limit = length > 0 ? end(start, length) : fileLength.get();
    return request(column, start, limit, length);
  }

  private Header<PageHeader> dictionaryHeader(HeaderInput in) throws IOException {
    PageHeader page = Util.readPageHeader(in);
    if (!page.isSetDictionary_page_header()) {
      return null;
    }
    if (page.getCompressed_page_size() < 0 || page.getUncompressed_page_size() < 0 ||
        page.getDictionary_page_header().getNum_values() < 0) {
      throw new IOException("Negative Parquet dictionary size");
    }
    return new Header<>(page, in.position(), page.getCompressed_page_size());
  }

  private Header<BloomFilterHeader> bloomHeader(HeaderInput in) throws IOException {
    BloomFilterHeader header = Util.readBloomFilterHeader(in);
    int size = header.getNumBytes();
    if (size <= 0 || size > BlockSplitBloomFilter.UPPER_BOUND_BYTES || size % 32 != 0 ||
        !header.getHash().isSetXXHASH() || !header.getAlgorithm().isSetBLOCK() ||
        !header.getCompression().isSetUNCOMPRESSED()) {
      return null;
    }
    return new Header<>(header, in.position(), size);
  }

  /** Failed speculative reads must not fail a predicate which never needs that column. */
  private final class Prefetch<T> {
    private final Predicate<ColumnChunkMetaData> eligible;
    private final RequestPlanner plan;
    private final HeaderParser<T> parse;
    private final RangeReader read;
    // A present null entry records an absent/unsupported metadata record, not a failed read.
    private final Map<ColumnPath, MetadataRecord<T>> records = new HashMap<>();
    private boolean attempted;

    private Prefetch(Predicate<ColumnChunkMetaData> eligible, RequestPlanner plan,
        HeaderParser<T> parse, RangeReader read) {
      this.eligible = eligible;
      this.plan = plan;
      this.parse = parse;
      this.read = read;
    }

    private MetadataRecord<T> take(ColumnChunkMetaData column) throws IOException {
      if (!records.containsKey(column.getPath())) {
        List<ColumnChunkMetaData> candidates = new ArrayList<>();
        candidates.add(column);
        if (!attempted) {
          attempted = true;
          for (ColumnChunkMetaData other : block.getColumns()) {
            if (candidates.size() == MAX_BATCH_RANGES) {
              break;
            }
            if (!other.getPath().equals(column.getPath()) && eligible.test(other) &&
                predicateColumns.get().contains(other.getPath())) {
              candidates.add(other);
            }
          }
        }
        Map<ColumnPath, MetadataRecord<T>> loaded;
        try {
          loaded = load(candidates, plan, parse, read);
        } catch (IOException failure) {
          if (candidates.size() == 1) {
            throw failure;
          }
          loaded = load(Collections.singletonList(column), plan, parse, read);
        }
        records.putAll(loaded);
      }
      return records.remove(column.getPath());
    }

    private void clear() {
      records.clear();
    }
  }

  DictionaryPage readDictionary(ColumnChunkMetaData column) throws IOException {
    if (!column.hasDictionaryPage()) {
      return null;
    }
    MetadataRecord<PageHeader> record = dictionaries.take(column);
    if (record == null) {
      return null;
    }
    PageHeader header = record.header;
    DictionaryPageHeader dictionary = header.getDictionary_page_header();
    // The heap copy survives the HMB read and remains valid until the native store copies it.
    return new DictionaryPage(options.getCodecFactory().getDecompressor(column.getCodec())
        .decompress(BytesInput.from(record.body), header.getUncompressed_page_size()),
        dictionary.getNum_values(), converter.getEncoding(dictionary.getEncoding()));
  }

  BloomFilter readBloomFilter(ColumnChunkMetaData column) throws IOException {
    if (column.getBloomFilterOffset() < 0) {
      return null;
    }
    MetadataRecord<BloomFilterHeader> record = blooms.take(column);
    return record == null ? null : new BlockSplitBloomFilter(record.body);
  }

  void clear() {
    dictionaries.clear();
    blooms.clear();
  }

  private <T> Map<ColumnPath, MetadataRecord<T>> load(List<ColumnChunkMetaData> columns,
      RequestPlanner plan, HeaderParser<T> parse, RangeReader read) throws IOException {
    // Bound speculative memory. A requested record larger than the budget is read individually.
    long budget = MAX_BATCH_BYTES;
    List<Request> requests = new ArrayList<>();
    List<Range> ranges = new ArrayList<>();
    for (ColumnChunkMetaData column : columns) {
      Request request = plan.plan(column);
      if (column == columns.get(0) || request.initial <= budget) {
        budget -= request.initial;
        requests.add(request);
        ranges.add(new Range(request.offset, request.initial));
      }
    }
    List<byte[]> fetched = read.read(ranges);
    Map<Request, byte[]> bytes = new HashMap<>();
    for (int i = 0; i < requests.size(); ++i) {
      bytes.put(requests.get(i), fetched.get(i));
    }
    // A present null header means parsing completed but the record is unsupported/absent.
    Map<Request, Header<T>> headers = new HashMap<>();
    List<Request> pending = requests;
    while (!pending.isEmpty()) {
      List<Request> extended = new ArrayList<>();
      List<Range> extensions = new ArrayList<>();
      long remaining = MAX_BATCH_BYTES;
      for (byte[] value : bytes.values()) {
        remaining -= value.length;
      }
      for (Request request : pending) {
        HeaderInput in = new HeaderInput(bytes.get(request));
        try {
          headers.put(request, parse.parse(in));
        } catch (IOException failure) {
          if (!in.exhausted) {
            throw failure;
          }
          int length = bytes.get(request).length;
          int next = (int) Math.min(Math.min(request.limit - request.offset, Integer.MAX_VALUE),
              (long) length * 2);
          if (next <= length) {
            throw new EOFException("Truncated Parquet header: " + request.offset);
          }
          if (request == requests.get(0) || next - length <= remaining) {
            extended.add(request);
            extensions.add(new Range(request.offset + length, next - length));
            remaining -= next - length;
          } else {
            // Retry this speculative column only if it is actually requested.
            bytes.remove(request);
          }
        }
      }
      appendRanges(extended, extensions, bytes, read);
      pending = extended;
    }

    budget = MAX_BATCH_BYTES;
    List<Request> retained = new ArrayList<>();
    for (Request request : requests) {
      if (headers.containsKey(request)) {
        Header<T> header = headers.get(request);
        long length = header == null ? 0 : (long) header.size + header.bodySize;
        if (length > Integer.MAX_VALUE || length > request.limit - request.offset) {
          throw new IOException("Parquet metadata exceeds its range at " + request.offset);
        }
        if (request == requests.get(0) || length <= budget) {
          budget -= length;
          retained.add(request);
        } else {
          bytes.remove(request);
        }
      }
    }
    List<Request> incomplete = new ArrayList<>();
    List<Range> missing = new ArrayList<>();
    for (Request request : retained) {
      Header<T> header = headers.get(request);
      if (header != null) {
        int length = header.size + header.bodySize;
        int available = bytes.get(request).length;
        if (length > available) {
          incomplete.add(request);
          missing.add(new Range(request.offset + available, length - available));
        }
      }
    }
    appendRanges(incomplete, missing, bytes, read);
    Map<ColumnPath, MetadataRecord<T>> result = new HashMap<>();
    for (Request request : retained) {
      Header<T> header = headers.get(request);
      result.put(request.column.getPath(), header == null ? null :
          new MetadataRecord<>(header.value,
              Arrays.copyOfRange(bytes.get(request), header.size, header.size + header.bodySize)));
    }
    return result;
  }

  private void appendRanges(List<Request> requests, List<Range> ranges,
      Map<Request, byte[]> bytes, RangeReader read) throws IOException {
    List<byte[]> fetched = read.read(ranges);
    for (int i = 0; i < requests.size(); ++i) {
      Request request = requests.get(i);
      byte[] previous = bytes.get(request);
      byte[] extra = fetched.get(i);
      byte[] combined = Arrays.copyOf(previous, previous.length + extra.length);
      System.arraycopy(extra, 0, combined, previous.length, extra.length);
      bytes.put(request, combined);
    }
  }

  private List<byte[]> readRanges(List<Range> ranges) throws IOException {
    List<byte[]> result = new ArrayList<>(ranges.size());
    int first = 0;
    while (first < ranges.size()) {
      long size = 0;
      int limit = first;
      while (limit < ranges.size() && limit - first < MAX_BATCH_RANGES) {
        Range range = ranges.get(limit);
        if (size != 0 && size + range.length > MAX_BATCH_BYTES) {
          break;
        }
        size += range.length;
        ++limit;
      }
      try (HostMemoryBuffer output = HostMemoryBuffer.allocate(size)) {
        long destination = 0;
        List<CopyRange> copies = new ArrayList<>(limit - first);
        for (int i = first; i < limit; ++i) {
          Range range = ranges.get(i);
          end(range.offset, range.length);
          copies.add(new CopyRange(range.offset, range.length, destination));
          destination += range.length;
        }
        input.readVectored(output, copies);
        for (CopyRange copy : copies) {
          result.add(ParquetFooterUtils.readBytesFromBuffer(
              output, copy.getOutputOffset(), (int) copy.getLength()));
        }
      }
      first = limit;
    }
    return result;
  }
}
