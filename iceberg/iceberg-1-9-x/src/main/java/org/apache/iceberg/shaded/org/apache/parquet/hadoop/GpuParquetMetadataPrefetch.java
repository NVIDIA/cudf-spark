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

import static org.apache.iceberg.shaded.org.apache.parquet.hadoop.GpuParquetRangeReader.MAX_BATCH_BYTES;
import static org.apache.iceberg.shaded.org.apache.parquet.hadoop.GpuParquetRangeReader.MAX_BATCH_RANGES;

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

import org.apache.iceberg.shaded.org.apache.parquet.hadoop.GpuParquetRangeReader.Range;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnPath;

/** Failed speculative reads must not fail a predicate which never needs that column. */
final class GpuParquetMetadataPrefetch<T> {
  private final BlockMetaData block;
  private final Set<ColumnPath> predicateColumns;
  private final Predicate<ColumnChunkMetaData> eligible;
  private final RequestPlanner plan;
  private final HeaderParser<T> parse;
  private final RangeReader read;
  // A present null entry records an absent/unsupported metadata record, not a failed read.
  private final Map<ColumnPath, Record<T>> records = new HashMap<>();
  private boolean attempted;

  GpuParquetMetadataPrefetch(BlockMetaData block,
      Set<ColumnPath> predicateColumns, Predicate<ColumnChunkMetaData> eligible,
      RequestPlanner plan, HeaderParser<T> parse, RangeReader read) {
    this.block = block;
    this.predicateColumns = predicateColumns;
    this.eligible = eligible;
    this.plan = plan;
    this.parse = parse;
    this.read = read;
  }

  Record<T> take(ColumnChunkMetaData column) throws IOException {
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
              predicateColumns.contains(other.getPath())) {
            candidates.add(other);
          }
        }
      }
      Map<ColumnPath, Record<T>> loaded;
      try {
        loaded = load(candidates);
      } catch (IOException failure) {
        if (candidates.size() == 1) {
          throw failure;
        }
        loaded = load(Collections.singletonList(column));
      }
      records.putAll(loaded);
    }
    return records.remove(column.getPath());
  }

  void clear() {
    records.clear();
  }

  private Map<ColumnPath, Record<T>> load(List<ColumnChunkMetaData> columns)
      throws IOException {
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
        ByteArrayInputStream in = new ByteArrayInputStream(bytes.get(request));
        try {
          headers.put(request, parse.parse(in));
        } catch (IOException failure) {
          if (in.available() != 0) {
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
      appendRanges(extended, extensions, bytes);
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
    appendRanges(incomplete, missing, bytes);
    Map<ColumnPath, Record<T>> result = new HashMap<>();
    for (Request request : retained) {
      Header<T> header = headers.get(request);
      result.put(request.column.getPath(), header == null ? null :
          new Record<>(header.value,
              Arrays.copyOfRange(bytes.get(request), header.size, header.size + header.bodySize)));
    }
    return result;
  }

  private void appendRanges(List<Request> requests,
      List<Range> ranges, Map<Request, byte[]> bytes)
      throws IOException {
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

  static final class Request {
    final ColumnChunkMetaData column;
    final long offset;
    final long limit;
    final int initial;

    Request(ColumnChunkMetaData column, long offset, long limit, int initial) {
      this.column = column;
      this.offset = offset;
      this.limit = limit;
      this.initial = initial;
    }
  }

  static final class Header<T> {
    final T value;
    final int size;
    final int bodySize;

    Header(T value, int size, int bodySize) {
      this.value = value;
      this.size = size;
      this.bodySize = bodySize;
    }
  }

  static final class Record<T> {
    final T header;
    final byte[] body;

    Record(T header, byte[] body) {
      this.header = header;
      this.body = body;
    }
  }

  @FunctionalInterface
  interface RequestPlanner {
    Request plan(ColumnChunkMetaData column) throws IOException;
  }

  @FunctionalInterface
  interface HeaderParser<T> {
    Header<T> parse(ByteArrayInputStream input) throws IOException;
  }

  @FunctionalInterface
  interface RangeReader {
    List<byte[]> read(List<Range> ranges) throws IOException;
  }
}
