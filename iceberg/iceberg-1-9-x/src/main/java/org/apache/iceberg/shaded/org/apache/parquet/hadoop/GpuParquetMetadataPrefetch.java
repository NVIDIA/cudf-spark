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

import static org.apache.iceberg.shaded.org.apache.parquet.hadoop.GpuParquetFileReader.MAX_BATCH_BYTES;
import static org.apache.iceberg.shaded.org.apache.parquet.hadoop.GpuParquetFileReader.MAX_BATCH_RANGES;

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

import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.ColumnPath;

/** Failed speculative reads must not fail a predicate which never needs that column. */
final class GpuParquetMetadataPrefetch<T> {
  private final BlockMetaData block;
  private final Supplier<Set<ColumnPath>> predicateColumns;
  private final Predicate<ColumnChunkMetaData> eligible;
  private final GpuParquetRequestPlanner plan;
  private final GpuParquetHeaderParser<T> parse;
  private final GpuParquetRangeReader read;
  // A present null entry records an absent/unsupported metadata record, not a failed read.
  private final Map<ColumnPath, GpuParquetMetadataRecord<T>> records = new HashMap<>();
  private boolean attempted;

  GpuParquetMetadataPrefetch(BlockMetaData block,
      Supplier<Set<ColumnPath>> predicateColumns, Predicate<ColumnChunkMetaData> eligible,
      GpuParquetRequestPlanner plan, GpuParquetHeaderParser<T> parse, GpuParquetRangeReader read) {
    this.block = block;
    this.predicateColumns = predicateColumns;
    this.eligible = eligible;
    this.plan = plan;
    this.parse = parse;
    this.read = read;
  }

  GpuParquetMetadataRecord<T> take(ColumnChunkMetaData column) throws IOException {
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
      Map<ColumnPath, GpuParquetMetadataRecord<T>> loaded;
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

  private Map<ColumnPath, GpuParquetMetadataRecord<T>> load(List<ColumnChunkMetaData> columns)
      throws IOException {
    // Bound speculative memory. A requested record larger than the budget is read individually.
    long budget = MAX_BATCH_BYTES;
    List<GpuParquetMetadataRequest> requests = new ArrayList<>();
    List<GpuParquetMetadataRange> ranges = new ArrayList<>();
    for (ColumnChunkMetaData column : columns) {
      GpuParquetMetadataRequest request = plan.plan(column);
      if (column == columns.get(0) || request.initial <= budget) {
        budget -= request.initial;
        requests.add(request);
        ranges.add(new GpuParquetMetadataRange(request.offset, request.initial));
      }
    }
    List<byte[]> fetched = read.read(ranges);
    Map<GpuParquetMetadataRequest, byte[]> bytes = new HashMap<>();
    for (int i = 0; i < requests.size(); ++i) {
      bytes.put(requests.get(i), fetched.get(i));
    }
    // A present null header means parsing completed but the record is unsupported/absent.
    Map<GpuParquetMetadataRequest, GpuParquetMetadataHeader<T>> headers = new HashMap<>();
    List<GpuParquetMetadataRequest> pending = requests;
    while (!pending.isEmpty()) {
      List<GpuParquetMetadataRequest> extended = new ArrayList<>();
      List<GpuParquetMetadataRange> extensions = new ArrayList<>();
      long remaining = MAX_BATCH_BYTES;
      for (byte[] value : bytes.values()) {
        remaining -= value.length;
      }
      for (GpuParquetMetadataRequest request : pending) {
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
            extensions.add(new GpuParquetMetadataRange(request.offset + length, next - length));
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
    List<GpuParquetMetadataRequest> retained = new ArrayList<>();
    for (GpuParquetMetadataRequest request : requests) {
      if (headers.containsKey(request)) {
        GpuParquetMetadataHeader<T> header = headers.get(request);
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
    List<GpuParquetMetadataRequest> incomplete = new ArrayList<>();
    List<GpuParquetMetadataRange> missing = new ArrayList<>();
    for (GpuParquetMetadataRequest request : retained) {
      GpuParquetMetadataHeader<T> header = headers.get(request);
      if (header != null) {
        int length = header.size + header.bodySize;
        int available = bytes.get(request).length;
        if (length > available) {
          incomplete.add(request);
          missing.add(new GpuParquetMetadataRange(request.offset + available, length - available));
        }
      }
    }
    appendRanges(incomplete, missing, bytes);
    Map<ColumnPath, GpuParquetMetadataRecord<T>> result = new HashMap<>();
    for (GpuParquetMetadataRequest request : retained) {
      GpuParquetMetadataHeader<T> header = headers.get(request);
      result.put(request.column.getPath(), header == null ? null :
          new GpuParquetMetadataRecord<>(header.value,
              Arrays.copyOfRange(bytes.get(request), header.size, header.size + header.bodySize)));
    }
    return result;
  }

  private void appendRanges(List<GpuParquetMetadataRequest> requests,
      List<GpuParquetMetadataRange> ranges, Map<GpuParquetMetadataRequest, byte[]> bytes)
      throws IOException {
    List<byte[]> fetched = read.read(ranges);
    for (int i = 0; i < requests.size(); ++i) {
      GpuParquetMetadataRequest request = requests.get(i);
      byte[] previous = bytes.get(request);
      byte[] extra = fetched.get(i);
      byte[] combined = Arrays.copyOf(previous, previous.length + extra.length);
      System.arraycopy(extra, 0, combined, previous.length, extra.length);
      bytes.put(request, combined);
    }
  }
}
