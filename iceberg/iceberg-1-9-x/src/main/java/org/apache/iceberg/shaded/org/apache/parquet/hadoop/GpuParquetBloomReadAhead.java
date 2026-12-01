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

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/** Bloom sections are often adjacent across row groups. Retain one bounded response. */
final class GpuParquetBloomReadAhead {
  private static final int READ_AHEAD_BYTES = 32 * 1024;
  private final GpuParquetFileLength fileLength;
  private long start;
  private byte[] bytes = new byte[0];

  GpuParquetBloomReadAhead(GpuParquetFileLength fileLength) {
    this.fileLength = fileLength;
  }

  List<byte[]> read(List<GpuParquetMetadataRange> ranges, GpuParquetRangeReader fallback)
      throws IOException {
    if (ranges.isEmpty()) {
      return Collections.emptyList();
    }
    long first = Long.MAX_VALUE;
    long last = 0;
    long size = fileLength.get();
    for (GpuParquetMetadataRange range : ranges) {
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
          new GpuParquetMetadataRange(first, (int) Math.min(READ_AHEAD_BYTES, size - first))));
      start = first;
      bytes = fetched.get(0);
    }
    List<byte[]> result = new ArrayList<>(ranges.size());
    for (GpuParquetMetadataRange range : ranges) {
      int offset = (int) (range.offset - start);
      result.add(Arrays.copyOfRange(bytes, offset, offset + range.length));
    }
    return result;
  }

  void clear() {
    bytes = new byte[0];
  }
}
