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
import java.util.List;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils;

/** Reads bounded batches of metadata ranges through PerfIO. */
final class GpuParquetRangeReader {
  static final int MAX_BATCH_BYTES = 8 * 1024 * 1024;
  static final int MAX_BATCH_RANGES = 32;
  private final IcebergInputFile inputFile;
  private boolean fileLengthLoaded;
  private long fileLength;

  GpuParquetRangeReader(IcebergInputFile inputFile) {
    this.inputFile = inputFile;
  }

  static final class Range {
    final long offset;
    final int length;

    Range(long offset, int length) {
      this.offset = offset;
      this.length = length;
    }
  }

  long getFileLength() throws IOException {
    if (!fileLengthLoaded) {
      fileLength = inputFile.getLength();
      fileLengthLoaded = true;
    }
    return fileLength;
  }

  long rangeEnd(long offset, long length) throws IOException {
    long size = getFileLength();
    if (offset < 0 || length <= 0 || length > size || offset > size - length) {
      throw new IOException("Invalid Parquet metadata range: " + offset + " + " + length +
          " in " + size + " bytes");
    }
    return offset + length;
  }

  List<byte[]> readRanges(List<Range> ranges) throws IOException {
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
          rangeEnd(range.offset, range.length);
          copies.add(new CopyRange(range.offset, range.length, destination));
          destination += range.length;
        }
        inputFile.readVectored(output, copies);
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
