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

package com.nvidia.spark.rapids.fileio;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.List;
import java.util.Objects;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.GpuOrcTailReader;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
import org.apache.hadoop.fs.Path;
import org.apache.orc.impl.OrcTail;
import scala.collection.immutable.Map;

/** Uncached {@code ColumnarInputFile} for ORC files. */
public class OrcColumnarInputFile extends BaseColumnarInputFile<OrcTail> {

  private final Path filePath;

  public OrcColumnarInputFile(
      RapidsInputFile inputFile,
      Path filePath,
      Map<String, GpuMetric> metrics) {
    super(inputFile, metrics);
    this.filePath = Objects.requireNonNull(filePath, "filePath can't be null");
  }

  @Override
  public HostMemoryBuffer readFooterBuffer() {
    ByteBuffer tail = GpuOrcTailReader.readOrcTailBuffer(filePath, inputFile);
    int size = tail.remaining();
    HostMemoryBuffer hmb = HostMemoryBuffer.allocate(size, false);
    boolean ok = false;
    try {
      if (size > 0) {
        hmb.setBytes(0L, tail.array(), tail.arrayOffset() + tail.position(), size);
      }
      ok = true;
      return hmb;
    } finally {
      if (!ok) {
        hmb.close();
      }
    }
  }

  @Override
  public OrcTail parseFooter(HostMemoryBuffer footerBuffer) {
    int len = Math.toIntExact(footerBuffer.getLength());
    ByteBuffer bb = ByteBuffer.allocate(len);
    if (len > 0) {
      footerBuffer.getBytes(bb.array(), 0, 0L, len);
    }
    return GpuOrcTailReader.loadOrcTailFromBuffer(bb);
  }

  @Override
  protected void readCoalescedChunks(
      HostMemoryBuffer output,
      List<CopyRange> coalescedRanges) throws IOException {
    try {
      inputFile.readVectored(output, coalescedRanges);
    } catch (IOException e) {
      throw new IOException(
          "Failed to read " + filePath + " ranges " + formatRanges(coalescedRanges), e);
    }
  }

  private static String formatRanges(List<CopyRange> ranges) {
    StringBuilder sb = new StringBuilder(ranges.size() * 16);
    for (int i = 0; i < ranges.size(); i++) {
      if (i > 0) {
        sb.append(',');
      }
      CopyRange range = ranges.get(i);
      sb.append(range.getInputOffset()).append(':').append(range.getLength());
    }
    return sb.toString();
  }
}
