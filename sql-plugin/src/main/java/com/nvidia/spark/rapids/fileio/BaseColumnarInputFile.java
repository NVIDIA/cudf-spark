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
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;
import java.util.OptionalLong;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.GpuMetric$;
import com.nvidia.spark.rapids.NoopMetric$;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
import scala.Option;
import scala.collection.immutable.Map;

/**
 * Uncached base implementation of {@code ColumnarInputFile} that owns contiguous range coalescing
 * and {@code READ_FS_TIME} attribution over a raw {@code RapidsInputFile}.
 */
public abstract class BaseColumnarInputFile<F> implements ColumnarInputFile<F> {

  private static final Comparator<CopyRange> BY_INPUT_THEN_OUTPUT =
      Comparator.comparingLong(CopyRange::getInputOffset)
          .thenComparingLong(CopyRange::getOutputOffset);

  protected final RapidsInputFile inputFile;
  private final GpuMetric readFsTime;

  protected BaseColumnarInputFile(RapidsInputFile inputFile, Map<String, GpuMetric> metrics) {
    this.inputFile = Objects.requireNonNull(inputFile, "inputFile can't be null");
    Objects.requireNonNull(metrics, "metrics can't be null");
    this.readFsTime = metricOrNoop(metrics, GpuMetric$.MODULE$.READ_FS_TIME());
  }

  @Override
  public String path() {
    return inputFile.path();
  }

  @Override
  public long getLength() throws IOException {
    return inputFile.getLength();
  }

  @Override
  public OptionalLong getLastModificationTime() throws IOException {
    return inputFile.getLastModificationTime();
  }

  @Override
  public RapidsInputFile rawInputFile() {
    return inputFile;
  }

  @Override
  public void readChunks(HostMemoryBuffer output, List<CopyRange> ranges) throws IOException {
    if (ranges.isEmpty()) {
      return;
    }
    List<CopyRange> nonEmpty = new ArrayList<>(ranges.size());
    for (CopyRange range : ranges) {
      if (range.getLength() > 0) {
        nonEmpty.add(range);
      }
    }
    if (nonEmpty.isEmpty()) {
      return;
    }
    List<CopyRange> coalesced = coalesceRanges(nonEmpty);
    long startNs = System.nanoTime();
    try {
      readCoalescedChunks(output, coalesced);
    } finally {
      readFsTime.add(System.nanoTime() - startNs);
    }
  }

  /** Executes the storage read for already-coalesced ranges. Subclasses may override. */
  protected void readCoalescedChunks(
      HostMemoryBuffer output,
      List<CopyRange> coalescedRanges) throws IOException {
    inputFile.readVectored(output, coalescedRanges);
  }

  /**
   * Coalesces ranges only when both input and output offsets are strictly contiguous, preventing
   * overwrites across gaps (such as cached ranges or out-of-order output slots).
   */
  public static List<CopyRange> coalesceRanges(List<CopyRange> ranges) {
    if (ranges.size() <= 1) {
      return ranges;
    }
    List<CopyRange> sorted = new ArrayList<>(ranges);
    sorted.sort(BY_INPUT_THEN_OUTPUT);

    List<CopyRange> coalesced = new ArrayList<>(sorted.size());
    CopyRange first = sorted.get(0);
    long curInStart = first.getInputOffset();
    long curOutStart = first.getOutputOffset();
    long curLen = first.getLength();
    CopyRange curOriginal = first;

    for (int i = 1; i < sorted.size(); i++) {
      CopyRange next = sorted.get(i);
      long nextIn = next.getInputOffset();
      long nextOut = next.getOutputOffset();
      long nextLen = next.getLength();
      if (nextIn == curInStart + curLen
          && nextOut == curOutStart + curLen
          && curLen <= Long.MAX_VALUE - nextLen) {
        curLen += nextLen;
        curOriginal = null;
      } else {
        coalesced.add(curOriginal != null
            ? curOriginal
            : new CopyRange(curInStart, curLen, curOutStart));
        curInStart = nextIn;
        curOutStart = nextOut;
        curLen = nextLen;
        curOriginal = next;
      }
    }
    coalesced.add(curOriginal != null
        ? curOriginal
        : new CopyRange(curInStart, curLen, curOutStart));
    return coalesced;
  }

  static GpuMetric metricOrNoop(Map<String, GpuMetric> metrics, String name) {
    Option<GpuMetric> metric = metrics.get(name);
    return metric.isDefined() ? metric.get() : NoopMetric$.MODULE$;
  }
}
