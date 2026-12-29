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

package org.apache.iceberg.spark.source.grouping;

import java.util.concurrent.atomic.AtomicBoolean;

import com.nvidia.spark.rapids.perf.PlanKey;
import com.nvidia.spark.rapids.perf.ScanSplitHeuristic;
import org.apache.iceberg.spark.source.GpuSparkScan;
import org.apache.iceberg.spark.source.GpuSparkScanAccess;
import org.apache.spark.sql.connector.read.Batch;
import org.apache.spark.sql.connector.read.InputPartition;
import org.apache.spark.sql.connector.read.Scan;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import scala.Option;

/** Selects a grouping policy for each batch of a GPU Iceberg scan on the driver. */
public final class TaskGroupPlanner {
  private static final Logger LOG = LoggerFactory.getLogger(TaskGroupPlanner.class);
  private static final AtomicBoolean REGROUP_FAILURE_LOGGED = new AtomicBoolean();
  private static final TaskGroupingPolicy ICEBERG = new IcebergGroupingPolicy();
  // The heuristic returns the supplied default on a miss. All usable splits are positive.
  private static final long NO_LEARNED_SPLIT = 0L;

  private final GpuSparkScan gpuScan;
  private SparkAdaptiveGroupingPolicy adaptivePolicy;

  /**
   * Creates a planner shared by the scan's batches before and after runtime filtering.
   *
   * @param gpuScan scan whose batches this planner will group
   */
  public TaskGroupPlanner(GpuSparkScan gpuScan) {
    this.gpuScan = gpuScan;
  }

  /**
   * Plans the current batch and records its partition count for scan history when eligible.
   * An explicit split size prevents regrouping but still allows history recording.
   *
   * @param batch Iceberg batch after applying the current runtime filters
   * @return input partitions for the GPU reader to wrap
   */
  public InputPartition[] planInputPartitions(Batch batch) {
    InputPartition[] partitions = batch.planInputPartitions();
    if (!gpuScan.sizable()) {
      return partitions;
    }

    // Runtime filters can change both the history key and the selected data bytes.
    Option<PlanKey> historyKey = gpuScan.historyKey();
    long listedBytes = historyKey.isDefined()
        ? GpuSparkScanAccess.dataBytes(GpuSparkScanAccess.tasks(gpuScan.cpuScan()))
        : 0L;
    try {
      TaskGroupingPolicy policy = selectPolicy(batch, historyKey, listedBytes);
      partitions = policy.regroup(partitions);
    } catch (RuntimeException e) {
      logFailure(e);
    }
    gpuScan.notePlanning(partitions.length, () -> listedBytes, historyKey);
    return partitions;
  }

  /** Prefer an explicit read option, then a learned split, then Spark's adaptive packing. */
  private TaskGroupingPolicy selectPolicy(
      Batch batch, Option<PlanKey> historyKey, long listedBytes) {
    Scan scan = gpuScan.cpuScan();
    if (GpuSparkScanAccess.hasExplicitSplitSize(scan)) {
      return ICEBERG;
    }

    if (historyKey.isDefined()) {
      long learnedBytes = ScanSplitHeuristic.learnedFileSplit(
          historyKey, GpuSparkScanAccess.sparkSession(scan), () -> listedBytes, NO_LEARNED_SPLIT);
      if (learnedBytes != NO_LEARNED_SPLIT) {
        return new HistoryGroupingPolicy(scan, batch, learnedBytes);
      }
    }

    if (gpuScan.rapidsConf().isIcebergAdaptiveSplitSizeEnabled()
        && GpuSparkScanAccess.supportsAdaptiveSplitSize(scan)) {
      return adaptivePolicy();
    }
    return ICEBERG;
  }

  /** Capture Spark's file scan settings once, only if a batch needs adaptive packing. */
  private synchronized SparkAdaptiveGroupingPolicy adaptivePolicy() {
    if (adaptivePolicy == null) {
      adaptivePolicy = new SparkAdaptiveGroupingPolicy(
          GpuSparkScanAccess.sparkSession(gpuScan.cpuScan()));
    }
    return adaptivePolicy;
  }

  private static void logFailure(RuntimeException e) {
    if (REGROUP_FAILURE_LOGGED.compareAndSet(false, true)) {
      LOG.warn("Keeping Iceberg's groups after a planning failure. Later failures are logged "
          + "at debug level.", e);
    } else {
      LOG.debug("Keeping Iceberg's groups after a planning failure", e);
    }
  }
}
