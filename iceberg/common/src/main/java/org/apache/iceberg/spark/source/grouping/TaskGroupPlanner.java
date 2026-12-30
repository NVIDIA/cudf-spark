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
import org.apache.iceberg.spark.source.GpuSparkBatch;
import org.apache.iceberg.spark.source.GpuSparkScan;
import org.apache.iceberg.spark.source.GpuSparkScanAccess;
import org.apache.spark.sql.connector.read.InputPartition;
import org.apache.spark.sql.connector.read.Scan;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import scala.Option;

/** Selects a grouping policy for each batch of a GPU Iceberg scan on the driver. */
public final class TaskGroupPlanner {
  private static final Logger LOG = LoggerFactory.getLogger(TaskGroupPlanner.class);
  private static final AtomicBoolean REGROUP_FAILURE_LOGGED = new AtomicBoolean();
  // The heuristic returns the supplied default on a miss. All usable splits are positive.
  private static final long NO_LEARNED_SPLIT = 0L;

  private final GpuSparkScan gpuScan;
  private final Option<PlanKey> historyKey;
  private final long listedBytes;
  private final TaskGroupingPolicy icebergPolicy;
  private final TaskGroupingPolicy selectedPolicy;

  /**
   * Selects a single policy for partition reporting and execution. Runtime filters create
   * a new batch, as they can change both the history key and the selected data bytes.
   *
   * @param batch GPU batch for the current filters
   */
  public TaskGroupPlanner(GpuSparkBatch batch) {
    gpuScan = batch.parentScan();
    historyKey = gpuScan.historyKey();
    listedBytes = historyKey.isDefined()
        ? GpuSparkScanAccess.dataBytes(GpuSparkScanAccess.tasks(gpuScan.cpuScan()))
        : 0L;
    icebergPolicy = new IcebergGroupingPolicy(batch);
    selectedPolicy = selectPolicy(batch);
  }

  /** @return whether Iceberg can report its original groups without creating input partitions */
  public boolean usesIcebergGrouping() {
    return selectedPolicy == icebergPolicy;
  }

  /**
   * Records only the partition count used for execution, including on a history miss.
   *
   * @return input partitions for the GPU reader to wrap
   */
  public InputPartition[] planInputPartitions() {
    InputPartition[] partitions = selectedPolicy.planInputPartitions();
    gpuScan.notePlanning(partitions.length, () -> listedBytes, historyKey);
    return partitions;
  }

  /** Prefer a learned split, then opt-in adaptive packing, then Iceberg's original groups. */
  private TaskGroupingPolicy selectPolicy(GpuSparkBatch batch) {
    if (!gpuScan.sizable()) {
      return icebergPolicy;
    }

    try {
      if (historyKey.isDefined()) {
        Scan scan = gpuScan.cpuScan();
        long learnedBytes = ScanSplitHeuristic.learnedFileSplit(
            historyKey, GpuSparkScanAccess.sparkSession(scan), () -> listedBytes, NO_LEARNED_SPLIT);
        if (learnedBytes != NO_LEARNED_SPLIT) {
          return learnedBytes == GpuSparkScanAccess.splitSize(scan)
              ? icebergPolicy : new HistoryGroupingPolicy(scan, batch.cpuBatch(), learnedBytes);
        }
      }

      if (gpuScan.rapidsConf().isIcebergAdaptiveSplitSizeEnabled()) {
        return new SparkAdaptiveGroupingPolicy(batch.cpuBatch(), gpuScan.adaptiveSettings());
      }
    } catch (RuntimeException e) {
      logFailure(e);
    }
    return icebergPolicy;
  }

  /**
   * Log the first failure at warning level to avoid flooding the driver log.
   *
   * @param e cause of the fallback to Iceberg's groups
   */
  static void logFailure(RuntimeException e) {
    if (REGROUP_FAILURE_LOGGED.compareAndSet(false, true)) {
      LOG.warn("Keeping Iceberg's groups after a planning failure. Later failures are logged "
          + "at debug level.", e);
    } else {
      LOG.debug("Keeping Iceberg's groups after a planning failure", e);
    }
  }
}
