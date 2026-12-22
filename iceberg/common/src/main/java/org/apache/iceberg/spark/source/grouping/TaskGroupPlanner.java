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

import java.util.Optional;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Supplier;

import com.nvidia.spark.rapids.perf.PlanKey;
import org.apache.iceberg.spark.source.GpuSparkScan;
import org.apache.iceberg.spark.source.GpuSparkScanAccess;
import org.apache.spark.sql.connector.read.Batch;
import org.apache.spark.sql.connector.read.InputPartition;
import org.apache.spark.sql.connector.read.Scan;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import scala.Option;

/**
 * Plans input partitions for a GPU Iceberg batch scan on the driver.
 *
 * <p>An explicit {@code split-size} read option preserves the original groups. Otherwise,
 * {@link HistoryGroupingPolicy} uses a learned split when available. Its fallback is
 * {@link SparkAdaptiveGroupingPolicy} if Iceberg would adapt the split size, or
 * {@link IcebergGroupingPolicy} if Iceberg would keep its configured size.
 */
public final class TaskGroupPlanner {
  private static final Logger LOG = LoggerFactory.getLogger(TaskGroupPlanner.class);
  private static final AtomicBoolean REGROUP_FAILURE_LOGGED = new AtomicBoolean();
  private static final TaskGroupingPolicy ICEBERG = new IcebergGroupingPolicy();
  private static final TaskGroupingPolicy SPARK_ADAPTIVE = new SparkAdaptiveGroupingPolicy();

  private TaskGroupPlanner() {
  }

  /**
   * Plans the current batch and saves the partition count for scan history when eligible.
   *
   * <p>Runtime filters can change the selected files between calls. For eligible scans, the
   * planner checks for delete files again and uses the current task list for split sizing
   * and history recording. An explicit split size prevents regrouping but still allows
   * history recording.
   *
   * @param gpuScan GPU scan that owns the history for this execution
   * @param batch Iceberg batch created after applying the current runtime filters
   * @return Iceberg input partitions for the GPU reader to wrap
   */
  public static InputPartition[] planInputPartitions(GpuSparkScan gpuScan, Batch batch) {
    Scan scan = gpuScan.cpuScan();
    if (!gpuScan.sizable() || !isDeleteFree(scan)) {
      return batch.planInputPartitions();
    }

    Option<PlanKey> historyKey = gpuScan.historyKey();
    // Lookup and recording must use the same data bytes, excluding Spark's open cost.
    long listedBytes = historyKey.isDefined()
        ? GpuSparkScanAccess.dataBytes(GpuSparkScanAccess.tasks(scan))
        : 0L;

    InputPartition[] partitions = tryRegroup(
        scan, batch, () -> selectPolicy(scan, historyKey, listedBytes))
        .orElseGet(batch::planInputPartitions);
    gpuScan.notePlanning(partitions.length, () -> listedBytes, historyKey);
    return partitions;
  }

  /**
   * Checks for delete files after pruning. If the check fails, keep the original grouping.
   *
   * @param scan Iceberg scan after runtime filtering
   * @return {@code true} only if every selected task is known to be free of delete files
   */
  static boolean isDeleteFree(Scan scan) {
    try {
      return !GpuSparkScanAccess.hasDeletes(GpuSparkScanAccess.tasks(scan));
    } catch (RuntimeException e) {
      LOG.debug("Could not check Iceberg scan for delete files", e);
      return false;
    }
  }

  private static TaskGroupingPolicy selectPolicy(
      Scan scan, Option<PlanKey> historyKey, long listedBytes) {
    TaskGroupingPolicy fallback = GpuSparkScanAccess.usesAdaptiveSplitSize(scan)
        ? SPARK_ADAPTIVE
        : ICEBERG;
    if (historyKey.isEmpty()) {
      return fallback;
    }
    return new HistoryGroupingPolicy(fallback, historyKey, listedBytes);
  }

  /**
   * Attempts to regroup the batch unless the read specifies its own split size.
   *
   * @param scan Iceberg scan that produced {@code batch}
   * @param batch original batch to fall back to if regrouping fails
   * @param policySupplier selects a policy only after checking for an explicit read option
   * @return replacement partitions, or an empty optional to reuse the original batch
   */
  static Optional<InputPartition[]> tryRegroup(
      Scan scan, Batch batch, Supplier<TaskGroupingPolicy> policySupplier) {
    try {
      if (GpuSparkScanAccess.hasExplicitSplitSize(scan)) {
        return Optional.empty();
      }
      return policySupplier.get().regroup(scan, batch);
    } catch (RuntimeException e) {
      if (REGROUP_FAILURE_LOGGED.compareAndSet(false, true)) {
        LOG.warn("Keeping Iceberg's groups after a planning failure. Later failures are logged "
            + "at debug level.", e);
      } else {
        LOG.debug("Keeping Iceberg's groups after a planning failure", e);
      }
      return Optional.empty();
    }
  }
}
