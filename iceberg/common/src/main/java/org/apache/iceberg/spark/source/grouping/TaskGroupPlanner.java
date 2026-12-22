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
import org.apache.iceberg.spark.source.GpuSparkScan;
import org.apache.iceberg.spark.source.GpuSparkScanAccess;
import org.apache.spark.sql.connector.read.Batch;
import org.apache.spark.sql.connector.read.InputPartition;
import org.apache.spark.sql.connector.read.Scan;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import scala.Option;

/**
 * Selects the grouping policy once per GPU scan and applies it on the driver.
 *
 * <p>The read options and Spark file scan settings are stable for the scan. A runtime filter
 * can change the partitions, history key and selected bytes, so those belong to the batch.
 */
public final class TaskGroupPlanner {
  private static final Logger LOG = LoggerFactory.getLogger(TaskGroupPlanner.class);
  private static final AtomicBoolean REGROUP_FAILURE_LOGGED = new AtomicBoolean();
  private static final TaskGroupingPolicy ICEBERG = new IcebergGroupingPolicy();

  private final GpuSparkScan gpuScan;
  private final TaskGroupingPolicy fallback;
  private final boolean allowHistory;

  /**
   * Captures the scan settings without planning files or consulting the history store.
   *
   * @param gpuScan scan whose batches this planner will group
   */
  public TaskGroupPlanner(GpuSparkScan gpuScan) {
    this.gpuScan = gpuScan;
    Scan scan = gpuScan.cpuScan();
    TaskGroupingPolicy policy = ICEBERG;
    boolean useHistory = false;
    try {
      if (gpuScan.sizable() && !GpuSparkScanAccess.hasExplicitSplitSize(scan)) {
        if (GpuSparkScanAccess.usesAdaptiveSplitSize(scan)) {
          policy = new SparkAdaptiveGroupingPolicy(GpuSparkScanAccess.sparkSession(scan));
        }
        useHistory = true;
      }
    } catch (RuntimeException e) {
      logFailure(e);
    }
    this.fallback = policy;
    this.allowHistory = useHistory;
  }

  /**
   * Applies a learned split when available, otherwise uses the scan's fallback policy.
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

    Scan scan = gpuScan.cpuScan();
    Option<PlanKey> historyKey = gpuScan.historyKey();
    // Lookup and recording must use the same data bytes, excluding Spark's file open cost.
    long listedBytes = historyKey.isDefined()
        ? GpuSparkScanAccess.dataBytes(GpuSparkScanAccess.tasks(scan))
        : 0L;
    TaskGroupingPolicy policy = allowHistory && historyKey.isDefined()
        ? new HistoryGroupingPolicy(scan, batch, historyKey, listedBytes, fallback)
        : fallback;

    InputPartition[] result = tryRegroup(partitions, policy);
    gpuScan.notePlanning(result.length, () -> listedBytes, historyKey);
    return result;
  }

  /**
   * Preserves the original partitions if a policy cannot regroup the scan.
   *
   * @param partitions original Iceberg partitions
   * @param policy grouping policy for this batch
   * @return the partitions to read
   */
  static InputPartition[] tryRegroup(InputPartition[] partitions, TaskGroupingPolicy policy) {
    try {
      return policy.regroup(partitions);
    } catch (RuntimeException e) {
      logFailure(e);
      return partitions;
    }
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
