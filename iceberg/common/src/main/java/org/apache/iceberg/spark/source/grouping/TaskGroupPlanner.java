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

/** Applies a grouping policy to the current planning of a GPU Iceberg batch scan. */
public final class TaskGroupPlanner {
  private static final Logger LOG = LoggerFactory.getLogger(TaskGroupPlanner.class);
  private static final AtomicBoolean WARNED = new AtomicBoolean();

  private static final TaskGroupingPolicy ICEBERG = new IcebergGroupingPolicy();
  private static final TaskGroupingPolicy SPARK_ADAPTIVE = new SparkAdaptiveGroupingPolicy();

  private TaskGroupPlanner() {
  }

  public static InputPartition[] planInputPartitions(GpuSparkScan parent, Batch batch) {
    Scan scan = parent.cpuScan();
    // Runtime filters can change the file set, deletes, and history key between plannings.
    if (!parent.sizable() || !withoutDeletes(scan)) {
      return batch.planInputPartitions();
    }

    Option<PlanKey> key = parent.historyKey();
    // Recording and lookup must use the same data bytes, excluding synthetic open costs.
    long listedBytes = key.isDefined()
        ? GpuSparkScanAccess.dataBytes(GpuSparkScanAccess.tasks(scan)) : 0L;
    InputPartition[] partitions = regroup(scan, batch, () -> selectPolicy(scan, key, listedBytes))
        .orElseGet(batch::planInputPartitions);
    parent.notePlanning(partitions.length, () -> listedBytes, key);
    return partitions;
  }

  private static TaskGroupingPolicy selectPolicy(Scan scan, Option<PlanKey> key, long listedBytes) {
    TaskGroupingPolicy fallback = GpuSparkScanAccess.usesAdaptiveSplitSize(scan)
        ? SPARK_ADAPTIVE : ICEBERG;
    return key.isDefined() ? new HistoryGroupingPolicy(fallback, key, listedBytes) : fallback;
  }

  static boolean withoutDeletes(Scan scan) {
    try {
      return !GpuSparkScanAccess.hasDeletes(GpuSparkScanAccess.tasks(scan));
    } catch (RuntimeException e) {
      LOG.debug("Could not check Iceberg scan for delete files", e);
      return false;
    }
  }

  /** An explicit read option preserves the groups even when this scan records history. */
  static Optional<InputPartition[]> regroup(
      Scan scan, Batch batch, Supplier<TaskGroupingPolicy> selectPolicy) {
    try {
      if (GpuSparkScanAccess.hasExplicitSplitSize(scan)) {
        return Optional.empty();
      }
      return selectPolicy.get().regroup(scan, batch);
    } catch (RuntimeException e) {
      if (WARNED.compareAndSet(false, true)) {
        LOG.warn("Keeping Iceberg's groups after a planning failure. Later failures are logged " +
            "at debug level.", e);
      } else {
        LOG.debug("Keeping Iceberg's groups after a planning failure", e);
      }
      return Optional.empty();
    }
  }
}
