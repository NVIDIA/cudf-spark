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

import com.nvidia.spark.rapids.perf.PlanKey;
import com.nvidia.spark.rapids.perf.ScanSplitHeuristic;
import org.apache.iceberg.spark.source.GpuSparkScanAccess;
import org.apache.spark.sql.connector.read.Batch;
import org.apache.spark.sql.connector.read.InputPartition;
import org.apache.spark.sql.connector.read.Scan;
import scala.Option;

/**
 * Applies a learned split on the driver, falling back to the configured policy on a miss.
 *
 * <p>A learned target can require smaller ranges than Iceberg originally planned. Use the
 * unsplit scan tasks for that case. The adaptive fallback works on the existing partitions.
 */
final class HistoryGroupingPolicy implements TaskGroupingPolicy {
  // The heuristic returns its supplied default on a miss. All usable splits are positive.
  private static final long NO_LEARNED_SPLIT = 0L;

  private final Scan scan;
  private final Batch batch;
  private final Option<PlanKey> historyKey;
  private final long listedBytes;
  private final TaskGroupingPolicy fallback;

  /**
   * Binds history lookup to one batch so pruning changes both lookup and recording.
   *
   * @param scan scan providing the unsplit tasks and Spark session
   * @param batch Iceberg batch for the current filters
   * @param historyKey plan key including those filters
   * @param listedBytes selected data bytes before opening files
   * @param fallback grouping policy to use when history has no usable split
   */
  HistoryGroupingPolicy(
      Scan scan,
      Batch batch,
      Option<PlanKey> historyKey,
      long listedBytes,
      TaskGroupingPolicy fallback) {
    this.scan = scan;
    this.batch = batch;
    this.historyKey = historyKey;
    this.listedBytes = listedBytes;
    this.fallback = fallback;
  }

  @Override
  public InputPartition[] regroup(InputPartition[] partitions) {
    long targetBytes = ScanSplitHeuristic.learnedFileSplit(
        historyKey, GpuSparkScanAccess.sparkSession(scan), () -> listedBytes, NO_LEARNED_SPLIT);
    if (targetBytes == NO_LEARNED_SPLIT) {
      return fallback.regroup(partitions);
    }
    if (targetBytes == GpuSparkScanAccess.splitSize(scan)) {
      return partitions;
    }
    return GpuSparkScanAccess.planInputPartitions(scan, batch, targetBytes);
  }
}
