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

import java.util.List;

import com.nvidia.spark.rapids.perf.PlanKey;
import com.nvidia.spark.rapids.perf.ScanSplitHeuristic;
import org.apache.iceberg.ScanTask;
import org.apache.spark.sql.SparkSession;
import scala.Option;

/**
 * Uses a learned split size when the scan has a usable history entry.
 *
 * <p>The fallback supplies the default target for a missed lookup or a split that cannot satisfy
 * the history size limits. Runtime filters can change both the history key and the selected
 * bytes, so the planner creates a new instance for each planning call.
 */
final class HistoryGroupingPolicy implements TaskGroupingPolicy {
  private final TaskGroupingPolicy fallback;
  private final Option<PlanKey> historyKey;
  private final long listedBytes;

  /**
   * Uses the same key and byte count that the GPU scan will record when it executes.
   *
   * @param fallback policy to use when history cannot supply a split size
   * @param historyKey key for the current scan and its runtime filters
   * @param listedBytes data bytes used for history lookup and recording, excluding open costs
   */
  HistoryGroupingPolicy(TaskGroupingPolicy fallback, Option<PlanKey> historyKey, long listedBytes) {
    this.fallback = fallback;
    this.historyKey = historyKey;
    this.listedBytes = listedBytes;
  }

  @Override
  public long splitSize(
      SparkSession spark, List<? extends ScanTask> tasks, long icebergSplitBytes) {
    long fallbackBytes = fallback.splitSize(spark, tasks, icebergSplitBytes);
    return ScanSplitHeuristic.learnedFileSplit(historyKey, spark, () -> listedBytes, fallbackBytes);
  }
}
