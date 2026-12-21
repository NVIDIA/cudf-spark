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

/** A usable history entry takes precedence over the selected fallback for this planning. */
final class HistoryGroupingPolicy implements TaskGroupingPolicy {
  private final TaskGroupingPolicy fallback;
  private final Option<PlanKey> key;
  private final long listedBytes;

  HistoryGroupingPolicy(TaskGroupingPolicy fallback, Option<PlanKey> key, long listedBytes) {
    this.fallback = fallback;
    this.key = key;
    this.listedBytes = listedBytes;
  }

  @Override
  public long splitSize(SparkSession spark, List<? extends ScanTask> tasks, long icebergSplit) {
    return ScanSplitHeuristic.learnedFileSplit(
        key, spark, () -> listedBytes, fallback.splitSize(spark, tasks, icebergSplit));
  }
}
