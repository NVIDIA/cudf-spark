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

import java.util.HashSet;
import java.util.List;
import java.util.Set;

import com.nvidia.spark.rapids.iceberg.ShimUtils;
import com.nvidia.spark.rapids.perf.ScanSplitHeuristic;
import org.apache.iceberg.DataFile;
import org.apache.iceberg.ScanTask;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.internal.SQLConf;

/** Applies Spark FilePartition.maxSplitBytes to the files left after pruning. */
final class SparkAdaptiveGroupingPolicy implements TaskGroupingPolicy {
  @Override
  public long splitSize(SparkSession spark, List<? extends ScanTask> tasks, long icebergSplit) {
    if (tasks.isEmpty()) {
      return icebergSplit;
    }
    SQLConf conf = spark.sessionState().conf();
    long openCost = conf.filesOpenCostInBytes();
    Set<String> seen = new HashSet<>();
    long total = 0;
    for (ScanTask task : tasks) {
      if (!task.isFileScanTask()) {
        return icebergSplit;
      }
      DataFile file = task.asFileScanTask().file();
      // Several ranges of a file contribute one full file size and one open cost.
      if (seen.add(ShimUtils.locationOf(file))) {
        total += file.fileSizeInBytes() + openCost;
      }
    }
    long target = Math.min(conf.filesMaxPartitionBytes(),
        Math.max(openCost, total / ScanSplitHeuristic.minPartitionNum(spark)));
    // Iceberg requires a positive target even when Spark's open cost is zero.
    return target > 0 ? target : icebergSplit;
  }
}
