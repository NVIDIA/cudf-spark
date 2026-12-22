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

/**
 * Computes a target using the file scan parallelism and size limits of Spark's
 * {@code FilePartition.maxSplitBytes}.
 *
 * <p>Iceberg can expose several ranges of the same file as separate tasks. Spark sizes a file
 * scan before splitting files, so each distinct location contributes its full size and one
 * open cost. An empty scan or a non-file task keeps Iceberg's target.
 */
final class SparkAdaptiveGroupingPolicy implements TaskGroupingPolicy {
  @Override
  public long splitSize(
      SparkSession spark, List<? extends ScanTask> tasks, long icebergSplitBytes) {
    if (tasks.isEmpty()) {
      return icebergSplitBytes;
    }

    SQLConf conf = spark.sessionState().conf();
    long openCostBytes = conf.filesOpenCostInBytes();
    Set<String> fileLocations = new HashSet<>();
    long totalBytes = 0L;
    for (ScanTask task : tasks) {
      if (!task.isFileScanTask()) {
        return icebergSplitBytes;
      }

      DataFile file = task.asFileScanTask().file();
      if (fileLocations.add(ShimUtils.locationOf(file))) {
        totalBytes += file.fileSizeInBytes() + openCostBytes;
      }
    }

    long bytesPerPartition = totalBytes / ScanSplitHeuristic.minPartitionNum(spark);
    long targetBytes = Math.min(conf.filesMaxPartitionBytes(),
        Math.max(openCostBytes, bytesPerPartition));
    // With zero open cost, integer division can yield zero. Iceberg needs a positive target.
    return targetBytes > 0 ? targetBytes : icebergSplitBytes;
  }
}
