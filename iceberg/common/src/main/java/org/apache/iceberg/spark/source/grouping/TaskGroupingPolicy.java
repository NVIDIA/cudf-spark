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
import java.util.Optional;

import org.apache.iceberg.ScanTask;
import org.apache.iceberg.spark.source.GpuSparkScanAccess;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.connector.read.Batch;
import org.apache.spark.sql.connector.read.InputPartition;
import org.apache.spark.sql.connector.read.Scan;
import org.slf4j.LoggerFactory;

/**
 * Chooses the target for grouping one scan's tasks. All policies use Iceberg's task packer.
 * Returning the original target preserves the batch's existing groups.
 */
@FunctionalInterface
interface TaskGroupingPolicy {
  long splitSize(SparkSession spark, List<? extends ScanTask> tasks, long icebergSplit);

  /** Only rebuild the batch when the chosen target changes its grouping. */
  default Optional<InputPartition[]> regroup(Scan scan, Batch batch) {
    long original = GpuSparkScanAccess.splitSize(scan);
    long target = splitSize(GpuSparkScanAccess.sparkSession(scan),
        GpuSparkScanAccess.tasks(scan), original);
    if (target == original) {
      return Optional.empty();
    }
    InputPartition[] partitions = GpuSparkScanAccess.planInputPartitions(scan, batch, target);
    LoggerFactory.getLogger(TaskGroupingPolicy.class).info(
        "scan.split: table={} regrouped into {} partitions, split={}",
        GpuSparkScanAccess.table(scan).name(), partitions.length, target);
    return Optional.of(partitions);
  }
}
