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
 * Chooses the target size of a group of Iceberg scan tasks.
 *
 * <p>Policies change only the target. Iceberg still packs the tasks, applies its lookback and
 * file open cost, and assigns preferred locations to the resulting input partitions.
 */
@FunctionalInterface
interface TaskGroupingPolicy {
  /**
   * Returns the target size in bytes for the tasks that remain after pruning.
   *
   * @param spark session that owns the scan
   * @param tasks tasks before grouping, possibly including several ranges of the same file
   * @param icebergSplitBytes target Iceberg used for the batch, including any adaptive adjustment
   * @return a positive target in bytes, or {@code icebergSplitBytes} to keep the existing groups
   */
  long splitSize(SparkSession spark, List<? extends ScanTask> tasks, long icebergSplitBytes);

  /**
   * Rebuilds the input partitions only when the requested target differs from Iceberg's.
   *
   * @param scan Iceberg scan that produced {@code batch}
   * @param batch original Iceberg batch for the current set of runtime filters
   * @return the replacement partitions, or an empty optional to use the original batch
   */
  default Optional<InputPartition[]> regroup(Scan scan, Batch batch) {
    long icebergSplitBytes = GpuSparkScanAccess.splitSize(scan);
    long targetBytes = splitSize(
        GpuSparkScanAccess.sparkSession(scan), GpuSparkScanAccess.tasks(scan), icebergSplitBytes);
    if (targetBytes == icebergSplitBytes) {
      return Optional.empty();
    }

    InputPartition[] partitions = GpuSparkScanAccess.planInputPartitions(scan, batch, targetBytes);
    LoggerFactory.getLogger(TaskGroupingPolicy.class).info(
        "scan.split: table={} regrouped into {} partitions, split={}",
        GpuSparkScanAccess.table(scan).name(), partitions.length, targetBytes);
    return Optional.of(partitions);
  }
}
