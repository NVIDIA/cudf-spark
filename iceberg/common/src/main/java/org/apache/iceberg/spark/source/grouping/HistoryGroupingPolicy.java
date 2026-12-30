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

import org.apache.iceberg.spark.source.GpuSparkScanAccess;
import org.apache.spark.sql.connector.read.Batch;
import org.apache.spark.sql.connector.read.InputPartition;
import org.apache.spark.sql.connector.read.Scan;

/**
 * Applies a learned split using Iceberg's unsplit scan tasks. The learned target can require
 * smaller ranges than those in the original input partitions.
 */
final class HistoryGroupingPolicy implements TaskGroupingPolicy {
  private final Scan scan;
  private final Batch batch;
  private final long targetBytes;

  /**
   * Binds the learned target to the batch it was computed for.
   *
   * @param scan scan providing the unsplit tasks
   * @param batch Iceberg batch for the current filters
   * @param targetBytes learned split size in bytes
   */
  HistoryGroupingPolicy(Scan scan, Batch batch, long targetBytes) {
    this.scan = scan;
    this.batch = batch;
    this.targetBytes = targetBytes;
  }

  @Override
  public InputPartition[] planInputPartitions() {
    try {
      return GpuSparkScanAccess.planInputPartitions(scan, batch, targetBytes);
    } catch (RuntimeException e) {
      TaskGroupPlanner.logFailure(e);
      return batch.planInputPartitions();
    }
  }
}
