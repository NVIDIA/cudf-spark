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

import org.apache.iceberg.spark.source.GpuSparkBatch;
import org.apache.spark.sql.connector.read.InputPartition;

/** Keeps Iceberg's original groups when neither history nor adaptive packing applies. */
final class IcebergGroupingPolicy implements TaskGroupingPolicy {
  private final GpuSparkBatch batch;

  /**
   * Defer creating the Iceberg batch until the reader needs input partitions.
   *
   * @param batch GPU batch for the current filters
   */
  IcebergGroupingPolicy(GpuSparkBatch batch) {
    this.batch = batch;
  }

  @Override
  public InputPartition[] planInputPartitions() {
    return batch.cpuBatch().planInputPartitions();
  }
}
