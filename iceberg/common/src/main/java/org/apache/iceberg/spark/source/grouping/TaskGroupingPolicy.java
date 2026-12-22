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

import org.apache.spark.sql.connector.read.InputPartition;

/** Regroups the partitions of a single Iceberg batch before Spark schedules the GPU reads. */
@FunctionalInterface
interface TaskGroupingPolicy {
  /**
   * Groups the selected ranges into input partitions for GPU readers.
   *
   * @param partitions Iceberg's original partitions after runtime filtering
   * @return replacement partitions, or the input array to preserve Iceberg's groups
   */
  InputPartition[] regroup(InputPartition[] partitions);
}
