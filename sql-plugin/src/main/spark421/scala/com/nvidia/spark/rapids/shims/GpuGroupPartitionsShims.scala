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

/*** spark-rapids-shim-json-lines
{"spark":["421","430"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims

import org.apache.spark.sql.catalyst.expressions.SortOrder
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.execution.datasources.v2.GroupPartitionsExec

object GpuGroupPartitionsShims {
  // Spark 4.2 re-derives the grouping when its child changes.
  def plannedChildPartitioning(groupPartitions: GroupPartitionsExec): Option[Partitioning] = None

  def expectedPartitionKeyCount(groupPartitions: GroupPartitionsExec): Option[Int] = {
    groupPartitions.expectedPartitionKeys.map(_.size)
  }

  // Spark 4.2.1 backports SPARK-59045, which wraps each Reducer in KeyReducer.
  // displayName stays on the inner Reducer.
  def reducerNames(groupPartitions: GroupPartitionsExec): Option[Seq[String]] = {
    groupPartitions.reducers.map(
      _.map(_.map(_.reducer.displayName()).getOrElse("identity")))
  }

  // Spark 4.2.1 backports SPARK-60044, which freezes the merge ordering when the merge is planned.
  def plannedMergeOrdering(groupPartitions: GroupPartitionsExec): Option[Seq[SortOrder]] = {
    groupPartitions.sortedMergeOrdering
  }
}
