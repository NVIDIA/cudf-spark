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
{"spark":["500"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims

import com.nvidia.spark.rapids._

import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.datasources.v2.BatchScanExec

class BatchScanExecMeta(p: BatchScanExec,
    conf: RapidsConf,
    parent: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
    extends BatchScanExecMetaBase(p, conf, parent, rule) {

  override def tagPlanForGpu(): Unit = {
    super.tagPlanForGpu()
    // Spark passes this state to reader tasks and may append a post-filter marker column.
    if (p.storageFilters.nonEmpty || p.appendsCheckedColumn) {
      willNotWorkOnGpu("storage filter pushdown is not supported for GPU batch scans")
    }
    // The aggregate is a real child that supplies per-partition filters to reader tasks.
    if (p.perPartitionBloomFilter.nonEmpty || p.bloomFilterAggregate.nonEmpty) {
      willNotWorkOnGpu(
        "per-partition runtime bloom filters are not supported for GPU batch scans")
    }
  }

  override def convertToGpu(): GpuExec = {
    GpuBatchScanExec(p.output, childScans.head.convertToGpu(), runtimeFilters,
      p.ordering, p.table, p.keyGroupedPartitioning)
  }

  override def convertToCpu(): SparkPlan = {
    val cpu = super.convertToCpu()
    if (childPlans.isEmpty) {
      cpu
    } else {
      cpu.withNewChildren(childPlans.map(_.convertIfNeeded()))
    }
  }
}
