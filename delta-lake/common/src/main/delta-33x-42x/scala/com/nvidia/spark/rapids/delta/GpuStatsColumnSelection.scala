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

package com.nvidia.spark.rapids.delta

import org.apache.spark.sql.delta.NoMapping
import org.apache.spark.sql.delta.actions.Metadata
import org.apache.spark.sql.delta.stats.StatisticsCollection
import org.apache.spark.sql.types.StructType

/**
 * The schema and indexed-column limit used by [[GpuStatisticsCollection]].
 *
 * A negative indexed-column limit means the schema already contains exactly the fields to collect.
 */
case class GpuStatsColumnSelection(tableDataSchema: StructType, numIndexedCols: Int)

object GpuStatsColumnSelection {
  def fromMetadata(
      metadata: Metadata,
      indexedColumnSchema: StructType): GpuStatsColumnSelection = {
    val spec = StatisticsCollection.configuredDeltaStatsColumnSpec(metadata)
    spec.deltaStatsColumnNamesOpt match {
      case Some(columnNames) =>
        val paths = columnNames.map(_.nameParts)
        val usePhysicalNames = metadata.columnMappingMode != NoMapping
        GpuStatsColumnSelection(
          GpuStatsColumnSelectionSupport.selectPhysicalSchema(
            metadata.schema, paths, usePhysicalNames), -1)
      case None =>
        GpuStatsColumnSelection(indexedColumnSchema, spec.numIndexedColsOpt.get)
    }
  }
}
