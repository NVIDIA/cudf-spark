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

package com.databricks.sql.transaction.tahoe.rapids

import java.util.Locale

import com.databricks.sql.transaction.tahoe.actions.Metadata
import com.databricks.sql.transaction.tahoe.stats.StatisticsCollection
import com.nvidia.spark.rapids.delta.shims.ShimDeltaColumnMapping

import org.apache.spark.sql.types.{DataType, StructField, StructType}

/**
 * The schema and indexed-column limit used by
 * [[com.nvidia.spark.rapids.delta.GpuStatisticsCollection]].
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
        GpuStatsColumnSelection(selectPhysicalSchema(metadata.dataSchema, paths), -1)
      case None =>
        GpuStatsColumnSelection(indexedColumnSchema, spec.numIndexedColsOpt.get)
    }
  }

  private def selectPhysicalSchema(
      schema: StructType,
      paths: Seq[Seq[String]]): StructType = {
    // Match logical names case-insensitively before mapping selected fields to physical names,
    // matching Databricks Runtime StatisticsCollection and avoiding physical-name collisions
    // after column renames.
    val pathsByField = paths.filter(_.nonEmpty).groupBy(_.head.toLowerCase(Locale.ROOT))
    StructType(schema.flatMap { field =>
      pathsByField.get(field.name.toLowerCase(Locale.ROOT)).flatMap { matchingPaths =>
        val remainingPaths = matchingPaths.map(_.tail)
        val selectedType = field.dataType match {
          case dataType if remainingPaths.forall(_.isEmpty) =>
            Some(dataType match {
              case nested: StructType => mapPhysicalNames(nested)
              case other => other
            })
          case nested: StructType =>
            val selectedNested = selectPhysicalSchema(nested, remainingPaths)
            if (selectedNested.nonEmpty) {
              Some(selectedNested)
            } else {
              None
            }
          case _ =>
            None
        }
        selectedType.map(dataType => copyWithPhysicalName(field, dataType))
      }
    })
  }

  private def mapPhysicalNames(schema: StructType): StructType = {
    StructType(schema.map { field =>
      val dataType = field.dataType match {
        case nested: StructType => mapPhysicalNames(nested)
        case other => other
      }
      copyWithPhysicalName(field, dataType)
    })
  }

  private def copyWithPhysicalName(field: StructField, dataType: DataType): StructField = {
    field.copy(
      name = ShimDeltaColumnMapping.getPhysicalName(field),
      dataType = dataType)
  }
}
