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

import java.util.Locale

import com.nvidia.spark.rapids.delta.shims.ShimDeltaColumnMapping

import org.apache.spark.sql.types.{DataType, StructField, StructType}

/**
 * Shared logical-path selection and physical-name mapping helpers for explicit Delta
 * `delta.dataSkippingStatsColumns` configurations across OSS Delta and Databricks shims.
 */
object GpuStatsColumnSelectionSupport {
  def selectPhysicalSchema(
      schema: StructType,
      paths: Seq[Seq[String]],
      usePhysicalNames: Boolean): StructType = {
    // Match logical names case-insensitively before mapping selected fields to physical names.
    // This follows https://github.com/delta-io/delta/pull/8317 and Databricks Runtime
    // StatisticsCollection. Supported OSS Delta releases predate that fix, so this deliberately
    // avoids their physical-name collision bug after column renames.
    val pathsByField = paths.filter(_.nonEmpty).groupBy(_.head.toLowerCase(Locale.ROOT))
    StructType(schema.flatMap { field =>
      pathsByField.get(field.name.toLowerCase(Locale.ROOT)).flatMap { matchingPaths =>
        val remainingPaths = matchingPaths.map(_.tail)
        val selectedType = field.dataType match {
          case dataType if remainingPaths.forall(_.isEmpty) =>
            Some(dataType match {
              case nested: StructType if usePhysicalNames => mapPhysicalNames(nested)
              case other => other
            })
          case nested: StructType =>
            val selectedNested = selectPhysicalSchema(nested, remainingPaths, usePhysicalNames)
            if (selectedNested.nonEmpty) {
              Some(selectedNested)
            } else {
              None
            }
          case _ =>
            None
        }
        selectedType.map(dataType => copySelectedField(field, dataType, usePhysicalNames))
      }
    })
  }

  private def mapPhysicalNames(schema: StructType): StructType = {
    StructType(schema.map { field =>
      val dataType = field.dataType match {
        case nested: StructType => mapPhysicalNames(nested)
        case other => other
      }
      copySelectedField(field, dataType, usePhysicalNames = true)
    })
  }

  private def copySelectedField(
      field: StructField,
      dataType: DataType,
      usePhysicalNames: Boolean): StructField = {
    val name = if (usePhysicalNames) {
      ShimDeltaColumnMapping.getPhysicalName(field)
    } else {
      field.name
    }
    field.copy(name = name, dataType = dataType)
  }
}
