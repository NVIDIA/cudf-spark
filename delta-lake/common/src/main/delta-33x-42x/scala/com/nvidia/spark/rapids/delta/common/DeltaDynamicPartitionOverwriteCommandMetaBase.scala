/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids.delta.common

import com.nvidia.spark.rapids.{DataFromReplacementRule, RapidsConf, RapidsMeta, RunnableCommandMeta}
import com.nvidia.spark.rapids.delta.RapidsDeltaUtils

import org.apache.spark.sql.GpuDeltaDynamicPartitionOverwriteCommand
import org.apache.spark.sql.delta.DeltaDynamicPartitionOverwriteCommand
import org.apache.spark.sql.delta.commands.DeletionVectorUtils
import org.apache.spark.sql.delta.rapids.{DeltaCommandShims, GpuDeltaLog}
import org.apache.spark.sql.delta.sources.DeltaSQLConf
import org.apache.spark.sql.execution.command.RunnableCommand
import org.apache.spark.sql.types.StructType

class DeltaDynamicPartitionOverwriteCommandMetaBase(
    overwriteCommand: DeltaDynamicPartitionOverwriteCommand,
    conf: RapidsConf,
    parent: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule,
    shims: DeltaCommandShims)
  extends RunnableCommandMeta[DeltaDynamicPartitionOverwriteCommand](overwriteCommand, conf,
    parent, rule) {

  override def tagSelfForGpu(): Unit = {
    if (!conf.isDeltaWriteEnabled) {
      willNotWorkOnGpu("Delta Lake output acceleration has been disabled. To enable set " +
        s"${RapidsConf.ENABLE_DELTA_WRITE} to true")
    }

    val dvFeatureEnabled = DeletionVectorUtils.deletionVectorsWritable(
      overwriteCommand.deltaTable.deltaLog.unsafeVolatileSnapshot)

    if (dvFeatureEnabled && overwriteCommand.conf.getConf(
      DeltaSQLConf.DELETE_USE_PERSISTENT_DELETION_VECTORS)) {
      // https://github.com/NVIDIA/spark-rapids/issues/8554
      willNotWorkOnGpu("Writes with deletion vectors are not supported on GPU")
    }

    // Check both schemas for Delta and Parquet write support. Schema evolution can add
    // columns to the query, including timestamps that require legacy rebasing.
    val tableSchema = overwriteCommand.table.schema
    val querySchema = overwriteCommand.query.schema
    // Concatenating fields would hide an empty root struct from the write checks.
    val schemaToCheck = if (tableSchema.isEmpty || querySchema == tableSchema) {
      tableSchema
    } else if (querySchema.isEmpty) {
      querySchema
    } else {
      StructType(tableSchema.fields ++ querySchema.fields)
    }
    RapidsDeltaUtils.tagForDeltaWrite(this, schemaToCheck,
      Some(overwriteCommand.deltaTable.deltaLog),
      overwriteCommand.writeOptions, overwriteCommand.deltaTable.spark)
  }

  override def convertToGpu(): RunnableCommand = {
    GpuDeltaDynamicPartitionOverwriteCommand(
      new GpuDeltaLog(overwriteCommand.deltaTable.deltaLog, conf),
      overwriteCommand.table,
      overwriteCommand.deltaTable,
      overwriteCommand.query,
      overwriteCommand.writeOptions,
      overwriteCommand.isByName,
      overwriteCommand.analyzedQuery,
      shims
    )
  }
}
