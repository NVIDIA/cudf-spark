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

import com.databricks.sql.transaction.tahoe.stats.{DeltaJobStatisticsTracker, DeltaStatistics}
import com.nvidia.spark.rapids.delta.{GpuDeltaJobStatisticsTracker, GpuStatisticsCollection}

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.CreateNamedStruct
import org.apache.spark.sql.execution.datasources.WriteTaskStats
import org.apache.spark.sql.rapids.{ColumnarWriteJobStatsTracker, ColumnarWriteTaskStatsTracker}
import org.apache.spark.sql.types.{StructField, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

private object GpuWriteIntoDeltaCommandStats {
  def extractStatsCollectionSchema(
      tracker: DeltaJobStatisticsTracker): Either[String, StructType] = {
    val dataSchema = tracker.dataCols.toStructType
    val nullCountSchema = tracker.statsColExpr.collect {
      case struct: CreateNamedStruct => struct.dataType
    }.collectFirst {
      case schema: StructType if schema.fieldNames.contains(DeltaStatistics.NULL_COUNT) =>
        schema(DeltaStatistics.NULL_COUNT).dataType match {
          case nullCountSchema: StructType => Right(nullCountSchema)
          case other => Left(s"DBR Delta statistics ${DeltaStatistics.NULL_COUNT} field has " +
            s"unsupported type $other")
        }
    }.getOrElse(Left(
      s"DBR Delta statistics expression has no ${DeltaStatistics.NULL_COUNT} struct"))
    nullCountSchema.flatMap(projectStatsCollectionSchema(dataSchema, _))
  }

  private def projectStatsCollectionSchema(
      dataSchema: StructType,
      statsShape: StructType,
      parentPath: Seq[String] = Nil): Either[String, StructType] = {
    statsShape.fields.foldLeft[Either[String, Seq[StructField]]](Right(Seq.empty)) {
      case (result, statsField) =>
        result.flatMap { projectedFields =>
          val fieldPath = parentPath :+ statsField.name
          dataSchema.fields.find(_.name == statsField.name) match {
            case None =>
              Left(s"DBR Delta statistics field ${fieldPath.mkString(".")} is not present " +
                "in the write data schema")
            case Some(dataField) =>
              (dataField.dataType, statsField.dataType) match {
                case (dataStruct: StructType, statsStruct: StructType) =>
                  projectStatsCollectionSchema(dataStruct, statsStruct, fieldPath)
                    .map(projected => projectedFields :+ dataField.copy(dataType = projected))
                case (_: StructType, _) | (_, _: StructType) =>
                  Left(s"DBR Delta statistics field ${fieldPath.mkString(".")} has a " +
                    "different nested structure than the write data schema")
                case _ =>
                  // nullCount contains Long leaves. Keep only its shape and ordering while using
                  // the original data types required for min/max collection.
                  Right(projectedFields :+ dataField)
              }
          }
        }
    }.map(StructType(_))
  }

  def apply(
      nativeTracker: DeltaJobStatisticsTracker): ColumnarWriteJobStatsTracker = {
    val dataSchema = nativeTracker.dataCols.toStructType
    val statsSchema = extractStatsCollectionSchema(nativeTracker)
      .fold(reason => throw new IllegalStateException(reason), identity)
    val explodedDataSchema = GpuStatisticsCollection.explode(dataSchema).toMap
    val batchStatsToRow = (batch: ColumnarBatch, row: InternalRow) => {
      GpuStatisticsCollection.batchStatsToRow(statsSchema, explodedDataSchema, batch, row)
    }
    val gpuTracker = new GpuDeltaJobStatisticsTracker(
      nativeTracker.dataCols, nativeTracker.statsColExpr, batchStatsToRow)

    new ColumnarWriteJobStatsTracker {
      override def newTaskInstance(): ColumnarWriteTaskStatsTracker =
        gpuTracker.newTaskInstance()

      override def processStats(stats: Seq[WriteTaskStats], jobCommitTime: Long): Unit = {
        gpuTracker.processStats(stats, jobCommitTime)
        nativeTracker.recordedStats = gpuTracker.recordedStats
      }
    }
  }
}
