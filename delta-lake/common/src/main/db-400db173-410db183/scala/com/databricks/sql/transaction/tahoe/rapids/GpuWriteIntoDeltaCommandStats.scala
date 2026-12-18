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
import com.nvidia.spark.rapids.delta.{GpuDeltaJobStatisticsTracker, GpuSkippingEligibleDataType,
  GpuStatisticsCollection}

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{
  CreateNamedStruct, Expression, RuntimeReplaceable}
import org.apache.spark.sql.catalyst.expressions.aggregate.{
  AggregateExpression, DeclarativeAggregate}
import org.apache.spark.sql.execution.datasources.WriteTaskStats
import org.apache.spark.sql.rapids.{ColumnarWriteJobStatsTracker, ColumnarWriteTaskStatsTracker}
import org.apache.spark.sql.types.{DataType, LongType, NullType, StructField, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

private object GpuWriteIntoDeltaCommandStats {
  val unsupportedExpressionStats = "DBR Delta expression statistics are not supported on GPU"

  private case class ValidatedStatsLayout(
      statsSchema: StructType,
      statsColExpr: Expression)

  def hasExpressionStats(tracker: DeltaJobStatisticsTracker): Boolean = {
    // Use the native tracker after DBR has resolved the table metadata, including for CTAS.
    // Only inspect the outer stats struct: a data column can also be named expressionStats.
    tracker.statsColExpr.collectFirst {
      case struct: CreateNamedStruct => struct
    }.exists { struct =>
      struct.dataType.fieldNames.iterator.zip(struct.valExprs.iterator).exists {
        case (name, value) =>
          name == "expressionStats" && value.exists(_.isInstanceOf[AggregateExpression])
      }
    }
  }

  def extractStatsCollectionSchema(
      tracker: DeltaJobStatisticsTracker): Either[String, StructType] =
    validateStatsLayout(tracker).map(_.statsSchema)

  private[rapids] def extractStatsCollectionSchema(
      dataSchema: StructType,
      statsColExpr: Expression): Either[String, StructType] =
    validateStatsLayout(dataSchema, statsColExpr).map(_.statsSchema)

  private def validateStatsLayout(
      tracker: DeltaJobStatisticsTracker): Either[String, ValidatedStatsLayout] = {
    validateStatsLayout(tracker.dataCols.toStructType, tracker.statsColExpr)
  }

  private def validateStatsLayout(
      dataSchema: StructType,
      statsColExpr: Expression): Either[String, ValidatedStatsLayout] = {
    val normalizedStatsColExpr = statsColExpr.transform {
      case runtime: RuntimeReplaceable => runtime.replacement
    }
    normalizedStatsColExpr.collectFirst {
      // Only inspect the outer statistics struct. User data structs can contain fields with the
      // same names as Delta's top-level statistics fields.
      case struct: CreateNamedStruct => struct
    }.toRight("DBR Delta statistics expression has no outer struct").flatMap { outerStruct =>
      val outerFields = outerStruct.dataType.fields.toSeq.zip(outerStruct.valExprs)
      val duplicateFields = outerFields.groupBy(_._1.name).collect {
        case (name, fields) if fields.size > 1 => name
      }.toSeq.sorted
      if (duplicateFields.nonEmpty) {
        Left(s"DBR Delta statistics expression has duplicate outer fields " +
          duplicateFields.mkString(", "))
      } else {
        val fieldsByName = outerFields.map { case (field, _) => field.name -> field }.toMap
        fieldsByName.get(DeltaStatistics.NULL_COUNT) match {
          case None =>
            Left(s"DBR Delta statistics expression has no ${DeltaStatistics.NULL_COUNT} field")
          case Some(StructField(_, nullCountSchema: StructType, _, _)) =>
            projectStatsCollectionSchema(dataSchema, nullCountSchema).flatMap { statsSchema =>
              validateStatsContract(normalizedStatsColExpr, outerFields, statsSchema)
                .map(_ => ValidatedStatsLayout(statsSchema, normalizedStatsColExpr))
            }
          case Some(StructField(_, NullType, _, _)) =>
            val statsSchema = StructType(Nil)
            validateStatsContract(normalizedStatsColExpr, outerFields, statsSchema)
              .map(_ => ValidatedStatsLayout(statsSchema, normalizedStatsColExpr))
          case Some(field) =>
            Left(s"DBR Delta statistics ${DeltaStatistics.NULL_COUNT} field has unsupported " +
              s"type ${field.dataType}")
        }
      }
    }
  }

  private def validateStatsContract(
      statsColExpr: Expression,
      outerFields: Seq[(StructField, Expression)],
      statsSchema: StructType): Either[String, Unit] = {
    val requiredFields = Seq(
      DeltaStatistics.NUM_RECORDS,
      DeltaStatistics.MIN,
      DeltaStatistics.MAX,
      DeltaStatistics.NULL_COUNT)
    val fieldsByName = outerFields.map { case (field, _) => field.name -> field }.toMap
    val missingFields = requiredFields.filterNot(fieldsByName.contains)
    val actualRequiredFieldOrder =
      outerFields.map(_._1.name).filter(requiredFields.contains)
    val outerFieldOrderValidation = if (actualRequiredFieldOrder != requiredFields) {
      Left("DBR Delta statistics outer fields have unsupported order " +
        actualRequiredFieldOrder.mkString("[", ", ", "]"))
    } else {
      Right(())
    }
    val minMaxType = statsDataType(statsSchema, includeAllTypes = false)
    val nullCountType = statsDataType(statsSchema, includeAllTypes = true)
    val expectedFieldTypes = Seq(
      DeltaStatistics.NUM_RECORDS -> LongType,
      DeltaStatistics.MIN -> minMaxType,
      DeltaStatistics.MAX -> minMaxType,
      DeltaStatistics.NULL_COUNT -> nullCountType)
    val fieldTypeValidation = if (missingFields.nonEmpty) {
      Left("DBR Delta statistics expression is missing outer fields " +
        missingFields.mkString(", "))
    } else {
      expectedFieldTypes.foldLeft[Either[String, Unit]](Right(())) {
        case (result, (fieldName, expectedType)) =>
          result.flatMap { _ =>
            validateDataTypeShape(
              fieldsByName(fieldName).dataType, expectedType, Seq(fieldName))
          }
      }
    }

    val aggregatesByField = outerFields.map { case (field, expression) =>
      field.name -> expression.collect { case aggregate: AggregateExpression => aggregate }
    }
    val aggregateFieldNames = aggregatesByField.collect {
      case (fieldName, aggregates) if aggregates.nonEmpty => fieldName
    }
    val expectedAggregateOrder = requiredFields.filter(aggregateFieldNames.contains)
    val aggregateOrderValidation =
      if (aggregateFieldNames.headOption != Some(DeltaStatistics.NUM_RECORDS) ||
        aggregateFieldNames != expectedAggregateOrder) {
        Left("DBR Delta statistics aggregate-bearing outer fields have unsupported order " +
          aggregateFieldNames.mkString("[", ", ", "]"))
      } else {
        Right(())
      }

    val allAggregates = statsColExpr.collect {
      case aggregate: AggregateExpression => aggregate
    }
    val outerAggregates = aggregatesByField.flatMap(_._2)
    val aggregateLocationValidation = if (allAggregates.size != outerAggregates.size) {
      Left("DBR Delta statistics expression contains aggregates outside its outer struct")
    } else {
      Right(())
    }
    val declarativeAggregateValidation = allAggregates
      .find(aggregate => !aggregate.aggregateFunction.isInstanceOf[DeclarativeAggregate])
      .map { aggregate =>
        Left("DBR Delta statistics expression contains unsupported aggregate " +
          aggregate.aggregateFunction.getClass.getName)
      }.getOrElse(Right(()))

    val minMaxBufferTypes = statsLeafTypes(statsSchema, includeAllTypes = false)
    val nullCountBufferTypes =
      statsLeafTypes(statsSchema, includeAllTypes = true).map(_ => LongType)
    val expectedBufferTypes =
      Seq(LongType) ++ minMaxBufferTypes ++ minMaxBufferTypes ++ nullCountBufferTypes
    val bufferTypeValidation = declarativeAggregateValidation.flatMap { _ =>
      val actualBufferTypes = allAggregates.flatMap { aggregate =>
        aggregate.aggregateFunction.asInstanceOf[DeclarativeAggregate]
          .aggBufferAttributes.map(_.dataType)
      }
      if (actualBufferTypes != expectedBufferTypes) {
        Left("DBR Delta statistics aggregate buffer types do not match the GPU statistics " +
          s"layout: expected ${expectedBufferTypes.map(_.simpleString)
            .mkString("[", ", ", "]")}, found " +
          actualBufferTypes.map(_.simpleString).mkString("[", ", ", "]"))
      } else {
        Right(())
      }
    }

    for {
      _ <- outerFieldOrderValidation
      _ <- fieldTypeValidation
      _ <- aggregateOrderValidation
      _ <- aggregateLocationValidation
      _ <- bufferTypeValidation
    } yield {
      ()
    }
  }

  private def statsDataType(schema: StructType, includeAllTypes: Boolean): DataType = {
    val fields = schema.flatMap {
      case field @ StructField(_, nested: StructType, _, _) =>
        statsDataType(nested, includeAllTypes) match {
          case nestedStats: StructType => Some(field.copy(dataType = nestedStats))
          case NullType => None
          case other =>
            throw new IllegalStateException(s"Unexpected nested statistics type $other")
        }
      case field if includeAllTypes =>
        Some(field.copy(dataType = LongType))
      case field if GpuSkippingEligibleDataType(field.dataType) =>
        Some(field)
      case _ =>
        None
    }
    if (fields.nonEmpty) StructType(fields.toSeq) else NullType
  }

  private def statsLeafTypes(
      schema: StructType,
      includeAllTypes: Boolean): Seq[DataType] = {
    schema.flatMap {
      case StructField(_, nested: StructType, _, _) =>
        statsLeafTypes(nested, includeAllTypes)
      case field if includeAllTypes || GpuSkippingEligibleDataType(field.dataType) =>
        Seq(field.dataType)
      case _ =>
        Seq.empty
    }.toSeq
  }

  private def validateDataTypeShape(
      actual: DataType,
      expected: DataType,
      fieldPath: Seq[String]): Either[String, Unit] = (actual, expected) match {
    case (actualStruct: StructType, expectedStruct: StructType) =>
      if (actualStruct.fieldNames.toSeq != expectedStruct.fieldNames.toSeq) {
        Left(s"DBR Delta statistics field ${fieldPath.mkString(".")} has fields " +
          s"${actualStruct.fieldNames.mkString("[", ", ", "]")}, expected " +
          expectedStruct.fieldNames.mkString("[", ", ", "]"))
      } else {
        actualStruct.fields.zip(expectedStruct.fields)
          .foldLeft[Either[String, Unit]](Right(())) {
            case (result, (actualField, expectedField)) =>
              result.flatMap { _ =>
                validateDataTypeShape(
                  actualField.dataType, expectedField.dataType, fieldPath :+ actualField.name)
              }
          }
      }
    case _ if actual == expected =>
      Right(())
    case _ =>
      Left(s"DBR Delta statistics field ${fieldPath.mkString(".")} has type " +
        s"${actual.simpleString}, expected ${expected.simpleString}")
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
    val validatedLayout = validateStatsLayout(nativeTracker)
      .fold(reason => throw new IllegalStateException(reason), identity)
    val dataSchema = nativeTracker.dataCols.toStructType
    val explodedDataSchema = GpuStatisticsCollection.explode(dataSchema).toMap
    val batchStatsToRow = (batch: ColumnarBatch, row: InternalRow) => {
      GpuStatisticsCollection.batchStatsToRow(
        validatedLayout.statsSchema, explodedDataSchema, batch, row)
    }
    val gpuTracker = new GpuDeltaJobStatisticsTracker(
      nativeTracker.dataCols, validatedLayout.statsColExpr, batchStatsToRow)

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
