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
{"spark":["430"],"carryForward":"sameMinor"}
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims

import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.jni.Histogram.PercentileInterpolation

import org.apache.spark.sql.SaveMode
import org.apache.spark.sql.catalyst.expressions.{Ceil, CsvToStructs, Expression, Floor,
  FormatNumber, GetJsonObject, JsonToStructs, NamedLambdaVariable, RegExpExtract,
  RegExpExtractAll, RegExpReplace, StringTranslate, StructsToCsv, SubstringIndex}
import org.apache.spark.sql.catalyst.plans.physical.{Partitioning, PartitioningCollection}
import org.apache.spark.sql.execution.{FileSourceScanExec, SparkPlan}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuAnsiCeil, GpuAnsiFloor, SubstringIndexMeta}
import org.apache.spark.sql.rapids.shims.InnerJoinPartitioningShim
import org.apache.spark.sql.types.DoubleType
import org.apache.spark.unsafe.types.UTF8String

object SparkShimImpl extends Spark420PlusShims {
  // SPARK-57577 reclassifies an out-of-range decimal's rounding error as overflow.
  override def timestampSecondsOverflowPrecedesRounding: Boolean = true

  // SPARK-56877: independently computed join inputs must share keyed metadata references.
  override def createInnerJoinPartitioning(
      partitionings: Seq[Partitioning]): PartitioningCollection =
    InnerJoinPartitioningShim.create(partitionings)

  // SPARK-56558: IF NOT EXISTS must still protect a nonempty location when the table is absent.
  override def isCtasRootPathCheckRequired(saveMode: SaveMode): Boolean =
    saveMode == SaveMode.ErrorIfExists || saveMode == SaveMode.Ignore

  override def getExprs: Map[Class[_ <: Expression], ExprRule[_ <: Expression]] = {
    val checks = ExprChecks.unaryProjectInputMatchesOutput(
      TypeSig.DOUBLE + TypeSig.LONG + TypeSig.DECIMAL_128,
      TypeSig.DOUBLE + TypeSig.LONG + TypeSig.DECIMAL_128)
    val rounding: Map[Class[_ <: Expression], ExprRule[_ <: Expression]] = Seq(
      GpuOverrides.expr[Floor]("Floor of a number", checks,
        (floor, conf, p, r) => new FloorRuleMeta(floor, conf, p, r) {
          override def convertToGpu(child: Expression): GpuExpression =
            if (floor.failOnError && floor.child.dataType == DoubleType) {
              GpuAnsiFloor(child)(floor.origin)
            } else {
              super.convertToGpu(child)
            }
        }),
      GpuOverrides.expr[Ceil]("Ceiling of a number", checks,
        (ceil, conf, p, r) => new CeilRuleMeta(ceil, conf, p, r) {
          override def convertToGpu(child: Expression): GpuExpression =
            if (ceil.failOnError && ceil.child.dataType == DoubleType) {
              GpuAnsiCeil(child)(ceil.origin)
            } else {
              super.convertToGpu(child)
            }
        })
    ).map(rule => (rule.getClassFor.asSubclass(classOf[Expression]), rule)).toMap
    val substringIndex = GpuOverrides.expr[SubstringIndex](
      "substring_index operator",
      ExprChecks.projectOnly(TypeSig.STRING, TypeSig.STRING,
        Seq(ParamCheck("str", TypeSig.STRING, TypeSig.STRING),
          ParamCheck("delim", TypeSig.lit(TypeEnum.STRING), TypeSig.STRING),
          ParamCheck("count", TypeSig.lit(TypeEnum.INT), TypeSig.INT))),
      (substring, conf, parent, rule) => new SubstringIndexMeta(substring, conf, parent, rule) {
        override def convertToGpu(
            column: Expression,
            delimiter: Expression,
            count: Expression): GpuExpression = (count, delimiter) match {
          // SPARK-58443: Spark cannot contain 2^31 delimiters in one UTF8String. Do not
          // pass this count to the native implementation, which overflows when negating it.
          case (GpuLiteral(Int.MinValue, _), GpuLiteral(value: UTF8String, _))
              if value.numBytes() > 0 =>
            // AttributeReference is bound later and need not be a GpuExpression.
            // A same-type GPU cast preserves the complete string and its null mask.
            GpuCast(column, column.dataType)()
          case _ => super.convertToGpu(column, delimiter, count)
        }
      })
    (super.getExprs ++ rounding).updated(classOf[SubstringIndex], substringIndex)
  }

  override def getExecs: Map[Class[_ <: SparkPlan], ExecRule[_ <: SparkPlan]] = {
    val fileScan = GpuOverrides.exec[FileSourceScanExec](
      "Reading data from files, often from Hive tables",
      ExecChecks(
        (TypeSig.commonCudfTypes + TypeSig.NULL + TypeSig.STRUCT + TypeSig.MAP +
          TypeSig.ARRAY + TypeSig.DECIMAL_128 + TypeSig.BINARY +
          GpuTypeShims.additionalCommonOperatorSupportedTypes).nested(),
        TypeSig.all),
      (scan, conf, parent, rule) => new FileSourceScanExecMeta(scan, conf, parent, rule) {
        override def tagPlanForGpu(): Unit = {
          super.tagPlanForGpu()
          // Archive entry iteration belongs to Spark's V1 readers, not the GPU file readers.
          if (SQLConf.get.getConf(SQLConf.ARCHIVE_FORMAT_READER_ENABLED)) {
            willNotWorkOnGpu("Archive file reads are not supported on the GPU")
          }
          if (scan.useSingleTaskExecution) {
            willNotWorkOnGpu("Single-task file scan execution is not supported on the GPU")
          }
        }
      })
    super.getExecs.updated(classOf[FileSourceScanExec], fileScan)
  }

  override protected def isBridgeCloneSafeStatefulExpression(expr: Expression): Boolean =
    expr match {
      case _: CsvToStructs | _: FormatNumber | _: GetJsonObject | _: JsonToStructs |
          _: RegExpExtract | _: RegExpExtractAll | _: RegExpReplace | _: StringTranslate |
          _: StructsToCsv => true
      case _ => super.isBridgeCloneSafeStatefulExpression(expr)
    }

  override def canonicalizeArraySortComparator(expr: Expression): Expression = {
    // Spark 4.3+ stores mutable evaluator state in NamedLambdaVariable's case-class value field.
    // Replace it with the stateless attribute before comparing comparator trees.
    expr.transformUp {
      case variable: NamedLambdaVariable => variable.toAttribute
    }.canonicalized
  }

  // SPARK-57982 changed exact percentile to scale the delta between adjacent endpoints.
  override def exactPercentileInterpolation: PercentileInterpolation =
    PercentileInterpolation.ENDPOINT_DELTA
}
