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

package com.nvidia.spark.rapids

import java.time.DateTimeException

import ai.rapids.cudf.CudfEvaluationException
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.shims.SparkShimImpl

import org.apache.spark.sql.catalyst.expressions.{Attribute, BindReferences, Expression,
  UnsafeProjection, UserDefinedExpression}
import org.apache.spark.sql.execution.ExecSubqueryExpression
import org.apache.spark.sql.rapids.{GpuAbs, GpuAnsi, GpuAstJitArithmetic, GpuUnaryMinus}
import org.apache.spark.sql.types.{StructField, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

private[rapids] object GpuCheckedProject {
  private def hasCheckedArithmetic(expr: Expression): Boolean = expr.exists {
    case op: GpuAstJitArithmetic =>
      GpuAnsi.needBasicOpOverflowCheck(op.dataType) && op.hasSideEffects
    case op: GpuUnaryMinus => op.failOnError && GpuAnsi.needBasicOpOverflowCheck(op.dataType)
    case op: GpuAbs => op.failOnError && GpuAnsi.needBasicOpOverflowCheck(op.dataType)
    case _ => false
  }

  private def safeToRepeat(expr: Expression): Boolean =
    expr.deterministic && GpuRowToColumnConverter.supportsType(expr.dataType) && !expr.exists {
      case _: GpuExpression | _: UserDefinedExpression | _: ExecSubqueryExpression => true
      case e => SparkShimImpl.isExpressionStateful(e)
    }

  def canUseJit(outputs: Seq[Expression], cpu: Option[Seq[Expression]]): Boolean =
    !outputs.exists(hasCheckedArithmetic) || cpu.exists(_.forall(safeToRepeat))

  def apply(
      bound: GpuTieredProject,
      cpu: Option[Seq[Expression]],
      input: Seq[Attribute]): GpuTieredProject = {
    val checked = bound.exprTiers.exists(_.exists { output =>
      GpuAstJitExpression.extractTopLevel(output).exists(jit => hasCheckedArithmetic(jit.child))
    })
    cpu match {
      case Some(exprs) if checked =>
        val boundCpu = exprs.map(e => BindReferences.bindReference[Expression](e, input))
        new GpuCheckedProject(bound.exprTiers, boundCpu)
      case _ => bound
    }
  }
}

// cuDF orders errors within a program. Spark can evaluate a common subexpression or
// another output first, including a regular GPU expression in an earlier tier.
private[rapids] final class GpuCheckedProject(
    tiers: Seq[Seq[GpuExpression]],
    expressions: Seq[Expression]) extends GpuTieredProject(tiers) {
  private def hasRegularChecks: Boolean = tiers.exists(_.exists { output =>
    output.hasSideEffects && GpuAstJitExpression.extractTopLevel(output).isEmpty
  })

  override def project(batch: ColumnarBatch): ColumnarBatch = {
    try {
      super.project(batch)
    } catch {
      case e: CudfEvaluationException
          if e.getErrorCode == CudfEvaluationException.ARITHMETIC_OVERFLOW =>
        evaluateOnCpu(batch)
      // A regular DIV or CAST in an earlier tier can fail before JIT runs.
      case _: ArithmeticException | _: NumberFormatException | _: DateTimeException
          if hasRegularChecks =>
        evaluateOnCpu(batch)
    }
  }

  // Catalyst can skip a throwing right operand after a null left operand. If the
  // whole batch succeeds, return its results without running the GPU project again.
  private def evaluateOnCpu(batch: ColumnarBatch): ColumnarBatch = {
    val project = UnsafeProjection.create(expressions)
    val schema = StructType(expressions.map(e => StructField("", e.dataType, e.nullable)))
    val converter = new GpuRowToColumnConverter(schema)
    val columns = GpuColumnVector.extractColumns(batch).safeMap(_.copyToHost())
    withResource(new ColumnarBatch(columns.toArray, batch.numRows())) { host =>
      withResource(new GpuColumnVector.GpuColumnarBatchBuilder(schema, batch.numRows())) { out =>
        val rows = host.rowIterator()
        while (rows.hasNext) {
          converter.convert(project(rows.next()), out)
        }
        out.build(batch.numRows())
      }
    }
  }
}
