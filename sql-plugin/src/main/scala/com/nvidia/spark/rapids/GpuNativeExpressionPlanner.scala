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

import ai.rapids.cudf.DType
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsPluginImplicits._

import org.apache.spark.sql.catalyst.expressions.{Expression, NamedExpression}
import org.apache.spark.sql.rapids.{GpuAddSubBase, GpuDecimalMultiplyBase, GpuMultiply, GpuRoundBase}
import org.apache.spark.sql.types.{DataType, DecimalType}
import org.apache.spark.sql.vectorized.ColumnarBatch

sealed trait NativeExprOp extends Serializable {
  def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector
}

case object AddSubNativeOp extends NativeExprOp {
  override def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector =
    expr match {
      case GpuCheckOverflow(addSub: GpuAddSubBase, resultType, nullOnOverflow) =>
        addSub.decimal128Eval(batch, resultType, ansi = !nullOnOverflow)
      case _ => expr.columnarEval(batch)
    }
}

case object CaseWhenNativeOp extends NativeExprOp {
  override def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector =
    expr.asInstanceOf[GpuCaseWhen].nativeEval(batch)
}

case object MultiplyNativeOp extends NativeExprOp {
  override def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector =
    expr.columnarEval(batch)
}

case object DecimalMultiplyNativeOp extends NativeExprOp {
  override def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector =
    expr.asInstanceOf[GpuDecimalMultiplyBase].longMultiply(batch)
}

case object RoundNativeOp extends NativeExprOp {
  override def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector = {
    val rnd = expr.asInstanceOf[GpuRoundBase]
    withResource(rnd.right.columnarEvalAny(batch).asInstanceOf[GpuScalar]) { scale =>
      if (!scale.isValid) {
        GpuColumnVector.fromNull(batch.numRows(), rnd.dataType)
      } else {
        withResource(rnd.left.columnarEval(batch)) { value =>
          GpuColumnVector.from(rnd.roundColumn(value, scale, native = true), rnd.dataType)
        }
      }
    }
  }
}

/**
 * Centralized registry and tree rewriter that wraps supported GPU expressions in
 * [[GpuNativeExpression]] when `spark.cudf.sql.expression.native.enabled` is true.
 */
private[rapids] object GpuNativeExpressionPlanner {
  private def validScale(dt: DataType): Boolean = dt match {
    case d: DecimalType => math.abs(d.scale.toLong) <= DType.DECIMAL128_MAX_PRECISION
    case _ => true
  }

  private def matchNativeOp(expr: GpuExpression): Option[NativeExprOp] = expr match {
    case op: GpuAddSubBase if TypeSig.gpuNumeric.isSupportedByPlugin(op.dataType) &&
        op.children.forall(c => validScale(c.dataType)) && validScale(op.dataType) =>
      Some(AddSubNativeOp)
    case _: GpuMultiply => Some(MultiplyNativeOp)
    case decMul: GpuDecimalMultiplyBase =>
      val lhsScale = DecimalUtil.asDecimalType(decMul.left.dataType).scale.toLong
      val rhsScale = DecimalUtil.asDecimalType(decMul.right.dataType).scale.toLong
      val outScale = decMul.dataType.scale.toLong
      val scaleDiff = lhsScale + rhsScale - outScale
      val maxScale = DType.DECIMAL128_MAX_PRECISION
      if (math.abs(lhsScale) <= maxScale && math.abs(rhsScale) <= maxScale &&
          math.abs(outScale) <= maxScale && scaleDiff >= 0 && scaleDiff <= maxScale) {
        Some(DecimalMultiplyNativeOp)
      } else None
    case _: GpuRoundBase => Some(RoundNativeOp)
    case _ => None
  }

  def wrapExpression(expr: Expression, conf: RapidsConf): Expression =
    if (!conf.isNativeExpressionsEnabled) expr
    else expr.transformUp {
      // Before Spark 3.4, CheckOverflow supplies the final decimal scale and ANSI policy.
      case check @ GpuCheckOverflow(GpuNativeArithmetic(op, AddSubNativeOp), dt, _)
          if dt.precision == DType.DECIMAL128_MAX_PRECISION && validScale(dt) =>
        GpuNativeArithmetic(check.copy(child = op), AddSubNativeOp)
      case c: GpuCaseWhen if !c.hasSideEffects => GpuNativeCaseWhen(c)
      case gpuExpr: GpuExpression =>
        matchNativeOp(gpuExpr).map(GpuNativeArithmetic(gpuExpr, _)).getOrElse(gpuExpr)
    }

  def wrapProjectList(exprs: List[NamedExpression], conf: RapidsConf): List[NamedExpression] =
    if (!conf.isNativeExpressionsEnabled) exprs
    else exprs.map(e => wrapExpression(e, conf).asInstanceOf[NamedExpression])
}
