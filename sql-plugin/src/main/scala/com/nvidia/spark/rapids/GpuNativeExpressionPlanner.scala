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
import org.apache.spark.sql.rapids.{GpuDecimalMultiplyBase, GpuMultiply, GpuRoundBase}
import org.apache.spark.sql.vectorized.ColumnarBatch

sealed trait NativeExprOp extends Serializable {
  def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector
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
  private def matchNativeOp(expr: GpuExpression): Option[NativeExprOp] = expr match {
    case _: GpuNativeExpression => None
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
      case n: GpuNativeExpression => n
      case gpuExpr: GpuExpression =>
        matchNativeOp(gpuExpr).map(GpuNativeExpression(gpuExpr, _)).getOrElse(gpuExpr)
    }

  def wrapProjectList(exprs: List[NamedExpression], conf: RapidsConf): List[NamedExpression] =
    if (!conf.isNativeExpressionsEnabled) exprs
    else exprs.map(e => wrapExpression(e, conf).asInstanceOf[NamedExpression])
}
