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

import ai.rapids.cudf.{ColumnVector, DType, Scalar}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.{Arithmetic, ExceptionWithRowIndex, RoundMode}
import com.nvidia.spark.rapids.shims.{DecimalMultiply128, ShimUnaryExpression}

import org.apache.spark.sql.catalyst.expressions.{Expression, NamedExpression}
import org.apache.spark.sql.rapids.{GpuBRound, GpuDecimalMultiplyBase, GpuMultiply, GpuRound, GpuRoundBase}
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch

sealed trait NativeExprOp extends Serializable {
  def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector
}

case object MultiplyNativeOp extends NativeExprOp {
  override def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector =
    expr.columnarEval(batch)
}

case object DecimalMultiplyNativeOp extends NativeExprOp {
  private def widenToDec128(cv: ColumnVector): ColumnVector =
    if (cv.getType.getTypeId == DType.DTypeEnum.DECIMAL128) cv.incRefCount()
    else cv.castTo(DType.create(DType.DTypeEnum.DECIMAL128, cv.getType.getScale))

  override def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector = {
    val decMul = expr.asInstanceOf[GpuDecimalMultiplyBase]
    val (outType, failOnError) = (decMul.dataType, decMul.failOnError)
    val castLhs = withResource(decMul.left.columnarEval(batch))(l => widenToDec128(l.getBase))
    val retTab = withResource(castLhs) { lhs128 =>
      val castRhs = withResource(decMul.right.columnarEval(batch))(r => widenToDec128(r.getBase))
      withResource(castRhs)(rhs128 => DecimalMultiply128(lhs128, rhs128, -outType.scale))
    }
    val retCol = withResource(retTab) { tab =>
      val prod128 = tab.getColumn(1)
      if (failOnError) {
        withResource(tab.getColumn(0).any()) { anyOvf =>
          if (anyOvf.isValid && anyOvf.getBoolean) {
            throw new ArithmeticException(GpuCast.INVALID_INPUT_MESSAGE)
          }
        }
        prod128.incRefCount()
      } else {
        withResource(Scalar.fromNull(prod128.getType))(n => tab.getColumn(0).ifElse(n, prod128))
      }
    }
    val finalCol = if (outType.precision < DType.DECIMAL128_MAX_PRECISION) {
      withResource(retCol) { col128 =>
        GpuCast.doCast(col128, DecimalType(DType.DECIMAL128_MAX_PRECISION, outType.scale),
          outType, CastOptions.getArithmeticCastOptions(failOnError))
      }
    } else retCol
    GpuColumnVector.from(finalCol, outType)
  }
}

final case class RoundNativeOp(roundMode: RoundMode) extends NativeExprOp {
  private def roundAnsi(lhs: ColumnVector, scale: Int, ansi: Boolean): ColumnVector = try {
    Arithmetic.round(lhs, scale, roundMode, ansi)
  } catch {
    case rowEx: ExceptionWithRowIndex =>
      val badVal = ColumnViewUtils.getElementStringFromColumnView(lhs, rowEx.getRowIndex)
      throw new ArithmeticException(
        s"Rounding $badVal to scale $scale with mode $roundMode caused overflow in ANSI mode")
  }

  override def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector = {
    val rnd = expr.asInstanceOf[GpuRoundBase]
    val (outType, ansi) = (rnd.dataType, rnd.ansiEnabled)
    withResource(rnd.left.columnarEval(batch)) { lhsVec =>
      withResource(rnd.right.columnarEvalAny(batch).asInstanceOf[GpuScalar]) { scaleSc =>
        if (!scaleSc.isValid) {
          GpuColumnVector.fromNull(batch.numRows(), outType)
        } else {
          val (lhs, scale) = (lhsVec.getBase, scaleSc.getValue.asInstanceOf[Int])
          val rawCol = rnd.left.dataType match {
            case dt: DecimalType =>
              val targetType = DecimalUtil.createCudfDecimal(outType.asInstanceOf[DecimalType])
              val rounded = if (scale < dt.scale) roundAnsi(lhs, scale, ansi) else lhs.incRefCount()
              withResource(rounded) { r =>
                if (r.getType.equals(targetType)) r.incRefCount() else r.castTo(targetType)
              }
            case ByteType | ShortType | IntegerType | LongType =>
              val isAnsiLong19 = -scale == 19 && lhs.getType == DType.INT64 && ansi
              if (-scale >= lhs.getType.getPrecisionForInt && !isAnsiLong19) {
                rnd.doColumnar(lhsVec, scaleSc)
              } else {
                roundAnsi(lhs, scale, ansi)
              }
            case dt @ (FloatType | DoubleType) =>
              val maxDigits = if (dt == FloatType) 39 else 309
              val zeroFn = () => if (dt == FloatType) Scalar.fromFloat(0.0f)
              else Scalar.fromDouble(0.0)
              if (-scale >= maxDigits) rnd.doColumnar(lhsVec, scaleSc)
              else if (scale >= maxDigits) withResource(zeroFn())(lhs.add)
              else withResource(roundAnsi(lhs, scale, ansi))(r => withResource(zeroFn())(r.add))
            case _ =>
              rnd.doColumnar(lhsVec, scaleSc)
          }
          GpuColumnVector.from(rawCol, outType)
        }
      }
    }
  }
}

case class GpuNativeExpression(child: GpuExpression, op: NativeExprOp)
    extends ShimUnaryExpression with GpuExpression {
  override def dataType: DataType = child.dataType
  override def nullable: Boolean = child.nullable
  override def foldable: Boolean = child.foldable
  override def prettyName: String = s"native_${child.prettyName}"
  override def toString: String = s"NATIVE($child)"
  override def hasSideEffects: Boolean = child match {
    case rnd: GpuRoundBase => rnd.ansiEnabled || rnd.hasSideEffects
    case _ => child.hasSideEffects
  }
  override def disableTieredProjectCombine: Boolean = true
  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = child match {
    case _: GpuBoundReference => child.columnarEval(batch)
    case _ => op.eval(child, batch)
  }
}

/**
 * Centralized registry and tree rewriter that wraps supported GPU expressions in
 * [[GpuNativeExpression]] when `spark.cudf.sql.expression.native.enabled` is true, without
 * modifying individual expression implementations.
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
    case _: GpuRound => Some(RoundNativeOp(RoundMode.HALF_UP))
    case _: GpuBRound => Some(RoundNativeOp(RoundMode.HALF_EVEN))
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
