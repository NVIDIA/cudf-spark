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

import ai.rapids.cudf.{ColumnVector, DType}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.JSONUtils
import com.nvidia.spark.rapids.shims.GetJsonObjectShim

import org.apache.spark.sql.catalyst.expressions.{Expression, NamedExpression}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuDecimalMultiplyBase, GpuMultiply, GpuRoundBase}
import org.apache.spark.sql.rapids.catalyst.expressions.GpuEquivalentExpressions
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

case object GetJsonObjectNativeOp extends NativeExprOp {
  override def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector = {
    val get = expr.asInstanceOf[GpuGetJsonObject]
    val path = withResource(get.path.columnarEvalAny(batch).asInstanceOf[GpuScalar]) { p =>
      Option(p.getValue).map(_.toString)
    }
    withResource(get.json.columnarEval(batch)) { input =>
      path match {
        case Some(raw) =>
          closeOnExcept(JSONUtils.getJsonObject(input.getBase, raw,
            GetJsonObjectShim.allowQuotedQuestionMark))(GpuColumnVector.from(_, get.dataType))
        case None => GpuColumnVector.fromNull(batch.numRows(), get.dataType)
      }
    }
  }
}

case object MultiGetJsonObjectNativeOp extends NativeExprOp {
  override def eval(expr: GpuExpression, batch: ColumnarBatch): GpuColumnVector = {
    val get = expr.asInstanceOf[GpuMultiGetJsonObject]
    val paths = get.rawPaths.toArray
    val table = withResource(get.json.columnarEval(batch)) { input =>
      JSONUtils.getJsonObjectMultiplePaths(input.getBase, paths,
        4 * get.targetBatchSize, -1, GetJsonObjectShim.allowQuotedQuestionMark)
    }
    val struct = withResource(table) { t =>
      ColumnVector.makeStruct(batch.numRows(), paths.indices.map(i => t.getColumn(i)): _*)
    }
    closeOnExcept(struct)(GpuColumnVector.from(_, get.dataType))
  }
}

/**
 * Centralized registry and tree rewriter that wraps supported GPU expressions in
 * [[GpuNativeExpression]] when `spark.cudf.sql.expression.native.enabled` is true.
 */
private[rapids] object GpuNativeExpressionPlanner {
  private def matchNativeOp(expr: GpuExpression): Option[NativeExprOp] = expr match {
    case _: GpuNativeExpression => None
    case get: GpuGetJsonObject if get.savePathForVerify.isEmpty => Some(GetJsonObjectNativeOp)
    case _: GpuMultiGetJsonObject => Some(MultiGetJsonObjectNativeOp)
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

  // json_tuple is a generator, so it must retain generate(), split and retry semantics.
  def wrapGenerator(tuple: GpuJsonTuple, conf: RapidsConf): GpuGenerator = {
    if (!conf.isNativeExpressionsEnabled) tuple
    else {
      val literals = tuple.children.tail.map(GpuExpressionsUtils.extractGpuLit)
      if (literals.forall(_.isDefined)) {
        GpuNativeJsonTuple(tuple.children.head, literals.flatten.map(l => Option(l.value)
          .map(_.toString)))
      } else tuple
    }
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
    else {
      // Combine before native wrappers hide individual paths from tiered projection.
      val combined = if (conf.isTieredProjectEnabled && conf.isCombinedExpressionsEnabled &&
          exprs.exists(_.exists(_.isInstanceOf[GpuGetJsonObject]))) {
        GpuEquivalentExpressions.replaceMultiExpressions(exprs, SQLConf.get,
          _.isInstanceOf[GpuGetJsonObject])
      } else exprs
      combined.map(e => wrapExpression(e, conf).asInstanceOf[NamedExpression]).toList
    }
}
