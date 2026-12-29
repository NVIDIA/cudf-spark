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
package org.apache.spark.sql.rapids

import ai.rapids.cudf.{ColumnVector, DType, UnaryOp}
import com.nvidia.spark.rapids.{FloatUtils, GpuColumnVector}
import com.nvidia.spark.rapids.Arm.withResource

import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.catalyst.trees.{CurrentOrigin, Origin}
import org.apache.spark.sql.rapids.shims.{OriginContextShim, RapidsErrorUtils}
import org.apache.spark.sql.types.{DataType, DoubleType, LongType}

/** Spark 4.3 checks floating-point floor/ceil overflow when the expression has ANSI enabled. */
abstract class GpuAnsiFloorCeil(name: String) extends CudfUnaryMathExpression(name) {
  override def dataType: DataType = LongType
  override def outputTypeOverride: DType = DType.INT64
  override def hasSideEffects: Boolean = true
  override def otherCopyArgs: Seq[AnyRef] = origin :: Nil

  override def doColumnar(input: GpuColumnVector): ColumnVector = {
    // MathUtils.doubleToLong accepts NaN as zero; a generic ANSI cast would reject it.
    withResource(FloatUtils.nanToZero(input.getBase)) { values =>
      withResource(values.min()) { min =>
        withResource(values.max()) { max =>
          // At the long boundaries double spacing exceeds one, so rounding cannot move an
          // in-range double out of range. Long.MaxValue.toDouble is 2^63 and is excluded.
          if ((min.isValid && min.getDouble < Long.MinValue.toDouble) ||
              (max.isValid && max.getDouble >= Long.MaxValue.toDouble)) {
            throw RapidsErrorUtils.arithmeticOverflowError(
              "long overflow", "", OriginContextShim.queryContext(origin))
          }
        }
      }
      super.doColumnar(GpuColumnVector.from(values, DoubleType))
    }
  }
}

case class GpuAnsiFloor(child: Expression)(
    override val origin: Origin = CurrentOrigin.get) extends GpuAnsiFloorCeil("FLOOR") {
  override def unaryOp: UnaryOp = UnaryOp.FLOOR
}

case class GpuAnsiCeil(child: Expression)(
    override val origin: Origin = CurrentOrigin.get) extends GpuAnsiFloorCeil("CEIL") {
  override def unaryOp: UnaryOp = UnaryOp.CEIL
}
