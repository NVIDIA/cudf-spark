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

import com.nvidia.spark.rapids.shims.{NullIntolerantShim, ShimUnaryExpression}

import org.apache.spark.sql.rapids.GpuRoundBase
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

// Spark checks null intolerance recursively, including the wrapped expression and its children.
sealed trait GpuNativeExpression extends ShimUnaryExpression with GpuExpression {
  override def child: GpuExpression
  def op: NativeExprOp
  override def dataType: DataType = child.dataType
  override def nullable: Boolean = child.nullable
  override def foldable: Boolean = child.foldable
  override def prettyName: String = s"native_${child.prettyName}"
  override def toString: String = s"NATIVE($child)"
  override def hasSideEffects: Boolean = child match {
    case check: GpuCheckOverflow => !check.nullOnOverflow || check.hasSideEffects
    case rnd: GpuRoundBase => rnd.ansiEnabled || rnd.hasSideEffects
    case _ => child.hasSideEffects
  }
  override def disableTieredProjectCombine: Boolean = child.disableTieredProjectCombine
  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = child match {
    case _: GpuBoundReference => child.columnarEval(batch)
    case _ => op.eval(child, batch)
  }
}

case class GpuNativeArithmetic(child: GpuExpression, op: NativeExprOp)
    extends GpuNativeExpression with NullIntolerantShim

case class GpuNativeCaseWhen(child: GpuExpression) extends GpuNativeExpression {
  override def op: NativeExprOp = CaseWhenNativeOp
}
