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

import org.apache.spark.sql.catalyst.expressions.ExprId
import org.apache.spark.sql.rapids.GpuSlice
import org.apache.spark.sql.types.{ArrayType, DataType, IntegerType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * GpuSlice reports side effects so that GpuIf and GpuCaseWhen do not evaluate it on rows their
 * predicate never selects. Only literal bounds that are known to pass the zero-start and
 * negative-length checks may skip that, so these tests pin exactly where the line is drawn.
 */
class GpuSliceSideEffectsSuite extends GpuUnitTests {
  private val arrayType = ArrayType(IntegerType, containsNull = true)
  private val list = GpuBoundReference(0, arrayType, nullable = true)(ExprId(0), "a")
  private val startCol = GpuBoundReference(1, IntegerType, nullable = true)(ExprId(1), "b")
  private val lengthCol = GpuBoundReference(2, IntegerType, nullable = true)(ExprId(2), "c")

  private case class SideEffectArray() extends GpuLeafExpression {
    override def hasSideEffects: Boolean = true
    override def dataType: DataType = arrayType
    override def nullable: Boolean = true
    override def columnarEval(batch: ColumnarBatch): GpuColumnVector =
      throw new UnsupportedOperationException("test-only expression")
  }

  private def int(v: Int): GpuLiteral = GpuLiteral(v, IntegerType)

  test("literal bounds known to pass the checks have no side effects") {
    assert(!GpuSlice(list, int(1), int(5)).hasSideEffects)
    assert(!GpuSlice(list, int(-1), int(0)).hasSideEffects)
  }

  test("literal bounds that fail a check have side effects") {
    assert(GpuSlice(list, int(0), int(5)).hasSideEffects)
    assert(GpuSlice(list, int(1), int(-1)).hasSideEffects)
  }

  test("non-literal bounds have side effects") {
    assert(GpuSlice(list, startCol, int(5)).hasSideEffects)
    assert(GpuSlice(list, int(1), lengthCol).hasSideEffects)
    assert(GpuSlice(list, startCol, lengthCol).hasSideEffects)
  }

  test("a side-effecting child is reported even with safe literal bounds") {
    assert(GpuSlice(SideEffectArray(), int(1), int(5)).hasSideEffects)
  }
}
