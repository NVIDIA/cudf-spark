/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

import com.nvidia.spark.rapids.{GpuBoundReference, GpuColumnVector, GpuInSubqueryExec,
  GpuLeafExpression}
import com.nvidia.spark.rapids.Arm.withResource
import org.mockito.Mockito.when
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.sql.catalyst.expressions.{AttributeReference, ExprId}
import org.apache.spark.sql.execution.{BaseSubqueryExec, InSubqueryExec}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.{DataType, IntegerType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class InSubqueryNullabilitySuite extends AnyFunSuite {
  for (legacy <- Seq(false, true); lhsNullable <- Seq(false, true);
      rhsNullable <- Seq(false, true)) {
    test(s"scalar IN nullability: legacy=$legacy lhs=$lhsNullable rhs=$rhsNullable") {
      val conf = new SQLConf()
      conf.setConf(SQLConf.LEGACY_IN_SUBQUERY_NULLABILITY, legacy)
      SQLConf.withExistingConf(conf) {
        val plan = mock[BaseSubqueryExec]
        when(plan.output).thenReturn(Seq(AttributeReference("rhs", IntegerType, rhsNullable)()))
        val cpuChild = AttributeReference("lhs", IntegerType, lhsNullable)()
        val gpuChild = GpuBoundReference(0, IntegerType, lhsNullable)(ExprId(1), "lhs")
        val cpu = InSubqueryExec(cpuChild, plan, ExprId(0))
        val gpu = GpuInSubqueryExec(gpuChild, plan, ExprId(0), false, null, null)
        assert(gpu.nullable == cpu.nullable)
      }
    }
  }

  test("GpuInSubqueryExec toString includes child and withNewPlan resets result") {
    val plan1 = mock[BaseSubqueryExec]
    val plan2 = mock[BaseSubqueryExec]
    when(plan1.name).thenReturn("subquery#1")
    when(plan2.name).thenReturn("subquery#2")
    val gpuChild = GpuBoundReference(0, IntegerType, nullable = false)(ExprId(1), "lhs")
    val gpu = GpuInSubqueryExec(gpuChild, plan1, ExprId(0), false, null, Array[Any](1, 2))

    assert(gpu.toString == s"$gpuChild IN subquery#1")

    val updated = gpu.withNewPlan(plan2)
    assert(updated.plan eq plan2)
    val ex = intercept[IllegalArgumentException] {
      updated.columnarEval(null)
    }
    assert(ex.getMessage.contains("has not finished"))
  }

  test("GpuInSubqueryExec skips child evaluation on empty result when legacy conf is disabled") {
    case object ThrowingChild extends GpuLeafExpression {
      override def dataType: DataType = IntegerType
      override def nullable: Boolean = true
      override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
        fail("child should not be evaluated for an empty IN subquery")
      }
    }
    val plan = mock[BaseSubqueryExec]
    when(plan.output).thenReturn(Seq(AttributeReference("rhs", IntegerType, nullable = false)()))

    for ((ansi, legacyOpt) <- Seq((true, None), (false, Some(false)))) {
      val conf = new SQLConf()
      conf.setConf(SQLConf.ANSI_ENABLED, ansi)
      legacyOpt.foreach { legacy =>
        conf.setConfString(SQLConf.LEGACY_NULL_IN_EMPTY_LIST_BEHAVIOR.key, legacy.toString)
      }
      SQLConf.withExistingConf(conf) {
        val gpu = GpuInSubqueryExec(
          ThrowingChild, plan, ExprId(0), false, null, Array.empty[Any])
        val batch = new ColumnarBatch(Array.empty, 3)
        withResource(gpu.columnarEval(batch)) { res =>
          withResource(res.copyToHost()) { host =>
            assert(host.getRowCount == 3)
            for (i <- 0 until 3) {
              assert(!host.isNullAt(i) && !host.getBoolean(i))
            }
          }
        }
      }
    }
  }
}
