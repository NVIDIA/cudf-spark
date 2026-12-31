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
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims

import org.mockito.Mockito.{doReturn, spy}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Add, Attribute, AttributeReference, Literal}
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioning, KeyedPartitioning,
  Partitioning, PartitioningCollection, SinglePartition, UnknownPartitioning}
import org.apache.spark.sql.execution.{LocalTableScanExec, SparkPlan, UnionExec}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.IntegerType

class GpuUnionExecShimSuite extends AnyFunSuite {
  private val a = AttributeReference("a", IntegerType, nullable = false)()
  private val b = AttributeReference("b", IntegerType, nullable = true)()

  private def plan(attr: Attribute, partitioning: Partitioning): SparkPlan = {
    val child = spy(LocalTableScanExec(Seq(attr), Nil, None))
    doReturn(partitioning).when(child).outputPartitioning
    child
  }

  private def check(left: Partitioning, right: Partitioning, enabled: Boolean = true): Unit = {
    val conf = new SQLConf()
    conf.setConf(SQLConf.UNION_OUTPUT_PARTITIONING, enabled)
    SQLConf.withExistingConf(conf) {
      val children = Seq(plan(a, left), plan(b, right))
      val cpu = UnionExec(children)
      assert(GpuUnionExecShim.getOutputPartitioning(children, cpu.output, conf) ==
        cpu.outputPartitioning)
    }
  }

  test("Spark 4.3 union intersects partitioning collections and remaps output attributes") {
    check(PartitioningCollection(Seq(HashPartitioning(Seq(Add(a, Literal(1))), 4),
      HashPartitioning(Seq(a), 4))), HashPartitioning(Seq(b), 4))
    check(PartitioningCollection(Seq(SinglePartition)), SinglePartition)
  }

  test("Spark 4.3 union concatenates compatible keyed partitions") {
    check(KeyedPartitioning(Seq(a), Seq(InternalRow(1), InternalRow(2))),
      KeyedPartitioning(Seq(b), Seq(InternalRow(2), InternalRow(3))))
  }

  test("Spark 4.3 union rejects every marked keyed child") {
    for (leftMarked <- Seq(false, true); rightMarked <- Seq(false, true)
        if leftMarked || rightMarked) {
      check(KeyedPartitioning(Seq(a), Seq(InternalRow(1)))
        .copy(mayContainUnknownPartitionKeys = leftMarked),
        KeyedPartitioning(Seq(b), Seq(InternalRow(1)))
          .copy(mayContainUnknownPartitionKeys = rightMarked))
    }
  }

  test("Spark 4.3 union uses concatenation when no common partitioning is available") {
    check(HashPartitioning(Seq(a), 2), HashPartitioning(Seq(b), 4))
    check(UnknownPartitioning(2), HashPartitioning(Seq(b), 2))
    check(HashPartitioning(Seq(a), 2), HashPartitioning(Seq(b), 2), enabled = false)
  }

  test("Spark 4.3 union falls back to UnknownPartitioning on duplicate child output ExprIds") {
    val conf = new SQLConf()
    conf.setConf(SQLConf.UNION_OUTPUT_PARTITIONING, true)
    SQLConf.withExistingConf(conf) {
      val left = spy(LocalTableScanExec(Seq(a, a), Nil, None))
      doReturn(HashPartitioning(Seq(a), 4)).when(left).outputPartitioning
      val b2 = AttributeReference("b2", IntegerType, nullable = true)()
      val right = spy(LocalTableScanExec(Seq(b, b2), Nil, None))
      doReturn(HashPartitioning(Seq(b), 4)).when(right).outputPartitioning
      val children = Seq(left, right)
      val unionOutput = UnionExec(children).output
      assert(GpuUnionExecShim.getOutputPartitioning(children, unionOutput, conf) ==
        UnknownPartitioning(0))
    }
  }
}
