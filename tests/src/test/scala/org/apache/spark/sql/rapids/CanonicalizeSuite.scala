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

package org.apache.spark.sql.rapids

import com.nvidia.spark.rapids.{GpuBuildLeft, GpuBuildRight, GpuIn, GpuSinglePartitioning}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.catalyst.dsl.expressions._
import org.apache.spark.sql.catalyst.expressions.{Add, Alias, AttributeReference, BoundReference, Literal}
import org.apache.spark.sql.catalyst.plans.{Inner, RightOuter}
import org.apache.spark.sql.catalyst.plans.logical.Range
import org.apache.spark.sql.execution.{ProjectExec, RangeExec, SubqueryExec}
import org.apache.spark.sql.execution.exchange.{BroadcastExchangeExec, ENSURE_REQUIREMENTS}
import org.apache.spark.sql.execution.joins.HashedRelationBroadcastMode
import org.apache.spark.sql.rapids.execution.{GpuBroadcastExchangeExec, GpuDriverlessBroadcastHashJoinExec}
import org.apache.spark.sql.types.IntegerType

class CanonicalizeSuite extends AnyFunSuite {
  /* In the future, if we decide to implement the Spark 3.3 algorithm to perform canonicalization
   * this unit test should still pass. We should use the implementation made in
   * https://github.com/apache/spark/pull/37851 (SPARK-40362) as a base.
   */
  test("SPARK-40362: Commutative operator under BinaryComparison") {
    Seq(GpuEqualTo, GpuEqualNullSafe, GpuGreaterThan,
        GpuLessThan, GpuGreaterThanOrEqual, GpuLessThanOrEqual)
      .foreach( bc => {
        assert(bc(GpuAdd($"a", $"b", true)(), Literal(10))
            .semanticEquals(bc(GpuAdd($"b", $"a", true)(), Literal(10))))
      })
  }

  test("GpuIn list order") {
    val a = AttributeReference("a", IntegerType)()
    val b = AttributeReference("b", IntegerType)()
    val c = AttributeReference("c", IntegerType)()
    val left = GpuIn(a, Seq(1, 2), Seq(b, c))
    val right = GpuIn(a, Seq(2, 1), Seq(c, b))

    assert(left.semanticEquals(right))
  }

  test("driverless fallback broadcasts retain reuse across fresh expression IDs") {
    def join(buildEnd: Long): GpuDriverlessBroadcastHashJoinExec = {
      val left = RangeExec(Range(0, 10, 1, Some(1)))
      val right = RangeExec(Range(0, buildEnd, 1, Some(1)))
      val key = right.output.head
      val mode = HashedRelationBroadcastMode(Seq(
        BoundReference(0, key.dataType, key.nullable)))
      val fallback = GpuBroadcastExchangeExec(mode, right)(BroadcastExchangeExec(mode, right))
      val build = GpuShuffleExchangeExec(GpuSinglePartitioning, right,
        ENSURE_REQUIREMENTS)(GpuSinglePartitioning)
      GpuDriverlessBroadcastHashJoinExec(left.output, right.output, Inner,
        GpuBuildRight, None, left, build, fallback)
    }

    val first = join(5)
    val second = join(5)
    val savedFallback = first.fallbackBroadcast
    assert(first.left.sameResult(second.left), "left children differ")
    assert(first.right.sameResult(second.right), "right children differ")
    assert(first.fallbackBroadcast.sameResult(second.fallbackBroadcast), "fallbacks differ")
    assert(first.left.output.head.exprId != second.left.output.head.exprId)
    assert(first.sameResult(second))
    assert(first.fallbackBroadcast eq savedFallback)
    assert(SubqueryExec("first", first).sameResult(SubqueryExec("second", second)))
    val firstExchange = GpuShuffleExchangeExec(GpuSinglePartitioning, first,
      ENSURE_REQUIREMENTS)(GpuSinglePartitioning)
    val secondExchange = GpuShuffleExchangeExec(GpuSinglePartitioning, second,
      ENSURE_REQUIREMENTS)(GpuSinglePartitioning)
    assert(firstExchange.sameResult(secondExchange))
    assert(!first.sameResult(join(6)))
    assert(!first.sameResult(first.copy(fallbackBroadcast = join(6).fallbackBroadcast)))
  }

  test("driverless right outer join canonicalization preserves conditions and key ordinals") {
    def twoColumnRange(end: Long): ProjectExec = {
      val range = RangeExec(Range(0, end, 1, Some(1)))
      val id = range.output.head
      ProjectExec(Seq(id, Alias(Add(id, Literal(1L)), "next_id")()), range)
    }

    def join(): GpuDriverlessBroadcastHashJoinExec = {
      val left = twoColumnRange(5)
      val right = twoColumnRange(10)
      val leftKey = left.output.head
      val rightKey = right.output.head
      val mode = HashedRelationBroadcastMode(Seq(
        BoundReference(0, leftKey.dataType, leftKey.nullable)))
      val fallback = GpuBroadcastExchangeExec(mode, left)(BroadcastExchangeExec(mode, left))
      val build = GpuShuffleExchangeExec(GpuSinglePartitioning, left,
        ENSURE_REQUIREMENTS)(GpuSinglePartitioning)
      val condition = GpuGreaterThan(left.output(1), right.output(1))
      GpuDriverlessBroadcastHashJoinExec(Seq(leftKey), Seq(rightKey), RightOuter,
        GpuBuildLeft, Some(condition), build, right, fallback)
    }

    val first = join()
    val second = join()
    assert(first.left.output(1).exprId != second.left.output(1).exprId)
    assert(first.right.output(1).exprId != second.right.output(1).exprId)
    assert(first.sameResult(second))
    assert(first.semanticHash() == second.semanticHash())
    assert(!first.sameResult(first.copy(condition = None)))
    val otherCondition = GpuGreaterThanOrEqual(first.left.output(1), first.right.output(1))
    assert(!first.sameResult(first.copy(condition = Some(otherCondition))))

    // Change each key ordinal independently while keeping the child plans and fallback fixed.
    assert(!first.sameResult(first.copy(leftKeys = Seq(first.left.output(1)))))
    assert(!first.sameResult(first.copy(rightKeys = Seq(first.right.output(1)))))
  }
}
