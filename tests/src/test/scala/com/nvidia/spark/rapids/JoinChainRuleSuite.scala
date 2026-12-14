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

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference, ExprId, Literal}
import org.apache.spark.sql.catalyst.plans.{Inner, JoinType, LeftOuter, RightOuter}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.rapids.execution.GpuBroadcastHashJoinExec
import org.apache.spark.sql.types.IntegerType

import com.nvidia.spark.rapids.shims.ShimSparkPlan
import com.nvidia.spark.rapids.joinchain.{ChainKeySource, JoinChainRule}

/** Unit tests for the join-chain eligibility analysis and rewrite (Step 4b). */
class JoinChainRuleSuite extends AnyFunSuite {

  // Fresh expression IDs per attribute, mirroring distinct join child columns.
  private var nextId = 0
  private def attr(name: String): AttributeReference = {
    nextId += 1
    AttributeReference(name, IntegerType, nullable = true)(ExprId(nextId))
  }

  /**
   * Build an eligible chain in miniature:
   * fact scan -> inner BHJ (fact build) -> left-outer BHJ (dim 1) -> left-outer BHJ (dim 2).
   * Every side is a stub `SparkPlan` the analyzer only reads `output`/`nodeName` from; the
   * broadcast sides stand in for exchanges.
   */
  private class ChainParts(nDims: Int) {
    val factStream: SparkPlan = StubPlan("FactScan", Seq(attr("fa"), attr("fb"), attr("fc")))
    val factBuild: SparkPlan = StubPlan("FactBuild", Seq(attr("fk"), attr("fv")))
    val dimBuilds: Seq[SparkPlan] =
      (0 until nDims).map(i => StubPlan(s"DimBuild$i", Seq(attr(s"dk$i"), attr(s"dv$i"))))

    private def bhj(joinType: JoinType, left: SparkPlan, right: SparkPlan,
        keys: Seq[Attribute]): GpuBroadcastHashJoinExec = {
      new GpuBroadcastHashJoinExec(
        keys.take(1), keys.take(1), joinType, GpuBuildRight, None, left, right, false) {
        override def nodeName: String = "GpuBroadcastHashJoin"
      }
    }

    // The fact inner join: left stream keys fa, right build keys fk.
    val factJoin: GpuBroadcastHashJoinExec =
      bhj(Inner, factStream, factBuild, keys = Seq(factStream.output.head))

    // Dim links: left side is the whole lower chain; key column reuses the fact key attr.
    val dimJoins: Seq[GpuBroadcastHashJoinExec] = dimBuilds.indices.foldLeft(Seq(factJoin)) {
      (lower, i) =>
        lower :+ bhj(LeftOuter, lower.last, dimBuilds(i),
          keys = Seq(factStream.output.head))
    }
    val top: GpuBroadcastHashJoinExec = dimJoins.last
  }

  /** A plan node the analyzer can walk without touching execution machinery. */
  private case class StubPlan(override val nodeName: String,
      override val output: Seq[Attribute]) extends ShimSparkPlan {
    override def children: Seq[SparkPlan] = Seq.empty
    override protected def doExecute(): org.apache.spark.rdd.RDD[
      org.apache.spark.sql.catalyst.InternalRow] =
      throw new IllegalStateException("not executed in plan-shape tests")
  }

  test("eligible inner + left-outer chain is accepted with per-dim key sources") {
    val parts = new ChainParts(2)
    val result = JoinChainRule.analyze(parts.top)
    assert(result.isRight, s"expected an eligible chain, got ${result.left.map(_.reason)}")
    val shape = result.right.get
    assertResult(2)(shape.dimJoins.size)
    assert(shape.factJoin eq parts.factJoin)
    // Every dim key references the fact stream attribute (fa), so each resolves FactStream.
    assert(shape.dimKeySources == Seq(ChainKeySource.FactStream, ChainKeySource.FactStream))
  }

  test("single inner join is refused: no deferred dimension") {
    val parts = new ChainParts(0)
    val result = JoinChainRule.analyze(parts.factJoin)
    assert(result.left.exists(_.reason.contains("no dimension links")))
  }

  test("conditional fact join is refused with the condition reason") {
    val parts = new ChainParts(1)
    val conditional = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.factBuild.output.head), Inner,
      GpuBuildRight, Some(Literal(true)), parts.factStream, parts.factBuild, false) {
      override def nodeName: String = "GpuBroadcastHashJoin"
    }
    val dim = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.dimBuilds.head.output.head), LeftOuter,
      GpuBuildRight, None, conditional, parts.dimBuilds.head, false) {
      override def nodeName: String = "GpuBroadcastHashJoin"
    }
    val result = JoinChainRule.analyze(dim)
    assert(result.left.exists(_.reason.contains("condition")))
  }

  test("non-inner fact join is refused") {
    val parts = new ChainParts(1)
    val rightOuterFact = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.factBuild.output.head), RightOuter,
      GpuBuildRight, None, parts.factStream, parts.factBuild, false) {
      override def nodeName: String = "GpuBroadcastHashJoin"
    }
    val dim = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.dimBuilds.head.output.head), LeftOuter,
      GpuBuildRight, None, rightOuterFact, parts.dimBuilds.head, false) {
      override def nodeName: String = "GpuBroadcastHashJoin"
    }
    val result = JoinChainRule.analyze(dim)
    assert(result.left.exists(_.reason.contains("fact inner join")))
  }

  test("top node that is not a broadcast hash join is refused") {
    val parts = new ChainParts(1)
    val result = JoinChainRule.analyze(parts.factStream)
    assert(result.left.exists(_.reason.contains("not a broadcast hash join")))
  }

  test("rewrite produces a chain exec with the replaced stack's children") {
    val parts = new ChainParts(2)
    val exec = JoinChainRule.rewrite(parts.top)
    assert(exec.isRight)
    val chain = exec.right.get
    assertResult(3)(chain.children.size) // fact child + 2 dim build children
    assert(chain.children.head eq parts.factStream)
    assert(chain.children(1) eq parts.dimBuilds(0))
    assert(chain.children(2) eq parts.dimBuilds(1))
  }

  test("refusal keeps the stock plan untouched (flag-on fallback)") {
    val parts = new ChainParts(1)
    val conditional = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.factBuild.output.head), Inner,
      GpuBuildRight, Some(Literal(true)), parts.factStream, parts.factBuild, false) {
      override def nodeName: String = "GpuBroadcastHashJoin"
    }
    val dim = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.dimBuilds.head.output.head), LeftOuter,
      GpuBuildRight, None, conditional, parts.dimBuilds.head, false) {
      override def nodeName: String = "GpuBroadcastHashJoin"
    }
    val applied = JoinChainRule.apply(dim)
    assert(applied eq dim, "an ineligible chain must fall back to the stock plan unchanged")
  }
}
