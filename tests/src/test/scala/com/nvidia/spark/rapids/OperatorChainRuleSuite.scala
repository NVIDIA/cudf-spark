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
import org.apache.spark.sql.rapids.execution.{GpuBroadcastExchangeExec,
  GpuBroadcastHashJoinExec, OperatorChainExec}
import org.apache.spark.sql.types.IntegerType

import com.nvidia.spark.rapids.chain.{AxisKind, ChainKeySource, LinkInput, OperatorChainRule,
  OperatorChainState, OperatorKind, OperatorLink, ReshapeSemantics, SpineMap}
import com.nvidia.spark.rapids.shims.ShimSparkPlan

/** Unit tests for the operator-chain eligibility analysis, rewrite, and carrier. */
class OperatorChainRuleSuite extends AnyFunSuite {

  // Fresh expression IDs per attribute, mirroring distinct join child columns.
  private var nextId = 0
  private def attr(name: String): AttributeReference = {
    nextId += 1
    AttributeReference(name, IntegerType, nullable = true)(ExprId(nextId))
  }

  /** A plan node the analyzer can walk without touching execution machinery. */
  private case class StubPlan(override val nodeName: String,
      override val output: Seq[Attribute]) extends ShimSparkPlan {
    override def children: Seq[SparkPlan] = Seq.empty
    override protected def doExecute(): org.apache.spark.rdd.RDD[
      org.apache.spark.sql.catalyst.InternalRow] =
      throw new IllegalStateException("not executed in plan-shape tests")
  }

  /** A unary node wrapping `child`, so apply/rewrite tests survive `makeCopy`. */
  private case class UnaryStub(override val nodeName: String, child: SparkPlan)
      extends ShimSparkPlan {
    override val output: Seq[Attribute] = child.output
    override def children: Seq[SparkPlan] = Seq(child)
    override protected def doExecute(): org.apache.spark.rdd.RDD[
      org.apache.spark.sql.catalyst.InternalRow] =
      throw new IllegalStateException("not executed in plan-shape tests")
    override def withNewChildrenInternal(
        newChildren: IndexedSeq[SparkPlan]): SparkPlan = copy(nodeName, newChildren.head)
  }

  /**
   * A `GpuBroadcastExchangeExec` standing in for a real exchange (the eligibility check
   * matches it by type only; the tests never execute it), built the way
   * NonAqeBroadcastReuseFixupSuite builds its plan-shape exchanges.
   */
  private def exchangeStub(output: Seq[Attribute]): GpuBroadcastExchangeExec = {
    val child = StubPlan("ExchangeChild", output)
    val mode = org.apache.spark.sql.execution.joins.HashedRelationBroadcastMode(
      output.map(a => a))
    val cpu = org.apache.spark.sql.execution.exchange.BroadcastExchangeExec(mode, child)
    GpuBroadcastExchangeExec(mode, child)(cpu)
  }

  /**
   * Build an eligible chain in miniature. Every side is a stub `SparkPlan` the analyzer
   * only reads `output`/`nodeName` from; the build sides are real broadcast-exchange nodes
   * over stub children, matching the eligibility gate (build side IS the exchange).
   */
  private class ChainParts(
      nDims: Int,
      factJoinType: JoinType = Inner,
      dimJoinType: JoinType = LeftOuter) {
    val factStream: SparkPlan = StubPlan("FactScan", Seq(attr("fa"), attr("fb"), attr("fc")))
    val factBuild: GpuBroadcastExchangeExec = exchangeStub(Seq(attr("fk"), attr("fv")))
    val dimBuilds: Seq[GpuBroadcastExchangeExec] =
      (0 until nDims).map(i => exchangeStub(Seq(attr(s"dk$i"), attr(s"dv$i"))))

    private def bhj(joinType: JoinType, left: SparkPlan, right: SparkPlan,
        leftKeys: Seq[Attribute], rightKeys: Seq[Attribute]): GpuBroadcastHashJoinExec = {
      new GpuBroadcastHashJoinExec(
        leftKeys, rightKeys, joinType, GpuBuildRight, None, left, right, false) {
        override def nodeName: String = "GpuBroadcastHashJoin"
      }
    }

    // The opening link: left stream keys fa, right build keys fk (distinct attrs).
    val factJoin: GpuBroadcastHashJoinExec =
      bhj(factJoinType, factStream, factBuild,
        leftKeys = Seq(factStream.output.head),
        rightKeys = Seq(factBuild.output.head))

    // Dim links: left side is the lower chain; probe key reuses the fact stream attr.
    val dimJoins: Seq[GpuBroadcastHashJoinExec] = dimBuilds.indices.foldLeft(Seq(factJoin)) {
      (lower, i) =>
        lower :+ bhj(dimJoinType, lower.last, dimBuilds(i),
          leftKeys = Seq(factStream.output.head),
          rightKeys = Seq(dimBuilds(i).output.head))
    }
    val top: GpuBroadcastHashJoinExec = dimJoins.last
  }

  test("eligible inner + left-outer chain is accepted with FactStream key sources") {
    val parts = new ChainParts(2)
    val result = OperatorChainRule.analyze(parts.top)
    assert(result.isRight, s"expected an eligible chain, got ${result.left.map(_.reason)}")
    val shape = result.right.get
    assertResult(2)(shape.links.size - 1)
    assert(shape.links.head.kind == OperatorKind.JoinOp)
    // Every dim key references the fact stream attribute (fa), so each resolves FactStream.
    // The packed sequence aligns with links: the fact entry first.
    assert(shape.keySources ==
      Seq(ChainKeySource.FactStream, ChainKeySource.FactStream,
        ChainKeySource.FactStream))
    // Links arrive in spine order: the opening fact link first, then dims bottom-up.
    // dimJoins(0) IS the fact join (the foldLeft seed), so dims start at index 1.
    assert(shape.links(0).node eq parts.factJoin)
    assert(shape.links(1).node eq parts.dimJoins(1))
    assert(shape.links(2).node eq parts.dimJoins(2))
  }

  test("pure left-outer chain is accepted with an identity fact axis") {
    val parts = new ChainParts(2, factJoinType = LeftOuter)
    val result = OperatorChainRule.analyze(parts.top)
    assert(result.isRight, s"expected a pure LO chain, got ${result.left.map(_.reason)}")
    val shape = result.right.get
    assertResult(3)(shape.links.size)
    assert(shape.links.forall(_.reshape == ReshapeSemantics.Preserving1to1))
  }

  test("single inner join is refused: no deferred dimension") {
    val parts = new ChainParts(0)
    val result = OperatorChainRule.analyze(parts.factJoin)
    assert(result.left.exists(_.reason.contains("no dimension links")))
  }

  test("conditional link is refused with the condition reason") {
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
    val result = OperatorChainRule.analyze(dim)
    assert(result.left.exists(_.reason.contains("condition")))
  }

  test("right-outer opening link is refused") {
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
    val result = OperatorChainRule.analyze(dim)
    assert(result.left.exists(_.reason.contains("fact inner join")))
  }

  test("dim keys referencing the fact build are refused (FactStream-only probe gate)") {
    val parts = new ChainParts(1)
    // A dim whose probe key references the opening link's build side (fk) instead of the
    // stream.
    val dim = new GpuBroadcastHashJoinExec(
      Seq(parts.factBuild.output.head), Seq(parts.dimBuilds.head.output.head), LeftOuter,
      GpuBuildRight, None, parts.factJoin, parts.dimBuilds.head, false) {
      override def nodeName: String = "GpuBroadcastHashJoin"
    }
    val result = OperatorChainRule.analyze(dim)
    assert(result.left.exists(_.reason.contains("probe keys span")))
  }

  test("dim keys referencing another dim's build are refused (FactStream-only probe gate)") {
    val parts = new ChainParts(2)
    // Dim 1 probes on dim 0's build output (dk0) — the native seam refuses this.
    val lower = parts.dimJoins.head
    val dim1 = new GpuBroadcastHashJoinExec(
      Seq(parts.dimBuilds.head.output.head), Seq(parts.dimBuilds(1).output.head), LeftOuter,
      GpuBuildRight, None, lower, parts.dimBuilds(1), false) {
      override def nodeName: String = "GpuBroadcastHashJoin"
    }
    val result = OperatorChainRule.analyze(dim1)
    assert(result.left.exists(_.reason.contains("probe keys span")))
  }

  test("build side that is not the broadcast exchange is refused") {
    val parts = new ChainParts(1)
    // The dim's build child is a plain stub — any intervening operator between the link and
    // its exchange; the rule must refuse the link (and with it the chain).
    val dim = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.dimBuilds.head.output.head), LeftOuter,
      GpuBuildRight, None, parts.factJoin, StubPlan("Intervening", Seq(attr("dx"))), false) {
      override def nodeName: String = "GpuBroadcastHashJoin"
    }
    val result = OperatorChainRule.analyze(dim)
    assert(result.left.exists(_.reason.contains("build side is not the broadcast exchange")))
  }

  test("non-adaptive wrapper keeps the stock subtree (AQE guard is type-based)") {
    val parts = new ChainParts(1)
    // A wrapper whose child the rewrite CONSUMED would be re-parented onto the chain exec
    // (transformDown rebuilds unary nodes), so use an INELIGIBLE chain under the wrapper:
    // a lone inner join is refused and the wrapper must keep its stock child untouched.
    val inner = UnaryStub("AdaptiveSparkPlanExec-stub", parts.factJoin)
    assert(OperatorChainRule.apply(inner) eq inner,
      "a wrapper over an ineligible subtree stays the stock plan")
  }

  test("apply rewrites an eligible chain and keeps an ineligible stock subtree") {
    val parts = new ChainParts(1)
    val applied = OperatorChainRule.apply(parts.top)
    assert(applied.isInstanceOf[OperatorChainExec],
      "an eligible chain must be rewritten to the chain exec")
    assert(applied.asInstanceOf[OperatorChainExec].children.head eq parts.factStream,
      "the rewritten chain keeps the streamed spine child")
    val refused = new ChainParts(1)
    val conditional = new GpuBroadcastHashJoinExec(
      Seq(refused.factStream.output.head), Seq(refused.factBuild.output.head), Inner,
      GpuBuildRight, Some(Literal(true)), refused.factStream, refused.factBuild, false) {
      override def nodeName: String = "GpuBroadcastHashJoin"
    }
    val dim = new GpuBroadcastHashJoinExec(
      Seq(refused.factStream.output.head), Seq(refused.dimBuilds.head.output.head),
      LeftOuter, GpuBuildRight, None, conditional, refused.dimBuilds.head, false) {
      override def nodeName: String = "GpuBroadcastHashJoin"
    }
    val untouched = OperatorChainRule.apply(dim)
    assert(untouched eq dim, "an ineligible chain must fall back to the stock plan")
  }

  test("rewrite produces a chain exec with the replaced stack's children") {
    val parts = new ChainParts(2)
    val shape = OperatorChainRule.analyze(parts.top).right.get
    val chain = OperatorChainRule.rewrite(shape)
    // spine child + opening build child + 2 dim build children.
    assertResult(4)(chain.children.size)
    assert(chain.children.head eq parts.factStream)
    assert(chain.children(1) eq parts.factBuild)
    assert(chain.children(2) eq parts.dimBuilds(0))
    assert(chain.children(3) eq parts.dimBuilds(1))
  }

  test("rewrite carries extracted keys and per-link flags, not the join nodes") {
    val parts = new ChainParts(2)
    val chain = OperatorChainRule.rewrite(
      OperatorChainRule.analyze(parts.top).right.get)
    // Two dims: left keys against the spine input, right keys against each build child.
    assertResult(2)(chain.dimLeftKeys.size)
    assert(chain.hasFactJoin, "the inner fact join is the chain's opening link")
    assertResult(1)(chain.factLeftKeys.size)
    assert(chain.dimLeftKeys.head.head eq parts.factStream.output.head)
  }

  test("pure left-outer rewrite reuses the streamed spine child") {
    val parts = new ChainParts(2, factJoinType = LeftOuter)
    val chain = OperatorChainRule.rewrite(
      OperatorChainRule.analyze(parts.top).right.get)
    assert(chain.children.head eq parts.factStream)
    assert(chain.children(1) eq parts.factBuild)
    assert(!chain.hasFactJoin, "pure left-outer chains have no inner fact link")
    assert(chain.factLeftKeys.isEmpty)
  }

  test("top node that is not a broadcast hash join is refused") {
    val parts = new ChainParts(1)
    val result = OperatorChainRule.analyze(parts.factStream)
    assert(result.left.exists(_.reason.contains("not a broadcast hash join")))
  }

  test("carrier records links in spine order and closes their buffers") {
    val state = new OperatorChainState
    state.addSource(10)
    state.addSource(5)
    state.addSource(5)
    val spine1 = SpineMap(AxisKind.Identity, null, null, 10)
    val dimInput = LinkInput(1, null, null, 2)
    state.appendLink(OperatorLink(OperatorKind.JoinOp, ReshapeSemantics.Preserving1to1,
      spine1, Seq(dimInput)))
    val spine2 = SpineMap(AxisKind.Explicit, null, null, 7)
    state.appendLink(OperatorLink(OperatorKind.JoinOp, ReshapeSemantics.Reshaping,
      spine2, Seq(LinkInput(2, null, null, 2))))
    assertResult(7)(state.rowCount)
    assertResult(3)(state.sourceCount)
    assertResult(10)(state.sourceRowCount(0))
    assertResult(2)(state.links.size)
    assert(state.links(0).spineMap.numRows == 10)
    assert(state.links(1).spineMap.numRows == 7)
    state.close()
    // Idempotent close.
    state.close()
  }

  test("carrier rejects a preserving link that breaks the spine invariant") {
    val bad = new OperatorChainState
    bad.addSource(10)
    bad.appendLink(OperatorLink(OperatorKind.JoinOp, ReshapeSemantics.Preserving1to1,
      SpineMap(AxisKind.Identity, null, null, 10), Seq.empty))
    // A second preserving link whose spine map has 7 rows against a 10-row spine violates
    // the chain-algebra invariant and must fail loudly rather than corrupt the materialize.
    val thrown = intercept[IllegalArgumentException] {
      bad.appendLink(OperatorLink(OperatorKind.JoinOp, ReshapeSemantics.Preserving1to1,
        SpineMap(AxisKind.Identity, null, null, 7), Seq.empty))
    }
    assert(thrown.getMessage.contains("preserving link spine"))
    bad.close()
  }

  test("carrier isFactIdentity tracks reshaping links only") {
    val state = new OperatorChainState
    state.addSource(10)
    state.appendLink(OperatorLink(OperatorKind.JoinOp, ReshapeSemantics.Preserving1to1,
      SpineMap(AxisKind.Identity, null, null, 10), Seq.empty))
    assert(state.isFactIdentity, "identity axes stay identity")
    val reshaping = new OperatorChainState
    reshaping.addSource(10)
    reshaping.appendLink(OperatorLink(OperatorKind.JoinOp, ReshapeSemantics.Reshaping,
      SpineMap(AxisKind.Explicit, null, null, 6), Seq.empty))
    assert(!reshaping.isFactIdentity, "an explicit reshaping axis is not identity")
    state.close()
    reshaping.close()
  }
}
