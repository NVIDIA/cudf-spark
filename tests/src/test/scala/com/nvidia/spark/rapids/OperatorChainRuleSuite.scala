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

import com.nvidia.spark.rapids.chain.{ChainKeySource, LinkRole, OperatorChainRule, OperatorKind,
  ReshapeSemantics, ShuffledJoinChainAdapter, SizedShuffledJoinChainAdapter}
import com.nvidia.spark.rapids.shims.ShimSparkPlan
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference, ExprId, Literal}
import org.apache.spark.sql.catalyst.plans.{Inner, JoinType, LeftOuter, RightOuter}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.exchange.ENSURE_REQUIREMENTS
import org.apache.spark.sql.rapids.execution.{GpuBroadcastExchangeExec,
  GpuBroadcastHashJoinExec, GpuChainMaterializeExec, GpuCustomShuffleReaderExec}
import org.apache.spark.sql.types.IntegerType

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
   * A `GpuShuffleExchangeExec` standing in for a real host-serialized shuffle exchange
   * (the stream side a sized join sees under the plugin's planning): the live host-producer
   * gate matches it by type (`GpuShuffleExchangeExecBase`), the tests never execute it.
   */
  private def shuffleStub(output: Seq[Attribute]): GpuShuffleExchangeExec = {
    val child = StubPlan("ShuffleChild", output)
    GpuShuffleExchangeExec(GpuSinglePartitioning, child, ENSURE_REQUIREMENTS)(
      GpuSinglePartitioning)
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
        leftKeys, rightKeys, joinType, GpuBuildRight, None, left, right, false)
    }

    // The opening link: left stream keys fa, right build keys fk (distinct attrs).
    val factJoin: GpuBroadcastHashJoinExec =
      bhj(factJoinType, factStream, factBuild,
        leftKeys = Seq(factStream.output.head),
        rightKeys = Seq(factBuild.output.head))

    // Dim links: left side is the lower chain. Each dim probes a DISTINCT spine column
    // (dim i probes fa/fb/fc by position), so the WIP-1 wrong-column class cannot regress
    // unnoticed: an off-by-one key binding flips the probe column and the tests below read
    // per-dim key sources.
    val dimProbeAttrs = Seq(factStream.output(0), factStream.output(1),
      factStream.output(2))
    val dimJoins: Seq[GpuBroadcastHashJoinExec] = dimBuilds.indices.foldLeft(Seq(factJoin)) {
      (lower, i) =>
        lower :+ bhj(dimJoinType, lower.last, dimBuilds(i),
          leftKeys = Seq(dimProbeAttrs(i % dimProbeAttrs.length)),
          rightKeys = Seq(dimBuilds(i).output.head))
    }
    val top: GpuBroadcastHashJoinExec = dimJoins.last
  }

  test("AQE-disabled plan with no stage markers is analyzed normally") {
    val parts = new ChainParts(1)
    // The conf is off in this bare suite (no session), so the conf check passes and the
    // analysis proceeds — the negative control for the AQE conf guard above.
    val result = OperatorChainRule.analyze(parts.top)
    assert(result.isRight, s"expected an eligible chain, got ${result.left.map(_.reason)}")
  }

  test("eligible inner + left-outer chain is accepted with FactStream key sources") {
    val parts = new ChainParts(2)
    val result = OperatorChainRule.analyze(parts.top)
    assert(result.isRight, s"expected an eligible chain, got ${result.left.map(_.reason)}")
    val shape = result.right.get
    assertResult(2)(shape.links.size - 1)
    assert(shape.links.head.kind == OperatorKind.JoinOp)
    // The dims probe distinct spine columns (fa/fb/fc), but ALL resolve FactStream —
    // distinct keys must still ride the spine source. The packed sequence aligns with
    // links: the fact entry first.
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

  test("single inner join is refused: never a chain top (BLK-1 entry gate)") {
    val parts = new ChainParts(0)
    // An Inner top is refused at the entry gate (a rewrite would DROP the join), which is
    // also what keeps a lone inner join from ever being rewritten.
    val result = OperatorChainRule.analyze(parts.factJoin)
    assert(result.left.exists(_.reason.contains("not an eligible dim lookup")))
  }
  test("apply descends beneath a refused inner top and rewrites the LO chain below (BLK-1)") {
    val parts = new ChainParts(1)
    // The regate regression shape: an INNER join on top whose own chain is refused (its
    // left child is the dim LO join, not a stream) — the entry-gate refusal must keep the
    // inner node STOCK while apply's fallback descent still reaches the eligible LO chain
    // beneath it. ChainParts(1) builds inner top + 1 LO dim beneath, exactly the prescribed
    // `Inner(LeftOuter(...), F1)` shape read top-down.
    val loChainTop = parts.dimJoins.last
    val stacked = new GpuBroadcastHashJoinExec(
      Seq(parts.dimJoins.head.leftKeys.head), Seq(parts.dimBuilds.last.output.head), Inner,
      GpuBuildRight, None, loChainTop, parts.dimBuilds.last, false)
    val conf = new org.apache.spark.sql.internal.SQLConf()
    conf.setConfString(org.apache.spark.sql.internal.SQLConf.ADAPTIVE_EXECUTION_ENABLED.key,
      "false")
    conf.setConfString("spark.cudf.sql.operatorChainSelection.enabled", "true")
    val applied = org.apache.spark.sql.internal.SQLConf.withExistingConf(conf) {
      OperatorChainRule.apply(stacked)
    }
    // The inner top stays stock (rewriting it would DROP the join); plan rewrites copy the
    // node, so stockness is judged by the node CLASS and its own join semantics, not by
    // instance identity. Beneath it the LO chain's top becomes the boundary wrapper over
    // the UNMODIFIED LO subtree.
    assert(applied.isInstanceOf[GpuBroadcastHashJoinExec] &&
        !applied.isInstanceOf[GpuChainMaterializeExec],
      "the refused inner top must remain a stock broadcast hash join")
    assert(applied.asInstanceOf[GpuBroadcastHashJoinExec].joinType == Inner,
      "the stock top keeps its own join semantics")
    val wrapperChild = applied.children.head
    assert(wrapperChild.isInstanceOf[GpuChainMaterializeExec],
      "apply must still rewrite the eligible LO chain beneath the refused inner top")
    val wrapper = wrapperChild.asInstanceOf[GpuChainMaterializeExec]
    assert(wrapper.child eq loChainTop,
      "the rewritten LO chain keeps the stock subtree untouched")
    assert(wrapper.chainLength == 2,
      "the wrapper records the LO chain's link count for explain")
  }

  test("lone left-outer link is refused: chain requires at least two links (BLK-2)") {
    val parts = new ChainParts(0, factJoinType = LeftOuter)
    // A single LO dim lookup over a plain stream has no chain (zero savings) and would
    // lose the stock DistinctHashPlan / HASH_TABLE_REUSE handling — analyze refuses it, so
    // apply keeps it stock.
    val result = OperatorChainRule.analyze(parts.factJoin)
    assert(result.left.exists(_.reason.contains("chain requires at least two links")))
  }

  test("conditional link is refused with the condition reason") {
    val parts = new ChainParts(1)
    val conditional = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.factBuild.output.head), Inner,
      GpuBuildRight, Some(Literal(true)), parts.factStream, parts.factBuild, false) 
    val dim = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.dimBuilds.head.output.head), LeftOuter,
      GpuBuildRight, None, conditional, parts.dimBuilds.head, false) 
    val result = OperatorChainRule.analyze(dim)
    assert(result.left.exists(_.reason.contains("condition")))
  }

  test("right-outer opening link is refused") {
    val parts = new ChainParts(1)
    val rightOuterFact = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.factBuild.output.head), RightOuter,
      GpuBuildRight, None, parts.factStream, parts.factBuild, false) 
    val dim = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.dimBuilds.head.output.head), LeftOuter,
      GpuBuildRight, None, rightOuterFact, parts.dimBuilds.head, false) 
    val result = OperatorChainRule.analyze(dim)
    assert(result.left.exists(_.reason.contains("fact inner join")))
  }

  test("dim keys referencing the fact build are refused (FactStream-only probe gate)") {
    val parts = new ChainParts(1)
    // A dim whose probe key references the opening link's build side (fk) instead of the
    // stream.
    val dim = new GpuBroadcastHashJoinExec(
      Seq(parts.factBuild.output.head), Seq(parts.dimBuilds.head.output.head), LeftOuter,
      GpuBuildRight, None, parts.factJoin, parts.dimBuilds.head, false) 
    val result = OperatorChainRule.analyze(dim)
    assert(result.left.exists(_.reason.contains("probe keys span")))
  }

  test("dim keys referencing another dim's build are refused (FactStream-only probe gate)") {
    val parts = new ChainParts(2)
    // Dim 1 probes on dim 0's build output (dk0) — the native seam refuses this.
    val lower = parts.dimJoins.head
    val dim1 = new GpuBroadcastHashJoinExec(
      Seq(parts.dimBuilds.head.output.head), Seq(parts.dimBuilds(1).output.head), LeftOuter,
      GpuBuildRight, None, lower, parts.dimBuilds(1), false) 
    val result = OperatorChainRule.analyze(dim1)
    assert(result.left.exists(_.reason.contains("probe keys span")))
  }

  test("build side that is not the broadcast exchange is refused") {
    val parts = new ChainParts(1)
    // The dim's build child is a plain stub — any intervening operator between the link and
    // its exchange; the rule must refuse the link (and with it the chain).
    val dim = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.dimBuilds.head.output.head), LeftOuter,
      GpuBuildRight, None, parts.factJoin, StubPlan("Intervening", Seq(attr("dx"))), false) 
    val result = OperatorChainRule.analyze(dim)
    assert(result.left.exists(_.reason.contains("build side is not the broadcast exchange")))
  }

  test("apply rewrites an eligible chain under an opaque wrapper") {
    val parts = new ChainParts(1)
    // A non-join ancestor rebuilds itself around the rewritten node, so a wrapper's identity
    // cannot survive `apply`; the assertion is that the ancestor now wraps the boundary
    // wrapper, whose child is the UNMODIFIED stock subtree. ChainParts(1) builds a 2-link
    // chain (the opening inner join + 1 dim lookup), so the wrapper records links=2. The
    // bare JVM's `SQLConf.get` fallback conf has AQE ON (Spark's default), so the rewrite
    // gate's conf check is driven through `withExistingConf(AQE off)` — the same control the
    // AQE-refusal test uses in the opposite direction.
    val conf = new org.apache.spark.sql.internal.SQLConf()
    conf.setConfString(org.apache.spark.sql.internal.SQLConf.ADAPTIVE_EXECUTION_ENABLED.key,
      "false")
    conf.setConfString("spark.cudf.sql.operatorChainSelection.enabled", "true")
    val applied = org.apache.spark.sql.internal.SQLConf.withExistingConf(conf) {
      OperatorChainRule.apply(UnaryStub("Wrapper", parts.top))
    }
    val unary = applied.children.head
    assert(unary.isInstanceOf[GpuChainMaterializeExec],
      "an eligible chain must be rewritten to the plan-preserving boundary wrapper")
    val wrapper = unary.asInstanceOf[GpuChainMaterializeExec]
    assert(wrapper.child eq parts.top,
      "the rewritten chain keeps the stock subtree untouched")
    assert(wrapper.chainLength == 2,
      "the wrapper records the rule's link count for explain")
    // The wrapper's own subtree is NOT descended into again (a rewritten node stops the
    // rule's walk; re-analysis happens live at execution time).
    assert(wrapper.child eq parts.top,
      "no nested wrapper is built under the boundary")
  }

  test("apply keeps an ineligible chain stock") {
    val parts = new ChainParts(1)
    val conditional = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.factBuild.output.head), Inner,
      GpuBuildRight, Some(Literal(true)), parts.factStream, parts.factBuild, false) 
    val dim = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.dimBuilds.head.output.head),
      LeftOuter, GpuBuildRight, None, conditional, parts.dimBuilds.head, false) 
    // The conf is pinned AQE-off (the bare JVM fallback has it ON, Spark's default), so the
    // stock fallback below is attributable to the shape refusal, not the conf gate.
    val conf = new org.apache.spark.sql.internal.SQLConf()
    conf.setConfString(org.apache.spark.sql.internal.SQLConf.ADAPTIVE_EXECUTION_ENABLED.key,
      "false")
    conf.setConfString("spark.cudf.sql.operatorChainSelection.enabled", "true")
    val untouched = org.apache.spark.sql.internal.SQLConf.withExistingConf(conf) {
      OperatorChainRule.apply(dim)
    }
    assert(untouched eq dim, "an ineligible chain must fall back to the stock plan")
  }

  test("boundary wrapper preserves stock TreeNode contract") {
    val parts = new ChainParts(2)
    val shape = OperatorChainRule.analyze(parts.top).right.get
    val wrapper = OperatorChainRule.rewrite(shape)
    // The plan-preserving boundary: one child (the stock subtree TOP — the last dim lookup),
    // passthrough output, makeCopy-safe withNewChildrenInternal, no claimed ordering.
    assertResult(1)(wrapper.children.size)
    assert(wrapper.children.head eq parts.top)
    assert(wrapper.output == parts.top.output,
      "the wrapper is a schema pass-through of its stock child")
    assert(wrapper.outputOrdering.isEmpty,
      "the chain cannot claim an output ordering")
    val rebuilt = wrapper.withNewChildren(Seq(parts.top))
    assert(rebuilt.isInstanceOf[GpuChainMaterializeExec])
    assert(rebuilt.asInstanceOf[GpuChainMaterializeExec].child eq parts.top)
    assert(rebuilt.asInstanceOf[GpuChainMaterializeExec].chainLength == wrapper.chainLength)
  }

  test("rewrite wraps the unmodified subtree with the verified link count") {
    val parts = new ChainParts(2)
    val shape = OperatorChainRule.analyze(parts.top).right.get
    val chain = OperatorChainRule.rewrite(shape)
    // The plan-preserving boundary: the subtree stays the stock plan; the wrapper only
    // records the link count. Spine and every build side remain reachable through the child.
    assertResult(1)(chain.children.size)
    assert(chain.child eq parts.top)
    assertResult(3)(chain.chainLength)
    assert(chain.child.exists(_ eq parts.factStream),
      "the streamed spine child stays inside the untouched subtree")
    assert(parts.factJoin.children(1) eq parts.factBuild,
      "the opening join keeps its own build side")
    assert(parts.dimJoins(2).children(1) eq parts.dimBuilds(1),
      "every stock node keeps its own children")
  }

  test("pure left-outer rewrite keeps the stock subtree") {
    val parts = new ChainParts(2, factJoinType = LeftOuter)
    val chain = OperatorChainRule.rewrite(
      OperatorChainRule.analyze(parts.top).right.get)
    // The wrapper wraps the subtree TOP; the streamed input stays inside the untouched tree.
    assert(chain.child eq parts.top)
    assert(chain.child.exists(_ eq parts.factStream),
      "the streamed spine stays inside the untouched subtree")
    assertResult(3)(chain.chainLength)
    assert(parts.top.joinType == LeftOuter,
      "the pure left-outer chain's top node stays stock")
  }

  test("top node that is not an adapter-owned join is refused") {
    val parts = new ChainParts(1)
    val result = OperatorChainRule.analyze(parts.factStream)
    assert(result.left.exists(_.reason.contains("not a join the chain adapters own")))
  }

  /** A shuffled-hash-join spine node: the classic exec with a static BuildRight side. */
  private def shuffledHashJoin(left: SparkPlan, right: SparkPlan,
      joinType: JoinType): GpuShuffledHashJoinExec =
    GpuShuffledHashJoinExec(
      Seq(left.output.head), Seq(right.output.head), joinType, GpuBuildRight, None,
      left, right, CoalesceReadOption(new org.apache.spark.sql.internal.SQLConf()), false)(
      Seq(left.output.head), Seq(right.output.head))

  test("shuffled hash join spine + broadcast dims is accepted") {
    // The SHJ sits BENEATH the BHJ dim lookup: `SHJ(Inner) LEFT bhj-dim`, so the SHJ is
    // the chain's opener and its left child is the streamed spine. The dim probes the
    // SHJ's OUTPUT column (the spine side's fa rides the SHJ output), so the dim's
    // leftKeys must reference THAT attribute instance.
    val spine = StubPlan("FactScan", Seq(attr("fa"), attr("fb")))
    val shjBuild = exchangeStub(Seq(attr("fk"), attr("fv")))
    val shj = shuffledHashJoin(spine, shjBuild, Inner)
    val dim = new GpuBroadcastHashJoinExec(
      Seq(shj.output.head), Seq(shjBuild.output.head), LeftOuter,
      GpuBuildRight, None, shj, shjBuild, false)
    val result = OperatorChainRule.analyze(dim)
    assert(result.isRight, s"expected an eligible shuffled-spine chain, " +
      s"got ${result.left.map(_.reason)}")
    val shape = result.right.get
    assert(shape.links.head.node.isInstanceOf[GpuShuffledHashJoinExec],
      "the opening link must be the shuffled hash join")
    assert(shape.links(1).node.isInstanceOf[GpuBroadcastHashJoinExec],
      "the dim lookup stays a broadcast hash join link")
    assert(shape.spine eq spine, "the streamed spine is the SHJ's left child")
  }

  test("sized-variant spines chain per their adapter (v2 semantics where refused)") {
    // The sized ASYMMETRIC LeftOuter variant IS chainable now (the sized adapter's
    // zip-time sizer makes the runtime build-side decision chainable — the H2a
    // admission): a sized LO spine with one dim above rewrites as a 2-link chain. The
    // SYMMETRIC Inner variant stays structurally unchainable (its build side can flip to
    // the streamed side) and falls to the v2 spine-bottom semantics: the sized join stays
    // stock and its OUTPUT streams the pure left-outer chain of the dims above. With
    // only ONE dim above a SYMMETRIC spine, the 1-link refusal keeps the whole stack
    // stock.
    val left = StubPlan("L", Seq(attr("la"), attr("lb")))
    val right = exchangeStub(Seq(attr("rk"), attr("rv")))
    val asym = GpuShuffledAsymmetricHashJoinExec(
      LeftOuter, Seq(left.output.head), Seq(right.output.head), None, left, right,
      isGpuShuffle = true, 1L << 30, 3.0, CoalesceReadOption(
        new org.apache.spark.sql.internal.SQLConf()), isSkewJoin = false)(
      Seq(left.output.head), Seq(right.output.head), 3)
    // One dim above the sized LO spine: CHAINS as a 2-link chain (the H2a admission).
    val dim1 = new GpuBroadcastHashJoinExec(
      Seq(asym.output.head), Seq(exchangeStub(Seq(attr("dk"), attr("dv"))).output.head),
      LeftOuter, GpuBuildRight, None, asym,
      exchangeStub(Seq(attr("dk"), attr("dv"))), false)
    val loResult = OperatorChainRule.analyze(dim1)
    assert(loResult.isRight, s"the sized LO opener must chain, got ${loResult.left}")
    assert(loResult.right.get.links.length == 2, "opener + one dim")
    assert(loResult.right.get.links.head.node eq asym,
      "the sized LO join is the chain's opener")

    // The symmetric Inner variant stays refused as a link; one dim above hits the
    // 1-link refusal (v2 semantics preserved).
    val sym = GpuShuffledSymmetricHashJoinExec(
      Inner, Seq(left.output.head), Seq(right.output.head), None, left, right,
      isGpuShuffle = true, 1L << 30, 3.0, CoalesceReadOption(
        new org.apache.spark.sql.internal.SQLConf()), isSkewJoin = false)(
      Seq(left.output.head), Seq(right.output.head))
    val symDim = new GpuBroadcastHashJoinExec(
      Seq(sym.output.head), Seq(exchangeStub(Seq(attr("dk"), attr("dv"))).output.head),
      LeftOuter, GpuBuildRight, None, sym,
      exchangeStub(Seq(attr("dk"), attr("dv"))), false)
    assert(OperatorChainRule.analyze(symDim).left.exists(
      _.reason.contains("chain requires at least two links")),
      "a lone dim over a SYMMETRIC sized spine must not chain")
  }
  test("live gate mirrors the stock host/GPU admission (UCX falls back)") {
    // BLOCKING-2 pin: the sized adapter's live gate must reproduce the stock exec's own
    // `isHostBatchProducer` decision. Under a GPU-centric shuffle (`isGpuShuffle = true`,
    // the UCX shape) the incoming batches are GPU batches — admitting the zip-time
    // host-host sizer threw `IllegalStateException("Expected SerializedTableColumn...")`
    // at runtime instead of falling back. The live compile must refuse and the wrapper
    // fall back to stock.
    // The children must be VALID host-serialized shuffle producers (shuffle stubs, not a
    // bare stub plan or a broadcast exchange): with non-producer children the
    // `|| !isHostSideProducer(...)` arm short-circuits the refusal regardless of
    // `sized.isGpuShuffle`, and the test would pass even if the gate dropped its
    // `isGpuShuffle` term (the vacuity the cert gate flagged). With producer children the
    // ONLY differing input between the two nodes below is `isGpuShuffle`, so the
    // refusal/admission pair proves that term is load-bearing.
    val left = shuffleStub(Seq(attr("la"), attr("lb")))
    val right = shuffleStub(Seq(attr("rk"), attr("rv")))
    val ucxSized = GpuShuffledAsymmetricHashJoinExec(
      LeftOuter, Seq(left.output.head), Seq(right.output.head), None, left, right,
      isGpuShuffle = true, 1L << 30, 3.0, CoalesceReadOption(
        new org.apache.spark.sql.internal.SQLConf()), isSkewJoin = false)(
      Seq(left.output.head), Seq(right.output.head), 3)
    val hostShuffleSized = GpuShuffledAsymmetricHashJoinExec(
      LeftOuter, Seq(left.output.head), Seq(right.output.head), None, left, right,
      isGpuShuffle = false, 1L << 30, 3.0, CoalesceReadOption(
        new org.apache.spark.sql.internal.SQLConf()), isSkewJoin = false)(
      Seq(left.output.head), Seq(right.output.head), 3)
    assert(SizedShuffledJoinChainAdapter.checkEligibility(
      hostShuffleSized, LinkRole.Opener, "live").isRight,
      "the same producer shape with isGpuShuffle = false must be admitted live")
    val result = SizedShuffledJoinChainAdapter.checkEligibility(ucxSized, LinkRole.Opener,
      "live")
    assert(result.isLeft,
      "the live compile must refuse a UCX (GPU-shuffle) sized opener")
    assert(result.left.get.reason.contains("host-serialized shuffle producer") ||
      result.left.get.reason.contains("host-host"),
      s"the refusal must name the host-host sizer's shape scope, got " +
        s"${result.left.get.reason}")
    // A plan-shape ("rule") pass over the SAME node still admits it — the gate defers to
    // live re-validation, and the runtime fallback is what carries the UCX semantics.
    val planShape = SizedShuffledJoinChainAdapter.checkEligibility(
      ucxSized, LinkRole.Opener, "dim lookup")
    assert(planShape.isRight,
      "the plan-shape walk must still admit the sized shape for the wrapper to rewrite")
  }

  test("live gate refuses a non-shuffle child and admits a custom-shuffle reader") {
    // The stock `isHostBatchProducer` admits a `GpuCustomShuffleReaderExec` child (an AQE
    // reader over a host shuffle); the chain's live gate must admit it too — refusing it
    // would stock-fallback a shape the sizer serves.
    // BOTH sides must be host-serialized shuffle producers for the stock gate to admit the
    // node (a StubPlan stream side is exactly the non-producer the refusal covers; a
    // broadcast stub is not a shuffle exchange either). The BUILD side of a sized join
    // under real planning is a SHUFFLE exchange too (the build-side shuffle feeds the
    // sizer's host-serialized blocks), so BOTH children are shuffle stubs in the
    // admission cases.
    val left = shuffleStub(Seq(attr("la"), attr("lb")))
    val right = shuffleStub(Seq(attr("rk"), attr("rv")))
    val hostSized = GpuShuffledAsymmetricHashJoinExec(
      LeftOuter, Seq(left.output.head), Seq(right.output.head), None, left, right,
      isGpuShuffle = false, 1L << 30, 3.0, CoalesceReadOption(
        new org.apache.spark.sql.internal.SQLConf()), isSkewJoin = false)(
      Seq(left.output.head), Seq(right.output.head), 3)
    val reader = GpuCustomShuffleReaderExec(right, Seq.empty[
      org.apache.spark.sql.execution.ShufflePartitionSpec])
    val withReader = GpuShuffledAsymmetricHashJoinExec(
      LeftOuter, Seq(left.output.head), Seq(reader.output.head), None, left, reader,
      isGpuShuffle = false, 1L << 30, 3.0, CoalesceReadOption(
        new org.apache.spark.sql.internal.SQLConf()), isSkewJoin = false)(
      Seq(left.output.head), Seq(right.output.head), 3)
    assert(SizedShuffledJoinChainAdapter.checkEligibility(
      withReader, LinkRole.Opener, "live").isRight,
      "a GpuCustomShuffleReaderExec child is a host producer and must be admitted live")
    // A plain non-shuffle child is NOT a host producer: the live gate refuses (the
    // wrapper then falls back to stock rather than entering the host-host sizer). The
    // build side here is a raw stub plan (not a shuffle exchange) — the exact shape the
    // mirrored stock gate's `case _ => false` covers.
    val stubChild = StubPlan("S", Seq(attr("sk"), attr("sv")))
    val plain = GpuShuffledAsymmetricHashJoinExec(
      LeftOuter, Seq(left.output.head), Seq(stubChild.output.head), None, left, stubChild,
      isGpuShuffle = false, 1L << 30, 3.0, CoalesceReadOption(
        new org.apache.spark.sql.internal.SQLConf()), isSkewJoin = false)(
      Seq(left.output.head), Seq(stubChild.output.head), 3)
    assert(SizedShuffledJoinChainAdapter.checkEligibility(
      plain, LinkRole.Opener, "live").isLeft,
      "a non-shuffle child must be refused at live compile (stock fallback)")
    // Sanity on the host-side direct exchange shape this suite's other tests rely on.
    assert(SizedShuffledJoinChainAdapter.checkEligibility(
      hostSized, LinkRole.Opener, "live").isRight,
      "a direct host shuffle exchange must be admitted live")
  }

  test("dims probing an eligible SHJ opener's build side fall back to the v2 spine bottom") {
    // THE B6 regression guard: `BHJ_dim2(LO) -> BHJ_dim1(LO) -> SHJ(Inner, BuildRight)` where
    // BHJ_dim1's probe keys reference a column of the SHJ's RIGHT (build) side. Under v2
    // (`b88c08a5be`) that exact tree chained BOTH dims over the SHJ's output as a pure
    // left-outer stack (the SHJ was an opaque spine bottom). The v3 SHJ interception admits
    // the SHJ as the opener and then the shape analysis refuses the FactBuild probe with
    // `SpanningKeys` — which must NOT kill the chain: the walk must fall back to the v2
    // spine-bottom semantics (SHJ stays stock, dims chain over its output).
    val spine = StubPlan("FactScan", Seq(attr("fa"), attr("fb")))
    val shjBuild = exchangeStub(Seq(attr("fk"), attr("fv")))
    val shj = shuffledHashJoin(spine, shjBuild, Inner)
    // dim1 probes the SHJ's BUILD-side column fk (present in the SHJ's output) — a
    // FactBuild key source the native seam refuses with SpanningKeys.
    val dimBuild1 = exchangeStub(Seq(attr("dk1"), attr("dv1")))
    val dimBuild2 = exchangeStub(Seq(attr("dk2"), attr("dv2")))
    val dim1 = new GpuBroadcastHashJoinExec(
      Seq(shjBuild.output.head), Seq(dimBuild1.output.head), LeftOuter,
      GpuBuildRight, None, shj, dimBuild1, false)
    val dim2 = new GpuBroadcastHashJoinExec(
      Seq(dim1.output.head), Seq(dimBuild2.output.head), LeftOuter,
      GpuBuildRight, None, dim1, dimBuild2, false)
    val result = OperatorChainRule.analyze(dim2)
    assert(result.isRight, s"a FactBuild probe over an eligible SHJ must fall back to the " +
      s"v2 spine bottom, got ${result.left.map(_.reason)}")
    val shape = result.right.get
    assert(shape.links.forall(_.node.isInstanceOf[GpuBroadcastHashJoinExec]),
      "the SHJ stays stock (no SHJ link in the chain); the dims chain as a pure LO stack")
    assert(shape.spine eq shj, "the SHJ's output is the streamed input")
    assert(shape.links.length == 2, "both dims chain over the SHJ")
  }

  test("two dims over a sized-variant spine chain as a pure left-outer stack") {
    // THE v2-restore regression guard: `2 LO BHJ dims over a sized-SHJ spine` (the exact
    // s26 shape) chained BEFORE this change (the sized join was an opaque spine bottom);
    // the v3 SHJ interception must NOT have broken it. The sized join stays stock; the
    // dims chain with the identity fact axis over the sized join's output.
    val spine = StubPlan("FactScan", Seq(attr("fa"), attr("fb")))
    val shjBuild = exchangeStub(Seq(attr("fk"), attr("fv")))
    val sym = GpuShuffledSymmetricHashJoinExec(
      Inner, Seq(spine.output.head), Seq(shjBuild.output.head), None, spine, shjBuild,
      isGpuShuffle = true, 1L << 30, 3.0, CoalesceReadOption(
        new org.apache.spark.sql.internal.SQLConf()), isSkewJoin = false)(
      Seq(spine.output.head), Seq(shjBuild.output.head))
    val dimBuild1 = exchangeStub(Seq(attr("dk1"), attr("dv1")))
    val dimBuild2 = exchangeStub(Seq(attr("dk2"), attr("dv2")))
    val dim1 = new GpuBroadcastHashJoinExec(
      Seq(sym.output.head), Seq(dimBuild1.output.head), LeftOuter,
      GpuBuildRight, None, sym, dimBuild1, false)
    val dim2 = new GpuBroadcastHashJoinExec(
      Seq(dim1.output.head), Seq(dimBuild2.output.head), LeftOuter,
      GpuBuildRight, None, dim1, dimBuild2, false)
    val result = OperatorChainRule.analyze(dim2)
    assert(result.isRight, s"the pure-LO stack over a sized spine must chain, " +
      s"got ${result.left.map(_.reason)}")
    val shape = result.right.get
    // No fact join: the sized spine is the streamed input, the dims are the 2 links.
    assert(shape.links.forall(_.node.isInstanceOf[GpuBroadcastHashJoinExec]),
      "the sized spine stays stock (no SHJ link in the chain)")
    assert(shape.spine eq sym, "the sized spine's output is the streamed input")
  }

  test("mid-stack inner broadcast join chains between its lower and upper dims") {
    // P2-1: an Inner BHJ BETWEEN left-outer links is now admitted as a chain LINK (the
    // native `advance_join_chain` reindexes every accumulated axis for a reshaping link,
    // so the dims above probe through the composed maps exactly as they do above a
    // bottom opener). The tree here is `IN - LO - IN - LO`: the lower fact join stays the
    // opener (the chain head), the mid-stack Inner rides as the second reshaping link —
    // both compile to JOIN_INNER and both reindex. Only FactStream probing is expressible
    // over the native seam, so the shape analysis gate still rules.
    val parts = new ChainParts(2)
    val inner = new GpuBroadcastHashJoinExec(
      Seq(parts.dimJoins.head.output.head), Seq(parts.factBuild.output.head), Inner,
      GpuBuildRight, None, parts.dimJoins.head, parts.factBuild, false)
    val top = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.dimBuilds(1).output.head), LeftOuter,
      GpuBuildRight, None, inner, parts.dimBuilds(1), false)
    val result = OperatorChainRule.analyze(top)
    assert(result.isRight, s"a mid-stack inner link must chain, got ${result.left}")
    val shape = result.right.get
    withClue("IN opener + IN link + LO dim") { assertResult(3)(shape.links.length) }
    assert(shape.links(1).node eq inner, "the mid-stack Inner rides as a chain link")
    assert(shape.spine eq parts.factStream, "the streamed input is the opener's left child")
    assert(shape.links.head.reshape == ReshapeSemantics.Reshaping,
      "the bottom fact join stays the chain's opener")
  }

  test("mid-stack inner with a build-probing dim above stays stock (v2 semantics)") {
    // A dim ABOVE the mid-stack Inner probing the Inner's BUILD side needs a FactBuild
    // probe the native seam cannot express — and the v2 opener-slot fallback refuses it
    // the same way (the opener-slot shape has the Inner's own LEFT output as the spine,
    // where the build column does not exist). The whole stack stays stock.
    val spine = StubPlan("FactScan", Seq(attr("fa"), attr("fb")))
    val dimBuild1 = exchangeStub(Seq(attr("dk1"), attr("dv1")))
    val dimBuild2 = exchangeStub(Seq(attr("dk2"), attr("dv2")))
    val loDim = new GpuBroadcastHashJoinExec(
      Seq(spine.output.head), Seq(dimBuild1.output.head), LeftOuter,
      GpuBuildRight, None, spine, dimBuild1, false)
    val inner = new GpuBroadcastHashJoinExec(
      Seq(loDim.output.head), Seq(dimBuild2.output.head), Inner,
      GpuBuildRight, None, loDim, dimBuild2, false)
    // The dim above the Inner probes dv2 — a column of the Inner's BUILD side.
    val dimBuild3 = exchangeStub(Seq(attr("dk3"), attr("dv3")))
    val top = new GpuBroadcastHashJoinExec(
      Seq(dimBuild2.output.tail.head), Seq(dimBuild3.output.head), LeftOuter,
      GpuBuildRight, None, inner, dimBuild3, false)
    assert(OperatorChainRule.analyze(top).isLeft,
      "a build-probing dim above a mid-stack Inner must keep the whole stack stock")
  }

  test("mid-stack inner over a build-probing dim keeps v2's outright refusal") {
    // The v2 semantics the mid-stack admission must NOT break: a dim BELOW the Inner
    // (d0 probes d1's build column) makes the below-subchain unchainable — under v2 the
    // Inner was the bottom-inner opener slot and analyzeShape refused the FactStream
    // gate with `SpanningKeys` (a BROADCAST opener keeps the refusal loud; only
    // non-broadcast openers fall back). The mid-stack admission must refuse the same way.
    val spine = StubPlan("FactScan", Seq(attr("fa"), attr("fb"), attr("fc")))
    val d1Build = exchangeStub(Seq(attr("dk1"), attr("dv1")))
    val d1 = new GpuBroadcastHashJoinExec(
      Seq(spine.output.head), Seq(d1Build.output.head), LeftOuter,
      GpuBuildRight, None, spine, d1Build, false)
    // d0 probes d1's BUILD column dv1 — a DimIndex source below the Inner.
    val d0Build = exchangeStub(Seq(attr("dk0"), attr("dv0")))
    val d0 = new GpuBroadcastHashJoinExec(
      Seq(d1Build.output.tail.head), Seq(d0Build.output.head), LeftOuter,
      GpuBuildRight, None, d1, d0Build, false)
    val d2Build = exchangeStub(Seq(attr("dk2"), attr("dv2")))
    val d2 = new GpuBroadcastHashJoinExec(
      Seq(spine.output(1)), Seq(d2Build.output.head), Inner,
      GpuBuildRight, None, d0, d2Build, false)
    val d3Build = exchangeStub(Seq(attr("dk3"), attr("dv3")))
    val d3 = new GpuBroadcastHashJoinExec(
      Seq(spine.output(2)), Seq(d3Build.output.head), LeftOuter,
      GpuBuildRight, None, d2, d3Build, false)
    val result = OperatorChainRule.analyze(d3)
    assert(result.isLeft, s"an unchainable subchain below a broadcast Inner opener must " +
      s"keep the refusal, got ${result.right.map(_.links.map(_.node.nodeName))}")
  }

  test("shuffled hash join with left-side build falls back to a stock spine bottom") {
    // An INNER BuildLeft SHJ cannot be the opener (the probe hashes the spine side), but
    // it is still a valid spine bottom: it stays stock and its output streams the pure
    // left-outer chain of the dims above. With one dim the 1-link refusal keeps the whole
    // stack stock.
    val spine = StubPlan("FactScan", Seq(attr("fa"), attr("fb")))
    val build = exchangeStub(Seq(attr("fk"), attr("fv")))
    val shjLeftBuild = GpuShuffledHashJoinExec(
      Seq(spine.output.head), Seq(build.output.head), Inner, GpuBuildLeft, None,
      spine, build, CoalesceReadOption(new org.apache.spark.sql.internal.SQLConf()), false)(
      Seq(spine.output.head), Seq(build.output.head))
    val dim = new GpuBroadcastHashJoinExec(
      Seq(shjLeftBuild.output.head), Seq(build.output.head), LeftOuter,
      GpuBuildRight, None, shjLeftBuild, build, false)
    val result = OperatorChainRule.analyze(dim)
    assert(result.left.exists(_.reason.contains("chain requires at least two links")),
      s"a BuildLeft SHJ under one dim must hit the 1-link refusal, got ${result.left}")
  }

  test("left-outer sized opener chains with identity axis (H2a: s26/s42 shape)") {
    // THE P1-2/H2a headline shape: a LEFT_OUTER sized asymmetric SHJ opens the chain —
    // its unmatched BUILD rows emit through its own link's LEFT_OUTER right-map axis
    // (SQL NULL in the dim columns), NOT through the chain's spine row space, so the
    // LO-opener refusal the classic exec needed does not apply: the sized adapter admits
    // the LO opener per partition when the sizer picks BuildRight with a single-batch
    // build. The chain seeds the identity axis (hasFactJoin = false); the dims above
    // probe the streamed spine exactly like the pure-LO stack.
    val spine = StubPlan("FactScan", Seq(attr("fa"), attr("fb")))
    val build = exchangeStub(Seq(attr("fk"), attr("fv")))
    val asym = GpuShuffledAsymmetricHashJoinExec(
      LeftOuter, Seq(spine.output.head), Seq(build.output.head), None, spine, build,
      isGpuShuffle = true, 1L << 30, 3.0, CoalesceReadOption(
        new org.apache.spark.sql.internal.SQLConf()), isSkewJoin = false)(
      Seq(spine.output.head), Seq(build.output.head), 3)
    val dimBuild1 = exchangeStub(Seq(attr("dk1"), attr("dv1")))
    val dimBuild2 = exchangeStub(Seq(attr("dk2"), attr("dv2")))
    val dim1 = new GpuBroadcastHashJoinExec(
      Seq(asym.output.head), Seq(dimBuild1.output.head), LeftOuter,
      GpuBuildRight, None, asym, dimBuild1, false)
    val dim2 = new GpuBroadcastHashJoinExec(
      Seq(dim1.output.head), Seq(dimBuild2.output.head), LeftOuter,
      GpuBuildRight, None, dim1, dimBuild2, false)
    val result = OperatorChainRule.analyze(dim2)
    assert(result.isRight, s"the sized LO opener must chain, got ${result.left.map(_.reason)}")
    val shape = result.right.get
    assert(shape.links.length == 3, "opener + 2 dims")
    assert(shape.links.head.node eq asym,
      "the sized LO SHJ IS the chain's opener link")
    assert(shape.links.head.reshape == ReshapeSemantics.Preserving1to1,
      "the LO opener preserves the spine 1:1 (identity fact axis)")
    assert(shape.links.forall(l => (l.node eq asym) ||
      l.node.isInstanceOf[GpuBroadcastHashJoinExec]),
      "the dims above the sized opener chain as dim lookups")
  }

  test("left-outer sized opener with 2+ dims rewrites through apply") {
    // The full-rewrite pin for the sized LO opener: apply turns the 3-link stack into
    // the boundary wrapper (the s26 shape end to end at plan level).
    val spine = StubPlan("FactScan", Seq(attr("fa"), attr("fb")))
    val build = exchangeStub(Seq(attr("fk"), attr("fv")))
    val asym = GpuShuffledAsymmetricHashJoinExec(
      LeftOuter, Seq(spine.output.head), Seq(build.output.head), None, spine, build,
      isGpuShuffle = true, 1L << 30, 3.0, CoalesceReadOption(
        new org.apache.spark.sql.internal.SQLConf()), isSkewJoin = false)(
      Seq(spine.output.head), Seq(build.output.head), 3)
    val dimBuild1 = exchangeStub(Seq(attr("dk1"), attr("dv1")))
    val dimBuild2 = exchangeStub(Seq(attr("dk2"), attr("dv2")))
    val dim1 = new GpuBroadcastHashJoinExec(
      Seq(asym.output.head), Seq(dimBuild1.output.head), LeftOuter,
      GpuBuildRight, None, asym, dimBuild1, false)
    val dim2 = new GpuBroadcastHashJoinExec(
      Seq(dim1.output.head), Seq(dimBuild2.output.head), LeftOuter,
      GpuBuildRight, None, dim1, dimBuild2, false)
    val conf = new org.apache.spark.sql.internal.SQLConf()
    conf.setConfString(org.apache.spark.sql.internal.SQLConf.ADAPTIVE_EXECUTION_ENABLED.key,
      "false")
    conf.setConfString("spark.cudf.sql.operatorChainSelection.enabled", "true")
    val applied = org.apache.spark.sql.internal.SQLConf.withExistingConf(conf) {
      OperatorChainRule.apply(dim2)
    }
    assert(applied.isInstanceOf[GpuChainMaterializeExec],
      s"the sized-LO-opener stack must rewrite, got ${applied.nodeName}")
    assertResult(3)(applied.asInstanceOf[GpuChainMaterializeExec].chainLength)
  }

  test("left-outer classic shuffled opener stays a stock spine bottom") {
    // The classic GpuShuffledHashJoinExec(LeftOuter) is NOT an opener link: the sized
    // LO opener is admitted through the sized adapter's per-partition sizer, but the
    // classic exec has no sizer (static BuildRight only) and its LO-opener role stays
    // refused — the dims above still chain over its output as a pure LO stack (v2
    // semantics); with one dim the 1-link refusal keeps the whole stack stock.
    val spine = StubPlan("FactScan", Seq(attr("fa"), attr("fb")))
    val build = exchangeStub(Seq(attr("fk"), attr("fv")))
    val shjLo = GpuShuffledHashJoinExec(
      Seq(spine.output.head), Seq(build.output.head), LeftOuter, GpuBuildRight, None,
      spine, build, CoalesceReadOption(new org.apache.spark.sql.internal.SQLConf()), false)(
      Seq(spine.output.head), Seq(build.output.head))
    val dim = new GpuBroadcastHashJoinExec(
      Seq(shjLo.output.head), Seq(build.output.head), LeftOuter,
      GpuBuildRight, None, shjLo, build, false)
    val result = OperatorChainRule.analyze(dim)
    assert(result.left.exists(_.reason.contains("chain requires at least two links")),
      s"an LO SHJ under one dim must hit the 1-link refusal, got ${result.left}")
  }

  test("LO opener: classic adapter refuses, sized adapter admits") {
    // The adapter-level pin under the sized-LO admission: the classic SHJ's OWN
    // eligibility check still refuses the Opener role for LeftOuter (no per-partition
    // sizer to admit it), while the sized adapter's check accepts it — the two adapters'
    // LO-opener policies must not drift.
    val spine = StubPlan("FactScan", Seq(attr("fa"), attr("fb")))
    val build = exchangeStub(Seq(attr("fk"), attr("fv")))
    val shjLo = GpuShuffledHashJoinExec(
      Seq(spine.output.head), Seq(build.output.head), LeftOuter, GpuBuildRight, None,
      spine, build, CoalesceReadOption(new org.apache.spark.sql.internal.SQLConf()), false)(
      Seq(spine.output.head), Seq(build.output.head))
    assert(ShuffledJoinChainAdapter.checkEligibility(
      shjLo, LinkRole.Opener, "test").isLeft,
      "the classic LO opener stays refused at the classic adapter")
    val asym = GpuShuffledAsymmetricHashJoinExec(
      LeftOuter, Seq(spine.output.head), Seq(build.output.head), None, spine, build,
      isGpuShuffle = true, 1L << 30, 3.0, CoalesceReadOption(
        new org.apache.spark.sql.internal.SQLConf()), isSkewJoin = false)(
      Seq(spine.output.head), Seq(build.output.head), 3)
    val sizedOpener = SizedShuffledJoinChainAdapter.checkEligibility(
      asym, LinkRole.Opener, "test")
    assert(sizedOpener.isRight,
      s"the sized LO opener is admitted at the sized adapter (per-partition sizer), " +
        s"got ${sizedOpener.left}")
    assert(SizedShuffledJoinChainAdapter.checkEligibility(
      asym, LinkRole.DimLookup, "test").isLeft,
      "a sized SHJ as a mid-stack dim lookup stays refused (not partition-zipped)")
  }

  test("AQE-enabled plan is refused by the conf check") {
    val parts = new ChainParts(1)
    // An AQE-enabled session refuses the whole subtree even though no AdaptiveSparkPlanExec
    // node appears inside it: GpuTransitionOverrides runs per AQE inner stage, where the
    // outer wrapper is absent and only the conf can detect re-planning. The conf guard sits
    // in `apply` (the rewrite gate), NOT in `analyze`: the wrapper's live re-validation calls
    // `analyze` at execution time, where refusing on the session conf would defeat the
    // wrapper exactly when AQE is on. The bare suite JVM's `plan.conf` falls to
    // `SQLConf.get`'s fallback conf (Spark's default AQE = true), so the baseline assertion
    // drives `apply` through `withExistingConf(AQE off)` to prove the guard is conf-driven.
    val confOff = new org.apache.spark.sql.internal.SQLConf()
    confOff.setConfString(org.apache.spark.sql.internal.SQLConf.ADAPTIVE_EXECUTION_ENABLED.key,
      "false")
    confOff.setConfString("spark.cudf.sql.operatorChainSelection.enabled", "true")
    val applied = org.apache.spark.sql.internal.SQLConf.withExistingConf(confOff) {
      OperatorChainRule.apply(parts.top)
    }
    assert(applied.isInstanceOf[org.apache.spark.sql.rapids.execution.GpuChainMaterializeExec],
      "an AQE-disabled session must rewrite the eligible chain (guard is conf-driven)")
    val confOn = new org.apache.spark.sql.internal.SQLConf()
    confOn.setConfString(org.apache.spark.sql.internal.SQLConf.ADAPTIVE_EXECUTION_ENABLED.key,
      "true")
    val guarded = org.apache.spark.sql.internal.SQLConf.withExistingConf(confOn) {
      OperatorChainRule.apply(parts.top)
    }
    assert(guarded eq parts.top,
      "an AQE-enabled plan must be refused by the conf check and stay stock")
  }

  test("query stage node inside the subtree is refused") {
    val parts = new ChainParts(1)
    // A BroadcastQueryStageExec wrapping a build exchange means AQE re-planned this subtree;
    // the shape walk must refuse it (the marker-only guard missed wrapped stages).
    val wrapper = StubPlan("BroadcastQueryStageExecStub", parts.top.output)
    val wrapped = UnaryStub("StageWrapper", wrapper)
    assert(OperatorChainRule.analyze(wrapped).left.exists(
      _.reason.contains("not a join the chain adapters own")),
      "a query-stage-wrapped top is not a join and is refused")
    // The real re-planned-stage shape: the stage node sits INSIDE the subtree, wrapping the
    // build exchange, and `apply`'s subtree walk must refuse it. The stage's
    // `_canonicalized` arg must be a real BroadcastExchangeLike (the GPU exchange the stub
    // stands in for).
    val staged = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(parts.dimBuilds.head.output.head), LeftOuter,
      GpuBuildRight, None, parts.factJoin,
      org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec(7,
        parts.dimBuilds.head, parts.dimBuilds.head), false)
    // Pin AQE OFF so the conf guard cannot short-circuit `apply` before the walk reaches
    // `isQueryStageNode` — the bare JVM fallback conf has AQE ON (Spark's default), which is
    // what made the earlier version of this test vacuous. The chain flag is ON so the walk
    // (not the flag gate) is what refuses the stage.
    val conf = new org.apache.spark.sql.internal.SQLConf()
    conf.setConfString(org.apache.spark.sql.internal.SQLConf.ADAPTIVE_EXECUTION_ENABLED.key,
      "false")
    conf.setConfString("spark.cudf.sql.operatorChainSelection.enabled", "true")
    val refused = org.apache.spark.sql.internal.SQLConf.withExistingConf(conf) {
      OperatorChainRule.apply(staged)
    }
    assert(refused eq staged,
      "an interior query stage node must refuse the chain via isQueryStageNode")
  }

  test("flag-off apply is plan identity (S1 stop condition)") {
    val parts = new ChainParts(2)
    val eligiblePlan = UnaryStub("Wrapper", parts.top)
    // The conf entry defaults to false; asserting apply's identity with the flag explicitly
    // off pins the S1 stop condition "flag-off plan identity asserted in-suite" — the
    // selection rule contributes NOTHING to the plan when the conf is off.
    val conf = new org.apache.spark.sql.internal.SQLConf()
    conf.setConfString("spark.cudf.sql.operatorChainSelection.enabled", "false")
    conf.setConfString(org.apache.spark.sql.internal.SQLConf.ADAPTIVE_EXECUTION_ENABLED.key,
      "false")
    val out = org.apache.spark.sql.internal.SQLConf.withExistingConf(conf) {
      OperatorChainRule.apply(eligiblePlan)
    }
    assert(out eq eligiblePlan,
      "with the selection flag off, apply must return the exact plan unchanged")
    // A bare eligible chain too (no synthetic wrapper around it).
    val bare = org.apache.spark.sql.internal.SQLConf.withExistingConf(conf) {
      OperatorChainRule.apply(parts.top)
    }
    assert(bare eq parts.top, "flag-off apply keeps an eligible chain stock")
  }

  test("ReusedExchangeExec build side is admitted with correct key binding") {
    val parts = new ChainParts(2)
    // A reused broadcast exchange over the SAME dim build exchange: eligibility resolves
    // the reuse to the underlying exchange, and the resolved build-side output (bhj.right,
    // the reuse node) binds rightKeys — the shape must carry the dim's own attrs so the
    // adapter's compile binds keys against the reuse node's output, not the original
    // exchange's.
    val reused = org.apache.spark.sql.execution.exchange.ReusedExchangeExec(
      parts.dimBuilds.head.output, parts.dimBuilds.head)
    val dimWithReuse = new GpuBroadcastHashJoinExec(
      Seq(parts.factStream.output.head), Seq(reused.output.head), LeftOuter,
      GpuBuildRight, None, parts.factJoin, reused, false) 
    val result = OperatorChainRule.analyze(dimWithReuse)
    assert(result.isRight, s"reuse must be admitted, got ${result.left.map(_.reason)}")
    val shape = result.right.get
    assert(shape.links.exists(l => l.buildSide eq reused),
      "the admitted link's build side is the reuse node itself (key binding target)")
  }

}
