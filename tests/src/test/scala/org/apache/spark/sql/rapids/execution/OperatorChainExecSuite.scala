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

package org.apache.spark.sql.rapids.execution

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference, ExprId}
import org.apache.spark.sql.catalyst.plans.{Inner, LeftOuter}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.types.{DoubleType, IntegerType, StringType}

import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.catalyst.plans.JoinType

import com.nvidia.spark.rapids.{GpuBuildRight, GpuBuildSide}
import com.nvidia.spark.rapids.chain.{BroadcastJoinChainAdapter, LinkRole, OperatorChainRule}
import com.nvidia.spark.rapids.jni.JoinChain
import com.nvidia.spark.rapids.shims.ShimSparkPlan

/**
 * A leaf plan node the analyzer/wrapper machinery only reads `output`/`nodeName` from.
 */
private case class StubPlan(override val nodeName: String,
    override val output: Seq[Attribute]) extends ShimSparkPlan {
  override def children: Seq[SparkPlan] = Seq.empty
  override protected def doExecute(): org.apache.spark.rdd.RDD[
    org.apache.spark.sql.catalyst.InternalRow] =
    throw new IllegalStateException("not executed in plan-shape tests")
}

/**
 * A named (top-level) broadcast hash join standing in for the stock exec in canonicalization
 * tests: the class constructor takes exactly the case-class parameters, so `makeCopy`'s
 * reflective rebuild resolves it. An anonymous subclass would risk an `$outer`-capturing
 * constructor that reflection cannot fill.
 */
private class ChainBHJ(
    leftKeys: Seq[Expression],
    rightKeys: Seq[Expression],
    joinType: JoinType,
    buildSide: GpuBuildSide,
    condition: Option[Expression],
    left: SparkPlan,
    right: SparkPlan,
    isNullAwareAntiJoin: Boolean)
    extends GpuBroadcastHashJoinExec(
      leftKeys, rightKeys, joinType, buildSide, condition, left, right, isNullAwareAntiJoin) {
  override def nodeName: String = "GpuBroadcastHashJoin"
}

/**
 * Non-GPU unit tests for the plan-preserving boundary wrapper's Design C contract: the
 * plan-tree shape (stock children intact), the adapter allowlist, and the live re-validation
 * seam. The EXECUTION path (internalDoExecuteColumnar through the compiled pipeline, pure
 * left-outer identity chains, 0-row spine batches, OOM retry, and the C-R3 metric
 * contract) is covered by [[OperatorChainExecGpuSuite]], which runs real GPU queries under
 * the plugin session — the JNI seam needs a CUDA context, so those tests cannot run here.
 */
class OperatorChainExecSuite extends AnyFunSuite {

  private var nextId = 0
  private def attr(name: String, dataType: org.apache.spark.sql.types.DataType)
      : AttributeReference = {
    nextId += 1
    AttributeReference(name, dataType, nullable = true)(ExprId(nextId))
  }

  private def exchangeStub(output: Seq[Attribute]): GpuBroadcastExchangeExec = {
    val child = StubPlan("ExchangeChild", output)
    val mode = org.apache.spark.sql.execution.joins.HashedRelationBroadcastMode(
      output.map(a => a))
    val cpu = org.apache.spark.sql.execution.exchange.BroadcastExchangeExec(mode, child)
    GpuBroadcastExchangeExec(mode, child)(cpu)
  }

  /** An eligible chain in miniature, mirroring the rule suite's harness. */
  private class ChainParts(nDims: Int, factJoinType: org.apache.spark.sql.catalyst.plans.JoinType
      = Inner) {
    val factStream: SparkPlan = StubPlan("FactScan",
      Seq(attr("fa", IntegerType), attr("fb", StringType), attr("fc", StringType)))
    val factBuild: GpuBroadcastExchangeExec =
      exchangeStub(Seq(attr("fk", IntegerType), attr("fv", StringType)))
    val dimBuilds: Seq[GpuBroadcastExchangeExec] =
      (0 until nDims).map(i =>
        exchangeStub(Seq(attr(s"dk$i", IntegerType), attr(s"dv$i", StringType))))

    private def bhj(joinType: org.apache.spark.sql.catalyst.plans.JoinType, left: SparkPlan,
        right: SparkPlan, leftKeys: Seq[Attribute],
        rightKeys: Seq[Attribute]): GpuBroadcastHashJoinExec = {
      new ChainBHJ(leftKeys, rightKeys, joinType, GpuBuildRight, None, left, right, false)
    }

    val factJoin: GpuBroadcastHashJoinExec =
      bhj(factJoinType, factStream, factBuild,
        leftKeys = Seq(factStream.output.head),
        rightKeys = Seq(factBuild.output.head))

    // Each dim probes a DISTINCT spine column (dim i probes output column i mod 3): the
    // wrong-column WIP-1 regression class shows up as a key binding flip.
    val dimJoins: Seq[GpuBroadcastHashJoinExec] = dimBuilds.indices.foldLeft(Seq(factJoin)) {
      (lower, i) =>
        lower :+ bhj(LeftOuter, lower.last, dimBuilds(i),
          leftKeys = Seq(factStream.output(i % 3)),
          rightKeys = Seq(dimBuilds(i).output.head))
    }
    val top: GpuBroadcastHashJoinExec = dimJoins.last
  }

  test("adapter constants mirror the JNI join kinds") {
    assert(JoinChain.JOIN_INNER == 0)
    assert(JoinChain.JOIN_LEFT_OUTER == 1)
    assert(JoinChain.AXIS_IDENTITY == 0)
    assert(JoinChain.AXIS_EXPLICIT == 1)
    assert(JoinChain.AXIS_STRIDED == 2)
  }

  test("wrapper output is a pass-through of the replaced join stack's output") {
    // GpuHashJoin.output(LeftOuter, spine, dims) is the stock output the chain replaces; the
    // boundary wrapper passes the subtree's output through unchanged.
    val spine = Seq(attr("fa", IntegerType), attr("fb", StringType))
    val dim = Seq(attr("dk", DoubleType))
    val out = GpuHashJoin.output(LeftOuter, spine, dim ++ dim)
    assertResult(4)(out.length)
    assert(out.head.name == "fa")
    assert(out(2).name == "dk")
    assert(out.drop(2).forall(_.nullable), "left-outer dims are nullable")
  }

  test("boundary wrapper metric names are registered once") {
    assert(GpuChainMaterializeExec.CHAIN_GATHER_TIME == "chainGatherTime")
  }

  test("wrapper keeps the stock subtree and claims no ordering") {
    val parts = new ChainParts(2)
    val shape = OperatorChainRule.analyze(parts.top).right.get
    val wrapper = OperatorChainRule.rewrite(shape)
    // The wrapper wraps the subtree TOP (the last dim lookup); the streamed spine (FactScan)
    // stays INSIDE the wrapped subtree.
    assert(wrapper.child eq parts.top, "the boundary wraps the UNMODIFIED stock subtree")
    assert(wrapper.child.exists(_ eq parts.factStream),
      "the streamed spine stays inside the untouched subtree")
    assert(wrapper.output == parts.top.output, "schema pass-through")
    assert(wrapper.output.forall(a => parts.top.output.exists(_.exprId == a.exprId)),
      "the pass-through carries the subtree's own attributes")
    assert(wrapper.outputOrdering.isEmpty,
      "the chain cannot claim an output ordering")
    assert(wrapper.outputPartitioning == parts.top.outputPartitioning,
      "the wrapper is transparent to the spine's partitioning")
    assert(wrapper.simpleString(10).contains("links=3"),
      "the explain label exposes the link count")
  }

  test("wrapper survives withNewChildren and canonicalized machinery") {
    val parts = new ChainParts(1)
    val shape = OperatorChainRule.analyze(parts.top).right.get
    val wrapper = OperatorChainRule.rewrite(shape)
    val rebuilt = wrapper.withNewChildren(Seq(parts.top))
    assert(rebuilt.isInstanceOf[GpuChainMaterializeExec])
    assert(rebuilt.asInstanceOf[GpuChainMaterializeExec].child eq parts.top)
    assert(rebuilt.asInstanceOf[GpuChainMaterializeExec].chainLength == 2)
    // doCanonicalize must not throw on the wrapper (the child's canonicalization flows).
    val canon = wrapper.canonicalized
    assert(canon ne null)
    // The rebuild path Spark planning uses is makeCopy (TreeNode.makeCopy via
    // legacyWithNewChildren): it must construct a real GpuChainMaterializeExec, not throw
    // on the child's case-class arity.
    val copied = wrapper.makeCopy(Array(parts.top,
      Integer.valueOf(2)).asInstanceOf[Array[AnyRef]])
    assert(copied.isInstanceOf[GpuChainMaterializeExec])
    assert(copied.asInstanceOf[GpuChainMaterializeExec].chainLength == 2)
  }

  test("adapter allowlist refuses a conditional link live") {
    val parts = new ChainParts(1)
    val conditional = new ChainBHJ(
      Seq(parts.factStream.output.head), Seq(parts.factBuild.output.head), Inner,
      GpuBuildRight, Some(org.apache.spark.sql.catalyst.expressions.Literal(true)),
      parts.factStream, parts.factBuild, false)
    val result = BroadcastJoinChainAdapter.checkEligibility(conditional, LinkRole.Opener,
      "live")
    assert(result.left.exists(_.reason.contains("condition")),
      "the live gate refuses the same shapes the rule refuses")
  }

  test("adapter allowlist refuses a non-left-outer dim lookup live") {
    val parts = new ChainParts(1)
    val innerDim = new ChainBHJ(
      Seq(parts.factStream.output.head), Seq(parts.dimBuilds.head.output.head), Inner,
      GpuBuildRight, None, parts.factJoin, parts.dimBuilds.head, false)
    val result = BroadcastJoinChainAdapter.checkEligibility(innerDim, LinkRole.DimLookup,
      "live")
    assert(result.left.exists(_.reason.contains("not an eligible dim lookup")),
      "an INNER link above the opener cannot be a dim lookup")
  }

  test("adapter allowlist refuses an intervening build-side operator live") {
    val parts = new ChainParts(1)
    val dim = new ChainBHJ(
      Seq(parts.factStream.output.head), Seq(parts.dimBuilds.head.output.head), LeftOuter,
      GpuBuildRight, None, parts.factJoin, StubPlan("Intervening",
        Seq(attr("dx", IntegerType))), false)
    val result = BroadcastJoinChainAdapter.checkEligibility(dim, LinkRole.DimLookup, "live")
    assert(result.left.exists(_.reason.contains("build side is not the broadcast exchange")))
  }

  test("adapter claims broadcast hash joins and nothing else") {
    val parts = new ChainParts(1)
    assert(BroadcastJoinChainAdapter.canHandle(parts.top))
    assert(!BroadcastJoinChainAdapter.canHandle(parts.factStream),
      "the registry must not claim arbitrary plan nodes")
  }

  test("LORE-tagged interior node forces the wrapper's stock fallback") {
    val parts = new ChainParts(1)
    val shape = OperatorChainRule.analyze(parts.top).right.get
    val wrapper = OperatorChainRule.rewrite(shape)
    // Tag an interior node the way GpuLore.tagForLore does: the dump-path tag rides the node
    // whose data should be dumped.
    parts.factJoin.setTagValue(com.nvidia.spark.rapids.lore.GpuLore.LORE_DUMP_PATH_TAG,
      "loreId-1")
    assert(parts.factJoin.getTagValue(
      com.nvidia.spark.rapids.lore.GpuLore.LORE_DUMP_PATH_TAG).isDefined,
      "the interior node carries the LORE dump tag")
    // The wrapper's LIVE gate (provable on the bare JVM — the gate decision precedes any
    // GPU work): with a dump tag on an interior node, executing the wrapper must NOT
    // compile a chain — the dump must see the real joins. The tagged call therefore takes
    // child.executeColumnar(), whose failure mode differs from the chain path's; a NPE from
    // SparkPlan.session() on the never-initialized stub proves the stock child path ran
    // (the chain path would instead fail building chain state, not touching the session).
    val thrown = intercept[Throwable] {
      wrapper.internalDoExecuteColumnar().collect()
    }
    // Walk to the root cause.
    var root = thrown
    while (root.getCause != null) root = root.getCause
    assert(root.isInstanceOf[NullPointerException],
      s"the tagged wrapper must fall back to the stock child path (session-less stub " +
        s"NPE), not build a chain pipeline; got ${root.getClass.getName}")
  }
}
