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

import scala.collection.mutable.ArrayBuffer

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{
  Attribute,
  Expression,
  If,
  Literal,
  NamedExpression
}
import org.apache.spark.sql.catalyst.plans.logical.Range
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.execution.{
  BinaryExecNode,
  FilterExec,
  InSubqueryExec => SparkInSubqueryExec,
  LeafExecNode,
  RangeExec,
  ReusedSubqueryExec,
  SparkPlan,
  SubqueryExec,
  UnionExec
}
import org.apache.spark.sql.execution.exchange.BroadcastExchangeExec
import org.apache.spark.sql.execution.joins.HashedRelationBroadcastMode
import org.apache.spark.sql.vectorized.ColumnarBatch

class PlanUtilsSuite extends AnyFunSuite {

  private val testTag = TreeNodeTag[String]("rapids.planUtils.testTag")

  private case class TestBinaryExec(left: SparkPlan, right: SparkPlan) extends BinaryExecNode {
    override def output: Seq[Attribute] = left.output
    override protected def doExecute(): RDD[InternalRow] =
      throw new UnsupportedOperationException("test-only node")
    override protected def withNewChildrenInternal(
        newLeft: SparkPlan, newRight: SparkPlan): TestBinaryExec =
      copy(left = newLeft, right = newRight)
  }

  private case class TestGpuLeafExec(output: Seq[Attribute])
      extends LeafExecNode with GpuExec {
    override protected def doExecute(): RDD[InternalRow] =
      throw new UnsupportedOperationException("test-only node")
    override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] =
      throw new UnsupportedOperationException("test-only node")
  }

  private case class TestGpuBinaryExec(
      left: SparkPlan,
      right: SparkPlan,
      goals: Seq[CoalesceGoal])
      extends BinaryExecNode with GpuExec {
    override def output: Seq[Attribute] = left.output
    override def childrenCoalesceGoal: Seq[CoalesceGoal] = goals
    override protected def doExecute(): RDD[InternalRow] =
      throw new UnsupportedOperationException("test-only node")
    override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] =
      throw new UnsupportedOperationException("test-only node")
    override protected def withNewChildrenInternal(
        newLeft: SparkPlan, newRight: SparkPlan): TestGpuBinaryExec =
      copy(left = newLeft, right = newRight)
  }

  private def newRange(end: Long = 10L): RangeExec =
    RangeExec(Range(0L, end, 1L, Some(1)))

  private def newBroadcastExchange(child: SparkPlan): BroadcastExchangeExec =
    BroadcastExchangeExec(HashedRelationBroadcastMode(child.output), child)

  test("mapChildren preserves identity for LeafLike without invoking callback") {
    val leaf = newRange()
    var invoked = false
    val result = PlanUtils.mapChildren(leaf) { c =>
      invoked = true
      c
    }
    assert(result eq leaf)
    assert(!invoked)
  }

  test("mapChildren preserves identity and tags for UnaryLike") {
    val leaf = newRange(10L)
    val filter = FilterExec(Literal.TrueLiteral, leaf)
    filter.setTagValue(testTag, "unary-tag")

    val unchanged = PlanUtils.mapChildren(filter)(identity)
    assert(unchanged eq filter)

    val replacement = newRange(20L)
    val updated = PlanUtils.mapChildren(filter)(_ => replacement)
    assert(updated ne filter)
    assert(updated.asInstanceOf[FilterExec].child eq replacement)
    assert(updated.getTagValue(testTag).contains("unary-tag"))
  }

  test("mapChildren handles BinaryLike unchanged, single-side, and both-side updates") {
    val left = newRange(1L)
    val right = newRange(2L)
    val bin = TestBinaryExec(left, right)
    bin.setTagValue(testTag, "binary-tag")

    val unchanged = PlanUtils.mapChildren(bin)(identity)
    assert(unchanged eq bin)

    val newLeft = newRange(10L)
    val leftOnly = PlanUtils.mapChildren(bin)(c => if (c eq left) newLeft else c)
    assert(leftOnly ne bin)
    assert(leftOnly.asInstanceOf[TestBinaryExec].left eq newLeft)
    assert(leftOnly.asInstanceOf[TestBinaryExec].right eq right)
    assert(leftOnly.getTagValue(testTag).contains("binary-tag"))

    val newRight = newRange(20L)
    val rightOnly = PlanUtils.mapChildren(bin)(c => if (c eq right) newRight else c)
    assert(rightOnly ne bin)
    assert(rightOnly.asInstanceOf[TestBinaryExec].left eq left)
    assert(rightOnly.asInstanceOf[TestBinaryExec].right eq newRight)
    assert(rightOnly.getTagValue(testTag).contains("binary-tag"))

    val both = PlanUtils.mapChildren(bin)(c => if (c eq left) newLeft else newRight)
    assert(both ne bin)
    assert(both.asInstanceOf[TestBinaryExec].left eq newLeft)
    assert(both.asInstanceOf[TestBinaryExec].right eq newRight)
  }

  test("mapChildren handles variable-arity UnionExec with empty, Vector, and List children") {
    val emptyUnion = UnionExec(Nil)
    assert(PlanUtils.mapChildren(emptyUnion)(identity) eq emptyUnion)

    val c0 = newRange(0L)
    val c1 = newRange(1L)
    val c2 = newRange(2L)
    val c3 = newRange(3L)

    // Use a non-IndexedSeq List to verify linear iteration and prefix preservation.
    val listUnion = UnionExec(List(c0, c1, c2, c3))
    listUnion.setTagValue(testTag, "union-tag")

    assert(PlanUtils.mapChildren(listUnion)(identity) eq listUnion)

    // Replace only index 0.
    val r0 = newRange(100L)
    val updatedFirst = PlanUtils.mapChildren(listUnion)(c => if (c eq c0) r0 else c)
    assert(updatedFirst ne listUnion)
    assert(updatedFirst.children.length == 4)
    assert(updatedFirst.children(0) eq r0)
    assert(updatedFirst.children(1) eq c1)
    assert(updatedFirst.children(2) eq c2)
    assert(updatedFirst.children(3) eq c3)
    assert(updatedFirst.getTagValue(testTag).contains("union-tag"))

    // Replace only index 2 (k > 0) to verify prefix copy and ordering.
    val r2 = newRange(200L)
    val updatedMiddle = PlanUtils.mapChildren(listUnion)(c => if (c eq c2) r2 else c)
    assert(updatedMiddle ne listUnion)
    assert(updatedMiddle.children.length == 4)
    assert(updatedMiddle.children(0) eq c0)
    assert(updatedMiddle.children(1) eq c1)
    assert(updatedMiddle.children(2) eq r2)
    assert(updatedMiddle.children(3) eq c3)
    assert(updatedMiddle.getTagValue(testTag).contains("union-tag"))

    // Replace multiple non-adjacent children (indices 1 and 3).
    val r1 = newRange(101L)
    val r3 = newRange(103L)
    val updatedMulti = PlanUtils.mapChildren(listUnion)(c =>
      if (c eq c1) r1 else if (c eq c3) r3 else c)
    assert(updatedMulti ne listUnion)
    assert(updatedMulti.children(0) eq c0)
    assert(updatedMulti.children(1) eq r1)
    assert(updatedMulti.children(2) eq c2)
    assert(updatedMulti.children(3) eq r3)
  }

  test("mapChildren supports generic TreeNode including TernaryLike expressions") {
    val pred = Literal.TrueLiteral
    val trueVal = Literal(1)
    val falseVal = Literal(2)
    val expr: Expression = If(pred, trueVal, falseVal)

    assert(PlanUtils.mapChildren(expr)(identity) eq expr)

    val newFalse = Literal(3)
    val updated = PlanUtils.mapChildren(expr)(e =>
      if (e eq falseVal) newFalse else e).asInstanceOf[If]
    assert(updated ne expr)
    assert(updated.predicate eq pred)
    assert(updated.trueValue eq trueVal)
    assert(updated.falseValue eq newFalse)
  }

  test("foreachWithSubqueries and tagAqeQueryStageExchanges traverse List children, " +
      "nested subqueries, and ReusedSubqueryExec") {
    val mainLeaf = newRange(1L)
    val mainExchange = newBroadcastExchange(mainLeaf)

    val nestedSubLeaf = newRange(2L)
    val nestedSubExchange = newBroadcastExchange(nestedSubLeaf)
    val nestedSubquery = SubqueryExec("nested_sub", nestedSubExchange)
    val nestedInSub = SparkInSubqueryExec(
      nestedSubLeaf.output.head, nestedSubquery, NamedExpression.newExprId)

    val outerSubLeaf = newRange(3L)
    val outerSubFilter = FilterExec(nestedInSub, outerSubLeaf)
    val outerSubExchange = newBroadcastExchange(outerSubFilter)
    val outerSubquery = SubqueryExec("outer_sub", outerSubExchange)
    val outerInSub = SparkInSubqueryExec(
      mainLeaf.output.head, outerSubquery, NamedExpression.newExprId)

    val reusedLeaf = newRange(4L)
    val reusedExchange = newBroadcastExchange(reusedLeaf)
    val reusedTarget = SubqueryExec("reused_target", reusedExchange)
    val reusedWrapper = ReusedSubqueryExec(reusedTarget)
    val reusedInSub = SparkInSubqueryExec(
      mainLeaf.output.head, reusedWrapper, NamedExpression.newExprId)

    val filterWithOuter = FilterExec(outerInSub, mainExchange)
    val filterWithReused = FilterExec(reusedInSub, newRange(5L))
    val binaryBranch = TestBinaryExec(filterWithOuter, filterWithReused)
    val extraLeaf = newRange(6L)
    val root = UnionExec(List(binaryBranch, extraLeaf))

    val visited = ArrayBuffer.empty[SparkPlan]
    PlanUtils.foreachWithSubqueries(root) { node =>
      visited += node
    }

    assert(visited.exists(_ eq root))
    assert(visited.exists(_ eq binaryBranch))
    assert(visited.exists(_ eq extraLeaf))
    assert(visited.exists(_ eq mainExchange))
    assert(visited.exists(_ eq outerSubExchange))
    assert(visited.exists(_ eq nestedSubExchange))
    assert(visited.exists(_ eq reusedWrapper))
    assert(visited.exists(_ eq reusedTarget))
    assert(visited.exists(_ eq reusedExchange))

    GpuTransitionOverrides.tagAqeQueryStageExchanges(root)
    val tag = GpuTransitionOverrides.aqeQueryStageExchange
    assert(mainExchange.getTagValue(tag).contains(true))
    assert(outerSubExchange.getTagValue(tag).contains(true))
    assert(nestedSubExchange.getTagValue(tag).contains(true))
    assert(reusedExchange.getTagValue(tag).contains(true))
    assert(mainLeaf.getTagValue(tag).isEmpty)
    assert(root.getTagValue(tag).isEmpty)
  }

  test("GpuTransitionOverrides recursive passes preserve unchanged plan references") {
    val overrides = new GpuTransitionOverrides()
    overrides.rapidsConf = new RapidsConf(Map.empty[String, String])

    val leaf1 = newRange(1L)
    val leaf2 = newRange(2L)
    val cpuPlan: SparkPlan = UnionExec(List(
      FilterExec(Literal.TrueLiteral, leaf1),
      TestBinaryExec(leaf1, leaf2)))

    assert(overrides.optimizeGpuPlanTransitions(cpuPlan) eq cpuPlan)
    assert(overrides.optimizeAdaptiveTransitions(cpuPlan, None) eq cpuPlan)
    assert(overrides.fixupHostColumnarTransitions(cpuPlan) eq cpuPlan)
    assert(overrides.optimizeCoalesce(cpuPlan) eq cpuPlan)
    assert(overrides.insertCoalesce(cpuPlan) eq cpuPlan)
  }

  test("insertCoalesce preserves identity on all-null goals and wraps only non-null goals") {
    val overrides = new GpuTransitionOverrides()
    overrides.rapidsConf = new RapidsConf(Map.empty[String, String])

    val attrs = newRange(1L).output
    val left = TestGpuLeafExec(attrs)
    val right = TestGpuLeafExec(attrs)

    val noGoalExec = TestGpuBinaryExec(left, right, Seq(null, null))
    val unchanged = overrides.insertCoalesce(noGoalExec)
    assert(unchanged eq noGoalExec)

    val mixedGoalExec = TestGpuBinaryExec(left, right, Seq(null, RequireSingleBatch))
    val mixedResult = overrides.insertCoalesce(mixedGoalExec).asInstanceOf[TestGpuBinaryExec]
    assert(mixedResult ne mixedGoalExec)
    assert(mixedResult.left eq left)
    mixedResult.right match {
      case GpuCoalesceBatches(child, goal) =>
        assert(child eq right)
        assert(goal == RequireSingleBatch)
      case other =>
        fail(s"Expected GpuCoalesceBatches wrapping right child, got $other")
    }

    val targetSizeGoal = TargetSize(1024L)
    val disabledGoalExec = TestGpuBinaryExec(left, right, Seq(targetSizeGoal, RequireSingleBatch))
    val disabledResult = overrides.insertCoalesce(
      disabledGoalExec, disableUntilInput = true).asInstanceOf[TestGpuBinaryExec]
    // TargetSize is skipped when disableUntilInput is true, while RequireSingleBatch is kept.
    assert(disabledResult.left eq left)
    disabledResult.right match {
      case GpuCoalesceBatches(child, goal) =>
        assert(child eq right)
        assert(goal == RequireSingleBatch)
      case other =>
        fail(s"Expected RequireSingleBatch coalesce to remain active, got $other")
    }
  }
}
