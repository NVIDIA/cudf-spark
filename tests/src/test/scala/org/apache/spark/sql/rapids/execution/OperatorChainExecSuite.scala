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

import org.apache.spark.sql.catalyst.expressions.{AttributeReference, ExprId}
import org.apache.spark.sql.types.{DoubleType, IntegerType, StringType}

import com.nvidia.spark.rapids.chain.{AxisKind, LinkInput, OperatorChainState, OperatorKind,
  OperatorLink, ReshapeSemantics, SpineMap}
import com.nvidia.spark.rapids.jni.JoinChain

/**
 * Non-GPU unit tests for the operator-chain exec's derived metadata and the carrier/adapter
 * contracts the exec relies on. GPU round trips run under the full remote suite.
 */
class OperatorChainExecSuite extends AnyFunSuite {

  private var nextId = 0
  private def attr(name: String, dataType: org.apache.spark.sql.types.DataType)
      : AttributeReference = {
    nextId += 1
    AttributeReference(name, dataType, nullable = true)(ExprId(nextId))
  }

  test("adapter constants mirror the JNI join kinds") {
    assert(JoinChain.JOIN_INNER == 0)
    assert(JoinChain.JOIN_LEFT_OUTER == 1)
    assert(JoinChain.AXIS_IDENTITY == AxisKind.Identity.id)
    assert(JoinChain.AXIS_EXPLICIT == AxisKind.Explicit.id)
    assert(JoinChain.AXIS_STRIDED == AxisKind.Strided.id)
  }

  test("output formula concatenates the replaced join stack's outputs") {
    // GpuHashJoin.output(LeftOuter, spine, dims) is the stock output the chain replaces;
    // assert the ordering and nullability contract against the helper directly.
    val spine = Seq(attr("fa", IntegerType), attr("fb", StringType))
    val dim = Seq(attr("dk", DoubleType))
    val out = GpuHashJoin.output(org.apache.spark.sql.catalyst.plans.LeftOuter, spine,
      dim ++ dim)
    assertResult(4)(out.length)
    assert(out.head.name == "fa")
    assert(out(2).name == "dk")
    assert(out.drop(2).forall(_.nullable), "left-outer dims are nullable")
  }

  test("chain metric names are registered once") {
    assert(OperatorChainExec.CHAIN_LINKS == "chainLinks")
    assert(OperatorChainExec.CHAIN_GATHER_TIME == "chainGatherTime")
  }

  test("carrier records links in spine order and closes idempotently") {
    val state = new OperatorChainState
    state.addSource(10)
    state.addSource(5)
    state.addSource(5)
    state.appendLink(OperatorLink(OperatorKind.JoinOp, ReshapeSemantics.Preserving1to1,
      SpineMap(AxisKind.Identity, null, null, 10), Seq(LinkInput(1, null, null, 2))))
    state.appendLink(OperatorLink(OperatorKind.JoinOp, ReshapeSemantics.Reshaping,
      SpineMap(AxisKind.Explicit, null, null, 7), Seq(LinkInput(2, null, null, 2))))
    assertResult(7)(state.rowCount)
    assertResult(3)(state.sourceCount)
    assertResult(10)(state.sourceRowCount(0))
    assertResult(2)(state.links.size)
    assert(state.links(0).spineMap.numRows == 10)
    assert(state.links(1).spineMap.numRows == 7)
    state.close()
    state.close()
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
