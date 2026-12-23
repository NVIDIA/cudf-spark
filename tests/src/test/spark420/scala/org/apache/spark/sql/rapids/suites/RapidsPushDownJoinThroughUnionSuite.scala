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
{"spark":["420"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import com.nvidia.spark.rapids.GpuUnionExec

import org.apache.spark.sql.{DataFrame, PushDownJoinThroughUnionSuite, Row}
import org.apache.spark.sql.catalyst.optimizer.PushDownJoinThroughUnion
import org.apache.spark.sql.catalyst.plans.logical.Join
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.joins.BaseJoinExec
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.{GpuBroadcastHashJoinExec,
  GpuBroadcastNestedLoopJoinExecBase, GpuJoinExec}
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsPushDownJoinThroughUnionSuite
    extends PushDownJoinThroughUnionSuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsPushDownJoinThroughUnionSuite

  override protected def checkAnswer(df: => DataFrame, expectedAnswer: Seq[Row]): Unit = {
    lazy val result = df
    super.checkAnswer(result, expectedAnswer)

    // AQE permits CPU broadcast joins in strict mode. Check each inherited result query.
    // The exchange-reuse test calls collect directly and checks its stage shape instead.
    val plan = result.queryExecution.executedPlan
    val unions = collect(plan) { case union: GpuUnionExec => union }
    assert(unions.size == 1, s"Expected one GPU union in:\n$plan")
    val union = unions.head
    val joinTypes = result.queryExecution.analyzed.collect { case join: Join => join.joinType }
    assert(joinTypes.size == 1, s"Expected one analyzed join in:\n${result.queryExecution}")
    val expectedJoinType = joinTypes.head

    def joins(subtree: SparkPlan): Seq[SparkPlan] = collect(subtree) {
      case join: GpuJoinExec => join
      case join: GpuBroadcastNestedLoopJoinExecBase => join
      case join: BaseJoinExec => join
    }

    val pushdownDisabled = SQLConf.get.optimizerExcludedRules.exists { rules =>
      rules.split(",").map(_.trim).contains(classOf[PushDownJoinThroughUnion].getName)
    }
    if (pushdownDisabled) {
      val resultJoins = joins(plan)
      assert(resultJoins.size == 1, s"Expected one join above the GPU union in:\n$plan")
      assert(resultJoins.exists {
        case join: GpuBroadcastHashJoinExec if join.joinType == expectedJoinType =>
          exists(join)(_ eq union)
        case _ => false
      }, s"Expected a GPU broadcast $expectedJoinType join above the union in:\n$plan")
    } else {
      assert(joins(plan).size == union.children.size,
        s"Expected all joins to be inside GPU union branches in:\n$plan")
      union.children.foreach { branch =>
        val branchJoins = joins(branch)
        assert(branchJoins.size == 1 && branchJoins.exists {
          case join: GpuBroadcastHashJoinExec => join.joinType == expectedJoinType
          case _ => false
        }, s"Expected one GPU broadcast $expectedJoinType join in every union branch:\n$plan")
      }
    }
  }
}

object RapidsPushDownJoinThroughUnionSuite
    extends SuiteTestSettings[RapidsPushDownJoinThroughUnionSuite](strictGpuValidation = true)
