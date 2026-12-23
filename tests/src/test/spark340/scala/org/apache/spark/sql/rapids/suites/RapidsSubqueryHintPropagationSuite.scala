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
{"spark":["340","350","400","420"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.{DataFrame, Row, SubqueryHintPropagationSuite}
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanHelper
import org.apache.spark.sql.execution.joins.BaseJoinExec
import org.apache.spark.sql.rapids.execution.{GpuBroadcastNestedLoopJoinExecBase, GpuJoinExec}
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsSubqueryHintPropagationSuite
    extends SubqueryHintPropagationSuite
    with AdaptiveSparkPlanHelper
    with RapidsSQLTestsTrait
    with SharedSuite {
  override protected def suiteSettings = RapidsSubqueryHintPropagationSuite

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      if (testName == "Correlated Exists containing join with hint") {
        // #17163: AQE keeps the object-RDD input's shuffle on CPU. The original hint
        // assertion is logical, and checkAnswer checks the executed joins separately.
        val key = "spark.rapids.sql.test.allowedNonGpu"
        withSQLConf(key -> s"${spark.conf.get(key)},ShuffleExchangeExec,AQEShuffleReadExec") {
          testFun
        }
      } else {
        testFun
      }
    }
  }

  override protected def checkAnswer(df: => DataFrame, expectedAnswer: Seq[Row]): Unit = {
    lazy val actual = df
    super.checkAnswer(actual, expectedAnswer)

    val plan = actual.queryExecution.executedPlan
    // An empty answer can still be produced by a CPU join. Reject that on every
    // result. AQE removing the join entirely leaves no CPU join and still passes.
    // Only nonempty answers must contain a GPU join.
    assert(collectWithSubqueries(plan) { case join: BaseJoinExec => join }.isEmpty,
      s"Unexpected CPU join in the executed plan:\n$plan")
    if (expectedAnswer.nonEmpty) {
      val hasGpuJoin = collect(plan) {
        case _: GpuJoinExec | _: GpuBroadcastNestedLoopJoinExecBase => true
      }.nonEmpty
      assert(hasGpuJoin, s"Expected a GPU join in the executed plan:\n$plan")
    }
  }
}

object RapidsSubqueryHintPropagationSuite
    extends SuiteTestSettings[RapidsSubqueryHintPropagationSuite](strictGpuValidation = true)
