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
{"spark":["350","400","411","420"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import com.nvidia.spark.rapids.shims.GpuWindowGroupLimitExec
import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.Row
import org.apache.spark.sql.execution.RemoveRedundantWindowGroupLimitsSuite
import org.apache.spark.sql.execution.window.{Final, Partial, WindowGroupLimitMode}
import org.apache.spark.sql.functions.lit
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsRemoveRedundantWindowGroupLimitsSuite
    extends RemoveRedundantWindowGroupLimitsSuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsRemoveRedundantWindowGroupLimitsSuite

  private def checkGpuWindowGroupLimits(
      query: String,
      expected: Seq[Row],
      optEnabled: String,
      expectedModes: WindowGroupLimitMode*): Unit = {
    withSQLConf(
        "spark.rapids.sql.enabled" -> "true",
        "spark.rapids.sql.test.enabled" -> suiteSettings.strictGpuValidation.toString,
        "spark.cudf.sql.window.groupLimit.opt.enabled" -> optEnabled) {
      val df = sql(query)
      // Execute on GPU and verify the result matches the CPU-computed answer.
      checkAnswer(df, expected)
      val plan = df.queryExecution.executedPlan
      val modes = collectWithSubqueries(plan) {
        case limit: GpuWindowGroupLimitExec => limit.mode
      }
      assert(modes == expectedModes,
        s"Expected GPU window limit modes $expectedModes but found $modes in plan:\n$plan")
    }
  }

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      testName match {
        case "remove redundant WindowGroupLimits" =>
          // Upstream asserts CPU WindowGroupLimitExec counts (1 and 2). On GPU the
          // equivalent operators are GpuWindowGroupLimitExec; with the redundant-limit
          // optimization enabled (default) RAPIDS drops the redundant Final limits,
          // leaving 0 for query1 and only the Partial limit for query2.
          withTempView("t") {
            spark.range(0, 100).withColumn("value", lit(1)).createOrReplaceTempView("t")
            val query1 =
              """
                |SELECT *
                |FROM (
                |    SELECT id, rank() OVER w AS rn
                |    FROM t
                |    GROUP BY id
                |    WINDOW w AS (PARTITION BY id ORDER BY max(value))
                |)
                |WHERE rn < 3
                |""".stripMargin
            val query2 =
              """
                |SELECT *
                |FROM (
                |    SELECT id, rank() OVER w AS rn
                |    FROM t
                |    GROUP BY id
                |    WINDOW w AS (ORDER BY max(value))
                |)
                |WHERE rn < 3
                |""".stripMargin

            // Spark 3.5 withSQLConf returns Unit. Keep the CPU answers in this scope
            // and enable RAPIDS only inside the GPU checks.
            withSQLConf(
                "spark.rapids.sql.enabled" -> "false",
                "spark.rapids.sql.test.enabled" -> "false") {
              val expected1 = sql(query1).collect().toSeq
              val expected2 = sql(query2).collect().toSeq
              checkGpuWindowGroupLimits(query1, expected1, "false", Final)
              checkGpuWindowGroupLimits(query2, expected2, "false", Final, Partial)
              checkGpuWindowGroupLimits(query1, expected1, "true")
              checkGpuWindowGroupLimits(query2, expected2, "true", Partial)
            }
          }
        case _ => testFun
      }
    }
  }
}

object RapidsRemoveRedundantWindowGroupLimitsSuite
    extends SuiteTestSettings[RapidsRemoveRedundantWindowGroupLimitsSuite](
      strictGpuValidation = true)
