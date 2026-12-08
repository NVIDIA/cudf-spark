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
{"spark":["420"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import com.nvidia.spark.rapids.GpuFilterExec
import com.nvidia.spark.rapids.shims.GpuWindowGroupLimitExec
import com.nvidia.spark.rapids.window.GpuWindowBaseExec
import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.Row
import org.apache.spark.sql.execution.RemoveRedundantWindowGroupLimitsSuite
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.window.WindowGroupLimitExec
import org.apache.spark.sql.functions.lit
import org.apache.spark.sql.rapids.utils.RapidsSQLTestsTrait

class RapidsRemoveRedundantWindowGroupLimitsSuite
  extends RemoveRedundantWindowGroupLimitsSuite with RapidsSQLTestsTrait {

  private def countExecs(plan: SparkPlan)(pf: PartialFunction[SparkPlan, Any]): Int =
    collectWithSubqueries(plan)(pf).length

  private def checkGpuWindowGroupLimits(
      query: String,
      expected: Seq[Row],
      optEnabled: String,
      expectedGpuCount: Int): Unit = {
    withSQLConf("spark.cudf.sql.window.groupLimit.opt.enabled" -> optEnabled) {
      val df = sql(query)
      // Execute on GPU and verify the result matches the CPU-computed answer.
      checkAnswer(df, expected)
      val plan = df.queryExecution.executedPlan
      // No CPU WindowGroupLimitExec may remain anywhere in the plan.
      assert(countExecs(plan) { case _: WindowGroupLimitExec => () } == 0,
        s"Unexpected CPU WindowGroupLimitExec in plan:\n$plan")
      // The window itself and the rank filter must run on GPU.
      assert(exists(plan)(_.isInstanceOf[GpuWindowBaseExec]),
        s"Expected a GpuWindowBaseExec in plan:\n$plan")
      assert(exists(plan)(_.isInstanceOf[GpuFilterExec]),
        s"Expected a GpuFilterExec in plan:\n$plan")
      val gpuCount = countExecs(plan) { case _: GpuWindowGroupLimitExec => () }
      assert(gpuCount == expectedGpuCount,
        s"Expected $expectedGpuCount GpuWindowGroupLimitExec but found $gpuCount in plan:\n$plan")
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

            // CPU expected answers (RAPIDS disabled for these collects only).
            val expected1 = withSQLConf("spark.rapids.sql.enabled" -> "false") {
              spark.sql(query1).collect().toSeq
            }
            val expected2 = withSQLConf("spark.rapids.sql.enabled" -> "false") {
              spark.sql(query2).collect().toSeq
            }

            // Optimization disabled: same counts as the upstream CPU contract.
            checkGpuWindowGroupLimits(query1, expected1, "false", 1)
            checkGpuWindowGroupLimits(query2, expected2, "false", 2)
            // Optimization enabled (default): redundant Final limits are removed.
            checkGpuWindowGroupLimits(query1, expected1, "true", 0)
            checkGpuWindowGroupLimits(query2, expected2, "true", 1)
          }
        case _ => testFun
      }
    }
  }
}
