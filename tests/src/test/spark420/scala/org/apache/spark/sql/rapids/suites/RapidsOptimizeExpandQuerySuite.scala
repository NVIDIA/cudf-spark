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

import com.nvidia.spark.rapids.{GpuExpandExec, GpuHashAggregateExec}

import org.apache.spark.sql.OptimizeExpandQuerySuite
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Expand}
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanHelper
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsOptimizeExpandQuerySuite
    extends OptimizeExpandQuerySuite
    with RapidsSQLTestsTrait
    with AdaptiveSparkPlanHelper
    with SharedSuite {
  override protected def suiteSettings = RapidsOptimizeExpandQuerySuite

  testRapids("pre-aggregation executes on GPU below Expand") {
    // Use the original pure count-distinct query and fixture, with an optimization-off control.
    withTempView("t") {
      spark.range(10000).selectExpr(
        "id % 100 as key",
        "cast(id % 50 as int) as col1",
        "cast(id % 30 as int) as col2",
        "cast(id % 20 as int) as col3",
        "cast(id % 10 as int) as col4",
        "cast(id % 5 as int) as col5",
        "cast(id as double) as value",
        "cast(id as int) as id_val").createOrReplaceTempView("t")
      val query = "SELECT key, count(distinct col1), count(distinct col2), " +
        "count(distinct col3), count(distinct col4), count(distinct col5) FROM t GROUP BY key"
      val expected = withSQLConf("spark.rapids.sql.enabled" -> "false",
        SQLConf.OPTIMIZE_EXPAND_RATIO.key -> "-1") {
        sql(query).collect().toSeq
      }
      Seq(false, true).foreach { enabled =>
        withSQLConf(SQLConf.OPTIMIZE_EXPAND_RATIO.key -> (if (enabled) "2" else "-1")) {
          val df = sql(query)
          val logicalExpands = df.queryExecution.optimizedPlan.collect {
            case expand: Expand => expand
          }
          assert(logicalExpands.nonEmpty)
          assert(logicalExpands.exists(_.child.isInstanceOf[Aggregate]) == enabled)
          checkAnswer(df, expected)
          val gpuExpands = collect(df.queryExecution.executedPlan) {
            case expand: GpuExpandExec => expand
          }
          assert(gpuExpands.nonEmpty)
          val hasGpuPreAggregate = gpuExpands.exists { expand =>
            collect(expand.child) { case agg: GpuHashAggregateExec => agg }.nonEmpty
          }
          assert(hasGpuPreAggregate == enabled, df.queryExecution.executedPlan.toString)
        }
      }
    }
  }
}

object RapidsOptimizeExpandQuerySuite
    extends SuiteTestSettings[RapidsOptimizeExpandQuerySuite](strictGpuValidation = true)
