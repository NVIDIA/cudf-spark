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

import com.nvidia.spark.rapids.GpuUnionExec

import org.apache.spark.sql.PushDownJoinThroughUnionSuite
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.GpuBroadcastHashJoinExec
import org.apache.spark.sql.rapids.utils.RapidsSQLTestsTrait

class RapidsPushDownJoinThroughUnionSuite
  extends PushDownJoinThroughUnionSuite with RapidsSQLTestsTrait {
  import testImplicits._

  testRapids("broadcast join executes on GPU in every union branch") {
    // Preserve the original two-branch query and verify the rule-disabled plan as a control.
    withTempView("fact1", "fact2", "dim") {
      Seq((1, "a"), (2, "b")).toDF("id", "val1").createOrReplaceTempView("fact1")
      Seq((3, "c"), (4, "d")).toDF("id", "val1").createOrReplaceTempView("fact2")
      Seq((1, "x"), (2, "y"), (3, "z")).toDF("id", "label")
        .createOrReplaceTempView("dim")
      val query = "SELECT f.id, f.val1, d.label FROM " +
        "(SELECT * FROM fact1 UNION ALL SELECT * FROM fact2) f JOIN dim d ON f.id = d.id"
      val expected = withSQLConf("spark.rapids.sql.enabled" -> "false") {
        sql(query).collect().toSeq
      }
      Seq(false, true).foreach { enabled =>
        val excludedRule = if (enabled) "" else {
          "org.apache.spark.sql.catalyst.optimizer.PushDownJoinThroughUnion"
        }
        withSQLConf(SQLConf.AUTO_BROADCASTJOIN_THRESHOLD.key -> "10485760",
          SQLConf.OPTIMIZER_EXCLUDED_RULES.key -> excludedRule) {
          val df = sql(query)
          checkAnswer(df, expected)
          val plan = df.queryExecution.executedPlan
          val unions = collect(plan) { case union: GpuUnionExec => union }
          assert(unions.size == 1, plan.toString)
          assert(unions.head.children.size == 2)
          unions.head.children.foreach { branch =>
            val joins = collect(branch) { case join: GpuBroadcastHashJoinExec => join }
            assert(joins.nonEmpty == enabled, plan.toString)
          }
          if (!enabled) {
            val joinsAboveUnion = collect(plan) {
              case join: GpuBroadcastHashJoinExec if collect(join) {
                case union: GpuUnionExec => union
              }.nonEmpty => join
            }
            assert(joinsAboveUnion.size == 1, plan.toString)
          }
        }
      }
    }
  }
}
