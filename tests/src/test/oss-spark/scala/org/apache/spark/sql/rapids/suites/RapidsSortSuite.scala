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

package org.apache.spark.sql.rapids.suites

import com.nvidia.spark.rapids.{GpuSortExec, ShimLoaderTemp}

import org.apache.spark.sql.Row
import org.apache.spark.sql.execution.SortSuite
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsBaseTrait, SharedSuite, SuiteTestSettings}

class RapidsSortSuite
    extends SortSuite with RapidsSQLTestsBaseTrait with SharedSuite {
  override protected def suiteSettings = RapidsSortSuite

  import testImplicits._

  testRapids("basic sorting query uses GpuSortExec") {
    val df = Seq(("Hello", 4, 2.0), ("Hello", 1, 1.0), ("World", 8, 3.0))
      .toDF("a", "b", "c")
      .sort($"a".asc, $"b".asc)

    assert(df.collect().toSeq === Seq(
      Row("Hello", 1, 1.0),
      Row("Hello", 4, 2.0),
      Row("World", 8, 3.0)))

    val helper = ShimLoaderTemp.newAdaptiveSparkPlanHelperShim()
    val gpuSorts = helper.collect(df.queryExecution.executedPlan) {
      case sort: GpuSortExec => sort
    }
    assert(gpuSorts.nonEmpty, s"Expected GpuSortExec in plan:\n${df.queryExecution.executedPlan}")
  }

  testRapids("sort followed by limit query uses GpuTopN") {
    withSQLConf(SQLConf.ADAPTIVE_EXECUTION_ENABLED.key -> "false") {
      val df = (1 to 100).map(Tuple1(_)).toDF("a").sort($"a".desc).limit(10)
      assert(df.collect().toSeq === (100 to 91 by -1).map(v => Row(v)))

      RapidsTopNChecks.assertTopN(df, getExecutedPlan(df))
    }
  }
}

object RapidsSortSuite
    extends SuiteTestSettings[RapidsSortSuite](strictGpuValidation = false) {
  suite
    .exclude("basic sorting using ExternalSort",
      ADJUST_UT("Replaced by testRapids query-level version that checks GpuSortExec."))
    .exclude("sorting all nulls",
      WONT_FIX_ISSUE("Direct CPU SortExec SparkPlanTest, not a GPU execution path."))
    .exclude("sort followed by limit",
      ADJUST_UT("Replaced by testRapids query-level version that checks GpuTopN."))
    .exclude("sorting does not crash for large inputs",
      WONT_FIX_ISSUE("Direct CPU SortExec spill-path SparkPlanTest, not a GPU execution path."))
    .exclude("sorting updates peak execution memory",
      WONT_FIX_ISSUE("CPU memory metric test; not applicable to GPU sort execution."))
    .exclude("SPARK-33260: sort order is a Stream",
      WONT_FIX_ISSUE("Direct CPU SortExec SparkPlanTest, not a GPU execution path."))
    .excludeByPrefix("sorting on ",
      WONT_FIX_ISSUE("Direct CPU SortExec SparkPlanTest, not a GPU execution path."))
}
