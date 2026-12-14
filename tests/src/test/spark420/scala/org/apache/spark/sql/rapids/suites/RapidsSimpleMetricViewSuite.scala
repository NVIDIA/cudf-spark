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

import com.nvidia.spark.rapids.{GpuExec, GpuHashAggregateExec, ShimLoaderTemp}

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.execution.SimpleMetricViewSuite
import org.apache.spark.sql.rapids.utils.{BackendTestSettings, RapidsQueryTestUtil,
  RapidsSQLTestsTrait}

class RapidsSimpleMetricViewSuite extends SimpleMetricViewSuite with RapidsSQLTestsTrait {
  override protected def suiteSettings: BackendTestSettings = RapidsSimpleMetricViewSuite

  override protected def checkAnswer(df: => DataFrame, expectedAnswer: DataFrame): Unit = {
    val actual = df
    if (actual.columns.toSeq == Seq("region", "measure(total_revenue)")) {
      // Preserve the original query's descending order; only tied regions may swap places.
      val actualRows = actual.collect().toSeq
      val plan = actual.queryExecution.executedPlan
      val helper = ShimLoaderTemp.newAdaptiveSparkPlanHelperShim()
      val gpuNodes = helper.collect(plan) { case node: GpuExec => node }
      assert(gpuNodes.exists(_.isInstanceOf[GpuHashAggregateExec]),
        s"No GPU aggregation for metric view: $plan")
      info("Metric view GPU execution: " +
        gpuNodes.map(_.getClass.getSimpleName).distinct.mkString(", "))
      val expectedRows = expectedAnswer.collect().toSeq
      val revenues = Seq(1900.0, 1900.0, 1100.0, 1100.0)
      assert(actualRows.map(_.getDouble(1)) == revenues)
      assert(expectedRows.map(_.getDouble(1)) == revenues)
      RapidsQueryTestUtil.sameRows(expectedRows, actualRows, isSorted = false).foreach { error =>
        fail(error)
      }
    } else {
      super.checkAnswer(actual, expectedAnswer)
    }
  }
}

object RapidsSimpleMetricViewSuite extends BackendTestSettings {
  override def strictGpuValidation: Boolean = true

  enableSuite[RapidsSimpleMetricViewSuite]
}
