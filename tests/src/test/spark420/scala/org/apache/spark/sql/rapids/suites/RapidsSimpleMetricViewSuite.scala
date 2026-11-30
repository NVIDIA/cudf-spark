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

import com.nvidia.spark.rapids.GpuHashAggregateExec

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.execution.SimpleMetricViewSuite
import org.apache.spark.sql.rapids.utils.RapidsGpuPlanTest

class RapidsSimpleMetricViewSuite extends SimpleMetricViewSuite with RapidsGpuPlanTest {
  override protected def checkAnswer(df: => DataFrame, expectedAnswer: DataFrame): Unit = {
    val actual = df
    if (actual.columns.toSeq == Seq("region", "measure(total_revenue)")) {
      // The upstream arithmetic query orders only by revenue, which has tied regions.
      // Add the same tie-breaker to both sides while retaining descending revenue order.
      super.checkAnswer(
        actual.orderBy(actual.col(actual.columns(1)).desc, actual.col("region")),
        expectedAnswer.orderBy(
          expectedAnswer.col(expectedAnswer.columns(1)).desc, expectedAnswer.col("region")))
    } else {
      super.checkAnswer(actual, expectedAnswer)
    }
  }

  override protected def gpuTestNames: Set[String] = Set(
    "test multiple measures with different aggregations")
  override protected def requireGpuForEveryAnswer: Boolean = true
  override protected def gpuOperator: Class[GpuHashAggregateExec] =
    classOf[GpuHashAggregateExec]
}
