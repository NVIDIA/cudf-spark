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

import com.nvidia.spark.rapids.window.GpuWindowBaseExec
import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanHelper
import org.apache.spark.sql.execution.window.SegmentTreeWindowFunctionSuite
import org.apache.spark.sql.execution.window.WindowExec
import org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
import org.apache.spark.sql.rapids.utils.RapidsSQLTestsTrait

class RapidsSegmentTreeWindowFunctionSuite
  extends SegmentTreeWindowFunctionSuite with RapidsSQLTestsTrait with AdaptiveSparkPlanHelper {

  private def capturePlans(body: => Any): Seq[SparkPlan] = {
    ExecutionPlanCaptureCallback.startCapture()
    try {
      body
      ExecutionPlanCaptureCallback.getResultsWithTimeout(30000).toSeq
    } finally {
      ExecutionPlanCaptureCallback.endCapture()
    }
  }

  private def appendAllowedNonGpu(extra: String)(body: => Any): Any = {
    val key = "spark.rapids.sql.test.allowedNonGpu"
    withSQLConf(key -> s"${spark.conf.get(key)},$extra") {
      body
    }
  }

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      testName match {
        case "Date / Timestamp MIN/MAX" |
            "-- RANGE Timestamp with INTERVAL offset (MAX)" =>
          // #43: the make_interval/CalendarIntervalType fixture expressions are
          // generated on CPU inside ProjectExec below the hash-partitioning
          // shuffle; #17163 keeps that shuffle on CPU over the CPU Project under
          // AQE. Allowlisting ProjectExec skips strict expression checks inside
          // those ProjectExec nodes for these two tests only; the window operator
          // itself (GpuWindowBaseExec) and GpuSortExec remain strictly enforced.
          appendAllowedNonGpu("ProjectExec,ShuffleExchangeExec,AQEShuffleReadExec") {
            val plans = capturePlans(testFun)
            assert(plans.nonEmpty,
              s"Expected at least one captured executed plan for '$testName'")
            assert(plans.exists(p => exists(p)(_.isInstanceOf[GpuWindowBaseExec])),
              s"Expected a GpuWindowBaseExec in captured plans for '$testName'")
            assert(!plans.exists(p => exists(p)(_.isInstanceOf[WindowExec])),
              s"Unexpected CPU WindowExec in captured plans for '$testName'")
          }
        case "a -- legacy ScalaUDAF falls back cleanly (no seg-tree merge)" |
            "b -- typed Aggregator falls back cleanly (no seg-tree merge)" =>
          // #13412: upstream explicitly validates UDAF/Aggregator fallback safety;
          // the window aggregate itself stays on CPU WindowExec while the
          // surrounding GpuSortExec/GpuColumnarExchange remain under strict
          // GPU validation.
          appendAllowedNonGpu("WindowExec") {
            testFun
          }
        case _ => testFun
      }
    }
  }
}
