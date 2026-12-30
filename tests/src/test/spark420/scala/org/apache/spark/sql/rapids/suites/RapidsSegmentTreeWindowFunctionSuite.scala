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
{"spark":["420"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.execution.window.SegmentTreeWindowFunctionSuite
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsSegmentTreeWindowFunctionSuite
    extends SegmentTreeWindowFunctionSuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsSegmentTreeWindowFunctionSuite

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
          // those ProjectExec nodes for these two tests only; WindowExec and
          // SortExec remain strictly enforced on GPU by strictGpuValidation.
          appendAllowedNonGpu("ProjectExec,ShuffleExchangeExec,AQEShuffleReadExec") {
            testFun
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

object RapidsSegmentTreeWindowFunctionSuite
    extends SuiteTestSettings[RapidsSegmentTreeWindowFunctionSuite](strictGpuValidation = true) {
  private val binaryMinMax = KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/6299 - " +
    "Recovery: re-enable when GPU windows support BinaryType MIN/MAX; P2")
  suite
    .exclude("a -- BinaryType MIN/MAX cross-block merge", binaryMinMax)
    .exclude("b -- BinaryType empty/NULL/single-zero distinction", binaryMinMax)
    .exclude("c -- BinaryType unsigned lexicographic ordering", binaryMinMax)
}
