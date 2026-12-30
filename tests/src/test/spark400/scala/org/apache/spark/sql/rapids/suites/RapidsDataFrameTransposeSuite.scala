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
{"spark":["400","411","420"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.DataFrameTransposeSuite
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsDataFrameTransposeSuite
    extends DataFrameTransposeSuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsDataFrameTransposeSuite

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      testName match {
        case "transpose with default index column" |
            "transpose with specified index column" =>
          // #17163: ResolveTranspose collects the source rows through a
          // range-partitioning shuffle over the row-based LocalTableScanExec;
          // fixUpExchangeOverhead() keeps that shuffle on CPU under AQE, while
          // GpuSortExec and GpuProjectExec inside ResolveTranspose remain
          // under strict GPU validation.
          val key = "spark.rapids.sql.test.allowedNonGpu"
          withSQLConf(key -> s"${spark.conf.get(key)},ShuffleExchangeExec,AQEShuffleReadExec") {
            testFun
          }
        case _ => testFun
      }
    }
  }
}

object RapidsDataFrameTransposeSuite
    extends SuiteTestSettings[RapidsDataFrameTransposeSuite](strictGpuValidation = true)
