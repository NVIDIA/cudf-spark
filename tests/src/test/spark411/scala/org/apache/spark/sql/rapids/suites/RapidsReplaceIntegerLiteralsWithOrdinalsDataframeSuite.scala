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
{"spark":["411","420"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.ReplaceIntegerLiteralsWithOrdinalsDataframeSuite
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsReplaceIntegerLiteralsWithOrdinalsDataframeSuite
    extends ReplaceIntegerLiteralsWithOrdinalsDataframeSuite
    with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsReplaceIntegerLiteralsWithOrdinalsDataframeSuite

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      testName match {
        case "Order/Sort by ordinal - Dataframe" =>
          // #17163: fixUpExchangeOverhead() keeps the range-partitioning shuffle on CPU
          // over the row-based LocalTableScanExec under AQE; GpuSortExec and the
          // GpuRowToColumnar/GpuColumnarToRow boundary remain under strict GPU validation.
          val key = "spark.rapids.sql.test.allowedNonGpu"
          withSQLConf(key -> s"${spark.conf.get(key)},ShuffleExchangeExec,AQEShuffleReadExec") {
            testFun
          }
        case _ => testFun
      }
    }
  }
}

object RapidsReplaceIntegerLiteralsWithOrdinalsDataframeSuite
    extends SuiteTestSettings[RapidsReplaceIntegerLiteralsWithOrdinalsDataframeSuite](
      strictGpuValidation = true)
