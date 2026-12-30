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
{"spark":["400","420"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.InlineTableParsingImprovementsSuite
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsInlineTableParsingImprovementsSuite
    extends InlineTableParsingImprovementsSuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsInlineTableParsingImprovementsSuite

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      testName match {
        case "Insert Into Values optimization - Basic literals." |
            "Insert Into Values optimization - Basic literals & expressions." |
            "Insert Into Values with defaults." =>
          // These tests check eager parsing and equivalent INSERT results in both modes.
          // Keep their CHAR/VARCHAR/default-valued fixture and all original assertions.
          // Permit CPU projects and scans for the fixture's CHAR/VARCHAR checks and
          // default-sensitive reads (#8324, #11233, #9766).
          val key = "spark.rapids.sql.test.allowedNonGpu"
          val cpuExecs = Seq("ProjectExec", "ColumnarToRowExec", "FileSourceScanExec")
          withSQLConf(key -> (spark.conf.get(key).split(",").toSeq ++ cpuExecs).mkString(",")) {
            testFun
          }
        case _ => testFun
      }
    }
  }
}

object RapidsInlineTableParsingImprovementsSuite
    extends SuiteTestSettings[RapidsInlineTableParsingImprovementsSuite](strictGpuValidation = true)
