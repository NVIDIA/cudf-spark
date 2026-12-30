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
{"spark":["340","350","400","420"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.ParametersSuite
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsParametersSuite
    extends ParametersSuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsParametersSuite

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      val cpuExecs = testName match {
        // Spark uses a CPU JSON writer. Keep checking the parameterized GPU query and read.
        case "parameters in INSERT" | "named parameters in INSERT" |
            "positional parameters in INSERT" |
            "legacy mode - named parameters in INSERT" |
            "legacy mode - positional parameters in INSERT" =>
          Seq("DataWritingCommandExec", "WriteFilesExec")
        // These regressions check named/positional parameter binding into DEFAULT metadata,
        // not native GPU default-value reads. Keep the original DDL, INSERT and value checks;
        // permit the CPU Parquet scan and its columnar-to-row boundary until #9766 is supported.
        case "SPARK-44680: parameters in DEFAULT work" |
            "named parameters in DEFAULT expressions" |
            "positional parameters in DEFAULT expressions" =>
          Seq("ColumnarToRowExec", "FileSourceScanExec")
        // Spark drives recursive iteration on the CPU; its child SQL queries remain checked.
        case "SPARK-50892: parameterized identifier in outer query referencing a recursive CTE" |
            "SPARK-50892: parameterized identifier inside a recursive CTE" =>
          Seq("UnionLoopExec")
        case _ => Seq.empty
      }
      if (cpuExecs.nonEmpty) {
        val key = "spark.rapids.sql.test.allowedNonGpu"
        withSQLConf(key -> (spark.conf.get(key).split(",").toSeq ++ cpuExecs).mkString(",")) {
          testFun
        }
      } else {
        testFun
      }
    }
  }
}

object RapidsParametersSuite
    extends SuiteTestSettings[RapidsParametersSuite](strictGpuValidation = true)
