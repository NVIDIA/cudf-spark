/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*** spark-rapids-shim-json-lines
{"spark":["330"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.DataFrameTungstenSuite
import org.apache.spark.sql.rapids.utils.RapidsSQLTestsTrait

class RapidsDataFrameTungstenSuite
    extends DataFrameTungstenSuite with RapidsSQLTestsTrait {

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      if (testName == "access only some column of the all of columns") {
        // Dataset.map builds the cache input using a CPU Scala closure. Keep strict GPU
        // validation for the subsequent cache read, filter and aggregation.
        val key = "spark.rapids.sql.test.allowedNonGpu"
        withSQLConf(key -> s"${spark.conf.get(key)},MapElementsExec") {
          testFun
        }
      } else {
        testFun
      }
    }
  }
}
