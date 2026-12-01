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

import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.SubqueryHintPropagationSuite
import org.apache.spark.sql.rapids.utils.RapidsSQLTestsTrait

class RapidsSubqueryHintPropagationSuite
  extends SubqueryHintPropagationSuite with RapidsSQLTestsTrait {

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      if (testName == "Correlated Exists containing join with hint") {
        // #17163: AQE keeps the object-RDD input's shuffle on CPU. Preserve the original
        // hint/result assertions and continue checking that the joins execute on GPU.
        val key = "spark.rapids.sql.test.allowedNonGpu"
        withSQLConf(key -> s"${spark.conf.get(key)},ShuffleExchangeExec,AQEShuffleReadExec") {
          testFun
        }
      } else {
        testFun
      }
    }
  }
}
