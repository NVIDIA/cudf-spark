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
{"spark":["350","400","411","420"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import org.apache.hadoop.fs.Path
import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.execution.datasources.TableLocationSuite
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsTableLocationSuite
    extends TableLocationSuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsTableLocationSuite

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      if (testName == "SPARK-44185: relative LOCATION in CREATE TABLE shall lookup the path " +
          "qualified with warehouse for consistency") {
        // Spark overwrites and recursively deletes this relative path in the working directory.
        val path = new Path("ct1")
        val fs = path.getFileSystem(spark.sessionState.newHadoopConf())
        assert(!fs.exists(path), s"Refusing to overwrite ${fs.makeQualified(path)}")
      }
      testFun
    }
  }
}

object RapidsTableLocationSuite
    extends SuiteTestSettings[RapidsTableLocationSuite](strictGpuValidation = true)
