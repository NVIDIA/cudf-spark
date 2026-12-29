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
{"spark":["430"],"carryForward":"sameMinor"}
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.execution.python

import java.util.Collections

import org.mockito.Mockito.when
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.{SparkConf, SparkEnv}
import org.apache.spark.api.python.{ChainedPythonFunctions, PythonEvalType, SimplePythonFunction}
import org.apache.spark.internal.config.Python
import org.apache.spark.sql.rapids.execution.python.shims.GpuArrowPythonRunner
import org.apache.spark.sql.types.{IntegerType, StructField, StructType}

class GpuBasePythonRunnerSuite extends AnyFunSuite {
  private val schema = StructType(Seq(StructField("a", IntegerType, nullable = false)))

  private def makeFunction(): ChainedPythonFunctions = {
    ChainedPythonFunctions(Seq(new SimplePythonFunction(
      Array.emptyByteArray,
      Collections.emptyMap[String, String](),
      Collections.emptyList[String](),
      "python",
      "3",
      Collections.emptyList(),
      null)))
  }

  test("GpuBasePythonRunner disables pipelined execution even when enabled in SparkConf") {
    val previousEnv = SparkEnv.get
    val env = mock[SparkEnv]
    val conf = new SparkConf(loadDefaults = false)
      .set(Python.PYTHON_UDF_PIPELINED_EXECUTION, true)
    assert(conf.get(Python.PYTHON_UDF_PIPELINED_EXECUTION))
    when(env.conf).thenReturn(conf)
    SparkEnv.set(env)
    try {
      val runner = new GpuArrowPythonRunner(
        funcs = Seq(makeFunction() -> 0L),
        evalType = PythonEvalType.SQL_SCALAR_PANDAS_UDF,
        argOffsets = Array(Array(0)),
        pythonInSchema = schema,
        timeZoneId = "UTC",
        conf = Map.empty,
        maxBatchSize = 1024,
        pythonOutSchema = schema)
      assert(!runner.pipelinedEnabled)
    } finally {
      SparkEnv.set(previousEnv)
    }
  }
}
