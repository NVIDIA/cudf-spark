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
{"spark":["330","340","420"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.utils

import com.nvidia.spark.rapids.GpuProjectExec

import org.apache.spark.{SPARK_VERSION, SparkConf}
import org.apache.spark.sql.{QueryTest, Row}
import org.apache.spark.sql.rapids.GpuInMemoryTableScanExec

/** Regression tests for the shared inherited SQL-suite adapter. */
class RapidsSQLTestsTraitSuite extends QueryTest with RapidsSQLTestsTrait {
  override def shouldRun(testName: String): Boolean = true

  // Spark 3.3 keeps the legacy registry default, so force strict mode for this suite.
  // Spark 4.2 must inherit RapidsTestSettings.strictGpuValidation. Forcing it here would
  // keep these tests green after that registry override was removed.
  override def sparkConf: SparkConf = {
    val conf = super.sparkConf
    if (SPARK_VERSION.startsWith("3.")) {
      conf.set("spark.rapids.sql.test.enabled", "true")
    }
    conf
  }

  test("checkAnswer executes supported computation on the GPU") {
    assert(spark.conf.get("spark.rapids.sql.test.enabled").toBoolean)
    val df = spark.range(3).selectExpr("id + 1 AS value")
    checkAnswer(df, Seq(Row(1L), Row(2L), Row(3L)))
    assert(getExecutedPlan(df).exists(_.isInstanceOf[GpuProjectExec]))
  }

  test("checkAnswer rejects CPU computation even when its result is correct") {
    withSQLConf("spark.rapids.sql.exec.ProjectExec" -> "false") {
      val df = spark.range(3).selectExpr("id + 1 AS value")
      val error = intercept[IllegalArgumentException] {
        checkAnswer(df, Seq(Row(1L), Row(2L), Row(3L)))
      }
      assert(error.getMessage.contains("Part of the plan is not columnar"))
      assert(error.getMessage.contains("ProjectExec"))
    }
  }

  test("direct actions reject CPU computation without checkAnswer") {
    withSQLConf("spark.rapids.sql.exec.ProjectExec" -> "false") {
      val error = intercept[IllegalArgumentException] {
        spark.range(3).selectExpr("id + 1 AS value").collect()
      }
      assert(error.getMessage.contains("Part of the plan is not columnar"))
      assert(error.getMessage.contains("ProjectExec"))
    }
  }

  test("CPU cache pruning metadata does not permit a CPU result filter") {
    val cached = spark.range(3).toDF().cache()
    try {
      cached.count()
      val filtered = cached.filter("id > 1")
      checkAnswer(filtered, Seq(Row(2L)))
      assert(getExecutedPlan(filtered).exists {
        case scan: GpuInMemoryTableScanExec => scan.predicates.nonEmpty
        case _ => false
      })
      withSQLConf("spark.rapids.sql.exec.FilterExec" -> "false") {
        val error = intercept[IllegalArgumentException] {
          checkAnswer(cached.filter("id > 1"), Seq(Row(2L)))
        }
        assert(error.getMessage.contains("Part of the plan is not columnar"))
        assert(error.getMessage.contains("FilterExec"))
      }
    } finally {
      cached.unpersist(blocking = true)
    }
  }
}
