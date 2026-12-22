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

package org.apache.spark.sql.rapids.utils

import com.nvidia.spark.rapids.{GpuProjectExec, ShimLoaderTemp, VersionUtils}

import org.apache.spark.sql.{QueryTest, Row}
import org.apache.spark.sql.rapids.GpuInMemoryTableScanExec

/** Regression tests for the shared inherited SQL-suite adapter. */
class RapidsSQLTestsTraitSuite extends QueryTest with RapidsSQLTestsTrait {
  // Exercise the original registry default on 4.2.0, including after shared suites move out.
  override protected def suiteSettings: BackendTestSettings = {
    if (VersionUtils.cmpSparkVersion(4, 2, 0) == 0) super.suiteSettings
    else RapidsSQLTestsTraitSuite
  }

  override def shouldRun(testName: String): Boolean = true

  test("missing shared suite settings fail during discovery on every Spark version") {
    class MissingSettings extends SharedSuite
    val error = intercept[IllegalStateException] {
      new MissingSettings().shouldRun("inherited case")
    }
    assert(error.getMessage.contains("MissingSettings"))
    assert(error.getMessage.contains("suiteSettings"))
  }

  test("null suiteSettings fails with a clear message") {
    val error = intercept[IllegalArgumentException] {
      BackendTestSettings.shouldRun(null, "ValSettingsSuite", "inherited case")
    }
    assert(error.getMessage.contains("ValSettingsSuite"))
    assert(error.getMessage.contains("override with def, not val"))
  }

  test("shared settings register their own suite and preserve explicit exclusions") {
    val settings = new SuiteTestSettings[RapidsSQLTestsTraitSuite](strictGpuValidation = false) {
      suite.exclude("excluded", ADJUST_UT("exclusion for the registration test"))
    }
    val owner = getClass.getCanonicalName
    assert(settings.shouldRun(owner, "enabled"))
    assert(!settings.shouldRun(owner, "excluded"))
    val error = intercept[IllegalArgumentException] {
      settings.shouldRun("WrongSuite", "enabled")
    }
    assert(error.getMessage.contains("WrongSuite"))
    // Legacy registries deliberately leave unregistered variants disabled.
    assert(!new BackendTestSettings {}.shouldRun("UnregisteredSuite", "enabled"))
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
    withGpuCacheScan {
      val cached = spark.range(3).toDF().cache()
      try {
        cached.count()
        val filtered = cached.filter("id > 1")
        checkAnswer(filtered, Seq(Row(2L)))
        // AQE can hide the GPU cache scan under TableCacheQueryStageExec.
        val plan = filtered.queryExecution.executedPlan
        val helper = ShimLoaderTemp.newAdaptiveSparkPlanHelperShim()
        val scans = helper.collect(plan) { case scan: GpuInMemoryTableScanExec => scan }
        assert(scans.exists(_.predicates.nonEmpty), s"No GPU cache scan with predicates: $plan")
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
}

object RapidsSQLTestsTraitSuite extends BackendTestSettings {
  override def strictGpuValidation: Boolean = true
}
