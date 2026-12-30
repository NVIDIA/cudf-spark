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

package org.apache.spark.sql.rapids.suites

import org.apache.spark.sql.execution.FileSourceScanExec
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}
import org.apache.spark.sql.sources.DisableUnnecessaryBucketedScanWithoutHiveSupportSuiteAE

class RapidsDisableUnnecessaryBucketedScanWithoutHiveSupportSuiteAE
    extends DisableUnnecessaryBucketedScanWithoutHiveSupportSuiteAE
    with RapidsSQLTestsTrait
    with BucketedScanCheck
    with SharedSuite {
  override protected def suiteSettings =
    RapidsDisableUnnecessaryBucketedScanWithoutHiveSupportSuiteAE

  override protected def checkNumBucketedScan(query: String, expectedNumBucketedScan: Int): Unit = {
    val df = sql(query)
    df.collect()
    val plan = df.queryExecution.executedPlan
    val bucketedScans = collect(plan) {
      case scan: GpuFileSourceScanExec if scan.bucketedScan => scan
      case scan: FileSourceScanExec if scan.bucketedScan => scan
    }
    assert(bucketedScans.length == expectedNumBucketedScan, s"$query\n$plan")
  }
}

object RapidsDisableUnnecessaryBucketedScanWithoutHiveSupportSuiteAE
    extends SuiteTestSettings[RapidsDisableUnnecessaryBucketedScanWithoutHiveSupportSuiteAE](
      strictGpuValidation = false)
