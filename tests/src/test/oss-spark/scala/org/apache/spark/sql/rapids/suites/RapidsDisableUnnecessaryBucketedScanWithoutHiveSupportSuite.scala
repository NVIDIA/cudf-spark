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

import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}
import org.apache.spark.sql.sources.DisableUnnecessaryBucketedScanWithoutHiveSupportSuite

class RapidsDisableUnnecessaryBucketedScanWithoutHiveSupportSuite
    extends DisableUnnecessaryBucketedScanWithoutHiveSupportSuite
    with RapidsSQLTestsTrait
    with RapidsDisableUnnecessaryBucketedScanTests
    with SharedSuite {
  override protected def suiteSettings = RapidsDisableUnnecessaryBucketedScanWithoutHiveSupportSuite
}

object RapidsDisableUnnecessaryBucketedScanWithoutHiveSupportSuite
    extends SuiteTestSettings[RapidsDisableUnnecessaryBucketedScanWithoutHiveSupportSuite](
      strictGpuValidation = false) {
  suite
    .exclude("SPARK-32859: disable unnecessary bucketed table scan - basic test",
      ADJUST_UT("Replaced by GPU-aware testRapids coverage. See " +
        "https://github.com/NVIDIA/cudf-spark/issues/15512. Recovery trigger: upstream Spark " +
        "plan assertions become implementation agnostic; P2."))
    .exclude("SPARK-32859: disable unnecessary bucketed table scan - multiple joins test",
      ADJUST_UT("Replaced by GPU-aware testRapids coverage. See " +
        "https://github.com/NVIDIA/cudf-spark/issues/15512. Recovery trigger: upstream Spark " +
        "plan assertions become implementation agnostic; P2."))
    .exclude(
      "SPARK-32859: disable unnecessary bucketed table scan - multiple bucketed columns test",
      ADJUST_UT("Replaced by GPU-aware testRapids coverage. See " +
        "https://github.com/NVIDIA/cudf-spark/issues/15512. Recovery trigger: upstream Spark " +
        "plan assertions become implementation agnostic; P2."))
    .exclude("SPARK-32859: disable unnecessary bucketed table scan - other operators test",
      ADJUST_UT("Replaced by GPU-aware testRapids coverage. See " +
        "https://github.com/NVIDIA/cudf-spark/issues/15512. Recovery trigger: upstream Spark " +
        "plan assertions become implementation agnostic; P2."))
    .exclude("SPARK-33075: not disable bucketed table scan for cached query",
      ADJUST_UT("Replaced by testRapids coverage that checks CPU and GPU shuffle nodes. " +
        "See https://github.com/NVIDIA/cudf-spark/issues/15512. Recovery trigger: upstream " +
        "Spark plan assertions become implementation agnostic; P2."))
    .exclude("Aggregates with no groupby over tables having 1 BUCKET, return multiple rows",
      ADJUST_UT("Replaced by GPU-aware testRapids coverage. See " +
        "https://github.com/NVIDIA/cudf-spark/issues/15512. Recovery trigger: upstream Spark " +
        "plan assertions become implementation agnostic; P2."))
}
