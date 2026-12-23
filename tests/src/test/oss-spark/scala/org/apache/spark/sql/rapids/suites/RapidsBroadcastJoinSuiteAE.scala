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

import org.apache.spark.sql.execution.adaptive.EnableAdaptiveExecutionSuite
import org.apache.spark.sql.rapids.utils.{SharedSuite, SuiteTestSettings}

class RapidsBroadcastJoinSuiteAE
    extends RapidsBroadcastJoinSuiteBase with EnableAdaptiveExecutionSuite with SharedSuite {
  override protected def suiteSettings = RapidsBroadcastJoinSuiteAE
}

object RapidsBroadcastJoinSuiteAE
    extends SuiteTestSettings[RapidsBroadcastJoinSuiteAE](strictGpuValidation = false) {
  suite
    .exclude("unsafe broadcast hash join updates peak execution memory",
      WONT_FIX_ISSUE(
        "CPU memory metric test; not applicable to GPU broadcast hash join execution."))
    .exclude("unsafe broadcast hash outer join updates peak execution memory",
      WONT_FIX_ISSUE(
        "CPU memory metric test; not applicable to GPU broadcast hash join execution."))
    .exclude("unsafe broadcast left semi join updates peak execution memory",
      WONT_FIX_ISSUE(
        "CPU memory metric test; not applicable to GPU broadcast hash join execution."))
    .exclude("SPARK-23192: broadcast hint should be retained after using the cached data",
      ADJUST_UT("Replaced by testRapids version that checks GpuBroadcastHashJoinExec."))
    .exclude("SPARK-23214: cached data should not carry extra hint info",
      ADJUST_UT(
        "Replaced by testRapids version that checks GpuInMemoryTableScanExec and no " +
        "GpuBroadcastHashJoinExec."))
    .exclude("Shouldn't change broadcast join buildSide if user clearly specified",
      ADJUST_UT(
        "Replaced by testRapids version that checks GpuBroadcastHashJoinExec and supported " +
        "GpuBroadcastNestedLoopJoinExec build-side choices."))
    .exclude("Shouldn't bias towards build right if user didn't specify",
      ADJUST_UT(
        "Replaced by testRapids version that checks no-hint GpuBroadcastHashJoinExec and " +
        "supported GpuBroadcastNestedLoopJoinExec build-side choices."))
    .exclude("broadcast join where streamed side's output partitioning is HashPartitioning",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15141"))
    .exclude("broadcast join where streamed side's output partitioning is PartitioningCollection",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15141"))
    .exclude("BroadcastHashJoinExec output partitioning scenarios for inner join",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15141"))
    .exclude("BroadcastHashJoinExec output partitioning size should be limited with a config",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15141"))
    .exclude("SPARK-37742: join planning shouldn't read invalid InMemoryRelation stats",
      ADJUST_UT(
        "Replaced by testRapids version that checks GpuInMemoryTableScanExec and no " +
        "GpuBroadcastHashJoinExec."))
}
