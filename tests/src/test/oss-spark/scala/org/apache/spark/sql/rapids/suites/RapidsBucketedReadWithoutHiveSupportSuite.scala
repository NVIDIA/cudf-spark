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
import org.apache.spark.sql.sources.BucketedReadWithoutHiveSupportSuite

class RapidsBucketedReadWithoutHiveSupportSuite
    extends BucketedReadWithoutHiveSupportSuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsBucketedReadWithoutHiveSupportSuite
}

object RapidsBucketedReadWithoutHiveSupportSuite
    extends SuiteTestSettings[RapidsBucketedReadWithoutHiveSupportSuite](
      strictGpuValidation = false) {
  suite
    .exclude("read partitioning bucketed tables with bucket pruning filters",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware bucket " +
        "pruning assertions; P1"))
    .exclude("read non-partitioning bucketed tables with bucket pruning filters",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware bucket " +
        "pruning assertions; P1"))
    .exclude("read partitioning bucketed tables having null in bucketing key",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware bucket " +
        "pruning assertions; P1"))
    .exclude("bucket pruning support IsNaN",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware bucket " +
        "pruning assertions; P1"))
    .exclude("read partitioning bucketed tables having composite filters",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware bucket " +
        "pruning assertions; P1"))
    .exclude("read bucketed table without filters",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware " +
        "bucketing assertions; P1"))
    .exclude("error if there exists any malformed bucket files",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: accept the equivalent GPU " +
        "malformed-bucket exception family; P1"))
    .exclude("disable bucketing when the output doesn't contain all bucketing columns",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware " +
        "bucketing assertions; P1"))
    .exclude("SPARK-29655 Read bucketed tables obeys spark.sql.shuffle.partitions",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: replace CPU " +
        "SortMergeJoinExec assertion with a GPU join contract; P1"))
    .exclude("SPARK-32767 Bucket join should work if SHUFFLE_PARTITIONS larger than bucket number",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: replace CPU " +
        "SortMergeJoinExec assertion with a GPU join contract; P1"))
    .exclude("bucket coalescing eliminates shuffle",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: replace CPU " +
        "SortMergeJoinExec assertion with a GPU join contract; P1"))
    .exclude(
      "bucket coalescing is applied when join expressions match with partitioning expressions",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware " +
        "coalesced bucket assertions; P1"))
}
