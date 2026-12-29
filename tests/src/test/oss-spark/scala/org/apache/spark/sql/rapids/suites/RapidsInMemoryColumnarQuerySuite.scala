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

import org.apache.spark.sql.execution.columnar.InMemoryColumnarQuerySuite
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

class RapidsInMemoryColumnarQuerySuite
    extends InMemoryColumnarQuerySuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsInMemoryColumnarQuerySuite
}

object RapidsInMemoryColumnarQuerySuite
    extends SuiteTestSettings[RapidsInMemoryColumnarQuerySuite](strictGpuValidation = false) {
  suite
    .exclude("primitive type with nullability:true",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: adapt CPU CachedBatch " +
        "serializer assertions for RAPIDS cache; P1"))
    .exclude("primitive type with nullability:false",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: adapt CPU CachedBatch " +
        "serializer assertions for RAPIDS cache; P1"))
    .exclude("non-primitive type with nullability:true",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: adapt CPU CachedBatch " +
        "serializer assertions for RAPIDS cache; P1"))
    .exclude("non-primitive type with nullability:false",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: adapt CPU CachedBatch " +
        "serializer assertions for RAPIDS cache; P1"))
    .exclude("simple columnar query",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: adapt CPU CachedBatch " +
        "serializer assertions for RAPIDS cache; P1"))
    .exclude("projection",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: adapt CPU CachedBatch " +
        "serializer assertions for RAPIDS cache; P1"))
    .exclude("SPARK-1436 regression: in-memory columns must be able to be accessed multiple times",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: adapt CPU CachedBatch " +
        "serializer assertions for RAPIDS cache; P1"))
    .exclude("test different data types",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: adapt CPU CachedBatch " +
        "serializer assertions for RAPIDS cache; P1"))
    .exclude("SPARK-17549: cached table size should be correctly calculated",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: define RAPIDS cache " +
        "size-stat contract; P1"))
    .exclude("cached row count should be calculated",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: load the RAPIDS cache " +
        "serializer before validating row-count stats; P1"))
    .exclude("SPARK-22348: table cache should do partition batch pruning (whole-stage-codegen off)",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add RAPIDS cache " +
        "batch-pruning metrics assertion; P1"))
    .exclude("SPARK-22348: table cache should do partition batch pruning (whole-stage-codegen on)",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add RAPIDS cache " +
        "batch-pruning metrics assertion; P1"))
    .exclude("SPARK-22673: InMemoryRelation should utilize existing stats of the plan to be cached",
      KNOWN_ISSUE(
        "https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: define RAPIDS cache " +
        "statistics expectation; P1"))
}
