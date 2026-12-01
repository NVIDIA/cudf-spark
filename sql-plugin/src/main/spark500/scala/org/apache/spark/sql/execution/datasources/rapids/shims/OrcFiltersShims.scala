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
{"spark":["500"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.execution.datasources.rapids.shims

import org.apache.hadoop.hive.ql.io.sarg.SearchArgument

import org.apache.spark.sql.execution.datasources.orc.OrcFilters
import org.apache.spark.sql.sources.Filter
import org.apache.spark.sql.types.StructType

/**
 * Keeps the SPARK-60397 binary-incompatible call in each Spark parallel world. Spark 5.0 adds
 * `readSchema`; a shared compiled wrapper would call different JVM methods across versions.
 */
object OrcFiltersShims {
  def createFilter(
      schema: StructType,
      filters: Seq[Filter]): Option[SearchArgument] = {
    // Spark 5's JVM method requires the third argument. Currently only nanosecond timestamp types
    // use the read-schema guard, and GPU ORC rejects those types during planning. Therefore `None`
    // preserves supported behavior and avoids building another schema map for every file split.
    // If GPU ORC adds nanosecond timestamp support, pass the actual `readSchema` instead of `None`.
    OrcFilters.createFilter(schema, filters, None)
  }
}
