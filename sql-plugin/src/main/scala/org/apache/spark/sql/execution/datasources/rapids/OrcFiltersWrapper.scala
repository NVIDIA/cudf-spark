/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.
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

package org.apache.spark.sql.execution.datasources.rapids

import org.apache.hadoop.hive.ql.io.sarg.SearchArgument

import org.apache.spark.sql.execution.datasources.orc.OrcFilters
import org.apache.spark.sql.sources.Filter
import org.apache.spark.sql.types.StructType

/**
 * Keeps the package-private `OrcFilters` call in code compiled for every Spark parallel world.
 * SPARK-60397 adds a defaulted `readSchema` argument, so the same source call compiles to the
 * matching JVM method while binary de-duplication retains the different bytecode per world.
 */
object OrcFiltersWrapper {
  def createFilter(
      schema: StructType,
      filters: Seq[Filter]): Option[SearchArgument] = {
    // Spark versions with SPARK-60397 default `readSchema` to `None`. GPU ORC currently rejects
    // nanosecond timestamp types during planning, so this preserves supported behavior and avoids
    // constructing another schema map for every file split. Supporting those types requires the
    // per-file ORC schema as `schema` and the actual requested schema as `readSchema`, because the
    // precision guard compares both.
    OrcFilters.createFilter(schema, filters)
  }
}
