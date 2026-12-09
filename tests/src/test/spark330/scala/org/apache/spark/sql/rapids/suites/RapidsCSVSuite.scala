/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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
{"spark":["330","340"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import org.apache.spark.sql.execution.datasources.csv.CSVSuite
import org.apache.spark.sql.rapids.utils.RapidsSQLTestsTrait

/**
 * RAPIDS GPU tests for CSV data source.
 *
 * This test suite validates CSV reading and writing functionality on GPU.
 * It extends the original Spark CSVSuite to ensure GPU implementation
 * produces the same results as CPU.
 *
 * Original Spark test:
 *  sql/core/src/test/scala/org/apache/spark/sql/execution/datasources/csv/CSVSuite.scala
 * Test count: 125 tests
 *
 * Migration notes:
 * - CSVSuite extends QueryTest with SharedSparkSession, so we use RapidsSQLTestsTrait
 * - CSV reading on GPU requires: spark.rapids.sql.format.csv.enabled=true
 * - CSV reading on GPU requires: spark.rapids.sql.format.csv.read.enabled=true
 */
class RapidsCSVSuite extends CSVSuite with RapidsSQLTestsTrait {
  // GPU-specific CSV configuration is handled by RapidsSQLTestsTrait
  // The trait automatically enables GPU CSV support when running tests
}