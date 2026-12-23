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

package org.apache.spark.sql.rapids.suites

import org.apache.spark.sql.execution.datasources.ParquetReadSchemaSuite
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}

/**
 * RAPIDS test suite for Parquet schema evolution (non-vectorized reader).
 *
 * Tests Parquet file reading with schema changes:
 * - Add/hide columns (at end or in the middle)
 * - Add/hide nested columns
 * - Change column position
 *
 * Note: This suite disables vectorized Parquet reader.
 */
class RapidsParquetReadSchemaSuite
    extends ParquetReadSchemaSuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsParquetReadSchemaSuite
}

object RapidsParquetReadSchemaSuite
    extends SuiteTestSettings[RapidsParquetReadSchemaSuite](strictGpuValidation = false)
