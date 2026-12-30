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
{"spark":["330","350","400","420"],"carryForward":"all"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.shims

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.AnalysisException
import org.apache.spark.sql.errors.QueryCompilationErrors
import org.apache.spark.sql.hive.rapids.RapidsHiveErrors

class RapidsQueryErrorUtilsSuite extends AnyFunSuite {
  private val missingColumn = "missing.col"

  Seq(
    ("multiple output columns", Seq("a.b", "c`d"), "a.b, c`d"),
    ("no output columns", Seq.empty[String], "")
  ).foreach { case (label, outputNames, formatted) =>
    test(s"unresolved column error preserves Spark's legacy formatting with $label") {
      val expected = QueryCompilationErrors.cannotResolveAttributeError(missingColumn, formatted)
      val error = RapidsErrorUtils.cannotResolveAttributeError(missingColumn, outputNames)
      val hiveError = RapidsHiveErrors.cannotResolveAttributeError(missingColumn, outputNames)

      assert(error.isInstanceOf[AnalysisException])
      assert(hiveError.isInstanceOf[AnalysisException])
      assert(error.getMessage == expected.getMessage)
      assert(hiveError.getMessage == expected.getMessage)
    }
  }

  test("missing schema error preserves Spark's legacy relation-provider error") {
    val provider = "example.Provider"
    val expected = QueryCompilationErrors.schemaNotSpecifiedForSchemaRelationProviderError(provider)
    val error = RapidsErrorUtils.schemaNotSpecifiedForSchemaRelationProviderError(provider)

    assert(error.isInstanceOf[AnalysisException])
    assert(error.getMessage == expected.getMessage)
  }
}
