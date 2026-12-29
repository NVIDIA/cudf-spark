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
{"spark":["500"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.shims

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.AnalysisException
import org.apache.spark.sql.hive.rapids.RapidsHiveErrors

class RapidsQueryErrorUtilsSuite extends AnyFunSuite {
  test("unresolved column error quotes missing and suggested names as single identifiers") {
    val error = RapidsHiveErrors.cannotResolveAttributeError("missing.col`name",
      Seq("a.b", "c`d", "e,f")).asInstanceOf[AnalysisException]

    assert(error.getCondition == "UNRESOLVED_COLUMN.WITH_SUGGESTION")
    assert(error.getMessageParameters.get("objectName") == "`missing.col``name`")
    assert(error.getMessageParameters.get("proposal") == "`a.b`, `c``d`, `e,f`")
  }

  test("unresolved column error keeps the suggestion condition with no output columns") {
    val error = RapidsErrorUtils.cannotResolveAttributeError("missing.col", Seq.empty)
      .asInstanceOf[AnalysisException]

    assert(error.getCondition == "UNRESOLVED_COLUMN.WITH_SUGGESTION")
    assert(error.getMessageParameters.get("objectName") == "`missing.col`")
    assert(error.getMessageParameters.get("proposal") == "")
  }

  test("missing schema error reports the relation provider") {
    val error = RapidsErrorUtils
      .schemaNotSpecifiedForSchemaRelationProviderError("example.Provider")
      .asInstanceOf[AnalysisException]

    assert(error.getCondition == "UNABLE_TO_INFER_SCHEMA")
    assert(error.getMessageParameters.get("format") == "example.Provider")
  }
}
