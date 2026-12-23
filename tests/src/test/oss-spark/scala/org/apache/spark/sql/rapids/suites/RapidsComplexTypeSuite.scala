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

import com.nvidia.spark.rapids.VersionUtils

import org.apache.spark.sql.AnalysisException
import org.apache.spark.sql.catalyst.expressions.{ComplexTypeSuite, ExtractValue, GetMapValue,
  Literal}
import org.apache.spark.sql.rapids.utils.{RapidsTestsTrait, SharedSuite, SuiteTestSettings}
import org.apache.spark.sql.types.{DataType, IntegerType, MapType, StringType, StructField,
  StructType}

/**
 * RAPIDS GPU tests for complex type expressions.
 *
 * This test suite validates complex type expression execution on GPU.
 * It extends the original Spark ComplexTypeSuite to ensure GPU implementation
 * produces the same results as CPU.
 *
 * Original Spark test:
 *  sql/catalyst/src/test/scala/org/apache/spark/sql/catalyst/expressions/
 *    ComplexTypeSuite.scala
 *
 * Migration notes:
 * - ComplexTypeSuite extends SparkFunSuite with ExpressionEvalHelper,
 *   so we use RapidsTestsTrait
 * - This test suite covers:
 *   - Array access: GetArrayItem
 *   - Map access: GetMapValue
 *   - Struct field extraction: GetStructField
 *   - Array/Map/Struct creation
 *   - Complex type operations with null handling
 *   - Nested complex types
 */
class RapidsComplexTypeSuite
    extends ComplexTypeSuite with RapidsTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsComplexTypeSuite

  // Spark 3.4 moved analysis errors to SQL Core with different inputs. Keep the
  // two typed nulls from Spark 3.3 ComplexTypeSuite and check the structured errors.
  if (VersionUtils.cmpSparkVersion(3, 4, 0) >= 0) {
    testRapids("error message of ExtractValue") {
      def checkErrorMessage(childType: DataType, fieldType: DataType, message: String): Unit = {
        val error = intercept[AnalysisException] {
          ExtractValue(Literal.create(null, childType), Literal.create(null, fieldType), _ == _)
        }
        assert(error.getMessage.contains(message))
      }

      val structType = StructType(StructField("a", StringType, nullable = true) :: Nil)
      checkErrorMessage(structType, IntegerType,
        "[INVALID_EXTRACT_FIELD_TYPE] Field name should be a non-null string literal")
      checkErrorMessage(StringType, StringType,
        "[INVALID_EXTRACT_BASE_FIELD_TYPE] Can't extract a value from")
    }
  }

  // Spark 4.2 folded the pre-4.2 GetMapValue checks into both blocked lookup tests.
  // Keep the original Spark checks until the duplicate-key issue is fixed.
  if (RapidsComplexTypeSuite.splitLookup) {
    testRapids("GetMapValue") {
      val typeM = MapType(StringType, StringType)
      val map = Literal.create(Map("a" -> "b"), typeM)
      val nullMap = Literal.create(null, typeM)
      val nullString = Literal.create(null, StringType)

      checkEvaluation(GetMapValue(map, Literal("a")), "b")
      checkEvaluation(GetMapValue(map, nullString), null)
      checkEvaluation(GetMapValue(nullMap, nullString), null)
      checkEvaluation(GetMapValue(map, nullString), null)

      val nonNullMap = Literal.create(Map("a" -> 1), MapType(StringType, IntegerType, false))
      checkEvaluation(GetMapValue(nonNullMap, Literal("a")), 1)

      val nestedMap = Literal.create(Map("a" -> Map("b" -> "c")), MapType(StringType, typeM))
      checkEvaluation(GetMapValue(nestedMap, Literal("a")), Map("b" -> "c"))
    }
  }
}

object RapidsComplexTypeSuite
    extends SuiteTestSettings[RapidsComplexTypeSuite](strictGpuValidation = false) {
  private val splitLookup = VersionUtils.cmpSparkVersion(4, 2, 0) >= 0
  if (splitLookup) {
    val duplicateKey = KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/17402 - " +
      "GpuGetMapValue returns the last value instead of the first for duplicate map keys.")
    suite.exclude("GetMapValue - Linear Lookup", duplicateKey)
    suite.exclude("GetMapValue - Hash Lookup", duplicateKey)
  }
}
