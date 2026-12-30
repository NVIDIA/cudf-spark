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

import org.apache.spark.sql.catalyst.expressions.MathExpressionsSuite
import org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
import org.apache.spark.sql.rapids.utils.{RapidsNativeExpressionConfTrait, RapidsTestsTrait, SharedSuite, SuiteTestSettings}

class NativeRapidsMathExpressionsSuite extends MathExpressionsSuite
    with RapidsTestsTrait with RapidsNativeExpressionConfTrait with SharedSuite {
  override protected def suiteSettings = NativeRapidsMathExpressionsSuite

  testRapids("native round and bround routing") {
    val df = _spark.range(1).selectExpr(
      "round(12.345BD, 2)", "bround(12.345BD, 2)", "round(id + 25L, -1)", "bround(id + 25L, -1)")
    val row = df.collect().head
    assert(row.getDecimal(0) == new java.math.BigDecimal("12.35") &&
      row.getDecimal(1) == new java.math.BigDecimal("12.34") &&
      row.getLong(2) == 30L && row.getLong(3) == 20L)
    ExecutionPlanCaptureCallback.assertContains(df, "GpuNativeExpression")
  }
}

object NativeRapidsMathExpressionsSuite
    extends SuiteTestSettings[NativeRapidsMathExpressionsSuite](strictGpuValidation = false) {
  suite.exclude("round/bround/floor/ceil",
    KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/13747"))
}
