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

import org.apache.spark.sql.catalyst.expressions.ArithmeticExpressionSuite
import org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
import org.apache.spark.sql.rapids.utils.{RapidsNativeExpressionConfTrait, RapidsTestsTrait, SharedSuite, SuiteTestSettings}

class NativeRapidsArithmeticExpressionSuite extends ArithmeticExpressionSuite
    with RapidsTestsTrait with RapidsNativeExpressionConfTrait with SharedSuite {
  override protected def suiteSettings = NativeRapidsArithmeticExpressionSuite

  testRapids("native multiply routing") {
    val df = _spark.range(1).selectExpr("12.34BD * 5.6BD", "(id + 7L) * -6L")
    val row = df.collect().head
    assert(row.getDecimal(0) == new java.math.BigDecimal("69.104") && row.getLong(1) == -42L)
    ExecutionPlanCaptureCallback.assertContains(df, "GpuNativeExpression")
  }
}

object NativeRapidsArithmeticExpressionSuite
    extends SuiteTestSettings[NativeRapidsArithmeticExpressionSuite](strictGpuValidation = false) {
  suite.exclude("SPARK-45786: Decimal multiply, divide, remainder, quot",
    ADJUST_UT("Upstream test reuses BinaryArithmetic after lazy allowPrecisionLoss memoization"),
    condition = VersionUtils.cmpSparkVersion(4, 0, 0) >= 0)
}
