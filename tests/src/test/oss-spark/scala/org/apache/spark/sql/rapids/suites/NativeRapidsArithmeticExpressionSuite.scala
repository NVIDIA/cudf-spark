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

import org.apache.spark.sql.catalyst.expressions.{ArithmeticExpressionSuite, Literal, Multiply}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
import org.apache.spark.sql.rapids.utils.{RapidsNativeExpressionConfTrait, RapidsTestsTrait, SharedSuite, SuiteTestSettings}
import org.apache.spark.sql.types.{Decimal, DecimalType}

class NativeRapidsArithmeticExpressionSuite extends ArithmeticExpressionSuite
    with RapidsTestsTrait with RapidsNativeExpressionConfTrait with SharedSuite {
  override protected def suiteSettings = NativeRapidsArithmeticExpressionSuite

  testRapids("native multiply routing and SPARK-45786 allowPrecisionLoss reuse") {
    val df = _spark.range(1).selectExpr("12.34BD * 5.6BD", "(id + 7L) * -6L")
    val row = df.collect().head
    assert(row.getDecimal(0) == new java.math.BigDecimal("69.104") && row.getLong(1) == -42L)
    ExecutionPlanCaptureCallback.assertContains(df, "GpuNativeExpression")

    val spark45786Expr =
      "CAST(id * 0 - 54308893161297999.6671621913551BD AS DECIMAL(30, 13)) * " +
        "CAST(-5888.641282905120139488560275690BD AS DECIMAL(31, 27))"
    withSQLConf(SQLConf.ANSI_ENABLED.key -> "false") {
      withSQLConf(SQLConf.DECIMAL_OPERATIONS_ALLOW_PREC_LOSS.key -> "true") {
        val precLossDf = _spark.range(1).selectExpr(spark45786Expr)
        val expected = if (VersionUtils.cmpSparkVersion(3, 4, 0) >= 0) {
          new java.math.BigDecimal("319805590298502958497.6969024976916840")
        } else {
          null
        }
        assertResult(expected)(precLossDf.collect().head.getDecimal(0))
        ExecutionPlanCaptureCallback.assertContains(precLossDf, "GpuNativeExpression")
      }
      withSQLConf(SQLConf.DECIMAL_OPERATIONS_ALLOW_PREC_LOSS.key -> "false") {
        val exactDf = _spark.range(1).selectExpr(spark45786Expr)
        assert(exactDf.collect().head.isNullAt(0))
        ExecutionPlanCaptureCallback.assertContains(exactDf, "GpuNativeExpression")
      }
    }

    if (VersionUtils.cmpSparkVersion(3, 4, 0) >= 0) {
      withSQLConf(SQLConf.ANSI_ENABLED.key -> "false") {
        val lhsLit = Literal(Decimal(BigDecimal("-54308893161297999.6671621913551"), 30, 13))
        val rhsLit = Literal(Decimal(BigDecimal("-5888.641282905120139488560275690"), 31, 27))
        val precLossResult = Decimal(BigDecimal("319805590298502958497.6969024976916840"))
        withSQLConf(SQLConf.DECIMAL_OPERATIONS_ALLOW_PREC_LOSS.key -> "true") {
          val probe = Multiply(lhsLit, rhsLit)
          val reusedMul = Multiply(lhsLit, rhsLit)
          checkEvaluation(reusedMul, precLossResult)
          withSQLConf(SQLConf.DECIMAL_OPERATIONS_ALLOW_PREC_LOSS.key -> "false") {
            val capturesAllowPrecLoss = probe.dataType == DecimalType(38, 16)
            checkEvaluation(Multiply(lhsLit, rhsLit), null)
            checkEvaluation(reusedMul, if (capturesAllowPrecLoss) precLossResult else null)
            if (capturesAllowPrecLoss) {
              val exactMul = Multiply(lhsLit, rhsLit)
              withSQLConf(SQLConf.DECIMAL_OPERATIONS_ALLOW_PREC_LOSS.key -> "true") {
                checkEvaluation(exactMul, null)
              }
            }
          }
        }
      }
      withSQLConf(SQLConf.ANSI_ENABLED.key -> "true") {
        val remDf = _spark.range(1).selectExpr(
          "CAST(id + 1234567890123456789L AS DECIMAL(30, 0)) % " +
            "CAST(123.45678901234 AS DECIMAL(17, 11))",
          "CAST(id + 987654321098765L AS DECIMAL(35, 0)) % CAST(12.34567 AS DECIMAL(8, 5))")
        val remRow = remDf.collect().head
        assert(remRow.getDecimal(0) != null && remRow.getDecimal(1) != null)
        ExecutionPlanCaptureCallback.assertContains(remDf, "GpuDecimalRemainder")
        ExecutionPlanCaptureCallback.assertNotContain(remDf, "GpuCpuBridgeExpression")
      }
    }
  }
}

object NativeRapidsArithmeticExpressionSuite
    extends SuiteTestSettings[NativeRapidsArithmeticExpressionSuite](strictGpuValidation = false)
