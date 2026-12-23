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

import org.apache.spark.SparkConf
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{ArithmeticExpressionSuite, BinaryArithmetic,
  Expression}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.utils.{RapidsTestConf, RapidsTestsTrait, SharedSuite,
  SuiteTestSettings}
import org.apache.spark.sql.types.DecimalType

/**
 * RAPIDS GPU tests for arithmetic expressions.
 *
 * This test suite validates arithmetic expression execution on GPU.
 * It extends the original Spark ArithmeticExpressionSuite to ensure GPU implementation
 * produces the same results as CPU.
 *
 * Original Spark test:
 *  sql/catalyst/src/test/scala/org/apache/spark/sql/catalyst/expressions/
 *    ArithmeticExpressionSuite.scala
 *
 * Migration notes:
 * - ArithmeticExpressionSuite extends SparkFunSuite with ExpressionEvalHelper,
 *   so we use RapidsTestsTrait
 * - This test suite covers:
 *   - Basic arithmetic: Add, Subtract, Multiply, Divide, Remainder
 *   - Unary operations: UnaryMinus, UnaryPositive, Abs
 *   - Decimal arithmetic with precision and scale handling
 *   - Interval arithmetic (year-month and day-time intervals)
 *   - Overflow handling in ANSI mode
 *   - Special value handling (null, infinity, NaN)
 *   - Pmod (positive modulo) operation
 */
class RapidsArithmeticExpressionSuite
    extends ArithmeticExpressionSuite with RapidsTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsArithmeticExpressionSuite

  // Before Spark 4.1, SPARK-45786 reuses decimal expressions across allowPrecisionLoss
  // settings. Give each evaluation a fresh expression so its cached result type cannot
  // leak from one setting to the next (SPARK-53968).
  override protected def checkEvaluation(
      expression: => Expression,
      expected: Any,
      inputRow: InternalRow): Unit = {
    val current = expression match {
      case op: BinaryArithmetic if VersionUtils.cmpSparkVersion(4, 1, 0) < 0 &&
          op.left.dataType.isInstanceOf[DecimalType] &&
          op.right.dataType.isInstanceOf[DecimalType] => op.clone()
      case other => other
    }
    super.checkEvaluation(current, expected, inputRow)
  }
}

object RapidsArithmeticExpressionSuite
    extends SuiteTestSettings[RapidsArithmeticExpressionSuite](strictGpuValidation = false) {
  // Registration precedes initializeSession. Honor the same SPARK_CONF overrides here.
  private val ansiEnabled = RapidsTestConf(new SparkConf(false))
    .getBoolean(SQLConf.ANSI_ENABLED.key, new SQLConf().ansiEnabled)

  // SPARK-45786 generates random precisions and scales, including narrow remainder results.
  suite.exclude("SPARK-45786: Decimal multiply, divide, remainder, quot",
    KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/16897 - " +
      "ANSI decimal remainder can return DECIMAL128 for a narrower result type."),
    condition = ansiEnabled)
}
