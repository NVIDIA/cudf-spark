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

import org.apache.spark.sql.catalyst.expressions.{Expression, IntervalExpressionsSuite}
import org.apache.spark.sql.rapids.utils.{RapidsTestsTrait, SharedSuite, SuiteTestSettings}
import org.apache.spark.sql.types.{DayTimeIntervalType, YearMonthIntervalType}

/**
 * RAPIDS GPU tests for interval expressions.
 *
 * This test suite validates interval expression execution on GPU.
 * It extends the original Spark IntervalExpressionsSuite to ensure GPU implementation
 * produces the same results as CPU.
 *
 * Original Spark test:
 *  sql/catalyst/src/test/scala/org/apache/spark/sql/catalyst/expressions/
 *    IntervalExpressionsSuite.scala
 *
 * Migration notes:
 * - IntervalExpressionsSuite extends SparkFunSuite with ExpressionEvalHelper,
 *   so we use RapidsTestsTrait
 * - This test suite covers:
 *   - Extract interval components: years, months, days, hours, minutes, seconds
 *   - Year-month interval operations
 *   - Day-time interval operations
 *   - Interval multiplication and division
 *   - Make interval functions
 *   - Interval type conversions and coercion
 */
class RapidsIntervalExpressionsSuite
    extends IntervalExpressionsSuite with RapidsTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsIntervalExpressionsSuite

  // Let the framework inspect the executed projection for ANSI interval arithmetic.
  // CalendarIntervalType still follows the default unsupported-type path.
  override def checkDataTypeSupported(expr: Expression): Boolean = expr.dataType match {
    case _: DayTimeIntervalType | _: YearMonthIntervalType => true
    case _ => super.checkDataTypeSupported(expr)
  }
}

object RapidsIntervalExpressionsSuite
    extends SuiteTestSettings[RapidsIntervalExpressionsSuite](strictGpuValidation = false)
