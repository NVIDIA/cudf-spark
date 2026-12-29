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

import org.apache.spark.SparkRuntimeException
import org.apache.spark.sql.catalyst.trees.{Origin, SQLQueryContext}
import org.apache.spark.unsafe.types.UTF8String

class RapidsCastErrorUtilsSuite extends AnyFunSuite {
  private def checkInvalidBoolean(error: SparkRuntimeException, expression: String): Unit = {
    assert(error.getCondition == "CAST_INVALID_INPUT")
    val params = error.getMessageParameters
    assert(params.get("expression") == expression)
    assert(params.get("sourceType") == "\"STRING\"")
    assert(params.get("targetType") == "\"BOOLEAN\"")
  }

  test("invalid ANSI Boolean cast preserves the supplied SQL query context") {
    val sql = "CAST('invalid' AS BOOLEAN)"
    val context = Origin(startIndex = Some(0), stopIndex = Some(sql.length - 1),
      sqlText = Some(sql)).context.asInstanceOf[SQLQueryContext]
    val error = RapidsErrorUtils.invalidInputSyntaxForBooleanError(
      UTF8String.fromString("invalid"), context).asInstanceOf[SparkRuntimeException]

    checkInvalidBoolean(error, "'invalid'")
    assert(error.getQueryContext.toSeq == Seq(context))
    assert(error.getQueryContext.head.fragment() == sql)
  }

  Seq(
    ("a nonempty input", UTF8String.fromString("invalid"), "'invalid'"),
    ("an empty input", UTF8String.EMPTY_UTF8, "''"),
    ("a null input", null, "NULL")
  ).foreach { case (label, input, expression) =>
    test(s"invalid ANSI Boolean error without SQL query context formats $label") {
      val error = RapidsErrorUtils.invalidInputSyntaxForBooleanError(input)
        .asInstanceOf[SparkRuntimeException]

      checkInvalidBoolean(error, expression)
      assert(error.getQueryContext.isEmpty)
    }
  }
}
