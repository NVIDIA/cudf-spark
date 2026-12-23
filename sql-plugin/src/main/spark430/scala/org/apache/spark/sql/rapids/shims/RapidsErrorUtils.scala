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
{"spark":["430"],"carryForward":"sameMinor"}
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.shims

import org.apache.spark.sql.catalyst.trees.SQLQueryContext
import org.apache.spark.sql.errors.{DataTypeErrors, QueryExecutionErrors}
import org.apache.spark.sql.types.{DataType, Decimal, DecimalType}

object RapidsErrorUtils extends RapidsErrorUtils340PlusBase
  with SequenceSizeExceededLimitErrorBuilder with ArrayInvalidArgumentErrorUtils {

  override def cannotChangeDecimalPrecisionError(
      value: Decimal,
      toType: DecimalType,
      context: SQLQueryContext = null): ArithmeticException = {
    DataTypeErrors.cannotChangeDecimalPrecisionError(
      value, toType.precision, toType.scale, context)
  }

  override def timestampConstructorOverflowError(
      value: Any,
      dataType: DataType,
      unit: String,
      fallbackMessage: String = "Overflow"): ArithmeticException = {
    QueryExecutionErrors.timestampConstructorOverflowError(value, dataType, unit)
  }
}
