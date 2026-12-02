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
{"spark":["500"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.execution

import org.apache.spark.sql.catalyst.expressions.{Attribute, PythonUDF}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.python.{ArrowEvalPythonExec, BatchEvalPythonExec}

object PythonExecTestShim {
  def batchEvalPythonExec(
      udfs: Seq[PythonUDF],
      resultAttrs: Seq[Attribute],
      child: SparkPlan): BatchEvalPythonExec = {
    // Preserve the old fixture semantics by passing every child column through the Python exec.
    BatchEvalPythonExec(
      udfs = udfs,
      requiredChildOutput = child.output,
      resultAttrs = resultAttrs,
      child = child,
      evalCondition = None)
  }

  def arrowEvalPythonExec(
      udfs: Seq[PythonUDF],
      resultAttrs: Seq[Attribute],
      child: SparkPlan,
      evalType: Int): ArrowEvalPythonExec = {
    // This fixture models a CPU fallback island, so keep its input row based.
    ArrowEvalPythonExec(
      udfs = udfs,
      requiredChildOutput = child.output,
      resultAttrs = resultAttrs,
      child = child,
      evalType = evalType,
      evalCondition = None)(
      columnarInputEnabled = false)
  }
}
