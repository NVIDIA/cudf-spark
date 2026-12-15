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
{"spark":["330","350"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/

package com.nvidia.spark.rapids.shims

import org.apache.spark.SparkContext
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.Attribute
import org.apache.spark.sql.connector.write.V1Write
import org.apache.spark.sql.execution.metric.SQLMetric

/** Apache Spark 3.x V1 fallback writes report no write metrics and return no rows. */
object GpuV1FallbackWritersShims {
  def createWriteMetrics(sc: SparkContext, write: V1Write): Map[String, SQLMetric] = Map.empty

  def runWrite(
      sc: SparkContext,
      write: V1Write,
      writeMetrics: Map[String, SQLMetric],
      output: Seq[Attribute])(doWrite: => Unit): Seq[InternalRow] = {
    doWrite
    Nil
  }
}
