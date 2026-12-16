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
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package com.nvidia.spark.rapids.shims

import org.apache.spark.SparkContext
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.Attribute
import org.apache.spark.sql.connector.write.V1Write
import org.apache.spark.sql.execution.SQLExecution
import org.apache.spark.sql.execution.metric.{SQLMetric, SQLMetrics}

/**
 * Databricks V1 fallback writes publish the V1Write custom metrics and, when the exec has output
 * columns and the write reports both output and copied rows, return the inserted row count as
 * (num_affected_rows, num_inserted_rows).
 */
object GpuV1FallbackWritersShims {
  private val NUM_OUTPUT_ROWS = "numOutputRows"
  private val NUM_COPIED_ROWS = "numCopiedRows"

  def createWriteMetrics(sc: SparkContext, write: V1Write): Map[String, SQLMetric] =
    write.supportedCustomMetrics().map { customMetric =>
      customMetric.name() -> SQLMetrics.createV2CustomMetric(sc, customMetric)
    }.toMap

  def runWrite(
      sc: SparkContext,
      write: V1Write,
      writeMetrics: Map[String, SQLMetric],
      output: Seq[Attribute])(doWrite: => Unit): Seq[InternalRow] = {
    try {
      doWrite
    } finally {
      write.reportDriverMetrics().foreach { taskMetric =>
        writeMetrics.get(taskMetric.name()).foreach(_.set(taskMetric.value()))
      }
      if (writeMetrics.nonEmpty) {
        val executionId = sc.getLocalProperty(SQLExecution.EXECUTION_ID_KEY)
        SQLMetrics.postDriverMetricUpdates(sc, executionId, writeMetrics.values.toSeq)
      }
    }
    (writeMetrics.get(NUM_OUTPUT_ROWS), writeMetrics.get(NUM_COPIED_ROWS)) match {
      case (Some(outputRows), Some(copiedRows)) if output.nonEmpty =>
        val insertedRows = outputRows.value - copiedRows.value
        Seq(InternalRow(insertedRows, insertedRows))
      case _ =>
        Nil
    }
  }
}
