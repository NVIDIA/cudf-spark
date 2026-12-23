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
{"spark":["400","411","420","430"],"carryForward":"sameMinor"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids

import java.util.concurrent.ConcurrentLinkedQueue

import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.scheduler.{SparkListener, SparkListenerEvent}
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.AttributeReference
import org.apache.spark.sql.catalyst.plans.logical.LocalRelation
import org.apache.spark.sql.connector.catalog.SupportsWrite
import org.apache.spark.sql.connector.metric.{CustomMetric, CustomSumMetric, CustomTaskMetric}
import org.apache.spark.sql.connector.write.V1Write
import org.apache.spark.sql.execution.SQLExecution
import org.apache.spark.sql.execution.ui.SparkListenerDriverAccumUpdates
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.sources.InsertableRelation
import org.apache.spark.sql.types.LongType

/**
 * Released Spark 4.x V1 fallback writes return no rows. Spark 5.0 (SPARK-58239) returns INSERT
 * result rows, so this suite skips it: https://github.com/NVIDIA/cudf-spark/issues/17504
 */
class GpuV1FallbackWritersSuite extends SparkQueryCompareTestSuite with MockitoSugar {
  test("V1 fallback writes publish the V1Write custom metrics and return no rows") {
    withGpuSparkSession { spark =>
      val sc = spark.sparkContext
      val plan = LocalRelation(
        Seq(AttributeReference("id", LongType)()), (0L until 3L).map(InternalRow(_)))
      // SQLMetrics.postDriverMetricUpdates posts only within a SQL execution.
      val executionId = 987654321L
      val listener = new DriverAccumUpdatesListener
      sc.addSparkListener(listener)
      try {
        Seq[V1Write => GpuV1FallbackWriters](
          GpuAppendDataExecV1(mock[SupportsWrite], plan, () => (), _),
          GpuOverwriteByExpressionExecV1(mock[SupportsWrite], plan, () => (), _)
        ).foreach { newExec =>
          val exec = newExec(new RowCountingV1Write)
          sc.setLocalProperty(SQLExecution.EXECUTION_ID_KEY, executionId.toString)
          val rows = try {
            exec.executeCollect()
          } finally {
            sc.setLocalProperty(SQLExecution.EXECUTION_ID_KEY, null)
          }
          assert(rows.isEmpty)
          val metric = exec.metrics(WrittenRowsMetric.NAME)
          assert(metric.value == 3)
          TrampolineUtil.waitForListenerEvents(sc, 10000)
          assert(listener.updates.contains((executionId, metric.id, 3L)))
        }
      } finally {
        sc.removeSparkListener(listener)
      }
    }
  }
}

/** Records the driver-side SQL metric updates posted to the listener bus. */
class DriverAccumUpdatesListener extends SparkListener {
  /** (execution id, accumulator id, value) */
  val updates = new ConcurrentLinkedQueue[(Long, Long, Long)]()

  override def onOtherEvent(event: SparkListenerEvent): Unit = event match {
    // Match by type: Databricks adds fields to this case class, so its extractor arity differs.
    case e: SparkListenerDriverAccumUpdates =>
      e.accumUpdates.foreach { case (id, value) => updates.add((e.executionId, id, value)) }
    case _ =>
  }
}

/** A V1Write that reports the number of rows it inserted as a custom driver metric. */
class RowCountingV1Write extends V1Write {
  @volatile private var writtenRows = 0L

  override def toInsertableRelation(): InsertableRelation = new InsertableRelation {
    override def insert(data: DataFrame, overwrite: Boolean): Unit = writtenRows = data.count()
  }

  override def supportedCustomMetrics(): Array[CustomMetric] = Array(new WrittenRowsMetric)

  override def reportDriverMetrics(): Array[CustomTaskMetric] = Array(new CustomTaskMetric {
    override def name(): String = WrittenRowsMetric.NAME
    override def value(): Long = writtenRows
  })
}

object WrittenRowsMetric {
  val NAME = "writtenRows"
}

/** Spark instantiates custom metrics by class name, so this needs a no-argument constructor. */
class WrittenRowsMetric extends CustomSumMetric {
  override def name(): String = WrittenRowsMetric.NAME
  override def description(): String = "rows written by the test V1Write"
}
