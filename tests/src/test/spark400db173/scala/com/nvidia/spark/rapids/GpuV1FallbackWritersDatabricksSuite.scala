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
package com.nvidia.spark.rapids

import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference}
import org.apache.spark.sql.catalyst.plans.logical.LocalRelation
import org.apache.spark.sql.connector.catalog.SupportsWrite
import org.apache.spark.sql.connector.metric.{CustomMetric, CustomSumMetric, CustomTaskMetric}
import org.apache.spark.sql.connector.write.V1Write
import org.apache.spark.sql.sources.InsertableRelation
import org.apache.spark.sql.types.LongType

class GpuV1FallbackWritersDatabricksSuite extends SparkQueryCompareTestSuite
    with MockitoSugar {
  private val insertOutput = Seq(
    AttributeReference("num_affected_rows", LongType)(),
    AttributeReference("num_inserted_rows", LongType)())

  test("Databricks V1 fallback writes return output rows minus copied rows") {
    withGpuSparkSession { _ =>
      val plan = LocalRelation(Seq(AttributeReference("id", LongType)()), Nil)
      Seq[(V1Write, Seq[Attribute]) => GpuV1FallbackWriters](
        GpuAppendDataExecV1(mock[SupportsWrite], plan, () => (), _, _),
        GpuOverwriteByExpressionExecV1(mock[SupportsWrite], plan, () => (), _, _)
      ).foreach { newExec =>
        val rows = newExec(new FixedRowCountsV1Write(5L, 2L), insertOutput).executeCollect()
        assert(rows.map(row => (row.getLong(0), row.getLong(1))).toSeq == Seq((3L, 3L)))
        // An exec without output columns returns no row, even when the write reports counts.
        assert(newExec(new FixedRowCountsV1Write(5L, 2L), Nil).executeCollect().isEmpty)
      }
    }
  }
}

/** A V1Write that writes nothing and reports fixed numOutputRows and numCopiedRows. */
class FixedRowCountsV1Write(outputRows: Long, copiedRows: Long) extends V1Write {
  override def toInsertableRelation(): InsertableRelation = new InsertableRelation {
    override def insert(data: DataFrame, overwrite: Boolean): Unit = ()
  }

  override def supportedCustomMetrics(): Array[CustomMetric] =
    Array(new NumOutputRowsMetric, new NumCopiedRowsMetric)

  override def reportDriverMetrics(): Array[CustomTaskMetric] = Array(
    FixedRowCountsV1Write.taskMetric("numOutputRows", outputRows),
    FixedRowCountsV1Write.taskMetric("numCopiedRows", copiedRows))
}

object FixedRowCountsV1Write {
  def taskMetric(metricName: String, metricValue: Long): CustomTaskMetric = new CustomTaskMetric {
    override def name(): String = metricName
    override def value(): Long = metricValue
  }
}

/** Spark instantiates custom metrics by class name, so these need no-argument constructors. */
class NumOutputRowsMetric extends CustomSumMetric {
  override def name(): String = "numOutputRows"
  override def description(): String = "rows written by the test V1Write"
}

class NumCopiedRowsMetric extends CustomSumMetric {
  override def name(): String = "numCopiedRows"
  override def description(): String = "existing rows rewritten by the test V1Write"
}
