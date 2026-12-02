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
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims

import scala.collection.immutable.ArraySeq

import com.google.common.base.Objects
import com.nvidia.spark.rapids.{GpuBatchScanExecMetrics, GpuMetric, GpuScan}
import com.nvidia.spark.rapids.perf.HistorySizedFileScan

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, DynamicPruningExpression,
  Expression, Literal, SortOrder}
import org.apache.spark.sql.catalyst.plans.QueryPlan
import org.apache.spark.sql.catalyst.plans.physical.SinglePartition
import org.apache.spark.sql.catalyst.util.truncatedString
import org.apache.spark.sql.connector.catalog.Table
import org.apache.spark.sql.connector.read._
import org.apache.spark.sql.execution.LeafExecNode
import org.apache.spark.sql.execution.datasources.v2.{DataSourceV2ScanExecBase,
  PushDownUtils}
import org.apache.spark.sql.execution.metric.SQLLastAttemptMetrics
import org.apache.spark.sql.rapids.shims.RowLevelOperationTableShims
import org.apache.spark.sql.vectorized.ColumnarBatch

// Spark 5 CPU batch scans can own a runtime-filter child. BatchScanExecMeta rejects those scans
// until GPU execution supports that state, so the GPU implementation remains a leaf.
case class GpuBatchScanExec(
    output: Seq[AttributeReference],
    @transient scan: GpuScan,
    runtimeFilters: Seq[Expression] = Seq.empty,
    ordering: Option[Seq[SortOrder]] = None,
    @transient table: Table,
    keyGroupedPartitioning: Option[Seq[Expression]] = None)
    extends LeafExecNode with DataSourceV2ScanExecBase with GpuBatchScanExecMetrics {

  // All expressions are filter expressions used on the CPU.
  override def gpuExpressions: Seq[Expression] = Nil

  @transient lazy val batch: Batch = if (scan == null) null else scan.toBatch

  import GpuMetric._

  override lazy val allMetrics: Map[String, GpuMetric] = {
    // Spark derives DELETE row counts from scan output rows. Keep this in GPU allMetrics so
    // GpuExec.metrics exposes the last-attempt metric instead of the default cumulative metric.
    val outputRows = if (isDeleteRowLevelOperationTable(table)) {
      GpuMetric.wrap(SQLLastAttemptMetrics.createMetric(sparkContext, DESCRIPTION_NUM_OUTPUT_ROWS))
    } else {
      createMetric(outputRowsLevel, DESCRIPTION_NUM_OUTPUT_ROWS)
    }
    Map(
      NUM_OUTPUT_ROWS -> outputRows,
      NUM_OUTPUT_BATCHES -> createMetric(outputBatchesLevel, DESCRIPTION_NUM_OUTPUT_BATCHES),
      OP_TIME_NEW -> createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_OP_TIME_NEW)) ++
      additionalMetrics
  }

  private def isDeleteRowLevelOperationTable(table: Table): Boolean = {
    RowLevelOperationTableShims.isDeleteRowLevelOperationTable(table)
  }

  override def equals(other: Any): Boolean = other match {
    case other: GpuBatchScanExec =>
      this.batch != null && this.batch == other.batch &&
        this.runtimeFilters == other.runtimeFilters &&
        this.prunedKeyGroupedPartitioning == other.prunedKeyGroupedPartitioning
    case _ =>
      false
  }

  override def hashCode(): Int =
    Objects.hashCode(batch, runtimeFilters, prunedKeyGroupedPartitioning)

  // Keep in sync with Spark BatchScanExec: dangling keys after column pruning are planner
  // metadata and must not affect equals, hashCode, or canonicalize.
  @transient lazy val prunedKeyGroupedPartitioning: Option[Seq[Expression]] =
    keyGroupedPartitioning.map(_.filter(_.references.subsetOf(outputSet)))

  @transient override lazy val inputPartitions: Seq[InputPartition] =
    ArraySeq.unsafeWrapArray(batch.planInputPartitions())

  @transient lazy val filteredPartitions: Seq[Option[InputPartition]] =
    PushDownUtils.replanWithRuntimeFilters(
      scan,
      runtimeFilters,
      table,
      output,
      // Full-width keys as the source reported them. outputPartitioning may project
      // pruned key columns away and is a Partitioning, not Option[KeyedPartitioning].
      reportedKeyedPartitioning,
      inputPartitions)

  override lazy val readerFactory: PartitionReaderFactory = batch.createReaderFactory()

  override lazy val inputRDD: RDD[InternalRow] = {
    scan.metrics = allMetrics
    val rdd = if (filteredPartitions.isEmpty && outputPartitioning == SinglePartition) {
      sparkContext.parallelize(Seq.empty[InternalRow], 1)
    } else {
      new GpuDataSourceRDD(
        sparkContext,
        filteredPartitions.map(_.toSeq),
        MissingFileErrorShim.wrapReaderFactory(readerFactory),
        includeRefreshHint = false,
        customMetricsFactory = new Spark42GpuDataSourceCustomMetricsFactory(scanCustomSQLMetrics))
    }
    postDriverMetrics(scan.reportDriverMetrics())
    rdd
  }

  override def doCanonicalize(): GpuBatchScanExec = {
    this.copy(
      output = output.map(QueryPlan.normalizeExpressions(_, output)),
      runtimeFilters = QueryPlan.normalizePredicates(
        runtimeFilters.filterNot(_ == DynamicPruningExpression(Literal.TrueLiteral)),
        output),
      // SPARK-58120: normalizeExpressions preserves key order; normalizePredicates can reorder.
      keyGroupedPartitioning = prunedKeyGroupedPartitioning.map(
        _.map(QueryPlan.normalizeExpressions(_, output))))
  }

  override def simpleString(maxFields: Int): String = {
    val truncatedOutputString = truncatedString(output, "[", ", ", "]", maxFields)
    val runtimeFiltersString = s"RuntimeFilters: ${runtimeFilters.mkString("[", ",", "]")}"
    val result = s"$nodeName$truncatedOutputString ${scan.description()} $runtimeFiltersString"
    redact(result)
  }

  override def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    val numOutputRows = longMetric("numOutputRows")
    val rdd = inputRDD.asInstanceOf[RDD[ColumnarBatch]]
    // Per execution: a re-run plan reuses `inputRDD`. The partitions are planned by now.
    HistorySizedFileScan.registerForExecution(scan, sparkContext)
    rdd.map { b =>
      numOutputRows += b.numRows()
      b
    }
  }

  override def nodeName: String = s"GpuBatchScan ${table.name()}".trim
}
