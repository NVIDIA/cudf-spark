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

package com.nvidia.spark.rapids.perf

import java.nio.file.Files
import java.time.Duration

import com.nvidia.spark.history.MetricStores
import org.apache.hadoop.fs.Path
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.connector.read.PartitionReaderFactory
import org.apache.spark.sql.execution.SQLExecution
import org.apache.spark.sql.execution.datasources.InMemoryFileIndex
import org.apache.spark.sql.execution.datasources.v2.FileScan
import org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionEnd
import org.apache.spark.sql.types.StructType

/**
 * When a DSv2 file scan is queued for recording: every time its exec runs, inside a SQL execution.
 * Needs a local SparkSession.
 */
class HistorySizedFileScanSuite extends AnyFunSuite {

  private val policy = HistoryPolicy(Duration.ofMillis(100), Duration.ofSeconds(5))

  /**
   * Extends `FileScan` as GPU scans do. Spark 5's `ParquetScan` inherits a final `partitions`
   * from `RuntimePartitionPruningFileScan`, so it cannot be mixed with `HistorySizedFileScan`.
   */
  private class HistoryFileScan(
      override val sparkSession: SparkSession,
      override val fileIndex: InMemoryFileIndex,
      override val dataSchema: StructType) extends FileScan with HistorySizedFileScan {
    override val readDataSchema: StructType = dataSchema
    override val readPartitionSchema: StructType = StructType(Nil)
    override val partitionFilters: Seq[Expression] = Seq.empty
    override val dataFilters: Seq[Expression] = Seq.empty

    override def isSplitable(path: Path): Boolean = true

    override def createReaderFactory(): PartitionReaderFactory =
      throw new UnsupportedOperationException("not used by planning tests")
  }

  /** Runs `body` with a scan over real Parquet files; history is on unless `historyOn` is false. */
  private def withScan(historyOn: Boolean = true)(
      body: (SparkSession, HistorySizedFileScan) => Unit): Unit = {
    val spark = SparkSession.builder().master("local[1]").getOrCreate()
    val dir = Files.createTempDirectory("history-sized-scan")
    val registration = MetricStores.install(new FakeMetricStore)
    ExecutionEndCallbacks.start()
    if (historyOn) {
      ScanSplitHeuristic.instance.enable(policy)
    }
    try {
      val out = new Path(dir.toUri.toString, "t")
      spark.range(0, 1000).write.parquet(out.toString)
      val schema = spark.read.parquet(out.toString).schema
      val index = new InMemoryFileIndex(spark, Seq(out), Map.empty, None)
      val scan = new HistoryFileScan(spark, index, schema)
      scan.planInputPartitions() // the exec's inputRDD plans the partitions first
      body(spark, scan)
    } finally {
      ScanSplitHeuristic.instance.disable()
      ExecutionEndCallbacks.shutdown()
      registration.close()
      spark.stop()
    }
  }

  private def inExecution(spark: SparkSession, id: Long)(body: => Unit): Unit = {
    spark.sparkContext.setLocalProperty(SQLExecution.EXECUTION_ID_KEY, id.toString)
    try {
      body
    } finally {
      spark.sparkContext.setLocalProperty(SQLExecution.EXECUTION_ID_KEY, null)
    }
  }

  test("a scan is queued under its SQL execution, and again each time it executes") {
    withScan() { (spark, scan) =>
      inExecution(spark, 7L) {
        scan.registerForExecution(spark.sparkContext)
      }
      assert(ExecutionEndCallbacks.trackedCount == 1)
      ExecutionEndCallbacks.listener.onOtherEvent(SparkListenerSQLExecutionEnd(7L, 0L))
      assert(ExecutionEndCallbacks.trackedCount == 0, "the ended execution is drained")
      // The same plan runs again in a later execution: it is queued again.
      inExecution(spark, 8L) {
        scan.registerForExecution(spark.sparkContext)
      }
      assert(ExecutionEndCallbacks.trackedCount == 1)
    }
  }

  test("a scan registered outside any SQL execution is not tracked") {
    withScan() { (spark, scan) =>
      scan.registerForExecution(spark.sparkContext)
      assert(ExecutionEndCallbacks.trackedCount == 0)
    }
  }

  test("a scan is not queued while history is off") {
    withScan(historyOn = false) { (spark, scan) =>
      inExecution(spark, 9L) {
        scan.registerForExecution(spark.sparkContext)
      }
      assert(ExecutionEndCallbacks.trackedCount == 0)
    }
  }

  test("the exec helper ignores a scan that has no history support") {
    withScan() { (spark, _) =>
      inExecution(spark, 10L) {
        HistorySizedFileScan.registerForExecution("not a history scan", spark.sparkContext)
      }
      assert(ExecutionEndCallbacks.trackedCount == 0)
    }
  }
}
