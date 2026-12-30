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
{"spark":["350"],"carryForward":"sameMinor"}
{"spark":["400"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.iceberg.spark.source

import java.io.File
import java.time.Duration
import java.util.Collections
import java.util.concurrent.atomic.AtomicInteger

import scala.collection.JavaConverters._

import com.nvidia.spark.history.{DimMatch, DimValue, MetricQuery, MetricStores}
import com.nvidia.spark.rapids.RapidsConf
import com.nvidia.spark.rapids.iceberg.ShimUtils
import com.nvidia.spark.rapids.perf.ScanExpansionRatio
import com.nvidia.spark.rapids.shims.GpuBatchScanExec
import org.scalatest.concurrent.Eventually._
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.SpanSugar._

import org.apache.spark.SparkConf
import org.apache.spark.sql.Row
import org.apache.spark.sql.connector.read.{Batch, InputPartition, PartitionReaderFactory}
import org.apache.spark.sql.execution.datasources.v2.BatchScanExec

/**
 * GPU reads of Iceberg scans regrouped by scan split history return the same rows as CPU reads.
 * History settings are startup-only, so the suite runs its own GPU session with them on.
 */
class GpuIcebergScanSplitHistorySuite extends AnyFunSuite with IcebergSplitTables {

  override protected def sessionConf(conf: SparkConf): SparkConf = conf
    .set("spark.plugins", "com.nvidia.spark.SQLPlugin")
    .set("spark.rapids.sql.history.metrics.provider", "local")
    .set("spark.rapids.sql.history.metrics.local.path",
      new File(dir, "history.db").getAbsolutePath)
    .set("spark.rapids.sql.history.scanSplit.enabled", "true")
    // The test tables are small; let history size them.
    .set("spark.rapids.sql.history.scanSplit.minBytes", "16k")

  // Deterministic, so that GPU and CPU rows can be compared.
  override protected def padColumn: String = "repeat(cast(id as string), 8)"

  override protected def setUp(body: => Unit): Unit = onCpu(body)

  private def onCpu[T](body: => T): T = {
    spark.conf.set("spark.rapids.sql.enabled", "false")
    try body finally spark.conf.set("spark.rapids.sql.enabled", "true")
  }

  private def rows(sql: String): Seq[Row] =
    spark.sql(sql).collect().toSeq.sortBy(_.getLong(0))

  private def partitions(sql: String): Int = spark.sql(sql).rdd.getNumPartitions

  /** Scan split ratios in the history store recorded for `sql`'s scan plan. */
  private def recorded(sql: String): Int = {
    val cpuScan = spark.sql(sql).queryExecution.sparkPlan
      .collectFirst { case b: BatchScanExec => b.scan }.get
    val plan = new GpuSparkBatchQueryScan(cpuScan, new RapidsConf(Map.empty[String, String]),
      false).historyKey().get.plan
    val query = MetricQuery.builder(ScanExpansionRatio.metric)
      .where(ScanExpansionRatio.planDimension, DimMatch.equalTo(DimValue.of(plan)))
      .window(0L, System.currentTimeMillis() + 1).build()
    MetricStores.current().lookup(Collections.singletonList(query), Duration.ofSeconds(10))
      .get(0).value().size()
  }

  test("a scan is recorded each time its query runs, and not when it is only planned") {
    val sql = "SELECT id, p, pad FROM local.db.t WHERE p = 3"
    partitions(sql) // plans the scan outside a SQL execution
    assert(recorded(sql) == 0)
    spark.sql(sql).collect()
    eventually(timeout(10.seconds), interval(100.millis))(assert(recorded(sql) == 1))
    // A new query: from Spark 4.0 an executed plan keeps its RDD, so running the same Dataset
    // again does not execute its scan again.
    spark.sql(sql).collect()
    eventually(timeout(10.seconds), interval(100.millis))(assert(recorded(sql) == 2))
  }

  test("a learned split takes precedence over adaptive packing and Iceberg split sizes") {
    // Keep nine files so a split bounded by two-way parallelism can fit multiple files.
    val sql = "SELECT id, p FROM local.db.t WHERE p < 3"
    val adaptive = RapidsConf.ICEBERG_READ_ADAPTIVE_SPLIT_SIZE_ENABLED.legacyKey
    withSqlConf("spark.sql.files.maxPartitionBytes" -> "32768") {
      assert(spark.sql(sql).queryExecution.executedPlan.toString.contains("GpuBatchScan"))
      val nativeParts = onCpu(partitions(sql))
      assert(partitions(sql) == nativeParts)
      val expected = onCpu(rows(sql))
      withSqlConf(adaptive -> "true") {
        val adaptiveParts = partitions(sql)
        assert(adaptiveParts > nativeParts)
        assert(rows(sql) == expected)
        // Keep the same Spark cap. Only a history hit can group these small files together.
        eventually(timeout(10.seconds), interval(100.millis)) {
          assert(partitions(sql) < adaptiveParts)
        }
        val learnedParts = partitions(sql)
        def explicit = spark.read.option("split-size", "16384").table("local.db.t")
          .where("p < 3").select("id", "p")
        assert(onCpu(explicit.rdd.getNumPartitions) > learnedParts)
        assert(explicit.rdd.getNumPartitions == learnedParts)
        withSqlConf(adaptive -> "false") {
          val scan = explicit.queryExecution.sparkPlan
            .collectFirst { case b: BatchScanExec => b.scan }.get
          val gpu = new GpuSparkBatchQueryScan(scan, new RapidsConf(spark.sessionState.conf), false)
          val calls = new AtomicInteger()
          val batch = new GpuSparkBatch(gpu) {
            override lazy val cpuBatch: Batch =
              new CountingIcebergBatch(GpuSparkScanAccess.taskGroups(scan), calls)
          }
          assert(!batch.planner.usesIcebergGrouping())
          assert(calls.get() == 0)
          assert(batch.cpuPartitions.length == learnedParts)
          assert(calls.get() == 1)
          assert(explicit.rdd.getNumPartitions == learnedParts)
          assert(rows(sql) == expected)
        }
      }
    }
  }

  test("a regrouped GPU Iceberg scan returns the same rows as the CPU") {
    val sql = "SELECT id, p, pad FROM local.db.t WHERE p < 3"
    assert(spark.sql(sql).queryExecution.executedPlan.toString.contains("GpuBatchScan"))
    val icebergParts = onCpu(partitions(sql))
    rows(sql) // records the scan's ratio when the query ends
    // The recording is written after the query-end event.
    eventually(timeout(10.seconds), interval(100.millis)) {
      assert(partitions(sql) != icebergParts, s"not regrouped: $icebergParts partitions")
    }
    assert(rows(sql) == onCpu(rows(sql)))
  }

  for (table <- Seq("t", "mor")) {
    test(s"GPU reads multiple files per group and matches CPU rows for local.db.$table") {
      withSqlConf(RapidsConf.ICEBERG_READ_ADAPTIVE_SPLIT_SIZE_ENABLED.key -> "true",
          "spark.sql.files.minPartitionNum" -> "1",
          "spark.sql.files.maxPartitionBytes" -> "134217728",
          "spark.sql.files.openCostInBytes" -> "4096") {
        // Make Iceberg assign one file per group. Use a fresh projection for a history miss.
        def read = spark.read.option("file-open-cost", "134217728")
          .table(s"local.db.$table").select("id", "pad")
        val (nativeParts, expected) = onCpu {
          val df = read
          (df.rdd.getNumPartitions, df.collect().toSeq.sortBy(_.getLong(0)))
        }
        val df = read
        val gpu = df.queryExecution.executedPlan.collectFirst {
          case b: GpuBatchScanExec => b.scan.asInstanceOf[GpuSparkBatchQueryScan]
        }.get
        val parts = gpu.toBatch.cpuPartitions
        assert(parts.length < nativeParts)
        val tasks = parts.map(p => GpuSparkScanAccess.taskGroup(p).tasks().asScala.toSeq
          .map(_.asFileScanTask()))
        assert(tasks.exists(_.map(t => ShimUtils.locationOf(t.file())).distinct.size > 1))
        if (table == "mor") {
          assert(tasks.exists(_.exists(!_.deletes().isEmpty)))
          assert(expected.nonEmpty && expected.forall(_.getLong(0) % 7 != 0))
        }
        assert(df.collect().toSeq.sortBy(_.getLong(0)) == expected)
      }
    }
  }

  test("adaptive packing preserves deletes and CPU rows without training scan history") {
    val sql = "SELECT id, p, pad FROM local.db.mor WHERE p < 3"
    // Iceberg packs the small files into one group. Force the GPU to separate them.
    withSqlConf(RapidsConf.ICEBERG_READ_ADAPTIVE_SPLIT_SIZE_ENABLED.key -> "true",
        "spark.sql.files.maxPartitionBytes" -> "32768") {
      assert(spark.sql(sql).queryExecution.executedPlan.toString.contains("GpuBatchScan"))
      val icebergParts = onCpu(partitions(sql))
      assert(partitions(sql) > icebergParts)
      assert(rows(sql) == onCpu(rows(sql)))
      val scan = spark.sql(sql).queryExecution.sparkPlan
        .collectFirst { case b: BatchScanExec => b.scan }.get
      val gpu = new GpuSparkBatchQueryScan(scan, new RapidsConf(spark.sessionState.conf), false)
      assert(gpu.historyKey().isEmpty)
      gpu.toBatch.planInputPartitions()
      assert(!gpu.plannedForRecording)
    }
  }
}

/** The batch rebuilt with learned groups shares the original batch's planning counter. */
private[source] final class CountingIcebergBatch(groups: java.util.List[_], calls: AtomicInteger)
    extends Batch {
  override def planInputPartitions(): Array[InputPartition] = {
    calls.incrementAndGet()
    Array.fill[InputPartition](groups.size())(new InputPartition {})
  }

  override def createReaderFactory(): PartitionReaderFactory =
    throw new UnsupportedOperationException("planning only")
}
