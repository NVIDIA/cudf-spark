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

package org.apache.spark.sql.rapids.execution

import java.util.concurrent.{CountDownLatch, TimeUnit}

import ai.rapids.cudf.Cuda
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.shims.SparkShimImpl
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{SparkConf, TaskContext}
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.{DataFrame, Row, SparkSession}
import org.apache.spark.sql.catalyst.expressions.Attribute
import org.apache.spark.sql.catalyst.plans.{ExistenceJoin, LeftAnti, LeftOuter, LeftSemi}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.exchange.ENSURE_REQUIREMENTS
import org.apache.spark.sql.functions.{broadcast, col}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.types.StructType
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.util.Utils

/** Observe the real join's build boundary without replacing the cache or its borrow operation. */
private class ObservedBuildExchange(
    childPlan: SparkPlan,
    beforeBuild: () => Unit,
    afterBorrow: ColumnarBatch => Unit)
  extends GpuShuffleExchangeExec(GpuSinglePartitioning, childPlan,
    ENSURE_REQUIREMENTS)(GpuSinglePartitioning) {

  override private[execution] def executeDriverlessBroadcastBuild(
      schema: StructType,
      output: Seq[Attribute],
      joinMetrics: Map[String, GpuMetric],
      conf: SQLConf): RDD[ColumnarBatch] = {
    val before = beforeBuild
    val after = afterBorrow
    super.executeDriverlessBroadcastBuild(schema, output, joinMetrics, conf).mapPartitions { it =>
      before()
      it.map { batch =>
        closeOnExcept(batch) { borrowed =>
          after(borrowed)
          borrowed
        }
      }
    }
  }
}

private object DriverlessScanBarrier {
  @volatile var ready = new CountDownLatch(2)
}

class GpuDriverlessBroadcastBuildOrderSuite extends AnyFunSuite with BeforeAndAfterEach {
  private var spark: SparkSession = _

  private def start(bounded: Boolean = false, hybrid: Boolean = false): Unit = {
    assume(!ShimLoader.getShimVersion.isInstanceOf[DatabricksShimVersion],
      "Databricks plans no driverless broadcast")
    assume(Cuda.isEnvCompatibleForTesting, "CUDA device is unavailable")
    SparkSession.getActiveSession.foreach(_.stop())
    SparkSession.clearActiveSession()
    SparkSession.clearDefaultSession()
    val conf = new SparkConf()
      .setMaster("local[2]")
      .setAppName(getClass.getSimpleName)
      .set("spark.ui.enabled", "false")
      .set("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .set("spark.shuffle.manager", ShimLoader.getRapidsShuffleManagerClass)
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.sources.useV1SourceList", "parquet")
      .set(RowBasedShuffleChecksumConf.ChecksumEnabledKey, "false")
      .set(RowBasedShuffleChecksumConf.ChecksumMismatchFullRetryKey, "false")
      .set(RapidsConf.SQL_ENABLED.key, "true")
      .set(RapidsConf.SHUFFLE_MANAGER_MODE.key, "UCX")
      .set(RapidsConf.DRIVERLESS_BROADCAST_ENABLED.key, "true")
      .set(RapidsConf.HASH_TABLE_REUSE.key, "false")
      .set(RapidsConf.MAX_CONCURRENT_GPU_TASKS.key, "1")
      .set(RapidsConf.METRICS_LEVEL.key, "DEBUG")
      .set(RapidsConf.PARQUET_READER_TYPE.key, "MULTITHREADED")
      .set(RapidsConf.MULTITHREAD_READ_MEMORY_LIMIT_ENABLED.key, bounded.toString)
    if (hybrid) {
      conf.set(RapidsConf.PARQUET_HYBRID_SCAN_ENABLED.key, "true")
        .set(RapidsConf.TEST_PARQUET_HYBRID_SCAN_FAIL_ON_FALLBACK.key, "true")
        .set(RapidsConf.CHUNKED_READER.key, "false")
        .set(RapidsConf.READER_GPU_DIRECT_STORAGE_MODE.key, "ON")
    }
    spark = SparkSession.builder().config(conf).getOrCreate()
  }

  override def afterEach(): Unit = {
    try {
      if (spark != null) {
        spark.stop()
        spark = null
      }
    } finally {
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      super.afterEach()
    }
  }

  private def driverless(df: DataFrame): GpuDriverlessBroadcastHashJoinExec = {
    val plan = df.queryExecution.executedPlan
    val joins = SparkShimImpl.findOperators(plan,
      _.isInstanceOf[GpuDriverlessBroadcastHashJoinExec])
    assert(joins.size == 1, plan.toString)
    val join = joins.head.asInstanceOf[GpuDriverlessBroadcastHashJoinExec]
    assert(join.buildSide == GpuBuildRight)
    join
  }

  private def collectProbeKeys(
      join: GpuDriverlessBroadcastHashJoinExec,
      before: () => Unit,
      after: ColumnarBatch => Unit = _ => ()): Seq[Long] = {
    val exchange = join.right.asInstanceOf[GpuShuffleExchangeExec]
    val observed = new ObservedBuildExchange(exchange.child, before, after)
    join.copy(right = observed).executeColumnar().mapPartitions { batches =>
      batches.flatMap { batch =>
        withResource(batch) { cb =>
          withResource(GpuColumnVector.extractBases(cb).head.copyToHost()) { col =>
            Array.tabulate(cb.numRows())(i => col.getLong(i))
          }
        }
      }
    }.collect().sorted.toSeq
  }

  for (hybrid <- Seq(false, true); bounded <- Seq(false, true)) {
    test(s"Parquet prefetch at build acquisition, hybrid=$hybrid, memory limit enabled=$bounded") {
      start(bounded, hybrid)
      val dir = Utils.createTempDir()
      try {
        val path = dir.getCanonicalPath + "/probe"
        spark.range(0, 32, 1, 2).write.parquet(path)
        val stream = spark.read.parquet(path).where("id >= 0").selectExpr("id AS pk")
        val build = spark.range(0, 32, 1, 1).selectExpr("id AS bk")
        val join = driverless(stream.join(broadcast(build), col("pk") === col("bk")))
        val scan = join.left.collectFirst { case s: GpuFileSourceScanExec => s }.get
        // EXPLAIN and the SQL UI can materialize this lazy metadata before execution.
        assert(scan.metadata("Eager_IO_Prefetch") == (!bounded).toString)
        val submitted = scan.metrics("numPartedFiles")
        val decoded = scan.metrics(GpuMetric.NUM_OUTPUT_BATCHES)
        // GDS is requested, not required: even a device-capable reader must defer device reads.
        val deviceBytes = if (hybrid) {
          Some(scan.metrics(GpuMetric.HYBRID_SCAN_DEVICE_BYTES_READ))
        } else {
          None
        }
        DriverlessScanBarrier.ready = new CountDownLatch(2)
        val keys = collectProbeKeys(join, () => {
          require((submitted.value > 0) == !bounded, s"files at build: ${submitted.value}")
          require(decoded.value == 0)
          deviceBytes.foreach { bytes =>
            require(bytes.isZero, s"device bytes at build: ${bytes.value}")
          }
          require(GpuSemaphore.getLastSemAcqAndRelTime(TaskContext.get())._1 == 0)
          // Both task slots must reach the build with only one GPU permit available.
          DriverlessScanBarrier.ready.countDown()
          require(DriverlessScanBarrier.ready.await(30, TimeUnit.SECONDS))
        })
        assert(keys == (0L until 32L))
        assert(submitted.value == 2)
        assert(decoded.value > 0)
        if (hybrid) {
          assert(scan.metrics(GpuMetric.HYBRID_SCAN_SPLITS).value == 2)
        }
      } finally {
        Utils.deleteRecursively(dir)
      }
    }
  }

  test("streamed Parquet joins match CPU for nulls and duplicate keys") {
    start()
    spark.conf.set(RapidsConf.READER_MULTITHREADED_READ_KEEP_ORDER.key, "false")
    val dir = Utils.createTempDir()
    try {
      val path = dir.getCanonicalPath + "/probe"
      spark.range(0, 12, 1, 2)
        .selectExpr("id AS pv", "IF(id = 0, NULL, id % 4) AS pk").write.parquet(path)
      def query(session: SparkSession, kind: String): DataFrame = {
        val probe = session.read.parquet(path).filter("pv < 10").select("pk", "pv")
        val build = session.range(0, 6, 1, 1).selectExpr("id % 3 AS bk", "id AS bv")
        if (kind == "existence") {
          probe.createOrReplaceTempView("probe")
          build.createOrReplaceTempView("build")
          // The disjunction keeps EXISTS from reducing to a semi join.
          session.sql("""SELECT pk, pv FROM probe
            |WHERE pv = 0 OR EXISTS (
            |  SELECT /*+ BROADCAST(build) */ 1 FROM build WHERE bk = pk)""".stripMargin)
        } else {
          probe.join(broadcast(build), col("pk") === col("bk"), kind)
        }
      }
      val cpu = spark.newSession()
      cpu.conf.set(RapidsConf.SQL_ENABLED.key, "false")
      for (kind <- Seq("left_outer", "left_semi", "left_anti", "existence")) {
        withClue(kind) {
          val reference = query(cpu, kind)
          assert(reference.queryExecution.executedPlan.collect {
            case gpu: GpuExec => gpu
          }.isEmpty)
          val expected = reference.collect().sortBy(_.toString)
          val gpu = query(spark, kind)
          val join = driverless(gpu)
          kind match {
            case "left_outer" => assert(join.joinType == LeftOuter)
            case "left_semi" => assert(join.joinType == LeftSemi)
            case "left_anti" => assert(join.joinType == LeftAnti)
            case "existence" => assert(join.joinType.isInstanceOf[ExistenceJoin])
          }
          assert(gpu.collect().sortBy(_.toString).sameElements(expected))
          val scan = join.left.collectFirst { case s: GpuFileSourceScanExec => s }.get
          assert(scan.metrics("numPartedFiles").value > 0)
          if (kind == "left_outer") {
            assert(gpu.limit(1).collect().length == 1)
          }
        }
      }
    } finally {
      Utils.deleteRecursively(dir)
    }
  }

  test("a resident cached build preserves range split recovery") {
    start()
    val probe = spark.range(0, 256, 1, 1).selectExpr("id AS pk")
    val build = spark.range(0, 256, 255, 1).selectExpr("id AS bk")
    val join = driverless(probe.join(broadcast(build), col("pk") === col("bk")))
    val range = join.left.collectFirst { case r: GpuRangeExec => r }.get
    val batches = range.metrics(GpuMetric.NUM_OUTPUT_BATCHES)
    val keys = collectProbeKeys(join, () => require(batches.value == 0), borrowed => {
      require(GpuColumnVector.extractBases(borrowed).head.getRefCount > 1)
      RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
    })
    assert(batches.value == 2)
    assert(keys == Seq(0L, 255L))
  }

  test("explode does not retain a shared probe key while opening the build") {
    start()
    val probe = spark.range(0, 4, 1, 1)
      .selectExpr("id", "explode(array(id + 1L, id + 2L)) AS v")
    val build = spark.range(0, 4, 1, 1).selectExpr("id AS bk")
    val join = driverless(probe.join(broadcast(build), col("id") === col("bk")))
    val generate = join.left.collectFirst { case g: GpuGenerateExec => g }.get
    val rows = generate.metrics(GpuMetric.NUM_OUTPUT_ROWS)
    val keys = collectProbeKeys(join, () => require(rows.value == 0))
    assert(rows.value == 8)
    assert(keys == Seq(0L, 0L, 1L, 1L, 2L, 2L, 3L, 3L))
  }

  test("left outer join opens the build even for an empty stream") {
    start()
    val build = spark.range(0, 8, 1, 2).selectExpr("id AS bk", "id * 10 AS bv")
    val emptyProbe = spark.range(0, 8, 1, 2).where("id < 0").selectExpr("id AS pk")
    val outer = emptyProbe.join(broadcast(build), col("bk") === col("pk"), "left_outer")
    assert(outer.collect().isEmpty)
    val join = driverless(outer)
    assert(join.metrics("executorBuilds").value + join.metrics("executorBuildCacheHits").value > 0)

    val emptyBuild = build.join(broadcast(emptyProbe), col("bk") === col("pk"), "left_outer")
    assert(emptyBuild.collect().sortBy(_.getLong(0)).toSeq ==
      (0L until 8L).map(i => Row(i, i * 10L, null)))
    driverless(emptyBuild)
  }
}
