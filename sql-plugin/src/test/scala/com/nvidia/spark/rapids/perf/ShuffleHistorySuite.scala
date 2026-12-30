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

import com.nvidia.spark.history.{MetricStores, Observation}
import com.nvidia.spark.rapids.{GpuCoalesceBatches, GpuFilterExec, GpuProjectExec, GpuRangeExec, GpuRoundRobinPartitioning, GpuTransitionOverrides, RapidsConf, TargetSize}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkContext
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.{SparkSession, SQLContext}
import org.apache.spark.sql.catalyst.plans.logical.Range
import org.apache.spark.sql.catalyst.plans.physical.{RoundRobinPartitioning, UnknownPartitioning}
import org.apache.spark.sql.execution.{FilterExec, ProjectExec, RangeExec, SparkPlan, SQLExecution}
import org.apache.spark.sql.execution.datasources.LogicalRelation
import org.apache.spark.sql.execution.exchange.{ENSURE_REQUIREMENTS, ShuffleExchangeExec}
import org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionEnd
import org.apache.spark.sql.rapids.GpuTaskMetrics
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.sources.BaseRelation
import org.apache.spark.sql.types.{LongType, StructField, StructType}

class ShuffleHistorySuite extends AnyFunSuite {
  private val static = ShuffleEstimates(1024, 1, 4096)

  private def withHistory(body: (SparkContext, FakeMetricStore) => Unit): Unit = {
    val spark = SparkSession.builder().master("local[2]")
      .config("spark.sql.codegen.wholeStage", false).getOrCreate()
    val sc = spark.sparkContext
    val store = new FakeMetricStore
    HistoryHeuristics.start(sc, new RapidsConf(Map(
      RapidsConf.HISTORY_METRICS_PROVIDER.key -> "local",
      RapidsConf.HISTORY_PLANNING_TIMEOUT_MS.key -> "37")))
    val registration = MetricStores.install(store)
    try {
      HistoryHeuristics.activate()
      body(sc, store)
    } finally {
      HistoryHeuristics.stop()
      registration.close()
      spark.stop()
    }
  }

  private def shuffle(child: SparkPlan, count: Int): GpuShuffleExchangeExec =
    GpuShuffleExchangeExec(GpuRoundRobinPartitioning(count), child,
      ENSURE_REQUIREMENTS)(RoundRobinPartitioning(count))

  private def exchange(end: Long = 1, count: Int = 4): GpuShuffleExchangeExec = {
    val logical = Range(0L, end, 1L, Some(2))
    val gpu = shuffle(RangeExec(logical), count)
    gpu.setLogicalLink(logical)
    gpu
  }

  test("filtered SQL looks up shuffle history by the filter or projection below coalescing") {
    withHistory { (_, store) =>
      Seq("id", "id + 1").foreach { column =>
        val query = SparkSession.active.sql(
          s"SELECT $column FROM range(10) WHERE id > 2").queryExecution
        val producer = query.executedPlan.transformUp {
          case f: FilterExec => GpuFilterExec(f.condition, f.child)()
          case p: ProjectExec => GpuProjectExec(p.projectList.toList, p.child)()
        }
        val gpu = shuffle(GpuCoalesceBatches(producer, TargetSize(4096)), 4)
        store.lookupCalls.clear()
        ShuffleHistory.estimates(gpu, static)
        val direct = shuffle(producer, 4)
        direct.setLogicalLink(query.optimizedPlan)
        ShuffleHistory.estimates(direct, static)
        val calls = store.lookupCalls.map(_._1.where())
        assert(calls.size == 8 && calls.take(4) == calls.drop(4))
      }
    }
  }

  test("GPU transitions register the map stage only for executions and never eagerly look up") {
    withHistory { (sc, store) =>
      val transitions = new GpuTransitionOverrides(SparkSession.active)
      val logical = Range(0L, 10L, 1L, Some(2))
      val child = GpuRangeExec(0L, 10L, 1L, 2, logical.output, 4096)
      child.setLogicalLink(logical)
      transitions.insertStageLevelMetrics(shuffle(child, 4))
      assert(ExecutionEndCallbacks.trackedCount == 0)
      sc.setLocalProperty(SQLExecution.EXECUTION_ID_KEY, "17")
      transitions.insertStageLevelMetrics(shuffle(child, 4))
      assert(child.getTaskMetrics.isDefined && ExecutionEndCallbacks.trackedCount == 1)
      assert(store.lookupCalls.isEmpty)
    }
  }

  test("execution end observes write bytes, max/mean and the maximum across map tasks") {
    withHistory { (sc, store) =>
      assert(HistoryHeuristics.catalog.find(2).get.name() == "shuffle.exchange")
      val first = exchange()
      val stage = new GpuTaskMetrics
      stage.register(sc)
      var sizes = Option.empty[Array[Long]]
      sc.setLocalProperty(SQLExecution.EXECUTION_ID_KEY, "17")
      ShuffleHistory.plan(sc, first, Some(stage))(sizes)
      assert(store.lookupCalls.isEmpty)
      assert(ShuffleHistory.estimates(first, static) == static)
      assert(store.lookupCalls.map(_._2).toList == List.fill(4)(Duration.ofMillis(37)))
      var probed = false
      val idle = new GpuTaskMetrics
      ShuffleHistory.plan(sc, exchange(), Some(idle)) {
        probed = true
        sizes
      }
      idle.recordFootprint(256L)
      val second = exchange()
      val peer = new GpuTaskMetrics
      ShuffleHistory.plan(sc, second, Some(peer))(Some(Array.fill(4)(1L)))
      peer.recordFootprint(512L)
      second.metrics("shuffleBytesWritten").add(999L)
      sc.setLocalProperty(SQLExecution.EXECUTION_ID_KEY, null)
      sc.parallelize(Seq(256L, 768L, 32L), 3).foreach(stage.recordFootprint)
      first.metrics("shuffleBytesWritten").add(123L)
      sizes = Some(Array(0L, 10L, 30L, 60L))
      val listener = ExecutionEndCallbacks.listener
      listener.onOtherEvent(SparkListenerSQLExecutionEnd(16L, 0L))
      assert(store.stored.isEmpty)
      listener.onOtherEvent(SparkListenerSQLExecutionEnd(17L, 0L))
      assert(!probed, "no map output lookup for an exchange that never wrote")
      val concurrent = store.stored.drop(4)
      store.stored.remove(4, 4)
      def decide(gpu: GpuShuffleExchangeExec) = ShuffleHistory.estimates(gpu, static)
      val next = exchange()
      assert(decide(next) == ShuffleEstimates(123, 2.4, 768))
      assert(decide(exchange(end = 4294967296L)) == static) // Same semanticHash as Range(0, 1).
      assert(decide(exchange(count = 8)) == static)
      val other = GpuShuffleExchangeExec(GpuRoundRobinPartitioning(4), next.child,
        ENSURE_REQUIREMENTS)(UnknownPartitioning(4))
      other.setLogicalLink(next.logicalLink.get)
      store.lookupCalls.clear()
      assert(decide(other) == static && store.lookupCalls.isEmpty)
      store.lookupThrows = Some(new IllegalStateException("unavailable"))
      assert(decide(next) == static)
      store.lookupThrows = None
      def age(o: Observation, ms: Long): Observation =
        new Observation(o.metric(), o.dimensions(), o.value(), o.timestampMs() - ms)
      val peak = store.stored(2)
      store.stored(2) = age(peak, 1)
      assert(decide(next) == static)
      store.stored(2) = peak
      // Replay interleaved same-key completions at one timestamp, with dropped writes.
      for (indices <- Seq(Seq(0), Seq(0, 2, 3), Seq(0, 1, 3), Seq(1), Seq(2), Seq(3))) {
        indices.foreach { i =>
          val o = concurrent(i)
          store.record(new Observation(o.metric(), o.dimensions(), o.value(), peak.timestampMs()))
        }
        assert(decide(next) == static)
        store.stored.remove(4, indices.size)
      }
      val stale = Duration.ofDays(8).toMillis
      store.stored.indices.foreach(i => store.stored(i) = age(store.stored(i), stale))
      assert(decide(next) == static)
    }
  }

  test("missing provenance and disabled history do no store or dependency work") {
    withHistory { (sc, store) =>
      sc.setLocalProperty(SQLExecution.EXECUTION_ID_KEY, "9")
      def check(gpu: GpuShuffleExchangeExec): Unit = {
        ShuffleHistory.plan(sc, gpu, Some(new GpuTaskMetrics))(fail("unused shuffle"))
        assert(ShuffleHistory.estimates(gpu, static) == static)
        assert(ExecutionEndCallbacks.trackedCount == 0)
        assert(store.lookupCalls.isEmpty)
      }
      check(shuffle(RangeExec(Range(0L, 10L, 1L, Some(2))), 4))
      HistoryHeuristics.stop()
      check(exchange())
    }
  }

  test("map output statistics require a completed shuffle and include empty reducers") {
    withHistory { (_, _) =>
      val cpu = ShuffleExchangeExec(RoundRobinPartitioning(4),
        RangeExec(Range(0L, 1L, 1L, Some(1))))
      val dep = cpu.shuffleDependency
      assert(TrampolineUtil.completedPartitionSizes(dep).isEmpty)
      assert(cpu.execute().count() == 1)
      val sizes = TrampolineUtil.completedPartitionSizes(dep).get
      assert(sizes.length == 4 && sizes.count(_ > 0) == 1)
    }
  }

  test("Parquet file-backed V1 and DSv2 queries record and look up shuffle history") {
    val dirA = Files.createTempDirectory("shuffle-history-parquet-a")
    val dirB = Files.createTempDirectory("shuffle-history-parquet-b")
    try {
      withHistory { (sc, store) =>
        val spark = SparkSession.active
        spark.range(0L, 20L, 1L, 2).selectExpr("id % 3 AS k", "id AS v")
          .write.mode("overwrite").parquet(dirA.toString)
        spark.range(0L, 20L, 1L, 2).selectExpr("id % 3 AS k", "id AS v")
          .write.mode("overwrite").parquet(dirB.toString)

        def parquetExchange(path: String, minVal: Long): GpuShuffleExchangeExec = {
          val qe = spark.read.parquet(path).where(s"v > $minVal").select("k").queryExecution
          val gpu = shuffle(qe.sparkPlan, 4)
          gpu.setLogicalLink(qe.optimizedPlan)
          gpu
        }

        Seq(("parquet", 41L), ("", 42L)).foreach { item =>
          val v1List = item._1
          val execId = item._2
          val prev = spark.conf.getOption("spark.sql.sources.useV1SourceList")
          spark.conf.set("spark.sql.sources.useV1SourceList", v1List)
          try {
            store.stored.clear()
            store.lookupCalls.clear()
            val run1 = parquetExchange(dirA.toString, 2L)
            val stage = new GpuTaskMetrics
            stage.register(sc)
            val peak1 = stage.trackStagePeak(sc)
            val peak2 = stage.trackStagePeak(sc)
            assert(peak1 eq peak2)
            sc.setLocalProperty(SQLExecution.EXECUTION_ID_KEY, execId.toString)
            ShuffleHistory.plan(sc, run1, Some(stage))(Some(Array(20L, 30L, 10L, 20L)))
            sc.setLocalProperty(SQLExecution.EXECUTION_ID_KEY, null)
            stage.recordFootprint(640L)
            assert(peak1.value == 640L)
            run1.metrics("shuffleBytesWritten").add(80L)
            ExecutionEndCallbacks.listener.onOtherEvent(SparkListenerSQLExecutionEnd(execId, 0L))
            assert(store.stored.size == 4)

            val run2 = parquetExchange(dirA.toString, 2L)
            assert(ShuffleHistory.estimates(run2, static) == ShuffleEstimates(80L, 1.5, 640L))
            assert(ShuffleHistory.estimates(parquetExchange(dirA.toString, 5L), static) == static)
            assert(ShuffleHistory.estimates(parquetExchange(dirB.toString, 2L), static) == static)

            val scanPlan = spark.read.parquet(dirA.toString).queryExecution.sparkPlan
            val scanLeaf = scanPlan.collectLeaves().head
            val scanExchange1 = shuffle(scanLeaf, 4)
            store.lookupCalls.clear()
            assert(ShuffleHistory.estimates(scanExchange1, static) == static)
            assert(store.lookupCalls.size == 4)
          } finally {
            prev match {
              case Some(v) => spark.conf.set("spark.sql.sources.useV1SourceList", v)
              case None => spark.conf.unset("spark.sql.sources.useV1SourceList")
            }
          }
        }

        val unsupportedRel = new BaseRelation {
          override def sqlContext: SQLContext = spark.sqlContext
          override def schema: StructType = StructType(Seq(StructField("k", LongType)))
        }
        val unsupportedLogical = LogicalRelation(unsupportedRel)
        val unsupportedGpu = shuffle(RangeExec(Range(0L, 4L, 1L, Some(1))), 4)
        unsupportedGpu.setLogicalLink(unsupportedLogical)
        store.lookupCalls.clear()
        assert(ShuffleHistory.estimates(unsupportedGpu, static) == static)
        assert(store.lookupCalls.isEmpty)
      }
    } finally {
      org.apache.commons.io.FileUtils.deleteQuietly(dirA.toFile)
      org.apache.commons.io.FileUtils.deleteQuietly(dirB.toFile)
    }
  }
}
