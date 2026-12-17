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

import java.time.Duration

import com.nvidia.spark.history.{DimValue, MetricStores, Observation}
import com.nvidia.spark.rapids.{GpuCoalesceBatches, GpuFilterExec, GpuProjectExec, GpuRoundRobinPartitioning, RapidsConf, TargetSize}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkContext
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.plans.logical.Range
import org.apache.spark.sql.catalyst.plans.physical.RoundRobinPartitioning
import org.apache.spark.sql.execution.{FilterExec, ProjectExec, RangeExec, SparkPlan, SQLExecution}
import org.apache.spark.sql.execution.exchange.{ENSURE_REQUIREMENTS, ShuffleExchangeExec}
import org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionEnd
import org.apache.spark.sql.rapids.GpuTaskMetrics
import org.apache.spark.sql.rapids.execution.TrampolineUtil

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

  private def exchange(end: Long = 10, count: Int = 4): GpuShuffleExchangeExec = {
    val logical = Range(0L, end, 1L, Some(2))
    val gpu = shuffle(RangeExec(logical), count)
    gpu.setLogicalLink(logical)
    gpu
  }

  test("filtered SQL looks up shuffle history by the filter or projection below coalescing") {
    withHistory { (sc, store) =>
      Seq("id", "id + 1").foreach { column =>
        val query = SparkSession.active.sql(
          s"SELECT $column FROM range(10) WHERE id > 2").queryExecution
        val producer = query.executedPlan.transformUp {
          case f: FilterExec => GpuFilterExec(f.condition, f.child)()
          case p: ProjectExec => GpuProjectExec(p.projectList.toList, p.child)()
        }
        val gpu = shuffle(GpuCoalesceBatches(producer, TargetSize(4096)), 4)
        ShuffleHistory.plan(sc, gpu, None)(fail("unused shuffle"))
        val key = DimValue.of(query.optimizedPlan.semanticHash().toLong)
        assert(store.lookupCalls.exists(_._1.where().get("plan").values().contains(key)))
      }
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
      assert(ShuffleHistory.estimates(first, static) == static)
      assert(store.lookupCalls.map(_._2).toList == List.fill(3)(Duration.ofMillis(37)))
      var probed = false
      val idle = new GpuTaskMetrics
      ShuffleHistory.plan(sc, exchange(), Some(idle)) {
        probed = true
        sizes
      }
      idle.recordFootprint(256L)
      sc.setLocalProperty(SQLExecution.EXECUTION_ID_KEY, null)
      sc.parallelize(Seq(256L, 768L, 32L), 3).foreach(stage.recordFootprint)
      first.metrics("shuffleBytesWritten").add(123L)
      sizes = Some(Array(0L, 10L, 30L, 60L))
      val listener = ExecutionEndCallbacks.listener
      listener.onOtherEvent(SparkListenerSQLExecutionEnd(16L, 0L))
      assert(store.stored.isEmpty)
      listener.onOtherEvent(SparkListenerSQLExecutionEnd(17L, 0L))
      assert(!probed, "no map output lookup for an exchange that never wrote")
      assert(store.stored.map(_.value()).toList == List(123.0, 2.4, 768.0))

      def decide(gpu: GpuShuffleExchangeExec): ShuffleEstimates = {
        ShuffleHistory.plan(sc, gpu, None)(fail("consultation must not collect statistics"))
        ShuffleHistory.estimates(gpu, static)
      }
      val next = exchange()
      assert(decide(next) == ShuffleEstimates(123, 2.4, 768))
      assert(decide(exchange(end = 11)) == static)
      assert(decide(exchange(count = 8)) == static)
      store.lookupThrows = Some(new IllegalStateException("unavailable"))
      assert(decide(next) == static)
      store.lookupThrows = None
      def age(o: Observation, ms: Long): Observation =
        new Observation(o.metric(), o.dimensions(), o.value(), o.timestampMs() - ms)
      val peak = store.stored(2)
      store.stored(2) = age(peak, 1)
      assert(decide(next) == static)
      store.stored(2) = peak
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
}
