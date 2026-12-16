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

package org.apache.spark.sql.rapids

import java.util.concurrent.{CountDownLatch, ScheduledThreadPoolExecutor, ThreadFactory, TimeUnit}
import java.util.concurrent.atomic.AtomicReference

import ai.rapids.cudf.Rmm
import com.nvidia.spark.rapids.{DatabricksShimVersion, LogCaptureUtils,
  RapidsShuffleReclaimPollMsg, RapidsShuffleReclaimResponseMsg, ShimLoader,
  ShuffleCleanupEndpoint, TestUtils, UcxCatalogReclaimer}
import com.nvidia.spark.rapids.shims.SparkShimImpl
import org.mockito.Mockito.when
import org.scalatest.concurrent.Eventually.eventually
import org.scalatest.concurrent.PatienceConfiguration.{Interval, Timeout}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Millis, Seconds, Span}
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.{SparkConf, SparkEnv}
import org.apache.spark.api.plugin.PluginContext
import org.apache.spark.memory.MemoryMode
import org.apache.spark.scheduler.SparkListenerEvent
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions.{broadcast, col}
import org.apache.spark.sql.rapids.execution.{GpuBroadcastExchangeExec, SerializeConcatHostBuffersDeserializeBatch}
import org.apache.spark.storage.{BroadcastBlockId, RDDBlockId}

/**
 * The UCX query-end release of a regular GPU broadcast, in local mode, where the tasks read the
 * driver's own value.
 */
class GpuBroadcastReleaserSuite extends AnyFunSuite {
  import GpuBroadcastReleaserSuite._

  /** Runs a broadcast join, and returns its GPU broadcast's id and value, and nothing else. */
  private def runJoin(spark: SparkSession): (Long, SerializeConcatHostBuffersDeserializeBatch) = {
    val build = spark.range(0, BuildRows, 1, 2).selectExpr("id AS bk", "id * 3 AS bv")
    val probe = spark.range(0, ProbeRows, 1, 2)
      .selectExpr(s"(id * 7) % $BuildRows AS pk", "id AS pv")
    val df = probe.join(broadcast(build), col("pk") === col("bk")).where(col("pv") % 1000 === 0)
    assert(df.collect().nonEmpty)
    val exchanges = SparkShimImpl.findOperators(df.queryExecution.executedPlan,
      _.isInstanceOf[GpuBroadcastExchangeExec])
    assertResult(1, "GPU broadcasts")(exchanges.size)
    val broadcasted = exchanges.head.executeBroadcast[SerializeConcatHostBuffersDeserializeBatch]()
    (broadcasted.id, broadcasted.value)
  }

  private def waitFor(check: => Unit): Unit =
    eventually(Timeout(Span(WaitSeconds, Seconds)), Interval(Span(200, Millis)))(check)

  /** Runs `body` in a local GPU session in UCX mode, with the broadcast part of the reclaim on. */
  private def withBroadcastSession(body: SparkSession => Unit): Unit = {
    assume(!ShimLoader.getShimVersion.isInstanceOf[DatabricksShimVersion],
      "the UCX query-end reclaim does not run on Databricks")
    val conf = new SparkConf()
      .set("spark.shuffle.manager", ShimLoader.getRapidsShuffleManagerClass)
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.rapids.sql.driverlessBroadcast.enabled", "false")
      .set("spark.rapids.memory.reclaimOnQueryEnd", "broadcast")
      // the tests run their own GCs, after they check the value before the cleaning
      .set("spark.rapids.memory.reclaimOnQueryEnd.driverGcDelay", "600000")
    TestUtils.withGpuSparkSession(conf)(body)
  }

  test("a release leaves the value of a broadcast whose block is still in memory, so storage " +
      "for an unrelated RDD can still evict the block") {
    withBroadcastSession { spark =>
      val (id, value) = runJoin(spark)
      try {
        val store = SparkEnv.get.blockManager.memoryStore
        val block = BroadcastBlockId(id)
        assert(store.contains(block))
        // as when the removal request never reached this executor, which the driver counts as
        // no block removed
        GpuBroadcastReleaser.release(Array(id), () => false)
        val memory = SparkEnv.get.memoryManager
        val unrelated = RDDBlockId(Int.MaxValue, 0)
        // one byte more than is free, so that Spark evicts a block to make room
        while (store.contains(block)) {
          val bytes = memory.maxOnHeapStorageMemory - memory.onHeapStorageMemoryUsed + 1L
          assert(memory.acquireStorageMemory(unrelated, bytes, MemoryMode.ON_HEAP))
          memory.releaseStorageMemory(bytes, MemoryMode.ON_HEAP)
        }
        assert(value.heldBytes._2 > 0, "the release closed a value whose block was in memory")
      } finally {
        value.closeInternal()
      }
    }
  }

  test("closing the reclaim endpoint waits for a release that found it open, after the wait " +
      "for the poll thread ends") {
    withBroadcastSession { spark =>
      val (id, value) = runJoin(spark)
      // what the cleaning removes before the driver names the broadcast
      SparkEnv.get.blockManager.removeBroadcast(id, false)
      val ctx = mock[PluginContext]
      when(ctx.executorID()).thenReturn("1")
      when(ctx.ask(RapidsShuffleReclaimPollMsg("1"))).thenReturn(
        RapidsShuffleReclaimResponseMsg(Array.empty, Array(id)),
        RapidsShuffleReclaimResponseMsg(Array.empty))
      val pollThread = new AtomicReference[Thread]()
      val threads: ThreadFactory = (task: Runnable) => {
        val thread = new Thread(task, "gpu-broadcast-releaser-test-poll")
        thread.setDaemon(true)
        pollThread.set(thread)
        thread
      }
      val waitEnded = new CountDownLatch(1)
      val scheduler = new ScheduledThreadPoolExecutor(1, threads) {
        // close() stops the poll thread once its wait for that thread ends
        override def shutdownNow(): java.util.List[Runnable] = {
          waitEnded.countDown()
          super.shutdownNow()
        }
      }
      val endpoint = new ShuffleCleanupEndpoint(ctx, 10, Some(new UcxCatalogReclaimer(
        send = _ => (), releaseBroadcasts = GpuBroadcastReleaser.release)), scheduler)
      // a task's read holds the value's monitor, and an interrupt does not end a wait for it
      val reading = new CountDownLatch(1)
      val readDone = new CountDownLatch(1)
      val reader = new Thread(() => value.synchronized {
        reading.countDown()
        readDone.await()
      })
      val closer = new Thread(() => endpoint.close())
      reader.setDaemon(true)
      closer.setDaemon(true)
      try {
        reader.start()
        assert(reading.await(WaitSeconds, TimeUnit.SECONDS))
        endpoint.start()
        waitFor(assert(Option(pollThread.get).exists { thread =>
          thread.getState == Thread.State.BLOCKED &&
            thread.getStackTrace.exists(_.getMethodName == "heldBytes")
        }, "the release does not wait for the value's monitor"))
        closer.start()
        assert(waitEnded.await(WaitSeconds, TimeUnit.SECONDS),
          "close() did not stop waiting for the poll thread")
        closer.join(1000)
        assert(closer.isAlive, "close() returned before the release that found it open closed " +
          "the value")
        readDone.countDown()
        closer.join(WaitSeconds * 1000)
        assert(!closer.isAlive, "close() did not return")
        assertResult((0L, 0L))(value.heldBytes)
      } finally {
        readDone.countDown()
        endpoint.close()
        scheduler.shutdownNow()
        value.closeInternal()
      }
    }
  }

  test("an executor's next poll closes the value of a cleaned GPU broadcast, which the test " +
      "holds so that no GC can") {
    withBroadcastSession { spark =>
      // what earlier suites left for the GC goes first
      System.gc()
      System.runFinalization()
      val baseline = Rmm.getTotalBytesAllocated
      val (id, value) = runJoin(spark)
      val gpuBytes = value.heldBytes._1
      assert(gpuBytes > 0 && Rmm.getTotalBytesAllocated > baseline, "no GPU batch was built")
      GpuBroadcastReleaser.release(Array(id), () => true)
      assertResult(gpuBytes, "GPU bytes after a release that was stopped")(value.heldBytes._1)
      // the end event keeps the query's plan, and its broadcast, until another event follows it
      spark.sparkContext.listenerBus.post(Nudge)
      spark.sparkContext.listenerBus.waitUntilEmpty(WaitSeconds * 1000L)
      val lines = LogCaptureUtils.captureLogsFrom(
          Seq(GpuBroadcastReleaser.getClass.getName.stripSuffix("$"))) {
        waitFor {
          System.gc()
          assert(SparkEnv.get.blockManager.getStatus(BroadcastBlockId(id)).isEmpty,
            s"ContextCleaner has not removed broadcast $id")
        }
        waitFor(assert(Rmm.getTotalBytesAllocated <= baseline, "the GPU batch is still allocated"))
        // returns once the executor plugin stopped, and the poll thread with it
        spark.stop()
      }.filter(_.startsWith(s"Released GPU broadcast $id:"))
      assertResult(1, lines.toSeq)(lines.length)
      assert(lines.head.contains(s"its GPU batch, $gpuBytes bytes"), lines.head)
      intercept[IllegalStateException](value.batch)
    }
  }
}

object GpuBroadcastReleaserSuite {
  val BuildRows = 100000L
  val ProbeRows = 20000L
  val WaitSeconds = 60L

  /** An event that no listener acts on, and that no event log records. */
  object Nudge extends SparkListenerEvent {
    override protected[spark] def logEvent: Boolean = false
  }
}
