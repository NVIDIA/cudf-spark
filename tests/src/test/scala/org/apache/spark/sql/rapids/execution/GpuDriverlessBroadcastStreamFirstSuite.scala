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
import java.util.concurrent.atomic.AtomicInteger

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.Cuda
import com.nvidia.spark.rapids.{DatabricksShimVersion, RowBasedShuffleChecksumConf, ScalableTaskCompletion, ShimLoader}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.shims.SparkShimImpl
import org.mockito.Mockito.when
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.{SparkConf, TaskContext}
import org.apache.spark.sql.{Row, SparkSession}
import org.apache.spark.sql.functions.{broadcast, col}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuDriverlessBroadcastStreamFirstSuite extends AnyFunSuite with BeforeAndAfterEach {
  private var spark: SparkSession = _

  override def beforeEach(): Unit = {
    super.beforeEach()
    SparkSession.getActiveSession.foreach(_.stop())
    SparkSession.clearActiveSession()
    SparkSession.clearDefaultSession()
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

  private final class TrackedSpillable(
      val batch: ColumnarBatch,
      events: ArrayBuffer[String],
      label: String) extends AutoCloseable {
    var closeCount: Int = 0

    override def close(): Unit = {
      closeCount += 1
      events += s"close:$label:$closeCount"
    }
  }

  test("first stream batch is pulled and spill-wrapped before openBuild runs") {
    val events = ArrayBuffer.empty[String]
    val firstBatch = new ColumnarBatch(Array.empty, 10)
    val secondBatch = new ColumnarBatch(Array.empty, 20)
    val builtBatch = new ColumnarBatch(Array.empty, 5)
    var registeredCleanup: () => Unit = () => ()
    val unregisterCalls = new AtomicInteger(0)
    var wrappedFirst: TrackedSpillable = null

    val stream = new Iterator[ColumnarBatch] {
      private var index = 0

      override def hasNext: Boolean = {
        events += s"stream.hasNext:$index"
        index < 2
      }

      override def next(): ColumnarBatch = {
        events += s"stream.next:$index"
        val current = if (index == 0) firstBatch else secondBatch
        index += 1
        current
      }
    }

    val joined = GpuDriverlessBroadcastHashJoinExec.runStreamBeforeBuild[TrackedSpillable](
      stream,
      cb => {
        events += "wrapFirst"
        wrappedFirst = new TrackedSpillable(cb, events, "first")
        wrappedFirst
      },
      spilled => withResource(spilled)(_.batch),
      () => {
        assert(events.toSeq == Seq("stream.hasNext:0", "stream.next:0", "wrapFirst"))
        assert(wrappedFirst != null && wrappedFirst.closeCount == 0)
        events += "openBuild"
        builtBatch
      },
      cleanup => {
        registeredCleanup = () => cleanup
        () => { unregisterCalls.incrementAndGet(); () }
      }) { (built, combined) =>
      assert(built eq builtBatch)
      combined
    }

    assert(unregisterCalls.get() == 0)
    assert(joined.hasNext && (joined.next() eq firstBatch))
    assert(wrappedFirst.closeCount == 1)
    assert(unregisterCalls.get() == 1)
    assert(joined.hasNext && (joined.next() eq secondBatch))
    assert(!joined.hasNext)
    registeredCleanup()
    assert(wrappedFirst.closeCount == 1)
    assert(unregisterCalls.get() == 1)
  }

  test("stream read proceeds while openBuild is gated on a semaphore permit") {
    val streamPulled = new CountDownLatch(1)
    val allowBuild = new CountDownLatch(1)
    val firstBatch = new ColumnarBatch(Array.empty, 4)
    val builtBatch = new ColumnarBatch(Array.empty, 2)
    val events = ArrayBuffer.empty[String]
    @volatile var failure: Throwable = null
    @volatile var outputRows = -1

    val worker = new Thread(() => {
      try {
        val stream = new Iterator[ColumnarBatch] {
          private var remaining = true

          override def hasNext: Boolean = remaining

          override def next(): ColumnarBatch = {
            remaining = false
            streamPulled.countDown()
            firstBatch
          }
        }
        val iter = GpuDriverlessBroadcastHashJoinExec.runStreamBeforeBuild[TrackedSpillable](
          stream,
          cb => new TrackedSpillable(cb, events, "gated"),
          spilled => withResource(spilled)(_.batch),
          () => {
            assert(allowBuild.await(10, TimeUnit.SECONDS))
            builtBatch
          },
          _ => () => ()) { (_, combined) =>
          combined
        }
        outputRows = iter.next().numRows()
      } catch {
        case err: Throwable => failure = err
      }
    })
    worker.start()
    assert(streamPulled.await(10, TimeUnit.SECONDS),
      "Streamed batch read was blocked before openBuild")
    allowBuild.countDown()
    worker.join(10000)
    if (failure != null) {
      throw failure
    }
    assert(outputRows == 4)
  }

  test("empty stream still invokes openBuild and passes an empty iterator to join") {
    val builtBatch = new ColumnarBatch(Array.empty, 3)
    val openBuildCalls = new AtomicInteger(0)
    val joined = GpuDriverlessBroadcastHashJoinExec.runStreamBeforeBuild[TrackedSpillable](
      Iterator.empty,
      cb => new TrackedSpillable(cb, ArrayBuffer.empty, "unused"),
      spilled => withResource(spilled)(_.batch),
      () => {
        openBuildCalls.incrementAndGet()
        builtBatch
      },
      _ => () => ()) { (built, combined) =>
      assert(built eq builtBatch)
      assert(!combined.hasNext)
      Iterator.single(built)
    }
    assert(openBuildCalls.get() == 1)
    assert(joined.toSeq == Seq(builtBatch))
  }

  test("openBuild failure closes the already-wrapped first stream batch") {
    val events = ArrayBuffer.empty[String]
    var wrapped: TrackedSpillable = null
    val err = intercept[IllegalStateException] {
      GpuDriverlessBroadcastHashJoinExec.runStreamBeforeBuild[TrackedSpillable](
        Iterator.single(new ColumnarBatch(Array.empty, 1)),
        cb => {
          wrapped = new TrackedSpillable(cb, events, "buildFail")
          wrapped
        },
        spilled => withResource(spilled)(_.batch),
        () => throw new IllegalStateException("build failed"),
        _ => () => ()) { (_, combined) =>
        combined
      }
    }
    assert(err.getMessage == "build failed")
    assert(wrapped != null && wrapped.closeCount == 1)
  }

  test("join setup failure and early task completion each close an unconsumed first batch once") {
    val events = ArrayBuffer.empty[String]
    var joinFailWrapped: TrackedSpillable = null
    val joinErr = intercept[RuntimeException] {
      GpuDriverlessBroadcastHashJoinExec.runStreamBeforeBuild[TrackedSpillable](
        Iterator.single(new ColumnarBatch(Array.empty, 1)),
        cb => {
          joinFailWrapped = new TrackedSpillable(cb, events, "joinFail")
          joinFailWrapped
        },
        spilled => withResource(spilled)(_.batch),
        () => new ColumnarBatch(Array.empty, 1),
        _ => () => ()) { (_, _) =>
        throw new RuntimeException("join setup failed")
      }
    }
    assert(joinErr.getMessage == "join setup failed")
    assert(joinFailWrapped != null && joinFailWrapped.closeCount == 1)

    var earlyStopWrapped: TrackedSpillable = null
    var completionCleanup: () => Unit = () => ()
    val earlyUnregisterCalls = new AtomicInteger(0)
    val unusedIter = GpuDriverlessBroadcastHashJoinExec.runStreamBeforeBuild[TrackedSpillable](
      Iterator.single(new ColumnarBatch(Array.empty, 1)),
      cb => {
        earlyStopWrapped = new TrackedSpillable(cb, events, "earlyStop")
        earlyStopWrapped
      },
      spilled => withResource(spilled)(_.batch),
      () => new ColumnarBatch(Array.empty, 1),
      cleanup => {
        completionCleanup = () => cleanup
        () => { earlyUnregisterCalls.incrementAndGet(); () }
      }) { (_, combined) =>
      combined
    }
    assert(unusedIter.hasNext)
    assert(earlyStopWrapped.closeCount == 0)
    completionCleanup()
    assert(earlyStopWrapped.closeCount == 1)
    assert(earlyUnregisterCalls.get() == 0)
    completionCleanup()
    assert(earlyStopWrapped.closeCount == 1)
    assert(earlyUnregisterCalls.get() == 0)

    var explicitCloseWrapped: TrackedSpillable = null
    val explicitUnregisterCalls = new AtomicInteger(0)
    val explicitCloseIter =
      GpuDriverlessBroadcastHashJoinExec.runStreamBeforeBuild[TrackedSpillable](
        Iterator.single(new ColumnarBatch(Array.empty, 1)),
        cb => {
          explicitCloseWrapped = new TrackedSpillable(cb, events, "explicitClose")
          explicitCloseWrapped
        },
        spilled => withResource(spilled)(_.batch),
        () => new ColumnarBatch(Array.empty, 1),
        _ => () => { explicitUnregisterCalls.incrementAndGet(); () }) { (_, combined) =>
        combined
      }
    explicitCloseIter.asInstanceOf[AutoCloseable].close()
    assert(explicitCloseWrapped.closeCount == 1)
    assert(explicitUnregisterCalls.get() == 1)
  }

  test("ScalableTaskCompletion closes unconsumed first batch without illegal self-removal") {
    ScalableTaskCompletion.reset()
    try {
      val events = ArrayBuffer.empty[String]
      val earlyTc = mock[TaskContext]
      when(earlyTc.taskAttemptId()).thenReturn(9101L)
      var earlyWrapped: TrackedSpillable = null
      val unconsumed = GpuDriverlessBroadcastHashJoinExec.runStreamBeforeBuild[TrackedSpillable](
        Iterator.single(new ColumnarBatch(Array.empty, 2)),
        cb => {
          earlyWrapped = new TrackedSpillable(cb, events, "realHandleEarly")
          earlyWrapped
        },
        spilled => withResource(spilled)(_.batch),
        () => new ColumnarBatch(Array.empty, 1),
        GpuDriverlessBroadcastHashJoinExec.registerTaskCleanup(Some(earlyTc))) {
        (_, combined) => combined
      }
      assert(unconsumed.hasNext)
      assert(earlyWrapped.closeCount == 0)
      // Triggers TopLevelTaskCompletion.callAllCallbacks with invokingACallback = true;
      // calling removeCallback() inside the running callback would throw IllegalStateException.
      ScalableTaskCompletion.reset()
      assert(earlyWrapped.closeCount == 1)

      val consumedTc = mock[TaskContext]
      when(consumedTc.taskAttemptId()).thenReturn(9102L)
      var consumedWrapped: TrackedSpillable = null
      val firstBatch = new ColumnarBatch(Array.empty, 3)
      val consumed = GpuDriverlessBroadcastHashJoinExec.runStreamBeforeBuild[TrackedSpillable](
        Iterator.single(firstBatch),
        cb => {
          consumedWrapped = new TrackedSpillable(cb, events, "realHandleConsumed")
          consumedWrapped
        },
        spilled => withResource(spilled)(_.batch),
        () => new ColumnarBatch(Array.empty, 1),
        GpuDriverlessBroadcastHashJoinExec.registerTaskCleanup(Some(consumedTc))) {
        (_, combined) => combined
      }
      assert(consumed.next() eq firstBatch)
      assert(consumedWrapped.closeCount == 1)
      ScalableTaskCompletion.reset()
      assert(consumedWrapped.closeCount == 1)
    } finally {
      ScalableTaskCompletion.reset()
    }
  }

  test("GPU driverless broadcast preserves inner and empty-stream outer join results") {
    assume(!ShimLoader.getShimVersion.isInstanceOf[DatabricksShimVersion],
      "Databricks plans no driverless broadcast")
    val gpuAvailable = try {
      Cuda.isEnvCompatibleForTesting
    } catch {
      case _: Throwable => false
    }
    assume(gpuAvailable, "CUDA device is unavailable in this test environment")

    val conf = new SparkConf()
      .setMaster("local[2]")
      .setAppName(getClass.getSimpleName)
      .set("spark.ui.enabled", "false")
      .set("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .set("spark.rapids.sql.enabled", "true")
      .set("spark.shuffle.manager", ShimLoader.getRapidsShuffleManagerClass)
      .set("spark.rapids.shuffle.mode", "UCX")
      .set("spark.sql.adaptive.enabled", "false")
      .set(RowBasedShuffleChecksumConf.ChecksumEnabledKey, "false")
      .set(RowBasedShuffleChecksumConf.ChecksumMismatchFullRetryKey, "false")
      .set("spark.rapids.sql.driverlessBroadcast.enabled", "true")
      .set("spark.rapids.sql.join.hashTable.reuse", "false")
      .set("spark.rapids.sql.concurrentGpuTasks", "1")
    spark = SparkSession.builder().config(conf).getOrCreate()

    val build = spark.range(0, 8, 1, 2).selectExpr("id AS bk", "id * 10 AS bv")
    val nonEmptyProbe = spark.range(0, 16, 1, 4).selectExpr("id % 8 AS pk", "id AS pv")
    val innerDf = nonEmptyProbe.join(broadcast(build), col("pk") === col("bk"), "inner")
    val innerJoins = SparkShimImpl.findOperators(innerDf.queryExecution.executedPlan,
      _.isInstanceOf[GpuDriverlessBroadcastHashJoinExec])
    assert(innerJoins.size == 1)
    val innerRows = innerDf.select("pk", "pv", "bv").collect().sortBy(_.getLong(1))
    val expectedInner = (0L until 16L).map(i => Row(i % 8L, i, (i % 8L) * 10L))
    assert(innerRows.toSeq == expectedInner)

    val emptyProbe = spark.range(0, 8, 1, 2).where("id < 0").selectExpr("id AS pk")
    val leftOuterBuildLeft =
      broadcast(build).join(emptyProbe, col("bk") === col("pk"), "left_outer")
    val outerJoins = SparkShimImpl.findOperators(leftOuterBuildLeft.queryExecution.executedPlan,
      _.isInstanceOf[GpuDriverlessBroadcastHashJoinExec])
    assert(outerJoins.size == 1)
    val outerRows = leftOuterBuildLeft.select("bk", "bv", "pk").collect().sortBy(_.getLong(0))
    val expectedOuter = (0L until 8L).map(i => Row(i, i * 10L, null))
    assert(outerRows.toSeq == expectedOuter)

    // Exercise early task completion where a downstream filter/limit stops before consuming
    // every partition's prefetched stream batch under a real Spark TaskContext.
    val earlyStopRows = spark.range(0, 64, 1, 4)
      .selectExpr("id % 8 AS pk", "id AS pv")
      .join(broadcast(build), col("pk") === col("bk"), "inner")
      .limit(1)
      .collect()
    assert(earlyStopRows.length == 1)
  }
}
