/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids

import java.util.concurrent.{Callable, CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicReference, AtomicReferenceArray}

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{Rmm, RmmAllocationMode}
import com.nvidia.spark.rapids.Arm.withResource
import org.mockito.ArgumentMatchers.any
import org.mockito.Mockito._
import org.scalatest.BeforeAndAfterEach
import org.scalatest.concurrent.{Eventually, TimeLimitedTests, TimeLimits}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Seconds, Span}
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.{SparkEnv, TaskContext}
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.execution.vectorized.OnHeapColumnVector
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{IntegerType, StructField, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuSemaphoreSuite extends AnyFunSuite
    with BeforeAndAfterEach with Eventually with MockitoSugar
    with TimeLimits with TimeLimitedTests {
  // SparkSession startup can exceed 10 seconds when multiple isolated test JVMs start together.
  val timeLimit: Span = Span(30, Seconds)

  override def beforeEach(): Unit = {
    ScalableTaskCompletion.reset()
    GpuSemaphore.shutdown()
    GpuDeviceManager.setMemorySizeForTesting(None)
    // semaphore tests depend on a SparkEnv being available
    val activeSession = SparkSession.getActiveSession
    if (activeSession.isDefined) {
      SparkSession.getActiveSession.foreach(_.stop())
      SparkSession.clearActiveSession()
    }
    SparkSession.builder
        .appName("semaphoreTests")
        .master("local[1]")
        // only 1 task at a time so we can verify what blocks and what does not block
        .config("spark.rapids.sql.concurrentGpuTasks", "1")
        .getOrCreate()
  }

  override def afterEach(): Unit = {
    ScalableTaskCompletion.reset()
    GpuSemaphore.shutdown()
    GpuDeviceManager.setMemorySizeForTesting(None)
    SparkSession.getActiveSession.foreach(_.stop())
    SparkSession.clearActiveSession()
  }

  def mockContext(taskAttemptId: Long, stageId: Int = 0): TaskContext = {
    val context = mock[TaskContext]
    when(context.taskAttemptId()).thenReturn(taskAttemptId)
    when(context.stageId()).thenReturn(stageId)
    context
  }

  test("Releasing before acquiring is not an error") {
    val context = mockContext(1)
    GpuSemaphore.releaseIfNecessary(context)
  }

  test("Double release is not an error") {
    GpuDeviceManager.setRmmTaskInitEnabled(false)
    val context = mockContext(1)
    GpuSemaphore.acquireIfNecessary(context)
    GpuSemaphore.acquireIfNecessary(context)
    GpuSemaphore.releaseIfNecessary(context)
    GpuSemaphore.releaseIfNecessary(context)
  }

  test("Completion listener registered on first acquire") {
    val context = mockContext(1)
    GpuSemaphore.acquireIfNecessary(context)
    verify(context, times(1)).addTaskCompletionListener[Unit](any())
    GpuSemaphore.acquireIfNecessary(context)
    GpuSemaphore.acquireIfNecessary(context)
    verify(context, times(1)).addTaskCompletionListener[Unit](any())
  }

  def assertAcquired(result: TryAcquireResult): Unit = result match {
    case SemaphoreAcquired => // NOOP
    case AcquireFailed(_) =>
      fail("The Semaphore was not acquired")
  }

  def assertNotAcquired(numExpectedWaiting: Int, result: TryAcquireResult): Unit = result match {
    case SemaphoreAcquired =>
      fail("The Semaphore was acquired when we didn't expect it")
    case AcquireFailed(numWaiting) =>
      assert(numWaiting == numExpectedWaiting, "The number of waiting tasks didn't match")
  }

  test("multi tryAcquire") {
    GpuDeviceManager.setRmmTaskInitEnabled(false)
    val context = mockContext(1)
    try {
      assertAcquired(GpuSemaphore.tryAcquire(context))
      assertAcquired(GpuSemaphore.tryAcquire(context))
    } finally {
      GpuSemaphore.releaseIfNecessary(context)
    }
  }

  test("tryAcquire non-blocking") {
    GpuDeviceManager.setRmmTaskInitEnabled(false)
    val context1 = mockContext(1)
    val context2 = mockContext(2)
    try {
      GpuSemaphore.acquireIfNecessary(context1)
      assertNotAcquired(1, GpuSemaphore.tryAcquire(context2))
      assertNotAcquired(1, GpuSemaphore.tryAcquire(context2))
    } finally {
      GpuSemaphore.releaseIfNecessary(context1)
      GpuSemaphore.releaseIfNecessary(context2)
    }
  }

  Seq(true, false).foreach { enabled =>
    val behavior = if (enabled) {
      "releases the semaphore only while next() pulls host batches"
    } else {
      "keeps the semaphore while it pulls host batches when the release is disabled"
    }
    test(s"HostToGpuCoalesceIterator $behavior") {
      hostToGpuCoalesceIteratorPulls(enabled)
    }
  }

  private def hostToGpuCoalesceIteratorPulls(releaseSemaphore: Boolean): Unit = {
    GpuDeviceManager.setRmmTaskInitEnabled(false)
    val context1 = new MockTaskContext(taskAttemptId = 1, partitionId = 0)
    val context2 = mockContext(2)
    // With one concurrent GPU task, task 2 gets the semaphore only if task 1 released it.
    def released: Boolean = GpuSemaphore.tryAcquire(context2) match {
      case SemaphoreAcquired =>
        GpuSemaphore.releaseIfNecessary(context2)
        true
      case AcquireFailed(_) => false
    }
    var inNext = false
    // Whether each pull of a host batch happened in next() and with the semaphore released
    val pulls = ArrayBuffer[(Boolean, Boolean)]()
    val schema = StructType(Seq(StructField("i", IntegerType)))
    val numRows = 100
    // The producer closes its batches, not HostToGpuCoalesceIterator.
    val produced = ArrayBuffer[ColumnarBatch]()
    val hostBatches = new Iterator[ColumnarBatch] {
      private var remaining = 3
      override def hasNext: Boolean = {
        pulls += ((inNext, released))
        remaining > 0
      }
      override def next(): ColumnarBatch = {
        pulls += ((inNext, released))
        remaining -= 1
        val ints = new OnHeapColumnVector(numRows, IntegerType)
        (0 until numRows).foreach(i => ints.putInt(i, i))
        produced += new ColumnarBatch(Array(ints), numRows)
        produced.last
      }
    }
    try {
      // As an operator above that still uses the GPU when it asks for more. The first acquire
      // of each task is outside the mock task context: GpuSemaphore sizes the permits of a
      // stage from SQLConf.get then, which in that context misses concurrentGpuTasks=1.
      GpuSemaphore.acquireIfNecessary(context1)
      assert(!released)
      TestUtils.withTaskContext(context1) {
        // A target size below one host batch, so that each host batch is a GPU batch
        val iter = new HostToGpuCoalesceIterator(hostBatches, TargetSize(1), schema,
          NoopMetric, NoopMetric, NoopMetric, NoopMetric, NoopMetric, NoopMetric, NoopMetric,
          NoopMetric, "test", useArrowCopyOpt = false,
          releaseSemaphoreWhilePulling = releaseSemaphore,
          inputBatchCleanup = HostBatchCleanupPolicy.ProducerCloses)
        var rows = 0
        var gpuBatches = 0
        while (iter.hasNext) {
          inNext = true
          withResource(iter.next()) { batch =>
            inNext = false
            assert(!released, "the semaphore is not held for the GPU batch")
            rows += batch.numRows()
            gpuBatches += 1
          }
        }
        assertResult(3 * numRows)(rows)
        // Released and acquired again for each GPU batch, with the next host batch on deck
        assert(gpuBatches >= 2, s"$gpuBatches GPU batches")
        assert(pulls.exists(_._1) && pulls.exists(!_._1), pulls)
        assert(pulls.forall { case (pulledInNext, wasReleased) =>
          wasReleased == (releaseSemaphore && pulledInNext)
        }, pulls)
      }
    } finally {
      GpuSemaphore.releaseIfNecessary(context1)
      GpuSemaphore.releaseIfNecessary(context2)
      TaskRegistryTracker.clearRegistry()
      produced.foreach(_.close())
    }
  }

  private val gib = 1024L * 1024 * 1024

  private def sqlConf(entries: (String, String)*): SQLConf = {
    val conf = new SQLConf()
    entries.foreach { case (k, v) => conf.setConfString(k, v) }
    conf
  }

  for (path <- Seq("tryAcquire", "queued acquire", "cold wakeup")) {
    test(s"task init: $path charges the holder before opening the gate") {
      // Control exactly when the pool appears, without initializing it on the waiter thread.
      SparkEnv.get.conf.set(RapidsConf.SQL_MODE.key, "explainOnly")
      val previous = GpuDeviceManager.rmmTaskInitEnabled
      GpuDeviceManager.setRmmTaskInitEnabled(true)
      GpuSemaphore.initialize(0)
      def fixed(n: Int): SQLConf = sqlConf(RapidsConf.CONCURRENT_GPU_TASKS.key -> n.toString,
        RapidsConf.DYNAMIC_CONCURRENT_GPU_TASKS.key -> "false")
      val (full, half) = (fixed(1), fixed(2))
      val Seq(first, holder, probe, all) = (1 to 4).map(i => mockContext(i, i))
      val cold = path == "cold wakeup"
      val pool = Executors.newSingleThreadExecutor()
      try {
        def initPool(): Unit = Rmm.initialize(RmmAllocationMode.ARENA, null, 257L * 1024 * 1024)
        if (path == "tryAcquire") {
          initPool()
          SQLConf.withExistingConf(full)(assertAcquired(GpuSemaphore.tryAcquire(holder)))
        } else {
          SQLConf.withExistingConf(half)(GpuSemaphore.acquireIfNecessary(first))
          val thread = new AtomicReference[Thread]()
          val waiter = pool.submit(new Callable[Unit] {
            override def call(): Unit = SQLConf.withExistingConf(if (cold) half else full) {
              thread.set(Thread.currentThread())
              GpuSemaphore.acquireIfNecessary(holder)
            }
          })
          eventually(timeout(Span(5, Seconds))) { assertWaiting(thread.get()) }
          initPool()
          // Re-entering completes cold init without releasing. Otherwise the queued grant
          // is made with a visible pool but the gate still closed.
          if (cold) assertAcquired(GpuSemaphore.tryAcquire(first))
          else GpuSemaphore.releaseIfNecessary(first)
          waiter.get(5, TimeUnit.SECONDS)
        }
        assertResult(8L)(GpuSemaphore.computeMaxPermits())
        SQLConf.withExistingConf(half) {
          assertNotAcquired(if (cold) 2 else 1, GpuSemaphore.tryAcquire(probe))
        }
        Seq(first, holder).foreach(GpuSemaphore.releaseIfNecessary)
        SQLConf.withExistingConf(full)(assertAcquired(GpuSemaphore.tryAcquire(all)))
      } finally {
        pool.shutdownNow()
        pool.awaitTermination(5, TimeUnit.SECONDS)
        GpuDeviceManager.setRmmTaskInitEnabled(previous)
        Seq(first, holder, probe, all).foreach(GpuSemaphore.releaseIfNecessary)
        TaskRegistryTracker.clearRegistry()
        if (Rmm.isInitialized) Rmm.shutdown()
      }
    }
  }

  private def assertWaiting(t: Thread): Unit = {
    assert(t != null && t.getState == Thread.State.WAITING &&
      t.getStackTrace.exists(_.getClassName == classOf[PrioritySemaphore[_]].getName))
  }

  test("lazy budget initialization upgrades bootstrap permits and refreshes stage estimators") {
    GpuDeviceManager.setRmmTaskInitEnabled(false)
    GpuSemaphore.shutdown()
    GpuSemaphore.initialize(0)
    val stageAConf = sqlConf(RapidsConf.CONCURRENT_GPU_TASKS.key -> "1",
      RapidsConf.DYNAMIC_CONCURRENT_GPU_TASKS.key -> "true")
    val stageBConf = sqlConf(RapidsConf.CONCURRENT_GPU_TASKS.key -> "2",
      RapidsConf.DYNAMIC_CONCURRENT_GPU_TASKS.key -> "false")
    val coldConf = sqlConf(RapidsConf.DYNAMIC_CONCURRENT_GPU_TASKS.key -> "true",
      RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "1g")
    val (ctxA, ctxB) = (mockContext(1L, stageId = 50), mockContext(2L, stageId = 51))
    val coldContexts = (10L to 14L).map(id => mockContext(id, stageId = 52))
    try {
      SQLConf.withExistingConf(stageAConf)(assertAcquired(GpuSemaphore.tryAcquire(ctxA)))
      SQLConf.withExistingConf(stageBConf)(assertNotAcquired(1, GpuSemaphore.tryAcquire(ctxB)))
      GpuDeviceManager.setMemorySizeForTesting(Some(24L * gib))
      SQLConf.withExistingConf(stageAConf)(assertAcquired(GpuSemaphore.tryAcquire(ctxA)))
      SQLConf.withExistingConf(stageBConf)(assertNotAcquired(1, GpuSemaphore.tryAcquire(ctxB)))
      GpuSemaphore.releaseIfNecessary(ctxA)
      SQLConf.withExistingConf(coldConf) {
        coldContexts.take(4).foreach(ctx => assertAcquired(GpuSemaphore.tryAcquire(ctx)))
        assertNotAcquired(4, GpuSemaphore.tryAcquire(coldContexts(4)))
      }
    } finally {
      (Seq(ctxA, ctxB) ++ coldContexts).foreach(GpuSemaphore.releaseIfNecessary)
      TaskRegistryTracker.clearRegistry()
    }
  }

  test("queued tasks from another stage refresh zero-budget estimates before release admission") {
    GpuDeviceManager.setRmmTaskInitEnabled(false)
    val scenarios = Seq((Some("1"), "true", 4, 1), (Some("2"), "false", 4, 2), (None, "true", 6, 4))
    scenarios.foreach { case (concurrentOpt, dynamicStr, numWaiters, expectedMax) =>
      GpuSemaphore.shutdown()
      GpuDeviceManager.setMemorySizeForTesting(None)
      GpuSemaphore.initialize(0)
      val stageAConf = sqlConf(RapidsConf.DYNAMIC_CONCURRENT_GPU_TASKS.key -> "true",
        RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "1g")
      val stageBConf = sqlConf((Seq(RapidsConf.DYNAMIC_CONCURRENT_GPU_TASKS.key -> dynamicStr,
        RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "1g") ++
        concurrentOpt.map(RapidsConf.CONCURRENT_GPU_TASKS.key -> _)): _*)
      val (stageACtx, probeCtx) = (mockContext(1L, stageId = 60), mockContext(999L, stageId = 61))
      val stageBContexts = (0 until numWaiters).map(i => mockContext(100L + i, stageId = 61))
      val waiterThreads = new AtomicReferenceArray[Thread](numWaiters)
      val (waveLatch, holdLatch) = (new CountDownLatch(expectedMax), new CountDownLatch(1))
      val (activeCount, peakConcurrent) = (new AtomicInteger(0), new AtomicInteger(0))
      val pool = Executors.newFixedThreadPool(numWaiters)
      try {
        SQLConf.withExistingConf(stageAConf)(GpuSemaphore.acquireIfNecessary(stageACtx))
        val futures = (0 until numWaiters).map { idx =>
          pool.submit(new Callable[Unit] {
            override def call(): Unit = SQLConf.withExistingConf(stageBConf) {
              waiterThreads.set(idx, Thread.currentThread())
              GpuSemaphore.acquireIfNecessary(stageBContexts(idx))
              try {
                peakConcurrent.accumulateAndGet(activeCount.incrementAndGet(), math.max)
                waveLatch.countDown()
                assert(holdLatch.await(15, TimeUnit.SECONDS))
              } finally {
                activeCount.decrementAndGet()
                GpuSemaphore.releaseIfNecessary(stageBContexts(idx))
                TaskRegistryTracker.clearRegistry()
              }
            }
          })
        }
        eventually(timeout(Span(15, Seconds))) {
          (0 until numWaiters).foreach(idx => assertWaiting(waiterThreads.get(idx)))
        }
        GpuDeviceManager.setMemorySizeForTesting(Some(24L * gib))
        SQLConf.withExistingConf(stageAConf)(GpuSemaphore.releaseIfNecessary(stageACtx))
        assert(waveLatch.await(15, TimeUnit.SECONDS))
        assertResult(expectedMax)(activeCount.get())
        SQLConf.withExistingConf(stageBConf) {
          assertNotAcquired(expectedMax, GpuSemaphore.tryAcquire(probeCtx))
        }
        holdLatch.countDown()
        futures.foreach(_.get(15, TimeUnit.SECONDS))
        assertResult(expectedMax)(peakConcurrent.get())
      } finally {
        holdLatch.countDown()
        (Seq(stageACtx, probeCtx) ++ stageBContexts).foreach(GpuSemaphore.releaseIfNecessary)
        pool.shutdownNow()
        pool.awaitTermination(10, TimeUnit.SECONDS)
        TaskRegistryTracker.clearRegistry()
      }
    }
  }
}
