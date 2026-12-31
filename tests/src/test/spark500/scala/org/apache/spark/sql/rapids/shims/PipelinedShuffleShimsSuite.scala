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
{"spark":["500"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.shims

import java.util.concurrent.{CountDownLatch, FutureTask, TimeUnit}

import scala.jdk.CollectionConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.google.common.util.concurrent.Uninterruptibles
import com.nvidia.spark.rapids.{GpuColumnarBatchSerializer, GpuMetric, GpuOverrides, GpuSemaphore,
  NoopMetric, RapidsConf, RapidsMeta, ScalableTaskCompletion, SerializedTableColumn,
  TaskRegistryTracker}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsConf.ShuffleKudoMode
import com.nvidia.spark.rapids.jni.{RmmSpark, RmmSparkThreadState, ThreadStateRegistry}
import org.scalatest.concurrent.{Eventually, Signaler, ThreadSignaler, TimeLimits}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Seconds, Span}

import org.apache.spark.{HashPartitioner, MapOutputTrackerMaster, PipelinedShuffleDependency, SparkEnv, TaskContext}
import org.apache.spark.rdd.RDDCheckpointData
import org.apache.spark.scheduler.MapStatus
import org.apache.spark.shuffle.local.pipelined.PipelinedChannelShuffleManager
import org.apache.spark.shuffle.streaming.StreamingShuffleManager
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{Ascending, AttributeReference, SortOrder}
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioning, RangePartitioning}
import org.apache.spark.sql.execution.{CoalescedMapperPartitionSpec, CoalescedPartitionSpec, LocalTableScanExec, PartialMapperPartitionSpec, PartialReducerPartitionSpec, ShufflePartitionSpec}
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec
import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec
import org.apache.spark.sql.execution.metric.{SQLMetrics, SQLShuffleReadMetricsReporter}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{ExecutionPlanCaptureCallback, GpuRoundRobinShuffleRetry, GpuShuffleDependency, GpuTaskMetrics}
import org.apache.spark.sql.rapids.execution.{ShuffledBatchRDD, ShuffledBatchRDDPartition, TrampolineUtil}
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.IntegerType
import org.apache.spark.sql.vectorized.ColumnarBatch

class PipelinedShuffleShimsSuite extends AnyFunSuite with TimeLimits with Eventually {
  private implicit val signaler: Signaler = ThreadSignaler
  private val channel = classOf[PipelinedChannelShuffleManager].getName
  private val streaming = classOf[StreamingShuffleManager].getName

  private def liveReaderThreads(): Int = Thread.getAllStackTraces.keySet().asScala.count(t =>
    t.isAlive && t.getName.startsWith("pipelined shuffle reader"))

  private def newHostBatch(rows: Int): (ColumnarBatch, HostMemoryBuffer) = {
    val buf = HostMemoryBuffer.allocate(64, false)
    (new ColumnarBatch(Array(new SerializedTableColumn(null, buf)), rows), buf)
  }

  private def withSpark(manager: String, gpu: Boolean = false)(f: SparkSession => Unit): Unit = {
    if (gpu) assume(!sys.env.get("CUDA_VISIBLE_DEVICES").contains(""), "requires a visible GPU")
    TrampolineUtil.cleanupAnyExistingSession()
    val spark = SparkSession.builder().master("local[8]").appName("PipelinedShuffleShimsSuite")
      .config("spark.plugins", if (gpu) "com.nvidia.spark.SQLPlugin" else "")
      .config(RapidsConf.ALLOW_MULTIPLE_JARS.key, "ALWAYS")
      .config(RapidsConf.CONCURRENT_GPU_TASKS.key, "1")
      .config(RapidsConf.RMM_ALLOC_FRACTION.key, "0.10")
      .config("spark.cudf.memory.gpu.minAllocFraction", "0.01")
      .config("spark.cudf.memory.gpu.maxAllocFraction", "0.20")
      .config("spark.shuffle.manager.incremental", manager)
      .config("spark.shuffle.streaming.writerConnectionTimeout", "10s")
      .config("spark.ui.enabled", "false").getOrCreate()
    try f(spark) finally spark.stop()
  }

  test("AQE local pipelining must not strand a GPU join with one GPU permit") {
    withSpark(channel, gpu = true) { spark =>
      spark.conf.set("spark.sql.adaptive.enabled", "true")
      spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
      spark.conf.set("spark.sql.shuffle.partitions", "2")
      spark.conf.set("spark.sql.shuffle.localPipelined.enabled", "true")
      // Identical ranges allow exchange reuse, which disables pipelining.
      val join = spark.range(0, 20000000, 1, 2).join(spark.range(1, 20000001, 1, 2), "id")
      val plan = join.queryExecution.executedPlan.asInstanceOf[AdaptiveSparkPlanExec]
      assert(plan.initialPlan.collect { case s: ShuffleExchangeExec if s.pipelined => s }.size == 2)
      failAfter(Span(90, Seconds)) { assert(plan.execute().count() == 19999999L) }
      assert(ExecutionPlanCaptureCallback.contains(plan, "GpuShuffleExchangeExec"))
      assert(ExecutionPlanCaptureCallback.contains(plan, "GpuShuffledSymmetricHashJoinExec"))
    }
  }

  test("local AQE stays GPU eligible; already flagged non-local exchanges have exact reasons") {
    val attr = AttributeReference("a", IntegerType, nullable = false)()
    def check(exchange: ShuffleExchangeExec, reasons: Set[String]): Unit = {
      val meta = GpuOverrides.wrapPlan(exchange, new RapidsConf(SQLConf.get), None)
      meta.tagForGpu()
      assert(exchange.getTagValue(RapidsMeta.gpuSupportedTag).getOrElse(Set.empty) == reasons)
      assert(meta.canThisBeReplaced == reasons.isEmpty)
    }
    def hash = ShuffleExchangeExec(HashPartitioning(Seq(attr), 2),
      LocalTableScanExec(Seq(attr), Nil, None), pipelined = true)
    val unsupported = Set("pipelined shuffle SQL exchange is not yet enabled on GPU")
    withSpark(channel)(_ => check(hash, Set.empty))
    withSpark(streaming) { _ =>
      check(hash.copy(pipelined = false), Set.empty)
      check(hash, unsupported)
      check(hash.copy(outputPartitioning = RangePartitioning(Seq(SortOrder(attr, Ascending)), 2)),
        Set("pipelined range shuffle is not supported on GPU"))
    }
    assert(SparkEnv.get == null)
    check(hash, unsupported)
  }

  test("streaming reads use the spec's reducer, not the task index or blocking tracker") {
    withSpark(streaming) { spark =>
      val sc = spark.sparkContext
      // Encode both map and reducer in row-only batches to exercise the serializer without CUDA.
      val maps = sc.parallelize(0 until 2, 2).flatMap { m =>
        (0 until 2).map { r =>
          val batch = new ColumnarBatch(Array.empty, 10 * m + r + 1)
          TaskContext.get().addTaskCompletionListener[Unit](_ => withResource(batch)(_ => ()))
          (r, batch)
        }
      }
      val serializer = new GpuColumnarBatchSerializer(
        Map.empty[String, GpuMetric].withDefaultValue(NoopMetric),
        Array.empty, ShuffleKudoMode.CPU, useKudo = false, kudoMeasureBufferCopy = false)
      val dep = new PipelinedShuffleDependency[Int, ColumnarBatch, ColumnarBatch](
        maps, new HashPartitioner(2), serializer)
      val metrics = SQLShuffleReadMetricsReporter.createShuffleReadMetrics(sc) ++
        Seq(GpuMetric.NUM_PARTITIONS, GpuMetric.PARTITION_SIZE).map(n =>
          n -> SQLMetrics.createMetric(sc, n))
      val shuffled = new ShuffledBatchRDD(dep, metrics,
        Array(CoalescedPartitionSpec(1, 2), CoalescedPartitionSpec(0, 1)))
      assert((-1 to 2).map(shuffled.reducePartitionIndex) == Seq(None, Some(1), Some(0), None))
      val tracker = SparkEnv.get.mapOutputTracker.asInstanceOf[MapOutputTrackerMaster]
      tracker.registerShuffle(dep.shuffleId, 2, 2)
      try {
        tracker.registerMapOutput(dep.shuffleId, 0,
          MapStatus(SparkEnv.get.blockManager.blockManagerId, Array(10L, 20L), 0L))
        assert(tracker.getPreferredLocationsForShuffle(dep, 1).nonEmpty)
        assert(shuffled.preferredLocations(shuffled.partitions(0)).isEmpty)
      } finally tracker.unregisterShuffle(dep.shuffleId)

      def reject(spec: ShufflePartitionSpec, reason: String): Unit = {
        val split = ShuffledBatchRDDPartition(0, spec)
        val error = intercept[IllegalArgumentException](shuffled.compute(split,
          new MockTaskContext(1L, 0)))
        assert(error.getMessage.contains(reason))
      }
      Seq(CoalescedPartitionSpec(0, 2), CoalescedPartitionSpec(2, 3),
        PartialReducerPartitionSpec(1, 0, 1, 0L), PartialMapperPartitionSpec(0, 0, 1),
        CoalescedMapperPartitionSpec(0, 1, 1)).foreach(spec =>
        reject(spec, s"requires one reducer and all maps, got $spec"))
      val rows = shuffled.mapPartitionsWithIndex { (idx, it) =>
        it.map(batch => withResource(batch)(b => (idx, b.numRows())))
      }.collect().sorted
      assert(rows.toSeq == Seq((0, 2), (0, 12), (1, 1), (1, 11)))
      assert(metrics(GpuMetric.PARTITION_SIZE).value == 0L)
      spark.conf.set(RapidsConf.SHUFFLE_KUDO_READ_MODE.key, "CPU")
      spark.conf.set(RapidsConf.SHUFFLE_ASYNC_READ_ENABLED.key, "true")
      reject(CoalescedPartitionSpec(0, 1), RapidsConf.SHUFFLE_ASYNC_READ_ENABLED.key)
    }
  }

  test("blocking shuffle keeps the original iterator and marks only submitted readers") {
    withSpark(streaming) { spark =>
      val dep = new GpuShuffleDependency[Int, ColumnarBatch, ColumnarBatch](
        spark.sparkContext.emptyRDD[(Int, ColumnarBatch)], new HashPartitioner(1), Array.empty,
        useGPUShuffle = false, useMultiThreadedShuffle = false)
      val iter = Iterator.empty[ColumnarBatch]
      val tc = new MockTaskContext(1L, 0)
      assert(PipelinedShuffleShims.wrapReaderBatchIterator(dep, tc, iter) eq iter)
      val guard = new GpuRoundRobinShuffleRetry
      dep.roundRobinRetryGuard = Some(guard)
      val shuffled = new ShuffledBatchRDD(dep, Map.empty)
      val serializer = SparkEnv.get.closureSerializer.newInstance()
      serializer.serialize(shuffled)
      assert(!guard.hasSubmittedReader)
      RDDCheckpointData.synchronized { serializer.serialize(shuffled) }
      assert(guard.hasSubmittedReader)
    }
  }

  test("reducer validates single-partition bounds without integer wraparound") {
    assert(PipelinedShuffleShims.reducer(CoalescedPartitionSpec(0, 1)).contains(0))
    assert(PipelinedShuffleShims.reducer(
      CoalescedPartitionSpec(Int.MaxValue - 1, Int.MaxValue)).contains(Int.MaxValue - 1))
    Seq(CoalescedPartitionSpec(Int.MaxValue, Int.MinValue),
      CoalescedPartitionSpec(Int.MaxValue, Int.MaxValue), CoalescedPartitionSpec(3, 5),
      CoalescedPartitionSpec(3, 3), CoalescedPartitionSpec(-1, 0),
      CoalescedPartitionSpec(Int.MinValue, Int.MinValue + 1),
      PartialReducerPartitionSpec(0, 0, 1, 0L)
    ).foreach(spec => assert(PipelinedShuffleShims.reducer(spec).isEmpty, s"accepted $spec"))
  }

  test("short-circuit, completed, and interrupted tasks before hasNext spawn zero threads") {
    var hasNextCalls = 0
    val input = new Iterator[ColumnarBatch] {
      override def hasNext: Boolean = {
        hasNextCalls += 1
        fail("unexpected input.hasNext")
      }
      override def next(): ColumnarBatch = fail("unexpected input.next")
    }
    val shortCircuitTc = new MockTaskContext(1L, 0)
    val shortCircuitIt = new PipelinedShuffleShims.PipelinedBatches(shortCircuitTc, input)
    assert(hasNextCalls == 0 && liveReaderThreads() == 0)
    shortCircuitTc.markTaskComplete()
    assert(!shortCircuitIt.hasNext && hasNextCalls == 0 && liveReaderThreads() == 0)

    val completedTc = new MockTaskContext(2L, 0)
    completedTc.markTaskComplete()
    assert(!new PipelinedShuffleShims.PipelinedBatches(completedTc, input).hasNext)
    assert(hasNextCalls == 0 && liveReaderThreads() == 0)

    @volatile var taskInterrupted = false
    val interruptedTc = new MockTaskContext(3L, 0) {
      override def isInterrupted(): Boolean = taskInterrupted
    }
    val interruptedIt = new PipelinedShuffleShims.PipelinedBatches(interruptedTc, input)
    taskInterrupted = true
    assert(!interruptedIt.hasNext && hasNextCalls == 0 && liveReaderThreads() == 0)
    interruptedTc.markTaskComplete()
    assert(hasNextCalls == 0 && liveReaderThreads() == 0)
  }

  test("early close and task completion reclaim pendingBatch and late HostMemoryBuffer") {
    val tc0 = new MockTaskContext(7L, 0)
    val earlyGate = new CountDownLatch(1)
    val earlyHost = newHostBatch(3)
    val it0 = new PipelinedShuffleShims.PipelinedBatches(tc0, Iterator.tabulate(2) { i =>
      if (i == 0) earlyHost._1 else {
        earlyGate.await(10, TimeUnit.SECONDS)
        new ColumnarBatch(Array.empty, 0)
      }
    })
    try {
      assert(it0.hasNext)
      assert(Thread.getAllStackTraces.keySet().asScala.exists(
        _.getName == "pipelined shuffle reader for task 7"))
      it0.close()
      assert(!tc0.isCompleted() && earlyHost._2.getRefCount == 0 && !it0.hasNext)
      assertResult(0)(liveReaderThreads())
    } finally tc0.markTaskComplete()

    val tc1 = new MockTaskContext(1L, 0)
    val secondGate = new CountDownLatch(1)
    val prefetched = newHostBatch(4)
    val it1 = new PipelinedShuffleShims.PipelinedBatches(tc1, Iterator.tabulate(2) { i =>
      if (i == 0) prefetched._1 else {
        secondGate.await(10, TimeUnit.SECONDS)
        new ColumnarBatch(Array.empty, 0)
      }
    })
    try {
      assert(prefetched._2.getRefCount == 1 && liveReaderThreads() == 0)
      assert(it1.hasNext && prefetched._2.getRefCount == 1 && liveReaderThreads() == 1)
    } finally tc1.markTaskComplete()
    assert(prefetched._2.getRefCount == 0 && !it1.hasNext && liveReaderThreads() == 0)

    val tc2 = new MockTaskContext(2L, 0)
    val inNext = new CountDownLatch(1)
    val allowReturn = new CountDownLatch(1)
    val inFlightBuf = HostMemoryBuffer.allocate(64, false)
    @volatile var producerThread: Thread = null
    @volatile var closedBy: Thread = null
    val lateBatch = new ColumnarBatch(Array(new SerializedTableColumn(null, inFlightBuf)), 2) {
      override def close(): Unit = {
        closedBy = Thread.currentThread()
        super.close()
      }
    }
    val it2 = new PipelinedShuffleShims.PipelinedBatches(tc2, Iterator.single(()).map { _ =>
      producerThread = Thread.currentThread()
      inNext.countDown()
      Uninterruptibles.awaitUninterruptibly(allowReturn)
      lateBatch
    })
    val consumer = new FutureTask[Boolean](() => it2.hasNext)
    val completer = new Thread(() => tc2.markTaskComplete())
    try {
      new Thread(consumer).start()
      assert(inNext.await(10, TimeUnit.SECONDS))
      completer.start()
      eventually(timeout(Span(10, Seconds))) { assert(completer.getState == Thread.State.WAITING) }
      allowReturn.countDown()
      assert(!consumer.get(10, TimeUnit.SECONDS))
      completer.join(10000)
      assert(!completer.isAlive)
    } finally {
      allowReturn.countDown()
      tc2.markTaskComplete()
    }
    assert(inFlightBuf.getRefCount == 0 && (closedBy eq producerThread) && liveReaderThreads() == 0)
  }

  test("hasNext propagates the upstream failure unchanged") {
    val tc = new MockTaskContext(1L, 0)
    val error = new IllegalStateException("upstream")
    val it = new PipelinedShuffleShims.PipelinedBatches(tc, Iterator.unfold(())(_ => throw error))
    try assert(intercept[IllegalStateException](it.hasNext) eq error) finally tc.markTaskComplete()
  }

  test("task completion interrupts and joins a producer blocked in upstream hasNext") {
    val tc = new MockTaskContext(1L, 0)
    val task = Thread.currentThread()
    val entered = new CountDownLatch(1)
    var first = true
    var interrupted: Thread = null
    val it = new PipelinedShuffleShims.PipelinedBatches(tc, Iterator.unfold(()) { _ =>
      if (first) {
        first = false
        Some((new ColumnarBatch(Array.empty, 0), ()))
      } else {
        entered.countDown()
        try new CountDownLatch(1).await(10, TimeUnit.SECONDS)
        catch { case _: InterruptedException =>
          eventually(timeout(Span(10, Seconds))) { assert(task.getState == Thread.State.WAITING) }
          interrupted = Thread.currentThread()
        }
        None
      }
    })
    assert(entered.getCount == 1 && liveReaderThreads() == 0)
    withResource(it.next())(_ => ())
    try assert(entered.await(10, TimeUnit.SECONDS)) finally tc.markTaskComplete()
    assert(interrupted != null && !interrupted.isAlive)
  }

  test("only the waiting task yields its permit; host next never acquires")(checkHandoff(false))
  test("RMM tracks the producer and the task's pool wait")(checkHandoff(true))

  private def checkHandoff(gpu: Boolean): Unit =
    withSpark(streaming, gpu) { spark =>
      val dep = new PipelinedShuffleDependency[Int, ColumnarBatch, ColumnarBatch](
        spark.sparkContext.emptyRDD[(Int, ColumnarBatch)], new HashPartitioner(1))
      val tc = new MockTaskContext(1L, 0)
      val task = Thread.currentThread()
      TaskContext.setTaskContext(tc)
      class HostBatch(n: Int) extends ColumnarBatch(Array.empty, n) {
        var closes = 0
        override def close(): Unit = closes += 1
      }
      val pending = new HostBatch(3)
      var producerId = 0L
      try {
        if (gpu) {
          TaskRegistryTracker.registerDedicatedThreadForRetry()
          // Don't let the Java watchdog infer the wait independently of the native pool flag.
          ThreadStateRegistry.removeThread(RmmSpark.getCurrentThreadId)
          tc.addTaskPreCompletionListener { _ =>
            assert(RmmSpark.getStateOf(producerId) == RmmSparkThreadState.UNKNOWN)
          }
        }
        GpuTaskMetrics.registerOnTask(new GpuTaskMetrics)
        val gate = new CountDownLatch(1)
        val second = new CountDownLatch(1)
        val checked = new CountDownLatch(1)
        val input = Iterator.tabulate(3) { i =>
          if (i == 0) gate.await() else if (i == 1) second.await()
          assert(TaskContext.get() eq tc)
          if (gpu && i == 1) {
            producerId = RmmSpark.getCurrentThreadId
            // A failed blocking host allocation gets an immediate retry only in deadlock.
            def probe(expected: RmmSparkThreadState): Unit = {
              assert(RmmSpark.isThreadWorkingOnTaskAsPoolThread)
              RmmSpark.postCpuAllocFailed(true, true, RmmSpark.preCpuAlloc(1, true))
              try assert(RmmSpark.getStateOf(producerId) == expected)
              finally RmmSpark.cpuDeallocate(0, 1)
            }
            try probe(RmmSparkThreadState.THREAD_BLOCKED) finally checked.countDown()
            eventually(timeout(Span(10, Seconds))) { assert(task.getState == Thread.State.WAITING) }
            probe(RmmSparkThreadState.THREAD_RUNNING)
          }
          if (i == 2) pending else new HostBatch(i + 1)
        }
        val it = PipelinedShuffleShims.wrapReaderBatchIterator(dep, tc, input)
        GpuSemaphore.acquireIfNecessary(tc)
        val held = GpuSemaphore.getLastSemAcqAndRelTime(tc)
        val initialWait = GpuTaskMetrics.getCurrentSemWaitTime
        val async = new FutureTask[Boolean](() => {
          TaskContext.setTaskContext(tc)
          try it.hasNext finally TaskContext.unset()
        })
        val thread = new Thread(async)
        thread.start()
        eventually(timeout(Span(10, Seconds))) { assert(thread.getState == Thread.State.WAITING) }
        assert(GpuSemaphore.getLastSemAcqAndRelTime(tc) == held)
        gate.countDown()
        assert(async.get(10, TimeUnit.SECONDS))
        assert(it.hasNext && it.hasNext)
        withResource(it.next())(b => assert(b.numRows() == 1))
        assert(GpuSemaphore.getLastSemAcqAndRelTime(tc) == held)
        // Interrupt the task at the empty slot, then resume without acquiring for host data.
        task.interrupt()
        try intercept[InterruptedException](it.next()) finally Thread.interrupted()
        val released = GpuSemaphore.getLastSemAcqAndRelTime(tc)
        assert(released._2 > held._2)
        second.countDown()
        if (gpu) assert(checked.await(10, TimeUnit.SECONDS))
        assert(it.hasNext)
        task.interrupt()
        try withResource(it.next())(b => assert(b.numRows() == 2)) finally Thread.interrupted()
        assert(GpuTaskMetrics.getCurrentSemWaitTime == initialWait && initialWait > 0)
        assert(it.hasNext && GpuSemaphore.getLastSemAcqAndRelTime(tc) == released)
      } finally {
        tc.markTaskComplete()
        TaskContext.unset()
        ScalableTaskCompletion.reset()
        if (!gpu) GpuSemaphore.shutdown()
      }
      assert(pending.closes == 1)
    }
}
