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

package org.apache.spark.sql.rapids

import java.io.{ByteArrayInputStream, InputStream, IOException}
import java.util.concurrent.{CountDownLatch, ExecutionException, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids.{BaseSerializedTableIterator, GpuColumnarBatchSerializer}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion
import org.mockito.ArgumentMatchers.any
import org.mockito.Mockito.{mock, when}
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{MapOutputTracker, TaskContext}
import org.apache.spark.serializer.{DeserializationStream, SerializerInstance, SerializerManager}
import org.apache.spark.shuffle.ShuffleReadMetricsReporter
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector}
import org.apache.spark.storage.{BlockId, BlockManager, RapidsShuffleBlockFetcherIterator, ShuffleBlockId}

/** Exercise lazy initialization independently of network delivery and native serialization. */
class DeferredShuffleAdmissionSuite extends AnyFunSuite with BeforeAndAfterEach {
  override def beforeEach(): Unit = {
    super.beforeEach()
    RapidsShuffleInternalManagerBase.startThreadPoolIfNeeded(0, 2)
  }

  override def afterEach(): Unit = {
    try RapidsShuffleInternalManagerBase.stopThreadPool() finally super.afterEach()
  }

  private class Fixture(counts: Seq[Int], limit: Long = 1024,
      gate: Option[CountDownLatch] = None, entered: Option[CountDownLatch] = None,
      fetchFailure: Option[IOException] = None, headerFailure: Option[IOException] = None,
      beforeFetch: Int => Unit = _ => (), beforeHeader: Int => Unit = _ => (),
      metrics: Map[String, SQLMetric] = Map.empty,
      closeFailure: Int => Option[IOException] = _ => None,
      batchCloseFailure: Option[IOException] = None)
      extends AutoCloseable {
    val context = TaskContext.empty()
    private val dependency = mock(classOf[GpuShuffleDependency[Int, Int, Int]])
    private val handle = new ShuffleHandleWithMetrics[Int, Int, Int](0, metrics, dependency)
    val reader = new RapidsShuffleThreadedReaderBase[Int, Int](
        handle, context, mock(classOf[ShuffleReadMetricsReporter]), limit,
        serializerManager = mock(classOf[SerializerManager]),
        blockManager = mock(classOf[BlockManager]),
        mapOutputTracker = mock(classOf[MapOutputTracker]), numReaderThreads = 2) {
      override protected def getMapSizes: GetMapSizesResult =
        GetMapSizesResult(Iterator.empty, canEnableBatchFetch = false)
    }
    val initialized = new AtomicInteger
    val created = new AtomicInteger
    val closed = new AtomicInteger
    val workerFinished = new CountDownLatch(1)
    val openStreams = new AtomicInteger
    val streams = counts.indices.map(index => new ByteArrayInputStream(Array.emptyByteArray) {
      private var closed = false
      override def close(): Unit = synchronized {
        if (!closed) {
          closed = true
          openStreams.decrementAndGet()
          closeFailure(index).foreach(throw _)
        }
      }
    })
    @volatile private var fetched = 0
    def fetchedCount: Int = fetched
    private val fetcher = mock(classOf[RapidsShuffleBlockFetcherIterator])
    when(fetcher.hasNext).thenAnswer(_ => Boolean.box(fetched < counts.size))
    when(fetcher.resultCount).thenAnswer(_ => Int.box(counts.size - fetched))
    when(fetcher.nextDeferred()).thenAnswer { _ =>
      fetchFailure.foreach(throw _)
      val index = fetched
      beforeFetch(index)
      fetched += 1
      openStreams.incrementAndGet()
      (ShuffleBlockId(1, index, 0): BlockId, streams(index): InputStream)
    }
    private val serializer = mock(classOf[GpuColumnarBatchSerializer])
    private val instance = mock(classOf[SerializerInstance])
    when(serializer.newInstance()).thenReturn(instance)
    when(instance.deserializeStream(any(classOf[InputStream]))).thenAnswer { invocation =>
      initialized.incrementAndGet()
      assert(TaskContext.get() eq context)
      val stream = invocation.getArgument[InputStream](0)
      val index = streams.indexOf(stream)
      // Both real serialized iterators register stream closure at task completion.
      onTaskCompletion(context) { stream.close() }
      var consumed = 0
      val batches = new BaseSerializedTableIterator {
        override def hasNext: Boolean = consumed < counts(index)
        override def peekNextBatchSize(): Option[Long] = {
          beforeHeader(index)
          headerFailure.foreach(throw _)
          if (hasNext) Some(128L) else None
        }
        override def next(): (Int, ColumnarBatch) = {
          entered.foreach(_.countDown())
          gate.foreach { latch =>
            var waiting = true
            while (waiting) {
              try {
                latch.await()
                waiting = false
              } catch {
                case _: InterruptedException => // Simulate native work that finishes after cancel.
              }
            }
          }
          val key = index * 100 + consumed
          consumed += 1
          created.incrementAndGet()
          val batch = new ColumnarBatch(Array.empty[ColumnVector], 1) {
            override def close(): Unit = {
              super.close()
              closed.incrementAndGet()
              workerFinished.countDown()
              batchCloseFailure.foreach(throw _)
            }
          }
          (key, batch)
        }
      }
      val ds = mock(classOf[DeserializationStream])
      when(ds.asKeyValueIterator).thenReturn(batches.asInstanceOf[Iterator[(Any, Any)]])
      ds
    }
    val iterator = new reader.RapidsShuffleThreadedBlockIterator(fetcher, serializer)

    def prime(): Unit = iterator.scheduleReaderWork()

    def awaitWorkers(): Unit = {
      iterator.workerFuturesForTesting.foreach { future =>
        try future.get(5, TimeUnit.SECONDS) catch {
          case _: ExecutionException => // Keep failed futures queued for reader/cleanup handling.
        }
      }
    }

    def drain(): Seq[Int] = {
      val result = ArrayBuffer.empty[Int]
      while (iterator.hasNext) {
        val (key, value) = iterator.next()
        withResource(value.asInstanceOf[ColumnarBatch]) { _ => result += key.asInstanceOf[Int] }
      }
      result.toSeq
    }

    def open: Int = openStreams.get()
    def queued: Int = iterator.queuedBatchCountForTesting
    def reserved: Long = iterator.byteLimiterForTesting.getBytesInFlight
    def withReservedBudget(size: Long)(body: => Unit): Unit = {
      val limiter = iterator.byteLimiterForTesting
      assert(limiter.acquire(size))
      try body finally limiter.release(size)
    }
    override def close(): Unit = context.markTaskCompleted(None)
  }

  for (limit <- Seq(1L, 128L, 1024L)) {
    test(s"preserve all batches with deferred inputs: bytes=$limit") {
      val counts = (0 until 80).map(_ % 5)
      withResource(new Fixture(counts, limit)) { f =>
        val expected = counts.indices.flatMap(i => (0 until counts(i)).map(i * 100 + _))
        assert(f.drain().sorted == expected)
        assert(f.open == 0)
        assert(f.reserved == 0)
        assert(f.created.get() == f.closed.get())
      }
    }
  }

  test("fetch on task thread but bound initialized streams during byte contention") {
    val taskThread = Thread.currentThread()
    withResource(new Fixture(Seq.fill(80)(1), limit = 128L,
        beforeFetch = _ => assert(Thread.currentThread() eq taskThread),
        beforeHeader = _ => assert(Thread.currentThread() ne taskThread))) { f =>
      f.withReservedBudget(128L) {
        for (_ <- 0 until 3) {
          f.prime()
          f.awaitWorkers()
          assert(f.fetchedCount == 80)
          assert(f.initialized.get() == 2)
          assert(f.created.get() == 0)
        }
      }
      assert(f.drain().sorted == (0 until 80).map(_ * 100))
      assert(f.open == 0)
    }
  }

  test("cleanup closes queued raw inputs without initializing them") {
    val f = new Fixture(Seq.fill(80)(1), limit = 128L)
    f.withReservedBudget(128L) {
      f.prime()
      f.awaitWorkers()
      assert(f.initialized.get() == 2)
      f.close()
      assert(f.open == 0)
      assert(f.initialized.get() == 2)
    }
  }

  for (reserveBudget <- Seq(false, true)) {
    test(s"raw input close failure does not skip remaining cleanup: paused=$reserveBudget") {
      val failure = new IOException("raw input close failed")
      val batchFailure = new IOException("batch close failed")
      val f = new Fixture(Seq.fill(80)(1), limit = 128L,
        closeFailure = index => if (index == 2) Some(failure) else None,
        batchCloseFailure = Some(batchFailure))
      def checkCleanup(): Unit = {
        f.prime()
        f.awaitWorkers()
        assert(f.initialized.get() == 2)
        val error = intercept[Exception] { f.close() }
        assert(error.getMessage.contains(failure.getMessage))
        assert(f.iterator.workerFuturesForTesting.isEmpty)
        assert(f.queued == 0)
        assert(f.open == 0)
        assert(f.created.get() == f.closed.get())
        if (!reserveBudget) assert(failure.getSuppressed.contains(batchFailure))
      }
      if (reserveBudget) f.withReservedBudget(128L) { checkCleanup() }
      else checkCleanup()
      assert(f.reserved == 0)
    }
  }

  test("empty streams exhaust without waiting for a nonexistent batch") {
    withResource(new Fixture(Seq.fill(65)(0))) { f =>
      assert(!f.iterator.hasNext)
      intercept[NoSuchElementException] { f.iterator.next() }
      assert(f.open == 0)
    }
  }

  test("late worker output is closed after task cancellation") {
    val gate = new CountDownLatch(1)
    val entered = new CountDownLatch(1)
    val f = new Fixture(Seq.fill(20)(1), gate = Some(gate), entered = Some(entered))
    try {
      f.prime()
      assert(entered.await(5, TimeUnit.SECONDS))
      f.close()
    } finally gate.countDown()
    assert(f.workerFinished.await(5, TimeUnit.SECONDS))
    assert(f.queued == 0)
  }
}
