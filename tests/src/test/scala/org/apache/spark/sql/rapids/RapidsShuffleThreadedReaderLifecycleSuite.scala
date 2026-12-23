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

import java.io.{ByteArrayInputStream, InputStream}
import java.util.concurrent.{Callable, CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import scala.reflect.ClassTag

import com.nvidia.spark.rapids.{BaseSerializedTableIterator, GpuColumnarBatchSerializer}
import com.nvidia.spark.rapids.Arm.withResource
import org.mockito.ArgumentMatchers.any
import org.mockito.Mockito.{mock, when}
import org.scalatest.concurrent.{Signaler, ThreadSignaler, TimeLimits}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Seconds, Span}

import org.apache.spark.{MapOutputTracker, TaskContext}
import org.apache.spark.serializer.{DeserializationStream, SerializerInstance, SerializerManager}
import org.apache.spark.shuffle.FetchFailedException
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.storage.{BlockId, BlockManager, RapidsShuffleBlockFetcherIterator,
  ShuffleBlockId}

class RapidsShuffleThreadedReaderLifecycleSuite extends AnyFunSuite with TimeLimits {
  private val timeoutSeconds = 10L

  private def await(latch: CountDownLatch): Unit = {
    assert(latch.await(timeoutSeconds, TimeUnit.SECONDS), "Timed out waiting for reader worker")
  }

  private class Fixture(
      blocks: Int = 1,
      decode: () => Unit = () => (),
      closeStream: Int => Unit = _ => (),
      closeBatch: () => Unit = () => (),
      onExhausted: () => Unit = () => (),
      extraReportedResults: Int = 0,
      batchSize: Long = 1L,
      batchesPerBlock: Int = 1,
      firstBlockBatches: Option[Int] = None,
      reportedResultLimit: Int = Int.MaxValue,
      budget: Long = 1024L,
      retryPreparation: Boolean = false,
      failFetchAt: Int = -1,
      estimatorEnabled: Boolean = true) {
    val context = TaskContext.empty()
    val streamCloses = new AtomicInteger
    val batchCloses = new AtomicInteger
    val decoded = new AtomicInteger
    val limiter = new BytesInFlightLimiter(budget)
    val estimates = new AtomicInteger
    private val estimator = if (!estimatorEnabled) NoopCodecWorkspaceEstimator else {
      new CodecWorkspaceEstimator {
        override def estimate(in: InputStream): CodecWorkspaceEstimate = {
          estimates.incrementAndGet()
          CodecWorkspaceEstimate(100L, in)
        }
      }
    }
    private var prepareInput: Option[InputStream => InputStream] = None
    val opened = new AtomicInteger
    private var deserializedBlocks = 0
    private val serializer = mock(classOf[GpuColumnarBatchSerializer])
    private val instance = mock(classOf[SerializerInstance])
    when(serializer.newInstance()).thenReturn(instance)
    when(instance.deserializeStream(any(classOf[InputStream]))).thenAnswer { _ =>
      val batchCount = if (deserializedBlocks == 0) {
        firstBlockBatches.getOrElse(batchesPerBlock)
      } else {
        batchesPerBlock
      }
      deserializedBlocks += 1
      val batches = new BaseSerializedTableIterator {
        private var remaining = batchCount
        override def hasNext: Boolean = remaining > 0
        override def peekNextBatchSize(): Option[Long] = {
          if (remaining > 0) Some(batchSize) else None
        }
        override def next(): (Int, ColumnarBatch) = {
          // A worker must not mark the task failed if cancellation closes its stream.
          assert(TaskContext.get() == null)
          decode()
          remaining -= 1
          decoded.incrementAndGet()
          (0, new ColumnarBatch(Array.empty) {
            override def close(): Unit = {
              batchCloses.incrementAndGet()
              super.close()
              closeBatch()
            }
          })
        }
      }
      new DeserializationStream {
        override def readObject[T: ClassTag](): T = throw new UnsupportedOperationException
        override def close(): Unit = ()
        override def asKeyValueIterator: Iterator[(Any, Any)] = batches
      }
    }
    private val dependency = mock(classOf[GpuShuffleDependency[Int, Int, Int]])
    when(dependency.serializer).thenReturn(serializer)
    private val handle = new ShuffleHandleWithMetrics[Int, Int, Int](1, Map.empty, dependency)
    private val reader = new RapidsShuffleThreadedReaderBase[Int, Int](handle, context,
      context.taskMetrics.createTempShuffleReadMetrics(), 1024,
      mock(classOf[SerializerManager]), mock(classOf[BlockManager]),
      mock(classOf[MapOutputTracker]), numReaderThreads = 2) {
      override def getMapSizes: GetMapSizesResult = GetMapSizesResult(Iterator.empty, false)
    }
    private val fetcher = mock(classOf[RapidsShuffleBlockFetcherIterator])
    when(fetcher.hasNext).thenAnswer { _ =>
      val available = opened.get < blocks
      if (!available) onExhausted()
      available
    }
    when(fetcher.resultCount).thenAnswer { _ =>
      Math.min(reportedResultLimit, blocks - opened.get + extraReportedResults)
    }
    when(fetcher.next()).thenAnswer { _ =>
      val id = opened.getAndIncrement()
      val stream = new ByteArrayInputStream(Array.emptyByteArray) {
        override def close(): Unit = {
          streamCloses.incrementAndGet()
          closeStream(id)
        }
      }
      val prepared = prepareInput.map(_(stream)).getOrElse(stream)
      if (retryPreparation) {
        assert(prepareInput.get(prepared) eq prepared)
      }
      if (id == failFetchAt) {
        prepared.close()
        throw new IllegalStateException("fetch failed after preparation")
      }
      (ShuffleBlockId(1, id.toLong, 0): BlockId, prepared)
    }
    val iterator: Iterator[(Any, Any)] =
      new reader.RapidsShuffleThreadedBlockIterator(prepare => {
        prepareInput = prepare
        assert(prepare.isDefined == estimatorEnabled)
        fetcher
      }, serializer, limiter, estimator)

    def complete(): Unit = context.markTaskCompleted(None)

    def assertReleased(expectedBatches: Int): Unit = {
      assert(streamCloses.get == blocks)
      assert(batchCloses.get == expectedBatches)
      assert(limiter.getBytesInFlight == 0)
    }
  }

  private def withReaderPool(f: => Unit): Unit = {
    // One pool worker makes the barrier FIFO; the reader still uses its threaded path.
    RapidsShuffleInternalManagerBase.startThreadPoolIfNeeded(0, 1)
    implicit val signaler: Signaler = ThreadSignaler
    try failAfter(Span(30, Seconds))(f) finally RapidsShuffleInternalManagerBase.stopThreadPool()
  }

  private def joinWorkers(): Unit = {
    RapidsShuffleInternalManagerBase.queueReadTask(new Callable[Unit] {
      override def call(): Unit = ()
    }).get(timeoutSeconds, TimeUnit.SECONDS)
  }

  test("reader caches its estimate across streams and internal fetch retries") {
    withReaderPool {
      // Only one workspace fits, so the next stream requires the previous charge to be released.
      val f = new Fixture(blocks = 3, budget = 100L, retryPreparation = true)
      try {
        var count = 0
        while (f.iterator.hasNext) {
          withResource(f.iterator.next()._2.asInstanceOf[ColumnarBatch]) { _ => count += 1 }
        }
        assert(count == 3)
        assert(f.estimates.get == 1)
      } finally f.complete()
      f.assertReleased(3)
    }
  }

  for (failedBlock <- Seq(0, 1)) {
    test(s"fetch failure at block $failedBlock releases its pending workspace charge once") {
      withReaderPool {
        val f = new Fixture(blocks = failedBlock + 1, budget = 100L, failFetchAt = failedBlock)
        try {
          // Fetching the next block can happen before the previous batch is returned.
          val thrown = intercept[IllegalStateException] {
            while (f.iterator.hasNext) {
              withResource(f.iterator.next()._2.asInstanceOf[ColumnarBatch]) { _ => () }
            }
          }
          assert(thrown.getMessage == "fetch failed after preparation")
          assert(f.limiter.getBytesInFlight == 0)
        } finally f.complete()
        f.complete()
        f.assertReleased(failedBlock)
      }
    }
  }

  test("no-op estimator keeps the original fetcher wrapping path") {
    withReaderPool {
      val f = new Fixture(blocks = 2, estimatorEnabled = false)
      try {
        while (f.iterator.hasNext) {
          withResource(f.iterator.next()._2.asInstanceOf[ColumnarBatch]) { _ => () }
        }
        assert(f.estimates.get == 0)
      } finally f.complete()
      f.assertReleased(2)
    }
  }

  test("exhaustion settles a worker whose last queued batch was already consumed") {
    withReaderPool {
      val f = new Fixture(blocks = 2)
      try {
        assert(f.iterator.hasNext)
        joinWorkers()
        assert(f.decoded.get == 2)
        for (_ <- 0 until 2) {
          withResource(f.iterator.next()._2.asInstanceOf[ColumnarBatch]) { _ => () }
        }
        // The second future is still pending in the reader, but its output was consumed.
        assert(!f.iterator.hasNext)
        assert(!f.iterator.hasNext)
        intercept[NoSuchElementException](f.iterator.next())
      } finally f.complete()
      f.assertReleased(2)
    }
  }

  test("finished paused workers resume before a slow consumer opens more streams") {
    withReaderPool {
      // The first block completes, while the second fills the decode budget and pauses.
      // Keep its output queued to model a consumer slower than the decoder.
      val f = new Fixture(blocks = 16, batchSize = 10L, batchesPerBlock = 40,
        firstBlockBatches = Some(1), reportedResultLimit = 2, budget = 250L)
      try {
        assert(f.iterator.hasNext)
        joinWorkers()
        assert(f.opened.get == 2)
        assert(f.decoded.get > 1 && f.decoded.get < 41)
        withResource(f.iterator.next()._2.asInstanceOf[ColumnarBatch]) { _ => () }
        assert(f.opened.get == 2, "opened a fresh stream instead of resuming a paused worker")
        var count = 1
        while (f.iterator.hasNext) {
          withResource(f.iterator.next()._2.asInstanceOf[ColumnarBatch]) { _ => count += 1 }
        }
        assert(count == 1 + 15 * 40)
      } finally {
        f.complete()
        joinWorkers()
      }
      f.assertReleased(1 + 15 * 40)
    }
  }

  test("worker fetch failure is unwrapped and registered on the consuming task") {
    withReaderPool {
      val failure = new java.util.concurrent.atomic.AtomicReference[FetchFailedException]
      val f = new Fixture(decode = () => {
        val error = new FetchFailedException(null, 1, 0L, 0, 0, "worker fetch failure")
        failure.set(error)
        throw error
      })
      try {
        val thrown = intercept[FetchFailedException](f.iterator.hasNext)
        assert(thrown eq failure.get)
        assert(f.context.fetchFailed.contains(thrown))
      } finally f.complete()
      f.assertReleased(0)
    }
  }

  test("completion closes a queued batch exactly once") {
    withReaderPool {
      val f = new Fixture
      try {
        assert(f.iterator.hasNext)
        joinWorkers()
      } finally f.complete()
      assert(!f.iterator.hasNext)
      f.assertReleased(1)
    }
  }

  for (reuseFailure <- Seq(false, true)) {
    test(s"completion attempts every cancelled stream close (same error: $reuseFailure)") {
      withReaderPool {
        val entered = new CountDownLatch(1)
        val release = new CountDownLatch(1)
        val blocker = RapidsShuffleInternalManagerBase.queueReadTask(new Callable[Unit] {
          override def call(): Unit = {
            entered.countDown()
            await(release)
          }
        })
        await(entered)
        val first = new IllegalStateException("stream close failed")
        val second = if (reuseFailure) first else new IllegalStateException("other close failed")
        var f: Fixture = null
        var completed = false
        // Nonempty batches also leave a pre-acquired charge on each queued operation.
        f = new Fixture(blocks = 3, extraReportedResults = 1, batchSize = 1L,
          closeStream = id => { if (id < 2) throw (if (id == 0) first else second) },
          onExhausted = () => {
            if (!completed) {
              completed = true
              // All streams have been scheduled behind the blocked pool worker. Complete
              // synchronously here so no consumer races the reader's mutable future queue.
              f.complete()
            }
          })
        try {
          val thrown = intercept[Exception](f.iterator.hasNext)
          assert(thrown.getMessage.contains("stream close failed") ||
            thrown.getMessage.contains("other close failed"))
          f.assertReleased(0)
          assert(f.decoded.get == 0)
          if (!reuseFailure) {
            assert(first.getSuppressed.contains(second) || second.getSuppressed.contains(first))
          }
          f.complete()
          f.assertReleased(0)
        } finally {
          release.countDown()
          blocker.get(timeoutSeconds, TimeUnit.SECONDS)
          joinWorkers()
        }
      }
    }
  }

  test("completion refunds a paused block resubmission cancelled before starting") {
    withReaderPool {
      val entered = new CountDownLatch(1)
      val release = new CountDownLatch(1)
      val f = new Fixture(batchesPerBlock = 2, budget = 100L, decode = () => {
        RapidsShuffleInternalManagerBase.queueReadTask(new Callable[Unit] {
          override def call(): Unit = {
            entered.countDown()
            await(release)
          }
        })
      })
      try {
        assert(f.iterator.hasNext)
        await(entered)
        // Returning the first batch resubmits the paused block behind the pool barrier.
        withResource(f.iterator.next()._2.asInstanceOf[ColumnarBatch]) { _ => () }
        assert(f.limiter.getBytesInFlight == 101L)
        f.complete()
        assert(f.decoded.get == 1)
        f.assertReleased(1)
      } finally {
        release.countDown()
        joinWorkers()
        f.complete()
      }
    }
  }

  test("completion attempts every queued batch close when a close fails") {
    withReaderPool {
      val failure = new IllegalStateException("batch close failed")
      val f = new Fixture(blocks = 2, closeBatch = () => throw failure)
      assert(f.iterator.hasNext)
      joinWorkers()
      val thrown = intercept[Exception](f.complete())
      assert(thrown.getMessage.contains("batch close failed"))
      f.assertReleased(2)
      f.complete()
      f.assertReleased(2)
    }
  }

  test("completion claims a queued submission after a task kill interrupts the reader's wait") {
    withReaderPool {
      val entered = new CountDownLatch(1)
      val release = new CountDownLatch(1)
      val blocker = RapidsShuffleInternalManagerBase.queueReadTask(new Callable[Unit] {
        override def call(): Unit = {
          entered.countDown()
          await(release)
        }
      })
      await(entered)
      val f = new Fixture
      try {
        Thread.currentThread().interrupt()
        intercept[InterruptedException](f.iterator.hasNext)
        // The future was dequeued before the interrupted wait. The active-task sweep
        // must still claim the queued operation even though it cannot cancel that future.
        f.complete()
        assert(f.limiter.getBytesInFlight == 0)
        assert(f.streamCloses.get == 1)
        release.countDown()
        blocker.get(timeoutSeconds, TimeUnit.SECONDS)
        joinWorkers()
        assert(f.decoded.get == 0)
        f.assertReleased(0)
      } finally {
        Thread.interrupted()
        release.countDown()
        blocker.get(timeoutSeconds, TimeUnit.SECONDS)
        joinWorkers()
        f.complete()
      }
    }
  }

  test("completion leaves a running decode to its worker after a task kill interrupts the reader") {
    withReaderPool {
      val entered = new CountDownLatch(1)
      val release = new CountDownLatch(1)
      val reader = Thread.currentThread()
      val f = new Fixture(decode = () => {
        entered.countDown()
        reader.interrupt()
        await(release)
      })
      try {
        intercept[InterruptedException](f.iterator.hasNext)
        await(entered)
        // This future also left the queue; cleanup arbitration must leave its running
        // worker responsible for closing the stream and its late-published batch.
        f.complete()
        assert(f.streamCloses.get == 0, "cleanup closed a stream still owned by a worker")
        assert(f.limiter.getBytesInFlight == 101L)
        release.countDown()
        joinWorkers()
        assert(f.decoded.get == 1)
        assert(f.context.fetchFailed.isEmpty)
        f.assertReleased(1)
      } finally {
        Thread.interrupted()
        release.countDown()
        joinWorkers()
        f.complete()
      }
    }
  }

  test("cancelled decoding keeps its stream until late publication closes batch and stream once") {
    withReaderPool {
      val entered = new CountDownLatch(1)
      val interrupted = new CountDownLatch(1)
      val release = new CountDownLatch(1)
      var completed = false
      var f: Fixture = null
      f = new Fixture(extraReportedResults = 1, decode = () => {
        entered.countDown()
        // Native decoding need not stop when Future.cancel interrupts the worker.
        var released = false
        while (!released) {
          try {
            await(release)
            released = true
          } catch {
            case _: InterruptedException => interrupted.countDown()
          }
        }
      }, onExhausted = () => {
        if (!completed) {
          completed = true
          await(entered)
          // Complete before the consumer dequeues the future, so cancellation is deterministic.
          f.complete()
          await(interrupted)
          assert(f.streamCloses.get == 0, "cleanup closed a stream still owned by a worker")
          assert(f.decoded.get == 0)
          assert(f.limiter.getBytesInFlight == 101L)
          release.countDown()
        }
      })
      try {
        f.iterator.hasNext
        joinWorkers()
        assert(!f.iterator.hasNext)
        assert(f.decoded.get == 1)
        assert(f.context.fetchFailed.isEmpty)
        f.assertReleased(1)
      } finally {
        release.countDown()
        joinWorkers()
        f.complete()
      }
    }
  }
}
