/*
 * Copyright (c) 2020-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids.shuffle

import java.util.concurrent.{Callable, CountDownLatch, ExecutionException, Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.LockSupport

import ai.rapids.cudf.DeviceMemoryBuffer
import com.nvidia.spark.rapids.{AcquireFailed, GpuDeviceManager, GpuSemaphore,
  RapidsShuffleHandle, ScalableTaskCompletion, SemaphoreAcquired, ShuffleMetadata,
  ShuffleReceivedBufferCatalog, SpillPriorities, TaskRegistryTracker, TestUtils}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.spill.{SpillableDeviceBufferHandle, SpillFramework}
import org.mockito.ArgumentCaptor
import org.mockito.ArgumentMatchers._
import org.mockito.Mockito._

import org.apache.spark.FetchFailed
import org.apache.spark.shuffle.rapids.{RapidsShuffleFetchFailedException, RapidsShuffleTimeoutException}
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.vectorized.ColumnarBatch

class RapidsShuffleIteratorSuite extends RapidsShuffleTestHelper {
  test("inability to get a client raises a fetch failure") {
    val taskId = 1
    try {
      RmmSpark.currentThreadIsDedicatedToTask(taskId)
      val cl =
        RapidsShuffleTestHelper.makeIterator(
          mockConf, mockTransport, testMetricsUpdater, taskId, mockCatalog)

      when(mockTransaction.getStatus).thenReturn(TransactionStatus.Error)

      when(mockTransport.makeClient(any())).thenThrow(new IllegalStateException("Test"))

      assert(cl.hasNext)
      assertThrows[RapidsShuffleFetchFailedException](cl.next())

      // not invoked, since we never blocked
      verify(testMetricsUpdater, times(0))
          .update(any(), any(), any(), any())
    } finally {
      RmmSpark.taskDone(taskId)
    }
  }

  private def doTestErrorOrCancelledRaisesFetchFailure(status: TransactionStatus.Value): Unit = {
    val taskId = 1
    try {
      RmmSpark.currentThreadIsDedicatedToTask(taskId)
      when(mockTransaction.getStatus).thenReturn(status)

      val cl =
        RapidsShuffleTestHelper.makeIterator(
          mockConf, mockTransport, testMetricsUpdater, taskId, mockCatalog)

      val ac = ArgumentCaptor.forClass(classOf[RapidsShuffleFetchHandler])
      when(mockTransport.makeClient(any())).thenReturn(client)
      doNothing().when(client).doFetch(any(), ac.capture())
      cl.start()

      val handler = ac.getValue.asInstanceOf[RapidsShuffleFetchHandler]
      handler.transferError("Test", null)

      assert(cl.hasNext)
      assertThrows[RapidsShuffleFetchFailedException](cl.next())

      verify(mockTransport, times(1)).cancelPending(handler)

      verify(testMetricsUpdater, times(1))
          .update(any(), any(), any(), any())
      assertResult(0)(testMetricsUpdater.totalRemoteBlocksFetched)
      assertResult(0)(testMetricsUpdater.totalRemoteBytesRead)
      assertResult(0)(testMetricsUpdater.totalRowsFetched)
    } finally {
      RmmSpark.taskDone(taskId)
    }
  }

  test("a transport error raises a fetch failure") {
    doTestErrorOrCancelledRaisesFetchFailure(TransactionStatus.Error)
  }

  test("a transport cancel raises a fetch failure") {
    doTestErrorOrCancelledRaisesFetchFailure(TransactionStatus.Cancelled)
  }

  test("a metadata error names the block whose lookup failed, or else the request's first") {
    // the iterator asks for three blocks, at map indices 1, 2 and 3
    Seq(1 -> 2, -1 -> 1, 3 -> 1).foreach { case (failedBlock, mapIndex) =>
      val taskId = 1
      try {
        RmmSpark.currentThreadIsDedicatedToTask(taskId)
        val cl =
          RapidsShuffleTestHelper.makeIterator(
            mockConf, mockTransport, testMetricsUpdater, taskId, mockCatalog)

        val ac = ArgumentCaptor.forClass(classOf[RapidsShuffleFetchHandler])
        when(mockTransport.makeClient(any())).thenReturn(client)
        doNothing().when(client).doFetch(any(), ac.capture())
        cl.start()

        val handler = ac.getValue
        handler.metadataError("Test", failedBlock)

        val failure = intercept[RapidsShuffleFetchFailedException](cl.next())
          .toTaskFailedReason.asInstanceOf[FetchFailed]
        assertResult(mapIndex, s"for failed block $failedBlock")(failure.mapIndex)
        verify(mockTransport, times(1)).cancelPending(handler)
      } finally {
        RmmSpark.taskDone(taskId)
      }
    }
  }

  test("a transport exception raises a fetch failure with the cause exception") {
    val taskId = 1
    try {
      RmmSpark.currentThreadIsDedicatedToTask(taskId)

      val cl =
        RapidsShuffleTestHelper.makeIterator(
          mockConf, mockTransport, testMetricsUpdater, taskId, mockCatalog)

      val ac = ArgumentCaptor.forClass(classOf[RapidsShuffleFetchHandler])
      when(mockTransport.makeClient(any())).thenReturn(client)
      doNothing().when(client).doFetch(any(), ac.capture())
      cl.start()

      val handler = ac.getValue.asInstanceOf[RapidsShuffleFetchHandler]
      val causeException = new RuntimeException("some exception")
      handler.transferError("Test", causeException)

      assert(cl.hasNext)
      assertThrows[RapidsShuffleFetchFailedException] {
        try {
          cl.next()
        } catch {
          case rsffe: RapidsShuffleFetchFailedException =>
            val cause = rsffe.getCause
            assertResult(cause)(causeException)
            throw rsffe
        }
      }

      verify(mockTransport, times(1)).cancelPending(handler)

      verify(testMetricsUpdater, times(1))
          .update(any(), any(), any(), any())
      assertResult(0)(testMetricsUpdater.totalRemoteBlocksFetched)
      assertResult(0)(testMetricsUpdater.totalRemoteBytesRead)
      assertResult(0)(testMetricsUpdater.totalRowsFetched)
    } finally {
      RmmSpark.taskDone(taskId)
    }
  }

  test("a metadata response with no tables raises a fetch failure") {
    val taskId = 1
    try {
      RmmSpark.currentThreadIsDedicatedToTask(taskId)
      when(mockTransaction.getStatus).thenReturn(TransactionStatus.Success)
      // what a requester that does not read the response's error sees in an error reply
      when(mockTransaction.releaseMessage()).thenReturn(new MetadataTransportBuffer(
        new RefCountedDirectByteBuffer(ShuffleMetadata.buildMetaResponse(Seq.empty))))
      when(mockTransport.makeClient(any())).thenReturn(client)
      val cl =
        RapidsShuffleTestHelper.makeIterator(
          mockConf, mockTransport, testMetricsUpdater, taskId, mockCatalog)

      assert(cl.hasNext)
      val failure = intercept[RapidsShuffleFetchFailedException](cl.next())
      assert(failure.getCause.getMessage.contains("0 expected batches"))
      verify(mockTransport, never()).queuePending(any())
    } finally {
      RmmSpark.taskDone(taskId)
    }
  }

  test("a timeout while waiting for batches throws RapidsShuffleTimeoutException") {
    val taskId = 1
    try {
      RmmSpark.currentThreadIsDedicatedToTask(taskId)

      val cl =
        RapidsShuffleTestHelper.makeIterator(
          mockConf, mockTransport, testMetricsUpdater, taskId, mockCatalog)

      when(mockTransport.makeClient(any())).thenReturn(client)
      doNothing().when(client).doFetch(any(), any())
      cl.start()

      // signal a timeout to the iterator
      when(cl.pollForResult(any())).thenReturn(None)

      assertThrows[RapidsShuffleTimeoutException](cl.next())

      verify(testMetricsUpdater, times(1))
          .update(any(), any(), any(), any())
      assertResult(0)(testMetricsUpdater.totalRemoteBlocksFetched)
      assertResult(0)(testMetricsUpdater.totalRemoteBytesRead)
      assertResult(0)(testMetricsUpdater.totalRowsFetched)
    } finally {
      RmmSpark.taskDone(taskId)
    }
  }

  test("a new good batch is queued") {
    val taskId = 1
    try {
      RmmSpark.currentThreadIsDedicatedToTask(taskId)
      val cl =
        RapidsShuffleTestHelper.makeIterator(
          mockConf, mockTransport, testMetricsUpdater, taskId, mockCatalog)

      val ac = ArgumentCaptor.forClass(classOf[RapidsShuffleFetchHandler])
      when(mockTransport.makeClient(any())).thenReturn(client)
      doNothing().when(client).doFetch(any(), ac.capture())
      val mockBuffer = RapidsShuffleHandle(mock[SpillableDeviceBufferHandle], null)
      when(mockBuffer.spillable.sizeInBytes).thenReturn(123L)

      val cb = new ColumnarBatch(Array.empty, 10)
      val handle = mock[RapidsShuffleHandle]
      doAnswer(_ => (cb, 123L)).when(mockCatalog)
        .getColumnarBatchAndRemove(any[RapidsShuffleHandle](), any())

      cl.start()

      val handler = ac.getValue.asInstanceOf[RapidsShuffleFetchHandler]
      handler.start(1)
      handler.batchReceived(handle)

      verify(mockTransport, times(0)).cancelPending(handler)

      assert(cl.hasNext)
      assertResult(cb)(cl.next())
      assertResult(1)(testMetricsUpdater.totalRemoteBlocksFetched)
      assertResult(123L)(testMetricsUpdater.totalRemoteBytesRead)
      assertResult(10)(testMetricsUpdater.totalRowsFetched)
    } finally {
      RmmSpark.taskDone(taskId)
    }
  }

  test("blocked pollForResult yields GpuSemaphore and re-acquires before returning batch") {
    val prevRmmTaskInit = GpuDeviceManager.rmmTaskInitEnabled
    val executor = Executors.newSingleThreadExecutor()
    val ctx1 = new MockTaskContext(taskAttemptId = 401L, partitionId = 0)
    val ctx2 = new MockTaskContext(taskAttemptId = 402L, partitionId = 1)
    try {
      GpuDeviceManager.setRmmTaskInitEnabled(false)
      SparkSession.builder
        .appName("RapidsShuffleIteratorSemaphoreTest")
        .master("local[1]")
        .config("spark.rapids.sql.concurrentGpuTasks", "1")
        .getOrCreate()
      ScalableTaskCompletion.reset()
      GpuSemaphore.shutdown()
      GpuSemaphore.initialize(1)

      val enteredPoll = new CountDownLatch(1)
      val allowDeliverBatch = new CountDownLatch(1)
      val batchReturned = new CountDownLatch(1)
      val allowTask1Finish = new CountDownLatch(1)

      val cb = new ColumnarBatch(Array.empty, 10)
      val handle = mock[RapidsShuffleHandle]
      doAnswer(_ => (cb, 123L)).when(mockCatalog)
        .getColumnarBatchAndRemove(any[RapidsShuffleHandle](), any())

      val ac = ArgumentCaptor.forClass(classOf[RapidsShuffleFetchHandler])
      when(mockTransport.makeClient(any())).thenReturn(client)
      doNothing().when(client).doFetch(any(), ac.capture())

      val cl = TestUtils.withTaskContext(ctx1) {
        RapidsShuffleTestHelper.makeIterator(
          mockConf, mockTransport, testMetricsUpdater, ctx1.taskAttemptId(), mockCatalog)
      }
      cl.start()
      val handler = ac.getValue
      handler.start(1)

      doAnswer { invocation =>
        enteredPoll.countDown()
        assert(allowDeliverBatch.await(10, TimeUnit.SECONDS),
          "Timed out waiting to deliver shuffle batch")
        handler.batchReceived(handle)
        invocation.callRealMethod()
      }.when(cl).pollForResult(anyLong())

      val task1Future = executor.submit(new Callable[Int] {
        override def call(): Int = {
          RmmSpark.currentThreadIsDedicatedToTask(ctx1.taskAttemptId())
          try {
            GpuSemaphore.acquireIfNecessary(ctx1)
            TestUtils.withTaskContext(ctx1) {
              assert(cl.hasNext)
              withResource(cl.next()) { resultCb =>
                batchReturned.countDown()
                assert(allowTask1Finish.await(10, TimeUnit.SECONDS),
                  "Timed out waiting for main thread semaphore verification")
                resultCb.numRows()
              }
            }
          } finally {
            GpuSemaphore.releaseIfNecessary(ctx1)
            RmmSpark.taskDone(ctx1.taskAttemptId())
          }
        }
      })

      assert(enteredPoll.await(10, TimeUnit.SECONDS),
        "Timed out waiting for RapidsShuffleIterator to enter pollForResult")

      assertResult(SemaphoreAcquired)(GpuSemaphore.tryAcquire(ctx2))
      allowDeliverBatch.countDown()
      assert(!batchReturned.await(50, TimeUnit.MILLISECONDS),
        "RapidsShuffleIterator returned a batch while Task 2 held GpuSemaphore")

      GpuSemaphore.releaseIfNecessary(ctx2)
      assert(batchReturned.await(10, TimeUnit.SECONDS),
        "RapidsShuffleIterator did not re-acquire GpuSemaphore after Task 2 released it")
      assertResult(AcquireFailed(1))(GpuSemaphore.tryAcquire(ctx2))

      allowTask1Finish.countDown()
      assertResult(10)(task1Future.get(10, TimeUnit.SECONDS))
    } finally {
      executor.shutdownNow()
      GpuSemaphore.releaseIfNecessary(ctx1)
      GpuSemaphore.releaseIfNecessary(ctx2)
      TaskRegistryTracker.clearRegistry()
      ScalableTaskCompletion.reset()
      GpuSemaphore.shutdown()
      SparkSession.getActiveSession.foreach(_.stop())
      SparkSession.clearActiveSession()
      GpuDeviceManager.setRmmTaskInitEnabled(prevRmmTaskInit)
    }
  }

  test("interrupted semaphore wait after pollForResult closes received handle without leaking") {
    val prevRmmTaskInit = GpuDeviceManager.rmmTaskInitEnabled
    val executor = Executors.newSingleThreadExecutor()
    val ctx1 = new MockTaskContext(taskAttemptId = 501L, partitionId = 0)
    val ctx2 = new MockTaskContext(taskAttemptId = 502L, partitionId = 1)
    try {
      GpuDeviceManager.setRmmTaskInitEnabled(false)
      SparkSession.builder
        .appName("RapidsShuffleIteratorCancelLeakTest")
        .master("local[1]")
        .config("spark.rapids.sql.concurrentGpuTasks", "1")
        .getOrCreate()
      ScalableTaskCompletion.reset()
      GpuSemaphore.shutdown()
      GpuSemaphore.initialize(1)

      assertResult(0)(SpillFramework.stores.deviceStore.numHandles)
      val realCatalog = new ShuffleReceivedBufferCatalog()
      val tableMeta = RapidsShuffleTestHelper.mockTableMeta(4)
      val dmb = DeviceMemoryBuffer.allocate(64)
      val handle = closeOnExcept(dmb) { _ =>
        realCatalog.addBuffer(dmb, tableMeta, SpillPriorities.ACTIVE_BATCHING_PRIORITY)
      }
      assertResult(1)(SpillFramework.stores.deviceStore.numHandles)

      val (cl, polledLatch, task1Thread) = closeOnExcept(handle) { _ =>
        val ac = ArgumentCaptor.forClass(classOf[RapidsShuffleFetchHandler])
        when(mockTransport.makeClient(any())).thenReturn(client)
        doNothing().when(client).doFetch(any(), ac.capture())

        val iter = TestUtils.withTaskContext(ctx1) {
          RapidsShuffleTestHelper.makeIterator(
            mockConf, mockTransport, testMetricsUpdater, ctx1.taskAttemptId(), realCatalog)
        }
        iter.start()
        val handler = ac.getValue
        handler.start(1)
        assert(handler.batchReceived(handle))

        val latch = new CountDownLatch(1)
        val threadRef = new AtomicReference[Thread]()
        doAnswer { invocation =>
          val res = invocation.callRealMethod()
          latch.countDown()
          res
        }.when(iter).pollForResult(anyLong())

        GpuSemaphore.acquireIfNecessary(ctx2)
        (iter, latch, threadRef)
      }

      val task1Future = executor.submit(new Callable[ColumnarBatch] {
        override def call(): ColumnarBatch = {
          task1Thread.set(Thread.currentThread())
          RmmSpark.currentThreadIsDedicatedToTask(ctx1.taskAttemptId())
          try {
            TestUtils.withTaskContext(ctx1) {
              cl.next()
            }
          } finally {
            GpuSemaphore.releaseIfNecessary(ctx1)
            RmmSpark.taskDone(ctx1.taskAttemptId())
          }
        }
      })

      assert(polledLatch.await(10, TimeUnit.SECONDS),
        "Timed out waiting for pollForResult to dequeue handle")

      val deadlineNs = System.nanoTime() + TimeUnit.SECONDS.toNanos(10)
      while ({
        val t = task1Thread.get()
        t == null || t.getState != Thread.State.WAITING
      } && System.nanoTime() < deadlineNs) {
        LockSupport.parkNanos(TimeUnit.MILLISECONDS.toNanos(1))
      }
      assertResult(Thread.State.WAITING)(task1Thread.get().getState)

      task1Thread.get().interrupt()
      val execEx = intercept[ExecutionException] {
        task1Future.get(10, TimeUnit.SECONDS)
      }
      assert(execEx.getCause.isInstanceOf[InterruptedException],
        s"Expected InterruptedException, got ${execEx.getCause}")

      assertResult(0)(SpillFramework.stores.deviceStore.numHandles)
    } finally {
      executor.shutdownNow()
      GpuSemaphore.releaseIfNecessary(ctx1)
      GpuSemaphore.releaseIfNecessary(ctx2)
      TaskRegistryTracker.clearRegistry()
      ScalableTaskCompletion.reset()
      GpuSemaphore.shutdown()
      SparkSession.getActiveSession.foreach(_.stop())
      SparkSession.clearActiveSession()
      GpuDeviceManager.setRmmTaskInitEnabled(prevRmmTaskInit)
    }
  }
}
