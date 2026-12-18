/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

import java.util.concurrent.atomic.AtomicReference

import ai.rapids.cudf.{DeviceMemoryBuffer, Rmm, RmmAllocationMode, RmmEventHandler, Table}
import com.nvidia.spark.Retryable
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.{splitSpillableInHalfByRows, splitTargetSizeInHalfGpu, withRestoreOnRetry, withRetry, withRetryNoSplit}
import com.nvidia.spark.rapids.jni.{GpuRetryOOM, GpuSplitAndRetryOOM, RmmSpark}
import com.nvidia.spark.rapids.spill.SpillFramework
import org.mockito.Mockito._
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{DataType, LongType}
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector => SparkColumnVector}

class WithRetrySuite
    extends AnyFunSuite
        with BeforeAndAfterEach with MockitoSugar {

  private def buildBatch: SpillableColumnarBatch = {
    val reductionTable = new Table.TestBuilder()
        .column(5L, null.asInstanceOf[java.lang.Long], 3L, 1L)
        .build()
    withResource(reductionTable) { tbl =>
      val cb = GpuColumnVector.from(tbl, Seq(LongType).toArray[DataType])
      spy(SpillableColumnarBatch(cb, -1))
    }
  }

  /** Column pruning can empty a batch while its row count still matters. */
  private def buildRowsOnlyBatch(numRows: Int): SpillableColumnarBatch =
    spy(SpillableColumnarBatch(new ColumnarBatch(Array.empty[SparkColumnVector], numRows), -1))
  
  private def runOnNewTaskThread(taskAttemptId: Long)(body: => Unit): Unit = {
    val failure = new AtomicReference[Throwable]()
    val thread = new Thread(new Runnable {
      override def run(): Unit = {
        val context = new MockTaskContext(taskAttemptId, partitionId = 0)
        TrampolineUtil.setTaskContext(context)
        try {
          body
        } catch {
          case t: Throwable => failure.set(t)
        } finally {
          try {
            context.markTaskComplete()
          } catch {
            case t: Throwable => failure.compareAndSet(null, t)
          }
          RmmSpark.removeAllCurrentThreadAssociation()
          TrampolineUtil.unsetTaskContext()
        }
      }
    })
    thread.start()
    var timedOut = false
    try {
      thread.join(10000)
      timedOut = thread.isAlive
    } finally {
      if (thread.isAlive) {
        thread.interrupt()
        thread.join()
      }
    }
    assert(!timedOut, "task thread did not finish")
    val thrown = failure.get()
    if (thrown != null) {
      throw thrown
    }
  }

  private def countAttemptsWithInjectedGpuOOM(): Int = {
    val sqlConf = new SQLConf()
    sqlConf.setConfString(RapidsConf.TEST_RETRY_OOM_INJECTION_MODE.key, "type=GPU")
    var attempts = 0
    SQLConf.withExistingConf(sqlConf) {
      withRetryNoSplit {
        attempts += 1
        withResource(DeviceMemoryBuffer.allocate(1))(_ => ())
      }
    }
    attempts
  }

  private var rmmWasInitialized = false

  private def resetRetryTestState(): Unit = {
    ScalableTaskCompletion.reset()
    TaskRegistryTracker.clearRegistry()
  }

  override def beforeEach(): Unit = {
    SparkSession.getActiveSession.foreach(_.stop())
    SparkSession.clearActiveSession()
    if (!Rmm.isInitialized) {
      rmmWasInitialized = true
      Rmm.initialize(RmmAllocationMode.CUDA_DEFAULT, null, 512 * 1024 * 1024)
    }
    // Parallel test workers reuse their JVM, task IDs, and native thread IDs across suites.
    resetRetryTestState()
    SpillFramework.initialize(new RapidsConf(new SparkConf))
    val mockEventHandler = new BaseRmmEventHandler()
    RmmSpark.setEventHandler(mockEventHandler)
    RmmSpark.currentThreadIsDedicatedToTask(1)
  }

  override def afterEach(): Unit = {
    try {
      resetRetryTestState()
    } finally {
      SpillFramework.shutdown()
      RmmSpark.removeAllCurrentThreadAssociation()
      RmmSpark.clearEventHandler()
      if (rmmWasInitialized) {
        Rmm.shutdown()
      }
    }
  }

  test("OOM injection does not classify an unknown task-context thread as dedicated") {
    val taskAttemptId = 101L
    runOnNewTaskThread(taskAttemptId) {
      assert(!RmmSpark.isThreadWorkingOnTaskAsPoolThread)
      assert(!TaskRegistryTracker.isCurrentThreadRegisteredAsDedicatedTaskThread)

      val attempts = countAttemptsWithInjectedGpuOOM()

      RmmSpark.poolThreadWorkingOnTask(taskAttemptId)
      assert(RmmSpark.isThreadWorkingOnTaskAsPoolThread)
      assertResult(1)(attempts)
    }
  }

  test("OOM injection remains enabled on registered pool threads") {
    val taskAttemptId = 102L
    runOnNewTaskThread(taskAttemptId) {
      RmmSpark.poolThreadWorkingOnTask(taskAttemptId)
      assert(countAttemptsWithInjectedGpuOOM() > 1)
    }
  }

  test("OOM injection remains enabled on registered dedicated task threads") {
    val taskAttemptId = 103L
    runOnNewTaskThread(taskAttemptId) {
      TaskRegistryTracker.registerDedicatedThreadForRetry()
      assert(TaskRegistryTracker.isCurrentThreadRegisteredAsDedicatedTaskThread)
      assert(countAttemptsWithInjectedGpuOOM() > 1)
    }
  }

  test("withRetry closes input on failure") {
    val myItems = Seq(buildBatch, buildBatch)
    assertThrows[IllegalStateException] {
      try {
        withRetry(myItems.iterator, splitPolicy = null) { _ =>
          throw new IllegalStateException("unhandled exception")
        }.toSeq
      } finally {
        // verify that close was called on the first item,
        // which was attempted, but not the second
        verify(myItems.head, times(1)).close()
        verify(myItems.last, times(0)).close()
        myItems(1).close()
      }
    }
  }

  test("withRetry can close a single input before its first attempt") {
    val input = mock[AutoCloseable]
    withResource(withRetry(input, splitPolicy = null) { _ =>
      fail("Closing an unused retry iterator must not execute the operation")
    }) { attempts =>
      assert(attempts.hasNext)
      attempts.close()
      assert(!attempts.hasNext)
    }
    verify(input, times(1)).close()
  }

  for (consume <- Seq(false, true)) {
    test(s"withRetry closes from another task-completion callback, consumed=$consume") {
      var completed = false
      val context = new MockTaskContext(1, partitionId = 0) {
        override def isCompleted(): Boolean = completed
      }
      TrampolineUtil.setTaskContext(context)
      val input = mock[AutoCloseable]
      try {
        withResource(withRetry(input, splitPolicy = null)(_ => 1)) { attempts =>
          ScalableTaskCompletion.onTaskCompletion(context) {
            attempts.close()
          }
          if (consume) assert(attempts.next() == 1)
          completed = true
          context.markTaskComplete()
          assert(!attempts.hasNext)
        }
        verify(input, times(1)).close()
      } finally {
        try {
          if (!completed) {
            completed = true
            context.markTaskComplete()
          }
        } finally {
          TrampolineUtil.unsetTaskContext()
        }
      }
    }
  }

  test("withRetry does not close a caller-owned closeable iterator on failure") {
    val myItems = Seq(mock[AutoCloseable], mock[AutoCloseable])
    val underlying = myItems.iterator
    var inputWasClosed = false
    val input: Iterator[AutoCloseable] = new Iterator[AutoCloseable] with AutoCloseable {
      override def hasNext: Boolean = underlying.hasNext

      override def next(): AutoCloseable = underlying.next()

      override def close(): Unit = {
        inputWasClosed = true
        underlying.foreach(_.close())
      }
    }
    val splitPolicy: AutoCloseable => Seq[AutoCloseable] = null

    assertThrows[IllegalStateException] {
      try {
        withRetry(input, splitPolicy) { _ =>
          throw new IllegalStateException("unhandled exception")
        }.toSeq
      } finally {
        assert(!inputWasClosed)
        verify(myItems.head, times(1)).close()
        verify(myItems.last, times(0)).close()
        myItems.last.close()
      }
    }
  }

  test("withRetryNoSplit closes input on failure") {
    val myItems = Seq(buildBatch, buildBatch)
    assertThrows[IllegalStateException] {
      try {
        withRetryNoSplit(myItems) { _ =>
          throw new IllegalStateException("unhandled exception")
        }
      } finally {
        myItems.foreach { item =>
          // verify that close was called
          verify(item, times(1)).close()
        }
      }
    }
  }

  test("withRetry closes input and attempts on failure") {
    val myItems = Seq(buildBatch, buildBatch)
    val myAttempts = Seq(buildBatch, buildBatch)
    val mockSplitPolicy = (toSplit: SpillableColumnarBatch) => {
      withResource(toSplit) { _ =>
        myAttempts
      }
    }
    assertThrows[IllegalStateException] {
      try {
        var didThrow = false
        withRetry(myItems.iterator, mockSplitPolicy) { _ =>
          if (!didThrow) {
            didThrow = true
            throw new GpuSplitAndRetryOOM("in tests")
          } else {
            throw new IllegalStateException("unhandled exception")
          }
        }.toSeq
      } finally {
        myAttempts.foreach { item =>
          // verify that close was called on all attempts
          verify(item, times(1)).close()
        }
        verify(myItems.head, times(1)).close()
        verify(myItems.last, times(0)).close()
        myItems(1).close()
      }
    }
  }

  test("withRetry closes input on missing split policy") {
    val myItems = Seq(buildBatch, buildBatch)
    assertThrows[GpuSplitAndRetryOOM] {
      try {
        withRetry(myItems.iterator, splitPolicy = null) { _ =>
          throw new GpuSplitAndRetryOOM("unhandled split-and-retry")
        }.toSeq
      } finally {
        verify(myItems.head, times(1)).close()
        verify(myItems.last, times(0)).close()
        myItems(1).close()
      }
    }
  }

  test("range producer restores native progress before retrying a deferred batch") {
    var nextIndex = 0
    var checkpointIndex = 0
    var failedOnce = false
    var restoreCount = 0
    var closed = false
    val successfulValues = new scala.collection.mutable.ArrayBuffer[Long]
    val producer = new RetryableTableProducer {
      override def hasNext: Boolean = nextIndex < 2

      override def next: Table = {
        val value = nextIndex
        nextIndex += 1
        if (!failedOnce) {
          failedOnce = true
          throw new GpuRetryOOM("in tests")
        }
        successfulValues += value
        new Table.TestBuilder().column(Array[java.lang.Long](value.toLong): _*).build()
      }

      override def checkpoint(): Unit = checkpointIndex = nextIndex

      override def restore(): Unit = {
        restoreCount += 1
        nextIndex = checkpointIndex
      }

      override def close(): Unit = closed = true
    }

    val iter = RangeInputBatching.withRangeInput(enabled = true) {
      CachedGpuBatchIterator(producer, Array[DataType](LongType))
    }
    withResource(iter) { _ =>
      assert(iter.hasNext)
      withResource(iter.next())(batch => assert(batch.numRows() == 1))
      assert(iter.hasNext)
      withResource(iter.next())(batch => assert(batch.numRows() == 1))
      assert(!iter.hasNext)
    }

    assert(restoreCount == 1)
    assert(successfulValues == Seq(0L, 1L))
    assert(closed)
  }

  test("cached producer closes drained batches when a later chunk fails") {
    var nextIndex = 0
    var closed = false
    val producer = new GpuDataProducer[Table] {
      override def hasNext: Boolean = nextIndex < 3

      override def next: Table = {
        nextIndex += 1
        if (nextIndex == 3) {
          throw new IllegalStateException("in tests")
        }
        new Table.TestBuilder().column(Array[java.lang.Long](nextIndex.toLong): _*).build()
      }

      override def close(): Unit = closed = true
    }

    val handlesBefore = SpillFramework.stores.deviceStore.numHandles
    assertThrows[IllegalStateException] {
      CachedGpuBatchIterator(producer, Array[DataType](LongType))
    }
    assert(closed)
    assert(SpillFramework.stores.deviceStore.numHandles == handlesBefore)
  }

  test("withRestoreOnRetry restores state on retry") {
    val initialValue = 5
    val increment = 5
    var didThrow = false
    val myCheckpointable = new SimpleCheckpointRestore(initialValue)
    try {
      myCheckpointable.checkpoint()
      withRetryNoSplit {
        withRestoreOnRetry(myCheckpointable) {
          myCheckpointable.value += increment
          if (!didThrow) {
            didThrow = true
            throw new GpuRetryOOM("in tests")
          }
        }
      }
    } finally {
      assert(myCheckpointable.value == (initialValue + increment))
    }
  }

  test("withRestoreOnRetry restores state on causedBy retry") {
    val initialValue = 5
    val increment = 5
    var didThrow = false
    val myCheckpointable = new SimpleCheckpointRestore(initialValue)
    myCheckpointable.checkpoint()
    try {
      assertThrows[IllegalStateException] {
        withRetryNoSplit {
          withRestoreOnRetry(myCheckpointable) {
            myCheckpointable.value += increment
            if (!didThrow) {
              val ex = new IllegalStateException()
              ex.addSuppressed(new GpuRetryOOM("causedby ex in tests"))
              throw ex
              didThrow = true
            }
          }
        }
      }
    } finally {
      assert(myCheckpointable.value == (initialValue + increment))
    }
  }

  test("withRestoreOnRetry restores state for Seq on retry") {
    val initialValue = 5
    val increment = 3
    var didThrow = false
    val myCheckpointables = Seq(new SimpleCheckpointRestore(initialValue),
      new SimpleCheckpointRestore(initialValue + 10))
    try {
      myCheckpointables.foreach(_.checkpoint())
      withRetryNoSplit {
        withRestoreOnRetry(myCheckpointables) {
          myCheckpointables.foreach(_.value += increment)
          if (!didThrow) {
            didThrow = true
            throw new GpuRetryOOM("in tests")
          }
        }
      }
    } finally {
      assert(myCheckpointables(0).value == (initialValue + increment))
      assert(myCheckpointables(1).value == (initialValue + 10 + increment))
    }
  }

  test("withRestoreOnRetry restores state for Seq on caused by retry") {
    val initialValue = 5
    val increment = 3
    var didThrow = false
    val myCheckpointables = Seq(new SimpleCheckpointRestore(initialValue),
      new SimpleCheckpointRestore(initialValue + 10))
    myCheckpointables.foreach(_.checkpoint())
    try {
      assertThrows[IllegalStateException] {
        withRetryNoSplit {
          withRestoreOnRetry(myCheckpointables) {
            myCheckpointables.foreach(_.value += increment)
            if (!didThrow) {
              didThrow = true
              val ex = new IllegalStateException()
              ex.addSuppressed(new GpuRetryOOM("causedby ex in tests"))
              throw ex
            }
          }
        }
      }
    } finally {
      assert(myCheckpointables(0).value == (initialValue + increment))
      assert(myCheckpointables(1).value == (initialValue + 10 + increment))
    }
  }

  test("splitTargetSizeInHalfGpu splits for AutoCloseableTargetSize") {
    val initialValue = 20L
    val minValue = 5L
    val numSplits = 2
    var doThrow = numSplits
    var lastSplitSize = 0L
    val myTarget = AutoCloseableTargetSize(initialValue, minValue)
    try {
      withRetry(myTarget, splitTargetSizeInHalfGpu) { attempt =>
        lastSplitSize = attempt.targetSize
        if (doThrow > 0) {
          doThrow = doThrow - 1
          throw new GpuSplitAndRetryOOM("in tests")
        }
      }.toSeq
    } finally {
      assert(lastSplitSize >= minValue)
      assert(lastSplitSize == (initialValue / (2 * numSplits)))
    }
  }

  test("splitTargetSizeInHalfGpu uses dataSize/2 as target when dataSize < targetSize/2") {
    // When the actual data is smaller than the halved target, halving targetSize is a no-op:
    // the retry would fetch the same data and OOM again. The fix is to use dataSize/2 instead,
    // which forces the caller to process roughly half the data per retry.
    val targetSize = 1000L
    val minSize = 100L
    val dataSize = 200L  // less than targetSize/2=500, so halving targetSize is a no-op
    var doThrow = true
    var splitTargetUsed = 0L
    val myTarget = AutoCloseableTargetSize(targetSize, minSize, dataSize)
    try {
      withRetry(myTarget, splitTargetSizeInHalfGpu) { attempt =>
        splitTargetUsed = attempt.targetSize
        if (doThrow) {
          doThrow = false
          throw new GpuSplitAndRetryOOM("first attempt always fails")
        }
      }.toSeq
    } finally {
      // Should split to dataSize/2=100, not targetSize/2=500
      assert(splitTargetUsed == dataSize / 2)
    }
  }

  test("splitTargetSizeInHalfGpu uses per-child dataSize on second-level split") {
    // After an uneven first split, the smaller child carries its own dataSize (e.g. 2 bytes)
    // while its targetSize is the halved parent target (e.g. 100). Without per-child dataSize
    // the child would see dataSize=200 (the parent total), compute newTarget=50 (targetSize/2),
    // and fail to split [1-byte, 1-byte] tables. With the correct dataSize=2 the child uses
    // dataSize/2=1, which is a valid split point.
    val targetSize = 100L   // newTarget from the first split (parent dataSize/2)
    val minSize = 1L
    val childDataSize = 2L  // actual bytes in the smaller child; less than targetSize/2=50
    var doThrow = true
    var splitTargetUsed = 0L
    val myTarget = AutoCloseableTargetSize(targetSize, minSize, childDataSize)
    try {
      withRetry(myTarget, splitTargetSizeInHalfGpu) { attempt =>
        splitTargetUsed = attempt.targetSize
        if (doThrow) {
          doThrow = false
          throw new GpuSplitAndRetryOOM("second-level OOM")
        }
      }.toSeq
    } finally {
      // Should use childDataSize/2=1, not targetSize/2=50
      assert(splitTargetUsed == childDataSize / 2)
    }
  }

  test("splitTargetSizeInHalfGpu on AutoCloseableTargetSize throws if limit reached") {
    val initialValue = 20L
    val minValue = 5L
    val numSplits = 3
    var doThrow = numSplits
    var lastSplitSize = 0L
    val myTarget = AutoCloseableTargetSize(initialValue, minValue)
    try {
      assertThrows[GpuSplitAndRetryOOM] {
        withRetry(myTarget, splitTargetSizeInHalfGpu) { attempt =>
          lastSplitSize = attempt.targetSize
          if (doThrow > 0) {
            doThrow = doThrow - 1
            throw new GpuSplitAndRetryOOM("in tests")
          }
        }.toSeq
      }
    } finally {
      assert(lastSplitSize >= minValue)
      assert(lastSplitSize == (initialValue / (2 * (numSplits - 1))))
    }
  }

  test("splitSpillableInHalfByRows preserves values and releases GPU allocations") {
    val baseline = Rmm.getTotalBytesAllocated
    val toSplit = withResource(new Table.TestBuilder()
      .column(5L, null.asInstanceOf[java.lang.Long], 3L, 1L, 9L).build()) { table =>
      spy(SpillableColumnarBatch(GpuColumnVector.from(table, Array[DataType](LongType)), -1))
    }
    withResource(splitSpillableInHalfByRows(toSplit)) { halves =>
      verify(toSplit, times(1)).close()
      assert(halves.map(_.numRows()) == Seq(2, 3))
      val values = halves.flatMap { half =>
        withResource(half.getColumnarBatch()) { batch =>
          withResource(batch.column(0).asInstanceOf[GpuColumnVector].getBase.copyToHost()) { col =>
            (0 until batch.numRows()).map(i => if (col.isNull(i)) None else Some(col.getLong(i)))
          }
        }
      }
      assert(values == Seq(Some(5L), None, Some(3L), Some(1L), Some(9L)))
    }
    assert(Rmm.getTotalBytesAllocated == baseline)
  }

  test("splitSpillableInHalfByRows releases split tables when type lookup fails") {
    val baseline = Rmm.getTotalBytesAllocated
    val toSplit = buildBatch
    doThrow(new IllegalStateException("type lookup failed")).when(toSplit).dataTypes
    intercept[IllegalStateException] {
      splitSpillableInHalfByRows(toSplit)
    }
    verify(toSplit, times(1)).close()
    assert(Rmm.getTotalBytesAllocated == baseline)
  }

  test("splitSpillableInHalfByRows releases split tables when input close fails") {
    val baseline = Rmm.getTotalBytesAllocated
    val toSplit = buildBatch
    doAnswer(invocation => {
      invocation.callRealMethod()
      throw new IllegalStateException("input close failed")
    }).when(toSplit).close()
    intercept[IllegalStateException] {
      splitSpillableInHalfByRows(toSplit)
    }
    verify(toSplit, times(1)).close()
    assert(Rmm.getTotalBytesAllocated == baseline)
  }

  test("splitSpillableInHalfByRows closes a one-row GPU batch") {
    val baseline = Rmm.getTotalBytesAllocated
    val toSplit = withResource(new Table.TestBuilder()
      .column(Array[java.lang.Long](5L): _*).build()) { table =>
      spy(SpillableColumnarBatch(GpuColumnVector.from(table, Array[DataType](LongType)), -1))
    }
    intercept[GpuSplitAndRetryOOM] {
      splitSpillableInHalfByRows(toSplit)
    }
    verify(toSplit, times(1)).close()
    assert(Rmm.getTotalBytesAllocated == baseline)
  }

  test("splitSpillableInHalfByRows closes its input when splitting runs out of memory") {
    val baseline = Rmm.getTotalBytesAllocated
    val toSplit = buildBatch
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    intercept[GpuRetryOOM] {
      splitSpillableInHalfByRows(toSplit)
    }
    verify(toSplit, times(1)).close()
    assert(Rmm.getTotalBytesAllocated == baseline)
  }

  test("splitSpillableInHalfByRows splits a rows-only batch by row count") {
    val toSplit = buildRowsOnlyBatch(4001)
    val halves = splitSpillableInHalfByRows(toSplit)
    withResource(halves) { _ =>
      // Odd on purpose: contiguousSplit cuts at rowCount/2, so the extra row belongs to the
      // second half and the rows-only path has to agree with it.
      assert(halves.map(_.numRows()) === Seq(2000, 2001))
      assert(halves.forall(_.dataTypes.isEmpty))
    }
    verify(toSplit, times(1)).close()
  }

  test("splitSpillableInHalfByRows throws on a rows-only batch of one row") {
    val toSplit = buildRowsOnlyBatch(1)
    assertThrows[GpuSplitAndRetryOOM] {
      splitSpillableInHalfByRows(toSplit)
    }
    verify(toSplit, times(1)).close()
  }

  test("withRetry splits a rows-only batch and runs the work on both halves") {
    var doThrow = true
    val rowCounts = withRetry(buildRowsOnlyBatch(4000), splitSpillableInHalfByRows) { attempt =>
      if (doThrow) {
        doThrow = false
        throw new GpuSplitAndRetryOOM("in tests")
      }
      attempt.numRows()
    }.toSeq
    assert(rowCounts === Seq(2000, 2000))
  }

  private class BaseRmmEventHandler extends RmmEventHandler {
    override def getAllocThresholds: Array[Long] = null
    override def getDeallocThresholds: Array[Long] = null
    override def onAllocThreshold(totalAllocSize: Long): Unit = {}
    override def onDeallocThreshold(totalAllocSize: Long): Unit = {}
    override def onAllocFailure(sizeRequested: Long, retryCount: Int): Boolean = {
      false
    }
  }
  private class SimpleCheckpointRestore(var value:Int) extends Retryable {
    private var lastValue:Int = value
    def setValue(newVal: Int) = {
      value = newVal
    }
    override def checkpoint() = {
      lastValue = value
    }
    override def restore() = {
      value = lastValue
    }
  }
}
