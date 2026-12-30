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

package com.nvidia.spark.rapids

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{BinaryOp, ColumnVector, Rmm, Scalar, Table}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.spill.SpillFramework
import com.nvidia.spark.rapids.window._

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{Expression, ExprId, RowFrame, UnboundedFollowing, UnboundedPreceding}
import org.apache.spark.sql.rapids.aggregate.{GpuBasicMax, GpuCount, GpuMax}
import org.apache.spark.sql.types.{DataType, IntegerType, LongType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Split-and-retry tests for GpuCachedDoublePassWindowIterator. A SplitAndRetryOOM in the first
 * pass or in the post processing must not drop, duplicate or corrupt rows: every input row has
 * to be produced exactly once with the same value as without an injected OOM.
 */
class GpuCachedDoublePassWindowRetrySuite extends RmmSparkRetrySuiteBase {
  private val taskId = 1L

  override def beforeEach(): Unit = {
    super.beforeEach()
    // GpuSemaphore.acquireIfNecessary (reached from the iterators) needs a SparkEnv.
    SparkSession.builder.appName("retryRepro").master("local[1]").getOrCreate()
    resetRetryCounters()
  }

  override def afterEach(): Unit = {
    resetRetryCounters()
    super.afterEach()
  }

  private def resetRetryCounters(): Unit = {
    RmmSpark.getAndResetNumRetryThrow(taskId)
    RmmSpark.getAndResetNumSplitRetryThrow(taskId)
  }

  private val partRef = GpuBoundReference(0, IntegerType, nullable = false)(ExprId(0), "p")
  private val valRef = GpuBoundReference(1, LongType, nullable = true)(ExprId(1), "v")

  private def buildBatch(parts: Seq[Int], vals: Seq[Long]): ColumnarBatch = {
    withResource(new Table.TestBuilder()
        .column(parts.map(Int.box): _*)
        .column(vals.map(Long.box): _*)
        .build()) { tbl =>
      GpuColumnVector.from(tbl, Array[DataType](IntegerType, LongType))
    }
  }

  /**
   * Runs body in a mock task that is completed at the end, so the task completion callbacks of
   * the iterator and of the retry framework run. All input batches are built before body runs,
   * so no GPU allocation outside the iterator can consume an injected OOM, and the batches
   * that the iterator did not take are closed at the end.
   */
  private def withInput[T](batches: (Seq[Int], Seq[Long])*)(
      body: Iterator[ColumnarBatch] => T): T = {
    TestUtils.withMockTaskContext(completesTask = true) {
      val built = ArrayBuffer[ColumnarBatch]()
      var taken = 0
      try {
        batches.foreach { case (p, v) => built += buildBatch(p, v) }
        body(new Iterator[ColumnarBatch] {
          override def hasNext: Boolean = taken < built.length
          override def next(): ColumnarBatch = {
            if (!hasNext) {
              throw new NoSuchElementException()
            }
            taken += 1
            built(taken - 1)
          }
        })
      } finally {
        built.drop(taken).foreach(_.close())
      }
    }
  }

  private def newIter(
      batches: Iterator[ColumnarBatch],
      windowFunc: Expression = GpuMax(valRef),
      partitioned: Boolean = true,
      numOutputRows: GpuMetric = NoopMetric): GpuCachedDoublePassWindowIterator = {
    val partSpec = if (partitioned) Seq(partRef) else Seq.empty
    new GpuCachedDoublePassWindowIterator(batches,
      windowOps(partSpec, windowFunc), partSpec,
      Seq.empty, Array[DataType](IntegerType, LongType, LongType),
      NoopMetric, numOutputRows, NoopMetric)
  }

  private def windowOps(partSpec: Seq[GpuExpression], funcs: Expression*): Seq[GpuExpression] = {
    val frame = GpuSpecifiedWindowFrame(RowFrame,
      GpuSpecialFrameBoundary(UnboundedPreceding), GpuSpecialFrameBoundary(UnboundedFollowing))
    val spec = GpuWindowSpecDefinition(partSpec, Seq.empty, frame)
    // Like the real exec, pass through the inputs before appending the window functions.
    // postProcess re-evaluates boundPartitionSpec against the output batch (ordinal 0 = p).
    Seq(partRef, valRef) ++ funcs.zipWithIndex.map { case (func, i) =>
      GpuAlias(GpuWindowExpression(func, spec), s"w$i")()
    }
  }

  // Two input batches (partition 2 spans both); data is sorted by partition key.
  private val b1 = (Seq(1, 1, 2, 2), Seq(5L, 3L, 7L, 9L))
  private val b2 = (Seq(2, 3, 3, 3), Seq(1L, 8L, 2L, 4L))
  // max(v) over the whole partition, for every input row, in input order
  private val expected2Batches: Seq[Long] = Seq(5L, 5L, 9L, 9L, 9L, 8L, 8L, 8L)
  private val expected1Batch: Seq[Long] = Seq(5L, 5L, 9L, 9L)

  private def drain(it: GpuCachedDoublePassWindowIterator): Seq[Long] =
    drainResults(it, 1).head

  private def drainResults(it: GpuCachedDoublePassWindowIterator,
      numFuncs: Int): Seq[Seq[Long]] = {
    val out = Seq.fill(numFuncs)(ArrayBuffer[Long]())
    while (it.hasNext) {
      withResource(it.next()) { b =>
        out.indices.foreach { i =>
          withResource(b.column(2 + i).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
            (0 until h.getRowCount.toInt).foreach(row => out(i) += h.getLong(row))
          }
        }
      }
    }
    out.map(_.toSeq)
  }

  private def inject(skip: Int): Unit = {
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, skip)
  }

  private def assertSplit(): Unit = {
    assert(RmmSpark.getAndResetNumSplitRetryThrow(taskId) >= 1, "the batch was not split")
  }

  test("baseline: no injection, 2 input batches") {
    withInput(b1, b2) { input =>
      val it = newIter(input)
      try {
        assertResult(expected2Batches)(drain(it))
      } finally {
        it.close()
      }
    }
  }

  // The last post-processing batch is split by SplitAndRetryOOM. We drive the first pass
  // through the iterator's own methods (firstPassStart + firstPassProcessNext + lastBatch),
  // which is exactly the state getReadyForPostProcessing() leaves behind for the final batch of
  // a single-batch input, and then inject the split into the post-processing withRetry.
  private def runPostProcessLast(withInjection: Boolean): Unit = {
    withInput(b1) { input =>
      val numOutputRows = new LocalGpuMetric
      val it = newIter(Iterator.empty, numOutputRows = numOutputRows)
      try {
        it.firstPassStart(input.next())
        it.firstPassProcessNext()
        it.lastBatch()
        assert(it.hasNext)
        if (withInjection) {
          inject(0)
        }
        assertResult(expected1Batch)(drain(it))
        if (withInjection) {
          assertSplit()
        }
        assertResult(expected1Batch.length)(numOutputRows.value)
      } finally {
        it.close()
      }
    }
  }

  test("baseline: post-processing of last batch, no injection (harness check)") {
    runPostProcessLast(withInjection = false)
  }

  test("split of the last post-processing batch must not drop rows") {
    runPostProcessLast(withInjection = true)
  }

  // Split of a non-last first-pass batch. hasNext() is called first so the input batch is
  // loaded; the first GPU allocation afterwards is inside the first-pass withRetry.
  test("split during first pass of a non-last batch must not corrupt or lose rows") {
    withInput(b1, b2) { input =>
      val it = newIter(input)
      try {
        assert(it.hasNext)
        inject(0)
        assertResult(expected2Batches)(drain(it))
        assertSplit()
      } finally {
        it.close()
      }
    }
  }

  // max is idempotent, so it cannot show a split piece updating the fixer more than once.
  // count accumulates across pieces: partition 2 starts in the first half of c1, continues past
  // the point where c1 is split in half (after row 2) and ends in c2, so every piece of it must
  // update the count fixer exactly once to produce 4.
  private val c1 = (Seq(1, 2, 2, 2), Seq(1L, 2L, 3L, 4L))
  private val c2 = (Seq(2, 3, 3, 3), Seq(5L, 6L, 7L, 8L))
  // count(v) over the whole partition, for every input row, in input order
  private val expectedCount: Seq[Long] = Seq(1L, 4L, 4L, 4L, 4L, 3L, 3L, 3L)
  // count(v) without PARTITION BY: every row sees all 8 rows
  private val expectedCountUnpartitioned: Seq[Long] = Seq.fill(8)(8L)

  test("retrying a multi-column partition comparison releases partial masks") {
    withInput(c1) { input =>
      withResource(input.next()) { batch =>
        val keys = GpuColumnVector.extractBases(batch).toSeq
        withResource(GpuBatchedWindowIteratorUtils.getScalarRow(1, keys)) { row =>
          val bytesBefore = Rmm.getTotalBytesAllocated
          val tid = RmmSpark.getCurrentThreadId
          // Sweep just this comparison until no allocation consumes the injection. The
          // number of allocations needed to build each mask can change between cuDF versions.
          val maxAttempts = 64
          var skip = 0
          var retried = true
          while (retried && skip < maxAttempts) {
            RmmSpark.forceRetryOOM(tid, 1, RmmSpark.OomInjectionType.GPU.ordinal, skip)
            val matches = try {
              RmmRapidsRetryIterator.withRetryNoSplit {
                GpuBatchedWindowIteratorUtils.areRowPartsEqual(row.toSeq, keys, Seq(0, 1, 2, 3))
              }
            } finally {
              RmmSpark.forceRetryOOM(tid, 0)
            }
            retried = RmmSpark.getAndResetNumRetryThrow(taskId) > 0
            assertResult(Seq(false, true, false, false))(matches.toSeq)
            assertResult(bytesBefore)(Rmm.getTotalBytesAllocated)
            skip += 1
          }
          assert(!retried, s"partition comparison still retried after $maxAttempts attempts")
          assert(skip > 1, "no retry was triggered")
        }
      }
    }
  }

  test("retrying key extraction after caching discards the failed output and restores the swap") {
    val bytesBefore = Rmm.getTotalBytesAllocated
    val handlesBefore = SpillFramework.stores.deviceStore.numHandles
    // The second batch starts a new partition, so its first pass builds just one output.
    val nextPartition = (Seq.fill(4)(3), c2._2)
    withInput(c1, nextPartition) { input =>
      val parts = Seq(partRef)
      var failKeyRead = false
      val it = new GpuCachedDoublePassWindowIterator(Iterator.empty,
          windowOps(parts, GpuCount(Seq(valRef))), parts, Seq.empty,
          Array[DataType](IntegerType, LongType, LongType), NoopMetric, NoopMetric, NoopMetric) {
        override def makeBatch(columns: Seq[ColumnVector]): ColumnarBatch = {
          val batch = super.makeBatch(columns)
          if (failKeyRead) {
            failKeyRead = false
            // Registering this output as spillable needs no GPU allocation. The next
            // allocation is in getScalarRow, while the output is already tracked.
            RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
              RmmSpark.OomInjectionType.GPU.ordinal, 0)
          }
          batch
        }
      }
      try {
        it.firstPassStart(input.next())
        it.firstPassProcessNext()
        failKeyRead = true
        it.firstPassStart(input.next())
        it.firstPassProcessNext()
        assert(!failKeyRead)
        assertResult(1)(RmmSpark.getAndResetNumRetryThrow(taskId))
        assertResult(handlesBefore + 2)(SpillFramework.stores.deviceStore.numHandles)
        assertResult(Seq(1L, 3L, 3L, 3L, 4L, 4L, 4L, 4L))(drain(it))
      } finally {
        it.close()
      }
      assertResult(handlesBefore)(SpillFramework.stores.deviceStore.numHandles)
      assertResult(bytesBefore)(Rmm.getTotalBytesAllocated)
    }
  }

  test("retrying MAX after COUNT has accumulated the leading partition restores both fixers") {
    val bytesBefore = Rmm.getTotalBytesAllocated
    val handlesBefore = SpillFramework.stores.deviceStore.numHandles
    var countUpdates = 0
    val count = new GpuCount(Seq(valRef)) {
      override def newUnboundedToUnboundedFixer: BatchedUnboundedToUnboundedWindowFixer =
        new CountUnboundedToUnboundedFixer(failOnError) {
          override def updateState(scalar: Scalar): Unit = {
            super.updateState(scalar)
            countUpdates += 1
          }
        }
    }
    var injected = false
    val max = new GpuBasicMax(valRef) {
      override def newUnboundedToUnboundedFixer: BatchedUnboundedToUnboundedWindowFixer =
        new BatchedUnboundedToUnboundedBinaryFixer(BinaryOp.NULL_MAX, LongType) {
          override def updateState(scalar: Scalar): Unit = {
            // Partition 2 contributes two rows in b1 and one in b2. Fail while merging
            // the value from b2 into the saved maximum, after COUNT has seen both.
            if (!injected && scalar.getLong == 1L) {
              assertResult(2)(countUpdates)
              injected = true
              RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
                RmmSpark.OomInjectionType.GPU.ordinal, 0)
            }
            super.updateState(scalar)
          }
        }
    }
    withInput(b1, b2) { input =>
      val parts = Seq(partRef)
      val it = new GpuCachedDoublePassWindowIterator(Iterator.empty,
        windowOps(parts, count, max), parts, Seq.empty,
        Array[DataType](IntegerType, LongType, LongType, LongType), NoopMetric, NoopMetric,
        NoopMetric)
      try {
        input.foreach { batch =>
          it.firstPassStart(batch)
          it.firstPassProcessNext()
        }
        assert(injected)
        assertResult(1)(RmmSpark.getAndResetNumRetryThrow(taskId))
        val counts = Seq(2L, 2L, 3L, 3L, 3L, 3L, 3L, 3L)
        assertResult(Seq(counts, expected2Batches))(drainResults(it, 2))
      } finally {
        it.close()
      }
      assertResult(handlesBefore)(SpillFramework.stores.deviceStore.numHandles)
      assertResult(bytesBefore)(Rmm.getTotalBytesAllocated)
    }
  }

  // The second batch continues partition 2 and ends in partition 3. Its first fixUp runs
  // during the first pass, after the contribution to partition 2 has been collected. A retry
  // must neither count that contribution twice nor lose the maximum from the first batch.
  for {
    split <- Seq(false, true)
    (name, first, second, expected) <- Seq(
      ("count", c1, c2, expectedCount),
      ("max", b1, b2, expected2Batches))
  } {
    test(s"first-pass fix-up retries $name across a partition boundary, split=$split") {
      val bytesBefore = Rmm.getTotalBytesAllocated
      val handlesBefore = SpillFramework.stores.deviceStore.numHandles
      var injected = false
      trait InjectOnFirstFixUp extends BatchedUnboundedToUnboundedWindowFixer {
        abstract override def fixUp(samePartitionMask: Either[ColumnVector, Boolean],
            column: ColumnVector): ColumnVector = {
          if (!injected) {
            injected = true
            if (split) {
              inject(0)
            } else {
              RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
                RmmSpark.OomInjectionType.GPU.ordinal, 0)
            }
          }
          super.fixUp(samePartitionMask, column)
        }
      }
      val func = name match {
        case "count" => new GpuCount(Seq(valRef)) {
          override def newUnboundedToUnboundedFixer: BatchedUnboundedToUnboundedWindowFixer =
            new CountUnboundedToUnboundedFixer(failOnError) with InjectOnFirstFixUp
        }
        case "max" => new GpuBasicMax(valRef) {
          override def newUnboundedToUnboundedFixer: BatchedUnboundedToUnboundedWindowFixer =
            new BatchedUnboundedToUnboundedBinaryFixer(BinaryOp.NULL_MAX, LongType)
              with InjectOnFirstFixUp
        }
      }
      withInput(first, second) { input =>
        val it = newIter(Iterator.empty, func)
        try {
          // Check the injection before draining, so a retry in the second pass cannot mask it.
          input.foreach { batch =>
            it.firstPassStart(batch)
            it.firstPassProcessNext()
          }
          if (split) {
            assertSplit()
          } else {
            assert(RmmSpark.getAndResetNumRetryThrow(taskId) >= 1)
          }
          assertResult(expected)(drain(it))
        } finally {
          it.close()
        }
        // Check before the mock task's completion callbacks can release pending pieces.
        assertResult(handlesBefore)(SpillFramework.stores.deviceStore.numHandles)
        assertResult(bytesBefore)(Rmm.getTotalBytesAllocated)
      }
    }
  }

  for ((name, partitioned, expected) <- Seq(
      ("partitioned", true, expectedCount),
      ("unpartitioned", false, expectedCountUnpartitioned))) {

    test(s"baseline: $name count, no injection, 2 input batches") {
      withInput(c1, c2) { input =>
        val it = newIter(input, GpuCount(Seq(valRef)), partitioned)
        try {
          assertResult(expected)(drain(it))
        } finally {
          it.close()
        }
      }
    }

    test(s"split during first pass must update a $name count once per piece") {
      withInput(c1, c2) { input =>
        val numOutputRows = new LocalGpuMetric
        val it = newIter(input, GpuCount(Seq(valRef)), partitioned, numOutputRows)
        try {
          assert(it.hasNext)
          inject(0)
          assertResult(expected)(drain(it))
          assertSplit()
          assertResult(expected.length)(numOutputRows.value)
        } finally {
          it.close()
        }
      }
    }

    // The only (= last) first-pass batch is split, so its pending pieces must be drained before
    // the end of the input is handled.
    test(s"split of the only first-pass batch must keep every $name row") {
      withInput(c1) { input =>
        val it = newIter(input, GpuCount(Seq(valRef)), partitioned)
        try {
          assert(it.hasNext)
          inject(0)
          val expectedOne = if (partitioned) Seq(1L, 3L, 3L, 3L) else Seq.fill(4)(4L)
          assertResult(expectedOne)(drain(it))
          assertSplit()
        } finally {
          it.close()
        }
      }
    }
  }
}
