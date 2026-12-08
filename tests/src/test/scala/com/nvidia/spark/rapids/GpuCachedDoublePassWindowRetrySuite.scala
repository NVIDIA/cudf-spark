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

import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.window._

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{Expression, ExprId, RowFrame, UnboundedFollowing, UnboundedPreceding}
import org.apache.spark.sql.rapids.aggregate.{GpuCount, GpuMax}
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
    val frame = GpuSpecifiedWindowFrame(RowFrame,
      GpuSpecialFrameBoundary(UnboundedPreceding), GpuSpecialFrameBoundary(UnboundedFollowing))
    val spec = GpuWindowSpecDefinition(partSpec, Seq.empty, frame)
    val windowExpr = GpuWindowExpression(windowFunc, spec)
    // Like the real exec, windowOps = pass-through input columns ++ window functions, because
    // postProcess() re-evaluates boundPartitionSpec against the OUTPUT batch (ordinal 0 = p).
    new GpuCachedDoublePassWindowIterator(batches,
      Seq(partRef, valRef, GpuAlias(windowExpr, "w")()), partSpec,
      Seq.empty, Array[DataType](IntegerType, LongType, LongType),
      NoopMetric, numOutputRows, NoopMetric)
  }

  // Two input batches (partition 2 spans both); data is sorted by partition key.
  private val b1 = (Seq(1, 1, 2, 2), Seq(5L, 3L, 7L, 9L))
  private val b2 = (Seq(2, 3, 3, 3), Seq(1L, 8L, 2L, 4L))
  // max(v) over the whole partition, for every input row, in input order
  private val expected2Batches: Seq[Long] = Seq(5L, 5L, 9L, 9L, 9L, 8L, 8L, 8L)
  private val expected1Batch: Seq[Long] = Seq(5L, 5L, 9L, 9L)

  private def drain(it: GpuCachedDoublePassWindowIterator): Seq[Long] = {
    val out = ArrayBuffer[Long]()
    while (it.hasNext) {
      withResource(it.next()) { b =>
        withResource(b.column(2).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
          (0 until h.getRowCount.toInt).foreach(i => out += h.getLong(i))
        }
      }
    }
    out.toSeq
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
