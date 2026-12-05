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
import scala.util.{Success, Try}

import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.window._

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{Expression, ExprId, RowFrame, UnboundedFollowing, UnboundedPreceding}
import org.apache.spark.sql.rapids.aggregate.{GpuCount, GpuMax}
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{DataType, IntegerType, LongType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Split-and-retry tests for GpuCachedDoublePassWindowIterator. A SplitAndRetryOOM in the first
 * pass or in the post processing must not drop, duplicate or corrupt rows: every input row has
 * to be produced exactly once with the same value as without an injected OOM.
 */
class GpuCachedDoublePassWindowRetrySuite extends RmmSparkRetrySuiteBase {
  // The iterators register an onTaskCompletion callback, so they need a TaskContext.
  override def beforeEach(): Unit = {
    super.beforeEach()
    // GpuSemaphore.acquireIfNecessary (reached from the iterators) needs a SparkEnv.
    SparkSession.builder.appName("retryRepro").master("local[1]").getOrCreate()
    TrampolineUtil.setTaskContext(new MockTaskContext(1L, partitionId = 0))
  }

  override def afterEach(): Unit = {
    TrampolineUtil.unsetTaskContext()
    super.afterEach()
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

  private def newIter(
      batches: Iterator[ColumnarBatch],
      windowFunc: Expression = GpuMax(valRef)): GpuCachedDoublePassWindowIterator = {
    val frame = GpuSpecifiedWindowFrame(RowFrame,
      GpuSpecialFrameBoundary(UnboundedPreceding), GpuSpecialFrameBoundary(UnboundedFollowing))
    val spec = GpuWindowSpecDefinition(Seq(partRef), Seq.empty, frame)
    val windowExpr = GpuWindowExpression(windowFunc, spec)
    // Like the real exec, windowOps = pass-through input columns ++ window functions, because
    // postProcess() re-evaluates boundPartitionSpec against the OUTPUT batch (ordinal 0 = p).
    new GpuCachedDoublePassWindowIterator(batches,
      Seq(partRef, valRef, GpuAlias(windowExpr, "w")()), Seq(partRef),
      Seq.empty, Array[DataType](IntegerType, LongType, LongType),
      NoopMetric, NoopMetric, NoopMetric)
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

  test("baseline: no injection, 2 input batches") {
    val it = newIter(Seq(buildBatch(b1._1, b1._2), buildBatch(b2._1, b2._2)).iterator)
    try {
      assertResult(expected2Batches)(drain(it))
    } finally {
      it.close()
    }
  }

  // The last post-processing batch is split by SplitAndRetryOOM. We drive the first pass
  // through the iterator's own public methods (firstPassStart + firstPassProcessNext +
  // lastBatch), which is exactly the state getReadyForPostProcessing() leaves behind for the
  // final batch of a single-batch input, and then inject the split into the post-processing
  // withRetry.
  private def runPostProcessLast(withInjection: Boolean): Try[Seq[Long]] = {
    val it = newIter(Iterator.empty)
    try {
      Try {
        it.firstPassStart(buildBatch(b1._1, b1._2))
        it.firstPassProcessNext()
        it.lastBatch()
        assert(it.hasNext)
        if (withInjection) inject(0)
        drain(it)
      }
    } finally {
      it.close()
    }
  }

  test("baseline: post-processing of last batch, no injection (harness check)") {
    val r = runPostProcessLast(withInjection = false)
    assertResult(Success(expected1Batch))(r)
  }

  test("split of the last post-processing batch must not drop rows") {
    val r = runPostProcessLast(withInjection = true)
    assertResult(Success(expected1Batch))(r)
  }

  // Split of a non-last first-pass batch. hasNext() is called first so the input batch is
  // loaded; the first GPU allocation afterwards is inside the first-pass withRetry.
  test("split during first pass of a non-last batch must not corrupt or lose rows") {
    val it = newIter(Seq(buildBatch(b1._1, b1._2), buildBatch(b2._1, b2._2)).iterator)
    try {
      assert(it.hasNext)
      inject(0)
      val r = Try(drain(it))
      assertResult(Success(expected2Batches))(r)
    } finally {
      it.close()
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

  test("baseline: count, no injection, 2 input batches") {
    val it = newIter(Seq(buildBatch(c1._1, c1._2), buildBatch(c2._1, c2._2)).iterator,
      GpuCount(Seq(valRef)))
    try {
      assertResult(expectedCount)(drain(it))
    } finally {
      it.close()
    }
  }

  test("split during first pass must update a count spanning the split once per piece") {
    val it = newIter(Seq(buildBatch(c1._1, c1._2), buildBatch(c2._1, c2._2)).iterator,
      GpuCount(Seq(valRef)))
    try {
      assert(it.hasNext)
      RmmSpark.getAndResetNumSplitRetryThrow(1)
      inject(0)
      val r = Try(drain(it))
      assert(RmmSpark.getAndResetNumSplitRetryThrow(1) >= 1, "the batch was not split")
      assertResult(Success(expectedCount))(r)
    } finally {
      it.close()
    }
  }
}
