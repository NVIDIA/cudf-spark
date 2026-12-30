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
{"spark":["350","400","420"],"carryForward":"all"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package com.nvidia.spark.rapids

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.shims.{DenseRankFunction, GpuWindowGroupLimitingIterator, RankFunction, RankFunctionType, RowNumberFunction}
import com.nvidia.spark.rapids.spill.SpillFramework

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{Ascending, AttributeReference, ExprId, SortOrder}
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.types.{DataType, IntegerType, LongType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Split-and-retry tests for GpuWindowGroupLimitingIterator. A SplitAndRetryOOM must not drop
 * rows: all rows kept by the rank limit are produced exactly once, and every produced batch is
 * counted in the output metrics.
 * The default limit (100) keeps all rows regardless of how the retry framework splits the batch.
 */
class GpuWindowGroupLimitRetrySuite extends RmmSparkRetrySuiteBase {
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
  private val ordRef = GpuBoundReference(1, LongType, nullable = false)(ExprId(1), "o")

  private def buildBatch(parts: Seq[Int], ords: Seq[Long]): ColumnarBatch = {
    withResource(new Table.TestBuilder()
        .column(parts.map(Int.box): _*)
        .column(ords.map(Long.box): _*)
        .build()) { tbl =>
      GpuColumnVector.from(tbl, Array[DataType](IntegerType, LongType))
    }
  }

  /**
   * Runs body in a mock task that is completed at the end, so the task completion callbacks of
   * the retry framework close any pending split pieces. All input batches are built before body
   * runs, because the iterator reads its input outside of the retry block and a GPU allocation
   * there would consume the injected OOM. The batches that the iterator did not take are closed
   * at the end.
   */
  private def withInput[T](batches: (Seq[Int], Seq[Long])*)(
      body: Iterator[ColumnarBatch] => T): T = {
    TestUtils.withMockTaskContext(completesTask = true) {
      val built = ArrayBuffer[ColumnarBatch]()
      var taken = 0
      try {
        batches.foreach { case (p, o) => built += buildBatch(p, o) }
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
        built.drop(taken).safeClose()
      }
    }
  }

  private val sorter = new GpuSorter(Seq(partRef, ordRef).map(SortOrder(_, Ascending)),
    Seq(AttributeReference("p", IntegerType)(), AttributeReference("o", LongType)()),
    Map.empty[String, GpuMetric])

  private class Harness(input: Iterator[ColumnarBatch], fn: RankFunctionType,
      partitioned: Boolean = true, budget: Option[Long] = None, limit: Int = 100) {
    val numOutputBatches = new LocalGpuMetric
    val numOutputRows = new LocalGpuMetric
    val passThroughBatches = new LocalGpuMetric
    var sortEvents = 0
    val sortTime = WrappedGpuMetric(new SQLMetric("nsTiming") {
      override def add(v: Long): Unit = sortEvents += 1
    })
    val it = new GpuWindowGroupLimitingIterator(input,
      if (partitioned) Seq(partRef) else Seq.empty,
      Seq(SortOrder(ordRef, Ascending)), fn, limit, numOutputBatches, numOutputRows,
      budget, budget.map(_ => sorter), sortTime, passThroughBatches)
    val out = ArrayBuffer[Long]()
    var batchesSeen = 0

    def drainOne(): Unit = {
      withResource(it.next()) { b =>
        batchesSeen += 1
        withResource(b.column(1).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
          (0 until h.getRowCount.toInt).foreach(i => out += h.getLong(i))
        }
      }
    }

    def drain(): Seq[Long] = {
      while (it.hasNext) {
        drainOne()
      }
      out.toSeq
    }

    def assertMetrics(): Unit = {
      assertResult(batchesSeen)(numOutputBatches.value)
      assertResult(out.length)(numOutputRows.value)
    }
  }

  private def inject(skip: Int): Unit = {
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, skip)
  }

  private def assertSplit(): Unit = {
    assert(RmmSpark.getAndResetNumSplitRetryThrow(taskId) >= 1, "the batch was not split")
  }

  private val b1 = (Seq(1, 1, 1, 2), Seq(1L, 2L, 3L, 1L))
  private val b2 = (Seq(2, 2, 3, 3), Seq(2L, 3L, 1L, 2L))
  // Without PARTITION BY the whole input is one group, sorted by the order column.
  private val u1 = (Seq(1, 1, 1, 1), Seq(1L, 2L, 3L, 4L))
  private val u2 = (Seq(1, 1, 1, 1), Seq(5L, 6L, 7L, 8L))

  private val unsorted = (Seq(2, 1, 1, 1), Seq(9L, 5L, 3L, 1L))
  private val later = (Seq(1, 1, 2, 1), Seq(2L, 1L, 4L, 1L))
  private val largeBudget = Some(1024L * 1024)

  for ((fn, expected) <- Seq(
      (RowNumberFunction, Seq(1L, 1L, 4L, 9L)),
      (RankFunction, Seq(1L, 1L, 1L, 4L, 9L)),
      (DenseRankFunction, Seq(1L, 1L, 1L, 2L, 4L, 9L)))) {
    test(s"Partial $fn merges unsorted batches at the exact byte cap, preserving boundary ties") {
      withInput(unsorted, later) { input =>
        val h = new Harness(input.map { batch =>
          closeOnExcept(batch) { cb =>
            if (!input.hasNext) { assert(SpillFramework.stores.deviceStore.spill(1) > 0) }
            cb
          }
        }, fn, budget = Some(8 * 12L), limit = 2)
        assertResult(expected)(h.drain())
        assertResult(1)(h.batchesSeen)
        h.assertMetrics()
      }
    }
  }

  for ((name, first) <- Seq(("unique keys", (Seq(1, 2, 3, 4), u1._2)),
      ("all ties", (u1._1, Seq.fill(4)(1L))))) {
    test(s"Partial rank flushes $name before passing through unreduced input by identity") {
      withInput(first, unsorted) { input =>
        val batches = input.buffered
        val h = new Harness(batches, RankFunction, budget = Some(1L), limit = 1)
        h.drainOne()
        assertResult(first._2)(h.out.toSeq)
        val last = batches.head
        withResource(h.it.next())(cb => assert(cb eq last))
        assertResult(1L)(h.passThroughBatches.value)
        assertResult(8L)(h.numOutputRows.value)
        assert(!h.it.hasNext)
      }
    }
  }

  test("Partial reduction is cumulative across budget flushes and continues at 90%") {
    val boundary = ((1 to 9) :+ 9, 1L to 10L)
    withInput(boundary, u2, (Seq(1, 2, 3, 4), u1._2), u1) { input =>
      val h = new Harness(input, RowNumberFunction, budget = Some(1L), limit = 1)
      assertResult((1L to 9L) ++ Seq(5L, 1L, 2L, 3L, 4L, 1L))(h.drain())
      assertResult(4)(h.batchesSeen)
      assertResult(0L)(h.passThroughBatches.value)
    }
  }

  test("Partial handles empty input and empty batches between candidates") {
    assert(!new Harness(Iterator.empty, RankFunction, budget = largeBudget).it.hasNext)
    val empty = (Seq.empty[Int], Seq.empty[Long])
    withInput(empty, unsorted, empty, later) { input =>
      val h = new Harness(input, RankFunction, budget = largeBudget, limit = 2)
      assertResult(Seq(1L, 1L, 1L, 4L, 9L))(h.drain())
    }
  }

  test("Partial fills the budget once and carries only below half") {
    // Two updates per sort (order and gather). Include both validity masks after gather.
    val budget = 2 * (16 * 12L + 2 * 64)
    for (k <- Seq(15, 16, 17)) {
      withInput((Seq.fill(13)(u1) :+ u2): _*) { input =>
        val h = new Harness(input, RowNumberFunction, budget = Some(budget), limit = k)
        h.drainOne()
        assertResult(Seq.fill(13)(u1._2).flatten.sorted.take(k))(h.out.toSeq)
        assertResult(k >= 16)(h.it.hasNext)
        assertResult(if (k < 16) 4 else 2)(h.sortEvents)
        assertResult(if (k < 16) k else k + 4)(h.drain().size)
      }
    }
  }

  test("Partial emits a full window before probing a blocking child") {
    withInput((Seq(1, 2, 3, 1, 2), 1L to 5L), u2) { input =>
      var emitted = false
      val gated = input.take(1) ++ { assert(emitted, "premature hasNext"); input }
      val h = new Harness(gated, RowNumberFunction, budget = Some(5 * 12L), limit = 1)
      h.drainOne()
      emitted = true
      assertResult(Seq(1L, 2L, 3L, 5L))(h.drain())
    }
  }

  test("Partial stops carrying when ragged batches add less than the winners") {
    val first = ((0 until 10000).map(_ % 4900), 1L to 10000L)
    val small = (0 until 2600, 10001L to 12600L)
    withInput(first, small, small, small) { input =>
      val h = new Harness(input, RowNumberFunction, budget = Some(122000L), limit = 1)
      h.drainOne()
      assertResult((4900, 4))((h.out.size, h.sortEvents))
      assertResult(7500)(h.drain().size)
    }
  }

  test("Partial flushes carried winners without re-sorting, then reduces oversized input") {
    withInput(u1, (Seq.fill(33)(1), 35L to 3L by -1L)) { input =>
      val h = new Harness(input, RowNumberFunction, budget = Some(384L), limit = 1)
      h.drainOne()
      assertResult(2)(h.sortEvents)
      assertResult(Seq(1L, 3L))(h.drain())
      assertResult(4)(h.sortEvents)
    }
  }

  test("Partial checks the row cap before concatenating a peeked batch") {
    withInput(u1) { input =>
      val huge = Iterator.single(new ColumnarBatch(Array.empty, Int.MaxValue))
      val h = new Harness(input ++ huge, RowNumberFunction, budget = largeBudget, limit = 1)
      h.drainOne()
      assertResult(Seq(1L))(h.out.toSeq)
      assert(h.it.hasNext)
    }
  }

  test("Partial pass-through drains the peek before raw input, even on early termination") {
    val store = SpillFramework.stores.deviceStore
    val before = store.numHandles
    for (stop <- Seq(true, false)) {
      withInput((Seq(1, 2, 3, 4), u1._2), unsorted, later) { input =>
        val h = new Harness(input, RowNumberFunction, budget = Some(60L), limit = 1)
        h.drainOne()
        assertResult(before + 1)(store.numHandles)
        assertResult(0L)(h.passThroughBatches.value)
        if (!stop) {
          assertResult(u1._2 ++ unsorted._2 ++ later._2)(h.drain())
          assertResult(2)(h.sortEvents)
          assertResult(2L)(h.passThroughBatches.value)
          h.assertMetrics()
        }
      }
      assertResult(before)(store.numHandles)
    }
  }

  test("Partial split during concat halves the staged batches") {
    withInput(unsorted, later, u1, u2) { input =>
      val h = new Harness(input, RankFunction, budget = largeBudget)
      inject(0)
      h.drainOne()
      assertResult(8)(h.out.size)
      assertResult((unsorted._2 ++ later._2 ++ u1._2 ++ u2._2).sorted)(h.drain().sorted)
      assertResult(2)(h.batchesSeen)
      assertSplit()
      h.assertMetrics()
    }
  }

  test("Partial task completion releases unconsumed retry pieces after LIMIT") {
    val store = SpillFramework.stores.deviceStore
    val before = store.numHandles
    withInput(unsorted) { input =>
      val h = new Harness(input, DenseRankFunction, budget = largeBudget)
      inject(0)
      h.drainOne()
      assertSplit()
      assert(store.numHandles > before)
    }
    assertResult(before)(store.numHandles)
  }

  for {
    (fnName, fn) <- Seq[(String, RankFunctionType)](
      ("row_number", RowNumberFunction), ("rank", RankFunction),
      ("dense_rank", DenseRankFunction))
    (layout, partitioned, d1, d2) <- Seq(
      ("partitioned", true, b1, b2), ("unpartitioned", false, u1, u2))
  } {
    val name = s"$fnName $layout"

    test(s"baseline: $name no injection, 1 batch") {
      withInput(d1) { input =>
        val h = new Harness(input, fn, partitioned)
        assertResult(d1._2)(h.drain())
        h.assertMetrics()
      }
    }

    test(s"$name split of the only (= last) input batch must not drop rows") {
      withInput(d1) { input =>
        val h = new Harness(input, fn, partitioned)
        inject(0)
        assertResult(d1._2)(h.drain())
        assertSplit()
        assert(h.batchesSeen >= 2, "split pieces were not returned as separate batches")
        h.assertMetrics()
      }
    }

    test(s"$name split of the last of 2 input batches must not drop rows") {
      withInput(d1, d2) { input =>
        val h = new Harness(input, fn, partitioned)
        h.drainOne() // first batch, whole, no injection
        inject(0)
        assertResult(d1._2 ++ d2._2)(h.drain())
        assertSplit()
        h.assertMetrics()
      }
    }

    test(s"control: $name split of the FIRST of 2 input batches is recovered") {
      withInput(d1, d2) { input =>
        val h = new Harness(input, fn, partitioned)
        inject(0)
        assertResult(d1._2 ++ d2._2)(h.drain())
        assertSplit()
        h.assertMetrics()
      }
    }
  }
}
