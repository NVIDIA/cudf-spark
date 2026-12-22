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

import com.nvidia.spark.rapids.RapidsPluginImplicits._
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.BooleanType
import org.apache.spark.sql.vectorized.ColumnarBatch

/** Exercises the actual iterator with CPU-only batches. */
class GpuCoalesceYieldBeforeLookaheadSuite extends AnyFunSuite {
  private case class BatchSpec(rows: Int, bytes: Long)

  private class TestBatch(val spec: BatchSpec) extends ColumnarBatch(Array.empty, spec.rows)

  private def specOf(batch: ColumnarBatch): BatchSpec = batch.asInstanceOf[TestBatch].spec

  private def batches(bytes: Long*): Seq[BatchSpec] =
    bytes.map(size => BatchSpec(rows = 1, bytes = size))

  /**
   * Each input has an independent row count and simulated byte size. A TestBatch stores
   * that size explicitly; no GPU buffers are allocated.
   * The batches helper gives size-only tests one row per input. Row-boundary tests provide
   * explicit row counts instead. This tests batching and lookahead, not GPU memory usage.
   * The upstream hasNext reads and buffers a batch; next transfers that batch to the coalescer.
   * All inputs are available from the start; counters detect unwanted reads.
   */
  private class Fixture(
      inputs: Seq[BatchSpec],
      goal: CoalesceSizeGoal = TargetSize(100),
      enabled: Boolean = true,
      // Simulated cuDF row-count boundary; tests can lower it.
      cudfRowLimit: Int = Int.MaxValue,
      // Optional coalescing row limit; 0 means disabled.
      optionalBatchRowLimit: Int = 0) extends AutoCloseable {
    var inputBatchesRead = 0
    var inputBatchesDelivered = 0
    var upstreamHasNextCalls = 0
    var knownFinalInput: Option[Boolean] = None
    val readyBatchesYieldedMetric = new LocalGpuMetric
    private var deck: Option[ColumnarBatch] = None
    private var batchesToConcat = Vector.empty[ColumnarBatch]
    // Reader-owned buffer, separate from the coalescer's deck.
    private var bufferedInput: Option[ColumnarBatch] = None
    private val input = inputs.iterator
    private def bufferNextInput(): Unit = {
      if (bufferedInput.isEmpty && input.hasNext) {
        bufferedInput = Some(new TestBatch(input.next()))
        inputBatchesRead += 1
      }
    }
    val upstream: Iterator[ColumnarBatch] = new Iterator[ColumnarBatch] {
      override def hasNext: Boolean = {
        upstreamHasNextCalls += 1
        bufferNextInput()
        bufferedInput.nonEmpty
      }
      override def next(): ColumnarBatch = {
        bufferNextInput()
        val batch = bufferedInput.getOrElse(
          throw new NoSuchElementException("No more input batches"))
        bufferedInput = None
        inputBatchesDelivered += 1
        batch
      }
    }
    val iterator: AbstractGpuCoalesceIterator = new AbstractGpuCoalesceIterator(
        upstream, goal, NoopMetric, NoopMetric, NoopMetric, NoopMetric,
        NoopMetric, NoopMetric, NoopMetric, "test",
        yieldBeforeLookahead = enabled, readyBatchesYielded = readyBatchesYieldedMetric) {
      override protected val supportsRetryIterator = false
      override protected val filteringModeRowsThreshold: Int = cudfRowLimit
      override def hasOnDeck: Boolean = deck.nonEmpty
      override def saveOnDeck(batch: ColumnarBatch): Unit = {
        assert(deck.isEmpty)
        deck = Some(batch)
      }
      override def clearOnDeck(): Unit = { deck.foreach(_.safeClose()); deck = None }
      override def popOnDeck(): ColumnarBatch = {
        val batch = deck.get
        deck = None
        batch
      }
      override def initNewBatch(batch: ColumnarBatch): Unit = {
        batchRowLimit = optionalBatchRowLimit
      }
      override def addBatchToConcat(batch: ColumnarBatch): Unit = {
        batchesToConcat :+= batch
      }
      override def hasAnyToConcat: Boolean = batchesToConcat.nonEmpty
      override def getBatchDataSize(batch: ColumnarBatch): Long = specOf(batch).bytes
      override def concatAllAndPutOnGPU(): ColumnarBatch = {
        val result = new TestBatch(BatchSpec(
          rows = batchesToConcat.map(_.numRows()).sum,
          bytes = batchesToConcat.map(getBatchDataSize).sum))
        cleanupConcatIsDone()
        result
      }
      override def getCoalesceRetryIterator: Iterator[ColumnarBatch] =
        throw new UnsupportedOperationException
      override def cleanupConcatIsDone(): Unit = {
        batchesToConcat.safeClose()
        batchesToConcat = Vector.empty
      }
      override protected def populateCandidateBatches(): Boolean = {
        val known = super.populateCandidateBatches()
        knownFinalInput = Some(known)
        known
      }
    }
    def nextOutputSpec(): BatchSpec = {
      assert(iterator.hasNext)
      Arm.withResource(iterator.next())(specOf)
    }
    override def close(): Unit = {
      val heldBatches = bufferedInput.toSeq ++ deck.toSeq ++ batchesToConcat
      bufferedInput = None
      deck = None
      batchesToConcat = Vector.empty
      heldBatches.safeClose()
    }
  }

  private def requiredGoals: Seq[CoalesceSizeGoal] = Seq(
    RequireSingleBatch, RequireSingleBatchWithFilter(GpuLiteral(true, BooleanType)))

  test("The feature is disabled by default.") {
    val entry = RapidsConf.COALESCE_BATCHES_YIELD_BEFORE_LOOKAHEAD
    val conf = new SQLConf
    assert(!entry.get(conf))
  }

  test("Once the current output batch is big enough, return it without asking " +
      "the upstream reader for more input.") {
    val inputs = batches(100, 40)
    Seq(false, true).foreach { enabled =>
      withClue(s"yieldBeforeLookahead=$enabled: ") {
        Arm.withResource(new Fixture(inputs, enabled = enabled)) { f =>
          assert(f.iterator.hasNext)
          val before = f.upstreamHasNextCalls
          assert(f.nextOutputSpec() == BatchSpec(rows = 1, bytes = 100))
          val expectedReads = if (enabled) 1 else 2
          assert(f.inputBatchesRead == expectedReads && f.inputBatchesDelivered == expectedReads)
          assert(f.upstreamHasNextCalls == before + (if (enabled) 0 else 1))
          assert(f.readyBatchesYieldedMetric.value == (if (enabled) 1 else 0))
          assert(f.nextOutputSpec() == BatchSpec(rows = 1, bytes = 40) && !f.iterator.hasNext)
          assert(f.inputBatchesRead == 2 && f.inputBatchesDelivered == 2)
        }
      }
    }
  }

  test("Report the ready final batch as known last when disabled, but leave it unknown " +
      "when enabled.") {
    val inputs = Seq(BatchSpec(rows = 10, bytes = 100), BatchSpec(rows = 5, bytes = 100))
    // The row boundary stops the collection loop, leaving only the trailing finality probe.
    Seq(false, true).foreach { enabled =>
      withClue(s"yieldBeforeLookahead=$enabled: ") {
        Arm.withResource(new Fixture(inputs, enabled = enabled, cudfRowLimit = 10)) { f =>
          assert(f.nextOutputSpec() == inputs.head)
          val expectedReads = if (enabled) 1 else 2
          assert(f.upstreamHasNextCalls == expectedReads && f.inputBatchesRead == expectedReads &&
              f.inputBatchesDelivered == 1)
          assert(f.knownFinalInput.contains(false))
          assert(f.readyBatchesYieldedMetric.value == (if (enabled) 1 else 0))
          val beforeFinalBatch = f.upstreamHasNextCalls
          assert(f.nextOutputSpec() == inputs.last)
          assert(f.knownFinalInput.contains(!enabled))
          if (enabled) {
            // Reading B needs one probe; yielding B must not add an EOF probe.
            assert(f.upstreamHasNextCalls == beforeFinalBatch + 1)
          }
          assert(!f.iterator.hasNext)
          assert(f.inputBatchesRead == 2 && f.inputBatchesDelivered == 2)
        }
      }
    }
  }

  private case class Step(out: BatchSpec, knownLast: Boolean, read: Int)
  private def oneRow(bytes: Long): BatchSpec = BatchSpec(rows = 1, bytes = bytes)

  Seq(
    ("a saved batch over the target returns without a read", batches(30, 120, 40), 1,
      Seq(Step(oneRow(30), false, 2), Step(oneRow(120), false, 2), Step(oneRow(40), true, 3))),
    ("inputs that fit combine and the next waits on deck", batches(30, 40, 50), 0,
      Seq(Step(BatchSpec(rows = 2, bytes = 70), false, 3), Step(oneRow(50), true, 3))),
    ("inputs that sum to the target return without a read", batches(30, 70, 20), 1,
      Seq(Step(BatchSpec(rows = 2, bytes = 100), false, 2), Step(oneRow(20), true, 3))),
    ("an input over the target returns unchanged", batches(120, 40), 1,
      Seq(Step(oneRow(120), false, 1), Step(oneRow(40), true, 2))),
    ("a ready last batch is not known to be last", batches(120), 1,
      Seq(Step(oneRow(120), false, 1))),
    ("a last batch below the target is known to be last", batches(20), 0,
      Seq(Step(oneRow(20), true, 1))),
    ("empty input produces no output", Seq.empty, 0, Seq.empty),
    ("zero-row inputs are skipped",
      Seq(BatchSpec(0, 500), oneRow(120), BatchSpec(0, 500), oneRow(60)), 1,
      Seq(Step(oneRow(120), false, 2), Step(oneRow(60), true, 4))),
    ("rows do not make a batch ready", Seq(BatchSpec(120, 20), BatchSpec(80, 30)), 0,
      Seq(Step(BatchSpec(rows = 200, bytes = 50), true, 2))),
    ("zero-byte inputs keep their rows", Seq(BatchSpec(20, 0), BatchSpec(30, 0)), 0,
      Seq(Step(BatchSpec(rows = 50, bytes = 0), true, 2)))
  ).foreach { case (name, inputs, yields, steps) =>
    test(name) {
      Arm.withResource(new Fixture(inputs)) { f =>
        steps.foreach { step =>
          withClue(s"$step: ") {
            assert(f.nextOutputSpec() == step.out)
            assert(f.knownFinalInput.contains(step.knownLast))
            assert(f.inputBatchesRead == step.read)
          }
        }
        assert(!f.iterator.hasNext)
        assert(f.readyBatchesYieldedMetric.value == yields)
      }
    }
  }

  test("When a single output batch is required, reject leftover input whether it is " +
      "unread or already saved on deck.") {
    requiredGoals.foreach { goal =>
      val inputs = Seq(BatchSpec(rows = 100, bytes = 1), BatchSpec(rows = 40, bytes = 1))
      Arm.withResource(new Fixture(inputs, goal, cudfRowLimit = 100)) { f =>
        assert(f.iterator.hasNext)
        val before = f.upstreamHasNextCalls
        intercept[IllegalStateException] { f.nextOutputSpec() }
        assert(f.upstreamHasNextCalls == before + 1 && f.inputBatchesRead == 2 &&
            f.inputBatchesDelivered == 1)
        assert(f.readyBatchesYieldedMetric.value == 0 && f.knownFinalInput.isEmpty)
      }
      val onDeckInputs = Seq(BatchSpec(rows = 40, bytes = 1), BatchSpec(rows = 30, bytes = 1))
      Arm.withResource(new Fixture(onDeckInputs, goal, optionalBatchRowLimit = 50)) { f =>
        intercept[IllegalStateException] { f.nextOutputSpec() }
        assert(f.upstreamHasNextCalls == 2 && f.inputBatchesDelivered == 2)
        assert(f.readyBatchesYieldedMetric.value == 0)
      }
    }
  }
}
