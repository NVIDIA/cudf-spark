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

import java.util.concurrent.atomic.AtomicBoolean

import scala.collection.mutable

import ai.rapids.cudf.{ColumnVector, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits.AutoCloseableProducingSeq
import com.nvidia.spark.rapids.jni.{GpuRetryOOM, GpuSplitAndRetryOOM, RmmSpark}
import com.nvidia.spark.rapids.shims.ShimUnaryExpression
import com.nvidia.spark.rapids.spill.SpillFramework

import org.apache.spark.sql.catalyst.expressions.{AttributeReference, Expression, ExprId}
import org.apache.spark.sql.catalyst.expressions.aggregate.Partial
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuAnd, GpuGreaterThan, GpuGreaterThanOrEqual}
import org.apache.spark.sql.rapids.catalyst.expressions.{GpuExpressionRetryable, GpuRand}
import org.apache.spark.sql.types.{BooleanType, DataType, DoubleType, IntegerType, LongType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class NonDeterministicRetrySuite extends RmmSparkRetrySuiteBase {
  private val NUM_ROWS = 500
  private val RAND_SEED = 10
  private val UUID_SEED = 10L
  private val batchAttrs = Seq(AttributeReference("int", IntegerType)(ExprId(10)))

  private def buildBatch(ints: Seq[Int] = 0 until NUM_ROWS): ColumnarBatch = {
    new ColumnarBatch(
      Array(GpuColumnVector.from(ColumnVector.fromInts(ints: _*), IntegerType)), ints.length)
  }

  private def newGpuRand(ctxCheck: Boolean=false) =
    GpuRand(GpuLiteral(RAND_SEED, IntegerType), ctxCheck)

  private def newGpuUuid() =
    GpuUuid(UUID_SEED, doContextCheck = true)

  override def beforeEach(): Unit = {
    super.beforeEach()
    RmmSpark.getAndResetNumRetryThrow(/*taskId*/ 1)
    RmmSpark.getAndResetNumSplitRetryThrow(/*taskId*/ 1)
  }

  override def afterEach(): Unit = {
    RmmSpark.getAndResetNumRetryThrow(/*taskId*/ 1)
    RmmSpark.getAndResetNumSplitRetryThrow(/*taskId*/ 1)
    super.afterEach()
  }

  test("GPU rand outputs the same sequence with checkpoint and restore") {
    val gpuRand = newGpuRand()
    withResource(buildBatch()) { inputCB =>
      // checkpoint the state
      gpuRand.checkpoint()
      val randHCol1 = withResource(gpuRand.columnarEval(inputCB)) { randCol1 =>
        randCol1.copyToHost()
      }
      withResource(randHCol1) { _ =>
        assert(randHCol1.getRowCount.toInt == NUM_ROWS)
        // Restore the state, and generate data again
        gpuRand.restore()
        val randHCol2 = withResource(gpuRand.columnarEval(inputCB)) { randCol2 =>
          randCol2.copyToHost()
        }
        withResource(randHCol2) { _ =>
          // check the two random columns are equal.
          assert(randHCol1.getRowCount == randHCol2.getRowCount)
          (0 until randHCol1.getRowCount.toInt).foreach { pos =>
            assert(randHCol1.getDouble(pos) == randHCol2.getDouble(pos))
          }
        }
      }
    }
  }

  test("GPU rand stream is independent of input batch boundaries and restores") {
    def evaluate(partition: Int, sizes: Seq[Int], restore: Boolean): Seq[Double] = {
      val random = newGpuRand(ctxCheck = true)
      random.initialize(partition)
      sizes.flatMap { size =>
        withResource(buildBatch(0 until size)) { batch =>
          random.checkpoint()
          if (restore) {
            withResource(random.columnarEval(batch)) { _ => () }
            random.restore()
          }
          withResource(random.columnarEval(batch)) { column =>
            withResource(column.copyToHost()) { host =>
              (0 until size).map(host.getDouble)
            }
          }
        }
      }
    }
    // Exercise partition zero and a nonzero partition to check partition-dependent seeding.
    val partitions = Seq(0, 3)
    // Include empty and single-row batches, plus uneven batches totaling NUM_ROWS (500).
    // The exact uneven sizes are arbitrary; they change the boundaries without changing rows.
    val unevenBatchSizes = Seq(0, 1, 17, 0, 233, 249)
    val singleRowBatchSizes = Seq.fill(NUM_ROWS)(1)
    partitions.foreach { partition =>
      val expected = evaluate(partition, Seq(NUM_ROWS), restore = false)
      Seq(unevenBatchSizes, singleRowBatchSizes).foreach { sizes =>
        assert(sizes.sum == NUM_ROWS)
        assert(evaluate(partition, sizes, restore = false) === expected)
        assert(evaluate(partition, sizes, restore = true) === expected)
      }
    }
    assert(evaluate(0, Seq(NUM_ROWS), restore = false) !==
      evaluate(3, Seq(NUM_ROWS), restore = false))
  }

  test("GPU project retry with GPU rand") {
    def projectRand(): Seq[GpuExpression] = Seq(GpuAlias(newGpuRand(), "rand")())

    Seq(true, false).foreach { useTieredProject =>
      val conf = new SQLConf()
      conf.setConfString(RapidsConf.ENABLE_TIERED_PROJECT.key, useTieredProject.toString)
      // expression should be retryable
      val boundProjectRand = GpuBindReferences.bindGpuReferencesTiered(projectRand(),
        batchAttrs, conf, Map.empty)
      assert(boundProjectRand.areAllRetryable)
      // project with and without retry
      val batches = Seq(true, false).safeMap { forceRetry =>
        val boundProjectList = GpuBindReferences.bindGpuReferencesTiered(
          projectRand() ++ batchAttrs, batchAttrs, conf, Map.empty)
        assert(boundProjectList.areAllRetryable)

        val sb = closeOnExcept(buildBatch()) { cb =>
          SpillableColumnarBatch(cb, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
        }
        closeOnExcept(sb) { _ =>
          if (forceRetry) {
            RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
              RmmSpark.OomInjectionType.GPU.ordinal, 0)
          }
        }
        boundProjectList.projectAndCloseWithRetrySingleBatch(sb)
      }
      // check the random columns
      val randCols = withResource(batches) { case Seq(retriedBatch, batch) =>
        assert(retriedBatch.numRows() == batch.numRows())
        assert(retriedBatch.numCols() == batch.numCols())
        batches.safeMap(_.column(0).asInstanceOf[GpuColumnVector].copyToHost())
      }
      withResource(randCols) { case Seq(retriedRand, rand) =>
        (0 until rand.getRowCount.toInt).foreach { pos =>
          assert(retriedRand.getDouble(pos) == rand.getDouble(pos))
        }
      }
    }
  }

  test("GPU filter retry with GPU rand") {
    def filterRand(): Seq[GpuExpression] = Seq(
      GpuGreaterThan(
        newGpuRand(),
        GpuLiteral.create(0.1d, DoubleType)))

    Seq(true, false).foreach { useTieredProject =>
      val conf = new SQLConf()
      conf.setConfString(RapidsConf.ENABLE_TIERED_PROJECT.key, useTieredProject.toString)
      // filter with and without retry
      val tables = Seq(true, false).safeMap { forceRetry =>
        val boundCondition = GpuBindReferences.bindGpuReferencesTiered(filterRand(),
          batchAttrs, conf, Map.empty)
        assert(boundCondition.areAllRetryable)

        val cb = buildBatch()
        if (forceRetry) {
          RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
            RmmSpark.OomInjectionType.GPU.ordinal, 0)
        }
        val batchSeq = GpuFilter.filterAndClose(cb, boundCondition,
          NoopMetric, NoopMetric, NoopMetric).toSeq
        withResource(batchSeq) { _ =>
          val tables = batchSeq.safeMap(GpuColumnVector.from)
          if (tables.size == 1) {
            tables.head
          } else {
            withResource(tables) { _ =>
              assert(tables.size > 1)
              Table.concatenate(tables: _*)
            }
          }
        }
      }

      // check the outputs
      val cols = withResource(tables) { case Seq(retriedTable, table) =>
        assert(retriedTable.getRowCount == table.getRowCount)
        assert(retriedTable.getNumberOfColumns == table.getNumberOfColumns)
        tables.safeMap(_.getColumn(0).copyToHost())
      }
      withResource(cols) { case Seq(retriedInts, ints) =>
        (0 until ints.getRowCount.toInt).foreach { pos =>
          assert(retriedInts.getInt(pos) == ints.getInt(pos))
        }
      }
    }
  }

  test("GPU project with GPU rand for context check enabled") {
    // We dont check the output correctness, so it is ok to reuse the bound expressions.
    val boundCheckExprs = GpuBindReferences.bindGpuReferences(
      Seq(GpuAlias(newGpuRand(true), "rand")()),
      batchAttrs, Map.empty)

    // 1) Context check + no-retry + no checkpoint-restore
    assertThrows[IllegalStateException] {
      GpuProjectExec.projectAndClose(buildBatch(), boundCheckExprs, NoopMetric)
    }

    // 2) Context check + retry + no checkpoint-restore
    assertThrows[IllegalStateException] {
      RmmRapidsRetryIterator.withRetryNoSplit(buildBatch()) { cb =>
        GpuProjectExec.project(cb, boundCheckExprs)
      }
    }

    // 3) Context check + retry + checkpoint-restore
    //    This is the expected usage for the GPU Rand.
    Seq(true, false).foreach { forceOOM =>
      val scb = SpillableColumnarBatch(buildBatch(), SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
      if (forceOOM) { // make a retrying really happen during the projection
        RmmSpark.forceRetryOOM(
          RmmSpark.getCurrentThreadId, 1, RmmSpark.OomInjectionType.GPU.ordinal, 0)
      }
      GpuProjectExec.projectAndCloseWithRetrySingleBatch(scb, boundCheckExprs).close()
    }
  }

  test("GPU project with GPU rand for context check disabled") {
    // We dont check the output correctness, so it is ok to reuse the bound expressions.
    val boundExprs = GpuBindReferences.bindGpuReferences(
      Seq(GpuAlias(newGpuRand(false), "rand")()),
      batchAttrs, Map.empty)

    // 1) No context check + no retry + no checkpoint-restore
    //    It works but not the expected usage for the GPU Rand
    GpuProjectExec.projectAndClose(buildBatch(), boundExprs, NoopMetric).close()

    // 2) No context check + retry (no real retrying) + no checkpoint-restore
    //    It works but not the expected usage for the GPU Rand
    RmmRapidsRetryIterator.withRetryNoSplit(buildBatch()) { cb =>
      GpuProjectExec.project(cb, boundExprs)
    }.close()

    // 3) No context check + retry (A retrying happens) + no checkpoint-restore
    assertThrows[IllegalStateException] {
      val cb = buildBatch()
      // Make a retrying really happen
      RmmSpark.forceRetryOOM(
        RmmSpark.getCurrentThreadId, 1, RmmSpark.OomInjectionType.GPU.ordinal, 0)
      RmmRapidsRetryIterator.withRetryNoSplit(cb)(GpuProjectExec.project(_, boundExprs))
    }

    // 4) No context check + retry + checkpoint-restore
    //    This is the expected usage for the GPU Rand
    Seq(true, false).foreach { forceOOM =>
      val scb = SpillableColumnarBatch(buildBatch(), SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
      if (forceOOM) { // make a retrying really happen during the projection
        RmmSpark.forceRetryOOM(
          RmmSpark.getCurrentThreadId, 1, RmmSpark.OomInjectionType.GPU.ordinal, 0)
      }
      GpuProjectExec.projectAndCloseWithRetrySingleBatch(scb, boundExprs).close()
    }
  }

  test("GPU filter split retry checkpoints each attempt") {
    // A split that succeeded is committed; a later split's retry must restore only its own
    // attempt. The condition counts the rows it evaluated the way a metric expression does,
    // then throws a split OOM on the whole batch and a retry OOM on the second half's first
    // try, so each failed attempt has rows for the restore to take back, and the count must
    // end at the number of rows. The context check proves every evaluation sits inside a
    // checkpoint.
    val failures = mutable.Queue[Option[Throwable]](
      Some(new GpuSplitAndRetryOOM("test: split the batch")),
      None,
      Some(new GpuRetryOOM("test: retry the second half")))
    val condition = GpuCountingRetryableCondition(GpuLiteral(true, BooleanType), failures)
    val boundCondition = GpuBindReferences.bindGpuReferencesTiered(Seq(condition),
      batchAttrs, new SQLConf(), Map.empty)
    assert(boundCondition.areAllRetryable)

    val rows = withResource(GpuFilter.filterAndClose(buildBatch(), boundCondition,
        NoopMetric, NoopMetric, NoopMetric).toSeq) { batches =>
      batches.map(_.numRows()).sum
    }
    assert(rows == NUM_ROWS)
    assert(condition.committedRows == NUM_ROWS,
      s"a restore took back rows of a committed split: ${condition.committedRows} counted")
    assert(condition.checkpoints == 4, s"one checkpoint per attempt: ${condition.checkpoints}")
  }

  test("GPU uuid stream is independent of input batch boundaries and restores") {
    def evaluate(partition: Int, sizes: Seq[Int], restore: Boolean): Seq[String] = {
      val uuidExpr = newGpuUuid()
      uuidExpr.initialize(partition)
      sizes.flatMap { size =>
        withResource(buildBatch(0 until size)) { batch =>
          uuidExpr.checkpoint()
          if (restore) {
            withResource(uuidExpr.columnarEval(batch)) { _ => () }
            uuidExpr.restore()
          }
          withResource(uuidExpr.columnarEval(batch)) { column =>
            withResource(column.copyToHost()) { host =>
              (0 until size).map(pos => host.getUTF8String(pos).toString)
            }
          }
        }
      }
    }
    Seq(0, 3).foreach { partition =>
      val expected = evaluate(partition, Seq(NUM_ROWS), restore = false)
      Seq(Seq(0, 1, 17, 0, 233, 249), Seq.fill(NUM_ROWS)(1)).foreach { sizes =>
        assert(evaluate(partition, sizes, restore = false) === expected)
        assert(evaluate(partition, sizes, restore = true) === expected)
      }
    }
    assert(evaluate(0, Seq(NUM_ROWS), restore = false) !==
      evaluate(3, Seq(NUM_ROWS), restore = false))
  }

  test("GPU project and filter retry with GPU uuid") {
    val boundCheck = GpuBindReferences.bindGpuReferences(
      Seq(GpuAlias(newGpuUuid(), "uuid")()), batchAttrs, Map.empty)
    assertThrows[IllegalStateException] {
      GpuProjectExec.projectAndClose(buildBatch(), boundCheck, NoopMetric)
    }

    Seq(true, false).foreach { useTiered =>
      val conf = new SQLConf()
      conf.setConfString(RapidsConf.ENABLE_TIERED_PROJECT.key, useTiered.toString)

      val projUuids = Seq(true, false).map { forceRetry =>
        val proj = GpuBindReferences.bindGpuReferencesTiered(
          Seq(
            GpuAlias(newGpuUuid(), "uuid")(),
            GpuAlias(GpuGreaterThan(batchAttrs.head, GpuLiteral(0, IntegerType)), "gt")()) ++
            batchAttrs,
          batchAttrs, conf, Map.empty)
        assert(proj.areAllRetryable)
        val sb = closeOnExcept(buildBatch()) { cb =>
          SpillableColumnarBatch(cb, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
        }
        closeOnExcept(sb) { _ =>
          if (forceRetry) {
            RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
              RmmSpark.OomInjectionType.GPU.ordinal, 2)
          }
        }
        withResource(proj.projectAndCloseWithRetrySingleBatch(sb)) { cb =>
          if (forceRetry) {
            assert(RmmSpark.getAndResetNumRetryThrow(/*taskId*/ 1) > 0)
          }
          withResource(cb.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
            (0 until h.getRowCount.toInt).map(i => h.getUTF8String(i).toString)
          }
        }
      }
      assert(projUuids.head === projUuids(1))

      val filterInts = Seq(true, false).map { forceSplit =>
        val cond = GpuBindReferences.bindGpuReferencesTiered(
          Seq(GpuGreaterThan(newGpuUuid(), GpuLiteral.create("2", StringType))),
          batchAttrs, conf, Map.empty)
        assert(cond.areAllRetryable)
        val cb = closeOnExcept(buildBatch()) { batch =>
          if (forceSplit) {
            RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
              RmmSpark.OomInjectionType.GPU.ordinal, 2)
          }
          batch
        }
        withResource(GpuFilter.filterAndClose(
            cb, cond, NoopMetric, NoopMetric, NoopMetric).toVector) { batches =>
          if (forceSplit) {
            assert(batches.size > 1)
          }
          batches.flatMap { b =>
            withResource(b.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
              (0 until h.getRowCount.toInt).map(h.getInt)
            }
          }
        }
      }
      assert(filterInts.head === filterInts(1))
    }
  }

  test("mixed projection restores retryables on retry OOM during non-retryable readback") {
    val outputs = Seq(true, false).map { injectFailure =>
      val trigger = GpuSpillAndInjectOnReadback(
        batchAttrs.head, new AtomicBoolean(injectFailure))
      val exprs = GpuBindReferences.bindGpuReferences(
        Seq(
          GpuAlias(newGpuUuid(), "uuid")(),
          GpuAlias(trigger, "passthrough")(),
          GpuAlias(GpuMonotonicallyIncreasingID(), "mono")()),
        batchAttrs, Map.empty)
      assert(!exprs.forall(_.retryable))
      val sb = closeOnExcept(buildBatch()) { cb =>
        SpillableColumnarBatch(cb, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
      }
      withResource(GpuProjectExec.projectAndCloseWithRetrySingleBatch(sb, exprs)) { cb =>
        val uuids = withResource(cb.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
          (0 until h.getRowCount.toInt).map(i => h.getUTF8String(i).toString)
        }
        val monos = withResource(cb.column(2).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
          (0 until h.getRowCount.toInt).map(h.getLong)
        }
        (uuids, monos)
      }
    }
    assert(outputs.head === outputs(1))
    assert(RmmSpark.getAndResetNumRetryThrow(/*taskId*/ 1) > 0)
  }

  test("GPU project and filter allow retryables inside non-retryable expressions with context " +
      "check") {
    def mixedExpr(): GpuExpression = GpuAnd(
      GpuGreaterThan(newGpuUuid(), GpuLiteral.create("0", StringType)),
      GpuGreaterThanOrEqual(GpuMonotonicallyIncreasingID(), GpuLiteral.create(0L, LongType)))

    Seq(true, false).foreach { useTiered =>
      val conf = new SQLConf()
      conf.setConfString(RapidsConf.ENABLE_TIERED_PROJECT.key, useTiered.toString)

      val proj = GpuBindReferences.bindGpuReferencesTiered(
        Seq(GpuAlias(mixedExpr(), "m")()), batchAttrs, conf, Map.empty)
      assert(!proj.areAllRetryable)
      val sb = closeOnExcept(buildBatch()) { cb =>
        SpillableColumnarBatch(cb, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
      }
      withResource(proj.projectAndCloseWithRetrySingleBatch(sb)) { cb =>
        assert(cb.numRows() == NUM_ROWS)
      }

      val retryProj = GpuBindReferences.bindGpuReferencesTiered(
        Seq(GpuAlias(mixedExpr(), "m")()), batchAttrs, conf, Map.empty)
      RetryStateTracker.setCurThreadRetrying(true)
      try {
        val sbRetry = closeOnExcept(buildBatch()) { cb =>
          SpillableColumnarBatch(cb, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
        }
        val ex = intercept[IllegalStateException] {
          retryProj.projectAndCloseWithRetrySingleBatch(sbRetry)
        }
        assert(ex.getMessage.contains("only inside a checkpoint-restore context"))
      } finally {
        RetryStateTracker.clearCurThreadRetrying()
      }

      val cond = GpuBindReferences.bindGpuReferencesTiered(
        Seq(mixedExpr()), batchAttrs, conf, Map.empty)
      assert(!cond.areAllRetryable)
      withResource(GpuFilter.filterAndClose(
          buildBatch(), cond, NoopMetric, NoopMetric, NoopMetric).toVector) { batches =>
        assert(batches.map(_.numRows()).sum > 0)
      }

      val retryCond = GpuBindReferences.bindGpuReferencesTiered(
        Seq(mixedExpr()), batchAttrs, conf, Map.empty)
      RetryStateTracker.setCurThreadRetrying(true)
      try {
        val ex = intercept[IllegalStateException] {
          GpuFilter.filterAndClose(
            buildBatch(), retryCond, NoopMetric, NoopMetric, NoopMetric).toVector
        }
        assert(ex.getMessage.contains("only inside a checkpoint-restore context"))
      } finally {
        RetryStateTracker.clearCurThreadRetrying()
      }
    }
  }

  test("withNoRetryContext restores context depth across nested calls and throws") {
    val uuid = newGpuUuid()
    withResource(buildBatch()) { cb =>
      val beforeEx = intercept[IllegalStateException] {
        uuid.columnarEval(cb)
      }
      assert(beforeEx.getMessage.contains("outside of a checkpoint-restore context"))
      val outerErr = intercept[RuntimeException] {
        GpuExpressionRetryable.withNoRetryContext(Seq(uuid)) {
          withResource(uuid.columnarEval(cb)) { col =>
            assert(col.getRowCount == NUM_ROWS)
          }
          val innerErr = intercept[RuntimeException] {
            GpuExpressionRetryable.withNoRetryContext(Seq(uuid)) {
              withResource(uuid.columnarEval(cb)) { col =>
                assert(col.getRowCount == NUM_ROWS)
              }
              throw new RuntimeException("inner failure")
            }
          }
          assert(innerErr.getMessage == "inner failure")
          // Outer no-retry context (depth 1) must still be active after inner exits
          withResource(uuid.columnarEval(cb)) { col =>
            assert(col.getRowCount == NUM_ROWS)
          }
          throw new RuntimeException("outer failure")
        }
      }
      assert(outerErr.getMessage == "outer failure")
      val afterEx = intercept[IllegalStateException] {
        uuid.columnarEval(cb)
      }
      assert(afterEx.getMessage.contains("outside of a checkpoint-restore context"))
    }
  }

  test("GpuUuid seed, checkpoint, restore, and re-initialization contracts") {
    Seq(false, true).foreach { ctxCheck =>
      val u = GpuUuid(42L, doContextCheck = ctxCheck)
      assert(u.seedExpression == GpuLiteral(42L, LongType))
      assert(u.withNewSeed(99L) == GpuUuid(99L, doContextCheck = ctxCheck))
      assert(u.withShiftedSeed(5L) == GpuUuid(47L, doContextCheck = ctxCheck))
      val maxUuid = GpuUuid(Long.MaxValue, doContextCheck = ctxCheck)
      assert(maxUuid.withShiftedSeed(1L) == GpuUuid(Long.MinValue, doContextCheck = ctxCheck))
    }

    val u = newGpuUuid()
    assertThrows[AssertionError] {
      u.restore()
    }

    u.initialize(0)
    u.checkpoint()
    withResource(buildBatch(0 until 8)) { cb =>
      withResource(u.columnarEval(cb))(_ => ())
      u.initialize(1)
      assertThrows[AssertionError] {
        u.restore()
      }
      u.checkpoint()
      val afterReinit = withResource(u.columnarEval(cb)) { col =>
        withResource(col.copyToHost()) { h =>
          (0 until h.getRowCount.toInt).map(i => h.getUTF8String(i).toString)
        }
      }
      val fresh = newGpuUuid()
      fresh.initialize(1)
      fresh.checkpoint()
      val expected = withResource(fresh.columnarEval(cb)) { col =>
        withResource(col.copyToHost()) { h =>
          (0 until h.getRowCount.toInt).map(i => h.getUTF8String(i).toString)
        }
      }
      assert(afterReinit === expected)
    }
  }

  test("DynamicGpuPartialAggregateIterator heuristic checkpoints and restores retryable grouping") {
    val numRows = 64
    val longAttrs = Seq(AttributeReference("id", LongType)(ExprId(11)))
    def buildLongBatch(): ColumnarBatch = {
      new ColumnarBatch(
        Array(GpuColumnVector.from(ColumnVector.fromLongs((0L until numRows): _*), LongType)),
        numRows)
    }
    val conf = new SQLConf()
    val outputs = Seq(false, true).map { injectOom =>
      val heuristicTime = new LocalGpuMetric
      val singlePassTasks = new LocalGpuMetric
      val aggMetrics = GpuHashAggregateMetrics(
        NoopMetric, NoopMetric, NoopMetric, NoopMetric, NoopMetric, NoopMetric,
        NoopMetric, NoopMetric, NoopMetric, NoopMetric, NoopMetric,
        singlePassTasks, heuristicTime)
      val groupExpr = GpuAlias(newGpuUuid(), "u")()
      val groupingExprs = Seq(groupExpr)
      val boundGroupExprs = GpuBindReferences.bindGpuReferencesTiered(
        groupingExprs, longAttrs, conf, Map.empty)
      boundGroupExprs.initializeNondeterministic(0)
      val modeInfo = AggregateModeInfo(Seq(Partial))
      val postBound = GpuAggFinalPassIterator.setupReferences(
        groupingExprs, Seq.empty, Seq.empty, Seq(groupExpr.toAttribute), modeInfo, Map.empty)
      postBound.initializeNondeterministic(0)
      val inputBatch = closeOnExcept(buildLongBatch()) { batch =>
        if (injectOom) {
          RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
            RmmSpark.OomInjectionType.GPU.ordinal, 2)
        }
        batch
      }
      val iter = new DynamicGpuPartialAggregateIterator(
        cbIter = Seq(inputBatch).iterator,
        inputAttrs = longAttrs,
        groupingExprs = groupingExprs,
        boundGroupExprs = boundGroupExprs,
        aggregateExprs = Seq.empty,
        aggregateAttrs = Seq.empty,
        resultExprs = Seq(groupExpr.toAttribute),
        modeInfo = modeInfo,
        estimatedPreGrowth = 0.0,
        alreadySorted = false,
        ordering = Seq.empty,
        postBoundReferences = postBound,
        configuredTargetBatchSize = 1024 * 1024,
        metrics = aggMetrics,
        conf = conf,
        forceSinglePassAgg = false,
        allowSinglePassAgg = true,
        allowNonFullyAggregatedOutput = false,
        skipAggPassReductionRatio = 0.0,
        allMetrics = Map.empty,
        partIndex = 0)
      val uuids = iter.flatMap { cb =>
        withResource(cb) { batch =>
          withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
            (0 until h.getRowCount.toInt).map(i => h.getUTF8String(i).toString)
          }
        }
      }.toSet
      assert(heuristicTime.value > 0L)
      assert(singlePassTasks.value == 0L)
      if (injectOom) {
        assert(RmmSpark.getAndResetNumRetryThrow(/*taskId*/ 1) > 0)
      }
      uuids
    }
    val expected = {
      val fresh = newGpuUuid()
      fresh.initialize(0)
      fresh.checkpoint()
      withResource(buildLongBatch()) { cb =>
        withResource(fresh.columnarEval(cb)) { col =>
          withResource(col.copyToHost()) { h =>
            (0 until h.getRowCount.toInt).map(i => h.getUTF8String(i).toString).toSet
          }
        }
      }
    }
    assert(outputs.head === expected)
    assert(outputs(1) === expected)
  }
}

/**
 * A retryable condition for the tests above: always true, counts the rows it evaluated like a
 * metric expression (the pending rows of a failed attempt are taken back on restore), and
 * throws the queued failure, if any, after counting, so the failed attempt has pending rows.
 */
case class GpuCountingRetryableCondition(
    child: Expression,
    failures: mutable.Queue[Option[Throwable]])
  extends ShimUnaryExpression with GpuExpressionRetryable {

  override def dataType: DataType = BooleanType
  override def nullable: Boolean = false
  override lazy val deterministic: Boolean = false
  override val selfNonDeterministic: Boolean = true
  override def doContextCheck(): Boolean = true

  var committedRows: Long = 0L
  var checkpoints: Int = 0
  private var pendingRows: Long = 0L

  override def doCheckpoint(): Unit = {
    checkpoints += 1
    pendingRows = 0L
  }

  override def doRestore(): Unit = {
    committedRows -= pendingRows
    pendingRows = 0L
  }

  override def doColumnarEval(batch: ColumnarBatch): GpuColumnVector = {
    val rows = batch.numRows()
    committedRows += rows
    pendingRows += rows
    if (failures.nonEmpty) {
      failures.dequeue().foreach(throw _)
    }
    GpuColumnVector.from(ColumnVector.fromBooleans(Array.fill(rows)(true): _*), BooleanType)
  }
}

private case class GpuSpillAndInjectOnReadback(
    child: Expression,
    injectOnce: AtomicBoolean)
  extends ShimUnaryExpression with GpuExpression {
  override def dataType: DataType = child.dataType
  override def nullable: Boolean = child.nullable
  override lazy val retryable: Boolean = true
  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    closeOnExcept(child.asInstanceOf[GpuExpression].columnarEval(batch)) { res =>
      if (injectOnce.compareAndSet(true, false)) {
        assert(SpillFramework.stores.deviceStore.spill(Long.MaxValue) > 0)
        RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
          RmmSpark.OomInjectionType.GPU.ordinal, 0)
      }
      res
    }
  }
}
