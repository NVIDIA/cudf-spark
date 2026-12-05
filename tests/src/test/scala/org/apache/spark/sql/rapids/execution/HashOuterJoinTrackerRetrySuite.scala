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

package org.apache.spark.sql.rapids.execution

import ai.rapids.cudf.ColumnVector
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark

import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, ExprId}
import org.apache.spark.sql.catalyst.plans.FullOuter
import org.apache.spark.sql.types.{BooleanType, DataType, IntegerType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Retry tests for the build side tracker of HashOuterJoinIterator. The tracker is updated by
 * HashJoinStreamSideIterator.updateTrackingMask inside createGatherer's retry block, which does
 * not checkpoint/restore the tracker, so a retry OOM thrown while the tracker is being updated
 * must leave the current tracker readable for the retry.
 */
class HashOuterJoinTrackerRetrySuite extends RmmSparkRetrySuiteBase {
  private val taskId = 1
  private type Row = (Option[Int], Option[Int], Option[Int], Option[Int])

  // (key, value) rows of the logical LEFT and RIGHT tables.
  private val leftRows = Seq((1, 10), (2, 20), (100, 1000), (3, 30), (4, 40), (101, 1010),
    (5, 50), (5, 51))
  private val rightRows = Seq((1, -1), (2, -2), (2, -22), (3, -3), (4, -4), (5, -5), (6, -6),
    (7, -7), (8, -8))
  // The stream side is split into 3 batches.
  private val numStreamBatches = 3

  private def expected: Seq[Row] = {
    val matched = for {
      (lk, lv) <- leftRows
      (rk, rv) <- rightRows if lk == rk
    } yield (Some(lk), Some(lv), Some(rk), Some(rv))
    val leftOnly = leftRows.filterNot(l => rightRows.exists(_._1 == l._1))
      .map(l => (Some(l._1), Some(l._2), None, None))
    val rightOnly = rightRows.filterNot(r => leftRows.exists(_._1 == r._1))
      .map(r => (None, None, Some(r._1), Some(r._2)))
    (matched ++ leftOnly ++ rightOnly).map(r => r: Row)
  }

  private def mkBatch(rows: Seq[(Int, Int)]): ColumnarBatch = {
    val k = ColumnVector.fromInts(rows.map(_._1): _*)
    val v = try ColumnVector.fromInts(rows.map(_._2): _*) catch {
      case t: Throwable => k.close(); throw t
    }
    new ColumnarBatch(Array(GpuColumnVector.from(k, IntegerType),
      GpuColumnVector.from(v, IntegerType)), rows.length)
  }

  private def splitRows(rows: Seq[(Int, Int)]): Seq[Seq[(Int, Int)]] = {
    val sz = (rows.size + numStreamBatches - 1) / numStreamBatches
    rows.grouped(sz).toSeq
  }

  private def lazyBatch(rows: Seq[(Int, Int)], name: String): LazySpillableColumnarBatch =
    withResource(mkBatch(rows))(LazySpillableColumnarBatch(_, name))

  private def readRows(cb: ColumnarBatch): Seq[Seq[Option[Int]]] = {
    val cols = (0 until cb.numCols()).map { i =>
      withResource(cb.column(i).asInstanceOf[GpuColumnVector].getBase.copyToHost()) { h =>
        (0 until cb.numRows()).map(r => if (h.isNull(r)) None else Some(h.getInt(r)))
      }
    }
    (0 until cb.numRows()).map(r => cols.map(_(r)))
  }

  /**
   * Tracker wrapper that arms one GPU RetryOOM for the next allocation the first time it is
   * read (getColumnarBatch) or closed, depending on `onRead`.
   */
  private class InjectingTracker(inner: SpillableColumnarBatch, onRead: Boolean)
      extends SpillableColumnarBatch {
    var fired = false
    private def fire(): Unit = {
      if (!fired) {
        fired = true
        RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
          RmmSpark.OomInjectionType.GPU.ordinal, 0)
      }
    }
    override def numRows(): Int = inner.numRows()
    override def setSpillPriority(p: Long): Unit = inner.setSpillPriority(p)
    override def incRefCount(): SpillableColumnarBatch = { inner.incRefCount(); this }
    override def getColumnarBatch(): ColumnarBatch = {
      val cb = inner.getColumnarBatch()
      if (onRead) fire()
      cb
    }
    override def sizeInBytes: Long = inner.sizeInBytes
    override def dataTypes: Array[DataType] = inner.dataTypes
    override def close(): Unit = {
      inner.close()
      if (!onRead) fire()
    }
  }

  private def allTrueTracker(n: Int): SpillableColumnarBatch = {
    val c = ColumnVector.fromBooleans(Array.fill(n)(true): _*)
    SpillableColumnarBatch(new ColumnarBatch(Array(GpuColumnVector.from(c, BooleanType)), n),
      SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
  }

  /**
   * Runs the join, calling `afterCreate(iter)` once the iterator exists, before the first
   * hasNext.  Returns (output rows, number of retries thrown).
   */
  private def runJoin(
      buildSide: GpuBuildSide,
      initTracker: Option[SpillableColumnarBatch] = None,
      injectAtAlloc: Option[Int] = None): (Seq[Row], Int) = {
    SparkSession.builder().master("local[1]").appName(getClass.getSimpleName).getOrCreate()
    TestUtils.withMockTaskContext(completesTask = true) {
      // task completion removes the thread association, so (re)associate for every run
      RmmSpark.currentThreadIsDedicatedToTask(taskId)
      val (buildRows, streamRows) =
        if (buildSide == GpuBuildRight) (rightRows, leftRows) else (leftRows, rightRows)
      val key = GpuBoundReference(0, IntegerType, nullable = false)(ExprId(0), "k")
      val streamAttrs = Seq(AttributeReference("k", IntegerType, nullable = false)(),
        AttributeReference("v", IntegerType, nullable = false)())
      val built = lazyBatch(buildRows, "build")
      val stream = splitRows(streamRows).zipWithIndex.map { case (r, i) =>
        lazyBatch(r, s"stream$i") }.toList
      val joinOptions = new RapidsConf(new SparkConf()).getJoinOptions(1024L * 1024)
      RmmSpark.getAndResetNumRetryThrow(taskId)
      // Closing the join iterator does not close stream batches it has not read, so close them
      // all whether or not the join succeeds.
      val out = withResource(stream) { _ =>
        withResource(new HashOuterJoinIterator(FullOuter, built, Seq(key), None,
          initTracker, stream.iterator, Seq(key), streamAttrs, None, joinOptions, buildSide,
          compareNullsEqual = false, None, NoopMetric, NoopMetric)) { iter =>
          injectAtAlloc.foreach { k =>
            RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
              RmmSpark.OomInjectionType.GPU.ordinal, k)
          }
          try {
            iter.flatMap { cb => withResource(cb)(readRows) }.toList
          } finally {
            // clear any unused injection while the thread is still associated with the task
            if (injectAtAlloc.isDefined) RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 0)
          }
        }
      }
      val rows = out.map { r => (r(0), r(1), r(2), r(3)): Row }
      (rows, RmmSpark.getAndResetNumRetryThrow(taskId))
    }
  }

  private def sorted(rows: Seq[Row]): Seq[String] = rows.map(_.toString).sorted

  override def afterEach(): Unit = {
    RmmSpark.getAndResetNumRetryThrow(taskId)
    RmmSpark.getAndResetNumSplitRetryThrow(taskId)
    super.afterEach()
  }

  Seq(GpuBuildRight, GpuBuildLeft).foreach { bs =>
    test(s"FullOuter 3 stream batches, no injection, $bs") {
      val (rows, retries) = runJoin(bs)
      assertResult(0)(retries)
      assertResult(sorted(expected))(sorted(rows))
    }

    test(s"FullOuter with initial tracker, no injection, $bs") {
      val nBuild = if (bs == GpuBuildRight) rightRows.size else leftRows.size
      val (rows, retries) = runJoin(bs, Some(allTrueTracker(nBuild)))
      assertResult(0)(retries)
      assertResult(sorted(expected))(sorted(rows))
    }

    // The injected OOM is armed the moment updateTrackingMask reads the current tracker, so
    // the next GPU allocation (Scalar / Table.scatter) throws RetryOOM before the new tracker
    // is installed and the retry has to read the current tracker again.
    test(s"FullOuter RetryOOM while the tracker is being updated, $bs") {
      val nBuild = if (bs == GpuBuildRight) rightRows.size else leftRows.size
      val tracker = new InjectingTracker(allTrueTracker(nBuild), onRead = true)
      val (rows, retries) = runJoin(bs, Some(tracker))
      assert(tracker.fired, "injection point was never reached")
      assert(retries >= 1, "no retry was thrown")
      assertResult(sorted(expected))(sorted(rows))
    }

    // The injected OOM is armed when the previous tracker is closed, so the next GPU
    // allocation after the tracker was replaced throws RetryOOM.
    test(s"FullOuter RetryOOM after the tracker was replaced, $bs") {
      val nBuild = if (bs == GpuBuildRight) rightRows.size else leftRows.size
      val tracker = new InjectingTracker(allTrueTracker(nBuild), onRead = false)
      val (rows, retries) = runJoin(bs, Some(tracker))
      assert(tracker.fired, "injection point was never reached")
      assert(retries >= 1, "no retry was thrown")
      assertResult(sorted(expected))(sorted(rows))
    }

    // Real 3-batch flow: inject one GPU RetryOOM at allocation #k of the whole iteration.
    test(s"FullOuter RetryOOM at every allocation of a 3-batch join, $bs") {
      val failures = new scala.collection.mutable.ArrayBuffer[String]
      var retriedRuns = 0
      var k = 0
      var done = false
      while (!done && k < 600) {
        var res: Either[Throwable, (Seq[Row], Int)] = null
        try {
          res = Right(runJoin(bs, None, Some(k)))
        } catch {
          case t: Throwable => res = Left(t)
        }
        res match {
          case Right((rows, retries)) =>
            if (retries == 0) done = true
            else {
              retriedRuns += 1
              if (sorted(rows) != sorted(expected)) failures += s"k=$k WRONG RESULT"
            }
          case Left(t) =>
            val inTracker = t.getStackTrace.exists(_.getMethodName.contains("updateTrackingMask"))
            failures += s"k=$k ${t.getClass.getName}: ${t.getMessage} " +
              s"[inUpdateTrackingMask=$inTracker] top=" +
              t.getStackTrace.take(4).map(e => s"${e.getClassName}.${e.getMethodName}:" +
                s"${e.getLineNumber}").mkString(" <- ")
            // join state is now unusable, rebuild the harness thread state
            RmmSpark.getAndResetNumRetryThrow(taskId)
        }
        k += 1
      }
      info(s"sweep $bs: allocation points tried=$k retriedRuns=$retriedRuns " +
        s"failures=${failures.size}")
      failures.foreach(f => info(f))
      assert(failures.isEmpty, failures.mkString("\n"))
      // The sweep must have injected retries and reached an allocation index past the end of
      // the join (a run with no retry), so it covered every allocation point.
      assert(retriedRuns > 0, "no injected run retried")
      assert(done, s"the sweep stopped at its cap of $k allocation points before the join ended")
    }
  }
}
