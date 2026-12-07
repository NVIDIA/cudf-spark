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

import ai.rapids.cudf.{Rmm, Table}
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.jni.RmmSpark

import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, ExprId}
import org.apache.spark.sql.catalyst.plans.{FullOuter, JoinType, LeftOuter, RightOuter}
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

  /** (key, value) rows of the logical LEFT and RIGHT tables. */
  private case class JoinData(left: Seq[(Int, Int)], right: Seq[(Int, Int)])

  private val smallData = JoinData(
    left = Seq((1, 10), (2, 20), (100, 1000), (3, 30), (4, 40), (101, 1010), (5, 50), (5, 51)),
    right = Seq((1, -1), (2, -2), (2, -22), (3, -3), (4, -4), (5, -5), (6, -6), (7, -7),
      (8, -8)))

  // SplittableJoinIterator.splitAndSave only splits a stream batch on a GPU OOM if every piece
  // keeps at least 100 rows, so the split test needs stream batches of more than 200 rows.
  private val largeData = JoinData(
    left = (0 until 1200).map(k => (k, k * 10)),
    right = (600 until 1800).map(k => (k, -k)))

  // The stream side is split into 3 batches.
  private val numStreamBatches = 3

  // HashOuterJoinIterator handles full outer joins and outer joins that build on the outer side.
  private val joinCases = Seq(
    (FullOuter, GpuBuildRight),
    (FullOuter, GpuBuildLeft),
    (LeftOuter, GpuBuildLeft),
    (RightOuter, GpuBuildRight))

  private def expected(joinType: JoinType, data: JoinData): Seq[Row] = {
    val leftKeys = data.left.map(_._1).toSet
    val rightKeys = data.right.map(_._1).toSet
    val rightByKey = data.right.groupBy(_._1)
    val matched = for {
      (lk, lv) <- data.left
      (rk, rv) <- rightByKey.getOrElse(lk, Seq.empty)
    } yield (Some(lk), Some(lv), Some(rk), Some(rv))
    val leftOnly = data.left.filterNot(l => rightKeys.contains(l._1))
      .map(l => (Some(l._1), Some(l._2), None, None))
    val rightOnly = data.right.filterNot(r => leftKeys.contains(r._1))
      .map(r => (None, None, Some(r._1), Some(r._2)))
    val rows = joinType match {
      case FullOuter => matched ++ leftOnly ++ rightOnly
      case LeftOuter => matched ++ leftOnly
      case RightOuter => matched ++ rightOnly
      case t => throw new IllegalArgumentException(s"unexpected join type $t")
    }
    rows.map(r => r: Row)
  }

  private def numBuildRows(buildSide: GpuBuildSide, data: JoinData): Int =
    if (buildSide == GpuBuildRight) data.right.size else data.left.size

  private def mkBatch(rows: Seq[(Int, Int)]): ColumnarBatch = {
    withResource(new Table.TestBuilder()
        .column(rows.map(r => Int.box(r._1)): _*)
        .column(rows.map(r => Int.box(r._2)): _*)
        .build()) { table =>
      GpuColumnVector.from(table, Array[DataType](IntegerType, IntegerType))
    }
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

  /** Clears every pending OOM injection for the current thread. */
  private def clearInjections(): Unit = {
    val threadId = RmmSpark.getCurrentThreadId
    RmmSpark.forceRetryOOM(threadId, 0)
    RmmSpark.forceSplitAndRetryOOM(threadId, 0)
  }

  /**
   * Tracker wrapper that arms one GPU OOM for the next allocation the first time it is read
   * (getColumnarBatch) or closed, depending on `onRead`. The OOM is a RetryOOM, or a
   * SplitAndRetryOOM when `splitAndRetry` is set. It also counts how often it is closed.
   */
  private class InjectingTracker(
      inner: SpillableColumnarBatch,
      onRead: Boolean,
      splitAndRetry: Boolean = false) extends SpillableColumnarBatch {
    var fired = false
    var closeCount = 0
    private def fire(): Unit = {
      if (!fired) {
        fired = true
        val threadId = RmmSpark.getCurrentThreadId
        val gpu = RmmSpark.OomInjectionType.GPU.ordinal
        if (splitAndRetry) {
          RmmSpark.forceSplitAndRetryOOM(threadId, 1, gpu, 0)
        } else {
          RmmSpark.forceRetryOOM(threadId, 1, gpu, 0)
        }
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
      closeCount += 1
      inner.close()
      if (!onRead) fire()
    }
  }

  private def allTrueTracker(n: Int): SpillableColumnarBatch = {
    val cb = withResource(new Table.TestBuilder()
        .column(Seq.fill(n)(java.lang.Boolean.TRUE): _*)
        .build()) { table =>
      GpuColumnVector.from(table, Array[DataType](BooleanType))
    }
    closeOnExcept(cb)(SpillableColumnarBatch(_, SpillPriorities.ACTIVE_ON_DECK_PRIORITY))
  }

  /** Runs `body` and checks that it leaves no more GPU memory allocated than before. */
  private def assertNoGpuLeak[T](body: => T): T = {
    val allocatedBefore = Rmm.getTotalBytesAllocated
    val result = body
    assertResult(allocatedBefore, "GPU memory was leaked")(Rmm.getTotalBytesAllocated)
    result
  }

  /** Output rows of a join run, and the retries and split-and-retries thrown during it. */
  private case class JoinResult(rows: Seq[Row], retries: Int, splitRetries: Int)

  /**
   * Runs the join over `data`, with the stream side split into `numStreamBatches` batches.
   * `injectAtAlloc`, if set, injects one GPU RetryOOM at that allocation of the iteration.
   */
  private def runJoin(
      joinType: JoinType,
      buildSide: GpuBuildSide,
      data: JoinData = smallData,
      initTracker: Option[SpillableColumnarBatch] = None,
      injectAtAlloc: Option[Int] = None): JoinResult = {
    SparkSession.builder().master("local[1]").appName(getClass.getSimpleName).getOrCreate()
    TestUtils.withMockTaskContext(completesTask = true) {
      // task completion removes the thread association, so (re)associate for every run
      RmmSpark.currentThreadIsDedicatedToTask(taskId)
      val (buildRows, streamRows) =
        if (buildSide == GpuBuildRight) (data.right, data.left) else (data.left, data.right)
      val key = GpuBoundReference(0, IntegerType, nullable = false)(ExprId(0), "k")
      val streamAttrs = Seq(AttributeReference("k", IntegerType, nullable = false)(),
        AttributeReference("v", IntegerType, nullable = false)())
      val built = lazyBatch(buildRows, "build")
      val stream = splitRows(streamRows).zipWithIndex.map { case (r, i) =>
        lazyBatch(r, s"stream$i") }.toList
      val joinOptions = new RapidsConf(new SparkConf()).getJoinOptions(1024L * 1024)
      RmmSpark.getAndResetNumRetryThrow(taskId)
      RmmSpark.getAndResetNumSplitRetryThrow(taskId)
      // Closing the join iterator does not close stream batches it has not read, so close them
      // all whether or not the join succeeds.
      val out = withResource(stream) { _ =>
        withResource(new HashOuterJoinIterator(joinType, built, Seq(key), None,
          initTracker, stream.iterator, Seq(key), streamAttrs, None, joinOptions, buildSide,
          compareNullsEqual = false, None, NoopMetric, NoopMetric)) { iter =>
          injectAtAlloc.foreach { k =>
            RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
              RmmSpark.OomInjectionType.GPU.ordinal, k)
          }
          try {
            iter.flatMap { cb => withResource(cb)(readRows) }.toList
          } finally {
            // Clear any unused injection, including one armed by an InjectingTracker, while
            // the thread is still associated with the task.
            clearInjections()
          }
        }
      }
      val rows = out.map { r => (r(0), r(1), r(2), r(3)): Row }
      // Read the counters before task completion clears them.
      JoinResult(rows, RmmSpark.getAndResetNumRetryThrow(taskId),
        RmmSpark.getAndResetNumSplitRetryThrow(taskId))
    }
  }

  private def sorted(rows: Seq[Row]): Seq[String] = rows.map(_.toString).sorted

  override def afterEach(): Unit = {
    RmmSpark.getAndResetNumRetryThrow(taskId)
    RmmSpark.getAndResetNumSplitRetryThrow(taskId)
    super.afterEach()
  }

  joinCases.foreach { case (joinType, bs) =>
    test(s"$joinType 3 stream batches, no injection, $bs") {
      assertNoGpuLeak {
        val JoinResult(rows, retries, _) = runJoin(joinType, bs)
        assertResult(0)(retries)
        assertResult(sorted(expected(joinType, smallData)))(sorted(rows))
      }
    }

    test(s"$joinType with initial tracker, no injection, $bs") {
      assertNoGpuLeak {
        val tracker = new InjectingTracker(allTrueTracker(numBuildRows(bs, smallData)),
          onRead = true)
        // disarm the tracker, so it only counts closes
        tracker.fired = true
        val JoinResult(rows, retries, _) = runJoin(joinType, bs, initTracker = Some(tracker))
        assertResult(0)(retries)
        assertResult(1, "the initial tracker was not closed exactly once")(tracker.closeCount)
        assertResult(sorted(expected(joinType, smallData)))(sorted(rows))
      }
    }

    // The injected OOM is armed the moment updateTrackingMask reads the current tracker, so
    // the next GPU allocation (Scalar / Table.scatter) throws RetryOOM before the new tracker
    // is installed and the retry has to read the current tracker again.
    test(s"$joinType RetryOOM while the tracker is being updated, $bs") {
      assertNoGpuLeak {
        val tracker = new InjectingTracker(allTrueTracker(numBuildRows(bs, smallData)),
          onRead = true)
        val JoinResult(rows, retries, _) = runJoin(joinType, bs, initTracker = Some(tracker))
        assert(tracker.fired, "injection point was never reached")
        assert(retries >= 1, "no retry was thrown")
        assertResult(1, "the initial tracker was not closed exactly once")(tracker.closeCount)
        assertResult(sorted(expected(joinType, smallData)))(sorted(rows))
      }
    }

    // The injected OOM is armed when the previous tracker is closed, so the next GPU
    // allocation after the tracker was replaced throws RetryOOM.
    test(s"$joinType RetryOOM after the tracker was replaced, $bs") {
      assertNoGpuLeak {
        val tracker = new InjectingTracker(allTrueTracker(numBuildRows(bs, smallData)),
          onRead = false)
        val JoinResult(rows, retries, _) = runJoin(joinType, bs, initTracker = Some(tracker))
        assert(tracker.fired, "injection point was never reached")
        assert(retries >= 1, "no retry was thrown")
        assertResult(1, "the initial tracker was not closed exactly once")(tracker.closeCount)
        assertResult(sorted(expected(joinType, smallData)))(sorted(rows))
      }
    }

    // A SplitAndRetryOOM while the tracker is being updated cannot be handled by
    // withRetryNoSplit, so createGatherer catches it as a GpuOOM and splits the stream batch
    // with splitAndSave. The split pieces are joined later and read the current tracker again.
    test(s"$joinType SplitAndRetryOOM while the tracker is being updated, $bs") {
      assertNoGpuLeak {
        val tracker = new InjectingTracker(allTrueTracker(numBuildRows(bs, largeData)),
          onRead = true, splitAndRetry = true)
        val JoinResult(rows, _, splitRetries) =
          runJoin(joinType, bs, largeData, initTracker = Some(tracker))
        assert(tracker.fired, "injection point was never reached")
        assert(splitRetries >= 1, "no split and retry was thrown")
        assertResult(1, "the initial tracker was not closed exactly once")(tracker.closeCount)
        assertResult(sorted(expected(joinType, largeData)))(sorted(rows))
      }
    }

    // Real 3-batch flow: inject one GPU RetryOOM at allocation #k of the whole iteration.
    test(s"$joinType RetryOOM at every allocation of a 3-batch join, $bs") {
      val failures = new scala.collection.mutable.ArrayBuffer[String]
      var retriedRuns = 0
      var k = 0
      var done = false
      while (!done && k < 600) {
        val allocatedBefore = Rmm.getTotalBytesAllocated
        var res: Either[Throwable, JoinResult] = null
        try {
          res = Right(runJoin(joinType, bs, injectAtAlloc = Some(k)))
        } catch {
          case t: Throwable => res = Left(t)
        }
        res match {
          case Right(JoinResult(rows, retries, _)) =>
            if (retries == 0) done = true
            else {
              retriedRuns += 1
              if (sorted(rows) != sorted(expected(joinType, smallData))) {
                failures += s"k=$k WRONG RESULT"
              }
            }
            val leaked = Rmm.getTotalBytesAllocated - allocatedBefore
            if (leaked != 0) failures += s"k=$k leaked $leaked bytes of GPU memory"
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
      info(s"sweep $joinType $bs: allocation points tried=$k retriedRuns=$retriedRuns " +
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
