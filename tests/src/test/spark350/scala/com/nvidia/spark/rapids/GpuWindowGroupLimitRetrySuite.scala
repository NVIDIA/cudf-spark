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
import scala.util.{Success, Try}

import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.shims.{GpuWindowGroupLimitingIterator, RankFunction, RankFunctionType, RowNumberFunction}

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{Ascending, ExprId, SortOrder}
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{DataType, IntegerType, LongType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Split-and-retry tests for GpuWindowGroupLimitingIterator. A SplitAndRetryOOM must not drop
 * rows: all rows kept by the rank limit are produced exactly once.
 * The limit is large (100) so that every row survives the filter regardless of how the retry
 * framework splits the batch, so the expected output is simply all input rows.
 */
class GpuWindowGroupLimitRetrySuite extends RmmSparkRetrySuiteBase {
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
  private val ordRef = GpuBoundReference(1, LongType, nullable = false)(ExprId(1), "o")

  private def buildBatch(parts: Seq[Int], ords: Seq[Long]): ColumnarBatch = {
    withResource(new Table.TestBuilder()
        .column(parts.map(Int.box): _*)
        .column(ords.map(Long.box): _*)
        .build()) { tbl =>
      GpuColumnVector.from(tbl, Array[DataType](IntegerType, LongType))
    }
  }

  private def newIter(batches: Iterator[ColumnarBatch],
      fn: RankFunctionType): GpuWindowGroupLimitingIterator =
    new GpuWindowGroupLimitingIterator(batches, Seq(partRef),
      Seq(SortOrder(ordRef, Ascending)), fn, 100, NoopMetric, NoopMetric)

  private def inject(skip: Int): Unit = {
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, skip)
  }

  private def drainOne(it: GpuWindowGroupLimitingIterator, out: ArrayBuffer[Long]): Unit = {
    withResource(it.next()) { b =>
      withResource(b.column(1).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
        (0 until h.getRowCount.toInt).foreach(i => out += h.getLong(i))
      }
    }
  }

  private def drain(it: GpuWindowGroupLimitingIterator): Seq[Long] = {
    val out = ArrayBuffer[Long]()
    while (it.hasNext) drainOne(it, out)
    out.toSeq
  }

  private val b1 = (Seq(1, 1, 1, 2), Seq(1L, 2L, 3L, 1L))
  private val b2 = (Seq(2, 2, 3, 3), Seq(2L, 3L, 1L, 2L))

  for ((fnName, fn) <- Seq[(String, RankFunctionType)](
      ("row_number", RowNumberFunction), ("rank", RankFunction))) {

    test(s"baseline: $fnName no injection, 1 batch") {
      val it = newIter(Iterator(buildBatch(b1._1, b1._2)), fn)
      assertResult(b1._2)(drain(it))
    }

    test(s"$fnName split of the only (= last) input batch must not drop rows") {
      val it = newIter(Iterator(buildBatch(b1._1, b1._2)), fn)
      inject(0)
      val r = Try(drain(it))
      assertResult(Success(b1._2))(r)
    }

    test(s"$fnName split of the last of 2 input batches must not drop rows") {
      val it = newIter(Iterator(buildBatch(b1._1, b1._2), buildBatch(b2._1, b2._2)), fn)
      val out = ArrayBuffer[Long]()
      drainOne(it, out) // first batch, whole, no injection
      inject(0)
      val r = Try { while (it.hasNext) drainOne(it, out); out.toSeq }
      assertResult(Success(b1._2 ++ b2._2))(r)
    }

    test(s"control: $fnName split of the FIRST of 2 input batches is recovered") {
      val it = newIter(Iterator(buildBatch(b1._1, b1._2), buildBatch(b2._1, b2._2)), fn)
      inject(0)
      val r = Try(drain(it))
      assertResult(Success(b1._2 ++ b2._2))(r)
    }
  }
}
