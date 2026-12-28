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

import java.nio.charset.StandardCharsets

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{HostColumnVector, Rmm}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuColumnVector.{GpuArrowColumnarBatchBuilder,
  GpuColumnarBatchBuilder}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.{GpuSplitAndRetryOOM, RmmSpark}
import org.apache.arrow.memory.{BufferAllocator, RootAllocator}
import org.apache.arrow.vector.{BitVector, IntVector, VarBinaryVector, VarCharVector}

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.execution.vectorized.OnHeapColumnVector
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{BinaryType, BooleanType, DataType, IntegerType, StringType,
  StructField, StructType}
import org.apache.spark.sql.vectorized.{ArrowColumnVector, ColumnarBatch, ColumnVector}

class HostColumnToGpuRetrySuite extends RmmSparkRetrySuiteBase {

  private val schema = StructType(Seq(StructField("a", IntegerType)))
  private val NUM_ROWS = 50
  private val multiTypeSchema = StructType(Seq(
    StructField("i", IntegerType),
    StructField("b", BooleanType),
    StructField("s", StringType),
    StructField("bin", BinaryType)))

  private def buildArrowIntColumn(allocator: BufferAllocator, offset: Int = 0): ColumnVector = {
    val intVector = new IntVector("intVector", allocator)
    intVector.allocateNew(NUM_ROWS)
    (0 until NUM_ROWS).foreach { pos =>
      intVector.set(pos, pos * 10 + offset)
    }
    intVector.setValueCount(NUM_ROWS)
    new ArrowColumnVector(intVector)
  }

  private def buildArrowMultiBatch(
      allocator: BufferAllocator,
      ints: Seq[Option[Int]],
      bools: Seq[Option[Boolean]],
      strs: Seq[Option[String]],
      bins: Seq[Option[Array[Byte]]]): ColumnarBatch = {
    val n = ints.length
    val iv = new IntVector("i", allocator)
    val bv = new BitVector("b", allocator)
    val sv = new VarCharVector("s", allocator)
    val binv = new VarBinaryVector("bin", allocator)
    iv.allocateNew(n)
    bv.allocateNew(n)
    sv.allocateNew()
    binv.allocateNew()
    (0 until n).foreach { i =>
      ints(i) match {
        case Some(v) => iv.setSafe(i, v)
        case None => iv.setNull(i)
      }
      bools(i) match {
        case Some(v) => bv.setSafe(i, if (v) 1 else 0)
        case None => bv.setNull(i)
      }
      strs(i) match {
        case Some(v) => sv.setSafe(i, v.getBytes(StandardCharsets.UTF_8))
        case None => sv.setNull(i)
      }
      bins(i) match {
        case Some(v) => binv.setSafe(i, v)
        case None => binv.setNull(i)
      }
    }
    iv.setValueCount(n)
    bv.setValueCount(n)
    sv.setValueCount(n)
    binv.setValueCount(n)
    new ColumnarBatch(
      Array[ColumnVector](
        new ArrowColumnVector(iv),
        new ArrowColumnVector(bv),
        new ArrowColumnVector(sv),
        new ArrowColumnVector(binv)),
      n)
  }

  private def buildHostMultiBatch(
      ints: Seq[Option[Int]],
      bools: Seq[Option[Boolean]],
      strs: Seq[Option[String]],
      bins: Seq[Option[Array[Byte]]]): ColumnarBatch = {
    val n = ints.length
    val iv = new OnHeapColumnVector(n, IntegerType)
    val bv = new OnHeapColumnVector(n, BooleanType)
    val sv = new OnHeapColumnVector(n, StringType)
    val binv = new OnHeapColumnVector(n, BinaryType)
    (0 until n).foreach { i =>
      ints(i) match {
        case Some(v) => iv.putInt(i, v)
        case None => iv.putNull(i)
      }
      bools(i) match {
        case Some(v) => bv.putBoolean(i, v)
        case None => bv.putNull(i)
      }
      strs(i) match {
        case Some(v) =>
          val bytes = v.getBytes(StandardCharsets.UTF_8)
          sv.putByteArray(i, bytes)
        case None => sv.putNull(i)
      }
      bins(i) match {
        case Some(v) => binv.putByteArray(i, v)
        case None => binv.putNull(i)
      }
    }
    new ColumnarBatch(Array[ColumnVector](iv, bv, sv, binv), n)
  }

  private def hostCoalesceIter(
      input: Iterator[ColumnarBatch],
      targetSchema: StructType,
      goal: CoalesceSizeGoal = TargetSize(1024 * 1024),
      useArrowCopyOpt: Boolean,
      releaseSemaphoreWhilePulling: Boolean = false,
      concatTime: GpuMetric = NoopMetric): HostToGpuCoalesceIterator = {
    new HostToGpuCoalesceIterator(
      input,
      goal,
      targetSchema,
      NoopMetric,
      NoopMetric,
      NoopMetric,
      NoopMetric,
      NoopMetric,
      concatTime,
      NoopMetric,
      NoopMetric,
      "HostColumnarToGpu",
      useArrowCopyOpt,
      HostBatchCleanupPolicy.ProducerCloses,
      releaseSemaphoreWhilePulling)
  }

  private def collectValues(
      batches: Seq[ColumnarBatch],
      targetSchema: StructType): Seq[Seq[Option[Any]]] = {
    val cols = Array.fill(targetSchema.length)(ArrayBuffer[Option[Any]]())
    batches.foreach { batch =>
      val rows = batch.numRows()
      targetSchema.fields.zipWithIndex.foreach { case (field, c) =>
        withResource(batch.column(c).asInstanceOf[GpuColumnVector].copyToHost()) { hcv =>
          (0 until rows).foreach { r =>
            val v: Option[Any] = if (hcv.isNullAt(r)) {
              None
            } else {
              field.dataType match {
                case IntegerType => Some(hcv.getInt(r))
                case BooleanType => Some(hcv.getBoolean(r))
                case StringType => Some(hcv.getUTF8String(r).toString)
                case BinaryType => Some(hcv.getBinary(r))
                case other: DataType =>
                  throw new UnsupportedOperationException(s"Unsupported test type: $other")
              }
            }
            cols(c) += v
          }
        }
      }
    }
    cols.map(_.toSeq).toSeq
  }

  private def assertMultiColumnsEqual(
      expectedInts: Seq[Option[Int]],
      expectedBools: Seq[Option[Boolean]],
      expectedStrs: Seq[Option[String]],
      expectedBins: Seq[Option[Array[Byte]]],
      actual: Seq[Seq[Option[Any]]]): Unit = {
    assertResult(expectedInts)(actual(0))
    assertResult(expectedBools)(actual(1))
    assertResult(expectedStrs)(actual(2))
    assertResult(expectedBins.length)(actual(3).length)
    expectedBins.zip(actual(3)).foreach {
      case (None, None) =>
      case (Some(exp), Some(act: Array[Byte])) => assertResult(exp.toSeq)(act.toSeq)
      case (exp, act) => fail(s"Binary mismatch: expected=$exp actual=$act")
    }
  }

  test("Arrow column builder with retry OOM") {
    withResource(new RootAllocator()) { allocator =>
      val batch = withResource(new GpuArrowColumnarBatchBuilder(schema)) { builder =>
        withResource(buildArrowIntColumn(allocator)) { arrowColumn =>
          builder.copyColumnar(arrowColumn, 0, NUM_ROWS)
        }
        RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
          RmmSpark.OomInjectionType.GPU.ordinal, 0)
        RmmRapidsRetryIterator.withRetryNoSplit[ColumnarBatch] {
          builder.tryBuild(NUM_ROWS)
        }
      }
      withResource(batch) { _ =>
        assertResult(NUM_ROWS)(batch.numRows())
        assertResult(1)(batch.numCols())
        withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
          withResource(buildArrowIntColumn(allocator)) { arrowCol =>
            (0 until NUM_ROWS).foreach { pos =>
              assert(hostCol.getInt(pos) == arrowCol.getInt(pos))
            }
          }
        }
      }
    }
  }

  // Each piece takes one device allocation, so skipping one fails copying the second piece and
  // skipping two fails the concatenation.
  Seq(1 -> "the copy of a later one", 2 -> "their concatenation").foreach { case (skip, step) =>
    test(s"Arrow column builder frees copied pieces when a GPU OOM hits $step") {
      withResource(new RootAllocator()) { allocator =>
        val allocatedBefore = Rmm.getTotalBytesAllocated
        RmmSpark.getAndResetNumRetryThrow(/*taskId*/ 1)
        val batch = withResource(new GpuArrowColumnarBatchBuilder(schema)) { builder =>
          // Two input batches leave the column in two host pieces.
          (0 until 2).foreach { _ =>
            withResource(buildArrowIntColumn(allocator)) { arrowColumn =>
              builder.copyColumnar(arrowColumn, 0, NUM_ROWS)
            }
          }
          RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
            RmmSpark.OomInjectionType.GPU.ordinal, skip)
          RmmRapidsRetryIterator.withRetryNoSplit[ColumnarBatch] {
            builder.tryBuild(2 * NUM_ROWS)
          }
        }
        withResource(batch) { _ =>
          assertResult(2 * NUM_ROWS)(batch.numRows())
          withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
            (0 until 2 * NUM_ROWS).foreach { pos =>
              assertResult((pos % NUM_ROWS) * 10)(hostCol.getInt(pos))
            }
          }
        }
        assertResult(1)(RmmSpark.getAndResetNumRetryThrow(/*taskId*/ 1))
        assertResult(allocatedBefore)(Rmm.getTotalBytesAllocated)
      }
    }
  }

  // Varying batch sizes and large binary payloads force different piece boundaries across columns.
  Seq(
    ("single split", 1, 0, Seq(10, 10)),
    ("repeated split", 2, 0, Seq(5, 5, 10)),
    ("split while copying the second piece of the first column", 1, 2, Seq(10, 10))
  ).foreach { case (label, numOoms, skipCount, expectedRowCounts) =>
    test(s"HostToGpuCoalesceIterator Arrow multi-piece $label with GpuSplitAndRetryOOM") {
      val batchSizes = Seq(3, 7, 2, 5, 3)
      val allInts = ArrayBuffer[Option[Int]]()
      val allBools = ArrayBuffer[Option[Boolean]]()
      val allStrs = ArrayBuffer[Option[String]]()
      val allBins = ArrayBuffer[Option[Array[Byte]]]()

      val allocatedBefore = Rmm.getTotalBytesAllocated
      RmmSpark.getAndResetNumSplitRetryThrow(/*taskId*/ 1)
      withResource(new RootAllocator(Long.MaxValue)) { allocator =>
        val inputs = batchSizes.zipWithIndex.map { case (n, b) =>
          val ints = (0 until n).map(i => if ((b + i) % 5 == 0) None else Some(b * 100 + i))
          val bools = (0 until n).map(i => if ((b + i) % 4 == 0) None else Some((b + i) % 2 == 0))
          val strs = (0 until n).map { i =>
            if ((b + i) % 3 == 0) None else if (i == 0) Some("") else Some(s"s${b}_$i" * (i + 1))
          }
          // Vary binary lengths sharply across batches so binary creates multiple host chunks.
          val bins = (0 until n).map { i =>
            if ((b + i) % 6 == 0) {
              None
            } else if (i == 1 && b == 1) {
              Some(Array.emptyByteArray)
            } else {
              val len = if (b % 2 == 0) 64 else 1024 * 64
              Some(Array.tabulate[Byte](len)(j => ((b * 31 + i + j) & 0xFF).toByte))
            }
          }
          allInts ++= ints
          allBools ++= bools
          allStrs ++= strs
          allBins ++= bins
          buildArrowMultiBatch(allocator, ints, bools, strs, bins)
        }
        withResource(ArrayBuffer[ColumnarBatch]()) { outputs =>
          withResource(inputs) { _ =>
            val iter = hostCoalesceIter(inputs.iterator, multiTypeSchema,
              goal = TargetSize(16 * 1024 * 1024), useArrowCopyOpt = true)
            RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, numOoms,
              RmmSpark.OomInjectionType.GPU.ordinal, skipCount)
            while (iter.hasNext) {
              outputs += iter.next()
            }
          }
          assertResult(expectedRowCounts)(outputs.map(_.numRows()))
          outputs.dropRight(1).foreach { b =>
            assert(!GpuColumnVector.isTaggedAsFinalBatch(b))
          }
          assert(GpuColumnVector.isTaggedAsFinalBatch(outputs.last))
          val actual = collectValues(outputs.toSeq, multiTypeSchema)
          assertMultiColumnsEqual(allInts.toSeq, allBools.toSeq, allStrs.toSeq, allBins.toSeq,
            actual)
        }
        assertResult(0L)(allocator.getAllocatedMemory)
      }
      assertResult(numOoms)(RmmSpark.getAndResetNumSplitRetryThrow(/*taskId*/ 1))
      assertResult(allocatedBefore)(Rmm.getTotalBytesAllocated)
    }
  }

  test("HostToGpuCoalesceIterator re-splits a deferred range mid-copy") {
    val allocatedBefore = Rmm.getTotalBytesAllocated
    RmmSpark.getAndResetNumSplitRetryThrow(1)
    withResource(new RootAllocator()) { allocator =>
      // Four equal inputs make chunks of 1, 2 and 1 batches. The deferred half spans two
      // pieces, each with a single data allocation and no validity buffer.
      val inputs = (0 until 4).safeMap { i =>
        val col = buildArrowIntColumn(allocator, i * NUM_ROWS * 10)
        new ColumnarBatch(Array(col), NUM_ROWS)
      }
      withResource(inputs) { _ =>
        val iter = hostCoalesceIter(inputs.iterator, schema, useArrowCopyOpt = true)
        withResource(ArrayBuffer[ColumnarBatch]()) { outputs =>
          RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
            RmmSpark.OomInjectionType.GPU.ordinal, 0)
          outputs += iter.next()
          RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
            RmmSpark.OomInjectionType.GPU.ordinal, 1)
          while (iter.hasNext) {
            outputs += iter.next()
          }
          assertResult(Seq(2 * NUM_ROWS, NUM_ROWS, NUM_ROWS))(outputs.map(_.numRows()))
          assertResult(Seq(false, false, true))(outputs.map(GpuColumnVector.isTaggedAsFinalBatch))
          val expected = (0 until 4 * NUM_ROWS).map(i => Some(i * 10))
          assertResult(expected)(collectValues(outputs.toSeq, schema).head)
        }
      }
    }
    assertResult(2)(RmmSpark.getAndResetNumSplitRetryThrow(1))
    assertResult(allocatedBefore)(Rmm.getTotalBytesAllocated)
  }

  test("HostToGpuCoalesceIterator frees the first column when the second triggers a split") {
    val twoInts = StructType(Seq(StructField("a", IntegerType), StructField("b", IntegerType)))
    val allocatedBefore = Rmm.getTotalBytesAllocated
    val concatTime = new LocalGpuMetric
    RmmSpark.getAndResetNumSplitRetryThrow(1)
    withResource(new RootAllocator()) { allocator =>
      val columns = Array(0, 1).safeMap(offset => buildArrowIntColumn(allocator, offset))
      withResource(new ColumnarBatch(columns, NUM_ROWS)) { input =>
        val iter = hostCoalesceIter(Iterator.single(input), twoInts, useArrowCopyOpt = true,
          concatTime = concatTime)
        // Each column has one fixed-width piece without a validity buffer, so one allocation.
        RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
          RmmSpark.OomInjectionType.GPU.ordinal, 1)
        val half = NUM_ROWS / 2
        Seq(0, half).foreach { start =>
          val before = concatTime.value
          withResource(iter.next()) { batch =>
            assert(concatTime.value > before)
            assertResult(half)(batch.numRows())
            val expected = Seq(0, 1).map(offset =>
              (start until start + half).map(i => Some(i * 10 + offset)))
            assertResult(expected)(collectValues(Seq(batch), twoInts))
          }
        }
        assert(!iter.hasNext)
      }
    }
    assertResult(1)(RmmSpark.getAndResetNumSplitRetryThrow(1))
    assertResult(allocatedBefore)(Rmm.getTotalBytesAllocated)
  }

  test("HostToGpuCoalesceIterator Arrow mixed bulk and row-by-row split with GpuSplitAndRetryOOM") {
    val strSchema = StructType(Seq(StructField("s", StringType)))
    val values = Seq(
      Seq(Some("a"), None, Some("bc")),
      Seq(Some("d"), None, Some("")),
      Seq(Some("ef"), Some("g")))
    val dirtyNullBatch = Seq(false, true, false)

    val allocatedBefore = Rmm.getTotalBytesAllocated
    RmmSpark.getAndResetNumSplitRetryThrow(/*taskId*/ 1)
    withResource(new RootAllocator(Long.MaxValue)) { allocator =>
      val inputs = values.zip(dirtyNullBatch).map { case (rows, dirty) =>
        val sv = new VarCharVector("s", allocator)
        sv.allocateNew()
        rows.zipWithIndex.foreach {
          case (None, i) if dirty =>
            sv.setSafe(i, "dirty".getBytes(StandardCharsets.UTF_8))
            sv.setNull(i)
          case (None, i) => sv.setNull(i)
          case (Some(s), i) => sv.setSafe(i, s.getBytes(StandardCharsets.UTF_8))
        }
        sv.setValueCount(rows.length)
        new ColumnarBatch(Array[ColumnVector](new ArrowColumnVector(sv)), rows.length)
      }
      withResource(ArrayBuffer[ColumnarBatch]()) { outputs =>
        withResource(inputs) { _ =>
          val iter = hostCoalesceIter(inputs.iterator, strSchema, useArrowCopyOpt = true)
          RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 2,
            RmmSpark.OomInjectionType.GPU.ordinal, 0)
          while (iter.hasNext) {
            outputs += iter.next()
          }
        }
        assertResult(Seq(2, 2, 4))(outputs.map(_.numRows()))
        assertResult(Seq(false, false, true))(outputs.map(GpuColumnVector.isTaggedAsFinalBatch))
        val actual = collectValues(outputs.toSeq, strSchema)
        assertResult(values.flatten)(actual.head)
      }
      assertResult(0L)(allocator.getAllocatedMemory)
    }
    assertResult(2)(RmmSpark.getAndResetNumSplitRetryThrow(/*taskId*/ 1))
    assertResult(allocatedBefore)(Rmm.getTotalBytesAllocated)
  }

  test("HostToGpuCoalesceIterator non-Arrow split with GpuSplitAndRetryOOM") {
    val ints = (0 until 12).map(i => if (i % 4 == 0) None else Some(i * 10))
    val bools = (0 until 12).map(i => if (i % 3 == 0) None else Some(i % 2 == 0))
    val strs = (0 until 12).map { i =>
      if (i % 5 == 0) None else if (i == 1) Some("") else Some(s"v$i")
    }
    val bins = (0 until 12).map { i =>
      if (i % 6 == 0) None else if (i == 2) Some(Array.emptyByteArray) else Some(Array(i.toByte))
    }

    val allocatedBefore = Rmm.getTotalBytesAllocated
    RmmSpark.getAndResetNumSplitRetryThrow(/*taskId*/ 1)
    val inputs = Seq(
      buildHostMultiBatch(ints.take(5), bools.take(5), strs.take(5), bins.take(5)),
      buildHostMultiBatch(ints.drop(5), bools.drop(5), strs.drop(5), bins.drop(5)))
    withResource(ArrayBuffer[ColumnarBatch]()) { outputs =>
      withResource(inputs) { _ =>
        val iter = hostCoalesceIter(inputs.iterator, multiTypeSchema, useArrowCopyOpt = false)
        RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 2,
          RmmSpark.OomInjectionType.GPU.ordinal, 0)
        while (iter.hasNext) {
          outputs += iter.next()
        }
      }
      assertResult(Seq(3, 3, 6))(outputs.map(_.numRows()))
      assertResult(Seq(false, false, true))(outputs.map(GpuColumnVector.isTaggedAsFinalBatch))
      val actual = collectValues(outputs.toSeq, multiTypeSchema)
      assertMultiColumnsEqual(ints, bools, strs, bins, actual)
    }
    assertResult(2)(RmmSpark.getAndResetNumSplitRetryThrow(/*taskId*/ 1))
    assertResult(allocatedBefore)(Rmm.getTotalBytesAllocated)
  }

  test("HostToGpuCoalesceIterator single-row Arrow batch fails cleanly on GpuSplitAndRetryOOM") {
    val allocatedBefore = Rmm.getTotalBytesAllocated
    withResource(new RootAllocator(Long.MaxValue)) { allocator =>
      val input = buildArrowMultiBatch(allocator,
        Seq(Some(1)), Seq(Some(true)), Seq(Some("x")), Seq(Some(Array[Byte](1, 2))))
      withResource(input) { _ =>
        val iter = hostCoalesceIter(Iterator.single(input), multiTypeSchema, useArrowCopyOpt = true)
        RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
          RmmSpark.OomInjectionType.GPU.ordinal, 0)
        assertThrows[GpuSplitAndRetryOOM] {
          iter.next()
        }
      }
      assertResult(0L)(allocator.getAllocatedMemory)
    }
    assertResult(allocatedBefore)(Rmm.getTotalBytesAllocated)
  }

  test("HostToGpuCoalesceIterator preserves on-deck batch when earlier coalesced batch splits") {
    val intSchema = StructType(Seq(StructField("i", IntegerType)))
    val allocatedBefore = Rmm.getTotalBytesAllocated
    withResource(new RootAllocator(Long.MaxValue)) { allocator =>
      def intBatch(start: Int, n: Int): ColumnarBatch = {
        val iv = new IntVector("i", allocator)
        iv.allocateNew(n)
        (0 until n).foreach(i => iv.setSafe(i, start + i))
        iv.setValueCount(n)
        new ColumnarBatch(Array[ColumnVector](new ArrowColumnVector(iv)), n)
      }
      // TargetSize(1) puts each input batch in its own coalesced batch, keeping batch 2 on deck.
      val inputs = Seq(intBatch(0, 6), intBatch(6, 4))
      withResource(ArrayBuffer[ColumnarBatch]()) { outputs =>
        withResource(inputs) { _ =>
          val iter = hostCoalesceIter(inputs.iterator, intSchema, goal = TargetSize(1),
            useArrowCopyOpt = true)
          RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
            RmmSpark.OomInjectionType.GPU.ordinal, 0)
          while (iter.hasNext) {
            outputs += iter.next()
          }
        }
        assertResult(Seq(3, 3, 4))(outputs.map(_.numRows()))
        assertResult(Seq(false, false, true))(outputs.map(GpuColumnVector.isTaggedAsFinalBatch))
        val actual = collectValues(outputs.toSeq, intSchema).head
        assertResult((0 until 10).map(Some(_)))(actual)
      }
      assertResult(0L)(allocator.getAllocatedMemory)
    }
    assertResult(allocatedBefore)(Rmm.getTotalBytesAllocated)
  }

  test("HostToGpuCoalesceIterator handles 0-column batch") {
    val emptySchema = StructType(Seq.empty)
    val iter = hostCoalesceIter(
      Iterator.single(new ColumnarBatch(Array.empty[ColumnVector], 7)),
      emptySchema,
      useArrowCopyOpt = false)
    withResource(iter.next()) { batch =>
      assertResult(7)(batch.numRows())
      assertResult(0)(batch.numCols())
    }
    assert(!iter.hasNext)
  }

  test("HostColumnarBatchWithRowRange.fromPieces spans partial and full pieces and frees host") {
    // The [2, 5) split takes the tail of [0, 3), all of [3, 4) and the head of [4, 6).
    val pieceLengths = Seq(0, 3, 1, 0, 2, 4)
    val expectedInts = Seq(Some(0), Some(1), None, Some(3), Some(4), Some(5), None,
      Some(7), Some(8), Some(9))
    val expectedBins = Seq(
      Some(Array[Byte](1, 2)), Some(Array[Byte](3)),
      None, None, None,
      Some(Array.emptyByteArray), Some(Array.emptyByteArray),
      Some(Array[Byte](7, 8, 9)), None, Some(Array[Byte](10)))
    val testSchema = StructType(Seq(StructField("i", IntegerType), StructField("b", BinaryType)))

    def buildPieces(): Array[Array[HostColumnVector]] = {
      val intPieces = ArrayBuffer[HostColumnVector]()
      val binPieces = ArrayBuffer[HostColumnVector]()
      var offset = 0
      pieceLengths.foreach { len =>
        withResource(new RapidsHostColumnBuilder(
            GpuColumnVector.convertFrom(IntegerType, true), len)) { ib =>
          withResource(new RapidsHostColumnBuilder(
              GpuColumnVector.convertFrom(BinaryType, true), len)) { bb =>
            (offset until offset + len).foreach { r =>
              expectedInts(r) match {
                case Some(v) => ib.append(v)
                case None => ib.appendNull()
              }
              expectedBins(r) match {
                case Some(v) => bb.appendByteList(v)
                case None => bb.appendNull()
              }
            }
            intPieces += ib.build()
            binPieces += bb.build()
          }
        }
        offset += len
      }
      Array(intPieces.toArray, binPieces.toArray)
    }

    val allocatedBefore = Rmm.getTotalBytesAllocated
    val hostLimit = 1L << 30
    HostAlloc.initialize(hostLimit)
    try {
      val hostUsageBefore = HostAlloc.getUsageRatio()
      val pieces = buildPieces()
      val hostBatch = withResource(pieces.flatten) { _ =>
        HostColumnarBatchWithRowRange.fromPieces(pieces, 10, testSchema.fields.map(_.dataType))
      }
      withResource(ArrayBuffer[ColumnarBatch]()) { outputs =>
        RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 3,
          RmmSpark.OomInjectionType.GPU.ordinal, 0)
        val it = RmmRapidsRetryIterator.withRetry(
            hostBatch, HostColumnarBatchWithRowRange.splitInHalf _) { batch =>
          batch.copyToGpu()
        }
        while (it.hasNext) {
          outputs += it.next()
        }
        // [0,1), [1,2), [2,5), [5,10) — covers single-piece slice, cross-piece, and multi-piece.
        assertResult(Seq(1, 1, 3, 5))(outputs.map(_.numRows()))
        val actual = collectValues(outputs.toSeq, testSchema)
        assertResult(expectedInts)(actual(0))
        expectedBins.zip(actual(1)).foreach {
          case (None, None) =>
          case (Some(exp), Some(act: Array[Byte])) => assertResult(exp.toSeq)(act.toSeq)
          case (exp, act) => fail(s"Binary mismatch: expected=$exp actual=$act")
        }
      }
      assertResult(hostUsageBefore)(HostAlloc.getUsageRatio())
    } finally {
      HostAlloc.initialize(-1)
    }
    assertResult(allocatedBefore)(Rmm.getTotalBytesAllocated)
  }

  test("HostColumnarBatchWithRowRange validates all pieces before retaining any") {
    val types = Array[DataType](IntegerType)
    def invalid(
        pieces: Array[Array[HostColumnVector]],
        dataTypes: Array[DataType] = types): Unit = {
      assertThrows[IllegalArgumentException] {
        HostColumnarBatchWithRowRange.fromPieces(pieces, 1, dataTypes)
      }
    }
    invalid(null)
    invalid(Array(null))
    invalid(Array(Array.empty[HostColumnVector]))
    invalid(Array(Array(null)))
    assertThrows[IllegalArgumentException] {
      HostColumnarBatchWithRowRange(null, 1, types)
    }
    withResource(HostColumnVector.fromInts(7)) { col =>
      val pieces = Array(Array(col))
      invalid(pieces, null)
      invalid(pieces, Array.empty[DataType])
      invalid(Array(Array(col, col)))
      invalid(Array(Array(col), Array(null)), Array(IntegerType, IntegerType))
      assertResult(1)(col.getRefCount)
    }
  }

  test("fromOwnedPieces takes one reference even when validation fails") {
    val types = Array[DataType](IntegerType)
    withResource(HostColumnVector.fromInts(7)) { col =>
      withResource(HostColumnarBatchWithRowRange.fromOwnedPieces(
          Array(Array(col.incRefCount())), 1, types)) { _ =>
        assertResult(2)(col.getRefCount)
      }
      assertResult(1)(col.getRefCount)
      assertThrows[IllegalArgumentException] {
        HostColumnarBatchWithRowRange.fromOwnedPieces(Array(Array(col.incRefCount())), 2, types)
      }
      assertResult(1)(col.getRefCount)
    }
  }

  test("GpuArrowColumnarBatchBuilder returns one empty piece per field for zero rows") {
    withResource(new GpuArrowColumnarBatchBuilder(multiTypeSchema)) { builder =>
      val pieces = builder.buildHostColumnPieces()
      withResource(HostColumnarBatchWithRowRange.fromOwnedPieces(
          pieces, 0, GpuColumnVector.extractTypes(multiTypeSchema))) { batch =>
        assert(pieces.forall(col => col.length == 1 && col.head.getRowCount == 0))
        withResource(batch.copyToGpu()) { output =>
          assertResult(0)(output.numRows())
          assertResult(multiTypeSchema.length)(output.numCols())
        }
      }
    }
  }

  Seq(false, true).foreach { arrow =>
    val name = if (arrow) "GpuArrowColumnarBatchBuilder" else "GpuColumnarBatchBuilder"
    test(s"$name.buildHostColumnPieces retries a CPU OOM and rejects a second handoff") {
      val twoInts = StructType(Seq(StructField("a", IntegerType), StructField("b", IntegerType)))
      RmmSpark.getAndResetNumRetryThrow(1)
      withResource(new RootAllocator()) { allocator =>
        val builder = if (arrow) {
          new GpuArrowColumnarBatchBuilder(twoInts)
        } else {
          new GpuColumnarBatchBuilder(twoInts, 1)
        }
        withResource(builder) { _ =>
          withResource(buildArrowIntColumn(allocator)) { col =>
            builder.copyColumnar(col, 0, NUM_ROWS)
          }
          // The first null creates a one-row validity buffer. Subsequent non-null rows
          // grow only the data buffer, so build() must grow validity after finishing column 0.
          withResource(new OnHeapColumnVector(1, IntegerType)) { col =>
            col.putNull(0)
            builder.copyColumnar(col, 1, 1)
          }
          withResource(new OnHeapColumnVector(NUM_ROWS - 1, IntegerType)) { col =>
            (1 until NUM_ROWS).foreach(i => col.putInt(i - 1, i))
            builder.copyColumnar(col, 1, NUM_ROWS - 1)
          }
          RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
            RmmSpark.OomInjectionType.CPU.ordinal, 0)
          val pieces = RmmRapidsRetryIterator.withRetryNoSplit {
            builder.buildHostColumnPieces()
          }
          withResource(pieces.flatten) { _ =>
            assertResult(1)(RmmSpark.getAndResetNumRetryThrow(1))
            assertResult(2)(pieces.length)
            assert(pieces.forall(col => col.length == 1 && col.head.getRowCount == NUM_ROWS))
            assert(pieces(1).head.isNull(0))
            (0 until NUM_ROWS).foreach { i =>
              assertResult(i * 10)(pieces(0).head.getInt(i))
              if (i > 0) {
                assertResult(i)(pieces(1).head.getInt(i))
              }
            }
          }
          assertThrows[IllegalStateException] {
            builder.buildHostColumnPieces()
          }
        }
      }
    }
  }

  test("HostToGpuCoalesceIterator frees deferred host buffers on task completion") {
    val spark = SparkSession.builder()
      .master("local[1]")
      .appName("HostColumnToGpuRetrySuite")
      .getOrCreate()
    withResource(spark) { _ =>
      // Unlimited host memory always reports zero usage.
      HostAlloc.initialize(1L << 30)
      val hostUsageBefore = HostAlloc.getUsageRatio()
      val ints = new OnHeapColumnVector(8, IntegerType)
      ints.putInts(0, 8, 1)
      withResource(new ColumnarBatch(Array[ColumnVector](ints), 8)) { input =>
        TestUtils.withMockTaskContext(completesTask = true) {
          val iter = hostCoalesceIter(Iterator.single(input), schema, useArrowCopyOpt = false)
          RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 2,
            RmmSpark.OomInjectionType.GPU.ordinal, 0)
          withResource(iter.next()) { first =>
            assertResult(2)(first.numRows())
          }
          assert(iter.hasNext)
          assert(HostAlloc.getUsageRatio() > hostUsageBefore)
        }
        assertResult(hostUsageBefore)(HostAlloc.getUsageRatio())
      }
    }
  }

  Seq(false, true).foreach { releaseWhilePulling =>
    test(s"HostToGpuCoalesceIterator semaphore handling across deferred splits " +
        s"(releaseSemaphoreWhilePulling=$releaseWhilePulling)") {
      val spark = SparkSession.builder()
        .master("local[1]")
        .appName("HostColumnToGpuRetrySuite")
        .getOrCreate()
      val context = new MockTaskContext(taskAttemptId = 1, partitionId = 0)
      TrampolineUtil.setTaskContext(context)
      try {
        val intSchema = StructType(Seq(StructField("i", IntegerType)))
        val ints = new OnHeapColumnVector(8, IntegerType)
        (0 until 8).foreach(i => ints.putInt(i, i))
        var pullCount = 0
        var pollCount = 0
        withResource(new ColumnarBatch(Array[ColumnVector](ints), 8)) { inputBatch =>
          val inputIter = new Iterator[ColumnarBatch] {
            private var consumed = false
            override def hasNext: Boolean = {
              pollCount += 1
              !consumed
            }
            override def next(): ColumnarBatch = {
              pullCount += 1
              consumed = true
              inputBatch
            }
          }
          val iter = hostCoalesceIter(inputIter, intSchema, useArrowCopyOpt = false,
            releaseSemaphoreWhilePulling = releaseWhilePulling)
          RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 2,
            RmmSpark.OomInjectionType.GPU.ordinal, 0)

          // First split (2 rows): semaphore acquired before transfer.
          withResource(iter.next()) { batch =>
            assertResult(2)(batch.numRows())
          }
          assertResult(1)(pullCount)
          val pollsAfterFirst = pollCount
          val (_, releasedAfterFirst) = GpuSemaphore.getLastSemAcqAndRelTime(context)

          // Second split (2 rows): serving a deferred split must not release the semaphore.
          withResource(iter.next()) { batch =>
            assertResult(2)(batch.numRows())
          }
          assertResult(1)(pullCount)
          assertResult(pollsAfterFirst)(pollCount)
          val (_, releasedAfterSecond) = GpuSemaphore.getLastSemAcqAndRelTime(context)
          assertResult(releasedAfterFirst)(releasedAfterSecond)

          // Simulate an operator above releasing the semaphore before the third split (4 rows).
          GpuSemaphore.releaseIfNecessary(context)
          val (_, releasedBeforeThird) = GpuSemaphore.getLastSemAcqAndRelTime(context)
          assert(releasedBeforeThird > 0)

          withResource(iter.next()) { batch =>
            assertResult(4)(batch.numRows())
            assert(GpuColumnVector.isTaggedAsFinalBatch(batch))
          }
          assertResult(1)(pullCount)
          assertResult(pollsAfterFirst)(pollCount)
          val (reacquiredAt, _) = GpuSemaphore.getLastSemAcqAndRelTime(context)
          assert(reacquiredAt > releasedBeforeThird)
          assert(!iter.hasNext)
        }
      } finally {
        GpuSemaphore.releaseIfNecessary(context)
        TrampolineUtil.unsetTaskContext()
        ScalableTaskCompletion.reset()
        spark.stop()
      }
    }
  }

}
