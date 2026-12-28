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

import java.math.{BigDecimal => JBigDecimal, BigInteger}

import ai.rapids.cudf._
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.{GpuSplitAndRetryOOM, RmmSpark}
import com.nvidia.spark.rapids.window._
import org.mockito.Mockito._
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.sql.catalyst.expressions.{Ascending, CurrentRow, ExprId, FrameType, RangeFrame, RowFrame, SortOrder, UnboundedFollowing, UnboundedPreceding}
import org.apache.spark.sql.rapids.aggregate.{GpuBasicSum, GpuCount, GpuSum}
import org.apache.spark.sql.types.{DataType, DataTypes, DecimalType, IntegerType, LongType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class WindowRetrySuite
    extends RmmSparkRetrySuiteBase
        with MockitoSugar {
  test("mixed window keys compare NaN and null using each key's type") {
    // This integer has the bit pattern of a float NaN but must be compared as an integer.
    val key = Int.box(0x7fc00000)
    val table = new Table.TestBuilder()
      .column(key, key, key, key, key, 1, key)
      .column(Float.box(Float.NaN), Float.NaN, null, null, 1.0f, Float.NaN, Float.NaN)
      .column(Double.box(Double.NaN), Double.NaN, null, null, Double.NaN, Double.NaN, 1.0d)
      .column("a", "a", "a", "a", "a", "a", "a")
      .build()
    withResource(table) { _ =>
      for (order <- Seq(Seq(0, 1, 2, 3), Seq(1, 0, 2, 3), Seq(2, 3, 1, 0))) {
        val columns = order.map(table.getColumn)
        def matches(row: Int): Seq[Boolean] = {
          withResource(GpuBatchedWindowIteratorUtils.getScalarRow(row, columns)) { keys =>
            GpuBatchedWindowIteratorUtils.areRowPartsEqual(
              keys.toSeq, columns, 0 until table.getRowCount.toInt).toSeq
          }
        }
        assertResult(Seq(true, true, false, false, false, false, false))(matches(0))
        assertResult(Seq(false, false, true, true, false, false, false))(matches(2))
      }
    }
  }

  private def buildInputBatch() = {
    val windowTable = new Table.TestBuilder()
      .column(1.asInstanceOf[java.lang.Integer], 1, 1, 1)
      .column(5L, null.asInstanceOf[java.lang.Long], 3L, 3L)
      .build()
    withResource(windowTable) { tbl =>
      GpuColumnVector.from(tbl, Seq(IntegerType, LongType).toArray[DataType])
    }
  }

  def setupWindowIterator(
      frame: GpuSpecifiedWindowFrame,
      orderSpec: Seq[SortOrder] = Seq.empty,
      boundPartitionSpec: Seq[GpuExpression] = Seq.empty): GpuWindowIterator = {
    val spec = GpuWindowSpecDefinition(Seq.empty, orderSpec, frame)
    val count = GpuWindowExpression(GpuCount(Seq(GpuLiteral.create(1, IntegerType))), spec)
    val it = new GpuWindowIterator(
      input = Seq(buildInputBatch()).iterator,
      boundWindowOps = Seq(GpuAlias(count, "count")()),
      boundPartitionSpec,
      boundOrderSpec = orderSpec,
      outputTypes = Array(DataTypes.LongType),
      numOutputBatches = NoopMetric,
      numOutputRows = NoopMetric,
      opTime = NoopMetric
    )
    // pre-load a spillable batch before injecting the OOM
    // and wrap in mockito
    val spillableBatch = spy(it.getNext())
    it.onDeck = Some(spillableBatch)
    it
  }

  test("row based window handles GpuRetryOOM") {
    val frame = GpuSpecifiedWindowFrame(
      RowFrame,
      GpuSpecialFrameBoundary(UnboundedPreceding),
      GpuSpecialFrameBoundary(UnboundedFollowing))
    val it = setupWindowIterator(frame)
    val inputBatch = it.onDeck.get
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    withResource(it.next()) { batch =>
      assertResult(4)(batch.numRows())
      withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
        assertResult(4)(hostCol.getRowCount)
        (0 until hostCol.getRowCount.toInt).foreach { row =>
          assertResult(4)(hostCol.getLong(row))
        }
      }
      verify(inputBatch, times(2)).getColumnarBatch
      verify(inputBatch, times(1)).close()
    }
  }

  test("optimized-row based window handles GpuRetryOOM") {
    val frame = GpuSpecifiedWindowFrame(
      RowFrame,
      GpuSpecialFrameBoundary(UnboundedPreceding),
      GpuSpecialFrameBoundary(CurrentRow))
    val it = setupWindowIterator(frame)
    val inputBatch = it.onDeck.get
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    withResource(it.next()) { batch =>
      assertResult(4)(batch.numRows())
      withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
        assertResult(4)(hostCol.getRowCount)
        (0 until hostCol.getRowCount.toInt).foreach { row =>
          assertResult(row + 1)(hostCol.getLong(row))
        }
      }
      verify(inputBatch, times(2)).getColumnarBatch
      verify(inputBatch, times(1)).close()
    }
  }

  test("ranged based window handles GpuRetryOOM") {
    val frame = GpuSpecifiedWindowFrame(
      RangeFrame,
      GpuLiteral.create(-1, IntegerType),
      GpuSpecialFrameBoundary(CurrentRow))
    val child = GpuBoundReference(0, IntegerType, nullable = false)(ExprId(0), "test")
    val orderSpec = SortOrder(child, Ascending) :: Nil
    val it = setupWindowIterator(frame, orderSpec = orderSpec)
    val inputBatch = it.onDeck.get
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    withResource(it.next()) { batch =>
      assertResult(4)(batch.numRows())
      withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
        assertResult(4)(hostCol.getRowCount)
        (0 until hostCol.getRowCount.toInt).foreach { row =>
          assertResult(4)(hostCol.getLong(row))
        }
      }
      verify(inputBatch, times(2)).getColumnarBatch
      verify(inputBatch, times(1)).close()
    }
  }

  test("GpuSplitAndRetryOOM is not handled in doAggs") {
    val frame = GpuSpecifiedWindowFrame(
      RowFrame,
      GpuSpecialFrameBoundary(UnboundedPreceding),
      GpuSpecialFrameBoundary(CurrentRow))
    val it = setupWindowIterator(frame)
    val inputBatch = it.onDeck.get
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    assertThrows[GpuSplitAndRetryOOM] {
      it.next()
    }
    verify(inputBatch, times(1)).getColumnarBatch
    verify(inputBatch, times(1)).close()
  }

  test("row based group by window handles GpuRetryOOM") {
    val frame = GpuSpecifiedWindowFrame(
      RowFrame,
      GpuSpecialFrameBoundary(UnboundedPreceding),
      GpuSpecialFrameBoundary(CurrentRow))
    val it = setupWindowIterator(frame, boundPartitionSpec =
      Seq(GpuBoundReference(1, DataTypes.LongType, false)(ExprId.apply(0), "tbd")))
    val inputBatch = it.onDeck.get
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    withResource(it.next()) { batch =>
      assertResult(4)(batch.numRows())
      withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
        assertResult(4)(hostCol.getRowCount)
        (0 until hostCol.getRowCount.toInt).foreach { row =>
          if (row == 0) { // 5
            assertResult(1)(hostCol.getLong(row))
          } else if (row == 1) { // null
            assertResult(1)(hostCol.getLong(row))
          } else if (row == 2) { // 3
            assertResult(1)(hostCol.getLong(row))
          } else if (row == 3) { // 3
            assertResult(2)(hostCol.getLong(row))
          }
        }
      }
      verify(inputBatch, times(2)).getColumnarBatch
      verify(inputBatch, times(1)).close()
    }
  }

  test("row-based group by running window handles GpuSplitAndRetryOOM") {
    val runningFrame = GpuSpecifiedWindowFrame(RowFrame,
      GpuSpecialFrameBoundary(UnboundedPreceding), GpuSpecialFrameBoundary(CurrentRow))
    val boundOrderSpec = SortOrder(
      GpuBoundReference(0, IntegerType, nullable = true)(ExprId(0), "int"), Ascending) :: Nil
    val boundPartSpec = Seq(
      GpuBoundReference(1, LongType, nullable = true)(ExprId(1), "long"))
    val spec = GpuWindowSpecDefinition(boundPartSpec, boundOrderSpec, runningFrame)
    val count = GpuWindowExpression(GpuCount(Seq(GpuLiteral.create(1, IntegerType))), spec)
    val cb = buildInputBatch()

    val runningIter = new GpuRunningWindowIterator(
      Seq(cb).iterator, Seq(GpuAlias(count, "count")()), boundPartSpec, boundOrderSpec,
      Array(LongType), NoopMetric, NoopMetric, NoopMetric)
    withResource(runningIter) { _ =>
      RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      // there should be two batches, each has two rows
      withResource(runningIter.next()) { first =>
        assertResult(1)(first.numCols())
        assertResult(2)(first.numRows())
        withResource(first.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hc =>
          // one row one partition
          Seq(1L, 1L).zipWithIndex.foreach { case (cnt, pos) =>
            assert(cnt == hc.getLong(pos))
          }
        }
      }
      withResource(runningIter.next()) { second =>
        assertResult(1)(second.numCols())
        assertResult(2)(second.numRows())
        withResource(second.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hc =>
          // count for partition [3, 3] are [1L, 2L] by running frame.
          Seq(1L, 2L).zipWithIndex.foreach { case (cnt, pos) =>
            assert(cnt == hc.getLong(pos))
          }
        }
      }
      assert(runningIter.isEmpty)
    }
  }

  private def runningSumIteratorWithOrders(
      frameType: FrameType,
      partitioned: Boolean,
      batches: Seq[(Seq[Int], Seq[Long], Seq[java.lang.Long])]): GpuRunningWindowIterator = {
    val partSpec = if (partitioned) {
      Seq(GpuBoundReference(0, IntegerType, nullable = false)(ExprId(0), "part"))
    } else {
      Seq.empty
    }
    val value = GpuBoundReference(2, LongType, nullable = true)(ExprId(2), "value")
    val order = Seq(SortOrder(
      GpuBoundReference(1, LongType, nullable = false)(ExprId(1), "order"), Ascending))
    val frame = GpuSpecifiedWindowFrame(frameType,
      GpuSpecialFrameBoundary(UnboundedPreceding), GpuSpecialFrameBoundary(CurrentRow))
    val spec = GpuWindowSpecDefinition(partSpec, order, frame)
    val sum = GpuWindowExpression(GpuBasicSum(value, LongType, true), spec)
    // Allocate lazily so an overflow does not leave unconsumed GPU batches open.
    val input = batches.iterator.map { case (parts, orders, values) =>
      withResource(new Table.TestBuilder()
          .column(parts.map(Int.box): _*)
          .column(orders.map(Long.box): _*)
          .column(values: _*)
          .build()) { table =>
        GpuColumnVector.from(table, Array[DataType](IntegerType, LongType, LongType))
      }
    }
    new GpuRunningWindowIterator(input, Seq(GpuAlias(sum, "sum")()), partSpec, order,
      Array(LongType), NoopMetric, NoopMetric, NoopMetric)
  }

  private def runningSumIterator(
      frameType: FrameType,
      partitioned: Boolean,
      batches: Seq[(Seq[Int], Seq[java.lang.Long])]): GpuRunningWindowIterator = {
    val starts = batches.map(_._2.size).scanLeft(0)(_ + _)
    val withOrders = batches.zip(starts).map { case ((parts, values), start) =>
      val orders = (start until start + values.size).map(_.toLong)
      (parts, orders, values)
    }
    runningSumIteratorWithOrders(frameType, partitioned, withOrders)
  }

  for (frameType <- Seq(RowFrame, RangeFrame);
      partitioned <- Seq(false, true); negative <- Seq(false, true)) {
    test(s"ANSI running sum checks full prefixes: $frameType " +
        s"partitioned=$partitioned negative=$negative") {
      val initial = if (negative) Long.MaxValue else Long.MinValue
      val later = if (negative) Long.MinValue else Long.MaxValue
      val last = if (negative) -1L else 1L
      val total = if (negative) -2L else 0L
      val batches = Seq(
        (Seq(0, 0), Seq[java.lang.Long](null, initial)),
        (Seq(0, 0, 0, 1, 1), Seq[java.lang.Long](null, later, last, null, 7L)),
        (Seq(1, 1), Seq[java.lang.Long](null, 8L)))
      val expected = if (partitioned) {
        Seq(Seq[java.lang.Long](null, initial),
          Seq[java.lang.Long](initial, -1L, total, null, 7L), Seq[java.lang.Long](7L, 15L))
      } else {
        Seq(Seq[java.lang.Long](null, initial),
          Seq[java.lang.Long](initial, -1L, total, total, total + 7),
          Seq[java.lang.Long](total + 7, total + 15))
      }
      withResource(runningSumIterator(frameType, partitioned, batches)) { iter =>
        expected.foreach { rows =>
          withResource(iter.next()) { batch =>
            withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
              assertResult(rows.size)(host.getRowCount.toInt)
              rows.zipWithIndex.foreach { case (value, row) =>
                if (value == null) {
                  assert(host.isNullAt(row))
                } else {
                  assert(!host.isNullAt(row))
                  assertResult(value.longValue())(host.getLong(row))
                }
              }
            }
          }
        }
        assert(iter.isEmpty)
      }
    }

    test(s"ANSI running sum rejects full prefix overflow: $frameType " +
        s"partitioned=$partitioned negative=$negative") {
      val initial = if (negative) Long.MinValue else Long.MaxValue
      val increment = if (negative) -1L else 1L
      val batches = Seq(
        (Seq(0), Seq[java.lang.Long](initial)),
        (Seq(0, 0, 0, 1), Seq[java.lang.Long](null, increment, -increment, 0L)))
      withResource(runningSumIterator(frameType, partitioned, batches)) { iter =>
        withResource(iter.next()) { batch =>
          assertResult(1)(batch.numRows())
        }
        intercept[ArithmeticException] {
          withResource(iter.next()) { _ => () }
        }
      }
    }
  }

  for (frameType <- Seq(RowFrame, RangeFrame); partitioned <- Seq(false, true)) {
    test(s"ANSI running sum handles GpuSplitAndRetryOOM: $frameType partitioned=$partitioned") {
      val batches = Seq(
        (Seq(0, 0, 0, 0), Seq[java.lang.Long](Long.MinValue, 0L, Long.MaxValue, 1L)))
      val expected = Seq(
        Seq(Long.MinValue, Long.MinValue),
        Seq(-1L, 0L))
      withResource(runningSumIterator(frameType, partitioned, batches)) { iter =>
        // Materialize the single input batch before injecting OOM so the retry splits inside
        // computeRunningAndClose rather than failing during lazy test batch creation.
        assert(iter.hasNext)
        RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
          RmmSpark.OomInjectionType.GPU.ordinal, 0)
        expected.foreach { rows =>
          withResource(iter.next()) { batch =>
            withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
              assertResult(rows.size)(host.getRowCount.toInt)
              rows.zipWithIndex.foreach { case (value, row) =>
                assert(!host.isNullAt(row))
                assertResult(value)(host.getLong(row))
              }
            }
          }
        }
        assert(iter.isEmpty)
      }
    }
  }

  for (partitioned <- Seq(false, true); negative <- Seq(false, true)) {
    test(s"ANSI running RANGE sum rejects intra-peer overflow: " +
        s"partitioned=$partitioned negative=$negative") {
      val carry = if (negative) 1L else -1L
      val edge = if (negative) Long.MinValue else Long.MaxValue
      val over = if (negative) -2L else 2L
      // Peer total is carry + edge + over + cancel == edge (valid), while the intermediate
      // prefix carry + edge + over overflows by 1.
      val cancel = carry
      val batches = Seq(
        (Seq(0), Seq(0L), Seq[java.lang.Long](carry)),
        (Seq(0, 0, 0), Seq(1L, 1L, 1L), Seq[java.lang.Long](edge, over, cancel)))
      withResource(runningSumIteratorWithOrders(RangeFrame, partitioned, batches)) { iter =>
        withResource(iter.next()) { batch =>
          assertResult(1)(batch.numRows())
        }
        intercept[ArithmeticException] {
          withResource(iter.next()) { _ => () }
        }
      }
    }
  }

  for (partitioned <- Seq(false, true)) {
    test(s"ANSI running RANGE sum projects valid peer groups and preserves nulls: " +
        s"partitioned=$partitioned") {
      val batches = Seq(
        (Seq(0, 0, 0), Seq(0L, 0L, 1L), Seq[java.lang.Long](null, null, -1L)),
        (Seq(0, 0, 0, 0, 0), Seq(2L, 2L, 2L, 3L, 3L),
          Seq[java.lang.Long](Long.MaxValue, -1L, 2L, null, null)),
        (Seq(1, 1, 1), Seq(4L, 4L, 4L), Seq[java.lang.Long](null, -5L, null)))
      val lastPeer = if (partitioned) -5L else Long.MaxValue - 5L
      val expected = Seq(
        Seq[java.lang.Long](null, null, -1L),
        Seq[java.lang.Long](Long.MaxValue, Long.MaxValue, Long.MaxValue,
          Long.MaxValue, Long.MaxValue),
        Seq[java.lang.Long](lastPeer, lastPeer, lastPeer))
      withResource(runningSumIteratorWithOrders(RangeFrame, partitioned, batches)) { iter =>
        expected.foreach { rows =>
          withResource(iter.next()) { batch =>
            withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
              assertResult(rows.size)(host.getRowCount.toInt)
              rows.zipWithIndex.foreach { case (value, row) =>
                if (value == null) {
                  assert(host.isNullAt(row))
                } else {
                  assert(!host.isNullAt(row))
                  assertResult(value.longValue())(host.getLong(row))
                }
              }
            }
          }
        }
        assert(iter.isEmpty)
      }
    }

    test(s"ANSI running RANGE sum restores fixer state on late GpuSplitAndRetryOOM: " +
        s"partitioned=$partitioned") {
      val batches = Seq(
        (Seq(0), Seq(0L), Seq[java.lang.Long](10L)),
        (Seq(0, 0, 0, 0), Seq(1L, 2L, 3L, 4L), Seq[java.lang.Long](1L, 2L, 3L, 4L)))
      val expected = Seq(10L, 11L, 13L, 16L, 20L)
      (0 to 12).foreach { skipCount =>
        withResource(runningSumIteratorWithOrders(RangeFrame, partitioned, batches)) { iter =>
          val actual = scala.collection.mutable.ArrayBuffer[Long]()
          withResource(iter.next()) { batch1 =>
            withResource(batch1.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
              (0 until host.getRowCount.toInt).foreach(i => actual += host.getLong(i))
            }
          }
          // Materialize batch 2 before injecting OOM at varying allocation offsets so both
          // pre-fixUp and post-fixUp (peer projection) retries are exercised.
          assert(iter.hasNext)
          RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
            RmmSpark.OomInjectionType.GPU.ordinal, skipCount)
          while (iter.hasNext) {
            withResource(iter.next()) { batch =>
              withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
                (0 until host.getRowCount.toInt).foreach(i => actual += host.getLong(i))
              }
            }
          }
          assertResult(expected)(actual.toSeq)
        }
      }
    }
  }

  test("SumBinaryFixer validates input type and honors isAnsi cast options") {
    intercept[IllegalArgumentException] {
      new SumBinaryFixer(LongType, isAnsi = true, LongType)
    }
    val overflowValue = BigInteger.valueOf(Long.MaxValue).add(BigInteger.ONE)
    withResource(new SumBinaryFixer(LongType, isAnsi = false, DecimalType(38, 0))) { fixer =>
      withResource(ColumnVector.decimalFromBigInt(0, overflowValue)) { unfixed =>
        withResource(fixer.fixUp(Right(false), None, unfixed)) { fixed =>
          withResource(fixed.copyToHost()) { host =>
            assertResult(1)(host.getRowCount.toInt)
            assertResult(Long.MinValue)(host.getLong(0))
          }
        }
      }
    }
  }

  private def runningDecimalSumIterator(
      frameType: FrameType,
      dt: DecimalType,
      isAnsi: Boolean,
      batches: Seq[(Seq[Int], Seq[BigInteger])]): GpuRunningWindowIterator = {
    val partSpec = Seq(GpuBoundReference(0, IntegerType, nullable = false)(ExprId(0), "part"))
    val order = Seq(SortOrder(
      GpuBoundReference(1, LongType, nullable = false)(ExprId(1), "order"), Ascending))
    val value = GpuBoundReference(2, dt, nullable = true)(ExprId(2), "value")
    val frame = GpuSpecifiedWindowFrame(frameType,
      GpuSpecialFrameBoundary(UnboundedPreceding), GpuSpecialFrameBoundary(CurrentRow))
    val spec = GpuWindowSpecDefinition(partSpec, order, frame)
    val sum = GpuWindowExpression(
      GpuSum(value, dt, failOnErrorOverride = isAnsi, forceWindowSumToNotBeReplaced = true),
      spec)
    val starts = batches.map(_._2.size).scanLeft(0)(_ + _)
    val input = batches.iterator.zip(starts.iterator).map { case ((parts, values), start) =>
      withResource(ColumnVector.fromBoxedInts(parts.map(Int.box): _*)) { partCol =>
        withResource(ColumnVector.fromBoxedLongs(
          (start until start + values.size).map(i => Long.box(i.toLong)): _*)) { orderCol =>
          withResource(ColumnVector.decimalFromBigInt(0, values: _*)) { valCol =>
            withResource(new Table(partCol, orderCol, valCol)) { table =>
              GpuColumnVector.from(table, Array[DataType](IntegerType, LongType, dt))
            }
          }
        }
      }
    }
    new GpuRunningWindowIterator(input, Seq(GpuAlias(sum, "sum")()), partSpec,
      order, Array(dt), NoopMetric, NoopMetric, NoopMetric)
  }

  for (frameType <- Seq(RowFrame, RangeFrame); isAnsi <- Seq(false, true)) {
    test(s"decimal running sum checks full prefixes: $frameType ansi=$isAnsi") {
      val dt = DecimalType(38, 0)
      val negNine = new BigInteger("-9" + "0" * 37)
      val six = new BigInteger("6" + "0" * 37)
      val batches = Seq(
        (Seq(0), Seq(negNine)),
        (Seq(0, 0), Seq(six, six)))
      val expected = Seq(
        Seq(new JBigDecimal("-9" + "0" * 37)),
        Seq(new JBigDecimal("-3" + "0" * 37), new JBigDecimal("3" + "0" * 37)))
      withResource(runningDecimalSumIterator(frameType, dt, isAnsi, batches)) { iter =>
        expected.foreach { rows =>
          withResource(iter.next()) { batch =>
            withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
              assertResult(rows.size)(host.getRowCount.toInt)
              rows.zipWithIndex.foreach { case (expectedVal, row) =>
                assert(!host.isNullAt(row))
                assertResult(expectedVal)(host.getBase.getBigDecimal(row))
              }
            }
          }
        }
        assert(iter.isEmpty)
      }
    }

    test(s"decimal running sum handles full prefix overflow: $frameType ansi=$isAnsi") {
      val dt = DecimalType(38, 0)
      val six = new BigInteger("6" + "0" * 37)
      val batches = Seq(
        (Seq(0), Seq(six)),
        (Seq(0), Seq(six)))
      withResource(runningDecimalSumIterator(frameType, dt, isAnsi, batches)) { iter =>
        withResource(iter.next()) { batch =>
          withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
            assertResult(1)(host.getRowCount.toInt)
            assertResult(new JBigDecimal("6" + "0" * 37))(host.getBase.getBigDecimal(0))
          }
        }
        if (isAnsi) {
          intercept[ArithmeticException] {
            withResource(iter.next()) { _ => () }
          }
        } else {
          withResource(iter.next()) { batch =>
            withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
              assertResult(1)(host.getRowCount.toInt)
              assert(host.isNullAt(0))
            }
          }
          assert(iter.isEmpty)
        }
      }
    }
  }

  private def buildLargeBatchForBoundedWindow() = {
    // Build a batch with 8 rows to have enough data for bounded window with preceding/following
    val windowTable = new Table.TestBuilder()
      .column(1.asInstanceOf[java.lang.Integer], 2, 3, 4, 5, 6, 7, 8)
      .column(10L.asInstanceOf[java.lang.Long], 20L, 30L, 40L, 50L, 60L, 70L, 80L)
      .build()
    withResource(windowTable) { tbl =>
      GpuColumnVector.from(tbl, Seq(IntegerType, LongType).toArray[DataType])
    }
  }

  test("batched bounded window handles GpuRetryOOM") {
    // Create a bounded window frame: ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING
    val boundedFrame = GpuSpecifiedWindowFrame(
      RowFrame,
      GpuLiteral.create(-2, IntegerType),
      GpuLiteral.create(2, IntegerType))
    val spec = GpuWindowSpecDefinition(Seq.empty, Seq.empty, boundedFrame)
    val count = GpuWindowExpression(GpuCount(Seq(GpuLiteral.create(1, IntegerType))), spec)

    var oomRetriedForCacheConcat = false
    // Create the iterator with bounded window (minPreceding=-2, maxFollowing=2)
    val it = new GpuBatchedBoundedWindowIterator(
      input = Seq(buildLargeBatchForBoundedWindow(), buildLargeBatchForBoundedWindow()).iterator,
      boundWindowOps = Seq(GpuAlias(count, "count")()),
      boundPartitionSpec = Seq.empty,
      boundOrderSpec = Seq.empty,
      outputTypes = Array(DataTypes.LongType),
      minPreceding = -2,
      maxFollowing = 2,
      numOutputBatches = NoopMetric,
      numOutputRows = NoopMetric,
      opTime = NoopMetric
    ) { // override the 3 methods who support oom-retry.
      override def getNextInputBatchWithRetry: SpillableColumnarBatch = {
        if (hasCache) {
          // Inject a retry OOM when needing to concat the cache and the input batch.
          RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
            RmmSpark.OomInjectionType.GPU.ordinal, 0)
          oomRetriedForCacheConcat = true
        }
        super.getNextInputBatchWithRetry
      }

      override def computeWindowWithRetry(scb: SpillableColumnarBatch): SpillableColumnarBatch = {
        // Inject a retry OOM for the window computation
        RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
          RmmSpark.OomInjectionType.GPU.ordinal, 0)
        super.computeWindowWithRetry(scb)
      }

      override def trimWithRetry(scb: SpillableColumnarBatch, offTheTop: Int,
          offTheBottom: Int): ColumnarBatch = {
        // Inject a retry OOM for the trimming operation
        RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
          RmmSpark.OomInjectionType.GPU.ordinal, 0)
        super.trimWithRetry(scb, offTheTop, offTheBottom)
      }
    }

    try {
      withResource(it.next()) { batch =>
        // we expect 6 output rows for the first input batch
        assertResult(6)(batch.numRows())
        assertResult(1)(batch.numCols())
        // Verify the count values for bounded window
        // Row 0: count of rows in range [max(0,0-2), min(7,0+2)] = [0,2] = 3 rows
        // Row 1: count of rows in range [max(0,1-2), min(7,1+2)] = [0,3] = 4 rows
        // Row 2: count of rows in range [max(0,2-2), min(7,2+2)] = [0,4] = 5 rows
        // Row 3-4: count of 5 rows (full window)
        // Row 5: count of rows in range [3,7] = 5 rows
        // Row 6-7: unprocessed for next batch
        withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
          assertResult(6)(hostCol.getRowCount)
          val expectedCounts = Seq(3L, 4L, 5L, 5L, 5L, 5L)
          (0 until hostCol.getRowCount.toInt).foreach { row =>
            assertResult(expectedCounts(row))(hostCol.getLong(row))
          }
        }
      }
      withResource(it.next()) { batch => // second batch
        // we expect 10 (=8+2) output rows for the second last) input batch.
        assertResult(10)(batch.numRows())
        assertResult(1)(batch.numCols())
        // Verify the count values for bounded window,
        // Row 0-1: count of 5 rows for rows from the cache (full window with
        //          preceding and unprocessed rows from the previous rows)
        // Row 2-6: count of 5 rows for rows from the input batch (full window with
        //          preceding and unprocessed rows from the previous rows)
        // Row 7: count of rows in range [5,9] = 5 rows
        // Row 8: count of rows in range [6,9] = 4 rows
        // Row 9: count of rows in range [7,9] = 3 rows
        withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
          assertResult(10)(hostCol.getRowCount)
          val expectedCounts = Seq(5L, 5L, 5L, 5L, 5L, 5L, 5L, 5L, 4L, 3L)
          (0 until hostCol.getRowCount.toInt).foreach { row =>
            assertResult(expectedCounts(row))(hostCol.getLong(row))
          }
        }
      }

      assert(!it.hasNext) // Iterator should be exhausted
      assert(oomRetriedForCacheConcat)
    } finally {
      it.clearCached()
    }
  }

  test("batched bounded window handles GpuSplitAndRetryOOM") {
    // GpuSplitAndRetryOOM should propagate since we use withRetryNoSplit (no split policy)
    val boundedFrame = GpuSpecifiedWindowFrame(
      RowFrame,
      GpuLiteral.create(-2, IntegerType),
      GpuLiteral.create(2, IntegerType))
    val spec = GpuWindowSpecDefinition(Seq.empty, Seq.empty, boundedFrame)
    val count = GpuWindowExpression(GpuCount(Seq(GpuLiteral.create(1, IntegerType))), spec)

    val it = new GpuBatchedBoundedWindowIterator(
      input = Seq(buildLargeBatchForBoundedWindow()).iterator,
      boundWindowOps = Seq(GpuAlias(count, "count")()),
      boundPartitionSpec = Seq.empty,
      boundOrderSpec = Seq.empty,
      outputTypes = Array(DataTypes.LongType),
      minPreceding = -2,
      maxFollowing = 2,
      numOutputBatches = NoopMetric,
      numOutputRows = NoopMetric,
      opTime = NoopMetric
    )

    try {
      RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)

      // GpuSplitAndRetryOOM should be thrown since withRetryNoSplit doesn't support splitting
      assertThrows[GpuSplitAndRetryOOM] {
        it.next()
      }
    } finally {
      it.clearCached()
    }
  }
}
