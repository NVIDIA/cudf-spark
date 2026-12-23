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

import java.math.{BigDecimal, BigInteger}

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{ColumnVector, CudfException, Rmm, Table}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark
import org.mockito.Mockito._
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.sql.catalyst.expressions.{AttributeReference, ExprId}
import org.apache.spark.sql.catalyst.expressions.aggregate.Final
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.aggregate.{CudfAggregate, CudfSum, CudfSumOverflow, GpuAggregateExpression, GpuBasicMax, GpuBasicSum, GpuDecimal128Average, GpuDecimal128Sum}
import org.apache.spark.sql.types.{BooleanType, DataType, DecimalType, IntegerType, LongType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class HashAggregateRetrySuite
    extends RmmSparkRetrySuiteBase
        with MockitoSugar {
  private def buildReductionBatch(): SpillableColumnarBatch = {
    val reductionTable = new Table.TestBuilder()
      .column(5L, null.asInstanceOf[java.lang.Long], 3L, 1L)
      .build()
    withResource(reductionTable) { tbl =>
      val cb = GpuColumnVector.from(tbl, Seq(LongType).toArray[DataType])
      spy(SpillableColumnarBatch(cb, -1))
    }
  }

  private def buildGroupByBatch(): SpillableColumnarBatch = {
    val groupByTable = new Table.TestBuilder()
        .column(5, null.asInstanceOf[java.lang.Integer], 1, 1)
        .column(1L.asInstanceOf[java.lang.Long], 2L, 3L, 4L)
        .build()
    withResource(groupByTable) { tbl =>
      val cb = GpuColumnVector.from(tbl, Seq(IntegerType, LongType).toArray[DataType])
      spy(SpillableColumnarBatch(cb, -1))
    }
  }

  def doReduction(input: SpillableColumnarBatch): SpillableColumnarBatch = {
    val mockMetrics = mock[GpuHashAggregateMetrics]
    when(mockMetrics.opTime).thenReturn(NoopMetric)
    when(mockMetrics.concatTime).thenReturn(NoopMetric)
    when(mockMetrics.numAggOps).thenReturn(NoopMetric)
    val aggHelper = spy(new AggHelper(
      Seq.empty, Seq.empty, Seq.empty,
      forceMerge = false, new SQLConf(), isSorted = false, Map.empty[String, GpuMetric]))

    // mock out a reduction on the first column
    val aggs = new ArrayBuffer[CudfAggregate]()
    val aggOrdinals = new ArrayBuffer[Int]()
    aggs.append(new CudfSum(LongType))
    aggOrdinals.append(0)
    when(aggHelper.cudfAggregates).thenReturn(aggs)
    when(aggHelper.aggOrdinals).thenReturn(aggOrdinals)

    // attempt a cuDF reduction
    GpuAggregateIterator.aggregate(
      aggHelper, input, mockMetrics)
  }

  def makeGroupByAggHelper(forceMerge: Boolean): AggHelper = {
    val aggHelper = spy(new AggHelper(
      Seq.empty, Seq.empty, Seq.empty,
      forceMerge = forceMerge, new SQLConf(),
      isSorted = false, Map.empty[String, GpuMetric]))

    // mock out a group by with the first column as key, and second column
    // as a group by sum
    val groupingOrdinals = new Array[Int](1)
    groupingOrdinals(0) = 0 // groupby the 0th column
    val aggs = new ArrayBuffer[CudfAggregate]()
    aggs.append(new CudfSum(LongType))
    val aggOrdinals = new ArrayBuffer[Int]()
    aggOrdinals.append(1)
    val postStepDataTypes = new ArrayBuffer[DataType]()
    postStepDataTypes.append(IntegerType) // group by col
    postStepDataTypes.append(aggs(0).dataType) // sum

    when(aggHelper.cudfAggregates).thenReturn(aggs)
    when(aggHelper.aggOrdinals).thenReturn(aggOrdinals)
    when(aggHelper.groupingOrdinals).thenReturn(groupingOrdinals)
    when(aggHelper.postStepDataTypes).thenReturn(postStepDataTypes)
    aggHelper
  }

  def doGroupBy(
      input: SpillableColumnarBatch,
      forceMerge: Boolean = false): SpillableColumnarBatch = {
    val mockMetrics = mock[GpuHashAggregateMetrics]
    when(mockMetrics.opTime).thenReturn(NoopMetric)
    when(mockMetrics.concatTime).thenReturn(NoopMetric)
    when(mockMetrics.numAggOps).thenReturn(NoopMetric)

    // attempt a cuDF group by
    GpuAggregateIterator.aggregate(
      makeGroupByAggHelper(forceMerge = false),
      input,
      mockMetrics)
  }

  test("computeAndAggregate reduction with retry") {
    val reductionBatch = buildReductionBatch()
    withResource(reductionBatch.incRefCount()) { _ =>
      RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = doReduction(reductionBatch)
      withResource(result) { spillable =>
        withResource(spillable.getColumnarBatch) { cb =>
          assertResult(1)(cb.numRows)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
          withResource(gcv.getBase.copyToHost()) { hcv =>
            assertResult(9)(hcv.getLong(0))
          }
        }
      }
      // we need to request a ColumnarBatch twice here for the retry
      // why is this invoking the underlying method
      verify(reductionBatch, times(2)).getColumnarBatch
    }
  }

  test("computeAndAggregate reduction with two retries") {
    val reductionBatch = buildReductionBatch()
    withResource(reductionBatch.incRefCount()) { _ =>
      RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 2,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = doReduction(reductionBatch)
      withResource(result) { spillable =>
        withResource(spillable.getColumnarBatch) { cb =>
          assertResult(1)(cb.numRows)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
          withResource(gcv.getBase.copyToHost()) { hcv =>
            assertResult(9)(hcv.getLong(0))
          }
        }
      }
      // we need to request a ColumnarBatch three times, because of 1 regular attempt,
      // and two retries
      verify(reductionBatch, times(3)).getColumnarBatch
    }
  }

  test("computeAndAggregate reduction with cudf exception") {
    val reductionBatch = buildReductionBatch()
    withResource(reductionBatch.incRefCount()) { _ =>
      RmmSpark.forceCudfException(RmmSpark.getCurrentThreadId)
      assertThrows[CudfException] {
        doReduction(reductionBatch)
      }
      // columnar batch was obtained once, but since this was not a retriable exception
      // we don't retry it
      verify(reductionBatch, times(1)).getColumnarBatch
    }
  }

  test("computeAndAggregate group by with retry") {
    val groupByBatch = buildGroupByBatch()
    withResource(groupByBatch.incRefCount()) { _ =>
      RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = doGroupBy(groupByBatch)
      withResource(result) { spillable =>
        withResource(spillable.getColumnarBatch) { cb =>
          assertResult(3)(cb.numRows)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
          val aggv = cb.column(1).asInstanceOf[GpuColumnVector]
          var rowsLeftToMatch = 3
          withResource(aggv.getBase.copyToHost()) { aggvh =>
            withResource(gcv.getBase.copyToHost()) { grph =>
              (0 until 3).foreach { row =>
                if (grph.isNull(row)) {
                  assertResult(2L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                } else if (grph.getInt(row) == 5) {
                  assertResult(1L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                } else if (grph.getInt(row) == 1) {
                  assertResult(7L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                }
              }
            }
          }
          assertResult(0)(rowsLeftToMatch)
        }
      }
      // we need to request a ColumnarBatch twice here for the retry
      verify(groupByBatch, times(2)).getColumnarBatch
    }
  }

  test("computeAndAggregate reduction with split and retry") {
    val reductionBatch = buildReductionBatch()
    withResource(reductionBatch.incRefCount()) { _ =>
      RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = doReduction(reductionBatch)
      withResource(result) { spillable =>
        withResource(spillable.getColumnarBatch) { cb =>
          assertResult(1)(cb.numRows)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]

          withResource(gcv.getBase.copyToHost()) { hcv =>
            assertResult(9L)(hcv.getLong(0))
          }
        }
      }
      // the second time we access this batch is to split it
      verify(reductionBatch, times(2)).getColumnarBatch
    }
  }

  test("computeAndAggregate group by with split retry") {
    val groupByBatch = buildGroupByBatch()
    withResource(groupByBatch.incRefCount()) { _ =>
      RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = doGroupBy(groupByBatch)
      withResource(result) { spillable =>
        withResource(spillable.getColumnarBatch) { cb =>
          assertResult(3)(cb.numRows)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
          val aggv = cb.column(1).asInstanceOf[GpuColumnVector]
          var rowsLeftToMatch = 3
          withResource(aggv.getBase.copyToHost()) { aggvh =>
            withResource(gcv.getBase.copyToHost()) { grph =>
              (0 until 3).foreach { row =>
                if (grph.isNull(row)) {
                  assertResult(2L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                } else if (grph.getInt(row) == 5) {
                  assertResult(1L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                } else if (grph.getInt(row) == 1) {
                  assertResult(7L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                }
              }
            }
          }
          assertResult(0)(rowsLeftToMatch)
        }
      }
      // the second time we access this batch is to split it
      verify(groupByBatch, times(2)).getColumnarBatch
    }
  }

  test("computeAndAggregate group by with retry and forceMerge") {
    // with forceMerge we expect 1 batch to be returned at all costs
    val groupByBatch = buildGroupByBatch()
    withResource(groupByBatch.incRefCount()) { _ =>
      // we force a split because that would cause us to compute two aggs
      RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = doGroupBy(groupByBatch, forceMerge = true)
      withResource(result) { spillable =>
        withResource(spillable.getColumnarBatch) { cb =>
          assertResult(3)(cb.numRows)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
          val aggv = cb.column(1).asInstanceOf[GpuColumnVector]
          var rowsLeftToMatch = 3
          withResource(aggv.getBase.copyToHost()) { aggvh =>
            withResource(gcv.getBase.copyToHost()) { grph =>
              (0 until 3).foreach { row =>
                if (grph.isNull(row)) {
                  assertResult(2L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                } else if (grph.getInt(row) == 5) {
                  assertResult(1L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                } else if (grph.getInt(row) == 1) {
                  assertResult(7L)(aggvh.getLong(row))
                  rowsLeftToMatch -= 1
                }
              }
            }
          }
          assertResult(0)(rowsLeftToMatch)
        }
      }
      // we need to request a ColumnarBatch twice here for the retry
      verify(groupByBatch, times(2)).getColumnarBatch
    }
  }

  private def noopMetrics(): GpuHashAggregateMetrics = GpuHashAggregateMetrics(
    NoopMetric, NoopMetric, NoopMetric, NoopMetric, NoopMetric,
    NoopMetric, NoopMetric, NoopMetric, NoopMetric, NoopMetric,
    NoopMetric, NoopMetric, NoopMetric)

  private def runSumOverflowMerge(
      helper: AggHelper,
      batch: ColumnarBatch): SpillableColumnarBatch = {
    GpuAggregateIterator.computeAggregateAndClose(noopMetrics(), batch, helper)
  }

  test("CudfSumOverflow supportsReAggregation contract") {
    assert(!new CudfSumOverflow(LongType).supportsReAggregation)
    assert(new CudfSum(LongType).supportsReAggregation)
  }

  test("CudfSumOverflow ANSI Long reduction and groupBy split-and-retry OOM") {
    val allocBefore = Rmm.getTotalBytesAllocated
    val valAttr = AttributeReference("v", LongType, nullable = true)()
    val sumFn = GpuBasicSum(valAttr, LongType, failOnErrorOverride = true)
    val aggExpr = GpuAggregateExpression(sumFn, Final, isDistinct = false, None, ExprId(101))

    // 1. Ungrouped reduction with split-and-retry OOM
    val redHelper = new AggHelper(
      sumFn.aggBufferAttributes, Seq.empty, Seq(aggExpr),
      forceMerge = true, new SQLConf(), isSorted = false, Map.empty)
    val redBatch = withResource(ColumnVector.fromBoxedLongs(10L, null, 20L, 30L)) { col =>
      new ColumnarBatch(Array(GpuColumnVector.from(col.incRefCount(), LongType)), 4)
    }
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    withResource(runSumOverflowMerge(redHelper, redBatch)) { sp =>
      withResource(sp.getColumnarBatch()) { cb =>
        assertResult(1)(cb.numRows())
        withResource(cb.column(0).asInstanceOf[GpuColumnVector].getBase.copyToHost()) { h =>
          assertResult(60L)(h.getLong(0))
        }
      }
    }

    // 2. GroupBy with split-and-retry OOM (including all-null group)
    val keyAttr = AttributeReference("k", IntegerType, nullable = true)()
    val grpHelper = new AggHelper(
      Seq(keyAttr) ++ sumFn.aggBufferAttributes, Seq(keyAttr), Seq(aggExpr),
      forceMerge = true, new SQLConf(), isSorted = false, Map.empty)
    val grpBatch = withResource(ColumnVector.fromInts(1, 2, 1, 2)) { kCol =>
      withResource(ColumnVector.fromBoxedLongs(5L, null, 7L, null)) { vCol =>
        new ColumnarBatch(Array(
          GpuColumnVector.from(kCol.incRefCount(), IntegerType),
          GpuColumnVector.from(vCol.incRefCount(), LongType)), 4)
      }
    }
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    withResource(runSumOverflowMerge(grpHelper, grpBatch)) { sp =>
      withResource(sp.getColumnarBatch()) { cb =>
        assertResult(2)(cb.numRows())
        val keyVec = cb.column(0).asInstanceOf[GpuColumnVector].getBase
        val sumVec = cb.column(1).asInstanceOf[GpuColumnVector].getBase
        withResource(keyVec.copyToHost()) { hKeys =>
          withResource(sumVec.copyToHost()) { hSums =>
            val map = (0 until 2).map { i =>
              hKeys.getInt(i) -> (if (hSums.isNull(i)) None else Some(hSums.getLong(i)))
            }.toMap
            assertResult(Map(1 -> Some(12L), 2 -> None))(map)
          }
        }
      }
    }

    // 3. Cancelling ANSI BIGINT sums across split halves must NOT false-throw:
    //    Half 0 = [-Long.MaxValue, 0], Half 1 = [Long.MaxValue, Long.MaxValue] -> +Long.MaxValue
    val cancelRedBatch = withResource(
      ColumnVector.fromLongs(-Long.MaxValue, 0L, Long.MaxValue, Long.MaxValue)) { col =>
      new ColumnarBatch(Array(GpuColumnVector.from(col.incRefCount(), LongType)), 4)
    }
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    withResource(runSumOverflowMerge(redHelper, cancelRedBatch)) { sp =>
      withResource(sp.getColumnarBatch()) { cb =>
        assertResult(1)(cb.numRows())
        withResource(cb.column(0).asInstanceOf[GpuColumnVector].getBase.copyToHost()) { h =>
          assertResult(Long.MaxValue)(h.getLong(0))
        }
      }
    }

    // 4. All-null reduction with split-and-retry OOM -> NULL
    val nullRedBatch = withResource(
      ColumnVector.fromBoxedLongs(null, null, null, null)) { col =>
      new ColumnarBatch(Array(GpuColumnVector.from(col.incRefCount(), LongType)), 4)
    }
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    withResource(runSumOverflowMerge(redHelper, nullRedBatch)) { sp =>
      withResource(sp.getColumnarBatch()) { cb =>
        assertResult(1)(cb.numRows())
        withResource(cb.column(0).asInstanceOf[GpuColumnVector].getBase.copyToHost()) { h =>
          assert(h.isNull(0))
        }
      }
    }

    // 5. GroupBy cancelling sums across halves (overflow in half 1 for key 1, overflow in half 0
    //    for key 2, all-null for key 3, half-null for key 4)
    val cancelGrpBatch = withResource(
      ColumnVector.fromInts(1, 1, 2, 2, 3, 4, 1, 1, 2, 2, 3, 4)) { kCol =>
      withResource(ColumnVector.fromBoxedLongs(
        -Long.MaxValue, 0L, Long.MaxValue, Long.MaxValue, null, null,
        Long.MaxValue, Long.MaxValue, -Long.MaxValue, 0L, null, 42L)) { vCol =>
        new ColumnarBatch(Array(
          GpuColumnVector.from(kCol.incRefCount(), IntegerType),
          GpuColumnVector.from(vCol.incRefCount(), LongType)), 12)
      }
    }
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    withResource(runSumOverflowMerge(grpHelper, cancelGrpBatch)) { sp =>
      withResource(sp.getColumnarBatch()) { cb =>
        assertResult(4)(cb.numRows())
        val map = withResource(cb.column(0).asInstanceOf[GpuColumnVector].getBase.copyToHost()) {
          hKeys =>
            withResource(cb.column(1).asInstanceOf[GpuColumnVector].getBase.copyToHost()) { hSums =>
              (0 until 4).map { i =>
                hKeys.getInt(i) -> (if (hSums.isNull(i)) None else Some(hSums.getLong(i)))
              }.toMap
            }
        }
        assertResult(Map(
          1 -> Some(Long.MaxValue),
          2 -> Some(Long.MaxValue),
          3 -> None,
          4 -> Some(42L)))(map)
      }
    }

    // 6. True uncancelled ANSI overflow must still throw ArithmeticException without leaking memory
    val ovfBatch = withResource(ColumnVector.fromInts(1, 1, 2, 2)) { kCol =>
      withResource(ColumnVector.fromLongs(Long.MaxValue, Long.MaxValue, 1L, 2L)) { vCol =>
        new ColumnarBatch(Array(
          GpuColumnVector.from(kCol.incRefCount(), IntegerType),
          GpuColumnVector.from(vCol.incRefCount(), LongType)), 4)
      }
    }
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    intercept[ArithmeticException] {
      withResource(runSumOverflowMerge(grpHelper, ovfBatch)) { _ => () }
    }
    assertResult(allocBefore)(Rmm.getTotalBytesAllocated)
  }

  test("CudfSumOverflow DECIMAL128 split-and-retry OOM preserves cancellation and overflow") {
    val allocBefore = Rmm.getTotalBytesAllocated
    val dec38 = DecimalType(38, 0)
    val maxDec38 = new BigInteger("9" * 38)
    val sixE37 = new BigInteger("6" + "0" * 37)
    val keyAttr = AttributeReference("k", IntegerType, nullable = false)()
    val valAttr = AttributeReference("d", dec38, nullable = true)()
    val sumFn = GpuDecimal128Sum(valAttr, dec38, failOnErrorOverride = false,
      forceWindowSumToNotBeReplaced = false)
    val aggExpr = GpuAggregateExpression(sumFn, Final, isDistinct = false, None, ExprId(102))
    val grpHelper = new AggHelper(
      Seq(keyAttr) ++ sumFn.aggBufferAttributes, Seq(keyAttr), Seq(aggExpr),
      forceMerge = true, new SQLConf(), isSorted = false, Map.empty)

    // 88 rows -> half 0 (rows 0..43), half 1 (rows 44..87):
    // Key 1: 19*maxDec38 in half 0 + 19*1 in half 1 -> true overflow -> (None, false)
    // Key 2: empty (0, true) in half 0 + 42 in half 1 -> (Some(42), false)
    // Key 3: [-6e37, 0] in half 0 + [6e37, 6e37] (1.2e38 > 10^38-1) -> (Some(6e37), false)
    // Key 4: 20*(-maxDec38) in half 0 + 20*(+maxDec38) in half 1 (2^127 wraps) -> (Some(0), false)
    // Key 5: prior overflow (null, false) in half 0 + 10 in half 1 -> extOverflow -> (None, false)
    // Key 6: empty (0, true) in both halves -> (Some(0), true)
    val half0Keys = Array.fill(19)(1) ++ Array(2) ++ Array(3, 3) ++
      Array.fill(20)(4) ++ Array(5, 6)
    val half0Sums: Array[BigInteger] = Array.fill(19)(maxDec38) ++ Array(BigInteger.ZERO) ++
      Array(sixE37.negate(), BigInteger.ZERO) ++ Array.fill(20)(maxDec38.negate()) ++
      Array(null, BigInteger.ZERO)
    val half0Empties = Array.fill(19)(false) ++ Array(true) ++ Array(false, false) ++
      Array.fill(20)(false) ++ Array(false, true)

    val half1Keys = Array.fill(19)(1) ++ Array(2) ++ Array(3, 3) ++
      Array.fill(20)(4) ++ Array(5, 6)
    val half1Sums: Array[BigInteger] = Array.fill(19)(BigInteger.ONE) ++
      Array(BigInteger.valueOf(42L)) ++ Array(sixE37, sixE37) ++
      Array.fill(20)(maxDec38) ++ Array(BigInteger.TEN, BigInteger.ZERO)
    val half1Empties = Array.fill(19)(false) ++ Array(false) ++ Array(false, false) ++
      Array.fill(20)(false) ++ Array(false, true)

    val keys = half0Keys ++ half1Keys
    val sums = half0Sums ++ half1Sums
    val empties = half0Empties ++ half1Empties
    assertResult(88)(keys.length)

    val batch = withResource(ColumnVector.fromInts(keys: _*)) { kCol =>
      withResource(ColumnVector.decimalFromBigInt(0, sums: _*)) { dCol =>
        withResource(ColumnVector.fromBooleans(empties: _*)) { eCol =>
          new ColumnarBatch(Array(
            GpuColumnVector.from(kCol.incRefCount(), IntegerType),
            GpuColumnVector.from(dCol.incRefCount(), dec38),
            GpuColumnVector.from(eCol.incRefCount(), BooleanType)), keys.length)
        }
      }
    }

    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    val byKey = withResource(runSumOverflowMerge(grpHelper, batch)) { sp =>
      withResource(sp.getColumnarBatch()) { cb =>
        assertResult(6)(cb.numRows())
        withResource(cb.column(0).asInstanceOf[GpuColumnVector].getBase.copyToHost()) {
          hKeys =>
            withResource(cb.column(1).asInstanceOf[GpuColumnVector].getBase.copyToHost()) {
              hSums =>
                withResource(cb.column(2).asInstanceOf[GpuColumnVector].getBase.copyToHost()) {
                  hEmpty =>
                    (0 until 6).map { i =>
                      val s = if (hSums.isNull(i)) None else Some(hSums.getBigDecimal(i))
                      hKeys.getInt(i) -> ((s, hEmpty.getBoolean(i)))
                    }.toMap
                }
            }
        }
      }
    }
    assertResult((None, false))(byKey(1))
    assertResult((Some(new BigDecimal("42")), false))(byKey(2))
    assertResult((Some(new BigDecimal(sixE37)), false))(byKey(3))
    assertResult((Some(BigDecimal.ZERO), false))(byKey(4))
    assertResult((None, false))(byKey(5))
    assertResult((Some(BigDecimal.ZERO), true))(byKey(6))

    // ANSI DECIMAL(38, 0) cancelling reduction [-6e37, 0, 6e37, 6e37] must return 6e37 (no throw)
    val ansiSumFn = GpuDecimal128Sum(valAttr, dec38, failOnErrorOverride = true,
      forceWindowSumToNotBeReplaced = false)
    val ansiAggExpr = GpuAggregateExpression(ansiSumFn, Final, isDistinct = false, None,
      ExprId(103))
    val ansiRedHelper = new AggHelper(
      ansiSumFn.aggBufferAttributes, Seq.empty, Seq(ansiAggExpr),
      forceMerge = true, new SQLConf(), isSorted = false, Map.empty)
    val cancelRedBatch = withResource(
      ColumnVector.decimalFromBigInt(0, sixE37.negate(), BigInteger.ZERO, sixE37, sixE37)) { dCol =>
      withResource(ColumnVector.fromBooleans(false, false, false, false)) { eCol =>
        new ColumnarBatch(Array(
          GpuColumnVector.from(dCol.incRefCount(), dec38),
          GpuColumnVector.from(eCol.incRefCount(), BooleanType)), 4)
      }
    }
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    withResource(runSumOverflowMerge(ansiRedHelper, cancelRedBatch)) { sp =>
      withResource(sp.getColumnarBatch()) { cb =>
        assertResult(1)(cb.numRows())
        withResource(cb.column(0).asInstanceOf[GpuColumnVector].getBase.copyToHost()) { hSum =>
          assertResult(new BigDecimal(sixE37))(hSum.getBigDecimal(0))
        }
      }
    }

    // Mixed aggregates (GpuDecimal128Sum + GpuDecimal128Average + GpuBasicMax) under split OOM
    val avgFn = GpuDecimal128Average(valAttr, dec38, failOnError = false)
    val maxAttr = AttributeReference("m", IntegerType, nullable = true)()
    val maxFn = GpuBasicMax(maxAttr)
    val mixAggs = Seq(
      GpuAggregateExpression(sumFn, Final, isDistinct = false, None, ExprId(104)),
      GpuAggregateExpression(avgFn, Final, isDistinct = false, None, ExprId(105)),
      GpuAggregateExpression(maxFn, Final, isDistinct = false, None, ExprId(106)))
    val mixAttrs = Seq(keyAttr) ++ sumFn.aggBufferAttributes ++
      avgFn.aggBufferAttributes ++ maxFn.aggBufferAttributes
    val mixHelper = new AggHelper(
      mixAttrs, Seq(keyAttr), mixAggs,
      forceMerge = true, new SQLConf(), isSorted = false, Map.empty)
    // avgFn gets its own decimal values [-6e37, 1, 6e37, 6e37] (sum = 6e37 + 1) instead of
    // aliasing sumFn's column, so the two aggregates are verified independently.
    val mixBatch = withResource(ColumnVector.fromInts(1, 1, 1, 1)) { kCol =>
      withResource(ColumnVector.decimalFromBigInt(
          0, sixE37.negate(), BigInteger.ZERO, sixE37, sixE37)) { dCol =>
        withResource(ColumnVector.decimalFromBigInt(
            0, sixE37.negate(), BigInteger.ONE, sixE37, sixE37)) { dAvgCol =>
          withResource(ColumnVector.fromBooleans(false, false, false, false)) { eCol =>
            withResource(ColumnVector.fromLongs(1L, 1L, 1L, 1L)) { cCol =>
              withResource(ColumnVector.fromInts(10, 40, 20, 30)) { mCol =>
                new ColumnarBatch(Array(
                  GpuColumnVector.from(kCol.incRefCount(), IntegerType),
                  GpuColumnVector.from(dCol.incRefCount(), dec38),
                  GpuColumnVector.from(eCol.incRefCount(), BooleanType),
                  GpuColumnVector.from(dAvgCol.incRefCount(), dec38),
                  GpuColumnVector.from(cCol.incRefCount(), LongType),
                  GpuColumnVector.from(mCol.incRefCount(), IntegerType)), 4)
              }
            }
          }
        }
      }
    }
    RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    withResource(runSumOverflowMerge(mixHelper, mixBatch)) { sp =>
      withResource(sp.getColumnarBatch()) { cb =>
        assertResult(1)(cb.numRows())
        withResource(cb.column(1).asInstanceOf[GpuColumnVector].getBase.copyToHost()) { hSum =>
          assertResult(new BigDecimal(sixE37))(hSum.getBigDecimal(0))
        }
        withResource(cb.column(3).asInstanceOf[GpuColumnVector].getBase.copyToHost()) { hAvgSum =>
          assertResult(new BigDecimal(sixE37.add(BigInteger.ONE)))(hAvgSum.getBigDecimal(0))
        }
        withResource(cb.column(4).asInstanceOf[GpuColumnVector].getBase.copyToHost()) { hCount =>
          assertResult(4L)(hCount.getLong(0))
        }
        withResource(cb.column(5).asInstanceOf[GpuColumnVector].getBase.copyToHost()) { hMax =>
          assertResult(40)(hMax.getInt(0))
        }
      }
    }
    assertResult(allocBefore)(Rmm.getTotalBytesAllocated)
  }
}
