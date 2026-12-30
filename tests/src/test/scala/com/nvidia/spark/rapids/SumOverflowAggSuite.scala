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

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, ObjectInputStream, ObjectOutputStream}
import java.math.{BigDecimal, BigInteger}

import ai.rapids.cudf.{ColumnVector => CudfColumnVector, DType, GroupByAggregation, HostColumnVector, ReductionAggregation, Rmm, Table}
import com.nvidia.spark.rapids.Arm.withResource

import org.apache.spark.SparkConf
import org.apache.spark.sql.{DataFrame, Row, SparkSession}
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, ExprId}
import org.apache.spark.sql.catalyst.expressions.aggregate.{Partial, PartialMerge}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanExec, QueryStageExec}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.aggregate.{CudfSumOverflow, GpuDecimal128Average, GpuDecimalSumOverflow, GpuExtractSumOverflow, GpuIsSumOverflowEmpty}
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch

class SumOverflowAggSuite extends SparkQueryCompareTestSuite {

  private def extractGpuAggs(plan: SparkPlan): Seq[GpuHashAggregateExec] = {
    val root = plan match {
      case a: AdaptiveSparkPlanExec => a.executedPlan
      case other => other
    }
    root.collect {
      case g: GpuHashAggregateExec => Seq(g)
      case q: QueryStageExec => extractGpuAggs(q.plan)
    }.flatten
  }

  private def hasCudfSumOverflow(plan: SparkPlan): Boolean = {
    extractGpuAggs(plan).exists { agg =>
      agg.aggregateExpressions.exists { ae =>
        val fn = ae.aggregateFunction
        fn.updateAggregates.exists(_.isInstanceOf[CudfSumOverflow]) ||
          fn.mergeAggregates.exists(_.isInstanceOf[CudfSumOverflow])
      }
    }
  }

  private def assertCpuAndGpuRowsEqual(
      conf: SparkConf,
      query: SparkSession => DataFrame): Unit = {
    val cpuRows = withCpuSparkSession(spark => query(spark).collect(), conf)
    val (gpuRows, usedSumOverflow) = withGpuSparkSession(spark => {
      val df = query(spark)
      val rows = df.collect()
      val used = hasCudfSumOverflow(df.queryExecution.executedPlan)
      (rows, used)
    }, conf)
    assert(usedSumOverflow, "Expected query plan to execute CudfSumOverflow on GPU")
    compareResults(sort = true, floatEpsilon = 0.0, fromCpu = cpuRows, fromGpu = gpuRows)
  }

  private def findArithmeticCause(t: Throwable): Option[ArithmeticException] = {
    Iterator.iterate(t)(_.getCause)
      .takeWhile(_ != null)
      .collectFirst { case ae: ArithmeticException => ae }
  }

  private def assertCpuAndGpuBothThrowArithmetic(
      conf: SparkConf,
      query: SparkSession => DataFrame): Unit = {
    val cpuErr = intercept[Throwable] {
      withCpuSparkSession(spark => query(spark).collect(), conf)
    }
    assert(findArithmeticCause(cpuErr).isDefined, s"CPU did not throw ArithmeticException: $cpuErr")

    val gpuErr = withGpuSparkSession(spark => {
      val df = query(spark)
      val error = intercept[Throwable] {
        df.collect()
      }
      val plan = df.queryExecution.executedPlan
      assert(hasCudfSumOverflow(plan),
        s"Expected query plan to execute CudfSumOverflow on GPU: $plan")
      error
    }, conf)
    val gpuArith = findArithmeticCause(gpuErr)
    assert(gpuArith.isDefined, s"GPU did not throw ArithmeticException: $gpuErr")
    assert(gpuArith.get.getMessage != null && gpuArith.get.getMessage.nonEmpty,
      "Expected non-empty ArithmeticException message on GPU")
  }

  private def mixedStageConf(conf: SparkConf, mode: String): SparkConf = {
    conf.clone()
      .set(RapidsConf.HASH_AGG_REPLACE_MODE.key, mode)
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
        "HashAggregateExec,AggregateExpression,AttributeReference,Alias,Sum,Average," +
          "Cast,Literal,PromotePrecision,CheckOverflow,ShuffleExchangeExec")
  }

  private def singlePartitionRows(
      spark: SparkSession,
      schema: StructType,
      rows: Seq[Row]): DataFrame = {
    spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)
  }

  private def decimalRows(
      spark: SparkSession,
      dataType: DecimalType,
      values: Seq[BigDecimal]): DataFrame = {
    val schema = StructType(Seq(StructField("d", dataType, nullable = true)))
    singlePartitionRows(spark, schema, values.map(value => Row(value)))
  }

  private def buildStructColumn(
      sumCol: CudfColumnVector,
      ovfCol: CudfColumnVector,
      parentValid: Option[Array[Boolean]]): CudfColumnVector = {
    parentValid match {
      case None =>
        CudfColumnVector.makeStruct(sumCol, ovfCol)
      case Some(valid) =>
        val hostStructType = new HostColumnVector.StructType(
          true,
          new HostColumnVector.BasicType(true, sumCol.getType),
          new HostColumnVector.BasicType(true, DType.BOOL8))
        val rows = sumCol.getRowCount.toInt
        withResource(sumCol.copyToHost()) { hSum =>
          withResource(ovfCol.copyToHost()) { hOvf =>
            val data = (0 until rows).map { i =>
              if (!valid(i)) {
                null
              } else {
                val sVal: Object = if (hSum.isNull(i)) {
                  null
                } else if (sumCol.getType == DType.INT64) {
                  java.lang.Long.valueOf(hSum.getLong(i))
                } else {
                  hSum.getBigDecimal(i)
                }
                val oVal: Object = if (hOvf.isNull(i)) {
                  null
                } else {
                  java.lang.Boolean.valueOf(hOvf.getBoolean(i))
                }
                new HostColumnVector.StructData(sVal, oVal)
              }
            }
            CudfColumnVector.fromStructs(hostStructType, data: _*)
          }
        }
    }
  }

  test("GpuExtractSumOverflow is Java-serializable across Spark task dispatch") {
    val structDtype = CudfSumOverflow.structType(DecimalType(38, 0))
    val ref = GpuBoundReference(0, structDtype, nullable = true)(ExprId(99), "s")
    val expr = GpuExtractSumOverflow(ref, DecimalType(38, 0),
      nullOnOverflow = false, extOverflow = None, zeroOnEmpty = true)
    val baos = new ByteArrayOutputStream()
    withResource(new ObjectOutputStream(baos)) { oos =>
      oos.writeObject(expr)
    }
    val deserialized = withResource(
      new ObjectInputStream(new ByteArrayInputStream(baos.toByteArray))) { ois =>
      ois.readObject().asInstanceOf[GpuExtractSumOverflow]
    }
    assertResult(expr)(deserialized)
  }

  test("GpuExtractSumOverflow and GpuIsSumOverflowEmpty null, child-null, bounds, and ext paths") {
    withGpuSparkSession(_ => {
      val structDtype = CudfSumOverflow.structType(LongType)
      val dec38 = DecimalType(38, 0)
      val decStructDtype = CudfSumOverflow.structType(dec38)
      val allocatedBefore = Rmm.getTotalBytesAllocated

      // 1. Parent struct NULLs + child NULLs + nullable extOverflow
      withResource(CudfColumnVector.fromBoxedLongs(0L, 0L, null, 42L, 42L, 10L)) { sumCol =>
        withResource(CudfColumnVector.fromBoxedBooleans(
            false, false, null, false, false, true)) { ovfCol =>
          val valid = Array(false, false, true, true, true, true)
          withResource(buildStructColumn(sumCol, ovfCol, Some(valid))) { structCol =>
            withResource(CudfColumnVector.fromBoxedBooleans(
                true, false, null, false, true, false)) { extCol =>
              val batch = new ColumnarBatch(Array(
                GpuColumnVector.from(structCol.incRefCount(), structDtype),
                GpuColumnVector.from(extCol.incRefCount(), BooleanType)), 6)
              withResource(batch) { _ =>
                val structRef = GpuBoundReference(0, structDtype, nullable = true)(ExprId(1), "s")
                val extRef = GpuBoundReference(1, BooleanType, nullable = true)(ExprId(2), "ext")

                val exprZero = GpuExtractSumOverflow(
                  structRef, LongType, nullOnOverflow = true,
                  extOverflow = Some(extRef), zeroOnEmpty = true)
                withResource(exprZero.columnarEval(batch)) { res =>
                  withResource(res.copyToHost()) { host =>
                    assert(host.isNullAt(0), "extOverflow=true must nullify parent-null row 0")
                    assert(!host.isNullAt(1) && host.getLong(1) == 0L)
                    assert(!host.isNullAt(2) && host.getLong(2) == 0L,
                      "child-null row 2 must become 0 when zeroOnEmpty=true")
                    assert(!host.isNullAt(3) && host.getLong(3) == 42L)
                    assert(host.isNullAt(4))
                    assert(host.isNullAt(5))
                  }
                }

                val exprNull = GpuExtractSumOverflow(
                  structRef, LongType, nullOnOverflow = true,
                  extOverflow = Some(extRef), zeroOnEmpty = false)
                withResource(exprNull.columnarEval(batch)) { res =>
                  withResource(res.copyToHost()) { host =>
                    assert(host.isNullAt(0))
                    assert(host.isNullAt(1))
                    assert(host.isNullAt(2))
                    assert(!host.isNullAt(3) && host.getLong(3) == 42L)
                    assert(host.isNullAt(4))
                    assert(host.isNullAt(5))
                  }
                }

                // GpuIsSumOverflowEmpty with both parent nulls and child nulls (true, true)
                val isEmptyExpr = GpuIsSumOverflowEmpty(structRef)
                assertResult(BooleanType)(isEmptyExpr.dataType)
                assert(!isEmptyExpr.nullable)
                withResource(isEmptyExpr.columnarEval(batch)) { res =>
                  withResource(res.copyToHost()) { host =>
                    assert(host.getBoolean(0))
                    assert(host.getBoolean(1))
                    assert(host.getBoolean(2))
                    assert(!host.getBoolean(3))
                    assert(!host.getBoolean(4))
                    assert(!host.getBoolean(5))
                  }
                }
              }
            }
          }
        }
      }

      // 2. Isolated single-row ANSI throw for NULL struct + extOverflow=true (must not drop)
      withResource(CudfColumnVector.fromBoxedLongs(0L)) { sumCol =>
        withResource(CudfColumnVector.fromBoxedBooleans(false)) { ovfCol =>
          withResource(buildStructColumn(sumCol, ovfCol, Some(Array(false)))) { structCol =>
            withResource(CudfColumnVector.fromBoxedBooleans(true)) { extCol =>
              val batch = new ColumnarBatch(Array(
                GpuColumnVector.from(structCol.incRefCount(), structDtype),
                GpuColumnVector.from(extCol.incRefCount(), BooleanType)), 1)
              withResource(batch) { _ =>
                val structRef = GpuBoundReference(0, structDtype, nullable = true)(ExprId(3), "s")
                val extRef = GpuBoundReference(1, BooleanType, nullable = false)(ExprId(4), "ext")
                val exprAnsi = GpuExtractSumOverflow(
                  structRef, LongType, nullOnOverflow = false,
                  extOverflow = Some(extRef), zeroOnEmpty = false)
                intercept[ArithmeticException] {
                  withResource(exprAnsi.columnarEval(batch)) { _ => () }
                }
              }
            }
          }
        }
      }

      // 3. Valid parent struct + child-only nulls (Reduction shape): covers (false, true) branches
      withResource(CudfColumnVector.fromBoxedLongs(null, 99L)) { sumCol =>
        withResource(CudfColumnVector.fromBoxedBooleans(null, false)) { ovfCol =>
          withResource(buildStructColumn(sumCol, ovfCol, None)) { structCol =>
            val batch = new ColumnarBatch(Array(
              GpuColumnVector.from(structCol.incRefCount(), structDtype)), 2)
            withResource(batch) { _ =>
              val structRef = GpuBoundReference(0, structDtype, nullable = true)(ExprId(5), "s")
              val exprZero = GpuExtractSumOverflow(
                structRef, LongType, nullOnOverflow = true,
                extOverflow = None, zeroOnEmpty = true)
              withResource(exprZero.columnarEval(batch)) { res =>
                withResource(res.copyToHost()) { h =>
                  assert(!h.isNullAt(0) && h.getLong(0) == 0L)
                  assert(!h.isNullAt(1) && h.getLong(1) == 99L)
                }
              }
              withResource(GpuIsSumOverflowEmpty(structRef).columnarEval(batch)) { res =>
                withResource(res.copyToHost()) { h =>
                  assert(h.getBoolean(0))
                  assert(!h.getBoolean(1))
                }
              }
            }
          }
        }
      }

      // 4. ANSI wrap-overflow takes precedence over decimal bounds errors, extOverflow=true
      //    is not swallowed when sum is NULL (zeroOnEmpty=false), and an out-of-bounds but
      //    int128-representable sum with overflow=false passes through untouched because
      //    decimal precision bounds are deferred to postPartialOutput/evaluateExpression.
      val overDec38 = new BigInteger("1" + "0" * 38) // 10^38: fits in int128, exceeds Decimal(38,0)
      withResource(CudfColumnVector.decimalFromBigInt(
          0, overDec38, BigInteger.valueOf(7L))) { sumCol =>
        withResource(CudfColumnVector.fromBooleans(true, false)) { ovfCol =>
          withResource(buildStructColumn(sumCol, ovfCol, None)) { structCol =>
            val batch = new ColumnarBatch(Array(
              GpuColumnVector.from(structCol.incRefCount(), decStructDtype)), 2)
            withResource(batch) { _ =>
              val structRef = GpuBoundReference(0, decStructDtype, nullable = true)(ExprId(8), "s")
              val ansiBoth = GpuExtractSumOverflow(structRef, dec38, nullOnOverflow = false,
                extOverflow = None, zeroOnEmpty = true)
              val ex = intercept[ArithmeticException] {
                withResource(ansiBoth.columnarEval(batch)) { _ => () }
              }
              assert(ex.getMessage.contains("Overflow in sum of decimals"),
                s"Wrap overflow must take precedence over bounds error, got: ${ex.getMessage}")
            }
          }
        }
      }
      withResource(CudfColumnVector.decimalFromBigInt(
          0, null, BigInteger.valueOf(7L))) { sumCol =>
        withResource(CudfColumnVector.fromBooleans(false, false)) { ovfCol =>
          withResource(buildStructColumn(sumCol, ovfCol, None)) { structCol =>
            withResource(CudfColumnVector.fromBooleans(true, false)) { extCol =>
              val batch = new ColumnarBatch(Array(
                GpuColumnVector.from(structCol.incRefCount(), decStructDtype),
                GpuColumnVector.from(extCol.incRefCount(), BooleanType)), 2)
              withResource(batch) { _ =>
                val structRef =
                  GpuBoundReference(0, decStructDtype, nullable = true)(ExprId(9), "s")
                val extRef = GpuBoundReference(1, BooleanType, nullable = true)(ExprId(10), "e")
                val ansiNullSum = GpuExtractSumOverflow(structRef, dec38, nullOnOverflow = false,
                  extOverflow = Some(extRef), zeroOnEmpty = false)
                val ex = intercept[ArithmeticException] {
                  withResource(ansiNullSum.columnarEval(batch)) { _ => () }
                }
                assert(ex.getMessage.contains("Overflow in sum of decimals"),
                  s"extOverflow=true with NULL sum must still throw, got: ${ex.getMessage}")
              }
            }
          }
        }
      }

      // Deferred decimal bounds: 10^38 exceeds Decimal(38,0) but fits int128. With
      // overflow=false, GpuExtractSumOverflow must preserve the value in BOTH modes —
      // non-ANSI must not null it and ANSI must not throw — since bounds are validated
      // later by postPartialOutput/GpuCheckOverflow, not here.
      withResource(CudfColumnVector.decimalFromBigInt(0, overDec38)) { sumCol =>
        withResource(CudfColumnVector.fromBooleans(false)) { ovfCol =>
          withResource(buildStructColumn(sumCol, ovfCol, None)) { structCol =>
            val batch = new ColumnarBatch(Array(
              GpuColumnVector.from(structCol.incRefCount(), decStructDtype)), 1)
            withResource(batch) { _ =>
              val structRef =
                GpuBoundReference(0, decStructDtype, nullable = true)(ExprId(11), "s")
              val expected = new BigDecimal(overDec38)
              for (nullOnOverflow <- Seq(true, false)) {
                val expr = GpuExtractSumOverflow(structRef, dec38,
                  nullOnOverflow = nullOnOverflow, extOverflow = None, zeroOnEmpty = false)
                withResource(expr.columnarEval(batch)) { res =>
                  withResource(res.getBase.copyToHost()) { h =>
                    assert(!h.isNull(0),
                      s"nullOnOverflow=$nullOnOverflow nulled the out-of-bounds sum")
                    assert(h.getBigDecimal(0).compareTo(expected) == 0,
                      s"nullOnOverflow=$nullOnOverflow did not preserve 10^38")
                  }
                }
              }
            }
          }
        }
      }

      // 5. Real libcudf GroupBy parent-null-only struct (parent null mask set, child 0 non-null)
      withResource(CudfColumnVector.fromInts(1, 1, 2, 2)) { keys =>
        withResource(CudfColumnVector.fromBoxedLongs(10L, 20L, null, null)) { vals =>
          withResource(new Table(keys, vals)) { tbl =>
            withResource(tbl.groupBy(0).aggregate(
                GroupByAggregation.sumOverflow().onColumn(1))) { grouped =>
              val keyCol = grouped.getColumn(0)
              val resStruct = grouped.getColumn(1)
              assert(resStruct.getNullCount == 1L)
              val batch = new ColumnarBatch(Array(
                GpuColumnVector.from(resStruct.incRefCount(), structDtype)),
                resStruct.getRowCount.toInt)
              withResource(batch) { _ =>
                val structRef = GpuBoundReference(0, structDtype, nullable = true)(ExprId(7), "s")
                withResource(keyCol.copyToHost()) { hKeys =>
                  val nullIdx = if (hKeys.getInt(0) == 2) 0 else 1
                  val validIdx = 1 - nullIdx
                  val extractNull = GpuExtractSumOverflow(structRef, LongType,
                    nullOnOverflow = false, extOverflow = None, zeroOnEmpty = false)
                  withResource(extractNull.columnarEval(batch)) { res =>
                    withResource(res.copyToHost()) { h =>
                      assert(h.isNullAt(nullIdx))
                      assert(!h.isNullAt(validIdx) && h.getLong(validIdx) == 30L)
                    }
                  }
                  val extractZero = GpuExtractSumOverflow(structRef, LongType,
                    nullOnOverflow = true, extOverflow = None, zeroOnEmpty = true)
                  withResource(extractZero.columnarEval(batch)) { res =>
                    withResource(res.copyToHost()) { h =>
                      assert(!h.isNullAt(nullIdx) && h.getLong(nullIdx) == 0L)
                      assert(!h.isNullAt(validIdx) && h.getLong(validIdx) == 30L)
                    }
                  }
                  withResource(GpuIsSumOverflowEmpty(structRef).columnarEval(batch)) { res =>
                    withResource(res.copyToHost()) { h =>
                      assert(h.getBoolean(nullIdx))
                      assert(!h.getBoolean(validIdx))
                    }
                  }
                }
              }
            }
          }
        }
      }

      assert(Rmm.getTotalBytesAllocated == allocatedBefore,
        "RMM memory leak detected in GpuExtractSumOverflow/GpuIsSumOverflowEmpty")
    })
  }

  test("CudfSumOverflow net-wrap contract on cancelling BIGINT values") {
    withGpuSparkSession(_ => {
      val allocatedBefore = Rmm.getTotalBytesAllocated
      val structDtype = CudfSumOverflow.structType(LongType)
      // [MAX, MAX, -MAX]: the running int64 sum wraps but the net result is Long.MaxValue.
      // SUM_OVERFLOW must report the net value with overflow=false so cancellation is not
      // mistaken for overflow (this is a libcudf operator contract, not a Spark SQL result).
      val vals = Seq(Long.MaxValue, Long.MaxValue, -Long.MaxValue)

      def assertNetMax(structCol: CudfColumnVector, exprId: Int): Unit = {
        assertResult(1L)(structCol.getRowCount)
        withResource(structCol.getChildColumnView(CudfSumOverflow.SUM_CHILD_INDEX)) { sumView =>
          withResource(structCol.getChildColumnView(CudfSumOverflow.OVERFLOW_CHILD_INDEX)) {
            ovfView =>
              withResource(sumView.copyToHost()) { hSum =>
                withResource(ovfView.copyToHost()) { hOvf =>
                  assert(!hSum.isNull(0) && hSum.getLong(0) == Long.MaxValue,
                    s"Expected net sum Long.MaxValue, got " +
                      (if (hSum.isNull(0)) "NULL" else hSum.getLong(0).toString))
                  assert(!hOvf.isNull(0) && !hOvf.getBoolean(0),
                    "overflow must be false for cancelling sums")
                }
              }
          }
        }
        val batch = new ColumnarBatch(Array(
          GpuColumnVector.from(structCol.incRefCount(), structDtype)),
          structCol.getRowCount.toInt)
        withResource(batch) { _ =>
          val structRef =
            GpuBoundReference(0, structDtype, nullable = true)(ExprId(exprId), "s")
          val extract = GpuExtractSumOverflow(structRef, LongType,
            nullOnOverflow = false, extOverflow = None, zeroOnEmpty = false)
          withResource(extract.columnarEval(batch)) { res =>
            withResource(res.copyToHost()) { h =>
              assert(!h.isNullAt(0) && h.getLong(0) == Long.MaxValue)
            }
          }
        }
      }

      // GroupByAggregation.sumOverflow() over a single group
      withResource(CudfColumnVector.fromInts(1, 1, 1)) { keys =>
        withResource(CudfColumnVector.fromLongs(vals: _*)) { valueCol =>
          withResource(new Table(keys, valueCol)) { tbl =>
            withResource(tbl.groupBy(0).aggregate(
                GroupByAggregation.sumOverflow().onColumn(1))) { grouped =>
              assertNetMax(grouped.getColumn(1), exprId = 11)
            }
          }
        }
      }

      // ReductionAggregation.sumOverflow() over the whole column
      withResource(CudfColumnVector.fromLongs(vals: _*)) { valueCol =>
        withResource(valueCol.reduce(ReductionAggregation.sumOverflow(), DType.STRUCT)) {
          structScalar =>
            withResource(CudfColumnVector.fromScalar(structScalar, 1)) { structCol =>
              assertNetMax(structCol, exprId = 12)
            }
        }
      }

      assert(Rmm.getTotalBytesAllocated == allocatedBefore,
        "RMM memory leak detected in CudfSumOverflow operator test")
    })
  }

  test("ANSI SUM(BIGINT/INT): Hash GroupBy, Sort GroupBy, Reduction, Filter, Canceling, Empty") {
    val ansiConf = new SparkConf().set(SQLConf.ANSI_ENABLED.key, "true")

    // Hash GroupBy with nulls, all-null group, and non-overflowing boundary values
    assertCpuAndGpuRowsEqual(ansiConf, spark => {
      val schema = StructType(Seq(
        StructField("k", IntegerType, nullable = true),
        StructField("v", LongType, nullable = true),
        StructField("vi", IntegerType, nullable = true)))
      val rows = Seq(
        Row(1, Long.MaxValue, Int.MaxValue),
        Row(1, -Long.MaxValue, -Int.MaxValue),
        Row(1, Long.MaxValue, Int.MaxValue),
        Row(2, null, null),
        Row(2, null, null),
        Row(3, -100L, -50),
        Row(3, 100L, 50),
        Row(null, 7L, 3),
        Row(null, null, null))
      val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)
      df.groupBy("k").agg(
        sum("v").as("sum_l"),
        sum("vi").as("sum_i"))
    })

    // Safe-order cancellation [+MAX, -MAX, +MAX] never exceeds Long.MaxValue at any prefix,
    // so CPU and GPU must agree on Long.MaxValue without any overflow being flagged.
    assertCpuAndGpuRowsEqual(ansiConf, spark => {
      val schema = StructType(Seq(
        StructField("k", IntegerType, nullable = false),
        StructField("v", LongType, nullable = true)))
      val rows = Seq(
        Row(1, Long.MaxValue),
        Row(1, -Long.MaxValue),
        Row(1, Long.MaxValue),
        Row(2, null))
      val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)
        .groupBy("k").agg(sum("v").as("sum_l"))
      df
    })

    // Multi-batch safe-order cancellation with a tiny batchSizeBytes. Alternating +/-MAX
    // values keep every contiguous batch partial within int64 range no matter where
    // RowToColumnar splits the batches (unlike [-MAX, 0, MAX, MAX], where a [MAX, MAX]
    // batch would wrap inside cudf's per-batch sumOverflow even though the CPU running
    // total never overflows). The merged result must be Long.MaxValue on both engines.
    val multiBatchConf = ansiConf.clone()
      .set("spark.rapids.sql.batchSizeBytes", "32")
    assertCpuAndGpuRowsEqual(multiBatchConf, spark => {
      val schema = StructType(Seq(StructField("v", LongType, nullable = true)))
      val rows = Seq(
        Row(Long.MaxValue),
        Row(-Long.MaxValue),
        Row(Long.MaxValue),
        Row(-Long.MaxValue),
        Row(Long.MaxValue))
      spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)
        .agg(sum("v").as("sum_l"))
    })

    // Sort GroupBy (single-pass sorted partial agg and collect_list)
    val sortConf = new SparkConf()
      .set(SQLConf.ANSI_ENABLED.key, "true")
      .set(RapidsConf.FORCE_SINGLE_PASS_PARTIAL_SORT_AGG.key, "true")
    assertCpuAndGpuRowsEqual(sortConf, spark => {
      val schema = StructType(Seq(
        StructField("k", IntegerType, nullable = false),
        StructField("v", LongType, nullable = true)))
      val rows = Seq(
        Row(1, 10L), Row(1, null), Row(1, 20L),
        Row(2, null), Row(2, null),
        Row(3, -5L))
      val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), schema)
      df.groupBy("k").agg(
        sum("v").as("sum_v"),
        size(collect_list("v")).as("cnt_list"))
    })
    assertCpuAndGpuBothThrowArithmetic(sortConf, spark => {
      val schema = StructType(Seq(
        StructField("k", IntegerType, nullable = false),
        StructField("v", LongType, nullable = true)))
      val rows = Seq(Row(1, Long.MaxValue), Row(1, 1L), Row(2, 5L))
      spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)
        .groupBy("k").agg(sum("v"))
    })

    // Ungrouped Reduction: normal, all-null, and 0-row empty table
    assertCpuAndGpuRowsEqual(ansiConf, spark => {
      val schema = StructType(Seq(StructField("v", LongType, nullable = true)))
      val df = spark.createDataFrame(
        spark.sparkContext.parallelize(Seq(Row(10L), Row(null), Row(-4L)), 2), schema)
      df.agg(sum("v"))
    })
    assertCpuAndGpuRowsEqual(ansiConf, spark => {
      val schema = StructType(Seq(StructField("v", LongType, nullable = true)))
      val df = spark.createDataFrame(
        spark.sparkContext.parallelize(Seq(Row(null), Row(null)), 2), schema)
      df.agg(sum("v"))
    })
    assertCpuAndGpuRowsEqual(ansiConf, spark => {
      val schema = StructType(Seq(StructField("v", LongType, nullable = true)))
      val df = spark.createDataFrame(spark.sparkContext.emptyRDD[Row], schema)
      df.agg(sum("v"))
    })

    // SUM FILTER (WHERE ...)
    assertCpuAndGpuRowsEqual(ansiConf, spark => {
      val schema = StructType(Seq(
        StructField("k", IntegerType, nullable = false),
        StructField("v", LongType, nullable = true),
        StructField("f", BooleanType, nullable = true)))
      val rows = Seq(
        Row(1, 10L, true), Row(1, 100L, false),
        Row(2, 50L, false), Row(2, 60L, null),
        Row(3, null, true))
      val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), schema)
      df.createOrReplaceTempView("t_ansi_filter")
      spark.sql("SELECT k, SUM(v) FILTER (WHERE f) FROM t_ansi_filter GROUP BY k")
    })

    // Single-partition postUpdate overflow and multi-partition merge overflow (positive & negative)
    for (numParts <- Seq(1, 2)) {
      assertCpuAndGpuBothThrowArithmetic(ansiConf, spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("v", LongType, nullable = true)))
        val rows = Seq(Row(1, Long.MaxValue), Row(1, 1L), Row(2, 5L))
        spark.createDataFrame(spark.sparkContext.parallelize(rows, numParts), schema)
          .groupBy("k").agg(sum("v"))
      })
      assertCpuAndGpuBothThrowArithmetic(ansiConf, spark => {
        val schema = StructType(Seq(StructField("v", LongType, nullable = true)))
        val rows = Seq(Row(Long.MinValue), Row(-1L))
        spark.createDataFrame(spark.sparkContext.parallelize(rows, numParts), schema)
          .agg(sum("v"))
      })
    }
  }

  test("DECIMAL128 SUM & AVG: 2^127 wrap, merge overflow, reduction, sort, negative, and ANSI") {
    val dec20 = DecimalType(20, 2)
    val dec38 = DecimalType(38, 0)
    val maxDec38 = new BigDecimal("9" * 38)
    val minDec38 = maxDec38.negate()
    val bigDec20 = new BigDecimal("9" * 18 + ".99")

    for (ansi <- Seq(false, true)) {
      val conf = new SparkConf().set(SQLConf.ANSI_ENABLED.key, ansi.toString)

      // Multi-partition merge where partition 0 is all-NULL for key 1 and partition 1 has valid
      // values; key 2 is all-NULL across both partitions; key 3 has valid values in both.
      assertCpuAndGpuRowsEqual(conf, spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("d", dec20, nullable = true)))
        val p0 = Seq(
          Row(1, null), Row(1, null),
          Row(2, null),
          Row(3, new BigDecimal("1234567890123456.78")))
        val p1 = Seq(
          Row(1, new BigDecimal("100.25")), Row(1, new BigDecimal("200.75")),
          Row(2, null),
          Row(3, new BigDecimal("-234567890123456.78")))
        val rdd = spark.sparkContext.parallelize(p0, 1)
          .union(spark.sparkContext.parallelize(p1, 1))
        val df = spark.createDataFrame(rdd, schema)
        df.groupBy("k").agg(
          sum("d").as("s"),
          avg("d").as("a"))
      })

      // Non-empty Reduction with one all-NULL partition merged with a non-empty partition,
      // plus 0-row empty table and all-NULL reduction
      assertCpuAndGpuRowsEqual(conf, spark => {
        val schema = StructType(Seq(StructField("d", dec20, nullable = true)))
        val rdd = spark.sparkContext.parallelize(Seq(Row(null), Row(null)), 1)
          .union(spark.sparkContext.parallelize(
            Seq(Row(new BigDecimal("100.25")), Row(new BigDecimal("200.75"))), 1))
        spark.createDataFrame(rdd, schema).agg(sum("d"), avg("d"))
      })
      assertCpuAndGpuRowsEqual(conf, spark => {
        val schema = StructType(Seq(StructField("d", dec20, nullable = true)))
        val df = spark.createDataFrame(spark.sparkContext.emptyRDD[Row], schema)
        df.agg(sum("d"), avg("d"))
      })

      // Sort GroupBy (mixed with collect_list) and FILTER
      assertCpuAndGpuRowsEqual(conf, spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("d", dec20, nullable = true)))
        val rows = Seq(
          Row(1, bigDec20), Row(1, null), Row(1, new BigDecimal("-1.00")),
          Row(2, null), Row(2, null))
        val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), schema)
        df.groupBy("k").agg(
          sum("d").as("s"),
          avg("d").as("a"),
          size(collect_list("d")).as("sz"))
      })
      assertCpuAndGpuRowsEqual(conf, spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("d", dec20, nullable = true),
          StructField("f", BooleanType, nullable = true)))
        val rows = Seq(
          Row(1, new BigDecimal("12.34"), true),
          Row(1, new BigDecimal("99.99"), false),
          Row(2, new BigDecimal("50.00"), false),
          Row(3, null, true))
        val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), schema)
        df.createOrReplaceTempView("t_dec_filter")
        spark.sql(
          "SELECT k, SUM(d) FILTER (WHERE f), AVG(d) FILTER (WHERE f) " +
            "FROM t_dec_filter GROUP BY k")
      })

      // True 2^127 wraparound (20 * maxDec38 > 2^127 = 1.701e38) in partition 0 merged with
      // all-NULL partition 1, negative 2^127 wraparound (20 * minDec38), plus 10^38..2^127
      // overflow, AND cross-partition merge overflow (20 partitions each holding maxDec38 so
      // no single partial overflows, only mergeSumOverflow wraps 2^127!).
      val overflowSumQuery: SparkSession => DataFrame = spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("d", dec38, nullable = true)))
        val p0 = Seq.fill(20)(Row(1, maxDec38)) ++
          Seq.fill(20)(Row(2, minDec38)) ++
          Seq(Row(3, new BigDecimal("6" + "0" * 37)), Row(3, new BigDecimal("6" + "0" * 37)),
            Row(4, new BigDecimal("100")))
        val p1 = Seq(
          Row(1, null),
          Row(2, null),
          Row(3, null),
          Row(4, new BigDecimal("200")))
        val rdd = spark.sparkContext.parallelize(p0, 1)
          .union(spark.sparkContext.parallelize(p1, 1))
        spark.createDataFrame(rdd, schema).groupBy("k").agg(sum("d").as("s"))
      }

      val mergeStageWrapQuery: SparkSession => DataFrame = spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("d", dec38, nullable = true)))
        // 20 partitions, 1 row of maxDec38 each -> every partial is valid, merge wraps 2^127!
        val rows = Seq.fill(20)(Row(1, maxDec38)) :+ Row(2, new BigDecimal("5"))
        val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 20), schema)
        df.groupBy("k").agg(sum("d").as("s"), avg("d").as("a"))
      }

      val overflowAvgQuery: SparkSession => DataFrame = spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("d", dec38, nullable = true)))
        val p0 = Seq.fill(20)(Row(1, maxDec38)) ++ Seq(Row(2, new BigDecimal("10")))
        val p1 = Seq(Row(1, null), Row(2, new BigDecimal("20")))
        val rdd = spark.sparkContext.parallelize(p0, 1)
          .union(spark.sparkContext.parallelize(p1, 1))
        spark.createDataFrame(rdd, schema).groupBy("k").agg(avg("d").as("a"))
      }

      if (ansi) {
        assertCpuAndGpuBothThrowArithmetic(conf, overflowSumQuery)
        assertCpuAndGpuBothThrowArithmetic(conf, mergeStageWrapQuery)
        assertCpuAndGpuBothThrowArithmetic(conf, overflowAvgQuery)
      } else {
        assertCpuAndGpuRowsEqual(conf, overflowSumQuery)
        assertCpuAndGpuRowsEqual(conf, mergeStageWrapQuery)
        assertCpuAndGpuRowsEqual(conf, overflowAvgQuery)
      }
    }
  }

  test("DECIMAL128 SUM/AVG precision bounds deferred to stage exit (cross-batch cancellation)") {
    val dec38 = DecimalType(38, 0)
    val neg6e37 = new BigDecimal("-6" + "0" * 37)
    val sixE37 = new BigDecimal("6" + "0" * 37)
    val sixE37p1 = new BigDecimal("6" + "0" * 36 + "1")
    val neg6e37m1 = new BigDecimal("-6" + "0" * 36 + "1") // -(6e37) - 1
    val sixDec = new BigDecimal(6)
    val zeroDec = BigDecimal.ZERO
    val sumCancellation = Seq(neg6e37, zeroDec, sixE37, sixE37)
    val avgCancellation = sumCancellation ++ Seq(neg6e37, sixDec)
    val groupedSchema = StructType(Seq(
      StructField("k", IntegerType, nullable = false),
      StructField("d", dec38, nullable = true)))

    // batchSizeBytes tuned so RowToColumnar emits 2 rows per batch:
    //  - ungrouped single DECIMAL(38,0) column: ~16 B/row -> 40 B budget
    //  - grouped (INT, DECIMAL(38,0)) schema: ~20 B/row -> 48 B budget
    // SUM(d) keeps the reviewer reproducer [-6e37, 0, 6e37, 6e37] -> 6e37. AVG(d) uses the
    // 6-row sequence [-6e37, 0, 6e37, 6e37, -6e37, 6] -> SUM = 6, count = 6, AVG = 1.0,
    // which fits the avg result type in BOTH ansi modes, so every AVG cancellation query
    // asserts exact CPU/GPU rows equality. In both sequences the CPU running sum stays
    // within [-6e37, 6e37] at every step while a batch subtotal of 1.2e38 (> 10^38 - 1 yet
    // < int128 max) must be preserved across postUpdate/postMerge — proving the deferred
    // stage-exit bounds check does not fire inside the stage.
    for (ansi <- Seq(false, true)) {
      val baseConf = new SparkConf().set(SQLConf.ANSI_ENABLED.key, ansi.toString)
      val ungroupedConf = baseConf.clone().set("spark.rapids.sql.batchSizeBytes", "40")
      val groupedConf = baseConf.clone().set("spark.rapids.sql.batchSizeBytes", "48")

      // Grouped SUM(d): cross-batch cancellation must not false-overflow
      assertCpuAndGpuRowsEqual(groupedConf, spark => {
        singlePartitionRows(spark, groupedSchema, sumCancellation.map(value => Row(1, value)))
          .groupBy("k").agg(sum("d").as("s"))
      })
      // Grouped AVG(d): same cancellation; final avg = 1.0 fits the result type in both
      // ansi modes so exact rows equality holds on both engines.
      assertCpuAndGpuRowsEqual(groupedConf, spark => {
        singlePartitionRows(spark, groupedSchema, avgCancellation.map(value => Row(1, value)))
          .groupBy("k").agg(avg("d").as("a"))
      })

      // Ungrouped reduction SUM(d) and AVG(d)
      assertCpuAndGpuRowsEqual(ungroupedConf, spark => {
        decimalRows(spark, dec38, sumCancellation).agg(sum("d").as("s"))
      })
      assertCpuAndGpuRowsEqual(ungroupedConf, spark => {
        decimalRows(spark, dec38, avgCancellation).agg(avg("d").as("a"))
      })

      // Grouped SUM/AVG with FILTER (exercises WrappedAggFunction.postPartialOutput);
      // key 2 has every row filtered out and must produce NULL on both engines.
      assertCpuAndGpuRowsEqual(groupedConf, spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("d", dec38, nullable = true),
          StructField("f", BooleanType, nullable = true)))
        val rows = Seq(
          Row(1, neg6e37, true), Row(1, zeroDec, true),
          Row(1, sixE37, true), Row(1, sixE37, true),
          Row(2, sixE37, false))
        val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)
        df.createOrReplaceTempView("t_dec128_bounds_filter")
        spark.sql("SELECT k, SUM(d) FILTER (WHERE f) " +
          "FROM t_dec128_bounds_filter GROUP BY k")
      })
      assertCpuAndGpuRowsEqual(groupedConf, spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("d", dec38, nullable = true),
          StructField("f", BooleanType, nullable = true)))
        val rows = Seq(
          Row(1, neg6e37, true), Row(1, zeroDec, true),
          Row(1, sixE37, true), Row(1, sixE37, true),
          Row(1, neg6e37, true), Row(1, sixDec, true),
          Row(2, sixE37, false))
        val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)
        df.createOrReplaceTempView("t_dec128_bounds_filter")
        spark.sql("SELECT k, AVG(d) FILTER (WHERE f) " +
          "FROM t_dec128_bounds_filter GROUP BY k")
      })

      // GPU Partial -> CPU Final: the GPU partial stage emits Spark-compatible buffers whose
      // decimal precision bounds are validated once at stage exit via postPartialOutput.
      val partialConf = mixedStageConf(ungroupedConf, "partial")
        .set("spark.sql.adaptive.enabled", "false")

      // Cancelling data: batch subtotal 1.2e38 merges to 6e37 (SUM) / 6 (AVG sum buffer)
      // before stage exit.
      assertCpuAndGpuRowsEqual(partialConf, spark => {
        decimalRows(spark, dec38, sumCancellation).agg(sum("d").as("s"))
      })
      assertCpuAndGpuRowsEqual(partialConf, spark => {
        decimalRows(spark, dec38, avgCancellation).agg(avg("d").as("a"))
      })

      // Single-batch true precision overflow 1.2e38 must surface as NULL (non-ANSI) or
      // ArithmeticException (ANSI) at the GPU partial stage exit.
      val partialOverflowQuery: SparkSession => DataFrame = spark => {
        decimalRows(spark, dec38, Seq(sixE37, sixE37))
          .agg(sum("d").as("s"), avg("d").as("a"))
      }
      if (ansi) {
        assertCpuAndGpuBothThrowArithmetic(partialConf, partialOverflowQuery)
      } else {
        assertCpuAndGpuRowsEqual(partialConf, partialOverflowQuery)
      }

      // No-merge Partial paths emit per-batch partials; [6e37, 6e37] is a single batch whose
      // 1.2e38 partial must still be rejected at stage exit. Each setting is tested under
      // both normal "all" mode and GPU Partial -> CPU Final so postPartialOutput is forced
      // to reject the value before it leaves the GPU stage rather than relying on the
      // Final stage's evaluateExpression.
      val noMergeSettings = Seq(
        RapidsConf.SKIP_AGG_PASS_REDUCTION_RATIO.key -> "0.0",
        RapidsConf.FORCE_SINGLE_PASS_PARTIAL_SORT_AGG.key -> "true")
      val groupedOverflowQuery: SparkSession => DataFrame = spark => {
        singlePartitionRows(spark, groupedSchema, Seq(Row(1, sixE37), Row(1, sixE37)))
          .groupBy("k").agg(sum("d").as("s"), avg("d").as("a"))
      }
      for (stageConf <- Seq(baseConf, partialConf); (key, value) <- noMergeSettings) {
        val noMergeConf = stageConf.clone().set(key, value)
        if (ansi) {
          assertCpuAndGpuBothThrowArithmetic(noMergeConf, groupedOverflowQuery)
        } else {
          assertCpuAndGpuRowsEqual(noMergeConf, groupedOverflowQuery)
        }
      }

      // Complete-mode DISTINCT aggregates over [6e37, 6e37 + 1]: the distinct sum buffer
      // 1.2e38 + 1 exceeds the bound and must be rejected for both SUM and AVG (AVG's
      // pre-division sum check is also covered directly by the unit test below).
      // DISTINCT aggregates are expressed in SQL: Spark's DataFrame Column API has no
      // `distinct` aggregate helper, and RewriteDistinctAggregates decomposes them into a
      // dedup stage followed by a regular sum/avg over the distinct values.
      val distinctOverflowQueries: Seq[SparkSession => DataFrame] = Seq(
        spark => {
          val df = decimalRows(spark, dec38, Seq(sixE37, sixE37p1))
          df.createOrReplaceTempView("t_dec128_distinct_overflow")
          spark.sql("SELECT SUM(DISTINCT d) AS s FROM t_dec128_distinct_overflow")
        },
        spark => {
          val df = decimalRows(spark, dec38, Seq(sixE37, sixE37p1))
          df.createOrReplaceTempView("t_dec128_distinct_overflow")
          spark.sql("SELECT AVG(DISTINCT d) AS a FROM t_dec128_distinct_overflow")
        })
      for (distinctOverflowQuery <- distinctOverflowQueries) {
        if (ansi) {
          assertCpuAndGpuBothThrowArithmetic(baseConf, distinctOverflowQuery)
        } else {
          assertCpuAndGpuRowsEqual(baseConf, distinctOverflowQuery)
        }
      }

      // Cancelling DISTINCT data across batches: merged distinct sum is 6e37 + 1 for SUM;
      // the 6-value AVG sequence sums to 6 (avg = 1.0).
      assertCpuAndGpuRowsEqual(ungroupedConf, spark => {
        val schema = StructType(Seq(StructField("d", dec38, nullable = true)))
        val rows = Seq(Row(neg6e37), Row(zeroDec), Row(sixE37), Row(sixE37p1))
        val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)
        df.createOrReplaceTempView("t_dec128_distinct_cancel")
        spark.sql("SELECT SUM(DISTINCT d) AS s FROM t_dec128_distinct_cancel")
      })
      assertCpuAndGpuRowsEqual(ungroupedConf, spark => {
        val schema = StructType(Seq(StructField("d", dec38, nullable = true)))
        val rows = Seq(
          Row(neg6e37), Row(zeroDec), Row(sixE37), Row(sixE37p1), Row(neg6e37m1), Row(sixDec))
        val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)
        df.createOrReplaceTempView("t_dec128_distinct_cancel")
        spark.sql("SELECT AVG(DISTINCT d) AS a FROM t_dec128_distinct_cancel")
      })

      // Multi-partition GPU Final merge: SUM partials -6e37, 6e37, 6e37, 0 merge to 6e37;
      // AVG partials merge to sum = 6, count = 6 -> avg = 1.0.
      assertCpuAndGpuRowsEqual(baseConf, spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("d", dec38, nullable = true)))
        val rdd = spark.sparkContext.parallelize(Seq(Row(1, neg6e37)), 1)
          .union(spark.sparkContext.parallelize(Seq(Row(1, sixE37)), 1))
          .union(spark.sparkContext.parallelize(Seq(Row(1, sixE37)), 1))
          .union(spark.sparkContext.parallelize(Seq(Row(1, zeroDec)), 1))
        spark.createDataFrame(rdd, schema)
          .groupBy("k").agg(sum("d").as("s"))
      })
      assertCpuAndGpuRowsEqual(baseConf, spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("d", dec38, nullable = true)))
        val rdd = spark.sparkContext.parallelize(Seq(Row(1, neg6e37), Row(1, zeroDec)), 1)
          .union(spark.sparkContext.parallelize(Seq(Row(1, sixE37)), 1))
          .union(spark.sparkContext.parallelize(Seq(Row(1, sixE37)), 1))
          .union(spark.sparkContext.parallelize(Seq(Row(1, neg6e37)), 1))
          .union(spark.sparkContext.parallelize(Seq(Row(1, sixDec)), 1))
        spark.createDataFrame(rdd, schema)
          .groupBy("k").agg(avg("d").as("a"))
      })
    }
  }

  test("GpuDecimal128Average evaluateExpression validates sum bounds before division") {
    withGpuSparkSession(_ => {
      val dec38 = DecimalType(38, 0)
      val allocatedBefore = Rmm.getTotalBytesAllocated
      val childAttr = AttributeReference("d", dec38, nullable = true)()
      // sum = 1.2e38 exceeds the Decimal(38,0) bound but fits int128; count = 10^7 makes the
      // quotient 1.2e31 which would fit the avg result type — only the pre-division
      // GpuCheckOverflow on the sum buffer (via sumForEvaluate) can reject it.
      val sumOverBound = new BigInteger("12" + "0" * 37) // 1.2e38
      for (failOnError <- Seq(false, true)) {
        val agg = GpuDecimal128Average(childAttr, dec38, failOnError)
        val boundExpr = GpuBindReferences.bindGpuReferencesNoMetrics(
          Seq(agg.evaluateExpression), agg.aggBufferAttributes).head
        withResource(CudfColumnVector.decimalFromBigInt(0, sumOverBound)) { sumCol =>
          withResource(CudfColumnVector.fromLongs(10000000L)) { countCol =>
            val batch = new ColumnarBatch(Array(
              GpuColumnVector.from(sumCol.incRefCount(), dec38),
              GpuColumnVector.from(countCol.incRefCount(), LongType)), 1)
            withResource(batch) { _ =>
              if (failOnError) {
                intercept[ArithmeticException] {
                  withResource(boundExpr.columnarEval(batch)) { _ => () }
                }
              } else {
                withResource(boundExpr.columnarEval(batch)) { res =>
                  withResource(res.copyToHost()) { h =>
                    assert(h.isNullAt(0),
                      "Out-of-bounds sum must yield NULL avg when failOnError=false")
                  }
                }
              }
            }
          }
        }
      }
      assert(Rmm.getTotalBytesAllocated == allocatedBefore,
        "RMM memory leak detected in GpuDecimal128Average.evaluateExpression")
    })
  }

  test("GpuDecimalSumOverflow.partialSkipRowLimit boundary conditions") {
    // headroom = resultType.precision - childType.precision (same scale required)
    assert(GpuDecimalSumOverflow.partialSkipRowLimit(
      DecimalType(11, 2), DecimalType(21, 2)) == 10000000000L)
    assert(GpuDecimalSumOverflow.partialSkipRowLimit(
      DecimalType(28, 4), DecimalType(38, 4)) == 10000000000L)
    assert(GpuDecimalSumOverflow.partialSkipRowLimit(
      DecimalType(29, 4), DecimalType(38, 4)) == 1000000000L)
    assert(GpuDecimalSumOverflow.partialSkipRowLimit(
      DecimalType(37, 0), DecimalType(38, 0)) == 10L)
    // headroom <= 0, scale mismatch, or non-decimal child -> always run postPartialOutput
    assert(GpuDecimalSumOverflow.partialSkipRowLimit(
      DecimalType(38, 0), DecimalType(38, 0)) == 0L)
    assert(GpuDecimalSumOverflow.partialSkipRowLimit(
      DecimalType(20, 2), DecimalType(30, 3)) == 0L)
    assert(GpuDecimalSumOverflow.partialSkipRowLimit(
      LongType, DecimalType(20, 0)) == 0L)
  }

  Seq(PartialMerge, Partial).foreach { mode =>
    test(s"DECIMAL128 $mode validates the sum buffer before stage exit") {
      val schema = StructType(Seq(
        StructField("k", IntegerType, nullable = false),
        StructField("d", DecimalType(37, 0), nullable = true)))
      val conf = new SparkConf()
        .set(RapidsConf.ENABLE_FOLD_LOCAL_AGGREGATE.key, "false")
        .set(SQLConf.ANSI_ENABLED.key, "false")
        .set("spark.sql.adaptive.enabled", "false")
        .set("spark.sql.shuffle.partitions", "2")
      val query: SparkSession => DataFrame = if (mode == PartialMerge) {
        // COUNT(DISTINCT k) introduces a PartialMerge grouped by k. Its two input buffers
        // each hold 5.4e37, so even two rows can overflow despite the Partial limit of 10.
        val rows = Seq.fill(12)(Row(1, new BigDecimal("9E36")))
        spark => spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), schema)
          .agg(countDistinct("k"), sum("d"))
      } else {
        // A reduction cannot take the single-pass sorted path. Group 11 rows under one
        // key so that path must count its inputs and enforce the 10-row limit.
        conf.set(RapidsConf.FORCE_SINGLE_PASS_PARTIAL_SORT_AGG.key, "true")
        val rows = Seq.fill(11)(Row(1, new BigDecimal("9" * 37)))
        spark => singlePartitionRows(spark, schema, rows).groupBy("k").agg(sum("d"))
      }
      assertCpuAndGpuRowsEqual(conf, query)

      // The final aggregate can mask an out-of-bounds buffer by returning NULL itself.
      // Inspect the grouped stage before its output reaches the next aggregate.
      withGpuSparkSession(spark => {
        val plan = query(spark).queryExecution.executedPlan
        val agg = extractGpuAggs(plan).find { a =>
          a.groupingExpressions.nonEmpty && a.aggregateExpressions.exists(_.mode == mode)
        }.getOrElse(fail(s"Expected grouped GPU $mode aggregate in $plan"))
        if (mode == Partial) {
          assert(agg.forceSinglePassAgg && agg.allowSinglePassAgg)
        }
        val sumIndex = agg.output.indexWhere(_.dataType == DecimalType(38, 0))
        assert(sumIndex >= 0)
        val counts = agg.executeColumnar().map { batch =>
          withResource(batch) { _ => (batch.numRows(), batch.column(sumIndex).numNulls()) }
        }.collect()
        assert(counts.map(_._1).sum == 1)
        assert(counts.map(_._2).sum == 1, s"$mode emitted a non-null overflowing sum")
      }, conf)
    }
  }

  test("DECIMAL128 partialOutputSkipRowLimit boundary: Decimal(37,0) -> Decimal(38,0)") {
    // SUM/AVG over Decimal(37,0) produce a Decimal(38,0) sum buffer: headroom = 1, so
    // postPartialOutputSkipRowLimit = 10^1 = 10 input rows per Partial task.
    val dec37 = DecimalType(37, 0)
    val nine37 = new BigDecimal("9" * 37)

    for (ansi <- Seq(false, true)) {
      val ansiConf = new SparkConf().set(SQLConf.ANSI_ENABLED.key, ansi.toString)
      val partialConf = mixedStageConf(ansiConf, "partial")
        .set("spark.sql.adaptive.enabled", "false")

      // 10 rows: sum = 10 * (10^37 - 1) = 10^38 - 10 <= 10^38 - 1, so postPartialOutput is
      // provably a no-op and may be skipped at Partial stage exit; CPU/GPU must still agree.
      // (AVG is excluded here: its Decimal(38,6) result type cannot represent the ~1e37
      // average on either engine.)
      assertCpuAndGpuRowsEqual(partialConf, spark => {
        decimalRows(spark, dec37, Seq.fill(10)(nine37)).agg(sum("d").as("s"))
      })

      // 11 rows: 11 * (10^37 - 1) = 1.1e38 - 11 > 10^38 - 1 exceeds the Decimal(38,0) bound
      // while still fitting int128. 11 > 10 forces postPartialOutput at stage exit for both
      // SUM and AVG, which must reject the out-of-bounds sum exactly like Spark's
      // CheckOverflow (NULL non-ANSI / ArithmeticException ANSI).
      val overLimitQuery: SparkSession => DataFrame = spark => {
        decimalRows(spark, dec37, Seq.fill(11)(nine37))
          .agg(sum("d").as("s"), avg("d").as("a"))
      }
      if (ansi) {
        assertCpuAndGpuBothThrowArithmetic(partialConf, overLimitQuery)
      } else {
        assertCpuAndGpuRowsEqual(partialConf, overLimitQuery)
      }
    }
  }

  test("Mixed CPU Partial <-> GPU Final and GPU Partial <-> CPU Final buffer compatibility") {
    val dec20 = DecimalType(20, 2)
    val dec38 = DecimalType(38, 0)
    val maxDec38 = new BigDecimal("9" * 38)

    for (mode <- Seq("partial", "final")) {
      val nonAnsiConf = mixedStageConf(new SparkConf().set(SQLConf.ANSI_ENABLED.key, "false"), mode)

      assertCpuAndGpuRowsEqual(nonAnsiConf, spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("d20", dec20, nullable = true),
          StructField("d38", dec38, nullable = true)))
        // Key 1: 20*maxDec38 wraps 2^127; Key 2: all-null in p0, valid in p1;
        // Key 3: all-null across both partitions; Key 4: 10^38 < sum < 2^127 (1.2e38);
        // Key 5: valid values across both partitions.
        val p0 = Seq.fill(20)(Row(1, new BigDecimal("100.00"), maxDec38)) ++ Seq(
          Row(2, null, null),
          Row(3, null, null),
          Row(4, new BigDecimal("1.00"), new BigDecimal("6" + "0" * 37)),
          Row(4, new BigDecimal("2.00"), new BigDecimal("6" + "0" * 37)),
          Row(5, new BigDecimal("500.00"), new BigDecimal("1000")))
        val p1 = Seq(
          Row(1, null, null),
          Row(2, new BigDecimal("42.00"), new BigDecimal("7")),
          Row(3, null, null),
          Row(4, null, null),
          Row(5, new BigDecimal("-200.00"), new BigDecimal("-500")))
        val rdd = spark.sparkContext.parallelize(p0, 1)
          .union(spark.sparkContext.parallelize(p1, 1))
        spark.createDataFrame(rdd, schema).groupBy("k").agg(
          sum("d20").as("s20"),
          avg("d20").as("a20"),
          sum("d38").as("s38"),
          avg("d38").as("a38"))
      })

      // ANSI mode mixed CPU/GPU buffer compatibility for BIGINT and DECIMAL128
      val ansiConf = nonAnsiConf.clone().set(SQLConf.ANSI_ENABLED.key, "true")
      assertCpuAndGpuRowsEqual(ansiConf, spark => {
        val schema = StructType(Seq(
          StructField("k", IntegerType, nullable = false),
          StructField("v", LongType, nullable = true),
          StructField("d20", dec20, nullable = true)))
        val p0 = Seq(Row(1, 100L, new BigDecimal("10.50")), Row(2, null, null))
        val p1 = Seq(Row(1, 200L, new BigDecimal("20.25")), Row(2, null, null))
        val rdd = spark.sparkContext.parallelize(p0, 1)
          .union(spark.sparkContext.parallelize(p1, 1))
        spark.createDataFrame(rdd, schema).groupBy("k").agg(
          sum("v").as("sl"),
          sum("d20").as("sd"),
          avg("d20").as("ad"))
      })
    }
  }
}
