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

import ai.rapids.cudf.ColumnVector
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.ProjectAstTestUtils.collectExpressions

import org.apache.spark.SparkConf
import org.apache.spark.sql.Row
import org.apache.spark.sql.catalyst.expressions.{Add, Alias, AttributeReference, Multiply, NamedExpression}
import org.apache.spark.sql.functions.{bround, col, lit, round}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuBRound, GpuDecimalMultiply, GpuMultiply, GpuRound}
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch

class NativeExpressionOptInSuite extends SparkQueryCompareTestSuite {

  private def nativeConf(
      nativeEnabled: Boolean,
      ansiEnabled: Boolean = false,
      extra: Map[String, String] = Map.empty): SparkConf = {
    val conf = new SparkConf()
      .set(RapidsConf.ENABLE_NATIVE_EXPRESSIONS.key, nativeEnabled.toString)
      .set(SQLConf.ANSI_ENABLED.key, ansiEnabled.toString)
      .set(RapidsConf.INCOMPATIBLE_OPS.key, "true")
    extra.foreach { case (k, v) => conf.set(k, v) }
    conf
  }

  test("GpuMultiply bypasses Project AST and AST-JIT when native opt-in is enabled") {
    val a = AttributeReference("a", LongType)()
    val b = AttributeReference("b", LongType)()
    val c = AttributeReference("c", LongType)()
    val inputs = Seq(a, b, c)

    for (nativeEnabled <- Seq(false, true); (legacy, jit) <- Seq((true, false), (false, true))) {
      val sqlConf = new SQLConf()
      sqlConf.setConfString(SQLConf.ANSI_ENABLED.key, "false")
      sqlConf.setConfString(RapidsConf.ENABLE_PROJECT_AST.key, legacy.toString)
      sqlConf.setConfString(RapidsConf.ENABLE_PROJECT_AST_JIT.key, jit.toString)
      sqlConf.setConfString(RapidsConf.ENABLE_TIERED_PROJECT.key, "true")
      sqlConf.setConfString(RapidsConf.ENABLE_NATIVE_EXPRESSIONS.key, nativeEnabled.toString)

      SQLConf.withExistingConf(sqlConf) {
        val meta = GpuOverrides.wrapExpr(
          Alias(Multiply(Add(a, b), c), "res")(), new RapidsConf(sqlConf), None)
        meta.tagForGpu()
        val gpuExpr = meta.convertToGpu().asInstanceOf[GpuExpression]
        val tiers = GpuBindReferences.bindGpuReferencesTieredNoMetrics(
          Seq(gpuExpr),
          inputs,
          sqlConf,
          enableAstJit = jit,
          enableAst = legacy).exprTiers

        val jitMultiplies = collectExpressions[GpuAstJitExpression](tiers.flatten)
          .flatMap(w => collectExpressions[GpuMultiply](Seq(w.child)))
        val astMultiplies = collectExpressions[GpuProjectAstExpression](tiers.flatten)
          .flatMap(w => collectExpressions[GpuMultiply](Seq(w.child)))

        val expectedJit = if (jit && !nativeEnabled) 1 else 0
        val expectedAst = if (legacy && !jit && !nativeEnabled) 1 else 0
        assertResult(expectedJit)(jitMultiplies.size)
        assertResult(expectedAst)(astMultiplies.size)
      }
    }
  }

  for (nativeEnabled <- Seq(false, true)) {
    val suffix = s"native=$nativeEnabled"

    testSparkResultsAreEqual(
      s"GpuMultiply primitive types, scalars, nulls, and multi-batch ($suffix)",
      spark => {
        import spark.implicits._
        Seq[(Int, java.lang.Byte, java.lang.Short, java.lang.Integer, java.lang.Long,
            java.lang.Float, java.lang.Double)](
          (0, 1.toByte, 10.toShort, 100, 1000L, 1.5f, 2.25),
          (1, -3.toByte, -20.toShort, -250, -5000L, -0.0f, -0.0),
          (2, Byte.MaxValue, Short.MaxValue, Int.MaxValue, Long.MaxValue, Float.NaN, Double.NaN),
          (3, Byte.MinValue, Short.MinValue, Int.MinValue, Long.MinValue,
            Float.PositiveInfinity, Double.NegativeInfinity),
          (4, null, null, null, null, null, null),
          (5, 7.toByte, 0.toShort, 42, -99L, 3.25f, -4.5)
        ).toDF("id", "b", "s", "i", "l", "f", "d")
      },
      conf = nativeConf(
        nativeEnabled,
        ansiEnabled = false,
        extra = Map(
          RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "64",
          RapidsConf.ENABLE_PROJECT_AST.key -> "true",
          RapidsConf.ENABLE_PROJECT_AST_JIT.key -> "true")),
      repart = 3,
      sort = true)(
      df => df.select(
        col("id"),
        (col("b") * col("b")).as("bb"),
        (col("b") * lit(2.toByte)).as("bs"),
        (lit(-2.toByte) * col("b")).as("sb"),
        (col("s") * col("s")).as("ss"),
        (col("i") * col("i")).as("ii"),
        (col("i") * lit(3)).as("is"),
        (col("l") * col("l")).as("ll"),
        (lit(5L) * col("l")).as("sl"),
        (col("f") * col("f")).as("ff"),
        (col("d") * col("d")).as("dd"),
        (lit(6) * lit(7)).as("lit_mul")))

    testBothCpuGpuExpectedException[Exception](
      s"GpuMultiply ANSI overflow Int ($suffix)",
      e => e.getMessage != null &&
        (e.getMessage.contains("overflow") || e.getMessage.contains("ANSI")),
      spark => {
        import spark.implicits._
        Seq((10, 2), (Int.MaxValue, 2), (-5, 3)).toDF("a", "b")
      },
      conf = nativeConf(nativeEnabled, ansiEnabled = true),
      repart = 2)(df => df.select((col("a") * col("b")).as("prod")))

    testBothCpuGpuExpectedException[Exception](
      s"GpuMultiply ANSI overflow Long scalar ($suffix)",
      e => e.getMessage != null &&
        (e.getMessage.contains("overflow") || e.getMessage.contains("ANSI")),
      spark => {
        import spark.implicits._
        Seq(10L, Long.MinValue, 3L).toDF("a")
      },
      conf = nativeConf(nativeEnabled, ansiEnabled = true))(
      df => df.select((col("a") * lit(-1L)).as("prod")))

    testSparkResultsAreEqual(
      s"GpuDecimalMultiply across Decimal32, Decimal64, and Decimal128 ($suffix)",
      spark => {
        val rows = Seq(
          Row(0, BigDecimal("12.34"), BigDecimal("5.6"),
            BigDecimal("1234567.890"), BigDecimal("98765.43"),
            BigDecimal("1234567890123456.7890"), BigDecimal("-9876543.210"),
            BigDecimal("-8533444864753048107770677711.1312637916"),
            BigDecimal("-12.0000000000")),
          Row(1, BigDecimal("-99.99"), BigDecimal("9.9"),
            BigDecimal("-9999999.999"), BigDecimal("0.00"),
            BigDecimal("0.0000"), BigDecimal("12345.678"),
            BigDecimal("9999999999999999999999999999.9999999999"),
            BigDecimal("9999999999999999999999999999.9999999999")),
          Row(2, null, BigDecimal("2.0"), null, BigDecimal("1.00"),
            BigDecimal("1.2500"), null, null, null)
        )
        val schema = StructType(Seq(
          StructField("id", IntegerType, nullable = false),
          StructField("d32_a", DecimalType(5, 2), nullable = true),
          StructField("d32_b", DecimalType(3, 1), nullable = true),
          StructField("d64_a", DecimalType(12, 3), nullable = true),
          StructField("d64_b", DecimalType(10, 2), nullable = true),
          StructField("d128_s_a", DecimalType(20, 4), nullable = true),
          StructField("d128_s_b", DecimalType(12, 3), nullable = true),
          StructField("d128_l_a", DecimalType(38, 10), nullable = true),
          StructField("d128_l_b", DecimalType(38, 10), nullable = true)))
        spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), schema)
      },
      conf = nativeConf(
        nativeEnabled,
        ansiEnabled = false,
        extra = Map(RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "128")),
      repart = 2,
      sort = true)(
      df => df.select(
        col("id"),
        (col("d32_a") * col("d32_b")).as("p_d64"),
        (col("d32_b") * col("d32_b")).as("p_d32"),
        (col("d64_a") * col("d64_b")).as("p_d128_from_64"),
        (col("d128_s_a") * col("d128_s_b")).as("p_d128_regular"),
        (col("d128_l_a") * col("d128_l_b")).as("p_d128_long")))

    testSparkResultsAreEqual(
      s"GpuDecimalMultiply negative scale decimals ($suffix)",
      spark => {
        val rows = Seq(
          Row(0, new java.math.BigDecimal("1200"), new java.math.BigDecimal("30")),
          Row(1, new java.math.BigDecimal("-500"), new java.math.BigDecimal("40")),
          Row(2, null, new java.math.BigDecimal("10")))
        val schema = StructType(Seq(
          StructField("id", IntegerType, nullable = false),
          StructField("a", DecimalType(5, -2), nullable = true),
          StructField("b", DecimalType(4, -1), nullable = true)))
        spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), schema)
      },
      conf = nativeConf(
        nativeEnabled,
        ansiEnabled = false,
        extra = Map(SQLConf.LEGACY_ALLOW_NEGATIVE_SCALE_OF_DECIMAL_ENABLED.key -> "true")),
      sort = true)(
      df => df.select(col("id"), (col("a") * col("b")).as("prod")))

    testBothCpuGpuExpectedException[Exception](
      s"GpuDecimalMultiply ANSI overflow ($suffix)",
      _ => true,
      spark => {
        val rows = Seq(
          Row(BigDecimal("9999999999999999999999999999.9999999999"),
            BigDecimal("9999999999999999999999999999.9999999999")))
        val schema = StructType(Seq(
          StructField("a", DecimalType(38, 10), nullable = false),
          StructField("b", DecimalType(38, 10), nullable = false)))
        spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)
      },
      conf = nativeConf(nativeEnabled, ansiEnabled = true))(
      df => df.select((col("a") * col("b")).as("prod")))

    testSparkResultsAreEqual(
      s"GpuRound and GpuBRound integral types and Long -19 boundary ($suffix)",
      spark => {
        import spark.implicits._
        Seq[(Int, java.lang.Byte, java.lang.Short, java.lang.Integer, java.lang.Long)](
          (0, 125.toByte, 32765.toShort, 2147483645, 6000000000000000000L),
          (1, -125.toByte, -32765.toShort, -2147483645, -6000000000000000000L),
          (2, 15.toByte, 250.toShort, 1500, 4999999999999999999L),
          (3, 25.toByte, 350.toShort, 2500, -4999999999999999999L),
          (4, Byte.MaxValue, Short.MaxValue, Int.MaxValue, Long.MaxValue),
          (5, Byte.MinValue, Short.MinValue, Int.MinValue, Long.MinValue),
          (6, null, null, null, null)
        ).toDF("id", "b", "s", "i", "l")
      },
      conf = nativeConf(
        nativeEnabled,
        ansiEnabled = false,
        extra = Map(RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "64")),
      repart = 3,
      sort = true)(
      df => df.select(
        col("id"),
        round(col("b"), 1).as("rb_pos"),
        round(col("b"), 0).as("rb_zero"),
        round(col("b"), -1).as("rb_neg1"),
        bround(col("b"), -1).as("brb_neg1"),
        round(col("b"), -3).as("rb_max"),
        round(col("s"), -2).as("rs_neg2"),
        bround(col("s"), -2).as("brs_neg2"),
        round(col("s"), -5).as("rs_max"),
        round(col("i"), -3).as("ri_neg3"),
        bround(col("i"), -3).as("bri_neg3"),
        round(col("i"), -10).as("ri_max"),
        round(col("l"), -18).as("rl_neg18"),
        round(col("l"), -19).as("rl_neg19"),
        bround(col("l"), -19).as("brl_neg19"),
        round(col("l"), -20).as("rl_neg20")))

    testSparkResultsAreEqual(
      s"GpuRound and GpuBRound float, double, and decimals ($suffix)",
      spark => {
        val rows = Seq(
          Row(java.lang.Float.valueOf(-0.0f), java.lang.Double.valueOf(-0.0),
            BigDecimal("123.45"), BigDecimal("123456789012345678.9012")),
          Row(java.lang.Float.valueOf(-0.001f), java.lang.Double.valueOf(-0.001),
            BigDecimal("-123.45"), BigDecimal("-123456789012345678.9050")),
          Row(java.lang.Float.valueOf(2.5f), java.lang.Double.valueOf(2.5),
            BigDecimal("0.05"), BigDecimal("0.0000")),
          Row(java.lang.Float.valueOf(-1.0f), java.lang.Double.valueOf(-1.0),
            BigDecimal("999.99"), BigDecimal("999999999999999999.9999")),
          Row(java.lang.Float.valueOf(Float.NaN), java.lang.Double.valueOf(Double.NaN),
            null, null),
          Row(java.lang.Float.valueOf(Float.PositiveInfinity),
            java.lang.Double.valueOf(Double.NegativeInfinity),
            BigDecimal("12.35"), BigDecimal("42.1250"))
        )
        val schema = StructType(Seq(
          StructField("f", FloatType, nullable = true),
          StructField("d", DoubleType, nullable = true),
          StructField("dec32", DecimalType(5, 2), nullable = true),
          StructField("dec128", DecimalType(22, 4), nullable = true)))
        spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), schema)
      },
      conf = nativeConf(nativeEnabled, ansiEnabled = false),
      incompat = true,
      maxFloatDiff = 1e-6,
      repart = 2,
      sort = true)(
      df => df.select(
        round(col("f"), 0).as("rf0"),
        bround(col("f"), 0).as("brf0"),
        round(col("f"), 2).as("rf2"),
        round(col("f"), -1).as("rfn1"),
        round(col("f"), 45).as("rf_hi"),
        round(col("f"), -45).as("rf_lo"),
        round(col("d"), 0).as("rd0"),
        bround(col("d"), 0).as("brd0"),
        round(col("d"), 2).as("rd2"),
        round(col("d"), -1).as("rdn1"),
        round(col("d"), 350).as("rd_hi"),
        round(col("d"), -350).as("rd_lo"),
        round(col("dec32"), 1).as("rdec32_1"),
        bround(col("dec32"), 1).as("brdec32_1"),
        round(col("dec32"), 5).as("rdec32_5"),
        round(col("dec32"), -1).as("rdec32_n1"),
        round(col("dec128"), 2).as("rdec128_2"),
        bround(col("dec128"), 2).as("brdec128_2"),
        round(col("dec128"), 100).as("rdec128_100")))
    testSparkResultsAreEqual(
      s"Empty Decimal and integral Round preserves schema and row count ($suffix)",
      spark => {
        val schema = StructType(Seq(
          StructField("dec", DecimalType(18, 4), nullable = true),
          StructField("i", IntegerType, nullable = true)))
        spark.createDataFrame(spark.sparkContext.emptyRDD[Row], schema)
      },
      conf = nativeConf(nativeEnabled))(
      df => df.select(
        round(col("dec"), 1).as("r1"),
        bround(col("dec"), -2).as("r2"),
        round(col("i"), -1).as("ri")))
  }

  test("Native opt-in normalizes -0.0 sign bits across all floating-point scales") {
    withGpuSparkSession(spark => {
      import spark.implicits._
      val df = Seq((0, -0.0f, -0.0), (1, -0.001f, -0.001), (2, -1.0f, -1.0)).toDF("id", "f", "d")
      val rows = df.select(
        col("id"),
        round(col("f"), 0),
        round(col("f"), 2),
        round(col("f"), -1),
        round(col("f"), 50),
        round(col("f"), -50),
        round(col("d"), 0),
        round(col("d"), 2),
        round(col("d"), -1),
        round(col("d"), 400),
        round(col("d"), -400),
        bround(col("d"), 400)).collect().sortBy(_.getInt(0))

      // Row 0 (-0.0f, -0.0): every scale must yield positive +0.0 (sign bit 0)
      val r0 = rows(0)
      for (i <- 1 until 6) {
        assertResult(0)(java.lang.Float.floatToRawIntBits(r0.getFloat(i)))
      }
      for (i <- 6 until 12) {
        assertResult(0L)(java.lang.Double.doubleToRawLongBits(r0.getDouble(i)))
      }
      // Row 1 (-0.001f, -0.001) at scale 2 rounds to +0.0
      assertResult(0)(java.lang.Float.floatToRawIntBits(rows(1).getFloat(2)))
      assertResult(0L)(java.lang.Double.doubleToRawLongBits(rows(1).getDouble(7)))
      // Row 2 (-1.0f, -1.0) at scale -1 rounds to +0.0
      assertResult(0)(java.lang.Float.floatToRawIntBits(rows(2).getFloat(3)))
      assertResult(0L)(java.lang.Double.doubleToRawLongBits(rows(2).getDouble(8)))
    }, conf = nativeConf(nativeEnabled = true))
  }

  test("Direct columnar evaluation: ANSI integral Round and narrow DecimalMultiply bounds") {
    withGpuSparkSession(_ => {
      val sqlConf = new SQLConf()
      sqlConf.setConfString(RapidsConf.ENABLE_NATIVE_EXPRESSIONS.key, "true")

      SQLConf.withExistingConf(sqlConf) {
        // 1. ANSI Byte round(-1): 125 overflows HALF_UP (130 > 127), succeeds in HALF_EVEN (120)
        val byteRef = GpuBoundReference(0, ByteType, nullable = true)(
          NamedExpression.newExprId, "b")
        val roundByteAnsi = GpuRound(byteRef, GpuLiteral(-1, IntegerType), ByteType,
          ansiEnabled = true)
        val broundByteAnsi = GpuBRound(byteRef, GpuLiteral(-1, IntegerType), ByteType,
          ansiEnabled = true)

        withResource(ColumnVector.fromBoxedBytes(10.toByte, 125.toByte, null)) { cv =>
          val batch = new ColumnarBatch(
            Array(GpuColumnVector.from(cv.incRefCount(), ByteType)), 3)
          withResource(batch) { _ =>
            val err = intercept[ArithmeticException] {
              withResource(roundByteAnsi.columnarEval(batch))(_ => ())
            }
            assert(err.getMessage.contains("125"))

            withResource(broundByteAnsi.columnarEval(batch)) { ok =>
              withResource(ok.getBase.copyToHost()) { host =>
                assertResult(10.toByte)(host.getByte(0))
                assertResult(120.toByte)(host.getByte(1))
                assert(host.isNull(2))
              }
            }
          }
        }

        // 2. ANSI Long round(-19): 5e18 overflows HALF_UP, rounds to 0L in HALF_EVEN
        val longRef = GpuBoundReference(0, LongType, nullable = true)(
          NamedExpression.newExprId, "l")
        val roundLong19 = GpuRound(longRef, GpuLiteral(-19, IntegerType), LongType,
          ansiEnabled = true)
        val broundLong19 = GpuBRound(longRef, GpuLiteral(-19, IntegerType), LongType,
          ansiEnabled = true)

        withResource(ColumnVector.fromBoxedLongs(5000000000000000000L, null)) { cv =>
          val batch = new ColumnarBatch(
            Array(GpuColumnVector.from(cv.incRefCount(), LongType)), 2)
          withResource(batch) { _ =>
            intercept[ArithmeticException] {
              withResource(roundLong19.columnarEval(batch))(_ => ())
            }
            withResource(broundLong19.columnarEval(batch)) { ok =>
              withResource(ok.getBase.copyToHost()) { host =>
                assertResult(0L)(host.getLong(0))
                assert(host.isNull(1))
              }
            }
          }
        }

        // 3. Narrow target DecimalType(5, 2) bounds check in nativeMultiply (ANSI and non-ANSI)
        val decType = DecimalType(5, 2)
        val leftRef = GpuBoundReference(0, decType, nullable = true)(
          NamedExpression.newExprId, "l")
        val rightRef = GpuBoundReference(1, decType, nullable = true)(
          NamedExpression.newExprId, "r")

        withResource(ColumnVector.fromDecimals(
          new java.math.BigDecimal("10.00"), new java.math.BigDecimal("500.00"))) { lCv =>
          withResource(ColumnVector.fromDecimals(
            new java.math.BigDecimal("2.50"), new java.math.BigDecimal("3.00"))) { rCv =>
            val batch = new ColumnarBatch(Array(
              GpuColumnVector.from(lCv.incRefCount(), decType),
              GpuColumnVector.from(rCv.incRefCount(), decType)), 2)
            withResource(batch) { _ =>
              val nonAnsiMul = GpuDecimalMultiply(leftRef, rightRef, decType,
                failOnError = false)
              withResource(nonAnsiMul.columnarEval(batch)) { res =>
                withResource(res.getBase.copyToHost()) { host =>
                  assertResult(new java.math.BigDecimal("25.00"))(host.getBigDecimal(0))
                  assert(host.isNull(1))
                }
              }

              val ansiMul = GpuDecimalMultiply(leftRef, rightRef, decType, failOnError = true)
              intercept[ArithmeticException] {
                withResource(ansiMul.columnarEval(batch))(_ => ())
              }
            }
          }
        }
      }
    }, conf = nativeConf(nativeEnabled = true))
  }

  test("SQL ANSI integral Round and BRound parity on Spark 3.4+ (native=true)") {
    assumeSpark340orLater
    val ansiConf = nativeConf(nativeEnabled = true, ansiEnabled = true)
    val (cpuOk, gpuOk) = runOnCpuAndGpu(
      spark => {
        import spark.implicits._
        Seq((0, 125.toByte, 5000000000000000000L), (1, 10.toByte, -5000000000000000000L))
          .toDF("id", "b", "l")
      },
      df => df.select(col("id"), bround(col("b"), -1).as("br_b"), bround(col("l"), -19).as("br_l")),
      conf = ansiConf)
    compareResults(sort = true, 0.0, cpuOk, gpuOk)

    withGpuSparkSession(spark => {
      import spark.implicits._
      intercept[Exception] {
        Seq(125.toByte).toDF("b").select(round(col("b"), -1)).collect()
      }
      intercept[Exception] {
        Seq(5000000000000000000L).toDF("l").select(round(col("l"), -19)).collect()
      }
    }, conf = ansiConf)
  }
}
