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
    val Seq(a, b, c) = Seq("a", "b", "c").map(AttributeReference(_, LongType)())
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
        val tiers = GpuBindReferences.bindGpuReferencesTieredNoMetrics(
          Seq(meta.convertToGpu().asInstanceOf[GpuExpression]), Seq(a, b, c), sqlConf,
          enableAstJit = jit, enableAst = legacy).exprTiers
        assertResult(if (jit && !nativeEnabled) 1 else 0)(
          collectExpressions[GpuAstJitExpression](tiers.flatten)
            .flatMap(w => collectExpressions[GpuMultiply](Seq(w.child))).size)
        assertResult(if (legacy && !jit && !nativeEnabled) 1 else 0)(
          collectExpressions[GpuProjectAstExpression](tiers.flatten)
            .flatMap(w => collectExpressions[GpuMultiply](Seq(w.child))).size)
      }
    }
  }

  for (nativeEnabled <- Seq(false, true)) {
    val suffix = s"native=$nativeEnabled"
    val multiBatchAst = Map(RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "64",
      RapidsConf.ENABLE_PROJECT_AST.key -> "true",
      RapidsConf.ENABLE_PROJECT_AST_JIT.key -> "true")

    testSparkResultsAreEqual(s"Multiply and Round on shared integral/float generators ($suffix)",
      longsDf, conf = nativeConf(nativeEnabled, extra = multiBatchAst), repart = 3, sort = true)(
      df => df.select(
        col("longs"), (col("longs") * col("more_longs")).as("ll"),
        (col("longs") * lit(3L)).as("ls"), (lit(-2L) * col("longs")).as("sl"),
        (col("longs").cast(ByteType) * lit(2.toByte)).as("bb"),
        round(col("longs"), -2).as("r_neg2"), bround(col("longs"), -2).as("br_neg2"),
        round(col("longs"), -19).as("r_19"), bround(col("longs"), -19).as("br_19"),
        round(col("longs"), -20).as("r_20")))

    testSparkResultsAreEqual(s"Floating-point Multiply and Round with NaNs/Infs/zeros ($suffix)",
      mixedDoubleDf, conf = nativeConf(nativeEnabled, extra = multiBatchAst),
      incompat = true, maxFloatDiff = 1e-6, repart = 2, sort = true)(
      df => df.select(
        col("doubles"), col("more_doubles"), (col("doubles") * col("more_doubles")).as("dd"),
        round(col("doubles"), 0).as("r0"), bround(col("doubles"), 0).as("br0"),
        round(col("doubles"), 2).as("r2"), round(col("doubles"), -2).as("rn2"),
        round(col("doubles"), 350).as("r_hi"), round(col("doubles"), -350).as("r_lo")))

    testSparkResultsAreEqual(s"Decimal32/64/128 and negative-scale Multiply and Round ($suffix)",
      spark => {
        val rows = Seq(
          Row(0, BigDecimal("12.34"), BigDecimal("1234567.890"),
            BigDecimal("-8533444864753048107770677711.1312637916"), BigDecimal("-12.0000000000"),
            new java.math.BigDecimal("1200")),
          Row(1, BigDecimal("-99.99"), BigDecimal("-9999999.999"),
            BigDecimal("9999999999999999999999999999.9999999999"),
            BigDecimal("9999999999999999999999999999.9999999999"),
            new java.math.BigDecimal("-500")),
          Row(2, null, null, null, BigDecimal("2.0000000000"), null))
        val schema = StructType(Seq(StructField("id", IntegerType, nullable = false),
          StructField("d32", DecimalType(5, 2)), StructField("d64", DecimalType(12, 3)),
          StructField("d128a", DecimalType(38, 10)), StructField("d128b", DecimalType(38, 10)),
          StructField("dneg", DecimalType(5, -2))))
        spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), schema)
      },
      conf = nativeConf(nativeEnabled, extra = Map(
        RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "128",
        SQLConf.LEGACY_ALLOW_NEGATIVE_SCALE_OF_DECIMAL_ENABLED.key -> "true")),
      repart = 2, sort = true)(
      df => df.select(col("id"), (col("d32") * col("d32")).as("p32"),
        (col("d32") * col("d64")).as("p64_128"), (col("d128a") * col("d128b")).as("p128_long"),
        (col("dneg") * col("dneg")).as("pneg"),
        round(col("d32"), 1).as("rd1"), bround(col("d32"), -1).as("brd_n1"),
        round(col("d128a"), 4).as("rd128"), round(col("d32"), 10).as("rd_noop")))

    testBothCpuGpuExpectedException[Exception](s"ANSI Multiply overflow ($suffix)", _ => true,
      longsDf, conf = nativeConf(nativeEnabled, ansiEnabled = true))(
      df => df.select(col("longs") * lit(4L)))
  }

  test("Native opt-in -0.0 sign normalization, ANSI Round(-19), and narrow Decimal bounds") {
    withGpuSparkSession(spark => {
      import spark.implicits._
      val rows = Seq((0, -0.0f, -0.0), (1, -0.001f, -0.001), (2, -1.0f, -1.0)).toDF("id", "f", "d")
        .select(col("id"), round(col("f"), 0), round(col("f"), 2), round(col("f"), -1),
          round(col("f"), 50), round(col("d"), 0), round(col("d"), 400), bround(col("d"), 400))
        .collect().sortBy(_.getInt(0))
      for (i <- 1 to 4) assertResult(0)(java.lang.Float.floatToRawIntBits(rows(0).getFloat(i)))
      for (i <- 5 to 7) assertResult(0L)(java.lang.Double.doubleToRawLongBits(rows(0).getDouble(i)))
      assertResult(0)(java.lang.Float.floatToRawIntBits(rows(1).getFloat(2)))
      assertResult(0)(java.lang.Float.floatToRawIntBits(rows(2).getFloat(3)))

      val sqlConf = new SQLConf()
      sqlConf.setConfString(RapidsConf.ENABLE_NATIVE_EXPRESSIONS.key, "true")
      SQLConf.withExistingConf(sqlConf) {
        val lRef = GpuBoundReference(0, LongType, nullable = true)(NamedExpression.newExprId, "l")
        withResource(ColumnVector.fromBoxedLongs(5000000000000000000L, null)) { cv =>
          withResource(new ColumnarBatch(
            Array(GpuColumnVector.from(cv.incRefCount(), LongType)), 2)) { b =>
            intercept[ArithmeticException] {
              withResource(GpuRound(lRef, GpuLiteral(-19, IntegerType), LongType,
                ansiEnabled = true).columnarEval(b))(_ => ())
            }
            withResource(GpuBRound(lRef, GpuLiteral(-19, IntegerType), LongType,
              ansiEnabled = true).columnarEval(b)) { ok =>
              withResource(ok.getBase.copyToHost()) { h => assertResult(0L)(h.getLong(0)) }
            }
          }
        }
        val dt = DecimalType(5, 2)
        val (dL, dR) = (GpuBoundReference(0, dt, true)(NamedExpression.newExprId, "l"),
          GpuBoundReference(1, dt, true)(NamedExpression.newExprId, "r"))
        withResource(ColumnVector.fromDecimals(
          new java.math.BigDecimal("500.00"))) { cv =>
          withResource(new ColumnarBatch(Array(
            GpuColumnVector.from(cv.incRefCount(), dt),
            GpuColumnVector.from(cv.incRefCount(), dt)), 1)) { b =>
            intercept[ArithmeticException] {
              withResource(GpuDecimalMultiply(dL, dR, dt, failOnError = true).columnarEval(b))(_ =>
                ())
            }
          }
        }
      }
    }, conf = nativeConf(nativeEnabled = true))
  }
}
