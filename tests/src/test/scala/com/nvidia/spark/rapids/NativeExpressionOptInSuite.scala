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
import com.nvidia.spark.rapids.RapidsPluginImplicits._

import org.apache.spark.SparkConf
import org.apache.spark.sql.Row
import org.apache.spark.sql.catalyst.expressions.{Add, Alias, AttributeReference, Multiply, NamedExpression}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanHelper
import org.apache.spark.sql.functions.{bround, col, lit, round}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{ExecutionPlanCaptureCallback, GpuBRound, GpuDecimalMultiply, GpuMultiply, GpuRound}
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims.{DataFrame, SparkSession}
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch

class NativeExpressionOptInSuite extends SparkQueryCompareTestSuite
    with AdaptiveSparkPlanHelper {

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

  private def countNativeWrappers(plans: Seq[SparkPlan]): Int = plans.map { plan =>
    collect(plan) {
      case p: GpuProjectExec => collectExpressions[GpuNativeExpression](p.projectList).size
      case f: GpuFilterExec => collectExpressions[GpuNativeExpression](Seq(f.condition)).size
    }.sum
  }.sum

  test("GpuNativeExpressionPlanner wraps Project/Filter and bypasses Project AST and AST-JIT") {
    val Seq(a, b, c) = Seq("a", "b", "c").map(AttributeReference(_, LongType)())
    for (nativeEnabled <- Seq(false, true); (legacy, jit) <- Seq((true, false), (false, true))) {
      val sqlConf = new SQLConf()
      Seq(SQLConf.ANSI_ENABLED.key -> "false", RapidsConf.ENABLE_TIERED_PROJECT.key -> "true",
        RapidsConf.ENABLE_PROJECT_AST.key -> legacy.toString,
        RapidsConf.ENABLE_PROJECT_AST_JIT.key -> jit.toString,
        RapidsConf.ENABLE_NATIVE_EXPRESSIONS.key -> nativeEnabled.toString)
        .foreach { case (k, v) => sqlConf.setConfString(k, v) }
      SQLConf.withExistingConf(sqlConf) {
        val rConf = new RapidsConf(sqlConf)
        val meta = GpuOverrides.wrapExpr(Alias(Multiply(Add(a, b), c), "res")(), rConf, None)
        meta.tagForGpu()
        val wrapped = GpuNativeExpressionPlanner.wrapProjectList(
          List(meta.convertToGpu().asInstanceOf[NamedExpression]), rConf)
        val flat = GpuBindReferences.bindGpuReferencesTieredNoMetrics(
          wrapped, Seq(a, b, c), sqlConf, enableAstJit = jit, enableAst = legacy).exprTiers.flatten
        assertResult(if (nativeEnabled) 2 else 0)(
          collectExpressions[GpuNativeExpression](flat).size)
        assertResult(if (jit && !nativeEnabled) 1 else 0)(
          collectExpressions[GpuAstJitExpression](flat)
            .flatMap(w => collectExpressions[GpuMultiply](Seq(w.child))).size)
        assertResult(if (legacy && !jit && !nativeEnabled) 1 else 0)(
          collectExpressions[GpuProjectAstExpression](flat)
            .flatMap(w => collectExpressions[GpuMultiply](Seq(w.child))).size)
      }
    }
    for (nativeEnabled <- Seq(false, true)) {
      withGpuSparkSession(spark => {
        val df = spark.range(1, 20).filter(round(col("id"), -1) * lit(2L) > 0L)
          .select((col("id") * lit(3L)).as("p"), round(col("id"), -1).as("r"))
        ExecutionPlanCaptureCallback.startCapture()
        df.collect()
        val plans = ExecutionPlanCaptureCallback.getResultsWithTimeout()
        assertResult(if (nativeEnabled) 4 else 0)(countNativeWrappers(plans))
      }, conf = nativeConf(nativeEnabled))
    }
  }

  for (nativeEnabled <- Seq(false, true)) {
    val suffix = s"native=$nativeEnabled"
    val multiBatchAst = Map(RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "64",
      RapidsConf.ENABLE_PROJECT_AST.key -> "true", RapidsConf.ENABLE_PROJECT_AST_JIT.key -> "true")

    testSparkResultsAreEqual(s"Multiply and Round on shared integral generator ($suffix)",
      longsDf, conf = nativeConf(nativeEnabled, extra = multiBatchAst), repart = 3, sort = true)(
      df => df.select(col("longs"), (col("longs") * col("more_longs")).as("ll"),
        (col("longs") * lit(3L)).as("ls"), (lit(-2L) * col("longs")).as("sl"),
        (col("longs").cast(ByteType) * lit(2.toByte)).as("bb"),
        round(col("longs"), -2).as("r2"), bround(col("longs"), -2).as("br2"),
        round(col("longs"), -19).as("r19"), bround(col("longs"), -19).as("br19"),
        round(col("longs"), -20).as("r20")))

    testSparkResultsAreEqual(s"Floating-point Multiply and Round with NaNs/Infs/zeros ($suffix)",
      mixedDoubleDf, conf = nativeConf(nativeEnabled, extra = multiBatchAst),
      incompat = true, maxFloatDiff = 1e-6, repart = 2, sort = true)(
      df => df.select(col("doubles"), col("more_doubles"),
        (col("doubles") * col("more_doubles")).as("dd"), round(col("doubles"), 0).as("r0"),
        bround(col("doubles"), 0).as("br0"), round(col("doubles"), 2).as("r2"),
        round(col("doubles"), 350).as("r_hi"), round(col("doubles"), -350).as("r_lo")))

    testSparkResultsAreEqualWithCapture(
      s"Decimal32/64/128 and negative-scale Multiply and Round ($suffix)",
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
      conf = nativeConf(nativeEnabled, extra = Map(RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "128",
        SQLConf.LEGACY_ALLOW_NEGATIVE_SCALE_OF_DECIMAL_ENABLED.key -> "true")),
      repart = 2, sort = true)(
      df => df.select(col("id"), (col("d32") * col("d32")).as("p32"),
        (col("d32") * col("d64")).as("p64_128"), (col("d128a") * col("d128b")).as("p128_long"),
        (col("dneg") * col("dneg")).as("pneg"), round(col("d32"), 1).as("rd1"),
        bround(col("d32"), -1).as("brd_n1"), round(col("d128a"), 4).as("rd128"),
        round(col("d32"), 10).as("rd_noop"))) { (_, plan) =>
        assertResult(if (nativeEnabled) 8 else 0)(countNativeWrappers(Seq(plan)))
      }

    testBothCpuGpuExpectedException[Exception](s"ANSI Multiply overflow ($suffix)", _ => true,
      longsDf, conf = nativeConf(nativeEnabled, ansiEnabled = true))(
      df => df.select(col("longs") * lit(4L)))
  }

  testSparkResultsAreEqual("Native round returns null for a null scale", longsDf,
    conf = nativeConf(nativeEnabled = true), repart = 2, existClasses = "GpuNativeArithmetic")(
    df => df.selectExpr("round(longs, CAST(NULL AS INT))"))

  private val negativeScales =
    Map(SQLConf.LEGACY_ALLOW_NEGATIVE_SCALE_OF_DECIMAL_ENABLED.key -> "true")

  private def checkNative(plan: SparkPlan, count: Int): Unit = {
    assertResult(count)(countNativeWrappers(Seq(plan)))
    ExecutionPlanCaptureCallback.assertContains(plan, "GpuProjectExec")
    ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuCpuBridgeExpression")
  }

  private def decimalBounds(spark: SparkSession): DataFrame = {
    val limit = new java.math.BigDecimal("9" * 38)
    val one = java.math.BigDecimal.ONE
    val rows = Seq(Row(0, limit, one), Row(1, limit.negate(), one.negate()),
      Row(2, limit, one.negate()), Row(3, limit.negate(), one),
      Row(4, null, one), Row(5, one, null), Row(6, limit, java.math.BigDecimal.ZERO),
      Row(7, limit.negate(), java.math.BigDecimal.ZERO))
    spark.createDataFrame(spark.sparkContext.parallelize(rows, 2),
      StructType(Seq(StructField("id", IntegerType), StructField("a", DecimalType(38, 0)),
        StructField("b", DecimalType(38, 0)))))
  }

  for (enabled <- Seq(false, true)) {
    testSparkResultsAreEqualWithCapture(s"Decimal128 add/sub bounds and nulls native=$enabled",
      decimalBounds, conf = nativeConf(enabled), repart = 2, sort = true)(
      _.selectExpr("id", "a + b", "a - b", "a + 1", "a - 1", "1 + a", "1 - a")) {
      (_, plan) =>
        checkNative(plan, if (enabled) 6 else 0)
        // Spark 3.3's final overflow check must be inside the native operation.
        val checks = collect(plan) {
          case p: GpuProjectExec => collectExpressions[GpuCheckOverflow](p.projectList)
        }.flatten
        assert(!checks.exists(_.child.isInstanceOf[GpuNativeExpression]))
    }

    testSparkResultsAreEqualWithCapture(s"CASE WHEN first match and nulls native=$enabled",
      spark => {
        import spark.implicits._
        (0 until 512).map(i => (i, if (i % 5 == 0) None else Some(i % 3), -i))
          .toDF("id", "x", "y")
      }, conf = nativeConf(enabled), repart = 2, sort = true)(
      _.selectExpr("id", "id - y", "CASE WHEN x = 1 THEN id WHEN x > 0 THEN y ELSE 42 END",
        "CASE WHEN x = 1 THEN y WHEN x > 0 THEN id END",
        "CASE WHEN x = 1 THEN 1 WHEN x > 0 THEN 2 WHEN x IS NULL THEN 3 END")) {
      (_, plan) =>
        checkNative(plan, if (enabled) 4 else 0)
        val cases = collect(plan) {
          case p: GpuProjectExec => collectExpressions[GpuNativeCaseWhen](p.projectList)
        }.flatten
        assertResult(if (enabled) 3 else 0)(cases.size)
        assert(!cases.exists(_.isInstanceOf[shims.NullIntolerantShim]))
    }

    testSparkResultsAreEqualWithCapture(s"ANSI CASE WHEN side effects native=$enabled",
      spark => {
        import spark.implicits._
        Seq(Long.MaxValue, 2L, 0L).toDF("x")
      }, conf = nativeConf(enabled, ansiEnabled = true), repart = 1, sort = true)(
      _.selectExpr("x", "CASE WHEN x > 256 THEN x ELSE x + 1L END",
        "CASE WHEN x <= 256 THEN x + 1L ELSE x END",
        "CASE WHEN x > 256 THEN x WHEN x - 1L > 0 THEN 1L ELSE 0L END")) { (_, plan) =>
      // Only the arithmetic may be wrapped, including in a WHEN predicate.
      checkNative(plan, if (enabled) 3 else 0)
      ExecutionPlanCaptureCallback.assertContains(plan, "GpuCaseWhen")
      ExecutionPlanCaptureCallback.assertNotContain(plan, "GpuNativeCaseWhen")
    }

    testSparkResultsAreEqualWithCapture(s"ANSI CASE with a later addition native=$enabled",
      spark => {
        import spark.implicits._
        Seq(257L, 2L, -1L).toDF("x")
      }, conf = nativeConf(enabled, ansiEnabled = true), repart = 1, sort = true)(
      _.selectExpr("CASE WHEN x > 256 THEN x WHEN x + 1L > 0 THEN 1L ELSE 0L END")) {
      (_, plan) =>
        // The ANSI addition can be routed independently of the enclosing CASE.
        checkNative(plan, if (enabled) 1 else 0)
        val cases = collect(plan) {
          case p: GpuProjectExec => collectExpressions[GpuCaseWhen](p.projectList)
        }.flatten
        assertResult(1)(cases.size)
        assert(cases.head.hasSideEffects)
        assertResult(0)(collect(plan) {
          case p: GpuProjectExec => collectExpressions[GpuNativeCaseWhen](p.projectList).size
        }.sum)
    }

    testSparkResultsAreEqualWithCapture(s"ANSI CASE WHEN after a null predicate native=$enabled",
      spark => {
        import spark.implicits._
        Seq((Some(true), 1), (Some(false), 2), (None, 3), (None, 0)).toDF("nullable_cond", "x")
      }, conf = nativeConf(enabled, ansiEnabled = true), repart = 1, sort = true)(
      // The addition makes the second predicate potentially throwing under ANSI.
      _.selectExpr("x", "CASE WHEN nullable_cond THEN 10 WHEN x > 0 THEN 20 ELSE 30 END",
        "CASE WHEN nullable_cond THEN 10 WHEN x + 1 > 1 THEN 20 ELSE 30 END")) { (_, plan) =>
      checkNative(plan, if (enabled) 2 else 0)
      ExecutionPlanCaptureCallback.assertContains(plan, "GpuCaseWhen")
    }
  }

  for (op <- Seq("+", "-")) {
    testBothCpuGpuExpectedException[Exception](s"ANSI Decimal128 $op overflow",
      e => Iterator.iterate[Throwable](e)(_.getCause).takeWhile(_ != null)
        .exists(_.isInstanceOf[ArithmeticException]),
      decimalBounds, conf = nativeConf(true, ansiEnabled = true), repart = 2) { df =>
      val result = df.selectExpr(s"a $op b")
      if (df.sparkSession.conf.get(RapidsConf.SQL_ENABLED.legacyKey).toBoolean) {
        checkNative(result.queryExecution.executedPlan, 1)
      }
      result
    }
  }

  testSparkResultsAreEqualWithCapture("Decimal128 add/sub with scale gap 39", spark => {
    val rows = Seq("0", "10", "-10", "1E38", "-1E38", null).zipWithIndex.map { case (x, i) =>
      Row(i, Option(x).map(new java.math.BigDecimal(_)).orNull,
        new java.math.BigDecimal("0.12345678901234567890123456789012345678"))
    }
    spark.createDataFrame(spark.sparkContext.parallelize(rows, 2),
      StructType(Seq(StructField("id", IntegerType), StructField("a", DecimalType(38, -1)),
        StructField("b", DecimalType(38, 38)))))
  }, conf = nativeConf(true, extra = negativeScales), repart = 2, sort = true)(
    _.selectExpr("id", "a + b", "b - a")) { (_, plan) => checkNative(plan, 2) }

  testSparkResultsAreEqual("Native opt-in falls back for product scale -50",
    spark => spark.createDataFrame(
      spark.sparkContext.parallelize(Seq(Row(new java.math.BigDecimal("2E+25")))),
      StructType(Seq(StructField("d", DecimalType(5, -25))))),
    conf = nativeConf(true, extra = negativeScales), repart = 2,
    existClasses = "GpuDecimalMultiply", nonExistClasses = "GpuNativeArithmetic")(
    df => df.select(col("d") * col("d")))

  for (scale <- Seq(32, -39)) {
    test(s"Native multiply falls back for operand scale $scale") {
      withGpuSparkSession(spark => {
        val dt = DecimalType(if (scale == 32) 38 else 5, scale)
        val df = spark.createDataFrame(spark.sparkContext.parallelize(Seq(
          Row(java.math.BigDecimal.valueOf(2, dt.scale)))), StructType(Seq(StructField("d", dt))))
        val result = df.repartition(2).select(col("d") * col("d"))
        // Check routing without executing the legacy kernel beyond its rescale limit.
        ExecutionPlanCaptureCallback.assertContains(result, "GpuDecimalMultiply")
        ExecutionPlanCaptureCallback.assertNotContain(result, "GpuNativeArithmetic")
      }, conf = nativeConf(true, extra = negativeScales))
    }
  }

  test("Native decimal scale adjustment boundaries") {
    withGpuSparkSession(_ => {
      val conf = new RapidsConf(Map(RapidsConf.ENABLE_NATIVE_EXPRESSIONS.key -> "true"))
      def input(i: Int, s: Int) = GpuBoundReference(i, DecimalType(38, s), true)(
        NamedExpression.newExprId, s"d$i")
      def routed(l: Int, r: Int, out: Int): Boolean = {
        val mul = GpuDecimalMultiply(input(0, l), input(1, r), DecimalType(38, out))
        GpuNativeExpressionPlanner.wrapExpression(mul, conf).isInstanceOf[GpuNativeExpression]
      }
      val add = org.apache.spark.sql.rapids.GpuAdd(input(0, -39), input(1, -39), false)()
      assert(GpuNativeExpressionPlanner.wrapExpression(add, conf) == add)
      assert(!routed(-39, 1, -38) && !routed(1, -39, -38))
      assert(!routed(0, 0, 1) && !routed(32, 32, 6))
      assert(routed(-38, 0, -38) && routed(38, 38, 38))
    }, conf = nativeConf(true, extra = negativeScales))
  }

  test("Native multiply preserves isnotnull filter inference") {
    withGpuSparkSession(spark => {
      import spark.implicits._
      val input = Seq((Option(1L), Option(2L))).toDF("x", "y").repartition(2)
        .queryExecution.sparkPlan
      val Seq(x, y) = input.output
      val product = GpuNativeArithmetic(GpuMultiply(x, y)(), MultiplyNativeOp)
      assert(x.nullable && y.nullable)
      assert(GpuFilterExec(GpuIsNotNull(product), input)().output.forall(!_.nullable))
    }, conf = nativeConf(true))
  }

  test("Native opt-in -0.0 sign normalization") {
    withGpuSparkSession(spark => {
      import spark.implicits._
      val df = Seq((0, -0.0f, -0.0), (1, -0.001f, -0.001), (2, -1.0f, -1.0))
        .toDF("id", "f", "d").repartition(2)
        .select(col("id"), round(col("f"), 0), round(col("f"), 2), round(col("f"), -1),
          round(col("f"), 50), round(col("d"), 0), round(col("d"), 400), bround(col("d"), 400),
          round(col("f"), -50))
      ExecutionPlanCaptureCallback.startCapture()
      val rows = df.collect().sortBy(_.getInt(0))
      val plans = ExecutionPlanCaptureCallback.getResultsWithTimeout()
      assertResult(8)(countNativeWrappers(plans))
      assertResult(-1.0f)(rows(2).getFloat(4))
      assertResult(0.0f)(rows(2).getFloat(8))
      for (i <- 1 to 4) assertResult(0)(java.lang.Float.floatToRawIntBits(rows(0).getFloat(i)))
      for (i <- 5 to 7) assertResult(0L)(java.lang.Double.doubleToRawLongBits(rows(0).getDouble(i)))
      assertResult(0)(java.lang.Float.floatToRawIntBits(rows(1).getFloat(2)))
      assertResult(0)(java.lang.Float.floatToRawIntBits(rows(2).getFloat(3)))
    }, conf = nativeConf(nativeEnabled = true))
  }

  test("Native opt-in ANSI Round(-19) and narrow Decimal bounds") {
    withGpuSparkSession(_ => {
      val rConf = new RapidsConf(Map(RapidsConf.ENABLE_NATIVE_EXPRESSIONS.key -> "true"))
      val lRef = GpuBoundReference(0, LongType, nullable = true)(NamedExpression.newExprId, "l")
      withResource(ColumnVector.fromBoxedLongs(5000000000000000000L, null)) { cv =>
        withResource(new ColumnarBatch(
          Array(GpuColumnVector.from(cv.incRefCount(), LongType)), 2)) { b =>
          val r19 = GpuNativeExpressionPlanner.wrapExpression(
            GpuRound(lRef, GpuLiteral(-19, IntegerType), LongType, ansiEnabled = true), rConf)
          val br19 = GpuNativeExpressionPlanner.wrapExpression(
            GpuBRound(lRef, GpuLiteral(-19, IntegerType), LongType, ansiEnabled = true), rConf)
          intercept[ArithmeticException](withResource(r19.columnarEval(b))(_ => ()))
          // Check routing without executing an overflowing predicate on the legacy path.
          val conditional = GpuCaseWhen(Seq(GpuIsNotNull(lRef) -> lRef, GpuIsNotNull(r19) -> lRef))
          val planned = GpuNativeExpressionPlanner.wrapExpression(conditional, rConf)
          assert(collectExpressions[GpuNativeCaseWhen](Seq(planned)).isEmpty)
          withResource(GpuIf(GpuLiteral(false), r19, br19).columnarEval(b)) { ok =>
            withResource(ok.getBase.copyToHost())(h => assertResult(0L)(h.getLong(0)))
          }
        }
      }
      val dt = DecimalType(5, 2)
      val (dL, dR) = (GpuBoundReference(0, dt, true)(NamedExpression.newExprId, "l"),
        GpuBoundReference(1, dt, true)(NamedExpression.newExprId, "r"))
      withResource(ColumnVector.fromDecimals(new java.math.BigDecimal("500.00"))) { cv =>
        withResource(new ColumnarBatch(Array(
          GpuColumnVector.from(cv.incRefCount(), dt),
          GpuColumnVector.from(cv.incRefCount(), dt)), 1)) { b =>
          val dMul = GpuNativeExpressionPlanner.wrapExpression(
            GpuDecimalMultiply(dL, dR, dt, failOnError = true), rConf)
          intercept[ArithmeticException](withResource(dMul.columnarEval(b))(_ => ()))
        }
      }
    }, conf = nativeConf(nativeEnabled = true))
  }

  testSparkResultsAreEqualWithCapture(
    "Tiered Project shares native (a + b) across (a + b) + c and (a + b) - c",
    spark => {
      val rows = Seq(
        Row(0, 10L, 20L, 3L, BigDecimal("100.25"), BigDecimal("50.75"), BigDecimal("10.50")),
        Row(1, -15L, 40L, -7L, BigDecimal("-999.99"), BigDecimal("123.45"), BigDecimal("0.05")),
        Row(2, null, 5L, 2L, null, BigDecimal("1.00"), BigDecimal("2.00")),
        Row(3, 8L, null, 4L, BigDecimal("3.50"), null, BigDecimal("1.25")),
        Row(4, 8L, 9L, null, BigDecimal("3.50"), BigDecimal("4.50"), null))
      val dt = DecimalType(38, 2)
      val schema = StructType(Seq(
        StructField("id", IntegerType, nullable = false),
        StructField("a", LongType), StructField("b", LongType), StructField("c", LongType),
        StructField("da", dt), StructField("db", dt), StructField("dc", dt)))
      spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), schema)
    },
    conf = nativeConf(nativeEnabled = true, extra = Map(
      RapidsConf.ENABLE_PROJECT_AST.key -> "true",
      RapidsConf.ENABLE_PROJECT_AST_JIT.key -> "true")),
    repart = 2, sort = true)(
    _.selectExpr("id", "(a + b) + c", "(a + b) - c", "(da + db) + dc", "(da + db) - dc",
      "(CASE WHEN a > b THEN a ELSE b END) + c", "(CASE WHEN a > b THEN a ELSE b END) - c",
      "abs(a + b)")) { (_, plan) =>
      val proj = collect(plan) {
        case p: GpuProjectExec if p.projectList.size == 8 => p
      }.head
      for (legacy <- Seq(false, true); jit <- Seq(false, true)) {
        val addSubTiers = GpuBindReferences.bindGpuReferencesTieredNoMetrics(
          proj.projectList.slice(1, 3), proj.child.output, proj.conf,
          enableAst = legacy, enableAstJit = jit).exprTiers
        assertResult(2)(addSubTiers.size)
        assertResult(1)(collectExpressions[GpuNativeArithmetic](addSubTiers.head).size)
        assertResult(2)(collectExpressions[GpuNativeArithmetic](addSubTiers.last).size)
        assertResult(false)(collectExpressions[GpuNativeArithmetic](addSubTiers.last)
          .exists(_.child.isInstanceOf[GpuBoundReference]))
        assert(collectExpressions[GpuProjectAstExpressionBase](addSubTiers.flatten).isEmpty)

        val tiers = GpuBindReferences.bindGpuReferencesTieredNoMetrics(
          proj.projectList, proj.child.output, proj.conf,
          enableAst = legacy, enableAstJit = jit).exprTiers
        assert(tiers.size >= 2)
        assertResult(8)(collectExpressions[GpuNativeArithmetic](tiers.flatten).size)
        assertResult(1)(collectExpressions[GpuNativeCaseWhen](tiers.flatten).size)
        assertResult(false)(collectExpressions[GpuNativeArithmetic](tiers.flatten)
          .exists(_.child.isInstanceOf[GpuBoundReference]))
        assertResult(if (jit) 1 else 0)(
          collectExpressions[GpuAstJitExpression](tiers.flatten).size)
      }
    }

  testSparkResultsAreEqualWithCapture(
    "Tiered Project preserves ANSI CASE WHEN short-circuiting with shared native branches",
    spark => {
      import spark.implicits._
      Seq(Long.MaxValue, 200L, 2L, -5L).toDF("x")
    },
    conf = nativeConf(nativeEnabled = true, ansiEnabled = true, extra = Map(
      RapidsConf.ENABLE_PROJECT_AST.key -> "true",
      RapidsConf.ENABLE_PROJECT_AST_JIT.key -> "true")),
    repart = 2, sort = true)(
    _.selectExpr("x",
      "CASE WHEN x > 256 THEN x ELSE x + 1L END",
      "CASE WHEN x > 128 THEN x ELSE x + 1L END")) { (_, plan) =>
      val proj = collect(plan) {
        case p: GpuProjectExec if p.projectList.size == 3 => p
      }.head
      val plainTiers = GpuBindReferences.bindGpuReferencesTieredNoMetrics(
        proj.projectList, proj.child.output, proj.conf).exprTiers
      assertResult(1)(plainTiers.size)
      assertResult(2)(collectExpressions[GpuNativeArithmetic](plainTiers.head).size)

      val jitTiers = GpuBindReferences.bindGpuReferencesTieredNoMetrics(
        proj.projectList, proj.child.output, proj.conf,
        enableAst = true, enableAstJit = true).exprTiers
      assert(collectExpressions[GpuNativeArithmetic](jitTiers.dropRight(1).flatten).isEmpty)
      assertResult(2)(collectExpressions[GpuNativeArithmetic](jitTiers.last).size)
      assertResult(true)(collectExpressions[GpuCaseWhen](jitTiers.last).forall(_.hasSideEffects))
      assert(collectExpressions[GpuNativeCaseWhen](jitTiers.flatten).isEmpty)
    }
}
