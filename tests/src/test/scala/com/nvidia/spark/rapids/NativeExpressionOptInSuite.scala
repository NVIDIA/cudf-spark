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
import org.apache.spark.sql.functions.{bround, col, get_json_object, lit, round}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{ExecutionPlanCaptureCallback, GpuBRound, GpuDecimalMultiply, GpuMultiply, GpuRound}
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

  private def jsonExprs(plan: SparkPlan) = {
    val exprs = collectWithSubqueries(plan) { case p => p.expressions }.flatten
    assert(collectExpressions[GpuCpuBridgeExpression](exprs).isEmpty); exprs
  }
  for (enabled <- Seq(false, true); f <- Seq("'a', 'b'", "'a', 'x.y', '', CAST(NULL AS STRING)")) {
    testSparkResultsAreEqualWithCapture(s"json_tuple ($f, native=$enabled)", spark => {
      import spark.implicits._
      val (hi, lo) = ("\\" + "uD800", "\\" + "uDC00")
      Seq("""{"a":1,"a":2,"a":null,"x.y":"literal","":3}""", null, "{}", """{"a":4,"x":{"y":1}}""",
        s"""{"a":"$hi","a":2,"b":1}""", s"""{"b":1,"a":"$hi"}""", s"""{"a":["$hi"],"b":"$lo"}""",
        s"""{"a":"$hi$lo","b":1}""").toDF("j").repartition(2)
    }, conf = nativeConf(enabled, extra = Map(RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "256")),
      repart = 0, sort = true)(df => df.selectExpr("j", s"json_tuple(j, $f)")) { (_, plan) =>
      val tuples = collectExpressions[GpuJsonTupleBase](jsonExprs(plan))
      assert(tuples.size == 1 && tuples.head.isInstanceOf[GpuNativeJsonTuple] == enabled &&
        (!enabled || tuples.head.children.size == 1))
    }
  }
  for ((enabled, combine, jsonNative) <- Seq(
      (false, false, true), (true, true, true), (true, false, true), (true, true, false))) {
    val paths = Seq("$.a[0]", "$.*", "$[", "$[2147483648]", "$['?']", "$.?", "$.a'b",
      "$.['a?b']", "$['a?b']")
    val conf = nativeConf(enabled, extra = Map(RapidsConf.ENABLE_TIERED_PROJECT.key -> "true",
      RapidsConf.ENABLE_COMBINED_EXPRESSIONS.key -> "true", RapidsConf.EXPLAIN.key -> "ALL",
      (RapidsConf.ENABLE_COMBINED_EXPR_PREFIX + "GpuGetJsonObject") -> combine.toString,
      (RapidsConf.ENABLE_NATIVE_EXPR_PREFIX + "GpuGetJsonObject") -> jsonNative.toString,
      RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "64"))
    testSparkResultsAreEqualWithCapture(s"JSON ($enabled,$combine,$jsonNative)", spark => {
      import spark.implicits._
      val u8 = java.nio.charset.StandardCharsets.UTF_8
      val bad = """{"a":["""".getBytes(u8) ++ Array.fill[Byte](96)(-1) ++ """"]}""".getBytes(u8)
      val lone = ("""{"a":["\""" + """uD800"],"?":1}""").getBytes(u8)
      Seq(("""{"a":[1],"a'b":"ok","?":2,"a?b":4}""".getBytes(u8), 3L), ("[3]".getBytes(u8), 4L),
        (null, 5L), ("{bad".getBytes(u8), 6L), (bad, 7L), (lone, 8L)).toDF("jb", "x").repartition(2)
    }, conf = conf, repart = 0, sort = true)(df =>
      df.select((paths.map(get_json_object(col("jb").cast(StringType), _)) :+
        (col("x") * lit(2L))): _*)) { (_, plan) =>
      val children = collectExpressions[GpuNativeExpression](jsonExprs(plan)).map(_.child)
      if (!enabled) assert(children.isEmpty)
      else if (!jsonNative) assert(children.map(_.getClass) == Seq(classOf[GpuMultiply]))
      else if (combine) assert(children.collect { case m: GpuMultiGetJsonObject =>
        m.rawPaths.toSet == paths.toSet && m.targetBatchSize == 64L
      } == Seq.fill(paths.size)(true))
      else assert(children.count(_.isInstanceOf[GpuGetJsonObject]) == paths.size)
    }
  }
  testSparkResultsAreEqualWithCapture("Nested native 16-path JSON and shared arithmetic tiering",
      spark => {
        import spark.implicits._
        val row = (0 until 16).map(i => s""""f$i":"${"x" * i}"""").mkString("{", ",", "}")
        Seq((row, 3L), ("""{"f0":"abcd","f15":"z"}""", -4L), (null, 5L), ("{bad", 0L))
          .toDF("j", "x").repartition(2)
      },
      conf = nativeConf(true, extra = Map(RapidsConf.ENABLE_TIERED_PROJECT.key -> "true",
        RapidsConf.ENABLE_COMBINED_EXPRESSIONS.key -> "true")),
      repart = 0, sort = true)(df => df.selectExpr(
        ((0 until 16).map(i => s"length(get_json_object(j, '$$.f$i')) * 2 AS c$i") ++
          Seq("(x * 2L) + 1L AS s0", "(x * 2L) + 3L AS s1")): _*)) { (_, plan) =>
    jsonExprs(plan)
    val proj = collect(plan) { case p: GpuProjectExec => p }.head
    for ((ast, jit) <- Seq((false, false), (true, false), (false, true))) {
      val tiers = GpuBindReferences.bindGpuReferencesTieredNoMetrics(proj.projectList,
        proj.child.output, proj.conf, enableAst = ast, enableAstJit = jit).exprTiers
      assertResult(1)(collectExpressions[GpuMultiGetJsonObject](tiers.flatten).size)
      val expected = if (jit) {
        Seq(Seq(classOf[GpuMultiGetJsonObject]), Seq.fill(17)(classOf[GpuMultiply]), Nil)
      } else {
        Seq(Seq(classOf[GpuMultiGetJsonObject], classOf[GpuMultiply]),
          Seq.fill(16)(classOf[GpuMultiply]))
      }
      assertResult(expected)(tiers.map(
        collectExpressions[GpuNativeExpression](_).map(_.child.getClass).sortBy(_.getName)))
    }
  }
  test("Native JSON combined tiering, verification, per-expression toggles and EXPLAIN") {
    import GpuNativeExpressionPlanner._
    val (sqlConf, nKey) = (new SQLConf(), RapidsConf.ENABLE_NATIVE_EXPRESSIONS.key)
    Seq(RapidsConf.ENABLE_TIERED_PROJECT, RapidsConf.ENABLE_COMBINED_EXPRESSIONS,
      RapidsConf.ENABLE_NATIVE_EXPRESSIONS).foreach(c => sqlConf.setConfString(c.key, "true"))
    SQLConf.withExistingConf(sqlConf) {
      val json = AttributeReference("j", StringType)()
      val exprs = List.tabulate(16)(i =>
        GpuAlias(GpuGetJsonObject(json, GpuLiteral(s"$$.f$i"))(None, 0), s"f$i")())
      val tiers = GpuBindReferences.bindGpuReferencesTieredNoMetrics(
        wrapProjectList(exprs, new RapidsConf(sqlConf)), Seq(json), sqlConf)
      assert(collectExpressions[GpuNativeExpression](tiers.exprTiers.flatten)
        .map(_.child.getClass) == Seq(classOf[GpuMultiGetJsonObject]))
    }
    val conf = new RapidsConf(Map(nKey -> "true"))
    def bRef(i: Int, dt: DataType) = GpuBoundReference(i, dt, true)(NamedExpression.newExprId, "c")
    val (ref, num, badDec) = (bRef(0, StringType), bRef(1, LongType), bRef(2, DecimalType(38, 32)))
    val get = GpuGetJsonObject(ref, GpuLiteral(null, StringType))(None, 0)
    val cands = Seq(get, GpuMultiply(num, num, failOnError = false)(),
      GpuJsonTuple(Seq(ref, ref)), GpuDecimalMultiply(badDec, badDec, DecimalType(38, 6)))
    val wrapped = wrapExpression(get, conf).asInstanceOf[GpuExpression]
    assert(wrapped.hasSideEffects == get.hasSideEffects && wrapped.nullable &&
      wrapGenerator(GpuJsonTuple(Seq(ref, ref)), conf).isInstanceOf[GpuJsonTuple])
    for (c <- Seq(Map(nKey -> "false"), Map(nKey -> "true", RapidsConf.EXPLAIN.key -> "NONE"))) {
      assertResult("")(formatSelectionExplanation(cands, new RapidsConf(c))._2)
    }
    for (mode <- Seq("NOT_ON_GPU", "ALL")) {
      val tConf = new RapidsConf(Map(nKey -> "true", RapidsConf.EXPLAIN.key -> mode,
        (RapidsConf.ENABLE_NATIVE_EXPR_PREFIX + "GpuGetJsonObject") -> "false",
        "spark.rapids.sql.expression.native.GpuRound" -> "false"))
      val (rewritten, explain) = formatSelectionExplanation(cands, tConf)
      assert((rewritten.head eq get) && rewritten(1).isInstanceOf[GpuNativeExpression] &&
        !isNativeEnabledFor(GpuRound(num, GpuLiteral(0, IntegerType), LongType, false), tConf))
      Seq("<GpuMultiply>", "cudf_spark_lib", "GpuGetJsonObject=false",
        "json_tuple field names must be literals", "decimal scales (32, 32 -> 6)")
        .foreach(tok => assert(explain.contains(tok), explain))
    }
    withGpuSparkSession(_ => {
      val (rewritten, explain) = formatSelectionExplanation(
        Seq(GpuGetJsonObject(ref, GpuLiteral(null, StringType))(Some("verify"), 1)), conf)
      assert(!rewritten.head.isInstanceOf[GpuNativeExpression] &&
        explain.contains("savePathForVerify is enabled"))
      withResource(new ColumnarBatch(
          Array(GpuColumnVector.from(ColumnVector.fromStrings("{}"), StringType)), 1)) { batch =>
        withResource(wrapped.columnarEval(batch))(r => assert(r.getBase.getNullCount == 1L))
      }
    }, conf = nativeConf(true))
  }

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
        assertResult(if (nativeEnabled) 1 else 0)(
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

    testSparkResultsAreEqual(s"ANSI conditional short-circuit tiering ($suffix)", longsDf,
      conf = nativeConf(nativeEnabled, ansiEnabled = true), repart = 2, sort = true)(df =>
      df.selectExpr("longs", "IF(more_longs < 0, round(longs, -19), 0L)",
        "IF(more_longs < -1, round(longs, -19), 1L)",
        "CASE WHEN more_longs < 0 THEN longs * 4L ELSE 2L END",
        "CASE WHEN more_longs < -1 THEN longs * 4L ELSE 3L END"))
  }

  testSparkResultsAreEqual("Native round returns null for a null scale", longsDf,
    conf = nativeConf(nativeEnabled = true), repart = 2, existClasses = "GpuNativeExpression")(
    df => df.selectExpr("round(longs, CAST(NULL AS INT))"))

  private val negativeScales =
    Map(SQLConf.LEGACY_ALLOW_NEGATIVE_SCALE_OF_DECIMAL_ENABLED.key -> "true")

  testSparkResultsAreEqual("Native opt-in falls back for product scale -50",
    spark => spark.createDataFrame(
      spark.sparkContext.parallelize(Seq(Row(new java.math.BigDecimal("2E+25")))),
      StructType(Seq(StructField("d", DecimalType(5, -25))))),
    conf = nativeConf(true, extra = negativeScales), repart = 2,
    existClasses = "GpuDecimalMultiply", nonExistClasses = "GpuNativeExpression")(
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
        ExecutionPlanCaptureCallback.assertNotContain(result, "GpuNativeExpression")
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
      val product = GpuNativeExpression(GpuMultiply(x, y)())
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
}
