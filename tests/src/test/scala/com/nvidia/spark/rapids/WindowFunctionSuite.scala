/*
 * Copyright (c) 2020-2026, NVIDIA CORPORATION.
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

import org.apache.spark.SparkConf
import org.apache.spark.sql.Row
import org.apache.spark.sql.expressions.{Window, WindowSpec}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims._
import org.apache.spark.sql.types.DecimalType

class WindowFunctionSuite extends SparkQueryCompareTestSuite {
  // The logical plan optimizer in Spark 3.0.x is non-deterministic when planning windows
  // over the same range, so avoid trying to compare canonicalized plans on Spark 3.0.x
  private val skipRangeCanon = cmpSparkVersion(3, 1, 1) < 0

  private def boundedSumInput(first: Long, second: Long, third: Long,
      withNulls: Boolean = false): SparkSession => DataFrame = spark => {
    val (size, secondId, thirdId) = if (withNulls) (5L, 2, 4) else (3L, 1, 2)
    spark.range(0L, size, 1L, 1).selectExpr("id",
      s"CASE id WHEN 0 THEN ${first}L WHEN $secondId THEN ${second}L " +
        s"WHEN $thirdId THEN ${third}L ELSE CAST(NULL AS BIGINT) END AS x")
  }

  private def boundedSum(df: DataFrame, bound: Long = 2L): DataFrame =
    df.select(col("id"), sum("x").over(Window.orderBy("id")
      .rowsBetween(-bound, bound)).as("s"))

  private def boundedSumConf(ansi: Boolean): SparkConf = new SparkConf()
    .set("spark.sql.ansi.enabled", ansi.toString)
    .set("spark.sql.adaptive.enabled", "false")

  private def isOverflowException(e: Throwable): Boolean =
    Iterator.iterate(e)(_.getCause).takeWhile(_ != null).exists {
      case a: ArithmeticException => a.getMessage.toLowerCase.contains("overflow")
      case _ => false
    }

  for (first <- Seq(Long.MaxValue, Long.MinValue)) {
    val step = if (first > 0) 1L else -1L
    for (withNulls <- Seq(false, true)) {
      testBothCpuGpuExpectedException[Exception](
        s"[Window] ANSI bounded SUM intermediate overflow first=$first nulls=$withNulls",
        isOverflowException,
        boundedSumInput(first, step, -step, withNulls),
        conf = boundedSumConf(ansi = true),
        repart = 0,
        execsAllowedNonGpu = Seq("WindowExec")) { df =>
        val result = boundedSum(df, if (withNulls) 4L else 2L)
        if (df.sparkSession.conf.get("spark.rapids.sql.enabled").toBoolean) {
          ExecutionPlanCaptureCallback.assertDidFallBack(result.queryExecution.executedPlan,
            "WindowExec")
        }
        result
      }
    }

    for (withNulls <- Seq(false, true)) {
      testGpuFallback(
        s"[Window] ANSI bounded SUM cancels before overflow first=$first nulls=$withNulls",
        "WindowExec",
        boundedSumInput(first, -step, step, withNulls),
        conf = boundedSumConf(ansi = true),
        repart = 0,
        execsAllowedNonGpu = Seq("WindowExec")) { df =>
        boundedSum(df, if (withNulls) 4L else 2L)
      }
    }

    for (cancelFirst <- Seq(false, true)) {
      val second = if (cancelFirst) -step else step
      testSparkResultsAreEqual(
        s"[Window] non-ANSI bounded SUM stays on GPU first=$first cancelFirst=$cancelFirst",
        boundedSumInput(first, second, -second),
        conf = boundedSumConf(ansi = false),
        repart = 0,
        existClasses = "GpuBatchedBoundedWindowExec",
        nonExistClasses = "WindowExec") { df => boundedSum(df) }
    }
  }

  for (inputType <- Seq("TINYINT", "SMALLINT", "INT", "BIGINT", "DOUBLE",
      "DECIMAL(8, 0)", "DECIMAL(18, 0)")) {
    val fallsBack = inputType == "BIGINT"
    testSparkResultsAreEqual(
      s"[Window] ANSI bounded SUM fallback scope $inputType",
      spark => spark.range(0L, 3L, 1L, 1)
        .selectExpr("id", s"CAST(id AS $inputType) AS x"),
      conf = boundedSumConf(ansi = true)
        .set("spark.rapids.sql.variableFloatAgg.enabled", "true"),
      repart = 0,
      execsAllowedNonGpu = if (fallsBack) Seq("WindowExec") else Seq.empty,
      existClasses = if (fallsBack) "WindowExec" else "GpuBatchedBoundedWindowExec",
      nonExistClasses = if (fallsBack) "GpuBatchedBoundedWindowExec" else "WindowExec",
      // Databricks sums the unscaled value of a small decimal in a child projection.
      assumeCondition = if (inputType == "DECIMAL(8, 0)") {
        ignoreDatabricks("https://github.com/NVIDIA/cudf-spark/issues/17072")
      } else {
        null
      }) {
      df => boundedSum(df)
    }
  }

  testSparkResultsAreEqual("[Window] ANSI single-row SUM stays on GPU",
    boundedSumInput(Long.MaxValue, 1L, -1L),
    conf = boundedSumConf(ansi = true),
    repart = 0,
    existClasses = "GpuBatchedBoundedWindowExec",
    nonExistClasses = "WindowExec") { df => boundedSum(df, 0L) }

  testSparkResultsAreEqual("[Window] ANSI running SUM stays on GPU",
    boundedSumInput(Long.MaxValue, -1L, 1L),
    conf = boundedSumConf(ansi = true),
    repart = 0,
    existClasses = "GpuRunningWindowExec",
    nonExistClasses = "WindowExec") { df =>
    df.select(col("id"), sum("x").over(Window.orderBy("id")
      .rowsBetween(Window.unboundedPreceding, Window.currentRow)).as("s"))
  }

  testBothCpuGpuExpectedException[Exception](
    "[Window] analyzed ANSI bounded SUM still falls back after disabling ANSI",
    isOverflowException,
    boundedSumInput(Long.MaxValue, 1L, -1L),
    conf = boundedSumConf(ansi = true),
    repart = 0,
    execsAllowedNonGpu = Seq("WindowExec")) { df =>
    val result = boundedSum(df)
    result.queryExecution.analyzed
    df.sparkSession.conf.set("spark.sql.ansi.enabled", "false")
    if (df.sparkSession.conf.get("spark.rapids.sql.enabled").toBoolean) {
      ExecutionPlanCaptureCallback.assertDidFallBack(result.queryExecution.executedPlan,
        "WindowExec")
    }
    result
  }

  testBothCpuGpuExpectedException[Exception](
    "[Window] analyzed ANSI running SUM honors analyzed mode after disabling ANSI",
    isOverflowException,
    boundedSumInput(Long.MaxValue, 1L, -1L),
    conf = boundedSumConf(ansi = true),
    repart = 0) { df =>
    val result = df.select(col("id"), sum("x").over(Window.orderBy("id")
      .rowsBetween(Window.unboundedPreceding, Window.currentRow)).as("s"))
    result.queryExecution.analyzed
    df.sparkSession.conf.set("spark.sql.ansi.enabled", "false")
    if (df.sparkSession.conf.get("spark.rapids.sql.enabled").toBoolean) {
      ExecutionPlanCaptureCallback.assertContains(result.queryExecution.executedPlan,
        "GpuRunningWindowExec")
      ExecutionPlanCaptureCallback.assertNotContain(result.queryExecution.executedPlan,
        "WindowExec")
    }
    result
  }

  test("[Window] analyzed non-ANSI bounded SUM stays on GPU after enabling ANSI") {
    def runQuery(spark: SparkSession, checkGpuPlan: Boolean): Array[Row] = {
      val result = boundedSum(boundedSumInput(Long.MaxValue, 1L, -1L)(spark))
      result.queryExecution.analyzed
      spark.conf.set("spark.sql.ansi.enabled", "true")
      if (checkGpuPlan) {
        ExecutionPlanCaptureCallback.assertContains(result.queryExecution.executedPlan,
          "GpuBatchedBoundedWindowExec")
        ExecutionPlanCaptureCallback.assertNotContain(result.queryExecution.executedPlan,
          "WindowExec")
      }
      result.collect()
    }

    val cpuRows = withCpuSparkSession(runQuery(_, checkGpuPlan = false),
      boundedSumConf(ansi = false))
    val gpuRows = withGpuSparkSession(runQuery(_, checkGpuPlan = true),
      boundedSumConf(ansi = false))
    assertResult(cpuRows.toSeq)(gpuRows.toSeq)
  }

  def windowAggregationTester(windowSpec: WindowSpec): DataFrame => DataFrame =
    (df : DataFrame) => df.select(
      sum("dollars").over(windowSpec).as("sum_dollars"),
      min("dollars").over(windowSpec).as("min_dollars"),
      max("dollars").over(windowSpec).as("max_dollars"),
      count("*").over(windowSpec).as("count_all")
    ).orderBy("sum_dollars", "min_dollars", "max_dollars", "count_all")

  def rowNumberAggregationTester(windowSpec: WindowSpec): DataFrame => DataFrame =
    (df : DataFrame) => df.select(
      sum("dollars").over(windowSpec).as("sum_dollars"),
      min("dollars").over(windowSpec).as("min_dollars"),
      max("dollars").over(windowSpec).as("max_dollars"),
      row_number().over(windowSpec).as("row_num"),
      rank().over(windowSpec).as("rank_in_order"),
      dense_rank().over(windowSpec).as("dense_rank_in_order"),
      count("*").over(windowSpec).as("count_all")
    ).orderBy("sum_dollars", "min_dollars", "max_dollars",
              "row_num", "count_all")

  private def windowAggregationTesterForDecimal(
    windowSpec: WindowSpec, scale: Int = 0): DataFrame => DataFrame =
    (df: DataFrame) => {
      val decimalType = DecimalType(precision = 18, scale = scale)
      val sumDecimalType = DecimalType(precision = 8, scale = 0)
      df.select(
        col("uid").cast(decimalType),
        col("dollars"),
        col("dateLong").cast(decimalType)
      ).withColumn("decimalDollars", col("dollars").cast(decimalType)
      ).withColumn("sumDecimalDollars", col("dollars").cast(sumDecimalType)
      ).select(
        sum("sumDecimalDollars").over(windowSpec).as("sum_dollars"),
        min("decimalDollars").over(windowSpec).as("min_dollars"),
        max("decimalDollars").over(windowSpec).as("max_dollars"),
        count("decimalDollars").over(windowSpec).as("count_dollars")
      ).orderBy("sum_dollars", "min_dollars", "max_dollars",
                "count_dollars")
    }

  private def rowNumberAggregationTesterForDecimal(
    windowSpec: WindowSpec, scale: Int): DataFrame => DataFrame =
    (df: DataFrame) => {
      val decimalType = DecimalType(precision = 18, scale = scale)
      val sumDecimalType = DecimalType(precision = 8, scale = 0)
      df.select(
        col("uid").cast(decimalType),
        col("dollars"),
        col("dateLong").cast(decimalType)
      ).withColumn("decimalDollars", col("dollars").cast(decimalType)
      ).withColumn("sumDecimalDollars", col("dollars").cast(sumDecimalType)
      ).select(
        sum("sumDecimalDollars").over(windowSpec).as("sum_dollars"),
        min("decimalDollars").over(windowSpec).as("min_dollars"),
        max("decimalDollars").over(windowSpec).as("max_dollars"),
        row_number().over(windowSpec).as("row_num"),
        count("*").over(windowSpec).as("count_all")
      ).orderBy("sum_dollars", "min_dollars", "max_dollars",
                "row_num", "count_all")
    }

  testSparkResultsAreEqual("[Window] [ROWS] [-2, 3] ", windowTestDfOrc,
    assumeCondition = ignoreDatabricks("https://github.com/NVIDIA/cudf-spark/issues/17072")) {
    val rowsWindow = Window.partitionBy("uid")
                           .orderBy("uid", "dateLong", "dollars")
                           .rowsBetween(-2, 3)
    windowAggregationTester(rowsWindow)
    windowAggregationTesterForDecimal(rowsWindow)
  }

  testSparkResultsAreEqual("[Window] [ROWS] [-2, CURRENT ROW] ", windowTestDfOrc,
    assumeCondition = ignoreAnsi("https://github.com/NVIDIA/spark-rapids/issues/12700")) {
    val rowsWindow = Window.partitionBy("uid")
      .orderBy("uid", "dateLong", "dollars")
      .rowsBetween(-2, 0)
    windowAggregationTester(rowsWindow)
    windowAggregationTesterForDecimal(rowsWindow, scale = 1)
  }

  testSparkResultsAreEqual("[Window] [ROWS] [-2, UNBOUNDED FOLLOWING] ", windowTestDfOrc,
    assumeCondition = ignoreAnsi("https://github.com/NVIDIA/spark-rapids/issues/12700")) {
    val rowsWindow = Window.partitionBy("uid")
      .orderBy("uid", "dateLong", "dollars")
      .rowsBetween(-2, Window.unboundedFollowing)
    windowAggregationTester(rowsWindow)
    windowAggregationTesterForDecimal(rowsWindow, scale = 2)
  }

  testSparkResultsAreEqual("[Window] [ROWS] [CURRENT ROW, 3] ", windowTestDfOrc,
    assumeCondition = ignoreAnsi("https://github.com/NVIDIA/spark-rapids/issues/12700")) {
    val rowsWindow = Window.partitionBy("uid")
      .orderBy("uid", "dateLong", "dollars")
      .rowsBetween(0, 3)
    windowAggregationTester(rowsWindow)
    windowAggregationTesterForDecimal(rowsWindow, scale = 3)
  }

  testSparkResultsAreEqual("[Window] [ROWS] [CURRENT ROW, CURRENT ROW] ", windowTestDfOrc,
    assumeCondition = ignoreAnsi("https://github.com/NVIDIA/spark-rapids/issues/12700")) {
    val rowsWindow = Window.partitionBy("uid")
      .orderBy("uid", "dateLong", "dollars")
      .rowsBetween(0, 0)
    windowAggregationTesterForDecimal(rowsWindow, scale = 4)
  }

  testSparkResultsAreEqual("[Window] [ROWS] [CURRENT ROW, UNBOUNDED FOLLOWING] ",
      windowTestDfOrc,
      assumeCondition = ignoreAnsi("https://github.com/NVIDIA/spark-rapids/issues/12700")) {
    val rowsWindow = Window.partitionBy("uid")
      .orderBy("uid", "dateLong", "dollars")
      .rowsBetween(0, Window.unboundedFollowing)
    windowAggregationTesterForDecimal(rowsWindow, scale = 5)
  }

  testSparkResultsAreEqual("[Window] [ROWS] [UNBOUNDED PRECEDING, 3] ", windowTestDfOrc,
    assumeCondition = ignoreAnsi("https://github.com/NVIDIA/spark-rapids/issues/12700")) {
    val rowsWindow = Window.partitionBy("uid")
      .orderBy("uid", "dateLong", "dollars")
      .rowsBetween(Window.unboundedPreceding, 3)
    windowAggregationTester(rowsWindow)
    windowAggregationTesterForDecimal(rowsWindow, scale = 10)
  }

  testSparkResultsAreEqual("[Window] [ROWS] [UNBOUNDED PRECEDING, CURRENT ROW] ",
      windowTestDfOrc,
      new SparkConf().set("spark.sql.legacy.allowNegativeScaleOfDecimal", "true")) {
    val rowsWindow = Window.partitionBy("uid")
      .orderBy("uid", "dateLong", "dollars")
      .rowsBetween(Window.unboundedPreceding, 0)
    windowAggregationTester(rowsWindow)
    windowAggregationTesterForDecimal(rowsWindow, scale = -1)
  }

  testSparkResultsAreEqual("[Window] [ROWS] [UNBOUNDED PRECEDING, CURRENT ROW] [NO PART]",
    windowTestDfOrc,
    new SparkConf().set("spark.sql.legacy.allowNegativeScaleOfDecimal", "true")) {
    val rowsWindow = Window
        .orderBy("uid", "dateLong", "dollars")
        .rowsBetween(Window.unboundedPreceding, 0)
    windowAggregationTester(rowsWindow)
    windowAggregationTesterForDecimal(rowsWindow, scale = -1)
  }

  testSparkResultsAreEqual("[Window] [ROWS] [UNBOUNDED PRECEDING, CURRENT ROW] [ROW_NUMBER]",
      windowTestDfOrc,
      assumeCondition = ignoreAnsi("https://github.com/NVIDIA/spark-rapids/issues/12700")) {
    val rowsWindow = Window.partitionBy("uid")
      .orderBy("uid", "dateLong", "dollars")
      .rowsBetween(Window.unboundedPreceding, 0)
    rowNumberAggregationTester(rowsWindow)
    rowNumberAggregationTesterForDecimal(rowsWindow, scale = 2)
  }

  testSparkResultsAreEqual(
    "[Window] [ROWS] [UNBOUNDED PRECEDING, CURRENT ROW] [ROW_NUMBER] [WITHOUT PARTITIONBY]",
    windowTestDfOrc,
    assumeCondition = ignoreAnsi("https://github.com/NVIDIA/spark-rapids/issues/12700")) {
    val rowsWindow = Window.orderBy("uid", "dateLong", "dollars")
      .rowsBetween(Window.unboundedPreceding, 0)
    rowNumberAggregationTester(rowsWindow)
    rowNumberAggregationTesterForDecimal(rowsWindow, scale = 2)
  }

  testSparkResultsAreEqual("[Window] [ROWS] [UNBOUNDED PRECEDING, UNBOUNDED FOLLOWING] ",
      windowTestDfOrc,
      assumeCondition = ignoreAnsi("https://github.com/NVIDIA/spark-rapids/issues/12700")) {
    val rowsWindow = Window.partitionBy("uid")
                           .orderBy("uid", "dateLong", "dollars")
                           .rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)
    windowAggregationTester(rowsWindow)
    windowAggregationTesterForDecimal(rowsWindow)
  }

  testSparkResultsAreEqual("[Window] [ROWS] [Unspecified ordering] ", windowTestDfOrc) {
    val rowsWindow = Window.partitionBy("uid")
                           .rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)
    windowAggregationTester(rowsWindow)
    windowAggregationTesterForDecimal(rowsWindow)
  }

  def testAllWindowAggregations(windowClause : String): DataFrame => DataFrame =
    (df : DataFrame) => {
      df.createOrReplaceTempView("mytable")
      df.sparkSession.sql(
        s"""
           | SELECT
           |   SUM(dollars)   OVER $windowClause,
           |   MIN(dollars)   OVER $windowClause,
           |   MAX(dollars)   OVER $windowClause,
           |   COUNT(dollars) OVER $windowClause,
           |   COUNT(1)       OVER $windowClause,
           |   COUNT(*)       OVER $windowClause
           | FROM mytable
           | ORDER BY 1,2,3,4,5,6
           |
           |""".stripMargin)
    }

  testSparkResultsAreEqual("[Window] [RANGE] [ ASC] [-2 DAYS, 3 DAYS] ", windowTestDfOrc,
    skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY CAST(dateLong AS TIMESTAMP) ASC
        | RANGE BETWEEN INTERVAL 2 DAYS PRECEDING AND INTERVAL 3 DAYS FOLLOWING)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  testSparkResultsAreEqual("[Window] [RANGE] [DESC] [-2 DAYS, 3 DAYS] ", windowTestDfOrc,
    skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY CAST(dateLong AS TIMESTAMP) DESC
        | RANGE BETWEEN INTERVAL 2 DAYS PRECEDING AND INTERVAL 3 DAYS FOLLOWING)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  testSparkResultsAreEqual("[Window] [RANGE] [ ASC] [-2 DAYS, CURRENT ROW] ", windowTestDfOrc,
    skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY CAST(dateLong AS TIMESTAMP) ASC
        | RANGE BETWEEN INTERVAL 2 DAYS PRECEDING AND CURRENT ROW)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  testSparkResultsAreEqual("[Window] [RANGE] [DESC] [-2 DAYS, CURRENT ROW] ", windowTestDfOrc,
    skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY CAST(dateLong AS TIMESTAMP) DESC
        | RANGE BETWEEN INTERVAL 2 DAYS PRECEDING AND CURRENT ROW)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  testSparkResultsAreEqual("[Window] [RANGE] [ ASC] [CURRENT ROW, 3 DAYS] ", windowTestDfOrc,
    skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY CAST(dateLong AS TIMESTAMP) ASC
        | RANGE BETWEEN CURRENT ROW AND INTERVAL 3 DAYS FOLLOWING)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  testSparkResultsAreEqual("[Window] [RANGE] [DESC] [CURRENT ROW, 3 DAYS] ", windowTestDfOrc,
    skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY CAST(dateLong AS TIMESTAMP) DESC
        | RANGE BETWEEN CURRENT ROW AND INTERVAL 3 DAYS FOLLOWING)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  testSparkResultsAreEqual("[Window] [RANGE] [ ASC] [CURRENT ROW, CURRENT ROW] ",
      windowTestDfOrc, skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY CAST(dateLong AS TIMESTAMP) ASC
        | RANGE BETWEEN CURRENT ROW AND CURRENT ROW)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  testSparkResultsAreEqual("[Window] [RANGE] [DESC] [CURRENT ROW, CURRENT ROW] ",
      windowTestDfOrc, skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY CAST(dateLong AS TIMESTAMP) DESC
        | RANGE BETWEEN CURRENT ROW AND CURRENT ROW)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  testSparkResultsAreEqual("[Window] [RANGE] [ASC] [Integral Type]",
    windowTestDfOrc, skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY dollars ASC
        | RANGE BETWEEN 20 PRECEDING AND 20 FOLLOWING)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  testSparkResultsAreEqual("[Window] [RANGE] [ASC] [Short Type]", windowTestDfOrc,
      new SparkConf().set("spark.rapids.sql.window.range.short.enabled", "true"),
      skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY CAST (dollars AS SHORT) ASC
        | RANGE BETWEEN 20 PRECEDING AND 20 FOLLOWING)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  testSparkResultsAreEqual("[Window] [RANGE] [ASC] [Long Type]",
    windowTestDfOrc, skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY CAST (dollars AS LONG) ASC
        | RANGE BETWEEN 20 PRECEDING AND 20 FOLLOWING)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  testSparkResultsAreEqual("[Window] [RANGE] [ASC] [Byte Type]", windowTestDfOrc,
      new SparkConf().set("spark.rapids.sql.window.range.byte.enabled", "true"),
      skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY CAST (dollars AS Byte) ASC
        | RANGE BETWEEN 20 PRECEDING AND 20 FOLLOWING)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  testSparkResultsAreEqual("[Window] [RANGE] [ASC] [Date Type]",
    windowTestDfOrc, skipCanonicalizationCheck = skipRangeCanon) {

    val windowClause =
      """
        | (PARTITION BY uid
        | ORDER BY dt ASC
        | RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING)
        |""".stripMargin

    testAllWindowAggregations(windowClause)
  }

  IGNORE_ORDER_testSparkResultsAreEqual("[Window] [MIXED WINDOW SPECS] ",
      windowTestDfOrc, skipCanonicalizationCheck = skipRangeCanon) {
    (df : DataFrame) => {
      df.createOrReplaceTempView("mytable")
      // scalastyle:off line.size.limit
      df.sparkSession.sql(
        s"""
           | SELECT
           |  SUM(dollars)  OVER (PARTITION BY uid   ORDER BY CAST(dateLong AS TIMESTAMP)  ASC  RANGE BETWEEN INTERVAL 2 DAYS PRECEDING AND CURRENT ROW) first,
           |  MIN(dollars)  OVER (PARTITION BY uid   ORDER BY CAST(dateLong AS TIMESTAMP) DESC  RANGE BETWEEN INTERVAL 2 DAYS PRECEDING AND INTERVAL 3 DAYS FOLLOWING) second,
           |  MAX(dollars)  OVER (PARTITION BY uname ORDER BY CAST(dateLong AS TIMESTAMP)  ASC  ROWS  BETWEEN 5 PRECEDING and 5 FOLLOWING) third,
           |  COUNT(*)      OVER (PARTITION BY uname ORDER BY CAST(dateLong AS TIMESTAMP) DESC  ROWS  BETWEEN UNBOUNDED PRECEDING and UNBOUNDED FOLLOWING) fourth,
           |  ROW_NUMBER()  OVER (PARTITION BY uid   ORDER BY CAST(dateLong AS TIMESTAMP) DESC  ROWS  BETWEEN UNBOUNDED PRECEDING and CURRENT ROW) fifth,
           |  MAX(dateLong) OVER (PARTITION BY uid   ORDER BY dateLong                     ASC  ROWS  BETWEEN CURRENT ROW and UNBOUNDED FOLLOWING) sixth
           | FROM mytable
           |""".stripMargin)
      // scalastyle:on line.size.limit
    }
  }

  ALLOW_NON_GPU_testSparkResultsAreEqual(
    "[Window] [RANGE] [ ASC] [-2 DAYS, 3 DAYS] ",
    windowTestDfOrc,
    Seq("AggregateExpression",
      "Alias",
      "AttributeReference",
      "Count",
      "Literal",
      "SpecifiedWindowFrame",
      "WindowExec",
      "WindowExpression",
      "WindowSpecDefinition"),
    skipCanonicalizationCheck = skipRangeCanon) {
    (df : DataFrame) => {
      df.createOrReplaceTempView("mytable")
      // scalastyle:off line.size.limit
      df.sparkSession.sql(
        """
          | SELECT COUNT(dollars+1) OVER
          |   (PARTITION BY uid
          |    ORDER BY CAST(dateLong AS TIMESTAMP) ASC
          |    RANGE BETWEEN INTERVAL 2 DAYS PRECEDING AND INTERVAL 3 DAYS FOLLOWING)
          | FROM mytable
          |
          |""".stripMargin)
      // scalastyle:on line.size.limit
    }
  }

  for (frameType <- Seq("ROWS", "RANGE");
      partitioned <- Seq(false, true); negative <- Seq(false, true)) {
    val initial = if (negative) Long.MaxValue else Long.MinValue
    val later = if (negative) Long.MinValue else Long.MaxValue
    val last = if (negative) -1L else 1L
    val partitionBy = if (partitioned) "PARTITION BY p " else ""
    // RANGE must retain every peer in the current order-by group, including near a batch edge.
    val orderBy = if (frameType == "RANGE") "id DIV 2" else "id"
    testSparkResultsAreEqual(
      s"[Window] ANSI running sum valid prefixes: $frameType " +
        s"partitioned=$partitioned negative=$negative",
      spark => spark.range(0L, 10005L, 1L, 1).selectExpr(
        "id", "CASE WHEN id < 10000 THEN 0 ELSE 1 END AS p",
        s"CASE WHEN id = 0 THEN CAST('$initial' AS BIGINT) " +
          s"WHEN id = 9998 THEN CAST('$later' AS BIGINT) " +
          s"WHEN id = 9999 THEN CAST('$last' AS BIGINT) ELSE 0L END AS x"),
      conf = new SparkConf()
        .set("spark.sql.ansi.enabled", "true")
        .set("spark.sql.adaptive.enabled", "false")
        .set("spark.rapids.sql.batchSizeBytes", "64k"),
      sort = frameType == "RANGE",
      existClasses = "GpuRunningWindowExec") { df =>
      df.selectExpr("id", s"SUM(x) OVER (${partitionBy}ORDER BY $orderBy " +
        s"$frameType BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running")
    }
  }

  private def hasArithmeticCause(t: Throwable): Boolean = {
    var cur = t
    while (cur != null) {
      if (cur.isInstanceOf[ArithmeticException]) {
        return true
      }
      cur = cur.getCause
    }
    false
  }

  for (partitioned <- Seq(false, true); negative <- Seq(false, true)) {
    val carry = if (negative) 1L else -1L
    val edge = if (negative) Long.MinValue else Long.MaxValue
    val over = if (negative) -2L else 2L
    // Peer total is carry + edge + over + cancel == edge (valid), so only the intra-peer
    // intermediate prefix carry + edge + over overflows.
    val cancel = carry
    val partitionBy = if (partitioned) "PARTITION BY p " else ""
    val sortCols = if (partitioned) Seq("p", "k", "id") else Seq("k", "id")
    val ansiConf = new SparkConf()
      .set("spark.sql.ansi.enabled", "true")
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.rapids.sql.batchSizeBytes", "64k")

    test(s"[Window] ANSI running RANGE sum rejects intra-peer overflow: " +
        s"partitioned=$partitioned negative=$negative") {
      def buildQuery(spark: SparkSession): DataFrame = {
        val base = spark.range(0L, 10005L, 1L, 1).selectExpr(
          "id",
          "0 AS p",
          "CASE WHEN id IN (9998, 9999, 10000) THEN 5000L ELSE id END AS k",
          s"CASE WHEN id = 0 THEN CAST('$carry' AS BIGINT) " +
            s"WHEN id = 9998 THEN CAST('$edge' AS BIGINT) " +
            s"WHEN id = 9999 THEN CAST('$over' AS BIGINT) " +
            s"WHEN id = 10000 THEN CAST('$cancel' AS BIGINT) ELSE 0L END AS x")
          .sortWithinPartitions(sortCols.head, sortCols.tail: _*)
        base.selectExpr("id", s"SUM(x) OVER (${partitionBy}ORDER BY k " +
          "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running")
      }

      val cpuErr = intercept[Exception] {
        withCpuSparkSession(spark => buildQuery(spark).collect(), ansiConf)
      }
      assert(hasArithmeticCause(cpuErr), s"Expected CPU overflow, got: $cpuErr")

      val gpuErr = intercept[Exception] {
        withGpuSparkSession({ spark =>
          val df = buildQuery(spark)
          ExecutionPlanCaptureCallback.assertContains(df.queryExecution.executedPlan,
            "GpuRunningWindowExec")
          ExecutionPlanCaptureCallback.assertNotContain(df.queryExecution.executedPlan,
            "WindowExec")
          df.collect()
        }, ansiConf)
      }
      assert(hasArithmeticCause(gpuErr), s"Expected GPU overflow, got: $gpuErr")
    }

    testSparkResultsAreEqual(
      s"[Window] ANSI running RANGE sum valid intra-peer ordering: " +
        s"partitioned=$partitioned negative=$negative",
      spark => spark.range(0L, 10005L, 1L, 1).selectExpr(
        "id",
        "0 AS p",
        "CASE WHEN id IN (9998, 9999, 10000) THEN 5000L ELSE id END AS k",
        s"CASE WHEN id = 0 THEN CAST('$carry' AS BIGINT) " +
          s"WHEN id = 9998 THEN CAST('$edge' AS BIGINT) " +
          s"WHEN id = 9999 THEN CAST('$cancel' AS BIGINT) " +
          s"WHEN id = 10000 THEN CAST('$over' AS BIGINT) ELSE 0L END AS x")
        .sortWithinPartitions(sortCols.head, sortCols.tail: _*),
      conf = ansiConf,
      repart = 0,
      sort = true,
      existClasses = "GpuRunningWindowExec") { df =>
      df.selectExpr("id", s"SUM(x) OVER (${partitionBy}ORDER BY k " +
        "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running")
    }
  }

  test("[Window] ANSI running RANGE sum in non-batched GpuWindowExec rejects intra-peer overflow") {
    val ansiConf = new SparkConf()
      .set("spark.sql.ansi.enabled", "true")
      .set("spark.sql.adaptive.enabled", "false")

    def buildQuery(spark: SparkSession): DataFrame = {
      val base = spark.range(0L, 6L, 1L, 1).selectExpr(
        "id",
        "0 AS p",
        "CASE WHEN id IN (1, 2, 3) THEN 10L ELSE id END AS k",
        s"CASE WHEN id = 0 THEN -1L " +
          s"WHEN id = 1 THEN CAST('${Long.MaxValue}' AS BIGINT) " +
          s"WHEN id = 2 THEN 2L " +
          s"WHEN id = 3 THEN -1L ELSE 0L END AS x")
        .sortWithinPartitions("p", "k", "id")
      // Pairing with a bounded RANGE window forces non-batched GpuWindowExec.
      base.selectExpr(
        "id",
        "SUM(x) OVER (PARTITION BY p ORDER BY k " +
          "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_sum",
        "COUNT(x) OVER (PARTITION BY p ORDER BY k " +
          "RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS bounded_cnt")
    }

    val cpuErr = intercept[Exception] {
      withCpuSparkSession(spark => buildQuery(spark).collect(), ansiConf)
    }
    assert(hasArithmeticCause(cpuErr), s"Expected CPU overflow, got: $cpuErr")

    val gpuErr = intercept[Exception] {
      withGpuSparkSession({ spark =>
        val df = buildQuery(spark)
        ExecutionPlanCaptureCallback.assertContains(df.queryExecution.executedPlan,
          "GpuWindowExec")
        ExecutionPlanCaptureCallback.assertNotContain(df.queryExecution.executedPlan,
          "GpuRunningWindowExec")
        ExecutionPlanCaptureCallback.assertNotContain(df.queryExecution.executedPlan,
          "WindowExec")
        df.collect()
      }, ansiConf)
    }
    assert(hasArithmeticCause(gpuErr), s"Expected GPU overflow, got: $gpuErr")
  }

  testSparkResultsAreEqual(
    "[Window] ANSI running RANGE sum in non-batched GpuWindowExec projects peers accurately",
    spark => spark.range(0L, 6L, 1L, 1).selectExpr(
      "id",
      "0 AS p",
      "CASE WHEN id IN (1, 2, 3) THEN 10L ELSE id END AS k",
      s"CASE WHEN id = 0 THEN -1L " +
        s"WHEN id = 1 THEN CAST('${Long.MaxValue}' AS BIGINT) " +
        s"WHEN id = 2 THEN -1L " +
        s"WHEN id = 3 THEN 2L ELSE 0L END AS x")
      .sortWithinPartitions("p", "k", "id"),
    conf = new SparkConf()
      .set("spark.sql.ansi.enabled", "true")
      .set("spark.sql.adaptive.enabled", "false"),
    repart = 0,
    sort = true,
    existClasses = "GpuWindowExec") { df =>
    df.selectExpr(
      "id",
      "SUM(x) OVER (PARTITION BY p ORDER BY k " +
        "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_sum",
      "COUNT(x) OVER (PARTITION BY p ORDER BY k " +
        "RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS bounded_cnt")
  }

  testSparkResultsAreEqual(
    "[Window] ANSI running ROWS and RANGE sum together with multi-column DESC and nulls",
    spark => spark.range(0L, 20L, 1L, 1).selectExpr(
      "id",
      "CASE WHEN id < 10 THEN CAST(NULL AS INT) ELSE 1 END AS p",
      "CASE WHEN id % 5 = 0 THEN CAST(NULL AS INT) ELSE CAST(id DIV 3 AS INT) END AS k1",
      "CASE WHEN id % 4 = 0 THEN CAST(NULL AS INT) ELSE CAST(id % 2 AS INT) END AS k2",
      "CASE WHEN id % 3 = 0 THEN CAST(NULL AS BIGINT) ELSE id * 10L END AS x")
      .sortWithinPartitions(
        col("p").asc_nulls_first,
        col("k1").desc_nulls_first,
        col("k2").asc_nulls_last,
        col("id").asc),
    conf = new SparkConf()
      .set("spark.sql.ansi.enabled", "true")
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.rapids.sql.batchSizeBytes", "256"),
    repart = 0,
    sort = true,
    existClasses = "GpuRunningWindowExec") { df =>
    df.selectExpr(
      "id",
      "SUM(x) OVER (PARTITION BY p ORDER BY k1 DESC NULLS FIRST, k2 ASC NULLS LAST " +
        "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rows_sum",
      "SUM(x) OVER (PARTITION BY p ORDER BY k1 DESC NULLS FIRST, k2 ASC NULLS LAST " +
        "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS range_sum")
  }

  for (ansi <- Seq(false, true)) {
    val negNine = "-9" + "0" * 37
    val six = "6" + "0" * 37
    testSparkResultsAreEqual(
      s"[Window] decimal running sum valid prefixes: RANGE ansi=$ansi",
      spark => spark.range(0L, 10005L, 1L, 1).selectExpr(
        "id", "CASE WHEN id < 10000 THEN 0 ELSE 1 END AS p",
        s"CASE WHEN id = 0 THEN CAST('$negNine' AS DECIMAL(38, 0)) " +
          s"WHEN id IN (9998, 9999) THEN CAST('$six' AS DECIMAL(38, 0)) " +
          "ELSE CAST(0 AS DECIMAL(38, 0)) END AS x"),
      conf = new SparkConf()
        .set("spark.sql.ansi.enabled", ansi.toString)
        .set("spark.sql.adaptive.enabled", "false")
        .set("spark.rapids.sql.batchSizeBytes", "64k"),
      sort = true,
      existClasses = "GpuRunningWindowExec") { df =>
      df.selectExpr("id", "SUM(x) OVER (PARTITION BY p ORDER BY id DIV 2 " +
        "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running")
    }
  }

  testSparkResultsAreEqual(
    "[Window] [ROWS] mixed running and bounded windows preserve pre-projected inputs",
    spark => {
      import spark.implicits._

      spark.range(0, 100).select(
        $"id".cast("int").as("id"),
        ($"id" % 5).cast("int").as("grp"),
        ($"id" % 7).cast("int").as("cat"),
        (($"id" % 17).cast("double") + 0.5d).as("val_dbl"),
        ($"id" * 13L).as("val_long"))
    },
    conf = new SparkConf().set("spark.sql.adaptive.enabled", "false"),
    existClasses = "GpuRunningWindowExec,GpuBatchedBoundedWindowExec") {
    (df: DataFrame) =>
      df.createOrReplaceTempView("mixed_window_bug")
      // scalastyle:off line.size.limit
      df.sparkSession.sql(
        """
          |SELECT id, grp, cat, val_dbl, val_long,
          |  SUM(val_dbl + cat) OVER (
          |    PARTITION BY grp ORDER BY id + cat
          |    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_sum,
          |  SUM(val_dbl + cat) OVER (
          |    PARTITION BY grp ORDER BY id + cat
          |    ROWS BETWEEN 5 PRECEDING AND 5 FOLLOWING) AS bounded_sum,
          |  AVG(val_dbl + cat) OVER (
          |    PARTITION BY grp ORDER BY id + cat
          |    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_avg,
          |  AVG(val_dbl + cat) OVER (
          |    PARTITION BY grp ORDER BY id + cat
          |    ROWS BETWEEN 3 PRECEDING AND 3 FOLLOWING) AS bounded_avg,
          |  RANK() OVER (PARTITION BY grp ORDER BY val_dbl + cat) AS rnk,
          |  DENSE_RANK() OVER (PARTITION BY grp ORDER BY val_dbl + cat) AS d_rnk
          |FROM mixed_window_bug
          |ORDER BY id
          |""".stripMargin)
      // scalastyle:on line.size.limit
  }

  testSparkResultsAreEqual(
    "[Window] [ROWS] mixed unbounded agg and bounded windows preserve pre-projected inputs",
    spark => {
      import spark.implicits._

      spark.range(0, 40).select(
        $"id".cast("int").as("id"),
        ($"id" % 4).cast("int").as("grp"),
        ($"id" % 7).cast("int").as("cat"),
        (($"id" % 17).cast("double") + 0.5d).as("val_dbl"),
        ($"id" * 13L).as("val_long"))
    },
    conf = new SparkConf()
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.rapids.sql.window.collectSet.enabled", "true")
      .set("spark.rapids.sql.window.unboundedAgg.enabled", "true"),
    existClasses = "GpuUnboundedToUnboundedAggWindowExec,GpuBatchedBoundedWindowExec") {
    (df: DataFrame) =>
      df.createOrReplaceTempView("mixed_unbounded_window_bug")
      // scalastyle:off line.size.limit
      df.sparkSession.sql(
        """
          |SELECT id, grp, cat, val_dbl,
          |  SORT_ARRAY(COLLECT_SET(cat + 1) OVER (
          |    PARTITION BY grp ORDER BY id
          |    ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)) AS full_collect,
          |  SUM(val_dbl + cat) OVER (
          |    PARTITION BY grp ORDER BY id + cat
          |    ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING) AS bounded_sum,
          |  AVG(val_dbl + cat) OVER (
          |    PARTITION BY grp ORDER BY id + cat
          |    ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS bounded_avg
          |FROM mixed_unbounded_window_bug
          |ORDER BY id
          |""".stripMargin)
      // scalastyle:on line.size.limit
  }

  testSparkResultsAreEqual(
    "[Window] [ROWS] mixed double-pass and bounded windows preserve pre-projected inputs",
    spark => {
      import spark.implicits._

      spark.range(0, 100).select(
        $"id".cast("int").as("id"),
        ($"id" % 5).cast("int").as("grp"),
        ($"id" % 7).cast("int").as("cat"),
        (($"id" % 17).cast("double") + 0.5d).as("val_dbl"),
        ($"id" * 13L).as("val_long"))
    },
    conf = new SparkConf().set("spark.sql.adaptive.enabled", "false"),
    existClasses = "GpuCachedDoublePassWindowExec,GpuBatchedBoundedWindowExec") {
    (df: DataFrame) =>
      df.createOrReplaceTempView("mixed_double_pass_window_bug")
      // scalastyle:off line.size.limit
      df.sparkSession.sql(
        """
          |SELECT id, grp, cat, val_dbl, val_long,
          |  MIN(val_long) OVER (
          |    PARTITION BY grp ORDER BY id
          |    ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS full_min,
          |  MAX(val_long) OVER (
          |    PARTITION BY grp ORDER BY id
          |    ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS full_max,
          |  COUNT(val_dbl) OVER (
          |    PARTITION BY grp ORDER BY id
          |    ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS full_count,
          |  SUM(val_dbl + cat) OVER (
          |    PARTITION BY grp ORDER BY id + cat
          |    ROWS BETWEEN 4 PRECEDING AND 4 FOLLOWING) AS bounded_sum
          |FROM mixed_double_pass_window_bug
          |ORDER BY id
          |""".stripMargin)
      // scalastyle:on line.size.limit
  }
}
