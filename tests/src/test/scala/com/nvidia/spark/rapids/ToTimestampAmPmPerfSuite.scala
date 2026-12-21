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

import java.io.File
import java.util.UUID

import org.scalatest.BeforeAndAfterAll

import org.apache.spark.SparkConf
import org.apache.spark.sql.{DataFrame, FileUtils => SparkFileUtils, SparkSession}
import org.apache.spark.sql.functions.{col, count, lit, to_timestamp, when}
import org.apache.spark.sql.rapids.GpuGetTimestamp

/**
 * Opt-in performance coverage for parsing AM/PM without an hour.
 *
 * Copy this suite unchanged to the baseline worktree, pin both worktrees to the
 * same JNI/libcudf artifact, and disable snapshot updates. Run the same command
 * in both worktrees, then compare the TO_TIMESTAMP_AM_PM_PERF_SUMMARY rows:
 * {{{
 *   mvn -nsu package -pl tests -am -Dbuildver=330 \
 *     -DwildcardSuites=com.nvidia.spark.rapids.ToTimestampAmPmPerfSuite \
 *     -DargLine="-DenableToTimestampAmPmPerf=true -DtoTimestampAmPmPerfRows=10485760"
 * }}}
 */
class ToTimestampAmPmPerfSuite
    extends SparkQueryCompareTestSuite with BeforeAndAfterAll {

  private case class PerfCase(name: String, inputColumn: String, sparkFormat: String)

  private val enablePerfTest = java.lang.Boolean.getBoolean("enableToTimestampAmPmPerf")
  private val numRows = java.lang.Long.getLong(
    "toTimestampAmPmPerfRows", 10L * 1024L * 1024L).longValue()
  private val warmupRounds = java.lang.Integer.getInteger(
    "toTimestampAmPmPerfWarmupRounds", 1).intValue()
  private val measuredRounds = java.lang.Integer.getInteger(
    "toTimestampAmPmPerfMeasuredRounds", 5).intValue()
  private val path = new File(System.getProperty("java.io.tmpdir"),
    s"tmp_ToTimestampAmPmPerfSuite_${UUID.randomUUID()}")

  private def sparkConf(): SparkConf = {
    new SparkConf()
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.ansi.enabled", "false")
      .set("spark.sql.legacy.timeParserPolicy", "CORRECTED")
      .set("spark.sql.session.timeZone", "UTC")
      .set(RapidsConf.INCOMPATIBLE_DATE_FORMATS.key, "true")
  }

  private def createInput(spark: SparkSession): DataFrame = {
    val isAm = (col("id") % lit(2L)) === lit(0L)
    spark.range(numRows).select(
      when(isAm, lit("AM")).otherwise(lit("PM")).alias("am_pm"),
      when(isAm, lit("11:11 AM")).otherwise(lit("11:11 PM")).alias("minute_second"))
  }

  override def beforeAll(): Unit = {
    super.beforeAll()
    if (enablePerfTest) {
      assert(numRows > 0, "toTimestampAmPmPerfRows must be positive")
      assert(warmupRounds >= 0, "toTimestampAmPmPerfWarmupRounds must not be negative")
      assert(measuredRounds > 0, "toTimestampAmPmPerfMeasuredRounds must be positive")
      withCpuSparkSession(spark =>
        createInput(spark).write.mode("overwrite").parquet(path.getCanonicalPath))
    }
  }

  override def afterAll(): Unit = {
    try {
      super.afterAll()
    } finally {
      if (path.exists()) {
        SparkFileUtils.deleteRecursively(path)
      }
    }
  }

  private def aggregate(spark: SparkSession, perfCase: PerfCase): DataFrame = {
    val parsed = to_timestamp(col(perfCase.inputColumn), perfCase.sparkFormat)
    spark.read.parquet(path.getCanonicalPath)
      .agg(count(parsed).alias("parsed_count"))
  }

  private def assertGpuTimestampParser(query: DataFrame): Unit = {
    val plan = query.queryExecution.executedPlan
    val found = plan.exists(_.expressions.exists(
      _.find(_.isInstanceOf[GpuGetTimestamp]).isDefined))
    assert(found, s"GpuGetTimestamp was not found in the Spark plan:\n$plan")
  }

  private def elapsedNanos(spark: SparkSession, perfCase: PerfCase): Long = {
    val query = aggregate(spark, perfCase)
    query.queryExecution.executedPlan
    val start = System.nanoTime()
    val result = query.collect()
    val elapsed = System.nanoTime() - start
    assert(result.length === 1 && result.head.getLong(0) === numRows,
      s"${perfCase.name} did not parse every input as a non-null timestamp")
    elapsed
  }

  private def rowsPerSecond(elapsedNanos: Double): Double = {
    numRows.toDouble * 1000000000.0 / elapsedNanos
  }

  private def median(sortedNanos: Seq[Long]): Double = {
    val middle = sortedNanos.length / 2
    if (sortedNanos.length % 2 == 0) {
      (sortedNanos(middle - 1).toDouble + sortedNanos(middle).toDouble) / 2.0
    } else {
      sortedNanos(middle).toDouble
    }
  }

  private def runCase(spark: SparkSession, perfCase: PerfCase): Unit = {
    assertGpuTimestampParser(aggregate(spark, perfCase))

    (1 to warmupRounds).foreach { round =>
      val nanos = elapsedNanos(spark, perfCase)
      ConsoleOutput.writeLine(
        f"TO_TIMESTAMP_AM_PM_PERF_RUN,case=${perfCase.name},phase=warmup," +
          f"round=$round,rows=$numRows,elapsed_ms=${nanos / 1000000.0}%.3f," +
          f"rows_per_sec=${rowsPerSecond(nanos.toDouble)}%.3f")
    }

    val measured = (1 to measuredRounds).map { round =>
      val nanos = elapsedNanos(spark, perfCase)
      ConsoleOutput.writeLine(
        f"TO_TIMESTAMP_AM_PM_PERF_RUN,case=${perfCase.name},phase=measured," +
          f"round=$round,rows=$numRows,elapsed_ms=${nanos / 1000000.0}%.3f," +
          f"rows_per_sec=${rowsPerSecond(nanos.toDouble)}%.3f")
      nanos
    }.sorted

    val medianNanos = median(measured)
    val p95Nanos = measured(math.ceil(measured.length * 0.95).toInt - 1).toDouble
    ConsoleOutput.writeLine(
      f"TO_TIMESTAMP_AM_PM_PERF_SUMMARY,case=${perfCase.name},rows=$numRows," +
        f"measured_rounds=$measuredRounds,median_ms=${medianNanos / 1000000.0}%.3f," +
        f"p95_ms=${p95Nanos / 1000000.0}%.3f," +
        f"rows_per_sec=${rowsPerSecond(medianNanos)}%.3f")
  }

  test("to_timestamp AM/PM without hour performance") {
    assume(enablePerfTest,
      "set -DenableToTimestampAmPmPerf=true to run the AM/PM parsing benchmark")

    val cases = Seq(
      PerfCase("am_pm_only", "am_pm", "a"),
      PerfCase("minute_second_am_pm", "minute_second", "mm:ss a"))

    withGpuSparkSession(spark => cases.foreach(runCase(spark, _)), sparkConf())
  }
}
