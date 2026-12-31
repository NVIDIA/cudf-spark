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

import java.util.Locale

import ai.rapids.cudf.CudfException

import org.apache.spark.{SparkConf, SparkException}
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.rapids.aggregate.GpuPercentileWithFrequency

class PercentileFilterSuite extends GpuUnitTests {
  private val fourPartitions = new SparkConf()
    .set("spark.sql.shuffle.partitions", "4")
    .set("spark.sql.adaptive.enabled", "false")

  private def issueInput(spark: SparkSession): Unit = issueInput(spark, numPartitions = 4)

  private def issueInput(spark: SparkSession, numPartitions: Int): Unit = {
    spark.range(0, 2000, 1, numPartitions).selectExpr(
      "id", "id % 7 AS k", "CAST(id % 13 AS INT) AS v",
      "id % 4 AS freq", "IF(id % 5 = 0, -1, id % 4) AS fneg").createOrReplaceTempView("t2")
  }

  private def edgeInputs(spark: SparkSession): Unit = {
    spark.range(0, 100, 1, 4).selectExpr(
      "id",
      "CAST(id / 15 AS INT) AS k",
      "CAST(id % 13 AS INT) AS v",
      "id % 4 AS freq",
      "CAST(CASE WHEN id % 7 = 0 THEN NULL ELSE id END AS INT) AS vnull",
      "CAST(CASE WHEN id % 7 = 0 THEN -1 ELSE 2 END AS BIGINT) AS fnegmix",
      "CASE WHEN id >= 15 THEN CAST(id AS STRING) ELSE 'bad' END AS s")
      .createOrReplaceTempView("edge_inputs")
  }

  private def check(
      name: String,
      setup: SparkSession => Unit,
      query: String,
      conf: SparkConf = fourPartitions): Unit = {
    testSparkResultsAreEqual(name, spark => {
      setup(spark)
      spark.sql(query)
    }, conf = conf, repart = 0, existClasses = "GpuHashAggregateExec")(identity)
  }

  check("filtered percentile reduction with frequencies",
    issueInput,
    "SELECT percentile(id, 0.5, freq) FILTER (WHERE id > 1000) FROM t2")

  check("filtered percentile groupBy with frequencies",
    issueInput,
    "SELECT k, percentile(id, 0.5, freq) FILTER (WHERE id > 1000) FROM t2 GROUP BY k ORDER BY k")

  check("filtered percentile groupBy skips rejected negative frequencies",
    issueInput,
    "SELECT k, percentile(v, 0.5, fneg) FILTER (WHERE fneg >= 0) FROM t2 GROUP BY k ORDER BY k")

  // The first three groups are entirely rejected.
  check("filtered percentile groupBy keeps empty groups",
    edgeInputs,
    """SELECT k, percentile(v, 0.5, freq) FILTER (WHERE id >= 50)
      |FROM edge_inputs GROUP BY k ORDER BY k""".stripMargin)

  check("filtered percentile array with a constant frequency",
    edgeInputs,
    """SELECT percentile(v, array(0.0, 0.5, 1.0), CAST(2 AS BIGINT)) FILTER (WHERE id >= 50)
      |FROM edge_inputs""".stripMargin)

  check("filtered percentile ignores negative frequency paired with null values",
    edgeInputs,
    "SELECT percentile(vnull, 0.5, fnegmix) FILTER (WHERE id >= 50) FROM edge_inputs")

  check("filtered percentile skips rejected ANSI casts of values and frequencies",
    edgeInputs,
    """SELECT percentile(CAST(s AS INT), 0.5, CAST(s AS BIGINT)) FILTER (WHERE id >= 15)
      |FROM edge_inputs""".stripMargin,
    conf = fourPartitions.clone().set("spark.sql.ansi.enabled", "true"))

  check("filtered percentile skips rejected ANSI decimal overflows",
    _ => (),
    """SELECT percentile(CAST(CAST(id AS DECIMAL(1,0)) AS DOUBLE), 0.5, 2L)
      |FILTER (WHERE id < 10) FROM range(0, 20, 1, 1)""".stripMargin,
    conf = fourPartitions.clone()
      .set("spark.sql.ansi.enabled", "true")
      .set(RapidsConf.ENABLE_CAST_DECIMAL_TO_FLOAT.key, "true"))

  check("filtered percentile reduction with every row rejected",
    edgeInputs,
    "SELECT percentile(v, 0.5, freq) FILTER (WHERE id < 0) FROM edge_inputs")

  test("filtered percentile rejects negative frequencies on accepted rows") {
    val query = "SELECT percentile(v, 0.5, fneg) FILTER (WHERE fneg < 0) FROM t2"

    def checkNegativeFrequency(error: Throwable, useGpu: Boolean): Unit = {
      val cause = Iterator.iterate(error)(_.getCause).takeWhile(_ != null).toList.last
      val expectedType = if (useGpu) {
        cause.isInstanceOf[CudfException]
      } else {
        cause.isInstanceOf[IllegalArgumentException] || cause.isInstanceOf[SparkException]
      }
      assert(expectedType &&
        Option(cause.getMessage).exists(_.toLowerCase(Locale.ROOT).contains("negative")),
        s"Expected a negative frequency error, received ${cause.getClass.getName}: " +
          cause.getMessage)
    }

    // Keep other tasks from running during teardown when the expected exception aborts the job.
    withCpuSparkSession({ spark =>
      issueInput(spark, numPartitions = 1)
      val df = spark.sql(query)
      checkNegativeFrequency(intercept[Throwable](df.collect()), useGpu = false)
    }, fourPartitions)

    withGpuSparkSession({ spark =>
      issueInput(spark, numPartitions = 1)
      val df = spark.sql(query)
      val plan = df.queryExecution.executedPlan
      val gpuAggregates = plan.collect { case agg: GpuHashAggregateExec => agg }
      val hasGpuPercentile = gpuAggregates.exists { agg =>
        agg.aggregateExpressions.exists { expression =>
          expression.origAggregateFunction.isInstanceOf[GpuPercentileWithFrequency]
        }
      }
      assert(hasGpuPercentile, s"Expected a GPU percentile with frequency before collect:\n$plan")
      checkNegativeFrequency(intercept[Throwable](df.collect()), useGpu = true)
    }, fourPartitions)
  }
}
