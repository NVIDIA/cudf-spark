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

/*** spark-rapids-shim-json-lines
{"spark":["420"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids

import scala.util.{Failure, Success, Try}

import org.apache.spark.SparkConf
import org.apache.spark.sql.{Row, SparkSession}

/**
 * Spark 4.2 added `RESPECT NULLS` / `IGNORE NULLS` support to `collect_list`
 * and `collect_set` (SPARK-55256). These tests exercise `RESPECT NULLS`
 * combined with `FILTER (WHERE ...)`, where rejected rows must still produce
 * a valid (empty) collect buffer so merges never see a null buffer, and where
 * accepted NULL values must be preserved inside the collected array.
 *
 * Every query runs on both engines; the GPU plan must contain a
 * `GpuHashAggregateExec`.
 */
class CollectFilterRespectNullsSuite extends SparkQueryCompareTestSuite {

  private val fourPartitions = new SparkConf().set("spark.sql.shuffle.partitions", "4")

  private val ansiOn = new SparkConf()
    .set("spark.sql.shuffle.partitions", "4")
    .set("spark.sql.ansi.enabled", "true")

  // CPU-side nodes/expressions that may legitimately remain when
  // replaceMode leaves a CPU aggregate stage in the plan.
  private val collectNonGpu =
    "ObjectHashAggregateExec,HashAggregateExec,ProjectExec,SortExec," +
      "ShuffleExchangeExec,HashPartitioning,RangePartitioning," +
      "AggregateExpression,AttributeReference,Alias,CollectList,CollectSet," +
      "SortArray,Literal"

  private def modeConf(mode: String, ansi: Option[Boolean] = None): SparkConf = {
    val conf = new SparkConf()
      .set("spark.sql.shuffle.partitions", "4")
      .set("spark.rapids.sql.hashAgg.replaceMode", mode)
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key, collectNonGpu)
    ansi.foreach(a => conf.set("spark.sql.ansi.enabled", a.toString))
    conf
  }

  // GPU partial aggregate -> CPU final aggregate
  private val partialModeAllowed = modeConf("partial")

  // CPU partial aggregate -> GPU final aggregate
  private val finalModeAllowed = modeConf("final")
  private val finalModeAnsiOn = modeConf("final", Some(true))

  private def executeQuery(spark: SparkSession,
      setup: SparkSession => Unit,
      query: String): (Array[Row], Boolean) = {
    setup(spark)
    val df = spark.sql(query)
    val hasGpuAgg = df.queryExecution.executedPlan
      .find(_.isInstanceOf[GpuHashAggregateExec]).isDefined
    (df.collect(), hasGpuAgg)
  }

  private def collectSql(conf: SparkConf,
      setup: SparkSession => Unit,
      query: String,
      useGpu: Boolean): (Array[Row], Boolean) = {
    def body(spark: SparkSession): (Array[Row], Boolean) = executeQuery(spark, setup, query)
    if (useGpu) {
      withGpuSparkSession(body, conf)
    } else {
      withCpuSparkSession(body, conf)
    }
  }

  private def rootCause(t: Throwable): Throwable = {
    var c = t
    while (c != null && c.getCause != null && c.getCause != c) {
      c = c.getCause
    }
    c
  }

  private def describeRows(rows: Array[Row]): String = rows.mkString("[", ", ", "]")

  private def describeFailure(e: Throwable): String = {
    val rc = rootCause(e)
    s"${rc.getClass.getSimpleName}: ${rc.getMessage}"
  }

  private def compareSql(testName: String,
      setup: SparkSession => Unit,
      query: String,
      conf: SparkConf = fourPartitions,
      sort: Boolean = true,
      expectGpuAgg: Boolean = true): Unit = {
    test(testName) {
      val cpu = Try(collectSql(conf, setup, query, useGpu = false)._1)
      val gpu = Try(collectSql(conf, setup, query, useGpu = true))
      gpu match {
        case Success((_, hasGpuAgg)) =>
          assert(!expectGpuAgg || hasGpuAgg,
            s"GPU plan does not contain GpuHashAggregateExec for query:\n$query")
        case Failure(_) => // reported below
      }
      (cpu, gpu) match {
        case (Success(cpuRows), Success((gpuRows, _))) =>
          compareResults(sort, 0.0, cpuRows, gpuRows)
        case (Success(cpuRows), Failure(e)) =>
          fail(s"CPU returned ${describeRows(cpuRows)} but GPU threw " +
            s"${describeFailure(e)} for query:\n$query")
        case (Failure(e), Success((gpuRows, _))) =>
          fail(s"CPU threw ${describeFailure(e)} but GPU returned " +
            s"${describeRows(gpuRows)} for query:\n$query")
        case (Failure(e1), Failure(e2)) =>
          fail(s"both engines threw for query:\n$query\n" +
            s"  cpu: ${describeFailure(e1)}\n" +
            s"  gpu: ${describeFailure(e2)}")
      }
    }
  }

  // range(0, 20, 1, 4): partitions [0,5) [5,10) [10,15) [15,20).
  // acc = id >= 15 leaves partitions 0-2 completely empty after FILTER.
  // v is NULL for id % 3 == 0, so accepted rows mix NULL and non-NULL values.
  // s holds 'bad' on rejected rows to exercise side-effecting casts.
  private def setupCollect20(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "CASE WHEN id % 3 = 0 THEN CAST(NULL AS INT) ELSE id END AS v",
      "CASE WHEN id >= 15 THEN CAST(id AS STRING) ELSE 'bad' END AS s",
      "id >= 15 AS acc"
    ).createOrReplaceTempView("tcollect20")

  // range(0, 40, 1, 4): k = id % 4 gives four groups that each span all four
  // input partitions; acc = id >= 30 accepts only partition 3, so every group
  // merges empty partials with a non-empty one (groups 2 and 3 contain NULLs).
  private def setupCollect40(spark: SparkSession): Unit =
    spark.range(0, 40, 1, 4).selectExpr(
      "id",
      "id % 4 AS k",
      "CASE WHEN id % 5 = 0 THEN CAST(NULL AS INT) ELSE id END AS v",
      "id >= 30 AS acc"
    ).createOrReplaceTempView("tcollect40")

  // Group 1's accepted rows are all NULL (vn), group 0's are all rejected;
  // accepted rows straddle partitions 2 and 3.
  private def setupCollectNullGroup(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "CASE WHEN id >= 10 THEN 1 ELSE 0 END AS k",
      "CASE WHEN id >= 10 THEN CAST(NULL AS INT) ELSE id END AS vn",
      "id >= 10 AS acc"
    ).createOrReplaceTempView("tcollectng")

  // ---------------------------------------------------------------------
  // Reduction with empty partitions
  // ---------------------------------------------------------------------

  compareSql("collect_list/set RESPECT NULLS FILTER reduction empty partitions",
    setupCollect20,
    """SELECT sort_array(collect_list(v) FILTER (WHERE acc) RESPECT NULLS),
       |  sort_array(collect_set(v) FILTER (WHERE acc) RESPECT NULLS)
       |FROM tcollect20""".stripMargin)

  // Same through replaceMode=partial: empty-partition buffers cross the
  // GPU->CPU transition into the CPU final merge.
  compareSql("collect_list/set RESPECT NULLS FILTER reduction partial mode",
    setupCollect20,
    """SELECT sort_array(collect_list(v) FILTER (WHERE acc) RESPECT NULLS),
       |  sort_array(collect_set(v) FILTER (WHERE acc) RESPECT NULLS)
       |FROM tcollect20""".stripMargin,
    conf = partialModeAllowed)

  // CPU partial -> GPU final merge of (list) buffers containing nulls.
  compareSql("collect_list/set RESPECT NULLS FILTER reduction final mode",
    setupCollect20,
    """SELECT sort_array(collect_list(v) FILTER (WHERE acc) RESPECT NULLS),
       |  sort_array(collect_set(v) FILTER (WHERE acc) RESPECT NULLS)
       |FROM tcollect20""".stripMargin,
    conf = finalModeAllowed)

  // ---------------------------------------------------------------------
  // All accepted rows NULL: exercises the all-null INCLUDE reduction paths
  // (CudfCollectList Scalar.listFromColumnView, CudfCollectSet group-by).
  // ---------------------------------------------------------------------

  compareSql("collect_list/set RESPECT NULLS FILTER all accepted null",
    setupCollect20,
    """SELECT collect_list(CAST(NULL AS INT)) FILTER (WHERE acc) RESPECT NULLS,
       |  collect_set(CAST(NULL AS INT)) FILTER (WHERE acc) RESPECT NULLS
       |FROM tcollect20""".stripMargin)

  // Without FILTER the whole column is NULL: pure all-null INCLUDE reduction.
  compareSql("collect_list/set RESPECT NULLS all-null no filter",
    setupCollect20,
    """SELECT collect_list(CAST(NULL AS INT)) RESPECT NULLS,
       |  collect_set(CAST(NULL AS INT)) RESPECT NULLS FROM tcollect20""".stripMargin)

  // ---------------------------------------------------------------------
  // All rows rejected -> empty arrays
  // ---------------------------------------------------------------------

  compareSql("collect_list/set RESPECT NULLS FILTER all rows rejected",
    setupCollect20,
    """SELECT collect_list(v) FILTER (WHERE id < 0) RESPECT NULLS,
       |  collect_set(v) FILTER (WHERE id < 0) RESPECT NULLS FROM tcollect20""".stripMargin)

  // ---------------------------------------------------------------------
  // GroupBy: empty groups, all-null accepted groups, mixed groups whose
  // accepted rows straddle the empty/non-empty partition boundary.
  // ---------------------------------------------------------------------

  compareSql("collect_list/set RESPECT NULLS FILTER groupBy straddling",
    setupCollect40,
    """SELECT k,
       |  sort_array(collect_list(v) FILTER (WHERE acc) RESPECT NULLS),
       |  sort_array(collect_set(v) FILTER (WHERE acc) RESPECT NULLS)
       |FROM tcollect40 GROUP BY k ORDER BY k""".stripMargin)

  compareSql("collect_list/set RESPECT NULLS FILTER groupBy all-null group",
    setupCollectNullGroup,
    """SELECT k,
       |  collect_list(vn) FILTER (WHERE acc) RESPECT NULLS,
       |  collect_set(vn) FILTER (WHERE acc) RESPECT NULLS
       |FROM tcollectng GROUP BY k ORDER BY k""".stripMargin)

  // ---------------------------------------------------------------------
  // Side-effecting child under ANSI: 'bad' strings sit only on rejected
  // rows, so a correct FILTER must keep the CAST from ever seeing them.
  // Exercises GpuIf.conditionalWithSideEffects + GpuNonNullableList.
  // ---------------------------------------------------------------------

  compareSql("collect_list/set RESPECT NULLS FILTER side-effecting child ansi on",
    setupCollect20,
    """SELECT sort_array(collect_list(CAST(s AS INT)) FILTER (WHERE acc) RESPECT NULLS),
       |  sort_array(collect_set(CAST(s AS INT)) FILTER (WHERE acc) RESPECT NULLS)
       |FROM tcollect20""".stripMargin,
    conf = ansiOn)

  // Same through the CPU-partial -> GPU-final path.
  compareSql("collect_list/set RESPECT NULLS FILTER side-effecting child final ansi on",
    setupCollect20,
    """SELECT sort_array(collect_list(CAST(s AS INT)) FILTER (WHERE acc) RESPECT NULLS),
       |  sort_array(collect_set(CAST(s AS INT)) FILTER (WHERE acc) RESPECT NULLS)
       |FROM tcollect20""".stripMargin,
    conf = finalModeAnsiOn)

  // IGNORE NULLS is the explicit form of the default; RESPECT NULLS results
  // must differ (nulls kept) while IGNORE NULLS drops them.
  compareSql("collect_list/set IGNORE NULLS FILTER reduction",
    setupCollect20,
    """SELECT sort_array(collect_list(v) FILTER (WHERE acc) IGNORE NULLS),
       |  sort_array(collect_set(v) FILTER (WHERE acc) IGNORE NULLS)
       |FROM tcollect20""".stripMargin)
}
