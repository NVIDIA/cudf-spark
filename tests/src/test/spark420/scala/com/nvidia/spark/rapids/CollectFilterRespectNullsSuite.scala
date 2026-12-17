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

  /**
   * Order-insensitive variant of [[compareSql]] for `collect_set` results:
   * every top-level array column has its elements sorted by a canonical
   * string before comparison, so GPU/CPU hash-set iteration order cannot
   * fail the test while element identity (nulls, NaN, -0.0 vs +0.0, nested
   * row/array content and order) stays strict.
   */
  private def compareSqlSet(testName: String,
      setup: SparkSession => Unit,
      query: String,
      conf: SparkConf = fourPartitions,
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
          val cpuCanon = canonicalRows(cpuRows)
          val gpuCanon = canonicalRows(gpuRows)
          assert(cpuCanon == gpuCanon,
            s"results differ for query:\n$query\n" +
              s"cpu=$cpuCanon\ngpu=$gpuCanon")
        case (Success(cpuRows), Failure(e)) =>
          fail(s"CPU returned ${canonicalRows(cpuRows).mkString("[", ", ", "]")}" +
            s" but GPU threw ${describeFailure(e)} for query:\n$query")
        case (Failure(e), Success((gpuRows, _))) =>
          fail(s"CPU threw ${describeFailure(e)} but GPU returned " +
            s"${canonicalRows(gpuRows).mkString("[", ", ", "]")}" +
            s" for query:\n$query")
        case (Failure(e1), Failure(e2)) =>
          fail(s"both engines threw for query:\n$query\n" +
            s"  cpu: ${describeFailure(e1)}\n" +
            s"  gpu: ${describeFailure(e2)}")
      }
    }
  }

  private def canonicalRows(rows: Array[Row]): Seq[String] =
    rows.toSeq.map(r => r.toSeq.map(v => canonicalValue(v, topLevel = true))
      .mkString("[", ",", "]")).sorted

  // Only the top-level set column is sorted; sequences nested inside an
  // element keep their order because array identity is order-sensitive.
  // scala.collection.Seq (not the 2.13-default immutable Seq) because Spark
  // returns mutable.ArraySeq for array columns.
  private def canonicalValue(v: Any, topLevel: Boolean): String = v match {
    case null => "<null>"
    case r: Row =>
      r.toSeq.map(e => canonicalValue(e, topLevel = false))
        .mkString("[", ",", "]")
    case s: scala.collection.Seq[_] =>
      val elems = s.map(e => canonicalValue(e, topLevel = false))
      (if (topLevel) elems.sorted else elems).mkString("[", ",", "]")
    case a: Array[_] => canonicalValue(a.toSeq, topLevel)
    case other => String.valueOf(other)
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

  // ---------------------------------------------------------------------
  // MAP element type: collect_list(m) ... RESPECT NULLS exercises
  // GpuCreateArray over a MapType child — GpuColumnVector.getRapidsType
  // throws for MapType, while the evaluated child column already carries
  // the physical cuDF DType (P1 on NVIDIA/cudf-spark#17535).
  // ---------------------------------------------------------------------

  // The review's exact repro conf: no AQE, ANSI on, full GPU replacement.
  // No TEST_ALLOWED_NONGPU: with replaceMode=all every operator (RangeExec,
  // CreateMap, ObjectHashAggregateExec) must run on GPU, so the default
  // fallback detection stays strict.
  private val mapP1Conf = new SparkConf()
    .set("spark.sql.shuffle.partitions", "4")
    .set("spark.sql.adaptive.enabled", "false")
    .set("spark.sql.ansi.enabled", "true")
    .set("spark.rapids.sql.hashAgg.replaceMode", "all")

  compareSql("collect_list map FILTER respect nulls p1 repro all rows",
    _ => (),
    """SELECT collect_list(m) FILTER (WHERE id >= 0) RESPECT NULLS
       |FROM (SELECT id, map('k', id) AS m FROM range(0, 2, 1, 1))""".stripMargin,
    conf = mapP1Conf)

  compareSql("collect_list map FILTER respect nulls p1 repro single row",
    _ => (),
    """SELECT collect_list(m) FILTER (WHERE id = 1) RESPECT NULLS
       |FROM (SELECT id, map('k', id) AS m FROM range(0, 2, 1, 1))""".stripMargin,
    conf = mapP1Conf)

  // range(0, 20, 1, 4): partitions [0,5) [5,10) [10,15) [15,20).
  // acc = id >= 15 leaves only partition 3 with accepted rows -> the
  // collected map order is deterministic. m is NULL for id % 3 == 0,
  // empty for id % 3 == 1 and map('k', id) otherwise.
  private def setupCollectMap(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "CASE WHEN id % 3 = 0 THEN CAST(NULL AS MAP<STRING, BIGINT>) " +
        "WHEN id % 3 = 1 THEN map() ELSE map('k', id) END AS m",
      "id >= 15 AS acc"
    ).createOrReplaceTempView("tcollectmap")

  compareSql("collect_list map FILTER respect nulls empty partitions all mode",
    setupCollectMap,
    "SELECT collect_list(m) FILTER (WHERE acc) RESPECT NULLS FROM tcollectmap",
    conf = mapP1Conf)

  // GPU partial -> CPU final: empty-partition (empty-array) buffers cross
  // the GPU->CPU transition into the CPU final merge.
  compareSql("collect_list map FILTER respect nulls partial mode",
    setupCollectMap,
    "SELECT collect_list(m) FILTER (WHERE acc) RESPECT NULLS FROM tcollectmap",
    conf = partialModeAllowed)

  // CPU partial -> GPU final merge of map array buffers.
  compareSql("collect_list map FILTER respect nulls final mode",
    setupCollectMap,
    "SELECT collect_list(m) FILTER (WHERE acc) RESPECT NULLS FROM tcollectmap",
    conf = finalModeAllowed)

  compareSql("collect_list map FILTER all rows rejected",
    setupCollectMap,
    "SELECT collect_list(m) FILTER (WHERE id < 0) RESPECT NULLS FROM tcollectmap",
    conf = mapP1Conf)

  compareSql("collect_list map FILTER null predicate",
    setupCollectMap,
    """SELECT collect_list(m)
       |FILTER (WHERE CASE WHEN id < 15 THEN NULL ELSE true END)
       |RESPECT NULLS FROM tcollectmap""".stripMargin,
    conf = mapP1Conf)

  // k = CAST(id / 10 AS INT): each group lives in exactly one input
  // partition; acc = id >= 35 accepts only partition-3 rows, so groups 0-2
  // are entirely rejected and group 3's accepted order stays deterministic.
  private def setupCollectMapG(spark: SparkSession): Unit =
    spark.range(0, 40, 1, 4).selectExpr(
      "id",
      "CAST(id / 10 AS INT) AS k",
      "CASE WHEN id % 3 = 0 THEN CAST(NULL AS MAP<STRING, BIGINT>) " +
        "WHEN id % 3 = 1 THEN map() ELSE map('k', id) END AS m",
      "id >= 35 AS acc"
    ).createOrReplaceTempView("tcollectmapg")

  compareSql("collect_list map FILTER groupBy empty groups",
    setupCollectMapG,
    """SELECT k, collect_list(m) FILTER (WHERE acc) RESPECT NULLS
       |FROM tcollectmapg GROUP BY k ORDER BY k""".stripMargin,
    conf = mapP1Conf)

  // k = id % 4 straddles all four input partitions, but acc = id >= 35
  // accepts only partition-3 rows so every group's accepted rows still come
  // from a single partition and the per-group order stays deterministic.
  private def setupCollectMapGS(spark: SparkSession): Unit =
    spark.range(0, 40, 1, 4).selectExpr(
      "id",
      "id % 4 AS k",
      "CASE WHEN id % 3 = 0 THEN CAST(NULL AS MAP<STRING, BIGINT>) " +
        "WHEN id % 3 = 1 THEN map() ELSE map('k', id) END AS m",
      "id >= 35 AS acc"
    ).createOrReplaceTempView("tcollectmaps")

  compareSql("collect_list map FILTER groupBy straddling",
    setupCollectMapGS,
    """SELECT k, collect_list(m) FILTER (WHERE acc) RESPECT NULLS
       |FROM tcollectmaps GROUP BY k ORDER BY k""".stripMargin,
    conf = mapP1Conf)

  // 'bad' strings sit only on rejected rows; the map value cast must not
  // see them under ANSI — the same GpuIf.conditionalWithSideEffects guard
  // as the scalar case, one level deeper through GpuCreateMap/GpuCreateArray.
  private def setupCollectMapSE(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "CASE WHEN id >= 15 THEN CAST(id AS STRING) ELSE 'bad' END AS s",
      "id >= 15 AS acc"
    ).createOrReplaceTempView("tcollectmapse")

  compareSql("collect_list map FILTER side-effecting value ansi on",
    setupCollectMapSE,
    """SELECT collect_list(map('k', CAST(s AS INT)))
       |FILTER (WHERE acc) RESPECT NULLS FROM tcollectmapse""".stripMargin,
    conf = ansiOn)

  // Non-null map carrying a NULL value: map('k', CAST(NULL AS BIGINT)).
  // The map itself is accepted and non-null, so the null lives one level
  // inside the struct value GpuCreateArray packs.
  private def setupCollectMapNullVal(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "CASE WHEN id % 2 = 0 THEN map('k', CAST(NULL AS BIGINT)) " +
        "ELSE map('k', id) END AS m",
      "id >= 15 AS acc"
    ).createOrReplaceTempView("tcollectmapnv")

  compareSql("collect_list map FILTER respect nulls null map value",
    setupCollectMapNullVal,
    "SELECT collect_list(m) FILTER (WHERE acc) RESPECT NULLS " +
      "FROM tcollectmapnv",
    conf = mapP1Conf)

  // Nested map element: MAP<STRING, MAP<STRING, BIGINT>> — the inner map is
  // itself a struct/list column inside the element GpuCreateArray packs.
  private def setupCollectMapNested(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "map('outer', map('inner', id)) AS m",
      "id >= 15 AS acc"
    ).createOrReplaceTempView("tcollectmapn")

  compareSql("collect_list map FILTER respect nulls nested map",
    setupCollectMapNested,
    "SELECT collect_list(m) FILTER (WHERE acc) RESPECT NULLS " +
      "FROM tcollectmapn",
    conf = mapP1Conf)

  // Empty input: a 0-row batch still flows through GpuCreateArray and
  // GpuCollectList; the single output row must hold an empty array.
  compareSql("collect_list map FILTER respect nulls empty input",
    spark => spark.range(0, 0, 1, 4).selectExpr(
      "id", "map('k', id) AS m", "id >= 0 AS acc"
    ).createOrReplaceTempView("tcollectmape"),
    "SELECT collect_list(m) FILTER (WHERE acc) RESPECT NULLS " +
      "FROM tcollectmape",
    conf = mapP1Conf)

  // ---------------------------------------------------------------------
  // Other nested & special element types under RESPECT NULLS + FILTER.
  // acc = id >= 15 leaves only partition 3 with accepted rows, so
  // collect_list order is deterministic; collect_set goes through
  // compareSqlSet's order-insensitive canonicalization.
  // ---------------------------------------------------------------------

  // STRUCT with NULL structs and structs containing NULL fields;
  // ARRAY<INT> with NULL arrays and arrays containing NULL elements.
  private def setupCollectNested(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "CASE WHEN id % 4 = 0 THEN CAST(NULL AS STRUCT<a: INT, b: STRING>) " +
        "WHEN id % 4 = 1 THEN named_struct('a', CAST(NULL AS INT), 'b', 'nb')" +
        " ELSE named_struct('a', id, 'b', CONCAT('s', CAST(id AS STRING)))" +
        " END AS st",
      "CASE WHEN id % 4 = 0 THEN CAST(NULL AS ARRAY<INT>) " +
        "WHEN id % 4 = 2 THEN array(CAST(NULL AS INT), id) " +
        " ELSE array(id, id + 100) END AS arr",
      "id >= 15 AS acc"
    ).createOrReplaceTempView("tcollectnest")

  compareSql("collect_list struct/array FILTER respect nulls",
    setupCollectNested,
    """SELECT collect_list(st) FILTER (WHERE acc) RESPECT NULLS,
       |  collect_list(arr) FILTER (WHERE acc) RESPECT NULLS
       |FROM tcollectnest""".stripMargin)

  compareSqlSet("collect_set struct/array FILTER respect nulls",
    setupCollectNested,
    """SELECT collect_set(st) FILTER (WHERE acc) RESPECT NULLS,
       |  collect_set(arr) FILTER (WHERE acc) RESPECT NULLS
       |FROM tcollectnest""".stripMargin)

  // Nested collect_set through the split aggregate modes: GPU partial ->
  // CPU final and CPU partial -> GPU final.
  compareSqlSet("collect_set struct/array FILTER respect nulls partial mode",
    setupCollectNested,
    """SELECT collect_set(st) FILTER (WHERE acc) RESPECT NULLS,
       |  collect_set(arr) FILTER (WHERE acc) RESPECT NULLS
       |FROM tcollectnest""".stripMargin,
    conf = partialModeAllowed)

  compareSqlSet("collect_set struct/array FILTER respect nulls final mode",
    setupCollectNested,
    """SELECT collect_set(st) FILTER (WHERE acc) RESPECT NULLS,
       |  collect_set(arr) FILTER (WHERE acc) RESPECT NULLS
       |FROM tcollectnest""".stripMargin,
    conf = finalModeAllowed)

  private def setupCollectBin(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "UNHEX(MD5(CONCAT('b', CAST(id AS STRING)))) AS bin",
      "id >= 15 AS acc"
    ).createOrReplaceTempView("tcollectbin")

  compareSql("collect_list binary FILTER respect nulls",
    setupCollectBin,
    "SELECT collect_list(bin) FILTER (WHERE acc) RESPECT NULLS FROM tcollectbin")

  // NaN, -0.0, +0.0 and NULL exercise collect_set's normalized bit keys;
  // compareSqlSet stays strict on element identity (-0.0 vs +0.0, NaN).
  private def setupCollectFloat(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "CASE WHEN id % 5 = 0 THEN CAST('NaN' AS DOUBLE) " +
        "WHEN id % 5 = 1 THEN CAST('-0.0' AS DOUBLE) " +
        "WHEN id % 5 = 2 THEN CAST('0.0' AS DOUBLE) " +
        "WHEN id % 5 = 3 THEN CAST(NULL AS DOUBLE) ELSE id END AS d",
      "CASE WHEN id % 5 = 0 THEN CAST('NaN' AS FLOAT) " +
        "WHEN id % 5 = 1 THEN CAST('-0.0' AS FLOAT) " +
        "WHEN id % 5 = 2 THEN CAST('0.0' AS FLOAT) " +
        "WHEN id % 5 = 3 THEN CAST(NULL AS FLOAT) " +
        "ELSE CAST(id AS FLOAT) END AS f",
      "id >= 15 AS acc"
    ).createOrReplaceTempView("tcollectflt")

  compareSqlSet("collect_set float/double FILTER respect nulls",
    setupCollectFloat,
    """SELECT collect_set(d) FILTER (WHERE acc) RESPECT NULLS,
       |  collect_set(f) FILTER (WHERE acc) RESPECT NULLS
       |FROM tcollectflt""".stripMargin)

  // NullType element: collect over an untyped NULL literal.
  compareSql("collect_list/set NullType FILTER respect nulls",
    setupCollect20,
    """SELECT collect_list(NULL) FILTER (WHERE acc) RESPECT NULLS,
       |  collect_set(NULL) FILTER (WHERE acc) RESPECT NULLS
       |FROM tcollect20""".stripMargin)
}
