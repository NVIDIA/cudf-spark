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

import com.nvidia.spark.rapids.shims.AggregationTagging

import org.apache.spark.SparkConf
import org.apache.spark.sql.Row
import org.apache.spark.sql.catalyst.expressions.aggregate.{Final, Partial, PartialMerge}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanExec, QueryStageExec}
import org.apache.spark.sql.rapids.aggregate.{GpuAggregateExpression, GpuFirst, GpuLast}
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims.{DataFrame, SparkSession}

/** FILTER and empty-partition regression tests for first and last (issue #16955). */
class AggregateFilterSuite extends SparkQueryCompareTestSuite {

  private val fourPartitions = new SparkConf().set("spark.sql.shuffle.partitions", "4")
  private val ansiOff = fourPartitions.clone().set("spark.sql.ansi.enabled", "false")
  private val ansiOn = fourPartitions.clone().set("spark.sql.ansi.enabled", "true")

  private def modeConf(mode: String): SparkConf = fourPartitions.clone()
    .set(RapidsConf.HASH_AGG_REPLACE_MODE.key, mode)
    .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
      "HashAggregateExec,AggregateExpression,AttributeReference,Alias,Literal,First,Last")

  private def sqlQuery(setup: SparkSession => Unit, query: String)
      (spark: SparkSession): DataFrame = {
    setup(spark)
    spark.sql(query)
  }

  private def compareSql(testName: String,
      setup: SparkSession => Unit,
      query: String,
      conf: SparkConf = fourPartitions,
      expectGpuAgg: Boolean = true): Unit = {
    testSparkResultsAreEqual(testName, sqlQuery(setup, query), conf, repart = 0,
      sort = true, existClasses = if (expectGpuAgg) "GpuHashAggregateExec" else null)(identity)
  }

  // first and last can observe any shuffle partition order. Check the allowed values
  // independently on each engine only for queries whose answer depends on that order.
  private def assertFirstLastInSets(testName: String,
      setup: SparkSession => Unit,
      query: String,
      firstValues: Set[Long],
      lastValues: Set[Long],
      conf: SparkConf = fourPartitions): Unit = {
    test(testName) {
      val (cpuRows, gpuRows) = runOnCpuAndGpu(sqlQuery(setup, query), identity, conf,
        repart = 0, existClasses = "GpuHashAggregateExec")
      def check(rows: Array[Row], engine: String): Unit = {
        assert(rows.length == 1, s"$engine returned ${rows.length} rows")
        val row = rows(0)
        val first = if (row.isNullAt(0)) None else Some(row.getLong(0))
        val last = if (row.isNullAt(1)) None else Some(row.getLong(1))
        assert(first.exists(firstValues.contains),
          s"$engine first(id)=${first.getOrElse("null")} not in $firstValues")
        assert(last.exists(lastValues.contains),
          s"$engine last(id)=${last.getOrElse("null")} not in $lastValues")
      }
      check(cpuRows, "CPU")
      check(gpuRows, "GPU")
    }
  }

  // range(0, 100, 1, 4) -> 4 partitions: [0,25) [25,50) [50,75) [75,100)
  private def setupRange4(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 4).createOrReplaceTempView("rng4")

  private def setupRange1(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 1).createOrReplaceTempView("rng1")

  // ---------------------------------------------------------------------
  // Case 1a: first/last reduction with FILTER or a selective WHERE
  // ---------------------------------------------------------------------

  // Every accepted row yields the same constant, so the result is deterministic.
  compareSql("1a first/last FILTER constant value",
    setupRange4,
    """SELECT first(id * 0 + 5) FILTER (WHERE id >= 50),
       |       last(id * 0 + 5) FILTER (WHERE id >= 50) FROM rng4""".stripMargin)

  // Only partition 3 (ids 75-99) has accepted rows -> deterministic 75 / 99.
  compareSql("1a first/last FILTER single matching partition",
    setupRange4,
    """SELECT first(id) FILTER (WHERE id >= 75),
       |       last(id) FILTER (WHERE id >= 75) FROM rng4""".stripMargin)

  // Single input partition with rejected rows at both ends.
  compareSql("1a first/last FILTER single partition",
    setupRange1,
    """SELECT first(id) FILTER (WHERE id > 3),
       |       last(id) FILTER (WHERE id < 90) FROM rng1""".stripMargin)

  // Accepted ids spread over partitions 2 and 3 -> order-dependent answer.
  assertFirstLastInSets("1a first/last FILTER id >= 50",
    setupRange4,
    """SELECT first(id) FILTER (WHERE id >= 50),
       |       last(id) FILTER (WHERE id >= 50) FROM rng4""".stripMargin,
    firstValues = Set(50L, 75L),
    lastValues = Set(74L, 99L))

  // Same accepted set expressed as a WHERE instead of FILTER: partitions 0 and 1
  // are empty and their partial buffers merge with partitions 2 and 3.
  assertFirstLastInSets("1a first/last WHERE id >= 50 empty leading partitions",
    setupRange4,
    "SELECT first(id), last(id) FROM rng4 WHERE id >= 50",
    firstValues = Set(50L, 75L),
    lastValues = Set(74L, 99L))

  // Only partition 3 survives the WHERE -> deterministic 75 / 99.
  compareSql("1a first/last WHERE id >= 75",
    setupRange4,
    "SELECT first(id), last(id) FROM rng4 WHERE id >= 75")

  // Trailing partitions 2 and 3 are empty -> exercises last().
  assertFirstLastInSets("1a first/last WHERE id < 50 empty trailing partitions",
    setupRange4,
    "SELECT first(id), last(id) FROM rng4 WHERE id < 50",
    firstValues = Set(0L, 25L),
    lastValues = Set(24L, 49L))

  // ---------------------------------------------------------------------
  // Case 1b: groupBy first/last with FILTER, NULL values, and a group whose
  // rows are all rejected
  // ---------------------------------------------------------------------

  // range(0, 10, 1, 2): partition 0 = ids 0-4, partition 1 = ids 5-9.
  // Group 0 ("A") rows: id0 v=99 rejected, id1 v=NULL accepted, id2 v=20 accepted,
  //   id3 v=99 rejected | id5 v=99 rejected, id6 v=NULL accepted, id7 v=20 accepted,
  //   id8 v=99 rejected -> first(v)=null, last(v)=20, first/last(v,true)=20.
  // Group 1 ("B") rows: id4, id9 -> all rejected -> every aggregate is null.
  private def setupT1b(spark: SparkSession): Unit =
    spark.range(0, 10, 1, 2).selectExpr(
      "id",
      "CASE WHEN id IN (4, 9) THEN 1 ELSE 0 END AS k",
      "CASE WHEN id IN (1, 6) THEN CAST(NULL AS INT) " +
        "WHEN id IN (2, 7) THEN 20 ELSE 99 END AS v",
      "id IN (1, 2, 6, 7) AS acc"
    ).createOrReplaceTempView("t1b")

  compareSql("1b groupBy first/last FILTER with nulls and rejected group",
    setupT1b,
    """SELECT k,
       |  first(v) FILTER (WHERE acc),
       |  last(v) FILTER (WHERE acc),
       |  first(v, true) FILTER (WHERE acc),
       |  last(v, true) FILTER (WHERE acc)
       |FROM t1b GROUP BY k ORDER BY k""".stripMargin)

  // Same data, constant per-group value: every partition's partial agrees, so
  // the CPU answer is deterministic and any (null, *) partial on GPU shows.
  private def setupT1bConst(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 4).selectExpr(
      "id",
      "id % 2 AS k",
      "id * 0 + (id % 2) AS v",
      "id >= 50 AS acc"
    ).createOrReplaceTempView("t1bc")

  compareSql("1b groupBy first/last FILTER constant per group",
    setupT1bConst,
    """SELECT k,
       |  first(v) FILTER (WHERE acc),
       |  last(v) FILTER (WHERE acc)
       |FROM t1bc GROUP BY k ORDER BY k""".stripMargin)

  if (!AggregationTagging.mustReplaceBoth) {
    val partialModeAllowed = modeConf("partial")
    val finalModeAllowed = modeConf("final")

    // ---------------------------------------------------------------------
    // Case 1c: first/last with replaceMode=partial so the GPU runs the partial
    // aggregate and the CPU runs the final merge
    // ---------------------------------------------------------------------

    // WHERE leaves partitions 0-2 empty. Only partition 3 contributes a value.
    compareSql("1c first/last ignoreNulls WHERE id >= 75 partial mode",
      setupRange4,
      "SELECT first(id, true), last(id, true) FROM rng4 WHERE id >= 75",
      conf = partialModeAllowed)

    // FILTER keeps every batch non-empty: all-rejected partitions emit
    // (null, false) buffers that the CPU final merge must skip correctly.
    compareSql("1c first/last ignoreNulls FILTER id >= 75 partial mode",
      setupRange4,
      """SELECT first(id, true) FILTER (WHERE id >= 75),
         |       last(id, true) FILTER (WHERE id >= 75) FROM rng4""".stripMargin,
      conf = partialModeAllowed)

    // Same merge path through the respect-nulls variant.
    compareSql("1c first/last FILTER id >= 75 partial mode",
      setupRange4,
      """SELECT first(id) FILTER (WHERE id >= 75),
         |       last(id) FILTER (WHERE id >= 75) FROM rng4""".stripMargin,
      conf = partialModeAllowed)

    // Control: partial-mode first/last with no FILTER and no selective WHERE.
    // Every partition contributes a set buffer, so the merged first/last depend
    // on buffer arrival order (first/last are documented non-deterministic).
    assertFirstLastInSets("1c control first/last ignoreNulls no filter partial mode",
      setupRange4,
      "SELECT first(id, true), last(id, true) FROM rng4",
      firstValues = Set(0L, 25L, 50L, 75L),
      lastValues = Set(24L, 49L, 74L, 99L),
      conf = partialModeAllowed)

    // Issue #16955's own replaceMode=partial repro (no FILTER): the value column
    // itself contains NULLs; partial buffers with valueSet=false must merge
    // correctly on the CPU final -> [0,49].
    def setupT1c(spark: SparkSession): Unit =
      spark.range(0, 100, 1, 2)
        .selectExpr("IF(id < 50, id, NULL) AS v")
        .createOrReplaceTempView("t1c")

    compareSql("1c issue repro first/last ignoreNulls partial mode",
      setupT1c,
      "SELECT first(v, true), last(v, true) FROM t1c",
      conf = partialModeAllowed)

    // ---------------------------------------------------------------------
    // Case 1d: same scenarios with replaceMode=final (CPU partial -> GPU final)
    // ---------------------------------------------------------------------

    compareSql("1d first/last WHERE id >= 75 final mode",
      setupRange4,
      "SELECT first(id), last(id) FROM rng4 WHERE id >= 75",
      conf = finalModeAllowed)

    compareSql("1d first/last ignoreNulls WHERE id >= 75 final mode",
      setupRange4,
      "SELECT first(id, true), last(id, true) FROM rng4 WHERE id >= 75",
      conf = finalModeAllowed)

    compareSql("1d first/last FILTER id >= 75 final mode",
      setupRange4,
      """SELECT first(id) FILTER (WHERE id >= 75),
         |       last(id) FILTER (WHERE id >= 75) FROM rng4""".stripMargin,
      conf = finalModeAllowed)

    compareSql("1d first/last ignoreNulls FILTER id >= 75 final mode",
      setupRange4,
      """SELECT first(id, true) FILTER (WHERE id >= 75),
         |       last(id, true) FILTER (WHERE id >= 75) FROM rng4""".stripMargin,
      conf = finalModeAllowed)

    compareSql("1d issue repro first/last ignoreNulls final mode",
      setupT1c,
      "SELECT first(v, true), last(v, true) FROM t1c",
      conf = finalModeAllowed)

    // groupBy in final mode exercises the packed-struct preMerge on CPU-produced
    // (value, valueSet) buffers.
    compareSql("1d groupBy first/last FILTER final mode",
      setupT1b,
      """SELECT k,
         |  first(v) FILTER (WHERE acc),
         |  last(v) FILTER (WHERE acc),
         |  first(v, true) FILTER (WHERE acc),
         |  last(v, true) FILTER (WHERE acc)
         |FROM t1b GROUP BY k ORDER BY k""".stripMargin,
      conf = finalModeAllowed)
  }

  // ---------------------------------------------------------------------
  // Case 1e: first/last + FILTER across input types, literal children, and
  // side-effecting child expressions
  // ---------------------------------------------------------------------

  // range(0, 20, 1, 4): 4 partitions of 5 -> accepted ids 15-19 all live in
  // partition 3, so first/last are deterministic for every type.
  private def setupMultiType(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "id >= 15 AS acc",
      "CAST(id / 10 AS INT) AS k",
      "CONCAT('s', CAST(id AS STRING)) AS s",
      "CAST(id AS DECIMAL(12, 2)) AS dec",
      "NAMED_STRUCT('a', id, 'b', CONCAT('x', CAST(id AS STRING))) AS st",
      "ARRAY(id, id + 100) AS arr",
      "MAP(CONCAT('k', CAST(id AS STRING)), id) AS m",
      "UNHEX(MD5(CONCAT('b', CAST(id AS STRING)))) AS bin"
    ).createOrReplaceTempView("tmulti")

  compareSql("1e first/last FILTER multi-type reduction",
    setupMultiType,
    """SELECT first(s) FILTER (WHERE acc), last(s) FILTER (WHERE acc),
       |  first(dec) FILTER (WHERE acc), last(dec) FILTER (WHERE acc),
       |  first(st) FILTER (WHERE acc), last(st) FILTER (WHERE acc),
       |  first(arr) FILTER (WHERE acc), last(arr) FILTER (WHERE acc),
       |  first(m) FILTER (WHERE acc), last(m) FILTER (WHERE acc),
       |  first(bin) FILTER (WHERE acc), last(bin) FILTER (WHERE acc)
       |FROM tmulti""".stripMargin)

  compareSql("1e first/last FILTER multi-type groupBy",
    setupMultiType,
    """SELECT k,
       |  first(s) FILTER (WHERE acc), last(s) FILTER (WHERE acc),
       |  first(dec) FILTER (WHERE acc), last(dec) FILTER (WHERE acc),
       |  first(st) FILTER (WHERE acc), last(st) FILTER (WHERE acc),
       |  first(arr) FILTER (WHERE acc), last(arr) FILTER (WHERE acc),
       |  first(m) FILTER (WHERE acc), last(m) FILTER (WHERE acc),
       |  first(bin) FILTER (WHERE acc), last(bin) FILTER (WHERE acc)
       |FROM tmulti GROUP BY k ORDER BY k""".stripMargin)

  // Literal children: the value does not depend on the row at all.
  compareSql("1e first/last FILTER literal children",
    setupRange4,
    """SELECT first(1) FILTER (WHERE id >= 15), last(2) FILTER (WHERE id >= 15),
       |  first(CAST(NULL AS INT)) FILTER (WHERE id >= 15),
       |  last(CAST(NULL AS INT)) FILTER (WHERE id >= 15) FROM rng4""".stripMargin)

  // Untyped NULL literal child may be simplified by Spark's optimizer before
  // GPU replacement; this checks CPU/GPU parity without requiring GpuHashAggregateExec.
  compareSql("1e first/last FILTER untyped null child",
    setupRange4,
    """SELECT first(NULL) FILTER (WHERE id >= 15),
       |  last(NULL) FILTER (WHERE id >= 15) FROM rng4""".stripMargin,
    expectGpuAgg = false)

  // A real NullType *column* (rather than a literal) lets GpuFirst/GpuLast's
  // packed-struct filter path run inside GpuHashAggregateExec. ConstantFolding
  // is disabled so `n` reaches the aggregate as a column reference instead of
  // being folded back into a literal.
  private val noConstantFolding = new SparkConf()
    .set("spark.sql.shuffle.partitions", "4")
    .set("spark.sql.optimizer.excludedRules",
      "org.apache.spark.sql.catalyst.optimizer.ConstantFolding")

  private def setupNullType(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "id >= 15 AS acc",
      "NULL AS n"
    ).createOrReplaceTempView("tnull")

  compareSql("1e first/last FILTER NullType column",
    setupNullType,
    """SELECT first(n) FILTER (WHERE acc),
       |  last(n) FILTER (WHERE acc) FROM tnull""".stripMargin,
    conf = noConstantFolding)

  // 'bad' strings sit only on rejected rows; ANSI mode makes CAST throw, so a
  // correct FILTER must prevent the cast from ever seeing them.
  private def setupSideEffect(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "id >= 15 AS acc",
      "CAST(id / 10 AS INT) AS k",
      "CASE WHEN id >= 15 THEN CAST(id AS STRING) ELSE 'bad' END AS s"
    ).createOrReplaceTempView("tside")

  compareSql("1e first/last FILTER side-effecting child ansi on",
    setupSideEffect,
    """SELECT first(CAST(s AS INT)) FILTER (WHERE acc),
       |  last(CAST(s AS INT)) FILTER (WHERE acc) FROM tside""".stripMargin,
    conf = ansiOn)

  // The non-ANSI cast returns NULL for malformed input.
  compareSql("1e first/last ignoreNulls FILTER side-effecting child ansi off",
    setupSideEffect,
    """SELECT first(CAST(s AS INT), true) FILTER (WHERE acc),
       |  last(CAST(s AS INT), true) FILTER (WHERE acc) FROM tside""".stripMargin,
    conf = ansiOff)

  compareSql("1e groupBy first/last FILTER side-effecting child ansi on",
    setupSideEffect,
    """SELECT k,
       |  first(CAST(s AS INT)) FILTER (WHERE acc),
       |  last(CAST(s AS INT)) FILTER (WHERE acc)
       |FROM tside GROUP BY k ORDER BY k""".stripMargin,
    conf = ansiOn)

  // ---------------------------------------------------------------------
  // Case 1f: multi-partition merge semantics for first/last ignoreNulls=false.
  // Partition 0 rejects every row -> (null, false); partition 1 accepts a
  // genuine NULL -> (null, true); partition 2 accepts 20 -> (20, true).
  // first must return null (the genuine NULL wins over 20) and last 20.
  // ---------------------------------------------------------------------

  private def setupMergeNulls(spark: SparkSession): Unit =
    spark.range(0, 30, 1, 3).selectExpr(
      "id",
      "CASE WHEN id = 15 THEN CAST(NULL AS INT) " +
        "WHEN id = 25 THEN 20 ELSE 99 END AS v",
      "id IN (15, 25) AS acc"
    ).createOrReplaceTempView("tmerge")

  // The two accepted partials (null, true) for id=15 and (20, true) for
  // id=25 may merge in either order on either engine, so first/last
  // legitimately return (null, 20) or (20, null). (20, 20) would mean the
  // genuine NULL was dropped and (null, null) would mean 20 was dropped.
  test("1f first/last FILTER genuine null merge order") {
    val query =
      """SELECT first(v) FILTER (WHERE acc),
         |  last(v) FILTER (WHERE acc) FROM tmerge""".stripMargin
    val (cpuRows, gpuRows) = runOnCpuAndGpu(sqlQuery(setupMergeNulls, query), identity,
      fourPartitions, repart = 0, existClasses = "GpuHashAggregateExec")
    def check(rows: Array[Row], engine: String): Unit = {
      assert(rows.length == 1, s"$engine returned ${rows.length} rows")
      val r = rows(0)
      val first = if (r.isNullAt(0)) None else Some(r.getInt(0))
      val last = if (r.isNullAt(1)) None else Some(r.getInt(1))
      val valid = Set((None, Some(20)), (Some(20), None))
      assert(valid.contains((first, last)),
        s"$engine returned (first=${first.getOrElse("null")}, " +
          s"last=${last.getOrElse("null")}) not in $valid")
    }
    check(cpuRows, "CPU")
    check(gpuRows, "GPU")
  }

  // Deterministic counterpart: a single input partition processed as several
  // tiny batches. id=15 (null, true) precedes id=25 (20, true) in scan order,
  // so first must be null and last 20 on both engines.
  // The id filters force first to skip unset leading batches and last to skip
  // unset trailing batches. Taking the outer buffer values would yield two nulls.
  private val tinyBatchConf = new SparkConf()
    .set("spark.sql.shuffle.partitions", "4")
    .set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "64")

  private def setupMergeNullsSingle(spark: SparkSession): Unit =
    spark.range(0, 30, 1, 1).selectExpr(
      "id",
      "CASE WHEN id = 15 THEN CAST(NULL AS INT) " +
        "WHEN id = 25 THEN 20 ELSE 99 END AS v",
      "id IN (15, 25) AS acc"
    ).createOrReplaceTempView("tmerges")

  compareSql("1f first/last FILTER single partition multi-batch",
    setupMergeNullsSingle,
    """SELECT first(v) FILTER (WHERE acc),
       |  last(v) FILTER (WHERE acc),
       |  first(id) FILTER (WHERE id = 25),
       |  last(id) FILTER (WHERE id = 15) FROM tmerges""".stripMargin,
    conf = tinyBatchConf)

  compareSql("1f first/last ignoreNulls FILTER skips genuine null",
    setupMergeNulls,
    """SELECT first(v, true) FILTER (WHERE acc),
       |  last(v, true) FILTER (WHERE acc) FROM tmerge""".stripMargin)

  // ---------------------------------------------------------------------
  // Case 1g: first/last on MapType exercises GpuFirstLastBase's packed
  // struct merge with a nested physical column type.
  // ---------------------------------------------------------------------

  private def setupT2m(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "map('k', id) AS m",
      "id >= 15 AS acc"
    ).createOrReplaceTempView("t2m")

  // acc = id >= 15 leaves only partition 3 with accepted rows -> the
  // first/last maps are deterministic on both engines.
  compareSql("1g first/last FILTER map type",
    setupT2m,
    """SELECT first(m) FILTER (WHERE acc), last(m) FILTER (WHERE acc)
       |FROM t2m""".stripMargin)

  // A group in t5 stays in a single partition so that first and last are deterministic.
  private def setupT5(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 4).selectExpr(
      "id",
      "id DIV 25 AS k",
      "id % 10 AS d",
      "CASE WHEN id % 7 = 0 THEN CAST(NULL AS BIGINT) ELSE id END AS v",
      "id < 45 AS acc"
    ).createOrReplaceTempView("t5")

  // Walk through AQE and query stages to verify each first/last merge separately.
  private def firstLastStages(
      plan: SparkPlan): Seq[Seq[(GpuAggregateExpression, String, Boolean)]] = {
    def nodes(node: SparkPlan): Seq[SparkPlan] = node match {
      case adaptive: AdaptiveSparkPlanExec => nodes(adaptive.executedPlan)
      case stage: QueryStageExec =>
        nodes(stage.plan) ++ stage.children.flatMap(nodes)
      case _ => node +: node.children.flatMap(nodes)
    }
    nodes(plan).collect { case e: GpuHashAggregateExec =>
      e.aggregateExpressions.flatMap { ae =>
        ae.origAggregateFunction match {
          case f: GpuFirst => Some((ae, "first", f.mayHaveUnsetValueSet))
          case l: GpuLast => Some((ae, "last", l.mayHaveUnsetValueSet))
          case _ => None
        }
      }
    }.filter(_.nonEmpty)
  }

  for (aqe <- Seq(false, true)) {
    val conf = fourPartitions.clone().set("spark.sql.adaptive.enabled", aqe.toString)

    def compareMerge(testName: String, query: String,
        expected: Seq[(String, Boolean)], distinct: Boolean = false): Unit = {
      test(s"$testName (AQE=$aqe)") {
        val cpuRows = withCpuSparkSession(sqlQuery(setupT5, query)(_).collect(), conf)
        val (gpuRows, plan) = withGpuSparkSession({ spark =>
          val df = sqlQuery(setupT5, query)(spark)
          (df.collect(), df.queryExecution.executedPlan)
        }, conf)
        compareResults(true, 0.0, cpuRows, gpuRows)
        val stages = firstLastStages(plan)
        val flags = stages.flatten
        val required = if (distinct) Seq(Partial, PartialMerge, Final) else Seq(Partial, Final)
        assert(flags.map(_._1.mode).toSet == required.toSet, s"Unexpected modes in $flags\n$plan")
        // Spark drops FILTER from merge stages. Match each call to its own Partial,
        // so swapping the flags of two first(v) expressions cannot pass.
        val partialFilters = flags.collect {
          case (ae, name, _) if ae.mode == Partial => (ae.resultId, (name, ae.filter.isDefined))
        }.toMap
        assert(partialFilters.values.toSeq.sorted == expected.sorted,
          s"Expected $expected in Partial, found $partialFilters\n$plan")
        // DISTINCT may introduce multiple PartialMerge stages. Check each node separately.
        stages.foreach { stage =>
          val observed = stage.map {
            case (ae, name, packed) => (ae.resultId, (name, packed))
          }
          assert(observed.size == expected.size && observed.toMap == partialFilters,
            s"Expected $partialFilters in ${stage.head._1.mode}, found $observed\n$plan")
        }
      }
    }

    compareMerge("unfiltered groupBy keeps the primitive merge",
      "SELECT k, first(v), last(v) FROM t5 WHERE id >= 28 GROUP BY k",
      Seq("first" -> false, "last" -> false))

    compareMerge("filtered groupBy uses the packed merge",
      """SELECT k, first(v) FILTER (WHERE acc), last(v) FILTER (WHERE acc)
         |FROM t5 WHERE id >= 28 GROUP BY k""".stripMargin,
      Seq("first" -> true, "last" -> true))

    compareMerge("filtered first keeps unfiltered first and last on the primitive merge",
      """SELECT k, first(v) FILTER (WHERE acc), first(v), last(v)
         |FROM t5 WHERE id >= 28 GROUP BY k""".stripMargin,
      Seq("first" -> true, "first" -> false, "last" -> false))

    // With DISTINCT and a unique key, an accepted NULL and an unset buffer are distinct.
    compareMerge("DISTINCT keeps filtered nulls and skips rejected groups",
      """SELECT id / 25 AS k, count(DISTINCT d), first(v) FILTER (WHERE acc),
         |       last(v) FILTER (WHERE acc)
         |FROM t5 WHERE id >= 28 GROUP BY 1""".stripMargin,
      Seq("first" -> true, "last" -> true), distinct = true)

    // Each group spans four partitions, with exactly one accepted row per aggregate.
    compareMerge("DISTINCT merges filtered first and last across partitions",
      """SELECT id % 2 AS k, count(DISTINCT id % 7),
         |       first(id) FILTER (WHERE id >= 98),
         |       last(id) FILTER (WHERE id < 2)
         |FROM range(0, 100, 1, 4) GROUP BY 1""".stripMargin,
      Seq("first" -> true, "last" -> true), distinct = true)
  }

  // An empty partition can still contribute an unset buffer to a reduction.
  // first/last are order-dependent, so results are checked against the set of
  // values any valid partition merge could produce.
  test("unfiltered reduction first/last keeps packed merge") {
    val query = "SELECT first(id), last(id) FROM rng4 WHERE id >= 10"
    val cpuRows = withCpuSparkSession(sqlQuery(setupRange4, query)(_).collect(), fourPartitions)
    val (gpuRows, gpuPlan) = withGpuSparkSession({ spark =>
      setupRange4(spark)
      val df = spark.sql(query)
      val rows = df.collect()
      (rows, df.queryExecution.executedPlan)
    }, fourPartitions)
    val flags = firstLastStages(gpuPlan).flatten
    assert(flags.nonEmpty,
      s"GPU plan has no GpuFirst/GpuLast for query:\n$query\n$gpuPlan")
    assert(flags.forall(_._3),
      s"reduction first/last must keep mayHaveUnsetValueSet=true " +
        s"for query:\n$query\n$gpuPlan")
    val firstValues = Set(10L, 25L, 50L, 75L)
    val lastValues = Set(24L, 49L, 74L, 99L)
    def check(rows: Array[Row], engine: String): Unit = {
      assert(rows.length == 1, s"$engine returned ${rows.length} rows")
      val row = rows(0)
      val first = if (row.isNullAt(0)) None else Some(row.getLong(0))
      val last = if (row.isNullAt(1)) None else Some(row.getLong(1))
      assert(first.exists(firstValues.contains),
        s"$engine first(id)=${first.getOrElse("null")} not in $firstValues")
      assert(last.exists(lastValues.contains),
        s"$engine last(id)=${last.getOrElse("null")} not in $lastValues")
    }
    check(cpuRows, "CPU")
    check(gpuRows, "GPU")
  }
}
