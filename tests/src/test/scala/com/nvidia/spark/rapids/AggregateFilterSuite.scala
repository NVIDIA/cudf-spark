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

import scala.util.{Failure, Success, Try}

import ai.rapids.cudf.{ColumnVector, CudfException}
import com.nvidia.spark.rapids.Arm.withResource

import org.apache.spark.{SparkConf, SparkException}
import org.apache.spark.sql.{Row, SparkSession}
import org.apache.spark.sql.catalyst.expressions.NamedExpression
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateMode, Final, Partial}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanExec, QueryStageExec}
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.rapids.aggregate.{GpuAggregateFunction, GpuBasicDecimalSum,
  GpuDecimal128Sum, GpuDecimalSumIsOverflow, GpuFirst, GpuLast,
  GpuPercentileWithFrequency}
import org.apache.spark.sql.types.{BooleanType, LongType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Reproduces the `FILTER (WHERE ...)` aggregate failures reported in
 * https://github.com/NVIDIA/cudf-spark/issues/16955 : `first`/`last`,
 * `sum` of a DECIMAL with precision > 8, and `percentile` with a frequency
 * column return NULL or throw on the GPU where the CPU returns normal results.
 *
 * Every query is executed on both engines; the GPU plan must contain a
 * `GpuHashAggregateExec` so the aggregate really runs on the GPU.
 */
class AggregateFilterSuite extends GpuUnitTests {

  private val fourPartitions = new SparkConf().set("spark.sql.shuffle.partitions", "4")

  private val ansiOff = new SparkConf()
    .set("spark.sql.shuffle.partitions", "4")
    .set("spark.sql.ansi.enabled", "false")

  private val ansiOn = new SparkConf()
    .set("spark.sql.shuffle.partitions", "4")
    .set("spark.sql.ansi.enabled", "true")

  // Expression node names that may legitimately remain on the CPU when
  // replaceMode leaves a CPU HashAggregateExec in the plan (test-mode plan
  // validation in GpuTransitionOverrides).
  private val nonGpuOps =
    "HashAggregateExec,AggregateExpression,AttributeReference,Alias,Literal," +
      "First,Last,Sum,Cast,CheckOverflowInSum"

  private def modeConf(mode: String, ansi: Option[Boolean] = None): SparkConf = {
    val conf = new SparkConf()
      .set("spark.sql.shuffle.partitions", "4")
      .set("spark.rapids.sql.hashAgg.replaceMode", mode)
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key, nonGpuOps)
    ansi.foreach(a => conf.set("spark.sql.ansi.enabled", a.toString))
    conf
  }

  // GPU partial aggregate -> CPU final aggregate
  private val partialModeAllowed = modeConf("partial")

  // CPU partial aggregate -> GPU final aggregate
  private val finalModeAllowed = modeConf("final")
  private val finalModeAnsiOff = modeConf("final", Some(false))
  private val finalModeAnsiOn = modeConf("final", Some(true))

  /**
   * Runs `setup` (temp view creation) and then `query`, returning the collected
   * rows and whether the executed plan contains a `GpuHashAggregateExec`.
   */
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

  /**
   * Runs `query` on CPU and GPU and requires identical results. Fails when the
   * GPU plan lacks `GpuHashAggregateExec` (unless `expectGpuAgg` is false), when
   * only one engine throws, or when the collected rows differ.
   */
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

  /** Asserts the root cause is an ArithmeticException (decimal overflow). */
  private def assertArithmeticError(engine: String, query: String)(
      rc: Throwable): Unit = {
    assert(rc.isInstanceOf[ArithmeticException],
      s"$engine root cause is not ArithmeticException for query:\n$query\n" +
        s"  ${rc.getClass.getName}: ${rc.getMessage}")
  }

  /**
   * Asserts the executed plan contains a `GpuHashAggregateExec` running
   * `gpuMode` with an instance of `expectedAggClass` AND a CPU
   * `HashAggregateExec` running `cpuMode`.
   */
  private def assertSplitAggPlan(expectedAggClass: Class[_ <: GpuAggregateFunction],
      gpuMode: AggregateMode, cpuMode: AggregateMode, query: String)(
      plan: SparkPlan): Unit = {
    val hasGpuAgg = plan.collect { case e: GpuHashAggregateExec => e }
      .exists(_.aggregateExpressions.exists { aggExpr =>
        aggExpr.mode == gpuMode &&
          expectedAggClass.isInstance(aggExpr.origAggregateFunction)
      })
    assert(hasGpuAgg,
      s"GPU plan does not contain ${expectedAggClass.getSimpleName} " +
        s"mode=$gpuMode for query:\n$query\n$plan")
    val hasCpuAgg = plan.collect {
      case h: HashAggregateExec
          if h.aggregateExpressions.exists(_.mode == cpuMode) => h
    }.nonEmpty
    assert(hasCpuAgg,
      s"GPU plan does not contain a CPU HashAggregateExec mode=$cpuMode " +
        s"for query:\n$query\n$plan")
  }

  /**
   * Asserts the executed plan contains a `GpuHashAggregateExec` whose
   * aggregate functions include an instance of `expectedAggClass`.
   */
  private def assertGpuAggExpr(expectedAggClass: Class[_ <: GpuAggregateFunction],
      query: String)(plan: SparkPlan): Unit = {
    val found = plan.collect {
      case e: GpuHashAggregateExec =>
        e.aggregateExpressions.exists { aggExpr =>
          expectedAggClass.isInstance(aggExpr.origAggregateFunction)
        }
    }.contains(true)
    assert(found,
      s"GPU plan does not contain ${expectedAggClass.getSimpleName} " +
        s"for query:\n$query\n$plan")
  }

  /**
   * Runs `query` on CPU and GPU and requires BOTH engines to throw a root
   * cause accepted by `checkCpuError`/`checkGpuError`. The GPU physical plan
   * is materialized and checked by `checkGpuPlan` BEFORE collecting so
   * planning failures or unexpected CPU fallbacks fail the test instead of
   * being swallowed as the expected runtime error. Used for inputs that are
   * invalid regardless of FILTER handling (e.g. negative percentile
   * frequencies or decimal overflow on accepted rows).
   */
  private def compareSqlThrows(testName: String,
      setup: SparkSession => Unit,
      query: String,
      checkCpuError: Throwable => Unit,
      checkGpuError: Throwable => Unit,
      conf: SparkConf = fourPartitions,
      checkGpuPlan: SparkPlan => Unit): Unit = {
    test(testName) {
      withCpuSparkSession({ spark =>
        setup(spark)
        val df = spark.sql(query)
        val err = intercept[Throwable](df.collect())
        checkCpuError(rootCause(err))
      }, conf)
      withGpuSparkSession({ spark =>
        setup(spark)
        val df = spark.sql(query)
        // Materialize and verify the GPU physical plan BEFORE collecting so
        // planning failures or unexpected CPU fallbacks fail the test instead
        // of being swallowed as the expected runtime error.
        val plan = df.queryExecution.executedPlan
        checkGpuPlan(plan)
        val err = intercept[Throwable](df.collect())
        checkGpuError(rootCause(err))
      }, conf)
    }
  }

  /**
   * For `first`/`last` reductions whose answer legitimately depends on shuffle
   * partition order: asserts the GPU result is non-null and inside the set of
   * values any valid partition merge could produce.
   */
  private def assertFirstLastInSets(testName: String,
      setup: SparkSession => Unit,
      query: String,
      firstValues: Set[Long],
      lastValues: Set[Long],
      conf: SparkConf = fourPartitions): Unit = {
    test(testName) {
      val (cpuRows, _) = collectSql(conf, setup, query, useGpu = false)
      val (gpuRows, hasGpuAgg) = collectSql(conf, setup, query, useGpu = true)
      assert(hasGpuAgg,
        s"GPU plan does not contain GpuHashAggregateExec for query:\n$query")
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

  // Single input partition: rejected rows sit at both ends -> GPU returns null.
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

  // ---------------------------------------------------------------------
  // Case 1c: first/last with replaceMode=partial so the GPU runs the partial
  // aggregate and the CPU runs the final merge
  // ---------------------------------------------------------------------

  // WHERE leaves partitions 0-2 empty; the GPU partial drops empty batches, so
  // only partition 3 produces a buffer.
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
  private def setupT1c(spark: SparkSession): Unit =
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

  // decimal sum through the CPU-partial -> GPU-final path exercises the
  // decimal preMerge/postMerge on Spark-produced (sum, isEmpty) buffers.
  compareSql("1d decimal sum FILTER final mode ansi off",
    setupT2a,
    "SELECT sum(d) FILTER (WHERE id >= 50) FROM t2a",
    conf = finalModeAnsiOff)

  compareSql("1d decimal sum FILTER final mode ansi on",
    setupT2a,
    "SELECT sum(d) FILTER (WHERE id >= 50) FROM t2a",
    conf = finalModeAnsiOn)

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

  // 'bad' strings sit only on rejected rows. With ANSI on, Spark evaluates the
  // aggregate child eagerly for first/last ignoreNulls (its update expressions
  // reference the child multiple times, so codegen hoists it ahead of the
  // FILTER guard) and throws; the GPU evaluates it lazily and returns the
  // correct result, so only the non-throwing ANSI-off cast can be compared.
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
    val cpuRows = collectSql(fourPartitions, setupMergeNulls, query,
      useGpu = false)._1
    val (gpuRows, hasGpuAgg) = collectSql(fourPartitions, setupMergeNulls, query,
      useGpu = true)
    assert(hasGpuAgg,
      s"GPU plan does not contain GpuHashAggregateExec for query:\n$query")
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
  private val tinyBatchConf = new SparkConf()
    .set("spark.sql.shuffle.partitions", "4")
    .set("spark.rapids.sql.batchSizeBytes", "64")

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
       |  last(v) FILTER (WHERE acc) FROM tmerges""".stripMargin,
    conf = tinyBatchConf)

  compareSql("1f first/last ignoreNulls FILTER skips genuine null",
    setupMergeNulls,
    """SELECT first(v, true) FILTER (WHERE acc),
       |  last(v, true) FILTER (WHERE acc) FROM tmerge""".stripMargin)

  // ---------------------------------------------------------------------
  // Case 2a: reduction sum(decimal(12,2)) FILTER
  // ---------------------------------------------------------------------

  private def setupT2a(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 4)
      .selectExpr("id", "CAST(id AS DECIMAL(12, 2)) AS d")
      .createOrReplaceTempView("t2a")

  compareSql("2a decimal128 sum FILTER ansi off",
    setupT2a,
    "SELECT sum(d) FILTER (WHERE id >= 50) FROM t2a",
    conf = ansiOff)

  compareSql("2a decimal128 sum FILTER ansi on",
    setupT2a,
    "SELECT sum(d) FILTER (WHERE id >= 50) FROM t2a",
    conf = ansiOn)

  // ---------------------------------------------------------------------
  // Case 2b: groupBy sum(decimal(12,2)) FILTER; group 3 straddles the
  // accepted/rejected partition boundary, groups 0-2 are entirely rejected
  // ---------------------------------------------------------------------

  private def setupT2b(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 4)
      .selectExpr("id",
        "CAST(id / 15 AS INT) AS k",
        "CAST(id AS DECIMAL(12, 2)) AS d")
      .createOrReplaceTempView("t2b")

  compareSql("2b decimal128 sum FILTER groupBy ansi off",
    setupT2b,
    "SELECT k, sum(d) FILTER (WHERE id >= 50) FROM t2b GROUP BY k ORDER BY k",
    conf = ansiOff)

  compareSql("2b decimal128 sum FILTER groupBy ansi on",
    setupT2b,
    "SELECT k, sum(d) FILTER (WHERE id >= 50) FROM t2b GROUP BY k ORDER BY k",
    conf = ansiOn)

  // ---------------------------------------------------------------------
  // Case 2c: decimal sum + FILTER edge cases: overflow only on rejected
  // rows must not throw, overflow on accepted rows must match Spark, side-
  // effecting casts, and other decimal precisions.
  // ---------------------------------------------------------------------

  // Spark widens sum()'s result precision by 10 digits (capped at 38):
  // DECIMAL(12,2) -> DECIMAL(22,2) and DECIMAL(30,2)/DECIMAL(38,2) ->
  // DECIMAL(38,2), all above DECIMAL64's 18 digits -> GpuDecimal128Sum.
  // DECIMAL(8,2) widens to DECIMAL(18,2), which fits DECIMAL64 ->
  // GpuBasicDecimalSum, but only when Spark's DecimalAggregates rewrite
  // (which turns small-precision decimal sums into unscaled long sums) is
  // disabled; genuine overflow therefore needs DECIMAL(38,2) inputs near
  // the maximum.
  private def setupT2c(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 4).selectExpr(
      "id",
      "CAST(id / 10 AS INT) AS k",
      "CAST(id AS DECIMAL(12, 2)) AS d",
      "CASE WHEN id < 50 THEN CAST(9999999999.99 AS DECIMAL(12, 2)) " +
        "ELSE CAST(id AS DECIMAL(12, 2)) END AS dovf_rej",
      "CASE WHEN id < 2 THEN " +
        "CAST('999999999999999999999999999999999999.99' AS DECIMAL(38, 2)) " +
        "ELSE CAST(id AS DECIMAL(38, 2)) END AS d38ovf",
      "CAST(id AS DECIMAL(30, 2)) AS d30",
      "CAST(id AS DECIMAL(8, 2)) AS d8"
    ).createOrReplaceTempView("t2c")

  // Huge values only on rejected rows: summing them would overflow, but they
  // must be excluded -> 3725.00 in both ANSI modes.
  compareSql("2c decimal sum FILTER overflow only on rejected rows ansi off",
    setupT2c,
    "SELECT sum(dovf_rej) FILTER (WHERE id >= 50) FROM t2c",
    conf = ansiOff)

  compareSql("2c decimal sum FILTER overflow only on rejected rows ansi on",
    setupT2c,
    "SELECT sum(dovf_rej) FILTER (WHERE id >= 50) FROM t2c",
    conf = ansiOn)

  // Same through groupBy: groups 0-4 have only rejected (huge) rows.
  compareSql("2c decimal sum FILTER groupBy overflow only on rejected ansi on",
    setupT2c,
    "SELECT k, sum(dovf_rej) FILTER (WHERE id >= 50) FROM t2c GROUP BY k ORDER BY k",
    conf = ansiOn)

  // Overflow on accepted rows (id < 2 accepts the two near-maximum
  // DECIMAL(38,2) values): ANSI off yields null, ANSI on throws on both.
  compareSql("2c decimal128(38,2) sum FILTER overflow on accepted rows ansi off",
    setupT2c,
    "SELECT sum(d38ovf) FILTER (WHERE id < 2) FROM t2c",
    conf = ansiOff)

  private val q2cD38Overflow =
    "SELECT sum(d38ovf) FILTER (WHERE id < 2) FROM t2c"
  compareSqlThrows("2c decimal128(38,2) sum FILTER overflow on accepted rows ansi on",
    setupT2c,
    q2cD38Overflow,
    assertArithmeticError("CPU", q2cD38Overflow),
    assertArithmeticError("GPU", q2cD38Overflow),
    conf = ansiOn,
    checkGpuPlan = assertGpuAggExpr(classOf[GpuDecimal128Sum], q2cD38Overflow))

  // The same huge values on rejected rows must not overflow: id >= 2 accepts
  // only small values -> a normal sum in both ANSI modes.
  compareSql("2c decimal128(38,2) sum FILTER huge rejected rows ansi on",
    setupT2c,
    "SELECT sum(d38ovf) FILTER (WHERE id >= 2) FROM t2c",
    conf = ansiOn)

  // DECIMAL(30,2) exercises GpuDecimal128Sum's chunked path.
  compareSql("2c decimal128(30,2) sum FILTER ansi off",
    setupT2c,
    "SELECT sum(d30) FILTER (WHERE id >= 50) FROM t2c",
    conf = ansiOff)

  compareSql("2c decimal128(30,2) sum FILTER ansi on",
    setupT2c,
    "SELECT sum(d30) FILTER (WHERE id >= 50) FROM t2c",
    conf = ansiOn)

  compareSql("2c decimal(8,2) sum FILTER ansi off",
    setupT2c,
    "SELECT sum(d8) FILTER (WHERE id >= 50) FROM t2c",
    conf = ansiOff)

  // DECIMAL(8,2) with DecimalAggregates disabled widens to DECIMAL(18,2) ->
  // GpuBasicDecimalSum (DECIMAL64). The executed GPU plan is checked to prove
  // the DECIMAL64 path is really taken (reduction and groupBy, both ANSI modes).
  private val decimal64Conf = (ansi: Option[Boolean]) => {
    val conf = new SparkConf()
      .set("spark.sql.shuffle.partitions", "4")
      .set("spark.sql.optimizer.excludedRules",
        "org.apache.spark.sql.catalyst.optimizer.DecimalAggregates")
    ansi.foreach(a => conf.set("spark.sql.ansi.enabled", a.toString))
    conf
  }

  private def setupT2d(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 4).selectExpr(
      "id",
      "CAST(id / 10 AS INT) AS k",
      "CAST(id AS DECIMAL(8, 2)) AS d8"
    ).createOrReplaceTempView("t2d")

  /**
   * Like [[compareSql]] but additionally asserts that the executed GPU plan
   * contains a `GpuHashAggregateExec` whose aggregate functions include an
   * instance of `expectedAggClass` (matched on `origAggregateFunction`, so
   * FILTER wrapping does not hide it).
   */
  private def compareSqlWithGpuAggExpr(testName: String,
      setup: SparkSession => Unit,
      query: String,
      conf: SparkConf,
      expectedAggClass: Class[_ <: GpuAggregateFunction]): Unit = {
    test(testName) {
      val cpu = Try(collectSql(conf, setup, query, useGpu = false)._1)
      val gpu = Try(withGpuSparkSession({ spark =>
        setup(spark)
        val df = spark.sql(query)
        val plan = df.queryExecution.executedPlan
        val hasGpuAgg = plan.find(_.isInstanceOf[GpuHashAggregateExec]).isDefined
        assert(hasGpuAgg,
          s"GPU plan does not contain GpuHashAggregateExec for query:\n$query")
        val found = plan.collect {
          case e: GpuHashAggregateExec =>
            e.aggregateExpressions.exists { aggExpr =>
              expectedAggClass.isInstance(aggExpr.origAggregateFunction)
            }
        }.contains(true)
        assert(found,
          s"GPU plan does not contain ${expectedAggClass.getSimpleName} " +
            s"for query:\n$query\n$plan")
        df.collect()
      }, conf))
      (cpu, gpu) match {
        case (Success(cpuRows), Success(gpuRows)) =>
          compareResults(true, 0.0, cpuRows, gpuRows)
        case (Success(cpuRows), Failure(e)) =>
          fail(s"CPU returned ${describeRows(cpuRows)} but GPU threw " +
            s"${describeFailure(e)} for query:\n$query")
        case (Failure(e), Success(gpuRows)) =>
          fail(s"CPU threw ${describeFailure(e)} but GPU returned " +
            s"${describeRows(gpuRows)} for query:\n$query")
        case (Failure(e1), Failure(e2)) =>
          fail(s"both engines threw for query:\n$query\n" +
            s"  cpu: ${describeFailure(e1)}\n" +
            s"  gpu: ${describeFailure(e2)}")
      }
    }
  }

  compareSqlWithGpuAggExpr("2c decimal64(8,2) sum FILTER ansi off",
    setupT2d,
    "SELECT sum(d8) FILTER (WHERE id >= 50) FROM t2d",
    decimal64Conf(Some(false)),
    classOf[GpuBasicDecimalSum])

  compareSqlWithGpuAggExpr("2c decimal64(8,2) sum FILTER ansi on",
    setupT2d,
    "SELECT sum(d8) FILTER (WHERE id >= 50) FROM t2d",
    decimal64Conf(Some(true)),
    classOf[GpuBasicDecimalSum])

  compareSqlWithGpuAggExpr("2c decimal64(8,2) sum FILTER groupBy ansi off",
    setupT2d,
    "SELECT k, sum(d8) FILTER (WHERE id >= 50) FROM t2d GROUP BY k ORDER BY k",
    decimal64Conf(Some(false)),
    classOf[GpuBasicDecimalSum])

  compareSqlWithGpuAggExpr("2c decimal64(8,2) sum FILTER groupBy ansi on",
    setupT2d,
    "SELECT k, sum(d8) FILTER (WHERE id >= 50) FROM t2d GROUP BY k ORDER BY k",
    decimal64Conf(Some(true)),
    classOf[GpuBasicDecimalSum])

  // 'bad' decimal strings only on rejected rows; ANSI CAST must not see them.
  private def setupT2s(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "id >= 15 AS acc",
      "CASE WHEN id >= 15 THEN CONCAT(CAST(id AS STRING), '.5') " +
        "ELSE 'bad' END AS s"
    ).createOrReplaceTempView("t2s")

  // Same eager-evaluation caveat as first/last ignoreNulls: decimal sum's
  // update expressions reference the child more than once, so under ANSI on
  // Spark throws on the rejected 'bad' rows while the GPU stays lazy. Compare
  // with the non-throwing ANSI-off cast instead.
  compareSql("2c decimal sum FILTER side-effecting child ansi off",
    setupT2s,
    "SELECT sum(CAST(s AS DECIMAL(12, 2))) FILTER (WHERE acc) FROM t2s",
    conf = ansiOff)

  // ---------------------------------------------------------------------
  // Case 2d: DECIMAL64 (GpuBasicDecimalSum) empty-partial buffers must stay
  // (0, true) — never (null, true) — through postUpdate/postMerge so the CPU
  // final merge in replaceMode=partial cannot see a null sum (P1 on
  // NVIDIA/cudf-spark#17535). ansi=true keeps the overflow-checked path and
  // the excluded rules keep the review's exact plan shape: no AQE, no
  // ConstantFolding/ConvertToLocalRelation/DecimalAggregates rewrites.
  // ---------------------------------------------------------------------

  private def p1AggConf(mode: String, ansi: Boolean,
      batchSizeBytes: Option[String] = None): SparkConf = {
    val conf = new SparkConf()
      .set("spark.sql.shuffle.partitions", "4")
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.ansi.enabled", ansi.toString)
      .set("spark.rapids.sql.hashAgg.replaceMode", mode)
      .set("spark.sql.optimizer.excludedRules",
        "org.apache.spark.sql.catalyst.optimizer.ConvertToLocalRelation," +
        "org.apache.spark.sql.catalyst.optimizer.ConstantFolding," +
        "org.apache.spark.sql.catalyst.optimizer.DecimalAggregates")
      .set(RapidsConf.TEST_ALLOWED_NONGPU.key, nonGpuOps)
    batchSizeBytes.foreach(b => conf.set("spark.rapids.sql.batchSizeBytes", b))
    conf
  }

  private val decimal64PartialP1 = p1AggConf("partial", ansi = true)
  private val decimal64PartialP1MultiBatch =
    p1AggConf("partial", ansi = true, Some("128"))
  private val decimal64FinalP1 = p1AggConf("final", ansi = true)
  private val decimal128PartialP1 = p1AggConf("partial", ansi = true)

  /**
   * Like [[compareSqlWithGpuAggExpr]] but for split aggregate modes: asserts
   * the GPU plan contains a `GpuHashAggregateExec` running `gpuMode` with the
   * expected aggregate function AND a CPU `HashAggregateExec` running
   * `cpuMode`, then compares CPU/GPU results.
   */
  private def compareSqlSplitAgg(testName: String,
      setup: SparkSession => Unit,
      query: String,
      conf: SparkConf,
      expectedAggClass: Class[_ <: GpuAggregateFunction],
      gpuMode: AggregateMode,
      cpuMode: AggregateMode): Unit = {
    test(testName) {
      val cpu = Try(collectSql(conf, setup, query, useGpu = false)._1)
      val gpu = Try(withGpuSparkSession({ spark =>
        setup(spark)
        val df = spark.sql(query)
        val plan = df.queryExecution.executedPlan
        assertSplitAggPlan(expectedAggClass, gpuMode, cpuMode, query)(plan)
        df.collect()
      }, conf))
      (cpu, gpu) match {
        case (Success(cpuRows), Success(gpuRows)) =>
          compareResults(true, 0.0, cpuRows, gpuRows)
        case (Success(cpuRows), Failure(e)) =>
          fail(s"CPU returned ${describeRows(cpuRows)} but GPU threw " +
            s"${describeFailure(e)} for query:\n$query")
        case (Failure(e), Success(gpuRows)) =>
          fail(s"CPU threw ${describeFailure(e)} but GPU returned " +
            s"${describeRows(gpuRows)} for query:\n$query")
        case (Failure(e1), Failure(e2)) =>
          fail(s"both engines threw for query:\n$query\n" +
            s"  cpu: ${describeFailure(e1)}\n" +
            s"  gpu: ${describeFailure(e2)}")
      }
    }
  }

  // The review's exact P1 repro: GPU partial -> CPU final with ANSI on.
  // Empty-filtered partitions (id < 50) must hand (0, true) buffers to the
  // CPU final merge, not (null, true).
  compareSqlSplitAgg("2d decimal64(8,2) sum FILTER partial->final p1 repro",
    setupT2d,
    "SELECT sum(d8) FILTER (WHERE id >= 50) FROM t2d",
    decimal64PartialP1,
    classOf[GpuBasicDecimalSum], Partial, Final)

  // Tiny batches force multiple update batches inside the GPU partial whose
  // internal merge (postMerge) also emits (0, true) before the CPU final.
  compareSqlSplitAgg("2d decimal64(8,2) sum FILTER multi-batch partial->final",
    setupT2d,
    "SELECT sum(d8) FILTER (WHERE id >= 50) FROM t2d",
    decimal64PartialP1MultiBatch,
    classOf[GpuBasicDecimalSum], Partial, Final)

  compareSqlSplitAgg("2d decimal64(8,2) sum FILTER groupBy partial->final",
    setupT2d,
    "SELECT k, sum(d8) FILTER (WHERE id >= 50) FROM t2d GROUP BY k ORDER BY k",
    decimal64PartialP1,
    classOf[GpuBasicDecimalSum], Partial, Final)

  // CPU partial -> GPU final: the GPU merge consumes CPU-produced
  // (sum, isEmpty) buffers through preMerge/postMerge.
  compareSqlSplitAgg("2d decimal64(8,2) sum FILTER final->partial",
    setupT2d,
    "SELECT sum(d8) FILTER (WHERE id >= 50) FROM t2d",
    decimal64FinalP1,
    classOf[GpuBasicDecimalSum], Final, Partial)

  compareSqlSplitAgg("2d decimal64(8,2) sum FILTER groupBy final->partial",
    setupT2d,
    "SELECT k, sum(d8) FILTER (WHERE id >= 50) FROM t2d GROUP BY k ORDER BY k",
    decimal64FinalP1,
    classOf[GpuBasicDecimalSum], Final, Partial)

  // Every partition rejects every row -> all partials are (0, true) and the
  // final result must still be NULL on both engines. Split-agg assertions
  // pin the GPU partial / CPU final plan shape as well.
  compareSqlSplitAgg("2d decimal64(8,2) sum FILTER all rows rejected partial mode",
    setupT2d,
    "SELECT sum(d8) FILTER (WHERE id < 0) FROM t2d",
    decimal64PartialP1,
    classOf[GpuBasicDecimalSum], Partial, Final)

  compareSqlSplitAgg("2d decimal64(8,2) sum FILTER all rows rejected final mode",
    setupT2d,
    "SELECT sum(d8) FILTER (WHERE id < 0) FROM t2d",
    decimal64FinalP1,
    classOf[GpuBasicDecimalSum], Final, Partial)

  // Empty input: range(0, 0, 1, 4) yields four 0-row partitions, so every
  // GPU partial emits an empty buffer and the CPU final still returns NULL.
  private def setupT2dEmpty(spark: SparkSession): Unit =
    spark.range(0, 0, 1, 4).selectExpr(
      "id",
      "CAST(id AS DECIMAL(8, 2)) AS d8"
    ).createOrReplaceTempView("t2d_empty")

  compareSqlSplitAgg("2d decimal64(8,2) sum FILTER empty input partial->final",
    setupT2dEmpty,
    "SELECT sum(d8) FILTER (WHERE id >= 50) FROM t2d_empty",
    decimal64PartialP1,
    classOf[GpuBasicDecimalSum], Partial, Final)

  // ANSI off keeps the same split plan; postUpdate/postMerge skip the
  // overflow check but still pass nullOnEmpty = false buffers along.
  compareSqlSplitAgg("2d decimal64(8,2) sum FILTER ansi off partial->final",
    setupT2d,
    "SELECT sum(d8) FILTER (WHERE id >= 50) FROM t2d",
    p1AggConf("partial", ansi = false),
    classOf[GpuBasicDecimalSum], Partial, Final)

  // DECIMAL(5,2) -> DECIMAL(15,2) is the other DECIMAL64 widening shape.
  private def setupT2e(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 4).selectExpr(
      "id",
      "CAST(id / 10 AS INT) AS k",
      "CAST(id AS DECIMAL(5, 2)) AS d5"
    ).createOrReplaceTempView("t2e")

  compareSqlSplitAgg("2d decimal64(5,2) sum FILTER partial->final",
    setupT2e,
    "SELECT sum(d5) FILTER (WHERE id >= 50) FROM t2e",
    decimal64PartialP1,
    classOf[GpuBasicDecimalSum], Partial, Final)

  compareSqlSplitAgg("2d decimal64(5,2) sum FILTER groupBy partial->final",
    setupT2e,
    "SELECT k, sum(d5) FILTER (WHERE id >= 50) FROM t2e GROUP BY k ORDER BY k",
    decimal64PartialP1,
    classOf[GpuBasicDecimalSum], Partial, Final)

  compareSqlSplitAgg("2d decimal64(5,2) sum FILTER final->partial",
    setupT2e,
    "SELECT sum(d5) FILTER (WHERE id >= 50) FROM t2e",
    decimal64FinalP1,
    classOf[GpuBasicDecimalSum], Final, Partial)

  // DECIMAL(12,2) -> DECIMAL(22,2) takes GpuDecimal128Sum, whose chunked
  // postUpdate/postMerge already emits (0, true); verify it still merges
  // cleanly through the CPU final in partial mode.
  compareSqlSplitAgg("2d decimal128(12,2) sum FILTER partial->final",
    setupT2a,
    "SELECT sum(d) FILTER (WHERE id >= 50) FROM t2a",
    decimal128PartialP1,
    classOf[GpuDecimal128Sum], Partial, Final)

  compareSqlSplitAgg("2d decimal128(12,2) sum FILTER groupBy partial->final",
    setupT2b,
    "SELECT k, sum(d) FILTER (WHERE id >= 50) FROM t2b GROUP BY k ORDER BY k",
    decimal128PartialP1,
    classOf[GpuDecimal128Sum], Partial, Final)

  // DECIMAL(5,2) cannot overflow its DECIMAL(15,2) sum with feasible row
  // counts, so overflow is injected through the accepted rows' CAST: ids
  // >= 1000 do not fit DECIMAL(5,2) and ANSI mode must throw while the
  // all-rejected leading partitions still produce (0, true) buffers.
  // range(0, 2000, 1, 4) -> partitions [0,500) [500,1000) [1000,1500)
  // [1500,2000): the first two reject every row for id >= 1000.
  private def setupRangeBig(spark: SparkSession): Unit =
    spark.range(0, 2000, 1, 4).createOrReplaceTempView("rngbig")

  private val q2dCastOverflow =
    "SELECT sum(CAST(id AS DECIMAL(5, 2))) FILTER (WHERE id >= 1000) FROM rngbig"
  compareSqlThrows("2d decimal64(5,2) sum FILTER cast overflow on accepted rows",
    setupRangeBig,
    q2dCastOverflow,
    assertArithmeticError("CPU", q2dCastOverflow),
    assertArithmeticError("GPU", q2dCastOverflow),
    conf = decimal64PartialP1,
    checkGpuPlan = assertSplitAggPlan(classOf[GpuBasicDecimalSum],
      Partial, Final, q2dCastOverflow))

  // ---------------------------------------------------------------------
  // Case 2e: first/last on MapType exercises GpuFirstLastBase's packed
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
  compareSql("2e first/last FILTER map type",
    setupT2m,
    """SELECT first(m) FILTER (WHERE acc), last(m) FILTER (WHERE acc)
       |FROM t2m""".stripMargin)

  // ---------------------------------------------------------------------
  // Case 3a: reduction percentile(v, 0.5, freq) FILTER
  // ---------------------------------------------------------------------

  private def setupT3a(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 4)
      .selectExpr("id",
        "CAST(id % 13 AS INT) AS v",
        "CAST(id % 4 AS BIGINT) AS freq",
        "CAST(CASE WHEN id < 50 THEN -1 ELSE 2 END AS BIGINT) AS fneg")
      .createOrReplaceTempView("t3a")

  compareSql("3a percentile FILTER positive freq",
    setupT3a,
    "SELECT percentile(v, 0.5, freq) FILTER (WHERE id >= 50) FROM t3a")

  compareSql("3a percentile FILTER negative freq on rejected rows",
    setupT3a,
    "SELECT percentile(v, 0.5, fneg) FILTER (WHERE id >= 50) FROM t3a")

  // The issue's exact reduction repro shape: range(0, 2000, 1, 4), id > 1000.
  private def setupT3c(spark: SparkSession): Unit =
    spark.range(0, 2000, 1, 4)
      .selectExpr("id",
        "CAST(id % 13 AS INT) AS v",
        "CAST(id % 4 AS BIGINT) AS freq")
      .createOrReplaceTempView("t3c")

  compareSql("3a percentile FILTER positive freq issue-scale",
    setupT3c,
    "SELECT percentile(v, 0.5, freq) FILTER (WHERE id > 1000) FROM t3c")

  // ---------------------------------------------------------------------
  // Case 3b: groupBy percentile(v, 0.5, freq) FILTER; groups 0-2 are
  // entirely rejected, group 3 straddles the boundary
  // ---------------------------------------------------------------------

  private def setupT3b(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 4)
      .selectExpr("id",
        "CAST(id / 15 AS INT) AS k",
        "CAST(id % 13 AS INT) AS v",
        "CAST(id % 4 AS BIGINT) AS freq",
        "CAST(CASE WHEN id < 50 THEN -1 ELSE 2 END AS BIGINT) AS fneg")
      .createOrReplaceTempView("t3b")

  compareSql("3b percentile FILTER groupBy positive freq",
    setupT3b,
    """SELECT k, percentile(v, 0.5, freq) FILTER (WHERE id >= 50)
       |FROM t3b GROUP BY k ORDER BY k""".stripMargin)

  compareSql("3b percentile FILTER groupBy negative freq on rejected rows",
    setupT3b,
    """SELECT k, percentile(v, 0.5, fneg) FILTER (WHERE id >= 50)
       |FROM t3b GROUP BY k ORDER BY k""".stripMargin)

  // ---------------------------------------------------------------------
  // Case 3c: percentile + frequency + FILTER edge cases
  // ---------------------------------------------------------------------

  private def setupT3d(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 4).selectExpr(
      "id",
      "CAST(id % 13 AS INT) AS v",
      "CAST(id % 4 AS BIGINT) AS freq",
      "CAST(CASE WHEN id >= 50 THEN -1 ELSE 2 END AS BIGINT) AS fnegacc",
      "CAST(CASE WHEN id % 7 = 0 THEN NULL ELSE id END AS INT) AS vnull",
      "CAST(CASE WHEN id % 7 = 0 THEN -1 ELSE 2 END AS BIGINT) AS fnegmix",
      "CASE WHEN id >= 15 THEN CAST(id AS STRING) ELSE 'bad' END AS s",
      "CASE WHEN id >= 15 THEN CAST(id AS STRING) ELSE 'bad' END AS fs"
    ).createOrReplaceTempView("t3d")

  // Constant frequency greater than 1 still goes through the frequency path.
  compareSql("3c percentile FILTER constant freq",
    setupT3d,
    """SELECT percentile(v, 0.5, CAST(2 AS BIGINT)) FILTER (WHERE id >= 50)
       |FROM t3d""".stripMargin)

  // Array of percentages returns an array result.
  compareSql("3c percentile FILTER array percentages",
    setupT3d,
    """SELECT percentile(v, array(0.0, 0.5, 1.0), freq) FILTER (WHERE id >= 50)
       |FROM t3d""".stripMargin)

  // Negative frequency on ACCEPTED rows with non-null values is invalid on
  // both engines.
  private val q3cNegFreq =
    "SELECT percentile(v, 0.5, fnegacc) FILTER (WHERE id >= 50) FROM t3d"
  compareSqlThrows("3c percentile FILTER negative freq on accepted rows",
    setupT3d,
    q3cNegFreq,
    { rc =>
      assert((rc.isInstanceOf[IllegalArgumentException] ||
          rc.isInstanceOf[SparkException]) &&
        Option(rc.getMessage).exists(_.toLowerCase.contains("negative")),
        s"CPU root cause is not a negative-frequency error for query:\n" +
          s"$q3cNegFreq\n  ${rc.getClass.getName}: ${rc.getMessage}")
    },
    { rc =>
      assert(rc.isInstanceOf[CudfException] &&
        Option(rc.getMessage).exists(_.toLowerCase.contains("negative")),
        s"GPU root cause is not a negative-frequency CudfException " +
          s"for query:\n$q3cNegFreq\n  ${rc.getClass.getName}: ${rc.getMessage}")
    },
    checkGpuPlan = assertGpuAggExpr(classOf[GpuPercentileWithFrequency],
      q3cNegFreq))

  // Negative frequency paired with a NULL value on accepted rows: the row is
  // skipped before its frequency is examined, so this must succeed.
  compareSql("3c percentile FILTER negative freq on accepted null values",
    setupT3d,
    """SELECT percentile(vnull, 0.5, fnegmix) FILTER (WHERE id >= 50)
       |FROM t3d""".stripMargin)

  // 'bad' strings only on rejected rows; ANSI casts must not see them.
  compareSql("3c percentile FILTER side-effecting child ansi on",
    setupT3d,
    """SELECT percentile(CAST(s AS INT), 0.5, freq) FILTER (WHERE id >= 15)
       |FROM t3d""".stripMargin,
    conf = ansiOn)

  compareSql("3c percentile FILTER side-effecting frequency ansi on",
    setupT3d,
    """SELECT percentile(v, 0.5, CAST(fs AS BIGINT)) FILTER (WHERE id >= 15)
       |FROM t3d""".stripMargin,
    conf = ansiOn)

  // Every row rejected -> null result.
  compareSql("3c percentile FILTER all rows rejected",
    setupT3d,
    "SELECT percentile(v, 0.5, freq) FILTER (WHERE id < 0) FROM t3d")

  // ---------------------------------------------------------------------
  // Case 4: collect_list / collect_set + FILTER with partitions left empty
  // by the filter (Spark 3.3 ignores nulls in both engines, so NULL values
  // in v are dropped consistently). sort_array runs on the GPU, keeping the
  // whole query on GPU even though collect buffers cross aggregate stages.
  // ---------------------------------------------------------------------

  private def setupT4(spark: SparkSession): Unit =
    spark.range(0, 20, 1, 4).selectExpr(
      "id",
      "CAST(id / 10 AS INT) AS k",
      "CASE WHEN id % 3 = 0 THEN CAST(NULL AS INT) ELSE id END AS v",
      "id >= 15 AS acc"
    ).createOrReplaceTempView("t4")

  // acc = id >= 15 leaves partitions 0-2 completely empty after FILTER; their
  // collect buffers must merge cleanly instead of producing null buffers that
  // crash the CPU merge in Collect.deserialize.
  compareSql("4 collect_list/collect_set FILTER reduction empty partitions",
    setupT4,
    """SELECT sort_array(collect_list(v) FILTER (WHERE acc)),
       |  sort_array(collect_set(v) FILTER (WHERE acc)) FROM t4""".stripMargin)

  compareSql("4 collect_list/collect_set FILTER groupBy empty groups",
    setupT4,
    """SELECT k,
       |  sort_array(collect_list(v) FILTER (WHERE acc)),
       |  sort_array(collect_set(v) FILTER (WHERE acc))
       |FROM t4 GROUP BY k ORDER BY k""".stripMargin)

  compareSql("4 collect_list/collect_set FILTER all rows rejected",
    setupT4,
    """SELECT collect_list(v) FILTER (WHERE id < 0),
       |  collect_set(v) FILTER (WHERE id < 0) FROM t4""".stripMargin)

  // GPU partial -> CPU final merge: the empty-partition collect buffers cross
  // the GPU->CPU transition, which is where the null-buffer NPE used to fire.
  private val collectPartialConf = new SparkConf()
    .set("spark.sql.shuffle.partitions", "4")
    .set("spark.rapids.sql.hashAgg.replaceMode", "partial")
    .set(RapidsConf.TEST_ALLOWED_NONGPU.key,
      "ObjectHashAggregateExec,ProjectExec,SortExec,ShuffleExchangeExec," +
      "HashPartitioning,RangePartitioning,AggregateExpression," +
      "AttributeReference,Alias,CollectList,CollectSet,SortArray,Literal")

  compareSql("4 collect_list/collect_set FILTER reduction partial mode",
    setupT4,
    """SELECT sort_array(collect_list(v) FILTER (WHERE acc)),
       |  sort_array(collect_set(v) FILTER (WHERE acc)) FROM t4""".stripMargin,
    conf = collectPartialConf)

  // ---------------------------------------------------------------------
  // Case 5: zero-overhead merge fast paths
  //
  // GpuFirst/GpuLast only need the packed-struct merge when upstream partial
  // buffers can carry an unset valueSet (FILTERed first/last, or reductions).
  // mayHaveUnsetValueSet is computed per aggregate stage by inspecting the
  // plan; these tests assert the flag on every GpuFirst/GpuLast in the
  // executed plan (Partial through Final, AQE on and off) and that results
  // still match the CPU.
  // ---------------------------------------------------------------------

  private val aqeOffConf = new SparkConf()
    .set("spark.sql.shuffle.partitions", "4")
    .set("spark.sql.adaptive.enabled", "false")

  private val aqeOnConf = new SparkConf()
    .set("spark.sql.shuffle.partitions", "4")
    .set("spark.sql.adaptive.enabled", "true")

  // range(0, 100, 1, 4): partition p holds ids [25p, 25p+25).
  // k = id / 25 keeps every group inside a single map partition, so each group
  // has exactly one partial buffer and first/last are deterministic.
  // v is NULL when id % 7 == 0; WHERE id >= 28 leaves partition 0 empty.
  // acc = id < 45 accepts part of group 1 and rejects groups 2-3 entirely.
  private def setupT5(spark: SparkSession): Unit =
    spark.range(0, 100, 1, 4).selectExpr(
      "id",
      "id / 25 AS k",
      "CASE WHEN id % 7 = 0 THEN CAST(NULL AS INT) ELSE id END AS v",
      "id % 10 AS d",
      "id < 45 AS acc"
    ).createOrReplaceTempView("t5")

  /**
   * All (mode, mayHaveUnsetValueSet) pairs of GpuFirst/GpuLast aggregate
   * functions in the executed plan, descending into AQE adaptive plans and
   * query stages.
   */
  private def firstLastMergeFlags(plan: SparkPlan): Seq[(AggregateMode, Boolean)] = {
    def nodes(node: SparkPlan): Seq[SparkPlan] = node match {
      case adaptive: AdaptiveSparkPlanExec => nodes(adaptive.executedPlan)
      case stage: QueryStageExec =>
        nodes(stage.plan) ++ stage.children.flatMap(nodes)
      case _ => node +: node.children.flatMap(nodes)
    }
    nodes(plan).collect { case e: GpuHashAggregateExec =>
      e.aggregateExpressions.flatMap { ae =>
        ae.origAggregateFunction match {
          case f: GpuFirst => Some((ae.mode, f.mayHaveUnsetValueSet))
          case l: GpuLast => Some((ae.mode, l.mayHaveUnsetValueSet))
          case _ => None
        }
      }
    }.flatten
  }

  /**
   * Runs `query` on GPU and CPU; asserts every GpuFirst/GpuLast in the GPU
   * plan carries `expectedFlag` as mayHaveUnsetValueSet in both the Partial
   * and Final stages, and that both engines return identical results.
   */
  private def compareSqlFirstLastFlag(testName: String,
      setup: SparkSession => Unit,
      query: String,
      expectedFlag: Boolean,
      conf: SparkConf,
      sort: Boolean = true): Unit = {
    test(testName) {
      val (gpuRows, gpuPlan) = withGpuSparkSession({ spark =>
        setup(spark)
        val df = spark.sql(query)
        val rows = df.collect()
        (rows, df.queryExecution.executedPlan)
      }, conf)
      val flags = firstLastMergeFlags(gpuPlan)
      assert(flags.nonEmpty,
        s"GPU plan has no GpuFirst/GpuLast for query:\n$query\n$gpuPlan")
      val modes = flags.map(_._1).toSet
      assert(modes.contains(Partial) && modes.contains(Final),
        s"expected Partial and Final aggregate stages, found $modes " +
          s"for query:\n$query\n$gpuPlan")
      val mismatched = flags.filter(_._2 != expectedFlag)
      assert(mismatched.isEmpty,
        s"GpuFirst/GpuLast with mayHaveUnsetValueSet=${!expectedFlag} in modes " +
          s"${mismatched.map(_._1).mkString(", ")} (expected $expectedFlag) " +
          s"for query:\n$query\n$gpuPlan")
      val (cpuRows, _) = collectSql(conf, setup, query, useGpu = false)
      compareResults(sort, 0.0, cpuRows, gpuRows)
    }
  }

  // Unfiltered grouped first/last: every partial buffer has valueSet=true, so
  // the cheap primitive merge suffices. first(v) of group 1 is NULL (id 28 has
  // v NULL) and must still win the merge, which the INCLUDE-nulls merge does.
  compareSqlFirstLastFlag("5a unfiltered groupBy first/last fast merge aqe off",
    setupT5,
    """SELECT k, first(v), last(v) FROM t5
       |WHERE id >= 28 GROUP BY k ORDER BY k""".stripMargin,
    expectedFlag = false,
    conf = aqeOffConf)

  compareSqlFirstLastFlag("5a unfiltered groupBy first/last fast merge aqe on",
    setupT5,
    """SELECT k, first(v), last(v) FROM t5
       |WHERE id >= 28 GROUP BY k ORDER BY k""".stripMargin,
    expectedFlag = false,
    conf = aqeOnConf)

  // Filtered grouped first/last: groups 2-3 have every row rejected, so their
  // partial buffers carry valueSet=false and the packed merge is required.
  compareSqlFirstLastFlag("5b filtered groupBy first/last packed merge aqe off",
    setupT5,
    """SELECT k, first(v) FILTER (WHERE acc), last(v) FILTER (WHERE acc)
       |FROM t5 WHERE id >= 28 GROUP BY k ORDER BY k""".stripMargin,
    expectedFlag = true,
    conf = aqeOffConf)

  compareSqlFirstLastFlag("5b filtered groupBy first/last packed merge aqe on",
    setupT5,
    """SELECT k, first(v) FILTER (WHERE acc), last(v) FILTER (WHERE acc)
       |FROM t5 WHERE id >= 28 GROUP BY k ORDER BY k""".stripMargin,
    expectedFlag = true,
    conf = aqeOnConf)

  // count(DISTINCT) adds extra aggregate stages; the filtered first/last must
  // keep the packed merge through every merge stage.
  compareSqlFirstLastFlag("5c distinct + filtered groupBy first/last packed merge",
    setupT5,
    """SELECT k, count(DISTINCT d), first(v) FILTER (WHERE acc)
       |FROM t5 WHERE id >= 28 GROUP BY k ORDER BY k""".stripMargin,
    expectedFlag = true,
    conf = aqeOffConf)

  // Unfiltered global reduction: partial buffers are single-row per partition,
  // but the merge input is not provably all-set, so the packed merge stays.
  // first/last are order-dependent, so results are checked against the set of
  // values any valid partition merge could produce.
  test("5d unfiltered reduction first/last keeps packed merge") {
    val query = "SELECT first(id), last(id) FROM rng4 WHERE id >= 10"
    val (cpuRows, _) = collectSql(fourPartitions, setupRange4, query, useGpu = false)
    val (gpuRows, gpuPlan) = withGpuSparkSession({ spark =>
      setupRange4(spark)
      val df = spark.sql(query)
      val rows = df.collect()
      (rows, df.queryExecution.executedPlan)
    }, fourPartitions)
    val flags = firstLastMergeFlags(gpuPlan)
    assert(flags.nonEmpty,
      s"GPU plan has no GpuFirst/GpuLast for query:\n$query\n$gpuPlan")
    assert(flags.forall(_._2),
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

  // Direct unit test of GpuDecimalSumIsOverflow: the merge overflow flag is
  // isNull(sum) && !isEmpty, and the whole expression is skipped when the sum
  // column has no nulls.
  test("5e GpuDecimalSumIsOverflow") {
    val sumRef = GpuBoundReference(0, LongType, nullable = true)(
      NamedExpression.newExprId, "sum")
    val emptyRef = GpuBoundReference(1, BooleanType, nullable = false)(
      NamedExpression.newExprId, "isEmpty")

    // Fast path: sum has no nulls -> all false. isEmpty references column 1,
    // which is absent from the batch, so evaluating it would throw.
    withResource(GpuColumnVector.from(ColumnVector.fromLongs(1L, 2L, 3L), LongType)) {
      sumCv =>
        val batch = new ColumnarBatch(Array(sumCv), 3)
        withResource(GpuColumnVector.from(
          ColumnVector.fromBooleans(false, false, false), BooleanType)) { expected =>
          checkEvaluation(GpuDecimalSumIsOverflow(sumRef, emptyRef), expected, batch)
        }
    }

    // Slow path: a null sum is overflow only when isEmpty is false.
    withResource(GpuColumnVector.from(
      ColumnVector.fromBoxedLongs(1L, null, 3L, null), LongType)) { sumCv =>
      withResource(GpuColumnVector.from(
        ColumnVector.fromBoxedBooleans(false, true, false, false), BooleanType)) { emptyCv =>
        val batch = new ColumnarBatch(Array(sumCv, emptyCv), 4)
        withResource(GpuColumnVector.from(
          ColumnVector.fromBooleans(false, false, false, true), BooleanType)) { expected =>
          checkEvaluation(GpuDecimalSumIsOverflow(sumRef, emptyRef), expected, batch)
        }
      }
    }

    // Empty batch produces an empty result.
    withResource(GpuColumnVector.from(ColumnVector.fromLongs(), LongType)) { sumCv =>
      withResource(GpuColumnVector.from(ColumnVector.fromBooleans(), BooleanType)) {
        emptyCv =>
          val batch = new ColumnarBatch(Array(sumCv, emptyCv), 0)
          withResource(GpuColumnVector.from(ColumnVector.fromBooleans(), BooleanType)) {
            expected =>
              checkEvaluation(GpuDecimalSumIsOverflow(sumRef, emptyRef), expected, batch)
          }
      }
    }
  }
}
