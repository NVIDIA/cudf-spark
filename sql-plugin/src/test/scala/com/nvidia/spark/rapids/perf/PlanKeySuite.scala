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

package com.nvidia.spark.rapids.perf

import java.lang.management.ManagementFactory

import scala.util.Try

import org.apache.hadoop.fs.Path
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Add, Attribute, AttributeReference, Cast,
  Contains, DynamicPruningExpression, EndsWith, EqualTo, Expression, ExprId, GreaterThan, In, InSet,
  IsNotNull, Literal, Not, ScalaUDF, StartsWith, Upper}
import org.apache.spark.sql.execution.{BaseSubqueryExec, InSubqueryExec, LeafExecNode,
  ScalarSubquery, SparkPlan, SubqueryExec}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.sources
import org.apache.spark.sql.types.{BooleanType, DataType, DateType, DecimalType, IntegerType,
  LongType, StringType, StructField, StructType}

/** A leaf node with the given output, built the same way on every Spark version. */
private case class Leaf(output: Seq[Attribute]) extends LeafExecNode {
  override protected def doExecute(): RDD[InternalRow] = throw new UnsupportedOperationException
}

/** A scalar subquery's plan that returns `rows`, one int column each. */
private case class Collected(rows: Seq[InternalRow]) extends BaseSubqueryExec with LeafExecNode {
  override val output: Seq[Attribute] = Seq(AttributeReference("v", IntegerType)())
  override def name: String = "scalar"
  override def child: SparkPlan = Leaf(output)
  override def executeCollect(): Array[InternalRow] = rows.toArray
  override protected def doExecute(): RDD[InternalRow] = throw new UnsupportedOperationException
}

/** The plan key of a file scan. */
class PlanKeySuite extends AnyFunSuite {

  /** The lineitem scan of the NDS-H runs: read columns, one date filter and not-null checks. */
  private val lineitem = StructType(Seq(
    StructField("l_orderkey", LongType),
    StructField("l_discount", DecimalType(11, 2)),
    StructField("l_extendedprice", DecimalType(11, 2)),
    StructField("l_shipdate", DateType)))

  private val roots = Seq(new Path("hdfs://namenode:8020/data/ndsh/lineitem"))

  /** Fresh attributes every time, as Spark creates them in every run and session. */
  private def shipdate = AttributeReference("l_shipdate", DateType)()
  private def orderkey = AttributeReference("l_orderkey", LongType)()
  private def part = AttributeReference("p", IntegerType)()

  /** A cast of `part`, built in legacy or ANSI mode: Spark 4 makes ANSI the default. */
  private def castOf(to: DataType, zone: Option[String], ansi: Boolean = false): Expression = {
    val conf = new SQLConf
    conf.setConf(SQLConf.ANSI_ENABLED, ansi)
    SQLConf.withExistingConf(conf)(Cast(part, to, zone))
  }

  private def maybeKey(
      pushed: Seq[sources.Filter],
      indexFilters: Seq[Expression] = Nil,
      schema: StructType = lineitem): Option[PlanKey] =
    PlanKey.forFileScan(None, roots, schema, indexFilters, pushed)

  private def keyOf(
      pushed: Seq[sources.Filter],
      indexFilters: Seq[Expression] = Nil,
      schema: StructType = lineitem): PlanKey =
    maybeKey(pushed, indexFilters, schema).get

  /** The filters Spark pushes for `l_shipdate > day`, as java.sql.Date or LocalDate values. */
  private def lineitemKey(day: Any): PlanKey = keyOf(Seq(
    sources.GreaterThan("l_shipdate", day),
    sources.IsNotNull("l_orderkey"),
    sources.IsNotNull("l_shipdate")))

  test("the lineitem key is pinned, and another day changes only the literals") {
    val key = lineitemKey(java.sql.Date.valueOf("1996-12-31"))
    assert(key.planHex == "9cab8e34b57feda3" && key.literalsHex == "16b4457ff7afacbf", key)
    assert(key.source == "lineitem" && key.literalsText == "1996-12-31")
    assert(key == lineitemKey(java.sql.Date.valueOf("1996-12-31")), "deterministic")
    val other = lineitemKey(java.sql.Date.valueOf("1996-06-30"))
    assert(other.plan == key.plan && other.literals != key.literals)
    assert(other.literalsText == "1996-06-30")
  }

  test("every data source filter class is keyed, each with its own plan") {
    val all = Seq[sources.Filter](
      sources.EqualTo("a", 1),
      sources.EqualNullSafe("a", 1),
      sources.GreaterThan("a", 1),
      sources.GreaterThanOrEqual("a", 1),
      sources.LessThan("a", 1),
      sources.LessThanOrEqual("a", 1),
      sources.In("a", Array[Any](1, 2)),
      sources.IsNull("a"),
      sources.IsNotNull("a"),
      sources.And(sources.IsNull("a"), sources.IsNull("b")),
      sources.Or(sources.IsNull("a"), sources.IsNull("b")),
      sources.Not(sources.IsNull("a")),
      sources.StringStartsWith("a", "x"),
      sources.StringEndsWith("a", "x"),
      sources.StringContains("a", "x"),
      sources.AlwaysTrue,
      sources.AlwaysFalse)
    val keys = all.map(f => keyOf(Seq(f)))
    assert(keys.map(_.plan).distinct.size == all.size)
    assert(keyOf(Seq(sources.EqualTo("a", 1))).plan != keyOf(Seq(sources.EqualTo("b", 1))).plan,
      "the column")
    assert(keyOf(Seq(sources.And(sources.IsNull("a"), sources.IsNull("b")))).plan !=
      keyOf(Seq(sources.Or(sources.IsNull("a"), sources.IsNull("b")))).plan)
    assert(keyOf(Seq(sources.StringStartsWith("a", "x"))).literals !=
      keyOf(Seq(sources.StringStartsWith("a", "y"))).literals)
    assert(keys.filter(_.literals == PlanKey.NONE).size == 7, "no values: null checks, and/or/not")
  }

  test("pinned keys of more filter kinds") {
    // A changed pin means the history recorded under the old key no longer matches.
    val pins = Seq(
      "in list" -> keyOf(Seq(sources.In("l_orderkey", Array[Any](1L, 2L)))),
      "string" -> keyOf(Seq(sources.Or(sources.StringStartsWith("name", "a"),
        sources.Not(sources.IsNotNull("name"))))),
      "decimal" -> keyOf(Seq(sources.EqualTo("l_discount", new java.math.BigDecimal("0.05")))),
      "cast partition" -> keyOf(Nil,
        Seq(EqualTo(castOf(StringType, Some("UTC")), Literal("7")))))
    val got = pins.map { case (kind, key) => kind -> s"${key.planHex}/${key.literalsHex}" }
    assert(got == Seq(
      "in list" -> "be8c7144e132d3cc/b7e90583f805395b",
      "string" -> "a266f57fc2171f77/dce427a57a6d3756",
      "decimal" -> "7cec6373eb773366/3ade9d91705153c9",
      "cast partition" -> "8af90b0f9e0d14bd/7ff8753a0f8324c1"), got)
  }

  test("a value is keyed in Spark's internal form, without its Java class or type") {
    def literals(v: Any): Long = keyOf(Seq(sources.EqualTo("a", v))).literals
    assert(Seq[Any](1, 1L, 1.toShort, 1.toByte).map(literals).distinct.size == 1,
      "the column's type is in the plan")
    assert(literals(1) != literals("1") && literals(1) != literals(true) &&
      literals(1) != literals(1.0))
    assert(literals(null) != literals(0))
    assert(literals(new java.math.BigDecimal("1.0")) !=
      literals(new java.math.BigDecimal("1.00")), "scale")
    assert(literals(java.sql.Date.valueOf("2026-01-01")) ==
      literals(java.time.LocalDate.parse("2026-01-01")), "java8API on or off")
    assert(literals(java.sql.Date.valueOf("2026-01-01")) !=
      literals(java.sql.Date.valueOf("2026-01-02")))
    val instant = java.time.Instant.parse("2026-01-01T10:00:00.123456Z")
    assert(literals(java.sql.Timestamp.from(instant)) == literals(instant), "java8API on or off")
    assert(lineitemKey(java.sql.Date.valueOf("1996-12-31")) ==
      lineitemKey(java.time.LocalDate.parse("1996-12-31")))
  }

  test("a value the key does not handle means no key") {
    assert(maybeKey(Seq(sources.IsNotNull("a"), sources.EqualTo("a", Seq(1)))).isEmpty)
    assert(maybeKey(Seq(sources.In("a", Array[Any](1, new Object)))).isEmpty)
  }

  test("filter order and IN value order do not change the key; values stay with columns") {
    val x1 = sources.EqualTo("x", 1L)
    val y2 = sources.EqualTo("y", 2L)
    val xy = keyOf(Seq(x1, y2))
    assert(xy == keyOf(Seq(y2, x1)))
    assert(xy == keyOf(Seq(y2, x1, x1)), "a repeated filter")
    val swapped = keyOf(Seq(sources.EqualTo("x", 2L), sources.EqualTo("y", 1L)))
    assert(swapped.plan == xy.plan && swapped.literals != xy.literals)

    def in(values: Any*): PlanKey = keyOf(Seq(sources.In("a", values.toArray)))
    assert(in(3L, 1L, 2L) == in(1L, 2L, 3L))
    assert(in(3L, 1L, 2L) == in(1L, 2L, 3L, 3L), "a repeated value")
    assert(in(1L, 2L).plan == in(1L, 2L, 3L).plan && in(1L, 2L) != in(1L, 2L, 3L))

    val columns = lineitem.fields
    assert(keyOf(Nil, schema = StructType(columns.reverse)) == keyOf(Nil), "column order")
    assert(keyOf(Nil, schema = StructType(columns.drop(1))).plan != keyOf(Nil).plan)
  }

  test("an index filter literal is keyed by value, a column by type, a cast by type and zone") {
    def partKey(filter: Expression): PlanKey = keyOf(Nil, Seq(filter))
    val int1 = partKey(EqualTo(part, Literal(1)))
    assert(int1.plan == partKey(EqualTo(part, Literal(2))).plan)
    assert(int1.literals != partKey(EqualTo(part, Literal(2))).literals)
    assert(int1.literals == partKey(EqualTo(part, Literal(1L))).literals, "no type: 1 is 1L")
    assert(int1.literals != partKey(EqualTo(part, Literal("1"))).literals, "1 vs \"1\"")
    assert(int1.plan != partKey(EqualTo(AttributeReference("p", LongType)(), Literal(1))).plan,
      "the column type")

    def cast(to: DataType, zone: Option[String], ansi: Boolean = false): PlanKey =
      partKey(EqualTo(castOf(to, zone, ansi), Literal("7")))
    assert(cast(StringType, Some("UTC")) == cast(StringType, Some("UTC")))
    assert(cast(StringType, Some("UTC")).plan != cast(StringType, Some("Asia/Tokyo")).plan)
    assert(cast(StringType, Some("UTC")).plan != cast(LongType, Some("UTC")).plan)
    assert(cast(StringType, Some("UTC")).plan != cast(StringType, Some("UTC"), ansi = true).plan,
      "the mode")

    assert(partKey(In(part, Seq(Literal(3), Literal(1)))) ==
      partKey(In(part, Seq(Literal(1), Literal(3)))))
    assert(partKey(InSet(part, Set[Any](3, 1))) == partKey(In(part, Seq(Literal(1), Literal(3)))),
      "a set is a list")
    assert(partKey(InSet(part, Set[Any](3, 1))) != partKey(InSet(part, Set[Any](3, 2))))
  }

  test("a string match on a partition column is keyed, as Spark rewrites LIKE 'x%' to it") {
    val dt = AttributeReference("dt", StringType)()
    val june = keyOf(Nil, Seq(StartsWith(dt, Literal("2024-06"))))
    val july = keyOf(Nil, Seq(StartsWith(dt, Literal("2024-07"))))
    assert(june.plan == july.plan && june.literals != july.literals)
    assert(june.plan != keyOf(Nil, Seq(EndsWith(dt, Literal("2024-06")))).plan)
    assert(june.plan != keyOf(Nil, Seq(Contains(dt, Literal("2024-06")))).plan)
  }

  test("every kind of value Spark pushes is keyed") {
    val values = Seq[Any](true, 1.toByte, 1.toShort, 1, 1L, 1.5f, 1.5, "s",
      Array[Byte](1, 2), new java.math.BigDecimal("12345678901234567890.5"),
      java.sql.Date.valueOf("2026-01-01"), java.time.LocalDate.parse("2026-01-01"),
      java.sql.Timestamp.valueOf("2026-01-01 10:00:00"), java.time.Instant.EPOCH,
      java.time.Duration.ofSeconds(5), java.time.Period.ofMonths(2))
    for (v <- values) {
      assert(maybeKey(Seq(sources.EqualTo("a", v))).isDefined, v.getClass)
      assert(maybeKey(Seq(sources.In("a", Array[Any](v, null)))).isDefined, v.getClass)
    }
    // TIMESTAMP_NTZ: Spark 3.3's Literal takes it only in Spark's own tests (Utils.isTesting).
    val ntz = java.time.LocalDateTime.parse("2026-01-01T10:00:00")
    assert(maybeKey(Seq(sources.EqualTo("a", ntz))).isDefined == Try(Literal(ntz)).isSuccess)
  }

  test("an index filter the key does not handle means no key") {
    val udf = ScalaUDF((x: Int) => x > 1, BooleanType, Seq(part), udfName = Some("gt1"))
    val name = AttributeReference("name", StringType)()
    for (f <- Seq(udf, Not(udf), GreaterThan(Add(part, Literal(1)), Literal(5)),
        In(part, Seq(Literal(1), part)),
        EqualTo(Upper(name), Literal("X")))) {
      assert(maybeKey(Seq(sources.IsNotNull("a")), Seq(IsNotNull(part), f)).isEmpty, f)
    }
  }

  test("data filters the file index uses are keyed with the same allowlist") {
    // What a caller passes for an index that may use data filters, Delta's for one.
    val withData = keyOf(Nil, Seq(GreaterThan(orderkey, Literal(5L))))
    assert(withData != keyOf(Nil))
    assert(withData.plan == keyOf(Nil, Seq(GreaterThan(orderkey, Literal(6L)))).plan)
    assert(maybeKey(Nil, Seq(EqualTo(Upper(AttributeReference("s", StringType)()),
      Literal("X")))).isEmpty, "a data filter off the list")
  }

  /** A dynamic pruning filter; `keys` is what its broadcast produced, if it has run. */
  private def pruning(keys: Option[Array[Any]], id: Long): Expression =
    DynamicPruningExpression(InSubqueryExec(child = shipdate,
      plan = SubqueryExec("dynamicpruning", Leaf(Nil)), exprId = ExprId(id),
      result = keys.orNull))

  test("a dynamic pruning key set goes into the literals, in any order") {
    val first = keyOf(Nil, Seq(pruning(Some(Array[Any](3, 1, 2)), 7L)))
    assert(first == keyOf(Nil, Seq(pruning(Some(Array[Any](2, 3, 1)), 99L))),
      "neither the order of the keys nor the subquery id matters")
    assert(first != keyOf(Nil, Seq(pruning(Some(Array[Any](1, 2)), 7L))))
    assert(first.literalsText == "3,1,2")
    assert(maybeKey(Nil, Seq(pruning(None, 1L))).isEmpty, "a set not known yet")
    assert(keyOf(Nil, Seq(DynamicPruningExpression(Literal.TrueLiteral))).plan != first.plan,
      "a pruning filter Spark dropped")
  }

  /** `part > (scalar subquery)`; `rows` is what the subquery returned, if it has run. */
  private def overScalar(rows: Option[Seq[InternalRow]]): Expression = {
    val s = ScalarSubquery(Collected(rows.getOrElse(Nil)), ExprId(1))
    rows.foreach(_ => s.updateResult())
    GreaterThan(part, s)
  }

  test("a scalar subquery goes into the literals by its value, null included") {
    val five = keyOf(Nil, Seq(overScalar(Some(Seq(InternalRow(5))))))
    val six = keyOf(Nil, Seq(overScalar(Some(Seq(InternalRow(6))))))
    val none = keyOf(Nil, Seq(overScalar(Some(Nil))))
    assert(five.plan == six.plan && five.literals != six.literals)
    assert(none.plan == five.plan && none.literals != five.literals, "no row gives null")
    assert(maybeKey(Nil, Seq(overScalar(None))).isEmpty, "a subquery that has not run")
  }

  test("no literals gives NONE, and a scan with neither a name nor roots has no key") {
    assert(keyOf(Seq(sources.IsNotNull("l_orderkey"))).literals == PlanKey.NONE)
    assert(PlanKey.forFileScan(None, Nil, lineitem, Nil, Nil).isEmpty)
    assert(keyOf(Seq(sources.IsNotNull("l_orderkey"))).literalsText == "-")
  }

  test("a table name or the set of normalized roots identifies the scan") {
    def key(table: Option[String], paths: String*): PlanKey =
      PlanKey.forFileScan(table, paths.map(new Path(_)), lineitem, Nil, Nil).get
    val (a, b) = ("hdfs://nn:8020/data/a", "hdfs://nn:8020/data/b")
    val byPath = key(None, a, b)
    assert(key(Some("db.t"), a) == key(Some("db.t"), b) && key(Some("db.t"), a) != key(None, a))
    assert(key(None, "hdfs://user@nn:8020/data/a/", b) == byPath, "user info, trailing /")
    assert(key(None, b, a, b) == byPath, "order of the roots, a repeated root")
    assert(key(None, a, "hdfs://nn:8020/data/c") != byPath)
  }

  test("the text is readable, capped and only built when asked for") {
    val many = keyOf(Seq(sources.In("l_orderkey", (1 to 5000).map(i => i.toLong: Any).toArray),
      sources.GreaterThan("l_shipdate", java.sql.Date.valueOf("1996-12-31"))),
      Seq(pruning(Some(Array[Any](1)), 1L)))
    assert(many.literalsText.length <= 103 && many.literalsText.endsWith("..."))
    assert(many.text.length < 1200 && many.text.startsWith("lineitem columns=["), many.text)
    assert(many.text.contains("GreaterThan(l_shipdate,?)"), many.text)
    assert(!many.text.contains("#"), many.text)
    var built = false
    new PlanKey(1L, 2L, "s", _ => { built = true; "" })
    assert(!built)
  }

  test("distinct keys do not collide over a few thousand generated ones") {
    val keys = (0 until 4000).map(i => keyOf(Seq(sources.EqualTo(s"c$i", i * 7L))))
    assert(keys.map(_.plan).distinct.size == keys.size)
    assert(keys.map(_.literals).distinct.size == keys.size)
  }

  test("timing: a scan of 2,000 filters and an IN list of 5,000 values") {
    val bean = ManagementFactory.getThreadMXBean.asInstanceOf[com.sun.management.ThreadMXBean]
    def measured(name: String)(body: => Any): Unit = {
      val bytes = bean.getThreadAllocatedBytes(Thread.currentThread.getId)
      val start = System.nanoTime()
      body
      val ms = (System.nanoTime() - start) / 1e6
      val kib = (bean.getThreadAllocatedBytes(Thread.currentThread.getId) - bytes) / 1024
      info(f"$name: $ms%.2f ms, $kib KiB allocated")
    }
    val filters = (0 until 2000).map(i => sources.EqualTo(s"c$i", i.toLong): sources.Filter) :+
      sources.In("l_orderkey", (0 until 5000).map(i => i.toLong: Any).toArray)
    measured("scan key, first call")(keyOf(filters))
    measured("scan key, second call")(keyOf(filters))
  }
}
