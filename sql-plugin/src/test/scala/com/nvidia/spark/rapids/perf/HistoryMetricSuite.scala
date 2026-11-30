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

import java.time.Duration

import scala.collection.JavaConverters._

import com.nvidia.spark.history.{DimensionSpec, DimMatch, DimValue, Reading, Result, Retention,
  Status}
import org.scalatest.funsuite.AnyFunSuite

/** The catalog the plugin builds from its metric families. */
class HistoryMetricSuite extends AnyFunSuite {

  private def family(familyId: Int, familyName: String, familyVersion: Int = 1): HistoryMetric =
    new HistoryMetric {
      override val id: Int = familyId
      override val name: String = familyName
      override val version: Int = familyVersion
      override val dimensions: Seq[DimensionSpec] =
        Seq(new DimensionSpec("table", DimValue.Kind.STRING))
      override val retention: Retention = new Retention(Duration.ofDays(7), Duration.ofDays(14))
    }

  test("the catalog has one live entry per family, whatever its versions") {
    val catalog = HistoryMetric.catalogOf(
      Seq(family(9, "b.second"), family(3, "a.first", 1), family(3, "a.first", 2)))

    assert(catalog.entries().size == 2)
    assert(catalog.find(3).get.name == "a.first")
    assert(!catalog.find(3).get.retired())
  }

  test("two families may not share an id or a name") {
    intercept[IllegalArgumentException] {
      HistoryMetric.catalogOf(Seq(family(1, "a.metric"), family(1, "b.metric")))
    }
    intercept[IllegalArgumentException] {
      HistoryMetric.catalogOf(Seq(family(1, "a.metric"), family(2, "a.metric")))
    }
  }

  /** A family keyed by a table and a number of read columns: a key may have several parts. */
  private object TwoDimensional extends HistoryMetric {
    override val id: Int = 7
    override val name: String = "test.two_dimensions"
    override val version: Int = 1
    override val dimensions: Seq[DimensionSpec] = Seq(
      new DimensionSpec("table", DimValue.Kind.STRING),
      new DimensionSpec("columns", DimValue.Kind.LONG))
    override val retention: Retention = new Retention(Duration.ofDays(7), Duration.ofDays(14))
  }

  private val policy = HistoryPolicy(Duration.ofSeconds(1), Duration.ofSeconds(1))

  private def key(table: String, columns: Long): Map[String, DimValue] =
    Map("table" -> DimValue.of(table), "columns" -> DimValue.of(columns))

  private def is(value: DimValue): DimMatch = DimMatch.equalTo(value)

  private def oneOf(values: Long*): DimMatch = DimMatch.in(values.map(v => DimValue.of(v)).asJava)

  /** A history with two readings: (t, 3) = 4.0 and (t, 5) = 2.0, the second one newer. */
  private def withTwoReadings(now: Long): (FakeMetricStore, MetricHistory) = {
    val store = new FakeMetricStore
    val history = new MetricHistory(TwoDimensional, () => store)
    assert(history.declare(policy))
    history.record(key("t", 3L), 4.0, now - 2000, policy)
    history.record(key("t", 5L), 2.0, now - 1000, policy)
    assert(store.stored.size == 2)
    (store, history)
  }

  /** The value and the `columns` label of each reading of a one-query lookup. */
  private def found(
      results: Option[IndexedSeq[IndexedSeq[Reading]]]): Option[Seq[(Double, Option[Long])]] =
    results.map(_.head.map(r => r.value() -> Option(r.dims().get("columns")).map(_.longValue())))

  test("one lookup returns the newest matching readings, labelled with their listed dimensions") {
    val now = System.currentTimeMillis()
    val (store, history) = withTwoReadings(now)
    val listed = Map("table" -> is(DimValue.of("t")), "columns" -> oneOf(3L, 4L, 5L))
    // Both readings, newest first, each with the columns it was recorded with.
    assert(found(history.lookup(Seq(listed), 10, now, policy))
      .contains(Seq(2.0 -> Some(5L), 4.0 -> Some(3L))))
    assert(store.lookupCalls.size == 1, "one request")
    assert(store.lookupCalls.head._1.limit() == 10)
    // A dimension matched with one value is not a label; the limit keeps the newest.
    val exact = Map("table" -> is(DimValue.of("t")), "columns" -> is(DimValue.of(3L)))
    assert(found(history.lookup(Seq(exact), 10, now, policy)).contains(Seq(4.0 -> None)))
    assert(found(history.lookup(Seq(listed), 1, now, policy)).contains(Seq(2.0 -> Some(5L))))
    // A dimension left out is a label too.
    val byTable = Map("table" -> is(DimValue.of("t")))
    assert(found(history.lookup(Seq(byTable), 10, now, policy))
      .contains(Seq(2.0 -> Some(5L), 4.0 -> Some(3L))))
    // No reading is an answer, not a failure.
    assert(history.lookup(Seq(Map("table" -> is(DimValue.of("u")))), 10, now, policy)
      .contains(Vector(Vector())))
    // A batch answers each query, in order, in one call.
    val calls = store.lookupCalls.size
    assert(history.lookup(Seq(exact, byTable), 10, now, policy).map(_.map(_.map(_.value())))
      .contains(Vector(Vector(4.0), Vector(2.0, 4.0))))
    assert(store.lookupCalls.size == calls + 2)
    assert(history.reportedReasons.isEmpty)
  }

  test("a reading that is not a usable ratio is dropped") {
    val now = System.currentTimeMillis()
    val (store, history) = withTwoReadings(now)
    val none = java.util.Collections.emptyMap[String, DimValue]()
    store.lookupRaw = Some(java.util.Collections.singletonList(Result.ok(java.util.Arrays.asList(
      Reading.of(-1.0, now, none), Reading.of(0.0, now, none), Reading.of(3.0, now - 1, none)))))
    assert(history.lookup(Seq(Map("table" -> is(DimValue.of("t")))), 10, now, policy)
      .map(_.head.map(_.value())).contains(Vector(3.0)))
  }

  test("an error status, a malformed response or a store without lookup gives no answer") {
    val now = System.currentTimeMillis()
    val byTable = Map("table" -> is(DimValue.of("t")))
    val unavailable = Status.of(Status.Code.UNAVAILABLE, "lookup is not supported")
    val cases: Seq[(String, FakeMetricStore => Unit)] = Seq(
      "lookup-DENIED" -> { s: FakeMetricStore =>
        s.lookupError = Some(Status.of(Status.Code.DENIED, "injected")) },
      "lookup-UNAVAILABLE" -> { s: FakeMetricStore =>
        s.lookupRaw = Some(java.util.Collections.singletonList(
          Result.error[java.util.List[Reading]](unavailable))) },
      "lookup-malformed" -> { s: FakeMetricStore =>
        s.lookupRaw = Some(java.util.Collections.emptyList[Result[java.util.List[Reading]]]()) },
      // OK, but with no list of readings.
      "lookup-malformed" -> { s: FakeMetricStore =>
        s.lookupRaw = Some(java.util.Collections.singletonList(
          Result.ok[java.util.List[Reading]](null))) })
    cases.foreach { case (reason, breakStore) =>
      val (store, history) = withTwoReadings(now)
      breakStore(store)
      assert(history.lookup(Seq(byTable), 10, now, policy).isEmpty, reason)
      assert(history.reportedReasons == Set(reason))
    }
  }

  test("a key that is not the family's dimensions in name and kind is not tracked") {
    val store = new FakeMetricStore
    val history = new MetricHistory(TwoDimensional, () => store)
    val now = System.currentTimeMillis()
    assert(history.declare(policy))
    history.record(Map("table" -> DimValue.of("t")), 4.0, now, policy)
    history.record(Map("table" -> DimValue.of(1L), "columns" -> DimValue.of(3L)), 4.0, now, policy)
    // A lookup may name fewer dimensions, but each one in its declared kind.
    assert(history.lookup(Seq(Map("table" -> is(DimValue.of(1L)))), 10, now, policy).isEmpty)
    assert(store.offered.isEmpty && store.lookupCalls.isEmpty)
    assert(history.reportedReasons == Set("key-mismatch"))
  }

  test("the registered heuristics form a valid catalog") {
    // Building it throws if two registered families clash on an id or a name.
    assert(!HistoryHeuristics.catalog.entries().isEmpty)
  }
}
