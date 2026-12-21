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
import java.util.{Collections, List => JList}
import java.util.concurrent.ConcurrentHashMap

import scala.collection.JavaConverters._

import com.nvidia.spark.history.{DimMatch, DimValue, MetricQuery, MetricStore, Observation,
  Reading, Result, SchemaStatus, Status}
import com.nvidia.spark.rapids.HistoryMetricsManager
import org.slf4j.LoggerFactory

/**
 * Time budgets for store calls.
 *
 * @param planningTimeout budget for one lookup on the planning path
 * @param declareTimeout budget for each family's one declaration per store
 */
case class HistoryPolicy(planningTimeout: Duration, declareTimeout: Duration)

/**
 * One metric family over the installed `MetricStore`: declare, record, look up readings.
 * Never manages the provider.
 *
 * Every failure abstains (caller keeps its static decision) and is logged once per JVM per
 * reason.
 */
final class MetricHistory(val family: HistoryMetric, store: () => MetricStore) {

  private val log = LoggerFactory.getLogger(classOf[MetricHistory])

  /** Last store declared in, and whether it accepted. */
  private case class Declaration(in: MetricStore, accepted: Boolean)

  @volatile private var declaration: Declaration = Declaration(null, accepted = false)

  private val reported = ConcurrentHashMap.newKeySet[String]()

  /** Declares once per store; recording requires a declaration in this process. */
  def declare(policy: HistoryPolicy): Boolean = declaredIn(store(), policy)

  /**
   * One call to the store for a batch of queries: for each, the newest readings, at most
   * `limit`, within `maxAge` whose dimensions match it (a dimension it leaves out matches any
   * value). None if the lookup could not be made (untrackable match, not declared, error); else
   * each query's usable readings, newest first, in the order of `where`.
   */
  def lookup(
      where: => Seq[Map[String, DimMatch]],
      limit: Int,
      nowMs: Long,
      policy: HistoryPolicy,
      maxAge: Option[Duration] = None): Option[IndexedSeq[IndexedSeq[Reading]]] = {
    checkedMatches(where).flatMap { matches =>
      val current = store()
      if (!declaredIn(current, policy)) {
        None
      } else {
        try {
          val ageMs = math.min(
            maxAge.getOrElse(family.retention.planningMaxAge()).toMillis,
            family.retention.storageRetention().toMillis)
          val queries = matches.map { m =>
            MetricQuery.builder(family.metric)
              .where(m.asJava)
              .window(nowMs - ageMs, nowMs + 1)
              .limit(limit)
              .build()
          }
          looked(current.lookup(queries.asJava, policy.planningTimeout), queries.size)
        } catch {
          case t: Throwable if MetricHistory.isContained(t) =>
            abstain(s"lookup-${t.getClass.getName}", s"lookup failed (${t.getClass.getName})")
            None
        }
      }
    }
  }

  /** Fire-and-forget; the store may drop it. */
  def record(
      key: => Map[String, DimValue],
      value: Double,
      atMs: Long,
      policy: HistoryPolicy): Unit = {
    if (MetricHistory.isUsable(value)) {
      boundKey(key).foreach { dims =>
        val current = store()
        if (declaredIn(current, policy)) {
          try {
            current.record(new Observation(family.metric, dims.asJava, value, atMs))
          } catch {
            case t: Throwable if MetricHistory.isContained(t) =>
              abstain(s"record-${t.getClass.getName}", s"record failed (${t.getClass.getName})")
          }
        }
      }
    }
  }

  /** For tests. */
  private[perf] def reportedReasons: Set[String] = reported.asScala.toSet

  /** The usable readings of each of a lookup's `expected` results; None if any is not OK. */
  private def looked(
      responses: JList[Result[JList[Reading]]],
      expected: Int): Option[IndexedSeq[IndexedSeq[Reading]]] = {
    if (responses == null || responses.size() != expected ||
        responses.asScala.exists(r => r == null || r.status() == null)) {
      abstain("lookup-malformed", "lookup returned a malformed response")
      None
    } else {
      responses.asScala.find(_.status().code() != Status.Code.OK) match {
        case Some(failed) =>
          abstain(s"lookup-${failed.status().code()}", s"lookup returned ${failed.status().code()}")
          None
        case None if responses.asScala.exists(_.value() == null) =>
          abstain("lookup-malformed", "lookup returned a malformed response")
          None
        case None =>
          // No readings is no evidence, not an error.
          Some(responses.asScala.map(_.value().asScala
            .filter(r => MetricHistory.isUsable(r.value())).toIndexedSeq).toIndexedSeq)
      }
    }
  }

  private def declaredIn(current: MetricStore, policy: HistoryPolicy): Boolean = {
    val known = declaration
    if (known.in eq current) {
      known.accepted
    } else {
      synchronized {
        if (!(declaration.in eq current)) {
          declaration = Declaration(current, declareNow(current, policy))
        }
        declaration.accepted
      }
    }
  }

  private def declareNow(current: MetricStore, policy: HistoryPolicy): Boolean = {
    try {
      val statuses =
        current.declare(Collections.singletonList(family.schema), policy.declareTimeout)
      if (statuses == null || statuses.size() != 1 || statuses.get(0) == null) {
        abstain("declare-malformed", "declaration returned a malformed response")
        false
      } else {
        val status = statuses.get(0)
        if (status.code() == SchemaStatus.Code.ACCEPTED) {
          if (status.reason() != null && reported.add("declare-ACCEPTED")) {
            log.info(s"History metric ${family.name} v${family.version} accepted with a warning")
          }
          true
        } else {
          report(s"declare-${status.code()}",
            s"History metric ${family.name} v${family.version} not accepted " +
              s"(${status.code()}); decisions that need it stay static")
          false
        }
      }
    } catch {
      case t: Throwable if MetricHistory.isContained(t) =>
        abstain(s"declare-${t.getClass.getName}", s"declaration failed (${t.getClass.getName})")
        false
    }
  }

  /**
   * The key's values, or None for a key the family cannot track: a value over the size cap or
   * with malformed characters (reported), values that are not the family's dimensions in name and
   * kind (reported), or an empty string, which names nothing.
   */
  private def boundKey(key: => Map[String, DimValue]): Option[Map[String, DimValue]] = {
    try {
      val dims = key
      val declared = family.dimensions.map(d => d.name() -> d.kind()).toMap
      if (dims.map { case (name, value) => name -> value.kind() } != declared) {
        report("key-mismatch", s"History metric ${family.name} v${family.version}: the key does " +
          "not match the declared dimensions; its decisions stay static")
        None
      } else if (dims.values.exists(v => v.kind() == DimValue.Kind.STRING &&
          v.stringValue().isEmpty)) {
        None
      } else {
        Some(dims)
      }
    } catch {
      case _: IllegalArgumentException =>
        report("untrackable-key", s"History metric ${family.name} v${family.version}: keys " +
          s"over ${DimValue.MAX_CANONICAL_BYTES - 3} UTF-8 bytes or with malformed characters " +
          "are not tracked; their decisions stay static")
        None
    }
  }

  /**
   * The matches, or None if the family cannot track one (as boundKey, reported the same way).
   * They may name fewer dimensions than the family has; the rest match any value.
   */
  private def checkedMatches(
      where: => Seq[Map[String, DimMatch]]): Option[Seq[Map[String, DimMatch]]] = {
    try {
      val all = where
      val declared = family.dimensions.map(d => d.name() -> d.kind()).toMap
      val matched = all.flatten
      if (!matched.forall { case (name, match_) =>
          declared.contains(name) && match_.values().asScala.forall(_.kind() == declared(name)) }) {
        report("key-mismatch", s"History metric ${family.name} v${family.version}: the key does " +
          "not match the declared dimensions; its decisions stay static")
        None
      } else if (matched.exists { case (_, match_) =>
          match_.values().asScala.exists(v => v.kind() == DimValue.Kind.STRING &&
            v.stringValue().isEmpty) }) {
        None
      } else {
        Some(all)
      }
    } catch {
      case _: IllegalArgumentException =>
        report("untrackable-key", s"History metric ${family.name} v${family.version}: keys " +
          s"over ${DimValue.MAX_CANONICAL_BYTES - 3} UTF-8 bytes or with malformed characters " +
          "are not tracked; their decisions stay static")
        None
    }
  }

  private def abstain(reason: String, what: String): Unit = report(reason,
    s"History metric ${family.name} v${family.version} $what; planning keeps its static decisions")

  private def report(reason: String, message: String): Unit = {
    if (reported.add(reason)) {
      log.warn(message)
    }
  }
}

object MetricHistory {

  /** Finite and positive. */
  def isUsable(value: Double): Boolean = !value.isNaN && !value.isInfinite && value > 0.0d

  /** Same set the provider manager contains. */
  def isContained(t: Throwable): Boolean = HistoryMetricsManager.isContained(t)
}
