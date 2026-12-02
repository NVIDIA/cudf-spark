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
import java.util.{List => JList}

import scala.collection.JavaConverters._
import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.history.{BackendInfo, HistoryMetricsApi, MetricQuery, MetricSchema,
  MetricStore, MetricVersionId, Observation, Reading, Result, SchemaStatus, Status,
  SummaryRequest, SummaryResponse}

/**
 * In-memory `MetricStore` following the API contract: declaration gates recording, a lookup
 * selects by its matches within `[from, to)`, newest first (later-recorded first on equal
 * timestamps), at most its limit, each reading labelled with the dimensions the query left open
 * or listed. `summarize` is not used and answers UNAVAILABLE. Failure modes are switchable.
 */
class FakeMetricStore extends MetricStore {

  /** Outcome of every declaration; ACCEPTED declarations gate recording. */
  @volatile var declareCode: SchemaStatus.Code = SchemaStatus.Code.ACCEPTED
  @volatile var declareReason: String = _

  /** When set, `lookup` answers every query with this error status. */
  @volatile var lookupError: Option[Status] = None

  /** When set, `lookup` throws it. */
  @volatile var lookupThrows: Option[RuntimeException] = None

  val declareCalls = new ArrayBuffer[(JList[MetricSchema], Duration)]()
  /** Observations the store kept, in recording order. */
  val stored = new ArrayBuffer[Observation]()
  /** Observations offered, kept or not. */
  val offered = new ArrayBuffer[Observation]()

  private val accepted = scala.collection.mutable.Map[MetricVersionId, MetricSchema]()

  override def declare(schemas: JList[MetricSchema], timeout: Duration): JList[SchemaStatus] =
    synchronized {
      declareCalls += ((schemas, timeout))
      schemas.asScala.map { schema =>
        if (declareCode == SchemaStatus.Code.ACCEPTED) {
          accepted(schema.metric()) = schema
          SchemaStatus.accepted(schema.metric(), declareReason)
        } else {
          SchemaStatus.of(schema.metric(), declareCode,
            Option(declareReason).getOrElse("rejected by test"))
        }
      }.asJava
    }

  override def record(observation: Observation): Unit = synchronized {
    offered += observation
    accepted.get(observation.metric()).foreach { schema =>
      val names = schema.dimensions().asScala.map(_.name()).toSet
      if (observation.dimensions().keySet().asScala == names) {
        stored += observation
      }
    }
  }

  /** When set, `lookup` returns this list as is, whatever was asked. */
  @volatile var lookupRaw: Option[JList[Result[JList[Reading]]]] = None

  /** Every lookup query received, with its timeout. */
  val lookupCalls = new ArrayBuffer[(MetricQuery, Duration)]()

  override def lookup(queries: JList[MetricQuery], timeout: Duration)
      : JList[Result[JList[Reading]]] = synchronized {
    queries.asScala.foreach(q => lookupCalls += ((q, timeout)))
    lookupThrows.foreach(e => throw e)
    lookupRaw.getOrElse {
      queries.asScala.map { query =>
        lookupError.map(Result.error[JList[Reading]]).getOrElse(answer(query))
      }.asJava
    }
  }

  private def answer(query: MetricQuery): Result[JList[Reading]] = {
    if (!accepted.contains(query.metric())) {
      Result.error(Status.of(Status.Code.NOT_DECLARED, "not declared"))
    } else {
      val where = query.where().asScala
      val matching = stored.zipWithIndex.filter { case (o, _) =>
        o.metric() == query.metric() &&
          where.forall { case (name, m) => m.values().contains(o.dimensions().get(name)) } &&
          o.timestampMs() >= query.fromMs() && o.timestampMs() < query.toMs()
      }
      // Most recent first; on equal timestamps the later-recorded one first.
      val ordered = matching.sortBy { case (o, seq) => (-o.timestampMs(), -seq) }.map(_._1)
      val kept = if (query.limit() == 0) ordered else ordered.take(query.limit())
      Result.ok(kept.map { o =>
        val dims = o.dimensions().asScala.filter { case (name, _) =>
          where.get(name).forall(_.values().size() > 1)
        }
        Reading.of(o.value(), o.timestampMs(), dims.asJava)
      }.asJava)
    }
  }

  override def summarize(requests: JList[SummaryRequest], timeout: Duration)
      : JList[SummaryResponse] =
    Option(requests).map(_.asScala.map(_ => SummaryResponse.error(
      Status.of(Status.Code.UNAVAILABLE, "not implemented"))).asJava)
      .getOrElse(java.util.Collections.emptyList[SummaryResponse]())

  override def info(): BackendInfo =
    new BackendInfo(HistoryMetricsApi.CURRENT_API_VERSION, "in-memory test store")
}
