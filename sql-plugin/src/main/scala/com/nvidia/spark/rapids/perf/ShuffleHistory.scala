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

import com.nvidia.spark.history.{DimensionSpec, DimMatch, DimValue, MetricStores, Retention}
import com.nvidia.spark.rapids.{GpuCoalesceBatches, GpuRowToColumnarExec, GpuShuffleCoalesceExec, HostColumnarToGpu, RapidsConf}

import org.apache.spark.SparkContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.catalyst.plans.QueryPlan
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.metric.SQLShuffleWriteMetricsReporter
import org.apache.spark.sql.rapids.GpuTaskMetrics
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase

/** One family so all three measures share a single batched lookup and planning budget. */
object ShuffleObservation extends HistoryMetric {
  override val id: Int = 2
  override val name: String = "shuffle.exchange"
  override val version: Int = 1
  override val retention: Retention = new Retention(Duration.ofDays(7), Duration.ofDays(14))
  override val dimensions: Seq[DimensionSpec] = Seq(
    new DimensionSpec("plan", DimValue.Kind.LONG),
    new DimensionSpec("partitioning", DimValue.Kind.LONG),
    new DimensionSpec("partitions", DimValue.Kind.LONG),
    new DimensionSpec("measure", DimValue.Kind.STRING))
}

case class ShuffleEstimates(shuffleBytes: Long, skewRatio: Double, peakRmmBytes: Long)

object ShuffleHistory extends HistoryHeuristic with Logging {
  override val name: String = "shuffle"
  override def enabled(conf: RapidsConf): Boolean = true // provider selection is the opt-in
  override val metrics: Seq[HistoryMetric] = Seq(ShuffleObservation)
  private val history = new MetricHistory(ShuffleObservation, () => MetricStores.current())
  override def declare(): Unit = active.foreach(history.declare)

  private val learned = TreeNodeTag[ShuffleEstimates]("rapids.shuffle.estimates")
  private val measures = Seq("bytes", "max_over_mean", "peak_rmm_bytes")

  /** Inputs to per-exchange mode selection and subgroup sizing, not a transport override. */
  def estimates(exchange: GpuShuffleExchangeExecBase, static: => ShuffleEstimates)
      : ShuffleEstimates = exchange.getTagValue(learned).getOrElse(static)

  // Only look through unlinked transitions, never past a filter or projection.
  private def producer(plan: SparkPlan): SparkPlan = plan match {
    case _: GpuCoalesceBatches | _: GpuShuffleCoalesceExec | _: GpuRowToColumnarExec |
        _: HostColumnarToGpu if plan.logicalLink.isEmpty => producer(plan.children.head)
    case _ => plan
  }

  private def keys(exchange: GpuShuffleExchangeExecBase): Option[Seq[Map[String, DimValue]]] =
    exchange.logicalLink.orElse(producer(exchange.child).logicalLink).map { logical =>
      val output = exchange.outputPartitioning
      val partitioning = output match {
        case e: Expression => QueryPlan.normalizeExpressions(e, exchange.output).semanticHash()
        case other => other.getClass.getName.hashCode
      }
      val key = Map("plan" -> DimValue.of(logical.semanticHash().toLong),
        "partitioning" -> DimValue.of(partitioning.toLong),
        "partitions" -> DimValue.of(output.numPartitions.toLong))
      measures.map(m => key + ("measure" -> DimValue.of(m)))
    }

  private def lookup(keys: Seq[Map[String, DimValue]], policy: HistoryPolicy)
      : Option[ShuffleEstimates] = {
    val queries = keys.map(_.map { case (k, v) => k -> DimMatch.equalTo(v) })
    history.lookup(queries, 1, System.currentTimeMillis(), policy).flatMap { results =>
      // Records are best effort: never combine a partial write with an older execution.
      for {
        bytes <- results(0).headOption
        skew <- results(1).headOption
        peak <- results(2).headOption
        if bytes.observedMs() == skew.observedMs() && bytes.observedMs() == peak.observedMs()
        if bytes.value() >= 1 && skew.value() >= 1 && peak.value() >= 1
      } yield ShuffleEstimates(bytes.value().toLong, skew.value(), peak.value().toLong)
    }
  }

  private def record(keys: Seq[Map[String, DimValue]], bytes: Long, peak: Long,
      sizes: => Option[Array[Long]], policy: HistoryPolicy): Unit = {
    // Don't force a lazy dependency for an exchange that never ran.
    if (bytes > 0 && peak > 0) {
      sizes.foreach { partitions =>
        val total = partitions.sum
        if (total > 0) {
          val skew = partitions.max.toDouble * partitions.length / total
          val now = System.currentTimeMillis()
          keys.zip(Seq(bytes.toDouble, skew, peak.toDouble)).foreach {
            case (key, value) => history.record(key, value, now, policy)
          }
        }
      }
    }
  }

  /** Called after assigning the map stage's task metrics. */
  def plan(sc: SparkContext, exchange: GpuShuffleExchangeExecBase, stage: Option[GpuTaskMetrics])(
      partitionSizes: => Option[Array[Long]]): Unit = {
    exchange.unsetTagValue(learned)
    active.foreach { policy =>
      try {
        keys(exchange).foreach { dims =>
          lookup(dims, policy).foreach(exchange.setTagValue(learned, _))
          for (id <- ExecutionEndCallbacks.currentExecutionId(sc); metrics <- stage) {
            val peak = metrics.trackStagePeak(sc)
            val written = exchange.metrics(SQLShuffleWriteMetricsReporter.SHUFFLE_BYTES_WRITTEN)
            ExecutionEndCallbacks.register(id, () =>
              record(dims, written.value, peak.value, partitionSizes, policy))
          }
        }
      } catch {
        case t: Throwable if MetricHistory.isContained(t) =>
          logDebug("Shuffle history unavailable; keeping static estimates", t)
      }
    }
  }
}
