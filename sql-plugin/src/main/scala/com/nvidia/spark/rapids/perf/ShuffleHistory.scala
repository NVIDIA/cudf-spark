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

import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets.UTF_8
import java.security.MessageDigest
import java.time.Duration

import com.nvidia.spark.history.{DimensionSpec, DimMatch, DimValue, MetricStores, Retention}
import com.nvidia.spark.rapids.{GpuCoalesceBatches, GpuRowToColumnarExec, GpuShuffleCoalesceExec, HostColumnarToGpu, RapidsConf}

import org.apache.spark.SparkContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, Expression}
import org.apache.spark.sql.catalyst.plans.QueryPlan
import org.apache.spark.sql.catalyst.plans.physical.{RoundRobinPartitioning, SinglePartition}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, LogicalRelation}
import org.apache.spark.sql.execution.datasources.v2.{DataSourceV2Relation, DataSourceV2ScanRelation, FileScan, FileTable}
import org.apache.spark.sql.execution.datasources.v2.csv.CSVScan
import org.apache.spark.sql.execution.datasources.v2.json.JsonScan
import org.apache.spark.sql.execution.datasources.v2.orc.OrcScan
import org.apache.spark.sql.execution.datasources.v2.parquet.ParquetScan
import org.apache.spark.sql.execution.metric.SQLShuffleWriteMetricsReporter
import org.apache.spark.sql.rapids.GpuTaskMetrics
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase
import org.apache.spark.unsafe.types.UTF8String

/** One family so all three measures share a single batched lookup and planning budget. */
object ShuffleObservation extends HistoryMetric {
  override val id: Int = 2
  override val name: String = "shuffle.exchange"
  override val version: Int = 2
  override val retention: Retention = new Retention(Duration.ofDays(7), Duration.ofDays(14))
  override val dimensions: Seq[DimensionSpec] = Seq(
    new DimensionSpec("plan", DimValue.Kind.LONG),
    new DimensionSpec("planLo", DimValue.Kind.LONG),
    new DimensionSpec("measure", DimValue.Kind.STRING))
}

case class ShuffleEstimates(shuffleBytes: Long, skewRatio: Double, peakRmmBytes: Long)

object ShuffleHistory extends HistoryHeuristic with Logging {
  override val name: String = "shuffle"
  override def enabled(conf: RapidsConf): Boolean = true // provider selection is the opt-in
  override val metrics: Seq[HistoryMetric] = Seq(ShuffleObservation)
  private val history = new MetricHistory(ShuffleObservation, () => MetricStores.current())
  override def declare(): Unit = active.foreach(history.declare)

  private val measures = Seq("bytes", "max_over_mean", "peak_rmm_bytes", "checksum")

  /** Inputs to per-exchange mode selection and subgroup sizing, not a transport override. */
  def estimates(exchange: GpuShuffleExchangeExecBase, static: => ShuffleEstimates)
      : ShuffleEstimates = active.flatMap { policy =>
    keys(exchange).flatMap(lookup(_, policy))
  }.getOrElse(static)

  // Only look through unlinked transitions, never past a filter or projection.
  private def producer(plan: SparkPlan): SparkPlan = plan match {
    case _: GpuCoalesceBatches | _: GpuShuffleCoalesceExec | _: GpuRowToColumnarExec |
        _: HostColumnarToGpu if plan.logicalLink.isEmpty => producer(plan.children.head)
    case _ => plan
  }

  // Hash typed, length-delimited canonical fields, not truncated explain text or 32-bit hashes.
  private def fingerprint(value: Any): ByteBuffer = {
    val digest = MessageDigest.getInstance("SHA-256")
    def put(s: String): Unit = {
      val bytes = s.getBytes(UTF_8)
      digest.update(ByteBuffer.allocate(4).putInt(bytes.length).array())
      digest.update(bytes)
    }
    def add(v: Any): Unit = v match {
      case null => put("null")
      case a: AttributeReference => put(s"attr:${a.exprId.id}:${a.nullable}:${a.dataType.json}")
      case mode: Enumeration#Value => put(s"enum:$mode")
      case xs: Seq[_] =>
        put(s"seq:${xs.size}")
        xs.foreach(add)
      case l: LogicalRelation =>
        l.relation match {
          case fs: HadoopFsRelation =>
            val table = l.catalogTable.map(_.identifier.unquotedString)
            val roots = fs.location.rootPaths.map(PlanKey.normalizedPath).distinct.sorted
            if (table.isEmpty && roots.isEmpty) {
              throw new IllegalArgumentException("Empty HadoopFsRelation rootPaths")
            }
            put(l.getClass.getName)
            add(table)
            add(l.isStreaming)
            add(l.output)
            put(fs.getClass.getName)
            put(fs.location.getClass.getName)
            add(roots)
            put(fs.fileFormat.getClass.getName)
            put(fs.dataSchema.json)
            put(fs.partitionSchema.json)
            add(fs.bucketSpec)
            add(fs.options.toSeq.sortBy(_._1))
          case _ =>
            throw new IllegalArgumentException("Unsupported LogicalRelation")
        }
      case r: DataSourceV2Relation =>
        r.table match {
          case ft: FileTable =>
            val table = r.identifier.map { id =>
              r.catalog.map(_.name() + ".").getOrElse("") + id.toString
            }
            val roots = ft.fileIndex.rootPaths.map(PlanKey.normalizedPath).distinct.sorted
            if (table.isEmpty && roots.isEmpty) {
              throw new IllegalArgumentException("Empty DataSourceV2Relation FileTable roots")
            }
            put(r.getClass.getName)
            add(table)
            put(ft.getClass.getName)
            put(ft.formatName)
            put(ft.fileIndex.getClass.getName)
            add(roots)
            put(ft.dataSchema.json)
            put(ft.fileIndex.partitionSchema.json)
            val optMap = r.options.asCaseSensitiveMap()
            val optKeys = optMap.keySet().toArray(new Array[String](0)).sorted
            add(optKeys.toList.map(k => (k, optMap.get(k))))
            add(r.output.map(QueryPlan.normalizeExpressions(_, r.output)))
          case _ =>
            throw new IllegalArgumentException("Unsupported DataSourceV2Relation")
        }
      case v2: DataSourceV2ScanRelation =>
        v2.scan match {
          case fs: FileScan =>
            val scanParts = fs match {
              case p: ParquetScan if p.pushedAggregate.isEmpty => (p.pushedFilters.toSeq, p.options)
              case o: OrcScan if o.pushedAggregate.isEmpty => (o.pushedFilters.toSeq, o.options)
              case c: CSVScan => (c.pushedFilters.toSeq, c.options)
              case j: JsonScan => (j.pushedFilters.toSeq, j.options)
              case h: HistorySizedFileScan => (h.pushedFilters.toSeq, v2.relation.options)
              case _ => throw new IllegalArgumentException("Unsupported DataSourceV2 FileScan")
            }
            val table = v2.relation.identifier.map { id =>
              v2.relation.catalog.map(_.name() + ".").getOrElse("") + id.toString
            }
            val scanKey = PlanKey.forFileScan(
              table,
              fs.fileIndex.rootPaths,
              fs.readSchema(),
              PlanKey.fileIndexFilters(fs.fileIndex, fs.partitionFilters, fs.dataFilters),
              scanParts._1).getOrElse {
              throw new IllegalArgumentException("Unkeyed DataSourceV2 FileScan")
            }
            put(v2.getClass.getName)
            put(fs.getClass.getName)
            put(fs.fileIndex.getClass.getName)
            add((scanKey.plan, scanKey.literals))
            add(fs.fileIndex.rootPaths.map(PlanKey.normalizedPath).distinct.sorted)
            put(fs.dataSchema.json)
            put(fs.readDataSchema.json)
            put(fs.readPartitionSchema.json)
            val optMap = scanParts._2.asCaseSensitiveMap()
            val optKeys = optMap.keySet().toArray(new Array[String](0)).sorted
            add(optKeys.toList.map(k => (k, optMap.get(k))))
            add(v2.output.map(QueryPlan.normalizeExpressions(_, v2.output)))
            add(v2.keyGroupedPartitioning.map { exprs =>
              exprs.map(QueryPlan.normalizeExpressions(_, v2.output))
            })
          case _ =>
            throw new IllegalArgumentException("Unsupported DataSourceV2ScanRelation")
        }
      case p: Product =>
        put(p.getClass.getName)
        p.productIterator.foreach(add)
      case _: Number | _: Boolean | _: String | _: UTF8String => put(v.getClass.getName + ":" + v)
      case _ => throw new IllegalArgumentException(
        s"Unsupported shuffle key field: ${v.getClass.getName}")
    }
    add(value)
    ByteBuffer.wrap(digest.digest())
  }

  private def keys(exchange: GpuShuffleExchangeExecBase): Option[Seq[Map[String, DimValue]]] = try {
    for {
      logical <- exchange.logicalLink.orElse(producer(exchange.child).logicalLink)
      partitioning <- exchange.outputPartitioning match {
        case e: Expression => Some(QueryPlan.normalizeExpressions(e, exchange.output))
        case p @ (_: RoundRobinPartitioning | SinglePartition) => Some(p)
        case _ => None
      }
    } yield {
      val hash = fingerprint((logical.canonicalized, partitioning))
      val key = Map("plan" -> DimValue.of(hash.getLong), "planLo" -> DimValue.of(hash.getLong))
      measures.map(m => key + ("measure" -> DimValue.of(m)))
    }
  } catch {
    case t: Throwable if MetricHistory.isContained(t) =>
      logDebug("Shuffle history key unavailable; keeping static estimates", t)
      None
  }

  // Readings expose only a Double and timestamp. Bind the tuple with an exactly representable
  // positive 53-bit checksum in the same lookup, even when two completions share a millisecond.
  private def checksum(values: Seq[Double]): Double =
    (fingerprint(values).getLong >>> 11).toDouble + 1

  private def lookup(keys: Seq[Map[String, DimValue]], policy: HistoryPolicy)
      : Option[ShuffleEstimates] = {
    val queries = keys.map(_.map { case (k, v) => k -> DimMatch.equalTo(v) })
    history.lookup(queries, 1, System.currentTimeMillis(), policy).flatMap { results =>
      // Records are best effort: never combine a partial write with an older execution.
      for {
        bytes <- results(0).headOption
        skew <- results(1).headOption
        peak <- results(2).headOption
        check <- results(3).headOption
        if Seq(bytes, skew, peak).forall(_.observedMs() == check.observedMs())
        if checksum(Seq(bytes.value(), skew.value(), peak.value())) == check.value()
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
          val values = Seq(bytes.toDouble, skew, peak.toDouble)
          keys.zip(values :+ checksum(values)).foreach {
            case (key, value) => history.record(key, value, now, policy)
          }
        }
      }
    }
  }

  /** Called after assigning the map stage's task metrics. */
  def plan(sc: SparkContext, exchange: GpuShuffleExchangeExecBase, stage: Option[GpuTaskMetrics])(
      partitionSizes: => Option[Array[Long]]): Unit = {
    try {
      for {
        policy <- active
        metrics <- stage
        id <- ExecutionEndCallbacks.currentExecutionId(sc)
        dims <- keys(exchange)
      } {
        val peak = metrics.trackStagePeak(sc)
        val written = exchange.metrics(SQLShuffleWriteMetricsReporter.SHUFFLE_BYTES_WRITTEN)
        ExecutionEndCallbacks.register(id, () =>
          record(dims, written.value, peak.value, partitionSizes, policy))
      }
    } catch {
      case t: Throwable if MetricHistory.isContained(t) =>
        logDebug("Shuffle history unavailable; keeping static estimates", t)
    }
  }
}
