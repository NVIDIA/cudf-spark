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
package org.apache.spark.sql.rapids.execution

import com.nvidia.spark.rapids._

import org.apache.spark.internal.Logging
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.catalyst.plans.JoinType
import org.apache.spark.sql.catalyst.plans.physical.{Distribution, UnspecifiedDistribution}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec
import org.apache.spark.sql.execution.exchange.{ENSURE_REQUIREMENTS, Exchange, ReusedExchangeExec}
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Each consumer reads reducer zero, containing all mapper shards, through GPU shuffle.
 * The saved broadcast is not a child: preparing this plan must not collect its payload at
 * the driver. It retains AQE stage metadata; a standard AQE consumer resolves its payload
 * through the original exchange. Materialized AQE shuffles stay behind a reuse wrapper.
 */
case class GpuDriverlessBroadcastHashJoinExec(
    leftKeys: Seq[Expression],
    rightKeys: Seq[Expression],
    joinType: JoinType,
    buildSide: GpuBuildSide,
    override val condition: Option[Expression],
    left: SparkPlan,
    right: SparkPlan,
    @transient fallbackBroadcast: GpuBroadcastExchangeExec)
    extends GpuBroadcastHashJoinExecBase(
      leftKeys, rightKeys, joinType, buildSide, condition, left, right, false) {

  import GpuMetric._

  override def broadcastExchange: GpuBroadcastExchangeExec = fallbackBroadcast

  override def stringArgs: Iterator[Any] =
    Iterator(leftKeys, rightKeys, joinType, buildSide, condition)

  override protected def doCanonicalize(): SparkPlan = {
    val canonical = super.doCanonicalize()
      .asInstanceOf[GpuDriverlessBroadcastHashJoinExec]
    // The saved broadcast is not a child, so the normal traversal leaves its expression IDs
    // unchanged. Normalize it too so independently reconstructed joins can share their work.
    // It is transient, so it is null when a task canonicalizes a subquery that holds this join.
    canonical.copy(fallbackBroadcast = Option(canonical.fallbackBroadcast)
      .map(_.canonicalized.asInstanceOf[GpuBroadcastExchangeExec]).orNull)
  }

  override def requiredChildDistribution: Seq[Distribution] =
    Seq(UnspecifiedDistribution, UnspecifiedDistribution)

  override lazy val additionalMetrics: Map[String, GpuMetric] = broadcastJoinMetrics ++ Map(
    CONCAT_TIME -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_CONCAT_TIME),
    "executorBuilds" -> createMetric(ESSENTIAL_LEVEL, "executor broadcast builds"),
    "executorBuildCacheHits" -> createMetric(ESSENTIAL_LEVEL, "executor broadcast cache hits")) ++
    (if (conf.adaptiveExecutionEnabled) Map(
      "buildStageTime" -> fallbackBroadcast.gpuLongMetric("driverlessStageTime"),
      "buildStageBytes" -> fallbackBroadcast.gpuLongMetric("driverlessBuildBytes"))
    else Map.empty[String, GpuMetric])

  override protected def doColumnarBroadcastJoin(): RDD[ColumnarBatch] =
    GpuDriverlessBroadcastHashJoinExec.execute(this)
}

object GpuDriverlessBroadcastHashJoinExec extends Logging {
  private[execution] def execute(plan: GpuDriverlessBroadcastHashJoinExec): RDD[ColumnarBatch] = {
    import GpuMetric._
    val (buildPlan, streamedPlan) =
      if (plan.buildSide == GpuBuildLeft) (plan.left, plan.right) else (plan.right, plan.left)
    val exchange = buildPlan match {
      case shuffle: GpuShuffleExchangeExec => shuffle
      case ReusedExchangeExec(_, shuffle: GpuShuffleExchangeExec) => shuffle
      case _ => throw new IllegalStateException("Expected a direct GPU build shuffle")
    }
    // Both upstreams belong to this RDD graph. The scheduler can submit independent map
    // stages together; constructing this plan must not wait for the build map stage.
    // A copy of the join can have a different streamed subtree from the planned join.
    prefetchStreamScan(streamedPlan)
    val stream = streamedPlan.executeColumnar()
    val schema = buildPlan.schema
    val output = buildPlan.output
    val localMetrics = plan.allMetrics
    val numOutputRows = plan.gpuLongMetric(NUM_OUTPUT_ROWS)
    val numOutputBatches = plan.gpuLongMetric(NUM_OUTPUT_BATCHES)
    val opTime = plan.gpuLongMetric(OP_TIME_LEGACY)
    val streamTime = plan.gpuLongMetric(STREAM_TIME)
    val joinTime = plan.gpuLongMetric(JOIN_TIME)
    val conf = plan.conf
    val joinOptions = RapidsConf.getJoinOptions(conf, RapidsConf.GPU_BATCH_SIZE_BYTES.get(conf))
    val build = exchange.executeDriverlessBroadcastBuild(schema, output, localMetrics, conf)
    val joinConfig = GpuHashJoin.extractJoinConfig(plan)
    new GpuDriverlessBroadcastJoinRDD[ColumnarBatch, ColumnarBatch, ColumnarBatch](
      stream, build, (input, openBuild) => {
        val streamIter = new CollectTimeIterator(
          NvtxRegistry.BROADCAST_JOIN_STREAM, input, streamTime)
        val built = openBuild().next()
        GpuHashJoin.doJoin(joinConfig, built, streamIter, joinOptions, numOutputRows,
          numOutputBatches, opTime, joinTime)
      })
  }

  // Follow only the narrow stream pipeline. Other joins and exchanges own their inputs.
  @scala.annotation.tailrec
  private def prefetchStreamScan(plan: SparkPlan): Unit = plan match {
    case scan: GpuFileSourceScanExec => scan.prefetchForDriverlessJoin()
    case _: Exchange => ()
    case unary if unary.children.size == 1 => prefetchStreamScan(unary.children.head)
    case _ => ()
  }

  /** Preserve the standard path for unsupported environments and exchange wrappers. */
  def rewrite(plan: SparkPlan, conf: RapidsConf): SparkPlan = {
    if (!conf.isDriverlessBroadcastEnabled) {
      plan
    } else {
      val eligibility = DriverlessBroadcastEligibility.analyze(plan, conf)
      val reasons = eligibility.reasons
      if (reasons.nonEmpty) {
        logInfo(s"Driverless broadcast not selected: ${reasons.mkString("; ")}")
        plan
      } else {
        var sawBroadcastJoin = false
        val rewritten = plan.transformUp {
          case join: GpuBroadcastHashJoinExec =>
            sawBroadcastJoin = true
            val build = join.buildSide match {
              case GpuBuildLeft => join.left
              case GpuBuildRight => join.right
            }
            val broadcast = build match {
              case direct: GpuBroadcastExchangeExec if !plan.conf.adaptiveExecutionEnabled =>
                Some(direct)
              case stage: BroadcastQueryStageExec => stage.plan match {
                case direct: GpuBroadcastExchangeExec
                    if direct.admittedDriverlessShuffle.isDefined => Some(direct)
                case ReusedExchangeExec(_, direct: GpuBroadcastExchangeExec)
                    if direct.admittedDriverlessShuffle.isDefined => Some(direct)
                case _ => None
              }
              case _ => None
            }
            val rejection = eligibility.rejection(join, broadcast)
            rejection match {
              case Some(reason) =>
                logInfo(s"Driverless broadcast not selected for join ${join.id}: $reason")
                join
              case None =>
                val exchange = broadcast.get
                val shuffle = exchange.admittedDriverlessShuffle.getOrElse {
                  GpuShuffleExchangeExec(GpuSinglePartitioning, exchange.child,
                    ENSURE_REQUIREMENTS)(GpuSinglePartitioning)
                }
                // A materialized producer is opaque to later physical rewrites. Reuse keeps its
                // original dependency and metrics while preserving each consumer's attributes.
                val gpuBuild = build match {
                  case stage: BroadcastQueryStageExec =>
                    val reused = ReusedExchangeExec(stage.output, shuffle)
                    stage.logicalLink.foreach(reused.setLogicalLink)
                    reused
                  case _ => shuffle
                }
                val (left, right) = join.buildSide match {
                  case GpuBuildLeft => (gpuBuild, join.right)
                  case GpuBuildRight => (join.left, gpuBuild)
                }
                logInfo(s"Driverless broadcast planned for join ${join.id}")
                val driverless = GpuDriverlessBroadcastHashJoinExec(
                  join.leftKeys, join.rightKeys, join.joinType,
                  join.buildSide, join.condition, left, right, exchange)
                // Mark the scan before EXPLAIN or the SQL UI caches its metadata.
                prefetchStreamScan(driverless.streamedPlan)
                driverless
            }
        }
        if (!sawBroadcastJoin) {
          logInfo("Driverless broadcast not selected: no GPU broadcast hash join in this plan")
        }
        rewritten
      }
    }
  }
}
