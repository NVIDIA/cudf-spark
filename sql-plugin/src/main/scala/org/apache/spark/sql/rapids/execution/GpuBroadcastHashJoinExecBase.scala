/*
 * Copyright (c) 2020-2026, NVIDIA CORPORATION.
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
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.shims.{GpuBroadcastJoinMeta, ShimBinaryExecNode}

import org.apache.spark.TaskContext
import org.apache.spark.rdd.{GpuRddUtils, RDD}
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, Expression, NamedExpression}
import org.apache.spark.sql.catalyst.plans.{JoinType, LeftAnti}
import org.apache.spark.sql.catalyst.plans.physical.{BroadcastDistribution, Distribution, Partitioning, UnspecifiedDistribution}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec
import org.apache.spark.sql.execution.exchange.ReusedExchangeExec
import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, HashedRelationBroadcastMode}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.vectorized.ColumnarBatch

abstract class GpuBroadcastHashJoinMetaBase(
    join: BroadcastHashJoinExec,
    conf: RapidsConf,
    parent: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
  extends GpuBroadcastJoinMeta[BroadcastHashJoinExec](join, conf, parent, rule) {

  val leftKeys: Seq[BaseExprMeta[_]] =
    join.leftKeys.map(GpuOverrides.wrapExpr(_, conf, Some(this)))
  val rightKeys: Seq[BaseExprMeta[_]] =
    join.rightKeys.map(GpuOverrides.wrapExpr(_, conf, Some(this)))
  val conditionMeta: Option[BaseExprMeta[_]] =
    join.condition.map(GpuOverrides.wrapExpr(_, conf, Some(this)))
  val buildSide: GpuBuildSide = GpuJoinUtils.getGpuBuildSide(join.buildSide)

  override val namedChildExprs: Map[String, Seq[BaseExprMeta[_]]] =
    JoinTypeChecks.equiJoinMeta(leftKeys, rightKeys, conditionMeta)

  override val childExprs: Seq[BaseExprMeta[_]] = leftKeys ++ rightKeys ++ conditionMeta

  override protected def runChildExprBridgeOptimization(): Unit = {
    GpuCpuBridgeOptimizer.checkAndOptimizeExpressionMetas(leftKeys ++ rightKeys)
    conditionMeta.foreach { cond =>
      val leftExprIds = join.left.output.map(_.exprId)
      val rightExprIds = join.right.output.map(_.exprId)
      if (AstUtil.canExtractNonAstConditionIfNeed(cond, leftExprIds, rightExprIds)) {
        GpuCpuBridgeOptimizer.checkAndOptimizeNonAstSubtrees(cond)
      } else {
        // Inner joins can consume a bridged post-filter. Joins that require an AST condition
        // will call requireAstForGpuOn later and reject GPU execution if the bridge remains.
        GpuCpuBridgeOptimizer.checkAndOptimizeExpressionMetas(Seq(cond))
      }
    }
  }

  override def tagPlanForGpu(): Unit = {
    GpuHashJoin.tagJoin(this, join.joinType, buildSide, join.leftKeys, join.rightKeys,
      conditionMeta)
    GpuHashJoin.tagBuildSide(this, join.joinType, buildSide)
    val Seq(leftChild, rightChild) = childPlans
    val buildSideMeta = buildSide match {
      case GpuBuildLeft => leftChild
      case GpuBuildRight => rightChild
    }

    if (!canBuildSideBeReplaced(buildSideMeta)) {
      if (conf.isSqlExplainOnlyEnabled && wrapped.conf.adaptiveExecutionEnabled) {
        willNotWorkOnGpu("explain only mode with AQE, we cannot determine " +
          "if the broadcast for this join is on the GPU too")
      } else {
        willNotWorkOnGpu("the broadcast for this join must be on the GPU too")
      }
    }

    if (!canThisBeReplaced) {
      buildSideMeta.willNotWorkOnGpu("the BroadcastHashJoin this feeds is not on the GPU")
    }
  }

  // Called in runAfterTagRules for a special post tagging for this broadcast join.
  def checkTagForBuildSide(): Unit = {
    val Seq(leftChild, rightChild) = childPlans
    val buildSideMeta = buildSide match {
      case GpuBuildLeft => leftChild
      case GpuBuildRight => rightChild
    }
    // Check both of the conditions to avoid duplicate reason string.
    if (!canThisBeReplaced && canBuildSideBeReplaced(buildSideMeta)) {
      buildSideMeta.willNotWorkOnGpu("the BroadcastHashJoin this feeds is not on the GPU")
    }
    if (canThisBeReplaced && !canBuildSideBeReplaced(buildSideMeta)) {
      willNotWorkOnGpu("the broadcast for this join must be on the GPU too")
    }
  }

  def convertToGpu(): GpuExec
}

object GpuBroadcastHashJoinExecBase {
  /**
   * Binds a build-side projection that the executor's hash-build cache keeps for rebuilds, which
   * can run in a later task. It has no metrics, since it can outlive the task that creates it.
   * It also leaves both Project AST backends disabled, which drops the wrappers in the Project
   * list, because Project AST evaluators release their native state when the task that compiled
   * them completes, even if another task is still evaluating.
   */
  private[execution] def bindCachedBuildSideProjection(
      projectList: Seq[NamedExpression],
      input: Seq[Attribute],
      conf: SQLConf): GpuTieredProject =
    GpuBindReferences.bindGpuReferencesTieredNoMetrics(projectList, input, conf)

  private def makeBuildSidePostProjection(
      boundProjects: List[GpuTieredProject]): Option[ColumnarBatch => ColumnarBatch] =
    if (boundProjects.isEmpty) {
      None
    } else {
      Some((batch: ColumnarBatch) => boundProjects.foldLeft(batch) {
        case (currentBatch, boundProject) =>
          boundProject.projectAndCloseWithRetrySingleBatch(
            SpillableColumnarBatch(currentBatch, SpillPriorities.ACTIVE_ON_DECK_PRIORITY))
      })
    }

  private[execution] def execute(
      plan: GpuBroadcastHashJoinExecBase,
      isNullAwareAntiJoin: Boolean): RDD[ColumnarBatch] = {
    import GpuMetric._
    val numOutputRows = plan.gpuLongMetric(NUM_OUTPUT_ROWS)
    val numOutputBatches = plan.gpuLongMetric(NUM_OUTPUT_BATCHES)
    val opTime = plan.gpuLongMetric(OP_TIME_LEGACY)
    val streamTime = plan.gpuLongMetric(STREAM_TIME)
    val joinTime = plan.gpuLongMetric(JOIN_TIME)
    val hashTableBuilds = plan.gpuLongMetric(HASH_TABLE_BUILDS)
    val hashTableRebuilds = plan.gpuLongMetric(HASH_TABLE_REBUILDS)
    val hashTableReuses = plan.gpuLongMetric(HASH_TABLE_REUSES)

    val conf = plan.conf
    val joinOptions = RapidsConf.getJoinOptions(conf, RapidsConf.GPU_BATCH_SIZE_BYTES.get(conf))
    val enableHashTableReuse = RapidsConf.HASH_TABLE_REUSE.get(conf)
    val (buildPlan, streamedPlan, buildKeys) = if (plan.buildSide == GpuBuildLeft) {
      (plan.left, plan.right, plan.leftKeys)
    } else {
      (plan.right, plan.left, plan.rightKeys)
    }
    val broadcastRelation = plan.broadcastExchange.executeColumnarBroadcast[Any]()
    val rdd = streamedPlan.executeColumnar()
    val buildSchema = plan.getBroadcastPlan(buildPlan).schema
    val postProjectionAndClose = plan.buildSidePostProjection
    // The cache needs the build and post projection keys to identify a cached build side, and uses
    // the post projection function during construction and rebuilds. We bind these without metrics,
    // since they can outlive the task that creates the cached artifact.
    val (cachedPostProjectionAndClose, cachedPostProjectionKey, cachedBoundBuildKeys) =
      if (enableHashTableReuse) {
        (plan.cachedBuildSidePostProjection, plan.buildSidePostProjectionKey,
          GpuBindReferences.bindGpuReferencesNoMetrics(buildKeys, buildPlan.output))
      } else {
        (None, Seq.empty[Seq[Expression]], Seq.empty[GpuExpression])
      }
    val localJoinId = plan.id
    val joinConfig = GpuHashJoin.extractJoinConfig(plan)
    GpuRddUtils.mapPartitionsNoClean(rdd, (tc, _, it: Iterator[ColumnarBatch]) => {
      import joinConfig._
      val (broadcastBuiltBatch, streamIter) =
        GpuBroadcastHelper.getBroadcastBuiltBatchAndStreamIter(
          broadcastRelation, buildSchema,
          new CollectTimeIterator(NvtxRegistry.BROADCAST_JOIN_STREAM, it, streamTime))
      val hashBackendProvider = closeOnExcept(broadcastBuiltBatch) { _ =>
        // Check that the broadcast batch is not an empty relation before we pass it to the join.
        broadcastRelation.value match {
          case batch: SerializeConcatHostBuffersDeserializeBatch if enableHashTableReuse =>
            val taskContext = if (tc != null) tc else TaskContext.get()
            val demandId = HashBuildDemandId(localJoinId, taskContext.stageId(),
              taskContext.stageAttemptNumber())
            batch.createCachedHashBackendProvider(buildSide, demandId, cachedPostProjectionKey,
              cachedBoundBuildKeys, compareNullsEqual, filterOutNull, cachedPostProjectionAndClose,
              HashBuildMetrics(hashTableBuilds, hashTableRebuilds, hashTableReuses))
          case _ => OnDemandHashBackendProvider
        }
      }
      val builtBatch = postProjectionAndClose.map(_(broadcastBuiltBatch))
        .getOrElse(broadcastBuiltBatch)
      if (isNullAwareAntiJoin) {
        // Support null-aware anti join (spark.sql.optimizeNullAwareAntiJoin); Spark guarantees
        // LeftAnti, BuildRight, and single key.
        if (builtBatch.numRows() == 0) {
          withResource(builtBatch)(_ => streamIter)
        } else if (closeOnExcept(builtBatch)(GpuHashJoin.anyNullInKey(_, boundBuildKeys))) {
          withResource(builtBatch)(_ => Iterator.empty)
        } else {
          val nullFilteredStreamIter = streamIter.map { cb =>
            GpuHashJoin.filterNullsWithRetryAndClose(
              SpillableColumnarBatch(cb, SpillPriorities.ACTIVE_ON_DECK_PRIORITY), boundStreamKeys)
          }
          GpuHashJoin.doJoin(joinConfig, builtBatch, nullFilteredStreamIter, joinOptions,
            numOutputRows, numOutputBatches, opTime, joinTime, hashBackendProvider)
        }
      } else {
        // builtBatch will be closed in doJoin
        GpuHashJoin.doJoin(joinConfig, builtBatch, streamIter, joinOptions, numOutputRows,
          numOutputBatches, opTime, joinTime, hashBackendProvider)
      }
    })
  }
}

abstract class GpuBroadcastHashJoinExecBase(
    leftKeys: Seq[Expression],
    rightKeys: Seq[Expression],
    joinType: JoinType,
    buildSide: GpuBuildSide,
    override val condition: Option[Expression],
    left: SparkPlan,
    right: SparkPlan,
    isNullAwareAntiJoin: Boolean) extends ShimBinaryExecNode with GpuHashJoin {
  import GpuMetric._

  // Mirror Spark BroadcastHashJoinExec: show skew status in plan strings after AQE
  // OptimizeSkewedJoin (Spark 4.2+). Subclasses override isSkewJoin when propagating
  // the CPU flag; older Spark versions keep the GpuHashJoin default of false.
  override def nodeName: String = {
    if (isSkewJoin) super.nodeName + "(skew=true)" else super.nodeName
  }

  // Same checks as Spark
  if (isNullAwareAntiJoin) {
    require(leftKeys.length == 1, "leftKeys length should be 1")
    require(rightKeys.length == 1, "rightKeys length should be 1")
    require(joinType == LeftAnti, "joinType must be LeftAnti.")
    require(buildSide == GpuBuildRight, "buildSide must be BuildRight.")
    require(condition.isEmpty, "null aware anti join optimize condition should be empty.")
  }

  override val outputRowsLevel: MetricsLevel = ESSENTIAL_LEVEL
  override val outputBatchesLevel: MetricsLevel = MODERATE_LEVEL
  override lazy val additionalMetrics: Map[String, GpuMetric] = broadcastJoinMetrics

  protected def broadcastJoinMetrics: Map[String, GpuMetric] = Map(
    OP_TIME_LEGACY -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_OP_TIME_LEGACY),
    STREAM_TIME -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_STREAM_TIME),
    JOIN_TIME -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_JOIN_TIME),
    HASH_TABLE_BUILDS -> createMetric(DEBUG_LEVEL, DESCRIPTION_HASH_TABLE_BUILDS),
    HASH_TABLE_REBUILDS -> createMetric(DEBUG_LEVEL, DESCRIPTION_HASH_TABLE_REBUILDS),
    HASH_TABLE_REUSES -> createMetric(DEBUG_LEVEL, DESCRIPTION_HASH_TABLE_REUSES),
    CPU_BRIDGE_PROCESSING_TIME -> createNanoTimingMetric(DEBUG_LEVEL, 
      DESCRIPTION_CPU_BRIDGE_PROCESSING_TIME),
    CPU_BRIDGE_WAIT_TIME -> createNanoTimingMetric(DEBUG_LEVEL, 
      DESCRIPTION_CPU_BRIDGE_WAIT_TIME))

  override def requiredChildDistribution: Seq[Distribution] = {
    val mode = HashedRelationBroadcastMode(buildKeys)
    buildSide match {
      case GpuBuildLeft =>
        BroadcastDistribution(mode) :: UnspecifiedDistribution :: Nil
      case GpuBuildRight =>
        UnspecifiedDistribution :: BroadcastDistribution(mode) :: Nil
    }
  }

  override def outputPartitioning: Partitioning = streamedPlan.outputPartitioning

  private def splitBroadcastPlan(plan: SparkPlan): (SparkPlan, List[GpuProjectExec]) = plan match {
    case project: GpuProjectExec =>
      val (broadcastPlan, projects) = splitBroadcastPlan(project.child)
      (broadcastPlan, project :: projects)
    case _ =>
      (plan, List.empty)
  }

  protected def getBroadcastPlan(plan: SparkPlan): SparkPlan = splitBroadcastPlan(plan)._1

  def broadcastExchange: GpuBroadcastExchangeExec = getBroadcastPlan(buildPlan) match {
    case bqse: BroadcastQueryStageExec if bqse.plan.isInstanceOf[GpuBroadcastExchangeExec] =>
      bqse.plan.asInstanceOf[GpuBroadcastExchangeExec]
    case bqse: BroadcastQueryStageExec if bqse.plan.isInstanceOf[ReusedExchangeExec] =>
      bqse.plan.asInstanceOf[ReusedExchangeExec].child.asInstanceOf[GpuBroadcastExchangeExec]
    case gpu: GpuBroadcastExchangeExec => gpu
    case reused: ReusedExchangeExec => reused.child.asInstanceOf[GpuBroadcastExchangeExec]
  }

  @transient private lazy val buildSidePostProjects = splitBroadcastPlan(buildPlan)._2.reverse

  private def makeBuildSidePostProjection(
      bindProject: GpuProjectExec => GpuTieredProject):
      Option[ColumnarBatch => ColumnarBatch] =
    GpuBroadcastHashJoinExecBase.makeBuildSidePostProjection(
      buildSidePostProjects.map(bindProject))

  protected def buildSidePostProjection: Option[ColumnarBatch => ColumnarBatch] = {
    // Spark prepares the build subtree before the join executes. The extracted projects are
    // evaluated manually, so wait here before binding them and any subsequent cached projection.
    buildSidePostProjects.foreach(SparkPlanSubqueries.waitForSubqueries)
    makeBuildSidePostProjection { project =>
      // Match GpuProjectExec's tiered binding so build-side extraction has the same
      // splitting, retry, and metric behavior as a normal project.
      GpuBindReferences.bindGpuReferencesTiered(
        project.projectList, project.child.output, conf, allMetrics,
        enableAst = RapidsConf.ENABLE_PROJECT_AST.get(conf),
        enableAstJit = RapidsConf.ENABLE_PROJECT_AST_JIT.get(conf))
    }
  }

  private def cachedBuildSidePostProjection: Option[ColumnarBatch => ColumnarBatch] = {
    makeBuildSidePostProjection { project =>
      GpuBroadcastHashJoinExecBase.bindCachedBuildSideProjection(
        project.projectList, project.child.output, conf)
    }
  }

  protected def buildSidePostProjectionKey: Seq[Seq[Expression]] = {
    buildSidePostProjects.map { project =>
      project.projectList.map(_.canonicalized)
    }
  }

  override def doExecute(): RDD[InternalRow] =
    throw new IllegalStateException(
      "GpuBroadcastHashJoin does not support row-based processing")

  protected def doColumnarBroadcastJoin(): RDD[ColumnarBatch] =
    GpuBroadcastHashJoinExecBase.execute(this, isNullAwareAntiJoin)

  override def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    doColumnarBroadcastJoin()
  }
}
