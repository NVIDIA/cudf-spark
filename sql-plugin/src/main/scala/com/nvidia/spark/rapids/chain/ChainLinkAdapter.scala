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

package com.nvidia.spark.rapids.chain

import com.nvidia.spark.rapids.{GpuBindReferences, GpuBuildRight, GpuColumnVector,
  GpuExpression, GpuMetric, GpuProjectExec, LazySpillableColumnarBatch, NvtxIdWithMetrics,
  NvtxRegistry}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.chain.OperatorChainRule.{LinkPlan, Refusal}
import com.nvidia.spark.rapids.jni.JoinChain
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.Attribute
import org.apache.spark.sql.catalyst.plans.{InnerLike, JoinType, LeftOuter}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.exchange.ReusedExchangeExec
import org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec
import org.apache.spark.sql.types.StructType

import org.apache.spark.sql.rapids.execution.{GpuBroadcastExchangeExec,
  GpuBroadcastHashJoinExecBase, GpuBroadcastHelper, GpuHashJoin, JoinBuildSideStats}

/** What role a chain link plays, matching [[ReshapeSemantics]]' algebra. */
sealed trait LinkRole

object LinkRole {
  /** The opening reshaping link (the INNER fact join). */
  case object Opener extends LinkRole
  /** A spine-preserving link (the LEFT_OUTER dim lookups). */
  case object DimLookup extends LinkRole

  /** The role a link's reshape semantics demand. */
  def forReshape(reshape: ReshapeSemantics): LinkRole = reshape match {
    case ReshapeSemantics.Reshaping => Opener
    case _ => DimLookup
  }
}

/**
 * The genericity seam of the operator chain: one adapter per operator kind translates a stock
 * `SparkPlan` node into a chain step. The per-node eligibility gates live HERE, so admitting a
 * new operator kind means implementing one small trait — `OperatorChainRule`'s shape walk and
 * `GpuChainMaterializeExec`/`ChainPipelineIterator` never change.
 */
trait ChainLinkAdapter {
  /** True when this adapter can own `plan` as a chain link at all. */
  def canHandle(plan: SparkPlan): Boolean

  /**
   * Verify `plan` is eligible as a chain link of `role`. The rule calls this during shape
   * analysis and the wrapper re-runs it live at execution time, so it must be deterministic
   * and cheap (no execution).
   *
   * @param what link label for the refusal message ("dim lookup" / "inner fact join" / "live")
   * @return the verified link, or the refusal explaining why the link stays stock.
   */
  def checkEligibility(
      plan: SparkPlan,
      role: LinkRole,
      what: String): Either[Refusal, LinkPlan]

  /**
   * Compile a verified link into the task-scoped step factory the pipeline iterator consumes.
   * Called on the driver; the factory ships to executors inside the RDD closure, so every
   * captured value must be `Serializable` (broadcasts, bound expressions, metrics handles).
   *
   * @param sourceIndex which chain source this link's build side becomes (0 = spine stream,
   *   build sides follow in spine order)
   */
  def compile(
      link: LinkPlan,
      spineOutput: Seq[Attribute],
      sourceIndex: Int): TaskChainStepFactory
}

object ChainLinkAdapter {
  /** Adapters tried in order per link; the first `canHandle` match owns the node. */
  val registry: Seq[ChainLinkAdapter] = Seq(BroadcastJoinChainAdapter)

  /** The adapter owning `plan`, if any. */
  def ownerOf(plan: SparkPlan): Option[ChainLinkAdapter] = registry.find(_.canHandle(plan))
}

/**
 * A task-scoped chain step: built once per task inside the retry block, then applied to every
 * spine batch. One step per chain link.
 */
trait TaskChainStep extends AutoCloseable {

  /**
   * Estimated output magnification of this link (output rows per probed row); the product
   * across steps sizes the pre-split gather estimate the way the stock join's build stats do.
   */
  def magnification: Double

  /**
   * This step's build batch as a chain source, or None for zero-GPU-work links. The step owns
   * the batch and closes it; the pipeline iterator and the batch state never do (single owner
   * per resource).
   */
  def sourceBatch: Option[LazySpillableColumnarBatch]

  /**
   * Apply this link to one spine batch's chain state. For a join step this projects the link's
   * OWN probe keys from the spine batch (each link binds its own keys — the monolithic exec
   * shared one projection across every dim, which probed later dims on the wrong columns),
   * probes with the prebuilt hash, and advances the native chain.
   *
   * The step must be re-runnable on a fresh chain state: on an OOM retry the pipeline iterator
   * closes the whole batch state and replays every step from scratch (the hash build is
   * task-scoped and never rebuilt).
   */
  def applyBatch(state: ActiveChainState): Unit
}

/** Serializable per-task factory; captures only serializable handles. */
trait TaskChainStepFactory extends Serializable {
  /**
   * Open the task-scoped step. Runs inside the retry block once per task; on failure the
   * pipeline iterator closes every partially opened step so the retry re-runs the whole open.
   */
  def openTask(opTime: GpuMetric): TaskChainStep
}

/**
 * The S1 adapter: an AST-free BuildRight broadcast hash join as a chain link. The strict
 * allowlist keeps the native seam's contract; the live re-validation at execution time covers
 * post-rule drift such as exchange-reuse substitution and AQE query-stage wrapping.
 */
object BroadcastJoinChainAdapter extends ChainLinkAdapter with Logging {

  override def canHandle(plan: SparkPlan): Boolean = plan match {
    case _: GpuBroadcastHashJoinExecBase => true
    case _ => false
  }

  override def checkEligibility(
      plan: SparkPlan,
      role: LinkRole,
      what: String): Either[Refusal, LinkPlan] = plan match {
    case bhj: GpuBroadcastHashJoinExecBase =>
      val shape = role match {
        case LinkRole.Opener if bhj.joinType.isInstanceOf[InnerLike] => Right(())
        case LinkRole.Opener => Left(Refusal.NotFactInner(bhj.joinType.toString))
        case LinkRole.DimLookup if bhj.joinType == LeftOuter => Right(())
        case LinkRole.DimLookup => Left(Refusal.NotDimLookup(bhj.joinType.toString))
      }
      shape.flatMap { _ =>
        val keys = bhj.leftKeys ++ bhj.rightKeys
        if (keys.exists(!_.deterministic)) {
          Left(Refusal.Conditional(s"$what has nondeterministic join keys"))
        } else if (bhj.right.output.isEmpty || bhj.left.output.isEmpty) {
          Left(Refusal.Conditional(
            s"$what has an empty side; the boundary gatherer needs both payloads"))
        } else if (GpuHashJoin.buildSideNeedsNullFilter(
            bhj.joinType,
            GpuHashJoin.compareNullsEqual(bhj.joinType, bhj.rightKeys),
            bhj.buildSide,
            bhj.rightKeys)) {
          Left(Refusal.Conditional(s"$what needs a build-side null filter; not supported"))
        } else if (bhj.condition.isDefined) {
          Left(Refusal.Conditional(s"$what has a condition; the AST filter reindexes the spine"))
        } else if (bhj.buildSide != GpuBuildRight) {
          Left(Refusal.Conditional(s"$what must keep the spine side on the left (streamed)"))
        } else {
          resolveBuildExchange(bhj.right) match {
            case Some(_) => Right(LinkPlan(
              bhj, OperatorKind.JoinOp, reshapeOf(bhj.joinType), bhj.left, bhj.right))
            case None => Left(Refusal.BuildSideProject(what))
          }
        }
      }
    case other =>
      Left(Refusal.NotJoin(other.nodeName))
  }

  private def reshapeOf(joinType: JoinType): ReshapeSemantics = joinType match {
    case _: InnerLike => ReshapeSemantics.Reshaping
    case LeftOuter => ReshapeSemantics.Preserving1to1
    case _ => ReshapeSemantics.ChainFinal
  }

  /**
   * Resolve the build child to the broadcast exchange it feeds from, accepting the direct
   * exchange, a reuse of one, and (at execution time, after AQE wrapping) a broadcast query
   * stage over either. Anything else refuses the link — which is also what structurally
   * excludes executor-broadcast builds (their build side is shuffle-backed, never a broadcast
   * exchange) and any intervening build-side operator.
   *
   * Null-aware anti joins are excluded by the shape gate: the NAAJ path requires LeftAnti,
   * and neither an INNER opener nor a LEFT_OUTER dim lookup admits LeftAnti.
   */
  private def resolveBuildExchange(build: SparkPlan): Option[GpuBroadcastExchangeExec] =
    build match {
      case ex: GpuBroadcastExchangeExec => Some(ex)
      case reused: ReusedExchangeExec => resolveBuildExchange(reused.child)
      case bqse: BroadcastQueryStageExec => resolveBuildExchange(bqse.plan)
      case _ => None
    }

  override def compile(
      link: LinkPlan,
      spineOutput: Seq[Attribute],
      sourceIndex: Int): TaskChainStepFactory = {
    val bhj = link.node.asInstanceOf[GpuBroadcastHashJoinExecBase]
    val joinType = bhj.joinType
    // Probe keys bind against the spine input output; build keys against the link's build-side
    // output (whatever wrapper Spark left there — the eligibility gate verified the build side
    // resolves to a broadcast exchange, so the outputs match the join's key attributes).
    val boundLeftKeys = GpuBindReferences.bindGpuReferencesNoMetrics(bhj.leftKeys, spineOutput)
    val boundRightKeys = GpuBindReferences.bindGpuReferencesNoMetrics(
      bhj.rightKeys, bhj.right.output)
    val nullsEqual = GpuHashJoin.compareNullsEqual(joinType, bhj.rightKeys)
    val joinKind = LinkRole.forReshape(reshapeOf(joinType)) match {
      case LinkRole.Opener => JoinChain.JOIN_INNER
      case _ => JoinChain.JOIN_LEFT_OUTER
    }
    val buildBroadcast: Broadcast[Any] = resolveBuildExchange(bhj.right).getOrElse(
      throw new IllegalStateException(
        s"chain build child is not a broadcast exchange: ${bhj.right.nodeName}")
    ).executeColumnarBroadcast[Any]()
    val buildSchema: StructType = bhj.right.schema
    // Per-node metric handles the step maintains, so per-join OP_TIME_NEW/NUM_OUTPUT_ROWS/
    // JOIN_TIME attribution survives the plan-preserving rewrite.
    val opTimeNew = bhj.allMetrics(GpuMetric.OP_TIME_NEW)
    val numOutputRows = bhj.gpuLongMetric(GpuMetric.NUM_OUTPUT_ROWS)
    val joinTime = bhj.gpuLongMetric(GpuMetric.JOIN_TIME)
    new BroadcastJoinStepFactory(boundLeftKeys, boundRightKeys, nullsEqual, joinKind,
      buildBroadcast, buildSchema, sourceIndex, opTimeNew, numOutputRows, joinTime)
  }

  /**
   * Build the probe keys for one spine batch. The native probe resolves every chain row
   * through the fact axis to a SPINE SOURCE row and hashes the key table at that resolved
   * position, so probe keys must be produced in spine row space from the raw batch — never
   * gathered to chain rows.
   */
  private[chain] def projectProbeKeys(
      spineBatch: LazySpillableColumnarBatch,
      boundKeys: Seq[GpuExpression]): ai.rapids.cudf.Table =
    withResource(GpuProjectExec.project(spineBatch.getBatch, boundKeys)) { keyBatch =>
      GpuColumnVector.from(keyBatch)
    }
}

/** Serializable factory; opens the task-scoped step per task. */
private[chain] class BroadcastJoinStepFactory(
    boundLeftKeys: Seq[GpuExpression],
    boundRightKeys: Seq[GpuExpression],
    nullsEqual: Boolean,
    joinKind: Int,
    buildBroadcast: Broadcast[Any],
    buildSchema: StructType,
    sourceIndex: Int,
    opTimeNew: GpuMetric,
    numOutputRows: GpuMetric,
    joinTime: GpuMetric) extends TaskChainStepFactory {

  override def openTask(opTime: GpuMetric): TaskChainStep = {
    val batch = NvtxIdWithMetrics(NvtxRegistry.BUILD_JOIN_TABLE, opTime) {
      GpuBroadcastHelper.getBroadcastBatch(buildBroadcast, buildSchema)
    }
    val builtBatch = withResource(batch) { b =>
      val spillable = LazySpillableColumnarBatch(b, s"chain_built_$sourceIndex")
      spillable.allowSpilling()
      spillable
    }
    // The hash build retains the key table's columns, so build it over a projection of the
    // built batch and close the projection on all paths; a failure here leaves builtBatch to
    // the caller's partial-open cleanup. The projection's getBatch re-pins the wrapper's
    // cached batch, so a final allowSpilling() hands the device memory back to the spiller —
    // without it the build batch stays pinned on the GPU for the whole probe phase.
    val step = closeOnExcept(builtBatch) { _ =>
      withResource(BroadcastJoinChainAdapter.projectProbeKeys(builtBatch, boundRightKeys)) {
        keysTable =>
          val hashBuild = OperatorChainOps.buildHash(keysTable, nullsEqual)
          // A 0-row build table divides 0/0 in the stock stats and yields NaN, which poisons
          // the chain's magnification product and silently disables pre-split sizing. A
          // left-outer link over an empty build emits one row per probe row; an inner link
          // emits none.
          val magnification = if (keysTable.getRowCount == 0) {
            if (joinKind == JoinChain.JOIN_LEFT_OUTER) 1.0 else 0.0
          } else {
            JoinBuildSideStats.fromTable(keysTable).streamMagnificationFactor
          }
          new BroadcastJoinChainStep(joinKind, boundLeftKeys, hashBuild, builtBatch,
            sourceIndex, magnification, opTimeNew, numOutputRows, joinTime)
      }
    }
    // The build batch is re-pinned by the projection's getBatch above; hand it back to the
    // spiller before returning the step.
    builtBatch.allowSpilling()
    step
  }
}

/**
 * The task-scoped join step. Owns its `HashBuild` and build batch; closed once by the pipeline
 * iterator (never by the batch state), so a per-batch state close cannot destroy the next
 * spine batch's build.
 */
private[chain] class BroadcastJoinChainStep(
    joinKind: Int,
    boundLeftKeys: Seq[GpuExpression],
    hashBuild: JoinChain.HashBuild,
    builtBatch: LazySpillableColumnarBatch,
    sourceIndex: Int,
    override val magnification: Double,
    opTimeNew: GpuMetric,
    numOutputRows: GpuMetric,
    joinTime: GpuMetric) extends TaskChainStep {

  override def sourceBatch: Option[LazySpillableColumnarBatch] = Some(builtBatch)

  override def applyBatch(state: ActiveChainState): Unit = {
    // Probe keys come from the raw spine batch in spine row space (the native probe resolves
    // chain rows back to spine rows before hashing the key table). Timed on the owning stock
    // node's OP_TIME_NEW so per-join attribution survives the rewrite: the wrapper's
    // tracking RDD subtracts the descendant deltas).
    opTimeNew.ns {
      withResource(BroadcastJoinChainAdapter.projectProbeKeys(state.spineBatch, boundLeftKeys)) {
        spineKeys =>
          NvtxIdWithMetrics(NvtxRegistry.JOIN_GATHER, joinTime) {
            OperatorChainOps.probeAndAdvance(state.nativeChain, hashBuild, spineKeys, joinKind)
          }
      }
    }
    numOutputRows += state.rowCount
    state.addSource(builtBatch)
  }

  override def close(): Unit = {
    hashBuild.close()
    builtBatch.close()
  }
}
