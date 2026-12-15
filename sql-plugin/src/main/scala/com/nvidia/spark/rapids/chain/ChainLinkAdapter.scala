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

import com.nvidia.spark.rapids.{CoalesceReadOption, GpuBindReferences, GpuBoundReference,
  GpuBuildRight, GpuCoalesceIterator, GpuColumnVector, GpuExpression, GpuMetric,
  GpuProjectExec, GpuShuffledAsymmetricHashJoinExec, GpuShuffledHashJoinExec,
  GpuShuffledSizedHashJoinExec, LazySpillableColumnarBatch, NoopMetric,
  NvtxIdWithMetrics, NvtxRegistry, RapidsConf, RequireSingleBatch}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.{withRestoreOnRetry, withRetryNoSplit}
import com.nvidia.spark.rapids.chain.OperatorChainRule.{LinkPlan, Refusal}
import com.nvidia.spark.rapids.jni.JoinChain

import scala.collection.mutable

import org.apache.spark.broadcast.Broadcast
import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.{Attribute, Expression}
import org.apache.spark.sql.catalyst.plans.{InnerLike, JoinType, LeftOuter}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.{BroadcastQueryStageExec,
  ShuffleQueryStageExec}
import org.apache.spark.sql.execution.exchange.ReusedExchangeExec
import org.apache.spark.sql.rapids.execution.{GpuBroadcastExchangeExec,
  GpuBroadcastHashJoinExecBase, GpuBroadcastHelper, GpuCustomShuffleReaderExec,
  GpuHashJoin, GpuShuffleExchangeExecBase, JoinBuildSideStats}
import org.apache.spark.sql.types.StructType
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Test-only pass-through step that records when it was closed: a suite driving the pipeline
 * iterator directly uses it as a preopened step to prove the step survives retry/split
 * teardowns and closes exactly once at iterator close (the use-after-free pin).
 */
class GuardedTaskStep(under: TaskChainStep) extends TaskChainStep {
  var timesClosed: Int = 0

  override def magnification: Double = under.magnification
  override def sourceBatch: Option[LazySpillableColumnarBatch] = under.sourceBatch
  override def applyBatch(state: ActiveChainState): Unit = under.applyBatch(state)

  override def close(): Unit = {
    timesClosed += 1
    under.close()
  }
}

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
  val registry: Seq[ChainLinkAdapter] = Seq(BroadcastJoinChainAdapter,
    SizedShuffledJoinChainAdapter, ShuffledJoinChainAdapter)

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
   * True when this link reshapes the chain's row space (an INNER link): a chain containing
   * one has NO identity fact axis even when no link sits at the opener position, so the
   * zero-copy spine passthrough's `size == spine rows` proof (which assumes every link
   * preserves the spine 1:1) does not apply.
   */
  def isReshaping: Boolean = false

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
   *
   * @param buildIter BY-NAME: the partition's shuffled build side for a partition-zipped
   *   factory (`needsPartitionZip` true) — re-evaluated on every open so an OOM retry's
   *   replayed open re-reads the same partition; the empty iterator otherwise (a broadcast
   *   build reads its global payload and never evaluates this).
   */
  def openTask(opTime: GpuMetric, buildIter: => Iterator[ColumnarBatch]): TaskChainStep

  /**
   * True when the step's build side must align with the spine's partition (a shuffled
   * link: its build is the co-partitioned shuffle output of the SAME spine partition, not
   * a global broadcast payload). The wrapper hands each task the build RDD's matching
   * partition iterator.
   */
  def needsPartitionZip: Boolean = false

  /**
   * True when the factory's build decision needs BOTH of the task's raw iterators BEFORE
   * the pipeline consumes the spine (a sized link: its sizer probes the spine side's
   * sizes to pick the build side). The wrapper calls `preparePartition` at zip time and
   * never calls `openTask` for this factory.
   */
  def needsZipTimePrepare: Boolean = false

  /**
   * Zip-time partition preparation for a `needsZipTimePrepare` factory: consume the RAW
   * (spine, build) iterators exactly like the stock exec's own zip-time sizer, and return
   * the partition's outcome. The pipeline iterator consumes the prepared state INSTEAD of
   * calling `openTask`.
   */
  def preparePartition(opTime: GpuMetric, spineIter: Iterator[ColumnarBatch],
      buildIter: Iterator[ColumnarBatch]): SizedPartitionOutcome =
    throw new UnsupportedOperationException(
      "preparePartition is only valid on a needsZipTimePrepare factory")
}

/**
 * The shuffled-link adapter: the classic `GpuShuffledHashJoinExec` as a chain link. Unlike
 * the broadcast base, the shuffle join's build side is NOT a prebuilt global payload: it is
 * the per-partition output of a hash-shuffled child, whose partition covers exactly the
 * rows the same partition's spine side streams (both children carry the join's required
 * `HashPartitioning` distribution, so EnsureRequirements places the exchanges directly
 * beneath the join; the wrapper aligns the build RDD's partition k with the spine's
 * partition k — the same co-partitioning the stock join's `zipPartitions` relies on). The
 * step therefore materializes the build batch from the partition iterator once per task —
 * the stock join's own `RequireSingleBatch` build goal — and probes it with the same
 * per-link contract the broadcast step follows.
 *
 * The adapter owns the SHJ ONLY as the opening INNER link: a mid-stack SHJ's build side is
 * not partition-zipped with the chain's streamed input. An opening LEFT_OUTER classic SHJ
 * stays refused because this adapter has no per-partition build-side sizer (the sized
 * adapter's `SizedShuffledJoinChainAdapter` covers the LO opener shape, where the
 * unmatched build rows emit through the link's own LEFT_OUTER axis).
 *
 * Only the CLASSIC exec is admitted here: the sized
 * `GpuShuffledAsymmetricHashJoinExec` (LeftOuter openers) has its own adapter
 * (`SizedShuffledJoinChainAdapter`, whose zip-time sizer makes the runtime build-side
 * decision chainable), and the symmetric variant's runtime build-side selection stays
 * stock (the spine it forms feeds BHJ dim lookups exactly as in the broadcast-only
 * feature).
 */
object ShuffledJoinChainAdapter extends ChainLinkAdapter with Logging {

  override def canHandle(plan: SparkPlan): Boolean = plan match {
    case _: GpuShuffledHashJoinExec => true
    case _ => false
  }

  override def checkEligibility(
      plan: SparkPlan,
      role: LinkRole,
      what: String): Either[Refusal, LinkPlan] = plan match {
    case shj: GpuShuffledHashJoinExec =>
      val shape = role match {
        case LinkRole.Opener if shj.joinType.isInstanceOf[InnerLike] => Right(())
        // Two refusals beyond the broadcast link's gates (they refuse the SHJ as a LINK;
        // the walk then falls the node back to a stock spine bottom, so the dims above
        // still chain over its output):
        // - an opening LEFT_OUTER classic SHJ stays refused: this adapter has no
        //   per-partition build-side sizer to admit the LO opener shape (the sized
        //   adapter owns that shape);
        // - a DIM lookup SHJ is refused: its build side must be partition-zipped with the
        //   CHAIN's streamed input, which only holds when the SHJ sits directly above the
        //   spine with the exchanges at both children (the opener position).
        case LinkRole.Opener => Left(Refusal.NotFactInner(shj.joinType.toString))
        case LinkRole.DimLookup =>
          Left(Refusal.Conditional(s"$what must be an INNER opener over the streamed spine; " +
            "a mid-stack shuffled build is not partition-zipped with the chain's spine"))
      }
      shape.flatMap { _ =>
        val keys = shj.leftKeys ++ shj.rightKeys
        if (keys.exists(!_.deterministic)) {
          Left(Refusal.Conditional(s"$what has nondeterministic join keys"))
        } else if (shj.right.output.isEmpty || shj.left.output.isEmpty) {
          Left(Refusal.Conditional(
            s"$what has an empty side; the boundary gatherer needs both payloads"))
        } else if (GpuHashJoin.buildSideNeedsNullFilter(
            shj.joinType,
            GpuHashJoin.compareNullsEqual(shj.joinType, shj.rightKeys),
            shj.buildSide,
            shj.rightKeys)) {
          Left(Refusal.Conditional(s"$what needs a build-side null filter; not supported"))
        } else if (shj.condition.isDefined) {
          Left(Refusal.Conditional(
            s"$what has a condition; the AST filter reindexes the spine"))
        } else if (shj.buildSide != GpuBuildRight) {
          Left(Refusal.Conditional(s"$what must keep the spine side on the left (streamed)"))
        } else {
          Right(LinkPlan(
            shj, OperatorKind.JoinOp, reshapeOf(shj.joinType), shj.left, shj.right, role))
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

  override def compile(
      link: LinkPlan,
      spineOutput: Seq[Attribute],
      sourceIndex: Int): TaskChainStepFactory = {
    val shj = link.node.asInstanceOf[GpuShuffledHashJoinExec]
    // Probe keys bind against the spine input output; build keys against the link's
    // build-side output (the shuffle exchange's child output — the stock join binds the
    // same keys against the same attributes).
    val boundLeftKeys = GpuBindReferences.bindGpuReferencesNoMetrics(shj.leftKeys, spineOutput)
    val boundRightKeys = GpuBindReferences.bindGpuReferencesNoMetrics(
      shj.rightKeys, shj.right.output)
    val nullsEqual = GpuHashJoin.compareNullsEqual(shj.joinType, shj.rightKeys)
    val joinKind = LinkRole.forReshape(reshapeOf(shj.joinType)) match {
      case LinkRole.Opener => JoinChain.JOIN_INNER
      case _ => JoinChain.JOIN_LEFT_OUTER
    }
    val buildSchema: StructType = shj.right.schema
    // Per-node metric handles the step maintains, so per-join OP_TIME_NEW/NUM_OUTPUT_ROWS/
    // JOIN_TIME attribution survives the plan-preserving rewrite (OP_TIME_NEW arrives from
    // the GpuExec base map; the classic SHJ adds OP_TIME_LEGACY/JOIN_TIME).
    val opTimeNew = shj.allMetrics(GpuMetric.OP_TIME_NEW)
    val numOutputRows = shj.gpuLongMetric(GpuMetric.NUM_OUTPUT_ROWS)
    val joinTime = shj.gpuLongMetric(GpuMetric.JOIN_TIME)
    // The stock build-preparation inputs snapshot at compile time (driver): the noop'd
    // output metrics, the executor conf read option, and the batch-size target — all
    // serializable task values, matching how the stock join builds the same map per task.
    val coalesceMetrics = shj.allMetrics ++
      Map(GpuMetric.NUM_INPUT_ROWS -> NoopMetric,
          GpuMetric.NUM_INPUT_BATCHES -> NoopMetric,
          GpuMetric.NUM_OUTPUT_BATCHES -> NoopMetric,
          GpuMetric.NUM_OUTPUT_ROWS -> NoopMetric)
    val targetBatchSize = Math.max(
      RapidsConf.GPU_BATCH_SIZE_BYTES.get(shj.conf), 10 * 1024)
    new ShuffledJoinStepFactory(boundLeftKeys, boundRightKeys, nullsEqual, joinKind,
      buildSchema, sourceIndex, opTimeNew, numOutputRows, joinTime,
      targetBatchSize, coalesceMetrics, shj.readOption)
  }
}

/**
 * The sized-link adapter: `GpuShuffledAsymmetricHashJoinExec` as the chain's opening
 * LEFT_OUTER link. The sized joins pick their build side at RUNTIME from the measured
 * input sizes, so unlike the classic adapter the build decision happens per partition in
 * `openTask` (through the stock `AsymmetricJoinSizer.getJoinInfo`): when the sizer keeps
 * the natural `GpuBuildRight` and the build fits ONE batch, the step prebuilds the hash
 * and the chain streams the spine through the identity-seeded left-outer stack (the
 * unmatched build rows emit through the link's own LEFT_OUTER right-map axis — SQL NULL
 * in the dim columns — never through the chain's spine row space); any other sizer
 * outcome (a flipped build side, a build too big for one batch, a RightOuter variant)
 * runs the STOCK join iterator for the partition and streams its output into the chain
 * above — the same per-partition fallback the stock exec itself takes, so no partition
 * loses its join semantics.
 *
 * Only `LeftOuter` is admitted: an Inner sized join falls to the symmetric variant whose
 * build-side flip needs a fact-INNER opener slot the identity seed cannot express, and
 * RightOuter would append the join's LEFT side as the new axis (the chain's row space
 * becomes right-major — ChainFinal semantics).
 */
object SizedShuffledJoinChainAdapter extends ChainLinkAdapter with Logging {

  override def canHandle(plan: SparkPlan): Boolean = plan match {
    case _: GpuShuffledAsymmetricHashJoinExec => true
    case _ => false
  }

  override def checkEligibility(
      plan: SparkPlan,
      role: LinkRole,
      what: String): Either[Refusal, LinkPlan] = plan match {
    case sized: GpuShuffledAsymmetricHashJoinExec =>
      val shape = role match {
        case LinkRole.Opener if sized.joinType == LeftOuter => Right(())
        case LinkRole.Opener =>
          // An Inner-sized opener is the SYMMETRIC variant's shape (its build side flips
          // at runtime and the probe hashes the streamed spine — unchainable); a
          // RightOuter opener would append the LEFT side (ChainFinal).
          Left(Refusal.NotFactInner(sized.joinType.toString))
        case LinkRole.DimLookup =>
          Left(Refusal.Conditional(s"$what must be an opener over the streamed spine; " +
            "a mid-stack shuffled build is not partition-zipped with the chain's spine"))
      }
      shape.flatMap { _ =>
        val keys = sized.leftKeys ++ sized.rightKeys
        if (keys.exists(!_.deterministic)) {
          Left(Refusal.Conditional(s"$what has nondeterministic join keys"))
        } else if (sized.right.output.isEmpty || sized.left.output.isEmpty) {
          Left(Refusal.Conditional(
            s"$what has an empty side; the boundary gatherer needs both payloads"))
        } else if (sized.condition.isDefined) {
          Left(Refusal.Conditional(
            s"$what has a condition; the AST filter reindexes the spine"))
        } else {
          // The sizer may flip the build side or spill the build across batches at
          // runtime — both handled per partition — but the sized exec's OWN selection
          // already refuses nullable struct children in the join keys (its
          // `useSizedJoin` gate), and a build-side NULL filter has no chain-link shape
          // (the chain's hash must see exactly the rows the streamed probe keys can
          // match). Gate on the same predicate the exec's selection applies so the
          // chain never claims a node the stock path would itself have refused.
          if (GpuHashJoin.anyNullableStructChild(keys)) {
            Left(Refusal.Conditional(
              s"$what has nullable struct key children; the sized outer join cannot " +
                "filter build-side nulls inside the chain"))
          } else if (what == "live" && (sized.isGpuShuffle ||
              !isHostSideProducer(sized.left) || !isHostSideProducer(sized.right))) {
            // The zip-time sizer is the HOST-HOST variant (both sides retain
            // host-serialized shuffle blocks); the gate mirrors the stock exec's own
            // `isHostBatchProducer` decision exactly — a GPU-centric shuffle (UCX) or a
            // non-shuffle child needs a GPU sizer out of the chain's reach, and the
            // whole wrapper falls back to stock instead of throwing at runtime. The
            // gate runs at LIVE re-validation only: the plan-shape walk admits the
            // shape, and the fallback is the runtime compile's refusal.
            Left(Refusal.Conditional(
              s"$what runs a GPU-side shuffle (UCX) or a child that is not a " +
                "host-serialized shuffle producer; the chain's zip-time sizer only " +
                "covers the host-host shuffle shape"))
          } else {
            Right(LinkPlan(
              sized, OperatorKind.JoinOp, reshapeOf(sized.joinType), sized.left, sized.right,
              role))
          }
        }
      }
    case other =>
      Left(Refusal.NotJoin(other.nodeName))
  }

  /**
   * The stock exec's `isHostBatchProducer` decision, mirrored EXACTLY (UCX plans MUST
   * fall back, not throw at runtime): `isGpuShuffle` routes every shape to GPU (the
   * host-host sizer would otherwise hit `SpillableHostConcatResult.from`'s serialized-
   * column throw on incoming GPU batches), and the host shape is a shuffle exchange, its
   * reuse, a query stage over either, or a `GpuCustomShuffleReaderExec` — the placements
   * under which the sized exec itself retains host-serialized blocks.
   */
  private def isHostSideProducer(plan: SparkPlan): Boolean = plan match {
    case _: GpuShuffleExchangeExecBase | _: GpuCustomShuffleReaderExec => true
    case reused: ReusedExchangeExec => isHostSideProducer(reused.child)
    case bqse: ShuffleQueryStageExec => isHostSideProducer(bqse.plan)
    case _ => false
  }

  private def reshapeOf(joinType: JoinType): ReshapeSemantics = joinType match {
    case LeftOuter => ReshapeSemantics.Preserving1to1
    case _ => ReshapeSemantics.ChainFinal
  }

  override def compile(
      link: LinkPlan,
      spineOutput: Seq[Attribute],
      sourceIndex: Int): TaskChainStepFactory = {
    val sized = link.node.asInstanceOf[GpuShuffledAsymmetricHashJoinExec]
    // Probe keys bind against the spine input output; build keys against the link's
    // build-side output (the shuffle exchange's child output — the stock join binds the
    // same keys against the same attributes).
    val boundLeftKeys = GpuBindReferences.bindGpuReferencesNoMetrics(sized.leftKeys, spineOutput)
    val boundRightKeys = GpuBindReferences.bindGpuReferencesNoMetrics(
      sized.rightKeys, sized.right.output)
    val nullsEqual = GpuHashJoin.compareNullsEqual(sized.joinType, sized.rightKeys)
    // Per-node metric handles the step maintains, so per-join OP_TIME_NEW/NUM_OUTPUT_ROWS/
    // JOIN_TIME attribution survives the plan-preserving rewrite.
    val opTimeNew = sized.allMetrics(GpuMetric.OP_TIME_NEW)
    val numOutputRows = sized.gpuLongMetric(GpuMetric.NUM_OUTPUT_ROWS)
    val joinTime = sized.gpuLongMetric(GpuMetric.JOIN_TIME)
    val coalesceMetrics = sized.allMetrics ++
      Map(GpuMetric.NUM_INPUT_ROWS -> NoopMetric,
          GpuMetric.NUM_INPUT_BATCHES -> NoopMetric,
          GpuMetric.NUM_OUTPUT_BATCHES -> NoopMetric,
          GpuMetric.NUM_OUTPUT_ROWS -> NoopMetric)
    new SizedShuffledStepFactory(sized.joinType, boundLeftKeys, boundRightKeys, nullsEqual,
      sourceIndex, sized.left.output, sized.right.output,
      sized.leftKeys, sized.rightKeys, sized.condition, sized.gpuBatchSizeBytes,
      sized.partitionNumAmplification, sized.readOption,
      new RapidsConf(sized.conf).joinOuterMagnificationThreshold,
      opTimeNew, numOutputRows, joinTime, coalesceMetrics)
  }
}

/**
 * Serializable factory for the sized LO opener. The sizer runs at ZIP TIME (the wrapper's
 * zipPartitions hook) because it must probe BOTH raw iterators before the pipeline consumes
 * the spine; this factory is serializable only as the compile-time constant set the
 * zip-time hook needs.
 */
class SizedShuffledStepFactory(
    joinType: JoinType,
    boundLeftKeys: Seq[GpuExpression],
    boundRightKeys: Seq[GpuExpression],
    nullsEqual: Boolean,
    sourceIndex: Int,
    leftOutput: Seq[Attribute],
    rightOutput: Seq[Attribute],
    leftKeys: Seq[Expression],
    rightKeys: Seq[Expression],
    condition: Option[Expression],
    gpuBatchSizeBytes: Long,
    partitionNumAmplification: Double,
    readOption: CoalesceReadOption,
    magnificationThreshold: Int,
    opTimeNew: GpuMetric,
    numOutputRows: GpuMetric,
    joinTime: GpuMetric,
    coalesceMetrics: Map[String, GpuMetric]) extends TaskChainStepFactory {

  /**
   * Open the task-scoped chain step from a Chain outcome: build the hash over the
   * coalesced build batch (the sizer already picked BuildRight with a single-batch build)
   * and wrap it in the SAME step the classic shuffled link uses — one per-link probe/
   * advance contract, one step implementation.
   *
   * Ownership: `buildBatch` transfers to the returned step (closed with the pipeline
   * iterator); a failure before the step exists closes it here.
   */
  def openPrepared(
      opTime: GpuMetric,
      buildBatch: ColumnarBatch,
      buildStats: Option[JoinBuildSideStats]): TaskChainStep = {
    val builtBatch = withResource(buildBatch) { b =>
      LazySpillableColumnarBatch(b, s"chain_built_$sourceIndex")
    }
    // The stock sized join builds its hash under `BaseHashJoinIterator`'s retry scope
    // (the built batch checkpoints before the build and restores on a retryable OOM);
    // the sizer's own zip-time stats work is stock-equivalent and needs no retry here.
    // The chain's build is NOT inside any iterator's retry block (it runs at zip time),
    // so it carries its own `withRetryNoSplit`: a retryable OOM in the projection, the
    // native `HashBuild`, or the fallback `JoinBuildSideStats.fromTable` spills the built
    // batch and re-runs the whole build idempotently instead of failing the task.
    val step = try {
      withRetryNoSplit[TaskChainStep] {
        withRestoreOnRetry(builtBatch) {
          withResource(BroadcastJoinChainAdapter.projectProbeKeys(
            builtBatch, boundRightKeys)) { keysTable =>
            val hashBuild = OperatorChainOps.buildHash(keysTable, nullsEqual)
            // The magnification is the sizer's own stats when it computed them (the
            // distinct-count GPU work the stock sized join pays once per batch); a 0-row
            // build emits one row per probe row under LEFT_OUTER. `fromTable` allocates
            // GPU state and can throw a retryable OOM; on failure the freshly built hash
            // closes.
            val magnification = if (keysTable.getRowCount == 0) 1.0 else {
              closeOnExcept(hashBuild) { _ =>
                buildStats.map(_.streamMagnificationFactor)
                  .getOrElse(
                    JoinBuildSideStats.fromTable(keysTable).streamMagnificationFactor)
              }
            }
            new HashJoinChainStep(JoinChain.JOIN_LEFT_OUTER, boundLeftKeys, hashBuild,
              builtBatch, sourceIndex, magnification, opTimeNew, numOutputRows, joinTime)
          }
        }
      }
    } catch {
      // The retry machinery re-runs the build on every retryable OOM, so closing the built
      // batch INSIDE the retry scope would kill the handle a restore needs ("attempting to
      // materialize a closed handle"). The close fires only when the failure is FINAL (the
      // retry exhausted, or a non-retryable error) — on success the returned step owns the
      // batch (its close releases hashBuild + builtBatch).
      case t: Throwable =>
        builtBatch.close()
        throw t
    }
    // The build batch is re-pinned by the projection's getBatch above; hand it back to
    // the spiller before returning the step (the same pattern the broadcast factory
    // applies).
    builtBatch.allowSpilling()
    step
  }

  // The sizer consumes BOTH sides' raw iterators, so the wrapper calls preparePartition
  // at zip time; openTask never runs for this factory.
  override val needsPartitionZip: Boolean = true
  override val needsZipTimePrepare: Boolean = true

  override def openTask(opTime: GpuMetric,
      buildIter: => Iterator[ColumnarBatch]): TaskChainStep =
    throw new UnsupportedOperationException(
      "a sized link's step opens through preparePartition at zip time")

  override def preparePartition(opTime: GpuMetric, spineIter: Iterator[ColumnarBatch],
      buildIter: Iterator[ColumnarBatch]): SizedPartitionOutcome = {
    // The stock HostHostAsymmetricJoinSizer: both sides come from a shuffle under the
    // plugin's planning (the sized exec's isHostBatchProducer is true for both children
    // under the default optimizeShuffle planning). The sizer consumes the spine probe
    // iterator it needs and returns stream/build iterators wired to whatever it queued —
    // the SAME objects the stock exec's doSmallBuildJoin/doBigBuildJoin would consume.
    val sizer = new GpuShuffledAsymmetricHashJoinExec.HostHostAsymmetricJoinSizer(
      magnificationThreshold, readOption)
    val info = sizer.getJoinInfo(
      joinType, leftKeys, leftOutput, spineIter, rightKeys, rightOutput, buildIter,
      condition, gpuBatchSizeBytes, coalesceMetrics)
    info.buildSide match {
      case GpuBuildRight if info.buildSize <= gpuBatchSizeBytes =>
        // The natural build side won and fits one batch: coalesce it to the single batch
        // the chain's hash builds over (the stock doSmallBuildJoin's own GpuCoalesceIterator
        // step, minus the join iterator it would feed).
        val batch = NvtxIdWithMetrics(NvtxRegistry.BUILD_JOIN_TABLE, opTime) {
          val coalesced = new GpuCoalesceIterator(
            info.buildIter,
            info.exprs.buildTypes,
            RequireSingleBatch,
            numInputRows = NoopMetric,
            numInputBatches = NoopMetric,
            numOutputRows = NoopMetric,
            numOutputBatches = NoopMetric,
            collectTime = NoopMetric,
            concatTime = coalesceMetrics(GpuMetric.CONCAT_TIME),
            opTime = coalesceMetrics(GpuMetric.OP_TIME_LEGACY),
            opName = "chain sized build batch")
          if (coalesced.hasNext) {
            coalesced.next()
          } else {
            GpuColumnVector.emptyBatchFromTypes(info.exprs.buildTypes)
          }
        }
        SizedPartitionOutcome.Chain(batch, info.buildStats, info.streamIter)
      case _ =>
        // The sizer flipped the build side or the build overflows one batch: the stock
        // join iterator runs for this partition (the stock doSmallBuildJoin/
        // doBigBuildJoin wiring over the sizer's own info) and the chain streams its
        // output as the spine replacement.
        val stockOutput = GpuShuffledSizedHashJoinExec.createChainStockIterator(
          info, condition, gpuBatchSizeBytes, partitionNumAmplification, coalesceMetrics)
        SizedPartitionOutcome.StockFallback(stockOutput)
    }
  }
}

/**
 * The per-partition outcome of the sized sizer over one partition's raw iterators:
 * either the chain takes the join (the prebuilt hash over the sizer's coalesced build
 * batch) or the partition runs the stock join (its output streams as the spine).
 */
sealed trait SizedPartitionOutcome extends AutoCloseable

object SizedPartitionOutcome {
  /** The sizer kept BuildRight with a single-batch build: the chain takes the join. */
  final case class Chain(
      buildBatch: ColumnarBatch,
      buildStats: Option[JoinBuildSideStats],
      /** The sizer's stream iterator — the pipeline's spine source for this partition. */
      streamIter: Iterator[ColumnarBatch]) extends SizedPartitionOutcome {
    // OWNERSHIP: `openPrepared` consumes `buildBatch` (its withResource wrapper moves the
    // batch's refs into the LazySpillableColumnarBatch the step owns, and closes the raw
    // batch on any failure inside `openPrepared`). Closing here would double-close the
    // columns the step's wrapper still references — the batch must NOT be closed here.
    override def close(): Unit = { /* ownership moved with the step */ }
  }

  /** Any other sizer outcome: the stock join iterator's output replaces the spine. */
  final case class StockFallback(stockOutput: Iterator[ColumnarBatch])
      extends SizedPartitionOutcome {
    // The stock iterator is the pipeline's spine source — it is consumed (or abandoned
    // to its own task-completion hooks) like every other spine iterator; nothing to
    // close here. Draining it eagerly would race the pipeline's consumption.
    override def close(): Unit = { /* the batches carry their own ownership */ }
  }
}

/** Serializable factory; opens the task-scoped step per task. */
private[chain] class ShuffledJoinStepFactory(
    boundLeftKeys: Seq[GpuExpression],
    boundRightKeys: Seq[GpuExpression],
    nullsEqual: Boolean,
    joinKind: Int,
    buildSchema: StructType,
    sourceIndex: Int,
    opTimeNew: GpuMetric,
    numOutputRows: GpuMetric,
    joinTime: GpuMetric,
    targetBatchSize: Long,
    coalesceMetrics: Map[String, GpuMetric],
    readOption: CoalesceReadOption) extends TaskChainStepFactory {

  // The shuffled build is the co-partitioned shuffle output of the SAME spine partition;
  // the wrapper hands the task the build RDD's matching partition iterator.
  override val needsPartitionZip: Boolean = true

  override def openTask(opTime: GpuMetric,
      buildIter: => Iterator[ColumnarBatch]): TaskChainStep = {
    // Materialize the whole partition's build side into ONE batch through the STOCK SHJ
    // build preparation (`prepareBuildBatchesForJoin`): it detects the host-serialized
    // shuffle output the default `shuffledHashJoinOptimizeShuffle=true` planning produces
    // (`SerializedTableColumn`/Kudo) and picks the matching coalescing iterator, so the
    // chain consumes exactly what the stock join's build side reads. The eligibility gates
    // refuse any SHJ whose build side needs a null filter, so the plain
    // `RequireSingleBatch` goal replaces the stock inner-join filter goal, and
    // sub-partitioning is off: a build partition that cannot coalesce to one batch returns
    // the multi-batch branch the chain cannot express (the stock join's
    // `doJoinBySubPartition` has no chain-link shape) — a loud task failure instead of
    // silently probing a partial table. The stream iterator is empty: the chain streams
    // the spine itself; the semaphore-acquire path still runs inside the preparation.
    // `subPartConf=Some(false)` pins the stock preparation to the single-batch goal: the
    // chain ALWAYS needs the whole partition as one batch (its `RequireSingleBatch` goal
    // concats everything), so the stock heuristic that infers sub-partitioning from a
    // multi-batch shuffle output must not fire — the buffer hands over already-deserialized
    // GPU batches, the preparation would otherwise see "overflow" and take the
    // sub-partitioned branch the chain cannot express. A build partition that cannot fit
    // one batch fails the task loudly inside the concat, exactly the refusal semantics the
    // eligibility gates promised.
    val (buildData, _) = GpuShuffledHashJoinExec.prepareBuildBatchesForJoin(
      buildIter,
      Iterator[ColumnarBatch](),
      targetBatchSize,
      org.apache.spark.sql.rapids.execution.TrampolineUtil.toAttributes(buildSchema),
      RequireSingleBatch,
      Some(false),
      coalesceMetrics,
      readOption)
    val builtBatch = NvtxIdWithMetrics(NvtxRegistry.BUILD_JOIN_TABLE, opTime) {
      buildData match {
        case Left(singleBatch) => singleBatch
        case Right(_) =>
          // `prepareBuildBatchesForJoin` hands the multi-batch iterator back unclosed
          // (its contract passes ownership to the caller's sub-partitioning join), so
          // drain-and-close it before refusing.
          val leftovers = buildData.right.get
          leftovers.foreach(_.close())
          throw new IllegalStateException(
            "the chain build partition does not coalesce into a single batch; the " +
              "stock join's sub-partitioned build is not expressible as a chain link")
      }
    }
    // No allowSpilling here: the probe-key projection below immediately unspills the
    // batch it just spilled (one stream sync + spill round-trip wasted) — the final
    // allowSpilling after the projection hands the memory back instead.
    val built = LazySpillableColumnarBatch(builtBatch, s"chain_built_$sourceIndex")
    val step = closeOnExcept(built) { _ =>
      withResource(BroadcastJoinChainAdapter.projectProbeKeys(built, boundRightKeys)) {
        keysTable =>
          val hashBuild = OperatorChainOps.buildHash(keysTable, nullsEqual)
          val magnification = if (keysTable.getRowCount == 0) {
            if (joinKind == JoinChain.JOIN_LEFT_OUTER) 1.0 else 0.0
          } else {
            // fromTable allocates GPU state and can throw a retryable OOM; on failure the
            // freshly built hash must close (the built batch and the key projection close
            // via the enclosing closeOnExcept/withResource).
            closeOnExcept(hashBuild) { _ =>
              JoinBuildSideStats.fromTable(keysTable).streamMagnificationFactor
            }
          }
          new HashJoinChainStep(joinKind, boundLeftKeys, hashBuild, built,
            sourceIndex, magnification, opTimeNew, numOutputRows, joinTime)
      }
    }
    built.allowSpilling()
    step
  }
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
              bhj, OperatorKind.JoinOp, reshapeOf(bhj.joinType), bhj.left, bhj.right, role))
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

  // P2-3: every task over the same broadcast payload re-ran `JoinBuildSideStats.fromTable`
  // (a distinct-count GPU reduction + D2H sync) for stats that never change — the payload is
  // immutable and the key binding is fixed at compile time. The cache is per-JVM (each
  // executor deserializes its own object copy); entries are keyed by the broadcast id and
  // the bound build keys, and capped so a long-lived JVM cannot grow it unboundedly.
  private val broadcastStatsCache =
    mutable.LinkedHashMap.empty[(Int, Seq[GpuExpression], Boolean), JoinBuildSideStats]

  /** Observability seam (tests): the number of cache entries the P2-3 stats cache holds. */
  def statsCacheSize: Int = synchronized(broadcastStatsCache.size)

  /**
   * The build-side stats for one broadcast payload, computed once per JVM per payload.
   * `compute` runs the GPU work (`JoinBuildSideStats.fromTable`) and must be called with
   * the key table still open; the cache only stores the immutable result.
   */
  private[chain] def cachedBuildStats(
      broadcastId: Int,
      boundKeys: Seq[GpuExpression],
      nullsEqual: Boolean,
      compute: => JoinBuildSideStats): JoinBuildSideStats = synchronized {
    val key = (broadcastId, boundKeys, nullsEqual)
    broadcastStatsCache.get(key).getOrElse {
      val stats = compute
      broadcastStatsCache.put(key, stats)
      if (broadcastStatsCache.size > 128) {
        broadcastStatsCache.remove(broadcastStatsCache.head._1)
      }
      stats
    }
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
    val broadcastExchange = resolveBuildExchange(bhj.right).getOrElse(
      throw new IllegalStateException(
        s"chain build child is not a broadcast exchange: ${bhj.right.nodeName}"))
    val buildBroadcast: Broadcast[Any] = broadcastExchange.executeColumnarBroadcast[Any]()
    val buildSchema: StructType = bhj.right.schema
    // The stats cache key binds the broadcast payload to the exact build keys this link
    // projects: two links over one payload with different keys cache separately (their
    // distinct counts can differ).
    val cachedStatsKey = (broadcastExchange.id, boundRightKeys, nullsEqual)
    // Per-node metric handles the step maintains, so per-join OP_TIME_NEW/NUM_OUTPUT_ROWS/
    // JOIN_TIME attribution survives the plan-preserving rewrite.
    val opTimeNew = bhj.allMetrics(GpuMetric.OP_TIME_NEW)
    val numOutputRows = bhj.gpuLongMetric(GpuMetric.NUM_OUTPUT_ROWS)
    val joinTime = bhj.gpuLongMetric(GpuMetric.JOIN_TIME)
    new BroadcastJoinStepFactory(boundLeftKeys, boundRightKeys, nullsEqual, joinKind,
      buildBroadcast, buildSchema, sourceIndex, opTimeNew, numOutputRows, joinTime,
      cachedStatsKey)
  }

  /**
   * Build the probe keys for one spine batch. The native probe resolves every chain row
   * through the fact axis to a SPINE SOURCE row and hashes the key table at that resolved
   * position, so probe keys must be produced in spine row space from the raw batch — never
   * gathered to chain rows.
   *
   * The fast path serves the dominant equi-join shape (every key a plain `GpuBoundReference`
   * over the batch's own columns) without the full `GpuProjectExec.project` pipeline: a
   * `Table` over the referenced columns directly. `Table`'s constructor takes its own
   * refcount per adopted column, so the wrapper batch's vectors are only borrowed and the
   * returned table is the caller's to close — the same ownership the `GpuProjectExec`
   * path hands back through `GpuColumnVector.from`.
   */
  private[chain] def projectProbeKeys(
      spineBatch: LazySpillableColumnarBatch,
      boundKeys: Seq[GpuExpression]): ai.rapids.cudf.Table = {
    val batch = spineBatch.getBatch
    val ordinals = boundKeys.foldLeft(Option(Seq.empty[Int]): Option[Seq[Int]]) {
      case (acc, GpuBoundReference(ordinal, _, _)) if acc.isDefined &&
          ordinal >= 0 && ordinal < batch.numCols() => Some(acc.get :+ ordinal)
      case _ => None
    }
    ordinals match {
      case Some(ords) =>
        // The returned Table OWNS its per-column refcounts; the caller closes it (the
        // same ownership the GpuProjectExec path hands back through
        // GpuColumnVector.from).
        new ai.rapids.cudf.Table(ords.map(i => batch.column(i)
          .asInstanceOf[GpuColumnVector].getBase): _*)
      case None =>
        withResource(GpuProjectExec.project(batch, boundKeys)) { keyBatch =>
          GpuColumnVector.from(keyBatch)
        }
    }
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
    joinTime: GpuMetric,
    statsCacheKey: (Int, Seq[GpuExpression], Boolean)) extends TaskChainStepFactory {

  // The broadcast payload is global; the partition-zipped build iterator is never consumed.
  override def openTask(opTime: GpuMetric,
      buildIter: => Iterator[ColumnarBatch]): TaskChainStep = {
    val batch = NvtxIdWithMetrics(NvtxRegistry.BUILD_JOIN_TABLE, opTime) {
      GpuBroadcastHelper.getBroadcastBatch(buildBroadcast, buildSchema)
    }
    // No allowSpilling here: the probe-key projection below immediately unspills the
    // batch it just spilled (one stream sync + spill round-trip wasted) — the final
    // allowSpilling after the projection hands the memory back instead.
    val builtBatch = LazySpillableColumnarBatch(batch, s"chain_built_$sourceIndex")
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
          // emits none. `fromTable` allocates GPU state and can throw a retryable OOM; on
          // failure the freshly built hash must close (the same close the shuffled step's
          // open applies — one bug-fix surface per step kind).
          val magnification = if (keysTable.getRowCount == 0) {
            if (joinKind == JoinChain.JOIN_LEFT_OUTER) 1.0 else 0.0
          } else {
            closeOnExcept(hashBuild) { _ =>
              BroadcastJoinChainAdapter.cachedBuildStats(
                statsCacheKey._1, statsCacheKey._2, statsCacheKey._3,
                JoinBuildSideStats.fromTable(keysTable)).streamMagnificationFactor
            }
          }
          new HashJoinChainStep(joinKind, boundLeftKeys, hashBuild, builtBatch,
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
 * The task-scoped hash-join step shared by every join-link adapter (broadcast, classic
 * shuffled, sized). Owns its `HashBuild` and build batch; closed once by the pipeline
 * iterator (never by the batch state), so a per-batch state close cannot destroy the next
 * spine batch's build. Probe keys come from the raw spine batch in spine row space (the
 * native probe resolves chain rows back to spine rows before hashing the key table); the
 * work is timed on the owning stock node's OP_TIME_NEW so per-join attribution survives
 * the rewrite (the wrapper's tracking RDD subtracts the descendant deltas).
 */
private[chain] class HashJoinChainStep(
    joinKind: Int,
    boundLeftKeys: Seq[GpuExpression],
    hashBuild: JoinChain.HashBuild,
    builtBatch: LazySpillableColumnarBatch,
    sourceIndex: Int,
    override val magnification: Double,
    opTimeNew: GpuMetric,
    numOutputRows: GpuMetric,
    joinTime: GpuMetric) extends TaskChainStep {

  override def isReshaping: Boolean = joinKind == JoinChain.JOIN_INNER

  override def sourceBatch: Option[LazySpillableColumnarBatch] = Some(builtBatch)

  override def applyBatch(state: ActiveChainState): Unit = {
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
