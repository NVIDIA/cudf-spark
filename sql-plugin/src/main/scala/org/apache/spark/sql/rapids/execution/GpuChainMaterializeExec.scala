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

import scala.collection.mutable

import ai.rapids.cudf.{Table => CudfTable}
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.{withRestoreOnRetry, withRetryNoSplit}
import com.nvidia.spark.rapids.SpillPriorities
import com.nvidia.spark.rapids.SplittableJoinIterator.PreparedJoinBatch
import com.nvidia.spark.rapids.chain.{ActiveChainState, ChainLinkAdapter,
  OperatorChainOps, OperatorChainRule, ReshapeSemantics, SizedPartitionOutcome,
  SizedShuffledStepFactory, TaskChainStep, TaskChainStepFactory}
import com.nvidia.spark.rapids.jni.GpuOOM
import com.nvidia.spark.rapids.lore.GpuLore
import com.nvidia.spark.rapids.shims.ShimUnaryExecNode

import org.apache.spark.TaskContext
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.expressions.{Attribute, SortOrder}
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * The plan-preserving unary boundary of an operator chain (Design C). The stock plan tree stays
 * fully intact beneath this node — every join remains its exact stock exec with its own
 * explain entry, metrics, and identity — and this node compiles the eligible subtree into one
 * `ChainPipelineIterator` at execution time, replacing the per-join re-gather of the whole
 * spine with a single boundary materialization per batch.
 *
 * The subtree is re-validated LIVE in `internalDoExecuteColumnar`, never frozen at rule time:
 * any post-rule rewrite (exchange reuse substitution, AQE query-stage wrapping, LORE dump
 * tags) is picked up, and any interior node the adapters no longer admit falls the whole node
 * back to the stock `child.executeColumnar()` path.
 *
 * @param child the top of the eligible chain subtree (an unmodified stock exec tree)
 * @param chainLength number of links the rule verified at rewrite time; explain-only
 */
case class GpuChainMaterializeExec(
    child: SparkPlan,
    chainLength: Int) extends ShimUnaryExecNode with GpuExec {

  import GpuMetric._
  import GpuChainMaterializeExec._

  override lazy val additionalMetrics: Map[String, GpuMetric] = Map(
    OP_TIME_LEGACY -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_OP_TIME_LEGACY),
    CHAIN_GATHER_TIME -> createNanoTimingMetric(DEBUG_LEVEL,
      GpuChainMaterializeExec.DESCRIPTION_CHAIN_GATHER_TIME))

  // The wrapper is a transparent pass-through for schema and partitioning: the compiled chain
  // emits exactly the subtree's columns in the subtree's order, and the chain preserves the
  // spine's partitioning (join links consume broadcasts, not the stream partitioning). The
  // stock GPU join execs claim no output ordering, so the child's Nil claim flows through.
  override def output: Seq[Attribute] = child.output
  override def outputPartitioning: Partitioning = child.outputPartitioning
  override def outputOrdering: Seq[SortOrder] = child.outputOrdering
  // The wrapper makes no batching guarantee of its own; the boundary emits per-spine-batch.
  override def outputBatching: CoalesceGoal = null
  override def withNewChildInternal(newChild: SparkPlan): SparkPlan =
    copy(child = newChild)
  override def simpleString(maxFields: Int): String =
    s"$nodeName(links=$chainLength)"
  override protected def doExecute(): RDD[org.apache.spark.sql.catalyst.InternalRow] =
    throw new IllegalStateException("Row-based execution should not occur for this plan")

  override def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    // Live re-validation over the CURRENT child tree: picks up post-rule ReusedExchangeExec
    // substitutions with accurate key binding and refuses any subtree the adapters no longer
    // admit, falling back to the stock execution path.
    OperatorChainRule.analyze(child) match {
      case Right(shape) if !hasInteriorLoreTag(child) =>
        executeChain(shape)
      case _ =>
        child.executeColumnar()
    }
  }

  /** LORE dump tags on any interior node bypass the chain (the dump must see real joins). */
  private def hasInteriorLoreTag(plan: SparkPlan): Boolean = {
    var tagged = false
    plan foreach { node =>
      if (!tagged && (node.getTagValue(GpuLore.LORE_DUMP_RDD_TAG).isDefined ||
          node.getTagValue(GpuLore.LORE_DUMP_PATH_TAG).isDefined)) {
        tagged = true
      }
    }
    tagged
  }

  private def executeChain(
      shape: OperatorChainRule.ChainShape): RDD[ColumnarBatch] = {
    // Compile each link through the adapter registry on the driver; a compile failure means a
    // post-rule drift the live analysis could not see, and the stock path wins.
    val stepFactories = ChainPipelineCompiler.compile(shape) match {
      case Some(factories) => factories
      case None => return child.executeColumnar()
    }

    val spineRdd = shape.spine.executeColumnar()
    val spineOutput = shape.spine.output

    // Everything the task closure references is materialized HERE on the driver: metrics
    // handles from this exec, conf-derived join options, the output schema, and the source
    // bindings. The zipped RDD's lambdas below capture ONLY these plain values (plus the
    // step factories and the by-index build map), so no `SparkPlan`, no live conf, and no
    // `this` crosses into task serialization.
    val numOutputRows = gpuLongMetric(NUM_OUTPUT_ROWS)
    val numOutputBatches = gpuLongMetric(NUM_OUTPUT_BATCHES)
    val opTime = gpuLongMetric(OP_TIME_LEGACY)
    val chainGatherTime = gpuLongMetric(CHAIN_GATHER_TIME)
    val targetBatchSize = RapidsConf.GPU_BATCH_SIZE_BYTES.get(conf)
    val joinOptions = RapidsConf.getJoinOptions(conf, targetBatchSize)
    val outputTypes = child.output.map(_.dataType).toArray
    val (bindingSources, bindingColumns, hasFact) =
      GpuChainMaterializeExec.computeBindings(spineOutput, shape.links)
    val pipelineArgs = PipelineArgs(
      spineOutput, outputTypes, bindingSources, bindingColumns, hasFact,
      stepFactories, joinOptions, numOutputRows, numOutputBatches, opTime,
      chainGatherTime)

    // A partition-zipped factory (the shuffled opener) consumes the co-partitioned shuffle
    // output of the SAME spine partition. Spark's QueryExecution pipeline runs
    // EnsureRequirements BEFORE the plugin's columnar rule (the chain hook sits inside
    // that rule), so the exchanges satisfying the opener's `requiredChildDistribution`
    // (the spine key's hash partitioning on BOTH children) are already in the wrapped
    // subtree: the spine stage and the build side are both reads of exchanges keyed by the
    // same hash partitioning, and partition k of each side holds the same key space — the
    // same guarantee the stock join's `zipPartitions` relies on. `zipPartitions` wires the
    // build RDDs into the output RDD's DEPENDENCIES as narrow OneToOneDependencies, so the
    // DAGScheduler schedules every upstream shuffle stage (a bare `mapPartitions` closure
    // never does) and the build RDDs' `@transient` state re-derives per task through the
    // normal dependency path instead of surviving a closure serialization. Per-partition
    // expression equality is what EnsureRequirements itself enforces; the partition-COUNT
    // equality is asserted here as the alignment guard.
    // The compiler emits exactly one factory per link in spine order, so the factory index
    // IS the link index; assert it so a future compiler drift fails loudly instead of
    // handing a link the wrong build side.
    require(stepFactories.length == shape.links.length,
      s"the chain compiled ${stepFactories.length} step factories for " +
        s"${shape.links.length} links; the compiler and the shape disagree")
    // P0-2: the build RDDs and any build data types are derived HERE on the driver — the
    // zipPartitions lambdas below capture only plain values, never the `ChainShape` plan
    // tree (the replay buffer carries the batch shapes themselves; no type list is needed).
    val buildSides = stepFactories.zipWithIndex.collect {
      case (factory, i) if factory.needsPartitionZip && !factory.needsZipTimePrepare =>
        val buildRdd = shape.links(i).buildSide.executeColumnar()
        // Fail fast on a partition-count mismatch: a build RDD misaligned with the spine
        // stage means EnsureRequirements did not place the co-partitioned exchanges as
        // assumed, and per-partition probing would silently read the wrong key space.
        require(buildRdd.partitions.length == spineRdd.partitions.length,
          s"chain build side has ${buildRdd.partitions.length} partitions but the spine " +
            s"stage has ${spineRdd.partitions.length}; the shuffled opener's build side " +
            "is not co-partitioned with the spine")
        (i, buildRdd)
    }
    // The chain admits ONE opener, so at most one factory is partition-zipped; the zipped
    // build iterator is buffered ONCE per task into a replayable partition buffer, and the
    // provider hands every open (including an OOM retry's replayed one) a FRESH
    // materializing iterator over the buffer — replay reads the already-fetched data
    // instead of re-consuming a single-pass zipped iterator or re-issuing the shuffle read.
    val sizedOpenerIdx = stepFactories.indexWhere(_.needsZipTimePrepare)
    // A sized opener must be the chain's FIRST link: the sizer decides the build side per
    // partition, and only the opener slot runs before the pipeline consumes the spine. A
    // deeper zip-time factory would consume build iterators the pipeline also probes —
    // compiler drift must fail loudly here, not silently mis-pair build sides.
    require(sizedOpenerIdx < 1,
      s"chain compiled a zip-time-prepare factory at index $sizedOpenerIdx; only the " +
        "opener slot (index 0) can run the zip-time sizer")
    val sizedOpenerFactory = if (sizedOpenerIdx == 0) Some(stepFactories.head) else None
    (sizedOpenerFactory, buildSides.toList) match {
      case (Some(sized), Nil) if sizedOpenerIdx == 0 =>
        // The sized opener runs the sizer over BOTH raw iterators at zip time; the
        // pipeline consumes the outcome's stream source (the sizer's own stream iterator,
        // or the stock join's output on a fallback partition). The opener's per-link
        // build source disappears: a chained sized opener contributes its build batch
        // through the step, not the boundary's source list.
        val sizedFactory = sized.asInstanceOf[SizedShuffledStepFactory]
        spineRdd.zipPartitions(
          shape.links(sizedOpenerIdx).buildSide.executeColumnar()) {
          (spineIter, buildIter) =>
            val outcome = sizedFactory.preparePartition(
              opTime, spineIter, buildIter)
            try {
              GpuChainMaterializeExec.runPreparedPipelineIterator(
                pipelineArgs, outcome, sizedOpenerIdx)
            } finally {
              outcome.close()
            }
        }
      case (None, Nil) =>
        spineRdd.mapPartitions { spineIter =>
          GpuChainMaterializeExec.runPipelineIterator(
            pipelineArgs, spineIter, _ => Iterator[ColumnarBatch]())
        }
      case (None, Seq((openerIdx, buildRdd))) =>
        spineRdd.zipPartitions(buildRdd) { (spineIter, buildIter) =>
          val buffer = new ChainBuildPartitionBuffer(
            buildIter, TaskContext.get().partitionId())
          GpuChainMaterializeExec.runPipelineIterator(pipelineArgs, spineIter, i =>
            if (i == openerIdx) buffer.replay else Iterator[ColumnarBatch]())
        }
      case _ =>
        // Only the opener role is partition-zipped (one per chain); more is a compiler
        // drift that must fail loudly, not silently mis-pair build sides.
        throw new IllegalStateException(
          s"chain compiled ${buildSides.length} partition-zipped factories; the " +
            "chain admits at most one opener")
    }
  }

}

object GpuChainMaterializeExec {
  val CHAIN_GATHER_TIME = "chainGatherTime"
  val DESCRIPTION_CHAIN_GATHER_TIME = "Time spent gathering chained join output"

  /**
   * Run the chain pipeline over the given spine iterator, handing factory `i` the build
   * iterator `buildIterOf(i)` for its partition-zipped build side (an empty iterator for
   * broadcast factories, which read a global payload instead). `args` carries every
   * driver-computed value the task closure needs — metrics handles, conf-derived join
   * options, output schema, source bindings — so the closure the RDD ships to executors
   * references only serializable task values, never the exec's `SparkPlan` graph or a live
   * conf.
   */
  private[execution] def runPipelineIterator(
      args: PipelineArgs,
      spineIter: Iterator[ColumnarBatch],
      buildIterOf: Int => Iterator[ColumnarBatch]): Iterator[ColumnarBatch] =
    new ChainPipelineIterator(
      spineIter,
      args.spineOutput,
      args.stepFactories,
      args.outputTypes,
      args.hasFact,
      args.bindingSources,
      args.bindingColumns,
      args.joinOptions,
      args.opTime,
      args.chainGatherTime,
      buildIterOf).map { cb =>
      args.numOutputRows += cb.numRows()
      args.numOutputBatches += 1
      cb
    }

  /**
   * Run the chain pipeline over a SIZED opener's zip-time outcome. Chain mode: the
   * pipeline's spine source is the sizer's own stream iterator and the pre-built opener
   * step rides the `preopened` array (the sized factory's `openTask` cannot run lazily —
   * its build batch exists NOW, not behind a replayable provider). Stock-fallback mode:
   * the stock join iterator's output replaces the spine for this partition; the compiled
   * bindings remap because the stock output schema is `left.output ++ right.output`
   * (LeftOuter keeps `left ++ right` order — GpuHashJoin.output) while the chain's source
   * numbering had the opener's build as source 1 and the dims from source 2: source 1 maps
   * to source 0 at `leftLen + col`; sources >1 shift down by one; the dim probe keys'
   * `GpuBoundReference` ordinals need NO remap (the left columns occupy the same leading
   * ordinals in `left.output ++ right.output`).
   */
  private[execution] def runPreparedPipelineIterator(
      args: PipelineArgs,
      outcome: SizedPartitionOutcome,
      openerIdx: Int): Iterator[ColumnarBatch] = outcome match {
    case SizedPartitionOutcome.Chain(buildBatch, buildStats, streamIter) =>
      val openerStep = {
        // The build batch transfers to the step (closed with the pipeline iterator).
        val factory = args.stepFactories(openerIdx)
          .asInstanceOf[SizedShuffledStepFactory]
        factory.openPrepared(args.opTime, buildBatch, buildStats)
      }
      val preopened = Array.fill(args.stepFactories.length)(None: Option[
        TaskChainStep])
      preopened(openerIdx) = Some(openerStep)
      // The preopened step is live the moment it exists; the iterator's constructor (and
      // the `.map` wrapper below it) may throw before `TaskAutoCloseableResource`
      // registers the task-completion close, so the construction itself must carry the
      // failure close.
      closeOnExcept(openerStep) { _ =>
        new ChainPipelineIterator(
          streamIter,
          args.spineOutput,
          args.stepFactories,
          args.outputTypes,
          args.hasFact,
          args.bindingSources,
          args.bindingColumns,
          args.joinOptions,
          args.opTime,
          args.chainGatherTime,
          preopened = preopened).map { cb =>
          args.numOutputRows += cb.numRows()
          args.numOutputBatches += 1
          cb
        }
      }
    case SizedPartitionOutcome.StockFallback(stockOutput) =>
      // Remap the boundary bindings for the stock output's schema (see the doc above).
      val leftLen = args.spineOutput.length
      val remappedSources = args.bindingSources.map { src =>
        if (src == 1) 0 else if (src > 1) src - 1 else src
      }
      val remappedColumns = args.bindingColumns.zip(args.bindingSources).map {
        case (col, src) => if (src == 1) leftLen + col else col
      }
      // Only the dim steps remain: the opener factory is dropped for this partition.
      val dimFactories = args.stepFactories.zipWithIndex
        .filterNot(_._2 == openerIdx).map(_._1)
      val preopened = Array.fill(dimFactories.length)(None: Option[
        TaskChainStep])
      new ChainPipelineIterator(
        stockOutput,
        args.spineOutput,
        dimFactories,
        args.outputTypes,
        hasFactJoin = false,
        remappedSources,
        remappedColumns,
        args.joinOptions,
        args.opTime,
        args.chainGatherTime,
        preopened = preopened).map { cb =>
        args.numOutputRows += cb.numRows()
        args.numOutputBatches += 1
        cb
      }
  }

  /**
   * The serializable driver-side pipeline parameters. `GpuMetric` handles are Spark
   * `AccumulatorV2` wrappers (serializable, task-scoped updates); `JoinOptions` is a plain
   * case class. Nothing here references a `SparkPlan`.
   */
  private[execution] case class PipelineArgs(
      spineOutput: Seq[Attribute],
      outputTypes: Array[DataType],
      bindingSources: Array[Int],
      bindingColumns: Array[Int],
      hasFact: Boolean,
      stepFactories: Seq[TaskChainStepFactory],
      joinOptions: JoinOptions,
      numOutputRows: GpuMetric,
      numOutputBatches: GpuMetric,
      opTime: GpuMetric,
      chainGatherTime: GpuMetric) extends Serializable

  /**
   * The boundary's source bindings, computed on the driver: output column j gathers source
   * `bindingSources(j)` column `bindingColumns(j)`. Sources: 0 = spine stream, 1 = the
   * opening build side (when the chain owns the inner join), then each dim build side — the
   * replaced join stack's output in chain order.
   */
  private[execution] def computeBindings(
      spineOutput: Seq[Attribute],
      links: Seq[com.nvidia.spark.rapids.chain.OperatorChainRule.LinkPlan])
      : (Array[Int], Array[Int], Boolean) = {
    // The bindings: output column j gathers source bindingSources(j) column bindingColumns(j).
    // Sources: 0 = spine stream, 1 = the opening build side (when the chain owns the inner
    // join), then each dim build side — the replaced join stack's output in chain order.
    val hasFact = links.headOption.exists(_.reshape == ReshapeSemantics.Reshaping)
    val spineLen = spineOutput.length
    val bindingSourcesB = mutable.ArrayBuffer.empty[Int]
    val bindingColumnsB = mutable.ArrayBuffer.empty[Int]
    Seq.range(0, spineLen).foreach { c =>
      bindingSourcesB += 0
      bindingColumnsB += c
    }
    if (hasFact) {
      val buildLen = links.head.buildSide.output.length
      Seq.range(0, buildLen).foreach { c =>
        bindingSourcesB += 1
        bindingColumnsB += c
      }
    }
    // Dim build sides start at source 2 (after spine and the opener build) when the chain
    // owns the inner join; 1 otherwise.
    val dimStart = if (hasFact) 2 else 1
    links.drop(if (hasFact) 1 else 0).zipWithIndex.foreach { case (link, i) =>
      val buildLen = link.buildSide.output.length
      Seq.range(0, buildLen).foreach { c =>
        bindingSourcesB += dimStart + i
        bindingColumnsB += c
      }
    }
    (bindingSourcesB.toArray, bindingColumnsB.toArray, hasFact)
  }
}

/**
 * A per-task replayable buffer over one partition-zipped build side. Spark's
 * `zipPartitions` hands the build side a single-pass position-sensitive iterator, but the
 * pipeline's by-name `buildIterOf(i)` must produce a FULL-partition iterator on EVERY open —
 * including an OOM retry's replayed one — so the partition is drained exactly once (the same
 * buffering the stock sized join does before entering its retry block) and every open
 * replays from the retained blocks. The buffer holds each arriving batch in the shape it
 * arrived in: a host-serialized shuffle block stays HOST memory as a
 * `SpillableHostConcatResult` (the eager per-block GPU conversion the first cut paid —
 * 2B H2D copies, B assembly kernels, B stream syncs, and the GPU semaphore grabbed before
 * any spine IO — is gone; the deserialization/coalescing now runs inside the stock
 * `prepareBuildBatchesForJoin` on each open, exactly where the stock join's build read does
 * it), while an already-GPU batch (UCX shuffle, test RDDs) has no host-side representation
 * and retains as a `SpillableColumnarBatch` — the first cut's cost, unchanged. The blocks
 * live for the whole task (closed by the task-completion hook): the step's
 * `LazySpillableColumnarBatch` takes its own reference, so a closed batch state or a failed
 * open never destroys a later open's replay source, and the shuffle blocks are read once
 * (no re-fetch, no double-counted shuffle metrics).
 *
 * Ownership per entry: the buffer holds its retained handle for the task; `replay` hands
 * out fresh batches (a host view's `toBatch` materializes with an incRef the consumer's
 * close drops; a GPU copy's `getColumnarBatch` incRefs the same way), and the consumer
 * closes each — the stock coalescer takes the copy's ownership inside its own
 * `SpillableColumnarBatch` wrapping. The open's materialize is deliberately NOT wrapped in
 * a retry that closes its input: a retained block closed by such a wrapper on an unhandled
 * OOM would poison every later replay; a `GpuRetryOOM` instead propagates to the caller's
 * own retry block, whose replayed open materializes fresh batches from the still-intact
 * buffer.
 */
private[execution] class ChainBuildPartitionBuffer(
    partitionIter: Iterator[ColumnarBatch],
    partitionIdx: Int)
    extends TaskAutoCloseableResource {

  // One entry per arriving batch, in arrival order: Left = a host-serialized shuffle
  // block (retained WITHOUT GPU conversion — the production shape), Right = an
  // already-GPU batch (UCX shuffle, test RDDs; retained in the spill framework).
  private val retained: mutable.Queue[Either[SpillableHostConcatResult,
    SpillableColumnarBatch]] = mutable.Queue.empty

  // Drain the partition up front, retaining each batch in the shape it arrived in: a
  // single-column serialized-table batch (the production shape under
  // `shuffledHashJoinOptimizeShuffle=true`) retains as HOST spillable memory — NO GPU
  // conversion, no semaphore, no per-block sync — while an already-GPU batch retains in
  // the spill framework exactly as the first cut did. The deserialization/coalescing of
  // the host shape runs inside the stock `prepareBuildBatchesForJoin` on each open, where
  // the stock join's build read does it. On failure close what was buffered — the zipped
  // iterator cannot be resumed, so the task fails into Spark's own task retry.
  try {
    while (partitionIter.hasNext) {
      val next = partitionIter.next()
      val isSerialized = next.numCols() == 1 && (next.column(0)
        .isInstanceOf[SerializedTableColumn] ||
        next.column(0).isInstanceOf[KudoSerializedTableColumn])
      retained += (
        if (isSerialized) {
          // The host result owns the serialized buffer (an extra refcount for the Cudf
          // variant); the zipped batch itself is drained — its only other content is the
          // wrapper column, which dies with the batch.
          Left(withResource(next)(SpillableHostConcatResult.from))
        } else {
          Right(SpillableColumnarBatch(next, SpillPriorities.ACTIVE_BATCHING_PRIORITY))
        })
    }
  } catch {
    case t: Throwable =>
      closeRetained()
      throw t
  }

  /**
   * A fresh single-pass iterator over the retained results in arrival order; every call
   * (including an OOM retry's replayed open) replays the WHOLE partition from the top.
   * Each yielded batch is the caller's to close (a host view's close drops the
   * materialized refcount; a GPU copy's close drops the spillable copy's ref).
   */
  def replay: Iterator[ColumnarBatch] = retained.iterator.map {
    case Left(host) => host.toBatch
    case Right(gpu) => gpu.getColumnarBatch()
  }

  // Scala 2.12's `Either.foreach` is RIGHT-biased: a `foreach(_.foreach(_.close()))`
  // teardown closes only the `Right` GPU entries and silently skips every `Left`
  // `SpillableHostConcatResult` — each of which owns a spill-framework host buffer —
  // leaking them on success, failure, and task completion alike. Both sides close
  // explicitly here.
  private def closeRetained(): Unit = {
    // safeClose per entry: a close that throws must not skip the remaining retained
    // handles (the queue teardown runs on failure paths where throws are expected).
    retained.foreach(_.fold(_.safeClose(), _.safeClose()))
    retained.clear()
  }

  override def close(): Unit = {
    if (!closed) {
      closeRetained()
      super.close()
    }
  }
}

/**
 * The placeholder "built batch" the pipeline iterator's base class closes unconditionally
 * but never reads: the chain's build batches are task-scoped step resources, so the
 * base-class slot is dead. Allocates nothing; a read is a pipeline bug and throws loudly.
 */
private[execution] object NoopBuiltBatch extends LazySpillableColumnarBatch {
  override val numRows: Int = 0
  override val numCols: Int = 0
  override val deviceMemorySize: Long = 0L
  override val dataTypes: Array[DataType] = Array.empty
  override def getBatch: ColumnarBatch =
    throw new IllegalStateException("the chain's placeholder built batch is never read")
  override def releaseBatch(): ColumnarBatch = getBatch
  override def allowSpilling(): Unit = {}
  override def checkpoint(): Unit = {}
  override def restore(): Unit = {}
  override def close(): Unit = {}
}

/**
 * Driver-side compilation of a verified `ChainShape` into the task factories the wrapper's RDD
 * consumes. One factory per link, compiled through the adapter registry — the genericity seam:
 * new operator kinds plug in here without touching the exec or the pipeline iterator. Source
 * indices follow the chain's axes: 0 = the spine stream, then each link's build side in spine
 * order; the boundary bindings are the identity over that order (the replaced join stack's
 * output is spine columns, then each build side's columns in spine order).
 */
private[execution] object ChainPipelineCompiler {

  /**
   * Compile `shape`'s links in spine order, or None when any link has no adapter (a
   * post-rule drift between rewrite-time and execute-time validation makes the caller
   * fall back to stock execution). The eligibility itself was verified by the SAME
   * `analyze` call that produced this shape, moments earlier on the same immutable tree —
   * re-running the per-link gates here duplicated that work on the hot path (the gates
   * are deterministic, so the re-check could never disagree).
   */
  def compile(shape: OperatorChainRule.ChainShape): Option[Seq[TaskChainStepFactory]] = {
    val spineOutput = shape.spine.output
    val stepFactories = mutable.ListBuffer.empty[TaskChainStepFactory]
    var sourceIndex = 1
    var ok = true
    val linkIter = shape.links.iterator
    while (ok && linkIter.hasNext) {
      val link = linkIter.next()
      ChainLinkAdapter.ownerOf(link.node) match {
        case Some(a) =>
          stepFactories += a.compile(link, spineOutput, sourceIndex)
          sourceIndex += 1
        case None => ok = false
      }
    }
    if (ok) Some(stepFactories.toList) else None
  }
}

/**
 * The per-partition pipeline iterator: owns the task-scoped steps and each spine batch's chain
 * state, runs every link through its adapter step, and materializes the boundary through the
 * ONE native `materialize` call. Split/OOM handling comes from `SplittableJoinIterator`; on a
 * `GpuSplitAndRetryOOM` at ANY link or at the boundary, the whole batch state closes and the
 * RAW spine batch is split and replayed through the full chain — the recovery the carrier-based
 * designs could not express.
 */
private[execution] class ChainPipelineIterator(
    spineIter: Iterator[ColumnarBatch],
    streamAttributes: Seq[Attribute],
    stepFactories: Seq[TaskChainStepFactory],
    chainOutputTypes: Array[DataType],
    hasFactJoin: Boolean,
    bindingSources: Array[Int],
    bindingColumns: Array[Int],
    joinOptions: JoinOptions,
    opTime: GpuMetric,
    chainGatherTime: GpuMetric,
    buildIterOf: Int => Iterator[ColumnarBatch] = _ => Iterator[ColumnarBatch](),
    preopened: Array[Option[TaskChainStep]] = Array.empty)
    extends SplittableJoinIterator[PreparedJoinBatch](
      NvtxRegistry.JOIN_GATHER,
      // The stream wrapper takes its own reference via incRefCounts and the incoming batch is
      // closed here — the same ownership the stock joins hand to SplittableJoinIterator.
      spineIter.map { cb =>
        withResource(cb) { batch =>
          LazySpillableColumnarBatch(batch, "chain_spine_input")
        }
      },
      streamAttributes,
      // The chain has no single built batch; the build batches are task-scoped step
      // resources. The placeholder exists only because the base class's `close()` unconditionally
      // closes a built batch — the no-op instance allocates nothing and refuses any read
      // (a read would mean a pipeline bug: the chain never joins against it).
      NoopBuiltBatch,
      joinOptions.targetSize,
      joinOptions.sizeEstimateThreshold,
      opTime = opTime,
      // The boundary timing lives HERE (processBatch wraps `materialize` itself); the base
      // class's per-gather timer only times the Java batch conversion, which must NOT
      // double-count into CHAIN_GATHER_TIME.
      joinTime = NoopMetric) {

  // Task-scoped steps: built once inside the retry block, assigned only on success.
  private var materialized = false
  // All live steps in spine order, owned by `close()`. The preopened zip-time steps start
  // live AT CONSTRUCTION — they cannot be rebuilt (the zip-time sizer consumed the build
  // partition), so they must be closed exactly once on EVERY exit path: normal
  // completion, an empty spine partition (whose `setupNextGatherer` never opens the
  // attempt-built steps), a non-OOM open failure, and an OOM teardown alike. Seeding
  // `steps` here (instead of only after a successful open) is what guarantees that.
  private val preopenedSteps: Seq[TaskChainStep] = preopened.flatten.toList
  private var steps: Seq[TaskChainStep] = preopenedSteps
  private var totalMagnification = 1.0

  // Per-spine-batch chain state (batch-scoped; closed on every exit path).
  private var activeState: ActiveChainState = null

  // TaskAutoCloseableResource already registers the task-completion close; no duplicate
  // onTaskCompletion registration here (the monolithic exec double-registered).

  /**
   * Open every step once per task inside ONE retry block. On failure the partially opened
   * steps close so the retry re-runs the whole open (the hash builds are task-scoped, never
   * rebuilt per batch; the open is atomic per task).
   */
  private def ensureStepsOpen(): Unit = {
    if (!materialized) {
      val opened = withRetryNoSplit[Seq[TaskChainStep]] {
        val buffer = mutable.ListBuffer.empty[TaskChainStep]
        try {
          var magnification = 1.0
          stepFactories.zipWithIndex.foreach { case (factory, i) =>
            // A zip-time-prepared opener's step already exists (built at zip time against
            // the co-partitioned build partition the sizer consumed); every other factory
            // opens lazily here. A preopened step is NOT added to `buffer` (whose
            // safeClose runs on every failed attempt): a retry's replayed open must find
            // it still live, not re-run a build whose inputs are consumed.
            val pre = if (i < preopened.length) preopened(i) else None
            val step = pre.getOrElse(factory.openTask(opTime, buildIterOf(i)))
            pre match {
              case Some(_) => magnification *= step.magnification
              case None =>
                buffer += step
                magnification *= step.magnification
            }
          }
          totalMagnification = magnification
          buffer.toList
        } catch {
          case t: Throwable =>
            buffer.safeClose()
            throw t
        }
      }
      // Spine order: only the opener (index 0) is ever zip-time-prepared (the compiler's
      // `require` pins it), so the preopened step precedes every attempt-built step.
      // `preopenedSteps` are already live in `steps` (seeded at construction) — this only
      // appends the attempt-built ones, so a failure before this point still leaves them
      // owned by `close()`.
      steps = preopenedSteps ++ opened
      materialized = true
    }
  }

  /** Close one spine batch's chain state (native chain, spine batch reference). */
  private def closeChainState(): Unit = {
    if (activeState != null) {
      activeState.close()
      activeState = null
    }
  }

  override protected def prepareJoinBatch(
      cb: LazySpillableColumnarBatch): PreparedJoinBatch = {
    try {
      ensureStepsOpen()
    } catch {
      // The task-scoped step open (build-side coalescing, hash builds) runs inside the same
      // OOM visibility as the per-batch chain work, so a `GpuRetryOOM` there reaches the
      // enclosing `withRetryNoSplit` retry machinery instead of escaping unhandled through
      // `setupNextGatherer` (outside `createGatherer`'s split catch). A
      // `GpuSplitAndRetryOOM`/`OutOfMemoryError` is task-level (splitting the spine batch
      // cannot shrink a task-scoped build partition): the attempt-built steps tear down and
      // the OOM propagates loud; the preopened zip-time step stays live (it cannot be
      // rebuilt — its build batch was consumed at zip time — and stays owned by `close()`).
      case oom @ (_: OutOfMemoryError | _: GpuOOM) =>
        closeChainState()
        // The attempt-built steps tear down (the next open re-runs the whole open against
        // the intact replayable build buffer); the preopened zip-time steps stay live —
        // they cannot be rebuilt (their build batch was consumed at zip time) and remain
        // owned by `close()` through the rethrow.
        val opened = steps.drop(preopenedSteps.length)
        opened.safeClose()
        steps = preopenedSteps
        materialized = false
        throw oom
    }
    // Chain rows ~= spine rows x the product of the steps' magnifications (each link emits one
    // row per match, or one unmatched row), the same sizing estimate the stock inner join uses.
    PreparedJoinBatch(Math.ceil(cb.numRows * totalMagnification).toLong)
  }

  override protected def createGatherer(
      cb: LazySpillableColumnarBatch,
      prepared: Option[PreparedJoinBatch]): Option[JoinGatherer] = {
    prepared match {
      case None =>
        // Empty spine stream: neither the inner spine join nor a left-outer chain over it
        // produces rows.
        None
      case Some(_) =>
        try {
          processBatch(cb)
        } catch {
          case oom @ (_: OutOfMemoryError | _: GpuOOM) =>
            closeChainState()
            // Split the RAW spine batch and replay the whole chain; the estimate assumes
            // uniform key spread.
            val numBatches = Math.max(2, estimatedNumBatches(cb))
            splitAndSave(cb.getBatch, numBatches, Some(oom))
            None
        }
    }
  }

  private def estimatedNumBatches(cb: LazySpillableColumnarBatch): Int = {
    // Mirror the stock estimate: pick the number of splits whose join maps fit the target
    // size (two int32 gather maps).
    val maxJoinRows = Math.max(1, joinOptions.targetSize / (2 * Integer.BYTES))
    val estimated = Math.ceil(cb.numRows * totalMagnification).toLong
    Math.min(cb.numRows, Math.ceil(estimated.toDouble / maxJoinRows).toInt)
  }

  /**
   * Run the whole chain for one spine batch and return the boundary gatherer, or None when the
   * chain matched nothing. The probe/advance/materialize pipeline runs inside
   * `withRetryNoSplit` with `withRestoreOnRetry` over the spine batch (checkpointed to
   * spillable, restored on retry), so a transient `GpuRetryOOM` spills and retries without
   * splitting; a `GpuSplitAndRetryOOM` escapes to `createGatherer`'s split path with the
   * state already closed.
   */
  private def processBatch(cb: LazySpillableColumnarBatch): Option[JoinGatherer] = {
    closeChainState()
    // A 0-row spine batch produces no output rows through either chain shape (an inner join
    // over 0 probe rows matches nothing; a left-outer chain over 0 spine rows preserves 0),
    // and the identity seed the pure left-outer shape needs refuses an empty selection
    // natively — so short-circuit before opening any chain state. Upstream GPU operators
    // (filters, empty file splits) routinely emit 0-row batches.
    if (cb.numRows == 0) {
      return None
    }
    withRetryNoSplit[Option[JoinGatherer]] {
      // The spine batch AND every step's build batch checkpoint to spillable and restore on a
      // retryable OOM (the stock join's built batch rides the same restore — without it the
      // probe phase's unspill OOM would leave the next attempt reading a re-spilled wrapper
      // whose cached batch is gone).
      withRestoreOnRetry(cb +: steps.flatMap(_.sourceBatch)) {
        val state = ActiveChainState.open(cb, hasFactJoin, bindingSources, bindingColumns)
        activeState = state
        try {
          // Zero-match short-circuit fires after EVERY reshaping step, not only at the end:
          // once the chain matched nothing, later probes see 0 rows and materialize is skipped.
          var shortCircuited = false
          steps.foreach { step =>
            if (!shortCircuited) {
              step.applyBatch(state)
              if (state.nativeChain.size() == 0) {
                shortCircuited = true
              }
            }
          }
          if (shortCircuited) {
            closeChainState()
            None
          } else if (!hasFactJoin && !steps.exists(_.isReshaping) &&
              state.nativeChain.size() == cb.numRows) {
            // THE ZERO-COPY SPINE PASSTHROUGH (the stock JoinGathererSameTable's mechanism):
            // a pure left-outer chain whose every link matched 1:0-or-1 keeps the fact axis
            // IDENTITY over exactly the spine rows (the native 1:0-or-1 fast path keeps
            // `positions` identity; any row matching >1 build rows would change the chain's
            // row count, so size == spine rows PROVES the identity axis without a JNI
            // introspection call). The native `gather`'s IDENTITY branch still DEEP-COPIES
            // every bound source-0 column — ~9.6 GB of copies at a 48-col x 2M-row spine —
            // so the spine columns are bound OUT of the materialize and stitched
            // back zero-copy: the output carries the input batch's OWN device vectors
            // (incRefCounts), and only the dim columns ride the gather.
            val spineCopy = GpuColumnVector.incRefCounts(cb.getBatch)
            val dimTable = try {
              // Filter the compiled bindings to the source>0 columns: the native gather
              // skips a source with no bound columns, and the returned table's column
              // order follows the filtered binding order — output positions
              // spineLen..end, exactly where the dim columns belong.
              val (dimSources, dimColumns) = bindingSources.zip(bindingColumns)
                .filter(_._1 > 0).unzip
              chainGatherTime.ns {
                try {
                  withResource(
                    state.sources.safeMap(s => GpuColumnVector.from(s.getBatch))) { tables =>
                      OperatorChainOps.materialize(
                        state.nativeChain, tables, dimSources.toArray, dimColumns.toArray)
                    }
                } finally {
                  state.sources.foreach(_.allowSpilling())
                }
              }
            } catch {
              case t: Throwable =>
                spineCopy.close()
                throw t
            }
            Some(new ZeroCopySpineGatherer(spineCopy, dimTable, chainOutputTypes))
          } else {
            // The boundary: one native gather over the chain's axes (spine stream, then each
            // step's build batch in spine order). getBatch unspills each wrapper, and the
            // gathered Table view only needs the device data alive during the call — after
            // materialize returns, the wrappers re-spill via allowSpilling. The WHOLE
            // boundary — unspill, native gather, and Java conversion — is CHAIN_GATHER_TIME:
            // the per-gather timer in AbstractGpuJoinIterator runs on a noop here (the base
            // timer only saw the Java wrapper, attributing 0 GPU time).
            val materializedTable = chainGatherTime.ns {
              try {
                // safeMap: a failure at source k (unspill OOM, from() throw) must close the
                // Tables already converted at 0..k-1, not leak them.
                withResource(state.sources.safeMap(s => GpuColumnVector.from(s.getBatch))) {
                  tables =>
                    OperatorChainOps.materialize(
                      state.nativeChain, tables, bindingSources, bindingColumns)
                }
              } finally {
                state.sources.foreach(_.allowSpilling())
              }
            }
            Some(new TableGatherer(materializedTable, chainOutputTypes))
          }
        } catch {
          case t: Throwable =>
            closeChainState()
            throw t
        }
      }
    }
  }

  /**
   * The zero-copy boundary output for a pure left-outer chain whose fact axis stayed
   * IDENTITY over the spine rows: the spine columns ride the INPUT batch's own device
   * vectors (a refcount, not a copy — the stock `JoinGathererSameTable` mechanism) and
   * only the dim columns come from the narrowed materialize. The emitted batch is
   * `spine ++ dim`, matching the compiled binding order (spine bindings first, filtered
   * out of the gather).
   */
  private class ZeroCopySpineGatherer(
      spineBatch: ColumnarBatch,
      dimTable: CudfTable,
      outputTypes: Array[DataType])
      extends JoinGatherer {
    private var emitted = false

    override def gatherNext(n: Int): ColumnarBatch = {
      require(!emitted, "zero-copy gatherer emits once")
      val dimCount = dimTable.getNumberOfColumns
      // The spine batch was incRef'd at creation (its own reference survives the input
      // wrapper's close); the dim columns' refs move through `GpuColumnVector.from` —
      // both outlive this gatherer's close, so the returned batch owns itself.
      val dimBatch = GpuColumnVector.from(dimTable,
        outputTypes.drop(outputTypes.length - dimCount))
      val ret = try {
        val spineVectors = (0 until spineBatch.numCols()).map { i =>
          spineBatch.column(i).asInstanceOf[GpuColumnVector].incRefCount()
          spineBatch.column(i)
        }
        val dimVectors = (0 until dimCount).map { i =>
          dimBatch.column(i).asInstanceOf[GpuColumnVector].incRefCount()
          dimBatch.column(i)
        }
        new ColumnarBatch((spineVectors ++ dimVectors).toArray,
          spineBatch.numRows())
      } finally {
        // `from` took its own refcount per column; drop the creator reference — the
        // emitted batch's incRefs (above) are the surviving ones.
        dimBatch.close()
      }
      emitted = true
      ret
    }

    override def isDone: Boolean = emitted

    override def numRowsLeft: Long = if (emitted) 0L else spineBatch.numRows()

    override def realCheapPerRowSizeEstimate: Double = 1.0

    // getRowsInNextBatch only asks for a bit-size map when the cheap estimate exceeds the
    // target; the boundary emits one whole batch whose size the pre-split estimate already
    // bounded (the same single-emit contract TableGatherer holds).
    override def getBitSizeMap(n: Int): Nothing =
      throw new UnsupportedOperationException(
        "the zero-copy boundary emits the whole batch once; no bit size map is needed")

    override def getFixedWidthBitSize: Option[Int] = None

    override def checkpoint: Unit = { /* nothing to checkpoint; single-shot */ }

    override def restore: Unit = { /* nothing to restore; single-shot */ }

    override def allowSpilling(): Unit = {
      // The spine refs ride the emitted batch; nothing to spill.
    }

    override def close(): Unit = {
      closeChainState()
      spineBatch.close()
      // safeClose makes the double-close path harmless (single owner of the dim table).
      dimTable.safeClose()
    }
  }

  /**
   * The boundary output: the native `materialize` already gathered every bound source in one
   * call, so the gatherer is a single whole-table passthrough.
   */
  private class TableGatherer(table: CudfTable, outputTypes: Array[DataType])
      extends JoinGatherer {
    private var emitted = false

    override def gatherNext(n: Int): ColumnarBatch = {
      require(!emitted, "table gatherer emits once")
      // No close here: the outer gather retry loop may call gatherNext again after a
      // retryable OOM, so `table` must stay alive; `close()` is the single owner.
      // from() increments the columns' refcounts, so the batch outlives the table close.
      val ret = GpuColumnVector.from(table, outputTypes)
      emitted = true
      ret
    }

    override def isDone: Boolean = emitted

    override def numRowsLeft: Long = if (emitted) 0L else table.getRowCount

    override def realCheapPerRowSizeEstimate: Double = 1.0

    // getRowsInNextBatch only asks for a bit-size map when the cheap estimate exceeds the
    // target; the boundary emits one whole materialized batch whose size the pre-split
    // estimate already bounded, so the cheap branch stays taken and this is unreachable.
    override def getBitSizeMap(n: Int): Nothing =
      throw new UnsupportedOperationException(
        "the chain boundary materializes the whole batch once; no bit size map is needed")

    override def getFixedWidthBitSize: Option[Int] = None

    override def checkpoint: Unit = { /* nothing to checkpoint; single-shot */ }

    override def restore: Unit = { /* nothing to restore; single-shot */ }

    override def allowSpilling(): Unit = {
      // The materialized table is an owned copy; nothing to spill.
    }

    override def close(): Unit = {
      closeChainState()
      // The single owner of the materialized table on every exit path (emitted, skipped, or
      // error); safeClose makes the double-close path harmless.
      table.safeClose()
    }
  }

  override def close(): Unit = {
    if (!closed) {
      super.close()
      closeChainState()
      steps.safeClose()
      steps = Seq.empty
    }
  }
}
