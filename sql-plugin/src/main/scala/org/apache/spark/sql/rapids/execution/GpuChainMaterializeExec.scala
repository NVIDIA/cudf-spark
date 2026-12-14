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
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.{withRestoreOnRetry, withRetryNoSplit}
import com.nvidia.spark.rapids.SplittableJoinIterator.PreparedJoinBatch
import com.nvidia.spark.rapids.chain.{ActiveChainState, ChainLinkAdapter, LinkRole,
  OperatorChainOps, OperatorChainRule, ReshapeSemantics, TaskChainStep, TaskChainStepFactory}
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

    // A partition-zipped factory (the shuffled opener) consumes the co-partitioned shuffle
    // output of the SAME spine partition. Spark's QueryExecution pipeline runs
    // EnsureRequirements BEFORE the plugin's columnar rule (the chain hook sits inside
    // that rule), so the exchanges satisfying the opener's `requiredChildDistribution`
    // (the spine key's hash partitioning on BOTH children) are already in the wrapped
    // subtree: the spine stage and the build side are both reads of exchanges keyed by the
    // same hash partitioning, and partition k of each side holds the same key space — the
    // same guarantee the stock join's `zipPartitions` relies on. The partition-COUNT
    // equality is asserted here (a count mismatch means the alignment assumption broke;
    // per-partition expression equality is what EnsureRequirements itself enforces). The
    // build iterator stays BY-NAME into openTask, so an OOM retry's replayed open
    // re-derives it.
    // The compiler emits exactly one factory per link in spine order, so the factory index
    // IS the link index; assert it so a future compiler drift fails loudly instead of
    // handing a link the wrong build side.
    require(stepFactories.length == shape.links.length,
      s"the chain compiled ${stepFactories.length} step factories for " +
        s"${shape.links.length} links; the compiler and the shape disagree")
    val buildProvider = stepFactories.zipWithIndex.collect {
      case (factory, i) if factory.needsPartitionZip =>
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
    spineRdd.mapPartitions { spineIter =>
      val taskContext = TaskContext.get()
      val partitionIdx = taskContext.partitionId()
      runPipelineIterator(shape, spineOutput, stepFactories, spineIter, i => {
        buildProvider.collectFirst {
          // The task context MUST ride the iterator call: a cached/persisted build RDD
          // routes through getOrCompute, which dereferences it (a null context NPEs
          // mid-task).
          case (fi, rdd) if fi == i =>
            rdd.iterator(rdd.partitions(partitionIdx), taskContext)
        }.getOrElse(Iterator[ColumnarBatch]())
      })
    }
  }

  /**
   * Run the chain pipeline over the given spine iterator, handing factory `i` the build
   * iterator `buildIterOf(i)` for its partition-zipped build side (an empty iterator for
   * broadcast factories, which read a global payload instead).
   */
  private def runPipelineIterator(
      shape: OperatorChainRule.ChainShape,
      spineOutput: Seq[Attribute],
      stepFactories: Seq[TaskChainStepFactory],
      spineIter: Iterator[ColumnarBatch],
      buildIterOf: Int => Iterator[ColumnarBatch]): Iterator[ColumnarBatch] = {
    val numOutputRows = gpuLongMetric(NUM_OUTPUT_ROWS)
    val numOutputBatches = gpuLongMetric(NUM_OUTPUT_BATCHES)
    val opTime = gpuLongMetric(OP_TIME_LEGACY)
    val chainGatherTime = gpuLongMetric(CHAIN_GATHER_TIME)

    val targetBatchSize = RapidsConf.GPU_BATCH_SIZE_BYTES.get(conf)
    val joinOptions = RapidsConf.getJoinOptions(conf, targetBatchSize)
    val outputTypes = child.output.map(_.dataType).toArray
    // The bindings: output column j gathers source bindingSources(j) column bindingColumns(j).
    // Sources: 0 = spine stream, 1 = the opening build side (when the chain owns the inner
    // join), then each dim build side — the replaced join stack's output in chain order.
    val hasFact = shape.links.headOption.exists(_.reshape == ReshapeSemantics.Reshaping)
    val spineLen = shape.spine.output.length
    val bindingSourcesB = mutable.ArrayBuffer.empty[Int]
    val bindingColumnsB = mutable.ArrayBuffer.empty[Int]
    Seq.range(0, spineLen).foreach { c =>
      bindingSourcesB += 0
      bindingColumnsB += c
    }
    if (hasFact) {
      val buildLen = shape.links.head.buildSide.output.length
      Seq.range(0, buildLen).foreach { c =>
        bindingSourcesB += 1
        bindingColumnsB += c
      }
    }
    // Dim build sides start at source 2 (after spine and the opener build) when the chain
    // owns the inner join; 1 otherwise.
    val dimStart = if (hasFact) 2 else 1
    shape.links.drop(if (hasFact) 1 else 0).zipWithIndex.foreach { case (link, i) =>
      val buildLen = link.buildSide.output.length
      Seq.range(0, buildLen).foreach { c =>
        bindingSourcesB += dimStart + i
        bindingColumnsB += c
      }
    }
    new ChainPipelineIterator(
      spineIter,
      spineOutput,
      stepFactories,
      outputTypes,
      hasFact,
      bindingSourcesB.toArray,
      bindingColumnsB.toArray,
      joinOptions,
      opTime,
      chainGatherTime,
      buildIterOf).map { cb =>
      numOutputRows += cb.numRows()
      numOutputBatches += 1
      cb
    }
  }
}

object GpuChainMaterializeExec {
  val CHAIN_GATHER_TIME = "chainGatherTime"
  val DESCRIPTION_CHAIN_GATHER_TIME = "Time spent gathering chained join output"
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
   * Compile `shape`'s links in spine order, or None when any link has no adapter or fails its
   * adapter's live eligibility (a post-rule drift between rewrite-time and execute-time
   * validation makes the caller fall back to stock execution).
   */
  def compile(shape: OperatorChainRule.ChainShape): Option[Seq[TaskChainStepFactory]] = {
    val spineOutput = shape.spine.output
    val stepFactories = mutable.ListBuffer.empty[TaskChainStepFactory]
    var sourceIndex = 1
    var ok = true
    val linkIter = shape.links.iterator
    while (ok && linkIter.hasNext) {
      val link = linkIter.next()
      val adapter = ChainLinkAdapter.ownerOf(link.node)
      adapter match {
        case Some(a) =>
          a.checkEligibility(link.node, LinkRole.forReshape(link.reshape), "live") match {
            case Right(_) =>
              stepFactories += a.compile(link, spineOutput, sourceIndex)
              sourceIndex += 1
            case Left(_) => ok = false
          }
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
    buildIterOf: Int => Iterator[ColumnarBatch] = _ => Iterator[ColumnarBatch]())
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
      // The chain has no single built batch; the build batches are task-scoped step resources.
      // The placeholder is closed by the base class and never read.
      LazySpillableColumnarBatch(
        GpuColumnVector.emptyBatchFromTypes(Array.empty[DataType]),
        "chain_unused_built"),
      joinOptions.targetSize,
      joinOptions.sizeEstimateThreshold,
      opTime = opTime,
      joinTime = chainGatherTime) {

  // Task-scoped steps: built once inside the retry block, assigned only on success.
  private var materialized = false
  private var steps: Seq[TaskChainStep] = Seq.empty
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
            val step = factory.openTask(opTime, buildIterOf(i))
            buffer += step
            magnification *= step.magnification
          }
          totalMagnification = magnification
          buffer.toList
        } catch {
          case t: Throwable =>
            buffer.safeClose()
            throw t
        }
      }
      steps = opened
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
    ensureStepsOpen()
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
          } else {
            // The boundary: one native gather over the chain's axes (spine stream, then each
            // step's build batch in spine order). getBatch unspills each wrapper, and the
            // gathered Table view only needs the device data alive during the call — after
            // materialize returns, the wrappers re-spill via allowSpilling.
            val materializedTable = try {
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
