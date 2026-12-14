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
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetryNoSplit
import com.nvidia.spark.rapids.SplittableJoinIterator.PreparedJoinBatch
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion
import com.nvidia.spark.rapids.chain.OperatorChainOps
import com.nvidia.spark.rapids.jni.{GpuOOM, JoinChain}
import com.nvidia.spark.rapids.shims.ShimSparkPlan

import org.apache.spark.TaskContext
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, Expression, SortOrder}
import org.apache.spark.sql.catalyst.plans.LeftOuter
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec
import org.apache.spark.sql.execution.exchange.ReusedExchangeExec
import org.apache.spark.sql.types.{DataType, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Executor for one operator chain (the generic carrier's first adoption — the join kind),
 * created by [[com.nvidia.spark.rapids.chain.OperatorChainRule.rewrite]].
 *
 * The chain shape: a streamed spine input feeds an AST-free inner broadcast hash join,
 * followed by k AST-free left-outer broadcast hash joins — or the chain may be dim-lookups-
 * only over the raw streamed input (the fact axis is the identity seed). The exec runs one
 * native `JoinChain` per spine batch: every link probes against a per-task prebuilt
 * `HashBuild` and advances into the chain; the boundary materializes spine + dimension
 * columns ONCE through the ONE native `materialize` call. The stock plan instead re-gathers
 * the whole spine at every join. Zero-match short-circuit: a chain that matched nothing
 * emits no output batch (no materialize call).
 *
 * The rule admits only chains whose dim probe keys evaluate on the spine input (the native
 * seam probes the fact axis), so one key evaluation per dim covers all dimensions, gathered
 * into chain-row space per batch. Output row order equals the stock plan's: the spine inner
 * join is left-major in spine-input order and every left-outer link keeps spine-major
 * ordering (the native advance owns multiplicity for duplicate build keys), so chain row j
 * corresponds to stock output row j of the same join stack.
 */
case class OperatorChainExec(
    // Children must come first so Spark's `makeCopy` maps the transformed children list;
    // the remaining parameters ride `otherCopyArgs`. There is NO join-node field: the exec
    // copies out only extracted keys/types/flags (the B5 root cause is structurally
    // impossible).
    spineChild: SparkPlan,
    buildChildren: Seq[SparkPlan],
    /** Per dim link, compareNullsEqual for its probe (the stock per-join value). */
    dimCompareNullsEqual: Seq[Boolean],
    /** Per dim link, its left key expressions (bound against the spine input output). */
    dimLeftKeys: Seq[Seq[Expression]],
    /** Per dim link, its right key expressions (bound against the dim build output). */
    dimRightKeys: Seq[Seq[Expression]],
    /** True when the chain owns an inner spine link; false for pure left-outer chains. */
    hasFactJoin: Boolean,
    /** The spine link's key expressions; empty for pure left-outer chains. */
    factLeftKeys: Seq[Expression],
    factRightKeys: Seq[Expression],
    factCompareNullsEqual: Boolean)
    extends ShimSparkPlan with GpuExec {

  import GpuMetric._
  import OperatorChainExec.{CHAIN_GATHER_TIME, CHAIN_LINKS, DESCRIPTION_CHAIN_GATHER_TIME,
    DESCRIPTION_CHAIN_LINKS}

  override lazy val additionalMetrics: Map[String, GpuMetric] = Map(
    OP_TIME_LEGACY -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_OP_TIME_LEGACY),
    CHAIN_GATHER_TIME -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_CHAIN_GATHER_TIME),
    CHAIN_LINKS -> createMetric(DEBUG_LEVEL, DESCRIPTION_CHAIN_LINKS))

  // Chain output = the spine part (the streamed input, plus the opening link's build
  // output when the chain owns the inner join) ++ each dim's build output with left-outer
  // nullability, in chain order. The dims flatten because GpuHashJoin.output takes one
  // flat right-side attribute list.
  override def output: Seq[Attribute] = {
    val factPart = if (hasFactJoin) {
      spineChild.output ++ buildChildren.head.output
    } else {
      spineChild.output
    }
    GpuHashJoin.output(LeftOuter, factPart, buildChildren.drop(if (hasFactJoin) 1 else 0)
      .flatMap(_.output))
  }

  override def children: Seq[SparkPlan] = Seq(spineChild) ++ buildChildren

  // Legacy child mapping consumes one child per SparkPlan-typed field and skips the Seq
  // field, so map the 1 + k children explicitly.
  override def withNewChildrenInternal(newChildren: IndexedSeq[SparkPlan]): SparkPlan = {
    require(newChildren.length == 1 + buildChildren.length,
      s"operator chain expects ${1 + buildChildren.length} children, got ${newChildren.length}")
    copy(spineChild = newChildren(0), buildChildren = newChildren.drop(1))
  }

  override def outputPartitioning: Partitioning = spineChild.outputPartitioning

  // GPU hash join does not preserve the stream side's sort order (the stock GPU join execs
  // claim none either), so the chain cannot claim an output ordering (the B7.1 root cause).
  override def outputOrdering: Seq[SortOrder] = Nil

  // The chain node makes no batching guarantee of its own: the spine child's streaming
  // goal is what the chain consumes and the boundary produces output batches directly.
  override def outputBatching: CoalesceGoal = null

  override protected def doExecute(): RDD[InternalRow] =
    throw new IllegalStateException("Row-based execution should not occur for this plan")

  /**
   * Resolve a build child to the broadcast exchange it feeds from, with the same walk
   * `GpuBroadcastHashJoinExecBase.broadcastExchange` performs (project/reuse/query
   * stage). The rule guarantees no project sits between a chain link and its exchange,
   * but reuse and AQE query stages are valid build inputs at execution time.
   */
  private def resolveBroadcastExchange(child: SparkPlan): GpuBroadcastExchangeExec =
    child match {
      case ex: GpuBroadcastExchangeExec => ex
      case reused: ReusedExchangeExec => resolveBroadcastExchange(reused.child)
      case bqse: BroadcastQueryStageExec => resolveBroadcastExchange(bqse.plan)
      case other =>
        throw new IllegalStateException(
          s"chain build child is not a broadcast exchange: ${other.nodeName}")
    }

  override def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    val numOutputRows = gpuLongMetric(NUM_OUTPUT_ROWS)
    val numOutputBatches = gpuLongMetric(NUM_OUTPUT_BATCHES)
    val opTime = gpuLongMetric(OP_TIME_LEGACY)
    val chainGatherTime = gpuLongMetric(CHAIN_GATHER_TIME)
    val chainLinksMetric = gpuLongMetric(CHAIN_LINKS)

    val targetBatchSize = RapidsConf.GPU_BATCH_SIZE_BYTES.get(conf)
    val joinOptions = RapidsConf.getJoinOptions(conf, targetBatchSize)

    val spineExchangeExchanges = buildChildren.map(resolveBroadcastExchange)
    val buildSchemas = spineExchangeExchanges.map(_.schema)
    val buildBroadcasts = spineExchangeExchanges.map(_.executeColumnarBroadcast[Any]())

    spineChild.executeColumnar().mapPartitions { spineIter =>
      val iterator = new OperatorChainIterator(
        spineIter,
        spineChild.output,
        buildBroadcasts, buildSchemas,
        boundFactLeftKeys, boundFactRightKeys, boundDimLeftKeys, boundDimRightKeys,
        chainBindingSources, chainBindingColumns, outputTypes,
        hasFactJoin, factCompareNullsEqual, dimCompareNullsEqual,
        joinOptions, opTime, chainGatherTime, chainLinksMetric)
      iterator.map { cb =>
        numOutputRows += cb.numRows()
        numOutputBatches += 1
        cb
      }
    }
  }

  // Every key list binds against the child whose output carries its attributes: spine
  // keys and dim probe keys against `spineChild.output`, the spine build keys and every
  // dim build key against that build child's output (whatever wrapper Spark left there —
  // the rule verified the build child IS the broadcast exchange or a reuse of one, so the
  // outputs match the join's key attributes by ExprId).
  private lazy val boundFactLeftKeys =
    GpuBindReferences.bindGpuReferences(factLeftKeys, spineChild.output, allMetrics)

  private lazy val boundFactRightKeys =
    GpuBindReferences.bindGpuReferences(factRightKeys, buildChildren.head.output, allMetrics)

  private lazy val boundDimLeftKeys: Seq[Seq[GpuExpression]] =
    dimLeftKeys.indices.map { i =>
      GpuBindReferences.bindGpuReferences(dimLeftKeys(i), spineChild.output, allMetrics)
    }

  private lazy val boundDimRightKeys: Seq[Seq[GpuExpression]] =
    dimRightKeys.indices.map { i =>
      val dimChild = buildChildren.drop(if (hasFactJoin) 1 else 0)(i)
      GpuBindReferences.bindGpuReferences(dimRightKeys(i), dimChild.output, allMetrics)
    }

  // Boundary output column types, in output order (the native materialize emits one
  // column per binding).
  private lazy val outputTypes: Array[DataType] = output.map(_.dataType).toArray

  // Boundary bindings: output column j gathers source bindingSources(j), column
  // bindingColumns(j). Sources are indexed by the chain's axes: 0 = spine stream,
  // 1 = spine build (when present), then 2 + i (or 1 + i) = dim i.
  private lazy val chainBindingSources: Array[Int] = {
    val factBind = if (hasFactJoin) {
      Seq.fill(spineChild.output.length)(0) ++ Seq.fill(buildChildren.head.output.length)(1)
    } else {
      Seq.fill(spineChild.output.length)(0)
    }
    val dimStart = if (hasFactJoin) 2 else 1
    val dimBind = dimRightKeys.indices.flatMap { i =>
      Seq.fill(buildChildren.drop(if (hasFactJoin) 1 else 0)(i).output.length)(dimStart + i)
    }
    (factBind ++ dimBind).toArray
  }

  private lazy val chainBindingColumns: Array[Int] = {
    val factBind = if (hasFactJoin) {
      Seq.range(0, spineChild.output.length) ++ Seq.range(0, buildChildren.head.output.length)
    } else {
      Seq.range(0, spineChild.output.length)
    }
    val dimBind = buildChildren.drop(if (hasFactJoin) 1 else 0).flatMap { c =>
      Seq.range(0, c.output.length)
    }
    (factBind ++ dimBind).toArray
  }
}

object OperatorChainExec {
  val CHAIN_GATHER_TIME = "chainGatherTime"
  val DESCRIPTION_CHAIN_GATHER_TIME = "Time spent gathering chained join output"

  val CHAIN_LINKS = "chainLinks"
  val DESCRIPTION_CHAIN_LINKS = "Number of chained dimension lookups recorded"
}

/**
 * Task-scoped build state: the built batches (kept for the boundary materialize) and the
 * native hash builds, each owned once and closed on task end. Built once per task inside the
 * retry block and assigned only on success, so an OOM leaves the retry loop free to re-run
 * the whole build (the B9.2 requirement: no per-batch rebuilds).
 */
private[execution] case class ChainBuildState(
    built: Seq[LazySpillableColumnarBatch],
    hashBuilds: Seq[JoinChain.HashBuild],
    magnification: Double) extends AutoCloseable {
  override def close(): Unit = {
    hashBuilds.safeClose()
    built.safeClose()
  }
}

/**
 * The per-partition chain iterator: materializes the build batches once per task, builds one
 * `HashBuild` per link input, then for each spine batch runs the whole chain — probe/advance
 * per link against the chain's current row space — and materializes the batch boundary
 * through the ONE native `materialize` (the MultiJoinGather stack is retired for this path).
 * Split/OOM handling comes from [[SplittableJoinIterator]]; the chain's "built" side is the
 * set of broadcast batches, so the base class's single `builtBatch` is an unused placeholder.
 */
private[execution] class OperatorChainIterator(
    spineIter: Iterator[ColumnarBatch],
    streamAttributes: Seq[Attribute],
    buildBroadcasts: Seq[Broadcast[Any]],
    buildSchemas: Seq[StructType],
    boundFactLeftKeys: Seq[GpuExpression],
    boundFactRightKeys: Seq[GpuExpression],
    boundDimLeftKeys: Seq[Seq[GpuExpression]],
    boundDimRightKeys: Seq[Seq[GpuExpression]],
    chainBindingSources: Array[Int],
    chainBindingColumns: Array[Int],
    chainOutputTypes: Array[DataType],
    hasFactJoin: Boolean,
    factCompareNullsEqual: Boolean,
    dimCompareNullsEqual: Seq[Boolean],
    joinOptions: JoinOptions,
    opTime: GpuMetric,
    chainGatherTime: GpuMetric,
    chainLinksMetric: GpuMetric)
    extends SplittableJoinIterator[PreparedJoinBatch](
      NvtxRegistry.JOIN_GATHER,
      // The stream wrapper takes its own reference via incRefCounts and the incoming
      // batch is closed here — the same ownership the stock joins hand to
      // SplittableJoinIterator (GpuHashJoin wraps its stream with withResource too).
      spineIter.map { cb =>
        withResource(cb) { batch =>
          LazySpillableColumnarBatch(batch, "chain_spine_input")
        }
      },
      streamAttributes,
      // The chain has no single built batch; the broadcast batches are task-scoped
      // resources below. The placeholder is closed by the base class and never read.
      LazySpillableColumnarBatch(
        GpuColumnVector.emptyBatchFromTypes(Array.empty[DataType]),
        "chain_unused_built"),
      joinOptions.targetSize,
      joinOptions.sizeEstimateThreshold,
      opTime = opTime,
      joinTime = chainGatherTime) {

  // Task-scoped build state: built once, on success assigned to these fields.
  private var materialized = false
  private var buildState: ChainBuildState = null

  // Per-spine-batch chain state.
  private var nativeChain: JoinChain = null
  private var materializedTable: CudfTable = null
  private var spineBatch: LazySpillableColumnarBatch = null

  Option(TaskContext.get()).foreach { tc =>
    onTaskCompletion(tc) {
      close()
    }
  }

  /**
   * Materialize the build batches and build the native hash tables over their keys. One
   * `HashBuild` per link input for the whole task (the B9.2 requirement). Everything runs
   * inside the retry block and is assigned to fields only on success, so an OOM leaves the
   * retry loop free to re-run the whole build and the flag honest.
   */
  private def ensureBuilds(): Unit = {
    if (!materialized) {
      val state = withRetryNoSplit[ChainBuildState] {
        val builtAll = mutable.ListBuffer.empty[LazySpillableColumnarBatch]
        val hashAll = mutable.ListBuffer.empty[JoinChain.HashBuild]
        try {
          var magnification = 1.0
          buildBroadcasts.indices.foreach { i =>
            val batch = NvtxIdWithMetrics(NvtxRegistry.BUILD_JOIN_TABLE, opTime) {
              GpuBroadcastHelper.getBroadcastBatch(buildBroadcasts(i), buildSchemas(i))
            }
            withResource(batch) { b =>
              val builtBatch = LazySpillableColumnarBatch(b, s"chain_built_$i")
              builtBatch.allowSpilling()
              builtAll += builtBatch
            }
          }
          // Build the hashes after every built batch exists so an OOM inside one build
          // does not leave the built batches half-open (they close together on failure).
          var i = 0
          while (i < builtAll.length) {
            val keys = projectKeyTable(builtAll(i),
              if (hasFactJoin && i == 0) boundFactRightKeys else boundDimRightKeys(
                if (hasFactJoin) i - 1 else i))
            withResource(keys) { keysTable =>
              val nullsEqual = if (hasFactJoin && i == 0) factCompareNullsEqual
                else dimCompareNullsEqual(if (hasFactJoin) i - 1 else i)
              hashAll += OperatorChainOps.buildHash(keysTable, nullsEqual)
              magnification *= JoinBuildSideStats.fromTable(keysTable).streamMagnificationFactor
            }
            i += 1
          }
          ChainBuildState(builtAll.toList, hashAll.toList, magnification)
        } catch {
          case t: Throwable =>
            hashAll.safeClose()
            builtAll.safeClose()
            throw t
        }
      }
      buildState = state
      materialized = true
    }
  }

  /** Project `batch` with `keys` into an owned Table. */
  private def projectKeyTable(
      batch: LazySpillableColumnarBatch,
      keys: Seq[GpuExpression]): CudfTable = {
    withResource(GpuProjectExec.project(batch.getBatch, keys)) { keyBatch =>
      GpuColumnVector.from(keyBatch)
    }
  }

  /**
   * Close one spine batch's chain state: the native chain, the boundary table, and the
   * spine-batch reference. Single-owner closing on ALL paths (the B8 requirement).
   */
  private def closeChainState(): Unit = {
    if (nativeChain != null) {
      nativeChain.close()
      nativeChain = null
    }
    if (materializedTable != null) {
      materializedTable.close()
      materializedTable = null
    }
    if (spineBatch != null) {
      spineBatch.close()
      spineBatch = null
    }
  }

  override protected def prepareJoinBatch(
      cb: LazySpillableColumnarBatch): PreparedJoinBatch = {
    ensureBuilds()
    // Chain rows ~= spine rows x the product of the probed links' build magnifications
    // (each link emits one row per match, or one unmatched row), which is the sizing
    // estimate the stock inner join uses for its gather maps.
    PreparedJoinBatch(
      Math.ceil(cb.numRows * buildState.magnification).toLong)
  }

  override protected def createGatherer(
      cb: LazySpillableColumnarBatch,
      prepared: Option[PreparedJoinBatch]): Option[JoinGatherer] = {
    prepared match {
      case None =>
        // Empty spine stream: neither the inner spine join nor a left-outer chain over
        // it produces rows.
        None
      case Some(_) =>
        try {
          processBatch(cb)
        } catch {
          case oom @ (_: OutOfMemoryError | _: GpuOOM) =>
            closeChainState()
            // Split the spine batch and retry; the estimate assumes uniform key spread.
            val numBatches = Math.max(2, estimatedNumBatches(cb))
            splitAndSave(cb.getBatch, numBatches, Some(oom))
            None
        }
    }
  }

  private def estimatedNumBatches(cb: LazySpillableColumnarBatch): Int = {
    // Mirror the stock estimate: pick the number of splits whose join maps fit the
    // target size (two int32 gather maps).
    val maxJoinRows = Math.max(1, joinOptions.targetSize / (2 * Integer.BYTES))
    val estimated = Math.ceil(cb.numRows * buildState.magnification).toLong
    Math.min(cb.numRows, Math.ceil(estimated.toDouble / maxJoinRows).toInt)
  }

  /**
   * Run the whole chain for one spine batch and return the boundary gatherer, or None
   * when the chain matched nothing. Ownership: the spine batch reference taken here is
   * released by [[closeChainState]] on both the happy path (the TableGatherer's close)
   * and the error path.
   */
  private def processBatch(cb: LazySpillableColumnarBatch): Option[JoinGatherer] = {
    closeChainState()
    chainLinksMetric += (if (hasFactJoin) 1 else 0) + boundDimLeftKeys.length
    // Own reference to the spine batch: the caller's wrapper is closed by the base class
    // after this returns.
    spineBatch = LazySpillableColumnarBatch(cb.getBatch, "chain_spine_stream")
    try {
      nativeChain = if (hasFactJoin) {
        // The unseeded chain probes with a fresh identity axis over the spine keys, and
        // the advance installs the spine axis from the link.
        JoinChain.createEmpty()
      } else {
        JoinChain.createIdentity(spineBatch.numRows)
      }
      withResource(projectKeyTable(spineBatch, boundFactLeftKeys)) { spineKeys =>
        if (hasFactJoin) {
          OperatorChainOps.probeAndAdvance(nativeChain, buildState.hashBuilds.head,
            spineKeys, JoinChain.JOIN_INNER)
        }
        // Dim lookups probe on the spine keys (the rule only admits chains whose dim keys
        // reference the spine input), so one key evaluation covers all dimensions. The
        // dim hash indexes skip the spine build slot when the chain owns the inner link.
        val dimHashStart = if (hasFactJoin) 1 else 0
        boundDimLeftKeys.indices.foreach { i =>
          OperatorChainOps.probeAndAdvance(nativeChain,
            buildState.hashBuilds(dimHashStart + i), spineKeys, JoinChain.JOIN_LEFT_OUTER)
        }
      }

      if (nativeChain.size() == 0) {
        // Nothing matched: the stock inner join yields no rows; skip the boundary
        // gather entirely.
        closeChainState()
        None
      } else {
        // The boundary: one native gather over the chain's axes (spine stream, spine
        // build when owned, dim builds).
        val dimBuilt = buildState.built.drop(if (hasFactJoin) 1 else 0)
        val builtSources: List[LazySpillableColumnarBatch] = if (hasFactJoin) {
          spineBatch :: buildState.built.head :: dimBuilt.toList
        } else {
          spineBatch :: dimBuilt.toList
        }
        val sourceTables = builtSources.safeMap { wrapper =>
          GpuColumnVector.from(wrapper.getBatch)
        }
        try {
          materializedTable = OperatorChainOps.materialize(nativeChain, sourceTables,
            chainBindingSources, chainBindingColumns)
        } finally {
          sourceTables.safeClose()
        }
        Some(new TableGatherer(materializedTable))
      }
    } catch {
      case t: Throwable =>
        closeChainState()
        throw t
    }
  }

  /**
   * The boundary output: the native `materialize` already gathered every bound source in
   * one call ([[processBatch]] stores [[materializedTable]]), so the gatherer here is a
   * single whole-table passthrough.
   */
  private class TableGatherer(table: CudfTable) extends JoinGatherer {
    private var emitted = false

    override def gatherNext(n: Int): ColumnarBatch = {
      require(!emitted, "table gatherer emits once")
      val ret = GpuColumnVector.from(table, chainOutputTypes)
      emitted = true
      ret
    }

    override def isDone: Boolean = emitted

    override def numRowsLeft: Long = if (emitted) 0L else table.getRowCount

    override def realCheapPerRowSizeEstimate: Double = 1.0

    // getRowsInNextBatch only asks for a bit-size map when the cheap estimate exceeds
    // the target; the boundary emits one whole materialized batch whose size the
    // pre-split estimate already bounded, so the cheap branch stays taken and this is
    // unreachable.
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
    }
  }

  override def close(): Unit = {
    if (!closed) {
      super.close()
      closeChainState()
      if (buildState != null) {
        buildState.close()
        buildState = null
      }
    }
  }
}
