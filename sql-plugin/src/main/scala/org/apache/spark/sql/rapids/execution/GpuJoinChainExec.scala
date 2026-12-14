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

import ai.rapids.cudf.{GatherMap, OutOfBoundsPolicy, Table}
import com.nvidia.spark.Retryable
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.{withRestoreOnRetry, withRetryNoSplit}
import com.nvidia.spark.rapids.SplittableJoinIterator.PreparedJoinBatch
import com.nvidia.spark.rapids.jni.GpuOOM
import com.nvidia.spark.rapids.joinchain.{ChainKeySource, JoinChainLink, JoinChainOps, JoinChainState}
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion
import com.nvidia.spark.rapids.shims.ShimSparkPlan

import org.apache.spark.TaskContext
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, Expression, SortOrder}
import org.apache.spark.sql.catalyst.plans.{JoinType, LeftOuter}
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec
import org.apache.spark.sql.execution.exchange.ReusedExchangeExec
import org.apache.spark.sql.types.{DataType, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Executor for one join chain (Step 4b, v1), created by
 * [[com.nvidia.spark.rapids.joinchain.JoinChainRule.rewrite]].
 *
 * v1 chain shape: the streamed fact input feeds an AST-free inner broadcast hash join,
 * followed by k AST-free left-outer broadcast hash joins. The exec runs the same probes the
 * stock plan runs — one gather-map probe per link per fact batch — but defers every
 * materialization to one boundary gather: the fact stream and fact build payloads through the
 * fact link's maps, and each dimension's build payload through its link's right map with
 * NULLIFY for absent rows (JoinNoMatch -> NULL fill, exactly the stock left-outer semantics).
 * The stock plan instead re-gathers the whole fact table once per join plus each dimension
 * after its join.
 *
 * Output row order equals the stock plan's: the fact inner join is left-major in fact-input
 * order and every left-outer link preserves input row order 1:1, so chain row j corresponds
 * to stock output row j of the same join stack. Chain-row key propagation mirrors the stock
 * NULL fills: a chain row with no match in dim j probes later dims with NULL keys, which is
 * what the stock plan's materialized NULLs produce.
 */
case class GpuJoinChainExec(
    // children must come first so Spark's `makeCopy` maps the transformed children list;
    // the remaining parameters ride `otherCopyArgs`.
    factChild: SparkPlan,
    dimChildren: Seq[SparkPlan],
    /** Dim link join types, in chain order (v1: all LeftOuter). */
    dimJoinTypes: Seq[JoinType],
    /** Per dim link, compareNullsEqual for its probe (the stock per-join value). */
    dimCompareNullsEqual: Seq[Boolean],
    /** Per dim link, its left key expressions (bound against their key source). */
    dimLeftKeys: Seq[Seq[Expression]],
    /** Per dim link, its right key expressions (bound against the dim's build output). */
    dimRightKeys: Seq[Seq[Expression]],
    /** Where each dim link's key expressions evaluate, in chain order. */
    dimKeySources: Seq[ChainKeySource],
    /** The opening inner link; its left child is the chain's streamed fact input. */
    factJoin: GpuBroadcastHashJoinExec)(
    /** The fact link's key expressions, bound against the fact join's sides. */
    factLeftKeys: Seq[Expression],
    factRightKeys: Seq[Expression],
    factCompareNullsEqual: Boolean) extends ShimSparkPlan with GpuExec {

  override def otherCopyArgs: Seq[AnyRef] = Seq[AnyRef](
    factLeftKeys.asInstanceOf[AnyRef],
    factRightKeys.asInstanceOf[AnyRef],
    java.lang.Boolean.valueOf(factCompareNullsEqual))

  import GpuMetric._
  import GpuJoinChainExec.{CHAIN_GATHER_TIME, CHAIN_LINKS, DESCRIPTION_CHAIN_GATHER_TIME,
    DESCRIPTION_CHAIN_LINKS}

  override lazy val additionalMetrics: Map[String, GpuMetric] = Map(
    OP_TIME_LEGACY -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_OP_TIME_LEGACY),
    CHAIN_GATHER_TIME -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_CHAIN_GATHER_TIME),
    CHAIN_LINKS -> createMetric(DEBUG_LEVEL, DESCRIPTION_CHAIN_LINKS))

  // Chain output = fact join output (inner: left ++ right) ++ each dim's build output with
  // left-outer nullability — GpuHashJoin.output of the replaced join stack. The dims flatten
  // because GpuHashJoin.output takes one flat right-side attribute list.
  override def output: Seq[Attribute] =
    GpuHashJoin.output(LeftOuter, factJoin.output, dimChildren.flatMap(_.output))

  override def children: Seq[SparkPlan] = Seq(factChild) ++ dimChildren

  /**
   * Resolve each dim child to the broadcast exchange it feeds from, with the same walk
   * `GpuBroadcastHashJoinExecBase.broadcastExchange` performs (project/query-stage/reuse).
   * Called once per RDD; the exchanges are stable plan references.
   */
  private lazy val dimBroadcastExchanges: Seq[GpuBroadcastExchangeExec] =
    dimChildren.map(resolveBroadcastExchange)

  private def resolveBroadcastExchange(child: SparkPlan): GpuBroadcastExchangeExec =
    child match {
      case ex: GpuBroadcastExchangeExec => ex
      case reused: ReusedExchangeExec =>
        resolveBroadcastExchange(reused.child)
      case bqse: BroadcastQueryStageExec =>
        resolveBroadcastExchange(bqse.plan)
      case other =>
        throw new IllegalStateException(
          s"chain dim build child is not a broadcast exchange: ${other.nodeName}")
    }

  override def outputPartitioning: Partitioning = factJoin.left.outputPartitioning

  override def outputOrdering: Seq[SortOrder] = factJoin.left.outputOrdering

  // The chain node makes no batching guarantee of its own: the fact child's streaming goal is
  // what the chain consumes and the boundary produces output batches directly.
  override def outputBatching: CoalesceGoal = null

  override protected def doExecute(): RDD[InternalRow] =
    throw new IllegalStateException("Row-based execution should not occur for this plan")

  override def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    val numOutputRows = gpuLongMetric(NUM_OUTPUT_ROWS)
    val numOutputBatches = gpuLongMetric(NUM_OUTPUT_BATCHES)
    val opTime = gpuLongMetric(OP_TIME_LEGACY)
    val chainGatherTime = gpuLongMetric(CHAIN_GATHER_TIME)
    val chainLinksMetric = gpuLongMetric(CHAIN_LINKS)

    val targetBatchSize = RapidsConf.GPU_BATCH_SIZE_BYTES.get(conf)
    val joinOptions = RapidsConf.getJoinOptions(conf, targetBatchSize)

    val factBroadcastSchema = factJoin.broadcastExchange.schema
    val dimBroadcastSchemas = dimBroadcastExchanges.map(_.schema)
    // (dimBroadcastExchanges is the lazy resolution above)
    val factBroadcast = factJoin.broadcastExchange.executeColumnarBroadcast[Any]()
    val dimBroadcasts = dimBroadcastExchanges.map(_.executeColumnarBroadcast[Any]())

    factJoin.left.executeColumnar().mapPartitions { factIter =>
      val iterator = new JoinChainIterator(
        factIter.map(LazySpillableColumnarBatch(_, "chain_fact_input")),
        factJoin.left.output,
        factBroadcast, dimBroadcasts, factBroadcastSchema, dimBroadcastSchemas,
        boundFactLeftKeys, boundFactRightKeys, boundDimLeftKeys, boundDimRightKeys,
        dimKeySources, factCompareNullsEqual, dimCompareNullsEqual,
        joinOptions, opTime, chainGatherTime, chainLinksMetric)
      iterator.map { cb =>
        numOutputRows += cb.numRows()
        numOutputBatches += 1
        cb
      }
    }
  }

  private lazy val boundFactLeftKeys =
    GpuBindReferences.bindGpuReferences(factLeftKeys, factJoin.left.output, allMetrics)

  private lazy val boundFactRightKeys =
    GpuBindReferences.bindGpuReferences(factRightKeys, factJoin.broadcastExchange.output,
      allMetrics)

  // Each dim link's left keys bind independently against its key source's output, so a probe
  // table carries exactly that link's key columns.
  private lazy val boundDimLeftKeys: Seq[Seq[GpuExpression]] =
    dimLeftKeys.indices.map { i =>
      val output = dimKeySources(i) match {
        case ChainKeySource.FactStream => factJoin.left.output
        case ChainKeySource.FactBuild => factJoin.broadcastExchange.output
        case ChainKeySource.DimIndex(j) => dimBroadcastExchanges(j).output
      }
      GpuBindReferences.bindGpuReferences(dimLeftKeys(i), output, allMetrics)
    }

  private lazy val boundDimRightKeys: Seq[Seq[GpuExpression]] =
    dimRightKeys.indices.map { i =>
      GpuBindReferences.bindGpuReferences(dimRightKeys(i),
        dimBroadcastExchanges(i).output, allMetrics)
    }
}

object GpuJoinChainExec {

  val CHAIN_GATHER_TIME = "chainGatherTime"
  val DESCRIPTION_CHAIN_GATHER_TIME = "Time spent gathering chained join output"

  val CHAIN_LINKS = "chainLinks"
  val DESCRIPTION_CHAIN_LINKS = "Number of chained dimension lookups recorded"
}

/**
 * The per-partition chain iterator: probes every link for each fact batch, then materializes
 * the whole chain at the boundary through one [[MultiJoinGather]]. Split/OOM handling and the
 * sized-gather flow come from [[SplittableJoinIterator]]; the chain's "built" side is the set
 * of broadcast batches, so the base class's single `builtBatch` is an unused placeholder.
 */
private[execution] class JoinChainIterator(
    factIter: Iterator[LazySpillableColumnarBatch],
    streamAttributes: Seq[Attribute],
    factBroadcast: Broadcast[Any],
    dimBroadcasts: Seq[Broadcast[Any]],
    factBroadcastSchema: StructType,
    dimBroadcastSchemas: Seq[StructType],
    boundFactLeftKeys: Seq[GpuExpression],
    boundFactRightKeys: Seq[GpuExpression],
    boundDimLeftKeys: Seq[Seq[GpuExpression]],
    boundDimRightKeys: Seq[Seq[GpuExpression]],
    dimKeySources: Seq[ChainKeySource],
    factCompareNullsEqual: Boolean,
    dimCompareNullsEqual: Seq[Boolean],
    joinOptions: JoinOptions,
    opTime: GpuMetric,
    chainGatherTime: GpuMetric,
    chainLinksMetric: GpuMetric)
    extends SplittableJoinIterator[PreparedJoinBatch](
      NvtxRegistry.JOIN_GATHER,
      factIter,
      streamAttributes,
      // The chain has no single built batch; the broadcast batches are task-scoped resources
      // below. The placeholder is closed by the base class and never read.
      LazySpillableColumnarBatch(
        GpuColumnVector.emptyBatchFromTypes(Array.empty[DataType]),
        "chain_unused_built"),
      joinOptions.targetSize,
      joinOptions.sizeEstimateThreshold,
      opTime = opTime,
      joinTime = chainGatherTime) {

  // Broadcast build batches, materialized on the GPU before the first chain batch (the stock
  // path materializes the build side after pulling the first stream batch; the chain does the
  // same by deferring this to the first prepareJoinBatch).
  private var materialized = false
  private var factBuiltBatch: LazySpillableColumnarBatch = null
  private val dimBuiltBatches = mutable.ListBuffer.empty[LazySpillableColumnarBatch]

  // Build-side key tables: identical every batch (the broadcast batches are fixed), so they
  // are computed once and held for the iterator's lifetime.
  private var factBuiltKeysTable: Table = null
  private val dimBuiltKeysTables = mutable.ListBuffer.empty[Table]

  // Per-fact-batch chain state; closed when that batch's boundary output has been consumed.
  private var chainState: JoinChainState = null
  private var factStreamBatch: LazySpillableColumnarBatch = null
  private var factLeftMap: GatherMap = null
  private var factRightMap: GatherMap = null
  private val batchKeyTables = mutable.ListBuffer.empty[Table]

  // Lazily computed fact build stats for the join-size split estimate.
  private var factBuildStats: Option[JoinBuildSideStats] = None

  Option(TaskContext.get()).foreach { tc =>
    onTaskCompletion(tc) {
      close()
    }
  }

  private def ensureBroadcasts(): Unit = {
    if (!materialized) {
      materialized = true
      val factBatch = NvtxIdWithMetrics(NvtxRegistry.BUILD_JOIN_TABLE, opTime) {
        GpuBroadcastHelper.getBroadcastBatch(factBroadcast, factBroadcastSchema)
      }
      factBuiltBatch = LazySpillableColumnarBatch(factBatch, "chain_fact_built")
      dimBroadcasts.indices.foreach { i =>
        val dimBatch = GpuBroadcastHelper.getBroadcastBatch(dimBroadcasts(i),
          dimBroadcastSchemas(i))
        dimBuiltBatches += LazySpillableColumnarBatch(dimBatch, s"chain_dim_built_$i")
      }
      withResource(GpuProjectExec.project(factBuiltBatch.getBatch, boundFactRightKeys)) {
        builtKeys =>
          factBuiltKeysTable = GpuColumnVector.from(builtKeys)
      }
      factBuiltBatch.allowSpilling()
      dimBuiltBatches.indices.foreach { i =>
        withResource(GpuProjectExec.project(dimBuiltBatches(i).getBatch,
          boundDimRightKeys(i))) { builtKeys =>
          dimBuiltKeysTables += GpuColumnVector.from(builtKeys)
        }
        dimBuiltBatches(i).allowSpilling()
      }
    }
  }

  /** Close one fact batch's chain state: maps, gathered key tables, and the fact wrapper. */
  private def closeChainState(): Unit = {
    if (chainState != null) {
      chainState.close()
      chainState = null
    }
    if (factLeftMap != null) {
      factLeftMap.close()
      factLeftMap = null
    }
    if (factRightMap != null) {
      factRightMap.close()
      factRightMap = null
    }
    batchKeyTables.safeClose()
    batchKeyTables.clear()
    if (factStreamBatch != null) {
      factStreamBatch.close()
      factStreamBatch = null
    }
  }

  /** Project `batch` with `keys`, returning a Table that owns its columns. */
  private def projectToKeyTable(
      batch: ColumnarBatch,
      keys: Seq[GpuExpression]): Table = {
    withResource(GpuProjectExec.project(batch, keys)) { keyBatch =>
      GpuColumnVector.from(keyBatch)
    }
  }

  /** Build-side keys for dim link `i` (computed once, reused for every batch). */
  private def dimBuiltKeysTable(i: Int): Table = dimBuiltKeysTables(i)

  /**
   * Evaluate a dim link's left keys on their source side and gather them into chain-row
   * space. `sourceMap` maps chain row -> source row; NULLIFY when the map can carry
   * JoinNoMatch sentinels (a dim build side), DONT_CHECK when it cannot (the fact sides).
   */
  private def chainKeysFor(
      source: LazySpillableColumnarBatch,
      keys: Seq[GpuExpression],
      sourceMap: GatherMap,
      nullify: Boolean): Table = {
    val sideKeys = projectToKeyTable(source.getBatch, keys)
    try {
      val gathered = sideKeys.gather(sourceMap.toColumnView(0, chainState.rowCount),
        if (nullify) OutOfBoundsPolicy.NULLIFY else OutOfBoundsPolicy.DONT_CHECK)
      batchKeyTables += gathered
      gathered
    } finally {
      sideKeys.close()
    }
  }

  /**
   * The chain-row key table for dim link `i`: its left keys evaluated on the link's key
   * source side and gathered into chain-row space. Each link gathers independently — the
   * per-batch cost is one small key-table gather per link, which is what makes the chain
   * probes exact.
   */
  private def keysForLink(i: Int): Table = {
    val source = dimKeySources(i)
    val side = source match {
      case ChainKeySource.FactStream => factStreamBatch
      case ChainKeySource.FactBuild => factBuiltBatch
      case ChainKeySource.DimIndex(j) => dimBuiltBatches(j)
    }
    val sourceMap = source match {
      case ChainKeySource.FactStream => factLeftMap
      case ChainKeySource.FactBuild => factRightMap
      case ChainKeySource.DimIndex(j) => chainState.getLinks(1 + j).rightMap
    }
    chainKeysFor(side, boundDimLeftKeys(i), sourceMap,
      nullify = source.isInstanceOf[ChainKeySource.DimIndex])
  }

  override protected def prepareJoinBatch(
      cb: LazySpillableColumnarBatch): PreparedJoinBatch = {
    ensureBroadcasts()
    // Chain rows ~= fact rows x fact build magnification (the dim links are 1:1), which is
    // the sizing estimate the stock inner join uses for its gather maps.
    val stats = factBuildStats.getOrElse {
      val s = JoinBuildSideStats.fromBatch(factBuiltBatch.getBatch, boundFactRightKeys)
      factBuildStats = Some(s)
      s
    }
    PreparedJoinBatch(Math.ceil(cb.numRows * stats.streamMagnificationFactor).toLong)
  }

  override protected def createGatherer(
      cb: LazySpillableColumnarBatch,
      prepared: Option[PreparedJoinBatch]): Option[JoinGatherer] = {
    prepared match {
      case None =>
        // Empty fact stream: the inner fact join produces nothing.
        None
      case Some(_) =>
        try {
          withRetryNoSplit {
            withRestoreOnRetry(retryables) {
              processBatch(cb)
            }
          }
        } catch {
          case oom @ (_: OutOfMemoryError | _: GpuOOM) =>
            closeChainState()
            // Split the fact batch and retry; the estimate assumes uniform key spread.
            val numBatches = Math.max(2, estimatedNumBatches(cb))
            splitAndSave(cb.getBatch, numBatches, Some(oom))
            None
        }
    }
  }

  private def retryables: Seq[Retryable] = {
    val all = mutable.ListBuffer.empty[Retryable]
    if (factBuiltBatch != null) {
      all += factBuiltBatch
    }
    if (factStreamBatch != null) {
      all += factStreamBatch
    }
    all ++= dimBuiltBatches
    all.toSeq
  }

  private def estimatedNumBatches(cb: LazySpillableColumnarBatch): Int = {
    val stats = factBuildStats.getOrElse {
      val s = JoinBuildSideStats.fromBatch(factBuiltBatch.getBatch, boundFactRightKeys)
      factBuildStats = Some(s)
      s
    }
    // Mirror the stock estimate: pick the number of splits whose join maps fit the target
    // size (two int32 gather maps).
    val maxJoinRows = Math.max(1, joinOptions.targetSize / (2 * Integer.BYTES))
    val estimated = Math.ceil(cb.numRows * stats.streamMagnificationFactor).toLong
    Math.min(cb.numRows, Math.ceil(estimated.toDouble / maxJoinRows).toInt)
  }

  /**
   * Run the whole chain for one fact batch and return the boundary gatherer, or None when
   * the fact join matched nothing.
   */
  private def processBatch(cb: LazySpillableColumnarBatch): Option[JoinGatherer] = {
    closeChainState()
    chainState = new JoinChainState
    chainLinksMetric += dimKeySources.size
    // Own reference to the fact batch: the caller's wrapper is closed after this returns.
    factStreamBatch = LazySpillableColumnarBatch(cb.getBatch, "chain_fact_stream")
    try {
      val factStreamKeys = projectToKeyTable(factStreamBatch.getBatch, boundFactLeftKeys)
      batchKeyTables += factStreamKeys
      // Fact link: the chain-row space starts as the inner output.
      val (leftMap, rightMap) =
        JoinChainOps.probeInner(factStreamKeys, factBuiltKeysTable, factCompareNullsEqual)
      factLeftMap = leftMap
      factRightMap = rightMap
      chainState.appendLink(JoinChainLink.factInner(leftMap, rightMap))

      // Dim links: evaluate each link's keys on their source side, gather into chain-row
      // space, and probe against that link's build keys.
      dimKeySources.indices.foreach { i =>
        withResource(keysForLink(i)) { chainKeys =>
          val (_, rightMap) = JoinChainOps.probeDimLookup(chainKeys,
            dimBuiltKeysTable(i), dimCompareNullsEqual(i))
          chainState.appendLink(JoinChainLink.dimLookup(rightMap))
        }
      }
      // Let the memory manager spill the wrappers while the boundary gathers lazily.
      factStreamBatch.allowSpilling()
      factBuiltBatch.allowSpilling()
      dimBuiltBatches.foreach(_.allowSpilling())
      makeBoundaryGatherer()
    } catch {
      case t: Throwable =>
        closeChainState()
        throw t
    }
  }

  /**
   * The boundary materialization: fact stream and fact build payloads through the fact link's
   * maps, and every dim's build payload through its right map, assembled into one
   * [[MultiJoinGather]] so the standard batched-gather flow applies. The wrappers are held
   * spill-only: the gatherer unspills on access and the chain state closes them after the
   * last row is gathered.
   */
  private def makeBoundaryGatherer(): Option[JoinGatherer] = {
    // Fact stream payload: DONT_CHECK — the fact-axis map's indices are in-bounds by join
    // semantics.
    val factStreamGatherer = JoinGatherer(
      LazySpillableGatherMap(factLeftMap, "chain_fact_map"),
      LazySpillableColumnarBatch.spillOnly(factStreamBatch),
      OutOfBoundsPolicy.DONT_CHECK)

    // Fact build payload: the fact right map's indices are in-bounds build rows.
    val factBuildGatherer = closeOnExcept(factStreamGatherer) { _ =>
      JoinGatherer(
        LazySpillableGatherMap(factRightMap, "chain_fact_build_map"),
        LazySpillableColumnarBatch.spillOnly(factBuiltBatch),
        OutOfBoundsPolicy.DONT_CHECK)
    }

    // Dim payloads: NULLIFY turns each JoinNoMatch entry into a NULL fill (the left-outer
    // absence), matching the stock plan's materialized NULLs.
    val dimGatherers = closeOnExcept(Seq[JoinGatherer](factStreamGatherer,
      factBuildGatherer)) { _ =>
      dimBuiltBatches.indices.map { i =>
        JoinGatherer(
          LazySpillableGatherMap(chainState.getLinks(1 + i).rightMap,
            s"chain_dim_map_$i"),
          LazySpillableColumnarBatch.spillOnly(dimBuiltBatches(i)),
          OutOfBoundsPolicy.NULLIFY)
      }
    }

    val gatherer = dimGatherers.foldLeft(MultiJoinGather(factStreamGatherer,
      factBuildGatherer)) { (acc, g) =>
      MultiJoinGather(acc, g)
    }
    if (gatherer.isDone) {
      gatherer.close()
      None
    } else {
      Some(gatherer)
    }
  }

  override def close(): Unit = {
    if (!closed) {
      // Super closes the active gatherer (which spills the chain wrappers) and the
      // placeholder built batch; then release the chain state and the broadcast batches.
      super.close()
      closeChainState()
      if (factBuiltBatch != null) {
        factBuiltBatch.close()
        factBuiltBatch = null
      }
      dimBuiltBatches.safeClose()
      dimBuiltBatches.clear()
      if (factBuiltKeysTable != null) {
        factBuiltKeysTable.close()
        factBuiltKeysTable = null
      }
      dimBuiltKeysTables.safeClose()
      dimBuiltKeysTables.clear()
    }
  }
}
