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

import scala.collection.mutable

import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.LazySpillableColumnarBatch
import com.nvidia.spark.rapids.jni.JoinChain

/**
 * The operator kind a chain link applies. Extensible by design: the chain carrier and the
 * adapter layer treat a link as (operator kind, reshape semantics, spine mapping, inputs),
 * so a new operator kind plugs in without reshaping the chain state. Only the join kind is
 * implemented this campaign; the other kinds carry no adapter and no eligibility rule.
 */
sealed trait OperatorKind

object OperatorKind {
  /**
   * A hash-join link. The link's reshape semantics come from the join type: inner reshapes
   * the spine (one output row per match), left outer preserves it 1:1 and appends an
   * absence-carrying axis, and right/full outer are chain-final.
   */
  case object JoinOp extends OperatorKind

  /**
   * Extension seam (designed, not implemented): a spine-shrinking filter link. No adapter or
   * eligibility rule this campaign; a future adapter would emit one chain row per surviving
   * spine row.
   */
  case object FilterOp extends OperatorKind

  /**
   * Extension seam (designed, not implemented): a segmented-spine aggregate link. No adapter
   * or eligibility rule this campaign; a future adapter would emit one chain row per group
   * over the spine's segmentation.
   */
  case object AggregateOp extends OperatorKind
}

/**
 * The reshape semantics one link applies to the accumulated chain state.
 *
 * The mapping to cudf's `chain_join_type` algebra (the join backend's contract):
 * `Reshaping` reads the join kinds whose probe reindexes every accumulated axis (INNER);
 * `Preserving1to1` reads LEFT_OUTER (the spine axis survives 1:1 and a new absence-carrying
 * axis is appended); `ChainFinal` reads RIGHT_OUTER/FULL_OUTER (the output row space becomes
 * right-major, so no link may follow).
 */
sealed trait ReshapeSemantics

object ReshapeSemantics {
  /** The link reindexes every accumulated axis (join INNER). */
  case object Reshaping extends ReshapeSemantics
  /** The spine is preserved 1:1 and the link's inputs append a new axis (join LEFT_OUTER). */
  case object Preserving1to1 extends ReshapeSemantics
  /** The link reindexes the chain right-major and terminates it (join RIGHT/FULL_OUTER). */
  case object ChainFinal extends ReshapeSemantics
}

/**
 * The LIVE batch-scoped chain state one `ChainPipelineIterator` owns per spine batch. It
 * holds the native chain being advanced, the spine batch reference (the chain's axis 0), the
 * per-step build batches appended in spine order (axes 1..m), and the boundary bindings
 * computed by the wrapper's compiler. The state never outlives a batch boundary: the pipeline
 * iterator closes it on every exit path (zero-match short-circuit, boundary gather close, OOM
 * split, exception).
 *
 * Ownership is single-owner per resource: `close()` closes the native chain only. The spine
 * batch stays owned by the pipeline iterator (it closes the wrapper after each batch), and
 * the build batches stay owned by their task-scoped steps — so a state close never destroys
 * a batch the retry must replay.
 */
final class ActiveChainState private[chain] (
    /** The native chain for this batch. */
    val nativeChain: JoinChain,
    /** This batch's spine input, the chain's source 0; NOT owned by the state. */
    val spineBatch: LazySpillableColumnarBatch,
    /** Per-boundary-column source index, in output order (spine columns first). */
    val bindingSources: Array[Int],
    /** Per-boundary-column column index within its source, in output order. */
    val bindingColumns: Array[Int]) extends AutoCloseable {

  private val buildBatches = mutable.ArrayBuffer.empty[LazySpillableColumnarBatch]
  private var closed = false

  /** Rows the chain is currently deciding over (the native chain's row count). */
  def rowCount: Int = nativeChain.size()

  /** Register this step's build batch as a chain source (appended in spine order). */
  def addSource(batch: LazySpillableColumnarBatch): Unit = {
    buildBatches += batch
  }

  /** The chain's sources in axis order: 0 = the spine stream, then the build batches. */
  def sources: Seq[LazySpillableColumnarBatch] = spineBatch +: buildBatches.toSeq

  override def close(): Unit = {
    if (!closed) {
      closed = true
      nativeChain.close()
    }
  }
}

object ActiveChainState {
  /**
   * Open one batch's chain state. A chain whose opening link reshapes the spine (the INNER
   * fact join) starts from an UNSEEDED chain — the link's advance installs the fact axis from
   * the link itself. A pure left-outer chain (dim lookups only over the raw spine) seeds an
   * IDENTITY axis over the spine rows.
   */
  def open(
      spineBatch: LazySpillableColumnarBatch,
      hasFactJoin: Boolean,
      bindingSources: Array[Int],
      bindingColumns: Array[Int]): ActiveChainState = {
    val chain = if (hasFactJoin) {
      OperatorChainOps.newEmptyChain()
    } else {
      OperatorChainOps.newIdentityChain(spineBatch.numRows)
    }
    new ActiveChainState(chain, spineBatch, bindingSources, bindingColumns)
  }
}

/**
 * The ONLY place that touches `com.nvidia.spark.rapids.jni.JoinChain`: the plugin-side
 * adapter over the native join-chain surface. Every method closes its intermediates on all
 * paths via `withResource`/`closeOnExcept` (single-owner per resource on every path).
 *
 * Key-space contract (verified against the cudf probe kernel, `hash_csr_probe_
 * selected_count_kernel`): the native probe hashes each chain row's key at the SPINE row the
 * chain's fact axis resolves to (`resolved_row`), and an absent selection row matches nothing.
 * Per-batch probe keys are therefore produced in SPINE SOURCE row space — projected directly
 * from the raw spine batch (see `BroadcastJoinChainAdapter.projectProbeKeys`) — never gathered
 * to chain-row space. The boundary `materialize` binds output columns by (source index,
 * column index) so each gathered value comes from its own source table.
 */
object OperatorChainOps {

  /** Create a chain whose fact axis is the identity over `rows` rows (the dim-lookups-only
    * chain seeds this way instead of an opening join). */
  def newIdentityChain(rows: Int): JoinChain = JoinChain.createIdentity(rows)

  /** Create an unseeded chain (RIGHT/FULL_OUTER over a 0-row fact stream). */
  def newEmptyChain(): JoinChain = JoinChain.createEmpty()

  /**
   * Build the reusable hash table over one link's build-side keys (per task per input —
   * never rebuilt per batch).
   */
  def buildHash(keys: Table, nullsEqual: Boolean): JoinChain.HashBuild =
    JoinChain.HashBuild.build(keys, nullsEqual)

  /**
   * Probe one link against a prebuilt hash and advance it into the chain in one call.
   * The link is consumed by `advance` on success; on failure between probe and advance the
   * link is closed here so its device buffers never escape the call.
   */
  def probeAndAdvance(
      chain: JoinChain,
      hashBuild: JoinChain.HashBuild,
      chainKeys: Table,
      joinKind: Int): Unit = {
    var link: JoinChain.ChainLink = null
    try {
      link = chain.probe(chainKeys, hashBuild, joinKind)
      chain.advance(link, joinKind)
      link = null
    } finally {
      if (link != null) {
        link.close()
      }
    }
  }

  /**
   * The boundary materialization: one native gather over the chain's axes, binding output
   * column j to `sources(bindingSources(j))`'s column `bindingColumns(j)`. Present rows
   * gather their bound values; absent rows read as SQL NULL in every bound column.
   */
  def materialize(
      chain: JoinChain,
      sources: Seq[Table],
      bindingSources: Array[Int],
      bindingColumns: Array[Int]): Table =
    chain.materialize(sources.toArray, bindingSources, bindingColumns)
}
