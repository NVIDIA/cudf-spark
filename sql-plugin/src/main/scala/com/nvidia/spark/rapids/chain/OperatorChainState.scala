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

import ai.rapids.cudf.{DeviceMemoryBuffer, Table}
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

/** One axis of the chain state, the cudf `row_map_view` triple. */
case class SpineMap(
    /** Axis addressing mode the native chain stores for this axis. */
    kind: AxisKind.Value,
    /** Output row -> source row for `Explicit`; null for identity/strided. */
    gatherMap: DeviceMemoryBuffer,
    /** Per-output-row presence bits; null when every row is present. */
    presence: DeviceMemoryBuffer,
    /** Output rows this axis resolves. */
    numRows: Int)

/**
 * Axis addressing mode, mirroring `JoinChain.AXIS_*`. The ids are the exact Java constants
 * (0/1/2) the JNI adapter crosses; `Enumeration` ids make the mapping structural.
 */
object AxisKind extends Enumeration {
  type AxisKind = Value
  /** Output row i addresses source row i. */
  val Identity = Value(JoinChain.AXIS_IDENTITY)
  /** Output row i addresses source row gatherMap[i]; absence per presence bits. */
  val Explicit = Value(JoinChain.AXIS_EXPLICIT)
  /** Output row i addresses source row offset + i * stride. */
  val Strided = Value(JoinChain.AXIS_STRIDED)
}

/**
 * One non-spine input a link touches (a join link carries exactly one — the build side).
 * `sourceId` indexes the chain's source table list the boundary materialize consumes.
 */
case class LinkInput(
    /** Which chain source this input's rows address. */
    sourceId: Int,
    /** Output row -> source row for `Explicit`; null for identity/strided. */
    gatherMap: DeviceMemoryBuffer,
    /** Per-output-row presence bits; null when every row is present. */
    presence: DeviceMemoryBuffer,
    /** Column count the input contributes to the boundary output. */
    payloadColumns: Int)

/**
 * One link of an in-flight chain: what the operator is, how it reshapes the chain, and the
 * per-axis maps its advance produced. The links accumulate in spine order — chain order =
 * output order (an audit finding root-caused to reversed accumulation in the v1 walk).
 */
case class OperatorLink(
    kind: OperatorKind,
    reshape: ReshapeSemantics,
    /** The link's spine-axis map (the new fact axis the native advance installed). */
    spineMap: SpineMap,
    /** The link's non-spine inputs, each with its own axis map. */
    inputs: Seq[LinkInput])

/**
 * Per-batch chain state: the spine-side and per-input maps of every accumulated link,
 * decision-ready for the boundary materialization. Owned by the chain exec's task and closed
 * at the batch boundary — the state never outlives a batch boundary (no cross-stage chains),
 * with a finalizer as the GC safety net for a task failure mid-chain.
 *
 * This is the plugin-owned generic carrier: it records exactly the data the JNI adapter
 * consumes (axis kind/map/presence per axis, source binding ids) and nothing join-specific.
 */
class OperatorChainState extends AutoCloseable {

  private val linkBuffer = mutable.ListBuffer.empty[OperatorLink]
  private var closed = false
  private var allIdentity = true
  private var sourceCountInternal = 0
  private val sourceRowCounts = mutable.ListBuffer.empty[Int]

  /**
   * Rows the chain is deciding over: the last link's spine length, or — before the first
   * link — the fact source's rows, the identity seed a preserving link must mirror.
   */
  def rowCount: Int = linkBuffer.lastOption
    .map(_.spineMap.numRows)
    .getOrElse(sourceRowCounts.headOption.getOrElse(0))

  /** The accumulated links, in spine order (chain order = output order). */
  def links: Seq[OperatorLink] = linkBuffer.toList

  /** Number of distinct source tables the chain resolves against. */
  def sourceCount: Int = sourceCountInternal

  /** Row count of source `i` (the fact table is source 0 for the join backend). */
  def sourceRowCount(sourceId: Int): Int = sourceRowCounts(sourceId)

  /** True when every axis so far is the identity — the boundary may then copy zero-copy. */
  def isFactIdentity: Boolean = allIdentity

  /**
   * Append a link in spine order. The state takes ownership of the link's device buffers and
   * closes them at the batch boundary. A broken row-count invariant here means the chain
   * algebra is broken upstream, so it fails loudly rather than corrupting the materialized
   * output (the v1 `appendLink` require pattern).
   */
  def appendLink(link: OperatorLink): Unit = {
    if (link.reshape == ReshapeSemantics.Reshaping) {
      // A reshaping link reindexes every accumulated axis; the spine map it records is the
      // new output row space.
      allIdentity = allIdentity && link.spineMap.kind == AxisKind.Identity
    } else if (link.reshape == ReshapeSemantics.Preserving1to1) {
      // The spine survives 1:1: the link's spine map must mirror the previous spine length.
      require(link.spineMap.numRows == rowCount,
        s"preserving link spine has ${link.spineMap.numRows} rows, chain state has $rowCount")
      allIdentity = allIdentity && link.spineMap.kind == AxisKind.Identity
    }
    linkBuffer += link
  }

  /** Declare a chain source (the fact table first, then each link input's table). */
  def addSource(numRows: Int): Unit = {
    sourceRowCounts += numRows
    sourceCountInternal += 1
  }

  override def close(): Unit = {
    if (!closed) {
      closed = true
      linkBuffer.foreach { link =>
        if (link.spineMap.gatherMap != null) link.spineMap.gatherMap.close()
        if (link.spineMap.presence != null) link.spineMap.presence.close()
        link.inputs.foreach { input =>
          if (input.gatherMap != null) input.gatherMap.close()
          if (input.presence != null) input.presence.close()
        }
      }
      linkBuffer.clear()
      sourceRowCounts.clear()
      sourceCountInternal = 0
    }
  }

  /** Finalizer as a safety net: the maps hold device memory the chain normally closes first. */
  override def finalize(): Unit = {
    close()
  }
}

/**
 * The ONLY place that touches `com.nvidia.spark.rapids.jni.JoinChain` (D5): the plugin-side
 * adapter over the native join-chain surface. Every method closes its intermediates on all
 * paths via `withResource`/`closeOnExcept` (the B8 ownership discipline).
 *
 * Key-space contract (verified against the cudf probe kernel, `hash_csr_probe_
 * selected_count_kernel`): the native probe consumes `factKeys` rows in the chain's CURRENT
 * fact-axis row space — each probe row resolves through the fact axis via `resolved_row`,
 * and an absent selection row matches nothing. So per-batch probe keys must be produced in
 * the chain's current chain-row space, which is exactly what the native `materialize` with a
 * key-column binding produces (present rows gather their bound values; absent rows read as
 * NULL — and NULL keys match nothing under SQL null-unequal semantics).
 */
object OperatorChainOps {

  /** Create a chain whose fact axis is the identity over `rows` rows (B9.4 dim-lookups-only). */
  def newIdentityChain(rows: Int): JoinChain = JoinChain.createIdentity(rows)

  /** Create an unseeded chain (RIGHT/FULL_OUTER over a 0-row fact stream). */
  def newEmptyChain(): JoinChain = JoinChain.createEmpty()

  /**
   * Build the reusable hash table over one link's build-side keys (per task per input —
   * never rebuilt per batch, the B9.2 requirement).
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
