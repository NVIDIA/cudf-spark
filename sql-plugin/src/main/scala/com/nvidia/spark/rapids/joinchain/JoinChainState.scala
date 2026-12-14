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

package com.nvidia.spark.rapids.joinchain

import scala.collection.mutable

import ai.rapids.cudf.{GatherMap, Table}
import com.nvidia.spark.rapids.jni.JoinPrimitives

/**
 * One join link of an in-flight chain: the per-row build-row lookup the chain records instead
 * of materializing the dimension immediately.
 *
 * A `DimLookup` link's `rightMap` is a per-chain-row index into that link's build table, with
 * `JoinNoMatch` (cudf `cudf::JoinNoMatch`, `Int.MinValue`) where the row matched nothing; the
 * boundary materializer turns those entries into NULL fills via a NULLIFY gather, which is
 * exactly the stock left-outer semantics. A `FactInner` link records both maps of the chain's
 * opening inner join: the left map is the fact-axis map (chain row -> fact input row) and the
 * right map locates each chain row inside the fact build side's payload (recorded for the
 * native chain algebra's multi-inner composition; v1 chains have exactly one inner link).
 */
class JoinChainLink private[joinchain] (
    val kind: JoinChainLink.Kind,
    val rightMap: GatherMap,
    val leftMap: Option[GatherMap]) extends AutoCloseable {

  private[joinchain] var closed = false

  def isFactInner: Boolean = kind == JoinChainLink.FactInner

  def isDimLookup: Boolean = kind == JoinChainLink.DimLookup

  override def close(): Unit = {
    if (!closed) {
      closed = true
      rightMap.close()
      leftMap.foreach(_.close())
    }
  }

  /** Finalizer as a safety net: the maps hold device memory the chain normally closes first. */
  override def finalize(): Unit = {
    if (!closed) {
      close()
    }
  }
}

object JoinChainLink {
  /** Link classification, mirroring cudf's `chain_join_type` split for the v1 algebra. */
  sealed trait Kind
  case object FactInner extends Kind
  case object DimLookup extends Kind

  def factInner(left: GatherMap, right: GatherMap): JoinChainLink =
    new JoinChainLink(FactInner, right, Some(left))

  def dimLookup(rightMap: GatherMap): JoinChainLink =
    new JoinChainLink(DimLookup, rightMap, None)
}

/**
 * Per-task execution state of one join chain: the chain of recorded links. Owned by the chain
 * exec's task; consumed and closed by the same task once the chain's boundary output has been
 * fully gathered, so the state never outlives a batch boundary (v1: no cross-stage chains).
 * A task failure mid-chain is covered by the links' finalizers as a GC safety net.
 */
class JoinChainState extends AutoCloseable {
  private val links = mutable.ListBuffer.empty[JoinChainLink]

  /** Total rows the chain is deciding over (the fact-axis length after all links so far). */
  private var rowCountInternal: Int = 0

  def rowCount: Int = rowCountInternal

  def linkCount: Int = links.length

  /**
   * Append a link. The state takes ownership and closes the link once the boundary
   * materialization is done — every map is still needed for its side's gather until then.
   *
   * A dim-lookup link must be 1:1 over the current chain rows (the right map's row count
   * equals the chain row count); a broken invariant here means the chain algebra is broken,
   * so it fails loudly rather than corrupting the materialized output.
   */
  def appendLink(link: JoinChainLink): Unit = {
    if (link.isFactInner) {
      rowCountInternal = link.leftMap.map(_.getRowCount).getOrElse(0L).toInt
    } else {
      require(link.rightMap.getRowCount == rowCountInternal,
        s"dim lookup right map has ${link.rightMap.getRowCount} rows, " +
          s"chain state has $rowCountInternal")
    }
    links += link
  }

  def getLinks: Seq[JoinChainLink] = links

  override def close(): Unit = {
    links.foreach(_.close())
    links.clear()
    rowCountInternal = 0
  }
}

/**
 * Per-batch chain probes for the v1 join-chain path.
 *
 * v1 implements the chain algebra with the stock JNI join primitives (the same
 * [[JoinPrimitives]] calls the single-join path uses); the native `join_chain` API
 * (`probe_selected_chain` / `left_join_selected` / `join_chain::advance`) is the follow-up
 * seam these methods delegate to once its JNI bindings land in cudf-spark-jni. The v1 seam is
 * exactly: per-link probe + per-row build-map recording, with no Scala-side composition
 * kernels — every dim-lookup probe runs on the chain rows themselves, so its right map is
 * already in chain-row space (the row-count invariant is asserted at [[JoinChainState.appendLink]]).
 */
object JoinChainOps {
  /** `cudf::JoinNoMatch` (cudf `join/join.hpp`). */
  val JoinNoMatch: Int = Int.MinValue

  /**
   * Probe an inner fact link. Returns the (left, right) gather maps in the shape the stock
   * `JoinImpl.innerHashJoinBuildRight` produces; the caller owns both maps.
   */
  def probeInner(leftKeys: Table, rightKeys: Table, compareNullsEqual: Boolean)
      : (GatherMap, GatherMap) = {
    val maps = JoinPrimitives.hashInnerJoin(leftKeys, rightKeys, compareNullsEqual)
    try {
      require(maps.length == 2,
        s"expected 2 gather maps from hashInnerJoin, got ${maps.length}")
      (maps(0), maps(1))
    } catch {
      case t: Throwable =>
        maps.foreach(_.close())
        throw t
    }
  }

  /**
   * Probe a left-outer dimension-lookup link. Returns the (left, right) gather maps in the
   * shape the stock `JoinImpl.leftOuterHashJoinBuildRight` produces. The right map carries
   * [[JoinNoMatch]] for rows that matched nothing; the left map is the identity over the
   * left table and the caller closes it without materializing it.
   */
  def probeDimLookup(leftKeys: Table, rightKeys: Table, compareNullsEqual: Boolean)
      : (GatherMap, GatherMap) = {
    val maps = leftKeys.leftJoinGatherMaps(rightKeys, compareNullsEqual)
    try {
      require(maps.length == 2,
        s"expected 2 gather maps from leftJoinGatherMaps, got ${maps.length}")
      (maps(0), maps(1))
    } catch {
      case t: Throwable =>
        maps.foreach(_.close())
        throw t
    }
  }
}
