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

import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.plans.{InnerLike, LeftOuter}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.rapids.execution.{GpuBroadcastHashJoinExec, GpuHashJoin}
import org.apache.spark.sql.rapids.execution.GpuJoinChainExec
import com.nvidia.spark.rapids.GpuBuildRight

/**
 * Plan-shape analysis for the join-chain selection rewrite (Step 4b, v1).
 *
 * A chain of back-to-back GPU hash joins over the same streamed fact side materializes the
 * whole fact table at every join, although each join probes only 1-2 key columns and appends
 * one dimension. The chain rewrite defers those materializations: every link records a
 * per-row build-row lookup and the chain boundary materializes fact + dimension columns once.
 *
 * v1 eligibility gate (hard, from the campaign plan):
 * - The opening link is a `GpuBroadcastHashJoinExec` with an AST-free inner join type,
 *   BuildRight (the fact input streams on its left).
 * - Every following link is a `GpuBroadcastHashJoinExec` with an AST-free left-outer type,
 *   BuildRight, stacked DIRECTLY on the link below it: no intervening operators at all, not
 *   even a row-count-preserving project (aliases would need rebinding through the chain, and
 *   v1 refuses them rather than risk a wrong remap).
 * - Every link's build side is the broadcast exchange itself: no projects between the join
 *   and its `GpuBroadcastExchangeExec` (the chain gathers from the broadcast batch).
 * - No existence joins, no full outer, no right outer, and no shuffled links in v1
 *   (`GpuShuffledSymmetricHashJoinExec` / `GpuShuffledAsymmetricHashJoinExec` stay on the
 *   stock path: their probe-side batching interacts with the fact-axis identity in ways the
 *   v1 gate does not cover).
 * - Build keys are deterministic, and no link needs a build-side null filter (the
 *   compare-nulls-equal struct-key case the stock path pre-filters).
 * - Each dim lookup's key expressions reference exactly one chain side (the fact input, the
 *   fact join's build side, or one earlier dim's build side), so the chain can evaluate them
 *   per batch by projecting on that side and gathering through its chain-row map.
 * - A single inner join has no deferred dimension and never rewrites.
 * - AQE: the rule runs in `GpuTransitionOverrides` before exchange/query-stage generation and
 *   is not re-run for re-planned stages, so re-planned stages are naturally excluded.
 *
 * Everything else falls back to the stock plan per join: the rewrite refuses at the first
 * node that breaks the chain and leaves the whole stock subtree untouched.
 */
/**
 * Where a dim lookup's key expressions are evaluated before the chain-row gather. The side
 * owns every attribute the link's key expressions reference.
 */
object ChainKeySource {
  /** Keys evaluate on the streamed fact input (gathered to chain rows via the fact map). */
  case object FactStream extends ChainKeySource
  /** Keys evaluate on the fact join's build side (gathered via the fact right map). */
  case object FactBuild extends ChainKeySource
  /** Keys evaluate on dim `j`'s build side (gathered via that dim's right map). */
  final case class DimIndex(j: Int) extends ChainKeySource
}

/** The trait lives at the file top level so the exec can pattern-match its cases. */
sealed trait ChainKeySource

object JoinChainRule extends Logging {

  /**
   * The rewrite decision the rule hands to the exec. `factJoin` is the opening link (inner,
   * over the fact input) and `dimJoins` are the trailing left-outer lookups in chain order.
   * The chain output equals
   * `GpuHashJoin.output(LeftOuter, factJoin.output, dimJoins.map(_.right.output))`, i.e.
   * `factJoin.output ++ dimJoins.map(_.right.output.map(_.withNullability(true)))`.
   */
  final case class ChainShape(
      /** The opening inner link. */
      factJoin: GpuBroadcastHashJoinExec,
      /** The trailing left-outer links, in chain order (chain order = output order). */
      dimJoins: Seq[GpuBroadcastHashJoinExec],
      /** Where each dim link's key expressions evaluate, dimJoins order. */
      dimKeySources: Seq[ChainKeySource])

  /**
   * Why a plan node or link could not join the chain. Reported rather than silently skipped
   * so an ineligible shape is explained and tests can assert the exact reason.
   */
  sealed trait Refusal {
    def reason: String
  }

  object Refusal {
    final case class NotJoin(nodeName: String) extends Refusal {
      override def reason: String = s"$nodeName is not a broadcast hash join"
    }

    final case class NotFactInner(joinType: String) extends Refusal {
      override def reason: String = s"$joinType opening link is not an eligible fact inner join"
    }

    final case class NotDimLookup(joinType: String) extends Refusal {
      override def reason: String = s"$joinType link is not an eligible dim lookup"
    }

    final case class Conditional(override val reason: String) extends Refusal
  }

  import Refusal._

  /** The opening fact link, when `plan` is an eligible inner broadcast hash join. */
  private def asFactJoin(plan: SparkPlan): Either[Refusal, GpuBroadcastHashJoinExec] =
    plan match {
      case bhj: GpuBroadcastHashJoinExec =>
        if (!bhj.joinType.isInstanceOf[InnerLike]) {
          Left(NotFactInner(bhj.joinType.toString))
        } else if (bhj.condition.isDefined) {
          Left(Conditional(
            "inner fact join has a condition; the AST filter reindexes the fact axis"))
        } else if (bhj.buildSide != GpuBuildRight) {
          Left(Conditional("inner fact join must stream the fact side on the left"))
        } else {
          checkCommonLink(bhj, "inner fact join")
        }
      case other =>
        Left(NotJoin(other.nodeName))
    }

  /**
   * Classify one candidate dim-lookup link. The link is eligible when it is an unconditional
   * left-outer broadcast hash join, BuildRight, with the common per-link checks passing.
   */
  private def asDimLink(plan: SparkPlan): Either[Refusal, GpuBroadcastHashJoinExec] =
    plan match {
      case bhj: GpuBroadcastHashJoinExec =>
        if (bhj.joinType != LeftOuter) {
          Left(NotDimLookup(bhj.joinType.toString))
        } else if (bhj.condition.isDefined) {
          Left(Conditional(
            "left outer link has a condition; the AST filter reindexes the fact axis"))
        } else if (bhj.buildSide != GpuBuildRight) {
          Left(Conditional("dim lookup must keep the fact side on the left (streamed)"))
        } else {
          checkCommonLink(bhj, "dim lookup")
        }
      case other =>
        Left(NotJoin(other.nodeName))
    }

  /** Checks every link must pass regardless of its join type. */
  private def checkCommonLink(
      bhj: GpuBroadcastHashJoinExec,
      what: String): Either[Refusal, GpuBroadcastHashJoinExec] = {
    val keys = bhj.leftKeys ++ bhj.rightKeys
    if (keys.exists(_.deterministic == false)) {
      Left(Conditional(s"$what has nondeterministic join keys"))
    } else if (bhj.right.output.isEmpty || bhj.left.output.isEmpty) {
      Left(Conditional(s"$what has an empty side; the boundary gatherer needs both payloads"))
    } else if (GpuHashJoin.buildSideNeedsNullFilter(bhj.joinType,
        GpuHashJoin.compareNullsEqual(bhj.joinType, bhj.rightKeys),
        bhj.buildSide, bhj.rightKeys)) {
      Left(Conditional(s"$what needs a build-side null filter; not supported in v1"))
    } else {
      Right(bhj)
    }
  }

  /**
   * Analyze `plan` as the top of a chain. Returns the chain shape or the refusal of the
   * first node that breaks it. The v1 chain shape is an inner fact link at the bottom with
   * left-outer dim links stacked directly above it; the top link must be a dim lookup
   * (a lone inner join has no deferred dimension).
   */
  def analyze(plan: SparkPlan): Either[Refusal, ChainShape] = {
    val top = plan match {
      case j: GpuBroadcastHashJoinExec => j
      case other => return Left(NotJoin(other.nodeName))
    }
    if (!top.joinType.isInstanceOf[InnerLike] && top.joinType != LeftOuter) {
      return Left(NotDimLookup(top.joinType.toString))
    }
    if (top.joinType.isInstanceOf[InnerLike] &&
        !top.left.isInstanceOf[GpuBroadcastHashJoinExec]) {
      // A lone inner join (or an inner whose left is not a dim lookup) has no deferred
      // dimension to materialize; the stock path wins.
      return Left(Conditional("chain has no dimension links"))
    }
    val dimLinks = scala.collection.mutable.ListBuffer.empty[GpuBroadcastHashJoinExec]
    if (top.joinType == LeftOuter) {
      asDimLink(top) match {
        case Right(link) => dimLinks += link
        case Left(refusal) => return Left(refusal)
      }
    }
    var lower: SparkPlan = top.left
    while (true) {
      lower match {
        case bhj: GpuBroadcastHashJoinExec if bhj.joinType == LeftOuter =>
          asDimLink(bhj) match {
            case Right(link) =>
              dimLinks += link
              lower = link.left
            case Left(refusal) => return Left(refusal)
          }
        case bhj: GpuBroadcastHashJoinExec =>
          // The bottom of the chain: the fact link. Its inner type was checked above.
          // A fact join with no dim link above it has no deferred dimension; the stock
          // path wins.
          return asFactJoin(bhj) match {
            case Right(factJoin) if dimLinks.nonEmpty =>
              analyzeShape(factJoin, dimLinks.toList)
            case Right(_) => Left(Conditional("chain has no dimension links"))
            case Left(refusal) => Left(refusal)
          }
        case other =>
          // Not a join: the chain walk ended without an inner fact link. Return instead
          // of looping (the walk below a scan/aggregate/exchange cannot continue).
          return Left(NotJoin(other.nodeName))
      }
    }
    // Unreachable: the loop always returns.
    Left(Conditional("unreachable chain walk state"))
  }

  private def analyzeShape(
      factJoin: GpuBroadcastHashJoinExec,
      dimLinks: List[GpuBroadcastHashJoinExec]): Either[Refusal, ChainShape] = {
    if (dimLinks.isEmpty) {
      // A single inner join has no deferred dimension to materialize; the stock path wins.
      Left(Conditional("chain has no dimension links"))
    } else {
      val sources = scala.collection.mutable.ListBuffer.empty[ChainKeySource]
      dimLinks.foreach { link =>
        resolveKeySource(link, factJoin, dimLinks) match {
          case Right(source) => sources += source
          case Left(refusal) => return Left(refusal)
        }
      }
      Right(ChainShape(factJoin, dimLinks, sources.toList))
    }
  }

  /**
   * Resolve where a dim link's key expressions evaluate. Every referenced attribute of the
   * link's left keys must belong to exactly one chain side: the fact input, the fact join's
   * build side, or one earlier dim's build side. The chain output carries those same
   * attributes (by expression id), so evaluating on the side and gathering through that
   * side's chain-row map reproduces the key values the stock join would probe.
   */
  private def resolveKeySource(
      link: GpuBroadcastHashJoinExec,
      factJoin: GpuBroadcastHashJoinExec,
      dimLinks: List[GpuBroadcastHashJoinExec])
      : Either[Refusal, ChainKeySource] = {
    val refIds = link.leftKeys.flatMap(_.references.map(_.exprId)).toSet
    val factStreamIds = factJoin.left.output.map(_.exprId).toSet
    val factBuildIds = factJoin.right.output.map(_.exprId).toSet
    val dimIdx = dimLinks.indexOf(link)
    val earlierDims = dimLinks.take(dimIdx)

    def checkSide(ids: Set[org.apache.spark.sql.catalyst.expressions.ExprId]): Boolean =
      refIds.subsetOf(ids)

    if (refIds.isEmpty) {
      Left(Conditional("dim lookup keys reference nothing"))
    } else if (checkSide(factStreamIds)) {
      Right(ChainKeySource.FactStream)
    } else if (checkSide(factBuildIds)) {
      Right(ChainKeySource.FactBuild)
    } else {
      val dimMatch = earlierDims.zipWithIndex.collectFirst {
        case (d, j) if checkSide(d.right.output.map(_.exprId).toSet) => j
      }
      dimMatch match {
        case Some(j) => Right(ChainKeySource.DimIndex(j))
        case None =>
          Left(Conditional(
            "dim lookup keys span multiple chain sides or reference an unknown attribute"))
      }
    }
  }

  /**
   * Rewrite the whole plan: every top-of-chain eligible chain becomes a
   * [[GpuJoinChainExec]], everything else is untouched. This is the
   * `GpuTransitionOverrides` entry point. `transformDown` visits the top of each chain
   * first, so the maximal eligible chain at each top-of-chain join is rewritten once and
   * the descendants of ineligible subtrees still get visited (per-subtree fallback; real
   * query roots are rarely joins — `insertColumnarFromGpu` runs immediately before this
   * rule).
   */
  def apply(plan: SparkPlan): SparkPlan = plan.transformDown {
    case bhj: GpuBroadcastHashJoinExec =>
      rewrite(bhj) match {
        case Right(exec) => exec
        case Left(refusal) =>
          logDebug(s"join chain selection refused at ${bhj.nodeName}: ${refusal.reason}")
          bhj
      }
    case other => other
  }

  /**
   * Rewrite the eligible chain at the top of `plan` into a [[GpuJoinChainExec]]. The stock
   * plan stays when the shape is ineligible (per-join fallback), which is the caller's
   * contract with `GpuTransitionOverrides`.
   */
  def rewrite(plan: SparkPlan): Either[Refusal, GpuJoinChainExec] =
    analyze(plan).map { shape =>
      val factJoin = shape.factJoin
      GpuJoinChainExec(
        // children first: factChild, then each dim's build child (Spark's makeCopy maps the
        // transformed children list positionally; the rest ride otherCopyArgs).
        factJoin.left,
        shape.dimJoins.map(_.right),
        shape.dimJoins.map(_.joinType),
        shape.dimJoins.map { j => GpuHashJoin.compareNullsEqual(j.joinType, j.rightKeys) },
        shape.dimJoins.map(_.leftKeys),
        shape.dimJoins.map(_.rightKeys),
        shape.dimKeySources,
        factJoin)(
        // second parameter list: the fact link's keys ride otherCopyArgs
        factJoin.leftKeys,
        factJoin.rightKeys,
        GpuHashJoin.compareNullsEqual(factJoin.joinType, factJoin.leftKeys))
    }

}
