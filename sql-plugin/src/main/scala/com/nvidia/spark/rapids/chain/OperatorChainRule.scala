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

import scala.annotation.tailrec

import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.ExprId
import org.apache.spark.sql.catalyst.plans.{InnerLike, JoinType, LeftOuter}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanExec, BroadcastQueryStageExec,
  ShuffleQueryStageExec}
import org.apache.spark.sql.execution.exchange.ReusedExchangeExec
import org.apache.spark.sql.rapids.execution.{GpuBroadcastExchangeExec, GpuBroadcastHashJoinExec, GpuHashJoin}
import com.nvidia.spark.rapids.GpuBuildRight

/** Where a link's probe-key expressions evaluate before the chain-row lookup. */
sealed trait ChainKeySource

object ChainKeySource {
  /** Keys evaluate on the streamed spine input (gathered to chain rows via the spine map). */
  case object FactStream extends ChainKeySource
  /** Keys evaluate on the opening link's build side (gathered via that link's input map). */
  case object FactBuild extends ChainKeySource
  /** Keys evaluate on dim `j`'s build side (gathered via that link's input map). */
  final case class DimIndex(j: Int) extends ChainKeySource
}

object OperatorChainRule extends Logging {

  /**
   * The rewrite decision the rule hands to the exec. `spine` is the streamed input feeding
   * the chain's bottom-most link, `links` are the chain's join links in spine order, and
   * `keySources` record where each link's probe keys evaluate (links order). For the join
   * kind the exec copies out only extracted keys/types/flags — no join node survives into
   * the exec.
   *
   * @param spine the streamed child of the bottom-most link
   * @param links the join links in chain order (chain order = output order)
   * @param linkTypes per-link join types
   * @param keySources per-link probe-key source, links order
   * @param leftKeys per-link left key expressions (bound against their key source)
   * @param rightKeys per-link right key expressions (bound against the link's build output)
   * @param compareNullsEqual per-link probe null-equality (the stock per-join value)
   * @param outputAttributeSets reserved for non-join kinds' payload columns (empty for joins)
   */
  final case class ChainShape(
      spine: SparkPlan,
      links: Seq[LinkPlan],
      keySources: Seq[ChainKeySource],
      linkTypes: Seq[JoinType],
      leftKeys: Seq[Seq[org.apache.spark.sql.catalyst.expressions.Expression]],
      rightKeys: Seq[Seq[org.apache.spark.sql.catalyst.expressions.Expression]],
      compareNullsEqual: Seq[Boolean],
      outputAttributeSets: Seq[Seq[org.apache.spark.sql.catalyst.expressions.Attribute]])

  /**
   * One candidate link bound to its plan node: the operator kind, its reshape semantics, and
   * which side of the node is the spine. v2 instantiates only the join kind; the fields are
   * the generic contract the per-kind eligibility table fills in.
   */
  final case class LinkPlan(
      node: SparkPlan,
      kind: OperatorKind,
      reshape: ReshapeSemantics,
      /** The link's streamed (probe) side. */
      spineSide: SparkPlan,
      /** The link's build side — the exchange itself for the join kind. */
      buildSide: SparkPlan)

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

    final case class AqeReplanned() extends Refusal {
      override def reason: String = "plan subtree is an AQE re-planned stage"
    }

    final case class BuildSideProject(what: String) extends Refusal {
      override def reason: String =
        s"$what build side is not the broadcast exchange itself; an intervening operator " +
          "between link and build side is refused"
    }

    final case class SpanningKeys(what: String) extends Refusal {
      override def reason: String =
        s"$what probe keys span multiple chain sides or reference an unknown attribute; " +
          "only FactStream probing is expressible over the native seam"
    }

    final case class Conditional(override val reason: String) extends Refusal
  }

  // The rule runs pre-AQE in GpuTransitionOverrides, but GpuTransitionOverrides also runs on
  // AQE inner stages (Spark applies post-stage-creation columnar rules per new stage), where
  // the outer AdaptiveSparkPlanExec wrapper is NOT in the subtree. The conf check + query
  // stage nodes close that gap: an AQE-enabled session or an already-wrapped stage stays
  // stock (the marker-only check missed re-planned stages).
  private def isAdaptiveSubtree(plan: SparkPlan): Boolean =
    plan.conf.adaptiveExecutionEnabled || isQueryStageNode(plan)

  private def isQueryStageNode(plan: SparkPlan): Boolean = plan match {
    case _: AdaptiveSparkPlanExec | _: ShuffleQueryStageExec | _: BroadcastQueryStageExec => true
    case _ => plan.children.exists(isQueryStageNode)
  }

  /**
   * The join kind's per-link eligibility: an unconditional AST-free BuildRight broadcast
   * hash join whose build side IS the broadcast exchange (any intervening operator,
   * including a row-count-preserving project, refuses the link), with deterministic keys,
   * non-empty sides, and no build-side null filter.
   */
  private def joinEligibility(bhj: GpuBroadcastHashJoinExec, what: String)
      : Either[Refusal, LinkPlan] = {
    val keys = bhj.leftKeys ++ bhj.rightKeys
    if (keys.exists(!_.deterministic)) {
      Left(Refusal.Conditional(s"$what has nondeterministic join keys"))
    } else if (bhj.right.output.isEmpty || bhj.left.output.isEmpty) {
      Left(Refusal.Conditional(s"$what has an empty side; the boundary gatherer needs both payloads"))
    } else if (GpuHashJoin.buildSideNeedsNullFilter(bhj.joinType,
        GpuHashJoin.compareNullsEqual(bhj.joinType, bhj.rightKeys),
        bhj.buildSide, bhj.rightKeys)) {
      Left(Refusal.Conditional(s"$what needs a build-side null filter; not supported"))
    } else if (bhj.condition.isDefined) {
      Left(Refusal.Conditional(s"$what has a condition; the AST filter reindexes the spine axis"))
    } else if (bhj.buildSide != GpuBuildRight) {
      Left(Refusal.Conditional(s"$what must keep the spine side on the left (streamed)"))
    } else {
      bhj.right match {
        case _: GpuBroadcastExchangeExec =>
          Right(LinkPlan(bhj, OperatorKind.JoinOp, reshapeFor(bhj.joinType), bhj.left, bhj.right))
        case reused: ReusedExchangeExec
            if reused.child.isInstanceOf[GpuBroadcastExchangeExec] =>
          Right(LinkPlan(bhj, OperatorKind.JoinOp, reshapeFor(bhj.joinType), bhj.left, bhj.right))
        case _ =>
          Left(Refusal.BuildSideProject(what))
      }
    }
  }

  private def reshapeFor(joinType: JoinType): ReshapeSemantics = joinType match {
    case _: InnerLike => ReshapeSemantics.Reshaping
    case LeftOuter => ReshapeSemantics.Preserving1to1
    case _ => ReshapeSemantics.ChainFinal
  }

  /**
   * Analyze `plan` as the top of a chain. The walk descends the spine with explicit returns —
   * NO unbounded loop — collecting links top-down and appending them
   * bottom-up so links come out in spine order.
   *
   * The opening link may be an AST-free INNER (with dim lookups above it) OR the chain may be
   * dim-lookups-only: a pure left-outer stack over the raw streamed input whose fact axis is
   * the identity seed (`createIdentity` semantics) so all-LeftOuter
   * chains stay eligible. A lone inner join (or a lone left-outer lookup) has no deferred
   * dimension to materialize and never rewrites.
   */
  def analyze(plan: SparkPlan): Either[Refusal, ChainShape] = {
    val top = plan match {
      case j: GpuBroadcastHashJoinExec => j
      case other => return Left(Refusal.NotJoin(other.nodeName))
    }
    if (!top.joinType.isInstanceOf[InnerLike] && top.joinType != LeftOuter) {
      return Left(Refusal.NotDimLookup(top.joinType.toString))
    }
    // A left-outer top link is a dim lookup and must pass the per-link gates itself — the
    // walk below only checks the links it descends INTO, never the seed.
    if (top.joinType == LeftOuter) {
      joinEligibility(top, "dim lookup") match {
        case Right(_) => // continue below
        case Left(refusal) => return Left(refusal)
      }
    }

    /**
     * Walk down the spine: `seen` holds the left-outer links visited so far, the lowest
     * (closest to the fact axis) first — each descent PREPENDS, so `seen` is already in
     * spine order. Every branch ends in an explicit `return` or a terminal expression —
     * the walk cannot loop forever (kept structurally).
     */
    @tailrec
    def walk(lower: SparkPlan, seen: List[GpuBroadcastHashJoinExec])
        : Either[Refusal, ChainShape] = lower match {
      case bhj: GpuBroadcastHashJoinExec if bhj.joinType == LeftOuter =>
        joinEligibility(bhj, "dim lookup") match {
          case Right(_) => walk(bhj.left, bhj :: seen)
          case Left(refusal) => Left(refusal)
        }
      case bhj: GpuBroadcastHashJoinExec =>
        // The bottom of the walk is a non-left-outer join: the opening inner link. A chain
        // needs at least one dim link above it; a lone inner join has nothing to defer.
        if (seen.isEmpty) {
          Left(Refusal.Conditional("chain has no dimension links"))
        } else if (!bhj.joinType.isInstanceOf[InnerLike]) {
          Left(Refusal.NotFactInner(bhj.joinType.toString))
        } else {
          joinEligibility(bhj, "inner fact join") match {
            case Right(_) =>
              analyzeShape(bhj, bhj.left, seen)
            case Left(refusal) => Left(refusal)
          }
        }
      case other =>
        // Non-join bottom: a pure dim-lookups-only chain is eligible over the streamed input
        // (the fact axis is the identity seed). A lone left-outer lookup has no second join
        // to defer materialization for; the stock path wins.
        if (seen.isEmpty) {
          Left(Refusal.Conditional("chain has no dimension links"))
        } else {
          analyzeShape(null, other, seen)
        }
    }

    walk(top.left, if (top.joinType == LeftOuter) List(top) else List.empty)
  }

  /**
   * Verify the collected shape and resolve each link's probe-key source. Links arrive in
   * spine order; the per-link key binding resolves against the RESOLVED side output (the
   * streamed input for FactStream, the owning build side otherwise) — never against raw
     * exchange output by ExprId alone. A link whose probe would need a
   * non-FactStream key source is REFUSED: the native seam probes the chain's fact axis only,
   * and left-outer compaction over a non-spine axis cannot express SQL LEFT JOIN key reuse
   * (a designed-out limit, recorded — not silently fallen back).
   */
  private def analyzeShape(
      factLink: GpuBroadcastHashJoinExec,
      spine: SparkPlan,
      dimLinks: List[GpuBroadcastHashJoinExec]): Either[Refusal, ChainShape] = {
    val spineIds = spine.output.map(_.exprId).toSet[ExprId]
    val factOpt = Option(factLink)
    val sources = scala.collection.mutable.ListBuffer.empty[ChainKeySource]
    var i = 0
    var refusal: Option[Refusal] = None
    while (i < dimLinks.length && refusal.isEmpty) {
      resolveKeySource(dimLinks(i), spineIds, factOpt, dimLinks.take(i)) match {
        // The native seam probes the chain's fact axis only; FactBuild/DimIndex sources
        // stay RESOLVED for the boundary gather but cannot drive the probe.
        case Right(ChainKeySource.FactStream) => sources += ChainKeySource.FactStream
        case Right(_) =>
          refusal = Some(Refusal.SpanningKeys("dim lookup"))
        case Left(r) => refusal = Some(r)
      }
      i += 1
    }
    refusal match {
      case Some(r) => Left(r)
      case None =>
        val links = factOpt.map(toLinkPlan).toList ++ dimLinks.map(toLinkPlan)
        Right(ChainShape(
          spine,
          links,
          // keySources align with links: the fact link (when present) probes on FactStream;
          // dims resolve below. Pack the fact source first for shape alignment.
          factOpt.map(_ => ChainKeySource.FactStream).toList ++ sources.toList,
          factOpt.map(_.joinType).toList ++ dimLinks.map(_.joinType),
          factOpt.map(_.leftKeys).toList ++ dimLinks.map(_.leftKeys),
          factOpt.map(_.rightKeys).toList ++ dimLinks.map(_.rightKeys),
          factOpt.map(l => GpuHashJoin.compareNullsEqual(l.joinType, l.rightKeys)).toList ++
            dimLinks.map(j => GpuHashJoin.compareNullsEqual(j.joinType, j.rightKeys)),
          dimLinks.map(_.right.output)))
    }
  }

  private def toLinkPlan(bhj: GpuBroadcastHashJoinExec): LinkPlan =
    LinkPlan(bhj, OperatorKind.JoinOp, reshapeFor(bhj.joinType), bhj.left, bhj.right)

  /**
   * Resolve where a dim link's probe keys evaluate. Every referenced attribute of the link's
   * left keys must belong to exactly one chain side: the spine input, the opening fact join's
   * build side, or one earlier dim's build side. FactBuild/DimIndex are resolved (the caller
   * refuses a non-FactStream PROBE with `SpanningKeys`); resolution stays
   * for documentation and future per-axis probing.
   */
  private def resolveKeySource(
      link: GpuBroadcastHashJoinExec,
      spineIds: Set[ExprId],
      factNode: Option[GpuBroadcastHashJoinExec],
      earlierDims: Seq[GpuBroadcastHashJoinExec])
      : Either[Refusal, ChainKeySource] = {
    val refIds = link.leftKeys.flatMap(_.references.map(_.exprId)).toSet
    if (refIds.isEmpty) {
      Left(Refusal.Conditional("dim lookup keys reference nothing"))
    } else if (refIds.subsetOf(spineIds)) {
      Right(ChainKeySource.FactStream)
    } else if (factNode.exists(f => refIds.subsetOf(f.right.output.map(_.exprId).toSet))) {
      Right(ChainKeySource.FactBuild)
    } else {
      val dimMatch = earlierDims.zipWithIndex.collectFirst {
        case (d, j) if refIds.subsetOf(d.right.output.map(_.exprId).toSet) => j
      }
      dimMatch match {
        case Some(j) => Right(ChainKeySource.DimIndex(j))
        case None => Left(Refusal.SpanningKeys("dim lookup"))
      }
    }
  }

  /**
   * Rewrite the whole plan: every top-of-chain eligible chain becomes a
   * [[org.apache.spark.sql.rapids.execution.GpuChainMaterializeExec]], everything else
   * untouched. The traversal visits the top of each chain first, so the maximal
   * eligible chain at each top-of-chain join is rewritten once, and ineligible subtrees still
   * get their descendants visited (per-subtree fallback). A rewritten node STOPS the descent:
   * the wrapper's child is the ORIGINAL stock join, which the rule would match again, so
   * `transformDown`'s automatic child recursion would nest wrappers without bound — the
   * wrapper's subtree is re-validated live at execution time instead. Refusals log at debug
   * with the exact reason.
   */
  def apply(plan: SparkPlan): SparkPlan = {
    if (isAdaptiveSubtree(plan)) {
      logDebug(s"operator chain selection refused: ${Refusal.AqeReplanned().reason}")
      plan
    } else {
      plan match {
        case bhj: GpuBroadcastHashJoinExec =>
          analyze(bhj) match {
            case Right(shape) => rewrite(shape)
            case Left(refusal) =>
              logDebug(s"operator chain selection refused at ${bhj.nodeName}: ${refusal.reason}")
              bhj.mapChildren(apply)
          }
        case other => other.mapChildren(apply)
      }
    }
  }

  /**
   * Rewrite the eligible chain into the plan-preserving unary boundary over the subtree's TOP
   * node (`shape.links.last.node` — the last dim lookup, or the opening join when the walk
   * found it directly). The subtree stays UNMODIFIED stock nodes; the wrapper re-validates the
   * shape live at execution time, so no keys/flags ride along (the monolithic exec's extracted
   * parameter list is structurally gone). `shape.spine` (the streamed
   * input) stays INSIDE the wrapped subtree — the wrapper executes it through the compiled
   * pipeline, never through the stock joins above it.
   */
  def rewrite(shape: ChainShape)
      : org.apache.spark.sql.rapids.execution.GpuChainMaterializeExec =
    org.apache.spark.sql.rapids.execution.GpuChainMaterializeExec(
      shape.links.last.node, shape.links.length)
}
