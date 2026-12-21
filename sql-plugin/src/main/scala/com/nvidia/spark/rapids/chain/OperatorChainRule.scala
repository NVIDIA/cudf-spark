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

import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.ExprId
import org.apache.spark.sql.catalyst.plans.{InnerLike, JoinType, LeftOuter}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanExec, BroadcastQueryStageExec,
  ShuffleQueryStageExec}
import org.apache.spark.sql.rapids.execution.{GpuHashJoin, GpuJoinExec}
import com.nvidia.spark.rapids.RapidsConf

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
      buildSide: SparkPlan,
      /** The role the adapter verified (an opener may keep the spine 1:1). */
      role: LinkRole)

  /**
   * Why a plan node or link could not join the chain. Reported rather than silently skipped
   * so an ineligible shape is explained and tests can assert the exact reason.
   */
  sealed trait Refusal {
    def reason: String
  }

  object Refusal {
    final case class NotJoin(nodeName: String) extends Refusal {
      override def reason: String =
        s"$nodeName is not a join the chain adapters own (broadcast or classic shuffled " +
          "hash join)"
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
   * Per-link eligibility, delegated to the owning adapter from the registry — the rule does
   * NOT duplicate the per-kind gates (one source of truth: adding an operator kind means
   * implementing its adapter, not editing the walk). The walk calls this for every node it
   * descends into; an adapter mismatch surfaces as `NotJoin`.
   */
  private def joinEligibility(node: SparkPlan, role: LinkRole, what: String)
      : Either[Refusal, LinkPlan] =
    ChainLinkAdapter.ownerOf(node) match {
      case Some(adapter) => adapter.checkEligibility(node, role, what)
      case None => Left(Refusal.NotJoin(node.nodeName))
    }

  /**
   * Analyze `plan` as the top of a chain. The walk descends the spine with explicit returns —
   * NO unbounded loop — collecting links top-down and appending them
   * bottom-up so links come out in spine order. Links are any adapter-owned GPU hash join
   * (broadcast or shuffled) per the registry's ownership.
   *
   * The opening link may be an AST-free INNER (with dim lookups above it) OR the chain may be
   * dim-lookups-only: a pure left-outer stack over the raw streamed input whose fact axis is
   * the identity seed (`createIdentity` semantics) so all-LeftOuter
   * chains stay eligible. A lone inner join (or a lone left-outer lookup) has no deferred
   * dimension to materialize and never rewrites.
   */
  def analyze(plan: SparkPlan): Either[Refusal, ChainShape] = {
    val top = plan match {
      case j: GpuJoinExec => j
      case other => return Left(Refusal.NotJoin(other.nodeName))
    }
    // The chain's TOP link is always a dim lookup (the last dim join the rewrite replaces).
    // An Inner-like top is never a chain top: rewriting it would DROP the join from the plan
    // (its output columns and filter vanish), so it refuses and `apply` keeps the node stock,
    // descending beneath it to find any eligible chain lower down.
    if (top.joinType != LeftOuter) {
      return Left(Refusal.NotDimLookup(top.joinType.toString))
    }
    // The top link must pass the per-link gates itself — the walk below only checks the
    // links it descends INTO, never the seed.
    val topLink = joinEligibility(top, LinkRole.DimLookup, "dim lookup") match {
      case Right(link) => link
      case Left(refusal) => return Left(refusal)
    }

    /**
     * Walk down the spine: `seen` holds the left-outer links visited so far, the lowest
     * (closest to the fact axis) first — each descent PREPENDS, so `seen` is already in
     * spine order. Every branch ends in an explicit `return` or a terminal expression —
     * the walk cannot loop forever (kept structurally).
     */
    // The spine bottom for a pure left-outer chain: the streamed input is `lower` itself.
    // A single remaining dim lookup has no deferred dimension to materialize and never
    // rewrites (the 1-link refusal).
    def spineBottom(lower: SparkPlan, seen: List[LinkPlan]): Either[Refusal, ChainShape] =
      if (seen.size < 2) {
        Left(Refusal.Conditional("chain requires at least two links"))
      } else {
        analyzeShape(None, lower, seen)
      }

    // The walk is NOT tail-recursive anymore: a mid-stack Inner's refused-shape fallback
    // re-walks the subtree BELOW it (`walk(j.left, seen)`), a call the JVM stack bounds
    // exactly like any other recursion (a query tree is shallow vs. the stack).
    def walk(lower: SparkPlan, seen: List[LinkPlan])
        : Either[Refusal, ChainShape] = lower match {
      case j: GpuJoinExec if j.joinType == LeftOuter =>
        joinEligibility(j, LinkRole.DimLookup, "dim lookup") match {
          case Right(link) => walk(j.left, link :: seen)
          // An INELIGIBLE dim lookup the broadcast adapter does not own (a shuffled/sized
          // join) gets TWO fallbacks, in order: (1) the OPENER slot — an LO shuffled join
          // CAN open the chain (its unmatched build rows emit through the link's own
          // LEFT_OUTER axis; the chain's identity seed preserves the spine 1:1, so the
          // s26/s42 spines chain instead of staying stock); a dim whose probe keys
          // reference the opener's BUILD side is not expressible over the identity seed
          // (`SpanningKeys`) and falls back with (2) the v2 spine bottom: j stays stock
          // and its output streams the dims above. An ineligible BHJ keeps v2's outright
          // refusal.
          case Left(_) if !ChainLinkAdapter.ownerOf(j).contains(BroadcastJoinChainAdapter) =>
            joinEligibility(j, LinkRole.Opener, "left-outer opener") match {
              case Right(opener) =>
                analyzeShape(Some(opener), j.left, seen) match {
                  case Right(shape) => Right(shape)
                  case Left(_: Refusal.SpanningKeys) => spineBottom(j, seen)
                  case Left(refusal) => Left(refusal)
                }
              case Left(_) => spineBottom(j, seen)
            }
          case Left(refusal) => Left(refusal)
        }
      case j: GpuJoinExec if j.joinType.isInstanceOf[InnerLike] =>
        // A MID-STACK Inner (dims were collected BELOW it): P2-1. The native
        // `advance_join_chain` reindexes every accumulated axis for a reshaping link, so
        // the Inner becomes a chain LINK and the walk continues below it — the dims
        // beneath it re-append in spine order ahead of it in `links`, and the dims ABOVE
        // probe through the composed maps exactly as they do above a bottom opener. The
        // whole chain still probes the FACT axis only (`analyzeShape`'s FactStream gate
        // runs over ALL links at the end), so a dim anywhere in the chain whose probe
        // keys reference a build side keeps the stock fallback: the Inner stays stock as
        // the spine bottom of the stack above it (the v2 semantics), never a refusal.
        joinEligibility(j, LinkRole.Opener, "inner fact join") match {
          case Right(link) =>
            walk(j.left, link :: seen) match {
              case Right(shape) => Right(shape)
              // v2 restore, same rule as the bottom opener's: a NON-broadcast opener the
              // adapter ELIGIBLY accepted that then fails the shape analysis (a dim
              // probing a build side — SpanningKeys) does NOT kill the chain — the dims
              // below it chain over its OUTPUT as a pure left-outer stack (the dims-above
              // seen list is dropped; their keys must re-resolve against the opener's
              // output stream). A BROADCAST opener keeps v2's outright refusal (an
              // ineligible shape above a BHJ opener was never chainable).
              case Left(_: Refusal.SpanningKeys)
                  if !ChainLinkAdapter.ownerOf(j).contains(BroadcastJoinChainAdapter) =>
                spineBottom(j, seen.takeWhile(_ ne link))
              case Left(refusal) => Left(refusal)
            }
          // An ineligible non-broadcast join (BuildLeft SHJ, condition, null filter, …)
          // stays stock as the spine bottom of the dims above; an ineligible BHJ keeps
          // v2's outright refusal.
          case Left(_) if !ChainLinkAdapter.ownerOf(j).contains(BroadcastJoinChainAdapter) =>
            spineBottom(j, seen)
          case Left(refusal) => Left(refusal)
        }
      case j: GpuJoinExec =>
        // The bottom of the walk is a non-left-outer join: the opening inner link. The entry
        // gate seeds the walk with the LeftOuter top, so `seen` is never empty here — an
        // inner bottom always completes a ≥2-link chain.
        if (!j.joinType.isInstanceOf[InnerLike]) {
          // A non-inner join that is not the top (the top gate already refused it) cannot
          // be the opener: a join the broadcast adapter does not own stays stock as the
          // spine bottom of the dims above; a BHJ keeps v2's outright refusal.
          if (!ChainLinkAdapter.ownerOf(j).contains(BroadcastJoinChainAdapter)) {
            spineBottom(j, seen)
          } else {
            Left(Refusal.NotFactInner(j.joinType.toString))
          }
        } else {
          joinEligibility(j, LinkRole.Opener, "inner fact join") match {
            case Right(link) =>
              analyzeShape(Some(link), j.left, seen) match {
                case Right(shape) => Right(shape)
                // v2 restore: an opener the adapter ELIGIBLY accepted that then fails the
                // shape analysis (a dim probing the opener's build side — SpanningKeys)
                // does NOT kill the chain. Under v2 this exact tree chained all the dims
                // over the opener's output as a pure left-outer stack; keep that semantics
                // (the opener stays stock as the spine bottom). Any other refusal is a
                // post-adapter gate the adapter itself produced — keep the refusal.
                case Left(_: Refusal.SpanningKeys)
                    if !ChainLinkAdapter.ownerOf(j).contains(BroadcastJoinChainAdapter) =>
                  spineBottom(j, seen)
                case Left(refusal) => Left(refusal)
              }
            // An ineligible non-broadcast join (BuildLeft SHJ, condition, null filter, …)
            // stays stock as the spine bottom of the dims above; an ineligible BHJ keeps
            // v2's outright refusal.
            case Left(_) if !ChainLinkAdapter.ownerOf(j).contains(BroadcastJoinChainAdapter) =>
              spineBottom(j, seen)
            case Left(refusal) => Left(refusal)
          }
        }
      case other =>
        // Non-join bottom: a pure dim-lookups-only chain is eligible over the streamed input
        // (the fact axis is the identity seed). A SINGLE dim lookup is never rewritten: a
        // one-link chain defers no materialization (zero savings) and would lose the stock
        // DistinctHashPlan / HASH_TABLE_REUSE handling for a plain left-outer join.
        if (seen.size < 2) {
          Left(Refusal.Conditional("chain requires at least two links"))
        } else {
          analyzeShape(None, other, seen)
        }
    }

    walk(top.left, List(topLink))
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
      factOpt: Option[LinkPlan],
      spine: SparkPlan,
      dimLinks: List[LinkPlan]): Either[Refusal, ChainShape] = {
    val spineIds = spine.output.map(_.exprId).toSet[ExprId]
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
        // `links` are the walk's adapter-verified plans, spine order; the ChainShape fields
        // below unpack them (keySources align link-for-link; the fact link probes FactStream).
        val links = factOpt.toList ++ dimLinks
        val joinOf = (l: LinkPlan) => l.node.asInstanceOf[GpuJoinExec]
        Right(ChainShape(
          spine,
          links,
          factOpt.map(_ => ChainKeySource.FactStream).toList ++ sources.toList,
          links.map(l => joinOf(l).joinType),
          links.map(l => joinOf(l).leftKeys),
          links.map(l => joinOf(l).rightKeys),
          links.map(l => GpuHashJoin.compareNullsEqual(
            joinOf(l).joinType, joinOf(l).rightKeys)),
          dimLinks.map(l => joinOf(l).right.output)))
    }
  }

  /**
   * Resolve where a dim link's probe keys evaluate. Every referenced attribute of the link's
   * left keys must belong to exactly one chain side: the spine input, the opening fact join's
   * build side, or one earlier dim's build side. FactBuild/DimIndex are resolved (the caller
   * refuses a non-FactStream PROBE with `SpanningKeys`); resolution stays
   * for documentation and future per-axis probing.
   */
  private def resolveKeySource(
      link: LinkPlan,
      spineIds: Set[ExprId],
      factLink: Option[LinkPlan],
      earlierDims: Seq[LinkPlan])
      : Either[Refusal, ChainKeySource] = {
    val joinOf = (l: LinkPlan) => l.node.asInstanceOf[GpuJoinExec]
    val refIds = joinOf(link).leftKeys.flatMap(_.references.map(_.exprId)).toSet
    if (refIds.isEmpty) {
      Left(Refusal.Conditional("dim lookup keys reference nothing"))
    } else if (refIds.subsetOf(spineIds)) {
      Right(ChainKeySource.FactStream)
    } else if (factLink.exists(f =>
        refIds.subsetOf(joinOf(f).right.output.map(_.exprId).toSet))) {
      Right(ChainKeySource.FactBuild)
    } else {
      val dimMatch = earlierDims.zipWithIndex.collectFirst {
        case (_d, j) if refIds.subsetOf(joinOf(_d).right.output.map(_.exprId).toSet) => j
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
    if (!new RapidsConf(plan.conf).isOperatorChainSelectionEnabled) {
      // The transition hook already gates on the same flag, but `apply` is also called from
      // tests and future callers directly — the flag OFF must be a hard plan identity here.
      plan
    } else if (isAdaptiveSubtree(plan)) {
      logDebug(s"operator chain selection refused: ${Refusal.AqeReplanned().reason}")
      plan
    } else {
      plan match {
        case j: GpuJoinExec =>
          analyze(j) match {
            case Right(shape) => rewrite(shape)
            case Left(refusal) =>
              logDebug(s"operator chain selection refused at ${j.nodeName}: ${refusal.reason}")
              j.mapChildren(apply)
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
