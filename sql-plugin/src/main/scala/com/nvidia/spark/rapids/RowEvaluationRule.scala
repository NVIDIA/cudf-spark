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

package com.nvidia.spark.rapids

import com.nvidia.spark.rapids.shims.TryModeShim

import org.apache.spark.sql.catalyst.expressions.{Add, Alias, And, AttributeReference, BinaryArithmetic, BinaryComparison, BitwiseAnd, BitwiseNot, BitwiseOr, BitwiseXor, Cast, Concat, Contains, EndsWith, Expression, IsNotNull, IsNull, Length, Literal, Multiply, Not, Or, RegExpExtract, RegExpReplace, Remainder, RLike, StartsWith, Subtract}
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioning, Partitioning, RangePartitioning, RoundRobinPartitioning, SinglePartition}
import org.apache.spark.sql.execution.{CollectLimitExec, FileSourceScanExec, FilterExec, GlobalLimitExec, LocalLimitExec, ProjectExec, RangeExec, SortExec}
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.execution.exchange.{REPARTITION_BY_NUM, ShuffleExchangeExec}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.{ByteType, DataType, IntegerType, LongType, ShortType, StringType}

/** Preserve Spark's demand for rows when an expression can fail on a skipped row. */
private[rapids] object RowEvaluationRule {
  private type Plan = SparkPlanMeta[_]

  // Decide on the complete boundary after normal tagging. Do not leave operator tags
  // behind if any consumer needs the whole plan to run on the CPU.
  def apply(consumers: List[(Plan, String)]): Unit = {
    val pending = List.newBuilder[(Plan, String)]
    val supported = consumers.forall { case (consumer, reason) =>
      def pin(plan: Plan): Unit = pending += ((plan, reason))
      consumer.wrapped match {
        case _: ProjectExec | _: FilterExec =>
          checkInputs(consumer, pin) && checkConsumers(consumer, pin, onRows = true)
        case _ => false
      }
    }
    if (supported) {
      pending.result().foreach { case (plan, reason) => plan.willNotWorkOnGpu(reason) }
    } else {
      consumers.map(_._2).distinct.foreach(consumers.head._1.entirePlanMustRunOnCpu)
    }
  }

  private def gpuEligible(plan: Plan): Boolean =
    plan.canThisBeReplaced && !plan.hasDirectCpuBridgeExpressions

  private val integralTypes = Seq[DataType](ByteType, ShortType, IntegerType, LongType)

  // Don't transfer Spark batches for a plain string search. GPU tagging has
  // already checked that the regex and its arguments are supported literals.
  private def usesRegex(e: Expression, conf: RapidsConf): Boolean = e match {
    case r: RLike if conf.isRlikeRegexRewriteEnabled =>
      GpuOverrides.extractLit(r.right).exists { lit =>
        val ast = new RegexParser(lit.value.toString).parse()
        RegexRewrite.matchSimplePattern(ast) == RegexOptimizationType.NoOptimization
      }
    case r: RegExpReplace => !GpuOverrides.isSupportedStringReplacePattern(r.regexp)
    case _: RLike | _: RegExpExtract => true
    case _ => false
  }

  // Spark stores the mode on the expression, but GPU integer arithmetic also uses
  // the session setting. Neither side may throw on a row the consumer would skip.
  private def safeArithmetic(a: BinaryArithmetic): Boolean = {
    integralTypes.contains(a.dataType) && !SQLConf.get.ansiEnabled &&
      TryModeShim.getEvalMode(a) == GpuEvalMode.LEGACY
  }

  // Determinism alone doesn't exclude errors (for example an ANSI cast). Check the
  // same total operations for filters and projections, including every operand. Keep
  // unknown operations on rows even when there is no physical LIMIT (executeTake).
  private def safe(e: Expression, drained: Boolean): Boolean = {
    val supported = e match {
      case _: AttributeReference | _: Literal | _: Alias => true
      case _: BinaryComparison | _: And | _: Or | _: Not | _: IsNull | _: IsNotNull => true
      case _: BitwiseAnd | _: BitwiseOr | _: BitwiseXor | _: BitwiseNot => true
      case a: Add => safeArithmetic(a)
      case s: Subtract => safeArithmetic(s)
      case m: Multiply => safeArithmetic(m)
      case r: Remainder => integralTypes.contains(r.dataType) && (r.right match {
        case Literal(n: Number, _) => n.longValue() != 0L
        case _ => false
      })
      case c: Cast =>
        val from = integralTypes.indexOf(c.child.dataType)
        from >= 0 && (c.dataType == StringType || integralTypes.indexOf(c.dataType) >= from)
      case _: Concat => e.dataType == StringType
      case _: Length | _: Contains | _: StartsWith | _: EndsWith => true
      // GPU tagging has validated the literal regex and its arguments. Only
      // consider this work when an aggregate consumes the entire input.
      case _: RLike | _: RegExpExtract => drained
      // Spark checks replacement backreferences only on a match. A GPU batch can
      // reject an invalid group even if none of its rows match.
      case r: RegExpReplace => drained && GpuOverrides.extractLit(r.rep).exists { lit =>
        lit.value != null && !lit.value.toString.exists(c => c == '$' || c == '\\')
      }
      case _ => false
    }
    supported && e.children.forall(safe(_, drained))
  }

  // A GPU Range generates a whole batch before the first row reaches LIMIT. Prefer
  // streaming when the requested prefix fits at least four times in one such batch.
  private def largeReadAhead(consumer: Plan, range: RangeExec): Boolean = {
    val limit = consumer.parent.map(_.wrapped) match {
      case Some(c: CollectLimitExec) => c.limit
      case Some(l: LocalLimitExec) => l.limit
      case _ => -1
    }
    val rows = 4L * limit
    limit > 0 && rows <= math.min(consumer.conf.gpuTargetBatchSizeBytes / 8, Int.MaxValue) &&
      range.numElements >= BigInt(rows) * range.numSlices
  }

  private def canFilterInBatches(consumer: Plan, filter: Plan, source: Plan): Boolean = {
    // A partial hash aggregate drains the projection before shuffling its results.
    // For a streaming consumer even Spark Parquet batches can be prefetched before
    // LIMIT or isEmpty stops the scan. Avoid transfers just for a cheap predicate.
    val drained = consumer.wrapped match {
      case p: ProjectExec if p.projectList.forall(_.deterministic) =>
        consumer.parent.exists(a => a.wrapped.isInstanceOf[HashAggregateExec] &&
          a.parent.exists(_.wrapped.isInstanceOf[ShuffleExchangeExec]))
      case _ => false
    }
    filter.wrapped match {
      case f: FilterExec if gpuEligible(filter) && f.condition.deterministic &&
          safe(f.condition, drained) =>
        val worthwhile = if (drained) {
          f.condition.exists(usesRegex(_, filter.conf))
        } else {
          f.condition.isInstanceOf[BinaryComparison]
        }
        worthwhile && (source.wrapped match {
          case r: RangeExec => gpuEligible(source) && !largeReadAhead(consumer, r)
          case scan: FileSourceScanExec =>
            drained && scan.supportsColumnar &&
              scan.relation.fileFormat.isInstanceOf[ParquetFileFormat]
          case _ => false
        })
      case _ => false
    }
  }

  private def checkInputs(consumer: Plan, pin: Plan => Unit): Boolean = {
    def preserveIterator(input: Plan): Boolean = {
      pin(input)
      input.wrapped match {
        case _: RangeExec | _: FileSourceScanExec => true
        case _: ProjectExec | _: FilterExec => preserveIterator(input.childPlans.head)
        case _ => false
      }
    }
    val input = consumer.childPlans.head
    input.childPlans match {
      case Seq(source) if canFilterInBatches(consumer, input, source) =>
        // Spark owns decoding and rebasing for every requested schema, including
        // a physical DATE requested as INT (which must retain raw epoch days).
        if (source.wrapped.isInstanceOf[FileSourceScanExec]) {
          pin(source)
        }
        true
      case _ => preserveIterator(input)
    }
  }

  // AQE can replace operators and lose their per-operator tags. Only accept
  // simple inputs for aggregates, sort and shuffle keys. A complex argument
  // may have short-circuit semantics even when every input row is consumed.
  private def simple(e: Expression): Boolean = e match {
    case _: AttributeReference | _: Literal => true
    case alias: Alias => simple(alias.child)
    case _ => false
  }

  private def simplePartitioning(part: Partitioning): Boolean = part match {
    case SinglePartition | _: RoundRobinPartitioning => true
    case h: HashPartitioning => h.expressions.forall(simple)
    case r: RangePartitioning => r.ordering.forall(o => simple(o.child))
    case _ => false
  }

  private def simpleAggregate(a: HashAggregateExec): Boolean = {
    a.groupingExpressions.forall(simple) && a.resultExpressions.forall(simple) &&
      a.aggregateExpressions.forall { e =>
        e.filter.isEmpty && e.aggregateFunction.children.forall(simple)
      }
  }

  // Validate the entire chain even after a materializing boundary. AQE can rewrite
  // aggregates or reuse exchanges, losing the tags on an individual operator.
  private def checkConsumers(meta: Plan, pin: Plan => Unit, onRows: Boolean): Boolean = {
    val plan = meta.wrapped
    val keepRows = onRows || (plan match {
      case f: FilterExec => !gpuEligible(meta) || !safe(f.condition, drained = false)
      case p: ProjectExec =>
        val drained = meta.parent.exists(_.wrapped.isInstanceOf[HashAggregateExec])
        !gpuEligible(meta) || !p.projectList.forall(safe(_, drained))
      case _: SortExec => true
      case _ => false
    })
    if (keepRows) {
      pin(meta)
    }
    // A local limit can emit up to N rows per partition. Finish the global
    // limit on rows before converting the N requested rows to a GPU batch.
    val canResume = plan match {
      case g: GlobalLimitExec => g.child match {
        case e: ShuffleExchangeExec =>
          e.child.isInstanceOf[LocalLimitExec] && e.outputPartitioning == SinglePartition
        case _ => false
      }
      case e: ShuffleExchangeExec =>
        e.shuffleOrigin == REPARTITION_BY_NUM &&
          (e.child.isInstanceOf[ProjectExec] || e.child.isInstanceOf[FilterExec])
      case _ => false
    }
    plan match {
      case a: HashAggregateExec if !simpleAggregate(a) => false
      case e: ShuffleExchangeExec if !simplePartitioning(e.outputPartitioning) => false
      case s: SortExec if !s.sortOrder.forall(o => simple(o.child)) => false
      case _: ProjectExec | _: FilterExec | _: HashAggregateExec | _: ShuffleExchangeExec |
           _: SortExec | _: CollectLimitExec | _: GlobalLimitExec | _: LocalLimitExec =>
        meta.parent.forall {
          case p: SparkPlanMeta[_] =>
            // CollectLimit checked its child before this rule pinned it to rows.
            val resume = canResume && !p.wrapped.isInstanceOf[CollectLimitExec]
            checkConsumers(p, pin, keepRows && !resume)
          case _ => false
        }
      case _ => false
    }
  }
}
