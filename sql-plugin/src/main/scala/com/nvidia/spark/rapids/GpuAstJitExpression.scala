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

import java.util.concurrent.atomic.AtomicInteger

import scala.collection.mutable

import ai.rapids.cudf.{CudfEvaluationException, DType, Table}
import ai.rapids.cudf.ast.{AstExpression, AstJitProgram, CompiledExpression, JitOperation,
  JitOperator, Literal}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuMetric._
import com.nvidia.spark.rapids.RapidsPluginImplicits._

import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuAdd, GpuAnsi, GpuMultiply, GpuSubtract, GpuUnaryMinus}
import org.apache.spark.sql.rapids.catalyst.expressions.GpuExpressionEquals
import org.apache.spark.sql.rapids.shims.{OriginContextShim, RapidsErrorUtils}
import org.apache.spark.sql.types.{BooleanType, ByteType, DataType, DateType, DecimalType,
  DoubleType, FloatType, IntegerType, LongType, ShortType, StringType, TimestampType}
import org.apache.spark.sql.vectorized.ColumnarBatch

object GpuAstJitExpression {
  /** Extracts an AST JIT wrapper after unwrapping any top-level aliases. */
  private[rapids] def extractTopLevel(expression: Expression): Option[GpuAstJitExpression] =
    GpuProjectAstExpressionBase.extractTopLevel(expression).collect {
      case jitExpression: GpuAstJitExpression => jitExpression
    }

  private final case class JitInputColumn(
      ordinal: Int,
      dataType: DType,
      nullable: Boolean)

  private final class JitProgramGroup(
      val expressions: Vector[GpuAstJitExpression],
      val referencedOrdinals: Vector[Int]) {
    def matches(other: Seq[GpuAstJitExpression]): Boolean = {
      expressions.size == other.size &&
        expressions.iterator.zip(other.iterator).forall { case (left, right) => left eq right }
    }
  }

  private object JitProgramGroup {
    def apply(expressions: Seq[GpuAstJitExpression]): JitProgramGroup = {
      val roots = expressions.toVector
      val referencedOrdinals = roots.iterator.flatMap { expression =>
        expression.child.collect {
          case reference: GpuBoundReference => reference.ordinal
        }
      }.toSet.toVector.sorted
      new JitProgramGroup(roots, referencedOrdinals)
    }
  }

  private def inputSchema(
      group: JitProgramGroup,
      table: Table): Vector[JitInputColumn] = {
    group.referencedOrdinals.map { ordinal =>
      val column = table.getColumn(ordinal)
      JitInputColumn(ordinal, column.getType, column.hasValidityVector)
    }
  }

  def isSupportedDataType(dataType: DataType): Boolean = dataType match {
    case BooleanType | ByteType | ShortType | IntegerType | LongType |
         FloatType | DoubleType | DateType | TimestampType | StringType | _: DecimalType => true
    case _ => false
  }

  private[rapids] def canUseAstJit(expression: Expression): Boolean = expression match {
    case gpuExpression: GpuExpression =>
      isSupportedDataType(expression.dataType) &&
        gpuExpression.supportsAstJit && gpuExpression.containsAstJitTrigger
    case _ => false
  }

  private def astJitChild(child: GpuExpression): Option[GpuExpression] = child match {
    case jitExpression: GpuAstJitExpression => Some(jitExpression.child)
    case other if canUseAstJit(other) => Some(other)
    case _ => None
  }

  private def operationSet(expression: GpuExpression): Set[GpuExpressionEquals] = {
    expression.collect {
      case gpuExpression: GpuExpression if gpuExpression.selfIsAstJitOperator =>
        GpuExpressionEquals(gpuExpression)
    }.toSet
  }

  private[rapids] def wrapTierExpressions(
      expressions: Seq[Expression],
      conf: SQLConf): Seq[Expression] = {
    val jitChildren = expressions.zipWithIndex.flatMap { case (expression, index) =>
      expression match {
        case GpuAlias(child: GpuExpression, _) if
            !child.isInstanceOf[GpuProjectAstExpression] =>
          astJitChild(child).map(index -> _)
        case _ => None
      }
    }
    val groupIds = GpuAstJitGrouping.assign(
      jitChildren.map { case (index, child) =>
        GpuAstJitGrouping.Root(index, operationSet(child))
      },
      GpuAstJitGrouping.Limits(
        maxOps = RapidsConf.PROJECT_AST_JIT_MAX_GROUP_OPS.get(conf),
        maxOutputs = RapidsConf.PROJECT_AST_JIT_MAX_GROUP_OUTPUTS.get(conf)))
    val childrenByIndex = jitChildren.toMap
    expressions.zipWithIndex.map { case (expression, index) =>
      (expression, childrenByIndex.get(index), groupIds.get(index)) match {
        case (alias: GpuAlias, Some(child), Some(groupId)) =>
          GpuProjectAstExpressionBase.replaceChild(alias, GpuAstJitExpression(child, groupId))
        case _ => expression
      }
    }
  }

  private[rapids] def outputGroups(
      expressions: Seq[GpuAstJitExpression]): Seq[Seq[GpuAstJitExpression]] = {
    val groups = mutable.LinkedHashMap.empty[Int, mutable.ArrayBuffer[GpuAstJitExpression]]
    expressions.foreach { expression =>
      groups.getOrElseUpdate(expression.groupId, mutable.ArrayBuffer.empty) += expression
    }
    groups.values.map(_.toSeq).toSeq
  }

  private[rapids] def executionGroups(
      expressions: Seq[GpuAstJitExpression],
      multiOutputEnabled: Boolean): Seq[Seq[GpuAstJitExpression]] = {
    if (multiOutputEnabled) {
      outputGroups(expressions)
    } else {
      expressions.map(Seq(_))
    }
  }

  // Only the JIT compiler accepts NEG. Keep the original tree for regular GPU evaluation.
  private case class JitNegate(child: Expression) extends GpuUnevaluableUnaryExpression {
    override def dataType: DataType = child.dataType

    override def convertToAst(numFirstTableColumns: Int): AstExpression =
      new JitOperation(JitOperator.NEG,
        child.asInstanceOf[GpuExpression].convertToAst(numFirstTableColumns))
  }

  private def overflow(
      error: CudfEvaluationException,
      roots: Seq[GpuAstJitExpression]): Throwable = {
    val id = error.getExpressionId
    if (id == null) return error
    val failed = roots.iterator.map(_.child.find {
      case op: GpuCheckedAstJit => op.jitExpressionId == id.intValue()
      case _ => false
    }).collectFirst { case Some(op) => op }
    failed.map { op =>
      val hint = op match {
        case _: GpuAdd => "try_add"
        case _: GpuSubtract => "try_subtract"
        case _: GpuMultiply => "try_multiply"
        case _ => ""
      }
      val result = RapidsErrorUtils.arithmeticOverflowError(
        s"${op.dataType.typeName} overflow", hint, OriginContextShim.queryContext(op.origin))
      result.addSuppressed(error)
      result
    }.getOrElse(error)
  }

  private[rapids] def computeColumns(
      expressions: Seq[GpuAstJitExpression],
      table: Table): ColumnarBatch = {
    require(expressions.nonEmpty, "AST JIT requires at least one expression")
    val owner = expressions.head
    val program = owner.getJitProgram(expressions, table)
    owner.withComputeMetrics(table.getRowCount) {
      withResource(program.computeTable(table)) { result =>
        GpuColumnVector.from(result, expressions.map(_.dataType).toArray)
      }
    }
  }

  private def hasJitCandidate(expression: Expression): Boolean = expression.find {
    case gpuExpression: GpuExpression =>
      gpuExpression.supportsAstJit && gpuExpression.containsAstJitTrigger
    case _ => false
  }.isDefined

  private def finalBackend(expression: Expression): String = {
    GpuProjectAstExpressionBase.extractTopLevel(expression) match {
      case Some(_: GpuAstJitExpression) => "AST JIT"
      case Some(_: GpuProjectAstExpression) => "AST Interpreted"
      case _ => "the regular GPU projection"
    }
  }

  private[rapids] final case class BackendCounts(jit: Int, legacyAst: Int, regular: Int) {
    def hasAstOrJit: Boolean = jit > 0 || legacyAst > 0
  }

  private def isForwardedPassThrough(expression: Expression): Boolean = expression match {
    case alias: GpuAlias => isForwardedPassThrough(alias.child)
    case _: GpuBoundReference => true
    case _ => false
  }

  private[rapids] def countFinalBackends(expressionTiers: Seq[Seq[Expression]]): BackendCounts = {
    var jit = 0
    var legacyAst = 0
    var regular = 0
    expressionTiers.zipWithIndex.foreach { case (expressions, tier) =>
      val isFinalTier = tier + 1 == expressionTiers.size
      expressions.foreach { expression =>
        if (isFinalTier || !isForwardedPassThrough(expression)) {
          GpuProjectAstExpressionBase.extractTopLevel(expression) match {
            case Some(_: GpuAstJitExpression) => jit += 1
            case Some(_: GpuProjectAstExpression) => legacyAst += 1
            case _ => regular += 1
          }
        }
      }
    }
    BackendCounts(jit, legacyAst, regular)
  }

  private[rapids] def formatBackendSummary(counts: BackendCounts): String =
    s"  SUMMARY ast_jit=${counts.jit} legacy_ast=${counts.legacyAst} regular=${counts.regular}\n"

  private[rapids] def explainFinalSelections(
      expressionTiers: Seq[Seq[Expression]],
      all: Boolean,
      multiOutputEnabled: Boolean = true,
      astJitEnabled: Boolean = true,
      includeSummary: Boolean = false): String = {
    val tierDetails = expressionTiers.zipWithIndex.flatMap { case (expressions, tier) =>
      val explanations = expressions.iterator.zipWithIndex.collect {
        case (expression, index) if all || (astJitEnabled &&
            extractTopLevel(expression).isEmpty && hasJitCandidate(expression)) =>
          s"    output[$index] $expression final backend: ${finalBackend(expression)}\n"
      }.mkString
      if (explanations.nonEmpty) {
        val structure = if (all) {
          val indexedRoots = expressions.zipWithIndex.flatMap { case (expression, index) =>
            extractTopLevel(expression).map(index -> _)
          }
          val groups = executionGroups(indexedRoots.map(_._2), multiOutputEnabled)
          val remainingRoots = mutable.ArrayBuffer(indexedRoots: _*)
          val groupDetails = groups.zipWithIndex.map { case (group, index) =>
            val inputs = JitProgramGroup(group).referencedOrdinals.mkString("[", ",", "]")
            val outputs = group.map { root =>
              val position = remainingRoots.indexWhere(_._2 eq root)
              remainingRoots.remove(position)._1
            }.mkString("[", ",", "]")
            val occurrences = group.flatMap(_.child.collect {
              case expression: GpuExpression if expression.selfIsAstJitOperator =>
                GpuExpressionEquals(expression)
            })
            val uniqueOps = occurrences.distinct.size
            val sharedOps = occurrences.groupBy(identity).count(_._2.size > 1)
            s"    JIT GROUP $index inputs=$inputs outputs=$outputs " +
              s"plugin_unique_ops=$uniqueOps plugin_shared_ops=$sharedOps\n"
          }.mkString
          val materialized = if (tier + 1 < expressionTiers.size) {
            expressions.indices.filterNot(i => isForwardedPassThrough(expressions(i)))
          } else {
            Seq.empty
          }
          val inputs = expressions.flatMap(_.collect {
            case reference: GpuBoundReference => reference.ordinal
          }).distinct.sorted.mkString("[", ",", "]")
          val forwardedOutputs = expressions.indices
              .filter(i => isForwardedPassThrough(expressions(i)))
              .mkString("[", ",", "]")
          s"    inputs=$inputs outputs=${expressions.size} forwarded_outputs=$forwardedOutputs " +
            s"materialized_outputs_to_next_tier=${materialized.mkString("[", ",", "]")}\n" +
            groupDetails
        } else {
          ""
        }
        Some(s"  TIER $tier\n$structure$explanations")
      } else {
        None
      }
    }.mkString
    if (includeSummary) {
      val counts = countFinalBackends(expressionTiers)
      if (all || counts.hasAstOrJit || tierDetails.nonEmpty) {
        formatBackendSummary(counts) + tierDetails
      } else {
        ""
      }
    } else {
      tierDetails
    }
  }
}

private[rapids] object GpuCheckedAstJit {
  private val nextId = new AtomicInteger()
}

trait GpuCheckedAstJit extends GpuExpression {
  protected val failOnError: Boolean

  final def checksOverflow: Boolean = failOnError && GpuAnsi.needBasicOpOverflowCheck(dataType)

  // Outputs compile independently before they are combined into a multi-output program.
  @transient private[rapids] lazy val jitExpressionId: Int =
    GpuCheckedAstJit.nextId.getAndIncrement()

  protected final def checkedAst(op: JitOperator, args: AstExpression*): AstExpression =
    new JitOperation(op, args: _*).withExpressionId(jitExpressionId)
}

case class GpuAstJitExpression(child: GpuExpression, groupId: Int = 0)
    extends GpuProjectAstExpressionBase {

  @transient private[this] var jitProgram: AstJitProgram = _
  @transient private[this] var jitProgramGroup: GpuAstJitExpression.JitProgramGroup = _
  @transient private[this] var jitProgramSchema: Vector[GpuAstJitExpression.JitInputColumn] = _

  private[this] var programBuildAttempts: GpuMetric = NoopMetric
  private[this] var programCacheHits: GpuMetric = NoopMetric
  private[this] var programBuildTime: GpuMetric = NoopMetric
  private[this] var evalAttempts: GpuMetric = NoopMetric
  private[this] var evalRows: GpuMetric = NoopMetric
  private[this] var evalTime: GpuMetric = NoopMetric

  override def injectMetrics(metrics: Map[String, GpuMetric]): Unit = {
    super.injectMetrics(metrics)
    programBuildAttempts = metrics.getOrElse(AST_JIT_PROGRAM_BUILD_ATTEMPTS, NoopMetric)
    programCacheHits = metrics.getOrElse(AST_JIT_PROGRAM_CACHE_HITS, NoopMetric)
    programBuildTime = metrics.getOrElse(AST_JIT_PROGRAM_BUILD_TIME, NoopMetric)
    evalAttempts = metrics.getOrElse(AST_JIT_EVAL_ATTEMPTS, NoopMetric)
    evalRows = metrics.getOrElse(AST_JIT_EVAL_ROWS, NoopMetric)
    evalTime = metrics.getOrElse(AST_JIT_EVAL_TIME, NoopMetric)
  }

  override private[rapids] def withComputeMetrics[T](rows: Long)(body: => T): T = {
    // Count group work, including retries, rather than unique Project input rows.
    evalAttempts += 1
    evalRows += rows
    try {
      evalTime.ns { super.withComputeMetrics(rows)(body) }
    } catch {
      case e: CudfEvaluationException
          if e.getErrorCode == CudfEvaluationException.ARITHMETIC_OVERFLOW =>
        val roots = if (jitProgramGroup == null) Seq(this) else jitProgramGroup.expressions
        throw GpuAstJitExpression.overflow(e, roots)
    }
  }

  override def disableTieredProjectCombine: Boolean = true

  override protected def astInput: GpuExpression = dataType match {
    case FloatType | DoubleType =>
      child.transformUp {
        case minus: GpuUnaryMinus if minus.dataType == FloatType || minus.dataType == DoubleType =>
          GpuAstJitExpression.JitNegate(minus.child)
      }.asInstanceOf[GpuExpression]
    case _ => child
  }

  override protected def compileNvtxId: NvtxId = NvtxRegistry.COMPILE_AST_JIT

  override protected def computeNvtxId: NvtxId = NvtxRegistry.PROJECT_AST_JIT

  override protected def compileAst(ast: AstExpression): CompiledExpression = {
    // cuDF can AND all input masks before evaluating a single output. In (x * x) + y,
    // a null y would then hide an overflow in x * x. COALESCE(expr, NULL) requests
    // per-operation null handling without changing the result.
    val needsPerOpNulls = nullable && GpuAnsi.needBasicOpOverflowCheck(dataType) &&
      child.children.exists {
        case gpu: GpuExpression => gpu.hasSideEffects
        case _ => false
      }
    if (needsPerOpNulls) {
      val nullValue = Literal.ofNull(GpuColumnVector.getNonNestedRapidsType(dataType))
      new JitOperation(JitOperator.COALESCE, ast, nullValue).compileJit()
    } else {
      ast.compileJit()
    }
  }

  protected def compileJitProgram(
      table: Table,
      expressions: Array[CompiledExpression]): AstJitProgram = {
    AstJitProgram.compile(table, expressions: _*)
  }

  private[rapids] def getJitProgram(
      expressions: Seq[GpuAstJitExpression],
      table: Table): AstJitProgram = synchronized {
    require(expressions.head eq this, "The first AST JIT expression must own the group program")
    val groupMatches = jitProgramGroup != null && jitProgramGroup.matches(expressions)
    val group = if (groupMatches) {
      jitProgramGroup
    } else {
      GpuAstJitExpression.JitProgramGroup(expressions)
    }
    val schema = GpuAstJitExpression.inputSchema(group, table)
    if (jitProgram == null || !groupMatches || jitProgramSchema != schema) {
      val compiledExpressions = group.expressions.map(_.getCompiledExpression).toArray
      programBuildAttempts += 1
      // A program build may hit the native kernel cache without invoking NVRTC.
      val replacement = programBuildTime.ns {
        withCompileMetrics { compileJitProgram(table, compiledExpressions) }
      }
      val previous = jitProgram
      jitProgram = replacement
      jitProgramGroup = group
      jitProgramSchema = schema
      Option(previous).foreach(_.safeClose())
    } else {
      programCacheHits += 1
    }
    jitProgram
  }

  override protected def releaseAdditionalResources(): Seq[AutoCloseable] = {
    val current = jitProgram
    jitProgram = null
    jitProgramGroup = null
    jitProgramSchema = null
    Option(current).toSeq
  }

  override def toString: String = s"AST_JIT($child)"
}
