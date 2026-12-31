/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.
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

import ai.rapids.cudf.ast
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.shims.ShimExpression

import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, AttributeSeq, AttributeSet, Expression, ExprId, NamedExpression}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.catalyst.expressions.GpuEquivalentExpressions
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * A trait that allows an Expression to control how it and its child expressions are bound. This
 * should be used with a lot of caution as binding can be really hard to debug if you get it wrong.
 * The output of bind should have all instances of AttributeReference replaced with
 * GpuBoundReference.
 */
trait GpuBind {
  /**
   * Returns a modified version of `this` with at a minimum all AttributeReferences in the child
   * expressions replaced with GpuBoundReference instances.
   */
  def bind(input: AttributeSeq): GpuExpression
}

/**
 * Evaluates common subexpressions within a conditional scope. The tiers are bound against the
 * input to the enclosing expression, which lets a side-effecting AND/OR evaluate them only after
 * its short-circuit filter has selected the rows that may execute the scope.
 */
case class GpuScopedTieredProject(exprTiers: Seq[Seq[Expression]])
    extends GpuExpression with GpuBind {
  require(exprTiers.nonEmpty && exprTiers.last.size == 1,
    "A scoped tiered project must have exactly one output")

  override def children: Seq[Expression] = exprTiers.flatten
  override def dataType: DataType = exprTiers.last.head.dataType
  override def nullable: Boolean = exprTiers.last.head.nullable
  override lazy val references: AttributeSet =
    GpuScopedTieredProject.externalReferences(exprTiers)
  override def disableTieredProjectCombine: Boolean = true

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector =
    throw new IllegalStateException("GpuScopedTieredProject must be bound before evaluation")

  override def bind(input: AttributeSeq): GpuExpression = {
    val bound = GpuBindReferences.bindGpuExprTiersNoMetrics(exprTiers, input)
    GpuBoundScopedTieredProject(bound.exprTiers)
  }

  override protected def withNewChildrenInternal(
      newChildren: IndexedSeq[Expression]): Expression =
    copy(exprTiers = GpuScopedTieredProject.reshape(exprTiers, newChildren))
}

/**
 * Provides helpers for preserving tier boundaries when replacing child expressions.
 */
object GpuScopedTieredProject {
  private[rapids] def externalReferences(
      tiers: Seq[Seq[Expression]]): AttributeSet = {
    val internalExprIds = tiers.dropRight(1).flatten.collect {
      case alias: GpuAlias => alias.exprId
    }.toSet
    AttributeSet(tiers.flatten.flatMap(_.references)
        .filterNot(attr => internalExprIds.contains(attr.exprId)))
  }

  private[rapids] def reshape(
      tiers: Seq[Seq[_ <: Expression]],
      newChildren: IndexedSeq[Expression]): Seq[Seq[Expression]] = {
    val expectedChildren = tiers.map(_.size).sum
    require(expectedChildren == newChildren.size,
      s"Expected $expectedChildren tier children, found ${newChildren.size}")
    var offset = 0
    tiers.map { tier =>
      val updated = newChildren.slice(offset, offset + tier.size)
      offset += tier.size
      updated
    }
  }
}

/**
 * Evaluates bound common-subexpression tiers within a conditional scope.
 *
 * @param exprTiers the bound expression tiers to evaluate
 */
case class GpuBoundScopedTieredProject(exprTiers: Seq[Seq[GpuExpression]])
    extends GpuExpression {
  require(exprTiers.nonEmpty && exprTiers.last.size == 1,
    "A bound scoped tiered project must have exactly one output")

  @transient private lazy val tieredProject = GpuTieredProject(exprTiers)

  override def children: Seq[Expression] = exprTiers.flatten
  override def dataType: DataType = exprTiers.last.head.dataType
  override def nullable: Boolean = exprTiers.last.head.nullable
  override lazy val references: AttributeSet =
    GpuScopedTieredProject.externalReferences(exprTiers)
  override def disableTieredProjectCombine: Boolean = true

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    withResource(tieredProject.project(batch)) { result =>
      result.column(0).asInstanceOf[GpuColumnVector].incRefCount()
    }
  }

  override protected def withNewChildrenInternal(
      newChildren: IndexedSeq[Expression]): Expression = {
    val updatedTiers = GpuScopedTieredProject.reshape(exprTiers, newChildren)
        .map(_.map(_.asInstanceOf[GpuExpression]))
    copy(exprTiers = updatedTiers)
  }
}

object GpuBindReferences extends Logging {

  private[rapids] def formatFinalProjectAstExplanation(
      tieredProject: GpuTieredProject,
      conf: SQLConf,
      enableAstJit: Boolean): String = {
    val explain = RapidsConf.EXPLAIN.get(conf)
    if (RapidsConf.shouldExplain(explain)) {
      GpuAstJitExpression.explainFinalSelections(
        tieredProject.exprTiers, RapidsConf.shouldExplainAll(explain),
        RapidsConf.ENABLE_PROJECT_AST_JIT_MULTI_OUTPUT.get(conf), enableAstJit,
        includeSummary = true)
    } else {
      ""
    }
  }

  private def explainFinalProjectAstSelection(
      tieredProject: GpuTieredProject,
      conf: SQLConf,
      enableAstJit: Boolean): Unit = {
    val explanation = formatFinalProjectAstExplanation(tieredProject, conf, enableAstJit)
    if (explanation.nonEmpty) {
      logWarning(s"FINAL PROJECT AST SELECTION\n$explanation")
    }
  }

  /**
   * An alternative to `Expression.transformDown`, but when a result is returned by `rule` it is
   * assumed that it handled processing exp and all of its children, so rule will not be called on
   * the children of that result recursively.
   */
  def transformNoRecursionOnReplacement(exp: Expression)
      (rule: PartialFunction[Expression, Expression]): Expression = {
    rule.lift(exp) match {
      case None =>
        exp.mapChildren(c => transformNoRecursionOnReplacement(c)(rule))
      case Some(e) =>
        e
    }
  }

  // Mostly copied from BoundAttribute.scala but with a few big changes so we can do columnar
  // processing. Use with Caution
  def bindRefInternal[A <: Expression, R <: Expression](
      expression: A,
      input: AttributeSeq,
      partial: PartialFunction[Expression, Expression] = PartialFunction.empty): R = {
    val regularMatch: PartialFunction[Expression, Expression] = {
      case bind: GpuBind =>
        bind.bind(input)
      case a: AttributeReference =>
        val ordinal = input.indexOf(a.exprId)
        if (ordinal == -1) {
          sys.error(s"Couldn't find $a in ${input.attrs.mkString("[", ",", "]")}")
        } else {
          GpuBoundReference(ordinal, a.dataType, input(ordinal).nullable)(a.exprId, a.name)
        }
    }
    val matchFunc = regularMatch.orElse(partial)
    transformNoRecursionOnReplacement(expression)(matchFunc).asInstanceOf[R]
  }


  /**
   * Binding method for a single GPU expression without metric injection.
   * This is for use by GpuBind implementations and should not be called directly
   * from SparkPlan nodes. Use the public API that requires metrics instead.
   */
  def bindGpuReferenceNoMetrics[A <: Expression](
      expression: A,
      input: AttributeSeq): GpuExpression =
    bindRefInternal(expression, input)

  /**
   * Binding method for multiple GPU expressions without metric injection.
   * This is for use by GpuBind implementations and should not be called directly
   * from SparkPlan nodes. Use the public API that requires metrics instead.
   */
  def bindGpuReferencesNoMetrics[A <: Expression](
      expressions: Seq[A],
      input: AttributeSeq): Seq[GpuExpression] = {
    // Force list to avoid recursive Java serialization of lazy list Seq implementation
    expressions.map(GpuBindReferences.bindGpuReferenceNoMetrics(_, input)).toList
  }

  /**
   * Binding method for expressions without metric injection.
   * This is for use by GpuBind implementations and should not be called directly
   * from SparkPlan nodes.
   */
  def bindReferenceNoMetrics[A <: Expression](
      expression: A,
      input: AttributeSeq): A =
    bindRefInternal(expression, input)

  /**
   * Binding method for multiple expressions without metric injection.
   * This is for use by GpuBind implementations and should not be called directly
   * from SparkPlan nodes.
   */
  def bindReferencesNoMetrics[A <: Expression](
      expressions: Seq[A],
      input: AttributeSeq): Seq[A] = {
    // Force list to avoid recursive Java serialization of lazy list Seq implementation
    expressions.map(GpuBindReferences.bindReferenceNoMetrics(_, input)).toList
  }

  /** Shared implementation for tiered binding. */
  private def bindGpuReferencesTieredNoMetricsInternal[A <: Expression](
      expressions: Seq[A],
      input: AttributeSeq,
      conf: SQLConf,
      enableAst: Boolean,
      enableAstJit: Boolean): GpuTieredProject = {

    val tieredProject = if (RapidsConf.ENABLE_TIERED_PROJECT.get(conf)) {
      val exprTiers = GpuProjectAstPlanner.buildExprTiers(
        expressions, conf, enableAst, enableAstJit)
      val bound = bindGpuExprTiersNoMetrics(exprTiers, input)
      logTrace {
        "INPUT:\n" +
          expressions.zipWithIndex.map {
            case (expr, idx) =>
              s"\t$idx:\t$expr"
          }.mkString("\n") +
          "\nOUTPUT:\n" +
          bound.exprTiers.zipWithIndex.map {
            case (exprs, tier) =>
              s"\tTIER $tier\n" +
                exprs.zipWithIndex.map {
                  case (expr, idx) =>
                    s"\t\t$idx:\t$expr"
                }.mkString("\n")
          }.mkString("\n")
      }
      bound
    } else {
      val projectExpressions = GpuProjectAstPlanner.wrapOutputs(
        expressions.map(GpuProjectAstPlanner.unwrap), conf, enableAst, enableAstJit)
      GpuTieredProject(Seq(
        GpuBindReferences.bindGpuReferencesNoMetrics(projectExpressions, input)))
    }
    if (enableAst || enableAstJit) {
      explainFinalProjectAstSelection(tieredProject, conf, enableAstJit)
    }
    tieredProject
  }

  /**
   * Binds precomputed expression tiers without injecting metrics.
   *
   * @param exprTiers the expression tiers to bind
   * @param input the input attributes for the first tier
   * @return the bound tiered project
   */
  private[rapids] def bindGpuExprTiersNoMetrics(
      exprTiers: Seq[Seq[Expression]],
      input: AttributeSeq): GpuTieredProject = {
    val inputTiers = GpuEquivalentExpressions.getInputTiers(exprTiers, input)
    // Include pass-through columns needed by later tiers and drop columns that are no longer used.
    val newExprTiers = exprTiers.zipWithIndex.map {
      case (exprTier, index) =>
        val nextInput = index + 1
        if (nextInput < inputTiers.length) {
          inputTiers(nextInput).attrs.map { attr =>
            exprTier.find { expr =>
              expr.asInstanceOf[NamedExpression].toAttribute == attr
            }.getOrElse(attr)
          }
        } else {
          exprTier
        }
    }
    val bound = newExprTiers.zip(inputTiers).map {
      case (expressions: Seq[Expression], inputs: AttributeSeq) =>
        expressions.map(bindGpuReferenceNoMetrics(_, inputs)).toList
    }
    GpuTieredProject(bound)
  }

  /**
   * Binding method for tiered expressions without metric injection.
   * This is for use by GpuBind implementations and should not be called directly
   * from SparkPlan nodes. Use the public API that requires metrics instead, except
   * when absolutely needed. Project AST backends are opt-in: existing AST wrappers are removed
   * unless the caller enables the matching backend.
   */
  def bindGpuReferencesTieredNoMetrics[A <: Expression](
      expressions: Seq[A],
      input: AttributeSeq,
      conf: SQLConf,
      enableAst: Boolean = false,
      enableAstJit: Boolean = false): GpuTieredProject = {
    bindGpuReferencesTieredNoMetricsInternal(
      expressions, input, conf, enableAst, enableAstJit)
  }

  // ========== Public "Front Door" APIs (for use by SparkPlan nodes) ==========
  // These methods require metrics and inject them after binding

  /**
   * Bind a single GPU expression and inject metrics.
   * @param expression The expression to bind
   * @param input The input schema
   * @param metrics Metrics to inject into the bound expression
   */
  def bindGpuReference[A <: Expression](
      expression: A,
      input: AttributeSeq,
      metrics: Map[String, GpuMetric]): GpuExpression = {
    val bound = bindGpuReferenceNoMetrics(expression, input)
    GpuMetric.injectMetrics(Seq(bound), metrics)
    bound
  }

  /**
   * Bind multiple GPU expressions and inject metrics.
   * @param expressions The expressions to bind
   * @param input The input schema
   * @param metrics Metrics to inject into the bound expressions
   */
  def bindGpuReferences[A <: Expression](
      expressions: Seq[A],
      input: AttributeSeq,
      metrics: Map[String, GpuMetric]): Seq[GpuExpression] = {
    val bound = bindGpuReferencesNoMetrics(expressions, input)
    GpuMetric.injectMetrics(bound, metrics)
    bound
  }

  /**
   * Bind a single expression and inject metrics.
   * @param expression The expression to bind
   * @param input The input schema
   * @param metrics Metrics to inject into the bound expression
   */
  def bindReference[A <: Expression](
      expression: A,
      input: AttributeSeq,
      metrics: Map[String, GpuMetric]): A = {
    val bound = bindReferenceNoMetrics(expression, input)
    GpuMetric.injectMetrics(Seq(bound), metrics)
    bound
  }

  /**
   * Bind multiple expressions and inject metrics.
   * @param expressions The expressions to bind
   * @param input The input schema
   * @param metrics Metrics to inject into the bound expressions
   */
  def bindReferences[A <: Expression](
      expressions: Seq[A],
      input: AttributeSeq,
      metrics: Map[String, GpuMetric]): Seq[A] = {
    val bound = bindReferencesNoMetrics(expressions, input)
    GpuMetric.injectMetrics(bound, metrics)
    bound
  }

  /**
   * Bind expressions in a tiered manner for optimized projection and inject metrics.
   * @param expressions The expressions to bind
   * @param input The input schema
   * @param conf SQL configuration
   * @param metrics Metrics to inject into the bound expressions
   * @param enableAst Whether eligible expressions may use interpreted AST. Defaults to false so
   *                  generic callers do not enable a Project AST backend implicitly.
   * @param enableAstJit Whether eligible expressions may use AST JIT. Defaults to false so
   *                     generic callers do not enable the experimental backend implicitly.
   */
  def bindGpuReferencesTiered[A <: Expression](
      expressions: Seq[A],
      input: AttributeSeq,
      conf: SQLConf,
      metrics: Map[String, GpuMetric],
      enableAst: Boolean = false,
      enableAstJit: Boolean = false): GpuTieredProject = {
    val bound = bindGpuReferencesTieredNoMetrics(expressions, input, conf, enableAst, enableAstJit)
    bound.injectMetrics(metrics)
    bound
  }
}

case class GpuBoundReference(ordinal: Int, dataType: DataType, nullable: Boolean)
    (val exprId: ExprId, val name: String)
  extends GpuLeafExpression with ShimExpression {

  override def selfSupportsAstJit: Boolean = GpuAstJitExpression.isSupportedDataType(dataType)

  override def toString: String =
    s"input[$ordinal, ${dataType.simpleString}, $nullable]($name#${exprId.id})"

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    batch.column(ordinal) match {
      case fb: GpuColumnVectorFromBuffer =>
        // When doing a project we might re-order columns or do other things that make it
        // so this no longer looks like the original contiguous buffer it came from
        // so to avoid it appearing to down stream processing as the same buffer we change
        // the type here.
        new GpuColumnVector(fb.dataType(), fb.getBase.incRefCount())
      case cv: GpuColumnVector => cv.incRefCount()
    }
  }

  override def selfConvertsToAst: Boolean = true

  override def convertToAst(numFirstTableColumns: Int): ast.AstExpression = {
    // Spark treats all inputs as a single sequence of columns. For example, a join will put all
    // the columns of the left table followed by all the columns of the right table. cudf AST
    // instead uses explicit table references to distinguish which table is being indexed by a
    // column index. To translate from Spark to AST, we check the Spark column index against the
    // number of columns the leftmost input table to know which table is being referenced and
    // adjust the column index accordingly.
    if (ordinal >= numFirstTableColumns) {
      new ast.ColumnReference(ordinal - numFirstTableColumns, ast.TableReference.RIGHT)
    } else {
      new ast.ColumnReference(ordinal, ast.TableReference.LEFT)
    }
  }
}
