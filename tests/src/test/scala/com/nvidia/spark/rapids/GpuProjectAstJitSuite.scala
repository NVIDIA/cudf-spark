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

import ai.rapids.cudf.{BinaryOp, ColumnVector, CudfEvaluationException, CudfException, DType,
  Table}
import ai.rapids.cudf.ast.{AstExpression, AstJitProgram, BinaryOperation, CompiledExpression,
  JitOperation}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuMetric._
import com.nvidia.spark.rapids.ProjectAstTestUtils.collectExpressions
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.GpuRetryOOM
import org.mockito.ArgumentMatchers.any
import org.mockito.Mockito.{doThrow, mock, times, verify, when}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.TaskContext
import org.apache.spark.sql.catalyst.expressions.{Abs, Attribute, AttributeReference, BoundReference,
  Expression, NamedExpression}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuAbs, GpuAdd, GpuBitwiseAnd, GpuGreatest, GpuMultiply,
  GpuSubtract, GpuUnaryMinus, GpuUnaryPositive}
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{ArrayType, BinaryType, ByteType, DataType, DateType,
  Decimal, DecimalType, DoubleType, FloatType, IntegerType, LongType, ShortType, StringType,
  TimestampType}
import org.apache.spark.unsafe.types.UTF8String
import org.apache.spark.util.TaskCompletionListener

class GpuProjectAstJitSuite extends AnyFunSuite {
  private def reference(ordinal: Int, dataType: org.apache.spark.sql.types.DataType) =
    AttributeReference(s"c$ordinal", dataType, nullable = true)()

  private def alias(expression: GpuExpression, name: String) = GpuAlias(expression, name)()

  private def mockCompiledChild(
      compiled: CompiledExpression,
      jit: Boolean = false): GpuExpression = {
    val child = mock(classOf[GpuBoundReference])
    val ast = mock(classOf[AstExpression])
    when(child.convertToAst(Int.MaxValue)).thenReturn(ast)
    if (jit) {
      when(ast.compileJit()).thenReturn(compiled)
    } else {
      when(ast.compile()).thenReturn(compiled)
    }
    child
  }

  private def mockJitExpression(compiled: CompiledExpression): GpuAstJitExpression =
    GpuAstJitExpression(mockCompiledChild(compiled, jit = true))

  private def mockTable(nullable: Boolean, otherNullable: Boolean = false): Table = {
    val referencedColumn = mock(classOf[ColumnVector])
    when(referencedColumn.getType).thenReturn(DType.INT32)
    when(referencedColumn.hasValidityVector).thenReturn(nullable)
    val otherColumn = mock(classOf[ColumnVector])
    when(otherColumn.getType).thenReturn(DType.INT32)
    when(otherColumn.hasValidityVector).thenReturn(otherNullable)
    val table = mock(classOf[Table])
    when(table.getNumberOfColumns).thenReturn(2)
    when(table.getColumn(0)).thenReturn(referencedColumn)
    when(table.getColumn(1)).thenReturn(otherColumn)
    table
  }

  private def projectConf(
      tiered: Boolean = true,
      jit: Boolean = true,
      legacy: Boolean = false,
      maxGroupOps: Int = Int.MaxValue,
      maxGroupOutputs: Int = Int.MaxValue): SQLConf = {
    val conf = new SQLConf()
    conf.setConfString(RapidsConf.ENABLE_TIERED_PROJECT.key, tiered.toString)
    conf.setConfString(RapidsConf.ENABLE_PROJECT_AST_JIT.key, jit.toString)
    conf.setConfString(RapidsConf.ENABLE_PROJECT_AST.key, legacy.toString)
    conf.setConfString(RapidsConf.PROJECT_AST_JIT_MAX_GROUP_OPS.key, maxGroupOps.toString)
    conf.setConfString(RapidsConf.PROJECT_AST_JIT_MAX_GROUP_OUTPUTS.key, maxGroupOutputs.toString)
    conf
  }

  private def bindProject(
      expressions: Seq[Expression],
      input: Seq[Attribute],
      conf: SQLConf): GpuTieredProject = {
    GpuBindReferences.bindGpuReferencesTieredNoMetrics(
      expressions, input, conf,
      enableAst = RapidsConf.ENABLE_PROJECT_AST.get(conf),
      enableAstJit = RapidsConf.ENABLE_PROJECT_AST_JIT.get(conf))
  }

  private def wrapOutputs(expressions: Seq[Expression]): Seq[Expression] =
    GpuProjectAstPlanner.wrapOutputs(
      expressions, projectConf(), enableAst = false, enableAstJit = true)

  private def jitGroupIds(
      operations: Seq[Set[String]],
      maxOps: Int,
      maxOutputs: Int): Seq[Int] = {
    val roots = operations.zipWithIndex.map { case (rootOperations, index) =>
      GpuAstJitGrouping.Root(index, rootOperations)
    }
    val groupIds = GpuAstJitGrouping.assign(roots, GpuAstJitGrouping.Limits(maxOps, maxOutputs))
    roots.map(root => groupIds(root.index))
  }

  test("project AST JIT is disabled by default") {
    assert(!new RapidsConf(Map.empty[String, String]).isProjectAstJitEnabled)
  }

  test("project AST JIT group safety guards use conservative defaults") {
    val conf = new SQLConf()

    assertResult(384)(RapidsConf.PROJECT_AST_JIT_MAX_GROUP_OPS.get(conf))
    assertResult(32)(RapidsConf.PROJECT_AST_JIT_MAX_GROUP_OUTPUTS.get(conf))
  }

  test("project AST JIT supports non-ANSI integral add and multiply") {
    val left = reference(0, LongType)
    val right = reference(1, LongType)
    val expression = alias(
      GpuMultiply(
        GpuAdd(left, right, failOnError = false)(),
        right,
        failOnError = false)(),
      "result")

    val wrapped = wrapOutputs(Seq(expression))
    val jit = wrapped.head.asInstanceOf[GpuAlias].child.asInstanceOf[GpuAstJitExpression]
    val wrappedAgain = wrapOutputs(wrapped)
    assert(jit.child.isInstanceOf[GpuMultiply])
    assert(jit.child.find(_.isInstanceOf[GpuAstJitExpression]).isEmpty)
    assert(GpuAstJitExpression.extractTopLevel(wrapped.head).contains(jit))
    assertResult(wrapped)(wrappedAgain)
  }

  test("project AST JIT only wraps a fully supported top-level expression") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val expression = alias(
      GpuGreatest(Seq(
        GpuAdd(left, right, failOnError = false)(),
        GpuMultiply(left, right, failOnError = false)())),
      "result")

    val wrapped = wrapOutputs(Seq(expression))
    val greatest = wrapped.head.asInstanceOf[GpuAlias].child.asInstanceOf[GpuGreatest]
    assert(wrapped.forall(GpuAstJitExpression.extractTopLevel(_).isEmpty))
    assert(greatest.children.head.isInstanceOf[GpuAdd])
    assert(greatest.children(1).isInstanceOf[GpuMultiply])
  }

  test("cross-backend sharing takes precedence over a complete legacy root") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val third = reference(2, IntegerType)
    val fourth = reference(3, IntegerType)
    val shared = GpuAdd(left, right, failOnError = false)()
    // [AST((left+right)&third) AS legacy, greatest(left+right, fourth) AS regular]
    val expressions = Seq(
      GpuProjectAstExpression.wrap(alias(GpuBitwiseAnd(shared, third), "legacy")),
      alias(GpuGreatest(Seq(shared, fourth)), "regular"))

    val tiered = bindProject(
      expressions, Seq(left, right, third, fourth), projectConf(legacy = true))

    // The regular consumer materializes left+right anyway, so the legacy root reuses it.
    // after wave planning:
    // tier 0: [AST_JIT(left+right) AS t1]
    // tier 1: [AST(t1&third) AS legacy, greatest(t1, fourth) AS regular]
    val jitExpressionTiers = tiered.exprTiers.map(collectExpressions[GpuAstJitExpression])
    assertResult(Seq(1, 0))(jitExpressionTiers.map(_.size))
    assert(jitExpressionTiers.head.head.child.isInstanceOf[GpuAdd])
    val legacyTiers = tiered.exprTiers.map(collectExpressions[GpuProjectAstExpression])
    assertResult(Seq(0, 1))(legacyTiers.map(_.size))
    assertResult(1)(collectExpressions[GpuBitwiseAnd](tiered.exprTiers.last).size)
    assert(collectExpressions[GpuAdd](tiered.exprTiers.last).isEmpty)
    val waveExprId = tiered.exprTiers.head.collectFirst {
      case alias: GpuAlias if GpuAstJitExpression.extractTopLevel(alias).isDefined => alias.exprId
    }.get
    val finalTierReferences = collectExpressions[GpuBoundReference](tiered.exprTiers.last)
        .filter(_.exprId == waveExprId)
    assertResult(2)(finalTierReferences.size)
  }

  test("same-wave JIT roots keep their shared subtree inside one group") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val third = reference(2, IntegerType)
    val fourth = reference(3, IntegerType)
    def shared = GpuAdd(left, right, failOnError = false)()
    val expressions = Seq(
      alias(GpuMultiply(shared, third, failOnError = false)(), "first"),
      alias(GpuMultiply(shared, fourth, failOnError = false)(), "second"))

    val tiered = bindProject(
      expressions, Seq(left, right, third, fourth), projectConf())
    val jitTiers = tiered.exprTiers.map(_.flatMap(GpuAstJitExpression.extractTopLevel))

    assertResult(1)(tiered.exprTiers.size)
    assertResult(Seq(2))(jitTiers.map(_.size))
    assert(jitTiers.head.forall(_.child.isInstanceOf[GpuMultiply]))
    assert(jitTiers.head.forall(_.child.find(_.isInstanceOf[GpuAdd]).isDefined))
    assertResult(1)(jitTiers.head.map(_.groupId).distinct.size)
  }

  test("max outputs splits one JIT wave into multiple groups") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val expressions = Seq(
      alias(GpuAdd(left, right, failOnError = false)(), "sum"),
      alias(GpuMultiply(left, right, failOnError = false)(), "product"))

    val tiered = bindProject(
      expressions, Seq(left, right), projectConf(maxGroupOutputs = 1))
    val jitExpressions = tiered.exprTiers.head.flatMap(GpuAstJitExpression.extractTopLevel)

    assertResult(1)(tiered.exprTiers.size)
    assertResult(2)(jitExpressions.size)
    assertResult(2)(jitExpressions.map(_.groupId).distinct.size)
  }

  test("max operations preserves a shared subtree only when the group fits") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val third = reference(2, IntegerType)
    val fourth = reference(3, IntegerType)
    def shared = GpuAdd(left, right, failOnError = false)()
    val expressions = Seq(
      alias(GpuMultiply(shared, third, failOnError = false)(), "first"),
      alias(GpuMultiply(shared, fourth, failOnError = false)(), "second"))

    val together = bindProject(
      expressions, Seq(left, right, third, fourth), projectConf(maxGroupOps = 3))
    val split = bindProject(
      expressions, Seq(left, right, third, fourth), projectConf(maxGroupOps = 2))
    val togetherJit = together.exprTiers.head.flatMap(GpuAstJitExpression.extractTopLevel)
    val splitJit = split.exprTiers.head.flatMap(GpuAstJitExpression.extractTopLevel)

    assertResult(1)(togetherJit.map(_.groupId).distinct.size)
    assertResult(2)(splitJit.map(_.groupId).distinct.size)
  }

  for (independentFirst <- Seq(true, false);
      (maxOps, maxOutputs, expectedGroups) <- Seq(
        (384, 32, 1), (44, 32, 1), (43, 32, 2), (384, 31, 2))) {
    test(s"shared component joins an existing group: independentFirst=$independentFirst, " +
        s"maxOps=$maxOps, maxOutputs=$maxOutputs") {
      val left = reference(0, IntegerType)
      val right = reference(1, IntegerType)
      val shared = (1 to 12).foldLeft[Expression](left) { (child, _) =>
        GpuAdd(child, right, failOnError = false)()
      }
      val sharedOutputs = (1 to 31).map { index =>
        alias(GpuMultiply(shared, GpuLiteral(index), failOnError = false)(), s"shared_$index")
      }
      val independent = alias(GpuMultiply(left, right, failOnError = false)(), "independent")
      val expressions = if (independentFirst) independent +: sharedOutputs
        else sharedOutputs :+ independent

      // The shared chain must count once toward the limit: 12 + 31 + 1 = 44 operations.
      val tiered = bindProject(expressions, Seq(left, right),
        projectConf(maxGroupOps = maxOps, maxGroupOutputs = maxOutputs))
      assertResult(1)(tiered.exprTiers.size)
      val outputs = tiered.exprTiers.head
      val jitExpressions = outputs.flatMap(GpuAstJitExpression.extractTopLevel)
      assertResult(32)(jitExpressions.size)
      assertResult(expectedGroups)(jitExpressions.map(_.groupId).distinct.size)
      assert(jitExpressions.groupBy(_.groupId).values.forall(_.size <= maxOutputs))
      assertResult(expressions.map(_.exprId))(
        outputs.map(_.asInstanceOf[NamedExpression].exprId))
    }
  }

  test("JIT grouping counts an operation shared by new roots once") {
    // The second component adds s, q1, and q2 to the existing group: 1 + 3 operations.
    val operations = Seq(Set("p"), Set("s", "q1"), Set("s", "q2"))

    assertResult(Seq(0, 0, 0))(jitGroupIds(operations, maxOps = 4, maxOutputs = 3))
    assertResult(Seq(0, 1, 1))(jitGroupIds(operations, maxOps = 3, maxOutputs = 3))
  }

  test("JIT grouping splits an oversized component by operation overlap") {
    val operations = Seq(Set("x", "a"), Set("x", "b"), Set("x", "c"))

    assertResult(Seq(0, 0, 1))(jitGroupIds(operations, maxOps = 3, maxOutputs = 3))
    assertResult(Seq(0, 1, 2))(jitGroupIds(operations, maxOps = 4, maxOutputs = 1))
  }

  test("an individually oversized JIT root uses single-output AST JIT") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val expression = alias(
      GpuMultiply(
        GpuAdd(left, right, failOnError = false)(),
        right,
        failOnError = false)(),
      "result")

    val tiered = bindProject(
      Seq(expression), Seq(left, right), projectConf(maxGroupOps = 1))

    assertResult(1)(tiered.exprTiers.size)
    assertResult(1)(collectExpressions[GpuAstJitExpression](tiered.exprTiers.head).size)
  }

  test("JIT wave exports a shared subtree only for its regular consumer") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val third = reference(2, IntegerType)
    val fourth = reference(3, IntegerType)
    def shared = GpuAdd(left, right, failOnError = false)()
    val expressions = Seq(
      alias(GpuMultiply(shared, third, failOnError = false)(), "jit"),
      alias(GpuGreatest(Seq(shared, fourth)), "regular"))

    val tiered = bindProject(
      expressions, Seq(left, right, third, fourth), projectConf())
    val jitTiers = tiered.exprTiers.map(_.flatMap(GpuAstJitExpression.extractTopLevel))

    assertResult(Seq(2, 0))(jitTiers.map(_.size))
    assertResult(1)(jitTiers.head.count(_.child.isInstanceOf[GpuMultiply]))
    assertResult(1)(jitTiers.head.count(_.child.isInstanceOf[GpuAdd]))
    assertResult(2)(tiered.exprTiers.last.size)
    assert(collectExpressions[GpuGreatest](tiered.exprTiers.last).nonEmpty)
  }

  test("JIT and regular dependencies form three waves") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val third = reference(2, IntegerType)
    val fourth = reference(3, IntegerType)
    def shared = GpuAdd(left, right, failOnError = false)()
    def regular = GpuGreatest(Seq(shared, third))
    val expressions = Seq(
      alias(GpuMultiply(shared, fourth, failOnError = false)(), "early"),
      alias(regular, "regular"),
      alias(GpuMultiply(regular, fourth, failOnError = false)(), "late"))

    val tiered = bindProject(
      expressions, Seq(left, right, third, fourth), projectConf())
    val jitTiers = tiered.exprTiers.map(_.flatMap(GpuAstJitExpression.extractTopLevel))

    assertResult(3)(tiered.exprTiers.size)
    assertResult(Seq(2, 0, 1))(jitTiers.map(_.size))
    assertResult(1)(jitTiers.head.count(_.child.isInstanceOf[GpuAdd]))
    assertResult(1)(jitTiers.head.count(_.child.isInstanceOf[GpuMultiply]))
    assert(jitTiers.last.head.child.isInstanceOf[GpuMultiply])
    assert(collectExpressions[GpuGreatest](tiered.exprTiers(1)).nonEmpty)
  }

  test("unsupported root uses maximal JIT children in an earlier wave") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val expression = alias(
      GpuGreatest(Seq(
        GpuAdd(left, right, failOnError = false)(),
        GpuMultiply(left, right, failOnError = false)())),
      "result")

    val tiered = bindProject(
      Seq(expression), Seq(left, right), projectConf())
    val jitTiers = tiered.exprTiers.map(_.flatMap(GpuAstJitExpression.extractTopLevel))

    assertResult(2)(tiered.exprTiers.size)
    assertResult(Seq(2, 0))(jitTiers.map(_.size))
    assert(collectExpressions[GpuGreatest](tiered.exprTiers.last).nonEmpty)
  }

  test("JIT selection crosses a CPU bridge without a shared output") {
    val left = reference(0, LongType)
    val right = reference(1, LongType)
    val input = GpuAdd(left, right, failOnError = false)()
    val cpuExpression = Abs(BoundReference(0, LongType, nullable = true))
    val bridge = GpuCpuBridgeExpression(Seq(input), cpuExpression, LongType, outputNullable = true)
    // [CPU_ABS(left+right)*right AS result], with no other output exposing left+right.
    val expression = alias(GpuMultiply(bridge, right, failOnError = false)(), "result")

    val tiered = bindProject(Seq(expression), Seq(left, right), projectConf())
    // tier 0: AST_JIT(left+right); tier 1: CPU_ABS(t0)*right. The bridge may have side effects,
    // so it is not materialized for a JIT consumer.
    val jitTiers = tiered.exprTiers.map(_.flatMap(GpuAstJitExpression.extractTopLevel))
    assertResult(Seq(1, 0))(jitTiers.map(_.size))
    assert(jitTiers.head.head.child.isInstanceOf[GpuAdd])
    assertResult(1)(collectExpressions[GpuMultiply](tiered.exprTiers.last).size)
    val boundBridge = collectExpressions[GpuCpuBridgeExpression](tiered.exprTiers.last).head
    assert(boundBridge.gpuInputs.head.isInstanceOf[GpuBoundReference])
    assertResult(cpuExpression)(boundBridge.cpuExpression)
  }

  test("JIT planner keeps non-deterministic arithmetic on the regular backend") {
    val expression = alias(
      GpuAdd(
        GpuMonotonicallyIncreasingID(),
        GpuLiteral(1L, LongType),
        failOnError = false)(),
      "result")

    val tiered = bindProject(
      Seq(expression), Seq.empty, projectConf())

    assertResult(1)(tiered.exprTiers.size)
    assert(collectExpressions[GpuAstJitExpression](tiered.exprTiers.head).isEmpty)
    assert(collectExpressions[GpuMonotonicallyIncreasingID](tiered.exprTiers.head).nonEmpty)
  }

  test("final JIT explanation includes a shared expression selected in an earlier tier") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val third = reference(2, IntegerType)
    val fourth = reference(3, IntegerType)
    val shared = GpuAdd(left, right, failOnError = false)()
    val expressions = Seq(
      alias(GpuGreatest(Seq(shared, third)), "first"),
      alias(GpuGreatest(Seq(shared, fourth)), "second"))

    val tiered = bindProject(
      expressions, Seq(left, right, third, fourth), projectConf())
    val all = GpuAstJitExpression.explainFinalSelections(tiered.exprTiers, all = true)

    assert(all.contains("TIER 0"), all)
    assert(all.contains("AST_JIT"), all)
    assert(all.contains("final backend: AST JIT"), all)
    assert(all.contains("TIER 1"), all)
    assert(all.contains("final backend: the regular GPU projection"), all)
    assertResult("")(
      GpuAstJitExpression.explainFinalSelections(tiered.exprTiers, all = false))
  }

  test("project JIT takes precedence for both integral and floating-point subtraction") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val floatLeft = reference(2, FloatType)
    val floatRight = reference(3, FloatType)
    val jitCandidate = GpuProjectAstExpression.wrap(
      alias(GpuSubtract(left, right, failOnError = false)(), "jit"))
    val legacyCandidate = GpuProjectAstExpression.wrap(
      alias(GpuSubtract(floatLeft, floatRight, failOnError = false)(), "legacy"))

    val tiered = bindProject(Seq(jitCandidate, legacyCandidate),
      Seq(left, right, floatLeft, floatRight), projectConf(legacy = true))
    val outputs = tiered.exprTiers.last

    assert(GpuAstJitExpression.extractTopLevel(outputs.head).isDefined)
    assert(GpuAstJitExpression.extractTopLevel(outputs(1)).isDefined)
    assertResult(1)(collectExpressions[GpuSubtract](Seq(outputs(1))).size)
  }

  test("tiered binding only selects JIT when explicitly enabled") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val expression = alias(GpuAdd(left, right, failOnError = false)(), "result")
    val conf = projectConf()

    val generic = GpuBindReferences.bindGpuReferencesTieredNoMetrics(
      Seq(expression), Seq(left, right), conf)
    val project = bindProject(
      Seq(expression), Seq(left, right), conf)

    assert(collectExpressions[GpuAstJitExpression](generic.exprTiers.flatten).isEmpty)
    assertResult(1)(collectExpressions[GpuAstJitExpression](project.exprTiers.flatten).size)
  }

  test("the Project caller respects a disabled JIT setting") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val expression = alias(GpuAdd(left, right, failOnError = false)(), "result")

    val project = bindProject(
      Seq(expression), Seq(left, right), projectConf(jit = false))

    assert(collectExpressions[GpuAstJitExpression](project.exprTiers.flatten).isEmpty)
  }

  test("project JIT remains available when tiered projection is disabled") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val expressions = Seq(
      alias(GpuAdd(left, right, failOnError = false)(), "sum"),
      alias(GpuMultiply(left, right, failOnError = false)(), "product"))

    val project = bindProject(
      expressions, Seq(left, right), projectConf(tiered = false))

    assertResult(1)(project.exprTiers.size)
    assertResult(2)(collectExpressions[GpuAstJitExpression](project.exprTiers.head).size)
  }

  private def jitArithmetic(
      left: Expression,
      right: Expression,
      ansi: Boolean): Seq[GpuExpression] = Seq(
    GpuAdd(left, right, ansi)(),
    GpuSubtract(left, right, ansi)(),
    GpuMultiply(left, right, ansi)(),
    GpuUnaryMinus(left, ansi),
    GpuAbs(left, ansi))

  for {
    dataType <- Seq(ByteType, ShortType, IntegerType, LongType, FloatType, DoubleType)
    ansi <- Seq(false, true)
  } {
    test(s"project AST JIT supports $dataType arithmetic with ansi=$ansi") {
      val expressions = jitArithmetic(reference(0, dataType), reference(1, dataType), ansi)
      val wrapped = wrapOutputs(expressions.zipWithIndex.map { case (e, i) => alias(e, s"o$i") })

      wrapped.zip(expressions).foreach { case (output, expression) =>
        assert(GpuAstJitExpression.extractTopLevel(output).exists(_.child == expression), output)
        if (ansi && dataType != FloatType && dataType != DoubleType) {
          assert(expression.hasSideEffects)
          assert(!expression.selfConvertsToAst)
        }
      }
    }
  }

  test("only JIT uses a unary operation for nested floating-point negation") {
    for (dt <- Seq(FloatType, DoubleType)) {
      val nested = GpuUnaryPositive(GpuUnaryMinus(boundRef(0, dt), failOnError = true))
      val jit = new GpuAstJitExpression(nested) {
        override protected def compileAst(ast: AstExpression): CompiledExpression = {
          assert(ast.isInstanceOf[JitOperation])
          super.compileAst(ast)
        }
      }
      withResource(jit)(_.getCompiledExpression)
      assert(nested.convertToAst(Int.MaxValue).isInstanceOf[BinaryOperation])
      assert(nested.convertToAst(0).isInstanceOf[BinaryOperation])
    }
  }

  test("project AST JIT inlines integral widening casts but does not compile one alone") {
    val narrow = reference(0, IntegerType)
    val wide = reference(1, LongType)
    val widened = GpuCast(narrow, LongType)()
    val narrowed = GpuCast(wide, IntegerType)()
    val expressions = Seq(
      alias(GpuAdd(widened, wide, failOnError = false)(), "widened_sum"),
      alias(widened, "widened"),
      alias(GpuAdd(narrowed, narrow, failOnError = false)(), "narrowed_sum"))

    val wrapped = wrapOutputs(expressions)
    assertResult(Seq(true, false, false))(
      wrapped.map(GpuAstJitExpression.extractTopLevel(_).isDefined))
  }

  test("widening casts count toward the max operations of a JIT group") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val wide = reference(2, LongType)
    // Each output compiles a cast and an arithmetic operation.
    val expressions = Seq(
      alias(GpuAdd(GpuCast(left, LongType)(), wide, failOnError = false)(), "sum"),
      alias(GpuMultiply(GpuCast(right, LongType)(), wide, failOnError = false)(), "product"))

    def groupCount(maxOps: Int): Int = {
      val tiered = bindProject(
        expressions, Seq(left, right, wide), projectConf(maxGroupOps = maxOps))
      // The casts stay inside the JIT roots instead of becoming an earlier tier.
      assertResult(1)(tiered.exprTiers.size)
      val jitExpressions = tiered.exprTiers.head.flatMap(GpuAstJitExpression.extractTopLevel)
      assertResult(2)(jitExpressions.size)
      jitExpressions.map(_.groupId).distinct.size
    }

    assertResult(2)(groupCount(maxOps = 3))
    assertResult(1)(groupCount(maxOps = 4))
  }

  test("project AST JIT does not compile a literal or pass-through") {
    val input = reference(0, IntegerType)
    val expressions = List(
      alias(GpuLiteral(7, IntegerType), "literal"),
      GpuAlias(input, "pass_through")())

    val wrapped = wrapOutputs(expressions)

    assert(wrapped.forall(GpuAstJitExpression.extractTopLevel(_).isEmpty))
  }

  test("final JIT explanation reports only unselected JIT candidates by default") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val third = reference(2, IntegerType)
    val add = alias(GpuAdd(left, right, failOnError = false)(), "jit")
    val subtract = alias(
      GpuSubtract(
        GpuAdd(left, right, failOnError = false)(),
        third,
        failOnError = false)(),
      "regular")
    val jit = wrapOutputs(Seq(add)).head
    val legacy = GpuProjectAstExpression.wrap(subtract)
    val selections = Seq(Seq(jit, legacy, subtract))

    val all = GpuAstJitExpression.explainFinalSelections(selections, all = true)
    assert(all.contains("final backend: AST JIT"), all)
    assert(all.contains("final backend: AST Interpreted\n"), all)
    assert(all.contains("final backend: the regular GPU projection"), all)
    assertResult("")(
      GpuAstJitExpression.explainFinalSelections(Seq(Seq(jit)), all = false))

    val notOnGpu = GpuAstJitExpression.explainFinalSelections(selections, all = false)
    assert(!notOnGpu.contains("final backend: AST JIT"), notOnGpu)
    assert(notOnGpu.contains("final backend: AST Interpreted\n"), notOnGpu)
    assert(notOnGpu.contains("final backend: the regular GPU projection"), notOnGpu)
  }

  test("final explanation reports unselected JIT candidates only when JIT is enabled") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val selections = Seq(Seq(alias(GpuAdd(left, right, failOnError = false)(), "sum")))

    assert(GpuAstJitExpression.explainFinalSelections(selections, all = false)
      .contains("final backend: the regular GPU projection"))
    assertResult("")(GpuAstJitExpression.explainFinalSelections(
      selections, all = false, astJitEnabled = false))
  }

  test("project AST JIT compiles its expression once per task") {
    val child = mock(classOf[GpuBoundReference])
    val ast = mock(classOf[AstExpression])
    val compiled = mock(classOf[CompiledExpression])
    when(child.convertToAst(Int.MaxValue)).thenReturn(ast)
    when(ast.compileJit()).thenReturn(compiled)
    val jit = GpuAstJitExpression(child)

    TestUtils.withMockTaskContext() {
      assert(jit.getCompiledExpression eq compiled)
      assert(jit.getCompiledExpression eq compiled)
      verify(ast, times(1)).compileJit()
      verify(compiled, times(0)).close()
    }
    verify(compiled, times(1)).close()
  }

  test("project AST JIT reuses a schema-compatible program") {
    val ownerCompiled = mock(classOf[CompiledExpression])
    val siblingCompiled = mock(classOf[CompiledExpression])
    val firstProgram = mock(classOf[AstJitProgram])
    val secondProgram = mock(classOf[AstJitProgram])
    val programs = Iterator(firstProgram, secondProgram)
    var compileCount = 0
    val boundReference = GpuBoundReference(0, IntegerType, nullable = true)(
      NamedExpression.newExprId, "c0")
    val owner = new GpuAstJitExpression(boundReference) {
      override protected def compileAst(ast: AstExpression): CompiledExpression = ownerCompiled

      override protected def compileJitProgram(
          table: Table,
          expressions: Array[CompiledExpression]): AstJitProgram = {
        assertResult(Seq(ownerCompiled, siblingCompiled))(expressions.toSeq)
        compileCount += 1
        programs.next()
      }
    }
    val sibling = new GpuAstJitExpression(boundReference) {
      override protected def compileAst(ast: AstExpression): CompiledExpression = siblingCompiled
    }
    val metrics = Seq(AST_JIT_PROGRAM_BUILD_ATTEMPTS, AST_JIT_PROGRAM_CACHE_HITS,
      AST_JIT_PROGRAM_BUILD_TIME).map(_ -> new LocalGpuMetric).toMap
    owner.injectMetrics(metrics)
    val group = Seq(owner, sibling)
    val firstSchema = mockTable(nullable = false)
    val compatibleSchema = mockTable(nullable = false)
    val changedUnreferencedSchema = mockTable(nullable = false, otherNullable = true)
    val nullableSchema = mockTable(nullable = true)

    TestUtils.withMockTaskContext() {
      assert(owner.getJitProgram(group, firstSchema) eq firstProgram)
      assert(owner.getJitProgram(group, compatibleSchema) eq firstProgram)
      assert(owner.getJitProgram(group, changedUnreferencedSchema) eq firstProgram)
      assertResult(1)(compileCount)

      assert(owner.getJitProgram(group, nullableSchema) eq secondProgram)
      assertResult(2)(compileCount)
      assertResult(2L)(metrics(AST_JIT_PROGRAM_BUILD_ATTEMPTS).value)
      assertResult(2L)(metrics(AST_JIT_PROGRAM_CACHE_HITS).value)
      assert(metrics(AST_JIT_PROGRAM_BUILD_TIME).value > 0)
      verify(firstProgram, times(1)).close()
      verify(secondProgram, times(0)).close()
    }
    verify(secondProgram, times(1)).close()
    verify(ownerCompiled, times(1)).close()
    verify(siblingCompiled, times(1)).close()
  }

  test("project AST JIT metrics count failed group attempts without counting each output") {
    val compiled = mock(classOf[CompiledExpression])
    val program = mock(classOf[AstJitProgram])
    val child = GpuBoundReference(0, IntegerType, nullable = true)(
      NamedExpression.newExprId, "c0")
    var builds = 0
    val owner = new GpuAstJitExpression(child) {
      override protected def compileAst(ast: AstExpression): CompiledExpression = compiled
      override protected def compileJitProgram(
          table: Table,
          expressions: Array[CompiledExpression]): AstJitProgram = {
        builds += 1
        if (builds == 1) throw new IllegalStateException("build failure")
        program
      }
    }
    val metrics = Seq(AST_JIT_PROGRAM_BUILD_ATTEMPTS, AST_JIT_PROGRAM_CACHE_HITS,
      AST_JIT_PROGRAM_BUILD_TIME, AST_JIT_EVAL_ATTEMPTS, AST_JIT_EVAL_ROWS,
      AST_JIT_EVAL_TIME).map(_ -> new LocalGpuMetric).toMap
    owner.injectMetrics(metrics)
    val input = mockTable(nullable = false)
    when(input.getRowCount).thenReturn(7L)
    doThrow(new IllegalStateException("evaluation failure")).when(program).computeTable(input)
    TestUtils.withMockTaskContext() {
      val group = Seq(owner, owner)
      intercept[IllegalStateException] { GpuAstJitExpression.computeColumns(group, input) }
      assertResult(0L)(metrics(AST_JIT_EVAL_ATTEMPTS).value)
      intercept[IllegalStateException] { GpuAstJitExpression.computeColumns(group, input) }
      intercept[IllegalStateException] { GpuAstJitExpression.computeColumns(group, input) }
      assertResult(2L)(metrics(AST_JIT_PROGRAM_BUILD_ATTEMPTS).value)
      assertResult(1L)(metrics(AST_JIT_PROGRAM_CACHE_HITS).value)
      assertResult(2L)(metrics(AST_JIT_EVAL_ATTEMPTS).value)
      assertResult(14L)(metrics(AST_JIT_EVAL_ROWS).value)
      assert(metrics(AST_JIT_PROGRAM_BUILD_TIME).value > 0)
      assert(metrics(AST_JIT_EVAL_TIME).value > 0)
    }
  }

  test("project AST JIT explain describes bound groups and honors singleton execution") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val shared = GpuAdd(left, right, failOnError = false)()
    val expressions = Seq(alias(GpuMultiply(shared, left, failOnError = false)(), "first"),
      alias(GpuMultiply(shared, right, failOnError = false)(), "second"))
    val tiered = bindProject(expressions, Seq(left, right), projectConf())
    val grouped = GpuAstJitExpression.explainFinalSelections(tiered.exprTiers, all = true)
    assert(grouped.contains("JIT GROUP 0 inputs=[0,1] outputs=[0,1]"), grouped)
    assert(grouped.contains("plugin_unique_ops=3 plugin_shared_ops=1"), grouped)
    val single = GpuAstJitExpression.explainFinalSelections(
      tiered.exprTiers, all = true, multiOutputEnabled = false)
    assert(single.contains("JIT GROUP 0 inputs=[0,1] outputs=[0]"), single)
    assert(single.contains("JIT GROUP 1 inputs=[0,1] outputs=[1]"), single)
    assert(!GpuAstJitExpression.explainFinalSelections(tiered.exprTiers, all = false)
      .contains("JIT GROUP"))
    val repeated = Seq(Seq(tiered.exprTiers.head.head, tiered.exprTiers.head.head))
    val repeatedExplain = GpuAstJitExpression.explainFinalSelections(
      repeated, all = true, multiOutputEnabled = false)
    assert(repeatedExplain.contains("JIT GROUP 0 inputs=[0,1] outputs=[0]"), repeatedExplain)
    assert(repeatedExplain.contains("JIT GROUP 1 inputs=[0,1] outputs=[1]"), repeatedExplain)
  }

  test("project AST JIT uses singleton programs when multi-output is disabled") {
    val first = GpuAstJitExpression(mock(classOf[GpuExpression]), groupId = 1)
    val second = GpuAstJitExpression(mock(classOf[GpuExpression]), groupId = 1)
    val third = GpuAstJitExpression(mock(classOf[GpuExpression]), groupId = 2)
    val expressions = Seq(first, second, third)

    val multiOutputGroups = GpuAstJitExpression.executionGroups(
      expressions, multiOutputEnabled = true)
    assertResult(Seq(Seq(first, second), Seq(third)))(multiOutputGroups)

    val singletonGroups = GpuAstJitExpression.executionGroups(
      expressions, multiOutputEnabled = false)
    assertResult(Seq(Seq(first), Seq(second), Seq(third)))(singletonGroups)
  }

  test("project AST JIT reuses a singleton program") {
    val compiled = mock(classOf[CompiledExpression])
    val program = mock(classOf[AstJitProgram])
    val boundReference = GpuBoundReference(0, IntegerType, nullable = true)(
      NamedExpression.newExprId, "c0")
    val jit = new GpuAstJitExpression(boundReference) {
      override protected def compileAst(ast: AstExpression): CompiledExpression = compiled

      override protected def compileJitProgram(
          table: Table,
          expressions: Array[CompiledExpression]): AstJitProgram = {
        assertResult(Seq(compiled))(expressions.toSeq)
        program
      }
    }

    TestUtils.withMockTaskContext() {
      assert(jit.getJitProgram(Seq(jit), mockTable(nullable = false)) eq program)
      assert(jit.getJitProgram(Seq(jit), mockTable(nullable = false)) eq program)
      verify(program, times(0)).close()
    }
    verify(program, times(1)).close()
    verify(compiled, times(1)).close()
  }

  test("project AST JIT cleans up when task completion registration fails") {
    val registrationFailure = new RuntimeException("task completion registration failed")
    val closeFailure = new RuntimeException("compiled expression close failed")
    val taskContext = new MockTaskContext(taskAttemptId = 1, partitionId = 0) {
      override def addTaskCompletionListener(listener: TaskCompletionListener): TaskContext =
        throw registrationFailure
    }
    val compiled = mock(classOf[CompiledExpression])
    doThrow(closeFailure).when(compiled).close()
    val jit = mockJitExpression(compiled)

    TestUtils.withTaskContext(taskContext) {
      val thrown = intercept[RuntimeException] {
        jit.getCompiledExpression
      }
      assert(thrown eq registrationFailure)
      assertResult(Seq(closeFailure))(thrown.getSuppressed.toSeq)
      jit.close()
      verify(compiled, times(1)).close()
    }
  }

  test("project AST JIT rejects a cleanup callback consumed during registration") {
    val taskContext = new MockTaskContext(taskAttemptId = 1, partitionId = 0) {
      override def addTaskCompletionListener(listener: TaskCompletionListener): TaskContext = {
        listener.onTaskCompletion(this)
        this
      }
    }
    val compiled = mock(classOf[CompiledExpression])
    val jit = mockJitExpression(compiled)

    TestUtils.withTaskContext(taskContext) {
      val thrown = intercept[IllegalStateException] {
        jit.getCompiledExpression
      }
      assertResult("Task completed while registering compiled expression cleanup callback")(
        thrown.getMessage)
      jit.close()
      verify(compiled, times(1)).close()
    }
  }

  test("legacy project AST rejects a cleanup callback consumed during registration") {
    val taskContext = new MockTaskContext(taskAttemptId = 1, partitionId = 0) {
      override def addTaskCompletionListener(listener: TaskCompletionListener): TaskContext = {
        listener.onTaskCompletion(this)
        this
      }
    }
    val compiled = mock(classOf[CompiledExpression])
    val astExpression = GpuProjectAstExpression(mockCompiledChild(compiled))

    TestUtils.withTaskContext(taskContext) {
      val thrown = intercept[IllegalStateException] {
        astExpression.computeColumn(mock(classOf[Table]))
      }
      assertResult("Task completed while registering compiled expression cleanup callback")(
        thrown.getMessage)
      astExpression.close()
      verify(compiled, times(1)).close()
    }
  }

  private def boundRef(ordinal: Int, dataType: DataType): GpuBoundReference =
    GpuBoundReference(ordinal, dataType, nullable = true)(NamedExpression.newExprId, s"c$ordinal")


  private def longs(values: java.lang.Long*): Seq[java.lang.Long] = values

  /** Builds a table that owns its columns. */
  private def gpuTable(first: => ColumnVector, second: => ColumnVector): Table =
    withResource(first) { c0 =>
      withResource(second) { c1 =>
        new Table(c0, c1)
      }
    }

  private def collectLongs(column: ai.rapids.cudf.ColumnView): Seq[java.lang.Long] =
    withResource(column.copyToHost()) { host =>
      (0 until host.getRowCount.toInt).map { row =>
        if (host.isNull(row)) {
          null
        } else {
          java.lang.Long.valueOf(column.getType match {
            case DType.INT8 => host.getByte(row).toLong
            case DType.INT16 => host.getShort(row).toLong
            case DType.INT32 => host.getInt(row).toLong
            case _ => host.getLong(row)
          })
        }
      }
    }

  /** Runs only the JIT program for the expressions and collects its outputs. */
  private def jitOnly(expressions: Seq[GpuExpression], table: Table): Seq[Seq[java.lang.Long]] =
    withResource(expressions.map(GpuAstJitExpression(_))) { roots =>
      withResource(roots.head.getJitProgram(roots, table).computeTable(table)) { result =>
        (0 until result.getNumberOfColumns).map(i => collectLongs(result.getColumn(i)))
      }
    }

  test("checked JIT ignores null payloads even when their arithmetic would overflow") {
    def masked: ColumnVector = withResource(ColumnVector.fromInts(Int.MinValue, 3)) { values =>
      withResource(ColumnVector.fromBoxedInts(null, 1)) { valid =>
        values.mergeAndSetValidity(BinaryOp.BITWISE_AND, valid)
      }
    }
    withResource(gpuTable(masked, ColumnVector.fromInts(-1, 2))) { input =>
      val ops = jitArithmetic(boundRef(0, IntegerType), boundRef(1, IntegerType), ansi = true)
      assertResult(Seq(5L, 1L, 6L, -3L, 3L).map(v => longs(null, v)))(jitOnly(ops, input))
    }
  }

  test("a null sibling cannot mask an earlier checked overflow in a single JIT output") {
    val x = boundRef(0, IntegerType)
    val y = boundRef(1, IntegerType)
    val product = GpuMultiply(x, x, failOnError = true)()
    val sum = GpuAdd(product, y, failOnError = true)()
    def evaluate(first: Int): Seq[Seq[java.lang.Long]] =
      withResource(gpuTable(ColumnVector.fromInts(first, 2),
          ColumnVector.fromBoxedInts(null, 1))) { input =>
        jitOnly(Seq(sum), input)
      }
    assertResult(Seq(longs(null, 5L)))(evaluate(3))
    val error = intercept[CudfEvaluationException] { evaluate(48000) }
    assertResult(CudfEvaluationException.ARITHMETIC_OVERFLOW)(error.getErrorCode)
  }

  test("checked JIT requires one program and only references or literals alongside it") {
    val x = reference(0, IntegerType)
    val y = reference(1, IntegerType)
    val sum = GpuAdd(x, y, failOnError = true)()
    val product = GpuMultiply(x, x, failOnError = true)()
    val outputs = Seq(alias(sum, "sum"), alias(product, "product"))
    for (tiered <- Seq(true, false)) {
      def count(conf: SQLConf, exprs: Seq[Expression] = outputs): Int =
        bindProject(exprs, Seq(x, y), conf).exprTiers.flatten
          .count(GpuAstJitExpression.extractTopLevel(_).isDefined)
      val conf = projectConf(tiered = tiered)
      assertResult(2)(count(conf))
      assertResult(2)(count(conf, outputs ++ Seq(x, alias(GpuLiteral(7), "literal"))))
      assertResult(0)(count(conf, outputs :+ alias(GpuBitwiseAnd(x, y), "regular")))
      val shared = alias(GpuAbs(sum, failOnError = true), "shared")
      assertResult(3)(count(conf, outputs :+ shared))
      assertResult(0)(count(conf, outputs.reverse :+ shared))
      conf.setConfString("spark.sql.subexpressionElimination.enabled", "false")
      assertResult(3)(count(conf, outputs.reverse :+ shared))
      assertResult(0)(count(projectConf(tiered = tiered, maxGroupOutputs = 1)))
      conf.setConfString(RapidsConf.ENABLE_PROJECT_AST_JIT_MULTI_OUTPUT.key, "false")
      assertResult(0)(count(conf))
      assertResult(1)(count(conf, Seq(alias(sum, "sum"), x)))
      assertResult(1)(count(conf, Seq(alias(GpuAdd(product, y, true)(), "left"))))
      assertResult(0)(count(conf, Seq(alias(GpuAdd(y, product, true)(), "right"))))
    }
  }

  test("checked intermediate overflow identifies the failing add") {
    val left = boundRef(0, IntegerType)
    val right = boundRef(1, IntegerType)
    val add = GpuAdd(left, right, failOnError = true)()
    val result = GpuSubtract(add, right, failOnError = true)()
    val good = GpuSubtract(left, right, failOnError = true)()
    withResource(gpuTable(ColumnVector.fromInts(3, Int.MaxValue),
        ColumnVector.fromInts(2, 1))) { input =>
      withResource(GpuColumnVector.from(input, Array[DataType](IntegerType, IntegerType))) { cb =>
        withResource(Seq(GpuAstJitExpression(good), GpuAstJitExpression(result))) { roots =>
          val sparkError = intercept[ArithmeticException] {
            withResource(GpuProjectExec.project(cb, roots))(_ => ())
          }
          val overflow = sparkError.getSuppressed.collectFirst {
            case e: CudfEvaluationException => e
          }.get
          assertResult(add.jitExpressionId)(overflow.getExpressionId)
          assertResult(CudfEvaluationException.ARITHMETIC_OVERFLOW)(overflow.getErrorCode)
          assertResult("ADD_OVERFLOW")(overflow.getOperatorName)
          assertResult(1)(overflow.getRowIndex)
          assertResult(2)(input.getColumn(0).getRefCount)
        }
      }
    }
  }

  test("checked JIT propagates failures other than arithmetic overflow") {
    val program = mock(classOf[AstJitProgram])
    val sum = GpuAdd(boundRef(0, IntegerType), boundRef(1, IntegerType), failOnError = true)()
    withResource(gpuTable(ColumnVector.fromInts(2), ColumnVector.fromInts(3))) { input =>
      def run(): Unit = {
        withResource(new GpuAstJitExpression(sum) {
          override protected def compileJitProgram(
              table: Table,
              expressions: Array[CompiledExpression]): AstJitProgram = program
        }) { expr =>
          withResource(GpuAstJitExpression.computeColumns(Seq(expr), input))(_ => ())
        }
      }
      doThrow(classOf[CudfException]).when(program).computeTable(any(classOf[Table]))
      intercept[CudfException] { run() }
      doThrow(new ArithmeticException("unexpected")).when(program)
        .computeTable(any(classOf[Table]))
      assertResult("unexpected")(intercept[ArithmeticException] { run() }.getMessage)
      val division = mock(classOf[CudfEvaluationException])
      when(division.getErrorCode).thenReturn(CudfEvaluationException.DIVISION_BY_ZERO)
      doThrow(division).when(program).computeTable(any(classOf[Table]))
      assert(intercept[CudfEvaluationException] { run() } eq division)
      val unknown = mock(classOf[CudfEvaluationException])
      when(unknown.getErrorCode).thenReturn(CudfEvaluationException.ARITHMETIC_OVERFLOW)
      when(unknown.getExpressionId).thenReturn(Int.box(sum.jitExpressionId + 1))
      doThrow(unknown).when(program).computeTable(any(classOf[Table]))
      assert(intercept[CudfEvaluationException] { run() } eq unknown)
      doThrow(new GpuRetryOOM("retry")).when(program).computeTable(any(classOf[Table]))
      intercept[GpuRetryOOM] { run() }
    }
  }

  test("non-ANSI AST JIT wraps like the regular GPU path") {
    val values = Seq(Long.MinValue, -1L, 0L, Long.MaxValue)
    withResource(gpuTable(
        ColumnVector.fromLongs(values: _*), ColumnVector.fromLongs(1L, 2L, 3L, -1L))) { input =>
      val left = boundRef(0, LongType)
      val right = boundRef(1, LongType)
      val expressions = Seq(
        GpuAdd(left, right, failOnError = false)(),
        GpuSubtract(left, right, failOnError = false)(),
        GpuMultiply(left, right, failOnError = false)(),
        GpuUnaryMinus(left, failOnError = false),
        GpuAbs(left, failOnError = false))
      val jit = jitOnly(expressions, input)
      val batch = GpuColumnVector.from(input, Array[DataType](LongType, LongType))
      withResource(batch) { _ =>
        expressions.zip(jit).foreach { case (expression, jitValues) =>
          val regular = withResource(expression.columnarEval(batch)) { c =>
            collectLongs(c.getBase)
          }
          assertResult(regular, expression)(jitValues)
        }
      }
    }
  }

  test("AST JIT inlines an integral widening cast") {
    withResource(gpuTable(
        ColumnVector.fromBoxedInts(Int.MaxValue, null, -3),
        ColumnVector.fromLongs(1L, 2L, 3L))) { input =>
      val widened = GpuCast(boundRef(0, IntegerType), LongType)()
      val sum = GpuAdd(widened, boundRef(1, LongType), failOnError = false)()
      assert(GpuAstJitExpression.canUseAstJit(sum))
      assert(!GpuAstJitExpression.canUseAstJit(widened))
      assertResult(Seq(longs(Int.MaxValue + 1L, null, 0L)))(jitOnly(Seq(sum), input))
    }
  }

  // Spark wraps byte and short arithmetic at every step. A kernel that kept a promoted intermediate
  // would differ for abs of a wrapped value.
  for ((dataType, min, max) <- Seq(
      (ByteType, Byte.MinValue.toLong, Byte.MaxValue.toLong),
      (ShortType, Short.MinValue.toLong, Short.MaxValue.toLong))) {
    def column(values: Long*): ColumnVector = dataType match {
      case ByteType => ColumnVector.fromBytes(values.map(_.toByte): _*)
      case _ => ColumnVector.fromShorts(values.map(_.toShort): _*)
    }

    test(s"non-ANSI AST JIT wraps $dataType at each operation like the regular GPU path") {
      withResource(gpuTable(
          column(max, min, max - 27, -1L, 0L, 3L),
          column(1L, -1L, max - 27, min, 5L, -7L))) { input =>
        val left = boundRef(0, dataType)
        val right = boundRef(1, dataType)
        val sum = GpuAdd(left, right, failOnError = false)()
        val expressions = Seq(
          sum,
          GpuSubtract(left, right, failOnError = false)(),
          GpuMultiply(left, right, failOnError = false)(),
          GpuUnaryMinus(left, failOnError = false),
          GpuAbs(left, failOnError = false),
          GpuAbs(sum, failOnError = false),
          GpuSubtract(GpuMultiply(sum, right, failOnError = false)(), left,
            failOnError = false)())
        val jit = jitOnly(expressions, input)
        val batch = GpuColumnVector.from(input, Array[DataType](dataType, dataType))
        withResource(batch) { _ =>
          expressions.zip(jit).foreach { case (expression, jitValues) =>
            val regular = withResource(expression.columnarEval(batch)) { c =>
              collectLongs(c.getBase)
            }
            assertResult(regular, expression)(jitValues)
          }
        }
      }
    }
  }

  test("post-CSE Project backend summary counts mixed backends and honors explain modes") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val third = reference(2, IntegerType)
    val fourth = reference(3, IntegerType)
    val shared = GpuAdd(left, right, failOnError = false)()
    val expressions = Seq(
      alias(GpuGreatest(Seq(shared, third)), "first"),
      alias(GpuGreatest(Seq(shared, fourth)), "second"))

    val conf = projectConf()
    val tiered = bindProject(expressions, Seq(left, right, third, fourth), conf)
    // Tier 0 has 1 shared JIT expression (+ forwarded refs); tier 1 has 2 regular outputs.
    assertResult(GpuAstJitExpression.BackendCounts(jit = 1, legacyAst = 0, regular = 2))(
      GpuAstJitExpression.countFinalBackends(tiered.exprTiers))

    conf.setConfString(RapidsConf.EXPLAIN.key, "NONE")
    assertResult("")(
      GpuBindReferences.formatFinalProjectAstExplanation(tiered, conf, enableAstJit = true))

    conf.setConfString(RapidsConf.EXPLAIN.key, "NOT_ON_GPU")
    val notOnGpu = GpuBindReferences.formatFinalProjectAstExplanation(
      tiered, conf, enableAstJit = true)
    assertResult("  SUMMARY ast_jit=1 legacy_ast=0 regular=2\n")(notOnGpu)

    conf.setConfString(RapidsConf.EXPLAIN.key, "ALL")
    val all = GpuBindReferences.formatFinalProjectAstExplanation(tiered, conf, enableAstJit = true)
    assert(all.startsWith("  SUMMARY ast_jit=1 legacy_ast=0 regular=2\n"), all)
    assert(all.contains("TIER 0"), all)
    assert(all.contains("TIER 1"), all)

    // Mixed JIT, legacy AST, and regular GPU in a single tier.
    val jitNode = wrapOutputs(Seq(alias(GpuAdd(left, right, failOnError = false)(), "j"))).head
    val legacyNode = GpuProjectAstExpression.wrap(
      alias(GpuSubtract(GpuAdd(left, right, failOnError = false)(), third,
        failOnError = false)(), "l"))
    val regularNode = alias(GpuGreatest(Seq(left, right)), "r")
    assertResult(GpuAstJitExpression.BackendCounts(jit = 1, legacyAst = 1, regular = 1))(
      GpuAstJitExpression.countFinalBackends(Seq(Seq(jitNode, legacyNode, regularNode))))
  }

  test("post-CSE Project backend count skips intermediate pass-throughs but counts final ones") {
    val forwarded = alias(boundRef(0, IntegerType), "forwarded")
    assertResult(GpuAstJitExpression.BackendCounts(jit = 0, legacyAst = 0, regular = 1))(
      GpuAstJitExpression.countFinalBackends(Seq(Seq(forwarded), Seq(forwarded))))
  }

  test("post-CSE Project backend summary isolates explain emission conditions") {
    val left = reference(0, IntegerType)
    val right = reference(1, IntegerType)
    val third = reference(2, IntegerType)

    def explain(
        tiered: GpuTieredProject,
        mode: String,
        enableAstJit: Boolean = true): String = {
      val conf = projectConf(jit = enableAstJit, legacy = true)
      conf.setConfString(RapidsConf.EXPLAIN.key, mode)
      GpuBindReferences.formatFinalProjectAstExplanation(tiered, conf, enableAstJit)
    }

    // Regular-only: silent under NOT_ON_GPU, emits summary and tier details under ALL.
    val regularOnly = bindProject(
      Seq(alias(GpuGreatest(Seq(left, right)), "r")), Seq(left, right), projectConf())
    assertResult(GpuAstJitExpression.BackendCounts(jit = 0, legacyAst = 0, regular = 1))(
      GpuAstJitExpression.countFinalBackends(regularOnly.exprTiers))
    assertResult("")(explain(regularOnly, "NOT_ON_GPU"))
    val regularAll = explain(regularOnly, "ALL")
    assert(regularAll.startsWith("  SUMMARY ast_jit=0 legacy_ast=0 regular=1\n"), regularAll)
    assert(regularAll.contains("TIER 0"), regularAll)

    // Empty projection isolates the `all` guard when hasAstOrJit is false and tierDetails is empty.
    val emptyProject = GpuTieredProject(Seq(Seq.empty))
    assertResult("")(explain(emptyProject, "NOT_ON_GPU"))
    assertResult("  SUMMARY ast_jit=0 legacy_ast=0 regular=0\n")(explain(emptyProject, "ALL"))

    // Bitwise AND has a legacy AST but is not a JIT candidate.
    val legacyExpr = GpuProjectAstExpression.wrap(
      alias(GpuBitwiseAnd(left, right), "legacy"))
    val legacyOnly = bindProject(
      Seq(legacyExpr), Seq(left, right), projectConf(legacy = true))
    assertResult(GpuAstJitExpression.BackendCounts(jit = 0, legacyAst = 1, regular = 0))(
      GpuAstJitExpression.countFinalBackends(legacyOnly.exprTiers))
    assertResult("  SUMMARY ast_jit=0 legacy_ast=1 regular=0\n")(
      explain(legacyOnly, "NOT_ON_GPU", enableAstJit = true))
    assertResult("  SUMMARY ast_jit=0 legacy_ast=1 regular=0\n")(
      explain(legacyOnly, "NOT_ON_GPU", enableAstJit = false))

    // Unselected JIT candidate isolates tierDetails.nonEmpty when hasAstOrJit is false.
    val unselectedJit = bindProject(
      Seq(alias(GpuGreatest(Seq(GpuAdd(left, right, failOnError = false)(), third)), "g")),
      Seq(left, right, third), projectConf(tiered = false))
    assertResult(GpuAstJitExpression.BackendCounts(jit = 0, legacyAst = 0, regular = 1))(
      GpuAstJitExpression.countFinalBackends(unselectedJit.exprTiers))
    val unselectedNotOnGpu = explain(unselectedJit, "NOT_ON_GPU", enableAstJit = true)
    assert(unselectedNotOnGpu.startsWith("  SUMMARY ast_jit=0 legacy_ast=0 regular=1\n"),
      unselectedNotOnGpu)
    assert(unselectedNotOnGpu.contains("TIER 0"), unselectedNotOnGpu)
    assert(unselectedNotOnGpu.contains("final backend: the regular GPU projection"),
      unselectedNotOnGpu)
    assertResult("")(explain(unselectedJit, "NOT_ON_GPU", enableAstJit = false))
  }

  test("AST JIT guards unsupported leaf types and converts null string and decimal literals") {
    assert(!GpuBoundReference(0, BinaryType, nullable = true)(
      AttributeReference("b", BinaryType)().exprId, "b").selfSupportsAstJit)
    assert(!GpuBoundReference(0, ArrayType(IntegerType), nullable = true)(
      AttributeReference("a", ArrayType(IntegerType))().exprId, "a").selfSupportsAstJit)
    assert(!GpuLiteral(null, BinaryType).selfSupportsAstJit)
    assert(GpuLiteral(null, StringType).selfSupportsAstJit)
    assert(GpuLiteral(null, DecimalType(10, 2)).selfSupportsAstJit)

    // Legacy selfConvertsToAst is capped at DECIMAL64 while AST JIT also supports DECIMAL128.
    val maxLegacyDecType = DecimalType(Decimal.MAX_LONG_DIGITS, 2)
    val minDec128Type = DecimalType(Decimal.MAX_LONG_DIGITS + 1, 2)
    assert(GpuLiteral(null, maxLegacyDecType).selfConvertsToAst)
    assert(GpuLiteral(Decimal(12345L, Decimal.MAX_LONG_DIGITS, 2), maxLegacyDecType)
      .selfConvertsToAst)
    assert(GpuLiteral(null, maxLegacyDecType).selfSupportsAstJit)
    assert(!GpuLiteral(null, minDec128Type).selfConvertsToAst)
    assert(!GpuLiteral(Decimal(BigDecimal("123.45"), Decimal.MAX_LONG_DIGITS + 1, 2),
      minDec128Type).selfConvertsToAst)
    assert(GpuLiteral(null, minDec128Type).selfSupportsAstJit)

    // Execute literal AST JIT trees via AstJitProgram.computeTable and verify types, scales,
    // values, and nulls across String, DECIMAL32/64/128, Date, and Timestamp.
    val dec32Type = DecimalType(9, 2)
    val dec64Type = DecimalType(18, 3)
    val dec128Type = DecimalType(25, 2)
    val dec128Expected = new java.math.BigDecimal("123456789012345678901.23")
    val mismatchedDec32 = Decimal(1)
    val mismatchedDec128 = Decimal(1)
    val literalExprs = Seq(
      GpuLiteral(null, StringType),
      GpuLiteral(UTF8String.fromString("hello"), StringType),
      GpuLiteral(null, dec32Type),
      GpuLiteral(Decimal(12345, 9, 2), dec32Type),
      GpuLiteral(mismatchedDec32, dec32Type),
      GpuLiteral(null, dec64Type),
      GpuLiteral(Decimal(123456789012L, 18, 3), dec64Type),
      GpuLiteral(null, dec128Type),
      GpuLiteral(Decimal(BigDecimal(dec128Expected), 25, 2), dec128Type),
      GpuLiteral(mismatchedDec128, dec128Type),
      GpuLiteral(null, DateType),
      GpuLiteral(null, TimestampType))
    withResource(gpuTable(
        ColumnVector.fromBoxedInts(1, 2), ColumnVector.fromBoxedInts(3, 4))) { input =>
      withResource(literalExprs.safeMap(_.convertToAst(Int.MaxValue).compileJit())) { compiled =>
        withResource(AstJitProgram.compile(input, compiled: _*)) { program =>
          withResource(program.computeTable(input)) { result =>
            def checkAllNull(colIdx: Int, expectedType: DType): Unit = {
              val cv = result.getColumn(colIdx)
              assertResult(expectedType)(cv.getType)
              withResource(cv.copyToHost()) { h =>
                assertResult(2L)(h.getRowCount)
                assert(h.isNull(0) && h.isNull(1))
              }
            }
            checkAllNull(0, DType.STRING)
            assertResult(DType.STRING)(result.getColumn(1).getType)
            withResource(result.getColumn(1).copyToHost()) { h =>
              assertResult(Seq("hello", "hello"))(Seq(h.getJavaString(0), h.getJavaString(1)))
            }
            checkAllNull(2, DType.create(DType.DTypeEnum.DECIMAL32, -2))
            assertResult(DType.create(DType.DTypeEnum.DECIMAL32, -2))(result.getColumn(3).getType)
            withResource(result.getColumn(3).copyToHost()) { h =>
              assertResult(Seq(12345, 12345))(Seq(h.getInt(0), h.getInt(1)))
            }
            assertResult(DType.create(DType.DTypeEnum.DECIMAL32, -2))(result.getColumn(4).getType)
            withResource(result.getColumn(4).copyToHost()) { h =>
              assertResult(Seq(100, 100))(Seq(h.getInt(0), h.getInt(1)))
            }
            checkAllNull(5, DType.create(DType.DTypeEnum.DECIMAL64, -3))
            assertResult(DType.create(DType.DTypeEnum.DECIMAL64, -3))(result.getColumn(6).getType)
            withResource(result.getColumn(6).copyToHost()) { h =>
              assertResult(Seq(123456789012L, 123456789012L))(Seq(h.getLong(0), h.getLong(1)))
            }
            checkAllNull(7, DType.create(DType.DTypeEnum.DECIMAL128, -2))
            assertResult(DType.create(DType.DTypeEnum.DECIMAL128, -2))(result.getColumn(8).getType)
            withResource(result.getColumn(8).copyToHost()) { h =>
              assertResult(Seq(dec128Expected, dec128Expected))(
                Seq(h.getBigDecimal(0), h.getBigDecimal(1)))
            }
            assertResult(DType.create(DType.DTypeEnum.DECIMAL128, -2))(result.getColumn(9).getType)
            withResource(result.getColumn(9).copyToHost()) { h =>
              val onePointZero = new java.math.BigDecimal("1.00")
              assertResult(Seq(onePointZero, onePointZero))(
                Seq(h.getBigDecimal(0), h.getBigDecimal(1)))
            }
            checkAllNull(10, DType.TIMESTAMP_DAYS)
            checkAllNull(11, DType.TIMESTAMP_MICROSECONDS)
          }
        }
      }
    }
    // Normalization must operate on a copy and reject rounding or precision overflow.
    assertResult(0)(mismatchedDec32.scale)
    assertResult(1L)(mismatchedDec32.toUnscaledLong)
    assertResult(0)(mismatchedDec128.scale)
    assertResult(1L)(mismatchedDec128.toUnscaledLong)
    intercept[IllegalArgumentException] {
      GpuLiteral(Decimal(123, 3, 2), DecimalType(9, 1)).convertToAst(Int.MaxValue)
    }
    intercept[IllegalArgumentException] {
      GpuLiteral(Decimal(12345678, 8, 0), DecimalType(9, 2)).convertToAst(Int.MaxValue)
    }

    // Transparent wrappers pass through AST JIT without triggering compilation on their own.
    withResource(gpuTable(
        ColumnVector.fromBoxedInts(1, null, -5),
        ColumnVector.fromBoxedInts(0, 0, 0))) { input =>
      val intRef = boundRef(0, IntegerType)
      assert(!GpuAstJitExpression.canUseAstJit(GpuKnownNotNull(intRef)))
      assert(!GpuAstJitExpression.canUseAstJit(GpuUnaryPositive(intRef)))
      assert(!GpuAstJitExpression.canUseAstJit(GpuAlias(intRef, "inner")()))
      assert(!GpuAlias(BoundReference(0, IntegerType, nullable = true), "non_gpu")()
        .supportsAstJit)

      val wrapped = GpuKnownNotNull(GpuUnaryPositive(GpuAlias(
        GpuAdd(GpuAlias(intRef, "inner_ref")(), GpuLiteral(2, IntegerType), failOnError = false)(),
        "inner_add")()))
      assert(GpuAstJitExpression.canUseAstJit(wrapped))
      assert(GpuAstJitExpression.extractTopLevel(
        wrapOutputs(Seq(alias(wrapped, "wrapped_out"))).head).isDefined)
      assertResult(Seq(longs(3L, null, -3L)))(jitOnly(Seq(wrapped), input))
    }

    val normalizedDoubleValues: Seq[java.lang.Double] = Seq(
      java.lang.Double.valueOf(1.5),
      null,
      java.lang.Double.valueOf(-2.25),
      java.lang.Double.valueOf(Double.NaN),
      java.lang.Double.valueOf(Double.PositiveInfinity),
      java.lang.Double.valueOf(Double.NegativeInfinity),
      java.lang.Double.valueOf(0.0),
      java.lang.Double.valueOf(Double.MaxValue),
      java.lang.Double.valueOf(-Double.MaxValue),
      java.lang.Double.valueOf(Double.MinPositiveValue),
      java.lang.Double.valueOf(-Double.MinPositiveValue))
    withResource(ColumnVector.fromBoxedDoubles(normalizedDoubleValues: _*)) { doubleCol =>
      withResource(new Table(doubleCol)) { input =>
        val doubleRef = boundRef(0, DoubleType)
        val normalizedDouble = GpuKnownFloatingPointNormalized(doubleRef)
        val triggerOverNorm = TestAstJitUnaryOp(normalizedDouble, DoubleType)
        assert(normalizedDouble.supportsAstJit)
        assert(!GpuAstJitExpression.canUseAstJit(normalizedDouble))
        assert(GpuAstJitExpression.canUseAstJit(triggerOverNorm))
        assert(GpuAstJitExpression.extractTopLevel(
          wrapOutputs(Seq(alias(triggerOverNorm, "norm_out"))).head).isDefined)
        val expectedBits = normalizedDoubleValues.map { v =>
          if (v == null) None else Some(java.lang.Double.doubleToRawLongBits(v))
        }
        withResource(GpuAstJitExpression(normalizedDouble)) { root =>
          withResource(root.getJitProgram(Seq(root), input).computeTable(input)) { result =>
            assertResult(DType.FLOAT64)(result.getColumn(0).getType)
            withResource(result.getColumn(0).copyToHost()) { h =>
              val actualBits = (0 until h.getRowCount.toInt).map { row =>
                if (h.isNull(row)) {
                  None
                } else {
                  Some(java.lang.Double.doubleToRawLongBits(h.getDouble(row)))
                }
              }
              assertResult(expectedBits)(actualBits)
            }
          }
        }
      }
    }
  }

  test("AST JIT planner allows StringType outputs and guards AttributeReference inputs") {
    val strAttr = reference(0, StringType)
    val binAttr = reference(1, BinaryType)
    val arrAttr = reference(2, ArrayType(IntegerType))
    val intAttr = reference(3, IntegerType)

    // StringType output gate through canUseAstJit, wrapOutputs, and multi-tier planning.
    val strOp = TestAstJitUnaryOp(strAttr, StringType)
    assert(GpuAstJitExpression.canUseAstJit(strOp))
    val wrappedStr = wrapOutputs(Seq(alias(strOp, "str_out")))
    assert(GpuAstJitExpression.extractTopLevel(wrappedStr.head).exists(_.child == strOp))

    val regularStr = GpuGreatest(Seq(strAttr, GpuLiteral(UTF8String.fromString("a"), StringType)))
    val strRegion = TestAstJitUnaryOp(GpuKnownNotNull(regularStr), StringType)
    val tieredStr = bindProject(Seq(alias(strRegion, "str_region")), Seq(strAttr), projectConf())
    assertResult(2)(tieredStr.exprTiers.size)
    assert(collectExpressions[GpuGreatest](tieredStr.exprTiers.head).nonEmpty)
    assert(GpuAstJitExpression.extractTopLevel(tieredStr.exprTiers.last.head)
      .exists(_.child.find(_.isInstanceOf[GpuKnownNotNull]).isDefined))

    // Inner GpuAlias over an unbound AttributeReference stays AST-JIT-eligible during planning.
    val unboundAliasedAttr = GpuAlias(intAttr, "inner_attr")()
    val unboundAliasedAdd = GpuAdd(
      unboundAliasedAttr, GpuLiteral(2, IntegerType), failOnError = false)()
    assert(unboundAliasedAttr.supportsAstJit)
    assert(!GpuAstJitExpression.canUseAstJit(unboundAliasedAttr))
    assert(GpuAstJitExpression.canUseAstJit(unboundAliasedAdd))
    assert(GpuAstJitExpression.extractTopLevel(
      wrapOutputs(Seq(alias(unboundAliasedAdd, "aliased_out"))).head).isDefined)
    for (tiered <- Seq(true, false)) {
      val bound = bindProject(
        Seq(alias(unboundAliasedAdd, "aliased_out")), Seq(intAttr), projectConf(tiered = tiered))
      assertResult(1)(bound.exprTiers.size)
      assertResult(1)(collectExpressions[GpuAstJitExpression](bound.exprTiers.head).size)
    }
    val nonGpuChildAlias = GpuAdd(
      GpuAlias(BoundReference(0, IntegerType, nullable = true), "non_gpu")(),
      GpuLiteral(2, IntegerType), failOnError = false)()
    assert(!nonGpuChildAlias.supportsAstJit)
    assert(!GpuAstJitExpression.canUseAstJit(nonGpuChildAlias))
    assert(GpuAstJitExpression.extractTopLevel(
      wrapOutputs(Seq(alias(nonGpuChildAlias, "non_gpu_out"))).head).isEmpty)

    // Unsupported output type is rejected even with a supported AttributeReference child.
    val binaryOut = TestAstJitUnaryOp(strAttr, BinaryType)
    assert(!GpuAstJitExpression.canUseAstJit(binaryOut))
    assert(GpuAstJitExpression.extractTopLevel(
      wrapOutputs(Seq(alias(binaryOut, "bin_out"))).head).isEmpty)
    assert(collectExpressions[GpuAstJitExpression](
      bindProject(Seq(alias(binaryOut, "bin_out")), Seq(strAttr), projectConf())
        .exprTiers.flatten).isEmpty)

    // Unsupported AttributeReference children are rejected even with a supported output type.
    val overBinary = TestAstJitUnaryOp(binAttr, StringType)
    val overArray = TestAstJitUnaryOp(arrAttr, IntegerType)
    val overAliasedBinary = TestAstJitUnaryOp(GpuAlias(binAttr, "bin_alias")(), StringType)
    assert(!overBinary.supportsAstJit)
    assert(!GpuAstJitExpression.canUseAstJit(overBinary))
    assert(GpuAstJitExpression.extractTopLevel(
      wrapOutputs(Seq(alias(overBinary, "bin_in"))).head).isEmpty)
    assert(!overArray.supportsAstJit)
    assert(!GpuAstJitExpression.canUseAstJit(overArray))
    assert(GpuAstJitExpression.extractTopLevel(
      wrapOutputs(Seq(alias(overArray, "arr_in"))).head).isEmpty)
    assert(!overAliasedBinary.supportsAstJit)
    assert(!GpuAstJitExpression.canUseAstJit(overAliasedBinary))
    assert(GpuAstJitExpression.extractTopLevel(
      wrapOutputs(Seq(alias(overAliasedBinary, "bin_alias_in"))).head).isEmpty)
  }
}

private case class TestAstJitUnaryOp(
    child: Expression,
    dataType: DataType) extends GpuUnevaluableUnaryExpression {
  override def nullable: Boolean = child.nullable
  override def selfSupportsAstJit: Boolean = true
  override def selfIsAstJitOperator: Boolean = true
}
