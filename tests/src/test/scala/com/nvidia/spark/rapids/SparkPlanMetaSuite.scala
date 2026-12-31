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

import com.nvidia.spark.rapids.shims.ShimSparkPlan

import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Add, Alias, Attribute, BinaryArithmetic, GreaterThan, Literal, Multiply, Subtract}
import org.apache.spark.sql.catalyst.plans.logical.{LocalRelation, Range}
import org.apache.spark.sql.catalyst.plans.physical.{IdentityBroadcastMode, SinglePartition}
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.execution.{FilterExec, LocalLimitExec, ProjectExec, RangeExec, SparkPlan}
import org.apache.spark.sql.execution.exchange.{BroadcastExchangeExec, REPARTITION_BY_NUM, ShuffleExchangeExec}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.GpuBroadcastExchangeExec
import org.apache.spark.sql.vectorized.ColumnarBatch

class SparkPlanMetaSuite extends SparkQueryCompareTestSuite {
  test("mandatory CPU reasons survive retagging and merge with optional reasons") {
    Seq(false, true).foreach { allowOptional =>
      val child = RangeExec(Range(0L, 10L, 1L, Some(1)))
      val root = ProjectExec(child.output, child)
      val conf = new RapidsConf(Map(
        RapidsConf.ALLOW_DISABLE_ENTIRE_PLAN.key -> allowOptional.toString))
      val meta = GpuOverrides.wrapAndTagPlan(root, conf)
      meta.entirePlanMustRunOnCpu("first")
      child.unsetTagValue(RapidsMeta.requiredCpuPlanTag)
      meta.entirePlanMustRunOnCpu("first")
      assert(child.getTagValue(RapidsMeta.requiredCpuPlanTag).contains(Set("first")))
      meta.childPlans.head.entirePlanMustRunOnCpu("second")
      assert(root.getTagValue(RapidsMeta.requiredCpuPlanTag).contains(Set("first", "second")))
      assert(child.getTagValue(RapidsMeta.requiredCpuPlanTag).contains(Set("first", "second")))
      // A fresh ancestor has no tag. A new reason on the child must still be reported.
      root.unsetTagValue(RapidsMeta.requiredCpuPlanTag)
      child.setTagValue(RapidsMeta.requiredCpuPlanTag, Set("first", "second", "child-only"))
      meta.entirePlanWillNotWork("optional")
      val expected = Set("first", "second", "child-only") ++
        (if (allowOptional) Set("optional") else Set.empty[String])
      assert(meta.getReasonsNotToReplaceEntirePlan == expected)
    }
  }

  test("row isolation respects disabled and previously tagged projections above a shuffle") {
    Seq("disabled", "tagged", "enabled").foreach { mode =>
      val input = RangeExec(Range(0L, 10L, 1L, Some(1)))
      val consumer = ProjectExec(input.output, input)
      val exchange = ShuffleExchangeExec(SinglePartition, consumer, REPARTITION_BY_NUM)
      val project = ProjectExec(exchange.output, exchange)
      if (mode == "tagged") {
        project.setTagValue(RapidsMeta.gpuSupportedTag, Set("earlier stage"))
      }
      val conf = new RapidsConf(Map("spark.cudf.sql.exec.ProjectExec" ->
        (mode != "disabled").toString))
      val meta = GpuOverrides.wrapPlan(project, conf, None)
      meta.childPlans.head.childPlans.head.requireRowEvaluation("row evaluation")
      meta.tagForGpu()

      assert(meta.getReasonsNotToReplaceEntirePlan.isEmpty)
      assert(!meta.childPlans.head.canThisBeReplaced)
      assert(meta.canThisBeReplaced == (mode == "enabled"))
      assert(project.getTagValue(RapidsMeta.gpuSupportedTag)
        .exists(_.contains("row evaluation")) == (mode != "enabled"))
    }
  }

  test("local limit read-ahead depends on both range partition size and batch size") {
    def check(rows: Long, batchBytes: Int, expectGpu: Boolean): Unit = {
      val range = RangeExec(Range(0L, rows, 1L, Some(4)))
      val filter = FilterExec(GreaterThan(range.output.head, Literal(0L)), range)
      val project = ProjectExec(filter.output, filter)
      val conf = new RapidsConf(Map(RapidsConf.GPU_BATCH_SIZE_BYTES.key -> batchBytes.toString))
      val meta = GpuOverrides.wrapPlan(LocalLimitExec(2, project), conf, None)
      val consumer = meta.childPlans.head
      consumer.requireRowEvaluation("row evaluation")
      meta.tagForGpu()

      val input = consumer.childPlans.head
      assert(!consumer.canThisBeReplaced)
      assert(input.canThisBeReplaced == expectGpu)
      assert(input.childPlans.head.canThisBeReplaced == expectGpu)
    }
    // For LIMIT 2, eight longs must fit in both the first partition and the batch.
    check(32L, 64, expectGpu = false)
    check(31L, 64, expectGpu = true)
    check(32L, 63, expectGpu = true)
  }

  test("resuming GPU arithmetic requires both the expression and the session to be non-ANSI") {
    def withAnsi[T](enabled: Boolean)(body: => T): T = {
      val conf = new SQLConf()
      conf.setConfString("spark.sql.ansi.enabled", enabled.toString)
      SQLConf.withExistingConf(conf)(body)
    }

    for {
      expressionAnsi <- Seq(false, true)
      sessionAnsi <- Seq(false, true)
    } {
      val input = RangeExec(Range(0L, 10L, 1L, Some(1)))
      val id = input.output.head
      val one = Literal(1L)
      val expressions = withAnsi(expressionAnsi) {
        Seq[BinaryArithmetic](Add(id, one), Subtract(id, one), Multiply(id, one))
      }
      withAnsi(sessionAnsi) {
        expressions.foreach { expr =>
          val consumer = ProjectExec(input.output, input)
          val exchange = ShuffleExchangeExec(SinglePartition, consumer, REPARTITION_BY_NUM)
          val project = ProjectExec(Seq(Alias(expr, "v")()), exchange)
          val meta = GpuOverrides.wrapPlan(project, new RapidsConf(Map.empty[String, String]), None)
          meta.childPlans.head.childPlans.head.requireRowEvaluation("row evaluation")
          meta.tagForGpu()
          assert(!meta.childPlans.head.canThisBeReplaced)
          assert(meta.canThisBeReplaced == (!sessionAnsi && !expressionAnsi),
            s"$expr, expression ANSI=$expressionAnsi, session ANSI=$sessionAnsi")
        }
      }
    }
  }

  test("unsupported row input leaves no partial isolation tags") {
    val input = LocalLimitExec(2, RangeExec(Range(0L, 10L, 1L, Some(1))))
    val consumer = ProjectExec(input.output, input)
    val root = ProjectExec(consumer.output, consumer)
    val meta = GpuOverrides.wrapPlan(root, new RapidsConf(Map.empty[String, String]), None)
    meta.childPlans.head.requireRowEvaluation("row evaluation")
    meta.tagForGpu()

    assert(meta.getReasonsNotToReplaceEntirePlan.contains("row evaluation"))
    root.foreach { node =>
      assert(!node.getTagValue(RapidsMeta.gpuSupportedTag).exists(_.contains("row evaluation")))
    }
  }

  test("AQE exchange conversion preserves all tags") {
    val child = RangeExec(Range(0L, 10L, 1L, Some(1)))
    val exchanges = Seq(
      BroadcastExchangeExec(IdentityBroadcastMode, child),
      ShuffleExchangeExec(SinglePartition, child))
    val opaqueTag = TreeNodeTag[String]("test.opaque.exchange.tag")
    val logical = LocalRelation()
    val conf = new RapidsConf(Map.empty[String, String])

    exchanges.foreach { cpu =>
      cpu.setTagValue(opaqueTag, "carried-value")
      cpu.setTagValue(GpuTransitionOverrides.aqeQueryStageExchange, true)
      cpu.setLogicalLink(logical)
      val meta = GpuOverrides.wrapPlan(cpu, conf, None)
      meta.tagForGpu()
      assert(meta.canThisBeReplaced)
      val converted = meta.convertIfNeeded()

      cpu match {
        case _: BroadcastExchangeExec => assert(converted.isInstanceOf[GpuBroadcastExchangeExec])
        case _: ShuffleExchangeExec => assert(converted.isInstanceOf[GpuShuffleExchangeExec])
      }
      assert(converted.getTagValue(opaqueTag).contains("carried-value"))
      assert(converted.getTagValue(GpuTransitionOverrides.aqeQueryStageExchange).contains(true))
      assert(converted.getTagValue(SparkPlan.LOGICAL_PLAN_TAG).exists(_ eq logical))
      assert(converted.children.head.getTagValue(SparkPlan.LOGICAL_PLAN_INHERITED_TAG)
        .exists(_ eq logical))
    }
  }

  test("GPU conversion preserves opaque SparkPlan tags and direct logical plan tag") {
    case class CpuExec() extends ShimSparkPlan {
      override protected def doExecute(): RDD[InternalRow] =
        throw new IllegalStateException("should not be called")
      override def output: Seq[Attribute] = Nil
      override def children: Seq[SparkPlan] = Nil
    }
    case class TestGpuExec() extends ShimSparkPlan with GpuExec {
      override protected def doExecute(): RDD[InternalRow] =
        throw new IllegalStateException("should not be called")
      override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] =
        throw new IllegalStateException("should not be called")
      override def output: Seq[Attribute] = Nil
      override def children: Seq[SparkPlan] = Nil
    }
    class TestMeta(plan: CpuExec, conf: RapidsConf, gpu: TestGpuExec)
        extends SparkPlanMeta[CpuExec](
          plan, conf, None, new NoRuleDataFromReplacementRule) {
      override val childPlans: Seq[SparkPlanMeta[SparkPlan]] = Nil
      override val childExprs: Seq[BaseExprMeta[_]] = Nil
      override val childScans: Seq[ScanMeta[_]] = Nil
      override val childParts: Seq[PartMeta[_]] = Nil
      override def convertToGpu(): GpuExec = gpu
    }
    val opaqueTag = TreeNodeTag[String]("test.opaque.spark.plan.tag")
    val logical = LocalRelation()
    val cpu = CpuExec()
    cpu.setTagValue(opaqueTag, "carried-value")
    cpu.setLogicalLink(logical)
    val gpu = TestGpuExec()
    val meta = new TestMeta(cpu, new RapidsConf(Map.empty[String, String]), gpu)

    meta.tagForGpu()
    assert(meta.canThisBeReplaced)
    val converted = meta.convertIfNeeded()

    assert(converted eq gpu)
    assert(converted.getTagValue(opaqueTag).contains("carried-value"))
    assert(converted.getTagValue(SparkPlan.LOGICAL_PLAN_TAG).exists(_ eq logical))

    // Custom tags are added after the CPU tags, and may deliberately override a copied value.
    val customTag = TreeNodeTag[String]("test.custom.gpu.tag")
    val customGpu = TestGpuExec()
    val customMeta = new TestMeta(cpu, new RapidsConf(Map.empty[String, String]), customGpu) {
      override protected def tagConvertedPlan(converted: GpuExec): Unit = {
        assert(converted.getTagValue(opaqueTag).contains("carried-value"))
        assert(converted.getTagValue(SparkPlan.LOGICAL_PLAN_TAG).exists(_ eq logical))
        converted.setTagValue(opaqueTag, "custom-value")
        converted.setTagValue(customTag, "gpu-only-value")
      }
    }
    customMeta.tagForGpu()
    val customConverted = customMeta.convertIfNeeded()
    assert(customConverted eq customGpu)
    assert(customConverted.getTagValue(opaqueTag).contains("custom-value"))
    assert(customConverted.getTagValue(customTag).contains("gpu-only-value"))
    assert(customConverted.getTagValue(SparkPlan.LOGICAL_PLAN_TAG).exists(_ eq logical))
    assert(cpu.getTagValue(opaqueTag).contains("carried-value"))
    assert(cpu.getTagValue(customTag).isEmpty)

    // A conversion can return an existing child. Its tags must retain their original meaning.
    val sourceOnlyTag = TreeNodeTag[String]("test.source.only.tag")
    cpu.setTagValue(sourceOnlyTag, "source-only-value")
    val existingGpu = TestGpuExec()
    val existingLogical = LocalRelation()
    existingGpu.setTagValue(opaqueTag, "existing-value")
    existingGpu.setLogicalLink(existingLogical)
    val existingMeta = new TestMeta(cpu, new RapidsConf(Map.empty[String, String]), existingGpu)
    existingMeta.tagForGpu()
    val existingConverted = existingMeta.convertIfNeeded()
    assert(existingConverted eq existingGpu)
    assert(existingConverted.getTagValue(opaqueTag).contains("existing-value"))
    assert(existingConverted.getTagValue(sourceOnlyTag).isEmpty)
    assert(existingConverted.getTagValue(SparkPlan.LOGICAL_PLAN_TAG).exists(_ eq existingLogical))
  }
}
