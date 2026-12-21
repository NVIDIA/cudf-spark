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

import java.sql.Timestamp

import ai.rapids.cudf.{ColumnVector => CudfColumnVector, DType, HostColumnVector, NullPolicy, Rmm}
import org.apache.spark

import org.apache.spark.SparkConf
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.AnalysisException
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, Attribute, AttributeReference,
  BindReferences, Expression, ExprId, Literal}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateMode, Complete, Final, Partial, PartialMerge, Sum}
import org.apache.spark.sql.execution.{LeafExecNode, SparkPlan, WholeStageCodegenExec}
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanExec, BroadcastQueryStageExec, QueryStageExec, ShuffleQueryStageExec}
import org.apache.spark.sql.execution.aggregate.{HashAggregateExec, ObjectHashAggregateExec, SortAggregateExec}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
import org.apache.spark.sql.rapids.aggregate.{CudfAggregate, CudfCollectList, CudfMergeLists,
  CudfMergeM2, GpuAggregateExpression, GpuAggregateFunction, GpuCheckOverflowAfterSum}
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims._
import org.apache.spark.sql.types.{ArrayType, BooleanType, DataType, DataTypes, Decimal,
  DecimalType, IntegerType, LongType, MapType, StringType}

class HashAggregatesSuite extends SparkQueryCompareTestSuite {
  test("merge M2 reduction result") {
    import Arm.withResource

    val structType = new HostColumnVector.StructType(false,
      new HostColumnVector.BasicType(false, DType.FLOAT64),
      new HostColumnVector.BasicType(false, DType.FLOAT64),
      new HostColumnVector.BasicType(false, DType.FLOAT64))
    def partial(n: Double, mean: Double, m2: Double): HostColumnVector.StructData =
      new HostColumnVector.StructData(Double.box(n), Double.box(mean), Double.box(m2))

    val merged = withResource(CudfColumnVector.fromStructs(structType,
      partial(2.0, 3.0, 2.0), partial(2.0, 5.0, 2.0))) { input =>
      new CudfMergeM2().reductionAggregate(input)
    }
    withResource(merged) { _ =>
      withResource(CudfColumnVector.fromScalar(merged, 1)) { result =>
        withResource(result.copyToHost()) { host =>
          for ((expected, index) <- Seq(4.0, 4.0, 8.0).zipWithIndex) {
            withResource(host.getChildColumnView(index)) { child =>
              assert(child.getDouble(0) == expected)
            }
          }
        }
      }
    }
  }

  test("collect_list and merge_lists empty and all-null reductions") {
    import Arm.withResource

    // A previous suite in a persistent worker may have shut down RMM's tracking adaptor.
    withGpuSparkSession(_ => ())
    val allocatedBefore = Rmm.getTotalBytesAllocated

    def assertListScalar(scalar: ai.rapids.cudf.Scalar,
        expectedRows: Long, expectedNulls: Long): Unit = {
      withResource(scalar) { _ =>
        withResource(scalar.getListAsColumnView) { view =>
          assert(scalar.isValid)
          assert(view.getRowCount == expectedRows)
          assert(view.getNullCount == expectedNulls)
        }
      }
    }

    val intElementType = new HostColumnVector.BasicType(true, DType.INT32)
    val intListType = new HostColumnVector.ListType(true, intElementType)
    val mapStructType = new HostColumnVector.StructType(false,
      new HostColumnVector.BasicType(false, DType.STRING),
      new HostColumnVector.BasicType(true, DType.INT64))
    val mapType = new HostColumnVector.ListType(true, mapStructType)
    val mapListType = new HostColumnVector.ListType(true, mapType)

    // Empty input produces a valid empty list scalar for either null policy.
    Seq(NullPolicy.EXCLUDE, NullPolicy.INCLUDE).foreach { nullPolicy =>
      withResource(CudfColumnVector.empty(intElementType)) { col =>
        val scalar = new CudfCollectList(ArrayType(IntegerType), nullPolicy)
          .reductionAggregate(col)
        assertListScalar(scalar, 0L, 0L)
      }
    }

    // EXCLUDE drops the all-null rows into an empty list; INCLUDE keeps them as nulls.
    withResource(CudfColumnVector.fromBoxedInts(null, null, null)) { col =>
      val excluded = new CudfCollectList(ArrayType(IntegerType), NullPolicy.EXCLUDE)
        .reductionAggregate(col)
      assertListScalar(excluded, 0L, 0L)
      val included = new CudfCollectList(ArrayType(IntegerType), NullPolicy.INCLUDE)
        .reductionAggregate(col)
      assertListScalar(included, 3L, 3L)
    }

    // MAP is list<struct<key, value>> in cuDF; empty and all-null maps collect to [].
    withResource(CudfColumnVector.empty(mapType)) { col =>
      val scalar = new CudfCollectList(ArrayType(MapType(StringType, LongType)),
        NullPolicy.EXCLUDE).reductionAggregate(col)
      assertListScalar(scalar, 0L, 0L)
    }
    withResource(CudfColumnVector.fromLists(mapType, null, null)) { col =>
      val scalar = new CudfCollectList(ArrayType(MapType(StringType, LongType)),
        NullPolicy.EXCLUDE).reductionAggregate(col)
      assertListScalar(scalar, 0L, 0L)
    }

    // merge_lists on an empty buffer reduces the empty child column to [].
    withResource(CudfColumnVector.empty(intListType)) { col =>
      val scalar = new CudfMergeLists(ArrayType(IntegerType)).reductionAggregate(col)
      assertListScalar(scalar, 0L, 0L)
    }
    withResource(CudfColumnVector.empty(mapListType)) { col =>
      val scalar = new CudfMergeLists(ArrayType(MapType(StringType, LongType)))
        .reductionAggregate(col)
      assertListScalar(scalar, 0L, 0L)
    }

    assert(Rmm.getTotalBytesAllocated == allocatedBefore)
  }

  test("decimal sum overflow check keeps empty, null, and ANSI behavior") {
    import Arm.withResource

    // A previous suite in a persistent worker may have shut down RMM's tracking adaptor.
    withGpuSparkSession(_ => ())
    val inputType = DecimalType(16, 0)
    val decimalType = DecimalType(15, 0)
    val maxValue = 999999999999999L
    val overflowValue = 1234567890123456L
    val data = GpuBoundReference(0, inputType, nullable = true)(ExprId(0), "sum")
    val isEmpty = GpuBoundReference(1, BooleanType, nullable = false)(ExprId(1), "isEmpty")
    val allocatedBefore = Rmm.getTotalBytesAllocated
    val cachedNullsBefore = GpuExpressionsUtils.cachedNullVectors.get.size()

    def cpuValue(value: java.lang.Long, empty: Boolean, nullOnOverflow: Boolean): Any = {
      val decimal = Option(value).map(v => Decimal(v.longValue())).orNull
      val conf = new SQLConf
      conf.setConf(SQLConf.ANSI_ENABLED, !nullOnOverflow)
      SQLConf.withExistingConf(conf) {
        // Let Spark supply its version-specific overflow expression and query context.
        val sum = Sum(Literal.create(null, DecimalType(5, 0)))
        assert(sum.dataType == decimalType)
        BindReferences.bindReference(sum.evaluateExpression, sum.aggBufferAttributes)
          .eval(InternalRow(decimal, empty))
      }
    }

    def withBatch(values: Seq[java.lang.Long], empty: Seq[Boolean],
        sumType: DecimalType = inputType)(
        f: org.apache.spark.sql.vectorized.ColumnarBatch => Unit): Unit = {
      // decimalFromBoxedLongs takes unscaled values and the cudf raw scale,
      // which is the negation of the Spark DecimalType scale (scale 0 -> 0).
      val sumValues =
        CudfColumnVector.decimalFromBoxedLongs(-sumType.scale, values: _*)
      withResource(sumValues) { _ =>
        withResource(CudfColumnVector.fromBooleans(empty: _*)) { emptyColumn =>
          withResource(new org.apache.spark.sql.vectorized.ColumnarBatch(Array(
              GpuColumnVector.from(sumValues.incRefCount(), sumType),
              GpuColumnVector.from(emptyColumn.incRefCount(), BooleanType)),
              values.size)) { batch =>
            f(batch)
          }
        }
      }
    }

    def checkRows(values: Seq[java.lang.Long], empty: Seq[Boolean],
        nullOnOverflow: Boolean, expected: Seq[Option[Long]]): Unit = {
      // Evaluate Spark's original post-SUM expression before the GPU equivalent.
      val cpu = values.zip(empty).map { case (value, isEmptyRow) =>
        Option(cpuValue(value, isEmptyRow, nullOnOverflow))
          .map(_.asInstanceOf[Decimal].toUnscaledLong)
      }
      assert(cpu == expected)
      withBatch(values, empty) { batch =>
        withResource(GpuCheckOverflowAfterSum(data, isEmpty, decimalType, nullOnOverflow)
            .columnarEval(batch)) { result =>
          withResource(result.copyToHost()) { host =>
            val gpu = values.indices.map { index =>
              if (host.isNullAt(index)) None else Some(host.getLong(index))
            }
            assert(gpu == cpu)
          }
        }
      }
    }

    checkRows(Seq[java.lang.Long](maxValue, overflowValue, null, 42L, null),
      Seq(false, false, false, true, true), nullOnOverflow = true,
      Seq(Some(maxValue), None, None, None, None))
    checkRows(Seq[java.lang.Long](maxValue, 42L, null),
      Seq(false, true, true), nullOnOverflow = false, Seq(Some(maxValue), None, None))

    val cpuOverflow = intercept[ArithmeticException] {
      cpuValue(overflowValue, empty = false, nullOnOverflow = false)
    }
    withBatch(Seq[java.lang.Long](maxValue, overflowValue, null),
        Seq(false, false, true)) { batch =>
      val gpuOverflow = intercept[ArithmeticException] {
        withResource(GpuCheckOverflowAfterSum(data, isEmpty, decimalType, nullOnOverflow = false)
            .columnarEval(batch)) { _ => () }
      }
      for (error <- Seq(cpuOverflow, gpuOverflow)) {
        assert(error.getMessage.contains(overflowValue.toString))
        assert(error.getMessage.toLowerCase.replace(" ", "").contains("decimal(15,0)"))
      }
    }

    val cpuNullOverflow = intercept[ArithmeticException] {
      cpuValue(null, empty = false, nullOnOverflow = false)
    }
    withBatch(Seq[java.lang.Long](maxValue, null), Seq(false, false)) { batch =>
      val gpuNullOverflow = intercept[ArithmeticException] {
        withResource(GpuCheckOverflowAfterSum(data, isEmpty, decimalType, nullOnOverflow = false)
            .columnarEval(batch)) { _ => () }
      }
      for (error <- Seq(cpuNullOverflow, gpuNullOverflow)) {
        assert(error.getMessage.toLowerCase.contains("overflow in sum of decimals"))
      }
    }

    // nullOnEmpty = false produces the intermediate (sum, isEmpty) buffer
    // representation used by postUpdate/postMerge: empty partials must stay
    // (0, true) — never (null, true) — so a downstream CPU merge cannot see a
    // null sum, while a defensive (null, true) input normalizes to (0, true)
    // and (null, false) still signals overflow.
    def checkGpuRows(values: Seq[java.lang.Long], empty: Seq[Boolean],
        nullOnOverflow: Boolean, nullOnEmpty: Boolean,
        expected: Seq[Option[Long]]): Unit = {
      withBatch(values, empty) { batch =>
        withResource(GpuCheckOverflowAfterSum(data, isEmpty, decimalType, nullOnOverflow,
            nullOnEmpty = nullOnEmpty).columnarEval(batch)) { result =>
          withResource(result.copyToHost()) { host =>
            val gpu = values.indices.map { index =>
              if (host.isNullAt(index)) None else Some(host.getLong(index))
            }
            assert(gpu == expected, s"gpu=$gpu expected=$expected")
          }
        }
      }
    }

    // Fast path: the sum column has no nulls, so the (0, true) rows pass
    // through unchanged without evaluating isEmpty.
    checkGpuRows(Seq[java.lang.Long](maxValue, 0L), Seq(false, true),
      nullOnOverflow = false, nullOnEmpty = false,
      Seq(Some(maxValue), Some(0L)))

    // Slow path, ANSI off (nullOnOverflow = true): out-of-bounds sums become
    // null, and every isEmpty row — including a defensive (null, true) —
    // becomes a non-null 0.
    checkGpuRows(Seq[java.lang.Long](maxValue, overflowValue, null, 0L, null),
      Seq(false, false, false, true, true),
      nullOnOverflow = true, nullOnEmpty = false,
      Seq(Some(maxValue), None, None, Some(0L), Some(0L)))

    // Slow path, ANSI on (nullOnOverflow = false): (null, true) rows are not
    // overflow and normalize to 0 alongside the genuine (0, true) row.
    checkGpuRows(Seq[java.lang.Long](maxValue, 0L, null),
      Seq(false, true, true),
      nullOnOverflow = false, nullOnEmpty = false,
      Seq(Some(maxValue), Some(0L), Some(0L)))

    // Overflow detection is unchanged with nullOnEmpty = false: an
    // out-of-bounds sum still throws the bounds error and a null sum on a
    // non-empty partial still throws the overflow error.
    withBatch(Seq[java.lang.Long](maxValue, overflowValue, null),
        Seq(false, false, true)) { batch =>
      val gpuOverflow = intercept[ArithmeticException] {
        withResource(GpuCheckOverflowAfterSum(data, isEmpty, decimalType,
            nullOnOverflow = false, nullOnEmpty = false)
            .columnarEval(batch)) { _ => () }
      }
      for (error <- Seq(cpuOverflow, gpuOverflow)) {
        assert(error.getMessage.contains(overflowValue.toString))
        assert(error.getMessage.toLowerCase.replace(" ", "").contains("decimal(15,0)"))
      }
    }

    withBatch(Seq[java.lang.Long](maxValue, null), Seq(false, false)) { batch =>
      val gpuNullOverflow = intercept[ArithmeticException] {
        withResource(GpuCheckOverflowAfterSum(data, isEmpty, decimalType,
            nullOnOverflow = false, nullOnEmpty = false)
            .columnarEval(batch)) { _ => () }
      }
      for (error <- Seq(cpuNullOverflow, gpuNullOverflow)) {
        assert(error.getMessage.toLowerCase.contains("overflow in sum of decimals"))
      }
    }

    // The fast path must not evaluate isEmpty at all: a leaf that throws on
    // columnarEval proves (0, true) rows pass straight through whenever the
    // sum column has no nulls.
    case class ThrowingIsEmpty() extends GpuLeafExpression {
      override def dataType: DataType = BooleanType
      override def nullable: Boolean = false
      override def columnarEval(
          batch: org.apache.spark.sql.vectorized.ColumnarBatch): GpuColumnVector =
        throw new AssertionError("isEmpty must not be evaluated on fast path")
    }
    val throwingIsEmpty = ThrowingIsEmpty()
    withBatch(Seq[java.lang.Long](maxValue, 0L), Seq(false, true)) { batch =>
      withResource(GpuCheckOverflowAfterSum(data, throwingIsEmpty, decimalType,
          nullOnOverflow = false, nullOnEmpty = false).columnarEval(batch)) { result =>
        withResource(result.copyToHost()) { host =>
          val gpu = Seq(0, 1).map { index =>
            if (host.isNullAt(index)) None else Some(host.getLong(index))
          }
          assert(gpu == Seq(Some(maxValue), Some(0L)), s"gpu=$gpu")
        }
      }
    }

    // Non-zero scale: the (null, true) -> 0 normalization must build the
    // zero scalar at the target decimal's own scale — Decimal(0, 15, 2),
    // not a scale-0 literal — so both (0, true) and defensive (null, true)
    // rows yield a non-null unscaled 0 on the slow path.
    val scaledInputType = DecimalType(18, 2)
    val scaledData = GpuBoundReference(0, scaledInputType, nullable = true)(
      ExprId(2), "sumScaled")
    val scaledDecimalType = DecimalType(15, 2)
    withBatch(Seq[java.lang.Long](maxValue, 0L, null), Seq(false, true, true),
        sumType = scaledInputType) { batch =>
      withResource(GpuCheckOverflowAfterSum(scaledData, isEmpty, scaledDecimalType,
          nullOnOverflow = false, nullOnEmpty = false).columnarEval(batch)) { result =>
        withResource(result.copyToHost()) { host =>
          val gpu = Seq(0, 1, 2).map { index =>
            if (host.isNullAt(index)) None else Some(host.getLong(index))
          }
          assert(gpu == Seq(Some(maxValue), Some(0L), Some(0L)), s"gpu=$gpu")
        }
      }
    }
    assert(GpuExpressionsUtils.cachedNullVectors.get.size() == cachedNullsBefore)
    assert(Rmm.getTotalBytesAllocated == allocatedBefore)
  }

  private def floatAggConf: SparkConf = enableCsvConf()
      .set(RapidsConf.ENABLE_FLOAT_AGG.key, "true")

  test("incomplete positional typed aggregate result mapping fails closed") {
    withCpuSparkSession({ spark =>
      val plan = spark.range(10)
        .groupBy((col("id") % 2).alias("key"))
        .agg(collect_set(col("id")).alias("values"))
        .queryExecution.sparkPlan

      val partialAgg = plan.collectFirst {
        case agg: ObjectHashAggregateExec
            if agg.aggregateExpressions.exists(_.mode == Partial) => agg
      }.getOrElse(fail(s"Expected a partial ObjectHashAggregateExec in:\n$plan"))

      // Simulate the inconsistent positional layout from #15808: the typed aggregate still
      // needs its shuffle-facing result type remapped, but that result expression is absent.
      val malformedAgg = partialAgg.copy(
        resultExpressions = partialAgg.resultExpressions.dropRight(1))
      val meta = GpuOverrides.wrapPlan(
        malformedAgg, new RapidsConf(Map.empty[String, String]), None)
      meta.tagForGpu()

      assert(!meta.canThisBeReplaced,
        "An unresolved positional typed aggregate result must prevent GPU conversion")
    }, new SparkConf().set("spark.sql.adaptive.enabled", "false"))
  }

  test("#16925: only aggregates whose output is merged again may emit a key twice") {
    val keys = Some(Seq[Expression](AttributeReference("k", IntegerType)()))
    // (description, aggregate modes, required child distribution, expected eligibility)
    val cases = Seq(
      ("map-side partial", Set[AggregateMode](Partial), None, true),
      ("single-distinct mixed stage before Final",
        Set[AggregateMode](PartialMerge, Partial), None, true),
      ("single-distinct dedup stage", Set[AggregateMode](PartialMerge), keys, false),
      ("pure PartialMerge without a distribution", Set[AggregateMode](PartialMerge), None, false),
      ("post-shuffle partial dedup (#3178)", Set[AggregateMode](Partial), keys, false),
      ("mixed modes after a shuffle", Set[AggregateMode](PartialMerge, Partial), keys, false),
      ("no aggregate functions before a shuffle", Set.empty[AggregateMode], None, false),
      ("no aggregate functions after a shuffle", Set.empty[AggregateMode], keys, false),
      ("final", Set[AggregateMode](Final), keys, false),
      ("complete", Set[AggregateMode](Complete), None, false),
      ("partial with complete", Set[AggregateMode](Partial, Complete), None, false))

    cases.foreach { case (description, modes, distribution, expected) =>
      assert(
        GpuBaseAggregateMeta.allowNonFullyAggregatedOutput(modes, distribution) == expected,
        s"$description: modes=$modes, requiredChildDistribution=$distribution")
    }
  }

  test("#16925: GPU aggregate shortcuts require no child distribution") {
    withCpuSparkSession({ spark =>
      val plan = spark.range(10)
        .groupBy((col("id") % 2).alias("key"))
        .agg(sum(col("id")).alias("total"))
        .queryExecution.sparkPlan

      val partialAgg = plan.collectFirst {
        case agg: HashAggregateExec
            if agg.aggregateExpressions.nonEmpty &&
              agg.aggregateExpressions.forall(_.mode == Partial) => agg
      }.getOrElse(fail(s"Expected a partial HashAggregateExec in:\n$plan"))
      assert(partialAgg.requiredChildDistributionExpressions.isEmpty,
        s"Expected a map-side partial aggregate in:\n$plan")

      // Force single-pass partial sort so allowSinglePassAgg reports canUsePartialSortAgg
      // instead of the size heuristic.
      val rapidsConf = new RapidsConf(Map(
        RapidsConf.FORCE_SINGLE_PASS_PARTIAL_SORT_AGG.key -> "true"))

      def convert(agg: HashAggregateExec): GpuHashAggregateExec = {
        val meta = GpuOverrides.wrapPlan(agg, rapidsConf, None)
        meta.tagForGpu()
        assert(meta.canThisBeReplaced, meta.explain(all = true))
        meta.convertToGpu() match {
          case gpuAgg: GpuHashAggregateExec => gpuAgg
          case other => fail(s"Expected a GpuHashAggregateExec, got:\n$other")
        }
      }

      val mapSide = convert(partialAgg)
      assert(mapSide.allowNonFullyAggregatedOutput)
      assert(mapSide.allowSinglePassAgg)

      // The same Partial aggregate planned after a shuffle on its keys, as in the fused
      // post-shuffle dedup stage of #3178, must emit each key once.
      val groupingAttributes = partialAgg.groupingExpressions.map(_.toAttribute)
      val postShuffle = convert(partialAgg.copy(
        requiredChildDistributionExpressions = Some(groupingAttributes)))
      assert(!postShuffle.allowNonFullyAggregatedOutput)
      assert(postShuffle.forceSinglePassAgg)
      assert(!postShuffle.allowSinglePassAgg)
    }, new SparkConf().set("spark.sql.adaptive.enabled", "false"))
  }

  test("SPARK-55979: GPU aggregate references retain renamed input buffer attributes") {
    val scanAggBufferAttr = AttributeReference("buf", IntegerType, nullable = true)()
    // withName preserves exprId while changing the display name, matching the Spark regression.
    val inputAggBufferAttr = scanAggBufferAttr.withName("renamed_buf")

    // LocalTableScanExec has version-specific constructors; this keeps the test common-shim safe.
    case class TestLeafExec(override val output: Seq[Attribute]) extends LeafExecNode {
      override protected def doExecute(): RDD[InternalRow] =
        throw new UnsupportedOperationException("TestLeafExec does not execute")
    }

    case class MyGpuAggregate() extends GpuAggregateFunction {
      override def children: Seq[Expression] = Nil
      override def nullable: Boolean = true
      override def dataType: DataType = IntegerType
      override def prettyName: String = "test_gpu_agg"
      override val initialValues: Seq[Expression] = Seq(Literal(0))
      override val inputProjection: Seq[Expression] = Nil
      override val updateAggregates: Seq[CudfAggregate] = Nil
      override val mergeAggregates: Seq[CudfAggregate] = Nil
      override val evaluateExpression: Expression = inputAggBufferAttr
      override def aggBufferAttributes: Seq[AttributeReference] = Seq(inputAggBufferAttr)
      override def withNewChildrenInternal(
          newChildren: IndexedSeq[Expression]): Expression = copy()
    }

    val aggregateExpression = GpuAggregateExpression(
      MyGpuAggregate(), Final, isDistinct = false, filter = None, resultId = ExprId(1))
    val aggregateResult = AttributeReference("result", IntegerType, nullable = true)()
    val aggregate = GpuHashAggregateExec(
      requiredChildDistributionExpressions = None,
      groupingExpressions = Nil,
      aggregateExpressions = Seq(aggregateExpression),
      aggregateAttributes = Seq(aggregateResult),
      resultExpressions = Seq(Alias(aggregateExpression, "result")()),
      child = TestLeafExec(Seq(scanAggBufferAttr)),
      configuredTargetBatchSize = 1L,
      estimatedPreProcessGrowth = 1.0,
      forceSinglePassAgg = false,
      allowSinglePassAgg = true,
      allowNonFullyAggregatedOutput = false,
      skipAggPassReductionRatio = Double.MaxValue)()

    assert(aggregate.references.contains(inputAggBufferAttr))
  }

  def replaceHashAggMode(mode: String, conf: SparkConf = new SparkConf()): SparkConf = {
    // configures whether Plugin will replace certain aggregate exec nodes
    conf.set("spark.rapids.sql.hashAgg.replaceMode", mode)
  }

  private def checkExecPlan(plan: SparkPlan): Unit = {
    val executedPlan = ExecutionPlanCaptureCallback.extractExecutedPlan(plan)
    if (RapidsConf.SQL_ENABLED.get(executedPlan.conf)) {
      val gpuAgg = executedPlan.find(_.isInstanceOf[GpuHashAggregateExec]) match {
        case Some(agg) => Some(agg)
        case _ => executedPlan.find(_.isInstanceOf[QueryStageExec]) match {
          case Some(s: BroadcastQueryStageExec) => s.plan.find(_.isInstanceOf[GpuHashAggregateExec])
          case Some(s: ShuffleQueryStageExec) => s.plan.find(_.isInstanceOf[GpuHashAggregateExec])
          case _ => None
        }
      }
      assert(gpuAgg.isDefined, s"as the GPU plan expected a GPU aggregate but did not find any! " +
          s"plan: $plan; executedPlan: $executedPlan")
    }
  }

  private val configMatrix: List[List[(String, String)]] = {
    List(
      RapidsConf.ENABLE_FOLD_LOCAL_AGGREGATE.key -> "true" :: Nil,
      RapidsConf.ENABLE_FOLD_LOCAL_AGGREGATE.key -> "false" :: Nil)
  }

  private def testMatrixSparkResultsAreEqual(
    testName: String,
    df: SparkSession => DataFrame,
    conf: SparkConf,
    repart: Integer = 1,
    sort: Boolean = false,
    maxFloatDiff: Double = 0.0,
    incompat: Boolean = false,
    execsAllowedNonGpu: Seq[String] = Seq.empty,
    sortBeforeRepart: Boolean = false,
    assumeCondition: SparkSession => (Boolean, String) = null,
    skipCanonicalizationCheck: Boolean = false,
    existClasses: String = null, // Gpu plan should contain the `existClasses`
    nonExistClasses: String = null)
    (fun: DataFrame => DataFrame): Unit = {
    configMatrix.zipWithIndex.foreach { case (config, i) =>
      val localConf = {
        new SparkConf().setAll(conf.getAll).setAll(config)
      }
      testSparkResultsAreEqual(s"${testName}_config$i",
        df,
        localConf,
        repart,
        sort,
        maxFloatDiff,
        incompat,
        execsAllowedNonGpu,
        sortBeforeRepart,
        assumeCondition,
        skipCanonicalizationCheck,
        existClasses,
        nonExistClasses)(fun)
    }
  }

  private def testMatrixSparkResultsAreEqualWithCapture(
    testName: String,
    df: SparkSession => DataFrame,
    conf: SparkConf,
    repart: Integer,
    sort: Boolean = false,
    maxFloatDiff: Double = 0.0,
    incompat: Boolean = false,
    execsAllowedNonGpu: Seq[String] = Seq.empty,
    sortBeforeRepart: Boolean = false,
    assumeCondition: SparkSession => (Boolean, String) = null)
    (fun: DataFrame => DataFrame)
    (validateCapturedPlans: (SparkPlan, SparkPlan) => Unit): Unit = {
    configMatrix.zipWithIndex.foreach { case (config, i) =>
      val localConf = {
        new SparkConf().setAll(conf.getAll).setAll(config)
      }
      testSparkResultsAreEqualWithCapture(s"${testName}_config$i",
        df,
        localConf,
        repart,
        sort,
        maxFloatDiff,
        incompat,
        execsAllowedNonGpu,
        sortBeforeRepart,
        assumeCondition)(fun)(validateCapturedPlans)
    }
  }

  private def IGNORE_ORDER_testMatrixSparkResultsAreEqual(
    testName: String,
    df: SparkSession => DataFrame,
    repart: Integer = 1,
    conf: SparkConf = new SparkConf(),
    sortBeforeRepart: Boolean = false,
    skipCanonicalizationCheck: Boolean = false,
    assumeCondition: SparkSession => (Boolean, String) = null)
    (fun: DataFrame => DataFrame): Unit = {
    configMatrix.zipWithIndex.foreach { case (config, i) =>
      val localConf = {
        new SparkConf().setAll(conf.getAll).setAll(config)
      }
      IGNORE_ORDER_testSparkResultsAreEqual(s"${testName}_config$i",
        df, repart, localConf, sortBeforeRepart, skipCanonicalizationCheck, assumeCondition
      )(fun)
    }
  }

  private def IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture(
    testName: String,
    df: SparkSession => DataFrame,
    repart: Integer,
    conf: SparkConf = new SparkConf(),
    sortBeforeRepart: Boolean = false,
    assumeCondition: SparkSession => (Boolean, String) = null)
    (fun: DataFrame => DataFrame)
    (validateCapturedPlans: (SparkPlan, SparkPlan) => Unit): Unit = {
    configMatrix.zipWithIndex.foreach { case (config, i) =>
      val localConf = {
        new SparkConf().setAll(conf.getAll).setAll(config)
      }
      IGNORE_ORDER_testSparkResultsAreEqualWithCapture(
        s"${testName}_config$i",
        df, repart, localConf, sortBeforeRepart, assumeCondition
      )(fun)(validateCapturedPlans)
    }
  }

  private def INCOMPAT_testMatrixSparkResultsAreEqual(
    testName: String,
    df: SparkSession => DataFrame,
    conf: SparkConf,
    maxFloatDiff: Double = 0.0,
    sort: Boolean = false,
    repart: Integer = 1,
    sortBeforeRepart: Boolean = false,
    assumeCondition: SparkSession => (Boolean, String) = null)
    (fun: DataFrame => DataFrame): Unit = {
    configMatrix.zipWithIndex.foreach { case (config, i) =>
      val localConf = {
        new SparkConf().setAll(conf.getAll).setAll(config)
      }
      INCOMPAT_testSparkResultsAreEqual(
        s"${testName}_config$i",
        df, maxFloatDiff, localConf, sort, repart, sortBeforeRepart, assumeCondition
      )(fun)
    }
  }

  private def INCOMPAT_IGNORE_ORDER_testMatrixSparkResultsAreEqual(
    testName: String,
    df: SparkSession => DataFrame,
    conf: SparkConf,
    repart: Integer = 1,
    sortBeforeRepart: Boolean = false,
    assumeCondition: SparkSession => (Boolean, String))(
    fun: DataFrame => DataFrame): Unit = {
    configMatrix.zipWithIndex.foreach { case (config, i) =>
      val localConf = {
        new SparkConf().setAll(conf.getAll).setAll(config)
      }
      INCOMPAT_IGNORE_ORDER_testSparkResultsAreEqual(
        s"${testName}_config$i",
        df, repart, localConf, sortBeforeRepart, assumeCondition
      )(fun)
    }
  }

  private def IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
    testName: String,
    df: SparkSession => DataFrame,
    execsAllowedNonGpu: Seq[String],
    repart: Integer,
    conf: SparkConf,
    sortBeforeRepart: Boolean = false,
    assumeCondition: SparkSession => (Boolean, String) = null)
    (fun: DataFrame => DataFrame)
    (validateCapturedPlans: (SparkPlan, SparkPlan) => Unit): Unit = {
    configMatrix.zipWithIndex.foreach { case (config, i) =>
      val localConf = {
        new SparkConf().setAll(conf.getAll).setAll(config)
      }
      IGNORE_ORDER_ALLOW_NON_GPU_testSparkResultsAreEqualWithCapture(
        s"${testName}_config$i",
        df, execsAllowedNonGpu, repart, localConf, sortBeforeRepart, assumeCondition
      )(fun)(validateCapturedPlans)
    }
  }

  private def FLOAT_TEST_testMatrixSparkResultsAreEqual(testName: String,
    df: SparkSession => DataFrame,
    conf: SparkConf,
    execsAllowedNonGpu: Seq[String] = Seq.empty,
    batchSize: Int = 0,
    repart: Int = 1,
    maxFloatDiff: Double = 0.0,
    assumeCondition: SparkSession => (Boolean, String) = null)
    (fn: DataFrame => DataFrame): Unit = {
    if (batchSize > 0) {
      makeBatchedBytes(batchSize, conf)
    }
    conf.set(RapidsConf.ENABLE_FLOAT_AGG.key, "true")
    testMatrixSparkResultsAreEqual(testName, df,
      conf = conf, repart = repart,
      execsAllowedNonGpu = execsAllowedNonGpu,
      incompat = true, sort = true, maxFloatDiff = maxFloatDiff,
      assumeCondition = assumeCondition)(fn)
  }

  def firstDf(spark: SparkSession): DataFrame = {
    val options = FuzzerOptions(maxStringLen = 4)
    val schema = FuzzerUtils.createSchema(Seq(DataTypes.StringType, DataTypes.IntegerType))
    FuzzerUtils.generateDataFrame(spark, schema, 100, options, seed = 0)
      .withColumn("c2", col("c1").mod(lit(10)))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "test sort agg with first and last string deterministic case",
      firstDf,
      repart = 2,
      skipCanonicalizationCheck = true) {
    // skip canonicalization check because Spark uses SortAggregate, which does not have
    // deterministic canonicalization in this case, and we replace it with HashAggregate, which
    // does have deterministic canonicalization
    frame => frame
      .coalesce(1)
      .sort(col("c2").asc, col("c0").asc) // force deterministic use case
      .groupBy(col("c2"))
      .agg(first(col("c0"), ignoreNulls = true), last(col("c0"), ignoreNulls = true))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture(
      "nullable aggregate with not null filter",
      firstDf,
      repart = 2) {
    frame => frame.coalesce(1)
        .sort(col("c2").asc, col("c0").asc) // force deterministic use case
        .groupBy(col("c2"))
        .agg(min(col("c0")).alias("mymin"),
          max(col("c0")).alias("mymax"))
        .filter(col("mymin").isNotNull
            .and(col("mymax").isNotNull))
  } { (_, gpuPlan) => {
    checkExecPlan(gpuPlan)

    // IsNotNull filter means that the aggregates should not be nullable
    val output = gpuPlan.output
    assert(!output(1).nullable)
    assert(!output(2).nullable)
  } }

  test("SortAggregateExec is translated correctly ENABLE_HASH_OPTIMIZE_SORT=false") {

    val conf = new SparkConf()
      .set(RapidsConf.ENABLE_HASH_OPTIMIZE_SORT.key, "false")

    configMatrix.foreach { config =>
      val localConf = {
        new SparkConf().setAll(conf.getAll).setAll(config)
      }
      withGpuSparkSession(spark => {
        val df = firstDf(spark)
          .coalesce(1)
          .sort(col("c2").asc, col("c0").asc) // force deterministic use case
          .groupBy(col("c2"))
          .agg(first(col("c0"), ignoreNulls = true), last(col("c0"), ignoreNulls = true))

        val cpuPlan = df.queryExecution.sparkPlan
        assert(cpuPlan.find(_.isInstanceOf[SortAggregateExec]).isDefined)

        val gpuPlan = df.queryExecution.executedPlan
        // execute the plan so that the final adaptive plan is available when AQE is on
        df.collect()

        gpuPlan match {
          case WholeStageCodegenExec(GpuColumnarToRowExec(plan, _)) =>
            assert(plan.children.head.isInstanceOf[GpuHashAggregateExec])
            assert(gpuPlan.find(_.isInstanceOf[SortAggregateExec]).isEmpty)
            assert(gpuPlan.children.forall(exec => exec.isInstanceOf[GpuExec]))

          case GpuColumnarToRowExec(plan, _) => // Codegen disabled
            assert(plan.isInstanceOf[GpuHashAggregateExec])
            // if local aggregate being folded, child of (Complete)Aggregate becomes GpuSort
            if (df.sparkSession.conf.get(RapidsConf.ENABLE_FOLD_LOCAL_AGGREGATE.key) == "true") {
              assert(plan.children.head.isInstanceOf[GpuSortExec])
            } else {
              val child = plan.children.head
              assert(child.isInstanceOf[GpuHashAggregateExec] ||
                (cmpSparkVersion(5, 0, 0) >= 0 && child.isInstanceOf[GpuSortExec]))
            }
            assert(gpuPlan.find(_.isInstanceOf[SortAggregateExec]).isEmpty)
            assert(gpuPlan.children.forall(exec => exec.isInstanceOf[GpuExec]))

          case a: AdaptiveSparkPlanExec =>
            assert(a.toString.startsWith("AdaptiveSparkPlan isFinalPlan=true"))
            assert(a.executedPlan.find(_.isInstanceOf[SortAggregateExec]).isEmpty)
            assert(a.executedPlan.children.forall(exec => exec.isInstanceOf[GpuExec]))

          case _ =>
            fail("Incorrect plan")
        }

      }, localConf)
    }
  }
  test("SortAggregateExec is translated correctly ENABLE_HASH_OPTIMIZE_SORT=true") {

    val conf = new SparkConf()
      .set(RapidsConf.ENABLE_HASH_OPTIMIZE_SORT.key, "true")

    configMatrix.foreach { config =>
      val localConf = {
        new SparkConf().setAll(conf.getAll).setAll(config)
      }
      withGpuSparkSession(spark => {
        val df = firstDf(spark)
          .coalesce(1)
          .sort(col("c2").asc, col("c0").asc) // force deterministic use case
          .groupBy(col("c2"))
          .agg(first(col("c0"), ignoreNulls = true), last(col("c0"), ignoreNulls = true))

        val cpuPlan = df.queryExecution.sparkPlan
        assert(cpuPlan.find(_.isInstanceOf[SortAggregateExec]).isDefined)

        val gpuPlan = df.queryExecution.executedPlan
        // execute the plan so that the final adaptive plan is available when AQE is on
        df.collect()

        gpuPlan match {
          case WholeStageCodegenExec(GpuColumnarToRowExec(plan, _)) =>
            assert(plan.children.head.isInstanceOf[GpuSortExec])
            assert(gpuPlan.find(_.isInstanceOf[SortAggregateExec]).isEmpty)
            assert(gpuPlan.find(_.isInstanceOf[GpuHashAggregateExec]).isDefined)
            assert(gpuPlan.children.forall(exec => exec.isInstanceOf[GpuExec]))

          case GpuColumnarToRowExec(plan, _) => // codegen disabled
            assert(plan.isInstanceOf[GpuHashAggregateExec])
            assert(gpuPlan.find(_.isInstanceOf[SortAggregateExec]).isEmpty)
            assert(gpuPlan.find(_.isInstanceOf[GpuHashAggregateExec]).isDefined)
            assert(gpuPlan.children.forall(exec => exec.isInstanceOf[GpuExec]))

          case a: AdaptiveSparkPlanExec =>
            assert(a.toString.startsWith("AdaptiveSparkPlan isFinalPlan=true"))
            assert(a.executedPlan.find(_.isInstanceOf[GpuSortExec]).isDefined)
            assert(a.executedPlan.find(_.isInstanceOf[SortAggregateExec]).isEmpty)
            assert(a.executedPlan.children.forall(exec => exec.isInstanceOf[GpuExec]))

          case _ =>
            fail(s"Incorrect plan $gpuPlan")
        }

      }, localConf)
    }
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "test hash agg with shuffle",
      longsFromCSVDf,
      conf = enableCsvConf(),
      repart = 2) {
    frame => frame.groupBy(col("longs")).agg(sum(col("more_longs")))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "test hash agg with Single partitioning",
      longsFromCSVDf,
      repart = 2,
      conf = enableCsvConf().set("spark.sql.shuffle.partitions", "1")) {
    frame => {
      frame.agg(count("*"))
    }
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "test hash agg with Single partitioning with partition sort",
      longsFromCSVDf,
      repart = 2,
      conf = enableCsvConf().set("spark.sql.shuffle.partitions", "1"), sortBeforeRepart = true) {
    frame => {
      frame.agg(count("*"))
    }
  }

  /*
   * HASH AGGREGATE TESTS
   */
  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "short reduction aggs",
      shortsFromCsv,
      // All the literals get turned into doubles, so we need to support avg in those cases
      conf = floatAggConf) {
    frame => frame.agg(
      (max("shorts") - min("more_shorts")) + lit(5),
      sum("shorts"),
      count("*"),
      avg("shorts"),
      avg(col("more_shorts") + lit("10")))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "reduction aggs",
      longsCsvDf,
      // All the literals get turned into doubles, so we need to support avg in those cases
      conf = makeBatchedBytes(3, enableCsvConf())
          .set(RapidsConf.ENABLE_FLOAT_AGG.key, "true")) {
    frame => frame.agg(
      (max("longs") - min("more_longs")) + lit(5),
      sum("longs"),
      count("*"),
      avg("longs"),
      avg(col("more_longs") + lit("10")))
  }

  /*
   * REDUCTION PATH TESTS (no groupBy)
   *
   * GPU aggregate functions have separate code paths for reduction vs groupBy.
   * These tests ensure the reduction path (df.agg(...) without groupBy) is correct.
   * Motivated by https://github.com/NVIDIA/spark-rapids/issues/14168 where first()
   * reduction returned null due to a valueSet flag bug.
   * Tracked by https://github.com/NVIDIA/spark-rapids/issues/14560
   */

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "last reduction ignoreNulls=false",
      reductionNonNullDf,
      skipCanonicalizationCheck = true) {
    frame => frame.agg(last("b", ignoreNulls = false))
  }

  // Direct regression test for #14168: first(ignoreNulls=false) on all-non-null data.
  // A "valueSet flag" bug would cause GPU to return null here even though no nulls exist.
  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "first reduction ignoreNulls=false non-null",
      reductionNonNullDf,
      skipCanonicalizationCheck = true) {
    frame => frame.agg(first("b", ignoreNulls = false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "first reduction ignoreNulls=true",
      reductionMixedNullDf,
      skipCanonicalizationCheck = true) {
    frame => frame.agg(first("b", ignoreNulls = true))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "last reduction ignoreNulls=true",
      reductionMixedNullDf,
      skipCanonicalizationCheck = true) {
    frame => frame.agg(last("b", ignoreNulls = true))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "first/last reduction mixed nulls",
      reductionMixedNullDf,
      skipCanonicalizationCheck = true) {
    frame => frame.agg(
      first("b", ignoreNulls = false),
      last("b", ignoreNulls = false),
      first("b", ignoreNulls = true),
      last("b", ignoreNulls = true))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "min/max reduction non-null",
      reductionNonNullDf) {
    frame => frame.agg(min("a"), max("a"), min("c"), max("c"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "min/max reduction mixed nulls",
      reductionMixedNullDf) {
    frame => frame.agg(min("a"), max("a"), min("c"), max("c"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "sum/avg/count reduction non-null",
      reductionNonNullDf,
      conf = floatAggConf) {
    frame => frame.agg(sum("a"), avg("a"), count("a"), sum("c"), avg("c"), count("*"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "sum/avg/count reduction mixed nulls",
      reductionMixedNullDf,
      conf = floatAggConf) {
    frame => frame.agg(sum("a"), avg("a"), count("a"), sum("c"), avg("c"), count("*"))
  }

  // Note: variance/stddev reduction is NOT supported on GPU (falls back to CPU).
  // GroupBy variance/stddev is GPU-accelerated and tested elsewhere.

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "collect_list/collect_set reduction non-null",
      reductionNonNullDf,
      skipCanonicalizationCheck = true) {
    frame => frame.agg(sort_array(collect_list("b")), sort_array(collect_set("b")))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "collect_list/collect_set reduction mixed nulls",
      reductionMixedNullDf,
      skipCanonicalizationCheck = true) {
    frame => frame.agg(sort_array(collect_list("b")), sort_array(collect_set("b")))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("distinct", datesCsvDf, conf = enableCsvConf()) {
    frame => frame.distinct()
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("avg literals", longsFromCSVDf, conf = floatAggConf) {
    frame => frame.agg(avg(lit(1.toDouble)),avg(lit(2.toDouble)))
  }

  INCOMPAT_testMatrixSparkResultsAreEqual(
      "avg literals dbl_max",
      longsFromCSVDf,
      maxFloatDiff = 0.0001,
      conf = floatAggConf.set(RapidsConf.INCOMPATIBLE_OPS.key, "true")) {
    frame => frame.agg(avg(lit(1.4718094e+19)),avg(lit(1.4718094e+19)))
  }

  INCOMPAT_testMatrixSparkResultsAreEqual(
      "avg literals long_max casted",
      longsFromCSVDf,
      conf = floatAggConf) {
    frame => frame.agg(avg(lit(1.4718094e+19.toLong)),avg(lit(1.4718094e+19.toLong)))
  }

  INCOMPAT_testMatrixSparkResultsAreEqual(
      "avg literals strings",
      longsFromCSVDf,
      conf = floatAggConf,
      assumeCondition = ignoreAnsi("IN ANSI mode this is an exception, not null")) {
    //returns (null, null) as strings are casted to double prior avg eval.
    frame => frame.agg(avg(lit("abc")),avg(lit("pqr")))
  }

  testExpectedException[AnalysisException](
      "avg literals bools fail",
      _.getMessage.toLowerCase.contains("cannot resolve"),
      longsFromCSVDf,
      conf = floatAggConf) {
    frame => frame.agg(avg(lit(true)).alias("t"), avg(lit(false)).alias("f"))
  }

  testMatrixSparkResultsAreEqual(
      "avg literals bytes",
      longsFromCSVDf,
      conf = floatAggConf) {
      frame => frame.agg(avg(lit(1.toByte)),avg(lit(2.toByte)))
  }

  testMatrixSparkResultsAreEqual(
      "avg literals shorts",
      longsFromCSVDf,
      conf = floatAggConf) {
    frame => frame.agg(avg(lit(1.toShort)),avg(lit(2.toShort)))
  }

  INCOMPAT_testMatrixSparkResultsAreEqual(
      "avg literals strings dbl",
      longsFromCSVDf,
      maxFloatDiff = 0.0001,
      conf = floatAggConf.set(RapidsConf.INCOMPATIBLE_OPS.key, "true")) {
    frame => frame.agg(avg(lit("1.4718094e+19")),avg(lit("1.4718094e+19")))
  }

  INCOMPAT_testMatrixSparkResultsAreEqual(
      "avg literals timestamps",
      timestampsDf,
      conf = floatAggConf) {
    frame => frame.agg(avg(lit(Timestamp.valueOf("0100-1-1 23:00:01"))))
  }

  testMatrixSparkResultsAreEqual(
      "avg literals with nulls",
      longsFromCSVDf,
      conf = floatAggConf) {
    frame => frame.agg(avg(lit(null)),avg(lit(2.toDouble)))
  }

  testMatrixSparkResultsAreEqual(
      "avg literals with all nulls",
      longsFromCSVDf,
      conf = floatAggConf) {
    frame => frame.agg(avg(lit(null)),avg(lit(null)))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("distinct should not reorder columns",
    intsFromCsv, conf = enableCsvConf()) {
    frame => frame.distinct()
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "group by string include nulls in count aggregate",
      nullableStringsIntsDf,
      conf = floatAggConf) {
    frame => frame.groupBy("strings").agg(
      max("ints"),
      min("ints"),
      avg("ints"),
      sum("ints"),
      count("*"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "group by string include nulls in count aggregate small batches",
      nullableStringsIntsDf,
      conf = floatAggConf.set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "10")) {
    frame => frame.groupBy("strings").agg(
      max("ints"),
      min("ints"),
      avg("ints"),
      sum("ints"),
      count("*"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "group by strings exclude nulls in count aggregate",
      nullableStringsIntsDf,
      conf = floatAggConf) {
    frame => frame.groupBy("strings").agg(
      max("ints"),
      min("ints"),
      avg("ints"),
      sum("ints"),
      count("ints"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "group by float with NaNs and null",
      intnullableFloatWithNullAndNanDf,
      conf = floatAggConf) {
    frame => frame.groupBy("ints").agg(
      count("floats"),
      count(lit(null)));
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "group by utf8 strings",
      utf8RepeatedDf,
      conf = floatAggConf) {
    frame => frame.groupBy("strings").agg(
      max("ints"),
      min("ints"),
      avg("ints"),
      sum("ints"),
      count("*"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "test count, sum, max, min with shuffle",
      longsFromCSVDf,
      conf = enableCsvConf(),
      repart = 2,
      assumeCondition = ignoreAnsi("https://github.com/NVIDIA/spark-rapids/issues/5120" +
        " Multiply does not work in ANSI mode yet")) {
    frame => frame.groupBy(col("more_longs")).agg(
      count("*"),
      sum("more_longs"),
      sum("longs") * lit(2),
      (max("more_longs") - min("more_longs")) * 3.0)
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "float basic aggregates group by string literal",
      floatCsvDf,
      conf = enableCsvConf()) {
    frame => frame.groupBy(lit("2019-02-10")).agg(
      min(col("floats")) + lit(123),
      sum(col("more_floats") + lit(123.0)),
      max(col("floats") + col("more_floats")),
      max("floats") - min("more_floats"),
      max("more_floats") - min("floats"),
      sum("floats") + sum("more_floats"),
      avg("floats"),
      count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "float basic aggregates group by float and string literal",
      floatCsvDf,
      conf = enableCsvConf()) {
    frame => {
      val feature_window_end_time = date_format(lit("2018-02-01"), "yyyy-MM-dd HH:mm:ss")
      val frameWithCol = frame.withColumn("timestamp_lit", feature_window_end_time)
      frameWithCol.groupBy("floats", "timestamp_lit").agg(
        when(col("timestamp_lit") > "2018-02-01 00:00:00", 1).otherwise(2),
        lit(456f),
        min(col("floats")) + lit(123),
        sum(col("more_floats") + lit(123.0)),
        max(col("floats") + col("more_floats")),
        max("floats") - min("more_floats"),
        max("more_floats") - min("floats"),
        sum("floats") + sum("more_floats"),
        avg("floats"),
        count("*"))
    }
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "aggregates with timestamp and string literal",
      timestampsDf) {
    frame => {
      val feature_window_end_time = date_format(lit("2018-02-01"), "yyyy-MM-dd HH:mm:ss")
      val frameWithCol = frame.withColumn("timestamp_lit", feature_window_end_time)
      frameWithCol.groupBy("more_timestamps", "timestamp_lit").agg(
        sum(when(col("timestamp_lit") > col("timestamps"), 1).otherwise(2))
      )
    }
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual("float basic aggregates group by floats", floatCsvDf,
    conf = enableCsvConf()) {
    frame => frame.groupBy("floats").agg(
      lit(456f),
      min(col("floats")) + lit(123),
      sum(col("more_floats") + lit(123.0)),
      max(col("floats") + col("more_floats")),
      max("floats") - min("more_floats"),
      max("more_floats") - min("floats"),
      sum("floats") + sum("more_floats"),
      avg("floats"),
      count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual("float basic aggregates group by more_floats",
    floatCsvDf,
    conf = enableCsvConf()) {
    frame => frame.groupBy("floats").agg(
      lit(456f),
      min(col("floats")) + lit(123),
      sum(col("more_floats") + lit(123.0)),
      max(col("floats") + col("more_floats")),
      max("floats") - min("more_floats"),
      max("more_floats") - min("floats"),
      sum("floats") + sum("more_floats"),
      avg("floats"),
      count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "partial on gpu: float basic aggregates group by more_floats",
      floatCsvDf,
      conf = replaceHashAggMode("partial",  enableCsvConf()),
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Literal", "Min", "Sum", "Max", "Average", "Add", "Multiply", "Subtract",
          "Cast", "Count")) {
    frame => frame.groupBy("more_floats").agg(
      lit(456f),
      min(col("floats")) + lit(123),
      sum(col("more_floats") + lit(123.0)),
      max(col("floats") + col("more_floats")),
      max("floats") - min("more_floats"),
      max("more_floats") - min("floats"),
      sum("floats") + sum("more_floats"),
      avg("floats"),
      count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "final on gpu: float basic aggregates group by more_floats",
      floatCsvDf,
      conf = replaceHashAggMode("final",  enableCsvConf()),
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Literal", "Min", "Sum", "Max", "Average", "Add", "Multiply", "Subtract",
          "Cast", "Count", "KnownFloatingPointNormalized", "NormalizeNaNAndZero")) {
    frame => frame.groupBy("more_floats").agg(
      lit(456f),
      min(col("floats")) + lit(123),
      sum(col("more_floats") + lit(123.0)),
      max(col("floats") + col("more_floats")),
      max("floats") - min("more_floats"),
      max("more_floats") - min("floats"),
      sum("floats") + sum("more_floats"),
      avg("floats"),
      count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "nullable float basic aggregates group by more_floats",
      nullableFloatCsvDf,
      conf = makeBatchedBytes(3,  enableCsvConf())) {
    frame => frame.groupBy("more_floats").agg(
      lit(456f),
      min(col("floats")) + lit(123),
      sum(col("more_floats") + lit(123.0)),
      max(col("floats") + col("more_floats")),
      max("floats") - min("more_floats"),
      max("more_floats") - min("floats"),
      sum("floats") + sum("more_floats"),
      avg("floats"),
      count("*"))
  }

  INCOMPAT_IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "shorts basic aggregates group by more_shorts",
      shortsFromCsv,
      // All the literals get turned into doubles, so we need to support avg in those cases
      conf = makeBatchedBytes(3,  enableCsvConf())
          .set(RapidsConf.ENABLE_FLOAT_AGG.key, "true"),
    assumeCondition = ignoreAnsi("overflow in computation")) {
    frame => frame.groupBy("more_shorts").agg(
      lit(456),
      min(col("shorts")) + lit(123),
      sum(col("more_shorts") + lit(123.0)),
      max(col("shorts") + col("more_shorts")),
      max("shorts") - min("more_shorts"),
      max("more_shorts") - min("shorts"),
      sum("shorts"),
      avg("shorts"),
      count("*"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "long basic aggregates group by longs",
      longsCsvDf,
      // All the literals get turned into doubles, so we need to support avg in those cases
      conf = makeBatchedBytes(3,  enableCsvConf())
          .set(RapidsConf.ENABLE_FLOAT_AGG.key, "true")) {
    frame => frame.groupBy("longs").agg(
      lit(456f),
      min(col("longs")) + lit(123),
      sum(col("more_longs") + lit(123.0)),
      max(col("longs") + col("more_longs")),
      max("longs") - min("more_longs"),
      max("more_longs") - min("longs"),
      sum("longs") + sum("more_longs"),
      avg("longs"),
      count("*"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "long basic aggregates group by more_longs",
      longsCsvDf,
      // All the literals get turned into doubles, so we need to support avg in those cases
      conf = makeBatchedBytes(3,  enableCsvConf())
          .set(RapidsConf.ENABLE_FLOAT_AGG.key, "true")) {
    frame => frame.groupBy("more_longs").agg(
      lit(456f),
      min(col("longs")) + lit(123),
      sum(col("more_longs") + lit(123.0)),
      max(col("longs") + col("more_longs")),
      max("longs") - min("more_longs"),
      max("more_longs") - min("longs"),
      sum("longs") + sum("more_longs"),
      avg("longs"),
      count("*"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "ints basic aggregates group by ints",
      intCsvDf,
      // All the literals get turned into doubles, so we need to support avg in those cases
      conf = makeBatchedBytes(3,  enableCsvConf())
          .set(RapidsConf.ENABLE_FLOAT_AGG.key, "true"),
    assumeCondition = ignoreAnsi("overflow in computation")) {
    frame => frame.groupBy("ints").agg(
      lit(456f),
      min(col("ints")) + lit(123),
      sum(col("more_ints") + lit(123.0)),
      max(col("ints") + col("more_ints")),
      max("ints") - min("more_ints"),
      max("more_ints") - min("ints"),
      sum("ints") + sum("more_ints"),
      avg("ints"),
      count("*"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "ints basic aggregates group by more_ints",
      intCsvDf,
      // All the literals get turned into doubles, so we need to support avg in those cases
      conf = makeBatchedBytes(3, enableCsvConf())
          .set(RapidsConf.ENABLE_FLOAT_AGG.key, "true"),
    assumeCondition = ignoreAnsi("overflow in computation")) {
    frame => frame.groupBy("more_ints").agg(
      lit(456f),
      min(col("ints")) + lit(123),
      sum(col("more_ints") + lit(123.0)),
      max(col("ints") + col("more_ints")),
      max("ints") - min("more_ints"),
      max("more_ints") - min("ints"),
      sum("ints") + sum("more_ints"),
      avg("ints"),
      count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "doubles basic aggregates group by doubles",
      doubleCsvDf,
      maxFloatDiff = 0.000001,
      conf = makeBatchedBytes(3, enableCsvConf())) {
    frame => frame.groupBy("doubles").agg(
      lit(456f),
      min(col("doubles")) + lit(123),
      sum(col("more_doubles") + lit(123.0)),
      max(col("doubles") + col("more_doubles")),
      max("doubles") - min("more_doubles"),
      max("more_doubles") - min("doubles"),
      sum("doubles") + sum("more_doubles"),
      avg("doubles"),
      count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "doubles basic aggregates group by more_doubles",
      doubleCsvDf,
      maxFloatDiff = 0.000001,
      conf = makeBatchedBytes(3, enableCsvConf())) {
    frame => frame.groupBy("more_doubles").agg(
      lit(456f),
      min(col("doubles")) + lit(123),
      sum(col("more_doubles") + lit(123.0)),
      max(col("doubles") + col("more_doubles")),
      max("doubles") - min("more_doubles"),
      max("more_doubles") - min("doubles"),
      sum("doubles") + sum("more_doubles"),
      avg("doubles"),
      count("*"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "sum(longs) multi group by longs, more_longs",
      longsCsvDf,
      conf = enableCsvConf()) {
    frame => frame.groupBy("longs", "more_longs").agg(
      sum("longs"), count("*"))
  }

  // misc aggregation tests
  testMatrixSparkResultsAreEqual("sum(ints) group by literal", intCsvDf,
    conf = enableCsvConf()) {
    frame => frame.groupBy(lit(1)).agg(sum("ints"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("sum(ints) group by dates", datesCsvDf,
    conf = enableCsvConf()) {
    frame => frame.groupBy("dates").sum("ints")
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("max(ints) group by month", datesCsvDf,
    conf = enableCsvConf()) {
    frame => frame.withColumn("monthval", month(col("dates")))
      .groupBy(col("monthval"))
      .agg(max("ints").as("max_ints_by_month"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "sum(floats) group by more_floats 2 partitions",
      floatCsvDf,
      conf = enableCsvConf(),
      repart = 2) {
    frame => frame.groupBy("more_floats").sum("floats")
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "avg(floats) group by more_floats 4 partitions",
      floatCsvDf,
      conf = enableCsvConf(),
      repart = 4) {
    frame => frame.groupBy("more_floats").avg("floats")
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "avg(floats),count(floats) group by more_floats 4 partitions",
      floatCsvDf,
      conf = enableCsvConf(),
      repart = 4) {
    frame => frame
      .groupBy("more_floats")
      .agg(avg("floats"), count("*"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("complex aggregate expressions", intCsvDf,
    // Avg can always have floating point issues
    conf = floatAggConf) {
    frame => frame.groupBy(col("more_ints") - 2).agg(
      lit(1000) +
        (lit(100) + (avg("ints") + sum("ints") - min("ints"))))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("complex aggregate expressions 2", intCsvDf,
    // Avg can always have floating point issues
    conf = floatAggConf) {
    frame => frame.groupBy("more_ints").agg(
      min("ints") +
        (lit(100) + (avg("ints") + sum("ints") - min("ints"))))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("complex aggregate expression 3", intCsvDf,
    // Avg can always have floating point issues
    conf = floatAggConf,
    assumeCondition = ignoreAnsi("overflow in computation")) {
    frame => frame.groupBy("more_ints").agg(
      min("ints"), avg("ints"),
      max(col("ints") + col("more_ints")), lit(1), min("ints"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("grouping expressions", longsCsvDf,
    conf = enableCsvConf()) {
    frame => frame.groupBy(col("more_longs") + lit(10)).agg(min("longs"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("grouping expressions 2", longsCsvDf,
    conf = enableCsvConf()) {
    frame => frame.groupBy(col("more_longs") + col("longs")).agg(min("longs"))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("first ignoreNulls=false", intCsvDf,
    conf = enableCsvConf()) {
    frame => frame.groupBy(col("more_ints")).agg(first("ints", false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "first reduction ignoreNulls=false",
      firstReductionDf,
      skipCanonicalizationCheck = true) {
    // skip canonicalization check because Spark uses SortAggregate for this reduction case, while
    // we replace it with HashAggregate on the GPU.
    frame => frame.agg(first("b", ignoreNulls = false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "first reduction ignoreNulls=false null-leading",
      firstReductionNullDf,
      skipCanonicalizationCheck = true) {
    // skip canonicalization check because Spark uses SortAggregate for this reduction case, while
    // we replace it with HashAggregate on the GPU.
    frame => frame.agg(first("b", ignoreNulls = false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("last ignoreNulls=false", intCsvDf,
    conf = enableCsvConf()) {
    frame => frame.groupBy(col("more_ints")).agg(last("ints", false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "last reduction ignoreNulls=false null-trailing",
      lastReductionDf,
      skipCanonicalizationCheck = true) {
    // skip canonicalization check because Spark uses SortAggregate for this reduction case, while
    // we replace it with HashAggregate on the GPU.
    frame => frame.agg(last("b", ignoreNulls = false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual("first/last ints column", intCsvDf,
    conf = enableCsvConf()) {
    frame => frame.groupBy(col("more_ints")).agg(
      first("ints", ignoreNulls = false),
      last("ints", ignoreNulls = false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "first hand-picked longs ignoreNulls=true",
      firstLastLongsDf) {
    frame => frame.groupBy(col("c0")).agg(first("c1", ignoreNulls = true))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "first hand-picked longs ignoreNulls=false",
      firstLastLongsDf) {
    frame => frame.groupBy(col("c0")).agg(first("c1", ignoreNulls = false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "first/last hand-picked longs ignoreNulls=false",
      firstLastLongsDf) {
    frame => frame.groupBy(col("c0")).agg(
      first("c1", ignoreNulls = false),
      last("c1", ignoreNulls = false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "first/last random ints ignoreNulls=false",
      randomDF(DataTypes.IntegerType)) {
    frame => frame.groupBy(col("c0")).agg(
      first("c1", ignoreNulls = false),
      last("c1", ignoreNulls = false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "first/last random longs ignoreNulls=false",
      randomDF(DataTypes.LongType)) {
    frame => frame.groupBy(col("c0")).agg(
      first("c1", ignoreNulls = false),
      last("c1", ignoreNulls = false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "first random strings ignoreNulls=false",
      randomDF(DataTypes.StringType), skipCanonicalizationCheck=true) {
    // skip canonicalization check because Spark uses SortAggregate, which does not have
    // deterministic canonicalization in this case, and we replace it with HashAggregate, which
    // does have deterministic canonicalization
    frame => frame.groupBy(col("c0")).agg(first("c1", ignoreNulls = false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "last random strings ignoreNulls=false",
      randomDF(DataTypes.StringType), skipCanonicalizationCheck=true) {
    // skip canonicalization check because Spark uses SortAggregate, which does not have
    // deterministic canonicalization in this case, and we replace it with HashAggregate, which
    // does have deterministic canonicalization
    frame => frame.groupBy(col("c0")).agg(last("c1", ignoreNulls = false))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "first/last random strings ignoreNulls=false",
      randomDF(DataTypes.StringType), skipCanonicalizationCheck=true) {
    // skip canonicalization check because Spark uses SortAggregate, which does not have
    // deterministic canonicalization in this case, and we replace it with HashAggregate, which
    // does have deterministic canonicalization
    frame => frame.groupBy(col("c0")).agg(
      first("c1", ignoreNulls = false),
      last("c1", ignoreNulls = false))
  }

  private def firstLastLongsDf(spark: SparkSession): DataFrame = {
    import spark.implicits._
    Seq[(java.lang.String, java.lang.Long)](
      ("aa", null),
      ("aa", Long.MinValue),
      ("bb", Long.MaxValue),
      ("bb", Long.MinValue),
      ("cc", Long.MinValue),
      ("cc", Long.MaxValue),
      ("dd", -0L),
      ("dd", 0L),
      ("ee", 0L),
      ("ee", -0L),
      ("ff", null),
      ("ff", Long.MaxValue),
      ("ff", null)
    ).toDF("c0", "c1")
  }

  private def firstReductionDf(spark: SparkSession): DataFrame = {
    import spark.implicits._
    Seq(
      (2, "z", 1000.0),
      (5, "x", 1500.0),
      (3, "y", 1200.0)
    ).toDF("a", "b", "c")
  }

  private def firstReductionNullDf(spark: SparkSession): DataFrame = {
    import spark.implicits._
    Seq[(Int, String, Double)](
      (1, null, 900.0),
      (2, "z", 1000.0),
      (5, "x", 1500.0),
      (3, "y", 1200.0)
    ).toDF("a", "b", "c")
  }

  private def lastReductionDf(spark: SparkSession): DataFrame = {
    import spark.implicits._
    Seq[(Int, String, Double)](
      (2, "z", 1000.0),
      (5, "x", 1500.0),
      (3, "y", 1200.0),
      (6, null, 1800.0)
    ).toDF("a", "b", "c")
  }

  private def randomDF(dataType: DataType)(spark: SparkSession) : DataFrame = {
    val schema = FuzzerUtils.createSchema(Seq(DataTypes.StringType, dataType))
    FuzzerUtils.generateDataFrame(spark, schema, rowCount = 1000,
      options = FuzzerOptions(maxStringLen = 2))
  }

  // Test data for reduction path tests (no groupBy).
  // All non-null: catches bugs where null results mask incorrect behavior (e.g. first() #14168).
  private def reductionNonNullDf(spark: SparkSession): DataFrame = {
    import spark.implicits._
    Seq(
      (2, "z", 1000.0),
      (5, "x", 1500.0),
      (3, "y", 1200.0),
      (1, "w", 800.0),
      (4, "v", 2000.0)
    ).toDF("a", "b", "c")
  }

  // Mixed nulls: null at first row, middle, and last row.
  private def reductionMixedNullDf(spark: SparkSession): DataFrame = {
    import spark.implicits._
    Seq[(java.lang.Integer, java.lang.String, java.lang.Double)](
      (null, null, null),
      (5, "x", 1500.0),
      (null, "y", null),
      (1, null, 800.0),
      (4, "v", 2000.0),
      (null, null, null)
    ).toDF("a", "b", "c")
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual("empty df: reduction count", floatCsvDf,
    conf = enableCsvConf()) {
    frame => frame.filter("floats > 10000000.0").agg(count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual("empty df: reduction aggs", floatCsvDf,
    conf = enableCsvConf()) {
    frame => frame.filter("floats > 10000000.0").agg(
      lit(456f),
      min(col("floats")) + lit(123),
      sum(col("more_floats") + lit(123.0)),
      max(col("floats") + col("more_floats")),
      max("floats") - min("more_floats"),
      max("more_floats") - min("floats"),
      sum("floats") + sum("more_floats"),
      avg("floats"),
      // first/last are disabled on GPU for now since we need CuDF changes to support
      // nth_element reductions
      //      first("floats", true),
      //      last("floats", true),
      count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual("empty df: grouped count", floatCsvDf,
    conf = enableCsvConf()) {
    frame => frame.filter("floats > 10000000.0").groupBy("floats").agg(count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual("partial on gpu: empty df: grouped count", floatCsvDf,
    conf = replaceHashAggMode("partial", enableCsvConf()),
    execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
      "Alias", "Count", "Literal")) {
    frame => frame.filter("floats > 10000000.0").groupBy("floats").agg(count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual("final on gpu: empty df: grouped count", floatCsvDf,
    conf = replaceHashAggMode("final", enableCsvConf()),
    execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
      "Alias", "Count", "Literal", "KnownFloatingPointNormalized", "NormalizeNaNAndZero")) {
    frame => frame.filter("floats > 10000000.0").groupBy("floats").agg(count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "empty df: float basic aggregates group by floats",
      floatCsvDf,
      conf = enableCsvConf()) {
    frame => frame.filter("floats > 10000000.0").groupBy("floats").agg(
      lit(456f),
      min(col("floats")) + lit(123),
      sum(col("more_floats") + lit(123.0)),
      max(col("floats") + col("more_floats")),
      max("floats") - min("more_floats"),
      max("more_floats") - min("floats"),
      sum("floats") + sum("more_floats"),
      avg("floats"),
      first("floats", true),
      last("floats", true),
      count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "partial on gpu: empty df: float basic aggregates group by floats",
      floatCsvDf,
      conf = replaceHashAggMode("partial", enableCsvConf()),
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Literal", "Min", "Sum", "Max", "Average", "Add", "Multiply", "Subtract",
          "Cast", "First", "Last", "Count")) {
    frame => frame.filter("floats > 10000000.0").groupBy("floats").agg(
      lit(456f),
      min(col("floats")) + lit(123),
      sum(col("more_floats") + lit(123.0)),
      max(col("floats") + col("more_floats")),
      max("floats") - min("more_floats"),
      max("more_floats") - min("floats"),
      sum("floats") + sum("more_floats"),
      avg("floats"),
      first("floats", true),
      last("floats", true),
      count("*"))
  }

  FLOAT_TEST_testMatrixSparkResultsAreEqual(
      "final on gpu: empty df: float basic aggregates group by floats",
      floatCsvDf,
      conf = replaceHashAggMode("final", enableCsvConf()),
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Literal", "Min", "Sum", "Max", "Average", "Add", "Multiply", "Subtract",
          "Cast", "First", "Last", "Count", "KnownFloatingPointNormalized",
          "NormalizeNaNAndZero")) {
    frame => frame.filter("floats > 10000000.0").groupBy("floats").agg(
      lit(456f),
      min(col("floats")) + lit(123),
      sum(col("more_floats") + lit(123.0)),
      max(col("floats") + col("more_floats")),
      max("floats") - min("more_floats"),
      max("more_floats") - min("floats"),
      sum("floats") + sum("more_floats"),
      avg("floats"),
      first("floats", true),
      last("floats", true),
      count("*"))
  }

  testMatrixSparkResultsAreEqual("Agg expression with filter", longsFromCSVDf,
    conf = enableCsvConf()) {
    frame => frame.selectExpr("count(1) filter (where longs > 20)")
  }

  testMatrixSparkResultsAreEqualWithCapture("PartMerge:countDistinct:sum", longsFromCSVDf,
    conf = floatAggConf, repart = 2) {
    frame => frame.agg(countDistinct("longs"), sum("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqualWithCapture("PartMerge:countDistinct:avg", longsFromCSVDf,
    conf = floatAggConf, repart = 2) {
      frame => frame.agg(countDistinct("longs"), avg("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqualWithCapture("PartMerge:countDistinct:all", longsFromCSVDf,
    conf = floatAggConf, repart = 2) {
    frame => frame.agg(countDistinct("longs"),
      avg("more_longs"),
      count("longs"),
      min("more_longs"),
      max("more_longs"),
      sum("longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqualWithCapture("PartMerge:countDistinct:min", longsFromCSVDf,
    conf = floatAggConf, repart = 2) {
    frame => frame.agg(countDistinct("longs"), min("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqualWithCapture("PartMerge:countDistinct:max", longsFromCSVDf,
    conf = floatAggConf, repart = 2) {
    frame => frame.agg(countDistinct("longs"), max("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture("PartMerge:groupBy:countDistinct:sum",
    longsFromCSVDf, conf = floatAggConf, repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      sum("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture("PartMerge:groupBy:countDistinct:avg",
    longsFromCSVDf, conf = floatAggConf, repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      avg("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinct:all",
      longsFromCSVDf,
      conf = floatAggConf, repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      avg("more_longs"),
      count("longs"),
      min("more_longs"),
      max("more_longs"),
      sum("longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:avg:countDistinct:max",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(avg("more_longs"),
      countDistinct("longs"), max("longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:avg:max:countDistinct",
      longsFromCSVDf,
      repart = 2,
      conf = floatAggConf) {
    frame => frame.groupBy("longs").agg(avg("more_longs"),
      max("longs"), countDistinct("longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinct:last",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      last("more_longs", true))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinct:min",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      min("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinct:max",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      max("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinct:sum",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"),
      sum("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinct:avg",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"),
      avg("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinct:min",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"),
      min("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinct:max",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"),
      max("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  // CPU -> GPU -> GPU -> GPU
  private val nonFinalOnGpuConf = replaceHashAggMode(
    "partial|partialMerge|partial&partialMerge", enableCsvConf())
      .set(RapidsConf.ENABLE_FLOAT_AGG.key, "true")
  // GPU -> GPU -> GPU -> CPU
  private val nonPartialOnGpuConf = replaceHashAggMode(
    "final|partial&partialMerge|partialMerge", enableCsvConf())
      .set(RapidsConf.ENABLE_FLOAT_AGG.key, "true")

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:countDistinct:sum:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Sum", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.agg(countDistinct("longs"),
      sum("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:countDistinct:avg:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression",
          "AttributeReference", "Alias", "Average", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.agg(countDistinct("longs"),
      avg("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:countDistinct:min:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Count", "Min"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.agg(countDistinct("longs"),
      min("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:countDistinct:max:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Max", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.agg(countDistinct("longs"),
      max("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:countDistinct:sum:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Sum", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.agg(countDistinct("longs"),
      sum("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:countDistinct:avg:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Average", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.agg(countDistinct("longs"),
      avg("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:countDistinct:min:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Min", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.agg(countDistinct("longs"),
      min("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:countDistinct:max:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Max", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.agg(countDistinct("longs"),
      max("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinct:sum:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Sum", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      sum("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinct:avg:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Average", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      avg("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinct:min:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Min", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      min("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinct:max:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Max", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      max("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinct:sum:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Sum", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"),
      sum("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinct:avg:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Average", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"),
      avg("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinct:min:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Min", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"),
      min("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinct:max:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Max", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"),
      max("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinct:sum:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Sum", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      sum("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinct:avg:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Average", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      avg("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinct:min:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Min", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      min("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinct:max:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Max", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"),
      max("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinct:sum:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Sum", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"),
      sum("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinct:avg:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Average", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"),
      avg("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinct:min:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Min", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"),
      min("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinct:max:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Max", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"),
      max("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinctOnly:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinctOnly:finOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy_2:countDistinctOnly:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("more_longs").agg(countDistinct("longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:groupBy:countDistinctOnly:partOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.groupBy("longs").agg(countDistinct("longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:countDistinctOnly",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.agg(countDistinct("longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:countDistinctOnly_2",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.agg(countDistinct("longs"),
      countDistinct("more_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:countDistinct:count",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.selectExpr("count(distinct longs)", "count(longs)")
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:avgDistinct:count",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.selectExpr("avg(distinct longs)","count(longs)")
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:avgDistinct:count:2cols",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.selectExpr("avg(distinct longs)","count(more_longs)")
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:avgDistinct:avg:2cols",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.selectExpr("avg(distinct longs)","avg(more_longs)")
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:avgDistinct:count:PartOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Average", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.selectExpr("avg(distinct longs)","count(longs)")
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:avgDistinct:count:FinOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Average", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.selectExpr("avg(distinct longs)","count(longs)")
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:avgDistinct:count:2cols:PartOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Average", "Count"),
      conf = nonFinalOnGpuConf,
      repart = 2) {
    frame => frame.selectExpr("avg(distinct longs)","count(more_longs)")
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:avgDistinct:count:2cols:FinOnly",
      longsFromCSVDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Average", "Count"),
      conf = nonPartialOnGpuConf,
      repart = 2) {
    frame => frame.selectExpr("avg(distinct longs)","count(more_longs)")
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:avgDistinctOnly",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.selectExpr("avg(distinct longs)")
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:avgDistinctOnly_2",
      longsFromCSVDf,
      conf = floatAggConf,
      repart = 2) {
    frame => frame.selectExpr("avg(distinct longs)", "avg(distinct more_longs)")
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_ALLOW_NON_GPU_testMatrixSparkResultsAreEqualWithCapture(
      "PartMerge:reduction_avg_partOnly",
      intCsvDf,
      execsAllowedNonGpu = Seq("HashAggregateExec", "AggregateExpression", "AttributeReference",
          "Alias", "Average", "Cast"),
      conf = nonFinalOnGpuConf,
      repart = 8) {
    frame => frame.agg(avg("ints"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  testMatrixSparkResultsAreEqual("Avg with filter", longsFromCSVDf, conf = floatAggConf) {
    frame => val res = frame.selectExpr("avg(longs) filter (where longs < 5)")
      res
  }

  testMatrixSparkResultsAreEqual("Sum with filter", longsFromCSVDf, conf = enableCsvConf()) {
    frame => val res = frame.selectExpr("sum(longs) filter (where longs < 10)")
      res
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "Avg with filter grpBy",
      longsFromCSVDf,
      conf = floatAggConf) {
    frame => frame.createOrReplaceTempView("testTable")
      frame.sparkSession.sql(
        s"""
           | SELECT
           |   avg(longs) filter (where longs < 20)
           | FROM testTable
           |   group by more_longs
           |""".stripMargin)
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "Avg with 2 filter grpBy",
      longsFromCSVDf,
      conf = floatAggConf) {
    frame => frame.createOrReplaceTempView("testTable")
      frame.sparkSession.sql(
        s"""
           | SELECT
           |   avg(longs) filter (where longs < 20),
           |   avg(more_longs) filter (where more_longs < 30)
           | FROM testTable
           |   group by more_longs
           |""".stripMargin)
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
      "Sum with filter grpBy",
      longsFromCSVDf,
      conf = floatAggConf) {
    frame => frame.createOrReplaceTempView("testTable")
      frame.sparkSession.sql(
        s"""
           | SELECT
           |   sum(longs) filter (where longs < 20)
           | FROM testTable
           |   group by more_longs
           |""".stripMargin)
  }

  testMatrixSparkResultsAreEqual("Count with filter", longsFromCSVDf, conf = floatAggConf) {
    frame => val res = frame.selectExpr("count(longs) filter (where longs < 5)")
      res
  }

  testMatrixSparkResultsAreEqual("Max with filter", longsFromCSVDf, conf = enableCsvConf()) {
    frame => val res = frame.selectExpr("max(longs) filter (where longs < 10)")
      res
  }

  if (spark.SPARK_VERSION_SHORT < "3.1.0") {
    // A test that verifies that Distinct with Filter is not supported on the CPU or the GPU.
    testExpectedException[AnalysisException](
        "Avg Distinct with filter - unsupported on CPU and GPU",
        _.getMessage.startsWith(
          "DISTINCT and FILTER cannot be used in aggregate functions at the same time"),
        longsFromCSVDf, conf = floatAggConf) {
      frame => frame.selectExpr("avg(distinct longs) filter (where longs < 5)")
    }
  } else {
    testMatrixSparkResultsAreEqual("Avg Distinct with filter",
      longsFromCSVDf, conf = floatAggConf) {
      frame => frame.selectExpr("avg(distinct longs) filter (where longs < 5)")
    }
  }

  testMatrixSparkResultsAreEqualWithCapture("PartMerge:avg_overflow_cast_dbl",
    veryLargeLongsFromCSVDf,
    conf = floatAggConf, repart = 2) {
    frame => frame.groupBy("large_longs").agg(avg("large_longs"))
  } { (_, gpuPlan) => checkExecPlan(gpuPlan) }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
    testName = "Test NormalizeNansAndZeros(Float)",
    floatWithDifferentKindsOfNansAndZeros,
    conf = enableCsvConf()
      .set(RapidsConf.ENABLE_FLOAT_AGG.key, "true")) {
    frame => frame.groupBy(col("float")).agg(sum(col("int")))
  }

  IGNORE_ORDER_testMatrixSparkResultsAreEqual(
    testName = "Test NormalizeNansAndZeros(Double)",
    doubleWithDifferentKindsOfNansAndZeros,
    conf = enableCsvConf()
      .set(RapidsConf.ENABLE_FLOAT_AGG.key, "true")) {
    frame => frame.groupBy(col("double")).agg(sum(col("int")))
  }

  testMatrixSparkResultsAreEqual("Agg expression with filter avg with nulls",
    nullDf,
    execsAllowedNonGpu = Seq("HashAggregateExec",
      "AggregateExpression", "AttributeReference", "Alias", "Average", "Count", "Cast"),
    conf = nonFinalOnGpuConf, repart = 2) {
    frame => frame.createOrReplaceTempView("testTable")
      frame.sparkSession.sql(
        s"""
           | SELECT
           |   avg(more_longs) filter (where more_longs > 2)
           | FROM testTable
           |   group by longs
           |""".stripMargin)
  }

  testMatrixSparkResultsAreEqual("Agg expression with filter count with nulls",
    nullDf,
    execsAllowedNonGpu = Seq("HashAggregateExec",
      "AggregateExpression", "AttributeReference", "Alias", "Count", "Cast"),
    conf = nonFinalOnGpuConf, repart = 2) {
    frame => frame.createOrReplaceTempView("testTable")
      frame.sparkSession.sql(
        s"""
           | SELECT
           |   count(more_longs) filter (where more_longs > 2)
           | FROM testTable
           |   group by longs
           |""".stripMargin)
  }

  testMatrixSparkResultsAreEqual("Agg expression with filter sum with nulls",
    nullDf,
    execsAllowedNonGpu = Seq("HashAggregateExec",
      "AggregateExpression", "AttributeReference", "Alias", "Sum", "Cast"),
    conf = nonFinalOnGpuConf,
    repart = 2) {
    frame =>
      frame.createOrReplaceTempView("testTable")
      frame.sparkSession.sql(
        s"""
           | SELECT
           |   sum(more_longs) filter (where more_longs > 2)
           | FROM testTable
           |   group by longs
           |""".stripMargin)
  }
}
