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

package org.apache.spark.sql.rapids

import java.io.File
import java.nio.file.Files

import ai.rapids.cudf.Table
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.ProjectAstTestUtils.{collectExpressions, tierReferences}
import com.nvidia.spark.rapids.jni.RmmSpark
import org.mockito.Mockito.{never, spy, verify}

import org.apache.spark.SparkConf
import org.apache.spark.internal.config.EVENT_LOG_CALLSITE_LONG_FORM
import org.apache.spark.sql.Row
import org.apache.spark.sql.catalyst.expressions.{
  Add, Alias, Ascending, AttributeReference, Descending, Literal, NamedExpression,
  NullsFirst, NullsLast, SortOrder}
import org.apache.spark.sql.catalyst.plans.physical.{
  HashPartitioning, PartitioningCollection, RangePartitioning}
import org.apache.spark.sql.execution.{ProjectExec, SortExec}
import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec
import org.apache.spark.sql.functions._
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims._
import org.apache.spark.sql.tests.datagen.DataGenExprShims
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.util.CallSite

class ProjectExprSuite extends SparkQueryCompareTestSuite {
  def forceHostColumnarToGpu(): SparkConf = {
    // turns off BatchScanExec, so we get a CPU BatchScanExec together with a HostColumnarToGpu
    new SparkConf().set("spark.rapids.sql.exec.BatchScanExec", "false")
  }

  test("project metadata matches Spark for aliases and ordering prefixes") {
    val id = AttributeReference("id", LongType, nullable = false)()
    val range = GpuRangeExec(0L, 100L, 1L, 16, Seq(id), 1024L * 1024)
    val key = GpuAlias(GpuRemainder(id, GpuLiteral(10L), failOnError = false), "k")()
    val value = GpuAlias(id, "v")()
    val other = GpuAlias(id, "other")()
    val cpuAlias = Alias(id, "cpu_alias")()
    def cpuAliasOf(alias: GpuAlias): Alias =
      Alias(alias.child, alias.name)(alias.exprId, alias.qualifier, Some(alias.metadata))
    val projections = Seq(
      List[NamedExpression](id),
      List[NamedExpression](value),
      List[NamedExpression](cpuAlias),
      List[NamedExpression](key, value),
      List[NamedExpression](value, key),
      List[NamedExpression](value, other, id),
      List[NamedExpression](key))
    projections.foreach { expressions =>
      val cpuExpressions = expressions.map {
        case alias: GpuAlias => cpuAliasOf(alias)
        case expression => expression
      }
      val project = GpuProjectExec(expressions, range)()
      val expected = ProjectExec(cpuExpressions, range)
      assert(project.outputPartitioning == expected.outputPartitioning)
      assert(project.outputOrdering == expected.outputOrdering)
    }
    // Modulo cannot claim the range's partitioning; a direct alias in the second position can.
    assert(GpuProjectExec(List(key, value), range)().outputPartitioning ==
      RangePartitioning(Seq(SortOrder(value.toAttribute, Ascending)), 16))

    val first = value.toAttribute
    val second = key.toAttribute
    val equivalent = other.toAttribute
    val child = GpuProjectExec(List(value, key, other), range)()
    val ordering = Seq(SortOrder(first, Ascending, NullsLast, Seq(equivalent)),
      SortOrder(second, Descending, NullsFirst, Seq.empty))
    val sorted = GpuSortExec(ordering, false, child, OutOfCoreSort)(ordering)
    val aliasedFirst = GpuAlias(first, "aliased_first")()
    val aliasedSecond = Alias(second, "aliased_second")()
    Seq(
      List[NamedExpression](second),
      List[NamedExpression](first),
      List[NamedExpression](second, first),
      List[NamedExpression](aliasedSecond, aliasedFirst),
      List[NamedExpression](equivalent, second),
      List[NamedExpression](first, equivalent, second)).foreach { expressions =>
      val cpuExpressions = expressions.map {
        case alias: GpuAlias => cpuAliasOf(alias)
        case expression => expression
      }
      val project = GpuProjectExec(expressions, sorted)()
      val expected = ProjectExec(cpuExpressions, sorted)
      // Spark 3.3 retains ordering differently; use the installed version as the contract.
      assert(project.outputPartitioning == expected.outputPartitioning)
      assert(project.outputOrdering == expected.outputOrdering)
    }
  }

  test("project metadata matches Spark for computed expressions and alias candidate limits") {
    val limits = if (isSpark340OrLater) Seq(1, 2) else Seq(100)
    limits.foreach { limit =>
      withSQLConf("spark.sql.optimizer.expressionProjectionCandidateLimit" -> limit.toString) {
        val id = AttributeReference("id", LongType, nullable = false)()
        val range = GpuRangeExec(0L, 100L, 1L, 16, Seq(id), 1024L * 1024)
        val cpuExpression = Add(id, Literal(1L))
        val gpuExpression = GpuAdd(id, GpuLiteral(1L), failOnError = false)()
        val first = GpuAlias(gpuExpression, "first")()
        val second = GpuAlias(gpuExpression, "second")()
        val cpuFirst = Alias(cpuExpression, first.name)(first.exprId)
        val cpuSecond = Alias(cpuExpression, second.name)(second.exprId)
        val shuffled = ShuffleExchangeExec(HashPartitioning(Seq(cpuExpression), 16), range)
        val ordering = Seq(SortOrder(cpuExpression, Ascending, NullsLast, Seq.empty),
          SortOrder(id, Descending, NullsFirst, Seq.empty))
        val sorted = SortExec(ordering, false, shuffled)
        Seq(false, true).foreach { retainOriginal =>
          val gpuExpressions = List[NamedExpression](first, second) ++
            (if (retainOriginal) List(id) else Nil)
          val cpuExpressions = List[NamedExpression](cpuFirst, cpuSecond) ++
            (if (retainOriginal) List(id) else Nil)
          val project = GpuProjectExec(gpuExpressions, sorted)(Some(cpuExpressions))
          val expected = ProjectExec(cpuExpressions, sorted)
          assert(project.expressions == gpuExpressions)
          assert(project.outputPartitioning == expected.outputPartitioning)
          assert(project.outputOrdering == expected.outputOrdering)
          val aggregate = GpuHashAggregateExec(
            requiredChildDistributionExpressions = None,
            groupingExpressions = Seq(id),
            aggregateExpressions = Seq.empty,
            aggregateAttributes = Seq.empty,
            resultExpressions = gpuExpressions,
            child = sorted,
            configuredTargetBatchSize = 1024L * 1024,
            estimatedPreProcessGrowth = 1.0,
            forceSinglePassAgg = false,
            allowSinglePassAgg = true,
            allowNonFullyAggregatedOutput = false,
            skipAggPassReductionRatio = 1.0)(Some(cpuExpressions))
          assert(aggregate.outputPartitioning == expected.outputPartitioning)
          assert(aggregate.outputOrdering.isEmpty)
          assert(aggregate.gpuExpressions == Seq(id) ++ gpuExpressions)
          assert(aggregate.expressions == aggregate.gpuExpressions)
          assert(aggregate.withNewChildren(Seq(range)).asInstanceOf[GpuHashAggregateExec]
            .cpuResultExpressions == aggregate.cpuResultExpressions)
          if (isSpark340OrLater) {
            val candidates = project.outputPartitioning match {
              case PartitioningCollection(partitionings) => partitionings
              case partitioning => Seq(partitioning)
            }
            assert(candidates.size == limit)
            assert(candidates.head == HashPartitioning(Seq(second.toAttribute), 16))
            assert(project.outputOrdering.head.child == second.toAttribute)
            assert(project.outputOrdering.head.sameOrderExpressions.size == limit - 1)
            assert(project.outputOrdering.head.nullOrdering == NullsLast)
          }
        }
      }
    }
  }

  test("project rewrites retain CPU metadata only for unchanged GPU expressions") {
    val id = AttributeReference("id", LongType, nullable = false)()
    val range = GpuRangeExec(0L, 100L, 1L, 16, Seq(id), 1024L * 1024)
    val cpuExpression = Add(id, Literal(1L))
    val first = GpuAlias(GpuAdd(id, GpuLiteral(1L), failOnError = false)(), "first")()
    val second = GpuAlias(id, "second")()
    val cpuFirst = Alias(cpuExpression, first.name)(first.exprId)
    val cpuSecond = Alias(id, second.name)(second.exprId)
    val project = GpuProjectExec(List(first, second), range)(Some(List(cpuFirst, cpuSecond)))
    val shuffled = ShuffleExchangeExec(HashPartitioning(Seq(cpuExpression), 16), range)
    val reordered = project.withProjectList(List(second, first),
      newChild = shuffled, preSplit = false)
    assert(reordered.cpuProjectList.contains(List(cpuSecond, cpuFirst)))
    assert(!reordered.enablePreSplit)
    assert(reordered.child == shuffled)
    assert(project.withNewChildren(Seq(shuffled)).asInstanceOf[GpuProjectExec]
      .cpuProjectList == project.cpuProjectList)
    val expected = ProjectExec(List(cpuSecond, cpuFirst), shuffled)
    assert(reordered.outputPartitioning == expected.outputPartitioning)
    assert(reordered.outputOrdering == expected.outputOrdering)

    val changed = GpuAlias(id, first.name)(first.exprId)
    val replaced = project.withProjectList(List(changed))
    val cpuChanged = Alias(id, changed.name)(changed.exprId)
    assert(replaced.cpuProjectList.exists(_.size == 1))
    assert(replaced.cpuProjectList.get.head.asInstanceOf[Alias].child == id)
    val changedExpected = ProjectExec(List(cpuChanged), range)
    assert(replaced.outputPartitioning == changedExpected.outputPartitioning)
    assert(replaced.outputOrdering == changedExpected.outputOrdering)
  }

  test("GPU project and range retain distinct creation sites under their timing wrappers") {
    val conf = new SparkConf().set(RapidsConf.OP_TIME_TRACKING_RDD_ENABLED.key, "true")
    withGpuSparkSession({ spark =>
      val sc = spark.sparkContext
      val prevLongForm = sc.conf.getOption(EVENT_LOG_CALLSITE_LONG_FORM.key)
      sc.conf.set(EVENT_LOG_CALLSITE_LONG_FORM, false)
      try {
        val df = spark.range(10).selectExpr("id + 1")
        assert(df.collect().map(_.getLong(0)).toSeq == (1L to 10L))
        val plan = df.queryExecution.executedPlan
        val rdd = plan.collectFirst { case p: GpuProjectExec => p.executeColumnar() }.get
        val wrappers = (rdd +: rdd.getNarrowAncestors).collect {
          case t: GpuOpTimeTrackingRDD[_] => t
        }
        val sites = wrappers.map(_.prev.creationSite)
        assert(sites.map(_.shortForm).distinct.size >= 2)
        assert(sites.map(_.longForm).distinct.size >= 2)
        wrappers.foreach { t =>
          assert(t.scope == t.prev.scope)
          assert(t.creationSite.shortForm == s"Timing for ${t.prev.creationSite.shortForm}")
          assert(t.creationSite.longForm.startsWith(s"Timing wrapper for RDD ${t.prev.id};"))
          assert(t.creationSite.longForm.endsWith(t.prev.creationSite.longForm))
        }
        assert(sc.getLocalProperty(CallSite.SHORT_FORM) == null)
        assert(sc.getLocalProperty(CallSite.LONG_FORM) == null)
      } finally {
        prevLongForm match {
          case Some(v) => sc.conf.set(EVENT_LOG_CALLSITE_LONG_FORM.key, v)
          case None => sc.conf.remove(EVENT_LOG_CALLSITE_LONG_FORM)
        }
      }
    }, conf)
  }

  test("rand is okay") {
    // We cannot test that the results are exactly equal because our random number
    // generator is not identical to spark, so just make sure it does not crash
    // and all of the numbers are in the proper range
    withGpuSparkSession(session => {
      val df = nullableFloatCsvDf(session)
      val data = df.select(col("floats"), rand().as("RANDOM")).collect()
      data.foreach(row => {
        val d = row.getDouble(1)
        assert(d < 1.0)
        assert(d >= 0.0)
      })
    }, conf = enableCsvConf())
  }

  private def buildProjectBatch(): SpillableColumnarBatch = {
    val projectTable = new Table.TestBuilder()
        .column(5L, null.asInstanceOf[java.lang.Long], 3L, 1L)
        .column(6L.asInstanceOf[java.lang.Long], 7L, 8L, 9L)
        .build()
    withResource(projectTable) { tbl =>
      val cb = GpuColumnVector.from(tbl, Seq(LongType, LongType).toArray[DataType])
      spy(SpillableColumnarBatch(cb, -1))
    }
  }

  test("basic retry") {
    RmmSpark.currentThreadIsDedicatedToTask(0)
    try {
      val expr = GpuAlias(GpuAdd(
        GpuBoundReference(0, LongType, true)(NamedExpression.newExprId, "a"),
        GpuBoundReference(1, LongType, true)(NamedExpression.newExprId, "b"), false)(),
        "ret")()
      val sb = buildProjectBatch()

      RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = GpuProjectExec.projectAndCloseWithRetrySingleBatch(sb, Seq(expr))
      withResource(result) { cb =>
        assertResult(4)(cb.numRows)
        assertResult(1)(cb.numCols)
        val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
        withResource(gcv.getBase.copyToHost()) { hcv =>
          assert(!hcv.isNull(0))
          assertResult(11L)(hcv.getLong(0))
          assert(hcv.isNull(1))
          assert(!hcv.isNull(2))
          assertResult(11L)(hcv.getLong(2))
          assert(!hcv.isNull(3))
          assertResult(10L)(hcv.getLong(3))
        }
      }
    } finally {
      RmmSpark.removeCurrentDedicatedThreadAssociation(0)
    }
  }

  test("tiered retry") {
    RmmSpark.currentThreadIsDedicatedToTask(0)
    try {
      val a = AttributeReference("a", LongType)()
      val b = AttributeReference("b", LongType)()
      val simpleAdd = GpuAdd(a, b, false)()
      val fullAdd = GpuAlias(GpuAdd(simpleAdd, simpleAdd, false)(), "ret")()
      val tp = GpuBindReferences.bindGpuReferencesTiered(Seq(fullAdd), Seq(a, b), new SQLConf(),
        Map.empty)
      val sb = buildProjectBatch()

      RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 0)
      val result = tp.projectAndCloseWithRetrySingleBatch(sb)
      withResource(result) { cb =>
        assertResult(4)(cb.numRows)
        assertResult(1)(cb.numCols)
        val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
        withResource(gcv.getBase.copyToHost()) { hcv =>
          assert(!hcv.isNull(0))
          assertResult(22L)(hcv.getLong(0))
          assert(hcv.isNull(1))
          assert(!hcv.isNull(2))
          assertResult(22L)(hcv.getLong(2))
          assert(!hcv.isNull(3))
          assertResult(20L)(hcv.getLong(3))
        }
      }
    } finally {
      RmmSpark.removeCurrentDedicatedThreadAssociation(0)
    }
  }

  test("AST retry with split") {
    RmmSpark.currentThreadIsDedicatedToTask(0)
    try {
      val sb = buildProjectBatch()
      val astExpression = GpuProjectAstExpression(GpuAdd(
        GpuBoundReference(0, LongType, true)(NamedExpression.newExprId, "a"),
        GpuBoundReference(1, LongType, true)(NamedExpression.newExprId, "b"), false)())
      val expr = GpuAlias(astExpression, "ret")()
      val tieredProject = GpuTieredProject(Seq(Seq(expr)))
      withResource(astExpression) { _ =>
        RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
          RmmSpark.OomInjectionType.GPU.ordinal, 0)
        val result = tieredProject.projectAndCloseStreamingWithSplitRetry(sb)
        withResource(result.next()) { cb =>
          assertResult(2)(cb.numRows)
          assertResult(1)(cb.numCols)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
          withResource(gcv.getBase.copyToHost()) { hcv =>
            assert(!hcv.isNull(0))
            assertResult(11L)(hcv.getLong(0))
            assert(hcv.isNull(1))
          }
        }

        withResource(result.next()) { cb =>
          assertResult(2)(cb.numRows)
          assertResult(1)(cb.numCols)
          val gcv = cb.column(0).asInstanceOf[GpuColumnVector]
          withResource(gcv.getBase.copyToHost()) { hcv =>
            assert(!hcv.isNull(0))
            assertResult(11L)(hcv.getLong(0))
            assert(!hcv.isNull(1))
            assertResult(10L)(hcv.getLong(1))
          }
        }
        assert(!result.hasNext)
      }
    } finally {
      RmmSpark.removeCurrentDedicatedThreadAssociation(0)
    }
  }

  test("tiered project preserves multi-level CSE with simple regular arithmetic") {
    val a = AttributeReference("a", LongType)()
    val b = AttributeReference("b", LongType)()
    val c = AttributeReference("c", LongType)()
    val d = AttributeReference("d", LongType)()
    val e = AttributeReference("e", LongType)()
    val f = AttributeReference("f", LongType)()
    def shared: GpuAdd = GpuAdd(a, b, failOnError = false)()
    def intermediate: GpuMultiply = GpuMultiply(shared, c)()
    def ast(expression: GpuExpression, name: String): GpuAlias =
      GpuAlias(GpuProjectAstExpression(expression), name)()
    // [AST((a+b)*c+d) AS first, AST((a+b)*c+e) AS second,
    //  AST(a+b) AS shared_first, AST(a+b) AS shared_second, greatest(a+b, f) AS regular]
    val expressions = Seq(
      ast(GpuAdd(intermediate, d, failOnError = false)(), "first"),
      ast(GpuAdd(intermediate, e, failOnError = false)(), "second"),
      ast(shared, "shared_first"),
      ast(shared, "shared_second"),
      GpuAlias(GpuGreatest(Seq(shared, f)), "regular")())

    val tiered = GpuBindReferences.bindGpuReferencesTieredNoMetrics(
      expressions, Seq(a, b, c, d, e, f), new SQLConf(), enableAst = true)

    // After CSE:
    // tier 0: [a+b AS t1]
    // tier 1: [t1*c AS t2]
    // tier 2: [t2+d AS first, t2+e AS second,
    //          t1 AS shared_first, t1 AS shared_second, greatest(t1, f) AS regular]
    val astExpressionTiers = tiered.exprTiers.map(
      collectExpressions[GpuProjectAstExpression])
    assertResult(3)(tiered.exprTiers.size)
    assert(astExpressionTiers.flatten.isEmpty)
    assertResult(1)(collectExpressions[GpuAdd](tiered.exprTiers.head).size)
    val products = collectExpressions[GpuMultiply](tiered.exprTiers(1))
    assertResult(1)(products.size)
    assertResult(1)(tierReferences(products.head).size)
    assertResult(2)(collectExpressions[GpuAdd](tiered.exprTiers.last).size)
    // Final references: [t2, t2, t1, t1, t1] (distinct: {t2, t1}).
    val finalReferences = tiered.exprTiers.last.flatMap(tierReferences)
    assertResult(5)(finalReferences.size)
    assertResult(2)(finalReferences.map(_.exprId).distinct.size)
  }

  test("AST compiled expression closes at task completion") {
    val astExpression = spy(GpuProjectAstExpression(GpuAdd(
      GpuBoundReference(0, LongType, true)(NamedExpression.newExprId, "a"),
      GpuBoundReference(1, LongType, true)(NamedExpression.newExprId, "b"), false)()))
    try {
      TestUtils.withMockTaskContext(completesTask = true) {
        withResource(buildProjectBatch()) { spillableBatch =>
          withResource(spillableBatch.getColumnarBatch()) { inputBatch =>
            withResource(GpuProjectExec.project(
              inputBatch, Seq(GpuAlias(astExpression, "sum")()))) { _ => }
          }
        }
        verify(astExpression, never()).close()
      }
      verify(astExpression).close()
    } finally {
      astExpression.close()
    }
  }

  test("multiple multi-output AST JIT groups retry and preserve output order and nulls") {
    val left = GpuBoundReference(0, LongType, nullable = true)(
      NamedExpression.newExprId, "a")
    val right = GpuBoundReference(1, LongType, nullable = true)(
      NamedExpression.newExprId, "b")
    def shared = GpuAdd(left, GpuLiteral(1L, LongType), failOnError = false)()
    def shiftedRight = GpuAdd(right, GpuLiteral(1L, LongType), failOnError = false)()
    val jitExpressions = Seq(
      GpuAstJitExpression(GpuMultiply(shared, right, failOnError = false)(), groupId = 0),
      GpuAstJitExpression(GpuMultiply(shiftedRight, left, failOnError = false)(), groupId = 1),
      GpuAstJitExpression(GpuMultiply(shared, left, failOnError = false)(), groupId = 0),
      GpuAstJitExpression(GpuMultiply(shiftedRight, right, failOnError = false)(), groupId = 1))
    val expressions = Seq(
      GpuAlias(jitExpressions.head, "right_product")(),
      GpuAlias(jitExpressions(1), "shifted_right_times_left")(),
      GpuAlias(jitExpressions(2), "left_product")(),
      GpuAlias(jitExpressions(3), "shifted_right_times_right")())

    def assertColumn(result: ColumnarBatch, index: Int, expected: Seq[Option[Long]]): Unit = {
      val column = result.column(index).asInstanceOf[GpuColumnVector]
      withResource(column.getBase.copyToHost()) { hostColumn =>
        expected.zipWithIndex.foreach {
          case (None, row) => assert(hostColumn.isNull(row))
          case (Some(value), row) => assertResult(value)(hostColumn.getLong(row))
        }
      }
    }

    RmmSpark.currentThreadIsDedicatedToTask(0)
    try {
      withResource(jitExpressions) { _ =>
        TestUtils.withMockTaskContext(completesTask = true) {
          val spillableBatch = buildProjectBatch()
          RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
            RmmSpark.OomInjectionType.GPU.ordinal, 0)
          withResource(GpuProjectExec.projectAndCloseWithRetrySingleBatch(
              spillableBatch, expressions)) { result =>
            assertResult(4)(result.numCols())
            assertColumn(result, 0, Seq(Some(36L), None, Some(32L), Some(18L)))
            assertColumn(result, 1, Seq(Some(35L), None, Some(27L), Some(10L)))
            assertColumn(result, 2, Seq(Some(30L), None, Some(12L), Some(2L)))
            assertColumn(result, 3, Seq(Some(42L), Some(56L), Some(72L), Some(90L)))
          }
        }
      }
    } finally {
      RmmSpark.removeCurrentDedicatedThreadAssociation(0)
    }
  }

  testSparkResultsAreEqual("Test literal values in select", mixedFloatDf) {
    frame =>
      frame.select(col("floats"),
        lit(100), lit("hello, world!"),
        lit(BigDecimal(1234567890123L, 6)), lit(BigDecimal(0L)), lit(BigDecimal(1L, -3)),
        lit(BigDecimal(-2.12314e-8)),
        lit(BigDecimal("-123456789012345678901234567890")),
        lit(Decimal(BigDecimal("123456789012345678901234567890123"), 38, 5)),
        lit(Array(1, 2, 3, 4, 5)), lit(Array(1.2, 3.4, 5.6)),
        lit(Array("a", "b", null, "")),
        lit(Array(Array(1, 2), null, Array(3, 4))),
        lit(Array(Array(Array(1, 2), Array(2, 3), null), null)),
        DataGenExprShims.exprToColumn(
          Literal.create(Array(Row(1, "s1"), Row(2, "s2"), null),
            ArrayType(StructType(
              Array(StructField("id", IntegerType), StructField("name", StringType)))))),
        DataGenExprShims.exprToColumn(
          Literal.create(List(BigDecimal(123L, 2), BigDecimal(-1444L, 2)),
          ArrayType(DecimalType(10, 2)))),
        DataGenExprShims.exprToColumn(
          Literal.create(List(BigDecimal("1234567890123456789012345678")),
          ArrayType(DecimalType(30, 2))))
      )
          .selectExpr("*", "array(null)", "array(array(null))", "array()")
  }

  testSparkResultsAreEqual("project time", frameFromParquet("timestamp-date-test.parquet"),
    conf = forceHostColumnarToGpu()) {
    frame => frame.select("time")
  }

  // test GpuRowToColumnarExec + GpuProjectExec + GpuColumnarToRowExec
  testSparkResultsAreEqual("project decimal with row source", mixedDf(_),
    conf = new SparkConf(), repart = 0) {
    frame => frame.select("decimals")
  }

  // test HostColumnarToGpu + GpuProjectExec + GpuColumnarToRowExec
  test("project decimal with columnar source") {
    val dir = Files.createTempDirectory("spark-rapids-test").toFile
    val path = new File(dir,
      s"HostColumnarToGpu-${System.currentTimeMillis()}.parquet").getAbsolutePath

    try {
      withCpuSparkSession(spark => mixedDf(spark).write.parquet(path), new SparkConf())

      val createDF = (ss: SparkSession) => ss.read.parquet(path)
      val fun = (df: DataFrame) => df.withColumn("dec", df("decimals")).select("dec")
      val conf = new SparkConf()
          .set("spark.rapids.sql.exec.FileSourceScanExec", "false")
          .set(RapidsConf.TEST_ALLOWED_NONGPU.key, "FileSourceScanExec")
      val (fromCpu, fromGpu) = runOnCpuAndGpu(createDF, fun, conf, repart = 0)
      compareResults(false, 0.0, fromCpu, fromGpu)
    } finally {
      dir.delete()
    }
  }

  testSparkResultsAreEqual("getMapValue", frameFromParquet("map_of_strings.snappy.parquet")) {
    frame => frame.selectExpr("mapField['foo']")
  }
}
