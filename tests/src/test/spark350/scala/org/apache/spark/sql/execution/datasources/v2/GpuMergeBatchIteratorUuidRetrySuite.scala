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

/*** spark-rapids-shim-json-lines
{"spark":["350","400","420"],"carryForward":"all"}
{"spark":["410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.execution.datasources.v2

import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.{GpuBoundReference, GpuColumnVector, GpuLeafExpression, GpuLiteral,
  GpuRangeExec, GpuUuid, NoopMetric, RmmSparkRetrySuiteBase, SparkQueryCompareTestSuite,
  SpillableColumnarBatch}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.spill.SpillFramework

import org.apache.spark.SparkConf
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, ExprId}
import org.apache.spark.sql.execution.datasources.v2.GpuMergeRowsExec._
import org.apache.spark.sql.types.{BooleanType, DataType, IntegerType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuMergeBatchIteratorUuidRetrySuite extends RmmSparkRetrySuiteBase {

  override def beforeEach(): Unit = {
    super.beforeEach()
    RmmSpark.getAndResetNumRetryThrow(/* taskId = */ 1)
    RmmSpark.getAndResetNumSplitRetryThrow(/* taskId = */ 1)
  }

  override def afterEach(): Unit = {
    RmmSpark.getAndResetNumRetryThrow(/* taskId = */ 1)
    RmmSpark.getAndResetNumSplitRetryThrow(/* taskId = */ 1)
    super.afterEach()
  }

  /**
   * Leaf expression evaluated right after GpuUuid inside GpuKeep.output so the injected
   * retry OOM is guaranteed to trigger after GpuUuid has already advanced rowOffset.
   */
  private case class GpuInjectRetryOomOnce(shouldInject: Boolean) extends GpuLeafExpression {
    private var injected = false
    override def dataType: DataType = IntegerType
    override def nullable: Boolean = false
    override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
      if (shouldInject && !injected) {
        injected = true
        RmmSpark.forceRetryOOM(
          RmmSpark.getCurrentThreadId, 1, RmmSpark.OomInjectionType.GPU.ordinal, 0)
      }
      GpuLiteral.create(0, IntegerType).columnarEval(batch)
    }
  }

  private def buildBatch(): ColumnarBatch = {
    val table = new Table.TestBuilder()
      .column(Integer.valueOf(1), Integer.valueOf(2), Integer.valueOf(3), Integer.valueOf(4))
      .build()
    withResource(table) { tbl =>
      GpuColumnVector.from(tbl, Array[DataType](IntegerType))
    }
  }

  test("GpuMergeBatchIterator checkpoints and restores GpuUuid on retry OOM") {
    val outputs = Seq(true, false).map { injectOom =>
      val idRef = GpuBoundReference(0, IntegerType, nullable = true)(ExprId(0), "id")
      val insert = GpuKeep(
        GpuLiteral.create(true, BooleanType),
        Seq(
          idRef,
          GpuUuid(42L, doContextCheck = true),
          GpuInjectRetryOomOnce(injectOom)),
        ACTION_INSERT)
      val it = new GpuMergeBatchIterator(
        Array(IntegerType),
        Seq(buildBatch()).iterator,
        isTargetRowPresent = GpuLiteral.create(false, BooleanType),
        isSourceRowPresent = GpuLiteral.create(true, BooleanType),
        matchedInstructionExecs = Nil,
        notMatchedInstructionExecs = Seq(insert),
        notMatchedBySourceInstructionExecs = Nil,
        numOutputRows = NoopMetric,
        numOutputBatches = NoopMetric,
        opTime = NoopMetric,
        mergeMetrics = MergeRowMetrics.NOOP)

      withResource(it.next()) { batch =>
        if (injectOom) {
          assert(RmmSpark.getAndResetNumRetryThrow(/* taskId = */ 1) > 0)
        }
        withResource(batch.column(1).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
          (0 until h.getRowCount.toInt).map(i => h.getUTF8String(i).toString)
        }
      }
    }
    assert(outputs.head === outputs(1))
    assert(outputs.head.toSet.size === 4)
  }

  test("GpuMergeBatchIterator restores GpuUuid on retry OOM during final output readback") {
    val outputs = Seq(true, false).map { injectOom =>
      val idRef = GpuBoundReference(0, IntegerType, nullable = true)(ExprId(0), "id")
      val insert = GpuKeep(
        GpuLiteral.create(true, BooleanType),
        Seq(idRef, GpuUuid(42L, doContextCheck = true)),
        ACTION_INSERT)
      var attempts = 0
      var injected = false
      val it = new GpuMergeBatchIterator(
        Array(IntegerType),
        Seq(buildBatch()).iterator,
        isTargetRowPresent = GpuLiteral.create(false, BooleanType),
        isSourceRowPresent = GpuLiteral.create(true, BooleanType),
        matchedInstructionExecs = Nil,
        notMatchedInstructionExecs = Seq(insert),
        notMatchedBySourceInstructionExecs = Nil,
        numOutputRows = NoopMetric,
        numOutputBatches = NoopMetric,
        opTime = NoopMetric,
        mergeMetrics = MergeRowMetrics.NOOP) {
        override protected[v2] def concatAndMaterializeOutputs(
            pendingOutputs: Seq[SpillableColumnarBatch]): ColumnarBatch = {
          attempts += 1
          if (injectOom && !injected) {
            injected = true
            assert(pendingOutputs.size == 1)
            assert(SpillFramework.stores.deviceStore.spill(Long.MaxValue) > 0)
            RmmSpark.forceRetryOOM(
              RmmSpark.getCurrentThreadId, 1, RmmSpark.OomInjectionType.GPU.ordinal, 0)
          }
          super.concatAndMaterializeOutputs(pendingOutputs)
        }
      }

      withResource(it.next()) { batch =>
        if (injectOom) {
          assert(attempts === 2)
          assert(RmmSpark.getAndResetNumRetryThrow(/* taskId = */ 1) > 0)
        } else {
          assert(attempts === 1)
        }
        withResource(batch.column(1).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
          (0 until h.getRowCount.toInt).map(i => h.getUTF8String(i).toString)
        }
      }
    }
    assert(outputs.head === outputs(1))
    assert(outputs.head.toSet.size === 4)
  }

  private case class GpuInjectRetryOomOnAttempts(
      injectAttempts: Set[Int],
      tag: Int) extends GpuLeafExpression {
    private var attempt = 0
    override def dataType: DataType = IntegerType
    override def nullable: Boolean = false
    override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
      val cur = attempt
      attempt += 1
      if (injectAttempts.contains(cur)) {
        RmmSpark.forceRetryOOM(
          RmmSpark.getCurrentThreadId, 1, RmmSpark.OomInjectionType.GPU.ordinal, 0)
      }
      GpuLiteral.create(tag, IntegerType).columnarEval(batch)
    }
  }

  private def buildMergeBatch(ids: Seq[Int]): ColumnarBatch = {
    val table = new Table.TestBuilder()
      .column(Integer.valueOf(ids.head), Integer.valueOf(ids(1)), Integer.valueOf(ids(2)))
      .column(java.lang.Boolean.TRUE, java.lang.Boolean.TRUE, java.lang.Boolean.FALSE)
      .column(java.lang.Boolean.TRUE, java.lang.Boolean.FALSE, java.lang.Boolean.TRUE)
      .build()
    withResource(table) { tbl =>
      GpuColumnVector.from(tbl, Array[DataType](IntegerType, BooleanType, BooleanType))
    }
  }

  test("GpuMergeBatchIterator restores GpuUuid across multi-batch and all merge branches") {
    val outputs = Seq(true, false).map { injectOom =>
      val idRef = GpuBoundReference(0, IntegerType, nullable = true)(ExprId(0), "id")
      val srcPresentRef = GpuBoundReference(1, BooleanType, nullable = false)(ExprId(1), "src")
      val tgtPresentRef = GpuBoundReference(2, BooleanType, nullable = false)(ExprId(2), "tgt")
      val matchedSplit = GpuSplit(
        GpuLiteral.create(true, BooleanType),
        extraOutput = Seq(
          idRef, GpuUuid(42L, doContextCheck = true), GpuLiteral.create(1, IntegerType)),
        output = Seq(
          idRef, GpuUuid(43L, doContextCheck = true), GpuLiteral.create(2, IntegerType)))
      val notMatchedKeep = GpuKeep(
        GpuLiteral.create(true, BooleanType),
        Seq(idRef, GpuUuid(44L, doContextCheck = true), GpuLiteral.create(3, IntegerType)),
        ACTION_INSERT)
      // Attempt 0 fails batch 1 (rowOffset == 0 -> 0); attempt 2 fails batch 2 (rowOffset > 0)
      val notMatchedBySourceKeep = GpuKeep(
        GpuLiteral.create(true, BooleanType),
        Seq(
          idRef,
          GpuUuid(45L, doContextCheck = true),
          GpuInjectRetryOomOnAttempts(if (injectOom) Set(0, 2) else Set.empty, tag = 4)),
        ACTION_DELETE)

      val it = new GpuMergeBatchIterator(
        Array(IntegerType, BooleanType, BooleanType),
        Seq(buildMergeBatch(Seq(1, 2, 3)), buildMergeBatch(Seq(4, 5, 6))).iterator,
        isTargetRowPresent = tgtPresentRef,
        isSourceRowPresent = srcPresentRef,
        matchedInstructionExecs = Seq(matchedSplit),
        notMatchedInstructionExecs = Seq(notMatchedKeep),
        notMatchedBySourceInstructionExecs = Seq(notMatchedBySourceKeep),
        numOutputRows = NoopMetric,
        numOutputBatches = NoopMetric,
        opTime = NoopMetric,
        mergeMetrics = MergeRowMetrics.NOOP)
      it.initializeNondeterministic(partIndex = 3)

      val rows = it.flatMap { batch =>
        withResource(batch) { b =>
          val ids = withResource(b.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
            (0 until h.getRowCount.toInt).map(h.getInt)
          }
          val uuids = withResource(b.column(1).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
            (0 until h.getRowCount.toInt).map(i => h.getUTF8String(i).toString)
          }
          val tags = withResource(b.column(2).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
            (0 until h.getRowCount.toInt).map(h.getInt)
          }
          ids.indices.map(i => (ids(i), uuids(i), tags(i)))
        }
      }.toVector
      if (injectOom) {
        assert(RmmSpark.getAndResetNumRetryThrow(/* taskId = */ 1) >= 2)
      }
      // Also verify concatAndMaterializeOutputs returns an empty batch safely on empty inputs
      withResource(it.concatAndMaterializeOutputs(Seq.empty)) { empty =>
        assert(empty.numRows() === 0)
        assert(empty.numCols() === 3)
      }
      rows
    }
    assert(outputs.head === outputs(1))
    assert(outputs.head.length === 8)
    assert(outputs.head.map(_._2).toSet.size === 8)
    assert(outputs.head.map { case (id, _, tag) => (id, tag) } === Seq(
      (1, 1), (1, 2), (2, 3), (3, 4),
      (4, 1), (4, 2), (5, 3), (6, 4)))
  }
}

class GpuMergeRowsExecUuidSuite extends SparkQueryCompareTestSuite {

  private def collectIdUuid(
      rdd: RDD[ColumnarBatch]): Array[(Long, String)] = {
    rdd.mapPartitions { iter =>
      iter.flatMap { cb =>
        withResource(cb) { batch =>
          val ids = withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
            (0 until h.getRowCount.toInt).map(h.getLong)
          }
          val uuids = withResource(
            batch.column(1).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
            (0 until h.getRowCount.toInt).map(i => h.getUTF8String(i).toString)
          }
          ids.zip(uuids).iterator
        }
      }
    }.collect()
  }

  test("GpuMergeRowsExec initializes GpuUuid per parent partition across coalesce and union") {
    withGpuSparkSession(spark => {
      val rangePlan = spark.range(0, 64, 1, 4).queryExecution.executedPlan.collectFirst {
        case r: GpuRangeExec => r
      }.get
      val idAttr = rangePlan.output.head
      val uuidAttr = AttributeReference("u", StringType, nullable = false)()
      val insert = GpuKeep(
        GpuLiteral.create(true, BooleanType),
        Seq(idAttr, GpuUuid(42L, doContextCheck = true)),
        ACTION_INSERT)
      val mergeExec = GpuMergeRowsExec(
        isTargetRowPresent = GpuLiteral.create(false, BooleanType),
        isSourceRowPresent = GpuLiteral.create(true, BooleanType),
        matchedInstructions = Nil,
        notMatchedInstructions = Seq(insert),
        notMatchedBySourceInstructions = Nil,
        checkCardinality = false,
        output = Seq(idAttr, uuidAttr),
        child = rangePlan)

      val rdd = mergeExec.executeColumnar()
      assert(rdd.getNumPartitions == 4)
      val base = collectIdUuid(rdd).toMap
      assert(base.size == 64 && base.values.toSet.size == 64)
      assert(collectIdUuid(rdd.coalesce(1)).toMap == base)
      val unioned = collectIdUuid(rdd.union(rdd))
      assert(unioned.length == 128 && unioned.forall { case (id, u) => base(id) == u })
    }, new SparkConf())
  }
}
