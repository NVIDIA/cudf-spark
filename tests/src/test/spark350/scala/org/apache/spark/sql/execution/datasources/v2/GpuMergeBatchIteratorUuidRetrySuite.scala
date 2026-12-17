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
  GpuRangeExec, GpuUuid, NoopMetric, RmmSparkRetrySuiteBase, SparkQueryCompareTestSuite}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark

import org.apache.spark.SparkConf
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, ExprId}
import org.apache.spark.sql.execution.datasources.v2.GpuMergeRowsExec._
import org.apache.spark.sql.types.{BooleanType, DataType, IntegerType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuMergeBatchIteratorUuidRetrySuite extends RmmSparkRetrySuiteBase {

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
}

class GpuMergeRowsExecUuidSuite extends SparkQueryCompareTestSuite {

  private def collectIdUuid(
      rdd: org.apache.spark.rdd.RDD[ColumnarBatch]): Array[(Long, String)] = {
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
