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

package org.apache.spark.sql.rapids.execution

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{ColumnVector, Rmm}
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetryNoSplit
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.shims.ShimBinaryExecNode
import com.nvidia.spark.rapids.spill.SpillFramework

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference, Expression}
import org.apache.spark.sql.catalyst.plans.{Inner, JoinType}
import org.apache.spark.sql.execution.{LeafExecNode, SparkPlan}
import org.apache.spark.sql.types.IntegerType
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuDriverlessBroadcastStreamFirstRetrySuite extends RmmSparkRetrySuiteBase {
  private val taskId = 1
  private val streamKey = AttributeReference("sk", IntegerType, nullable = false)()
  private val buildKey = AttributeReference("bk", IntegerType, nullable = false)()

  private case class TestLeafExec(override val output: Seq[Attribute]) extends LeafExecNode {
    override protected def doExecute(): RDD[InternalRow] =
      throw new UnsupportedOperationException("TestLeafExec is not executable")
  }

  private case class TestHashJoinExec(
      leftKeys: Seq[Expression],
      rightKeys: Seq[Expression],
      joinType: JoinType,
      buildSide: GpuBuildSide,
      override val condition: Option[Expression],
      left: SparkPlan,
      right: SparkPlan) extends ShimBinaryExecNode with GpuHashJoin {
    override lazy val allMetrics: Map[String, GpuMetric] = Map.empty

    override protected def doExecute(): RDD[InternalRow] =
      throw new UnsupportedOperationException("TestHashJoinExec is not executable")

    override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] =
      throw new UnsupportedOperationException("TestHashJoinExec is not executable")
  }

  override def afterEach(): Unit = {
    RmmSpark.getAndResetNumRetryThrow(taskId)
    RmmSpark.getAndResetNumSplitRetryThrow(taskId)
    super.afterEach()
  }

  private def intBatch(values: Int*): ColumnarBatch = {
    withResource(ColumnVector.fromInts(values: _*)) { col =>
      new ColumnarBatch(Array(GpuColumnVector.from(col.incRefCount(), IntegerType)),
        values.length)
    }
  }

  test("spilled prefetched stream batch can spill built side during retry OOM on restore") {
    val allocated = Rmm.getTotalBytesAllocated
    val joinExec = TestHashJoinExec(
      Seq(streamKey),
      Seq(buildKey),
      Inner,
      GpuBuildRight,
      condition = None,
      TestLeafExec(Seq(streamKey)),
      TestLeafExec(Seq(buildKey)))
    val joinOptions = JoinOptions(
      strategy = JoinStrategy.INNER_HASH_WITH_POST,
      buildSideSelection = JoinBuildSideSelection.FIXED,
      targetSize = 1024L * 1024L,
      logCardinalityEnabled = false,
      sizeEstimateThreshold = 0.0)

    var builtDeviceBytes = 0L
    var spilledBuiltDuringRestore = 0L
    val streamBatches = Seq(() => intBatch(1, 2, 3), () => intBatch(3, 4)).iterator.map(_())
    val joined = GpuDriverlessBroadcastHashJoinExec.runStreamBeforeBuild[SpillableColumnarBatch](
      streamBatches,
      cb => closeOnExcept(cb)(
        SpillableColumnarBatch(_, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)),
      (sb: SpillableColumnarBatch) => withResource(sb) { spilled =>
        // At the moment stream.next() restores the spilled first stream batch, the built batch
        // inside doJoinWithSpillableBuilt must already be spillable so RMM OOM retry can evict it.
        spilledBuiltDuringRestore = SpillFramework.stores.deviceStore.spill(Long.MaxValue)
        RmmSpark.getAndResetNumRetryThrow(taskId)
        RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 2,
          RmmSpark.OomInjectionType.GPU.ordinal, 0)
        val restored = withRetryNoSplit[ColumnarBatch](spilled.getColumnarBatch())
        assert(RmmSpark.getAndResetNumRetryThrow(taskId) >= 2)
        restored
      },
      () => {
        // Force the already-prefetched first stream batch out to host memory during openBuild.
        assert(SpillFramework.stores.deviceStore.spill(Long.MaxValue) > 0)
        val built = intBatch(2, 3, 5)
        builtDeviceBytes = GpuColumnVector.getTotalDeviceMemoryUsed(built)
        assert(builtDeviceBytes > 0)
        built
      },
      _ => () => ()) { (built, combinedStream) =>
      joinExec.doJoinWithSpillableBuilt(
        built,
        combinedStream,
        joinOptions,
        NoopMetric,
        NoopMetric,
        NoopMetric,
        NoopMetric,
        allowBuiltSpillingBeforeStream = true)
    }

    val matchedKeys = ArrayBuffer.empty[Int]
    while (joined.hasNext) {
      withResource(joined.next()) { outBatch =>
        withResource(GpuColumnVector.extractBases(outBatch).head.copyToHost()) { hostCol =>
          (0 until outBatch.numRows()).foreach { i =>
            matchedKeys += hostCol.getInt(i)
          }
        }
      }
    }
    assert(spilledBuiltDuringRestore >= builtDeviceBytes,
      s"Built batch ($builtDeviceBytes B) was not spillable when restoring first stream batch")
    assert(matchedKeys.sorted.toSeq == Seq(2, 3, 3))
    assert(Rmm.getTotalBytesAllocated == allocated)
  }
}
