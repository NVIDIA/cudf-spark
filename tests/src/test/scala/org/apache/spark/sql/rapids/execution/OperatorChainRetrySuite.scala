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

import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.{GpuBuildRight, GpuColumnVector, NoopMetric, RapidsConf,
  RmmSparkRetrySuiteBase}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.chain.{OperatorChainRule, ReshapeSemantics}
import com.nvidia.spark.rapids.jni.RmmSpark
import org.apache.commons.lang3.SerializationUtils

import org.apache.spark.broadcast.Broadcast
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference}
import org.apache.spark.sql.catalyst.plans.LeftOuter
import org.apache.spark.sql.catalyst.plans.physical.IdentityBroadcastMode
import org.apache.spark.sql.execution.{LeafExecNode, SparkPlan}
import org.apache.spark.sql.execution.exchange.BroadcastExchangeExec
import org.apache.spark.sql.types.IntegerType
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Drives the compiled chain pipeline DIRECTLY on the test thread under injected
 * `GpuRetryOOM` — the coverage the full-query GPU suite cannot provide: there the chain runs
 * on Spark's executor task thread, so a driver-thread injection never reaches its retry
 * blocks (the injected OOM is routed per-thread). The analysis and compile still exercise
 * the production eligibility and binding paths over a REAL plan tree whose broadcast
 * exchanges carry real `SerializeConcatHostBuffersDeserializeBatch` payloads; only the
 * pipeline iteration is hand-fed. No plugin session — `RmmSparkRetrySuiteBase` provides RMM,
 * the spill framework, and the task-1 thread association without `spark.plugins`, so the
 * plugin's own RMM init cannot double-initialize.
 */
class OperatorChainRetrySuite extends RmmSparkRetrySuiteBase {
  private val taskId = 1L
  private var spark: SparkSession = null

  override def afterEach(): Unit = {
    try {
      RmmSpark.getAndResetNumRetryThrow(taskId)
      Option(spark).foreach(_.stop())
      spark = null
    } finally {
      super.afterEach()
    }
  }

  /** A plan leaf the analyzer walks and the exchange stubs stand on; never executed. */
  private case class LeafStub(override val output: Seq[Attribute]) extends LeafExecNode {
    override protected def doExecute(): RDD[InternalRow] =
      throw new UnsupportedOperationException("LeafStub is not executed")
    override protected def doExecuteColumnar(): RDD[ColumnarBatch] =
      throw new UnsupportedOperationException("LeafStub is not executed")
  }

  /**
   * A broadcast payload the step factories accept: serialize the GPU batch to host buffers
   * and run the SAME round trip `GpuBroadcastExchangeExecBase.makeBroadcastBatch` performs,
   * so `getBroadcastBatch` reads a real `SerializeConcatHostBuffersDeserializeBatch`. The
   * payload is tagged with `buildAttrs` — the join's own right-key/value attributes.
   */
  private def broadcastPayload(
      keys: Seq[Int],
      values: Seq[Int],
      buildAttrs: Seq[Attribute]): Broadcast[Any] = {
    val table = new Table.TestBuilder()
        .column(keys.map(_.asInstanceOf[java.lang.Integer]): _*)
        .column(values.map(_.asInstanceOf[java.lang.Integer]): _*)
        .build()
    val batch = withResource(table) { t =>
      GpuColumnVector.from(t, Array[org.apache.spark.sql.types.DataType](IntegerType,
        IntegerType))
    }
    // The broadcast payload's attributes and the exchange child's output must be the SAME
    // AttributeReference instances as the join's rightKeys: the adapter binds the join's
    // rightKeys against the build-side output by ExprId.
    val buffer = withResource(new SerializeBatchDeserializeHostBuffer(batch)) { obj =>
      SerializationUtils.clone(obj)
    }
    // `GpuColumnVector.from` copies each column to a NEW device vector owning its own
    // ref; close the batch once the (deep-cloned) host buffer no longer needs it.
    batch.close()
    val payload = GpuBroadcastExchangeExecBase.makeBroadcastBatch(
      Array(buffer), buildAttrs, NoopMetric, NoopMetric, NoopMetric, spark.sessionState.conf)
    spark.sparkContext.broadcast(payload.asInstanceOf[Any])
  }

  /** One broadcast exchange whose future is pre-completed with the payload; no job runs. */
  private def exchangeStub(
      buildAttrs: Seq[Attribute],
      payload: Broadcast[Any]): GpuBroadcastExchangeExec = {
    val child = LeafStub(buildAttrs)
    val mode = IdentityBroadcastMode
    val cpu = BroadcastExchangeExec(mode, child)
    new GpuBroadcastExchangeExec(mode, child)(cpu) {
      override lazy val materializationFuture = {
        val f = new GpuBroadcastExchangeExecBase.BroadcastFuture[Broadcast[Any]]()
        f.complete(payload)
        f
      }
    }
  }

  /**
   * The real plan tree for a 2-dim pure left-outer chain: `spine LEFT d1 LEFT d2`, the
   * analyzer's TOP being the last dim lookup. Both dims probe SPINE columns (d1 keys fa,
   * d2 keys fb), so every key source resolves FactStream and the chain is eligible with an
   * identity fact axis.
   */
  private def buildChainTree(): GpuBroadcastHashJoinExec = {
    val fa = AttributeReference("fa", IntegerType, nullable = false)()
    val fb = AttributeReference("fb", IntegerType, nullable = false)()
    val fc = AttributeReference("fc", IntegerType, nullable = false)()
    val k1 = AttributeReference("k1", IntegerType, nullable = false)()
    val v1 = AttributeReference("v1", IntegerType, nullable = false)()
    val k2 = AttributeReference("k2", IntegerType, nullable = false)()
    val v2 = AttributeReference("v2", IntegerType, nullable = false)()

    val spine = LeafStub(Seq(fa, fb, fc))
    val b1 = broadcastPayload(Seq(1, 3, 5), Seq(111, 333, 555), Seq(k1, v1))
    val b2 = broadcastPayload(Seq(10, 40), Seq(1010, 4040), Seq(k2, v2))
    val ex1 = exchangeStub(Seq(k1, v1), b1)
    val ex2 = exchangeStub(Seq(k2, v2), b2)

    def dimJoin(left: SparkPlan, ex: GpuBroadcastExchangeExec, key: AttributeReference,
        buildKey: AttributeReference): GpuBroadcastHashJoinExec =
      GpuBroadcastHashJoinExec(
        Seq(key), Seq(buildKey), LeftOuter, GpuBuildRight, None, left, ex, false)

    val d1 = dimJoin(spine, ex1, fa, k1)
    val d2 = dimJoin(d1, ex2, fb, k2)
    d2
  }

  private def collectInt(batch: ColumnarBatch, col: Int, row: Int): Option[Int] = {
    val gpuColumn = batch.column(col).asInstanceOf[GpuColumnVector]
    withResource(gpuColumn.getBase.copyToHost()) { hostColumn =>
      if (hostColumn.isNull(row)) None else Some(hostColumn.getInt(row))
    }
  }

  test("forced GpuRetryOOM retries through the compiled chain pipeline") {
    spark = SparkSession.builder()
        .master("local[1]")
        .appName(this.getClass.getSimpleName)
        .getOrCreate()
    val top = buildChainTree()
    val shape = OperatorChainRule.analyze(top) match {
      case Right(s) => s
      case Left(r) => fail(s"expected an eligible pure left-outer chain, got ${r.reason}")
    }
    assert(shape.links.head.reshape == ReshapeSemantics.Preserving1to1,
      "the retry test drives the pure left-outer shape (identity fact axis)")
    val factories = ChainPipelineCompiler.compile(shape).getOrElse(
      fail("the chain shape must compile through the adapters"))

    val joinOptions = RapidsConf.getJoinOptions(spark.sessionState.conf, 1L * 1024 * 1024)
    val spineTable = new Table.TestBuilder()
        .column(1.asInstanceOf[java.lang.Integer], 2, 3, 4)
        .column(10.asInstanceOf[java.lang.Integer], 20, 30, 40)
        .column(100.asInstanceOf[java.lang.Integer], 200, 300, 400)
        .build()
    val spineBatch = withResource(spineTable) { t =>
      GpuColumnVector.from(t, Array[org.apache.spark.sql.types.DataType](IntegerType,
        IntegerType, IntegerType))
    }

    val iterator = new ChainPipelineIterator(
      Iterator.single(spineBatch),
      shape.spine.output,
      factories,
      // Output = spine (fa, fb, fc) then d1 (k1, v1) then d2 (k2, v2).
      Array(IntegerType, IntegerType, IntegerType, IntegerType, IntegerType, IntegerType,
        IntegerType),
      hasFactJoin = false,
      bindingSources = Array(0, 0, 0, 1, 1, 2, 2),
      bindingColumns = Array(0, 1, 2, 0, 1, 0, 1),
      joinOptions,
      NoopMetric,
      NoopMetric)

    RmmSpark.getAndResetNumRetryThrow(taskId)
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    val batches = withResource(iterator) { it =>
      it.toList
    }
    val rows = batches.flatMap { cb =>
      withResource(cb) { batch =>
        (0 until batch.numRows()).map(row => (
          collectInt(batch, 0, row).get, collectInt(batch, 4, row),
          collectInt(batch, 6, row)))
      }
    }
    assertResult(4)(rows.length)
    // Spine rows keep their 1:1 shape (fa 2 and 4 miss d1's keys 1,3,5; fb 20 and 30 miss
    // d2's keys 10,40) — the retried run must match the unretried join truth.
    val byFa = rows.sortBy(_._1)
    assert(byFa == Seq((1, Some(111), Some(1010)), (2, None, None), (3, Some(333), None),
      (4, None, Some(4040))), s"the retried chain output must match the join truth, got $byFa")
    val retries = RmmSpark.getAndResetNumRetryThrow(taskId)
    assert(retries >= 1, s"the injected GpuRetryOOM must land inside a chain retry block, " +
      s"got $retries retry throws")
  }
}
