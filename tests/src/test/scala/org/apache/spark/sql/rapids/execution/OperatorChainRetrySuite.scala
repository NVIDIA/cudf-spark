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

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, DataInputStream}

import ai.rapids.cudf.{HostMemoryBuffer, JCudfSerialization, Table}
import com.nvidia.spark.rapids.{CoalesceReadOption, GpuBindReferences, GpuBuildRight,
  GpuColumnVector, GpuMetric, GpuShuffledHashJoinExec, NoopMetric, RapidsConf,
  RmmSparkRetrySuiteBase, SerializedTableColumn}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.chain.{BroadcastJoinChainAdapter, GuardedTaskStep,
  OperatorChainRule, ReshapeSemantics, SizedShuffledStepFactory, TaskChainStep,
  TaskChainStepFactory}
import com.nvidia.spark.rapids.jni.{GpuRetryOOM, RmmSpark}
import org.apache.commons.lang3.SerializationUtils

import org.apache.spark.broadcast.Broadcast
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference}
import org.apache.spark.sql.catalyst.plans.{Inner, LeftOuter}
import org.apache.spark.sql.catalyst.plans.physical.IdentityBroadcastMode
import org.apache.spark.sql.execution.{LeafExecNode, SparkPlan}
import org.apache.spark.sql.execution.exchange.BroadcastExchangeExec
import org.apache.spark.sql.rapids.GpuAdd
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
   * A leaf serving a pre-built columnar batch, for a shuffled build side the step's
   * `openTask` actually reads.
   */
  private case class TableLeaf(
      override val output: Seq[Attribute],
      batches: RDD[ColumnarBatch]) extends LeafExecNode {
    override protected def doExecute(): RDD[InternalRow] =
      throw new UnsupportedOperationException("TableLeaf is not row-executed")
    override protected def doExecuteColumnar(): RDD[ColumnarBatch] = batches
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

  /**
   * The shuffled-link variant of the retry shape: an INNER `GpuShuffledHashJoinExec`
   * opener whose build side is a `TableLeaf` serving a real 2-row columnar batch, plus
   * one BHJ dim lookup above. The SHJ step's build is materialized from the build plan's
   * columnar RDD at open time (the stock join's single-batch coalescing goal), so the
   * retry must survive an OOM inside that build WITHOUT splitting and replay the whole
   * chain with identical output. The build RDD iterator is re-obtained per retry through
   * `buildIterOf`, so a replayed open re-reads the same single partition.
   */
  test("forced GpuRetryOOM retries through the shuffled-spine chain pipeline") {
    spark = SparkSession.builder()
        .master("local[1]")
        .appName(this.getClass.getSimpleName)
        .getOrCreate()
    val fa = AttributeReference("fa", IntegerType, nullable = false)()
    val fb = AttributeReference("fb", IntegerType, nullable = false)()
    val k1 = AttributeReference("k1", IntegerType, nullable = false)()
    val v1 = AttributeReference("v1", IntegerType, nullable = false)()

    // Build side of the SHJ: a 2-row table leaf whose columnar RDD yields the build
    // batch the partition-zipped factory consumes.
    val buildTable = new Table.TestBuilder()
        .column(1.asInstanceOf[java.lang.Integer], 3)
        .column(11.asInstanceOf[java.lang.Integer], 33)
        .build()
    val buildBatch = withResource(buildTable) { t =>
      GpuColumnVector.from(t, Array[org.apache.spark.sql.types.DataType](IntegerType,
        IntegerType))
    }
    // The build side is a plain table leaf (NO exchange wrapper): pulling a
    // ShuffledBatchRDD iterator needs a real TaskContext the retry suite's dedicated task
    // thread does not provide, and the eligibility does not require an exchange — the
    // step consumes the build plan's columnar partition iterator directly. The template
    // batch below is deep-cloned per open through the SAME serialize round trip the
    // broadcast payload takes, and the template itself closes with the spine batch at the
    // end of the test (both refcounts were taken by the wrappers that read them).
    val buildLeaf = TableLeaf(Seq(k1, v1),
      spark.sparkContext.parallelize(Seq(buildBatch), numSlices = 1))
    val shj = GpuShuffledHashJoinExec(
      Seq(fa), Seq(k1), Inner, GpuBuildRight, None, LeafStub(Seq(fa, fb)), buildLeaf,
      CoalesceReadOption(spark.sessionState.conf), false)(Seq(fa), Seq(k1))

    // One BHJ dim lookup above the SHJ opener probing the spine's fb column. The dim's
    // rightKeys must be the SAME AttributeReference instances the broadcast payload and
    // the exchange child carry (the adapter binds the rightKeys against the build output
    // by ExprId).
    val k2 = AttributeReference("k2", IntegerType, nullable = false)()
    val v2 = AttributeReference("v2", IntegerType, nullable = false)()
    val b2 = broadcastPayload(Seq(10, 40), Seq(1010, 4040), Seq(k2, v2))
    val ex2 = exchangeStub(Seq(k2, v2), b2)
    val dim = GpuBroadcastHashJoinExec(
      Seq(fb), Seq(ex2.output.head), LeftOuter, GpuBuildRight, None, shj, ex2, false)

    val shape = OperatorChainRule.analyze(dim) match {
      case Right(s) => s
      case Left(r) => fail(s"expected an eligible shuffled-spine chain, got ${r.reason}")
    }
    assert(shape.links.head.reshape == ReshapeSemantics.Reshaping,
      "the shuffled opener reshapes the spine")
    val factories = ChainPipelineCompiler.compile(shape).getOrElse(
      fail("the shuffled-spine chain must compile through the adapters"))

    val joinOptions = RapidsConf.getJoinOptions(spark.sessionState.conf, 1L * 1024 * 1024)
    val spineTable = new Table.TestBuilder()
        .column(1.asInstanceOf[java.lang.Integer], 2, 3, 4)
        .column(10.asInstanceOf[java.lang.Integer], 20, 30, 40)
        .build()
    val spineBatch = withResource(spineTable) { t =>
      GpuColumnVector.from(t, Array[org.apache.spark.sql.types.DataType](IntegerType,
        IntegerType))
    }

    // The SHJ factory is partition-zipped: hand the pipeline a per-open build iterator.
    // `buildIterOf` re-runs on EVERY openTask call (a by-name parameter), so a retry's
    // replayed step-open re-reads the same partition. The single-partition build batch is
    // DEEP-CLONED per open (an iterator over a shared batch would hand the retry a batch
    // the first open's close destroyed); the clone matches how a real partition iterator
    // yields fresh batches.
    val buildRdd = shape.links.head.buildSide.executeColumnar()
    val buildBatchTemplate = buildRdd.iterator(buildRdd.partitions(0),
      org.apache.spark.TaskContext.get()).next()
    val buildIterOf: Int => Iterator[ColumnarBatch] = _ => {
      // The SAME round trip makeBroadcastBatch performs: serialize the template batch to
      // host buffers, deep-clone, and materialize a FRESH device batch (the template's
      // columns die with the first open's close, so every open needs its own copy).
      val cloned = withResource(
        new SerializeBatchDeserializeHostBuffer(buildBatchTemplate)) { obj =>
        SerializationUtils.clone(obj)
      }
      val serialized = GpuBroadcastExchangeExecBase.makeBroadcastBatch(
        Array(cloned), Seq(k1, v1), NoopMetric, NoopMetric, NoopMetric,
        spark.sessionState.conf)
      Iterator.single(serialized.batch.getColumnarBatch())
    }
    // buildBatchTemplate closes AFTER the pipeline iterator: the by-name buildIterOf
    // serializes the template per open (the serialized copy owns its own refs), so the
    // template's own refs only close at the end — after the iterator closed every cloned
    // build batch.
    val iterator = new ChainPipelineIterator(
      Iterator.single(spineBatch),
      shape.spine.output,
      factories,
      // Output = spine (fa, fb) then the SHJ build (k1, v1) then d2 (k2, v2).
      Array(IntegerType, IntegerType, IntegerType, IntegerType, IntegerType, IntegerType),
      hasFactJoin = true,
      bindingSources = Array(0, 0, 1, 1, 2, 2),
      bindingColumns = Array(0, 1, 0, 1, 0, 1),
      joinOptions,
      NoopMetric,
      NoopMetric,
      buildIterOf = buildIterOf)

    RmmSpark.getAndResetNumRetryThrow(taskId)
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    val batches = try {
      iterator.toList
    } finally {
      iterator.close()
      buildBatchTemplate.close()
    }
    val rows = batches.flatMap { cb =>
      withResource(cb) { batch =>
        (0 until batch.numRows()).map(row => (
          collectInt(batch, 0, row).get, collectInt(batch, 3, row),
          collectInt(batch, 5, row)))
      }
    }
    // Inner SHJ keeps spine rows 1 and 3 (their fa matches the build keys 1, 3); the dim
    // probes fb = 10 and 30 against keys 10, 40 — the retried output must equal the
    // unretried join truth.
    val byFa = rows.sortBy(_._1)
    assert(byFa == Seq((1, Some(11), Some(1010)), (3, Some(33), None)),
      s"the retried shuffled-spine chain output must match the join truth, got $byFa")
    val retries = RmmSpark.getAndResetNumRetryThrow(taskId)
    assert(retries >= 1, s"the injected GpuRetryOOM must land inside a chain retry block, " +
      s"got $retries retry throws")
  }

  /**
   * The H2b-seam replay contract: the pipeline's build provider hands `openTask` a FULL
   * partition iterator on EVERY open — including an OOM retry's replayed one — even though
   * the zipped iterator is single-pass. The seam's `ChainBuildPartitionBuffer` drains the
   * partition into HOST spillable results once (no eager GPU deserialization — the
   * P0-1 change) and every replay re-derives fresh batches from the retained host
   * buffers. This test drives the buffer directly: two replays yield IDENTICAL row
   * content, and the retained shape stays host-side (no `GpuColumnVector` conversion at
   * buffer time — a serialized single-column batch passes through untouched).
   */
  /**
   * A real host-serialized single-column build batch (the production shuffle shape the
   * `ChainBuildPartitionBuffer`'s host-only retention path takes), paired with the backing
   * `HostMemoryBuffer` whose refcount the leak assertions read: after the buffer's close
   * (and after a failed drain) the refcount must be 0 — every retained
   * `SpillableHostConcatResult` closed exactly once.
   */
  private def serializedBuildBatch(): (ColumnarBatch, HostMemoryBuffer) = {
    val table = new Table.TestBuilder()
        .column(1.asInstanceOf[java.lang.Integer], 3)
        .column(11.asInstanceOf[java.lang.Integer], 33)
        .build()
    val outStream = new ByteArrayOutputStream()
    try {
      JCudfSerialization.writeToStream(table, outStream, 0, table.getRowCount)
    } finally {
      table.close()
    }
    val dIn = new DataInputStream(new ByteArrayInputStream(outStream.toByteArray))
    val header = new JCudfSerialization.SerializedTableHeader(dIn)
    closeOnExcept(HostMemoryBuffer.allocate(header.getDataLen, false)) { hostBuffer =>
      JCudfSerialization.readTableIntoBuffer(dIn, header, hostBuffer)
      (SerializedTableColumn.from(header, hostBuffer), hostBuffer)
    }
  }

  /**
   * One-shot NON-retryable failure in front of a real factory: the FIRST open throws a
   * plain `RuntimeException` (the cert gate's BLOCKING-1 leak path — a failure that
   * bypasses every retry/OMO teardown branch), every later open delegates.
   */
  private class BoomOnceFactory(under: TaskChainStepFactory) extends TaskChainStepFactory {
    var throws = 0
    override def openTask(opTime: GpuMetric,
        buildIter: => Iterator[ColumnarBatch]): TaskChainStep = {
      if (throws == 0) {
        throws += 1
        throw new RuntimeException("injected: non-retryable open failure")
      }
      under.openTask(opTime, buildIter)
    }
  }

  /**
   * One-shot retryable OOM in front of a real factory: the FIRST open throws `GpuRetryOOM`,
   * every later open delegates (the retry's replayed open must reach the real factory).
   */
  private class OomOnceFactory(under: TaskChainStepFactory) extends TaskChainStepFactory {
    var throws = 0
    var opens = 0
    override def openTask(opTime: GpuMetric,
        buildIter: => Iterator[ColumnarBatch]): TaskChainStep = {
      if (throws == 0) {
        throws += 1
        throw new GpuRetryOOM("injected: retryable OOM during a later factory's open")
      }
      opens += 1
      under.openTask(opTime, buildIter)
    }
  }

  test("chain build buffer closes retained host results on success and drain failure") {
    spark = SparkSession.builder()
        .master("local[1]")
        .appName(this.getClass.getSimpleName)
        .getOrCreate()
    // SUCCESS path: drain, replay (consume + close the views), then close the buffer —
    // the retained host-serialized result must release its spillable host buffer. Scala
    // 2.12's `Either.foreach` is right-biased, so a `foreach(_.foreach(_.close()))`
    // teardown skips the Left host results entirely and leaks them (refcount stays 1).
    val (okBatch, okHostBuf) = serializedBuildBatch()
    val okBuffer = new ChainBuildPartitionBuffer(Iterator.single(okBatch), 0)
    try {
      okBuffer.replay.toList.foreach(_.close())
    } finally {
      okBuffer.close()
    }
    assert(okHostBuf.getRefCount == 0,
      s"the retained host buffer must be released after close, got rc=${okHostBuf.getRefCount}")
    // DRAIN-FAILURE path: the second next() throws mid-drain — the partial buffer's host
    // results must release too (the task then fails into Spark's own retry).
    val (failBatch, failHostBuf) = serializedBuildBatch()
    val boom = new RuntimeException("drain failure injection")
    val failing = new Iterator[ColumnarBatch] {
      private var yielded = false
      override def hasNext: Boolean = true
      override def next(): ColumnarBatch =
        if (!yielded) {
          yielded = true
          failBatch
        } else {
          throw boom
        }
    }
    val thrown = intercept[RuntimeException] {
      new ChainBuildPartitionBuffer(failing, 0)
    }
    assert(thrown.getMessage.contains("drain failure injection"),
      s"the drain failure must surface as-is, got $thrown")
    assert(failHostBuf.getRefCount == 0,
      s"the failed drain must release the buffered host buffer, " +
        s"got rc=${failHostBuf.getRefCount}")
  }

  test("preopened step survives a later factory's retryable OOM open") {
    spark = SparkSession.builder()
        .master("local[1]")
        .appName(this.getClass.getSimpleName)
        .getOrCreate()
    val top = buildChainTree()
    val shape = OperatorChainRule.analyze(top) match {
      case Right(s) => s
      case Left(r) => fail(s"expected an eligible pure left-outer chain, got ${r.reason}")
    }
    val factories = ChainPipelineCompiler.compile(shape).getOrElse(
      fail("the chain shape must compile through the adapters"))
    // Slot 0's real dim step opens NOW and rides the preopened array — the same shape the
    // sized opener's zip-time hook produces (the production preopened step is a sized
    // opener; this pins the teardown contract generically over any preopened step). A
    // retryable OOM in a LATER factory's open must leave the preopened step LIVE: the
    // retry's replayed open reuses it (its native hash is task-scoped, never rebuilt).
    val joinOptions = RapidsConf.getJoinOptions(spark.sessionState.conf, 1L * 1024 * 1024)
    val realDim1 = factories(0).openTask(NoopMetric, Iterator.empty)
    val guarded = new GuardedTaskStep(realDim1)
    val flakyDim2 = new OomOnceFactory(factories(1))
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
      Seq(factories(0), flakyDim2),
      Array(IntegerType, IntegerType, IntegerType, IntegerType, IntegerType, IntegerType,
        IntegerType),
      hasFactJoin = false,
      bindingSources = Array(0, 0, 0, 1, 1, 2, 2),
      bindingColumns = Array(0, 1, 2, 0, 1, 0, 1),
      joinOptions,
      NoopMetric,
      NoopMetric,
      preopened = Array(Some(guarded), None))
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
    // The retried output must equal the join truth (the same shape the first test pins).
    val byFa = rows.sortBy(_._1)
    assert(byFa == Seq((1, Some(111), Some(1010)), (2, None, None), (3, Some(333), None),
      (4, None, Some(4040))), s"the retried output must match the join truth, got $byFa")
    assert(flakyDim2.throws == 1, s"the retryable OOM must fire once, got ${flakyDim2.throws}")
    assert(flakyDim2.opens == 1, s"the retried open must open the dim exactly once, " +
      s"got ${flakyDim2.opens}")
    // The iterator's close owns both steps exactly once (the guarded wrapper recorded it).
    assert(guarded.timesClosed == 1, s"the preopened step must close exactly once at " +
      s"iterator close, got ${guarded.timesClosed}")
  }

  test("preopened step closes on an empty spine partition (cert gate BLOCKING-1)") {
    spark = SparkSession.builder()
        .master("local[1]")
        .appName(this.getClass.getSimpleName)
        .getOrCreate()
    val top = buildChainTree()
    val shape = OperatorChainRule.analyze(top) match {
      case Right(s) => s
      case Left(r) => fail(s"expected an eligible pure left-outer chain, got ${r.reason}")
    }
    val factories = ChainPipelineCompiler.compile(shape).getOrElse(
      fail("the chain shape must compile through the adapters"))
    val joinOptions = RapidsConf.getJoinOptions(spark.sessionState.conf, 1L * 1024 * 1024)
    // The empty-spine path: `setupNextGatherer` never runs (the stream has no batches), so
    // `ensureStepsOpen` never fires and `close()` used to see `steps == Seq.empty` — the
    // preopened zip-time step (a real HashBuild + LazySpillableColumnarBatch in
    // production) leaked with ZERO closes. The preopened step must start live at
    // construction so the close owns it on every path.
    val realDim1 = factories(0).openTask(NoopMetric, Iterator.empty)
    val guarded = new GuardedTaskStep(realDim1)
    val iterator = new ChainPipelineIterator(
      Iterator.empty,
      shape.spine.output,
      Seq(factories(0), factories(1)),
      Array(IntegerType, IntegerType, IntegerType, IntegerType, IntegerType, IntegerType,
        IntegerType),
      hasFactJoin = false,
      bindingSources = Array(0, 0, 0, 1, 1, 2, 2),
      bindingColumns = Array(0, 1, 2, 0, 1, 0, 1),
      joinOptions,
      NoopMetric,
      NoopMetric,
      preopened = Array(Some(guarded), None))
    assert(iterator.isEmpty, "the empty spine must produce no batches")
    iterator.close()
    assert(guarded.timesClosed == 1, s"the preopened step must close exactly once on " +
      s"the empty-spine path, got ${guarded.timesClosed}")
  }

  test("preopened step closes on a non-OOM open failure (cert gate BLOCKING-1)") {
    spark = SparkSession.builder()
        .master("local[1]")
        .appName(this.getClass.getSimpleName)
        .getOrCreate()
    val top = buildChainTree()
    val shape = OperatorChainRule.analyze(top) match {
      case Right(s) => s
      case Left(r) => fail(s"expected an eligible pure left-outer chain, got ${r.reason}")
    }
    val factories = ChainPipelineCompiler.compile(shape).getOrElse(
      fail("the chain shape must compile through the adapters"))
    val joinOptions = RapidsConf.getJoinOptions(spark.sessionState.conf, 1L * 1024 * 1024)
    // The non-OOM failure path: a later factory's openTask throws a PLAIN
    // RuntimeException — not an OOM, so neither the retry machinery nor the OOM catch in
    // `prepareJoinBatch` fires; `ensureStepsOpen` propagates and `close()` used to see
    // `steps == Seq.empty`, leaking the preopened zip-time step. It must be closed exactly
    // once by the failure teardown.
    val realDim1 = factories(0).openTask(NoopMetric, Iterator.empty)
    val guarded = new GuardedTaskStep(realDim1)
    val boomDim2 = new BoomOnceFactory(factories(1))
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
      Seq(factories(0), boomDim2),
      Array(IntegerType, IntegerType, IntegerType, IntegerType, IntegerType, IntegerType,
        IntegerType),
      hasFactJoin = false,
      bindingSources = Array(0, 0, 0, 1, 1, 2, 2),
      bindingColumns = Array(0, 1, 2, 0, 1, 0, 1),
      joinOptions,
      NoopMetric,
      NoopMetric,
      preopened = Array(Some(guarded), None))
    val thrown = intercept[RuntimeException] {
      iterator.toList
    }
    assert(thrown.getMessage.contains("non-retryable open failure"),
      s"the non-OOM failure must surface as-is, got $thrown")
    iterator.close()
    assert(boomDim2.throws == 1, s"the open must fail exactly once, got ${boomDim2.throws}")
    assert(guarded.timesClosed == 1, s"the preopened step must close exactly once on " +
      s"the non-OOM failure path, got ${guarded.timesClosed}")
  }

  test("zero-copy boundary emits the input spine column instances (no axis-0 gather)") {
    spark = SparkSession.builder()
        .master("local[1]")
        .appName(this.getClass.getSimpleName)
        .getOrCreate()
    val top = buildChainTree()
    val shape = OperatorChainRule.analyze(top) match {
      case Right(s) => s
      case Left(r) => fail(s"expected an eligible pure left-outer chain, got ${r.reason}")
    }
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
    val spineCols = (0 until 3).map(spineBatch.column(_).asInstanceOf[GpuColumnVector])
    val iterator = new ChainPipelineIterator(
      Iterator.single(spineBatch),
      shape.spine.output,
      factories,
      Array(IntegerType, IntegerType, IntegerType, IntegerType, IntegerType, IntegerType,
        IntegerType),
      hasFactJoin = false,
      bindingSources = Array(0, 0, 0, 1, 1, 2, 2),
      bindingColumns = Array(0, 1, 2, 0, 1, 0, 1),
      joinOptions,
      NoopMetric,
      NoopMetric)
    val batches = withResource(iterator) { it =>
      it.toList
    }
    // Every spine row keeps its 1:1 LO shape (a match or an unmatched row) — the chain's
    // fact axis stays IDENTITY over the 4 spine rows, so the boundary takes the zero-copy
    // branch: the spine columns are bound OUT of the native gather (which deep-copies
    // them) and the output carries the INPUT batch's own GpuColumnVector instances via
    // incRefCount. Object identity is the mechanism pin: a restored axis-0 gather would
    // emit fresh gathered vectors and fail these checks.
    assert(batches.length == 1, s"one 4-row spine batch emits one boundary batch, " +
      s"got ${batches.length}")
    val out = batches.head
    try {
      assertResult(4)(out.numRows())
      (0 until 3).foreach { i =>
        assert(out.column(i) eq spineCols(i),
          s"output spine column $i must be the input batch's own instance (zero-copy), " +
            "not a gathered copy")
      }
    } finally {
      out.close()
    }
  }

  test("forced GpuRetryOOM retries through the sized chain-mode hash build") {
    spark = SparkSession.builder()
        .master("local[1]")
        .appName(this.getClass.getSimpleName)
        .getOrCreate()
    val fa = AttributeReference("fa", IntegerType, nullable = false)()
    val fb = AttributeReference("fb", IntegerType, nullable = false)()
    val k1 = AttributeReference("k1", IntegerType, nullable = false)()
    val v1 = AttributeReference("v1", IntegerType, nullable = false)()
    val buildTable = new Table.TestBuilder()
        .column(1.asInstanceOf[java.lang.Integer], 3)
        .column(11.asInstanceOf[java.lang.Integer], 33)
        .build()
    val buildBatch = withResource(buildTable) { t =>
      GpuColumnVector.from(t, Array[org.apache.spark.sql.types.DataType](IntegerType,
        IntegerType))
    }
    val spineOutput = Seq(fa, fb)
    val rightOutput = Seq(k1, v1)
    // The build-side key projection must ALLOCATE GPU memory: the armed GpuRetryOOM fires
    // on the retry scope's first GPU allocation, and a bare bound-reference projection
    // over one key allocates nothing — the injection would then fall through to the native
    // `HashBuild.build`'s catch, whose borrowed-column double close corrupts refcounts (a
    // jni-side defect reported to the jni lane, not fixable in this repo's scope). A
    // `k1 + k1` GpuAdd forces a real device alloc inside the projection, so the OOM lands
    // in the retry-wrapped projection — the SAME zip-time build scope the blocker covers.
    val allocKey = GpuAdd(k1, k1, failOnError = false)()
    val factory = new SizedShuffledStepFactory(
      LeftOuter,
      GpuBindReferences.bindGpuReferencesNoMetrics(Seq(fa), spineOutput),
      GpuBindReferences.bindGpuReferencesNoMetrics(Seq(allocKey), rightOutput),
      GpuHashJoin.compareNullsEqual(LeftOuter, Seq(allocKey)),
      1,
      spineOutput,
      rightOutput,
      Seq(fa),
      Seq(allocKey),
      None,
      1L << 30,
      3.0,
      CoalesceReadOption(spark.sessionState.conf),
      new RapidsConf(spark.sessionState.conf).joinOuterMagnificationThreshold,
      NoopMetric,
      NoopMetric,
      NoopMetric,
      Map(GpuMetric.CONCAT_TIME -> NoopMetric, GpuMetric.OP_TIME_LEGACY -> NoopMetric))
    // The sized chain-mode build (probe-key projection, native hash build, fallback
    // stats) runs at ZIP time — outside every other retry block — so it must carry its
    // own: the injected GpuRetryOOM lands inside that build scope (the probe-key
    // projection — the first GPU allocation of the build work) and the retry re-runs the
    // whole build idempotently instead of failing the task. The injection cannot target
    // `nativeHashBuildCreate` itself: the native build's failure unwind runs
    // `JoinChain.HashBuild.build`'s catch, which closes each borrowed key column AND the
    // retained table (a jni-side double close of a ref it does not own — reported to the
    // jni owner, not fixable in this repo's scope).
    RmmSpark.getAndResetNumRetryThrow(taskId)
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    val step = factory.openPrepared(NoopMetric, buildBatch, None)
    try {
      assert(step.magnification >= 1.0,
        s"the rebuilt step must carry a sane magnification, got ${step.magnification}")
    } finally {
      step.close()
    }
    val retries = RmmSpark.getAndResetNumRetryThrow(taskId)
    assert(retries >= 1, s"the injected GpuRetryOOM must land inside the sized build's " +
      s"retry block, got $retries retry throws")
  }

  test("broadcast step openTask caches the build stats per broadcast payload (P2-3)") {
    spark = SparkSession.builder()
        .master("local[1]")
        .appName(this.getClass.getSimpleName)
        .getOrCreate()
    // The same broadcast payload + key binding must yield the same magnification WITHOUT
    // re-running `JoinBuildSideStats.fromTable`'s distinct-count GPU kernel per task: the
    // P2-3 cache records the stats on the first open and serves every later open of the
    // same payload. The cache content is asserted directly (the fromTable work is a GPU
    // reduction + sync no counter can observe here).
    val top = buildChainTree()
    val shape = OperatorChainRule.analyze(top) match {
      case Right(s) => s
      case Left(r) => fail(s"expected an eligible pure left-outer chain, got ${r.reason}")
    }
    val factories = ChainPipelineCompiler.compile(shape).getOrElse(
      fail("the chain shape must compile through the adapters"))
    val spineBatch = withResource(new Table.TestBuilder()
        .column(1.asInstanceOf[java.lang.Integer], 2)
        .column(10.asInstanceOf[java.lang.Integer], 20)
        .column(100.asInstanceOf[java.lang.Integer], 200)
        .build()) { t =>
      GpuColumnVector.from(t, Array[org.apache.spark.sql.types.DataType](IntegerType,
        IntegerType, IntegerType))
    }
    // Two SEPARATE step factories over the SAME compiled link share the broadcast
    // payload; each openTask would run distinctCount without the cache.
    val factory0 = factories(0)
    val step0 = factory0.openTask(NoopMetric, Iterator.empty)
    val step1 = factory0.openTask(NoopMetric, Iterator.empty)
    step0.close()
    step1.close()
    val cacheKeyCount = BroadcastJoinChainAdapter.statsCacheSize
    assert(cacheKeyCount >= 1, s"the first open must record the build stats in the " +
      s"cache, got $cacheKeyCount cached entries")
    // A second open (a new task's step, the same payload) must NOT grow the cache: the
    // stats ride the first entry.
    val step2 = factory0.openTask(NoopMetric, Iterator.empty)
    step2.close()
    withClue("a later open of the same payload must reuse the cached stats") {
      assertResult(cacheKeyCount)(BroadcastJoinChainAdapter.statsCacheSize)
    }
    // Spot parity: the cached magnification equals the fromTable truth for this payload
    // (3 distinct keys of 3 rows => magnification 1.0).
    assert(step0.magnification == 1.0, s"expected a 1:1 dim magnification, " +
      s"got ${step0.magnification}")
    // The spine batch closes with the iterator-less usage here.
    spineBatch.close()
  }

  test("host build buffer replays the partition on every open (H2b seam)") {
    spark = SparkSession.builder()
        .master("local[1]")
        .appName(this.getClass.getSimpleName)
        .getOrCreate()
    val k1 = AttributeReference("k1", IntegerType, nullable = false)()
    val v1 = AttributeReference("v1", IntegerType, nullable = false)()
    val buildTable = new Table.TestBuilder()
        .column(1.asInstanceOf[java.lang.Integer], 3)
        .column(11.asInstanceOf[java.lang.Integer], 33)
        .build()
    val buildBatch = withResource(buildTable) { t =>
      GpuColumnVector.from(t, Array[org.apache.spark.sql.types.DataType](IntegerType,
        IntegerType))
    }

    // The buffered side must arrive in the SERIALIZED single-column shape the real
    // shuffle path produces (`SpillableHostConcatResult.from` requires it): run the same
    // serialize round trip the other tests use, then hand the wrapper batch to the
    // buffer — the P0-1 seam's host-only retention path. The source batch closes right
    // after the serialize (the clone owns its own refs).
    val serialized = {
      val obj = new SerializeBatchDeserializeHostBuffer(buildBatch)
      val cloned = try {
        SerializationUtils.clone(obj)
      } finally {
        obj.close()
      }
      buildBatch.close()
      cloned
    }
    val hostBatch = GpuBroadcastExchangeExecBase.makeBroadcastBatch(
      Array(serialized), Seq(k1, v1), NoopMetric, NoopMetric, NoopMetric,
      spark.sessionState.conf).batch.getColumnarBatch()
    val buffer = new ChainBuildPartitionBuffer(Iterator.single(hostBatch), 0)
    try {
      val first = buffer.replay.toList
      val second = buffer.replay.toList
      assert(first.map(_.numRows()) == second.map(_.numRows()),
        "the replay must carry the same row count")
      def colSum(batches: Seq[ColumnarBatch], col: Int): Long =
        batches.flatMap { cb =>
          withResource(cb) { b =>
            (0 until b.numRows()).map { r =>
              val gpu = b.column(col).asInstanceOf[GpuColumnVector]
              withResource(gpu.getBase.copyToHost()) { h =>
                if (h.isNull(r)) 0L else h.getInt(r).toLong
              }
            }
          }
        }.sum
      assert(colSum(first, 0) == colSum(second, 0),
        "the second open must read the SAME build rows the first open read")
    } finally {
      buffer.close()
    }
  }
}
