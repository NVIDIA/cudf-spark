/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, DataInputStream, EOFException}
import java.math.RoundingMode

import ai.rapids.cudf.{ColumnVector, Cuda, DType, HostMemoryBuffer, JCudfSerialization, Rmm, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.io.async.TrafficController
import com.nvidia.spark.rapids.jni.{GpuSplitAndRetryOOM, RmmSpark}
import com.nvidia.spark.rapids.jni.kudo.{KudoTable, KudoTableHeader}
import com.nvidia.spark.rapids.spill.SpillFramework
import org.scalatest.BeforeAndAfterEach
import org.scalatest.concurrent.{Signaler, ThreadSignaler, TimeLimits}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Seconds, Span}

import org.apache.spark.SparkConf
import org.apache.spark.sql.rapids.GpuShuffleEnv
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.types.{DataType, DecimalType, DoubleType, IntegerType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch


class GpuShuffleCoalesceSuite extends AnyFunSuite with BeforeAndAfterEach with TimeLimits {
  var rapidsConf = new RapidsConf(Map[String, String]())

  private def buildBatch(): ColumnarBatch = {
    withResource(new Table.TestBuilder()
        .column(5, null.asInstanceOf[java.lang.Integer], 3, 1, 1, 1, 1, 1, 1, 1)
        .column("five", "two", null, null, "one", "one", "one", "one", "one", "one")
        .column(5.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        .decimal64Column(-3, RoundingMode.UNNECESSARY ,
          5.1, null, 3.3, 4.4e2, 0, -2.1e-1, 1.111, 2.345, null, 1.23e3)
        .build()) { table =>
      GpuColumnVector.from(table, Array(IntegerType, StringType, DoubleType,
        DecimalType(DType.DECIMAL64_MAX_PRECISION, 3)))
    }
  }

  /**
   * Retrieves the underlying column vectors for a batch. It increments the reference counts for
   * them if needed so the results need to be closed.
   */
  private def extractColumnVectors(batch: ColumnarBatch): Array[ColumnVector] = {
    if (TestUtils.isBatchPacked(batch)) {
      val packedColumn = batch.column(0).asInstanceOf[GpuPackedTableColumn]
      val table = packedColumn.getContiguousTable.getTable
      // The contiguous table is still responsible for closing these columns.
      (0 until table.getNumberOfColumns).map(i => table.getColumn(i).incRefCount()).toArray
    } else if (GpuCompressedColumnVector.isBatchCompressed(batch)) {
      val compressedColumn = batch.column(0).asInstanceOf[GpuCompressedColumnVector]
      val descr = compressedColumn.getTableMeta.bufferMeta.codecBufferDescrs(0)
      val codec = TableCompressionCodec.getCodec(
        descr.codec, TableCompressionCodec.makeCodecConfig(rapidsConf))
      withResource(codec.createBatchDecompressor(100 * 1024 * 1024L,
        Cuda.DEFAULT_STREAM)) { decompressor =>
        compressedColumn.getTableBuffer.incRefCount()
        decompressor.addBufferToDecompress(compressedColumn.getTableBuffer,
          compressedColumn.getTableMeta.bufferMeta)
        withResource(decompressor.finishAsync()) { outputBuffers =>
          val outputBuffer = outputBuffers.head
          // There should be only one
          withResource(
            MetaUtils.getTableFromMeta(outputBuffer, compressedColumn.getTableMeta)) { table =>
            (0 until table.getNumberOfColumns).map(i => table.getColumn(i).incRefCount()).toArray
          }
        }
      }
    } else {
      GpuColumnVector.extractBases(batch).map(_.incRefCount())
    }
  }

  private def compareBatches(expected: ColumnarBatch, actual: ColumnarBatch): Unit = {
    assertResult(expected.numRows)(actual.numRows)
    withResource(extractColumnVectors(expected)) { expectedColumns =>
      withResource(extractColumnVectors(actual)) { actualColumns =>
        assertResult(expectedColumns.length)(actualColumns.length)
        expectedColumns.zip(actualColumns).foreach { case (expected, actual) =>
          if (expected.getRowCount == 0) {
            assertResult(expected.getType)(actual.getType)
          } else {
            withResource(expected.equalToNullAware(actual)) { compareVector =>
              withResource(compareVector.all()) { compareResult =>
                assert(compareResult.getBoolean)
              }
            }
          }
        }
      }
    }
  }

  private def createSparkConf(): SparkConf = {
    new SparkConf()
        .set(RapidsConf.SHUFFLE_COMPRESSION_CODEC.key, "none")
        .set(RapidsConf.SHUFFLE_KUDO_WRITE_MODE.key, "GPU")
        .set(RapidsConf.SHUFFLE_KUDO_READ_MODE.key, "GPU")
  }

  private def createGpuPartitioning(partitionIndices: Array[Int]): GpuPartitioning = {
    new GpuPartitioning {
      override val numPartitions: Int = partitionIndices.length
    }
  }

  private def serializeBatchesToStream(
      serializedPartitions: Array[ColumnarBatch],
      dataTypes: Array[org.apache.spark.sql.types.DataType]): Array[Byte] = {
    val byteOutputStream = new java.io.ByteArrayOutputStream()
    val serializerMetrics = Map(
      "dataSize" -> com.nvidia.spark.rapids.NoopMetric,
      "shuffleSerTime" -> com.nvidia.spark.rapids.NoopMetric,
      "shuffleSerCopyBufferTime" -> com.nvidia.spark.rapids.NoopMetric
    ).withDefaultValue(com.nvidia.spark.rapids.NoopMetric)
    val serializer = new GpuColumnarBatchSerializer(serializerMetrics, dataTypes,
      RapidsConf.ShuffleKudoMode.GPU, true, false)
    withResource(serializer.newInstance().serializeStream(byteOutputStream)) {
      serializationStream =>
        serializedPartitions.foreach { batch =>
          serializationStream.writeKey(0)
          serializationStream.writeValue(batch)
        }
    }
    byteOutputStream.toByteArray
  }

  private def deserializeStreamToIterator(
      serializedData: Array[Byte],
      dataTypes: Array[org.apache.spark.sql.types.DataType]):
      Iterator[ColumnarBatch] = {
    val serializerMetrics = Map(
      "dataSize" -> com.nvidia.spark.rapids.NoopMetric,
      "shuffleSerTime" -> com.nvidia.spark.rapids.NoopMetric,
      "shuffleSerCopyBufferTime" -> com.nvidia.spark.rapids.NoopMetric
    ).withDefaultValue(com.nvidia.spark.rapids.NoopMetric)
    val serializer = new GpuColumnarBatchSerializer(serializerMetrics, dataTypes,
      RapidsConf.ShuffleKudoMode.GPU, true, false)
    val byteInputStream = new java.io.ByteArrayInputStream(serializedData)
    val deserializationStream = serializer.newInstance().deserializeStream(byteInputStream)
    deserializationStream.asKeyValueIterator.map(_._2).asInstanceOf[Iterator[ColumnarBatch]]
  }

  private def createMetricsMap(): Map[String, GpuMetric] = {
    Map(
      GpuMetric.CONCAT_TIME -> com.nvidia.spark.rapids.NoopMetric,
      GpuMetric.NUM_INPUT_BATCHES -> com.nvidia.spark.rapids.NoopMetric,
      GpuMetric.NUM_INPUT_ROWS -> com.nvidia.spark.rapids.NoopMetric,
      GpuMetric.NUM_OUTPUT_BATCHES -> com.nvidia.spark.rapids.NoopMetric,
      GpuMetric.NUM_OUTPUT_ROWS -> com.nvidia.spark.rapids.NoopMetric,
      GpuMetric.OP_TIME_LEGACY -> com.nvidia.spark.rapids.NoopMetric,
      GpuMetric.READ_THROTTLING_TIME -> com.nvidia.spark.rapids.NoopMetric,
      GpuMetric.SYNC_READ_TIME -> com.nvidia.spark.rapids.NoopMetric,
      GpuMetric.ASYNC_READ_TIME -> com.nvidia.spark.rapids.NoopMetric
    )
  }

  private def createReadOption(): CoalesceReadOption = {
    CoalesceReadOption(
      kudoEnabled = true,
      kudoMode = RapidsConf.ShuffleKudoMode.GPU,
      useAsync = false
    )
  }

  private def verifyAndCompareResults(
      deserializedBatches: Array[ColumnarBatch],
      originalBatch: ColumnarBatch,
      dataTypes: Array[org.apache.spark.sql.types.DataType],
      minBatchesExpected: Int = 1): Unit = {
    val totalDeserializedRows = deserializedBatches.map(_.numRows).sum
    assertResult(originalBatch.numRows)(totalDeserializedRows)
    assert(deserializedBatches.length >= minBatchesExpected,
      s"Should have at least $minBatchesExpected deserialized batch(es)")
    val concatenatedBatch = ConcatAndConsumeAll.buildNonEmptyBatchFromTypes(
      deserializedBatches, dataTypes)
    withResource(concatenatedBatch) { _ =>
      compareBatches(originalBatch, concatenatedBatch)
    }
  }

  private def runKudoShuffleTest(
      targetBatchSize: Long,
      minSplitSize: Option[Long] = None,
      forceSplitRetry: Boolean = false): Unit = {
    TrampolineUtil.cleanupAnyExistingSession()
    val conf = createSparkConf()
    TestUtils.withGpuSparkSession(conf) { _ =>
      GpuShuffleEnv.init(new RapidsConf(conf))
      val partitionIndices = Array(0, 2, 2)
      val gp = createGpuPartitioning(partitionIndices)
      withResource(buildBatch()) { originalBatch =>
        // incRefCounts here so we can hold onto the original batch and use it
        // below to compare the values to the coalesced results
        GpuColumnVector.incRefCounts(originalBatch)
        val columns = GpuColumnVector.extractColumns(originalBatch)
        val numRows = originalBatch.numRows
        val dataTypes = GpuColumnVector.extractTypes(originalBatch)

        // Get serialized batches from the partitioning operation
        withResource(gp.sliceInternalGpuOrCpuAndClose(
          numRows, partitionIndices, columns).map(_._1)) { serializedPartitions =>

          // Simulate the full shuffle round-trip: serialize to stream, then deserialize back
          val serializedData = serializeBatchesToStream(serializedPartitions, dataTypes)
          val kudoBatchesIter = deserializeStreamToIterator(serializedData, dataTypes)

          // Set up metrics and read options
          val metricsMap = createMetricsMap()
          val readOption = createReadOption()

          // Get the coalescing iterator
          val coalesceIter = minSplitSize match {
            case Some(minSize) =>
              GpuShuffleCoalesceUtils.getGpuShuffleCoalesceIterator(
                kudoBatchesIter, targetBatchSize, dataTypes, readOption, metricsMap,
                prefetchFirstBatch = false, minSplitSize = minSize)
            case None =>
              GpuShuffleCoalesceUtils.getGpuShuffleCoalesceIterator(
                kudoBatchesIter, targetBatchSize, dataTypes, readOption, metricsMap)
          }

          // Force split retry if requested
          if (forceSplitRetry) {
            RmmSpark.currentThreadIsDedicatedToTask(1)
            RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
              RmmSpark.OomInjectionType.GPU.ordinal, 0)
          }

          // Collect all deserialized batches
          val deserializedBatches = coalesceIter.toArray

          // Verify results
          verifyAndCompareResults(deserializedBatches, originalBatch, dataTypes)

          if (forceSplitRetry) {
            val retryCount = RmmSpark.getAndResetNumSplitRetryThrow(1)
            assert(retryCount > 0,
              s"Expected at least one split retry, but saw $retryCount retries")
          }
        }
      }
    }
  }

  test("GPU kudo partitioning with deserialization") {
    // Use a small target size to prevent coalescing from combining partitions
    runKudoShuffleTest(targetBatchSize = 1000)
  }

  test("GPU kudo partitioning with deserialization and split retry") {
    // minSplitSize=1 so the split is not blocked by the minSize floor for small test data.
    // In production minSplitSize defaults to 10MB; the split throws if dataSize/2 < minSize.
    runKudoShuffleTest(
      targetBatchSize = 100000,
      minSplitSize = Some(1L),
      forceSplitRetry = true)
  }

  private val testTypes: Array[DataType] = Array(
    IntegerType, StringType, DoubleType, DecimalType(DType.DECIMAL64_MAX_PRECISION, 3))
  private val noopMetrics = Map.empty[String, GpuMetric].withDefaultValue(NoopMetric)

  private case class SerMode(
      name: String, kudoEnabled: Boolean, kudoMode: RapidsConf.ShuffleKudoMode.Value) {
    def readOpt: CoalesceReadOption = CoalesceReadOption(kudoEnabled, kudoMode, useAsync = false)
    def ser(cb: ColumnarBatch, types: Array[DataType] = testTypes): Array[Byte] = {
      val out = new ByteArrayOutputStream()
      val s = new GpuColumnarBatchSerializer(
        noopMetrics, types, RapidsConf.ShuffleKudoMode.CPU, kudoEnabled, false)
      withResource(s.newInstance().serializeStream(out)) { st => st.writeKey(0); st.writeValue(cb) }
      out.toByteArray
    }
    def deser(bytes: Seq[Array[Byte]], types: Array[DataType] = testTypes):
        Iterator[ColumnarBatch] = {
      val in = new ByteArrayInputStream(bytes.flatten.toArray)
      new GpuColumnarBatchSerializer(noopMetrics, types, kudoMode, kudoEnabled, false)
        .newInstance().deserializeStream(in)
        .asKeyValueIterator.map(_._2).asInstanceOf[Iterator[ColumnarBatch]]
    }
  }

  private val allSerModes: Seq[SerMode] = Seq(
    SerMode("KudoGPU", kudoEnabled = true, RapidsConf.ShuffleKudoMode.GPU),
    SerMode("KudoCPU", kudoEnabled = true, RapidsConf.ShuffleKudoMode.CPU),
    SerMode("JCudf", kudoEnabled = false, RapidsConf.ShuffleKudoMode.CPU))

  private def withKudoSession(f: => Unit): Unit = {
    TrampolineUtil.cleanupAnyExistingSession()
    val conf = createSparkConf()
    TestUtils.withGpuSparkSession(conf) { _ => GpuShuffleEnv.init(new RapidsConf(conf)); f }
  }

  private def runCoalesce(it: Iterator[ColumnarBatch], mode: SerMode,
      target: Long = 1024L * 1024L, types: Array[DataType] = testTypes): Array[ColumnarBatch] =
    GpuShuffleCoalesceUtils.getGpuShuffleCoalesceIterator(
      it, target, types, mode.readOpt, createMetricsMap()).toArray

  private def makeZeroRowBatch(mode: SerMode): ColumnarBatch = if (mode.kudoEnabled) {
    val c = classOf[KudoTableHeader].getDeclaredConstructor(classOf[Int], classOf[Int],
      classOf[Int], classOf[Int], classOf[Int], classOf[Int], classOf[Array[Byte]])
    c.setAccessible(true)
    val hdr = c.newInstance(Int.box(0), Int.box(0), Int.box(0), Int.box(0), Int.box(0),
      Int.box(testTypes.length), new Array[Byte]((testTypes.length + 7) / 8))
    new ColumnarBatch(Array(KudoSerializedTableColumn(SpillableKudoTable(hdr, null))), 0)
  } else {
    SerializedTableColumn.from(new JCudfSerialization.SerializedTableHeader(0), null)
  }

  private def cloneTrackedBatch(
      kudoBytes: Array[Byte], spill: Boolean = false, onMake: () => Unit = () => (),
      onMat: () => Unit = () => (), onClose: () => Unit = () => ()): ColumnarBatch = {
    val origSkt = allSerModes.head.deser(Seq(kudoBytes))
      .next().column(0).asInstanceOf[KudoSerializedTableColumn].spillableKudoTable
    val skt = withResource(origSkt) { _ =>
      withResource(origSkt.makeKudoTable) { kt =>
        val len = kt.getBuffer.getLength
        val buf = HostMemoryBuffer.allocate(len, false)
        closeOnExcept(buf)(_.copyFromHostBuffer(0L, kt.getBuffer, 0L, len))
        val shb = SpillableHostBuffer(buf, len, SpillPriorities.ACTIVE_BATCHING_PRIORITY)
        new SpillableKudoTable(origSkt.header, len, shb) {
          override def makeKudoTable: KudoTable = { onMake(); super.makeKudoTable }
          override def materializeInto(d: HostMemoryBuffer, o: Long): Unit = {
            onMat(); super.materializeInto(d, o)
          }
          override def close(): Unit = { onClose(); super.close() }
        }
      }
    }
    if (spill) closeOnExcept(skt) { _ =>
      val store = SpillFramework.stores.hostStore
      assertResult(1)(store.numHandles)
      assert(store.spill(skt.length) > 0)
      assertResult(0)(store.numHandles)
    }
    new ColumnarBatch(Array(KudoSerializedTableColumn(skt)), skt.header.getNumRows)
  }

  test("single-batch fast paths in JCudf and Kudo GPU") {
    withKudoSession {
      withResource(buildBatch()) { orig =>
        val jcudfRaw = allSerModes.last.ser(orig)
        for (extra <- Seq(0L, 64L)) {
          val dIn = new DataInputStream(new ByteArrayInputStream(jcudfRaw))
          val hdr = new JCudfSerialization.SerializedTableHeader(dIn)
          withResource(HostMemoryBuffer.allocate(hdr.getDataLen + extra, false)) { hmb =>
            JCudfSerialization.readTableIntoBuffer(dIn, hdr, hmb)
            hmb.incRefCount()
            val hostIter = new HostShuffleCoalesceIterator(
              Iterator(SerializedTableColumn.from(hdr, hmb)), targetBatchSize = 1024L * 1024L)
            withResource(hostIter.next()) { res =>
              assertResult(2)(hmb.getRefCount)
              withResource(res.toGpuBatch(testTypes))(compareBatches(orig, _))
            }
            assertResult((1, false))((hmb.getRefCount, hostIter.hasNext))
          }
        }
        val kudoBytes = allSerModes.head.ser(orig)
        for (forceSpill <- Seq(false, true)) {
          var (makeCalls, matCalls) = (0, 0)
          val cb = cloneTrackedBatch(
            kudoBytes, forceSpill, () => makeCalls += 1, () => matCalls += 1)
          withResource(runCoalesce(Iterator(cb), allSerModes.head)) { res =>
            assertResult((1, 1, 0))((res.length, makeCalls, matCalls))
            compareBatches(orig, res.head)
          }
        }
      }
    }
  }

  test("empty, zero-row, and rows-only serialized batches across modes") {
    withKudoSession {
      for (mode <- allSerModes) {
        assert(runCoalesce(Iterator.empty, mode).isEmpty)
        assert(runCoalesce(Iterator.fill(2)(makeZeroRowBatch(mode)), mode).isEmpty)
        withResource(buildBatch()) { orig =>
          val Seq(v1, v2) = Seq.fill(2)(mode.deser(Seq(mode.ser(orig))).next())
          val mixed = Iterator(
            makeZeroRowBatch(mode), v1, makeZeroRowBatch(mode), v2, makeZeroRowBatch(mode))
          val expParts = Array.fill(2)(GpuColumnVector.incRefCounts(orig))
          withResource(ConcatAndConsumeAll.buildNonEmptyBatchFromTypes(expParts, testTypes)) {
            exp => verifyAndCompareResults(runCoalesce(mixed, mode), exp, testTypes)
          }
        }
        val emptyTypes = Array.empty[DataType]
        val streams = Seq(7, 8, 10).map(r =>
          withResource(new ColumnarBatch(Array.empty, r))(mode.ser(_, emptyTypes)))
        for ((in, expRows) <- Seq((Seq(streams.head), 7), (streams, 25))) {
          withResource(runCoalesce(mode.deser(in, emptyTypes), mode, types = emptyTypes)) { res =>
            assertResult((1, 0, expRows))((res.length, res.head.numCols(), res.head.numRows()))
          }
        }
      }
    }
  }

  test("failed next header or interrupted submission closes async input exactly once") {
    TrafficController.initialize(rapidsConf)
    try {
      for (interrupt <- Seq(false, true)) {
        var closes = 0
        val col = new SerializedTableColumn(new JCudfSerialization.SerializedTableHeader(1), null) {
          override def close(): Unit = closes += 1
        }
        val input = Iterator.single(new ColumnarBatch(Array(col), 1)) ++ {
          if (!interrupt) throw new EOFException("truncated header")
          Thread.currentThread().interrupt()
          Iterator.single(new ColumnarBatch(Array.empty, 1))
        }
        withResource(new HostShuffleCoalesceIterator(input, 0L, useAsync = true)) { it =>
          if (interrupt) {
            try intercept[InterruptedException](it.next())
            finally Thread.interrupted()
          } else {
            intercept[EOFException](it.next())
          }
        }
        assertResult(1)(closes)
        assertResult(0)(TrafficController.getReadInstance.numScheduledTasks)
      }
    } finally {
      TrafficController.shutdown()
    }
  }

  for (mode <- allSerModes.filter(_.kudoMode == RapidsConf.ShuffleKudoMode.CPU)) {
    test(s"async ${mode.name} preserves the schema for all-zero and trailing zero-row input") {
      withKudoSession {
        withResource(buildBatch()) { orig =>
          val bytes = mode.ser(orig)
          val target = withResource(mode.deser(Seq(bytes)).next())(
            GpuShuffleCoalesceUtils.getSerializedBufferSize)
          assert(target > 0)
          for (exactTarget <- Seq(false, true)) {
            val first = if (exactTarget) mode.deser(Seq(bytes)) else Iterator.empty
            val input = first ++ Iterator.fill(if (exactTarget) 1 else 2)(makeZeroRowBatch(mode))
            val it = GpuShuffleCoalesceUtils.getGpuShuffleCoalesceIterator(
              input, target, testTypes, mode.readOpt.copy(useAsync = true), noopMetrics)
            withResource(it.asInstanceOf[GpuShuffleAsyncCoalesceIterator]) { reader =>
              if (exactTarget) withResource(reader.next())(compareBatches(orig, _))
              withResource(reader.next()) { empty =>
                assertResult(0)(empty.numRows())
                assertResult(testTypes.toSeq)(GpuColumnVector.extractTypes(empty).toSeq)
              }
              assert(!reader.hasNext)
              assertResult(if (exactTarget) 1 else 0)(reader.executor.stats.numTasksScheduled)
            }
          }
        }
      }
    }

    test(s"async ${mode.name} reads three exact targets with one reservation") {
      withKudoSession {
        withResource(buildBatch()) { orig =>
          val bytes = mode.ser(orig)
          val size = withResource(mode.deser(Seq(bytes)).next())(
            GpuShuffleCoalesceUtils.getSerializedBufferSize).toInt
          assert(size > 0)
          val conf = new RapidsConf(Map(
            RapidsConf.SHUFFLE_KUDO_SERIALIZER_ENABLED.key -> mode.kudoEnabled.toString,
            RapidsConf.SHUFFLE_KUDO_READ_MODE.key -> "CPU",
            RapidsConf.SHUFFLE_ASYNC_READ_ENABLED.key -> "true",
            RapidsConf.ASYNC_READ_MAX_IN_FLIGHT_HOST_MEMORY_BYTES.key -> size.toString))
          TrafficController.shutdown()
          TrafficController.initialize(conf)
          val caller = Thread.currentThread()
          var callerReads = 0
          val input = mode.deser(Seq.fill(3)(bytes)).map { cb =>
            if (Thread.currentThread() eq caller) callerReads += 1
            cb
          }
          val it = GpuShuffleCoalesceUtils.getGpuShuffleCoalesceIterator(
            input, size, testTypes, CoalesceReadOption(conf), createMetricsMap())
          withResource(it.asInstanceOf[GpuShuffleAsyncCoalesceIterator]) { reader =>
            implicit val signaler: Signaler = ThreadSignaler
            failAfter(Span(10, Seconds)) {
              assert(reader.hasNext && callerReads == 0)
              for (_ <- 1 to 3) withResource(reader.next())(compareBatches(orig, _))
              assert(!reader.hasNext)
              assertResult(1)(callerReads)
              assertResult(2)(reader.executor.stats.numTasksScheduled)
            }
          }
          assertResult(0)(TrafficController.getReadInstance.numScheduledTasks)
        }
      }
    }
  }

  test("oversized batch fast path, un-splittable OOM cleanup, and split policy") {
    withKudoSession {
      withResource(buildBatch()) { orig =>
        allSerModes.foreach(m =>
          verifyAndCompareResults(runCoalesce(m.deser(Seq(m.ser(orig))), m, 1L), orig, testTypes))
        val kudoBytes = allSerModes.head.ser(orig)
        val baselineDevice = Rmm.getTotalBytesAllocated
        var sktClosed = false
        val oomIter = new KudoGpuShuffleCoalesceIterator(
          Iterator(cloneTrackedBatch(kudoBytes, onClose = () => sktClosed = true)),
          1L, testTypes, readOption = createReadOption(), minSplitSize = 1L)
        val (taskId, tid) = (42L, RmmSpark.getCurrentThreadId)
        RmmSpark.currentThreadIsDedicatedToTask(taskId)
        try {
          assert(oomIter.hasNext)
          RmmSpark.forceSplitAndRetryOOM(tid, 1, RmmSpark.OomInjectionType.GPU.ordinal, 0)
          intercept[GpuSplitAndRetryOOM](oomIter.next())
          assert(sktClosed)
        } finally {
          oomIter.close()
          RmmSpark.forceSplitAndRetryOOM(tid, 0, RmmSpark.OomInjectionType.GPU.ordinal, 0)
          RmmSpark.getAndResetNumSplitRetryThrow(taskId)
          RmmSpark.removeAllCurrentThreadAssociation()
        }
        assertResult(baselineDevice)(Rmm.getTotalBytesAllocated)
        val baselineHost = SpillFramework.stores.hostStore.numHandles
        val op = new KudoGpuTableOperator(testTypes)
        def split(bytes: Seq[Array[Byte]], target: Long, min: Long) = {
          val cols = allSerModes.head.deser(bytes)
            .map(_.column(0).asInstanceOf[KudoSerializedTableColumn]).toVector
          val sizes = AutoCloseableTargetSize(target, min, cols.map(op.getDataLen).sum)
          GpuShuffleCoalesceUtils.createSplitPolicyByTargetSize(op, min)(
            CloseableTableSeqWithTargetSize(cols, sizes))
        }
        val perLen = withResource(allSerModes.head.deser(Seq(kudoBytes)).next())(
          GpuShuffleCoalesceUtils.getSerializedBufferSize)
        withResource(split(Seq.fill(4)(kudoBytes), 2 * perLen + 1, 2 * perLen)) { halves =>
          assertResult(Seq(2, 2))(halves.map(_.length))
          assert(halves.forall(_.targetSize.targetSize == 2 * perLen))
        }
        val Seq(first, second) = split(Seq.fill(3)(kudoBytes), 3 * perLen, perLen)
        withResource(Seq(first)) { _ =>
          withResource(GpuShuffleCoalesceUtils.createSplitPolicyByTargetSize(op, perLen)(second)) {
            parts =>
              assertResult(2 * perLen)(second.targetSize.targetSize)
              assertResult(Seq(1, 1, 1))((first +: parts).map(_.length))
          }
        }
        val zeroBytes = withResource(new ColumnarBatch(Array.empty, 5))(
          allSerModes.head.ser(_, Array.empty))
        withResource(split(Seq.fill(3)(zeroBytes), 64L, 1L)) { halves =>
          assertResult(Seq(1, 2))(halves.map(_.length))
        }
        withResource(split(Seq(kudoBytes, kudoBytes, zeroBytes), 3 * perLen, 1L)) { halves =>
          assertResult(Seq(1, 2))(halves.map(_.length))
          assertResult(Seq(perLen, perLen))(halves.map(_.targetSize.dataSize))
        }
        assertResult(baselineHost)(SpillFramework.stores.hostStore.numHandles)
      }
    }
  }

}
