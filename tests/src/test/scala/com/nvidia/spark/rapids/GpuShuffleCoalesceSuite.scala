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

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, DataInputStream, EOFException,
  InputStream, PipedInputStream, PipedOutputStream}
import java.math.RoundingMode
import java.util.concurrent.{CountDownLatch, ExecutionException, TimeUnit}

import ai.rapids.cudf.{ColumnVector, Cuda, DType, HostMemoryBuffer, JCudfSerialization, Rmm, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.io.async.TrafficController
import com.nvidia.spark.rapids.jni.{GpuSplitAndRetryOOM, RmmSpark}
import com.nvidia.spark.rapids.jni.kudo.{KudoTable, KudoTableHeader}
import com.nvidia.spark.rapids.spill.SpillFramework
import org.scalatest.BeforeAndAfterEach
import org.scalatest.concurrent.{Eventually, Signaler, ThreadSignaler, TimeLimits}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Millis, Seconds, Span}

import org.apache.spark.SparkConf
import org.apache.spark.sql.rapids.GpuShuffleEnv
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{DataType, DecimalType, DoubleType, IntegerType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch


class GpuShuffleCoalesceSuite extends AnyFunSuite
    with BeforeAndAfterEach with TimeLimits with Eventually {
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
      GpuMetric.SYNC_READ_TIME -> com.nvidia.spark.rapids.NoopMetric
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
    def deserIn(in: InputStream, types: Array[DataType] = testTypes):
        Iterator[ColumnarBatch] =
      new GpuColumnarBatchSerializer(noopMetrics, types, kudoMode, kudoEnabled, false)
        .newInstance().deserializeStream(in)
        .asKeyValueIterator.map(_._2).asInstanceOf[Iterator[ColumnarBatch]]
    def deser(bytes: Seq[Array[Byte]], types: Array[DataType] = testTypes):
        Iterator[ColumnarBatch] = deserIn(new ByteArrayInputStream(bytes.flatten.toArray), types)
  }

  private val allSerModes: Seq[SerMode] = Seq(
    SerMode("KudoGPU", kudoEnabled = true, RapidsConf.ShuffleKudoMode.GPU),
    SerMode("KudoCPU", kudoEnabled = true, RapidsConf.ShuffleKudoMode.CPU),
    SerMode("JCudf", kudoEnabled = false, RapidsConf.ShuffleKudoMode.CPU))

  private def withKudoSession(f: => Unit): Unit = {
    val conf = createSparkConf()
    TestUtils.withGpuSparkSession(conf) { _ => GpuShuffleEnv.init(new RapidsConf(conf)); f }
  }

  private def runCoalesce(it: Iterator[ColumnarBatch], mode: SerMode,
      target: Long = 1024L * 1024L, types: Array[DataType] = testTypes): Array[ColumnarBatch] =
    GpuShuffleCoalesceUtils.getGpuShuffleCoalesceIterator(
      it, target, types, mode.readOpt, noopMetrics).toArray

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
    TrafficController.shutdown()
    TrafficController.initialize(rapidsConf)
    try {
      for ((interrupt, target) <- Seq((false, 1L), (false, 0L), (true, 0L))) {
        var closes = 0
        val col = new SerializedTableColumn(new JCudfSerialization.SerializedTableHeader(1), null) {
          override def close(): Unit = closes += 1
        }
        val first = Iterator.single(new ColumnarBatch(Array(col), 1)).map { cb =>
          if (interrupt) Thread.currentThread().interrupt()
          cb
        }
        val input = first ++ {
          if (!interrupt) throw new EOFException("truncated header")
          Iterator.single(new ColumnarBatch(Array.empty, 1))
        }
        withResource(new HostShuffleCoalesceIterator(input, target, useAsync = true)) { it =>
          if (interrupt) {
            try intercept[InterruptedException](it.next())
            finally Thread.interrupted()
          } else if (target > 0L) {
            intercept[EOFException](it.next())
          } else {
            withResource(it.next())(_ => ())
            val ex = intercept[ExecutionException](it.hasNext)
            assert(ex.getCause.isInstanceOf[EOFException])
          }
        }
        assertResult(1)(closes)
        assertResult(0)(TrafficController.getReadInstance.numScheduledTasks)
      }
    } finally {
      TrafficController.shutdown()
    }
  }

  private def withAsyncTraffic[A](mode: SerMode, cap: Long = -1L)(f: RapidsConf => A): A = {
    val conf = new RapidsConf(Map(
      RapidsConf.SHUFFLE_KUDO_SERIALIZER_ENABLED.key -> mode.kudoEnabled.toString,
      RapidsConf.SHUFFLE_KUDO_READ_MODE.key -> "CPU",
      RapidsConf.SHUFFLE_ASYNC_READ_ENABLED.key -> "true",
      RapidsConf.ASYNC_READ_MAX_IN_FLIGHT_HOST_MEMORY_BYTES.key -> cap.toString))
    TrafficController.shutdown()
    TrafficController.initialize(conf)
    try f(conf) finally { TrafficController.shutdown(); TrafficController.initialize(rapidsConf) }
  }

  private def asyncReader(
      it: Iterator[ColumnarBatch], target: Long, conf: RapidsConf):
      GpuShuffleAsyncCoalesceIterator =
    GpuShuffleCoalesceUtils.getGpuShuffleCoalesceIterator(
      it, target, testTypes, CoalesceReadOption(conf), noopMetrics)
      .asInstanceOf[GpuShuffleAsyncCoalesceIterator]

  for {
    mode <- allSerModes.filter(_.kudoMode == RapidsConf.ShuffleKudoMode.CPU)
    (full, zeros) <- Seq((3, 0), (0, 2), (1, 1))
  } {
    test(s"async ${mode.name}: $full exact targets and $zeros zero-row batches, one reservation") {
      withKudoSession {
        withResource(buildBatch()) { orig =>
          val bytes = mode.ser(orig)
          val size = withResource(mode.deser(Seq(bytes)).next())(
            GpuShuffleCoalesceUtils.getSerializedBufferSize).toInt
          assert(size > 0)
          withAsyncTraffic(mode, size) { conf =>
            val caller = Thread.currentThread()
            var callerReads = 0
            val batches = mode.deser(Seq.fill(full)(bytes)) ++ Iterator.fill(zeros)(
              makeZeroRowBatch(mode))
            val input = batches.map { cb =>
              if (Thread.currentThread() eq caller) callerReads += 1
              cb
            }
            withResource(asyncReader(input, size, conf)) { reader =>
              implicit val signaler: Signaler = ThreadSignaler
              failAfter(Span(10, Seconds)) {
                assert(reader.hasNext && callerReads == 0)
                for (_ <- 1 to full) withResource(reader.next())(compareBatches(orig, _))
                if (zeros > 0) withResource(reader.next()) { empty =>
                  assertResult(0)(empty.numRows())
                  assertResult(testTypes.toSeq)(GpuColumnVector.extractTypes(empty).toSeq)
                }
                assert(!reader.hasNext)
                assertResult(if (full == 0) zeros else 1)(callerReads)
                val outputs = full + (if (zeros > 0) 1 else 0)
                assertResult(outputs)(reader.executor.stats.numTasksScheduled)
              }
            }
            assertResult(0)(TrafficController.getReadInstance.numScheduledTasks)
          }
        }
      }
    }
  }

  test("async Kudo CPU overlaps inner host prefetch with merge when cap is unlimited") {
    withKudoSession {
      withAsyncTraffic(allSerModes(1)) { conf =>
        assert(!TrafficController.getReadInstance.hasMemoryLimit)
        withResource(buildBatch()) { orig =>
          val kudoBytes = allSerModes(1).ser(orig)
          val perLen = withResource(allSerModes(1).deser(Seq(kudoBytes)).next())(
            GpuShuffleCoalesceUtils.getSerializedBufferSize)
          val baselineHost = SpillFramework.stores.hostStore.numHandles
          val (mergeEntered, nextPrefetched) = (new CountDownLatch(1), new CountDownLatch(1))
          val firstPair = Seq.fill(2)(cloneTrackedBatch(kudoBytes, onMake = () => {
            mergeEntered.countDown()
            assert(nextPrefetched.await(5, TimeUnit.SECONDS))
          }))
          val third = Iterator.continually {
            assert(mergeEntered.await(5, TimeUnit.SECONDS))
            nextPrefetched.countDown()
            cloneTrackedBatch(kudoBytes)
          }.take(1)
          implicit val signaler: Signaler = ThreadSignaler
          failAfter(Span(10, Seconds)) {
            withResource(asyncReader(firstPair.iterator ++ third, 2 * perLen, conf)) { reader =>
              val out = Array(reader.next(), reader.next())
              assert(!reader.hasNext)
              val expParts = Array.fill(3)(GpuColumnVector.incRefCounts(orig))
              withResource(ConcatAndConsumeAll.buildNonEmptyBatchFromTypes(expParts, testTypes)) {
                exp => verifyAndCompareResults(out, exp, testTypes, 2)
              }
            }
          }
          assertResult(baselineHost)(SpillFramework.stores.hostStore.numHandles)
          assertResult(0)(TrafficController.getReadInstance.numScheduledTasks)
        }
      }
    }
  }

  test("async JCudf returns ready first batch without holding GPU permit on blocking next header") {
    withKudoSession {
      withResource(buildBatch()) { orig =>
        val jcudfMode = allSerModes.last
        val batchBytes = jcudfMode.ser(orig)
        val dataLen = new JCudfSerialization.SerializedTableHeader(
          new DataInputStream(new ByteArrayInputStream(batchBytes))).getDataLen
        for (cap <- Seq(-1L, dataLen)) withAsyncTraffic(jcudfMode, cap) { conf =>
          val (tc1, tc2) = (new MockTaskContext(101L, 0), new MockTaskContext(102L, 1))
          val pipedOut = new PipedOutputStream()
          val pipedIn = new PipedInputStream(pipedOut, 64 * 1024)
          var reader: GpuShuffleAsyncCoalesceIterator = null
          try {
            TrampolineUtil.setTaskContext(tc1)
            pipedOut.write(batchBytes)
            pipedOut.flush()
            reader = asyncReader(jcudfMode.deserIn(pipedIn), dataLen, conf)
            implicit val signaler: Signaler = ThreadSignaler
            failAfter(Span(5, Seconds)) {
              withResource(reader.next())(compareBatches(orig, _))
              GpuSemaphore.releaseIfNecessary(tc1)
              val otherAcquired = new CountDownLatch(1)
              val other = new Thread(() => {
                TrampolineUtil.setTaskContext(tc2)
                try { GpuSemaphore.acquireIfNecessary(tc2); otherAcquired.countDown() }
                finally { GpuSemaphore.releaseIfNecessary(tc2); TrampolineUtil.unsetTaskContext() }
              })
              other.start()
              assert(otherAcquired.await(5, TimeUnit.SECONDS))
              other.join(5000)
              pipedOut.write(batchBytes)
              pipedOut.close()
              withResource(reader.next())(compareBatches(orig, _))
              assert(!reader.hasNext)
            }
          } finally {
            GpuSemaphore.releaseIfNecessary(tc1)
            TrampolineUtil.unsetTaskContext()
            Seq[AutoCloseable](pipedOut, reader, pipedIn).safeClose()
          }
        }
      }
    }
  }

  test("closing async coalesce iterator after one batch closes unread prefetched host results") {
    withKudoSession {
      withResource(buildBatch()) { orig =>
        for {
          mode <- allSerModes.filter(_.kudoMode == RapidsConf.ShuffleKudoMode.CPU)
          capped <- Seq(false, true)
          peekSecond <- Seq(false, true)
        } {
          val bytes = mode.ser(orig)
          val size = withResource(mode.deser(Seq(bytes)).next())(
            GpuShuffleCoalesceUtils.getSerializedBufferSize)
          withAsyncTraffic(mode, if (capped) size else -1L) { conf =>
            val baselineHost = SpillFramework.stores.hostStore.numHandles
            var inputCloses = 0
            val jcudfRaw = if (!mode.kudoEnabled) {
              mode.deser(Seq.fill(3)(bytes)).toVector
            } else {
              Vector.empty
            }
            val jcudfHmbs = jcudfRaw.map { cb =>
              val col = cb.column(0).asInstanceOf[SerializedTableColumn]
              (col.header, col.hostBuffer)
            }
            withResource(jcudfHmbs.map(_._2)) { _ =>
              val input = if (mode.kudoEnabled) {
                Iterator.fill(3)(cloneTrackedBatch(bytes, onClose = () => inputCloses += 1))
              } else {
                jcudfHmbs.iterator.map { case (hdr, hmb) =>
                  hmb.incRefCount()
                  SerializedTableColumn.from(hdr, hmb)
                }
              }
              withResource(asyncReader(input, size, conf)) { reader =>
                withResource(reader.next())(compareBatches(orig, _))
                eventually(timeout(Span(5, Seconds)), interval(Span(5, Millis))) {
                  assertResult(0)(TrafficController.getReadInstance.numScheduledTasks)
                }
                if (mode.kudoEnabled) {
                  assert(SpillFramework.stores.hostStore.numHandles > baselineHost)
                } else {
                  assertResult((2, if (capped) 1 else 2))(
                    (jcudfHmbs(1)._2.getRefCount, jcudfHmbs(2)._2.getRefCount))
                }
                if (peekSecond) assert(reader.hasNext)
              }
              if (mode.kudoEnabled) {
                assertResult((if (capped) 2 else 3, baselineHost))(
                  (inputCloses, SpillFramework.stores.hostStore.numHandles))
              } else {
                assert(jcudfHmbs.forall(_._2.getRefCount == 1))
              }
              assertResult(0)(TrafficController.getReadInstance.numScheduledTasks)
            }
          }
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
        val retry = GpuShuffleCoalesceUtils.createSplitPolicyByTargetSize(op, perLen)
        withResource(first: AutoCloseable) { _ =>
          withResource(retry(second)) { parts =>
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
