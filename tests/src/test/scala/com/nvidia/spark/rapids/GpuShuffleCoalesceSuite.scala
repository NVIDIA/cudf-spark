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

import java.math.RoundingMode
import java.util.concurrent.{Callable, CountDownLatch, Executors, TimeUnit}

import ai.rapids.cudf.{ColumnVector, Cuda, DType, Table}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.RmmSpark
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.rapids.GpuShuffleEnv
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{DecimalType, DoubleType, IntegerType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch


class GpuShuffleCoalesceSuite extends AnyFunSuite with BeforeAndAfterEach {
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

  private def runBlockedUpstreamYieldsSemaphoreTest(readOption: CoalesceReadOption): Unit = {
    TrampolineUtil.cleanupAnyExistingSession()
    val conf = createSparkConf()
        .set("spark.rapids.sql.concurrentGpuTasks", "1")
        .set("spark.rapids.sql.concurrentGpuTasks.dynamic", "false")
    TestUtils.withGpuSparkSession(conf) { _ =>
      GpuShuffleEnv.init(new RapidsConf(conf))
      ScalableTaskCompletion.reset()
      GpuSemaphore.shutdown()
      GpuSemaphore.initialize(1)
      val executor = Executors.newSingleThreadExecutor()
      val ctx1 = new MockTaskContext(taskAttemptId = 201L, partitionId = 0)
      val ctx2 = new MockTaskContext(taskAttemptId = 202L, partitionId = 1)
      try {
        withResource(buildBatch()) { batchA =>
          withResource(buildBatch()) { batchB =>
            val dataTypes = GpuColumnVector.extractTypes(batchA)
            val serializedData = if (readOption.kudoEnabled) {
              val partitionIndices = Array(0, 5)
              val gp = createGpuPartitioning(partitionIndices)
              GpuColumnVector.incRefCounts(batchA)
              val cols = GpuColumnVector.extractColumns(batchA)
              withResource(gp.sliceInternalGpuOrCpuAndClose(
                  batchA.numRows, partitionIndices, cols).map(_._1)) { parts =>
                serializeBatchesToStream(parts, dataTypes)
              }
            } else {
              val byteOut = new java.io.ByteArrayOutputStream()
              val serMetrics = Map.empty[String, GpuMetric].withDefaultValue(NoopMetric)
              val ser = new GpuColumnarBatchSerializer(serMetrics, dataTypes,
                RapidsConf.ShuffleKudoMode.CPU, false, false)
              withResource(ser.newInstance().serializeStream(byteOut)) { stream =>
                stream.writeKey(0)
                stream.writeValue(batchA)
                stream.writeKey(0)
                stream.writeValue(batchB)
              }
              byteOut.toByteArray
            }

            val rawIter = if (readOption.kudoEnabled) {
              deserializeStreamToIterator(serializedData, dataTypes)
            } else {
              val serMetrics = Map.empty[String, GpuMetric].withDefaultValue(NoopMetric)
              val ser = new GpuColumnarBatchSerializer(serMetrics, dataTypes,
                RapidsConf.ShuffleKudoMode.CPU, false, false)
              ser.newInstance()
                .deserializeStream(new java.io.ByteArrayInputStream(serializedData))
                .asKeyValueIterator.map(_._2).asInstanceOf[Iterator[ColumnarBatch]]
            }

            val secondPullEntered = new CountDownLatch(1)
            val allowSecondPull = new CountDownLatch(1)
            val secondGpuBatchReady = new CountDownLatch(1)
            val allowTask1Finish = new CountDownLatch(1)

            val gatedIter = new Iterator[ColumnarBatch] {
              private var seenNextCalls = 0
              override def hasNext: Boolean = rawIter.hasNext
              override def next(): ColumnarBatch = {
                seenNextCalls += 1
                if (seenNextCalls == 2) {
                  secondPullEntered.countDown()
                  assert(allowSecondPull.await(10, TimeUnit.SECONDS),
                    "Timed out waiting to unblock upstream shuffle iterator")
                }
                rawIter.next()
              }
            }

            val metricsMap = createMetricsMap()
            val expectedTotalRows = if (readOption.kudoEnabled) {
              batchA.numRows
            } else {
              batchA.numRows + batchB.numRows
            }

            val task1Future = executor.submit(new Callable[Int] {
              override def call(): Int = {
                RmmSpark.currentThreadIsDedicatedToTask(ctx1.taskAttemptId())
                try {
                  TestUtils.withTaskContext(ctx1) {
                    val coalesceIter = GpuShuffleCoalesceUtils.getGpuShuffleCoalesceIterator(
                      gatedIter, targetSize = 1L, dataTypes, readOption, metricsMap)
                    try {
                      var rows = 0
                      assert(coalesceIter.hasNext)
                      withResource(coalesceIter.next()) { firstGpuBatch =>
                        rows += firstGpuBatch.numRows()
                      }
                      assert(coalesceIter.hasNext)
                      withResource(coalesceIter.next()) { secondGpuBatch =>
                        secondGpuBatchReady.countDown()
                        assert(allowTask1Finish.await(10, TimeUnit.SECONDS),
                          "Timed out waiting for main thread semaphore verification")
                        rows += secondGpuBatch.numRows()
                      }
                      rows
                    } finally {
                      coalesceIter match {
                        case asyncIter: GpuShuffleAsyncCoalesceIterator => asyncIter.close()
                        case ac: AutoCloseable => ac.close()
                        case _ =>
                      }
                    }
                  }
                } finally {
                  GpuSemaphore.releaseIfNecessary(ctx1)
                  RmmSpark.taskDone(ctx1.taskAttemptId())
                }
              }
            })

            assert(secondPullEntered.await(10, TimeUnit.SECONDS),
              s"Timed out waiting for second upstream pull for $readOption")

            assertResult(SemaphoreAcquired)(GpuSemaphore.tryAcquire(ctx2))
            allowSecondPull.countDown()
            assert(!secondGpuBatchReady.await(50, TimeUnit.MILLISECONDS),
              "Task 1 returned a GPU batch while Task 2 still held GpuSemaphore")

            GpuSemaphore.releaseIfNecessary(ctx2)
            assert(secondGpuBatchReady.await(10, TimeUnit.SECONDS),
              "Task 1 did not re-acquire GpuSemaphore after Task 2 released it")

            assertResult(AcquireFailed(1))(GpuSemaphore.tryAcquire(ctx2))
            allowTask1Finish.countDown()

            assertResult(expectedTotalRows)(task1Future.get(10, TimeUnit.SECONDS))
          }
        }
      } finally {
        executor.shutdownNow()
        GpuSemaphore.releaseIfNecessary(ctx1)
        GpuSemaphore.releaseIfNecessary(ctx2)
        TaskRegistryTracker.clearRegistry()
        ScalableTaskCompletion.reset()
        GpuSemaphore.shutdown()
      }
    }
  }

  Seq(
    ("Kudo GPU", CoalesceReadOption(kudoEnabled = true,
      kudoMode = RapidsConf.ShuffleKudoMode.GPU, useAsync = false)),
    ("Kudo CPU sync", CoalesceReadOption(kudoEnabled = true,
      kudoMode = RapidsConf.ShuffleKudoMode.CPU, useAsync = false)),
    ("Kudo CPU async", CoalesceReadOption(kudoEnabled = true,
      kudoMode = RapidsConf.ShuffleKudoMode.CPU, useAsync = true)),
    ("JCudf CPU sync", CoalesceReadOption(kudoEnabled = false,
      kudoMode = RapidsConf.ShuffleKudoMode.CPU, useAsync = false))
  ).foreach { case (modeName, readOption) =>
    test(s"blocked upstream shuffle iterator yields GpuSemaphore ($modeName)") {
      runBlockedUpstreamYieldsSemaphoreTest(readOption)
    }
  }

  test("empty zero-column shuffle batches still acquire GpuSemaphore and metadata wrap does not") {
    TrampolineUtil.cleanupAnyExistingSession()
    val conf = createSparkConf()
        .set("spark.rapids.sql.concurrentGpuTasks", "1")
        .set("spark.rapids.sql.concurrentGpuTasks.dynamic", "false")
    TestUtils.withGpuSparkSession(conf) { _ =>
      GpuShuffleEnv.init(new RapidsConf(conf))
      ScalableTaskCompletion.reset()
      GpuSemaphore.shutdown()
      GpuSemaphore.initialize(1)
      val ctx1 = new MockTaskContext(taskAttemptId = 301L, partitionId = 0)
      val ctx2 = new MockTaskContext(taskAttemptId = 302L, partitionId = 1)
      try {
        GpuSemaphore.acquireIfNecessary(ctx2)
        TestUtils.withTaskContext(ctx1) {
          withResource(SpillableColumnarBatch(new ColumnarBatch(Array.empty, 7),
              SpillPriorities.ACTIVE_ON_DECK_PRIORITY)) { scb =>
            assertResult(7)(scb.numRows())
            assertResult(0L)(scb.sizeInBytes)
            assertResult(AcquireFailed(1))(GpuSemaphore.tryAcquire(ctx1))
          }
        }
        GpuSemaphore.releaseIfNecessary(ctx2)

        TestUtils.withTaskContext(ctx1) {
          val emptyIter = new GpuShuffleCoalesceIterator(
            Iterator.single(RowCountOnlyMergeResult(5)), Array.empty)
          assert(emptyIter.hasNext)
          assertResult(SemaphoreAcquired)(GpuSemaphore.tryAcquire(ctx2))
          GpuSemaphore.releaseIfNecessary(ctx2)

          withResource(emptyIter.next()) { emptyGpuBatch =>
            assertResult(5)(emptyGpuBatch.numRows())
            assertResult(0)(emptyGpuBatch.numCols())
            assertResult(AcquireFailed(1))(GpuSemaphore.tryAcquire(ctx2))
          }
        }
        GpuSemaphore.releaseIfNecessary(ctx1)

        GpuSemaphore.acquireIfNecessary(ctx2)
        val secondBatchPulledWithoutSem = new java.util.concurrent.atomic.AtomicBoolean(false)
        val upstreamZeroColBatches = new Iterator[ColumnarBatch] {
          private var count = 0
          override def hasNext: Boolean = count < 2
          override def next(): ColumnarBatch = {
            count += 1
            if (count == 2) {
              assertResult(AcquireFailed(1))(GpuSemaphore.tryAcquire(ctx1))
              secondBatchPulledWithoutSem.set(true)
              GpuSemaphore.releaseIfNecessary(ctx2)
            }
            new ColumnarBatch(Array.empty, 3)
          }
        }
        TestUtils.withTaskContext(ctx1) {
          val coalesceIter = new GpuCompressionAwareCoalesceIterator(
            upstreamZeroColBatches,
            Array.empty,
            TargetSize(1024L),
            maxDecompressBatchMemory = 1024L * 1024L,
            NoopMetric, NoopMetric, NoopMetric, NoopMetric, NoopMetric,
            NoopMetric, NoopMetric, "test",
            TableCompressionCodecConfig(1024, 1024))
          assert(coalesceIter.hasNext)
          withResource(coalesceIter.next()) { combined =>
            assertResult(6)(combined.numRows())
            assertResult(AcquireFailed(1))(GpuSemaphore.tryAcquire(ctx2))
          }
        }
        assert(secondBatchPulledWithoutSem.get(),
          "Expected second batch to be pulled before GpuSemaphore acquisition")
      } finally {
        GpuSemaphore.releaseIfNecessary(ctx1)
        GpuSemaphore.releaseIfNecessary(ctx2)
        TaskRegistryTracker.clearRegistry()
        ScalableTaskCompletion.reset()
        GpuSemaphore.shutdown()
      }
    }
  }

}
