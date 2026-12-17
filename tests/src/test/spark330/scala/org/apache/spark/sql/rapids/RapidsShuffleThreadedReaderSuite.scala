/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.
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
{"spark":["330","350"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids

import java.io.{ByteArrayOutputStream, InputStream}
import java.nio.ByteBuffer

import ai.rapids.cudf.{HostColumnVector, HostMemoryBuffer}
import com.nvidia.spark.rapids.{GpuColumnarBatchSerializer, GpuColumnVector, GpuMetric,
  LocalGpuMetric, NoopMetric, RapidsConf, RapidsHostColumnVector, SlicedSerializedColumnVector,
  SparkSessionHolder, TestUtils}
import com.nvidia.spark.rapids.Arm.withResource
import org.mockito.ArgumentMatchers.{eq => meq}
import org.mockito.Mockito.{mock, when}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.concurrent.{Signaler, ThreadSignaler, TimeLimits}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Seconds, Span}

import org.apache.spark._
import org.apache.spark.internal.config
import org.apache.spark.network.buffer.{ManagedBuffer, NioManagedBuffer}
import org.apache.spark.serializer.SerializerManager
import org.apache.spark.sql.{Dataset, SparkSession}
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.functions.col
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase
import org.apache.spark.sql.rapids.shims.RapidsShuffleThreadedReader
import org.apache.spark.sql.types.IntegerType
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector}
import org.apache.spark.storage.{BlockManager, BlockManagerId, ShuffleBlockId}

class InjectedShuffleErrorInTests extends Exception {
}

class ErrorInputStream(wrapped: InputStream) extends InputStream {
  override def read(): Int = {
    throw new InjectedShuffleErrorInTests
  }
}

/**
 *
 * Code ported over from `BlockStoreShuffleReaderSuite` in Apache Spark.
 *
 * Wrapper for a managed buffer that keeps track of how many times retain and release are called.
 *
 * We need to define this class ourselves instead of using a spy because the NioManagedBuffer class
 * is final (final classes cannot be spied on).
 */
class RecordingManagedBuffer(
    underlyingBuffer: NioManagedBuffer,
    injectError: Boolean) extends ManagedBuffer {
  var callsToRetain = 0
  var callsToRelease = 0

  override def size(): Long = underlyingBuffer.size()
  override def nioByteBuffer(): ByteBuffer = underlyingBuffer.nioByteBuffer()
  override def createInputStream(): InputStream = {
    val is = underlyingBuffer.createInputStream()
    if (injectError) {
      new ErrorInputStream(is)
    } else {
      is
    }
  }
  override def convertToNetty(): AnyRef = underlyingBuffer.convertToNetty()
  override def retain(): ManagedBuffer = {
    callsToRetain += 1
    underlyingBuffer.retain()
  }
  override def release(): ManagedBuffer = {
    callsToRelease += 1
    underlyingBuffer.release()
  }
}

class RapidsShuffleThreadedReaderSuite
    extends AnyFunSuite with BeforeAndAfterAll with TimeLimits {

  override def afterAll(): Unit = {
    RapidsShuffleInternalManagerBase.stopThreadPool()
  }

  def runShuffleRead(
      numReaderThreads: Int,
      injectError: Boolean = false,
      maxBytesInFlight: Long = 1024 * 1024,
      useNonEmptyBatches: Boolean = false,
      emptyFrameMapIds: Set[Int] = Set.empty): Unit = {
    val testConf = new SparkConf(false)
    // this sets the session and the SparkEnv
    SparkSessionHolder.withSparkSession(testConf, _ => {
      if (numReaderThreads > 1) {
        RapidsShuffleInternalManagerBase.startThreadPoolIfNeeded(0, numReaderThreads)
      }

      val reduceId = 15
      val shuffleId = 22
      val numMaps = 6
      val keyValuePairsPerMap = 10
      // Empty frames model a GPU kudo shuffle, so its serializer reads them.
      val writesEmptyFrames = emptyFrameMapIds.nonEmpty
      val kudoMode = if (writesEmptyFrames) RapidsConf.ShuffleKudoMode.GPU
        else RapidsConf.ShuffleKudoMode.CPU
      val serializer = new GpuColumnarBatchSerializer(Map.empty.withDefaultValue(NoopMetric),
        Array.empty, kudoMode, writesEmptyFrames, false)

      // Compression is on for empty frames, since a codec writes its frame even for no data.
      val serializerManager = new SerializerManager(
        serializer,
        new SparkConf()
          .set(config.SHUFFLE_COMPRESS, writesEmptyFrames)
          .set(config.SHUFFLE_SPILL_COMPRESS, false))
      def serializeStream(out: ByteArrayOutputStream) = serializer.newInstance()
        .serializeStream(serializerManager.wrapStream(ShuffleBlockId(shuffleId, 0, reduceId), out))

      // Make a mock BlockManager that will return RecordingManagedByteBuffers of data, so that we
      // can ensure retain() and release() are properly called.
      val blockManager = mock(classOf[BlockManager])

      // Create a buffer with some randomly generated key-value pairs to use as the shuffle data
      // from each mappers (all mappers return the same shuffle data).
      val byteOutputStream = new ByteArrayOutputStream()
      val serializationStream = serializeStream(byteOutputStream)
      (0 until keyValuePairsPerMap).foreach { i =>
        if (useNonEmptyBatches) {
          val hostColumn = new RapidsHostColumnVector(
            IntegerType, HostColumnVector.fromInts(i))
          withResource(new ColumnarBatch(Array(hostColumn), 1)) { batch =>
            serializationStream.writeKey(i)
            serializationStream.writeValue(batch)
          }
        } else if (writesEmptyFrames) {
          // GPU kudo writes a batch with no columns as its row count, which cannot be 0.
          withResource(new ColumnarBatch(Array.empty[ColumnVector], 1)) { batch =>
            serializationStream.writeKey(i)
            serializationStream.writeValue(batch)
          }
        } else {
          withResource(GpuColumnVector.emptyBatchFromTypes(Array.empty)) { emptyBatch =>
            serializationStream.writeKey(i)
            serializationStream.writeValue(GpuColumnVector.incRefCounts(emptyBatch))
          }
        }
      }
      serializationStream.close()
      // What a GPU kudo map task wrote for a batch it dropped: the codec's frame and nothing else.
      val emptyFrame = new ByteArrayOutputStream()
      serializeStream(emptyFrame).close()
      def blockData(mapId: Int): Array[Byte] = if (emptyFrameMapIds.contains(mapId)) {
        emptyFrame.toByteArray
      } else {
        byteOutputStream.toByteArray
      }

      // Setup the mocked BlockManager to return RecordingManagedBuffers.
      val localBlockManagerId = BlockManagerId("test-client", "test-client", 1)
      when(blockManager.blockManagerId).thenReturn(localBlockManagerId)
      val buffers = (0 until numMaps).map { mapId =>
        // Create a ManagedBuffer with the shuffle data.
        val nioBuffer = new NioManagedBuffer(ByteBuffer.wrap(blockData(mapId)))
        val managedBuffer = new RecordingManagedBuffer(nioBuffer, injectError)

        // Setup the blockManager mock so the buffer gets returned when the shuffle code tries to
        // fetch shuffle data.
        val shuffleBlockId = ShuffleBlockId(shuffleId, mapId, reduceId)
        when(blockManager.getLocalBlockData(meq(shuffleBlockId))).thenReturn(managedBuffer)
        managedBuffer
      }

      // Make a mocked MapOutputTracker for the shuffle reader to use to determine what
      // shuffle data to read.
      val mapOutputTracker = mock(classOf[MapOutputTracker])
      when(mapOutputTracker.getMapSizesByExecutorId(
        shuffleId, 0, numMaps, reduceId, reduceId + 1)).thenReturn {
        // Test a scenario where all data is local, to avoid creating a bunch of additional mocks
        // for the code to read data over the network.
        val shuffleBlockIdsAndSizes = (0 until numMaps).map { mapId =>
          val shuffleBlockId = ShuffleBlockId(shuffleId, mapId, reduceId)
          (shuffleBlockId, blockData(mapId).length.toLong, mapId)
        }
        Seq((localBlockManagerId, shuffleBlockIdsAndSizes)).iterator
      }

      // Create a mocked shuffle handle to pass into HashShuffleReader.
      val limiterAcquireFailCount = new SQLMetric("sum", 0)
      val shuffleHandle = {
        val dependency = mock(classOf[GpuShuffleDependency[Int, Int, Int]])
        when(dependency.serializer).thenReturn(serializer)
        when(dependency.aggregator).thenReturn(None)
        when(dependency.keyOrdering).thenReturn(None)
        new ShuffleHandleWithMetrics[Int, Int, Int](
          shuffleId,
          Map(GpuShuffleExchangeExecBase.METRIC_THREADED_READER_LIMITER_ACQUIRE_FAIL_COUNT ->
            limiterAcquireFailCount),
          dependency)
      }

      val taskContext = TaskContext.empty()
      val metrics = taskContext.taskMetrics.createTempShuffleReadMetrics()
      val shuffleReader = new RapidsShuffleThreadedReader[Int, Int](
        0,
        numMaps,
        reduceId,
        reduceId + 1,
        shuffleHandle,
        taskContext,
        metrics,
        maxBytesInFlight,
        serializerManager,
        blockManager,
        mapOutputTracker = mapOutputTracker,
        numReaderThreads = numReaderThreads)

      if (injectError) {
        var e: Throwable = null
        assertThrows[InjectedShuffleErrorInTests] {
          try {
            shuffleReader.read().length
          } catch {
            case t: Throwable =>
              e = t
              throw t
          }
        }
        taskContext.markTaskCompleted(Some(e))
      } else if (writesEmptyFrames) {
        implicit val signaler: Signaler = ThreadSignaler
        // Fail, rather than hang, if the reader waits for a batch that no block holds.
        val e = failAfter(Span(60, Seconds)) {
          intercept[IllegalStateException](shuffleReader.read().length)
        }
        // The reader sees no batch only after the block's deserializer reached the end of its
        // stream and closed it, which releases the buffer. Count before the task completes, since
        // with one reader thread completion closes the block too.
        val failedBlockReleases = emptyFrameMapIds.toSeq
          .filter(id => e.getMessage.contains(ShuffleBlockId(shuffleId, id, reduceId).name))
          .map(buffers(_).callsToRelease)
        taskContext.markTaskCompleted(Some(e))
        assert(failedBlockReleases === Seq(1), e.getMessage)
      } else {
        val results = shuffleReader.read().toArray
        try {
          assert(results.length === keyValuePairsPerMap * numMaps)
        } finally {
          results.foreach { result =>
            result.asInstanceOf[Product2[Any, Any]]._2 match {
              case batch: ColumnarBatch => batch.close()
              case _ =>
            }
          }
        }
        taskContext.markTaskCompleted(None)
      }

      // Calling .length above will have exhausted the iterator; make sure that exhausting the
      // iterator caused retain and release to be called on each buffer.
      buffers.foreach { buffer =>
        assert(buffer.callsToRetain === 1)
        assert(buffer.callsToRelease === 1)
      }
      if (useNonEmptyBatches) {
        assert(limiterAcquireFailCount.value > 0,
          "Expected a BlockState to pause when the limiter rejected its next batch")
      }
    })
  }

  test("reader pool safely resumes a BlockState after a limiter pause") {
    runShuffleRead(numReaderThreads = 2, maxBytesInFlight = 128, useNonEmptyBatches = true)
  }

  /**
   * This test makes sure that, when data is read from a HashShuffleReader, the underlying
   * ManagedBuffers that contain the data are eventually released.
   */
  Seq(1, 2).foreach { numReaderThreads =>
    test(s"read() releases resources on completion - numThreads=$numReaderThreads") {
      runShuffleRead(numReaderThreads)
    }

    test(s"read() releases resources on error - numThreads=$numReaderThreads") {
      runShuffleRead(numReaderThreads, injectError = true)
    }

    test(s"read() fails on blocks that hold no batch - numThreads=$numReaderThreads") {
      runShuffleRead(numReaderThreads, emptyFrameMapIds = (0 until 6).toSet)
    }

    test(s"read() fails on one block that holds no batch among blocks with batches - " +
        s"numThreads=$numReaderThreads") {
      // First, so the read fails before it queues a task for another block. This harness sets no
      // TaskContext on the thread, so nothing would close that block if the reader cancelled
      // its task.
      runShuffleRead(numReaderThreads, emptyFrameMapIds = Set(0))
    }
  }

  test("kudo gpu ser writes data size metric") {
    val metrics: Map[String, GpuMetric] = Map(
      "dataSize" -> new LocalGpuMetric()
    ).withDefaultValue(new LocalGpuMetric)

    val serializer = new GpuColumnarBatchSerializer(metrics,
      Array.empty, RapidsConf.ShuffleKudoMode.GPU, true, false)
    val byteOutputStream = new ByteArrayOutputStream()
    val serializationStream = serializer.newInstance().serializeStream(byteOutputStream)

    withResource(HostMemoryBuffer.allocate(128)) { hmb =>
      withResource(new SlicedSerializedColumnVector(hmb, 0, 128)) { cv =>
        withResource(new ColumnarBatch(Array(cv))) { batch =>
          serializationStream.writeKey(0)
          serializationStream.writeValue(SlicedSerializedColumnVector.incRefCount(batch))
        }
      }
    }

    assert(metrics("dataSize").value == 128)
  }

  // With 0 writer threads, Spark's writer writes the shuffle. Above 200 partitions it merges a
  // map task's spills partition by partition, and under IO encryption each empty partition then
  // becomes a 16-byte block that holds no batch. Only Spark's reader reads such a block as empty.
  Seq[(String, Seq[(String, String)], SparkSession => Dataset[_])](
    ("beside blocks with batches",
      Seq(config.SHUFFLE_SPILL_NUM_ELEMENTS_FORCE_SPILL_THRESHOLD.key -> "50",
        RapidsConf.GPU_BATCH_SIZE_BYTES.key -> "400000"),
      spark => {
        val df = spark.range(0, 400000, 1, 2).filter(col("id") < 200100).repartition(400)
        val ids = df.collect().map(_.longValue)
        assertResult(200100)(ids.length)
        assertResult(200100L * 200099L / 2)(ids.sum)
        df
      }),
    ("in every block of a reducer",
      Seq(config.SHUFFLE_SPILL_NUM_ELEMENTS_FORCE_SPILL_THRESHOLD.key -> "1"),
      spark => {
        val df = spark.range(0, 200000, 1, 4).repartition(400, col("id") % 3)
        assertResult(200000L)(df.count())
        df
      })
  ).foreach { case (blocks, settings, query) =>
    test(s"a shuffle that Spark's writer wrote reads empty partitions $blocks") {
      val conf = new SparkConf()
        .set("spark.shuffle.manager", GpuShuffleEnv.RAPIDS_SHUFFLE_CLASS)
        .set(RapidsConf.SHUFFLE_MANAGER_MODE.key,
          RapidsConf.RapidsShuffleManagerMode.MULTITHREADED.toString)
        .set(RapidsConf.SHUFFLE_MULTITHREADED_WRITER_THREADS.key, "0")
        .set(RapidsConf.SHUFFLE_MULTITHREADED_READER_THREADS.key, "2")
        .set(config.IO_ENCRYPTION_ENABLED.key, "true")
        .set("spark.sql.adaptive.enabled", "false")
        .setAll(settings)
      TestUtils.withGpuSparkSession(conf) { spark =>
        assert(GpuShuffleEnv.isRapidsShuffleAvailable(new RapidsConf(spark.sparkContext.getConf)))
        implicit val signaler: Signaler = ThreadSignaler
        failAfter(Span(120, Seconds)) {
          // Spark's reader reads a CPU shuffle too, so only the plan shows this one was the GPU's.
          val plan = query(spark).queryExecution.executedPlan
          assert(plan.find(_.isInstanceOf[GpuShuffleExchangeExecBase]).isDefined, plan)
        }
      }
    }
  }

  // The MULTITHREADED writer and reader, 2 threads each, with IO encryption. 400 KB GPU batches
  // give each map task 4 range batches, so partial files are merged, and 64 KB CPU slices put
  // several records into each partition of each batch.
  private def multithreadedShuffleConf(ioEncryption: Boolean, skipMerge: Boolean): SparkConf = {
    val conf = new SparkConf()
      .set("spark.shuffle.manager", GpuShuffleEnv.RAPIDS_SHUFFLE_CLASS)
      .set(RapidsConf.SHUFFLE_MANAGER_MODE.key,
        RapidsConf.RapidsShuffleManagerMode.MULTITHREADED.toString)
      .set(RapidsConf.SHUFFLE_MULTITHREADED_WRITER_THREADS.key, "2")
      .set(RapidsConf.SHUFFLE_MULTITHREADED_READER_THREADS.key, "2")
      .set(config.IO_ENCRYPTION_ENABLED.key, ioEncryption.toString)
      .set("spark.sql.adaptive.enabled", "false")
      .set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "400000")
      .set(RapidsConf.SHUFFLE_PARTITIONING_MAX_CPU_BATCH_SIZE.key, "65536")
      // The threaded writer's metrics need the DEBUG level.
      .set(RapidsConf.METRICS_LEVEL.key, "DEBUG")
    if (skipMerge) {
      conf.set(RapidsConf.MULTITHREADED_SHUFFLE_SKIP_MERGE.key, "true")
        .set(RapidsConf.OFF_HEAP_LIMIT_ENABLED.key, "true")
        .set(RapidsConf.OFF_HEAP_LIMIT_SIZE.key, "4g")
    }
    conf
  }

  Seq(false, true).foreach { skipMerge =>
    test(s"the MULTITHREADED writer's IO-encrypted shuffle reads back, skipMerge=$skipMerge") {
      TestUtils.withGpuSparkSession(multithreadedShuffleConf(ioEncryption = true, skipMerge)) {
        spark =>
          assert(GpuShuffleEnv.isRapidsShuffleAvailable(new RapidsConf(spark.sparkContext.getConf)))
          // IO encryption keeps the skip-merge catalog off.
          assert(GpuShuffleEnv.getMultithreadedCatalog.isEmpty)
          implicit val signaler: Signaler = ThreadSignaler
          failAfter(Span(120, Seconds)) {
            Seq[(String, Dataset[java.lang.Long] => Dataset[java.lang.Long])](
              "spread" -> (_.repartition(5, col("id") % 5)),
              "skewed" -> (_.repartition(5, col("id") * 0))
            ).foreach { case (name, shuffle) =>
              val df = shuffle(spark.range(0, 400000, 1, 2))
              val ids = df.collect().map(_.longValue)
              assertResult(400000, name)(ids.length)
              assertResult(400000L * 399999L / 2, name)(ids.sum)
              val plan = df.queryExecution.executedPlan
              assert(plan.find(_.isInstanceOf[GpuShuffleExchangeExecBase]).isDefined, plan)
              val rangeBatches = plan.collect {
                case r: com.nvidia.spark.rapids.GpuRangeExec => r.metrics("numOutputBatches").value
              }.sum
              assert(rangeBatches >= 8, s"$name: expected 4 range batches per map task")
              // Only the threaded writer adds to this metric.
              val inputFetchNs = plan.collect { case e: GpuShuffleExchangeExecBase =>
                e.metrics("rapidsThreadedWriterInputFetchTime").value
              }.sum
              assert(inputFetchNs > 0, s"$name: the threaded writer did not write this shuffle")
            }
          }
      }
    }
  }

  // Shows that the skipMerge session above would have used the catalog without IO encryption.
  test("a skipMerge session without IO encryption enables the catalog") {
    TestUtils.withGpuSparkSession(multithreadedShuffleConf(ioEncryption = false,
        skipMerge = true)) { spark =>
      assert(GpuShuffleEnv.getMultithreadedCatalog.isDefined)
      assertResult(400000L)(spark.range(0, 400000, 1, 2).repartition(5, col("id") % 5).count())
    }
  }
}
