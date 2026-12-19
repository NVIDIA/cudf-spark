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
{"spark":["330","350","400","420"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids

import java.io._
import java.lang.management.ManagementFactory
import java.nio.ByteBuffer
import java.util.Optional
import java.util.UUID
import java.util.concurrent.{CancellationException, CountDownLatch, Future, FutureTask, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger, AtomicLong, AtomicReference}

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer
import scala.reflect.ClassTag
import scala.util.control.NonFatal

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{MapOutputSegments, MultithreadedShuffleBufferCatalog, RapidsConf,
  SlicedSerializedColumnVector}
import com.nvidia.spark.rapids.spill.{ClosedPartialFileHandleException, SpillablePartialFileHandle,
  SpillFramework}
import org.mockito.{Mock, MockitoAnnotations}
import org.mockito.Answers.RETURNS_SMART_NULLS
import org.mockito.ArgumentMatchers.{any, anyInt, anyLong}
import org.mockito.Mockito._
import org.scalatest.{BeforeAndAfterAll, BeforeAndAfterEach}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.{HashPartitioner, SparkConf, SparkEnv, TaskContext}
import org.apache.spark.executor.{ShuffleWriteMetrics, TaskMetrics}
import org.apache.spark.internal.Logging
import org.apache.spark.network.buffer.ManagedBuffer
import org.apache.spark.serializer._
import org.apache.spark.shuffle.IndexShuffleBlockResolver
import org.apache.spark.shuffle.api.{ShuffleExecutorComponents, ShuffleMapOutputWriter,
  ShufflePartitionWriter, WritableByteChannelWrapper}
import org.apache.spark.shuffle.sort.io.{RapidsLocalDiskShuffleExecutorComponents,
  RapidsLocalDiskShuffleMapOutputWriter}
import org.apache.spark.sql.rapids.shims.{GpuShuffleBlockResolver, RapidsShuffleThreadedWriter}
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.storage._
import org.apache.spark.util.Utils


/**
 * A simple serializer for testing ColumnarBatch with SlicedSerializedColumnVector.
 */
class TestColumnarBatchSerializer extends Serializer with Serializable {
  override def newInstance(): SerializerInstance = new TestColumnarBatchSerializerInstance()
  override def supportsRelocationOfSerializedObjects: Boolean = true
}

class FailingTestColumnarBatchSerializer extends TestColumnarBatchSerializer {
  override def newInstance(): SerializerInstance = new TestColumnarBatchSerializerInstance() {
    override def serializeStream(s: OutputStream): SerializationStream =
      new TestColumnarBatchSerializationStream(s) {
        override def writeValue[T: ClassTag](value: T): SerializationStream =
          throw new IOException("injected serialization failure")
      }
  }
}

class InterruptingTestColumnarBatchSerializer extends TestColumnarBatchSerializer {
  val injected = new InterruptedException("injected interruption during serialization")

  override def newInstance(): SerializerInstance = new TestColumnarBatchSerializerInstance() {
    override def serializeStream(s: OutputStream): SerializationStream =
      new TestColumnarBatchSerializationStream(s) {
        override def writeValue[T: ClassTag](value: T): SerializationStream =
          throw injected
      }
  }
}

// Fails writeValue for the record with key 0 (partition 0); succeeds for all others.
// Deterministically triggers a merger failure on partition 0 while leaving other
// partitions' CompressedRecords alive in the queue.
class FailKeyZeroTestColumnarBatchSerializer extends TestColumnarBatchSerializer {
  override def newInstance(): SerializerInstance = new TestColumnarBatchSerializerInstance() {
    override def serializeStream(s: OutputStream): SerializationStream =
      new TestColumnarBatchSerializationStream(s) {
        private var currentKey = -1
        override def writeKey[T: ClassTag](key: T): SerializationStream = {
          currentKey = key.asInstanceOf[Int]
          super.writeKey(key)
        }
        override def writeValue[T: ClassTag](value: T): SerializationStream =
          if (currentKey == 0) {
            throw new IOException("injected failure for key 0 (partition 0)")
          } else {
            super.writeValue(value)
          }
      }
  }
}

class OutOfOrderTestColumnarBatchSerializer(
    firstStarted: CountDownLatch,
    secondSerialized: CountDownLatch,
    releaseFirst: CountDownLatch) extends TestColumnarBatchSerializer {
  override def newInstance(): SerializerInstance = new TestColumnarBatchSerializerInstance() {
    override def serializeStream(s: OutputStream): SerializationStream =
      new TestColumnarBatchSerializationStream(s) {
        private var key = -1

        override def writeKey[T: ClassTag](value: T): SerializationStream = {
          key = value.asInstanceOf[Int]
          if (key == 0) {
            firstStarted.countDown()
            releaseFirst.await()
          }
          super.writeKey(value)
        }

        override def writeValue[T: ClassTag](value: T): SerializationStream = {
          val result = super.writeValue(value)
          if (key == 7) {
            secondSerialized.countDown()
          }
          result
        }
      }
  }
}

class TestColumnarBatchSerializerInstance extends SerializerInstance {
  override def serialize[T: ClassTag](t: T): ByteBuffer = {
    val bos = new ByteArrayOutputStream()
    val stream = serializeStream(bos)
    stream.writeObject(t)
    stream.close()
    ByteBuffer.wrap(bos.toByteArray)
  }

  override def deserialize[T: ClassTag](bytes: ByteBuffer): T =
    throw new UnsupportedOperationException("Not implemented for test")

  override def deserialize[T: ClassTag](bytes: ByteBuffer, loader: ClassLoader): T =
    throw new UnsupportedOperationException("Not implemented for test")

  override def serializeStream(s: OutputStream): SerializationStream =
    new TestColumnarBatchSerializationStream(s)

  override def deserializeStream(s: InputStream): DeserializationStream =
    throw new UnsupportedOperationException("Not implemented for test")
}

class TestColumnarBatchSerializationStream(out: OutputStream) extends SerializationStream {
  private val dataOut = new DataOutputStream(out)

  override def writeObject[T: ClassTag](t: T): SerializationStream = {
    t match {
      case batch: ColumnarBatch =>
        dataOut.writeInt(batch.numCols())
        for (i <- 0 until batch.numCols()) {
          batch.column(i) match {
            case col: SlicedSerializedColumnVector =>
              val hmb = col.getWrap
              val size = hmb.getLength.toInt
              dataOut.writeInt(size)
              val bytes = new Array[Byte](size)
              hmb.getBytes(bytes, 0, 0, size)
              dataOut.write(bytes)
            case _ =>
              dataOut.writeInt(0)
          }
        }
      case key: Int =>
        dataOut.writeInt(key)
      case _ =>
        dataOut.writeInt(-1)
    }
    this
  }

  override def writeKey[T: ClassTag](key: T): SerializationStream = writeObject(key)
  override def writeValue[T: ClassTag](value: T): SerializationStream = writeObject(value)
  override def flush(): Unit = dataOut.flush()
  override def close(): Unit = dataOut.close()
}


// Shim for Spark 3.3.0+ createTempFile method
trait ShimIndexShuffleBlockResolver330 {
  def createTempFile(file: File): File
}

class TestIndexShuffleBlockResolver(conf: SparkConf, bm: BlockManager)
    extends IndexShuffleBlockResolver(conf, bm) with ShimIndexShuffleBlockResolver330 {
  override def createTempFile(file: File): File = null
}


class RapidsShuffleThreadedWriterSuite extends AnyFunSuite
    with BeforeAndAfterEach
    with BeforeAndAfterAll
    with MockitoSugar
    with Logging {

  @scala.annotation.nowarn("msg=consider using immutable val")
  @Mock(answer = RETURNS_SMART_NULLS) private var blockManager: BlockManager = _

  @scala.annotation.nowarn("msg=consider using immutable val")
  @Mock(answer = RETURNS_SMART_NULLS) private var diskBlockManager: DiskBlockManager = _

  @scala.annotation.nowarn("msg=consider using immutable val")
  @Mock(answer = RETURNS_SMART_NULLS) private var taskContext: TaskContext = _

  @scala.annotation.nowarn("msg=consider using immutable val")
  @Mock(answer = RETURNS_SMART_NULLS) private var blockResolver: TestIndexShuffleBlockResolver = _

  @scala.annotation.nowarn("msg=consider using immutable val")
  @Mock(answer = RETURNS_SMART_NULLS)
  private var dependency: GpuShuffleDependency[Int, ColumnarBatch, ColumnarBatch] = _

  private var taskMetrics: TaskMetrics = _
  private var tempDir: File = _
  private var outputFile: File = _
  private var shuffleExecutorComponents: ShuffleExecutorComponents = _
  private val conf: SparkConf = new SparkConf(loadDefaults = false)
    .set("spark.app.id", "sampleApp")
  private val temporaryFilesCreated: mutable.Buffer[File] = new ArrayBuffer[File]()
  private val blockIdToFileMap: mutable.Map[BlockId, File] = new mutable.HashMap[BlockId, File]
  private var shuffleHandle: ShuffleHandleWithMetrics[Int, ColumnarBatch, ColumnarBatch] = _

  // Track the sliced buffers (wrap) for cleanup, since incRefCountAndGetSize increases refCount
  private val slicedBuffersToClean: mutable.Buffer[HostMemoryBuffer] =
    new ArrayBuffer[HostMemoryBuffer]()

  private val numWriterThreads = 2

  private def createTestBatch(value: Int): ColumnarBatch = {
    val bufferSize = 64 + (value % 64)
    val hmb = HostMemoryBuffer.allocate(bufferSize)
    for (i <- 0 until bufferSize) {
      hmb.setByte(i, (value + i).toByte)
    }
    val cv = new SlicedSerializedColumnVector(hmb, 0, bufferSize)
    // Save the sliced buffer (wrap) for cleanup, NOT the original hmb
    // incRefCountAndGetSize will increase wrap's refCount, we need to close it once more
    slicedBuffersToClean += cv.getWrap
    // Close original hmb since SlicedSerializedColumnVector.slice() increased its refCount
    hmb.close()
    new ColumnarBatch(Array(cv), 1)
  }

  private def createTestRecords(keys: Iterator[Int]): Iterator[(Int, ColumnarBatch)] =
    keys.map(key => (key, createTestBatch(key)))

  private def createWriter(): RapidsShuffleThreadedWriter[Int, ColumnarBatch] = {
    new RapidsShuffleThreadedWriter[Int, ColumnarBatch](
      blockManager, shuffleHandle, 0L, conf,
      new ThreadSafeShuffleWriteMetricsReporter(taskContext.taskMetrics().shuffleWriteMetrics),
      1024 * 1024, shuffleExecutorComponents, numWriterThreads)
  }

  private def useUncompressedShuffleOutput(): Unit = {
    conf.set("spark.shuffle.compress", "false")
    when(blockManager.serializerManager)
      .thenReturn(new SerializerManager(new TestColumnarBatchSerializer(), conf))
  }

  private def readPartitionKeys(
      writer: RapidsShuffleThreadedWriter[Int, ColumnarBatch],
      partitionId: Int): Seq[Int] = {
    val lengths = writer.getPartitionLengths
    val partitionStart = lengths.take(partitionId).sum
    val partitionEnd = partitionStart + lengths(partitionId)
    val keys = new ArrayBuffer[Int]()
    val input = new RandomAccessFile(outputFile, "r")
    try {
      input.seek(partitionStart)
      while (input.getFilePointer < partitionEnd) {
        keys += input.readInt()
        val numColumns = input.readInt()
        (0 until numColumns).foreach { _ =>
          val size = input.readInt()
          input.seek(input.getFilePointer + size)
        }
      }
    } finally {
      input.close()
    }
    keys.toSeq
  }

  private def countThreads(prefix: String): Int = {
    Thread.getAllStackTraces.keySet().toArray.count {
      case thread: Thread => thread.isAlive && thread.getName.startsWith(prefix)
      case _ => false
    }
  }

  private def waitForThreadCount(prefix: String, expectedMaximum: Int): Unit = {
    val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
    while (countThreads(prefix) > expectedMaximum && System.nanoTime() < deadline) {
      Thread.sleep(10)
    }
    assert(countThreads(prefix) <= expectedMaximum,
      s"Threads with prefix $prefix did not fall to $expectedMaximum or fewer")
  }

  private def submitWriterTask(body: => Unit): FutureTask[Void] = {
    val task = new FutureTask[Void](() => {
      body
      null
    })
    RapidsShuffleInternalManagerBase.queueWriteTask(task)
    task
  }

  private def submitMergerTask(body: => Unit): FutureTask[Void] = {
    val task = new FutureTask[Void](() => {
      body
      null
    })
    RapidsShuffleInternalManagerBase.executeMergerTask(task)
    task
  }

  private def assertCancelled(future: Future[_]): Unit = {
    assert(future.isDone)
    assert(future.isCancelled)
    assertThrows[CancellationException](future.get())
  }

  private def useOutOfOrderBatchCompletion(
      firstBatchBlocked: CountDownLatch,
      releaseFirstBatch: CountDownLatch,
      secondBatchCompleted: CountDownLatch): Unit = {
    val nextWriterNumber = new AtomicInteger(0)
    shuffleExecutorComponents = new RapidsLocalDiskShuffleExecutorComponents(
      conf, blockManager, blockResolver) {
      override def createMapOutputWriter(
          shuffleId: Int,
          mapTaskId: Long,
          numPartitions: Int): ShuffleMapOutputWriter = {
        val writerNumber = nextWriterNumber.getAndIncrement()
        new RapidsLocalDiskShuffleMapOutputWriter(
          shuffleId, mapTaskId, numPartitions, blockResolver, conf) {
          override def getPartitionWriter(reducePartitionId: Int): ShufflePartitionWriter = {
            val delegate = super.getPartitionWriter(reducePartitionId)
            new ShufflePartitionWriter {
              override def openStream(): OutputStream = {
                new FilterOutputStream(delegate.openStream()) {
                  override def write(bytes: Array[Byte], offset: Int, length: Int): Unit = {
                    if (writerNumber == 0 && reducePartitionId == 0) {
                      firstBatchBlocked.countDown()
                      assert(releaseFirstBatch.await(5, TimeUnit.SECONDS),
                        "second batch merger did not complete")
                    }
                    super.write(bytes, offset, length)
                  }

                  override def close(): Unit = {
                    super.close()
                    if (writerNumber == 1 && reducePartitionId == numPartitions - 1) {
                      // Batch 1 occupies the other merger thread. This marker cannot run until
                      // the current batch 2 merger step returns and completes its future.
                      RapidsShuffleInternalManagerBase.executeMergerTask(() => {
                        secondBatchCompleted.countDown()
                        releaseFirstBatch.countDown()
                      })
                    }
                  }
                }
              }

              override def openChannelWrapper(): Optional[WritableByteChannelWrapper] =
                delegate.openChannelWrapper()

              override def getNumBytesWritten(): Long = delegate.getNumBytesWritten
            }
          }
        }
      }
    }
  }

  /**
   * Verify write results including partition data presence.
   * @param partitionsWithData Set of partition IDs that should have data
   * @param minWritesPerPartition Optional map specifying minimum write count per partition.
   *                              Used to verify multiple batches wrote to same partition.
   */
  private def verifyWrite(
      writer: RapidsShuffleThreadedWriter[Int, ColumnarBatch],
      expectedRecords: Int,
      partitionsWithData: Set[Int],
      minWritesPerPartition: Map[Int, Int] = Map.empty): Unit = {
    val partitionLengths = writer.getPartitionLengths
    val numPartitions = partitionLengths.length

    // Basic checks
    assert(partitionLengths.sum === outputFile.length(),
      s"Partition lengths sum ${partitionLengths.sum} != file length ${outputFile.length()}")
    assert(writer.getBytesInFlight == 0, "bytesInFlight should be 0 after completion")
    assert(taskContext.taskMetrics().shuffleWriteMetrics.recordsWritten === expectedRecords,
      s"Expected $expectedRecords records, got " +
        s"${taskContext.taskMetrics().shuffleWriteMetrics.recordsWritten}")

    // Verify each partition that should have data actually has data
    for (partitionId <- partitionsWithData) {
      assert(partitionLengths(partitionId) > 0,
        s"Partition $partitionId should have data but length is ${partitionLengths(partitionId)}")
    }

    // Verify partitions NOT in the set are empty
    for (partitionId <- 0 until numPartitions if !partitionsWithData.contains(partitionId)) {
      assert(partitionLengths(partitionId) == 0,
        s"Partition $partitionId should be empty but length is ${partitionLengths(partitionId)}")
    }

    // Verify multiple writes to same partition by checking data length
    // Each write to partition P adds at least minBytesPerWrite bytes
    // (key int + column count int + buffer size int + buffer data)
    val minBytesPerWrite = 4 + 4 + 4 + 64 // at least 76 bytes per record
    for ((partitionId, minWrites) <- minWritesPerPartition) {
      val expectedMinLength = minWrites * minBytesPerWrite
      assert(partitionLengths(partitionId) >= expectedMinLength,
        s"Partition $partitionId: expected at least $minWrites writes " +
          s"(>= $expectedMinLength bytes), but got ${partitionLengths(partitionId)} bytes. " +
          s"This suggests fewer records were written than expected.")
    }
  }

  override def beforeAll(): Unit = {
    RapidsShuffleInternalManagerBase.startThreadPoolIfNeeded(numWriterThreads, 0)
  }

  override def afterAll(): Unit = {
    RapidsShuffleInternalManagerBase.stopThreadPool()
  }

  override def beforeEach(): Unit = {
    super.beforeEach()
    SpillFramework.initialize(new RapidsConf(conf))
    RapidsShuffleInternalManagerBase.startThreadPoolIfNeeded(numWriterThreads, 0)
    TaskContext.setTaskContext(taskContext)
    MockitoAnnotations.openMocks(this).close()
    conf.set("spark.shuffle.compress", "true")
    tempDir = Utils.createTempDir()
    outputFile = File.createTempFile("shuffle", null, tempDir)
    taskMetrics = spy(new TaskMetrics)
    val shuffleWriteMetrics = new ShuffleWriteMetrics
    shuffleHandle = new ShuffleHandleWithMetrics[Int, ColumnarBatch, ColumnarBatch](
      0, Map.empty, dependency)
    when(dependency.partitioner).thenReturn(new HashPartitioner(7))
    when(dependency.serializer).thenReturn(new TestColumnarBatchSerializer())
    when(taskMetrics.shuffleWriteMetrics).thenReturn(shuffleWriteMetrics)
    when(taskContext.taskMetrics()).thenReturn(taskMetrics)
    when(blockResolver.getDataFile(0, 0)).thenReturn(outputFile)
    when(blockManager.diskBlockManager).thenReturn(diskBlockManager)
    when(blockManager.serializerManager)
      .thenReturn(new SerializerManager(new TestColumnarBatchSerializer(), conf))

    when(blockResolver.writeMetadataFileAndCommit(
      anyInt, anyLong, any(classOf[Array[Long]]), any(classOf[Array[Long]]), any(classOf[File])))
      .thenAnswer { invocationOnMock =>
        val tmp = invocationOnMock.getArguments()(4).asInstanceOf[File]
        if (tmp != null) {
          outputFile.delete
          tmp.renameTo(outputFile)
        }
        null
      }

    when(blockManager.getDiskWriter(
      any[BlockId], any[File], any[SerializerInstance], anyInt(), any[ShuffleWriteMetrics]))
      .thenAnswer { invocation =>
        val args = invocation.getArguments
        val manager = new SerializerManager(new TestColumnarBatchSerializer(), conf)
        new DiskBlockObjectWriter(
          args(1).asInstanceOf[File], manager, args(2).asInstanceOf[SerializerInstance],
          args(3).asInstanceOf[Int], syncWrites = false,
          args(4).asInstanceOf[ShuffleWriteMetrics], blockId = args(0).asInstanceOf[BlockId])
      }

    when(diskBlockManager.createTempShuffleBlock())
      .thenAnswer { _ =>
        val blockId = new TempShuffleBlockId(UUID.randomUUID)
        val file = new File(tempDir, blockId.name)
        blockIdToFileMap.put(blockId, file)
        temporaryFilesCreated += file
        (blockId, file)
      }

    shuffleExecutorComponents =
      new RapidsLocalDiskShuffleExecutorComponents(conf, blockManager, blockResolver)
  }

  override def afterEach(): Unit = {
    TaskContext.unset()
    RapidsShuffleInternalManagerBase.stopThreadPool()
    SpillFramework.shutdown()
    blockIdToFileMap.clear()
    temporaryFilesCreated.clear()
    // Close sliced buffers to release the refCount added by incRefCountAndGetSize
    slicedBuffersToClean.foreach { buf =>
      try { buf.close() } catch { case NonFatal(_) => }
    }
    slicedBuffersToClean.clear()
    try { Utils.deleteRecursively(tempDir) } catch { case NonFatal(_) => }
  }

  // ==================== Basic Tests ====================

  test("write empty iterator") {
    val writer = createWriter()
    writer.write(Iterator.empty)
    writer.stop(true)
    assert(writer.getPartitionLengths.sum === 0)
    assert(outputFile.length() === 0)
  }

  test("single batch: sequential partitions") {
    // Single batch with strictly increasing partition IDs
    // Input: 0,1,2,3,4,5,6 -> all in one batch
    val writer = createWriter()
    writer.write(createTestRecords(Iterator(0, 1, 2, 3, 4, 5, 6)))
    writer.stop(true)
    verifyWrite(writer, expectedRecords = 7, partitionsWithData = Set(0, 1, 2, 3, 4, 5, 6))
  }

  // ==================== Skip-merge catalog ====================

  // Runs body with the skip-merge catalog enabled through GpuShuffleEnv's own gating.
  private def withSkipMergeCatalog(body: MultithreadedShuffleBufferCatalog => Unit): Unit = {
    val sparkConf = new SparkConf(loadDefaults = false)
      .set("spark.shuffle.manager", GpuShuffleEnv.RAPIDS_SHUFFLE_CLASS)
      .set("spark.rapids.shuffle.mode", "MULTITHREADED")
      .set("spark.rapids.shuffle.multithreaded.skipMerge", "true")
      .set("spark.rapids.memory.host.offHeapLimit.enabled", "true")
    val sparkEnv = mock[SparkEnv]
    when(sparkEnv.conf).thenReturn(sparkConf)
    when(sparkEnv.blockManager).thenReturn(blockManager)
    SparkEnv.set(sparkEnv)
    try {
      GpuShuffleEnv.init(new RapidsConf(sparkConf))
      body(GpuShuffleEnv.getMultithreadedCatalog.getOrElse(fail("skip-merge catalog not enabled")))
    } finally {
      GpuShuffleEnv.shutdown()
      SparkEnv.set(null)
    }
  }

  // Records the lengths the writer builds its MapStatus from, because Databricks shims return
  // MapStatusWithStats, which has no getSizeForBlock. The override's result type is left to
  // inference so it compiles against either shim; do not declare it.
  private class MapStatusLengthsWriter extends RapidsShuffleThreadedWriter[Int, ColumnarBatch](
      blockManager, shuffleHandle, 0L, conf,
      new ThreadSafeShuffleWriteMetricsReporter(taskContext.taskMetrics().shuffleWriteMetrics),
      1024 * 1024, shuffleExecutorComponents, numWriterThreads) {
    var mapStatusLengths: Option[Seq[Long]] = None

    override def getMapStatus(
        loc: BlockManagerId,
        uncompressedSizes: Array[Long],
        mapTaskId: Long) = {
      mapStatusLengths = Some(uncompressedSizes.toList)
      super.getMapStatus(loc, uncompressedSizes, mapTaskId)
    }
  }

  test("skip-merge: an empty attempt reports the lengths of the output kept for its map id") {
    withSkipMergeCatalog { catalog =>
      catalog.registerShuffle(0)
      val lengths = Array(0L, 5L, 0L, 0L, 0L, 0L, 3L)
      val earlier = new MapOutputSegments.Builder()
        .addPartialFile(mock[SpillablePartialFileHandle], lengths).build()
      assert(catalog.publishMapOutput(0, 0L, earlier).isDefined)

      val writer = new MapStatusLengthsWriter
      writer.write(Iterator.empty)
      // Reducers fetch exactly the blocks the MapStatus reports as non-empty.
      assert(writer.stop(true).isDefined)
      assertResult(Some(lengths.toSeq))(writer.mapStatusLengths)
      catalog.unregisterShuffle(0)
    }
  }

  test("skip-merge: an attempt with data keeps the empty output published first") {
    withSkipMergeCatalog { catalog =>
      catalog.registerShuffle(0)
      val emptyAttempt = createWriter()
      emptyAttempt.write(Iterator.empty)
      emptyAttempt.stop(true)

      val writer = new MapStatusLengthsWriter
      writer.write(createTestRecords(Iterator(0, 1, 2)))
      assert(writer.stop(true).isDefined)
      assertResult(Some(Seq.fill(7)(0L)))(writer.mapStatusLengths)
      assert((0 until 7).forall(r => !catalog.hasData(ShuffleBlockId(0, 0L, r))))
      catalog.unregisterShuffle(0)
    }
  }

  test("skip-merge: a writer whose shuffle was cleaned up fails instead of reporting lengths") {
    withSkipMergeCatalog { _ =>
      // Nothing registered, as when cleanup ran on this executor after the task's getWriter.
      val emptyAttempt = createWriter()
      intercept[IllegalStateException](emptyAttempt.write(Iterator.empty))
      emptyAttempt.stop(false)

      val writer = createWriter()
      intercept[IllegalStateException](writer.write(createTestRecords(Iterator(0, 1, 2))))
      writer.stop(false)
    }
  }

  test("skip-merge: the resolver serves a catalog block and falls back to disk otherwise") {
    withSkipMergeCatalog { catalog =>
      catalog.registerShuffle(0)
      val output = new MapOutputSegments.Builder()
        .addPartialFile(mock[SpillablePartialFileHandle], Array(0L, 5L, 0L)).build()
      assert(catalog.publishMapOutput(0, 0L, output).isDefined)
      val disk = mock[IndexShuffleBlockResolver]
      val diskBuffer = mock[ManagedBuffer]
      when(disk.getBlockData(any[BlockId](), any[Option[Array[String]]]())).thenReturn(diskBuffer)
      val resolver = new GpuShuffleBlockResolver(disk, null)

      assertResult(5L)(resolver.getBlockData(ShuffleBlockId(0, 0L, 1), None).size())
      verify(disk, never()).getBlockData(any[BlockId](), any[Option[Array[String]]]())
      // An empty reduce id of a published map, and a map this executor never wrote, go to disk.
      assert(resolver.getBlockData(ShuffleBlockId(0, 0L, 2), None) eq diskBuffer)
      assert(resolver.getBlockData(ShuffleBlockId(0, 1L, 1), None) eq diskBuffer)
      catalog.unregisterShuffle(0)
    }
  }

  // ==================== Multi-batch: Basic Scenarios ====================

  test("multi-batch: batch2 fills batch1 gaps") {
    // Batch1: 1,3,5 (odd partitions)
    // Batch2: 0,2,4 (even partitions, triggered by 0 < 5)
    // Result: partition 6 empty
    val writer = createWriter()
    writer.write(createTestRecords(Iterator(1, 3, 5, 0, 2, 4)))
    writer.stop(true)
    // Both batch1 (1,3,5) and batch2 (0,2,4) data must be present
    verifyWrite(writer, expectedRecords = 6, partitionsWithData = Set(0, 1, 2, 3, 4, 5))
  }

  test("multi-batch: extreme jump max to min") {
    // Batch1: 6 (max partition only)
    // Batch2: 0 (min partition only, triggered by 0 < 6)
    // Result: partitions 1-5 empty
    val writer = createWriter()
    writer.write(createTestRecords(Iterator(6, 0)))
    writer.stop(true)
    // batch1 has partition 6, batch2 has partition 0
    verifyWrite(writer, expectedRecords = 2, partitionsWithData = Set(0, 6))
  }

  // ==================== Multi-batch: Overlap Scenarios ====================

  test("multi-batch: partitions overlap between batches") {
    // Batch1: 1,3,5
    // Batch2: 3,4,5 (triggered by 3 < 5, partitions 3,5 written again)
    // Partitions 3,5 have data from BOTH batches
    val writer = createWriter()
    writer.write(createTestRecords(Iterator(1, 3, 5, 3, 4, 5)))
    writer.stop(true)
    // batch1 contributes 1,3,5; batch2 contributes 3,4,5 -> union is 1,3,4,5
    // Partitions 3 and 5 should have 2 writes each
    verifyWrite(writer, expectedRecords = 6, partitionsWithData = Set(1, 3, 4, 5),
      minWritesPerPartition = Map(3 -> 2, 5 -> 2))
  }

  test("multi-batch: batch2 fully within batch1 range") {
    // Batch1: 0,1,2,3,4,5,6 (all partitions)
    // Batch2: 2,3,4 (triggered by 2 < 6, subset of batch1)
    val writer = createWriter()
    writer.write(createTestRecords(Iterator(0, 1, 2, 3, 4, 5, 6, 2, 3, 4)))
    writer.stop(true)
    // All 7 partitions have data; partitions 2,3,4 have 2 writes each
    verifyWrite(writer, expectedRecords = 10, partitionsWithData = Set(0, 1, 2, 3, 4, 5, 6),
      minWritesPerPartition = Map(2 -> 2, 3 -> 2, 4 -> 2))
  }

  // ==================== Multi-batch: Repeated Partitions ====================

  test("single batch: same partition repeated") {
    // Consecutive identical partition IDs can occur in two scenarios:
    // 1. Reslicing: a large partition is split into multiple smaller batches
    // 2. Data skew: multiple GPU batches each containing only the same partition's data
    // In both cases, they should be merged into a single shuffle batch (more efficient,
    // fewer partial files). This does NOT affect correctness since shuffle write only
    // cares about final data completeness per partition.
    // Input: 0,0,0,0,0 -> all in one batch
    val writer = createWriter()
    writer.write(createTestRecords(Iterator(0, 0, 0, 0, 0)))
    writer.stop(true)
    // Only partition 0 has data, all 5 records in a single batch
    // Verify partition 0 was written 5 times
    verifyWrite(writer, expectedRecords = 5, partitionsWithData = Set(0),
      minWritesPerPartition = Map(0 -> 5))
  }

  test("multi-batch: strictly decreasing creates one batch per record") {
    // Input: 5,4,3,2,1,0
    // Each partition ID < previous max, so 6 batches total
    // Batch1:5, Batch2:4, Batch3:3, Batch4:2, Batch5:1, Batch6:0
    val writer = createWriter()
    writer.write(createTestRecords(Iterator(5, 4, 3, 2, 1, 0)))
    writer.stop(true)
    // All batches contribute: partitions 0,1,2,3,4,5 have data
    verifyWrite(writer, expectedRecords = 6, partitionsWithData = Set(0, 1, 2, 3, 4, 5))
  }

  test("multi-batch: oscillating between two partitions") {
    // Input: 2,5,2,5,2,5
    // Batch1: 2,5; Batch2: 2,5; Batch3: 2,5
    val writer = createWriter()
    writer.write(createTestRecords(Iterator(2, 5, 2, 5, 2, 5)))
    writer.stop(true)
    // Only partitions 2 and 5 have data (from all 3 batches)
    // Each partition should have 3 writes
    verifyWrite(writer, expectedRecords = 6, partitionsWithData = Set(2, 5),
      minWritesPerPartition = Map(2 -> 3, 5 -> 3))
  }

  // ==================== Multi-batch: Size Variations ====================

  test("multi-batch: batch1 sparse, batch2 full") {
    // Batch1: 0,6 (only first and last)
    // Batch2: 0,1,2,3,4,5,6 (all partitions, triggered by 0 < 6)
    val writer = createWriter()
    writer.write(createTestRecords(Iterator(0, 6, 0, 1, 2, 3, 4, 5, 6)))
    writer.stop(true)
    // batch1 contributes 0,6; batch2 contributes all -> all partitions have data
    // Partitions 0 and 6 should have 2 writes each
    verifyWrite(writer, expectedRecords = 9, partitionsWithData = Set(0, 1, 2, 3, 4, 5, 6),
      minWritesPerPartition = Map(0 -> 2, 6 -> 2))
  }

  test("multi-batch: batch2 extends beyond batch1 range") {
    // Batch1: 2,3 (middle partitions)
    // Batch2: 0,1,4,5,6 (triggered by 0 < 3, covers both sides)
    val writer = createWriter()
    writer.write(createTestRecords(Iterator(2, 3, 0, 1, 4, 5, 6)))
    writer.stop(true)
    // batch1: 2,3; batch2: 0,1,4,5,6 -> all partitions
    verifyWrite(writer, expectedRecords = 7, partitionsWithData = Set(0, 1, 2, 3, 4, 5, 6))
  }

  // ==================== Multi-batch: Three+ Batches ====================

  test("multi-batch: three batches interleaved") {
    // Batch1: 2,4,6
    // Batch2: 1,3,5 (triggered by 1 < 6)
    // Batch3: 0 (triggered by 0 < 5)
    val writer = createWriter()
    writer.write(createTestRecords(Iterator(2, 4, 6, 1, 3, 5, 0)))
    writer.stop(true)
    // batch1: 2,4,6; batch2: 1,3,5; batch3: 0 -> all partitions
    verifyWrite(writer, expectedRecords = 7, partitionsWithData = Set(0, 1, 2, 3, 4, 5, 6))
  }

  // ==================== Merger Pool Tests ====================

  test("writer pool preserves partition order when compression completes out of order") {
    useUncompressedShuffleOutput()
    val firstStarted = new CountDownLatch(1)
    val secondSerialized = new CountDownLatch(1)
    val releaseFirst = new CountDownLatch(1)
    when(dependency.serializer).thenReturn(
      new OutOfOrderTestColumnarBatchSerializer(firstStarted, secondSerialized, releaseFirst))
    val writer = createWriter()
    @volatile var writeFailure: Throwable = null
    val writeThread = new Thread(() => {
      try {
        writer.write(createTestRecords(Iterator(0, 7)))
      } catch {
        case t: Throwable => writeFailure = t
      }
    })

    try {
      writeThread.start()
      assert(firstStarted.await(5, TimeUnit.SECONDS), "first compression task did not start")
      assert(secondSerialized.await(5, TimeUnit.SECONDS),
        "second compression task did not complete ahead of the first")
      releaseFirst.countDown()
      writeThread.join(5000)
      assert(!writeThread.isAlive, "writer did not finish")
      if (writeFailure != null) {
        throw writeFailure
      }
      writer.stop(true)
      assert(readPartitionKeys(writer, 0) === Seq(0, 7))
    } finally {
      releaseFirst.countDown()
      writer.stop(false)
      if (writeThread.isAlive) {
        writeThread.join(5000)
      }
    }
  }

  test("writer preserves record order when batch mergers complete out of order") {
    useUncompressedShuffleOutput()
    val firstBatchBlocked = new CountDownLatch(1)
    val releaseFirstBatch = new CountDownLatch(1)
    val secondBatchCompleted = new CountDownLatch(1)
    useOutOfOrderBatchCompletion(
      firstBatchBlocked, releaseFirstBatch, secondBatchCompleted)

    val keys = Iterator(0, 6, 7, 14).zipWithIndex.map { case (key, index) =>
      if (index == 1) {
        assert(firstBatchBlocked.await(5, TimeUnit.SECONDS), "first batch merger did not block")
      }
      key
    }
    val writer = createWriter()
    try {
      writer.write(createTestRecords(keys))
      assert(secondBatchCompleted.await(5, TimeUnit.SECONDS),
        "second batch merger did not finish before the first")
      writer.stop(true)
      assert(readPartitionKeys(writer, 0) === Seq(0, 7, 14))
    } finally {
      releaseFirstBatch.countDown()
      writer.stop(false)
    }
  }

  test("shuffle pools remain bounded across shutdown and reinitialization") {
    val writerThreads = 2
    val readerThreads = 3
    RapidsShuffleInternalManagerBase.stopThreadPool()
    waitForThreadCount("rapids-shuffle-writer-", 0)
    waitForThreadCount("rapids-shuffle-reader-", 0)
    waitForThreadCount("rapids-shuffle-merger-", 0)

    try {
      RapidsShuffleInternalManagerBase.startThreadPoolIfNeeded(writerThreads, readerThreads)
      val writerStarted = new CountDownLatch(writerThreads)
      val readerStarted = new CountDownLatch(readerThreads)
      val mergerStarted = new CountDownLatch(writerThreads)
      val releaseTasks = new CountDownLatch(1)
      val writerTasks = (0 until writerThreads * 2).map { _ =>
        submitWriterTask {
          writerStarted.countDown()
          releaseTasks.await()
        }
      }
      val readerTasks = (0 until readerThreads * 2).map { _ =>
        RapidsShuffleInternalManagerBase.queueReadTask(() => {
          readerStarted.countDown()
          releaseTasks.await()
          null
        })
      }
      val mergerTasks = (0 until writerThreads * 2).map { _ =>
        submitMergerTask {
          mergerStarted.countDown()
          releaseTasks.await()
        }
      }

      assert(writerStarted.await(5, TimeUnit.SECONDS), "writer pool did not reach its limit")
      assert(readerStarted.await(5, TimeUnit.SECONDS), "reader pool did not reach its limit")
      assert(mergerStarted.await(5, TimeUnit.SECONDS), "merger pool did not reach its limit")
      assert(countThreads("rapids-shuffle-writer-") <= writerThreads)
      assert(countThreads("rapids-shuffle-reader-") <= readerThreads)
      assert(countThreads("rapids-shuffle-merger-") <= writerThreads)

      releaseTasks.countDown()
      (writerTasks ++ readerTasks ++ mergerTasks).foreach(_.get(5, TimeUnit.SECONDS))
      RapidsShuffleInternalManagerBase.stopThreadPool()
      waitForThreadCount("rapids-shuffle-writer-", 0)
      waitForThreadCount("rapids-shuffle-reader-", 0)
      waitForThreadCount("rapids-shuffle-merger-", 0)

      RapidsShuffleInternalManagerBase.startThreadPoolIfNeeded(1, 1)
      submitWriterTask(()).get(5, TimeUnit.SECONDS)
      RapidsShuffleInternalManagerBase.queueReadTask(() => null).get(5, TimeUnit.SECONDS)
      submitMergerTask(()).get(5, TimeUnit.SECONDS)
      assert(countThreads("rapids-shuffle-writer-") <= 1)
      assert(countThreads("rapids-shuffle-reader-") <= 1)
      assert(countThreads("rapids-shuffle-merger-") <= 1)
    } finally {
      RapidsShuffleInternalManagerBase.stopThreadPool()
      RapidsShuffleInternalManagerBase.startThreadPoolIfNeeded(numWriterThreads, 0)
    }
  }

  test("mergers yield while producers are blocked") {
    val producersBlocked = new CountDownLatch(numWriterThreads)
    val releaseProducers = new CountDownLatch(1)
    val blockedWriters = (0 until numWriterThreads).map(_ => createWriter())
    val blockedRecords = (0 until numWriterThreads).map(createTestBatch)
    val blockedThreads = blockedWriters.zip(blockedRecords).map { case (writer, batch) =>
      val input = new Iterator[(Int, ColumnarBatch)] {
        private var hasNextCalls = 0
        private var recordReturned = false

        override def hasNext: Boolean = {
          hasNextCalls += 1
          if (hasNextCalls <= 2) {
            true
          } else {
            producersBlocked.countDown()
            releaseProducers.await()
            false
          }
        }

        override def next(): (Int, ColumnarBatch) = {
          require(!recordReturned)
          recordReturned = true
          (0, batch)
        }
      }
      new Thread(() => {
        try {
          writer.write(input)
        } catch {
          case NonFatal(_) => // Expected when the blocked writer is cancelled during cleanup.
        }
      })
    }

    val unrelatedWriter = createWriter()
    var unrelatedStopped = false
    @volatile var unrelatedFailure: Throwable = null
    val unrelatedThread = new Thread(() => {
      try {
        unrelatedWriter.write(createTestRecords(Iterator(1)))
      } catch {
        case t: Throwable => unrelatedFailure = t
      }
    })
    try {
      blockedThreads.foreach(_.start())
      assert(producersBlocked.await(5, TimeUnit.SECONDS), "producers did not block")

      // Wait until both mergers have written their first record. In the old implementation they
      // then occupy all merger slots waiting for their blocked producers. Cooperative mergers
      // yield at this point and leave the bounded pool available for unrelated work.
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      while (blockedWriters.exists(_.getBytesInFlight != 0) && System.nanoTime() < deadline) {
        Thread.sleep(10)
      }
      assert(blockedWriters.forall(_.getBytesInFlight == 0),
        "blocking mergers did not drain their first records")

      unrelatedThread.start()
      unrelatedThread.join(5000)
      assert(!unrelatedThread.isAlive, "unrelated merger was blocked by waiting producers")
      if (unrelatedFailure != null) {
        throw unrelatedFailure
      }
      unrelatedWriter.stop(true)
      unrelatedStopped = true

      val mergerThreadCount = Thread.getAllStackTraces.keySet().toArray.count {
        case thread: Thread => thread.getName.startsWith("rapids-shuffle-merger-")
        case _ => false
      }
      assert(mergerThreadCount <= numWriterThreads,
        s"Expected at most $numWriterThreads merger threads, found $mergerThreadCount")
    } finally {
      if (!unrelatedStopped) {
        unrelatedWriter.stop(false)
      }
      blockedWriters.foreach(_.stop(false))
      releaseProducers.countDown()
      blockedThreads.foreach(_.join(5000))
      if (unrelatedThread.isAlive) {
        unrelatedThread.join(5000)
      }
    }
  }

  test("merger resumes after compression future completes") {
    val blockersStarted = new CountDownLatch(numWriterThreads)
    val releaseBlockers = new CountDownLatch(1)
    val writerBlockers = (0 until numWriterThreads).map { _ =>
      submitWriterTask {
        blockersStarted.countDown()
        releaseBlockers.await()
      }
    }
    assert(blockersStarted.await(5, TimeUnit.SECONDS), "writer blockers did not start")

    val writer = createWriter()
    var writerStopped = false
    @volatile var writeFailure: Throwable = null
    val writeThread = new Thread(() => {
      try {
        writer.write(createTestRecords(Iterator(0)))
      } catch {
        case t: Throwable => writeFailure = t
      }
    })

    try {
      writeThread.start()
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      while (writer.getBytesInFlight == 0 && System.nanoTime() < deadline) {
        Thread.sleep(10)
      }
      assert(writer.getBytesInFlight > 0, "compression future was not queued")

      // The merger has yielded because the compression future is incomplete. FutureTask.done
      // must schedule another merger step after the writer slot is released.
      releaseBlockers.countDown()
      writeThread.join(5000)
      assert(!writeThread.isAlive, "merger did not resume after compression completed")
      if (writeFailure != null) {
        throw writeFailure
      }
      writer.stop(true)
      writerStopped = true
    } finally {
      releaseBlockers.countDown()
      writerBlockers.foreach(_.get(5, TimeUnit.SECONDS))
      if (!writerStopped) {
        writer.stop(false)
      }
      if (writeThread.isAlive) {
        writeThread.join(5000)
      }
    }
  }

  test("merger propagates an exceptional compression future without hanging") {
    val blockersStarted = new CountDownLatch(numWriterThreads)
    val releaseBlockers = new CountDownLatch(1)
    val writerBlockers = (0 until numWriterThreads).map { _ =>
      submitWriterTask {
        blockersStarted.countDown()
        releaseBlockers.await()
      }
    }
    assert(blockersStarted.await(5, TimeUnit.SECONDS), "writer blockers did not start")

    when(dependency.serializer).thenReturn(new FailingTestColumnarBatchSerializer())
    val writer = createWriter()
    @volatile var writeFailure: Throwable = null
    val writeThread = new Thread(() => {
      try {
        writer.write(createTestRecords(Iterator(0)))
      } catch {
        case t: Throwable => writeFailure = t
      }
    })

    try {
      writeThread.start()
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      while (writer.getBytesInFlight == 0 && System.nanoTime() < deadline) {
        Thread.sleep(10)
      }
      assert(writer.getBytesInFlight > 0, "compression future was not queued")

      releaseBlockers.countDown()
      writeThread.join(5000)
      assert(!writeThread.isAlive, "exceptional compression future left the merger waiting")
      assert(writeFailure.isInstanceOf[IOException],
        s"Expected IOException, got ${Option(writeFailure).map(_.getClass.getName)}")
    } finally {
      releaseBlockers.countDown()
      writerBlockers.foreach(_.get(5, TimeUnit.SECONDS))
      writer.stop(false)
      if (writeThread.isAlive) {
        writeThread.join(5000)
      }
    }
  }

  // Regression test for https://github.com/NVIDIA/cudf-spark/issues/15611
  test("compression failure must release bytes-in-flight quota or producer deadlocks") {
    // Scenario: producer acquires quota for record 0 (64 bytes), queues its compression task.
    // maxBytesInFlight=100 means record 1 (65 bytes) cannot be acquired: 64+65=129>100, so
    // the producer blocks on acquireOrBlock. The compression task for record 0 then fails.
    // Bug: the failure path did not release the 64-byte quota, so the producer blocked forever.
    // Fix: on compression failure the stranded quota must be released to wake the producer.
    when(dependency.serializer).thenReturn(new FailingTestColumnarBatchSerializer())
    val writer = new RapidsShuffleThreadedWriter[Int, ColumnarBatch](
      blockManager, shuffleHandle, 0L, conf,
      new ThreadSafeShuffleWriteMetricsReporter(taskContext.taskMetrics().shuffleWriteMetrics),
      100L, // record 0 = 64 bytes, record 1 = 65 bytes; 64+65=129 > 100 -> record 1 blocks
      shuffleExecutorComponents, numWriterThreads)

    @volatile var writeFailure: Throwable = null
    val writeThread = new Thread(() => {
      try {
        writer.write(createTestRecords(Iterator(0, 1)))
      } catch {
        case t: Throwable => writeFailure = t
      }
    })

    try {
      writeThread.start()
      writeThread.join(5000)
      assert(!writeThread.isAlive,
        "producer deadlocked: compression failure did not release bytes-in-flight quota")
      assert(writeFailure != null,
        "expected write() to throw IOException after compression failure")
      assert(writeFailure.isInstanceOf[IOException],
        s"expected IOException but got ${writeFailure.getClass.getName}: " +
          writeFailure.getMessage)
      assert(writer.getBytesInFlight == 0,
        s"bytes in flight leaked after failure: ${writer.getBytesInFlight}")
    } finally {
      writer.stop(false)
      if (writeThread.isAlive) {
        writeThread.join(5000)
      }
    }
  }

  // Number of getCause hops from `t` to `target` (compared by reference), or -1 if `target` is
  // not within 16 levels. The depth depends on whether the producer or the merger observes
  // the compression failure first, so the chain is searched instead of checking a fixed depth.
  private def causeDepth(t: Throwable, target: Throwable): Int = {
    var cur = t
    var depth = 0
    while (cur != null && depth < 16) {
      if (cur eq target) {
        return depth
      }
      cur = cur.getCause
      depth += 1
    }
    -1
  }

  test("InterruptedException in compression releases bytes-in-flight quota") {
    // Same deadlock scenario as the IOException test: record 0 acquires 64 bytes,
    // record 1 (65 bytes) blocks because 64+65=129 > maxBytesInFlight=100.
    // The compression task throws InterruptedException. The quota for record 0
    // must be released to unblock the producer, and the IOException's cause chain
    // must contain the original InterruptedException.
    val interruptingSerializer = new InterruptingTestColumnarBatchSerializer()
    when(dependency.serializer).thenReturn(interruptingSerializer)
    val writer = new RapidsShuffleThreadedWriter[Int, ColumnarBatch](
      blockManager, shuffleHandle, 0L, conf,
      new ThreadSafeShuffleWriteMetricsReporter(taskContext.taskMetrics().shuffleWriteMetrics),
      100L, // record 0 = 64 bytes in flight; record 1 (65 bytes) blocks until released
      shuffleExecutorComponents, numWriterThreads)

    @volatile var writeFailure: Throwable = null
    val writeThread = new Thread(() => {
      try {
        writer.write(createTestRecords(Iterator(0, 1)))
      } catch {
        case t: Throwable => writeFailure = t
      }
    })

    try {
      writeThread.start()
      writeThread.join(5000)
      assert(!writeThread.isAlive,
        "producer deadlocked: InterruptedException did not release bytes-in-flight quota")
      assert(writeFailure != null,
        "expected write() to throw after injected InterruptedException")
      assert(writeFailure.isInstanceOf[IOException],
        s"expected IOException but got ${writeFailure.getClass.getName}")
      val depth = causeDepth(writeFailure, interruptingSerializer.injected)
      // depth 1: producer saw the compression failure directly; depth 2: producer woke in
      // acquireOrBlock after the merger called signalFailure.
      assert(depth >= 0,
        s"expected the injected InterruptedException in the cause chain of $writeFailure")
      assert(writer.getBytesInFlight == 0,
        s"bytes in flight leaked after InterruptedException: ${writer.getBytesInFlight}")
    } finally {
      writer.stop(false)
      if (writeThread.isAlive) {
        writeThread.join(5000)
      }
    }
  }


  test("producer unblocks when merger fails and a successful future holds quota") {
    // Scenario: record 0 fails (merger dies), record 1 succeeds and holds quota,
    // record 2 then blocks on acquireOrBlock because maxBytesInFlight is exhausted.
    // Without a fix the producer hangs forever: it is blocked before reaching
    // mergerFuture.get() and cleanupBatch, so record 1's quota is never released.
    //   record 0 = 64 bytes (key 0, fails)    -> inFlight: 64
    //   record 1 = 65 bytes (key 1, succeeds) -> inFlight: 64+65=129 > 100, blocks;
    //              record 0 releases 64 on fail -> record 1 unblocks -> inFlight: 65
    //   record 2 = 66 bytes (key 2, succeeds) -> 65+66=131 > 100, BLOCKS
    //              merger already dead; record 1 quota never released -> DEADLOCK
    useUncompressedShuffleOutput()
    when(dependency.serializer).thenReturn(new FailKeyZeroTestColumnarBatchSerializer())
    val writer = new RapidsShuffleThreadedWriter[Int, ColumnarBatch](
      blockManager, shuffleHandle, 0L, conf,
      new ThreadSafeShuffleWriteMetricsReporter(taskContext.taskMetrics().shuffleWriteMetrics),
      100L, shuffleExecutorComponents, numWriterThreads)

    @volatile var writeFailure: Throwable = null
    val writeThread = new Thread(() => {
      try {
        writer.write(createTestRecords(Iterator(0, 1, 2)))
      } catch {
        case t: Throwable => writeFailure = t
      }
    })

    try {
      writeThread.start()
      writeThread.join(5000)
      assert(!writeThread.isAlive,
        "producer deadlocked: successful future's quota was never released after merger died")
      assert(writeFailure != null, "expected write() to throw after merger failure")
      assert(writeFailure.isInstanceOf[IOException],
        s"expected IOException but got ${writeFailure.getClass.getName}")
      assert(writer.getBytesInFlight == 0,
        s"quota leaked after merger failure: ${writer.getBytesInFlight} bytes in flight")
    } finally {
      writer.stop(false)
      if (writeThread.isAlive) {
        writeThread.join(5000)
      }
    }
  }

  // ==================== Cancellation Tests ====================

  test("shuffle pool shutdown cancels queued tasks") {
    val numReaderThreads = 2
    RapidsShuffleInternalManagerBase.stopThreadPool()
    RapidsShuffleInternalManagerBase.startThreadPoolIfNeeded(
      numWriterThreads, numReaderThreads)

    val writerBlockersStarted = new CountDownLatch(numWriterThreads)
    val readerBlockersStarted = new CountDownLatch(numReaderThreads)
    val mergerBlockersStarted = new CountDownLatch(numWriterThreads)
    val releaseBlockers = new CountDownLatch(1)

    try {
      (0 until numWriterThreads).foreach { _ =>
        submitWriterTask {
          writerBlockersStarted.countDown()
          releaseBlockers.await()
        }
      }
      (0 until numReaderThreads).foreach { _ =>
        RapidsShuffleInternalManagerBase.queueReadTask(() => {
          readerBlockersStarted.countDown()
          releaseBlockers.await()
          null
        })
      }
      (0 until numWriterThreads).foreach { _ =>
        submitMergerTask {
          mergerBlockersStarted.countDown()
          releaseBlockers.await()
        }
      }

      assert(writerBlockersStarted.await(5, TimeUnit.SECONDS))
      assert(readerBlockersStarted.await(5, TimeUnit.SECONDS))
      assert(mergerBlockersStarted.await(5, TimeUnit.SECONDS))

      val queuedWriter = submitWriterTask(())
      val queuedReader = RapidsShuffleInternalManagerBase.queueReadTask(() => null)
      val queuedMerger = submitMergerTask(())

      RapidsShuffleInternalManagerBase.stopThreadPool()

      assertCancelled(queuedWriter)
      assertCancelled(queuedReader)
      assertCancelled(queuedMerger)
    } finally {
      releaseBlockers.countDown()
      RapidsShuffleInternalManagerBase.stopThreadPool()
    }
  }

  test("merger thread handles interrupt flag correctly") {
    // Verify that merger thread checks interrupt flag and exits gracefully
    // when interrupted, rather than getting stuck in wait()
    val writer = createWriter()

    // Create a slow iterator that allows time for interruption
    val slowIterator = new Iterator[(Int, ColumnarBatch)] {
      private var count = 0
      override def hasNext: Boolean = count < 100
      override def next(): (Int, ColumnarBatch) = {
        count += 1
        Thread.sleep(10) // Slow down to allow interruption
        (count % 7, createTestBatch(count))
      }
    }

    // Start writing in background
    @volatile var writeException: Throwable = null
    val writeThread = new Thread(() => {
      try {
        writer.write(slowIterator)
      } catch {
        case e: Throwable => writeException = e
      }
    })
    writeThread.start()

    // Let it process a few records
    Thread.sleep(200)

    // Cancel the write operation
    writer.stop(false)

    // Write thread should finish quickly after stop()
    writeThread.join(3000)
    assert(!writeThread.isAlive,
      "Write thread should exit after stop(), merger thread may be stuck")
    assert(writer.getBytesInFlight == 0L,
      "Bytes in flight should be released after stop(false)")
  }

  private def cleanupThreadedWriter(
      writer: RapidsShuffleThreadedWriter[_, _],
      workers: Thread*): Unit = {
    workers.foreach { t =>
      if (t != null) {
        t.join(5000)
      }
    }
    val stopper = new Thread(() => {
      try {
        writer.stop(false)
      } catch {
        case _: Exception =>
      }
    }, "threaded-writer-bounded-stopper")
    stopper.setDaemon(true)
    stopper.start()
    stopper.join(5000)
    workers.foreach { t =>
      if (t != null && t.isAlive) {
        t.interrupt()
        t.join(5000)
      }
    }
  }

  test("stop(false) waits for active multi-batch mergers before aborting map output writers") {
    // Deterministic regression test for #17081: hold two concurrent BatchMerger threads inside
    // OutputStream.write() via latches, call stop(false), and verify abort() does not run until
    // both in-flight writes finish.
    val nextWriterNumber = new AtomicInteger(0)
    val mergersInWrite = new CountDownLatch(2)
    val producerAtEnd = new CountDownLatch(1)
    val cancelInterruptObserved = new CountDownLatch(2)
    val releaseMergers = Array.fill(2)(new CountDownLatch(1))
    val mergerThreadIds = Array.fill(2)(new AtomicLong(-1L))
    val releaseProducer = new CountDownLatch(1)
    val abortedWhileWriting = new AtomicBoolean(false)
    val abortCount = new AtomicInteger(0)
    val mergerWriteError = new AtomicReference[Throwable](null)
    val stopError = new AtomicReference[Throwable](null)

    shuffleExecutorComponents = new RapidsLocalDiskShuffleExecutorComponents(
      conf, blockManager, blockResolver) {
      override def createMapOutputWriter(
          shuffleId: Int,
          mapTaskId: Long,
          numPartitions: Int): ShuffleMapOutputWriter = {
        val writerNumber = nextWriterNumber.getAndIncrement()
        val inWrite = new AtomicBoolean(false)
        val firstWriteBlocked = new AtomicBoolean(false)
        new RapidsLocalDiskShuffleMapOutputWriter(
          shuffleId, mapTaskId, numPartitions, blockResolver, conf) {
          override def getPartitionWriter(reducePartitionId: Int): ShufflePartitionWriter = {
            val delegate = super.getPartitionWriter(reducePartitionId)
            new ShufflePartitionWriter {
              override def openStream(): OutputStream = {
                new FilterOutputStream(delegate.openStream()) {
                  override def write(bytes: Array[Byte], offset: Int, length: Int): Unit = {
                    if (writerNumber < 2 && firstWriteBlocked.compareAndSet(false, true)) {
                      inWrite.set(true)
                      mergerThreadIds(writerNumber).set(Thread.currentThread().getId)
                      var interrupted = false
                      try {
                        mergersInWrite.countDown()
                        val releaseLatch = releaseMergers(writerNumber)
                        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(15)
                        while (releaseLatch.getCount > 0 && System.nanoTime() < deadline) {
                          try {
                            releaseLatch.await(
                              math.max(1L, deadline - System.nanoTime()), TimeUnit.NANOSECONDS)
                          } catch {
                            case _: InterruptedException =>
                              if (!interrupted) {
                                interrupted = true
                                cancelInterruptObserved.countDown()
                              }
                          }
                        }
                        if (releaseLatch.getCount > 0) {
                          throw new AssertionError("Timed out waiting to release mergers")
                        }
                        super.write(bytes, offset, length)
                      } catch {
                        case t: Throwable =>
                          mergerWriteError.compareAndSet(null, t)
                          throw t
                      } finally {
                        inWrite.set(false)
                        if (interrupted) {
                          Thread.currentThread().interrupt()
                        }
                      }
                    } else {
                      super.write(bytes, offset, length)
                    }
                  }
                }
              }

              override def openChannelWrapper(): Optional[WritableByteChannelWrapper] =
                delegate.openChannelWrapper()

              override def getNumBytesWritten(): Long = delegate.getNumBytesWritten()
            }
          }

          override def abort(error: Throwable): Unit = {
            if (inWrite.get()) {
              abortedWhileWriting.set(true)
            }
            abortCount.incrementAndGet()
            super.abort(error)
          }
        }
      }
    }

    val writer = createWriter()
    // Two full 7-partition batches so both merger pool threads write concurrently.
    // Hold the producer at iterator exhaustion until onAbort() cancellation and draining
    // have been observed, so write()'s own cleanupBatch cannot mask missing onAbort() cancels.
    val records = createTestRecords((0 until 14).map(_ % 7).iterator) ++ {
      producerAtEnd.countDown()
      if (!releaseProducer.await(15, TimeUnit.SECONDS)) {
        throw new AssertionError("Timed out waiting to release producer")
      }
      Iterator.empty
    }
    val writeError = new AtomicReference[Throwable](null)
    val writeFatal = new AtomicReference[Throwable](null)
    val writeThread = new Thread(() => {
      try {
        writer.write(records)
      } catch {
        case NonFatal(e) => writeError.set(e)
        case t: Throwable =>
          writeFatal.set(t)
          throw t
      }
    }, "deterministic-abort-writer")
    writeThread.setDaemon(true)
    val stopThread = new Thread(() => {
      try {
        writer.stop(false)
      } catch {
        case t: Throwable => stopError.set(t)
      }
    }, "deterministic-abort-stopper")
    stopThread.setDaemon(true)

    val threadMxBean = ManagementFactory.getThreadMXBean
    def awaitStopBlockedOnMerger(candidateIndices: Seq[Int]): Int = {
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      var blockedOn = -1
      while (blockedOn < 0 && System.nanoTime() < deadline) {
        assert(stopThread.isAlive, "stop(false) exited before all mergers were drained")
        assert(!abortedWhileWriting.get(),
          "mapOutputWriter.abort() must not run while a BatchMerger is inside write()")
        assert(abortCount.get() == 0,
          "mapOutputWriter.abort() must wait for active BatchMerger steps to finish")
        val info = threadMxBean.getThreadInfo(stopThread.getId)
        if (info != null && info.getThreadState == Thread.State.BLOCKED) {
          val ownerId = info.getLockOwnerId
          blockedOn = candidateIndices.find(i => mergerThreadIds(i).get() == ownerId).getOrElse(-1)
        }
        if (blockedOn < 0) {
          Thread.`yield`()
        }
      }
      assert(blockedOn >= 0,
        "stop(false) should block draining each active merger before aborting map output writers")
      blockedOn
    }

    try {
      writeThread.start()
      assert(mergersInWrite.await(5, TimeUnit.SECONDS),
        "Both batch mergers should enter write() concurrently")
      assert(mergerThreadIds(0).get() != mergerThreadIds(1).get(),
        "Both batch mergers should run on distinct threads")
      assert(producerAtEnd.await(5, TimeUnit.SECONDS),
        "Write thread should pause after submitting all records")

      stopThread.start()
      assert(cancelInterruptObserved.await(5, TimeUnit.SECONDS),
        "stop(false) should cancel all active mergers before draining")
      val firstDrained = awaitStopBlockedOnMerger(Seq(0, 1))
      releaseMergers(firstDrained).countDown()

      val secondDrained = 1 - firstDrained
      awaitStopBlockedOnMerger(Seq(secondDrained))
      assert(!abortedWhileWriting.get(),
        "mapOutputWriter.abort() must not run while a BatchMerger is inside write()")
      assert(abortCount.get() == 0,
        "mapOutputWriter.abort() must wait for active BatchMerger steps to finish")
    } finally {
      releaseMergers.foreach(_.countDown())
      releaseProducer.countDown()
      cleanupThreadedWriter(writer, stopThread, writeThread)
    }

    assert(!stopThread.isAlive, "stop(false) thread did not finish")
    assert(!writeThread.isAlive, "write thread did not finish after stop(false)")
    assert(stopError.get() == null, s"stop(false) threw: ${stopError.get()}")
    assert(writeFatal.get() == null, s"write thread hit fatal error: ${writeFatal.get()}")
    assert(writeError.get() != null, "write thread should exit via abort exception")
    assert(
      writeError.get().isInstanceOf[CancellationException] ||
        writeError.get().isInstanceOf[IOException],
      s"expected CancellationException or IOException on abort, got ${writeError.get()}")
    assert(mergerWriteError.get() == null,
      s"in-flight merger write failed before abort: ${mergerWriteError.get()}")
    assert(!abortedWhileWriting.get(),
      "mapOutputWriter.abort() ran concurrently with an in-flight BatchMerger write")
    assert(abortCount.get() == 2,
      s"expected both batch writers to be aborted, got ${abortCount.get()}")
    assert(writer.getBytesInFlight == 0L,
      "Bytes in flight should be released after stop(false)")
  }

  test("write() after stop(false) aborts newly created map output writer and throws IOException") {
    val abortCount = new AtomicInteger(0)
    shuffleExecutorComponents = new RapidsLocalDiskShuffleExecutorComponents(
      conf, blockManager, blockResolver) {
      override def createMapOutputWriter(
          shuffleId: Int,
          mapTaskId: Long,
          numPartitions: Int): ShuffleMapOutputWriter = {
        new RapidsLocalDiskShuffleMapOutputWriter(
          shuffleId, mapTaskId, numPartitions, blockResolver, conf) {
          override def abort(error: Throwable): Unit = {
            abortCount.incrementAndGet()
            super.abort(error)
          }
        }
      }
    }

    val writer = createWriter()
    assert(writer.stop(false).isEmpty)
    val error = intercept[IOException] {
      writer.write(createTestRecords(Iterator(0)))
    }
    assert(error.getMessage.contains("already been stopped"))
    assert(abortCount.get() == 1,
      s"expected newly created map output writer to be aborted once, got ${abortCount.get()}")
    assert(writer.getBytesInFlight == 0L)
  }

  private def readManagedBufferBytes(buf: ManagedBuffer): Array[Byte] = {
    val in = buf.createInputStream()
    try {
      val out = new ByteArrayOutputStream()
      val tmp = new Array[Byte](4096)
      var n = in.read(tmp)
      while (n != -1) {
        out.write(tmp, 0, n)
        n = in.read(tmp)
      }
      out.toByteArray
    } finally {
      in.close()
      buf.release()
    }
  }

  test("skip-merge: stop(false) before catalog publish aborts handles without stale entries") {
    useUncompressedShuffleOutput()
    withSkipMergeCatalog { catalog =>
      catalog.registerShuffle(0)
      try {
        val reachedBeforePublish = new CountDownLatch(1)
        val releaseBeforePublish = new CountDownLatch(1)
        val writeError = new AtomicReference[Throwable](null)
        val writeFatal = new AtomicReference[Throwable](null)

        val writer = new RapidsShuffleThreadedWriter[Int, ColumnarBatch](
          blockManager, shuffleHandle, 0L, conf,
          new ThreadSafeShuffleWriteMetricsReporter(taskContext.taskMetrics().shuffleWriteMetrics),
          1024 * 1024, shuffleExecutorComponents, numWriterThreads) {
          override private[rapids] def beforeCatalogPublish(): Unit = {
            reachedBeforePublish.countDown()
            assert(releaseBeforePublish.await(5, TimeUnit.SECONDS))
          }
        }

        val writeThread = new Thread(() => {
          try {
            writer.write(createTestRecords(Iterator(0, 1, 2)))
          } catch {
            case NonFatal(e) => writeError.set(e)
            case t: Throwable =>
              writeFatal.set(t)
              throw t
          }
        }, "catalog-abort-before-publish-writer")
        writeThread.setDaemon(true)

        try {
          writeThread.start()
          assert(reachedBeforePublish.await(5, TimeUnit.SECONDS),
            "writer did not reach beforeCatalogPublish hook")
          assert(writer.stop(false).isEmpty)
        } finally {
          releaseBeforePublish.countDown()
          cleanupThreadedWriter(writer, writeThread)
        }

        assert(!writeThread.isAlive, "write thread did not exit")
        assert(writeFatal.get() == null, s"unexpected fatal error: ${writeFatal.get()}")
        assert(writeError.get().isInstanceOf[IOException],
          s"expected IOException when stop(false) won before publish, got ${writeError.get()}")
        assert((0 until 7).forall(r => !catalog.hasData(ShuffleBlockId(0, 0L, r))),
          "aborted attempt must not leave stale entries in catalog")

        // A retry for the same mapId publishes cleanly and serves intact bytes to reducers.
        val retryWriter = createWriter()
        retryWriter.write(createTestRecords(Iterator(0, 1, 2)))
        assert(retryWriter.stop(true).isDefined)
        Seq(0, 1, 2).foreach { r =>
          val data = readManagedBufferBytes(
            catalog.getMergedBuffer(ShuffleBlockId(0, 0L, r)))
          assert(data.nonEmpty, s"partition $r data should be readable after retry")
        }
      } finally {
        catalog.unregisterShuffle(0)
      }
    }
  }

  test("skip-merge: stop(false) after catalog publish leaves published handles readable") {
    useUncompressedShuffleOutput()
    withSkipMergeCatalog { catalog =>
      // Capture expected bytes from a baseline un-stopped write on shuffle 0, mapId 0.
      catalog.registerShuffle(0)
      val expectedByPartition = try {
        val baselineWriter = createWriter()
        baselineWriter.write(createTestRecords(Iterator(0, 1, 2)))
        assert(baselineWriter.stop(true).isDefined)
        Seq(0, 1, 2).map { r =>
          r -> readManagedBufferBytes(catalog.getMergedBuffer(ShuffleBlockId(0, 0L, r)))
        }.toMap
      } finally {
        catalog.unregisterShuffle(0)
      }

      catalog.registerShuffle(0)
      try {
        val reachedAfterPublish = new CountDownLatch(1)
        val releaseAfterPublish = new CountDownLatch(1)
        val writeError = new AtomicReference[Throwable](null)
        val stopError = new AtomicReference[Throwable](null)

        val writer = new RapidsShuffleThreadedWriter[Int, ColumnarBatch](
          blockManager, shuffleHandle, 0L, conf,
          new ThreadSafeShuffleWriteMetricsReporter(taskContext.taskMetrics().shuffleWriteMetrics),
          1024 * 1024, shuffleExecutorComponents, numWriterThreads) {
          override private[rapids] def afterCatalogPublish(): Unit = {
            reachedAfterPublish.countDown()
            assert(releaseAfterPublish.await(5, TimeUnit.SECONDS))
          }
        }

        val writeThread = new Thread(() => {
          try {
            writer.write(createTestRecords(Iterator(0, 1, 2)))
          } catch {
            case t: Throwable => writeError.set(t)
          }
        }, "catalog-publish-before-abort-writer")
        writeThread.setDaemon(true)
        val stopThread = new Thread(() => {
          try {
            writer.stop(false)
          } catch {
            case t: Throwable => stopError.set(t)
          }
        }, "catalog-publish-before-abort-stopper")
        stopThread.setDaemon(true)

        try {
          writeThread.start()
          assert(reachedAfterPublish.await(5, TimeUnit.SECONDS),
            "writer did not reach afterCatalogPublish hook")

          stopThread.start()
          val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
          while (stopThread.getState != Thread.State.BLOCKED && System.nanoTime() < deadline) {
            Thread.`yield`()
          }
          assert(stopThread.getState == Thread.State.BLOCKED,
            s"stop(false) should wait for ownership handoff, state=${stopThread.getState}")
        } finally {
          releaseAfterPublish.countDown()
          cleanupThreadedWriter(writer, stopThread, writeThread)
        }

        assert(!writeThread.isAlive, "write thread did not exit")
        assert(!stopThread.isAlive, "stop thread did not exit")
        assert(writeError.get() == null, s"write failed: ${writeError.get()}")
        assert(stopError.get() == null, s"stop(false) failed: ${stopError.get()}")

        expectedByPartition.foreach { case (r, expectedBytes) =>
          val actualBytes = readManagedBufferBytes(
            catalog.getMergedBuffer(ShuffleBlockId(0, 0L, r)))
          assert(java.util.Arrays.equals(actualBytes, expectedBytes),
            s"partition $r bytes corrupted or closed after concurrent stop(false)")
        }
      } finally {
        catalog.unregisterShuffle(0)
      }
    }
  }

  /** Builds the serialized bytes of one test key and its single-column batch. */
  private def expectedRecordBytes(key: Int): Array[Byte] = {
    val size = 64 + (key % 64)
    val bytes = new ByteArrayOutputStream()
    val out = new DataOutputStream(bytes)
    try {
      out.writeInt(key)
      out.writeInt(1)
      out.writeInt(size)
      (0 until size).foreach(i => out.writeByte((key + i).toByte))
    } finally {
      out.close()
    }
    bytes.toByteArray
  }

  /**
   * Asserts that the merged shuffle file holds the expected records per partition back to back
   * and that the partition lengths add up to the file size. Partitions absent from
   * `expectedKeysByPartition` must be empty.
   */
  private def assertMergedOutput(
      writer: RapidsShuffleThreadedWriter[Int, ColumnarBatch],
      expectedKeysByPartition: Map[Int, Seq[Int]]): Unit = {
    def concat(keys: Seq[Int]): Array[Byte] = {
      val bytes = new ByteArrayOutputStream()
      keys.foreach(key => bytes.write(expectedRecordBytes(key)))
      bytes.toByteArray
    }

    val lengths = writer.getPartitionLengths
    val outputBytes = java.nio.file.Files.readAllBytes(outputFile.toPath)
    var offset = 0
    (0 until lengths.length).foreach { partitionId =>
      val expected = concat(expectedKeysByPartition.getOrElse(partitionId, Seq.empty))
      val length = lengths(partitionId).toInt
      assert(length == expected.length,
        s"partition $partitionId length $length != expected ${expected.length}")
      val actual = java.util.Arrays.copyOfRange(outputBytes, offset, offset + length)
      assert(java.util.Arrays.equals(actual, expected),
        s"partition $partitionId merged bytes differ")
      offset += length
    }
    assert(offset == outputBytes.length,
      s"merged file size ${outputBytes.length} != sum of partition lengths $offset")
  }

  /**
   * Writes two batches and pauses the merge while it holds its source read leases, then requests
   * close on the source handles (directly for FILE_ONLY mode, or via host-store shutdown for
   * resident MEMORY_WITH_SPILL handles). Asserts the handles stay readable while leased, the
   * merge writes the exact bytes, and the final lease release closes the handles and removes
   * their temp files.
   */
  private def verifyCloseSourceHandlesDuringMerge(forceFileOnly: Boolean): Unit = {
    useUncompressedShuffleOutput()
    if (!forceFileOnly) {
      conf.set("spark.cudf.memory.host.partialFileBufferMemoryThreshold", "1.0")
      conf.set("spark.cudf.memory.host.partialFileBufferInitialSize", "1048576")
    }
    val nextWriterNumber = new AtomicInteger(0)
    val mergePaused = new CountDownLatch(1)
    val releaseMerge = new CountDownLatch(1)
    val batchWriters = new ArrayBuffer[RapidsLocalDiskShuffleMapOutputWriter]()
    val writeError = new AtomicReference[Throwable](null)
    val writeFatal = new AtomicReference[Throwable](null)

    shuffleExecutorComponents = new RapidsLocalDiskShuffleExecutorComponents(
      conf, blockManager, blockResolver) {
      override def createMapOutputWriter(
          shuffleId: Int, mapTaskId: Long, numPartitions: Int): ShuffleMapOutputWriter = {
        val writerNumber = nextWriterNumber.getAndIncrement()
        val writer = new RapidsLocalDiskShuffleMapOutputWriter(
          shuffleId, mapTaskId, numPartitions, blockResolver, conf) {
          if (writerNumber < 2 && forceFileOnly) {
            setForceFileOnlyMode()
          }

          override def getPartitionWriter(reducePartitionId: Int): ShufflePartitionWriter = {
            val delegate = super.getPartitionWriter(reducePartitionId)
            if (writerNumber == 2 && reducePartitionId == 0) {
              mergePaused.countDown()
              if (!releaseMerge.await(5, TimeUnit.SECONDS)) {
                throw new IllegalStateException("merge pause was not released")
              }
            }
            delegate
          }
        }
        if (writerNumber < 2) {
          batchWriters += writer
        }
        writer
      }
    }

    val writer = createWriter()
    val writeThread = new Thread(() => {
      try {
        writer.write(createTestRecords(Iterator(6, 7, 0)))
      } catch {
        case NonFatal(e) => writeError.set(e)
        case t: Throwable =>
          writeFatal.set(t)
          throw t
      }
    }, "merge-source-close-writer")
    writeThread.setDaemon(true)
    var handles: Seq[SpillablePartialFileHandle] = Seq.empty
    try {
      writeThread.start()
      assert(mergePaused.await(5, TimeUnit.SECONDS),
        "merge did not pause after acquiring its read lease")
      handles = batchWriters.map(_.getPartialFileHandle().get).toSeq
      assert(handles.length == 2, s"expected 2 source handles, got ${handles.length}")
      if (forceFileOnly) {
        assert(handles.forall(_.isFileOnly), "expected FILE_ONLY source handles")
      } else {
        assert(handles.forall(h => h.isMemoryBased && !h.isSpilled),
          "expected resident MEMORY_WITH_SPILL source handles")
      }

      // Request close while the merge holds its read lease: the handles must stay readable and
      // the merge must still produce the exact bytes once resumed.
      if (forceFileOnly) {
        handles.foreach(_.close())
      } else {
        SpillFramework.stores.hostStore.close()
      }
      handles.foreach { handle =>
        val probe = new Array[Byte](1)
        assert(handle.readAt(0, probe, 0, 1) == 1,
          "source handle closed despite the merge read lease")
      }
      releaseMerge.countDown()
      writeThread.join(5000)

      assert(!writeThread.isAlive, "write thread did not finish")
      assert(writeFatal.get() == null, s"unexpected fatal write error: ${writeFatal.get()}")
      assert(writeError.get() == null, s"merge failed after concurrent close: ${writeError.get()}")
      assertMergedOutput(writer, Map(0 -> Seq(7, 0), 6 -> Seq(6)))
      assert(writer.stop(true).isDefined)
      handles.foreach { handle =>
        assertThrows[ClosedPartialFileHandleException] {
          handle.readAt(0, new Array[Byte](1), 0, 1)
        }
      }
      assert(Option(tempDir.listFiles()).map(_.toSet).getOrElse(Set.empty) == Set(outputFile),
        "source temp files were not cleaned up after merge")
    } finally {
      releaseMerge.countDown()
      cleanupThreadedWriter(writer, writeThread)
      if (!forceFileOnly) {
        conf.remove("spark.cudf.memory.host.partialFileBufferMemoryThreshold")
        conf.remove("spark.cudf.memory.host.partialFileBufferInitialSize")
      }
    }
  }

  test("mergePartialFiles holds leases through concurrent close of FILE_ONLY source handles") {
    verifyCloseSourceHandlesDuringMerge(forceFileOnly = true)
  }

  test("mergePartialFiles holds leases through concurrent close of resident source handles") {
    verifyCloseSourceHandlesDuringMerge(forceFileOnly = false)
  }

  test("mergePartialFiles rolls back leases when a later source handle is closed") {
    useUncompressedShuffleOutput()
    val nextWriterNumber = new AtomicInteger(0)
    val batchWriters = new ArrayBuffer[RapidsLocalDiskShuffleMapOutputWriter]()
    val writeError = new AtomicReference[Throwable](null)
    val writeFatal = new AtomicReference[Throwable](null)

    shuffleExecutorComponents = new RapidsLocalDiskShuffleExecutorComponents(
      conf, blockManager, blockResolver) {
      override def createMapOutputWriter(
          shuffleId: Int, mapTaskId: Long, numPartitions: Int): ShuffleMapOutputWriter = {
        val writerNumber = nextWriterNumber.getAndIncrement()
        val writer = new RapidsLocalDiskShuffleMapOutputWriter(
          shuffleId, mapTaskId, numPartitions, blockResolver, conf) {
          if (writerNumber < 3) {
            setForceFileOnlyMode()
          }

          override def finishWritePhase(): Unit = {
            super.finishWritePhase()
            if (writerNumber == 1) {
              getPartialFileHandle.foreach(_.close())
            }
          }
        }
        if (writerNumber < 3) {
          batchWriters += writer
        }
        writer
      }
    }

    val writer = createWriter()
    // Strictly decreasing partition ids create three batches (6, then 5, then 4).
    val writeThread = new Thread(() => {
      try {
        writer.write(createTestRecords(Iterator(6, 5, 4)))
      } catch {
        case NonFatal(e) => writeError.set(e)
        case t: Throwable =>
          writeFatal.set(t)
          throw t
      }
    }, "merge-rollback-writer")
    writeThread.setDaemon(true)
    var handles: Seq[SpillablePartialFileHandle] = Seq.empty
    try {
      writeThread.start()
      writeThread.join(5000)
      assert(!writeThread.isAlive, "write thread did not finish")
      assert(writeFatal.get() == null, s"unexpected fatal error: ${writeFatal.get()}")
      assert(writeError.get() != null, "write should fail when a source handle is already closed")
      assert(writeError.get().isInstanceOf[ClosedPartialFileHandleException],
        s"expected ClosedPartialFileHandleException, got ${writeError.get()}")
      assert(batchWriters.length == 3, s"expected 3 batch writers, got ${batchWriters.length}")
      handles = batchWriters.flatMap(_.getPartialFileHandle()).toSeq
      assert(handles.length == 3)
    } finally {
      cleanupThreadedWriter(writer, writeThread)
    }

    verify(blockResolver, never()).writeMetadataFileAndCommit(
      anyInt(), anyLong(), any[Array[Long]](), any[Array[Long]](), any[File]())
    handles.foreach { handle =>
      assertThrows[ClosedPartialFileHandleException] {
        handle.readAt(0, new Array[Byte](1), 0, 1)
      }
    }
    assert(Option(tempDir.listFiles()).map(_.toSet).getOrElse(Set.empty) == Set(outputFile),
      "failed merge did not clean up all batch temp files")
  }

  test("non-catalog: stop(false) during merge fails write without publishing index and cleans up") {
    useUncompressedShuffleOutput()
    val nextWriterNumber = new AtomicInteger(0)
    val mergePaused = new CountDownLatch(1)
    val releaseMerge = new CountDownLatch(1)
    val batchWriters = new ArrayBuffer[RapidsLocalDiskShuffleMapOutputWriter]()
    val writeError = new AtomicReference[Throwable](null)
    val writeFatal = new AtomicReference[Throwable](null)

    shuffleExecutorComponents = new RapidsLocalDiskShuffleExecutorComponents(
      conf, blockManager, blockResolver) {
      override def createMapOutputWriter(
          shuffleId: Int, mapTaskId: Long, numPartitions: Int): ShuffleMapOutputWriter = {
        val writerNumber = nextWriterNumber.getAndIncrement()
        val writer = new RapidsLocalDiskShuffleMapOutputWriter(
          shuffleId, mapTaskId, numPartitions, blockResolver, conf) {
          if (writerNumber < 2) {
            setForceFileOnlyMode()
          }

          override def getPartitionWriter(reducePartitionId: Int): ShufflePartitionWriter = {
            val delegate = super.getPartitionWriter(reducePartitionId)
            if (writerNumber == 2 && reducePartitionId == 0) {
              mergePaused.countDown()
              if (!releaseMerge.await(5, TimeUnit.SECONDS)) {
                throw new IllegalStateException("merge pause was not released")
              }
            }
            delegate
          }
        }
        if (writerNumber < 2) {
          batchWriters += writer
        }
        writer
      }
    }

    val writer = createWriter()
    val writeThread = new Thread(() => {
      try {
        writer.write(createTestRecords(Iterator(6, 7, 0)))
      } catch {
        case NonFatal(e) => writeError.set(e)
        case t: Throwable =>
          writeFatal.set(t)
          throw t
      }
    }, "merge-stop-writer")
    writeThread.setDaemon(true)
    var handles: Seq[SpillablePartialFileHandle] = Seq.empty
    try {
      writeThread.start()
      assert(mergePaused.await(5, TimeUnit.SECONDS),
        "merge did not pause while its source read lease was held")
      handles = batchWriters.map(_.getPartialFileHandle().get).toSeq
      assert(handles.length == 2, s"expected 2 source handles, got ${handles.length}")
      assert(writer.stop(false).isEmpty)
      releaseMerge.countDown()
      writeThread.join(5000)
      assert(!writeThread.isAlive, "write thread did not exit after stop(false)")
      assert(writeFatal.get() == null, s"unexpected fatal error: ${writeFatal.get()}")
      assert(writeError.get() != null, "write should fail after stop(false) aborted the merge")
    } finally {
      releaseMerge.countDown()
      cleanupThreadedWriter(writer, writeThread)
    }

    verify(blockResolver, never()).writeMetadataFileAndCommit(
      anyInt(), anyLong(), any[Array[Long]](), any[Array[Long]](), any[File]())
    handles.foreach { handle =>
      assertThrows[ClosedPartialFileHandleException] {
        handle.readAt(0, new Array[Byte](1), 0, 1)
      }
    }
    assert(Option(tempDir.listFiles()).map(_.toSet).getOrElse(Set.empty) == Set(outputFile),
      "aborted merge left temporary shuffle files behind")
  }

  test("non-catalog: stop(false) before disk commit fails write without publishing index") {
    val reachedCommit = new CountDownLatch(1)
    val releaseCommit = new CountDownLatch(1)
    val writeError = new AtomicReference[Throwable](null)
    val writeFatal = new AtomicReference[Throwable](null)

    shuffleExecutorComponents = new RapidsLocalDiskShuffleExecutorComponents(
      conf, blockManager, blockResolver) {
      override def createMapOutputWriter(
          shuffleId: Int,
          mapTaskId: Long,
          numPartitions: Int): ShuffleMapOutputWriter = {
        new RapidsLocalDiskShuffleMapOutputWriter(
          shuffleId, mapTaskId, numPartitions, blockResolver, conf) {
          override def commitAllPartitions(checksums: Array[Long]) = {
            reachedCommit.countDown()
            assert(releaseCommit.await(5, TimeUnit.SECONDS))
            super.commitAllPartitions(checksums)
          }
        }
      }
    }

    val writer = createWriter()
    val writeThread = new Thread(() => {
      try {
        writer.write(createTestRecords(Iterator(0, 1, 2)))
      } catch {
        case NonFatal(e) => writeError.set(e)
        case t: Throwable =>
          writeFatal.set(t)
          throw t
      }
    }, "disk-commit-abort-writer")
    writeThread.setDaemon(true)

    try {
      writeThread.start()
      assert(reachedCommit.await(5, TimeUnit.SECONDS),
        "writer did not reach commitAllPartitions")
      assert(writer.stop(false).isEmpty)
    } finally {
      releaseCommit.countDown()
      cleanupThreadedWriter(writer, writeThread)
    }

    assert(!writeThread.isAlive, "write thread did not exit")
    assert(writeFatal.get() == null, s"unexpected fatal error: ${writeFatal.get()}")
    assert(writeError.get().isInstanceOf[IllegalStateException],
      s"expected IllegalStateException when stop(false) won before commit, got ${writeError.get()}")
    verify(blockResolver, never()).writeMetadataFileAndCommit(
      anyInt(), anyLong(), any[Array[Long]](), any[Array[Long]](), any[File]())
  }

  test("stop(false) after second writer registration and before batch registration aborts") {
    val reachedSecondBatch = new CountDownLatch(1)
    val releaseSecondBatch = new CountDownLatch(1)
    val abortCount = new AtomicInteger(0)
    val writeError = new AtomicReference[Throwable](null)
    val writeFatal = new AtomicReference[Throwable](null)

    shuffleExecutorComponents = new RapidsLocalDiskShuffleExecutorComponents(
      conf, blockManager, blockResolver) {
      override def createMapOutputWriter(
          shuffleId: Int,
          mapTaskId: Long,
          numPartitions: Int): ShuffleMapOutputWriter = {
        new RapidsLocalDiskShuffleMapOutputWriter(
          shuffleId, mapTaskId, numPartitions, blockResolver, conf) {
          override def abort(error: Throwable): Unit = {
            abortCount.incrementAndGet()
            super.abort(error)
          }
        }
      }
    }

    val writer = new RapidsShuffleThreadedWriter[Int, ColumnarBatch](
      blockManager, shuffleHandle, 0L, conf,
      new ThreadSafeShuffleWriteMetricsReporter(taskContext.taskMetrics().shuffleWriteMetrics),
      1024 * 1024, shuffleExecutorComponents, numWriterThreads) {
      override private[rapids] def beforeRegisterActiveBatch(batchId: Int): Unit = {
        if (batchId == 1) {
          reachedSecondBatch.countDown()
          assert(releaseSecondBatch.await(5, TimeUnit.SECONDS))
        }
      }
    }

    // Partition 5 -> batch 0; partition 0 (< 5) -> registers second writer, then creates batch 1.
    val writeThread = new Thread(() => {
      try {
        writer.write(createTestRecords(Iterator(5, 0)))
      } catch {
        case NonFatal(e) => writeError.set(e)
        case t: Throwable =>
          writeFatal.set(t)
          throw t
      }
    }, "second-batch-already-aborted-writer")
    writeThread.setDaemon(true)

    try {
      writeThread.start()
      assert(reachedSecondBatch.await(5, TimeUnit.SECONDS),
        "writer did not reach beforeRegisterActiveBatch for batch 1")
      assert(writer.stop(false).isEmpty)
    } finally {
      releaseSecondBatch.countDown()
      cleanupThreadedWriter(writer, writeThread)
    }

    assert(!writeThread.isAlive, "write thread did not exit")
    assert(writeFatal.get() == null, s"unexpected fatal error: ${writeFatal.get()}")
    assert(writeError.get().isInstanceOf[IOException],
      s"expected IOException from alreadyAborted branch, got ${writeError.get()}")
    assert(writeError.get().getMessage.contains("Shuffle write aborted"))
    assert(abortCount.get() == 2,
      s"expected both registered writers to be aborted, got ${abortCount.get()}")
    assert(writer.getBytesInFlight == 0L)
  }

  test("stop(false) waits while write cleanup is already draining an active merger") {
    val mergerInWrite = new CountDownLatch(1)
    val cleanupCancelObserved = new CountDownLatch(1)
    val releaseMerger = new CountDownLatch(1)
    val inWrite = new AtomicBoolean(false)
    val abortedWhileWriting = new AtomicBoolean(false)
    val abortCount = new AtomicInteger(0)
    val writeError = new AtomicReference[Throwable](null)
    val writeFatal = new AtomicReference[Throwable](null)
    val stopError = new AtomicReference[Throwable](null)

    shuffleExecutorComponents = new RapidsLocalDiskShuffleExecutorComponents(
      conf, blockManager, blockResolver) {
      override def createMapOutputWriter(
          shuffleId: Int,
          mapTaskId: Long,
          numPartitions: Int): ShuffleMapOutputWriter = {
        val firstWriteBlocked = new AtomicBoolean(false)
        new RapidsLocalDiskShuffleMapOutputWriter(
          shuffleId, mapTaskId, numPartitions, blockResolver, conf) {
          override def getPartitionWriter(reducePartitionId: Int): ShufflePartitionWriter = {
            val delegate = super.getPartitionWriter(reducePartitionId)
            new ShufflePartitionWriter {
              override def openStream(): OutputStream = {
                new FilterOutputStream(delegate.openStream()) {
                  override def write(bytes: Array[Byte], offset: Int, length: Int): Unit = {
                    if (firstWriteBlocked.compareAndSet(false, true)) {
                      inWrite.set(true)
                      var interrupted = false
                      try {
                        mergerInWrite.countDown()
                        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
                        while (releaseMerger.getCount > 0 && System.nanoTime() < deadline) {
                          try {
                            releaseMerger.await(
                              math.max(1L, deadline - System.nanoTime()), TimeUnit.NANOSECONDS)
                          } catch {
                            case _: InterruptedException =>
                              interrupted = true
                              cleanupCancelObserved.countDown()
                          }
                        }
                        super.write(bytes, offset, length)
                      } finally {
                        inWrite.set(false)
                        if (interrupted) {
                          Thread.currentThread().interrupt()
                        }
                      }
                    } else {
                      super.write(bytes, offset, length)
                    }
                  }
                }
              }

              override def openChannelWrapper(): Optional[WritableByteChannelWrapper] =
                delegate.openChannelWrapper()

              override def getNumBytesWritten(): Long = delegate.getNumBytesWritten()
            }
          }

          override def abort(error: Throwable): Unit = {
            if (inWrite.get()) {
              abortedWhileWriting.set(true)
            }
            abortCount.incrementAndGet()
            super.abort(error)
          }
        }
      }
    }

    val writer = createWriter()
    val failingIterator = new Iterator[(Int, ColumnarBatch)] {
      private var idx = 0
      override def hasNext: Boolean = idx < 2
      override def next(): (Int, ColumnarBatch) = {
        val current = idx
        idx += 1
        if (current == 0) {
          (0, createTestBatch(1))
        } else {
          assert(mergerInWrite.await(5, TimeUnit.SECONDS),
            "merger did not enter write() before upstream failure")
          throw new IOException("injected upstream failure")
        }
      }
    }

    val writeThread = new Thread(() => {
      try {
        writer.write(failingIterator)
      } catch {
        case NonFatal(e) => writeError.set(e)
        case t: Throwable =>
          writeFatal.set(t)
          throw t
      }
    }, "cleanup-race-writer")
    writeThread.setDaemon(true)
    val stopThread = new Thread(() => {
      try {
        writer.stop(false)
      } catch {
        case t: Throwable => stopError.set(t)
      }
    }, "cleanup-race-stopper")
    stopThread.setDaemon(true)

    try {
      writeThread.start()
      // Wait until writeThread enters finally -> cleanupBatch -> batch.cancelMerger(), which
      // interrupts the merger thread and blocks waiting for BatchMerger's monitor.
      assert(cleanupCancelObserved.await(5, TimeUnit.SECONDS),
        "cleanupBatch did not enter cancelMerger() while merger was writing")

      stopThread.start()
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      while (stopThread.getState != Thread.State.BLOCKED && System.nanoTime() < deadline) {
        Thread.`yield`()
      }
      assert(stopThread.getState == Thread.State.BLOCKED,
        s"stop(false) should block in cancelMerger() while cleanup drains, " +
          s"state=${stopThread.getState}")
      assert(!abortedWhileWriting.get(),
        "abort() must not run while merger is still writing during cleanupBatch")
      assert(abortCount.get() == 0,
        s"abort() must wait for active merger drain, got abortCount=${abortCount.get()}")
    } finally {
      releaseMerger.countDown()
      cleanupThreadedWriter(writer, stopThread, writeThread)
    }

    assert(!stopThread.isAlive, "stop(false) thread did not finish")
    assert(!writeThread.isAlive, "write thread did not finish")
    assert(stopError.get() == null, s"stop(false) threw: ${stopError.get()}")
    assert(writeFatal.get() == null, s"write thread hit fatal error: ${writeFatal.get()}")
    assert(writeError.get().isInstanceOf[IOException],
      s"expected upstream IOException, got ${writeError.get()}")
    assert(writeError.get().getMessage == "injected upstream failure")
    assert(!abortedWhileWriting.get(),
      "abort() ran concurrently with an in-flight merger write")
    assert(abortCount.get() == 1, s"expected writer to be aborted once, got ${abortCount.get()}")
    assert(writer.getBytesInFlight == 0L)
  }

  test("stop(false) before handle extraction throws IOException instead of missing handle error") {
    val abortCount = new AtomicInteger(0)
    lazy val writer: RapidsShuffleThreadedWriter[Int, ColumnarBatch] = createWriter()

    shuffleExecutorComponents = new RapidsLocalDiskShuffleExecutorComponents(
      conf, blockManager, blockResolver) {
      override def createMapOutputWriter(
          shuffleId: Int,
          mapTaskId: Long,
          numPartitions: Int): ShuffleMapOutputWriter = {
        new RapidsLocalDiskShuffleMapOutputWriter(
          shuffleId, mapTaskId, numPartitions, blockResolver, conf) {
          override def finishWritePhase(): Unit = {
            assert(getPartialFileHandle().isDefined)
            submitWriterTask {
              assert(writer.stop(false).isEmpty)
            }.get(5, TimeUnit.SECONDS)
            super.finishWritePhase()
          }

          override def abort(error: Throwable): Unit = {
            abortCount.incrementAndGet()
            super.abort(error)
          }
        }
      }
    }

    val err = try {
      intercept[IOException] {
        writer.write(createTestRecords(Iterator(5, 0)))
      }
    } finally {
      writer.stop(false)
    }
    assert(err.getMessage.contains("Shuffle write aborted"))
    assert(abortCount.get() == 2,
      s"expected both batch writers to be aborted, got ${abortCount.get()}")
    assert(writer.getBytesInFlight == 0L)
  }
}
