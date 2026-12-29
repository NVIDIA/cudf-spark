/*
 * Copyright (c) 2021-2026, NVIDIA CORPORATION.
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

import java.io.{FileNotFoundException, IOException}
import java.util.concurrent.{CompletableFuture, ConcurrentLinkedQueue, CountDownLatch}
import java.util.concurrent.{ExecutionException, Executor, ExecutorCompletionService}
import java.util.concurrent.{Future, LinkedBlockingQueue, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{ColumnVector, HostMemoryBuffer, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.fileio.hadoop.HadoopFileIO
import com.nvidia.spark.rapids.io.async.{AsyncMetrics, AsyncResult, AsyncRunner, FastReleaseResult}
import com.nvidia.spark.rapids.parquet._
import com.nvidia.spark.rapids.shims.PartitionedFileUtilsShim
import com.nvidia.spark.rapids.spill.SpillFramework
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.parquet.hadoop.metadata.BlockMetaData
import org.apache.parquet.schema.{MessageType, PrimitiveType, Type, Types}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.TaskContext
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.execution.datasources.PartitionedFile
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.sources.Filter
import org.apache.spark.sql.types.{IntegerType, StructField, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuMultiFileReaderSuite extends AnyFunSuite with RmmSparkRetrySuiteBase {

  private def withMockTask(body: => Unit): Unit = {
    val tc = new MockTaskContext(1L, 0)
    TrampolineUtil.setTaskContext(tc)
    try {
      body
    } finally {
      try {
        tc.markTaskComplete()
      } finally {
        TrampolineUtil.unsetTaskContext()
      }
    }
  }

  test("coalescing async missing-file failure preserves the Hadoop file URI") {
    val path = new Path("file:///tmp/missing ORC.orc")
    val expectedPath = "file:///tmp/missing%20ORC.orc"
    assert(path.toUri.toString === expectedPath)
    val missingFile = new FileNotFoundException("missing ORC file")
    val runner = AsyncRunner.newUnboundedTask[Unit](() => throw missingFile)
    MultiFileReaderUtils.attachFilePathToMissingFile(runner, path)

    val transformed = intercept[FileNotFoundException](runner.call())
    transformed match {
      case GpuFileNotFoundException(path, originalException) =>
        assert(path === expectedPath)
        assert(originalException eq missingFile)
      case _ => fail(s"Missing-file failure did not carry its file path: $transformed")
    }
  }

  test("avoid infinite loop when host buffers empty") {
    val conf = new Configuration(false)
    val memBuffers: Array[SingleHMBAndMeta] = {
      val singleBuf = SpillableHostBuffer(HostMemoryBuffer.allocate(0), 0,
        SpillPriorities.ACTIVE_BATCHING_PRIORITY)
      Array(SingleHMBAndMeta(Array(singleBuf), 0L, 0, Seq.empty))
    }
    val poolConf = new ThreadPoolConfBuilder(
      maxThreadNumber = 1,
      isMemoryBounded = true,
      memoryCapacityFromDriver =  1L << 20,
      timeoutMs = 10 * 1000L, // 10 seconds
      stageLevelPool = false
    ).build()
    val multiFileReader = new MultiFileCloudPartitionReaderBase(
      conf,
      inputFiles = Array.empty,
      poolConf = poolConf,
      maxNumFileProcessed = 1,
      filters = Array.empty,
      execMetrics = Map.empty,
      maxReadBatchSizeRows = 1000,
      maxReadBatchSizeBytes = 64L * 1024L * 1024L) {

      // Setup some empty host buffers at the start
      currentFileHostBuffers = Some(new HostMemoryBuffersWithMetaDataBase {
        override def partitionedFile: PartitionedFile =
          PartitionedFileUtilsShim.newPartitionedFile(InternalRow.empty, "", 0, 0)
        override def memBuffersAndSizes: Array[SingleHMBAndMeta] = memBuffers
        override def bytesRead: Long = 0
      })

      override def getBatchRunner(
          tc: TaskContext,
          file: PartitionedFile,
          conf: Configuration,
          filters: Array[Filter]): AsyncRunner[HostMemoryBuffersWithMetaDataBase] = {
        AsyncRunner.newUnboundedTask(() => null)
      }

      override def readBatches(h: HostMemoryBuffersWithMetaDataBase): Iterator[ColumnarBatch] =
        EmptyGpuColumnarBatchIterator

      override def getFileFormatShortName: String = ""
    }

    withResource(multiFileReader) { _ =>
      assertResult(false)(multiFileReader.next())
    }
  }

  private class PendingFilesReader(firstProducesRows: Boolean)
      extends MultiFileCloudPartitionReaderBase(
        new Configuration(false), Array.empty,
        new ThreadPoolConfBuilder(1, true, 1L << 20, 10000L, false).build(),
        1, Array.empty, Map.empty, 1000, 64L * 1024 * 1024) {
    var released = 0

    private def file(rows: Long): HostMemoryBuffersWithMetaDataBase = {
      val result = new HostMemoryBuffersWithMetaDataBase {
        override def partitionedFile: PartitionedFile =
          PartitionedFileUtilsShim.newPartitionedFile(InternalRow.empty, "file:///tmp/test", 0, 0)
        override def memBuffersAndSizes: Array[SingleHMBAndMeta] =
          Array(SingleHMBAndMeta.empty(rows))
        override def bytesRead: Long = 0
      }
      result.addReleaseResourceCallback(() => released += 1)
      result
    }

    combineLeftOverFiles = Some(Array(file(1), file(2)))

    override def combineHMBs(input: Array[HostMemoryBuffersWithMetaDataBase])
        : HostMemoryBuffersWithMetaDataBase = {
      combineLeftOverFiles = if (input.length > 1) Some(input.tail) else None
      input.head
    }

    override def getBatchRunner(tc: TaskContext, file: PartitionedFile,
        conf: Configuration, filters: Array[Filter])
        : AsyncRunner[HostMemoryBuffersWithMetaDataBase] =
      throw new UnsupportedOperationException("All files are already pending")

    override def readBatches(meta: HostMemoryBuffersWithMetaDataBase)
        : Iterator[ColumnarBatch] = withResource(meta) { _ =>
      val rows = meta.memBuffersAndSizes.head.numRows.toInt
      if (rows == 1 && !firstProducesRows) {
        EmptyGpuColumnarBatchIterator
      } else {
        Iterator(new ColumnarBatch(Array.empty, rows))
      }
    }

    override def getFileFormatShortName: String = "test"
  }

  test("drain pending files after a group produces no rows and all futures are consumed") {
    withResource(new PendingFilesReader(firstProducesRows = false)) { reader =>
      assert(reader.next())
      withResource(reader.get()) { batch => assert(batch.numRows() == 2) }
      assert(!reader.next())
      assert(reader.released == 2)
    }
  }

  test("close releases already collected files after early termination") {
    val reader = new PendingFilesReader(firstProducesRows = true)
    withResource(reader) { _ =>
      assert(reader.next())
      withResource(reader.get()) { batch => assert(batch.numRows() == 1) }
      assert(reader.released == 1)
    }
    assert(reader.released == 2)
  }

  private class CleanupReader(ordered: Boolean) extends MultiFileCloudPartitionReaderBase(
      new Configuration(false), Array.empty,
      new ThreadPoolConfBuilder(1, true, 1L << 20, 10000L, false).build(),
      1, Array.empty, Map.empty, 1000, 1L << 20,
      keepReadsInOrder = ordered, combineConf = CombineConf(1L << 20, 0)) {

    override def canUseCombine: Boolean = true

    override def getBatchRunner(tc: TaskContext, file: PartitionedFile,
        conf: Configuration, filters: Array[Filter]): AsyncRunner[BufferInfo] =
      throw new UnsupportedOperationException("All futures are already seeded")

    override def readBatches(meta: BufferInfo): Iterator[ColumnarBatch] =
      throw new UnsupportedOperationException("Read failure should precede decoding")

    override def getFileFormatShortName: String = "test"

    def defer(meta: BufferInfo): Unit = combineLeftOverFiles = Some(Array(meta))

    def setCurrent(meta: BufferInfo): Unit = currentFileHostBuffers = Some(meta)

    // Seed futures directly so failure and cancellation ordering does not depend on timing.
    def seed(futures: Seq[Future[AsyncResult[BufferInfo]]]): Unit = {
      def field(name: String): java.lang.reflect.Field = {
        val result = classOf[MultiFileCloudPartitionReaderBase].getDeclaredField(name)
        result.setAccessible(true)
        result
      }
      val pending = field("tasks").get(this)
        .asInstanceOf[ConcurrentLinkedQueue[Future[AsyncResult[BufferInfo]]]]
      futures.foreach(pending.add)
      field("filesToRead").setInt(this, futures.size)
      field("isInit").get(this).asInstanceOf[AtomicBoolean].set(true)
      if (!ordered) {
        val completed = new LinkedBlockingQueue[Future[AsyncResult[BufferInfo]]]()
        futures.filter(_.isDone).foreach(completed.add)
        val executor = new Executor {
          override def execute(command: Runnable): Unit =
            throw new UnsupportedOperationException("All futures are already seeded")
        }
        field("fcs").set(this, new ExecutorCompletionService[AsyncResult[BufferInfo]](
          executor, completed))
      }
    }
  }

  Seq(true, false).foreach { ordered =>
    test(s"failed eager initialization releases an in-flight host result, ordered=$ordered") {
      val files = Array("first", "second").map { name =>
        PartitionedFileUtilsShim.newPartitionedFile(InternalRow.empty, s"file:///$name", 0, 1)
      }
      val ready = new CountDownLatch(1)
      val publish = new CountDownLatch(1)
      val released = new CountDownLatch(1)
      val host = HostMemoryBuffer.allocate(1)
      val buffer = SpillableHostBuffer(host, 1, SpillPriorities.ACTIVE_BATCHING_PRIORITY)
      val result = new HostMemoryBuffersWithMetaDataBase {
        override val partitionedFile: PartitionedFile = files.head
        override val memBuffersAndSizes: Array[SingleHMBAndMeta] =
          Array(SingleHMBAndMeta(Array(buffer), 1, 1, Seq.empty))
        override val bytesRead: Long = 1
      }
      result.addReleaseResourceCallback(() => released.countDown())
      val failure = new IOException("second reader failed")
      withMockTask {
        withResource(result) { _ =>
          val reader = new MultiFileCloudPartitionReaderBase(
              new Configuration(false), files, DefaultThreadPoolConf(2, false),
              2, Array.empty, Map.empty, 1000, 1L << 20, keepReadsInOrder = ordered) {
            override def getFileFormatShortName: String = "test"
            override def readBatches(meta: BufferInfo): Iterator[ColumnarBatch] =
              throw new IllegalStateException("unexpected decode")

            override def getBatchRunner(ctx: TaskContext, file: PartitionedFile,
                conf: Configuration, filters: Array[Filter]): AsyncRunner[BufferInfo] = {
              if (file == files.last) {
                require(ready.await(10, TimeUnit.SECONDS))
                throw failure
              }
              AsyncRunner.newUnboundedTask(() => {
                ready.countDown()
                require(publish.await(10, TimeUnit.SECONDS))
                result
              })
            }
          }
          try {
            assert(intercept[IOException](reader.eagerPrefetchInit()) eq failure)
          } finally {
            publish.countDown()
          }
          assert(released.await(10, TimeUnit.SECONDS))
          assert(host.getRefCount == 0)
        }
      }
    }
  }

  private def completedRead(meta: HostMemoryBuffersWithMetaDataBase)
      : CompletableFuture[AsyncResult[HostMemoryBuffersWithMetaDataBase]] =
    CompletableFuture.completedFuture(new FastReleaseResult(meta, AsyncMetrics(0, 0)))

  private def failedRead(error: Throwable)
      : CompletableFuture[AsyncResult[HostMemoryBuffersWithMetaDataBase]] = {
    val future = new CompletableFuture[AsyncResult[HostMemoryBuffersWithMetaDataBase]]()
    future.completeExceptionally(error)
    future
  }

  for (ordered <- Seq(true, false)) {
    test(s"close drains failed futures and cancels remaining reads, ordered=$ordered") {
      val released = ArrayBuffer[Int]()
      val buffers = ArrayBuffer[HostMemoryBuffer]()
      val metadata = (0 until 5).map { id =>
        val host = HostMemoryBuffer.allocate(1)
        buffers += host
        val spillable = SpillableHostBuffer(host, 1, SpillPriorities.ACTIVE_BATCHING_PRIORITY)
        val result = new HostMemoryBuffersWithMetaDataBase {
          override val partitionedFile: PartitionedFile =
            PartitionedFileUtilsShim.newPartitionedFile(InternalRow.empty, s"file:///tmp/$id", 0, 1)
          override val memBuffersAndSizes: Array[SingleHMBAndMeta] =
            Array(SingleHMBAndMeta(Array(spillable), 1, 1, Seq.empty))
          override val bytesRead: Long = 1
        }
        result.addReleaseResourceCallback(() => released += id)
        result
      }.toArray
      closeOnExcept(metadata) { _ =>
        val first = new IOException("first failed read")
        val second = new IOException("second failed read")
        val closeError = new IOException("buffer cleanup failed")
        metadata(2).addReleaseResourceCallback(() => throw closeError)
        val pending = new CompletableFuture[AsyncResult[HostMemoryBuffersWithMetaDataBase]]()
        val cancelled = new CompletableFuture[AsyncResult[HostMemoryBuffersWithMetaDataBase]]()
        cancelled.cancel(false)
        val completing = new CompletableFuture[AsyncResult[HostMemoryBuffersWithMetaDataBase]]() {
          override def cancel(interrupt: Boolean): Boolean = {
            complete(new FastReleaseResult(metadata(4), AsyncMetrics(0, 0)))
            false
          }
        }
        val reader = new CleanupReader(ordered)
        reader.setCurrent(metadata(0))
        reader.defer(metadata(1))
        reader.seed(Seq(failedRead(first), completedRead(metadata(2)), cancelled,
          failedRead(second), pending, completedRead(metadata(3)), completing))
        val error = intercept[ExecutionException] {
          withResource(reader) { _ => () }
        }
        assert(error.getCause eq first)
        assert(released.sorted.toSeq == metadata.indices)
        assert(buffers.forall(_.getRefCount == 0))
        assert(pending.isCancelled)
        assert(error.getSuppressed.exists(_.getCause eq second))
        assert(error.getSuppressed.contains(closeError))
        withResource(reader) { _ => () } // Repeated close must not revisit failed futures.
        metadata.safeClose()
      }
    }

    for (withLeftovers <- Seq(false, true)) {
      test(s"failed combine reads close collected inputs, ordered=$ordered, " +
          s"deferred=$withLeftovers") {
        val released = ArrayBuffer[Int]()
        val metadata = (0 until (if (withLeftovers) 2 else 1)).map { id =>
          val result = new HostMemoryBuffersWithMetaDataBase {
            override val partitionedFile: PartitionedFile =
              PartitionedFileUtilsShim.newPartitionedFile(InternalRow.empty,
                s"file:///tmp/$id", 0, 1)
            override val memBuffersAndSizes: Array[SingleHMBAndMeta] =
              Array(SingleHMBAndMeta.empty(1))
            override val bytesRead: Long = 1
          }
          result.addReleaseResourceCallback(() => released += id)
          result
        }.toArray
        closeOnExcept(metadata) { _ =>
          val failure = new IOException("read failed after collecting a result")
          val closeError = new IOException("collected input cleanup failed")
          metadata(0).addReleaseResourceCallback(() => throw closeError)
          val reader = new CleanupReader(ordered)
          if (withLeftovers) reader.defer(metadata(1))
          reader.seed(Seq(completedRead(metadata(0)), failedRead(failure)))
          withResource(reader) { _ =>
            val error = intercept[ExecutionException](reader.next())
            assert(error.getCause eq failure)
            assert(released.sorted.toSeq == metadata.indices)
            assert(error.getSuppressed.contains(closeError))
          }
          assert(released.sorted.toSeq == metadata.indices)
          metadata.safeClose()
        }
      }
    }
  }

  private class CorruptFileReader(failingChunk: Int, withHealthyFile: Boolean)
      extends MultiFileCloudParquetPartitionReader(
        null, new Configuration(false), Array.empty,
        _ => throw new UnsupportedOperationException("All files are already pending"),
        true, None, false, 1000, 1L << 20, 1L << 20, 1L << 20, false, 0,
        false, CpuCompressionConfig.disabled(), Map.empty, new StructType(),
        new ThreadPoolConfBuilder(1, true, 1L << 20, 10000L, false).build(),
        1, false, true, false, false, true, CombineConf(1L << 20, 0)) {
    val attemptedChunks = ArrayBuffer[Int]()
    val hostBuffers = ArrayBuffer[HostMemoryBuffer]()
    var releasedFiles = 0

    private val parquetSchema = new MessageType("test", java.util.Collections.emptyList[Type]())
    private val readSchema = new StructType()

    private def partitionedFile(name: String): PartitionedFile =
      PartitionedFileUtilsShim.newPartitionedFile(InternalRow.empty, s"file:///tmp/$name", 0, 0)

    private def corruptFile(): HostMemoryBuffersWithMetaData = {
      val buffers = (1 to 3).map { rows =>
        val hostBuffer = HostMemoryBuffer.allocate(1)
        hostBuffers += hostBuffer
        val spillable = SpillableHostBuffer(hostBuffer, 1,
          SpillPriorities.ACTIVE_BATCHING_PRIORITY)
        SingleHMBAndMeta(Array(spillable), 1, rows, Seq.empty)
      }.toArray
      val file = partitionedFile("corrupt.parquet")
      val metadata = ParquetFileInfoWithBlockMeta(new Path(file.filePath.toString()),
        Seq.empty, file.partitionValues, parquetSchema, readSchema,
        DateTimeRebaseCorrected, DateTimeRebaseCorrected, false)
      val result = newHMBWithMetaDataForChunks(file, buffers, buffers.map(_.bytes).sum, metadata)
      result.addReleaseResourceCallback(() => releasedFiles += 1)
      result
    }

    private def healthyEmptyFile(): HostMemoryBuffersWithMetaDataBase = {
      // The production combiner keeps metadata-only rows separate from the buffered file.
      val result = newHMEmptyMetadataForChunks(partitionedFile("healthy.parquet"), 0, 0,
        DateTimeRebaseCorrected, DateTimeRebaseCorrected, false,
        parquetSchema, readSchema, 4, Seq.empty)
      result.addReleaseResourceCallback(() => releasedFiles += 1)
      result
    }

    val files: Array[HostMemoryBuffersWithMetaDataBase] =
      if (withHealthyFile) Array(corruptFile(), healthyEmptyFile()) else Array(corruptFile())
    combineLeftOverFiles = Some(files)

    override protected def readBufferToBatches(buffer: HostMemoryBuffersWithMetaData)
        : Iterator[ColumnarBatch] = {
      val chunk = buffer.memBuffersAndSizes.head
      val rows = chunk.numRows.toInt
      attemptedChunks += rows
      // The file has only three buffered chunks, so exceeding this limit indicates retries.
      // Bound those retries so a regression fails instead of hanging. AssertionError escapes
      // the ignoreCorruptFiles handler, which would swallow RuntimeException or IOException.
      if (attemptedChunks.size > 3) {
        throw new AssertionError("Reader retried a corrupt chunk instead of skipping the file")
      }
      withResource(chunk.hmbs) { _ =>
        if (rows == failingChunk) {
          throw new IOException("Corrupt chunk")
        }
        Iterator(new ColumnarBatch(Array.empty, rows))
      }
    }
  }

  for (failingChunk <- Seq(1, 2, 3); withHealthyFile <- Seq(false, true)) {
    test(s"skip corrupt chunk $failingChunk and remaining chunks, healthy file=$withHealthyFile") {
      val reader = new CorruptFileReader(failingChunk, withHealthyFile)
      // Also own the original wrappers so a failed regression test cannot leak skipped buffers.
      withResource(reader.files) { _ =>
        withResource(reader) { _ =>
          val expectedRows = (1 until failingChunk) ++ (if (withHealthyFile) Seq(4) else Seq.empty)
          expectedRows.foreach { rows =>
            assert(reader.next())
            withResource(reader.get()) { batch => assert(batch.numRows() == rows) }
          }
          assert(!reader.next())
          assert(reader.attemptedChunks.toSeq === (1 to failingChunk))
          assert(reader.releasedFiles == reader.files.length)
          assert(reader.hostBuffers.forall(_.getRefCount == 0))
        }
      }
    }
  }

  private case class TestCoalescingExtraInfo(tag: String) extends ExtraInfo

  private case class TestCoalescingBlock(values: Seq[Int]) extends DataBlockBase {
    override def getRowCount: Long = values.size.toLong
    override def getReadDataSize: Long = values.size.toLong * 4L
    override def getBlockSize: Long = values.size.toLong * 4L
  }

  private case class TestCoalescingSingleBlock(
      override val filePath: Path,
      override val partitionValues: InternalRow,
      override val dataBlock: TestCoalescingBlock,
      override val readSchema: StructType,
      override val extraInfo: ExtraInfo = TestCoalescingExtraInfo("default"),
      splitAfter: Boolean = false) extends SingleDataBlockInfo {
    override val schema: SchemaBase = new SchemaBase {
      override def isEmpty: Boolean = false
    }
  }

  private class CoalescingSkippedFileReader(
      blocks: Seq[TestCoalescingSingleBlock],
      skippedFiles: Set[Path],
      partSchema: StructType)
      extends MultiFileCoalescingPartitionReaderBase(
        new Configuration(false),
        blocks,
        partSchema,
        maxReadBatchSizeRows = 1000,
        maxReadBatchSizeBytes = 1L << 20,
        targetBatchSizeBytes = 1L << 20,
        maxGpuColumnSizeBytes = 1L << 20,
        skipReadEstimate = true,
        poolConf = new ThreadPoolConfBuilder(2, false, 1L << 20, 10000L, false).build(),
        execMetrics = Map("bufferTime" -> NoopMetric)) {

    val updatedChunks = ArrayBuffer[(Seq[Path], ExtraInfo)]()
    val preparedChunks = ArrayBuffer[(Seq[Path], ExtraInfo)]()
    val decodedExtraInfos = ArrayBuffer[ExtraInfo]()
    val allocatedBuffers = ArrayBuffer[HostMemoryBuffer]()

    override def checkIfNeedToSplitDataBlock(
        currentBlockInfo: SingleDataBlockInfo,
        nextBlockInfo: SingleDataBlockInfo): Boolean = {
      currentBlockInfo.asInstanceOf[TestCoalescingSingleBlock].splitAfter
    }

    override def calculateEstimatedBlocksOutputSize(batchContext: BatchContext): Long = {
      val dataBytes = batchContext.origChunkedBlocks.values.flatten.map(_.getBlockSize).sum
      Math.max(4L, dataBytes)
    }

    override def calculateFinalBlocksOutputSize(
        footerOffset: Long,
        blocks: collection.Seq[DataBlockBase],
        batchContext: BatchContext): Long = {
      val count = blocks.map(_.getRowCount).sum.toInt
      4L + count * 4L
    }

    override def writeFileHeader(buffer: HostMemoryBuffer, batchContext: BatchContext): Long = {
      allocatedBuffers += buffer
      0L
    }

    override def writeFileFooter(
        buffer: HostMemoryBuffer,
        bufferSize: Long,
        footerOffset: Long,
        blocks: Seq[DataBlockBase],
        batchContext: BatchContext): (HostMemoryBuffer, Long) = {
      val allValues = blocks.flatMap(_.asInstanceOf[TestCoalescingBlock].values)
      val size = 4L + allValues.size * 4L
      val outBuf = withResource(buffer) { _ =>
        closeOnExcept(HostMemoryBuffer.allocate(size)) { hmb =>
          hmb.setInt(0, allValues.size)
          allValues.zipWithIndex.foreach { case (v, i) =>
            hmb.setInt(4L + i * 4L, v)
          }
          hmb
        }
      }
      (outBuf, size)
    }

    override def getBatchRunner(
        tc: TaskContext,
        file: Path,
        outhmb: HostMemoryBuffer,
        blocks: ArrayBuffer[DataBlockBase],
        offset: Long,
        batchContext: BatchContext): AsyncRunner[(Seq[DataBlockBase], Long)] = {
      AsyncRunner.newUnboundedTask(() => {
        withResource(outhmb) { _ =>
          if (skippedFiles.contains(file)) {
            (Seq.empty, 0L)
          } else {
            (blocks.toSeq, blocks.map(_.getBlockSize).sum)
          }
        }
      })
    }

    override def getFileFormatShortName: String = "TEST"

    override protected def onChunkFilesUpdated(meta: CurrentChunkMeta): CurrentChunkMeta = {
      val files = meta.currentChunk.groupsByFile.keys.toSeq
      updatedChunks += ((files, meta.extraInfo))
      val refreshedTag = s"updated:${files.map(_.getName).mkString(",")}"
      meta.copy(extraInfo = TestCoalescingExtraInfo(refreshedTag))
    }

    override protected def prepareForDecode(meta: CurrentChunkMeta): CurrentChunkMeta = {
      preparedChunks += ((meta.currentChunk.groupsByFile.keys.toSeq, meta.extraInfo))
      meta
    }

    override def readBufferToTablesAndClose(
        dataBuffer: HostMemoryBuffer,
        dataSize: Long,
        clippedSchema: SchemaBase,
        readSchema: StructType,
        extraInfo: ExtraInfo): GpuDataProducer[Table] = {
      decodedExtraInfos += extraInfo
      val values = withResource(dataBuffer) { buf =>
        val count = buf.getInt(0)
        (0 until count).map(i => buf.getInt(4L + i * 4L)).toArray
      }
      val table = withResource(ColumnVector.fromInts(values: _*)) { col =>
        new Table(col)
      }
      new SingleGpuDataProducer(table)
    }
  }

  private case class AugmentedParquetExtraInfo(
      override val dateRebaseMode: DateTimeRebaseMode,
      override val timestampRebaseMode: DateTimeRebaseMode,
      override val hasInt96Timestamps: Boolean,
      augmentedFiles: Seq[Path])
      extends ParquetExtraInfo(dateRebaseMode, timestampRebaseMode, hasInt96Timestamps)

  private class ParquetAugmentBridgeTestReader(
      conf: Configuration,
      clippedBlocks: Seq[ParquetSingleDataBlockMeta],
      valuesByBlock: Map[BlockMetaData, Seq[Int]],
      skippedFiles: Set[Path],
      partSchema: StructType)
      extends MultiFileCoalescingParquetPartitionReaderBase(
        new HadoopFileIO(conf),
        conf,
        clippedBlocks,
        isSchemaCaseSensitive = false,
        maxReadBatchSizeRows = 1000,
        maxReadBatchSizeBytes = 1L << 20,
        targetBatchSizeBytes = 1L << 20,
        maxGpuColumnSizeBytes = 1L << 20,
        skipReadEstimate = true,
        compressCfg = CpuCompressionConfig.disabled(),
        execMetrics = Map("bufferTime" -> NoopMetric),
        partitionSchema = partSchema,
        poolConf = new ThreadPoolConfBuilder(2, false, 1L << 20, 10000L, false).build(),
        ignoreMissingFiles = true,
        ignoreCorruptFiles = false) {

    val augmentedCalls = ArrayBuffer[(Seq[Path], ParquetExtraInfo)]()
    val preparedExtraInfos = ArrayBuffer[ExtraInfo]()
    val decodedExtraInfos = ArrayBuffer[ExtraInfo]()
    val allocatedBuffers = ArrayBuffer[HostMemoryBuffer]()

    override def calculateEstimatedBlocksOutputSize(batchContext: BatchContext): Long = 64L

    override def calculateFinalBlocksOutputSize(
        footerOffset: Long,
        blocks: collection.Seq[DataBlockBase],
        batchContext: BatchContext): Long = {
      4L + blocks.map(_.getRowCount).sum * 4L
    }

    override def writeFileHeader(buffer: HostMemoryBuffer, batchContext: BatchContext): Long = {
      allocatedBuffers += buffer
      0L
    }

    override def writeFileFooter(
        buffer: HostMemoryBuffer,
        bufferSize: Long,
        footerOffset: Long,
        blocks: Seq[DataBlockBase],
        batchContext: BatchContext): (HostMemoryBuffer, Long) = {
      val allValues = blocks.flatMap { b =>
        valuesByBlock(b.asInstanceOf[ParquetDataBlock].dataBlock)
      }
      val size = 4L + allValues.size * 4L
      val outBuf = withResource(buffer) { _ =>
        closeOnExcept(HostMemoryBuffer.allocate(size)) { hmb =>
          hmb.setInt(0, allValues.size)
          allValues.zipWithIndex.foreach { case (v, i) =>
            hmb.setInt(4L + i * 4L, v)
          }
          hmb
        }
      }
      (outBuf, size)
    }

    override def getBatchRunner(
        taskContext: TaskContext,
        file: Path,
        outhmb: HostMemoryBuffer,
        blocks: ArrayBuffer[DataBlockBase],
        offset: Long,
        batchContext: BatchContext): AsyncRunner[(Seq[DataBlockBase], Long)] = {
      AsyncRunner.newUnboundedTask(() => {
        withResource(outhmb) { _ =>
          if (skippedFiles.contains(file)) {
            (Seq.empty, 0L)
          } else {
            (blocks.toSeq, blocks.map(_.getRowCount).sum * 4L)
          }
        }
      })
    }

    override protected def augmentChunkMeta(meta: CurrentChunkMeta): CurrentChunkMeta = {
      val files = meta.currentChunk.groupsByFile.keys.toSeq
      val info = meta.extraInfo.asInstanceOf[ParquetExtraInfo]
      augmentedCalls += ((files, info))
      meta.copy(extraInfo = AugmentedParquetExtraInfo(
        info.dateRebaseMode, info.timestampRebaseMode, info.hasInt96Timestamps, files))
    }

    override protected def prepareForDecode(meta: CurrentChunkMeta): CurrentChunkMeta = {
      preparedExtraInfos += meta.extraInfo
      meta
    }

    override def readBufferToTablesAndClose(
        dataBuffer: HostMemoryBuffer,
        dataSize: Long,
        clippedSchema: SchemaBase,
        readSchema: StructType,
        extraInfo: ExtraInfo): GpuDataProducer[Table] = {
      decodedExtraInfos += extraInfo
      val values = withResource(dataBuffer) { buf =>
        val count = buf.getInt(0)
        (0 until count).map(i => buf.getInt(4L + i * 4L)).toArray
      }
      val table = withResource(ColumnVector.fromInts(values: _*)) { col =>
        new Table(col)
      }
      new SingleGpuDataProducer(table)
    }
  }

  private def readAllIntPairs(reader: MultiFileCoalescingPartitionReaderBase): Seq[(Int, Int)] = {
    val rows = ArrayBuffer[(Int, Int)]()
    while (reader.next()) {
      withResource(reader.get()) { batch =>
        val idCol = batch.column(0).asInstanceOf[GpuColumnVector].getBase
        val partCol = batch.column(1).asInstanceOf[GpuColumnVector].getBase
        withResource(idCol.copyToHost()) { hostIds =>
          withResource(partCol.copyToHost()) { hostParts =>
            for (i <- 0 until batch.numRows()) {
              rows += ((hostIds.getInt(i), hostParts.getInt(i)))
            }
          }
        }
      }
    }
    rows.toSeq
  }

  test("coalescing reader refreshes chunk metadata and partition values when files are skipped") {
    val readSchema = StructType(Seq(StructField("id", IntegerType, nullable = false)))
    val partSchema = StructType(Seq(StructField("p", IntegerType, nullable = false)))
    val f1 = new Path("file:///tmp/p=1/f1")
    val f2 = new Path("file:///tmp/p=2/f2")
    val f3 = new Path("file:///tmp/p=3/f3")
    val f4 = new Path("file:///tmp/p=4/f4")
    val f1Extra = TestCoalescingExtraInfo("f1")
    val blocks = Seq(
      TestCoalescingSingleBlock(f1, InternalRow(1), TestCoalescingBlock(Seq(10, 11)), readSchema,
        f1Extra),
      TestCoalescingSingleBlock(f2, InternalRow(2), TestCoalescingBlock(Seq(20, 21)), readSchema,
        TestCoalescingExtraInfo("f2")),
      TestCoalescingSingleBlock(f3, InternalRow(3), TestCoalescingBlock(Seq(30, 31)), readSchema,
        TestCoalescingExtraInfo("f3"), splitAfter = true),
      TestCoalescingSingleBlock(f4, InternalRow(4), TestCoalescingBlock(Seq(40, 41)), readSchema,
        TestCoalescingExtraInfo("f4")))

    SparkSession.builder.appName("multiFileReaderTests").master("local[1]").getOrCreate()
    GpuSemaphore.shutdown()
    GpuSemaphore.initialize(1)
    GpuDeviceManager.setRmmTaskInitEnabled(false)
    withMockTask {
      // Skip the first file in chunk 1: surviving rows in f2 and f3 must keep p=2 and p=3,
      // extraInfo must be refreshed from f2 before onChunkFilesUpdated, and the returned
      // extraInfo must flow through prepareForDecode and readBufferToTablesAndClose.
      val handlesBefore = SpillFramework.stores.hostStore.numHandles
      withResource(new CoalescingSkippedFileReader(blocks, Set(f1), partSchema)) { reader =>
        val actual = readAllIntPairs(reader)
        assert(actual === Seq((20, 2), (21, 2), (30, 3), (31, 3), (40, 4), (41, 4)))
        assert(reader.updatedChunks.toSeq ===
          Seq((Seq(f2, f3), TestCoalescingExtraInfo("f2"))))
        val expectedUpdatedExtra = TestCoalescingExtraInfo("updated:f2,f3")
        assert(reader.preparedChunks.toSeq === Seq(
          (Seq(f2, f3), expectedUpdatedExtra),
          (Seq(f4), TestCoalescingExtraInfo("f4"))))
        assert(reader.decodedExtraInfos.toSeq === Seq(
          expectedUpdatedExtra,
          TestCoalescingExtraInfo("f4")))
        assert(reader.allocatedBuffers.size == 2)
        assert(reader.allocatedBuffers.forall(_.getRefCount == 0))
      }
      assert(SpillFramework.stores.hostStore.numHandles == handlesBefore)

      // Skip a middle file in chunk 1: surviving rows in f1 and f3 must keep p=1 and p=3,
      // and the existing extraInfo instance from f1 must be retained (eq) when swapping the chunk.
      withResource(new CoalescingSkippedFileReader(blocks, Set(f2), partSchema)) { reader =>
        val actual = readAllIntPairs(reader)
        assert(actual === Seq((10, 1), (11, 1), (30, 3), (31, 3), (40, 4), (41, 4)))
        assert(reader.updatedChunks.toSeq === Seq((Seq(f1, f3), f1Extra)))
        assert(reader.updatedChunks.head._2 eq f1Extra)
        val expectedUpdatedExtra = TestCoalescingExtraInfo("updated:f1,f3")
        assert(reader.preparedChunks.toSeq === Seq(
          (Seq(f1, f3), expectedUpdatedExtra),
          (Seq(f4), TestCoalescingExtraInfo("f4"))))
        assert(reader.decodedExtraInfos.toSeq === Seq(
          expectedUpdatedExtra,
          TestCoalescingExtraInfo("f4")))
        assert(reader.allocatedBuffers.size == 2)
        assert(reader.allocatedBuffers.forall(_.getRefCount == 0))
      }
      assert(SpillFramework.stores.hostStore.numHandles == handlesBefore)

      // Skip all files in chunk 1: reader must skip empty chunk cleanly and emit chunk 2 with p=4.
      withResource(new CoalescingSkippedFileReader(blocks, Set(f1, f2, f3), partSchema)) { reader =>
        val actual = readAllIntPairs(reader)
        assert(actual === Seq((40, 4), (41, 4)))
        assert(reader.updatedChunks.isEmpty)
        assert(reader.preparedChunks.toSeq === Seq((Seq(f4), TestCoalescingExtraInfo("f4"))))
        assert(reader.decodedExtraInfos.toSeq === Seq(TestCoalescingExtraInfo("f4")))
        assert(reader.allocatedBuffers.size == 2)
        assert(reader.allocatedBuffers.forall(_.getRefCount == 0))
      }
      assert(SpillFramework.stores.hostStore.numHandles == handlesBefore)
    }
  }

  test("coalescing Parquet reader refreshes extraInfo and delegates to augmentChunkMeta " +
      "when first file is skipped") {
    val readSchema = StructType(Seq(StructField("id", IntegerType, nullable = false)))
    val partSchema = StructType(Seq(StructField("p", IntegerType, nullable = false)))
    val parquetSchema = ParquetSchemaWrapper(Types.buildMessage()
      .required(PrimitiveType.PrimitiveTypeName.INT32).named("id")
      .named("test"))
    val f1 = new Path("file:///tmp/p=1/f1.parquet")
    val f2 = new Path("file:///tmp/p=2/f2.parquet")
    val b1 = new BlockMetaData()
    b1.setRowCount(2L)
    val b2 = new BlockMetaData()
    b2.setRowCount(2L)
    val compressCfg = CpuCompressionConfig.disabled()
    // Use matching rebase modes so coalescing does not depend on #16962, with distinct
    // ParquetExtraInfo instances to verify refresh from the first surviving block.
    val f1Extra = new ParquetExtraInfo(DateTimeRebaseCorrected, DateTimeRebaseCorrected, false)
    val f2Extra = new ParquetExtraInfo(DateTimeRebaseCorrected, DateTimeRebaseCorrected, false)
    val blocks = Seq(
      ParquetSingleDataBlockMeta(
        f1,
        ParquetDataBlock(b1, compressCfg),
        InternalRow(1),
        parquetSchema,
        readSchema,
        f1Extra),
      ParquetSingleDataBlockMeta(
        f2,
        ParquetDataBlock(b2, compressCfg),
        InternalRow(2),
        parquetSchema,
        readSchema,
        f2Extra))
    val valuesByBlock = Map(b1 -> Seq(10, 11), b2 -> Seq(20, 21))

    SparkSession.builder.appName("multiFileReaderTests").master("local[1]").getOrCreate()
    GpuSemaphore.shutdown()
    GpuSemaphore.initialize(1)
    GpuDeviceManager.setRmmTaskInitEnabled(false)
    withMockTask {
      val handlesBefore = SpillFramework.stores.hostStore.numHandles
      withResource(new ParquetAugmentBridgeTestReader(
          new Configuration(false), blocks, valuesByBlock, Set(f1), partSchema)) { reader =>
        val actual = readAllIntPairs(reader)
        assert(actual === Seq((20, 2), (21, 2)))
        assert(reader.augmentedCalls.size == 2)
        assert(reader.augmentedCalls(0)._1 === Seq(f1, f2))
        assert(reader.augmentedCalls(0)._2 eq f1Extra)
        assert(reader.augmentedCalls(1)._1 === Seq(f2))
        assert(reader.augmentedCalls(1)._2 eq f2Extra)
        val expectedExtra = AugmentedParquetExtraInfo(
          DateTimeRebaseCorrected, DateTimeRebaseCorrected, false, Seq(f2))
        assert(reader.preparedExtraInfos.toSeq === Seq(expectedExtra))
        assert(reader.decodedExtraInfos.toSeq === Seq(expectedExtra))
        assert(reader.allocatedBuffers.size == 1)
        assert(reader.allocatedBuffers.forall(_.getRefCount == 0))
      }
      assert(SpillFramework.stores.hostStore.numHandles == handlesBefore)
    }
  }

  private class MultiFileParallelLimitReader(
      inputFiles: Array[PartitionedFile],
      ordered: Boolean,
      maxParallel: Int)
    extends MultiFileCloudPartitionReaderBase(
      new Configuration(false), inputFiles,
      new ThreadPoolConfBuilder(4, true, 1L << 20, 10000L, false).build(),
      maxParallel, Array.empty, Map.empty, 1000, 1L << 20,
      keepReadsInOrder = ordered, combineConf = CombineConf(1L << 20, 200)) {

    override def canUseCombine: Boolean = true

    override def combineHMBs(input: Array[HostMemoryBuffersWithMetaDataBase])
        : HostMemoryBuffersWithMetaDataBase = {
      val allBuffers = input.flatMap(_.memBuffersAndSizes)
      new HostMemoryBuffersWithMetaDataBase {
        override def partitionedFile: PartitionedFile = input.head.partitionedFile
        override def memBuffersAndSizes: Array[SingleHMBAndMeta] = allBuffers
        override def bytesRead: Long = input.map(_.bytesRead).sum
      }
    }

    override def getBatchRunner(tc: TaskContext, file: PartitionedFile,
        conf: Configuration, filters: Array[Filter]): AsyncRunner[BufferInfo] = {
      AsyncRunner.newUnboundedTask[BufferInfo](() => {
        new HostMemoryBuffersWithMetaDataBase {
          override def partitionedFile: PartitionedFile = file
          override def memBuffersAndSizes: Array[SingleHMBAndMeta] =
            Array(SingleHMBAndMeta.empty(1))
          override def bytesRead: Long = 100
        }
      })
    }

    override def readBatches(meta: BufferInfo): Iterator[ColumnarBatch] = {
      val rows = meta.memBuffersAndSizes.map(_.numRows.toInt).sum
      Iterator(new ColumnarBatch(Array.empty, rows))
    }

    override def getFileFormatShortName: String = "test"
  }

  for (ordered <- Seq(true, false)) {
    test(s"maxNumFilesParallel below number of files does not fail (ordered=$ordered)") {
      val context = new MockTaskContext(taskAttemptId = 1L, partitionId = 0)
      TrampolineUtil.setTaskContext(context)
      try {
        val files = (1 to 5).map { i =>
          PartitionedFileUtilsShim.newPartitionedFile(
            InternalRow.empty, s"file:///tmp/file$i.dat", 0, 100)
        }.toArray
        val reader = new MultiFileParallelLimitReader(files, ordered = ordered, maxParallel = 1)
        withResource(reader) { r =>
          var totalRows = 0
          while (r.next()) {
            withResource(r.get()) { batch =>
              totalRows += batch.numRows()
            }
          }
          assert(totalRows == 5)
        }
      } finally {
        TrampolineUtil.unsetTaskContext()
      }
    }
  }

  test("MultiFileCloudParquetPartitionReader permits files.length > maxNumFileProcessed") {
    val files = (1 to 3).map { i =>
      PartitionedFileUtilsShim.newPartitionedFile(
        InternalRow.empty, s"file:///tmp/file$i.parquet", 0, 100)
    }.toArray
    val reader = new MultiFileCloudParquetPartitionReader(
      null, new Configuration(false), files,
      _ => throw new UnsupportedOperationException("test"),
      true, None, false, 1000, 1L << 20, 1L << 20, 1L << 20, false, 0,
      false, CpuCompressionConfig.disabled(), Map.empty, new StructType(),
      new ThreadPoolConfBuilder(1, true, 1L << 20, 10000L, false).build(),
      1, false, true, false, false, true, CombineConf(1L << 20, 0))
    reader.close()
  }

  test("multi-slot refill replenishes all free slots after combined reads") {
    val context = new MockTaskContext(taskAttemptId = 1L, partitionId = 0)
    TrampolineUtil.setTaskContext(context)
    try {
      val files = (0 until 6).map { i =>
        PartitionedFileUtilsShim.newPartitionedFile(
          InternalRow.empty, s"file:///tmp/file$i.dat", 0, 100)
      }.toArray
      val file1Finished = new CountDownLatch(1)
      val file2Blocker = new CountDownLatch(1)
      val file3Started = new CountDownLatch(1)
      val file4Started = new CountDownLatch(1)
      val tasksStarted = new AtomicInteger(0)

      val reader = new MultiFileCloudPartitionReaderBase(
        new Configuration(false), files,
        new ThreadPoolConfBuilder(4, true, 1L << 20, 10000L, false).build(),
        maxNumFileProcessed = 3, Array.empty, Map.empty, 1000, 1L << 20,
        keepReadsInOrder = true, combineConf = CombineConf(1L << 20, 1000)) {

        override def canUseCombine: Boolean = true

        override def combineHMBs(input: Array[HostMemoryBuffersWithMetaDataBase])
            : HostMemoryBuffersWithMetaDataBase = {
          val allBuffers = input.flatMap(_.memBuffersAndSizes)
          new HostMemoryBuffersWithMetaDataBase {
            override def partitionedFile: PartitionedFile = input.head.partitionedFile
            override def memBuffersAndSizes: Array[SingleHMBAndMeta] = allBuffers
            override def bytesRead: Long = input.map(_.bytesRead).sum
          }
        }

        override def getBatchRunner(tc: TaskContext, file: PartitionedFile,
            conf: Configuration, filters: Array[Filter]): AsyncRunner[BufferInfo] = {
          AsyncRunner.newUnboundedTask[BufferInfo](() => {
            tasksStarted.incrementAndGet()
            if (file.filePath.toString.contains("file0")) {
              // Wait for file1 so both file0 and file1 are ready to combine in batch 1
              assert(file1Finished.await(10, java.util.concurrent.TimeUnit.SECONDS))
            } else if (file.filePath.toString.contains("file2")) {
              file2Blocker.await()
            } else if (file.filePath.toString.contains("file3")) {
              file3Started.countDown()
            } else if (file.filePath.toString.contains("file4")) {
              file4Started.countDown()
            }
            val result = new HostMemoryBuffersWithMetaDataBase {
              override def partitionedFile: PartitionedFile = file
              override def memBuffersAndSizes: Array[SingleHMBAndMeta] =
                Array(SingleHMBAndMeta.empty(1))
              override def bytesRead: Long = 100
            }
            if (file.filePath.toString.contains("file1")) {
              file1Finished.countDown()
            }
            result
          })
        }

        override def readBatches(meta: BufferInfo): Iterator[ColumnarBatch] = {
          val rows = meta.memBuffersAndSizes.map(_.numRows.toInt).sum
          Iterator(new ColumnarBatch(Array.empty, rows))
        }

        override def getFileFormatShortName: String = "test"
      }

      withResource(reader) { r =>
        try {
          // Batch 1: r.next() initializes the reader (submitting file0, file1, file2).
          // file0 waits for file1 while file2 is blocked, so batch 1 combines file0 and file1.
          assert(r.next())
          withResource(r.get()) { batch =>
            assert(batch.numRows() == 2)
          }
          // Consuming batch 1 freed 2 slots, so addNextTaskIfNeeded must refill BOTH
          // (submitting file3 and file4) while file2 is still blocked.
          assert(file3Started.await(10, java.util.concurrent.TimeUnit.SECONDS))
          assert(file4Started.await(10, java.util.concurrent.TimeUnit.SECONDS))
          assert(tasksStarted.get() >= 5)

          // Unblock file2 and drain remaining batches.
          file2Blocker.countDown()
          while (r.next()) {
            withResource(r.get()) { _ => }
          }
          assert(tasksStarted.get() == 6)
        } finally {
          file1Finished.countDown()
          file2Blocker.countDown()
        }
      }
    } finally {
      TrampolineUtil.unsetTaskContext()
    }
  }

  test("readReadyFiles respects row threshold during timed wait") {
    val context = new MockTaskContext(taskAttemptId = 1L, partitionId = 0)
    TrampolineUtil.setTaskContext(context)
    try {
      val files = (0 until 4).map { i =>
        PartitionedFileUtilsShim.newPartitionedFile(
          InternalRow.empty, s"file:///tmp/file$i.dat", 0, 100)
      }.toArray
      val file0Finished = new CountDownLatch(1)
      val file1Release = new CountDownLatch(1)
      val file1Entered = new CountDownLatch(1)
      val file1TimedSuccess = new AtomicBoolean(false)

      val reader = new MultiFileCloudPartitionReaderBase(
        new Configuration(false), files,
        new ThreadPoolConfBuilder(4, true, 1L << 20, 10000L, false).build(),
        maxNumFileProcessed = 4, Array.empty, Map.empty,
        maxReadBatchSizeRows = 2, maxReadBatchSizeBytes = 1L << 20,
        keepReadsInOrder = true, combineConf = CombineConf(1L << 20, 5000)) {

        override def canUseCombine: Boolean = true

        override def combineHMBs(input: Array[HostMemoryBuffersWithMetaDataBase])
            : HostMemoryBuffersWithMetaDataBase = {
          val allBuffers = input.flatMap(_.memBuffersAndSizes)
          new HostMemoryBuffersWithMetaDataBase {
            override def partitionedFile: PartitionedFile = input.head.partitionedFile
            override def memBuffersAndSizes: Array[SingleHMBAndMeta] = allBuffers
            override def bytesRead: Long = input.map(_.bytesRead).sum
          }
        }

        override def getBatchRunner(tc: TaskContext, file: PartitionedFile,
            conf: Configuration, filters: Array[Filter]): AsyncRunner[BufferInfo] = {
          AsyncRunner.newUnboundedTask[BufferInfo](() => {
            if (file.filePath.toString.contains("file0")) {
              file0Finished.countDown()
            } else if (file.filePath.toString.contains("file1")) {
              file1Entered.countDown()
              file1Release.await()
              file1TimedSuccess.set(true)
            }
            new HostMemoryBuffersWithMetaDataBase {
              override def partitionedFile: PartitionedFile = file
              override def memBuffersAndSizes: Array[SingleHMBAndMeta] =
                Array(SingleHMBAndMeta.empty(1))
              override def bytesRead: Long = 100
            }
          })
        }

        override def readBatches(meta: BufferInfo): Iterator[ColumnarBatch] = {
          withResource(meta) { m =>
            val rows = m.memBuffersAndSizes.map(_.numRows.toInt).sum
            Iterator(new ColumnarBatch(Array.empty, rows))
          }
        }

        override def getFileFormatShortName: String = "test"
      }

      withResource(reader) { r =>
        try {
          // Pre-submit tasks and wait for file0 to finish and file1 to block
          // before starting the consumer so file0 is guaranteed done and
          // readReadyFiles must enter head.get(combineWaitTime) for file1.
          r.eagerPrefetchInit()
          assert(file0Finished.await(10, java.util.concurrent.TimeUnit.SECONDS))
          assert(file1Entered.await(10, java.util.concurrent.TimeUnit.SECONDS))

          val batches = new ArrayBuffer[Int]()
          val consumer = new Thread(() => {
            TrampolineUtil.setTaskContext(context)
            try {
              while (r.next()) {
                withResource(r.get()) { batch =>
                  batches.synchronized {
                    batches.append(batch.numRows())
                  }
                }
              }
            } finally {
              TrampolineUtil.unsetTaskContext()
            }
          })
          consumer.start()

          val deadline = System.nanoTime() +
            java.util.concurrent.TimeUnit.SECONDS.toNanos(5)
          while (consumer.getState != Thread.State.TIMED_WAITING &&
              System.nanoTime() < deadline) {
            java.util.concurrent.locks.LockSupport.parkNanos(1000000L)
          }
          assert(consumer.getState == Thread.State.TIMED_WAITING,
            s"Expected consumer in TIMED_WAITING on head.get(combineWaitTime), " +
              s"got ${consumer.getState}")

          // Release file1 while readReadyFiles is waiting inside head.get(combineWaitTime)
          file1Release.countDown()

          consumer.join(10000)
          assert(!consumer.isAlive, "Consumer thread timed out")

          assert(file1TimedSuccess.get())
          batches.synchronized {
            assert(batches.sum == 4)
            assert(batches.length >= 2)
            assert(batches.head == 2)
            assert(batches.forall(_ <= 2))
          }
        } finally {
          file1Release.countDown()
        }
      }
    } finally {
      TrampolineUtil.unsetTaskContext()
    }
  }
}