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

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, DataInputStream, FilterInputStream, InputStream, IOException}
import java.nio.ByteBuffer
import java.util.concurrent.{Callable, CountDownLatch, Executors, ExecutorService, Future, TimeoutException, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}

import ai.rapids.cudf.{HostColumnVector, HostMemoryBuffer}
import ai.rapids.cudf.JCudfSerialization.SerializedTableHeader
import com.nvidia.spark.rapids.{BaseSerializedTableIterator, GpuColumnarBatchSerializer, GpuColumnVector, GpuMetric,
  LocalGpuMetric, NoopMetric, RapidsConf, RapidsHostColumnVector, SlicedSerializedColumnVector,
  SparkSessionHolder, TestUtils}
import com.nvidia.spark.rapids.Arm.withResource
import org.mockito.ArgumentMatchers.{any, eq => meq}
import org.mockito.Mockito.{doAnswer, mock, spy, when}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.concurrent.{Signaler, ThreadSignaler, TimeLimits}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Seconds, Span}

import org.apache.spark._
import org.apache.spark.internal.config
import org.apache.spark.network.buffer.{ManagedBuffer, NioManagedBuffer}
import org.apache.spark.serializer.{DeserializationStream, SerializerInstance, SerializerManager}
import org.apache.spark.shuffle.FetchFailedException
import org.apache.spark.sql.{Dataset, SparkSession}
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.functions.col
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase
import org.apache.spark.sql.rapids.shims.RapidsShuffleThreadedReader
import org.apache.spark.sql.types.IntegerType
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector}
import org.apache.spark.storage.{BlockId, BlockManager, BlockManagerId, ShuffleBlockId}
import org.apache.spark.util.TaskCompletionListenerException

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
      forceInitialAdmissionFailure: Boolean = false,
      corruptFirstHeader: Boolean = false,
      verifyUnboundedSubmission: Boolean = false,
      verifyUnopenedBlocks: Boolean = false,
      cleanupReadFailure: Boolean = false,
      corruptResumedBlock: Boolean = false,
      emptyFrameMapIds: Set[Int] = Set.empty,
      verifyLatePublication: Boolean = false,
      codecOpenFailure: Boolean = false,
      codecOpenRecovers: Boolean = false,
      detectCorrupt: Boolean = true,
      checksumEnabled: Boolean = false,
      verifyFinalExhaustion: Boolean = false,
      verifyQueuedBudget: Boolean = false,
      unreservedLastBlock: Boolean = false): Unit = {
    val noBatchFrame = emptyFrameMapIds.nonEmpty
    // SparkSessionHolder applies SQL settings, while the fetcher reads SparkEnv.conf.
    SparkSessionHolder.withSparkSession(new SparkConf(false), _ => {
      val conf = SparkEnv.get.conf
      val settings = Map(
        "spark.shuffle.compress" ->
          (verifyUnopenedBlocks || corruptFirstHeader || cleanupReadFailure ||
            corruptResumedBlock || noBatchFrame).toString,
        "spark.shuffle.detectCorrupt" -> detectCorrupt.toString,
        "spark.shuffle.detectCorrupt.useExtraMemory" -> "false",
        "spark.shuffle.checksum.enabled" -> checksumEnabled.toString)
      val previous = settings.keys.map(key => key -> conf.getOption(key)).toMap
      settings.foreach { case (key, value) => conf.set(key, value) }
      try {
        if (numReaderThreads > 1) {
          RapidsShuffleInternalManagerBase.startThreadPoolIfNeeded(0, numReaderThreads)
        }

        val reduceId = 15
        val shuffleId = 22
        val numMaps = if (verifyQueuedBudget) 16 else if (verifyUnopenedBlocks) 8
          else if (forceInitialAdmissionFailure || cleanupReadFailure) 2 else 6
        val keyValuePairsPerMap = if (forceInitialAdmissionFailure) 1 else 10
        val streamsScheduled = new CountDownLatch(
          if (verifyUnboundedSubmission || verifyUnopenedBlocks) numMaps else 0)
        val batchDecoded = new CountDownLatch(1)
        val allowPublication = new CountDownLatch(1)
        val heldBatch = new AtomicBoolean(false)
        val lateBatchCloses = new AtomicInteger()
        // Empty frames model a GPU kudo shuffle, so its serializer reads them.
        val kudoMode = if (noBatchFrame) RapidsConf.ShuffleKudoMode.GPU
          else RapidsConf.ShuffleKudoMode.CPU
        val serializer = new GpuColumnarBatchSerializer(Map.empty.withDefaultValue(NoopMetric),
          Array.empty, kudoMode, noBatchFrame, false) {
          override def newInstance(): SerializerInstance = {
            val instance = super.newInstance()
            if (verifyUnboundedSubmission || verifyUnopenedBlocks || verifyLatePublication) {
              val observed = spy(instance)
              doAnswer(new org.mockito.stubbing.Answer[AnyRef] {
                override def answer(inv: org.mockito.invocation.InvocationOnMock): AnyRef = {
                  val stream = inv.callRealMethod().asInstanceOf[DeserializationStream]
                  streamsScheduled.countDown()
                  if (verifyLatePublication) {
                    val batches = spy(stream.asKeyValueIterator
                      .asInstanceOf[BaseSerializedTableIterator])
                    doAnswer(new org.mockito.stubbing.Answer[AnyRef] {
                      override def answer(next: org.mockito.invocation.InvocationOnMock): AnyRef = {
                        val batch = next.callRealMethod().asInstanceOf[(Int, ColumnarBatch)]
                        if (heldBatch.compareAndSet(false, true)) {
                          // Cache the next header before cancellation closes the input stream.
                          batches.peekNextBatchSize()
                          val observedBatch = spy(batch._2)
                          doAnswer(new org.mockito.stubbing.Answer[AnyRef] {
                            override def answer(close: org.mockito.invocation.InvocationOnMock)
                                : AnyRef = {
                              lateBatchCloses.incrementAndGet()
                              close.callRealMethod()
                            }
                          }).when(observedBatch).close()
                          batchDecoded.countDown()
                          // Model a decode that finishes despite Future.cancel(true).
                          var released = false
                          while (!released) {
                            try {
                              assert(allowPublication.await(30, TimeUnit.SECONDS))
                              released = true
                            } catch {
                              case _: InterruptedException =>
                            }
                          }
                          (batch._1, observedBatch)
                        } else batch
                      }
                    }).when(batches).next()
                    val observedStream = spy(stream)
                    doAnswer(new org.mockito.stubbing.Answer[AnyRef] {
                      override def answer(inv: org.mockito.invocation.InvocationOnMock)
                          : AnyRef = batches
                    }).when(observedStream).asKeyValueIterator
                    observedStream
                  } else stream
                }
              }).when(observed).deserializeStream(any(classOf[InputStream]))
              observed
            } else instance
          }
        }

        // Make a mock BlockManager that will return RecordingManagedByteBuffers of data, so that we
        // can ensure retain() and release() are properly called.
        val blockManager = mock(classOf[BlockManager])
        when(blockManager.hostLocalDirManager).thenReturn(None)
        var retryBuffers = Map.empty[String, ManagedBuffer]
        val networkFetches = new AtomicInteger()
        val diagnoses = new AtomicInteger()
        val blockStoreClient = mock(classOf[org.apache.spark.network.shuffle.BlockStoreClient],
          new org.mockito.stubbing.Answer[AnyRef] {
            override def answer(inv: org.mockito.invocation.InvocationOnMock): AnyRef = {
              if (inv.getMethod.getName == "fetchBlocks") {
                val ids = inv.getArgument[Array[String]](3)
                val listener = inv.getArgument[
                  org.apache.spark.network.shuffle.BlockFetchingListener](4)
                ids.foreach { id =>
                  networkFetches.incrementAndGet()
                  listener.onBlockFetchSuccess(id, retryBuffers(id))
                }
                null
              } else {
                if (inv.getMethod.getName == "diagnoseCorruption") {
                  diagnoses.incrementAndGet()
                  org.apache.spark.network.shuffle.checksum.Cause.CHECKSUM_VERIFY_PASS
                } else {
                  org.mockito.Mockito.RETURNS_DEFAULTS.answer(inv)
                }
              }
            }
          })
        when(blockManager.blockStoreClient).thenReturn(blockStoreClient)

        // Create a buffer with some randomly generated key-value pairs to use as the shuffle data
        // from each mappers (all mappers return the same shuffle data).
        val byteOutputStream = new ByteArrayOutputStream()
        val serializationStream = serializer.newInstance().serializeStream(byteOutputStream)
        (0 until keyValuePairsPerMap).foreach { i =>
          if (useNonEmptyBatches) {
            val hostColumn = new RapidsHostColumnVector(
              IntegerType, HostColumnVector.fromInts(i))
            withResource(new ColumnarBatch(Array(hostColumn), 1)) { batch =>
              serializationStream.writeKey(i)
              serializationStream.writeValue(batch)
            }
          } else if (noBatchFrame) {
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

        // Model small compressed blocks expanding into larger batches. Allow all fetched
        // reservations plus one decoded batch, but not two decoded batches, so these tests
        // still exercise worker-side admission failure rather than task-side backpressure.
        val readerLimit = if (forceInitialAdmissionFailure) {
          withResource(new DataInputStream(
              new ByteArrayInputStream(byteOutputStream.toByteArray))) { in =>
            new SerializedTableHeader(in).getDataLen + numMaps
          }
        } else maxBytesInFlight

        // With one batch per block, a pending block must have failed initial admission.
        // Hold the admitted worker at its first payload read until another worker has
        // returned a paused block. This forces the scheduling path without sleeps.
        val initialAdmissionFailed = new CountDownLatch(1)
        val codecsOpened = new AtomicInteger()
        val deferredWorkersFinished = new CountDownLatch(
          if (verifyUnopenedBlocks) numReaderThreads - 1 else 0)
        val releaseBarriers = new CountDownLatch(1)
        val firstPayloadRead = new CountDownLatch(1)
        val headerSize = if (forceInitialAdmissionFailure) {
          val bytes = byteOutputStream.toByteArray
          withResource(new DataInputStream(new ByteArrayInputStream(bytes))) { in =>
            assert(new SerializedTableHeader(in).wasInitialized)
            bytes.length - in.available()
          }
        } else {
          0
        }

        // Setup the mocked BlockManager to return RecordingManagedBuffers.
        val localBlockManagerId = BlockManagerId("test-client", "test-client", 1)
        when(blockManager.blockManagerId).thenReturn(localBlockManagerId)
        val fetchedStreams = new AtomicInteger()
        val twoStreamsFetched = new CountDownLatch(2)
        val buffers = (0 until numMaps).map { mapId =>
          // Create a ManagedBuffer with the shuffle data.
          val bytes = if (emptyFrameMapIds.contains(mapId)) {
            // Closing an unwritten ZstdOutputStream emits no frame in older zstd-jni versions.
            val compressed = com.github.luben.zstd.Zstd.compress(Array.empty[Byte])
            assert(compressed.nonEmpty, "Fetcher must receive a nonempty block")
            withResource(new com.github.luben.zstd.ZstdInputStream(
                new ByteArrayInputStream(compressed))) { in =>
              assert(in.read() == -1, "Frame must decompress to zero bytes")
            }
            compressed
          } else if (noBatchFrame) {
            com.github.luben.zstd.Zstd.compress(byteOutputStream.toByteArray)
          } else {
            byteOutputStream.toByteArray
          }
          val nioBuffer = new NioManagedBuffer(ByteBuffer.wrap(bytes))
          val managedBuffer = new RecordingManagedBuffer(nioBuffer, injectError) {
            override def size(): Long = {
              if (unreservedLastBlock && mapId == numMaps - 1) readerLimit
              else if (forceInitialAdmissionFailure) 1L
              else super.size()
            }
            override def createInputStream(): InputStream = {
              fetchedStreams.incrementAndGet()
              twoStreamsFetched.countDown()
              val raw = super.createInputStream()
              if (!forceInitialAdmissionFailure) {
                if (verifyUnboundedSubmission) {
                  new FilterInputStream(raw) {
                    override def read(b: Array[Byte], off: Int, len: Int): Int = {
                      assert(streamsScheduled.await(30, TimeUnit.SECONDS),
                        "Busy workers must not cap submissions at the reader-thread count")
                      super.read(b, off, len)
                    }
                  }
                } else raw
              } else {
                new InputStream {
                  private var position = 0
                  private def awaitAdmissionFailure(): Unit = {
                    assert(streamsScheduled.await(30, TimeUnit.SECONDS))
                    if (corruptResumedBlock && mapId == 1 && position == 0) {
                      assert(firstPayloadRead.await(30, TimeUnit.SECONDS))
                    }
                    if (position >= headerSize) {
                      if (corruptResumedBlock && mapId == 0) firstPayloadRead.countDown()
                      assert(initialAdmissionFailed.await(30, TimeUnit.SECONDS),
                        "Another worker did not fail initial byte admission")
                      if (verifyUnopenedBlocks && releaseBarriers.getCount > 0) {
                        try {
                          assert(deferredWorkersFinished.await(30, TimeUnit.SECONDS),
                            "Already-submitted workers did not defer their unopened blocks")
                          assert(codecsOpened.get() == 2,
                            "Admission failure must prevent the remaining codecs from opening")
                        } finally {
                          releaseBarriers.countDown()
                        }
                      }
                      if (corruptResumedBlock && mapId == 1) {
                        throw new IOException("corrupt resumed payload")
                      }
                    }
                  }
                  override def read(): Int = {
                    awaitAdmissionFailure()
                    val value = raw.read()
                    if (value >= 0) position += 1
                    value
                  }
                  override def read(b: Array[Byte], off: Int, len: Int): Int = {
                    awaitAdmissionFailure()
                    // Do not let BufferedInputStream prefetch payload while reading the header.
                    val allowed = if (position < headerSize) {
                      math.min(len, headerSize - position)
                    } else {
                      len
                    }
                    val count = raw.read(b, off, allowed)
                    if (count > 0) position += count
                    count
                  }
                  override def close(): Unit = raw.close()
                }
              }
            }
          }

          // Setup the blockManager mock so the buffer gets returned when the shuffle code tries to
          // fetch shuffle data.
          val shuffleBlockId = ShuffleBlockId(shuffleId, mapId, reduceId)
          when(blockManager.getLocalBlockData(meq(shuffleBlockId))).thenReturn(managedBuffer)
          managedBuffer
        }

        retryBuffers = buffers.zipWithIndex.map { case (buf, id) =>
          ShuffleBlockId(shuffleId, id, reduceId).toString -> buf
        }.toMap
        val codecAttempts = new java.util.concurrent.ConcurrentHashMap[BlockId, AtomicInteger]()

        // Make a mocked MapOutputTracker for the shuffle reader to use to determine what
        // shuffle data to read.
        val mapOutputTracker = mock(classOf[MapOutputTracker])
        when(mapOutputTracker.getMapSizesByExecutorId(
          shuffleId, 0, numMaps, reduceId, reduceId + 1)).thenReturn {
          // Use remote blocks for codec-opening retries; other cases use local buffers.
          val shuffleBlockIdsAndSizes = (0 until numMaps).map { mapId =>
            val shuffleBlockId = ShuffleBlockId(shuffleId, mapId, reduceId)
            (shuffleBlockId, byteOutputStream.size().toLong, mapId)
          }
          val address = if (codecOpenFailure) {
            BlockManagerId("remote-client", "remote-host", 2)
          } else {
            localBlockManagerId
          }
          Seq((address, shuffleBlockIdsAndSizes)).iterator
        }

        // Create a mocked shuffle handle to pass into HashShuffleReader.
        val limiterAcquireFailCount = new SQLMetric("sum", 0)
        val pendingBlockCount = new SQLMetric("sum", 0) {
          override def +=(value: Long): Unit = {
            super.+=(value)
            if (verifyUnopenedBlocks && initialAdmissionFailed.getCount > 0) {
              // All streams were submitted before the first header could be read. Barriers
              // behind those tasks prove every other worker has passed the deferred work.
              (1 until numReaderThreads).foreach { _ =>
                RapidsShuffleInternalManagerBase.queueReadTask(() => {
                  deferredWorkersFinished.countDown()
                  assert(releaseBarriers.await(30, TimeUnit.SECONDS))
                })
              }
            }
            initialAdmissionFailed.countDown()
          }
        }
        val shuffleHandle = {
          val dependency = mock(classOf[GpuShuffleDependency[Int, Int, Int]])
          when(dependency.serializer).thenReturn(serializer)
          when(dependency.aggregator).thenReturn(None)
          when(dependency.keyOrdering).thenReturn(None)
          new ShuffleHandleWithMetrics[Int, Int, Int](
            shuffleId,
            Map(GpuShuffleExchangeExecBase.METRIC_THREADED_READER_LIMITER_ACQUIRE_FAIL_COUNT ->
              limiterAcquireFailCount,
              GpuShuffleExchangeExecBase.METRIC_THREADED_READER_LIMITER_PENDING_BLOCK_COUNT ->
                pendingBlockCount),
            dependency)
        }

        val workerReading = new CountDownLatch(1)
        val codecClosed = new CountDownLatch(1)
        val serializerManager = new SerializerManager(
          serializer,
          new SparkConf()
            .set(config.SHUFFLE_COMPRESS,
              verifyUnopenedBlocks || corruptFirstHeader || cleanupReadFailure ||
                corruptResumedBlock || noBatchFrame)
            .set(config.SHUFFLE_SPILL_COMPRESS, false)) {
          override def wrapForCompression(blockId: BlockId, stream: InputStream): InputStream = {
            if (verifyUnopenedBlocks) {
              codecsOpened.incrementAndGet()
              new FilterInputStream(stream) {}
            } else if (noBatchFrame) {
              if (verifyLatePublication && blockId == ShuffleBlockId(shuffleId, 0, reduceId)) {
                assert(batchDecoded.await(30, TimeUnit.SECONDS))
              }
              new com.github.luben.zstd.ZstdInputStream(stream)
            } else if (cleanupReadFailure) {
              if (blockId == ShuffleBlockId(shuffleId, 1, reduceId)) {
                new FilterInputStream(stream) {
                  private def awaitClose(): Nothing = {
                    workerReading.countDown()
                    // Model a read that completes after close despite cancellation's interrupt.
                    val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30)
                    var closed = false
                    while (!closed && System.nanoTime() < deadline) {
                      try {
                        closed = codecClosed.await(deadline - System.nanoTime(),
                          TimeUnit.NANOSECONDS)
                      } catch {
                        case _: InterruptedException => // closure still determines the read error
                      }
                    }
                    assert(closed, "Cleanup never closed codec")
                    throw new IOException("stream closed by task cleanup")
                  }
                  override def read(): Int = awaitClose()
                  override def read(b: Array[Byte], off: Int, len: Int): Int = awaitClose()
                  override def close(): Unit = {
                    codecClosed.countDown()
                    super.close()
                  }
                }
              } else {
                new FilterInputStream(stream) {}
              }
            } else if (corruptResumedBlock) {
              new FilterInputStream(stream) {}
            } else if (codecOpenFailure) {
              codecAttempts.putIfAbsent(blockId, new AtomicInteger())
              val attempt = codecAttempts.get(blockId).incrementAndGet()
              if (!codecOpenRecovers || attempt == 1) {
                throw new IOException("corrupt codec opening")
              }
              new FilterInputStream(stream) {}
            } else if (corruptFirstHeader) {
              // Simulate a codec detecting corruption on the first header read. Use the
              // real fetcher's IOException-to-FetchFailedException conversion.
              new FilterInputStream(stream) {
                override def read(): Int = throw new IOException("corrupt first header")
                override def read(b: Array[Byte], off: Int, len: Int): Int =
                  throw new IOException("corrupt first header")
              }
            } else {
              super.wrapForCompression(blockId, stream)
            }
          }
        }

        // Initially leave only two workers free: one admits a batch and the other fails
        // admission. The remaining workers then pick up already-submitted unopened blocks.
        val blockersEntered = new CountDownLatch(
          if (verifyQueuedBudget) numReaderThreads else if (verifyUnopenedBlocks) 2 else 0)
        val releaseBusyWorkers = new CountDownLatch(1)
        val blockers = if (verifyUnopenedBlocks || verifyQueuedBudget) {
          (0 until blockersEntered.getCount.toInt).map { _ =>
            RapidsShuffleInternalManagerBase.queueReadTask(() => {
              blockersEntered.countDown()
              val release = if (verifyQueuedBudget) releaseBusyWorkers else initialAdmissionFailed
              assert(release.await(30, TimeUnit.SECONDS))
            })
          }
        } else Seq.empty
        assert(blockersEntered.await(30, TimeUnit.SECONDS))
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
          readerLimit,
          serializerManager,
          blockManager,
          mapOutputTracker = mapOutputTracker,
          numReaderThreads = numReaderThreads)

        if (verifyQueuedBudget) {
          val consumer = Executors.newSingleThreadExecutor()
          val read = consumer.submit(new Callable[Int] {
            override def call(): Int = shuffleReader.read().map { entry =>
              withResource(entry.asInstanceOf[Product2[Any, Any]]._2
                  .asInstanceOf[ColumnarBatch]) { _ => 1 }
            }.sum
          })
          try {
            assert(twoStreamsFetched.await(30, TimeUnit.SECONDS))
            intercept[TimeoutException](read.get(1, TimeUnit.SECONDS))
            assert(fetchedStreams.get() == 2,
              "Only the admitted block and one non-fitting block may be opened")
            releaseBusyWorkers.countDown()
            assert(read.get(30, TimeUnit.SECONDS) == keyValuePairsPerMap * numMaps)
          } finally {
            releaseBusyWorkers.countDown()
            consumer.shutdownNow()
            taskContext.markTaskCompleted(None)
          }
        } else if (noBatchFrame) {
          try {
            failAfter(Span(10, Seconds)) {
              val error = intercept[IllegalStateException] {
                shuffleReader.read().foreach { entry =>
                  entry.asInstanceOf[Product2[Any, Any]]._2.asInstanceOf[ColumnarBatch].close()
                }
              }
              assert(error.getMessage.contains("is not empty but holds no batch"))
              assert(error.getMessage.contains(s"shuffle_${shuffleId}_"))
              // The failed block must release its buffer before task-completion cleanup.
              val failedBlockReleases = emptyFrameMapIds.toSeq
                .filter(id => error.getMessage.contains(
                  ShuffleBlockId(shuffleId, id, reduceId).name))
                .map(buffers(_).callsToRelease)
              assert(failedBlockReleases === Seq(1), error.getMessage)
            }(ThreadSignaler)
          } finally {
            try {
              taskContext.markTaskCompleted(None)
            } catch {
              case completion: TaskCompletionListenerException =>
                assert(completion.getMessage.contains("is not empty but holds no batch"))
            } finally {
              allowPublication.countDown()
            }
          }
          if (verifyLatePublication) {
            val entered = new CountDownLatch(numReaderThreads)
            val release = new CountDownLatch(1)
            val barriers = (0 until numReaderThreads).map { _ =>
              RapidsShuffleInternalManagerBase.queueReadTask(() => {
                entered.countDown()
                assert(release.await(30, TimeUnit.SECONDS))
              })
            }
            try {
              assert(entered.await(30, TimeUnit.SECONDS))
              assert(lateBatchCloses.get() == 1, "Late batch must be closed exactly once")
            } finally {
              release.countDown()
              barriers.foreach(_.get(30, TimeUnit.SECONDS))
            }
          }
        } else if (cleanupReadFailure) {
          val previousContext = TaskContext.get()
          TaskContext.setTaskContext(taskContext)
          try {
            val iter = shuffleReader.read()
            val first = iter.next()
            first.asInstanceOf[Product2[Any, Any]]._2.asInstanceOf[ColumnarBatch].close()
            assert(workerReading.await(30, TimeUnit.SECONDS), "Second worker never started")
            assert(taskContext.fetchFailed.isEmpty)
            val originalFailure = new IllegalStateException("unrelated downstream failure")
            try {
              taskContext.markTaskCompleted(Some(originalFailure))
            } catch {
              case _: TaskCompletionListenerException => // cleanup may surface the worker error
            }
            // Occupy every reader thread to establish that earlier reads have unwound,
            // even when cancellation marked their futures done before the workers exited.
            val barriersEntered = new CountDownLatch(numReaderThreads)
            val releaseBarriers = new CountDownLatch(1)
            val barriers = (0 until numReaderThreads).map { _ =>
              RapidsShuffleInternalManagerBase.queueReadTask(() => {
                barriersEntered.countDown()
                assert(releaseBarriers.await(30, TimeUnit.SECONDS))
              })
            }
            try {
              assert(barriersEntered.await(30, TimeUnit.SECONDS), "Readers did not finish cleanup")
              assert(taskContext.fetchFailed.isEmpty,
                "A cleanup-induced read failure must not register as the task's fetch failure")
            } finally {
              releaseBarriers.countDown()
              barriers.foreach(_.get(30, TimeUnit.SECONDS))
            }
          } finally {
            codecClosed.countDown()
            TaskContext.setTaskContext(previousContext)
          }
        } else if (injectError || (corruptFirstHeader && !codecOpenRecovers) ||
            corruptResumedBlock) {
          var e: Throwable = null
          val failure = intercept[Exception] {
            try {
              shuffleReader.read().foreach { entry =>
                entry.asInstanceOf[Product2[Any, Any]]._2.asInstanceOf[ColumnarBatch].close()
              }
            } catch {
              case t: Throwable =>
                e = t
                throw t
            }
          }
          if (corruptFirstHeader || corruptResumedBlock) {
            assert(failure.isInstanceOf[FetchFailedException])
            assert(taskContext.fetchFailed.isDefined,
              "Worker header failure must be registered on the owning task context")
            val expected = if (codecOpenFailure) "corrupt codec opening"
              else if (corruptResumedBlock) "corrupt resumed payload"
              else "corrupt first header"
            assert(taskContext.fetchFailed.get.getCause.getMessage == expected)
          } else {
            assert(failure.isInstanceOf[InjectedShuffleErrorInTests])
          }
          try {
            taskContext.markTaskCompleted(Some(e))
          } catch {
            // Multiple workers can now fail their header reads. Completion may report
            // another injected failure while closing the remaining futures.
            case completion: TaskCompletionListenerException if numReaderThreads > 1 =>
              assert(completion.getMessage.contains(failure.getClass.getName) ||
                (codecOpenFailure && completion.getMessage.contains("corrupt codec opening")))
          }
        } else if (verifyFinalExhaustion) {
          val iter = shuffleReader.read()
          var count = 0
          try {
            while (iter.hasNext) {
              assert(iter.hasNext, "Repeated hasNext must not consume the queued batch")
              val batch = iter.next().asInstanceOf[Product2[Any, Any]]._2
                .asInstanceOf[ColumnarBatch]
              withResource(batch) { _ =>
                count += 1
              }
            }
            assert(count == numMaps)
            // hasNext settles worker results internally, but exhaustion must remain stable
            // across repeated calls without blocking or scheduling more work.
            assert(!iter.hasNext)
            assert(!iter.hasNext)
            intercept[NoSuchElementException](iter.next())
          } finally {
            taskContext.markTaskCompleted(None)
          }
        } else {
          val iter = shuffleReader.read()
          val first = iter.next()
          val second = iter.next()
          val fetchedAfterSecond = fetchedStreams.get()
          val results = (Iterator(first, second) ++ iter).toArray
          try {
            assert(results.length === keyValuePairsPerMap * numMaps)
            if (verifyUnboundedSubmission) {
              assert(fetchedAfterSecond == numMaps)
              assert(numMaps > numReaderThreads)
            }
          } finally {
            results.foreach { result =>
              result.asInstanceOf[Product2[Any, Any]]._2 match {
                case batch: ColumnarBatch => batch.close()
                case _ =>
              }
            }
          }
          taskContext.markTaskCompleted(None)
          blockers.foreach(_.get(30, TimeUnit.SECONDS))
          if (verifyUnopenedBlocks) {
            assert(codecsOpened.get() == numMaps,
              "All deferred blocks must eventually resume and open exactly once")
          }
        }

        if (codecOpenFailure) {
          assert(codecAttempts.values().toArray.exists(
            _.asInstanceOf[AtomicInteger].get() == 2),
            "Codec opening failure must trigger a second opening attempt")
          assert(codecAttempts.values().toArray.forall(
            _.asInstanceOf[AtomicInteger].get() <= 2), "At most one refetch per block")
          if (checksumEnabled && !codecOpenRecovers) {
            assert(diagnoses.get() > 0, "Second corrupt copy must run checksum diagnosis")
          }
          if (codecOpenRecovers) {
            assert(networkFetches.get() == 2 * numMaps)
            assert(taskContext.fetchFailed.isEmpty)
          }
        }

        // Calling .length above will have exhausted the iterator; make sure that exhausting the
        // iterator caused retain and release to be called on each buffer.
        buffers.foreach { buffer =>
          if (codecOpenFailure) {
            assert(buffer.callsToRetain >= 1 && buffer.callsToRetain <= 2)
            assert(buffer.callsToRelease == buffer.callsToRetain)
          } else {
            assert(buffer.callsToRetain === 1)
            assert(buffer.callsToRelease === 1)
          }
        }
        if (forceInitialAdmissionFailure) {
          assert(pendingBlockCount.value > 0,
            "Expected a worker to return a paused block without publishing its first batch")
        }
        if (useNonEmptyBatches) {
          assert(limiterAcquireFailCount.value > 0,
            "Expected a BlockState to pause when the limiter rejected its next batch")
        }
      } finally {
        previous.foreach {
          case (key, Some(value)) => conf.set(key, value)
          case (key, None) => conf.remove(key)
        }
      }
    })
  }

  test("resumed block corruption registers the task fetch failure") {
    failAfter(Span(60, Seconds)) {
      runShuffleRead(numReaderThreads = 2, maxBytesInFlight = 1,
        useNonEmptyBatches = true, forceInitialAdmissionFailure = true,
        corruptResumedBlock = true)
    }(ThreadSignaler)
  }

  test("cleanup read failure does not register as a task fetch failure") {
    failAfter(Span(60, Seconds)) {
      runShuffleRead(numReaderThreads = 2, cleanupReadFailure = true)
    }(ThreadSignaler)
  }

  test("busy reader threads do not cap block submissions") {
    runShuffleRead(numReaderThreads = 2, verifyUnboundedSubmission = true)
  }

  test("busy reader threads retain only byte-admitted blocks and one pending block") {
    RapidsShuffleInternalManagerBase.stopThreadPool()
    try {
      runShuffleRead(numReaderThreads = 2, maxBytesInFlight = 1, verifyQueuedBudget = true)
    } finally {
      RapidsShuffleInternalManagerBase.stopThreadPool()
    }
  }

  test("queued reservations transition atomically to decoded batches") {
    val limiter = new BytesInFlightLimiter(1000)
    assert(limiter.acquireFetched(50))
    assert(limiter.replace(50, 200))
    assert(limiter.getBytesInFlight == 200)
    assert(limiter.acquireFetched(750))
    assert(!limiter.replace(750, 900))
    assert(limiter.getBytesInFlight == 950) // Failed admission retains the fetched reservation.
    assert(limiter.replace(750, 20))
    assert(limiter.getBytesInFlight == 220)
    limiter.release(200)
    limiter.release(20)
    assert(limiter.getBytesInFlight == 0)
  }

  test("one decoded batch makes progress while queued blocks retain their reservations") {
    val limiter = new BytesInFlightLimiter(1000)
    assert(limiter.acquireFetched(500))
    assert(limiter.acquireFetched(500))
    assert(limiter.replace(500, 2000)) // No decoded work: allow one oversized batch.
    assert(limiter.getBytesInFlight == 2500)
    assert(!limiter.replace(500, 2000)) // The other worker cannot claim the exception too.
    assert(limiter.getBytesInFlight == 2500)
    limiter.release(2000)
    assert(limiter.replace(500, 2000))
    limiter.release(2000)
    assert(limiter.getBytesInFlight == 0)
  }

  test("closing a paused block releases its retained fetched reservation") {
    val limiter = new BytesInFlightLimiter(1000)
    assert(limiter.acquire(900))
    assert(limiter.acquireFetched(50))
    assert(!limiter.replace(50, 200))
    assert(limiter.getBytesInFlight == 950)
    limiter.releaseFetched(50)
    assert(limiter.getBytesInFlight == 900)
    limiter.release(900)
    assert(limiter.getBytesInFlight == 0)
  }

  test("concurrent workers cannot both claim the over-budget progress exception") {
    val workers = Executors.newFixedThreadPool(2)
    try {
      (0 until 20).foreach { _ =>
        val limiter = new BytesInFlightLimiter(1000)
        assert(limiter.acquireFetched(500))
        assert(limiter.acquireFetched(500))
        val ready = new CountDownLatch(2)
        val start = new CountDownLatch(1)
        val attempts = (0 until 2).map { _ =>
          workers.submit(new Callable[Boolean] {
            override def call(): Boolean = {
              ready.countDown()
              assert(start.await(10, TimeUnit.SECONDS))
              limiter.replace(500, 2000)
            }
          })
        }
        assert(ready.await(10, TimeUnit.SECONDS))
        start.countDown()
        assert(attempts.map(_.get(10, TimeUnit.SECONDS)).count(identity) == 1)
        assert(limiter.getBytesInFlight == 2500)
        limiter.release(2000)
        limiter.releaseFetched(500)
        assert(limiter.getBytesInFlight == 0)
      }
    } finally {
      workers.shutdownNow()
    }
  }

  Seq(false, true).foreach { unreservedLastBlock =>
    test(s"queued workers defer codecs and resume - unreservedLastBlock=$unreservedLastBlock") {
      RapidsShuffleInternalManagerBase.stopThreadPool()
      try {
        failAfter(Span(60, Seconds)) {
          // The last fetched block can be waiting for quota ahead of deferred, reserved blocks.
          // Those reserved blocks must still resume instead of deadlocking behind it.
          runShuffleRead(numReaderThreads = 4, maxBytesInFlight = 1,
            useNonEmptyBatches = true, forceInitialAdmissionFailure = true,
            verifyUnopenedBlocks = true, unreservedLastBlock = unreservedLastBlock)
        }(ThreadSignaler)
      } finally {
        RapidsShuffleInternalManagerBase.stopThreadPool()
      }
    }
  }

  test("deferred codec-opening corruption fails after one refetch") {
    failAfter(Span(30, Seconds)) {
      runShuffleRead(numReaderThreads = 2, corruptFirstHeader = true, codecOpenFailure = true)
    }(ThreadSignaler)
  }

  test("deferred codec-opening corruption recovers on refetch") {
    failAfter(Span(30, Seconds)) {
      runShuffleRead(numReaderThreads = 2, corruptFirstHeader = true,
        codecOpenFailure = true, codecOpenRecovers = true)
    }(ThreadSignaler)
  }

  test("codec-opening failures retry even with read corruption detection disabled") {
    failAfter(Span(30, Seconds)) {
      runShuffleRead(numReaderThreads = 2, corruptFirstHeader = true,
        codecOpenFailure = true, detectCorrupt = false)
    }(ThreadSignaler)
  }

  test("second codec-opening failure retains checksum diagnosis") {
    failAfter(Span(30, Seconds)) {
      runShuffleRead(numReaderThreads = 2, corruptFirstHeader = true,
        codecOpenFailure = true, checksumEnabled = true)
    }(ThreadSignaler)
  }

  test("single-reader codec-opening corruption recovers on refetch") {
    failAfter(Span(30, Seconds)) {
      runShuffleRead(numReaderThreads = 1, corruptFirstHeader = true,
        codecOpenFailure = true, codecOpenRecovers = true)
    }(ThreadSignaler)
  }

  test("worker first-header corruption registers the task fetch failure") {
    runShuffleRead(numReaderThreads = 2, corruptFirstHeader = true)
  }

  test("reader resumes a block whose worker failed initial byte admission") {
    // Interrupt the consumer if it incorrectly waits on an empty output queue.
    failAfter(Span(60, Seconds)) {
      runShuffleRead(numReaderThreads = 2, maxBytesInFlight = 1,
        useNonEmptyBatches = true, forceInitialAdmissionFailure = true)
    }(ThreadSignaler)
  }

  test("reader exhausts after a resumed worker publishes before its future is collected") {
    RapidsShuffleInternalManagerBase.startThreadPoolIfNeeded(0, 2)
    val poolField = RapidsShuffleInternalManagerBase.getClass.getDeclaredField("readerPool")
    poolField.setAccessible(true)
    val pool = poolField.get(RapidsShuffleInternalManagerBase).asInstanceOf[ExecutorService]
    val observedPool = spy(pool)
    val submissions = new AtomicInteger()
    doAnswer(new org.mockito.stubbing.Answer[AnyRef] {
      override def answer(inv: org.mockito.invocation.InvocationOnMock): AnyRef = {
        val submission = submissions.incrementAndGet()
        val future = inv.callRealMethod().asInstanceOf[Future[AnyRef]]
        if (submission > 2) {
          // The initial workers force one admission failure. Finish the resumed worker before
          // submit returns, so its batch is queued while its future still needs to be collected.
          future.get(10, TimeUnit.SECONDS)
        }
        future
      }
    }).when(observedPool).submit(any(classOf[Callable[AnyRef]]))
    poolField.set(RapidsShuffleInternalManagerBase, observedPool)
    try {
      failAfter(Span(10, Seconds)) {
        runShuffleRead(numReaderThreads = 2, maxBytesInFlight = 1,
          useNonEmptyBatches = true, forceInitialAdmissionFailure = true,
          verifyFinalExhaustion = true)
      }(ThreadSignaler)
      assert(submissions.get() > 2, "The paused block must have been resubmitted")
    } finally {
      poolField.set(RapidsShuffleInternalManagerBase, pool)
    }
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
      runShuffleRead(numReaderThreads, emptyFrameMapIds = Set(0),
        verifyLatePublication = numReaderThreads > 1)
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
}
