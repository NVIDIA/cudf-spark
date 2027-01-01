/*
 * Copyright (c) 2026-2027, NVIDIA CORPORATION.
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

package org.apache.spark.shuffle.sort.io

import java.io.File
import java.nio.ByteBuffer
import java.nio.file.Files
import java.util.Arrays
import java.util.concurrent.{CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicReference}

import ai.rapids.cudf.{PageableMemoryPool, PinnedMemoryPool, RawHostMemoryBufferAllocator}
import com.nvidia.spark.rapids.{HostAlloc, RapidsConf, ShimLoader}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.spill.SpillFramework
import org.mockito.ArgumentMatchers.{any, anyInt, anyLong, eq => meq}
import org.mockito.Mockito.{doAnswer, mockStatic, never, verify, when}
import org.mockito.invocation.InvocationOnMock
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.{HashPartitioner, SparkConf, SparkContext}
import org.apache.spark.shuffle.IndexShuffleBlockResolver

class RapidsLocalDiskShuffleMapOutputWriterSuite extends AnyFunSuite with MockitoSugar {
  test("channel writes report partition bytes before the partial file is finished") {
    val directory = Files.createTempDirectory("shuffle-channel-lengths-").toFile
    val blockResolver = mock[IndexShuffleBlockResolver]
    when(blockResolver.getDataFile(1, 2L)).thenReturn(new File(directory, "shuffle.data"))
    val writer = new RapidsLocalDiskShuffleMapOutputWriter(
      1, 2L, 2, blockResolver, new SparkConf(false))
    writer.setForceFileOnlyMode()

    try {
      val firstPartition = writer.getPartitionWriter(0)
      val channelWrapper = firstPartition.openChannelWrapper().get()
      val channel = channelWrapper.channel()
      assert(channel.write(ByteBuffer.wrap(Array[Byte](1, 2, 3))) == 3)
      assert(channelWrapper.channel().write(ByteBuffer.wrap(Array[Byte](4, 5))) == 2)
      assert(firstPartition.getNumBytesWritten == 5)
      channel.close()
      channelWrapper.close()
      assert(writer.getPartitionLengths().sameElements(Array[Long](5, 0)))

      val secondPartition = writer.getPartitionWriter(1)
      val secondChannelWrapper = secondPartition.openChannelWrapper().get()
      val secondChannel = secondChannelWrapper.channel()
      assert(secondChannel.write(ByteBuffer.wrap(Array[Byte](6, 7))) == 2)
      assert(secondPartition.getNumBytesWritten == 2)
      secondChannel.close()
      secondChannelWrapper.close()
      assert(writer.getPartitionLengths().sameElements(Array[Long](5, 2)))

      writer.finishWritePhase()
      assert(writer.getPartialFileHandle().get.getTotalBytesWritten == 7)
    } finally {
      writer.abort(null)
      directory.delete()
    }
  }

  test("transfer-to shuffle retains records with RAPIDS local disk IO") {
    val conf = new SparkConf(false)
      .setMaster("local[2]")
      .setAppName("RapidsLocalDiskShuffleMapOutputWriterSuite")
      .set("spark.shuffle.manager", ShimLoader.getRapidsShuffleManagerClass)
      .set("spark.shuffle.sort.io.plugin.class", classOf[RapidsLocalDiskShuffleDataIO].getName)
      .set("spark.file.transferTo", "true")
      .set("spark.ui.enabled", "false")
    val sparkContext = new SparkContext(conf)

    try {
      val shuffled = sparkContext.parallelize(0 until 1000, 4)
        .map(value => (value % 2, value))
        .partitionBy(new HashPartitioner(2))
      assert(shuffled.count() == 1000)
    } finally {
      sparkContext.stop()
    }
  }

  test("stream, channel, and partition writer operations after abort throw IllegalStateException") {
    val directory = Files.createTempDirectory("shuffle-abort-guard-").toFile
    val blockResolver = mock[IndexShuffleBlockResolver]
    when(blockResolver.getDataFile(1, 3L)).thenReturn(new File(directory, "shuffle.data"))
    val writer = new RapidsLocalDiskShuffleMapOutputWriter(
      1, 3L, 2, blockResolver, new SparkConf(false))
    writer.setForceFileOnlyMode()

    try {
      val firstPartition = writer.getPartitionWriter(0)
      val stream = firstPartition.openStream()
      val channelWrapper = firstPartition.openChannelWrapper().get()
      val channel = channelWrapper.channel()

      writer.abort(null)

      assertThrows[IllegalStateException] {
        stream.write(1)
      }
      assertThrows[IllegalStateException] {
        stream.write(Array[Byte](1, 2, 3), 0, 3)
      }
      assertThrows[IllegalStateException] {
        channel.write(ByteBuffer.wrap(Array[Byte](4, 5)))
      }
      assertThrows[IllegalStateException] {
        writer.getPartitionWriter(1)
      }
    } finally {
      writer.abort(null)
      directory.delete()
    }
  }

  test("commitAllPartitions after abort fails without publishing shuffle index") {
    val directory = Files.createTempDirectory("shuffle-abort-commit-").toFile
    val blockResolver = mock[IndexShuffleBlockResolver]
    when(blockResolver.getDataFile(1, 4L)).thenReturn(new File(directory, "shuffle.data"))
    val writer = new RapidsLocalDiskShuffleMapOutputWriter(
      1, 4L, 2, blockResolver, new SparkConf(false))
    writer.setForceFileOnlyMode()

    try {
      val partWriter = writer.getPartitionWriter(0)
      val stream = partWriter.openStream()
      stream.write(Array[Byte](1, 2, 3, 4), 0, 4)
      stream.close()

      writer.abort(null)

      assertThrows[IllegalStateException] {
        writer.commitAllPartitions(Array.emptyLongArray)
      }
      verify(blockResolver, never()).writeMetadataFileAndCommit(
        anyInt(), anyLong(), any[Array[Long]](), any[Array[Long]](), any[File]())
    } finally {
      writer.abort(null)
      directory.delete()
    }
  }

  test("commitAllPartitions commits legitimate empty output when not aborted") {
    val directory = Files.createTempDirectory("shuffle-empty-commit-").toFile
    val blockResolver = mock[IndexShuffleBlockResolver]
    when(blockResolver.getDataFile(1, 5L)).thenReturn(new File(directory, "shuffle.data"))
    val writer = new RapidsLocalDiskShuffleMapOutputWriter(
      1, 5L, 2, blockResolver, new SparkConf(false).set("spark.shuffle.sync", "true"))

    try {
      val msg = writer.commitAllPartitions(Array.emptyLongArray)
      assert(msg.getPartitionLengths.sameElements(Array[Long](0L, 0L)))
      verify(blockResolver).writeMetadataFileAndCommit(
        meq(1), meq(5L), any[Array[Long]](), any[Array[Long]](), meq(null.asInstanceOf[File]))
    } finally {
      writer.abort(null)
      directory.delete()
    }
  }

  test("abort() waits for an in-flight commitAllPartitions() without deleting temp data") {
    val directory = Files.createTempDirectory("shuffle-commit-before-abort-").toFile
    val blockResolver = mock[IndexShuffleBlockResolver]
    when(blockResolver.getDataFile(1, 6L)).thenReturn(new File(directory, "shuffle.data"))

    val payload = Array[Byte](11, 22, 33, 44)
    val insideResolver = new CountDownLatch(1)
    val releaseResolver = new CountDownLatch(1)
    val observedBytes = new AtomicReference[Array[Byte]](null)
    val commitError = new AtomicReference[Throwable](null)
    val abortError = new AtomicReference[Throwable](null)
    val abortFinished = new AtomicBoolean(false)

    doAnswer((invocation: InvocationOnMock) => {
      val dataTmp = invocation.getArgument[File](4)
      insideResolver.countDown()
      assert(releaseResolver.await(5, TimeUnit.SECONDS))
      observedBytes.set(Files.readAllBytes(dataTmp.toPath))
      null
    }).when(blockResolver).writeMetadataFileAndCommit(
      anyInt(), anyLong(), any[Array[Long]](), any[Array[Long]](), any[File]())

    val writer = new RapidsLocalDiskShuffleMapOutputWriter(
      1, 6L, 2, blockResolver, new SparkConf(false))
    writer.setForceFileOnlyMode()

    val partWriter = writer.getPartitionWriter(0)
    val stream = partWriter.openStream()
    stream.write(payload, 0, payload.length)
    stream.close()

    val commitThread = new Thread(() => {
      try {
        writer.commitAllPartitions(Array.emptyLongArray)
      } catch {
        case t: Throwable => commitError.set(t)
      }
    }, "disk-commit-wins-committer")
    commitThread.setDaemon(true)
    val abortThread = new Thread(() => {
      try {
        writer.abort(null)
      } catch {
        case t: Throwable => abortError.set(t)
      } finally {
        abortFinished.set(true)
      }
    }, "disk-commit-wins-aborter")
    abortThread.setDaemon(true)

    try {
      commitThread.start()
      assert(insideResolver.await(5, TimeUnit.SECONDS),
        "commit thread did not enter writeMetadataFileAndCommit")

      abortThread.start()
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      while (abortThread.getState != Thread.State.WAITING && System.nanoTime() < deadline) {
        Thread.`yield`()
      }
      assert(abortThread.getState == Thread.State.WAITING,
        s"abort() should wait while commitAllPartitions() is active, state=${abortThread.getState}")
      assert(!abortFinished.get(), "abort() must not finish while commit is in resolver")
    } finally {
      releaseResolver.countDown()
      commitThread.join(5000)
      abortThread.join(5000)
      if (!commitThread.isAlive && !abortThread.isAlive) {
        writer.abort(null)
        Option(directory.listFiles()).foreach(_.foreach(_.delete()))
        directory.delete()
      }
    }

    assert(!commitThread.isAlive, "commit thread did not finish")
    assert(!abortThread.isAlive, "abort thread did not finish")
    assert(commitError.get() == null, s"commit failed: ${commitError.get()}")
    assert(abortError.get() == null, s"abort failed: ${abortError.get()}")
    assert(Arrays.equals(observedBytes.get(), payload),
      "temp data file was modified or deleted before resolver completed")
  }

  private def bufferingConf(enabled: Boolean = true): SparkConf = {
    val conf = new SparkConf(false)
      .set(RapidsConf.PARTIAL_FILE_BUFFER_INITIAL_SIZE.key, "64")
      .set(RapidsConf.PARTIAL_FILE_BUFFER_MAX_SIZE.key, "256")
    if (enabled) conf.set(RapidsConf.OFF_HEAP_LIMIT_ENABLED.key, "true")
    conf
  }

  private def withWriter(conf: SparkConf, rawBudget: Long, pinnedBudget: Long = 0L)(
      body: (RapidsLocalDiskShuffleMapOutputWriter, IndexShuffleBlockResolver) => Unit): Unit = {
    val directory = Files.createTempDirectory("shuffle-admission-").toFile
    val resolver = mock[IndexShuffleBlockResolver]
    when(resolver.getDataFile(1, 2L)).thenReturn(new File(directory, "shuffle.data"))
    val initialize = !SpillFramework.isInitialized
    try {
      if (initialize) SpillFramework.initialize(new RapidsConf(conf))
      // Capture deterministic limits without shutting down JVM-wide native pools.
      withResource(mockStatic(classOf[PageableMemoryPool])) { _ =>
        withResource(mockStatic(classOf[PinnedMemoryPool], (invocation: InvocationOnMock) => {
          if (invocation.getMethod.getName == "getTotalPoolSizeBytes") Long.box(pinnedBudget)
          else invocation.callRealMethod()
        })) { _ => HostAlloc.initialize(rawBudget) }
      }
      val writer = new RapidsLocalDiskShuffleMapOutputWriter(1, 2L, 2, resolver, conf)
      try body(writer, resolver) finally writer.abort(null)
    } finally {
      try {
        if (initialize) SpillFramework.shutdown()
      } finally {
        HostAlloc.initialize(-1)
        directory.delete()
      }
    }
  }

  private def assertCommittedBytes(
      writer: RapidsLocalDiskShuffleMapOutputWriter,
      resolver: IndexShuffleBlockResolver,
      fileOnly: Boolean): Unit = {
    val payload = Array[Byte](1, 3, 5, 7)
    val observed = new AtomicReference[Array[Byte]]()
    doAnswer((invocation: InvocationOnMock) => {
      observed.set(Files.readAllBytes(invocation.getArgument[File](4).toPath))
      null
    }).when(resolver).writeMetadataFileAndCommit(
      anyInt(), anyLong(), any[Array[Long]](), any[Array[Long]](), any[File]())
    withResource(writer.getPartitionWriter(0).openStream())(_.write(payload))
    val handle = writer.getPartialFileHandle().get
    assert(handle.isFileOnly == fileOnly && !handle.isSpilled)
    val result = writer.commitAllPartitions(Array.emptyLongArray)
    assert(result.getPartitionLengths.sameElements(Array[Long](4, 0)))
    assert(Arrays.equals(observed.get(), payload))
  }

  test("partial-file buffering requires an enabled finite budget and room for the allocation") {
    val synced = bufferingConf(enabled = false).set("spark.shuffle.sync", "true")
    val tooSmall = bufferingConf().set(RapidsConf.PARTIAL_FILE_BUFFER_MAX_SIZE.key, "32")
    for ((label, conf, budget, forced, fileOnly) <- Seq(
        ("disabled with shuffle sync", synced, 1024L, false, true),
        ("unlimited", bufferingConf(), -1L, false, true),
        ("eligible", bufferingConf(), 1024L, false, false),
        ("forced", bufferingConf(), 1024L, true, true),
        ("initial allocation reaches the threshold", bufferingConf(), 128L, false, true),
        ("initial allocation exceeds the configured maximum", tooSmall, 1024L, false, true))) {
      withClue(s"$label: ") {
        withWriter(conf, budget) { (writer, resolver) =>
          if (forced) writer.setForceFileOnlyMode()
          assertCommittedBytes(writer, resolver, fileOnly)
          assert(HostAlloc.getUsageRatio() == 0.0)
        }
      }
    }
  }

  test("initial allocation denied by the non-pinned arena falls back to file-only") {
    withWriter(bufferingConf(), rawBudget = 64, pinnedBudget = 1024) { (writer, resolver) =>
      withResource(HostAlloc.alloc(32, preferPinned = false)) { _ =>
        assertCommittedBytes(writer, resolver, fileOnly = true)
      }
    }
  }

  test("raw allocation refusal falls back and unexpected failures propagate, both without leaks") {
    val refusal = new OutOfMemoryError("injected raw allocation refusal")
    val unexpected = new IllegalStateException("injected allocator failure")
    for (failure <- Seq(refusal, unexpected)) {
      withWriter(bufferingConf(), rawBudget = 1024) { (writer, resolver) =>
        withResource(mockStatic(classOf[RawHostMemoryBufferAllocator],
            (invocation: InvocationOnMock) => {
          if (invocation.getMethod.getName == "allocateRaw") {
            if (failure eq refusal) null else throw failure
          } else {
            invocation.callRealMethod()
          }
        })) { _ =>
          if (failure eq refusal) assertCommittedBytes(writer, resolver, fileOnly = true)
          else assert(intercept[IllegalStateException](writer.getPartitionWriter(0)) eq unexpected)
          assert(HostAlloc.getUsageRatio() == 0.0)
        }
        withResource(HostAlloc.alloc(1024, preferPinned = false)) { buffer =>
          assert(buffer.getLength == 1024L)
        }
      }
    }
  }
}
