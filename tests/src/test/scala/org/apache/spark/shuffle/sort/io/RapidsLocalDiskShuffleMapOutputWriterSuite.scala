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

package org.apache.spark.shuffle.sort.io

import java.io.File
import java.nio.ByteBuffer
import java.nio.file.Files
import java.util.Arrays
import java.util.concurrent.{CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicReference}

import com.nvidia.spark.rapids.ShimLoader
import com.nvidia.spark.rapids.spill.{ClosedPartialFileHandleException, SpillablePartialFileHandle}
import org.mockito.ArgumentMatchers.{any, anyInt, anyLong, eq => meq}
import org.mockito.Mockito.{doAnswer, never, verify, when}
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

  test("abort() does not unlink a leased temp file before lazy open") {
    val directory = Files.createTempDirectory("shuffle-aborted-leased-").toFile
    val blockResolver = mock[IndexShuffleBlockResolver]
    when(blockResolver.getDataFile(1, 7L)).thenReturn(new File(directory, "shuffle.data"))
    val writer = new RapidsLocalDiskShuffleMapOutputWriter(
      1, 7L, 2, blockResolver, new SparkConf(false))
    writer.setForceFileOnlyMode()
    val payload = Array[Byte](9, 8, 7, 6, 5)
    var handle: SpillablePartialFileHandle = null
    var lease: AutoCloseable = null

    try {
      val partWriter = writer.getPartitionWriter(0)
      val stream = partWriter.openStream()
      stream.write(payload, 0, payload.length)
      stream.close()
      writer.finishWritePhase()
      handle = writer.getPartialFileHandle.get
      val tempFiles = Option(directory.listFiles()).getOrElse(Array.empty)
      assert(tempFiles.length == 1,
        s"expected one temporary shuffle file, found ${tempFiles.mkString(", ")}")
      val tempFile = tempFiles.head
      assert(tempFile.length() == payload.length.toLong)

      // The handle has not opened its read stream or channel yet. Hold a lease like an
      // in-progress shuffle merge would, so abort() must defer deletion and physical close.
      lease = SpillablePartialFileHandle.acquireReadLeases(Seq(handle))
      writer.abort(null)

      assert(tempFile.exists(), "abort() deleted a temp file still leased for reading")
      val readBack = new Array[Byte](payload.length)
      assert(handle.readAt(0, readBack, 0, readBack.length) == payload.length)
      assert(Arrays.equals(readBack, payload),
        "leased disk input became unreadable after abort()")

      lease.close()
      lease = null
      assert(!tempFile.exists(), "releasing the last lease must let doClose() delete the file")
      assertThrows[ClosedPartialFileHandleException] {
        handle.readAt(0, readBack, 0, readBack.length)
      }
    } finally {
      if (lease != null) {
        try {
          lease.close()
        } catch {
          case _: Exception =>
        }
      }
      writer.abort(null)
      Option(directory.listFiles()).foreach(_.foreach(_.delete()))
      directory.delete()
    }
  }

  test("commitAllPartitions commits legitimate empty output when not aborted") {
    val directory = Files.createTempDirectory("shuffle-empty-commit-").toFile
    val blockResolver = mock[IndexShuffleBlockResolver]
    when(blockResolver.getDataFile(1, 5L)).thenReturn(new File(directory, "shuffle.data"))
    val writer = new RapidsLocalDiskShuffleMapOutputWriter(
      1, 5L, 2, blockResolver, new SparkConf(false))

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
}
