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

package com.nvidia.spark.rapids.spill

import java.io.{BufferedInputStream, BufferedOutputStream, File, FileInputStream, FileOutputStream,
  RandomAccessFile}
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.util.Arrays
import java.util.concurrent.{ConcurrentHashMap, CountDownLatch, CyclicBarrier, FutureTask, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicReference}

import ai.rapids.cudf.{HostMemoryBuffer, PageableMemoryPool, PinnedMemoryPool}
import com.nvidia.spark.rapids.{HostAlloc, LogCaptureUtils, RapidsConf}
import com.nvidia.spark.rapids.Arm.withResource
import org.mockito.ArgumentMatchers.{any, anyLong}
import org.mockito.Mockito.{doAnswer, doThrow, inOrder, verifyNoMoreInteractions}
import org.mockito.invocation.InvocationOnMock
import org.mockito.stubbing.Answer
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar

class SpillablePartialFileHandleSuite
    extends AnyFunSuite with BeforeAndAfterEach with MockitoSugar {

  // Use 1GB max buffer size for tests to avoid memory issues on test machines
  private val testMaxBufferSize = 1L * 1024 * 1024 * 1024
  private val spillInProgressField = {
    val field = classOf[SpillablePartialFileHandle].getDeclaredField("spillInProgress")
    field.setAccessible(true)
    field
  }

  override def beforeEach(): Unit = {
    super.beforeEach()
    val conf = new RapidsConf(Map(
      "spark.rapids.memory.host.partialFileBufferMaxSize" -> testMaxBufferSize.toString
    ))
    SpillFramework.initialize(conf)
  }

  override def afterEach(): Unit = {
    SpillFramework.shutdown()
    super.afterEach()
  }

  private def setSpillInProgress(handle: SpillablePartialFileHandle, value: Boolean): Unit = {
    spillInProgressField.setBoolean(handle, value)
  }

  private def waitUntil(condition: => Boolean, clue: String): Unit = {
    val deadline = System.currentTimeMillis() + 5000
    while (!condition && System.currentTimeMillis() < deadline) {
      Thread.sleep(10)
    }
    assert(condition, clue)
  }

  /**
   * Runs `body` against a finished FILE_ONLY handle backed by a fresh temp file, then closes the
   * handle and deletes the file. The temp file is exposed so tests can assert on its deletion.
   */
  private def withFinishedFileOnlyHandle(data: Array[Byte] = "lease".getBytes("UTF-8"))(
      body: (SpillablePartialFileHandle, File) => Unit): Unit = {
    val tempFile = File.createTempFile("test-lease-", ".tmp")
    val handle = SpillablePartialFileHandle.createFileOnly(tempFile)
    try {
      handle.write(data, 0, data.length)
      handle.finishWrite()
      body(handle, tempFile)
    } finally {
      handle.close()
      if (tempFile.exists()) {
        tempFile.delete()
      }
    }
  }

  test("FILE_ONLY mode: write and read") {
    val tempFile = File.createTempFile("test-file-only-", ".tmp")

    withResource(SpillablePartialFileHandle.createFileOnly(tempFile)) { handle =>
      // Write some data
      val testData = "Hello, World! This is a test.".getBytes("UTF-8")
      handle.write(testData, 0, testData.length)
      
      assert(!handle.isMemoryBased, "FILE_ONLY should not be memory based")
      assert(!handle.isSpilled, "FILE_ONLY should never report as spilled")
      
      // Finish write phase
      handle.finishWrite()
      
      assert(handle.getTotalBytesWritten == testData.length)
      
      // Read data back
      val readBuffer = new Array[Byte](testData.length)
      val bytesRead = handle.read(readBuffer, 0, testData.length)
      
      assert(bytesRead == testData.length)
      assert(readBuffer.sameElements(testData))
      
      // EOF check
      assert(handle.read(readBuffer, 0, 10) == -1)
    }
  }

  test("MEMORY_WITH_SPILL mode: write and read from memory") {
    val tempFile = File.createTempFile("test-memory-", ".tmp")

    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 1024,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)) { handle =>
      
      assert(handle.isMemoryBased, "Should be memory based")
      assert(!handle.isSpilled, "Should not be spilled initially")
      
      // Write small amount of data (fits in buffer)
      val testData = "Small test data".getBytes("UTF-8")
      handle.write(testData, 0, testData.length)
      
      // Finish write phase
      handle.finishWrite()
      
      assert(handle.getTotalBytesWritten == testData.length)
      assert(!handle.isSpilled, "Should still be in memory")
      
      // Read data back
      val readBuffer = new Array[Byte](testData.length)
      val bytesRead = handle.read(readBuffer, 0, testData.length)
      
      assert(bytesRead == testData.length)
      assert(readBuffer.sameElements(testData))
    }
  }

  test("MEMORY_WITH_SPILL mode: buffer expansion") {
    val tempFile = File.createTempFile("test-expansion-", ".tmp")

    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 64,  // Small initial size to force expansion
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)) { handle =>
      
      // Write data larger than initial capacity
      val largeData = new Array[Byte](200)
      (0 until 200).foreach(i => largeData(i) = (i % 256).toByte)
      
      handle.write(largeData, 0, largeData.length)
      
      // Should have expanded the buffer
      handle.finishWrite()
      
      assert(handle.getTotalBytesWritten == largeData.length)
      
      // Read and verify
      val readBuffer = new Array[Byte](largeData.length)
      val bytesRead = handle.read(readBuffer, 0, largeData.length)

      assert(!handle.isSpilled, "Should still be in memory")
      assert(bytesRead == largeData.length)
      assert(readBuffer.sameElements(largeData))
    }
  }

  test("MEMORY_WITH_SPILL mode: buffer expansion then switch to file") {
    val tempFile = File.createTempFile("test-expansion-switch-", ".tmp")

    // Use 600MB initial capacity, so doubling (1.2GB) would exceed 1GB limit
    val initialCapacity = 600L * 1024 * 1024
    
    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = initialCapacity,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)) { handle =>
      
      // Write data to fill initial buffer
      val chunkSize = 1024 * 1024  // 1MB chunks
      val chunk = new Array[Byte](chunkSize)
      (0 until chunkSize).foreach(i => chunk(i) = (i % 256).toByte)
      
      // Fill the buffer completely
      val numChunks = (testMaxBufferSize / chunkSize).toInt
      (0 until numChunks).foreach { _ =>
        handle.write(chunk, 0, chunkSize)
      }
      
      // Write one more byte to trigger expansion, which should fail
      // and switch to file mode due to testMaxBufferSize limit
      handle.write(0xFF)
      
      // Write more data to verify file mode is working
      handle.write(chunk, 0, chunkSize)
      
      handle.finishWrite()
      
      val expectedSize = numChunks.toLong * chunkSize + 1 + chunkSize
      assert(handle.getTotalBytesWritten == expectedSize)
      assert(handle.isMemoryBased, "Should still be memory-based mode")
      assert(handle.isSpilled, "Should have switched to file after expansion")
      
      // Verify we can read all data back correctly
      val readBuffer = new Array[Byte](chunkSize)
      
      // Read first chunks
      (0 until numChunks).foreach { _ =>
        val bytesRead = handle.read(readBuffer, 0, chunkSize)
        assert(bytesRead == chunkSize)
        assert(readBuffer.sameElements(chunk))
      }
      
      // Read the single byte
      val singleByte = new Array[Byte](1)
      assert(handle.read(singleByte, 0, 1) == 1)
      assert(singleByte(0) == 0xFF.toByte)
      
      // Read last chunk
      val lastBytesRead = handle.read(readBuffer, 0, chunkSize)
      assert(lastBytesRead == chunkSize)
      assert(readBuffer.sameElements(chunk))
      
      // EOF check
      assert(handle.read(readBuffer, 0, chunkSize) == -1)
    }
  }

  test("MEMORY_WITH_SPILL mode: manual spill") {
    val tempFile = File.createTempFile("test-manual-spill-", ".tmp")

    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 1024,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)) { handle =>
      
      val testData = "Data to be spilled".getBytes("UTF-8")
      handle.write(testData, 0, testData.length)
      handle.finishWrite()
      
      assert(!handle.isSpilled, "Should not be spilled yet")
      
      // Manually spill
      val spilledBytes = handle.spill()
      assert(spilledBytes == testData.length)
      assert(handle.isSpilled, "Should be spilled now")
      
      // Read from spilled file
      val readBuffer = new Array[Byte](testData.length)
      val bytesRead = handle.read(readBuffer, 0, testData.length)
      
      assert(bytesRead == testData.length)
      assert(readBuffer.sameElements(testData))
    }
  }

  test("MEMORY_WITH_SPILL mode: interrupted close still completes cleanup") {
    val tempFile = File.createTempFile("test-interrupted-close-", ".tmp")
    val handle = SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 1024,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)
    var closeThread: Thread = null

    try {
      val testData = "data retained until close".getBytes("UTF-8")
      handle.write(testData, 0, testData.length)
      handle.finishWrite()
      assert(handle.host.nonEmpty)
      assert(tempFile.exists())

      handle.synchronized {
        setSpillInProgress(handle, true)
      }

      val closeReturnedWithInterrupt = new AtomicBoolean(false)
      val closeError = new AtomicReference[Throwable]()
      closeThread = new Thread("test-interrupted-partial-file-close") {
        override def run(): Unit = {
          try {
            handle.close()
            closeReturnedWithInterrupt.set(Thread.currentThread().isInterrupted)
          } catch {
            case t: Throwable => closeError.set(t)
          }
        }
      }

      closeThread.start()
      waitUntil(closeThread.getState == Thread.State.WAITING,
        "close thread did not wait for spillInProgress")
      closeThread.interrupt()

      handle.synchronized {
        setSpillInProgress(handle, false)
        handle.notifyAll()
      }
      closeThread.join(5000)

      assert(!closeThread.isAlive)
      assert(closeError.get() == null)
      assert(closeReturnedWithInterrupt.get())
      assert(handle.host.isEmpty)
      assert(!tempFile.exists())
    } finally {
      handle.synchronized {
        setSpillInProgress(handle, false)
        handle.notifyAll()
      }
      if (closeThread != null && closeThread.isAlive) {
        closeThread.join(5000)
      }
      handle.close()
      tempFile.delete()
    }
  }

  test("MEMORY_WITH_SPILL mode: sequential write with single bytes") {
    val tempFile = File.createTempFile("test-single-bytes-", ".tmp")

    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 128,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)) { handle =>
      
      // Write bytes one by one
      val testBytes = Array[Byte](1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
      testBytes.foreach(b => handle.write(b.toInt))
      
      handle.finishWrite()
      
      assert(handle.getTotalBytesWritten == testBytes.length)
      
      // Read back
      val readBuffer = new Array[Byte](testBytes.length)
      val bytesRead = handle.read(readBuffer, 0, testBytes.length)
      
      assert(bytesRead == testBytes.length)
      assert(readBuffer.sameElements(testBytes))
    }
  }

  test("FILE_ONLY mode: multiple partitions sequential read") {
    val tempFile = File.createTempFile("test-partitions-", ".tmp")

    withResource(SpillablePartialFileHandle.createFileOnly(tempFile)) { handle =>
      // Simulate writing 3 partitions
      val partition0 = "Partition 0 data".getBytes("UTF-8")
      val partition1 = "Partition 1 data".getBytes("UTF-8")
      val partition2 = "Partition 2 data".getBytes("UTF-8")
      
      handle.write(partition0, 0, partition0.length)
      handle.write(partition1, 0, partition1.length)
      handle.write(partition2, 0, partition2.length)
      
      handle.finishWrite()
      
      val totalSize = partition0.length + partition1.length + partition2.length
      assert(handle.getTotalBytesWritten == totalSize)
      
      // Read partition 0
      val read0 = new Array[Byte](partition0.length)
      assert(handle.read(read0, 0, partition0.length) == partition0.length)
      assert(read0.sameElements(partition0))
      
      // Read partition 1
      val read1 = new Array[Byte](partition1.length)
      assert(handle.read(read1, 0, partition1.length) == partition1.length)
      assert(read1.sameElements(partition1))
      
      // Read partition 2
      val read2 = new Array[Byte](partition2.length)
      assert(handle.read(read2, 0, partition2.length) == partition2.length)
      assert(read2.sameElements(partition2))
      
      // EOF
      assert(handle.read(read0, 0, 10) == -1)
    }
  }

  test("FILE_ONLY mode: read with logical size larger than Int.MaxValue") {
    val testData = "dummy shuffle bytes".getBytes("UTF-8")
    val tempFile = createTempFileWithData("test-file-only-large-logical-", testData)

    withLargeLogicalFileOnlyHandle(tempFile) { handle =>
      val readBuffer = new Array[Byte](testData.length)
      assert(handle.read(readBuffer, 0, readBuffer.length) == readBuffer.length)
      assert(readBuffer.sameElements(testData))
    }
  }

  test("FILE_ONLY mode: readAt with logical size larger than Int.MaxValue") {
    val testData = "dummy shuffle bytes".getBytes("UTF-8")
    val tempFile = createTempFileWithData("test-file-only-large-logical-random-", testData)

    withLargeLogicalFileOnlyHandle(tempFile) { handle =>
      val readBuffer = new Array[Byte](testData.length)
      assert(handle.readAt(0, readBuffer, 0, readBuffer.length) == readBuffer.length)
      assert(readBuffer.sameElements(testData))
    }
  }

  test("boundedReadLength requires non-negative inputs") {
    assertThrows[IllegalArgumentException] {
      SpillablePartialFileHandle.boundedReadLengthAsInt(-1, 1L)
    }
    assertThrows[IllegalArgumentException] {
      SpillablePartialFileHandle.boundedReadLengthAsInt(1, -1L)
    }
  }

  test("Error handling: write after finish should fail") {
    val tempFile = File.createTempFile("test-error-", ".tmp")

    withResource(SpillablePartialFileHandle.createFileOnly(tempFile)) { handle =>
      handle.write("test".getBytes("UTF-8"), 0, 4)
      handle.finishWrite()
      
      assertThrows[IllegalStateException] {
        handle.write("more".getBytes("UTF-8"), 0, 4)
      }
    }
  }

  test("Error handling: read before finish should fail") {
    val tempFile = File.createTempFile("test-error2-", ".tmp")

    withResource(SpillablePartialFileHandle.createFileOnly(tempFile)) { handle =>
      handle.write("test".getBytes("UTF-8"), 0, 4)
      
      val buffer = new Array[Byte](10)
      assertThrows[IllegalStateException] {
        handle.read(buffer, 0, 10)
      }
    }
  }

  test("MEMORY_WITH_SPILL mode: chunked read") {
    val tempFile = File.createTempFile("test-chunked-", ".tmp")

    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 1024,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)) { handle =>
      
      // Write 100 bytes
      val testData = new Array[Byte](100)
      (0 until 100).foreach(i => testData(i) = (i % 256).toByte)
      handle.write(testData, 0, testData.length)
      handle.finishWrite()
      
      // Read in chunks of 30 bytes
      val allRead = new scala.collection.mutable.ArrayBuffer[Byte]()
      val chunkSize = 30
      val readBuffer = new Array[Byte](chunkSize)
      
      var bytesRead = handle.read(readBuffer, 0, chunkSize)
      while (bytesRead > 0) {
        allRead ++= readBuffer.take(bytesRead)
        bytesRead = handle.read(readBuffer, 0, chunkSize)
      }
      
      assert(allRead.length == testData.length)
      assert(allRead.toArray.sameElements(testData))
    }
  }

  test("MEMORY_WITH_SPILL mode: mixed single byte and array writes") {
    val tempFile = File.createTempFile("test-mixed-write-", ".tmp")

    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 256,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)) { handle =>
      
      // Mix single byte writes and array writes
      handle.write(0x01)
      handle.write(0x02)
      
      val chunk1 = Array[Byte](0x03, 0x04, 0x05, 0x06)
      handle.write(chunk1, 0, chunk1.length)
      
      handle.write(0x07)
      
      val chunk2 = Array[Byte](0x08, 0x09, 0x0A)
      handle.write(chunk2, 0, chunk2.length)
      
      handle.finishWrite()
      
      // Verify total bytes written
      assert(handle.getTotalBytesWritten == 10)
      
      // Read all data back
      val readBuffer = new Array[Byte](10)
      val bytesRead = handle.read(readBuffer, 0, 10)
      
      assert(bytesRead == 10)
      val expected = Array[Byte](0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A)
      assert(readBuffer.sameElements(expected))
    }
  }

  test("MEMORY_WITH_SPILL mode: leased read resumes from disk after spill and close request") {
    val file = File.createTempFile("test-spill-during-read-", ".tmp")
    withResource(createResidentHandle(file)) { handle =>
      val payload = Array.tabulate[Byte](500)(_.toByte)
      handle.write(payload, 0, payload.length)
      handle.finishWrite()

      SpillablePartialFileHandle.withReadLeases(Seq(handle)) {
        val sequential = new Array[Byte](payload.length)
        assert(!handle.isSpilled)
        assert(handle.read(sequential, 0, 250) == 250)
        assert(SpillFramework.stores.hostStore.spill(1L) > 0)
        assert(handle.isSpilled)

        handle.close()
        assert(!handle.isPhysicallyClosed && file.isFile)
        assert(handle.read(sequential, 250, 250) == 250)
        assert(sequential.sameElements(payload))

        val positional = new Array[Byte](payload.length)
        assert(handle.readAt(0, positional, 0, positional.length) == positional.length)
        assert(positional.sameElements(payload))
      }
      assert(handle.isPhysicallyClosed && !file.exists())
    }
  }

  test("MEMORY_WITH_SPILL mode: single byte write triggers expansion") {
    val tempFile = File.createTempFile("test-single-byte-expansion-", ".tmp")

    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 16,  // Very small initial size
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)) { handle =>
      
      // Write bytes one by one to exceed initial capacity
      val testData = new Array[Byte](50)
      (0 until 50).foreach { i =>
        testData(i) = (i % 256).toByte
        handle.write(testData(i).toInt)
      }
      
      handle.finishWrite()
      
      assert(handle.getTotalBytesWritten == 50)
      assert(!handle.isSpilled, "Should have expanded buffer, not spilled")
      
      // Read and verify
      val readBuffer = new Array[Byte](50)
      val bytesRead = handle.read(readBuffer, 0, 50)
      
      assert(bytesRead == 50)
      assert(readBuffer.sameElements(testData))
    }
  }

  test("MEMORY_WITH_SPILL mode: write phase protected from spill") {
    val tempFile = File.createTempFile("test-spill-protection-", ".tmp")

    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 1024,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)) { handle =>
      
      // During write phase, handle should not be spillable
      assert(!handle.spillable, "Should not be spillable during write phase")
      
      // Write some data
      val testData = "Protected data".getBytes("UTF-8")
      handle.write(testData, 0, testData.length)
      
      // Still protected
      assert(!handle.spillable, "Should still not be spillable during write")
      
      // Attempt to spill during write phase should do nothing
      val spilledBytes = handle.spill()
      assert(spilledBytes == 0, "Should not spill during write phase")
      assert(!handle.isSpilled, "Should not be spilled")
      
      // Finish write phase
      handle.finishWrite()
      
      // After finish, should be spillable
      assert(handle.spillable, "Should be spillable after write phase")
      
      // Now spill should work
      val spilledAfterFinish = handle.spill()
      assert(spilledAfterFinish == testData.length)
      assert(handle.isSpilled, "Should be spilled now")
      
      // Verify data is still readable after spill
      val readBuffer = new Array[Byte](testData.length)
      handle.read(readBuffer, 0, testData.length)
      assert(readBuffer.sameElements(testData))
    }
  }
  
  test("Disk write savings metric - MEMORY_WITH_SPILL kept in memory") {
    // This test verifies that when data stays in memory during write phase,
    // the metric logic correctly identifies it as "saved disk write"
    val tempFile = File.createTempFile("test-metric-", ".tmp")
    
    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 1024 * 1024,  // 1MB
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.9,  // High threshold to avoid spill
      spillFile = tempFile)) { handle =>
      
      val testData = "Test data for disk write savings metric.".getBytes("UTF-8")
      handle.write(testData, 0, testData.length)
      
      // Verify still in memory
      assert(handle.isMemoryBased)
      assert(!handle.isSpilled)
      
      // When finishWrite is called and data is still in memory,
      // it should trigger the metric recording logic
      handle.finishWrite()
      
      // Verify the handle state is correct for metric recording
      assert(handle.getTotalBytesWritten == testData.length)
      assert(handle.isMemoryBased)
      assert(!handle.isSpilled)
      
      // Note: Without a TaskContext in unit tests, the accumulator won't be
      // created, but the code should not fail. The actual metric value can
      // only be verified in integration tests with real TaskContext.
    }
  }
  
  test("Disk write savings metric - FILE_ONLY should not record") {
    // This test verifies that FILE_ONLY mode does not record disk write savings
    val tempFile = File.createTempFile("test-metric-file-", ".tmp")
    
    withResource(SpillablePartialFileHandle.createFileOnly(tempFile)) { handle =>
      val testData = "Test data for FILE_ONLY mode.".getBytes("UTF-8")
      handle.write(testData, 0, testData.length)
      
      // Verify it's file-only mode
      assert(!handle.isMemoryBased)
      
      // When finishWrite is called in FILE_ONLY mode,
      // it should NOT trigger metric recording
      handle.finishWrite()
      
      // Verify state
      assert(handle.getTotalBytesWritten == testData.length)
      assert(!handle.isMemoryBased)
    }
  }
  
  test("Disk write savings metric - MEMORY spilled during write should not record") {
    // This test verifies that if data spills during write phase,
    // it should NOT record disk write savings
    val tempFile = File.createTempFile("test-metric-spill-", ".tmp")
    
    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 100,  // Very small buffer
      maxBufferSize = 200,    // Very small max to force spill
      memoryThreshold = 0.9,
      spillFile = tempFile)) { handle =>
      
      // Write data larger than max buffer size to trigger spill during write
      val largeData = new Array[Byte](300)
      Arrays.fill(largeData, 42.toByte)
      handle.write(largeData, 0, largeData.length)
      
      // After writing, should have spilled during write phase
      assert(handle.isMemoryBased)  // Still memory-based mode
      assert(handle.isSpilled)       // But spilled to disk
      
      // When finishWrite is called after spilling during write,
      // it should NOT record disk write savings
      handle.finishWrite()
      
      // Verify state
      assert(handle.getTotalBytesWritten == largeData.length)
      assert(handle.isSpilled)
    }
  }

  private def withLargeLogicalFileOnlyHandle(tempFile: File)(
      testBody: SpillablePartialFileHandle => Unit): Unit = {
    val outputStream = mock[BufferedOutputStream]
    withResource(SpillablePartialFileHandle.createFileOnly(
      file = tempFile,
      syncWrites = false,
      bufferedOutputStreamFactory = _ => outputStream)) { handle =>
      val ignored = new Array[Byte](1)
      val expectedLogicalSize = Int.MaxValue.toLong + 4096L
      handle.write(ignored, 0, Int.MaxValue)
      handle.write(ignored, 0, 4096)
      handle.finishWrite()
      assert(handle.getTotalBytesWritten == expectedLogicalSize)
      testBody(handle)
    }
  }

  private def createTempFileWithData(prefix: String, data: Array[Byte]): File = {
    val tempFile = File.createTempFile(prefix, ".tmp")
    val out = new FileOutputStream(tempFile)
    try {
      out.write(data)
    } finally {
      out.close()
    }
    tempFile
  }

  // ----- Shuffle read-lease lifecycle: acquireRead / releaseRead / deferred close --------------

  test("read lease: close defers until the last lease is released") {
    withFinishedFileOnlyHandle() { (handle, tempFile) =>
      handle.acquireRead()
      handle.acquireRead()

      // Close requested while two leases are held: must defer.
      handle.close()
      assert(!handle.isPhysicallyClosed, "handle must stay open while leases are held")
      assert(tempFile.exists(), "backing file must not be deleted while leases are held")

      handle.releaseRead()
      assert(!handle.isPhysicallyClosed, "handle must stay open while one lease remains")

      handle.releaseRead()
      assert(handle.isPhysicallyClosed, "handle must close once the last lease is released")
      assert(!tempFile.exists(), "FILE_ONLY close must delete the backing file")
    }
  }

  test("read lease: repeated close() while a lease is held stays deferred") {
    withFinishedFileOnlyHandle() { (handle, tempFile) =>
      handle.acquireRead()

      // Multiple owners can request close while a reader is active: the catalog's
      // unregisterShuffle and the spill store's shutdown both call handle.close(). close() is a
      // close-request, not a refcount decrement, so repeated calls stay idempotent and must not
      // free the handle while the lease is outstanding.
      handle.close()
      handle.close()
      assert(!handle.isPhysicallyClosed,
        "repeated close() must not free the handle while a lease is held")
      assert(tempFile.exists(), "backing file must survive repeated close() while a lease is held")

      handle.releaseRead()
      assert(handle.isPhysicallyClosed, "handle closes once the lease is released")
      assert(!tempFile.exists(), "FILE_ONLY close must delete the backing file")
    }
  }

  test("read lease: close with no active leases closes immediately") {
    withFinishedFileOnlyHandle() { (handle, tempFile) =>
      handle.close()
      assert(handle.isPhysicallyClosed, "close with no leases must close immediately")
      assert(!tempFile.exists())
    }
  }

  test("read lease: acquireRead after close throws") {
    withFinishedFileOnlyHandle() { (handle, _) =>
      handle.close()
      assert(handle.isPhysicallyClosed)
      assertThrows[IllegalStateException] {
        handle.acquireRead()
      }
    }
  }

  test("read lease: releaseRead without acquireRead throws") {
    withFinishedFileOnlyHandle() { (handle, _) =>
      assertThrows[IllegalStateException] {
        handle.releaseRead()
      }
    }
  }

  test("doClose logs a warning when deleting the backing file returns false") {
    val file = File.createTempFile("test-delete-false-", ".tmp")
    val failingFile = new File(file.getAbsolutePath) {
      override def delete(): Boolean = false
    }
    try {
      val logs = LogCaptureUtils.captureLogsFrom(
        Seq(classOf[SpillablePartialFileHandle].getName), level = "WARN") {
        SpillablePartialFileHandle.createFileOnly(failingFile).close()
      }
      assert(logs.exists(_.contains(s"Failed to delete file ${file.getAbsolutePath}")))
    } finally {
      file.delete()
    }
  }

  private def closeHandleBounded(handle: SpillablePartialFileHandle, timeoutMs: Long): Boolean = {
    val closeError = new AtomicReference[Throwable](null)
    val closer = new Thread(() => {
      try {
        handle.close()
      } catch {
        case t: Throwable => closeError.set(t)
      }
    }, "partial-file-bounded-closer")
    closer.setDaemon(true)
    closer.start()
    closer.join(timeoutMs)
    !closer.isAlive && closeError.get() == null
  }

  private def cleanupHandleAfterWorkers(
      handle: SpillablePartialFileHandle,
      tempFile: File,
      workers: Thread*): Unit = {
    workers.foreach { t =>
      if (t != null) {
        t.interrupt()
        t.join(5000)
      }
    }
    val allStopped = workers.forall(t => t == null || !t.isAlive)
    if (allStopped && closeHandleBounded(handle, 5000)) {
      if (tempFile.exists()) {
        tempFile.delete()
      }
    } else {
      // Unregister from hostStore without acquiring handle's monitor so afterEach()
      // SpillFramework.shutdown() -> hostStore.close() cannot hang on a stuck worker.
      try {
        SpillFramework.removeFromHostStore(handle)
      } catch {
        case _: Exception =>
      }
    }
  }

  test("close() waits for an in-flight write() before freeing the HostMemoryBuffer") {
    val tempFile = File.createTempFile("test-deterministic-write-close-", ".tmp")
    val insideWrite = new CountDownLatch(1)
    val releaseWrite = new CountDownLatch(1)
    val writeError = new AtomicReference[Throwable](null)
    val closeError = new AtomicReference[Throwable](null)

    val handle = SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 16,
      maxBufferSize = 1024,
      memoryThreshold = 0.99,
      spillFile = tempFile,
      capacityHintProvider = Some((_, required) => {
        insideWrite.countDown()
        assert(releaseWrite.await(5, TimeUnit.SECONDS))
        required
      }))

    val chunk = new Array[Byte](64)
    Arrays.fill(chunk, 0x5a.toByte)

    val writerThread = new Thread(() => {
      try {
        handle.write(chunk, 0, chunk.length)
      } catch {
        case t: Throwable => writeError.set(t)
      }
    }, "partial-file-deterministic-writer")
    writerThread.setDaemon(true)

    val closeFinished = new AtomicBoolean(false)
    val closeThread = new Thread(() => {
      try {
        handle.close()
      } catch {
        case t: Throwable => closeError.set(t)
      } finally {
        closeFinished.set(true)
      }
    }, "partial-file-deterministic-closer")
    closeThread.setDaemon(true)

    try {
      writerThread.start()
      assert(insideWrite.await(5, TimeUnit.SECONDS),
        "writer thread did not enter write() expansion")

      closeThread.start()
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      while (closeThread.getState != Thread.State.WAITING && System.nanoTime() < deadline) {
        Thread.`yield`()
      }
      assert(closeThread.getState == Thread.State.WAITING,
        s"close() should wait while writeInProgress is set, state=${closeThread.getState}")
      assert(!closeFinished.get(),
        "close() must not complete while write() is still using HostMemoryBuffer")

      releaseWrite.countDown()
      writerThread.join(5000)
      closeThread.join(5000)
      assert(!writerThread.isAlive, "writer thread did not finish")
      assert(!closeThread.isAlive, "close thread did not finish")
      assert(writeError.get() == null, s"in-flight write failed: ${writeError.get()}")
      assert(closeError.get() == null, s"close failed: ${closeError.get()}")
      assert(handle.isPhysicallyClosed)
      assert(!tempFile.exists(), "temp file should be cleaned up on close")
      assertThrows[IllegalStateException] {
        handle.write(chunk, 0, 16)
      }
      assertThrows[IllegalStateException] {
        handle.write(1)
      }
    } finally {
      releaseWrite.countDown()
      cleanupHandleAfterWorkers(handle, tempFile, writerThread, closeThread)
    }
  }

  test("finishWrite() waits for an in-flight write() before finalizing totalBytesWritten") {
    val tempFile = File.createTempFile("test-deterministic-write-finish-", ".tmp")
    val insideWrite = new CountDownLatch(1)
    val releaseWrite = new CountDownLatch(1)
    val writeError = new AtomicReference[Throwable](null)
    val finishError = new AtomicReference[Throwable](null)
    val finishCompleted = new AtomicBoolean(false)

    val handle = SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 16,
      maxBufferSize = 1024,
      memoryThreshold = 0.99,
      spillFile = tempFile,
      capacityHintProvider = Some((_, required) => {
        insideWrite.countDown()
        assert(releaseWrite.await(5, TimeUnit.SECONDS))
        required
      }))

    val chunk = new Array[Byte](64)
    Arrays.fill(chunk, 0x42.toByte)

    val writerThread = new Thread(() => {
      try {
        handle.write(chunk, 0, chunk.length)
      } catch {
        case t: Throwable => writeError.set(t)
      }
    }, "partial-file-finish-writer")
    writerThread.setDaemon(true)

    val finishThread = new Thread(() => {
      try {
        handle.finishWrite()
      } catch {
        case t: Throwable => finishError.set(t)
      } finally {
        finishCompleted.set(true)
      }
    }, "partial-file-finish-caller")
    finishThread.setDaemon(true)

    try {
      writerThread.start()
      assert(insideWrite.await(5, TimeUnit.SECONDS),
        "writer thread did not enter write() expansion")

      finishThread.start()
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      while (finishThread.getState != Thread.State.WAITING && System.nanoTime() < deadline) {
        Thread.`yield`()
      }
      assert(finishThread.getState == Thread.State.WAITING,
        s"finishWrite() should wait while writeInProgress is set, state=${finishThread.getState}")
      assert(!finishCompleted.get(),
        "finishWrite() must not complete while write() is still active")

      releaseWrite.countDown()
      writerThread.join(5000)
      finishThread.join(5000)
      assert(!writerThread.isAlive, "writer thread did not finish")
      assert(!finishThread.isAlive, "finishWrite thread did not finish")
      assert(writeError.get() == null, s"in-flight write failed: ${writeError.get()}")
      assert(finishError.get() == null, s"finishWrite failed: ${finishError.get()}")
      assert(handle.getTotalBytesWritten == chunk.length)

      val readBack = new Array[Byte](chunk.length)
      assert(handle.read(readBack, 0, readBack.length) == chunk.length)
      assert(Arrays.equals(readBack, chunk))
    } finally {
      releaseWrite.countDown()
      cleanupHandleAfterWorkers(handle, tempFile, writerThread, finishThread)
    }
  }

  test("concurrent buffer expansions under finite host-memory budget do not deadlock") {
    // Ensure native pools cannot satisfy 256 KiB allocations behind HostAlloc's nonpinned limit.
    assert(PinnedMemoryPool.getTotalPoolSizeBytes == 0L,
      "test requires PinnedMemoryPool to be uninitialized so allocations enter host spill")
    assert(PageableMemoryPool.getTotalPoolSizeBytes == 0L,
      "test requires PageableMemoryPool to be uninitialized so allocations enter host spill")

    // Two 64 KiB handles (128 KiB total, 44% < 99% threshold) concurrently request 256 KiB each
    // under a 288 KiB budget. Even if one handle spills and frees its 64 KiB first, the other
    // still holds its own 64 KiB during allocate(256 KiB) (320 KiB > 288 KiB), so both expansions
    // deterministically enter SpillFramework host-spill selection regardless of scheduling order.
    val budgetBytes = 288L * 1024L
    HostAlloc.initialize(budgetBytes)
    try {
      val tempFileA = File.createTempFile("test-concurrent-expand-a-", ".tmp")
      val tempFileB = File.createTempFile("test-concurrent-expand-b-", ".tmp")
      var handleA: SpillablePartialFileHandle = null
      var handleB: SpillablePartialFileHandle = null
      var threadA: Thread = null
      var threadB: Thread = null
      val spillSelectionThreads = ConcurrentHashMap.newKeySet[Long]()
      val probeHandle = new HostSpillableHandle[HostMemoryBuffer] {
        override private[spill] var host: Option[HostMemoryBuffer] = None
        override val approxSizeInBytes: Long = 1L
        override private[spill] def spillable: Boolean = {
          spillSelectionThreads.add(Thread.currentThread().getId)
          false
        }
        override def spill(): Long = 0L
        override private[spill] def doClose(): Unit = ()
      }

      try {
        SpillFramework.stores.hostStore.trackNoSpill(probeHandle)
        val bothInExpand = new CyclicBarrier(2)
        val errorA = new AtomicReference[Throwable](null)
        val errorB = new AtomicReference[Throwable](null)
        val chunk = new Array[Byte](256 * 1024)
        Arrays.fill(chunk, 0x3c.toByte)

        handleA = SpillablePartialFileHandle.createMemoryWithSpill(
          initialCapacity = 64 * 1024,
          maxBufferSize = 384 * 1024,
          memoryThreshold = 0.99,
          spillFile = tempFileA,
          capacityHintProvider = Some((_, required) => {
            bothInExpand.await(5, TimeUnit.SECONDS)
            required
          }))
        handleB = SpillablePartialFileHandle.createMemoryWithSpill(
          initialCapacity = 64 * 1024,
          maxBufferSize = 384 * 1024,
          memoryThreshold = 0.99,
          spillFile = tempFileB,
          capacityHintProvider = Some((_, required) => {
            bothInExpand.await(5, TimeUnit.SECONDS)
            required
          }))

        threadA = new Thread(() => {
          try {
            handleA.write(chunk, 0, chunk.length)
          } catch {
            case t: Throwable => errorA.set(t)
          }
        }, "partial-file-concurrent-expand-a")
        threadB = new Thread(() => {
          try {
            handleB.write(chunk, 0, chunk.length)
          } catch {
            case t: Throwable => errorB.set(t)
          }
        }, "partial-file-concurrent-expand-b")

        threadA.setDaemon(true)
        threadB.setDaemon(true)
        threadA.start()
        threadB.start()
        threadA.join(10000)
        threadB.join(10000)
        assert(!threadA.isAlive, "threadA hung during concurrent expansion under tight host budget")
        assert(!threadB.isAlive, "threadB hung during concurrent expansion under tight host budget")
        assert(errorA.get() == null, s"threadA failed: ${errorA.get()}")
        assert(errorB.get() == null, s"threadB failed: ${errorB.get()}")

        assert(handleA.isSpilled && handleB.isSpilled,
          s"both handles must spill when 64 KiB + 256 KiB > 288 KiB budget " +
            s"(spilledA=${handleA.isSpilled}, spilledB=${handleB.isSpilled})")
        assert(
          spillSelectionThreads.contains(threadA.getId) &&
            spillSelectionThreads.contains(threadB.getId),
          s"expected both expansion threads to invoke host-spill selection, " +
            s"observed threads=$spillSelectionThreads")

        handleA.finishWrite()
        handleB.finishWrite()
        assert(handleA.getTotalBytesWritten == chunk.length)
        assert(handleB.getTotalBytesWritten == chunk.length)
      } finally {
        Option(threadA).foreach { t =>
          t.interrupt()
          t.join(5000)
        }
        Option(threadB).foreach { t =>
          t.interrupt()
          t.join(5000)
        }
        try {
          SpillFramework.removeFromHostStore(probeHandle)
        } catch {
          case _: Exception =>
        }
        val workersStopped = !Option(threadA).exists(_.isAlive) &&
          !Option(threadB).exists(_.isAlive)
        if (workersStopped) {
          Option(handleA).foreach { h =>
            try { h.close() } catch { case _: Exception => }
          }
          Option(handleB).foreach { h =>
            try { h.close() } catch { case _: Exception => }
          }
          if (tempFileA.exists()) {
            tempFileA.delete()
          }
          if (tempFileB.exists()) {
            tempFileB.delete()
          }
        } else {
          // Unregister handles from hostStore without acquiring their monitors so afterEach()
          // SpillFramework.shutdown() -> hostStore.close() cannot hang on a deadlocked worker.
          Option(handleA).foreach { h =>
            try { SpillFramework.removeFromHostStore(h) } catch { case _: Exception => }
          }
          Option(handleB).foreach { h =>
            try { SpillFramework.removeFromHostStore(h) } catch { case _: Exception => }
          }
        }
      }
    } finally {
      HostAlloc.initialize(-1)
    }
  }

  test("concurrent write and close on MEMORY_WITH_SPILL handle fails safely without crashing") {
    val chunk = new Array[Byte](16 * 1024)
    Arrays.fill(chunk, 0x5a.toByte)

    (0 until 40).foreach { iter =>
      val tempFile = File.createTempFile(s"test-concurrent-close-$iter-", ".tmp")
      val handle = SpillablePartialFileHandle.createMemoryWithSpill(
        initialCapacity = 32 * 1024,
        maxBufferSize = 1024 * 1024,
        memoryThreshold = 0.99,
        spillFile = tempFile)
      val writingStarted = new CountDownLatch(1)
      val unexpectedError = new AtomicReference[Throwable](null)

      val writerThread = new Thread(() => {
        try {
          writingStarted.countDown()
          var i = 0
          while (i < 512) {
            handle.write(chunk, 0, chunk.length)
            i += 1
          }
        } catch {
          case e: IllegalStateException
              if Option(e.getMessage).contains("Partial file handle is closed") =>
            // expected once close() wins
          case t: Throwable => unexpectedError.set(t)
        }
      }, s"partial-file-writer-$iter")
      writerThread.setDaemon(true)

      try {
        writerThread.start()
        assert(writingStarted.await(5, TimeUnit.SECONDS))
        if (iter % 2 == 0) {
          Thread.`yield`()
        }
        assert(closeHandleBounded(handle, 5000), s"handle.close() hung on iteration $iter")
        writerThread.join(5000)
        assert(!writerThread.isAlive, s"writer thread stuck on iteration $iter")
        assert(unexpectedError.get() == null,
          s"unexpected error on iteration $iter: ${unexpectedError.get()}")
        assert(handle.isPhysicallyClosed)
        assert(!tempFile.exists(), s"temp file leaked on iteration $iter")
        assertThrows[IllegalStateException] {
          handle.write(chunk, 0, 16)
        }
        assertThrows[IllegalStateException] {
          handle.write(1)
        }
      } finally {
        cleanupHandleAfterWorkers(handle, tempFile, writerThread)
      }
    }
  }

  private def createResidentHandle(file: File): SpillablePartialFileHandle =
    SpillablePartialFileHandle.createMemoryWithSpill(1024, testMaxBufferSize, 0.5, file)

  for (mode <- Seq("resident", "FILE_ONLY", "spilled")) {
    test(s"positive reads report physical close for $mode handles") {
      val file = File.createTempFile("test-closed-read-", ".tmp")
      val handle = if (mode == "FILE_ONLY") {
        SpillablePartialFileHandle.createFileOnly(file)
      } else {
        createResidentHandle(file)
      }
      withResource(handle) { _ =>
        val bytes = Array[Byte](1, 2)
        handle.write(bytes, 0, bytes.length)
        handle.finishWrite()
        if (mode == "spilled") {
          handle.spill()
        }
        assert(handle.isSpilled == (mode == "spilled"))
        assert(handle.read(bytes, 0, 1) == 1)
        handle.close()
        assert(!file.exists())
        assert(handle.read(bytes, 0, 0) == 0)
        assert(handle.readAt(1, bytes, 0, 0) == 0)
        val message = "Cannot read from a closed partial file handle"
        assert(intercept[ClosedPartialFileHandleException](handle.read(bytes, 0, 1))
          .getMessage == message)
        assert(intercept[ClosedPartialFileHandleException](handle.readAt(1, bytes, 0, 1))
          .getMessage == message)
      }
    }
  }

  test("zero-length reads at a valid position do not consume data; EOF takes precedence") {
    val payload = Array[Byte](3, 1, 4)
    withFinishedFileOnlyHandle(payload) { (handle, _) =>
      val bytes = new Array[Byte](payload.length)
      assert(handle.read(bytes, 0, 0) == 0)
      assert(handle.readAt(1, bytes, 0, 0) == 0)
      assert(handle.readAt(1, bytes, 0, 1) == 1)
      assert(bytes(0) == 1)
      assert(handle.read(bytes, 0, bytes.length) == bytes.length)
      assert(bytes.sameElements(payload))

      handle.close()
      for (length <- Seq(0, 1)) {
        assert(handle.read(bytes, 0, length) == -1)
        for (position <- Seq(-1L, payload.length.toLong, payload.length + 1L)) {
          assert(handle.readAt(position, bytes, 0, length) == -1)
        }
      }
    }
    withFinishedFileOnlyHandle(Array.emptyByteArray) { (handle, _) =>
      handle.close()
      val byte = new Array[Byte](1)
      assert(handle.read(byte, 0, 1) == -1)
      assert(handle.readAt(0, byte, 0, 1) == -1)
    }
  }

  test("zero-length read validates the destination slice") {
    val bytes = new Array[Byte](2)
    withFinishedFileOnlyHandle(Array[Byte](1, 2, 3)) { (handle, _) =>
      assertThrows[IndexOutOfBoundsException](handle.read(bytes, 3, 0))
      assertThrows[IndexOutOfBoundsException](handle.read(bytes, -1, 0))
      assertThrows[IndexOutOfBoundsException](handle.read(bytes, 1, 2))
    }
    val file = File.createTempFile("test-zero-read-bounds-", ".tmp")
    withResource(createResidentHandle(file)) { handle =>
      handle.write(Array[Byte](1, 2, 3), 0, 3)
      handle.finishWrite()
      assertThrows[IndexOutOfBoundsException](handle.read(bytes, 3, 0))
    }
  }

  test("MEMORY_WITH_SPILL mode: readAt reads resident data with offsets and clamped length") {
    val file = File.createTempFile("test-resident-read-at-", ".tmp")
    withResource(createResidentHandle(file)) { handle =>
      val payload = Array.tabulate[Byte](12)(i => (i + 1).toByte)
      handle.write(payload, 0, payload.length)
      handle.finishWrite()
      assert(handle.isMemoryBased)
      assert(!handle.isSpilled)

      val dest = Array.fill[Byte](11)(0)
      assert(handle.readAt(3, dest, 2, 20) == 9)
      assert(dest.slice(2, 11).sameElements(payload.slice(3, 12)))
      assert(dest(0) == 0 && dest(1) == 0)

      val shortDest = Array.fill[Byte](4)(0)
      assert(handle.readAt(0, shortDest, 1, 2) == 2)
      assert(shortDest.slice(1, 3).sameElements(payload.slice(0, 2)))
      assert(shortDest(0) == 0 && shortDest(3) == 0)
    }
  }

  test("unfinished writes take precedence over close, zero length and invalid positions") {
    val file = File.createTempFile("test-closed-unfinished-", ".tmp")
    withResource(SpillablePartialFileHandle.createFileOnly(file)) { handle =>
      handle.write(1)
      handle.close()
      val bytes = new Array[Byte](0)
      val sequential = intercept[IllegalStateException](handle.read(bytes, 0, 0))
      val positional = intercept[IllegalStateException](handle.readAt(-1, bytes, 0, 0))
      Seq(sequential, positional).foreach { error =>
        assert(error.getClass == classOf[IllegalStateException])
        assert(error.getMessage == "Cannot read before write is finished")
      }
    }
  }

  test("group lease deduplicates acquisitions and stays closed after a failed release") {
    val first = mock[SpillablePartialFileHandle]
    val second = mock[SpillablePartialFileHandle]
    val failure = new IllegalStateException("release failure")
    doThrow(failure).when(second).releaseRead()
    val lease = SpillablePartialFileHandle.acquireReadLeases(Seq(first, second, first))
    assert(intercept[IllegalStateException](lease.close()) eq failure)
    lease.close()

    val order = inOrder(first, second)
    order.verify(first).acquireRead()
    order.verify(second).acquireRead()
    order.verify(second).releaseRead()
    order.verify(first).releaseRead()
    verifyNoMoreInteractions(first, second)
  }

  test("group acquisition stops at failure and unwinds all earlier leases in reverse") {
    val first = mock[SpillablePartialFileHandle]
    val second = mock[SpillablePartialFileHandle]
    val third = mock[SpillablePartialFileHandle]
    val fourth = mock[SpillablePartialFileHandle]
    val primary = new IllegalStateException("acquire failure")
    val cleanup = new IllegalStateException("distinct release failure")
    doThrow(primary).when(third).acquireRead()
    doThrow(primary).when(second).releaseRead()
    doThrow(cleanup).when(first).releaseRead()

    val error = intercept[IllegalStateException] {
      SpillablePartialFileHandle.acquireReadLeases(Seq(first, second, third, fourth))
    }
    assert(error eq primary)
    assert(error.getSuppressed.toList == List(cleanup))
    val order = inOrder(first, second, third)
    order.verify(first).acquireRead()
    order.verify(second).acquireRead()
    order.verify(third).acquireRead()
    order.verify(second).releaseRead()
    order.verify(first).releaseRead()
    verifyNoMoreInteractions(first, second, third, fourth)
  }

  for (bodyFails <- Seq(false, true)) {
    val failureSource = if (bodyFails) "body" else "first release"
    test(s"group release preserves the $failureSource failure and attempts every release") {
      val first = mock[SpillablePartialFileHandle]
      val second = mock[SpillablePartialFileHandle]
      val third = mock[SpillablePartialFileHandle]
      val primary = new IllegalStateException(s"$failureSource failure")
      val cleanup = new IllegalStateException("distinct release failure")
      doThrow(if (bodyFails) cleanup else primary).when(third).releaseRead()
      doThrow(primary).when(second).releaseRead()
      doThrow(if (bodyFails) primary else cleanup).when(first).releaseRead()

      val error = intercept[IllegalStateException] {
        SpillablePartialFileHandle.withReadLeases(Seq(first, second, third)) {
          if (bodyFails) throw primary
        }
      }
      assert(error eq primary)
      assert(error.getSuppressed.toList == List(cleanup))
      assert(cleanup.getSuppressed.isEmpty)
      val order = inOrder(third, second, first)
      order.verify(third).releaseRead()
      order.verify(second).releaseRead()
      order.verify(first).releaseRead()
    }
  }

  // Install test I/O objects via reflection so the production handle needs no test hook.
  private def setHandleField(
      handle: SpillablePartialFileHandle, name: String, value: AnyRef): Unit = {
    val field = classOf[SpillablePartialFileHandle].getDeclaredField(name)
    field.setAccessible(true)
    field.set(handle, value)
  }

  for (positional <- Seq(false, true)) {
    val method = if (positional) "readAt" else "read"
    test(s"late-spill $method lets close return while disk I/O is blocked") {
      val file = File.createTempFile("test-blocked-disk-read-", ".tmp")
      val handle = createResidentHandle(file)
      val payload = Array[Byte](9, 7, 5, 3)
      val target = new Array[Byte](payload.length)
      val leased = new CountDownLatch(1)
      val startRead = new CountDownLatch(1)
      val diskReadStarted = new CountDownLatch(1)
      val resumeDiskRead = new CountDownLatch(1)
      def awaitDiskReadRelease(): Unit = {
        diskReadStarted.countDown()
        assert(resumeDiskRead.await(5, TimeUnit.SECONDS), "disk read was not released")
      }
      val readTask = new FutureTask[Int](() => {
        handle.acquireRead()
        try {
          leased.countDown()
          assert(startRead.await(5, TimeUnit.SECONDS), "reader was not started")
          if (positional) handle.readAt(0, target, 0, target.length)
          else handle.read(target, 0, target.length)
        } finally {
          handle.releaseRead()
        }
      })
      val closeTask = new FutureTask[Void](() => {
        handle.close()
        null
      })
      val reader = new Thread(readTask, "partial-file-blocked-disk-reader")
      val closer = new Thread(closeTask, "partial-file-blocked-disk-closer")
      reader.setDaemon(true)
      closer.setDaemon(true)
      try {
        handle.write(payload, 0, payload.length)
        handle.finishWrite()
        assert(!handle.isSpilled)
        reader.start()
        assert(leased.await(5, TimeUnit.SECONDS), "reader did not acquire its lease")
        handle.synchronized {
          // Wait until the reader blocks on the handle monitor in the resident branch, then spill
          // so its recheck falls through to disk I/O.
          startRead.countDown()
          waitUntil(reader.getState == Thread.State.BLOCKED, "reader did not reach the monitor")
          handle.spill()
          assert(handle.isSpilled)
          if (positional) {
            val fileReader = new RandomAccessFile(file, "r")
            setHandleField(handle, "randomAccessFile", Some(fileReader))
            val channel = mock[FileChannel]
            doAnswer(new Answer[java.lang.Integer] {
              override def answer(call: InvocationOnMock): java.lang.Integer = {
                awaitDiskReadRelease()
                fileReader.getChannel.read(
                  call.getArgument[ByteBuffer](0), call.getArgument[Long](1))
              }
            }).when(channel).read(any[ByteBuffer](), anyLong())
            setHandleField(handle, "fileChannel", Some(channel))
          } else {
            val input = new FileInputStream(file)
            setHandleField(handle, "fileInputStream", Some(input))
            setHandleField(handle, "bufferedInputStream", Some(new BufferedInputStream(input) {
              override def read(bytes: Array[Byte], offset: Int, length: Int): Int = {
                awaitDiskReadRelease()
                super.read(bytes, offset, length)
              }
            }))
          }
        }
        assert(diskReadStarted.await(5, TimeUnit.SECONDS), "disk read did not start")
        closer.start()
        closeTask.get(5, TimeUnit.SECONDS)
        assert(!handle.isPhysicallyClosed && file.isFile)

        resumeDiskRead.countDown()
        assert(readTask.get(5, TimeUnit.SECONDS) == payload.length)
        assert(target.sameElements(payload))
        assert(handle.isPhysicallyClosed && !file.exists())
      } finally {
        startRead.countDown()
        resumeDiskRead.countDown()
        cleanupHandleAfterWorkers(handle, file, reader, closer)
      }
    }
  }
}
