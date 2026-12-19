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

package com.nvidia.spark.rapids.spill

import java.io.{BufferedInputStream, BufferedOutputStream, File, FileInputStream, FileOutputStream,
  InputStream}
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.util.Arrays
import java.util.concurrent.{ConcurrentHashMap, CountDownLatch, CyclicBarrier, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger, AtomicReference}

import ai.rapids.cudf.{HostMemoryBuffer, PageableMemoryPool, PinnedMemoryPool}
import com.nvidia.spark.rapids.{HostAlloc, RapidsConf}
import com.nvidia.spark.rapids.Arm.withResource
import org.mockito.ArgumentMatchers.{any, anyLong}
import org.mockito.Mockito.{doAnswer, doThrow, inOrder, never, times, verify}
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

  test("MEMORY_WITH_SPILL mode: read after spill during read phase") {
    val tempFile = File.createTempFile("test-spill-during-read-", ".tmp")

    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 1024,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)) { handle =>
      
      // Write some test data
      val testData = new Array[Byte](500)
      (0 until 500).foreach(i => testData(i) = (i % 256).toByte)
      handle.write(testData, 0, testData.length)
      handle.finishWrite()
      
      assert(!handle.isSpilled, "Should not be spilled initially")
      
      // Read first half
      val firstHalf = new Array[Byte](250)
      val firstRead = handle.read(firstHalf, 0, 250)
      assert(firstRead == 250)
      
      // Manually spill after reading first half
      val spilledBytes = handle.spill()
      assert(spilledBytes == testData.length)
      assert(handle.isSpilled, "Should be spilled now")
      
      // Continue reading second half from spilled file
      val secondHalf = new Array[Byte](250)
      val secondRead = handle.read(secondHalf, 0, 250)
      assert(secondRead == 250)
      
      // Verify both halves are correct
      assert(firstHalf.sameElements(testData.slice(0, 250)))
      assert(secondHalf.sameElements(testData.slice(250, 500)))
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

  // ----- Closed read guards and grouped read leases --------------------------------------------

  /**
   * Asserts that `read` and `readAt` over the unread remainder of a closed handle throw
   * `ClosedPartialFileHandleException` with the expected message.
   */
  private def assertClosedReads(
      handle: SpillablePartialFileHandle,
      sequentialOffset: Int,
      readAtPosition: Int,
      totalBytes: Int): Unit = {
    val sequential = new Array[Byte](totalBytes - sequentialOffset)
    val readFailure = intercept[ClosedPartialFileHandleException] {
      handle.read(sequential, 0, sequential.length)
    }
    assertResult("Cannot read from a closed partial file handle")(readFailure.getMessage)
    val positional = new Array[Byte](totalBytes - readAtPosition)
    val readAtFailure = intercept[ClosedPartialFileHandleException] {
      handle.readAt(readAtPosition, positional, 0, positional.length)
    }
    assertResult("Cannot read from a closed partial file handle")(readAtFailure.getMessage)
  }

  test("closed read guard: MEMORY_WITH_SPILL resident read and readAt throw closed exception") {
    val tempFile = File.createTempFile("test-closed-resident-", ".tmp")
    val handle = SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 1024,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)
    val data = "resident handle closed mid-read".getBytes("UTF-8")
    try {
      handle.write(data, 0, data.length)
      handle.finishWrite()
      assert(!handle.isSpilled)
      val prefixLength = 5
      val prefix = new Array[Byte](prefixLength)
      assert(handle.read(prefix, 0, prefixLength) == prefixLength)
      handle.close()
      assert(handle.isPhysicallyClosed)
      assertClosedReads(handle, prefixLength, prefixLength, data.length)
    } finally {
      handle.close()
      if (tempFile.exists()) {
        tempFile.delete()
      }
    }
  }

  test("closed read guard: FILE_ONLY read and readAt throw closed exception") {
    val tempFile = File.createTempFile("test-closed-file-only-", ".tmp")
    val handle = SpillablePartialFileHandle.createFileOnly(tempFile)
    val data = "file only handle closed mid-read".getBytes("UTF-8")
    try {
      handle.write(data, 0, data.length)
      handle.finishWrite()
      val prefixLength = 4
      val prefix = new Array[Byte](prefixLength)
      assert(handle.read(prefix, 0, prefixLength) == prefixLength)
      handle.close()
      assert(handle.isPhysicallyClosed)
      assert(!tempFile.exists())
      assertClosedReads(handle, prefixLength, prefixLength, data.length)
    } finally {
      handle.close()
      if (tempFile.exists()) {
        tempFile.delete()
      }
    }
  }

  test("closed read guard: spilled handle read and readAt throw closed exception") {
    val tempFile = File.createTempFile("test-closed-spilled-", ".tmp")
    val handle = SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 1024,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)
    val data = "spilled handle closed mid-read".getBytes("UTF-8")
    try {
      handle.write(data, 0, data.length)
      handle.finishWrite()
      assert(handle.spill() == data.length)
      assert(handle.isSpilled)
      val prefixLength = 6
      val prefix = new Array[Byte](prefixLength)
      assert(handle.read(prefix, 0, prefixLength) == prefixLength)
      handle.close()
      assert(handle.isPhysicallyClosed)
      assert(!tempFile.exists())
      assertClosedReads(handle, prefixLength, prefixLength, data.length)
    } finally {
      handle.close()
      if (tempFile.exists()) {
        tempFile.delete()
      }
    }
  }

  test("closed read precedence: zero-length and out-of-range reads return -1 before closed guard") {
    val data = "closed precedence".getBytes("UTF-8")
    withFinishedFileOnlyHandle(data) { (handle, _) =>
      handle.close()
      assert(handle.isPhysicallyClosed)
      val buf = new Array[Byte](data.length)
      assert(handle.read(buf, 0, 0) == -1)
      assert(handle.readAt(0, buf, 0, 0) == -1)
      assert(handle.readAt(1, buf, 0, 0) == -1)
      assert(handle.readAt(-1, buf, 0, 1) == -1)
      assert(handle.readAt(data.length, buf, 0, 1) == -1)
      assert(handle.readAt(data.length + 5L, buf, 0, 1) == -1)
    }
  }

  test("closed read precedence: EOF and empty finished handles return -1 after close") {
    val data = "eof before closed".getBytes("UTF-8")
    withFinishedFileOnlyHandle(data) { (handle, _) =>
      val buf = new Array[Byte](data.length)
      assert(handle.read(buf, 0, data.length) == data.length)
      handle.close()
      assert(handle.read(buf, 0, 1) == -1)
      assert(handle.readAt(data.length.toLong, buf, 0, 1) == -1)
    }

    val emptyFile = File.createTempFile("test-closed-empty-", ".tmp")
    val emptyHandle = SpillablePartialFileHandle.createFileOnly(emptyFile)
    try {
      emptyHandle.finishWrite()
      emptyHandle.close()
      assert(emptyHandle.isPhysicallyClosed)
      val buf = new Array[Byte](1)
      assert(emptyHandle.read(buf, 0, 1) == -1)
      assert(emptyHandle.readAt(0, buf, 0, 1) == -1)
    } finally {
      emptyHandle.close()
      if (emptyFile.exists()) {
        emptyFile.delete()
      }
    }
  }

  test("closed read precedence: read before writeFinished throws IllegalStateException") {
    val tempFile = File.createTempFile("test-closed-unfinished-", ".tmp")
    val handle = SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 1024,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)
    val buf = new Array[Byte](4)
    try {
      handle.write(buf, 0, buf.length)
      handle.close()
      assert(handle.isPhysicallyClosed)
      val readFailure = intercept[IllegalStateException] {
        handle.read(buf, 0, buf.length)
      }
      assert(!readFailure.isInstanceOf[ClosedPartialFileHandleException])
      assertResult("Cannot read before write is finished")(readFailure.getMessage)
      val readAtFailure = intercept[IllegalStateException] {
        handle.readAt(0, buf, 0, buf.length)
      }
      assert(!readAtFailure.isInstanceOf[ClosedPartialFileHandleException])
      assertResult("Cannot read before write is finished")(readAtFailure.getMessage)
    } finally {
      handle.close()
      if (tempFile.exists()) {
        tempFile.delete()
      }
    }
  }

  test("acquireReadLeases deduplicates repeated handles") {
    withFinishedFileOnlyHandle() { (handle, tempFile) =>
      val lease = SpillablePartialFileHandle.acquireReadLeases(Seq(handle, handle))
      try {
        handle.close()
        assert(!handle.isPhysicallyClosed, "close must defer while the deduped lease is held")
        assert(tempFile.exists())
      } finally {
        lease.close()
      }
      assert(handle.isPhysicallyClosed, "release must close after the single deduped lease")
      assert(!tempFile.exists())
    }
  }

  test("acquireReadLeases close is idempotent and releases in reverse acquisition order") {
    val first = mock[SpillablePartialFileHandle]
    val second = mock[SpillablePartialFileHandle]
    val third = mock[SpillablePartialFileHandle]
    val lease = SpillablePartialFileHandle.acquireReadLeases(Seq(first, second, third))
    lease.close()
    lease.close()

    verify(first, times(1)).acquireRead()
    verify(second, times(1)).acquireRead()
    verify(third, times(1)).acquireRead()
    val order = inOrder(third, second, first)
    order.verify(third).releaseRead()
    order.verify(second).releaseRead()
    order.verify(first).releaseRead()
  }

  test("acquireReadLeases rolls back in reverse order and stops at the failed acquire") {
    val first = mock[SpillablePartialFileHandle]
    val second = mock[SpillablePartialFileHandle]
    val third = mock[SpillablePartialFileHandle]
    val fourth = mock[SpillablePartialFileHandle]
    val failure = new IllegalStateException("third acquire failed")
    doThrow(failure).when(third).acquireRead()

    val error = intercept[IllegalStateException] {
      SpillablePartialFileHandle.acquireReadLeases(Seq(first, second, third, fourth))
    }
    assert(error eq failure)
    val order = inOrder(first, second, third, fourth)
    order.verify(first).acquireRead()
    order.verify(second).acquireRead()
    order.verify(third).acquireRead()
    order.verify(second).releaseRead()
    order.verify(first).releaseRead()
    verify(third, never()).releaseRead()
    verify(fourth, never()).acquireRead()
    verify(fourth, never()).releaseRead()
  }

  test("lease release attempts every handle and suppresses later failures") {
    val first = mock[SpillablePartialFileHandle]
    val second = mock[SpillablePartialFileHandle]
    val third = mock[SpillablePartialFileHandle]
    val thirdFailure = new IllegalStateException("third release failed")
    val secondFailure = new IllegalStateException("second release failed")
    doThrow(thirdFailure).when(third).releaseRead()
    doThrow(secondFailure).when(second).releaseRead()

    val lease = SpillablePartialFileHandle.acquireReadLeases(Seq(first, second, third))
    val error = intercept[IllegalStateException](lease.close())
    assert(error eq thirdFailure)
    assertResult(List(secondFailure))(error.getSuppressed.toList)
    val order = inOrder(third, second, first)
    order.verify(third).releaseRead()
    order.verify(second).releaseRead()
    order.verify(first).releaseRead()

    lease.close()
    verify(first, times(1)).releaseRead()
    verify(second, times(1)).releaseRead()
    verify(third, times(1)).releaseRead()
  }

  test("withReadLeases preserves a primary failure when lease release fails") {
    val handle = mock[SpillablePartialFileHandle]
    val primary = new IllegalStateException("primary failure")
    val releaseFailure = new IllegalStateException("release failure")
    doThrow(releaseFailure).when(handle).releaseRead()

    val error = intercept[IllegalStateException] {
      SpillablePartialFileHandle.withReadLeases(Seq(handle)) {
        throw primary
      }
    }
    assert(error eq primary)
    assertResult(List(releaseFailure))(error.getSuppressed.toList)
  }

  test("withReadLeases propagates a release failure when the body succeeds") {
    val handle = mock[SpillablePartialFileHandle]
    val releaseFailure = new IllegalStateException("release failure")
    doThrow(releaseFailure).when(handle).releaseRead()

    val error = intercept[IllegalStateException] {
      SpillablePartialFileHandle.withReadLeases(Seq(handle)) { () }
    }
    assert(error eq releaseFailure)
  }

  test("read lease: acquireRead accepts a close request that is deferred by an active lease") {
    withFinishedFileOnlyHandle() { (handle, tempFile) =>
      handle.acquireRead()
      try {
        handle.close()
        assert(!handle.isPhysicallyClosed)
        handle.acquireRead()
        handle.releaseRead()
        assert(!handle.isPhysicallyClosed, "second lease must stay valid until released")
      } finally {
        handle.releaseRead()
      }
      assert(handle.isPhysicallyClosed)
      assert(!tempFile.exists())
    }
  }

  test("spill while leased: remainder reads from disk and close defers until lease release") {
    val tempFile = File.createTempFile("test-spill-while-leased-", ".tmp")
    val payload = new Array[Byte](4096)
    (0 until payload.length).foreach(i => payload(i) = (i * 31 + 7).toByte)
    val handle = SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = payload.length,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)
    val prefixLength = 1000
    val prefixRead = new CountDownLatch(1)
    val spillFinished = new CountDownLatch(1)
    val spillError = new AtomicReference[Throwable](null)
    val spiller = new Thread(() => {
      try {
        if (!prefixRead.await(5, TimeUnit.SECONDS)) {
          throw new IllegalStateException("prefix read did not complete")
        }
        handle.spill()
      } catch {
        case t: Throwable => spillError.set(t)
      } finally {
        spillFinished.countDown()
      }
    }, "partial-file-spill-while-leased")
    spiller.setDaemon(true)
    var lease: AutoCloseable = null
    try {
      handle.write(payload, 0, payload.length)
      handle.finishWrite()
      assert(!handle.isSpilled)
      lease = SpillablePartialFileHandle.acquireReadLeases(Seq(handle))

      spiller.start()
      val first = new Array[Byte](prefixLength)
      assert(handle.read(first, 0, prefixLength) == prefixLength)
      assert(Arrays.equals(first, payload.slice(0, prefixLength)))
      prefixRead.countDown()
      assert(spillFinished.await(5, TimeUnit.SECONDS), "spill did not finish")
      assert(spillError.get() == null, s"spill failed: ${spillError.get()}")
      assert(handle.isSpilled, "spill must be allowed while a read lease is held")

      handle.close()
      assert(!handle.isPhysicallyClosed, "lease must defer physical close")
      assert(tempFile.exists(), "spilled file must remain while leased")

      val rest = new Array[Byte](payload.length - prefixLength)
      var offset = 0
      while (offset < rest.length) {
        val bytesRead = handle.read(rest, offset, rest.length - offset)
        assert(bytesRead > 0, "unexpected EOF reading spilled remainder")
        offset += bytesRead
      }
      assert(Arrays.equals(rest, payload.slice(prefixLength, payload.length)))
      val positional = new Array[Byte](payload.length)
      assert(handle.readAt(0, positional, 0, positional.length) == positional.length)
      assert(Arrays.equals(positional, payload))

      lease.close()
      lease = null
      assert(handle.isPhysicallyClosed)
      assert(!tempFile.exists())
    } finally {
      prefixRead.countDown()
      if (lease != null) {
        try {
          lease.close()
        } catch {
          case _: Exception =>
        }
      }
      spiller.join(5000)
      handle.close()
      if (tempFile.exists()) {
        tempFile.delete()
      }
    }
  }

  private def setHandleField(
      handle: SpillablePartialFileHandle,
      name: String,
      value: AnyRef): Unit = {
    val field = classOf[SpillablePartialFileHandle].getDeclaredField(name)
    field.setAccessible(true)
    field.set(handle, value)
  }

  /** Replaces the handle's buffered input stream with one whose read blocks until released. */
  private def injectBlockingInputStream(
      handle: SpillablePartialFileHandle,
      tempFile: File,
      payload: Array[Byte],
      enteredRead: CountDownLatch,
      releaseRead: CountDownLatch): Unit = {
    val blockingInput = new InputStream {
      override def read(): Int =
        throw new UnsupportedOperationException("single-byte read is not used")

      override def read(bytes: Array[Byte], offset: Int, length: Int): Int = {
        enteredRead.countDown()
        if (!releaseRead.await(5, TimeUnit.SECONDS)) {
          throw new IllegalStateException("blocked read was not released")
        }
        val count = math.min(length, payload.length)
        System.arraycopy(payload, 0, bytes, offset, count)
        count
      }
    }
    setHandleField(handle, "fileInputStream", Some(new FileInputStream(tempFile)))
    setHandleField(handle, "bufferedInputStream",
      Some(new BufferedInputStream(blockingInput, 64 * 1024)))
  }

  /** Replaces the handle's file channel with a mock whose positional read blocks until released. */
  private def injectBlockingFileChannel(
      handle: SpillablePartialFileHandle,
      tempFile: File,
      payload: Array[Byte],
      enteredRead: CountDownLatch,
      releaseRead: CountDownLatch): Unit = {
    assert(tempFile.isFile, "handle backing file must exist before the disk read")
    val channel = mock[FileChannel]
    doAnswer(new Answer[java.lang.Integer] {
      override def answer(invocation: InvocationOnMock): java.lang.Integer = {
        val buffer = invocation.getArgument[ByteBuffer](0)
        enteredRead.countDown()
        if (!releaseRead.await(5, TimeUnit.SECONDS)) {
          throw new IllegalStateException("blocked read was not released")
        }
        val count = math.min(buffer.remaining(), payload.length)
        buffer.put(payload, 0, count)
        java.lang.Integer.valueOf(count)
      }
    }).when(channel).read(any[ByteBuffer](), anyLong())
    setHandleField(handle, "fileChannel", Some(channel))
  }

  /**
   * Injects a blocking disk read on a leased handle after a late spill, then asserts that
   * close() returns without waiting for the blocked read while the lease defers physical close,
   * that the read completes with the payload, and that releasing the lease deletes the file.
   */
  private def verifyBlockedDiskReadDoesNotHoldHandleMonitor(
      injectBlockingReader: (SpillablePartialFileHandle, File, Array[Byte],
        CountDownLatch, CountDownLatch) => Unit)(
      readOperation: (SpillablePartialFileHandle, Array[Byte]) => Int): Unit = {
    val tempFile = File.createTempFile("test-blocked-disk-read-", ".tmp")
    val payload = "blocked disk read payload".getBytes("UTF-8")
    val handle = SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 1024,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile)
    val enteredRead = new CountDownLatch(1)
    val releaseRead = new CountDownLatch(1)
    val target = new Array[Byte](payload.length)
    val readResult = new AtomicInteger(-1)
    val readError = new AtomicReference[Throwable](null)
    val closeReturned = new CountDownLatch(1)
    val closeError = new AtomicReference[Throwable](null)
    var readerThread: Thread = null
    var closeThread: Thread = null
    var lease: AutoCloseable = null
    try {
      handle.write(payload, 0, payload.length)
      handle.finishWrite()
      assert(!handle.isSpilled)
      lease = SpillablePartialFileHandle.acquireReadLeases(Seq(handle))
      injectBlockingReader(handle, tempFile, payload, enteredRead, releaseRead)

      readerThread = new Thread(() => {
        try {
          readResult.set(readOperation(handle, target))
        } catch {
          case t: Throwable => readError.set(t)
        }
      }, "partial-file-blocked-disk-reader")
      readerThread.setDaemon(true)

      // Hold the monitor so the reader's fast spill check sees a resident handle and blocks on
      // the monitor. Spill while still holding it so the recheck must drop the monitor before
      // doing disk I/O.
      handle.synchronized {
        readerThread.start()
        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
        while (readerThread.getState != Thread.State.BLOCKED &&
            System.nanoTime() < deadline) {
          Thread.`yield`()
        }
        assert(readerThread.getState == Thread.State.BLOCKED,
          s"reader did not block on the handle monitor, state=${readerThread.getState}")
        assert(handle.spill() == payload.length)
      }
      assert(enteredRead.await(5, TimeUnit.SECONDS), "disk read did not start")

      closeThread = new Thread(() => {
        try {
          handle.close()
        } catch {
          case t: Throwable => closeError.set(t)
        } finally {
          closeReturned.countDown()
        }
      }, "partial-file-blocked-disk-closer")
      closeThread.setDaemon(true)
      closeThread.start()
      assert(closeReturned.await(5, TimeUnit.SECONDS),
        "close() blocked behind an in-progress disk read")
      assert(closeError.get() == null, s"close failed: ${closeError.get()}")
      assert(!handle.isPhysicallyClosed, "lease must defer physical close")
      assert(tempFile.exists(), "spill file must stay alive while the lease is held")

      releaseRead.countDown()
      readerThread.join(5000)
      assert(!readerThread.isAlive, "reader did not finish")
      assert(readError.get() == null, s"read failed: ${readError.get()}")
      assert(readResult.get() == payload.length)
      assert(Arrays.equals(target, payload))

      lease.close()
      lease = null
      assert(handle.isPhysicallyClosed, "physical close must run after the lease releases")
      assert(!tempFile.exists(), "deferred close must delete the spill file")
      closeThread.join(5000)
      assert(!closeThread.isAlive, "closer did not finish")
    } finally {
      releaseRead.countDown()
      if (lease != null) {
        try {
          lease.close()
        } catch {
          case _: Exception =>
        }
      }
      if (readerThread != null) {
        readerThread.join(5000)
      }
      if (closeThread != null) {
        closeThread.join(5000)
      }
      handle.close()
      if (tempFile.exists()) {
        tempFile.delete()
      }
    }
  }

  test("blocked disk read() on late spill does not block close() while lease is held") {
    verifyBlockedDiskReadDoesNotHoldHandleMonitor(
      (h, f, p, e, r) => injectBlockingInputStream(h, f, p, e, r)) { (handle, out) =>
      handle.read(out, 0, out.length)
    }
  }

  test("blocked disk readAt() on late spill does not block close() while lease is held") {
    verifyBlockedDiskReadDoesNotHoldHandleMonitor(
      (h, f, p, e, r) => injectBlockingFileChannel(h, f, p, e, r)) { (handle, out) =>
      handle.readAt(0, out, 0, out.length)
    }
  }
}
