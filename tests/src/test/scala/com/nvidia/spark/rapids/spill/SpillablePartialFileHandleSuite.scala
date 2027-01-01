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

import java.io.{File, FileOutputStream, IOException}
import java.nio.ByteBuffer
import java.nio.channels.{ClosedChannelException, FileChannel}
import java.nio.file.Files
import java.util.Arrays
import java.util.concurrent.{CountDownLatch, ExecutionException, FutureTask, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicReference}

import ai.rapids.cudf.{HostMemoryBuffer, MemoryBuffer, PageableMemoryPool, PinnedMemoryPool}
import com.nvidia.spark.rapids.{HostAlloc, RapidsConf}
import com.nvidia.spark.rapids.Arm.withResource
import org.mockito.Mockito.mockStatic
import org.mockito.invocation.InvocationOnMock
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

class SpillablePartialFileHandleSuite extends AnyFunSuite with BeforeAndAfterEach {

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

  private def hostStore: SpillableHostStore = SpillFramework.stores.hostStore

  private def withRawBudget(budget: Long, pinned: Long = 0)(body: => Unit): Unit = {
    // Set the allocator's captured limits without changing native pools used by other suites.
    withResource(mockStatic(classOf[PageableMemoryPool])) { _ =>
      withResource(mockStatic(classOf[PinnedMemoryPool], (invocation: InvocationOnMock) => {
        if (invocation.getMethod.getName == "getTotalPoolSizeBytes") Long.box(pinned)
        else invocation.callRealMethod()
      })) { _ => HostAlloc.initialize(budget) }
    }
    try body finally HostAlloc.initialize(-1)
  }

  private def worker[T](name: String)(body: => T): (Thread, FutureTask[T]) = {
    val task = new FutureTask[T](() => body)
    val thread = new Thread(task, name)
    thread.setDaemon(true)
    (thread, task)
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

  test("MEMORY_WITH_SPILL mode: buffer expansion replaces the tracked capacity") {
    val tempFile = File.createTempFile("test-expansion-", ".tmp")
    withResource(SpillablePartialFileHandle.createMemoryWithSpill(
      initialCapacity = 64,
      maxBufferSize = testMaxBufferSize,
      memoryThreshold = 0.5,
      spillFile = tempFile,
      priority = 17L)) { handle =>
      val stale = hostStore.handlesInSpillOrder().next()
      val payload = Array.tabulate[Byte](200)(_.toByte)
      handle.write(payload, 0, 64)
      handle.write(payload, 64, 64)
      assert(hostStore.numHandles == 1 && hostStore.totalSize == 128L)
      handle.write(payload, 128, 72)
      assert(hostStore.numHandles == 1 && hostStore.totalSize == 256L)
      assert(hostStore.handlesInSpillOrder().next().taskPriority == 17L)
      handle.finishWrite()
      assert(stale.approxSizeInBytes == 64L && stale.spill() == 0L)
      assert(!handle.isSpilled)
      val readBuffer = new Array[Byte](payload.length)
      assert(handle.read(readBuffer, 0, readBuffer.length) == payload.length)
      assert(readBuffer.sameElements(payload))
      assert(hostStore.spill(1L) == 256L)
      assert(hostStore.numHandles == 0 && hostStore.totalSize == 0L)
      assertPayload(handle, payload)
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
      
      assert(hostStore.spill(1L) == 1024L)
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
      assert(hostStore.numHandles == 1)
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
      assert(hostStore.numHandles == 0)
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
      
      assert(hostStore.spill(1L) == 1024L)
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
      
      val testData = "Protected data".getBytes("UTF-8")
      handle.write(testData, 0, testData.length)
      assert(hostStore.numHandles == 1)
      assert(hostStore.spill(1L) == 0L, "Should not spill during write phase")
      assert(!handle.isSpilled)
      handle.finishWrite()
      assert(hostStore.spill(1L) == 1024L)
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
    withResource(SpillablePartialFileHandle.createFileOnly(tempFile)) { handle =>
      handle.openOutput = (file, append) => new FileOutputStream(file, append) {
        // Count logical bytes without writing gigabytes to the fixture.
        override def write(bytes: Array[Byte], offset: Int, length: Int): Unit = ()
      }
      val ignored = new Array[Byte](64 * 1024)
      val expectedLogicalSize = Int.MaxValue.toLong + 4096L
      var remaining = expectedLogicalSize
      while (remaining > 0) {
        val size = math.min(remaining, ignored.length.toLong).toInt
        handle.write(ignored, 0, size)
        remaining -= size
      }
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
      // Replace the host store so suite shutdown does not block on a store or handle lock that a
      // stuck worker may still hold.
      SpillFramework.stores.hostStore = new SpillableHostStore()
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
      assert(hostStore.numHandles == 0 && hostStore.totalSize == 0L)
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

  test("growth denied by the raw arena spills only the growing partial file") {
    withRawBudget(256, pinned = 1024) {
      val peerFile = File.createTempFile("test-growth-peer-", ".tmp")
      val file = File.createTempFile("test-growth-refusal-", ".tmp")
      withResource(SpillablePartialFileHandle.createMemoryWithSpill(64, 256, 0.5, peerFile)) {
        peer =>
          peer.write(3)
          peer.finishWrite()
          withResource(SpillablePartialFileHandle.createMemoryWithSpill(64, 256, 0.5, file,
            capacityHintProvider = Some((_, required) => required))) { handle =>
            val payload = Array.tabulate[Byte](192)(_.toByte)
            // 128 + 192 is below the aggregate threshold, but exceeds the raw arena.
            handle.write(payload, 0, 16)
            handle.write(payload, 16, 176)
            assert(handle.isSpilled && !peer.isSpilled && hostStore.totalSize == 64L)
            assertPayload(handle, payload)
          }
      }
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

  private def assertPayload(handle: SpillablePartialFileHandle, payload: Array[Byte]): Unit = {
    handle.finishWrite()
    val actual = new Array[Byte](payload.length)
    assert(handle.getTotalBytesWritten == payload.length)
    assert(handle.readAt(0L, actual, 0, actual.length) == actual.length)
    assert(actual.sameElements(payload))
  }

  test("growth rejects a projected peak equal to the threshold") {
    withRawBudget(512) {
      val file = File.createTempFile("test-peak-", ".tmp")
      withResource(SpillablePartialFileHandle.createMemoryWithSpill(64, 256, 0.5, file,
        syncWrites = true, capacityHintProvider = Some((_, required) => required))) { handle =>
        val payload = Array.tabulate[Byte](192)(_.toByte)
        assert(hostStore.totalSize == 64L)
        handle.write(payload, 0, 16)
        handle.write(payload, 16, 176)
        assert(handle.isSpilled && hostStore.totalSize == 0L)
        assertPayload(handle, payload)
      }
    }
  }

  test("growth keeps the exact-size allocation when only the hint cannot fit") {
    // With no pinned budget, the hint fails projection. With pinned budget, only raw refuses it.
    for (pinned <- Seq(0, 1024)) {
      withRawBudget(512, pinned) {
        val file = File.createTempFile("test-hint-", ".tmp")
        withResource(SpillablePartialFileHandle.createMemoryWithSpill(64, 512, 0.5, file,
          capacityHintProvider = Some((_, _) => 512L))) { handle =>
          val payload = Array.tabulate[Byte](128)(_.toByte)
          handle.write(payload, 0, 16)
          handle.write(payload, 16, 112)
          assert(!handle.isSpilled && hostStore.totalSize == 128L)
          assertPayload(handle, payload)
        }
      }
    }
  }

  test("invalid initial capacities are rejected before native allocation") {
    withRawBudget(4L * Int.MaxValue) {
      val file = File.createTempFile("test-invalid-capacity-", ".tmp")
      try {
        withResource(mockStatic(classOf[HostMemoryBuffer], (invocation: InvocationOnMock) => {
          if (invocation.getMethod.getName == "allocateRaw") fail("invalid buffer was allocated")
          invocation.callRealMethod()
        })) { _ =>
          for ((initial, max) <- Seq(0L -> 64L, 65L -> 64L,
              (Int.MaxValue.toLong + 1L) -> Long.MaxValue)) {
            assert(SpillablePartialFileHandle.tryCreateMemoryWithSpill(initial, max, 0.5, file)
              .isEmpty)
            assertThrows[IllegalArgumentException] {
              SpillablePartialFileHandle.createMemoryWithSpill(initial, max, 0.5, file)
            }
          }
        }
        assert(hostStore.numHandles == 0 && HostAlloc.getUsageRatio() == 0.0)
      } finally {
        file.delete()
      }
    }
  }

  for (afterSwap <- Seq(false, true)) {
    test(s"store close fences growth and frees both allocations (after swap: $afterSwap)") {
      withRawBudget(1024) {
        val store = hostStore
        val file = File.createTempFile("test-swap-shutdown-", ".tmp")
        val growing = new CountDownLatch(1)
        val resume = new CountDownLatch(1)
        def pauseGrowth(): Unit = {
          growing.countDown()
          assert(resume.await(5, TimeUnit.SECONDS))
        }
        val handle = SpillablePartialFileHandle.createMemoryWithSpill(64, 256, 0.99, file,
          capacityHintProvider = Some((_, required) => {
            if (!afterSwap) pauseGrowth()
            required
          }))
        val (writer, writeResult) = worker("growth-writer")(
          handle.write(new Array[Byte](128), 0, 128))
        val (closer, closeResult) = worker("growth-shutdown")(store.close())
        try {
          val old = store.handlesInSpillOrder().next()
          if (afterSwap) {
            HostAlloc.addEventHandler(old.host.get.asInstanceOf[HostMemoryBuffer],
              new MemoryBuffer.EventHandler {
                override def onClosed(refCount: Int): Unit = {
                  assert(refCount == 0)
                  pauseGrowth()
                }
              })
          }
          writer.start()
          assert(growing.await(5, TimeUnit.SECONDS))
          val tracked = store.handlesInSpillOrder().next()
          assert((tracked ne old) == afterSwap)
          assert(store.totalSize == (if (afterSwap) 128L else 64L))
          closer.start()
          waitUntil(closer.getState == Thread.State.WAITING,
            "store close did not wait for growth")
          resume.countDown()
          if (afterSwap) {
            writeResult.get(5, TimeUnit.SECONDS)
          } else {
            val failure = intercept[ExecutionException](writeResult.get(5, TimeUnit.SECONDS))
            assert(failure.getCause.isInstanceOf[IllegalStateException])
            assert(failure.getCause.getMessage.contains("closed"))
          }
          closeResult.get(5, TimeUnit.SECONDS)
          assert(handle.isPhysicallyClosed && !file.exists())
          assert(SpillablePartialFileHandle.tryCreateMemoryWithSpill(64, 256, 0.5, file).isEmpty)
          assert(store.numHandles == 0 && store.totalSize == 0L)
          assert(HostAlloc.getUsageRatio() == 0.0)
        } finally {
          resume.countDown()
          cleanupHandleAfterWorkers(handle, file, writer, closer)
        }
      }
    }
  }

  for (pressureFails <- Seq(false, true)) {
    test(s"commit waits for partial pressure output (pressure fails: $pressureFails)") {
      val file = File.createTempFile("test-partial-commit-", ".tmp")
      val handle = SpillablePartialFileHandle.createMemoryWithSpill(64, 64, 0.5, file)
      val payload = Array[Byte](1, 5, 7)
      val opened = new CountDownLatch(1)
      val resume = new CountDownLatch(1)
      val (pressure, spillResult) = worker("partial-pressure-spill")(hostStore.spill(1L))
      val (committer, commitResult) = worker("partial-commit")(handle.spillForCommit())
      try {
        handle.write(payload, 0, payload.length)
        handle.finishWrite()
        assert(!handle.isFileOnly && !handle.isSpilled)

        val firstOpen = new AtomicBoolean(true)
        val failure = new IOException("injected partial spill failure")
        handle.openOutput = (file, append) => {
          if (firstOpen.getAndSet(false)) new FileOutputStream(file, append) {
            override def getChannel(): FileChannel = {
              val channel = super.getChannel()
              assert(channel.write(ByteBuffer.wrap(payload, 0, 1)) == 1)
              if (pressureFails) {
                assert(channel.write(ByteBuffer.wrap(Array[Byte](42)), payload.length) == 1)
              }
              opened.countDown()
              assert(resume.await(5, TimeUnit.SECONDS))
              if (pressureFails) throw failure
              channel.position(0L)
              channel
            }
          } else new FileOutputStream(file, append)
        }
        pressure.start()
        assert(opened.await(5, TimeUnit.SECONDS))
        assert(file.length() != payload.length)
        committer.start()
        waitUntil(commitResult.isDone || committer.getState == Thread.State.WAITING,
          "commit did not reach the pressure-spill fence")
        assert(!commitResult.isDone)
        resume.countDown()
        if (pressureFails) {
          assert(intercept[ExecutionException](spillResult.get(5, TimeUnit.SECONDS))
            .getCause eq failure)
        } else {
          assert(spillResult.get(5, TimeUnit.SECONDS) == 64L)
        }
        assert(commitResult.get(5, TimeUnit.SECONDS) == (if (pressureFails) 3L else 0L))
        assert(Files.readAllBytes(file.toPath).sameElements(payload))
        assert(hostStore.numHandles == 0)
      } finally {
        resume.countDown()
        cleanupHandleAfterWorkers(handle, file, pressure, committer)
      }
    }
  }

  for (buffered <- Seq(false, true)) {
    test(s"failed final force keeps data unfinished (write-time spill: $buffered)") {
      val file = File.createTempFile("test-final-force-", ".tmp")
      val partial = if (buffered) {
        SpillablePartialFileHandle.createMemoryWithSpill(64, 64, 0.5, file, syncWrites = true)
      } else {
        SpillablePartialFileHandle.createFileOnly(file, syncWrites = true)
      }
      withResource(partial) { handle =>
        val payload = Array.tabulate[Byte](128)(_.toByte)
        handle.openOutput = (file, append) => {
          if (append) new FileOutputStream(file, true) {
            override def getChannel(): FileChannel = {
              assert(getFD.valid() && Files.readAllBytes(file.toPath).sameElements(payload))
              val channel = super.getChannel()
              channel.close()
              channel
            }
          } else new FileOutputStream(file)
        }
        handle.write(payload, 0, 16)
        handle.write(payload, 16, 112)
        assert(handle.isFileOnly == !buffered && handle.isSpilled == buffered)
        val failure = intercept[ClosedChannelException](handle.finishWrite())
        assert(intercept[ClosedChannelException](handle.finishWrite()) eq failure)
        assertThrows[IllegalStateException](handle.readAt(0L, new Array[Byte](1), 0, 1))
      }
    }
  }

  test("spillForCommit rejects unfinished and closed memory handles and returns zero for FILE_ONLY") {
    val file = File.createTempFile("test-commit-contract-", ".tmp")
    val unfinished = SpillablePartialFileHandle.createMemoryWithSpill(64, 64, 0.5, file)
    try {
      unfinished.write(1)
      assertThrows[IllegalStateException](unfinished.spillForCommit())
    } finally {
      unfinished.close()
    }

    val closedFile = File.createTempFile("test-commit-closed-", ".tmp")
    val closed = SpillablePartialFileHandle.createMemoryWithSpill(64, 64, 0.5, closedFile)
    closed.write(1)
    closed.finishWrite()
    closed.close()
    assertThrows[IllegalStateException](closed.spillForCommit())

    val fileOnlyFile = File.createTempFile("test-commit-file-only-", ".tmp")
    withResource(SpillablePartialFileHandle.createFileOnly(fileOnlyFile)) { handle =>
      handle.write(1)
      handle.finishWrite()
      assert(handle.spillForCommit() == 0L)
    }
  }

  test("createMemoryWithSpill falls back to spilled mode when the initial buffer is declined") {
    withRawBudget(64) {
      val file = File.createTempFile("test-declined-initial-", ".tmp")
      withResource(
        SpillablePartialFileHandle.createMemoryWithSpill(128, 128, 0.5, file)) { handle =>
        assert(handle.isMemoryBased)
        assert(handle.isSpilled)
        assert(hostStore.numHandles == 0)
        val payload = Array.tabulate[Byte](10)(i => (i + 1).toByte)
        handle.write(payload, 0, payload.length)
        handle.finishWrite()
        val actual = new Array[Byte](payload.length)
        assert(handle.readAt(0L, actual, 0, actual.length) == actual.length)
        assert(actual.sameElements(payload))
      }
    }
  }
}
