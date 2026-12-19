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

import java.io.{BufferedInputStream, BufferedOutputStream, File, FileInputStream, FileOutputStream, IOException, RandomAccessFile}
import java.nio.ByteBuffer
import java.nio.channels.FileChannel

import scala.collection.mutable.ArrayBuffer
import scala.util.control.NonFatal

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.HostAlloc

import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.GpuTaskMetrics
import org.apache.spark.sql.rapids.execution.TrampolineUtil

/**
 * Thrown when a read or read lease targets a physically closed partial file handle. Only this
 * expected close race is mapped to missing shuffle data; other failures must stay visible.
 */
final class ClosedPartialFileHandleException
    extends IllegalStateException("Cannot read from a closed partial file handle")

/**
 * A spillable handle for partial files with a unified write/read interface for file-based and
 * memory-based (with spill support) storage.
 *
 * The handle supports two storage modes: file-based from the start (`FILE_ONLY`, used when memory
 * is scarce) and a host memory buffer with automatic spill support (`MEMORY_WITH_SPILL`, used
 * when memory is sufficient).
 *
 * Features:
 * - Unified write/read interface regardless of storage mode
 * - Protection from spill during write phase
 * - Sequential read support to avoid frequent stream open/close
 * - Automatic transition from memory to disk when spilled
 * - Dynamic buffer expansion when capacity is exceeded (up to configured max limit)
 * - Automatic fallback to file when expansion fails or conditions not met
 * - Predictive capacity sizing via optional hint provider
 *
 * @param storageMode Whether to use FILE_ONLY or MEMORY_WITH_SPILL
 * @param file File to use for FILE_ONLY mode or as spill target for MEMORY_WITH_SPILL
 * @param initialCapacity Initial capacity for buffer allocation (MEMORY_WITH_SPILL only)
 * @param maxBufferSize Maximum buffer size before spilling to disk
 * @param memoryThreshold Host memory usage threshold for buffer expansion decisions
 * @param priority Spill priority for memory-based mode
 * @param syncWrites Whether to force outstanding writes to disk
 * @param bufferedOutputStreamFactory Creates buffered streams for file writes
 * @param capacityHintProvider Optional `(currentBytesWritten, requiredCapacity) =>
 *                             suggestedCapacity` function; expansion uses the hint instead of
 *                             doubling, which supports predictive sizing from write statistics
 */
class SpillablePartialFileHandle private (
    storageMode: PartialFileStorageMode.Value,
    file: File,
    initialCapacity: Long,
    maxBufferSize: Long,
    memoryThreshold: Double,
    priority: Long,
    syncWrites: Boolean,
    bufferedOutputStreamFactory: FileOutputStream => BufferedOutputStream,
    capacityHintProvider: Option[(Long, Long) => Long])
  extends HostSpillableHandle[ai.rapids.cudf.HostMemoryBuffer] with Logging {

  // State management
  @volatile private var spilledToDisk: Boolean = false
  override private[spill] var host: Option[ai.rapids.cudf.HostMemoryBuffer] = None
  override val approxSizeInBytes: Long = initialCapacity

  // Track current buffer capacity (can grow via expansion)
  private var currentBufferCapacity: Long = initialCapacity

  // Protect from spill during write phase
  @volatile private var protectedFromSpill: Boolean = true
  @volatile private var writeFinished: Boolean = false

  // Track if disk write savings have been recorded (to avoid double counting)
  @volatile private var diskWriteSavingsRecorded: Boolean = false

  // Behavior counters for statistics reporting
  @volatile private var expansionCount: Int = 0
  @volatile private var spillCount: Int = 0

  // Shuffle read-lease reference counting. Active consumers (retained buffers, input streams,
  // Netty file regions, and the partial-file merge) hold leases so the physical close can be
  // deferred until they finish. Guarded by this handle's monitor; `closed` (from StoreHandle)
  // marks the physical close.
  private var readRefCount: Int = 0
  private var closeRequested: Boolean = false
  // Guarded by this handle's monitor. Set during write() so doClose() waits before freeing `host`
  // without holding this monitor across expandBuffer()/HostAlloc (which can trigger spill scans).
  private var writeInProgress: Boolean = false

  // Write state
  private var writePosition: Long = 0L
  private var fileOutputStream: Option[FileOutputStream] = None
  private var bufferedOutputStream: Option[BufferedOutputStream] = None

  // Read state (for sequential read() method)
  private var readPosition: Long = 0L
  private var fileInputStream: Option[FileInputStream] = None
  private var bufferedInputStream: Option[BufferedInputStream] = None
  private var totalBytesWritten: Long = 0L

  // Random access read state (for concurrent readAt() method)
  private var randomAccessFile: Option[RandomAccessFile] = None
  private var fileChannel: Option[FileChannel] = None

  // Initialize host buffer for MEMORY_WITH_SPILL mode
  if (storageMode == PartialFileStorageMode.MEMORY_WITH_SPILL) {
    try {
      val buffer = ai.rapids.cudf.HostMemoryBuffer.allocate(initialCapacity, false)
      host = Some(buffer)
      currentBufferCapacity = initialCapacity
      this.taskPriority = priority
      SpillFramework.stores.hostStore.trackNoSpill(this)
    } catch {
      case e: Exception =>
        logWarning(s"Failed to allocate initial buffer of $initialCapacity bytes, " +
          s"falling back to file-based storage", e)
        // Close the buffer if it was allocated before the failure so it isn't leaked.
        host.foreach(_.close())
        host = None
        spilledToDisk = true
        currentBufferCapacity = 0L
    }
  }

  /** True when I/O uses the file: FILE_ONLY mode or after spilling. */
  private def shouldUseFile: Boolean = {
    storageMode == PartialFileStorageMode.FILE_ONLY || spilledToDisk
  }

  /**
   * Grow the host buffer to hold at least `requiredCapacity` bytes, using the hint provider when
   * present and doubling otherwise. Spills to the file instead when the required capacity exceeds
   * `maxBufferSize` or `Int.MaxValue`, when host memory usage is not below `memoryThreshold`, or
   * when allocating or copying the larger buffer fails.
   *
   * @param requiredCapacity the minimum capacity needed
   * @return true if the buffer was expanded, false if the handle spilled to the file instead
   */
  private def expandBuffer(requiredCapacity: Long): Boolean = {
    host match {
      case Some(currentBuffer) =>
        val oldCapacity = currentBufferCapacity

        var newCapacity = capacityHintProvider match {
          case Some(provider) =>
            val hintedCapacity = provider(writePosition, requiredCapacity)
            val boundedHint = math.max(hintedCapacity, requiredCapacity)
            logDebug(s"Capacity hint provider suggested $hintedCapacity bytes, " +
              s"bounded to $boundedHint bytes (required=$requiredCapacity)")
            boundedHint
          case None =>
            // Fallback: keep doubling until >= requiredCapacity
            var cap = oldCapacity
            while (cap < requiredCapacity && cap < maxBufferSize) {
              cap = math.min(cap * 2, maxBufferSize)
            }
            cap
        }

        newCapacity = math.min(newCapacity, maxBufferSize)

        if (newCapacity < requiredCapacity) {
          logDebug(s"Buffer expansion cannot meet required capacity " +
            s"(need $requiredCapacity bytes, max limit is $maxBufferSize bytes), " +
            s"spilling to disk")
          spillBufferToFileAndSwitch(currentBuffer)
          return false
        }

        // Check if new capacity exceeds limit (should not happen due to math.min)
        if (newCapacity > maxBufferSize) {
          logDebug(s"Buffer expansion would exceed configured limit " +
            s"(need $newCapacity bytes, limit is $maxBufferSize bytes), spilling to disk")
          spillBufferToFileAndSwitch(currentBuffer)
          return false
        }

        // Check for Int.MaxValue limit due to ByteBuffer constraints
        if (newCapacity > Int.MaxValue) {
          logDebug(s"Buffer expansion would exceed ByteBuffer limit (Int.MaxValue) " +
            s"required by buffer.asByteBuffer() used during spill " +
            s"(need $newCapacity bytes, limit is ${Int.MaxValue} bytes), spilling to disk")
          spillBufferToFileAndSwitch(currentBuffer)
          return false
        }

        if (!HostAlloc.isUsageBelowThreshold(memoryThreshold)) {
          logDebug(s"Memory usage above ${memoryThreshold * 100}% threshold, " +
            s"spilling to disk instead of expanding")
          spillBufferToFileAndSwitch(currentBuffer)
          return false
        }

        // Spill currentBuffer only if newBuffer never took ownership; closeOnExcept closes any
        // partial allocation above.
        val newBufferOpt = try {
          // Allocate new larger buffer outside this handle's monitor so spill selection
          // triggered by HostAlloc cannot cycle with another handle's monitor.
          val allocated = ai.rapids.cudf.HostMemoryBuffer.allocate(newCapacity, false)
          closeOnExcept(allocated) { _ =>
            allocated.copyFromHostBuffer(0, currentBuffer, 0, writePosition)
          }
          Some(allocated)
        } catch {
          case e: Exception =>
            logDebug(s"Failed to allocate buffer of $newCapacity bytes, " +
              s"spilling to disk", e)
            spillBufferToFileAndSwitch(currentBuffer)
            None
        }
        newBufferOpt match {
          case Some(newBuffer) =>
            // Remove old buffer tracking and swap host reference before closing old buffer
            SpillFramework.removeFromHostStore(this)
            synchronized {
              host = Some(newBuffer)
              currentBufferCapacity = newCapacity
            }
            currentBuffer.close()
            SpillFramework.stores.hostStore.trackNoSpill(this)

            expansionCount += 1
            logDebug(s"Expanded buffer from $oldCapacity to $newCapacity bytes " +
              s"(required $requiredCapacity bytes)")
            true
          case None =>
            false
        }
      case None =>
        throw new IllegalStateException(SpillablePartialFileHandle.HOST_BUFFER_NULL_MSG)
    }
  }


  /**
   * Spill current buffer content to file and switch to file-based mode.
   * Called when buffer expansion fails or capacity cannot grow further.
   */
  private def spillBufferToFileAndSwitch(
      buffer: ai.rapids.cudf.HostMemoryBuffer): Unit = {
    // Defensive check: writePosition should not exceed Int.MaxValue
    // because expandBuffer() limits buffer size to Int.MaxValue
    require(writePosition <= Int.MaxValue,
      s"Cannot spill buffer larger than Int.MaxValue: $writePosition bytes")

    // Write current buffer content to file
    withResource(new FileOutputStream(file)) { fos =>
      val channel = fos.getChannel
      val bb = buffer.asByteBuffer()
      bb.limit(writePosition.toInt)
      while (bb.hasRemaining) {
        channel.write(bb)
      }
      if (syncWrites) {
        channel.force(true)
      }
    }

    // Release buffer and switch to file mode
    SpillFramework.removeFromHostStore(this)
    synchronized {
      host = None
      spilledToDisk = true
    }
    buffer.close()
    spillCount += 1

    logDebug(s"Spilled buffer to ${file.getAbsolutePath} during write " +
      s"($writePosition bytes), continuing write to file")
  }

  private def withActiveWrite(body: => Unit): Unit = {
    synchronized {
      if (closed || closeRequested) {
        throw new IllegalStateException("Partial file handle is closed")
      }
      if (writeFinished) {
        throw new IllegalStateException("Write phase already finished")
      }
      writeInProgress = true
    }
    try {
      body
    } finally {
      synchronized {
        writeInProgress = false
        notifyAll()
      }
    }
  }

  /**
   * Write a single byte to the partial file.
   * Coordinates with close()/doClose() via `writeInProgress` so the backing HostMemoryBuffer
   * cannot be freed mid-write without holding the handle monitor across HostAlloc calls.
   */
  def write(b: Int): Unit = withActiveWrite(writeByteInternal(b))

  private def writeByteInternal(b: Int): Unit = {
    if (shouldUseFile) {
      // FILE_ONLY mode or spilled: write to file
      ensureFileOutputStreamOpen()
      bufferedOutputStream.get.write(b)
      writePosition += 1
    } else {
      // MEMORY_WITH_SPILL mode: write to buffer (protected from spill)
      host match {
        case Some(_) =>
          // Check if buffer needs expansion
          val requiredCapacity = writePosition + 1
          if (requiredCapacity > currentBufferCapacity) {
            val expanded = expandBuffer(requiredCapacity)
            // After expansion, may have spilled to file, retry in file branch
            if (!expanded) {
              writeByteInternal(b)
              return
            }
          }
          // Write to buffer (may be new buffer after expansion)
          host.get.setByte(writePosition, b.toByte)
          writePosition += 1
        case None =>
          throw new IllegalStateException(SpillablePartialFileHandle.HOST_BUFFER_NULL_MSG)
      }
    }
  }

  /**
   * Write bytes to the partial file.
   * Coordinates with close()/doClose() via `writeInProgress` so the backing HostMemoryBuffer
   * cannot be freed mid-write without holding the handle monitor across HostAlloc calls.
   */
  def write(bytes: Array[Byte], offset: Int, length: Int): Unit =
    withActiveWrite(writeBytesInternal(bytes, offset, length))

  private def writeBytesInternal(bytes: Array[Byte], offset: Int, length: Int): Unit = {
    if (shouldUseFile) {
      // FILE_ONLY mode or spilled: write to file
      ensureFileOutputStreamOpen()
      bufferedOutputStream.get.write(bytes, offset, length)
      writePosition += length
    } else {
      // MEMORY_WITH_SPILL mode: write to buffer (protected from spill)
      host match {
        case Some(_) =>
          // Check if buffer needs expansion
          val requiredCapacity = writePosition + length
          if (requiredCapacity > currentBufferCapacity) {
            logDebug(s"Buffer expansion needed: writePos=$writePosition, length=$length, " +
              s"required=$requiredCapacity, current=$currentBufferCapacity")
            val expanded = expandBuffer(requiredCapacity)
            // After expansion, may have spilled to file, retry in file branch
            if (!expanded) {
              writeBytesInternal(bytes, offset, length)
              return
            }
            logDebug(s"After expansion: currentCapacity=$currentBufferCapacity, " +
              s"bufferLength=${host.get.getLength}")
          }
          // Write to buffer (may be new buffer after expansion)
          host.get.setBytes(writePosition, bytes, offset, length)
          writePosition += length
        case None =>
          throw new IllegalStateException(SpillablePartialFileHandle.HOST_BUFFER_NULL_MSG)
      }
    }
  }

  /**
   * Finish write phase and enable spilling.
   * After this call, no more writes are allowed but reads can proceed.
   */
  def finishWrite(): Unit = {
    // Extract streams under lock, close them outside
    val (bos, fos) = synchronized {
      while (writeInProgress) {
        wait()
      }
      if (writeFinished) {
        return
      }

      writeFinished = true
      totalBytesWritten = writePosition
      protectedFromSpill = false

      val b = bufferedOutputStream
      val f = fileOutputStream
      bufferedOutputStream = None
      fileOutputStream = None
      (b, f)
    }

    // Close streams outside lock (IO operations can be slow)
    bos.foreach { s =>
      s.flush()
      s.close()
    }
    fos.foreach(_.close())
  }

  /**
   * Read bytes from the partial file sequentially, returning the number of bytes read or -1 at
   * EOF or for a zero-length read. Reading before `finishWrite()` throws IllegalStateException,
   * and `length` must be non-negative. Not thread-safe: designed for single-threaded sequential
   * reads in the shuffle merge phase (see `RapidsShuffleInternalManagerBase.mergePartialFiles`).
   *
   * Internal synchronization only coordinates with spill and close state, not concurrent reads.
   * Disk open/seek/read run outside the handle monitor and rely on the caller holding a read
   * lease to defer `close()` while the read is in flight. EOF and zero-length reads return -1
   * before the closed check; a valid unread range on a physically closed handle throws
   * `ClosedPartialFileHandleException`.
   */
  def read(bytes: Array[Byte], offset: Int, length: Int): Int = {
    if (!writeFinished) {
      throw new IllegalStateException("Cannot read before write is finished")
    }

    if (readPosition >= totalBytesWritten) {
      return -1  // EOF
    }

    val actualLength = SpillablePartialFileHandle.boundedReadLengthAsInt(
      length, totalBytesWritten - readPosition)
    if (actualLength <= 0) {
      return -1
    }

    def readFromFile(): Int = {
      // The caller's read lease defers close(), so the file open/seek/read below can run
      // without holding this handle's monitor.
      if (isPhysicallyClosed) {
        throw new ClosedPartialFileHandleException
      }
      ensureFileInputStreamOpen()
      val bytesRead = bufferedInputStream.get.read(bytes, offset, actualLength)
      if (bytesRead > 0) {
        readPosition += bytesRead
      }
      bytesRead
    }

    // FILE_ONLY mode or already spilled: read from file directly
    if (shouldUseFile) {
      return readFromFile()
    }

    // MEMORY_WITH_SPILL mode: need to coordinate with spill()
    // Fast check without lock
    if (spilledToDisk) {
      return readFromFile()
    }

    // Try to read from memory buffer with lock protection
    val readFromDisk = synchronized {
      if (closed) {
        throw new ClosedPartialFileHandleException
      }
      if (spilledToDisk) {
        // Spilled while waiting for lock, read from file after dropping the lock
        // (file is guaranteed to be complete before spilledToDisk is set)
        true
      } else {
        // Still in memory, read with lock held to prevent concurrent spill
        host match {
          case Some(buffer) =>
            buffer.getBytes(bytes, offset, readPosition, actualLength)
            readPosition += actualLength
            false
          case None =>
            throw new IllegalStateException(
              "Host buffer is null but spilledToDisk is false")
        }
      }
    }
    if (readFromDisk) {
      readFromFile()
    } else {
      actualLength
    }
  }

  /**
   * Read bytes from a specific position into a byte array. Thread-safe for concurrent reads.
   * Reading before `finishWrite()` throws IllegalStateException, and `length` must be
   * non-negative.
   *
   * This is the primary read interface for this handle, used by:
   * - MultiSegmentInputStream for streaming reads
   * - MultiSegmentFileRegion for network transfer
   * - nioByteBuffer() for ManagedBuffer interface
   *
   * Disk open/read run outside the handle monitor and rely on the caller holding a read lease to
   * defer `close()` while the read is in flight. Out-of-range positions, EOF, and zero-length
   * reads return -1 before the closed check; a valid unread range on a physically closed handle
   * throws `ClosedPartialFileHandleException`.
   *
   * @param position starting position to read from (0-based)
   * @param bytes destination buffer
   * @param offset offset in destination buffer
   * @param length number of bytes to read (non-negative)
   * @return number of bytes actually read, or -1 if position is negative,
   *         position >= totalBytesWritten, or length is 0
   */
  def readAt(position: Long, bytes: Array[Byte], offset: Int, length: Int): Int = {
    if (!writeFinished) {
      throw new IllegalStateException("Cannot read before write is finished")
    }

    if (position < 0 || position >= totalBytesWritten) {
      return -1
    }

    val actualLength = SpillablePartialFileHandle.boundedReadLengthAsInt(
      length, totalBytesWritten - position)
    if (actualLength <= 0) {
      return -1
    }

    def readFromFileChannel(): Int = {
      // The caller's read lease defers close(), so the channel open/read below can run
      // without holding this handle's monitor.
      if (isPhysicallyClosed) {
        throw new ClosedPartialFileHandleException
      }
      ensureFileChannelOpen()
      val buf = ByteBuffer.wrap(bytes, offset, actualLength)
      fileChannel.get.read(buf, position)
    }

    // FILE_ONLY mode or already spilled: read from file directly
    if (shouldUseFile) {
      return readFromFileChannel()
    }

    // MEMORY_WITH_SPILL mode: need to coordinate with spill()
    // Fast check without lock
    if (spilledToDisk) {
      return readFromFileChannel()
    }

    // Try to read from memory buffer with lock protection
    val readFromDisk = synchronized {
      if (closed) {
        throw new ClosedPartialFileHandleException
      }
      if (spilledToDisk) {
        // Spilled while waiting for lock, read from file after dropping the lock
        // (file is guaranteed to be complete before spilledToDisk is set)
        true
      } else {
        // Still in memory, read with lock held to prevent concurrent spill
        host match {
          case Some(buffer) =>
            buffer.getBytes(bytes, offset, position, actualLength)
            false
          case None =>
            throw new IllegalStateException(
              "Host buffer is null but spilledToDisk is false")
        }
      }
    }
    if (readFromDisk) {
      readFromFileChannel()
    } else {
      actualLength
    }
  }

  // Guards lazy creation of the random-access read channel. Kept separate from the handle monitor
  // so opening the file never holds the monitor that close()/doClose() need.
  private val readChannelLock = new Object

  /**
   * Ensure the FileChannel is open for random access reading. Opening the file is disk I/O and
   * runs outside the handle monitor; callers are serialized on `readChannelLock`, and a read lease
   * defers close() while the channel is in use.
   */
  private def ensureFileChannelOpen(): Unit = readChannelLock.synchronized {
    if (fileChannel.isEmpty) {
      val raf = new RandomAccessFile(file, "r")
      randomAccessFile = Some(raf)
      fileChannel = Some(raf.getChannel)
    }
  }

  /**
   * Get total bytes written to this partial file.
   */
  def getTotalBytesWritten: Long = totalBytesWritten

  /** Check if this handle is using MEMORY_WITH_SPILL mode. */
  def isMemoryBased: Boolean = storageMode == PartialFileStorageMode.MEMORY_WITH_SPILL

  /**
   * Check if memory-based data has been spilled to disk.
   * Always returns false for FILE_ONLY mode.
   */
  def isSpilled: Boolean = spilledToDisk

  /**
   * Check if this handle was created in FILE_ONLY mode.
   */
  def isFileOnly: Boolean = storageMode == PartialFileStorageMode.FILE_ONLY

  /**
   * Get the number of buffer expansions that occurred.
   */
  def getExpansionCount: Int = expansionCount

  /**
   * Get the number of times data was spilled to disk.
   */
  def getSpillCount: Int = spillCount

  /**
   * Override `spillable` to add write-phase protection and current-state checks. Since
   * `approxSizeInBytes` is a fixed val, the actual state is checked here. No lock is needed:
   * `protectedFromSpill` and `spilledToDisk` are volatile.
   */
  override private[spill] def spillable: Boolean = {
    !protectedFromSpill && !spilledToDisk && super.spillable && host.nonEmpty
  }

  // Flag to prevent concurrent spill attempts (only accessed within synchronized blocks)
  private var spillInProgress: Boolean = false

  /** Spill the memory buffer to disk as part of the shuffle commit. */
  def spillForCommit(): Long = {
    spillInternal(commit = true)
  }

  /** Spill the memory buffer to disk under memory pressure. */
  override def spill(): Long = {
    spillInternal(commit = false)
  }

  /**
   * Spill this handle to disk. When `commit` is false, the spill is caused by memory pressure
   * and its time and bytes are recorded in the spill metrics; commit spills are not.
   *
   * All state checks and transitions run under the handle monitor; the file I/O runs outside it
   * so `read()` can still read the memory buffer during the write.
   *
   * @param commit true for a shuffle commit spill, which skips spill metric accounting
   * @return the number of bytes written to disk, or 0 if spilling was skipped
   */
  private def spillInternal(commit: Boolean): Long = {
    if (storageMode != PartialFileStorageMode.MEMORY_WITH_SPILL) {
      return 0L  // Nothing to spill for FILE_ONLY mode
    }

    // Check all conditions under lock (following SpillFramework pattern)
    val bufferToSpill = synchronized {
      if (spilledToDisk || spillInProgress || !writeFinished) {
        return 0L
      }

      host match {
        case Some(buffer) =>
          spillInProgress = true
          buffer
        case None =>
          return 0L  // Already spilled
      }
    }


    if (commit) {
      doSpill(bufferToSpill)
    } else {
      // Memory-pressure spill: time doSpill here because it is not part of the shuffle commit.
      GpuTaskMetrics.get.spillToDiskTime {
        doSpill(bufferToSpill)
      }
    }

    // Finalize spill under lock - now we close the buffer
    synchronized {
      spillInProgress = false
      notifyAll()  // Wake up any waiting doClose()

      // Check if doClose() already released the buffer while we were doing IO
      if (host.isEmpty) {
        // Buffer was already closed, nothing more to do
        return 0L
      }

      spilledToDisk = true
      spillCount += 1
      SpillFramework.removeFromHostStore(this)
      bufferToSpill.close()
      host = None

      if (!commit) {
        // if we are not committing, we want to account for these bytes
        // in the spill to disk metric, otherwise we are going to account
        // for them in the shuffle write metric.
        TrampolineUtil.incTaskMetricsDiskBytesSpilled(totalBytesWritten)
      }

      logDebug(s"Spilled to ${file.getAbsolutePath} " +
        s"($totalBytesWritten bytes)")

      totalBytesWritten
    }
  }

  // Performs I/O outside the lock; read() can still access the buffer while this runs.
  // Only called from spillInternal.
  private def doSpill(bufferToSpill: HostMemoryBuffer): Unit = {
    try {
      val fos = new FileOutputStream(file)
      try {
        val channel = fos.getChannel
        val bb = bufferToSpill.asByteBuffer()
        bb.limit(totalBytesWritten.toInt)
        while (bb.hasRemaining) {
          channel.write(bb)
        }
        if (syncWrites) {
          channel.force(true)
        }
      } finally {
        fos.close()
      }
    } catch {
      case e: Exception =>
        // I/O failed: clear spillInProgress, wake waiters, and propagate.
        synchronized {
          spillInProgress = false
          notifyAll() // Wake up any waiting doClose()
        }
        throw e
    }
  }

  /**
   * Ensure file output stream is open for writing.
   * No lock needed: write() is single-threaded by design.
   */
  private def ensureFileOutputStreamOpen(): Unit = {
    if (fileOutputStream.isEmpty) {
      val fos = new FileOutputStream(file, true)  // append mode
      fileOutputStream = Some(fos)
      bufferedOutputStream = Some(bufferedOutputStreamFactory(fos))
    }
  }

  /**
   * Ensure the file input stream is open for reading. Opening the file and skipping to
   * `readPosition` are disk I/O and run outside the handle monitor; read() is single-threaded,
   * and a read lease defers close() during the read.
   */
  private def ensureFileInputStreamOpen(): Unit = {
    if (fileInputStream.isEmpty) {
      val fis = new FileInputStream(file)
      // Skip to current read position
      if (readPosition > 0) {
        var remaining = readPosition
        while (remaining > 0) {
          val skipped = fis.skip(remaining)
          if (skipped <= 0) {
            throw new IOException(s"Failed to skip to position $readPosition")
          }
          remaining -= skipped
        }
      }
      fileInputStream = Some(fis)
      bufferedInputStream = Some(new BufferedInputStream(fis, 64 * 1024))
    }
  }

  // ----- Shuffle read-lease lifecycle ----------------------------------------------------------
  // Shuffle cleanup (`MultithreadedShuffleBufferCatalog.unregisterShuffle`) or writer teardown
  // (`abort`/`stop(false)`) can request a close while retained buffers, input streams, Netty file
  // regions, or a partial-file merge are still reading this handle. `acquireRead`/`releaseRead`
  // reference-count those active consumers, and `close()` requests the physical close but defers
  // it until the last lease is released. The physical close is `doClose()`, which coordinates
  // with an in-progress spill via `spillInProgress` (this handle does not use the base `spilling`
  // flag).

  /**
   * Acquire a read lease. Throws `ClosedPartialFileHandleException` if the handle has already
   * been physically closed.
   */
  private[rapids] def acquireRead(): Unit = synchronized {
    if (closed) {
      throw new ClosedPartialFileHandleException
    }
    readRefCount += 1
  }

  /**
   * Release a read lease, performing the deferred physical close if this was the last one. This
   * runs on consumer cleanup paths (Netty file-region deallocation, stream close, finally blocks),
   * so a close failure is logged and swallowed rather than propagated.
   */
  private[rapids] def releaseRead(): Unit = {
    val performClose = synchronized {
      if (readRefCount <= 0) {
        throw new IllegalStateException("releaseRead() without a matching acquireRead()")
      }
      readRefCount -= 1
      markCloseIfReady()
    }
    if (performClose) {
      closeQuietly()
    }
  }

  /**
   * True once the handle has been physically closed (distinct from a pending close request).
   */
  private[rapids] def isPhysicallyClosed: Boolean = synchronized { closed }

  /**
   * Request close of this handle. If no read leases are active it closes immediately; otherwise
   * the physical close is deferred until the last `releaseRead()`. A failure here propagates to
   * the caller, per the normal `AutoCloseable` convention; the quiet path is `releaseRead()`,
   * used on consumer cleanup, which logs and swallows close failures.
   */
  override def close(): Unit = {
    val performClose = synchronized {
      closeRequested = true
      markCloseIfReady()
    }
    if (performClose) {
      doClose()
    }
  }

  /**
   * Decide, under the handle monitor, whether the physical close should run now, setting `closed`
   * atomically with the decision so a concurrent `acquireRead` cannot slip in after we commit to
   * closing. Returns true when the caller should run the physical close outside the lock.
   */
  private def markCloseIfReady(): Boolean = {
    if (closeRequested && readRefCount == 0 && !closed) {
      closed = true
      true
    } else {
      false
    }
  }

  /**
   * Runs the physical close, swallowing failures so a failed close cannot break a consumer's
   * release path (Netty file-region deallocation, stream close, finally blocks). Used by
   * `releaseRead()`; `close()` propagates instead.
   */
  private def closeQuietly(): Unit = {
    try {
      doClose()
    } catch {
      case e: InterruptedException =>
        // Log while the interrupt flag is clear, then restore it as the last action so the
        // logging framework's own (possibly interruptible) work isn't disrupted.
        logError("Interrupted while closing partial file handle", e)
        Thread.currentThread().interrupt()
      case NonFatal(e) =>
        logError("Failed to close partial file handle", e)
    }
  }

  /**
   * Close and clean up resources.
   * This is where we record disk write savings: only if data was never spilled to disk
   * throughout the entire lifecycle (write phase + read phase), we count it as saved.
   */
  override private[spill] def doClose(): Unit = {
    var interrupted = false
    try {
      // Collect resources to close under lock, then close them outside lock
      val (bos, fos, bis, fis, fc, raf) = synchronized {
        // Wait for any in-progress spill or write to complete before closing buffer.
        // close() has already committed this handle's closed state, so cleanup must finish even
        // if this thread is interrupted while waiting. Restore the interrupt flag after cleanup.
        while (spillInProgress || writeInProgress) {
          try {
            wait()
          } catch {
            case _: InterruptedException =>
              interrupted = true
          }
        }

        // Record disk write savings for ESS + multi-batch merge scenario.
        // When ESS is enabled with multiple batches, partial files are merged into
        // a final file. If a partial file stayed in memory (not spilled), it avoided
        // an intermediate disk write. The task is still running during merge, so
        // GpuTaskMetrics.get is valid.
        if (storageMode == PartialFileStorageMode.MEMORY_WITH_SPILL &&
          !spilledToDisk && totalBytesWritten > 0 && !diskWriteSavingsRecorded) {
          GpuTaskMetrics.get.addDiskWriteSaved(totalBytesWritten)
          diskWriteSavingsRecorded = true
          logDebug(s"Recorded disk write savings in doClose: $totalBytesWritten bytes")
        }

        // Collect streams/channels to close
        val result = (bufferedOutputStream, fileOutputStream,
          bufferedInputStream, fileInputStream, fileChannel, randomAccessFile)

        // Clear references
        bufferedOutputStream = None
        fileOutputStream = None
        bufferedInputStream = None
        fileInputStream = None
        fileChannel = None
        randomAccessFile = None

        // Release host buffer (removes from SpillFramework tracking and closes buffer)
        releaseHostResource()

        result
      }

      // Close streams outside lock (IO operations can be slow)
      tryClose(bos, "bufferedOutputStream")
      tryClose(fos, "fileOutputStream")
      tryClose(bis, "bufferedInputStream")
      tryClose(fis, "fileInputStream")
      tryClose(fc, "fileChannel")
      tryClose(raf, "randomAccessFile")

      // Delete file if it exists
      if (file != null && file.exists()) {
        try {
          file.delete()
        } catch {
          case e: Exception =>
            logWarning(s"Failed to delete file ${file.getAbsolutePath}", e)
        }
      }
    } finally {
      if (interrupted) {
        Thread.currentThread().interrupt()
      }
    }
  }

  private def tryClose(closeable: Option[AutoCloseable], name: String): Unit = {
    closeable.foreach { c =>
      try {
        c.close()
      } catch {
        case e: Exception => logWarning(s"Failed to close $name", e)
      }
    }
  }
}

object SpillablePartialFileHandle extends Logging {
  private final val HOST_BUFFER_NULL_MSG = "Host buffer is null"

  private val DEFAULT_FILE_BUFFER_SIZE = 64 * 1024

  private[spill] def boundedReadLengthAsInt(requestedLength: Int, remainingBytes: Long): Int = {
    require(requestedLength >= 0, s"requestedLength must be non-negative: $requestedLength")
    require(remainingBytes >= 0, s"remainingBytes must be non-negative: $remainingBytes")
    math.min(requestedLength.toLong, remainingBytes).toInt
  }

  /**
   * Acquire a read lease on every distinct handle, deduplicating repeated handles by identity.
   * If any acquire fails, release the leases already acquired in reverse order and rethrow the
   * original failure, adding any release failure as suppressed.
   *
   * The returned lease releases each acquired handle once in reverse acquisition order when
   * closed, and closing it again is a no-op. A release failure does not skip the remaining
   * releases; it is thrown with any other release failures suppressed after all were attempted.
   */
  def acquireReadLeases(handles: Seq[SpillablePartialFileHandle]): AutoCloseable = {
    val uniqueHandles = distinctByReference(handles)
    val acquired = new ArrayBuffer[SpillablePartialFileHandle](uniqueHandles.size)
    try {
      uniqueHandles.foreach { handle =>
        handle.acquireRead()
        acquired += handle
      }
      new ReadLease(acquired.toSeq)
    } catch {
      case t: Throwable =>
        try {
          releaseReadLeases(acquired.toSeq)
        } catch {
          case releaseFailure: Throwable =>
            t.addSuppressed(releaseFailure)
        }
        throw t
    }
  }

  /**
   * Run `body` while holding a read lease on every distinct handle (see `acquireReadLeases`);
   * an acquire failure propagates before `body` runs. When `body` finishes, the lease is
   * released. If release fails after `body` returned normally, that failure propagates; if
   * `body` threw too, the release failure is added as suppressed to `body`'s failure.
   */
  def withReadLeases[T](handles: Seq[SpillablePartialFileHandle])(body: => T): T = {
    val lease = acquireReadLeases(handles)
    var primary: Throwable = null
    try {
      body
    } catch {
      case t: Throwable =>
        primary = t
        throw t
    } finally {
      if (primary == null) {
        lease.close()
      } else {
        try {
          lease.close()
        } catch {
          case releaseFailure: Throwable =>
            primary.addSuppressed(releaseFailure)
        }
      }
    }
  }

  /** Deduplicates handles by object identity, preserving first-seen order. */
  private def distinctByReference(
      handles: Seq[SpillablePartialFileHandle]): Seq[SpillablePartialFileHandle] = {
    val seen = java.util.Collections.newSetFromMap(
      new java.util.IdentityHashMap[SpillablePartialFileHandle, java.lang.Boolean]())
    val unique = new ArrayBuffer[SpillablePartialFileHandle](handles.size)
    handles.foreach { handle =>
      if (seen.add(handle)) {
        unique += handle
      }
    }
    unique.toSeq
  }

  /**
   * Releases every handle in reverse order, attempting all even if one fails. Throws the first
   * failure with later failures suppressed.
   */
  private def releaseReadLeases(handles: Seq[SpillablePartialFileHandle]): Unit = {
    var firstFailure: Throwable = null
    handles.reverseIterator.foreach { handle =>
      try {
        handle.releaseRead()
      } catch {
        case t: Throwable =>
          if (firstFailure == null) {
            firstFailure = t
          } else {
            firstFailure.addSuppressed(t)
          }
      }
    }
    if (firstFailure != null) {
      throw firstFailure
    }
  }

  /** Idempotent lease that releases its acquired handles once in reverse acquisition order. */
  private final class ReadLease(handles: Seq[SpillablePartialFileHandle])
      extends AutoCloseable {
    private var released: Boolean = false

    override def close(): Unit = {
      val handlesToRelease = synchronized {
        if (released) {
          Seq.empty
        } else {
          released = true
          handles
        }
      }
      SpillablePartialFileHandle.releaseReadLeases(handlesToRelease)
    }
  }

  /**
   * Create a file-only handle.
   * Data is written directly to disk without using host memory.
   *
   * @param file File to write data to
   * @param syncWrites Whether to force outstanding writes to disk
   */
  def createFileOnly(file: File, syncWrites: Boolean = false):
  SpillablePartialFileHandle = {
    new SpillablePartialFileHandle(
      storageMode = PartialFileStorageMode.FILE_ONLY,
      file = file,
      initialCapacity = 0L,
      maxBufferSize = 0L,
      memoryThreshold = 0.0,
      priority = Long.MinValue,
      syncWrites = syncWrites,
      bufferedOutputStreamFactory = new BufferedOutputStream(_, DEFAULT_FILE_BUFFER_SIZE),
      capacityHintProvider = None)
  }

  private[spill] def createFileOnly(
      file: File,
      syncWrites: Boolean,
      bufferedOutputStreamFactory: FileOutputStream => BufferedOutputStream):
  SpillablePartialFileHandle = {
    new SpillablePartialFileHandle(
      storageMode = PartialFileStorageMode.FILE_ONLY,
      file = file,
      initialCapacity = 0L,
      maxBufferSize = 0L,
      memoryThreshold = 0.0,
      priority = Long.MinValue,
      syncWrites = syncWrites,
      bufferedOutputStreamFactory = bufferedOutputStreamFactory,
      capacityHintProvider = None)
  }

  /**
   * Create a memory-with-spill handle. Data is initially written to a host memory buffer and
   * spilled to disk if needed; the buffer expands when needed up to `maxBufferSize`. If the
   * initial buffer cannot be allocated, the handle falls back to file-based storage.
   *
   * @param initialCapacity Initial size of the host memory buffer to allocate
   * @param maxBufferSize Maximum buffer size before spilling to disk
   * @param memoryThreshold Host memory usage threshold for buffer expansion decisions
   * @param spillFile File used as the spill target
   * @param priority Spill priority
   * @param syncWrites Whether to force outstanding writes to disk
   * @param capacityHintProvider Optional predictive sizing function
   *                             `(currentBytesWritten, requiredCapacity) => suggestedCapacity`;
   *                             when present, expansion uses it instead of doubling
   */
  def createMemoryWithSpill(
      initialCapacity: Long,
      maxBufferSize: Long,
      memoryThreshold: Double,
      spillFile: File,
      priority: Long = Long.MinValue,
      syncWrites: Boolean = false,
      capacityHintProvider: Option[(Long, Long) => Long] = None):
  SpillablePartialFileHandle = {
    new SpillablePartialFileHandle(
      storageMode = PartialFileStorageMode.MEMORY_WITH_SPILL,
      file = spillFile,
      initialCapacity = initialCapacity,
      maxBufferSize = maxBufferSize,
      memoryThreshold = memoryThreshold,
      priority = priority,
      syncWrites = syncWrites,
      bufferedOutputStreamFactory = new BufferedOutputStream(_, DEFAULT_FILE_BUFFER_SIZE),
      capacityHintProvider = capacityHintProvider)
  }
}
