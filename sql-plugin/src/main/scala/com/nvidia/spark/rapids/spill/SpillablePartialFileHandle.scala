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

import java.io.{BufferedInputStream, BufferedOutputStream, File, FileInputStream, FileOutputStream, IOException, RandomAccessFile}
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.util.IdentityHashMap

import scala.util.control.NonFatal

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.HostAlloc

import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.GpuTaskMetrics
import org.apache.spark.sql.rapids.execution.TrampolineUtil

/**
 * Thrown when acquiring a read lease or performing a positive read on a physically closed
 * partial file handle. Only this expected close race is mapped to missing shuffle data; other
 * failures must stay visible.
 */
final class ClosedPartialFileHandleException
    extends IllegalStateException("Cannot read from a closed partial file handle")

/**
 * A specialized spillable handle for partial files that provides unified write/read
 * interfaces for both file-based and memory-based (with spill support) storage.
 *
 * This handle is designed for scenarios where:
 * 1. When memory is scarce (usage > threshold), use file-based storage directly
 * 2. When memory is sufficient, use host memory buffer with automatic spill support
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
 * @param capacityHintProvider Optional function that provides capacity hints based on
 *                             current bytes written and required capacity. When provided,
 *                             buffer expansion will use this hint instead of simple doubling.
 *                             The function signature is:
 *                             `(currentBytesWritten, requiredCapacity) => suggestedCapacity`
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

  // The handle monitor guards the read lease count and separates a requested close from the
  // physical close.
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

  /**
   * Check if we should use file for IO (either FILE_ONLY mode or spilled).
   */
  private def shouldUseFile: Boolean = {
    storageMode == PartialFileStorageMode.FILE_ONLY || spilledToDisk
  }

  /**
   * Expand host buffer capacity to meet required capacity.
   *
   * When a capacityHintProvider is available, it will be used to predict the optimal
   * capacity based on current write statistics. Otherwise, falls back to doubling
   * until reaching required size.
   *
   * Conditions checked before expansion:
   * 1. New capacity does not exceed configured max buffer size limit
   * 2. Current memory usage is below configured threshold
   *
   * @param requiredCapacity The minimum capacity needed
   * @return true if successfully expanded, false if spilled to file instead
   */
  private def expandBuffer(requiredCapacity: Long): Boolean = {
    host match {
      case Some(currentBuffer) =>
        val oldCapacity = currentBufferCapacity

        // Calculate new capacity using hint provider if available, otherwise double
        var newCapacity = capacityHintProvider match {
          case Some(provider) =>
            // Use predictive capacity from hint provider
            val hintedCapacity = provider(writePosition, requiredCapacity)
            // Ensure the hint is at least requiredCapacity and reasonable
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

        // Ensure newCapacity doesn't exceed maxBufferSize
        newCapacity = math.min(newCapacity, maxBufferSize)

        // Check if new capacity is still insufficient after expansion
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

        // Check if memory usage is still below threshold
        if (!HostAlloc.isUsageBelowThreshold(memoryThreshold)) {
          logDebug(s"Memory usage above ${memoryThreshold * 100}% threshold, " +
            s"spilling to disk instead of expanding")
          spillBufferToFileAndSwitch(currentBuffer)
          return false
        }

        // Only fall back to spilling currentBuffer for failures before newBuffer takes ownership.
        val newBufferOpt = try {
          // Allocate new larger buffer outside this handle's monitor so spill selection
          // triggered by HostAlloc cannot cycle with another handle's monitor.
          val allocated = ai.rapids.cudf.HostMemoryBuffer.allocate(newCapacity, false)
          closeOnExcept(allocated) { _ =>
            // Copy existing data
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
   * Read sequentially after `finishWrite()`; throws `IllegalStateException` if writes are
   * unfinished. Not safe for concurrent readers. Returns -1 at EOF, or 0 for a zero-length read
   * at a non-EOF position, before checking for physical close. A positive-length read at a
   * non-EOF position on a physically closed handle throws `ClosedPartialFileHandleException`;
   * EOF still returns -1. A caller racing a close must hold a read lease to keep the backing
   * file alive during the unlocked open, seek and read.
   */
  def read(bytes: Array[Byte], offset: Int, length: Int): Int = {
    if (!writeFinished) {
      throw new IllegalStateException("Cannot read before write is finished")
    }
    if (readPosition >= totalBytesWritten) {
      return -1
    }
    if (length == 0) {
      validateZeroLengthSlice(bytes, offset)
      return 0
    }

    val actualLength = SpillablePartialFileHandle.boundedReadLengthAsInt(
      length, totalBytesWritten - readPosition)
    if (readFromMemoryOrCheckClosed(bytes, offset, actualLength, readPosition)) {
      readPosition += actualLength
      return actualLength
    }
    // A late spill finished writing the file; open it only after dropping the handle monitor.

    ensureFileInputStreamOpen()
    val bytesRead = bufferedInputStream.get.read(bytes, offset, actualLength)
    if (bytesRead > 0) {
      readPosition += bytesRead
    }
    bytesRead
  }

  /**
   * Read from a specific position after `finishWrite()`; throws `IllegalStateException` if writes
   * are unfinished. A reader racing a close must hold a read lease to keep the backing file alive
   * during the unlocked open and read. Out-of-range positions return -1, and zero-length reads
   * at a valid position return 0, before checking for physical close.
   *
   * @param position starting position to read from (0-based)
   * @param bytes destination buffer
   * @param offset offset in destination buffer
   * @param length number of bytes to read (non-negative)
   * @return bytes read, -1 for an out-of-range position, or 0 for a valid zero-length read
   * @throws ClosedPartialFileHandleException for a positive read at a valid position before
   *                                             EOF on a physically closed handle
   */
  def readAt(position: Long, bytes: Array[Byte], offset: Int, length: Int): Int = {
    if (!writeFinished) {
      throw new IllegalStateException("Cannot read before write is finished")
    }
    if (position < 0 || position >= totalBytesWritten) {
      return -1
    }
    if (length == 0) {
      return 0
    }

    val actualLength = SpillablePartialFileHandle.boundedReadLengthAsInt(
      length, totalBytesWritten - position)
    if (readFromMemoryOrCheckClosed(bytes, offset, actualLength, position)) {
      return actualLength
    }

    ensureFileChannelOpen()
    fileChannel.get.read(ByteBuffer.wrap(bytes, offset, actualLength), position)
  }

  /**
   * Validate the destination offset of a zero-length read. Matches the bounds check Java input
   * streams perform before returning zero.
   */
  private def validateZeroLengthSlice(bytes: Array[Byte], offset: Int): Unit = {
    if (offset < 0 || offset > bytes.length) {
      throw new IndexOutOfBoundsException(
        s"offset $offset does not fit in array of length ${bytes.length}")
    }
  }

  /**
   * Read from the resident host buffer at `position` when available. Returns false when the
   * data must be read from the file; throws when a read on a closed handle is not allowed.
   */
  private def readFromMemoryOrCheckClosed(
      bytes: Array[Byte],
      offset: Int,
      length: Int,
      position: Long): Boolean = {
    if (shouldUseFile) {
      if (isPhysicallyClosed) {
        throw new ClosedPartialFileHandleException
      }
      false
    } else {
      synchronized {
        if (closed) {
          throw new ClosedPartialFileHandleException
        }
        if (spilledToDisk) {
          false
        } else {
          val buffer = host.getOrElse(
            throw new IllegalStateException("Host buffer is null but spilledToDisk is false"))
          buffer.getBytes(bytes, offset, position, length)
          true
        }
      }
    }
  }

  // Serialize the lazy file open without holding the handle monitor.
  private val readChannelLock = new Object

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

  /**
   * Check if this handle is using MEMORY_WITH_SPILL mode.
   */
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
   * Override spillable to add write phase protection and actual state checks.
   * Since approxSizeInBytes is now a fixed val, we need to check actual state here.
   * No lock needed: protectedFromSpill is volatile.
   */
  override private[spill] def spillable: Boolean = {
    !protectedFromSpill && !spilledToDisk && super.spillable && host.nonEmpty
  }

  // Flag to prevent concurrent spill attempts (only accessed within synchronized blocks)
  private var spillInProgress: Boolean = false

  /**
   * Spill memory buffer to disk, as part of the shuffle commit
   */
  def spillForCommit(): Long = {
    spillInternal(commit = true)
  }

  /**
   * Spill memory buffer to disk, as part of memory pressure
   */
  override def spill(): Long = {
    spillInternal(commit = false)
  }

  /**
   * This method spills this handle to disk, and optionally tracks the time
   * and bytes written as a spill metric given it is caused by memory pressure,
   * which is signaled by commit = false.
   *
   * Following SpillFramework pattern: all state checks inside synchronized block.
   * IO operations are performed outside the synchronized block to allow
   * concurrent read() access to the buffer during the file write.
   *
   * @param commit if true, the spill is happening due to a shuffle commit phase
   *               do not track the time/bytes in our spill metric.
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
      // we are spilling due to memory pressure. Lets measure the doSpill
      // time since it's not part of the regular shuffle commit.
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

  // Performs IO outside lock - read() can still access buffer during this time
  // Only to be called from spillInternal!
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
        // IO failed, reset flag and propagate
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

  // Only the sequential reader opens this stream. The caller's read lease keeps the file alive
  // during open and seek.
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
  // Cleanup or abort can request close while a catalog reader or merge still holds a lease.
  // doClose() also waits for spillInProgress and writeInProgress; this handle does not use the
  // base spilling flag.

  /**
   * Acquire a read lease. Throws `ClosedPartialFileHandleException` once physically closed; a
   * requested close keeps allowing leases until the last release.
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
   * the physical close is deferred until the last `releaseRead()`. A close failure here
   * propagates to the caller, per the normal `AutoCloseable` convention (the catalog and
   * writer/merge call sites wrap it). The quiet path is `releaseRead()`, used on consumer cleanup.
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
   * closing. Returns true iff the caller should run the physical close outside the lock.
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
   * Close and cleanup resources.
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
          if (!file.delete()) {
            logWarning(s"Failed to delete file ${file.getAbsolutePath}")
          }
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
   * Lease each distinct handle in first-seen order by identity. On failure, release any acquired
   * leases in reverse order, suppressing distinct cleanup failures on the original error. Closing
   * the token releases all leases in reverse order once, even if a release fails.
   */
  def acquireReadLeases(handles: Seq[SpillablePartialFileHandle]): AutoCloseable =
    acquireReadLease(handles)

  /**
   * Run `body` while holding the group lease and return its result. Exceptions thrown by
   * `releaseRead()` propagate; if `body` throws, distinct release failures are suppressed on its
   * error. When the last lease triggers physical close, that close uses the quiet path and logs
   * failures instead of propagating them to the lease caller.
   */
  def withReadLeases[T](handles: Seq[SpillablePartialFileHandle])(body: => T): T = {
    val lease = acquireReadLease(handles)
    var primary: Throwable = null
    try {
      body
    } catch {
      case t: Throwable =>
        primary = t
        throw t
    } finally {
      lease.close(primary)
    }
  }

  private def acquireReadLease(handles: Seq[SpillablePartialFileHandle]): ReadLease = {
    val seen = new IdentityHashMap[SpillablePartialFileHandle, java.lang.Boolean]()
    var acquired = List.empty[SpillablePartialFileHandle]
    try {
      handles.foreach { handle =>
        if (seen.put(handle, java.lang.Boolean.TRUE) == null) {
          val next = handle :: acquired
          handle.acquireRead()
          acquired = next
        }
      }
      new ReadLease(acquired)
    } catch {
      case t: Throwable =>
        releaseReadLeases(acquired, t)
        throw t
    }
  }

  private def releaseReadLeases(
      handles: List[SpillablePartialFileHandle], primary: Throwable): Throwable = {
    var remaining = handles
    var failure = primary
    while (remaining.nonEmpty) {
      try {
        remaining.head.releaseRead()
      } catch {
        case t: Throwable => failure = SpillFramework.addFailure(failure, t)
      }
      remaining = remaining.tail
    }
    failure
  }

  private final class ReadLease(private var acquired: List[SpillablePartialFileHandle])
      extends AutoCloseable {
    override def close(): Unit = close(null)

    def close(primary: Throwable): Unit = {
      val handles = synchronized {
        val toRelease = acquired
        acquired = Nil
        toRelease
      }
      val failure = releaseReadLeases(handles, primary)
      if (primary == null && failure != null) {
        throw failure
      }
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
   * Create a memory-with-spill handle.
   * Data is initially written to host memory buffer and can be spilled to disk
   * if needed. The buffer will automatically expand when needed (up to
   * maxBufferSize limit).
   *
   * @param initialCapacity Initial size of host memory buffer to allocate
   * @param maxBufferSize Maximum buffer size before spilling to disk
   * @param memoryThreshold Host memory usage threshold for buffer expansion
   *                        decisions
   * @param spillFile File to use when spilling is required
   * @param priority Spill priority
   * @param syncWrites Whether to force outstanding writes to disk
   * @param capacityHintProvider Optional function that provides capacity hints.
   *                             Signature: (currentBytesWritten, requiredCapacity) =>
   *                             suggestedCapacity. When provided, buffer expansion will
   *                             use this hint instead of simple doubling strategy.
   *                             This is useful for predictive sizing based on partition
   *                             write statistics.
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
