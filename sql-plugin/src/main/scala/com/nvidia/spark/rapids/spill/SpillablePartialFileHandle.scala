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

import scala.util.control.NonFatal

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.closeOnExcept
import com.nvidia.spark.rapids.HostAlloc

import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.GpuTaskMetrics
import org.apache.spark.sql.rapids.execution.TrampolineUtil

/** Marks only the expected acquire-after-close race; other lease failures must stay visible. */
private[rapids] final class ClosedPartialFileHandleException
    extends IllegalStateException("Cannot acquire a read lease on a closed partial file handle")

/**
 * A specialized spillable handle for partial files that provides unified write/read
 * interfaces for both file-based and memory-based (with spill support) storage.
 *
 * This handle is designed for scenarios where:
 * 1. When memory is scarce, use file-based storage directly
 * 2. When memory is sufficient, use host memory with automatic spill support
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
 * The host store accounts for one immutable capacity per allocation. Expansion replaces the
 * tracked generation before retiring the old buffer.
 *
 * @param storageMode Whether to use FILE_ONLY or MEMORY_WITH_SPILL
 * @param file File to use for FILE_ONLY mode or as spill target for MEMORY_WITH_SPILL
 * @param maxBufferSize Maximum buffer size before spilling to disk
 * @param memoryThreshold Host memory usage threshold for projected expansion peaks
 * @param priority Spill priority for memory-based mode
 * @param syncWrites Whether to force outstanding writes to disk
 * @param capacityHintProvider Optional function that provides capacity hints based on
 *                             current bytes written and required capacity. When provided,
 *                             buffer expansion will use this hint instead of simple doubling.
 *                             The function signature is:
 *                             `(currentBytesWritten, requiredCapacity) => suggestedCapacity`
 */
class SpillablePartialFileHandle private (
    storageMode: PartialFileStorageMode.Value,
    file: File,
    maxBufferSize: Long,
    memoryThreshold: Double,
    priority: Long,
    syncWrites: Boolean,
    capacityHintProvider: Option[(Long, Long) => Long])
  extends AutoCloseable with Logging {

  /** A store entry owns one allocation and retains its size even after it is retired. */
  private final class PartialFileHostHandle(buffer: HostMemoryBuffer, val store: SpillableHostStore)
    extends HostSpillableHandle[HostMemoryBuffer] {
    override val approxSizeInBytes: Long = buffer.getLength
    override private[spill] var host: Option[HostMemoryBuffer] = Some(buffer)
    this.taskPriority = priority

    override private[spill] def spillable: Boolean = SpillablePartialFileHandle.this.synchronized {
      canSpill(this)
    }

    override def spill(): Long = spillInternal(this, commit = false)

    // The store closes outside its lock; the inherited close releases the entry lock first.
    override private[spill] def doClose(): Unit = SpillablePartialFileHandle.this.close()
  }

  @volatile private var spilledToDisk: Boolean = false
  @volatile private var writeFinished: Boolean = false

  // Behavior counters for statistics reporting
  @volatile private var expansionCount: Int = 0
  @volatile private var spillCount: Int = 0

  // Shuffle read-lease reference counting. Active consumers (retained buffers, input streams,
  // Netty file regions) hold leases so the physical close can be deferred until they finish.
  // Guarded by this handle's monitor; `closed` marks the physical close.
  private var readRefCount: Int = 0
  private var closeRequested: Boolean = false
  private var closed: Boolean = false
  // Keep close from freeing buffers or deleting files during a write or the final flush.
  private var writeInProgress: Boolean = false
  // A failed final flush must remain failed if commit follows an earlier finish attempt.
  private var finishFailure: Throwable = null

  // Write state
  private var writePosition: Long = 0L
  private var fileOutputStream: Option[FileOutputStream] = None
  private var bufferedOutputStream: Option[BufferedOutputStream] = None
  // Set before writing in tests to inject failures in either disk route.
  private[spill] var openOutput: (File, Boolean) => FileOutputStream =
    SpillablePartialFileHandle.openFileOutput

  // Read state (for sequential read() method)
  private var readPosition: Long = 0L
  private var fileInputStream: Option[FileInputStream] = None
  private var bufferedInputStream: Option[BufferedInputStream] = None
  private var totalBytesWritten: Long = 0L

  // Random access read state (for concurrent readAt() method)
  private var randomAccessFile: Option[RandomAccessFile] = None
  private var fileChannel: Option[FileChannel] = None

  // Guarded by this handle's monitor, except the active writer may read `currentGen` before
  // `writeFinished`, while pressure spilling is still blocked.
  private var currentGen: PartialFileHostHandle = null
  private var spillInProgress: Boolean = false

  private def registerInitialBuffer(capacity: Long, threshold: Option[Double]): Boolean = {
    val store = SpillFramework.hostStoreIfInitialized
    if (store == null) return false
    val buffer = HostAlloc.tryAllocNonPinnedNoSpill(capacity, threshold).orNull
    if (buffer == null) return false

    val tracked = closeOnExcept(buffer) { _ =>
      val gen = new PartialFileHostHandle(buffer, store)
      // Store shutdown can close the entry as soon as it is tracked and call back into this
      // handle's close(); publish currentGen under this monitor so that path sees it.
      synchronized {
        if (store.tryTrackNoSpill(gen)) {
          currentGen = gen
          true
        } else {
          false
        }
      }
    }
    if (!tracked) buffer.close()
    tracked
  }

  private def host: Option[HostMemoryBuffer] = {
    if (currentGen == null) None else currentGen.host
  }

  /**
   * Check if we should use file for IO (either FILE_ONLY mode or spilled).
   */
  private def shouldUseFile: Boolean = {
    storageMode == PartialFileStorageMode.FILE_ONLY || spilledToDisk
  }

  private def currentBufferCapacity: Long = currentGen.approxSizeInBytes

  /**
   * Expand host buffer capacity to meet required capacity.
   *
   * When a capacityHintProvider is available, it will be used to predict the optimal
   * capacity based on current write statistics. Otherwise, falls back to doubling
   * until reaching required size.
   *
   * @param requiredCapacity The minimum capacity needed
   * @return true if successfully expanded, false if spilled to file instead
   */
  private def expandBuffer(requiredCapacity: Long): Boolean = {
    host match {
      case Some(currentBuffer) =>
        val oldGen = currentGen
        val oldCapacity = currentBufferCapacity
        if (requiredCapacity > math.min(maxBufferSize, Int.MaxValue.toLong)) {
          spillBufferToFileAndSwitch(currentBuffer)
          return false
        }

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

        // Both generations count toward the peak until the copy and swap complete. The
        // threshold check and budget reservation happen atomically in HostAlloc.
        def tryAllocate(capacity: Long): Option[HostMemoryBuffer] = {
          if (capacity <= Int.MaxValue) {
            HostAlloc.tryAllocNonPinnedNoSpill(capacity, Some(memoryThreshold))
          } else {
            None
          }
        }
        val newBufferOpt = tryAllocate(newCapacity).orElse {
          if (capacityHintProvider.isDefined && newCapacity > requiredCapacity) {
            tryAllocate(requiredCapacity)
          } else {
            None
          }
        }
        newBufferOpt match {
          case Some(newBuffer) =>
            closeOnExcept(newBuffer) { _ =>
              if (writePosition != 0) {
                newBuffer.copyFromHostBuffer(0, currentBuffer, 0, writePosition)
              }
              val next = new PartialFileHostHandle(newBuffer, oldGen.store)
              synchronized {
                if (!oldGen.store.replace(oldGen, next)) {
                  throw new IllegalStateException("Partial file handle is closed")
                }
                currentGen = next
                oldGen.host = None
              }
            }
            // Closing the retired entry itself would wait for this very write to finish.
            currentBuffer.close()
            expansionCount += 1
            logDebug(s"Expanded buffer from $oldCapacity to ${newBuffer.getLength} bytes " +
              s"(required $requiredCapacity bytes)")
            true
          case None =>
            spillBufferToFileAndSwitch(currentBuffer)
            false
        }
      case None =>
        throw new IllegalStateException(SpillablePartialFileHandle.HOST_BUFFER_NULL_MSG)
    }
  }

  /** Spill the resident prefix and send subsequent writes to the file. */
  private def spillBufferToFileAndSwitch(buffer: HostMemoryBuffer): Unit = {
    writeBufferToFile(buffer, writePosition.toInt)
    synchronized {
      spilledToDisk = true
      spillCount += 1
      releaseGeneration()
    }
  }

  /** Caller holds the owner monitor and has excluded concurrent accesses to the buffer. */
  private def releaseGeneration(): Unit = {
    val gen = currentGen
    if (gen != null) {
      currentGen = null
      val buffer = gen.host.get
      gen.host = None
      closeOnExcept(buffer)(_ => gen.store.remove(gen))
      buffer.close()
    }
  }

  private def withActiveWrite(body: => Unit): Unit = {
    synchronized {
      if (closed || closeRequested) {
        throw new IllegalStateException("Partial file handle is closed")
      }
      if (finishFailure != null) throw finishFailure
      if (writeFinished) {
        throw new IllegalStateException("Write phase already finished")
      }
      if (writeInProgress) {
        throw new IllegalStateException("Another write or finish is in progress")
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

  /** Finalize writes before exposing the data to readers or pressure spills. */
  def finishWrite(): Unit = {
    val out = synchronized {
      while (writeInProgress) wait()
      if (finishFailure != null) throw finishFailure
      if (writeFinished) return
      if (closed) throw new IllegalStateException("Partial file handle is closed")
      if (bufferedOutputStream.isEmpty) {
        totalBytesWritten = writePosition
        writeFinished = true
        return
      }
      writeInProgress = true
      bufferedOutputStream.get
    }
    var failure: Throwable = null
    try {
      closeOnExcept(out) { stream =>
        stream.flush()
        if (syncWrites) fileOutputStream.get.getChannel.force(true)
      }
      out.close()
    } catch {
      case t: Throwable =>
        failure = t
        throw t
    } finally {
      synchronized {
        bufferedOutputStream = None
        fileOutputStream = None
        finishFailure = failure
        if (failure == null) {
          totalBytesWritten = writePosition
          writeFinished = true
        }
        writeInProgress = false
        notifyAll()
      }
    }
  }

  /**
   * Read bytes from the partial file sequentially.
   * Returns number of bytes actually read, or -1 if EOF.
   *
   * Note: This method is NOT thread-safe. Concurrent reads from multiple threads
   * are not supported. This class is designed for single-threaded sequential reads
   * in the shuffle merge phase (see RapidsShuffleInternalManagerBase.mergePartialFiles).
   *
   * Internal synchronization only protects against concurrent spill operations,
   * not concurrent read operations.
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

    def readFromFile(): Int = {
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
    synchronized {
      // Double-check after acquiring lock
      if (spilledToDisk) {
        // Spilled while waiting for lock, read from file instead
        // (file is guaranteed to be complete before spilledToDisk is set)
        return readFromFile()
      }

      // Still in memory, read with lock held to prevent concurrent spill
      host match {
        case Some(buffer) =>
          buffer.getBytes(bytes, offset, readPosition, actualLength)
          readPosition += actualLength
          actualLength
        case None =>
          throw new IllegalStateException(
            "Host buffer is null but spilledToDisk is false")
      }
    }
  }

  /**
   * Read bytes from a specific position into a byte array.
   * Thread-safe for concurrent reads from different positions.
   *
   * This is the primary read interface for this handle, used by:
   * - MultiSegmentInputStream for streaming reads
   * - MultiSegmentFileRegion for network transfer
   * - nioByteBuffer() for ManagedBuffer interface
   *
   * @param position starting position to read from (0-based)
   * @param bytes destination buffer
   * @param offset offset in destination buffer
   * @param length number of bytes to read
   * @return number of bytes actually read, or -1 if position >= totalBytesWritten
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
    synchronized {
      // Double-check after acquiring lock
      if (spilledToDisk) {
        // Spilled while waiting for lock, read from file instead
        return readFromFileChannel()
      }

      // Still in memory, read with lock held to prevent concurrent spill
      host match {
        case Some(buffer) =>
          buffer.getBytes(bytes, offset, position, actualLength)
          actualLength
        case None =>
          throw new IllegalStateException(
            "Host buffer is null but spilledToDisk is false")
      }
    }
  }

  /**
   * Ensure FileChannel is open for random access reading.
   * Thread-safe: uses synchronized to prevent duplicate channel creation.
   */
  private def ensureFileChannelOpen(): Unit = synchronized {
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

  // Store spill plans hold generation snapshots, so only the current, finished, open
  // generation may spill, and at most one spill runs at a time.
  private def canSpill(gen: PartialFileHostHandle): Boolean = {
    (gen eq currentGen) && writeFinished && !spillInProgress && !closed
  }

  /**
   * Materialize finished memory output before commit, without pressure-spill metrics. If a
   * pressure spill claimed the buffer, wait for it and retry only if it did not finish the file.
   * Returns the payload bytes written by this call, or zero if no materialization is needed.
   * Throws if a memory-mode handle is closed or unfinished, or if materializing it fails.
   */
  def spillForCommit(): Long = {
    if (isMemoryBased) spillInternal(null, commit = true) else 0L
  }

  private def spillInternal(expected: PartialFileHostHandle, commit: Boolean): Long = {
    val gen = synchronized {
      if (commit) {
        while (spillInProgress) wait()
        if (!writeFinished || closed) {
          throw new IllegalStateException("Cannot commit an unfinished or closed partial file")
        }
        if (spilledToDisk) return 0L
      } else if (!canSpill(expected)) {
        return 0L
      }
      spillInProgress = true
      currentGen
    }

    // Do not hold the owner lock during I/O: readers can still use the resident buffer.
    try {
      val bufferToSpill = gen.host.get
      if (commit) {
        writeBufferToFile(bufferToSpill, totalBytesWritten.toInt)
      } else {
        // we are spilling due to memory pressure. Lets measure the doSpill
        // time since it's not part of the regular shuffle commit.
        GpuTaskMetrics.get.spillToDiskTime {
          writeBufferToFile(bufferToSpill, totalBytesWritten.toInt)
        }
      }

      // Finalize spill under lock - now we close the buffer
      synchronized {
        spilledToDisk = true
        spillCount += 1
        releaseGeneration()
      }

      if (!commit) {
        // if we are not committing, we want to account for these bytes
        // in the spill to disk metric, otherwise we are going to account
        // for them in the shuffle write metric.
        TrampolineUtil.incTaskMetricsDiskBytesSpilled(totalBytesWritten)
      }

      logDebug(s"Spilled to ${file.getAbsolutePath} " +
        s"($totalBytesWritten bytes)")

      if (commit) totalBytesWritten else gen.approxSizeInBytes
    } finally {
      synchronized {
        spillInProgress = false
        notifyAll()
      }
    }
  }

  /** Truncate before writing so a retry replaces any partial output from a failed spill. */
  private def writeBufferToFile(buffer: HostMemoryBuffer, length: Int): Unit = {
    val fos = openOutput(file, false)
    closeOnExcept(fos) { stream =>
      val channel = stream.getChannel
      val bb = buffer.asByteBuffer()
      bb.limit(length)
      while (bb.hasRemaining) {
        channel.write(bb)
      }
      if (syncWrites) {
        channel.force(true)
      }
    }
    fos.close()
  }

  /**
   * Ensure file output stream is open for writing.
   * No lock needed: write() is single-threaded by design.
   */
  private def ensureFileOutputStreamOpen(): Unit = {
    if (fileOutputStream.isEmpty) {
      val fos = openOutput(file, true)
      closeOnExcept(fos) { stream =>
        bufferedOutputStream = Some(new BufferedOutputStream(stream,
          SpillablePartialFileHandle.DEFAULT_FILE_BUFFER_SIZE))
        fileOutputStream = Some(stream)
      }
    }
  }

  /**
   * Ensure file input stream is open for reading.
   * No lock needed: read() is single-threaded by design.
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

  /**
   * Close the sequential read stream without closing the handle, preserving `readPosition`.
   * Merge uses this after each batch segment so many partial files do not keep one descriptor
   * open per batch. Sequential reads are single-threaded, so no reader is active here.
   */
  def closeReadStream(): Unit = {
    val (bis, fis) = synchronized {
      val result = (bufferedInputStream, fileInputStream)
      bufferedInputStream = None
      fileInputStream = None
      result
    }
    tryClose(bis, "bufferedInputStream")
    tryClose(fis, "fileInputStream")
  }

  // ----- Shuffle read-lease lifecycle ----------------------------------------------------------
  // Shuffle cleanup (`MultithreadedShuffleBufferCatalog.unregisterShuffle`) can request a close
  // while retained buffers, input streams, or Netty file regions are still reading this handle.
  // `acquireRead`/`releaseRead` reference-count those active consumers, and `close()` requests the
  // physical close but defers it until the last lease is released. The physical close is
  // `doClose()`, which waits for an in-progress write, finish, or spill.

  /**
   * Acquire a read lease. Throws if the handle has already been physically closed.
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
  private def doClose(): Unit = {
    var interrupted = false
    try {
      // Collect resources to close under lock, then close them outside lock
      val (out, bis, fis, fc, raf) = synchronized {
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
        if (isMemoryBased && !spilledToDisk && totalBytesWritten > 0) {
          GpuTaskMetrics.get.addDiskWriteSaved(totalBytesWritten)
          logDebug(s"Recorded disk write savings in doClose: $totalBytesWritten bytes")
        }

        // Collect streams/channels to close
        val result = (bufferedOutputStream, bufferedInputStream, fileInputStream,
          fileChannel, randomAccessFile)

        // Clear references
        bufferedOutputStream = None
        fileOutputStream = None
        bufferedInputStream = None
        fileInputStream = None
        fileChannel = None
        randomAccessFile = None

        releaseGeneration()

        result
      }

      // Close streams outside lock (IO operations can be slow)
      tryClose(out, "bufferedOutputStream")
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

object SpillablePartialFileHandle {
  private final val HOST_BUFFER_NULL_MSG = "Host buffer is null"

  private val DEFAULT_FILE_BUFFER_SIZE = 64 * 1024
  private val openFileOutput: (File, Boolean) => FileOutputStream =
    (file, append) => new FileOutputStream(file, append)

  private def canSpillCapacity(initial: Long, maximum: Long): Boolean = {
    initial > 0 && initial <= math.min(maximum, Int.MaxValue.toLong)
  }

  /** Clamp a requested read length to `remainingBytes`; both inputs must be non-negative. */
  private[spill] def boundedReadLengthAsInt(requestedLength: Int, remainingBytes: Long): Int = {
    require(requestedLength >= 0, s"requestedLength must be non-negative: $requestedLength")
    require(remainingBytes >= 0, s"remainingBytes must be non-negative: $remainingBytes")
    math.min(requestedLength.toLong, remainingBytes).toInt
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
      maxBufferSize = 0L,
      memoryThreshold = 0.0,
      priority = Long.MinValue,
      syncWrites = syncWrites,
      capacityHintProvider = None)
  }

  /**
   * Create a memory-with-spill handle.
   * Data is initially written to host memory buffer and can be spilled to disk
   * if needed. The buffer will automatically expand when needed (up to
   * maxBufferSize limit). If the initial allocation or registration is declined, the
   * handle starts spilled without changing its mode.
   *
   * @param initialCapacity Positive initial size that fits both maxBufferSize and a ByteBuffer
   * @param maxBufferSize Maximum buffer size before spilling to disk
   * @param memoryThreshold Projected host memory usage threshold for buffer expansion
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
    require(canSpillCapacity(initialCapacity, maxBufferSize),
      s"Invalid initial capacity $initialCapacity for maximum $maxBufferSize")
    val handle = new SpillablePartialFileHandle(
      storageMode = PartialFileStorageMode.MEMORY_WITH_SPILL,
      file = spillFile,
      maxBufferSize = maxBufferSize,
      memoryThreshold = memoryThreshold,
      priority = priority,
      syncWrites = syncWrites,
      capacityHintProvider = capacityHintProvider)
    if (!handle.registerInitialBuffer(initialCapacity, None)) handle.spilledToDisk = true
    handle
  }

  /**
   * Try to start a resident handle. An unsupported initial size, projected usage at or above
   * the threshold, or allocation/registration refusal returns None so the writer can use
   * FILE_ONLY. An unexpected error propagates; any unpublished buffer is closed.
   */
  def tryCreateMemoryWithSpill(
      initialCapacity: Long,
      maxBufferSize: Long,
      memoryThreshold: Double,
      spillFile: File,
      priority: Long = Long.MinValue,
      syncWrites: Boolean = false,
      capacityHintProvider: Option[(Long, Long) => Long] = None):
  Option[SpillablePartialFileHandle] = {
    if (!canSpillCapacity(initialCapacity, maxBufferSize)) {
      return None
    }

    val handle = new SpillablePartialFileHandle(PartialFileStorageMode.MEMORY_WITH_SPILL,
      spillFile, maxBufferSize, memoryThreshold, priority, syncWrites, capacityHintProvider)
    val result = Some(handle)
    if (handle.registerInitialBuffer(initialCapacity, Some(memoryThreshold))) result else None
  }
}
