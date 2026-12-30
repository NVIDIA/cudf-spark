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

package com.nvidia.spark.rapids.shuffle

import java.util.concurrent.{TimeoutException, TimeUnit}
import java.util.concurrent.atomic.AtomicBoolean

import scala.annotation.tailrec
import scala.collection.mutable.{ArrayBuffer, LongMap}

import com.nvidia.spark.rapids.Arm.closeOnExcept
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.shuffle.RapidsStreamingChunkController._

final case class StreamingSliceRange(offset: Long, length: Long)

/** The opaque transform record is empty when the payload needs no decoding. */
final case class StreamingPayloadChunk[T <: AutoCloseable](dataBytes: Long,
    metaBytes: Array[Byte], payload: T, transformRecordBytes: Array[Byte] = Array.emptyByteArray)
    extends AutoCloseable {
  require(dataBytes >= 0L && metaBytes != null, s"Invalid chunk: dataBytes=$dataBytes")
  private val closed = new AtomicBoolean(false)
  override def close(): Unit = if (closed.compareAndSet(false, true)) payload.safeClose()
}

final case class StreamingFrame[T <: AutoCloseable](
    partitionId: Int, chunks: Array[StreamingPayloadChunk[T]], alignedOffsets: Array[Long],
    alignedDataBytes: Long, wireMetaBytes: Int, atEnd: Boolean) extends AutoCloseable {
  def formatVersion: Byte = FRAME_FORMAT_VERSION
  override def close(): Unit = chunks.safeClose()
}

/** Buffers tiny post-filter fragments up to `minFrameBytes` within bounded frames. */
final class StreamingPartitionFrameCoalescer[T <: AutoCloseable](
    val partitionId: Int, val minFrameBytes: Long = 1L << 20,
    val maxFrameBytes: Long = DEFAULT_MAX_CHUNK_BYTES, val maxChunksPerFrame: Int = 128,
    val maxMetaPayloadBytes: Int = 192 << 10) extends AutoCloseable {
  require(minFrameBytes >= 0L && minFrameBytes <= maxFrameBytes && maxChunksPerFrame > 0)
  require(maxFrameBytes >= CHUNK_ALIGNMENT_BYTES && maxFrameBytes <= Int.MaxValue)
  require(maxMetaPayloadBytes >= CHUNK_META_ENTRY_HEADER_BYTES &&
    maxMetaPayloadBytes <= Int.MaxValue - FRAME_HEADER_BYTES)
  private val pending = new ArrayBuffer[StreamingPayloadChunk[T]]()
  private var pendingAligned = 0L
  private var pendingMeta = 0
  private var closed = false

  private def ensureOpen(): Unit =
    if (closed) throw new IllegalStateException(s"Coalescer for partition $partitionId is closed")

  private def buildAndReset(atEnd: Boolean): StreamingFrame[T] = {
    val chunks = pending.toArray
    var cursor = 0L
    val offsets = chunks.map { c =>
      val off = if (c.dataBytes == 0L) -1L else cursor
      cursor += alignUp(c.dataBytes)
      off
    }
    val frame = StreamingFrame(partitionId, chunks, offsets,
      pendingAligned, FRAME_HEADER_BYTES + pendingMeta, atEnd)
    pending.clear()
    pendingAligned = 0L
    pendingMeta = 0
    frame
  }

  def offer(chunk: StreamingPayloadChunk[T])(emit: StreamingFrame[T] => Unit): Unit =
    closeOnExcept(chunk) { c =>
      ensureOpen()
      require(c.transformRecordBytes != null, "Transform record must not be null")
      val cMeta = CHUNK_META_ENTRY_HEADER_BYTES.toLong + c.metaBytes.length +
        c.transformRecordBytes.length
      require(cMeta <= maxMetaPayloadBytes, s"Chunk metadata exceeds $maxMetaPayloadBytes bytes")
      val cAligned = alignUp(c.dataBytes)
      require(c.dataBytes <= maxFrameBytes && cAligned <= maxFrameBytes)
      if (pendingAligned + cAligned > maxFrameBytes || pendingMeta > maxMetaPayloadBytes - cMeta) {
        closeOnExcept(buildAndReset(atEnd = false))(emit)
      }
      pending += c
      pendingAligned += cAligned
      pendingMeta += cMeta.toInt
      if (pendingAligned >= minFrameBytes || pending.length == maxChunksPerFrame ||
          pendingMeta == maxMetaPayloadBytes) {
        closeOnExcept(buildAndReset(atEnd = false))(emit)
      }
    }

  /** Each successful emit takes ownership before slicing continues. Failure closes the coalescer
   * because earlier frames may already be in flight. */
  def sliceAndOffer(totalBytes: Long)(
      sliceFn: (Long, Long, Int) => (T, Array[Byte]))(
      emit: StreamingFrame[T] => Unit): Unit = closeOnExcept(this) { _ =>
    ensureOpen()
    computeSliceRanges(totalBytes, maxFrameBytes).zipWithIndex.foreach { case (range, i) =>
      val (payload, meta) = sliceFn(range.offset, range.length, i)
      offer(closeOnExcept(payload)(p => StreamingPayloadChunk(range.length, meta, p)))(emit)
    }
  }

  def flush(atEnd: Boolean): Option[StreamingFrame[T]] = {
    ensureOpen()
    if (pending.nonEmpty || atEnd) Some(buildAndReset(atEnd)) else None
  }

  override def close(): Unit = if (!closed) {
    closed = true
    pending.safeClose()
    pending.clear()
  }
}

/** One chunk credit counts one outstanding send (frame), not its constituent fragments.
 * Aligned data and wire metadata have separate budgets, so a full data frame still fits.
 * Predicate-only cancellation is observed on the next wakeup or fallback poll. */
final class RapidsStreamingChunkController(
    val maxPeerInFlightBytes: Long = 64L << 20, val maxTotalInFlightBytes: Long = 256L << 20,
    val maxPeerInFlightChunks: Int = 8, val pollIntervalMs: Long = 25L,
    nanoClock: () => Long = () => System.nanoTime(),
    val maxInFlightChunks: Int = 32, val maxInFlightMetaBytes: Long = 8L << 20)
    extends AutoCloseable {
  require(maxInFlightChunks > 0 && maxInFlightMetaBytes > 0L)
  require(maxPeerInFlightBytes > 0L && maxTotalInFlightBytes >= maxPeerInFlightBytes &&
    maxPeerInFlightChunks > 0 && pollIntervalMs > 0L,
    s"Invalid limits: peer=$maxPeerInFlightBytes, total=$maxTotalInFlightBytes")
  private final class PeerState(var bytes: Long = 0L, var chunks: Int = 0)
  private val peers = LongMap.empty[PeerState]
  private val lock = new Object()
  private var totalBytes = 0L
  private var totalMetaBytes = 0L
  private var totalChunks = 0
  private var closed = false
  private var failureCause: Throwable = _

  final class CreditLease private[RapidsStreamingChunkController] (
      val peerId: Long, val reservedBytes: Long, val wireMetaBytes: Int) extends AutoCloseable {
    private var released = false
    override def close(): Unit = lock.synchronized {
      if (!released) {
        released = true
        val peer = peers(peerId)
        peer.bytes -= reservedBytes
        peer.chunks -= 1
        if (peer.chunks == 0) peers.remove(peerId)
        totalBytes -= reservedBytes
        totalMetaBytes -= wireMetaBytes
        totalChunks -= 1
        lock.notifyAll()
      }
    }
  }

  def totalBytesInFlight: Long = lock.synchronized(totalBytes)
  def totalMetaBytesInFlight: Long = lock.synchronized(totalMetaBytes)
  def totalChunksInFlight: Int = lock.synchronized(totalChunks)
  def peerBytesInFlight(id: Long): Long = lock.synchronized(peers.get(id).fold(0L)(_.bytes))
  def peerChunksInFlight(id: Long): Int = lock.synchronized(peers.get(id).fold(0)(_.chunks))

  def tryAcquireCredit(peerId: Long, bytes: Long,
      wireMetaBytes: Int = 0): Option[CreditLease] = lock.synchronized {
    require(wireMetaBytes >= 0 && wireMetaBytes <= maxInFlightMetaBytes)
    require(bytes >= 0L && bytes <= maxPeerInFlightBytes, s"Invalid credit request: $bytes")
    if (failureCause != null) {
      throw new IllegalStateException("Streaming chunk controller failed", failureCause)
    }
    if (closed) throw new IllegalStateException("Streaming chunk controller is closed")
    if (totalChunks >= maxInFlightChunks || totalMetaBytes > maxInFlightMetaBytes - wireMetaBytes ||
        totalBytes > maxTotalInFlightBytes - bytes || peers.get(peerId).exists(p =>
        p.chunks >= maxPeerInFlightChunks || p.bytes > maxPeerInFlightBytes - bytes)) {
      None
    } else {
      val lease = Some(new CreditLease(peerId, bytes, wireMetaBytes))
      val peer = peers.getOrElseUpdate(peerId, new PeerState())
      peer.bytes += bytes
      peer.chunks += 1
      totalBytes += bytes
      totalMetaBytes += wireMetaBytes
      totalChunks += 1
      lease
    }
  }

  def acquireCredit(
      peerId: Long, bytes: Long, timeoutMs: Long, isCancelled: () => Boolean = () => false,
      onBlocked: () => Unit = () => (), wireMetaBytes: Int = 0): CreditLease = {
    require(timeoutMs >= 0L)
    val start = nanoClock()
    val timeout = TimeUnit.MILLISECONDS.toNanos(timeoutMs)
    val poll = TimeUnit.MILLISECONDS.toNanos(pollIntervalMs)
    @tailrec def acquire(blocked: Boolean): CreditLease = {
      if (Thread.currentThread().isInterrupted || isCancelled()) {
        throw new InterruptedException("Interrupted waiting for streaming chunk credit")
      }
      val result = lock.synchronized {
        val remaining = timeout - (nanoClock() - start)
        if (blocked && remaining <= 0L) {
          throw new TimeoutException(s"Timed out after ${timeoutMs}ms for $bytes B (peer $peerId)")
        }
        val lease = tryAcquireCredit(peerId, bytes, wireMetaBytes)
        if (blocked && lease.isEmpty) {
          TimeUnit.NANOSECONDS.timedWait(lock, math.min(poll, remaining))
        }
        lease
      }
      result match {
        case Some(lease) => lease
        case None =>
          if (!blocked && timeoutMs > 0L) onBlocked()
          acquire(blocked = true)
      }
    }
    acquire(blocked = false)
  }

  /** One credit slot per send, even for metadata-only frames. Success transfers ownership
   * of both frame and lease to the sender until completion. */
  def dispatchWithCredit[T <: AutoCloseable, R](
      peerId: Long, frame: StreamingFrame[T], timeoutMs: Long,
      isCancelled: () => Boolean = () => false, onBlocked: () => Unit = () => ())(
      send: (StreamingFrame[T], CreditLease) => R): R = closeOnExcept(frame) { f =>
    closeOnExcept(acquireCredit(peerId, f.alignedDataBytes, timeoutMs, isCancelled, onBlocked,
      f.wireMetaBytes))(lease => send(f, lease))
  }

  def fail(cause: Throwable): Unit = lock.synchronized {
    require(cause != null, "Failure cause must not be null")
    if (failureCause == null) failureCause = cause
    lock.notifyAll()
  }
  override def close(): Unit = lock.synchronized {
    closed = true
    lock.notifyAll()
  }
}

object RapidsStreamingChunkController {
  final val CHUNK_ALIGNMENT_BYTES = 256L
  final val DEFAULT_MAX_CHUNK_BYTES = 32L << 20
  final val FRAME_FORMAT_VERSION: Byte = 1
  final val FRAME_HEADER_BYTES = 20 + java.lang.Byte.BYTES // format version
  final val CHUNK_META_ENTRY_HEADER_BYTES = 16 + Integer.BYTES // transform record length

  @inline def alignUp(bytes: Long): Long =
    if (bytes <= 0L) 0L else ((bytes - 1L) | (CHUNK_ALIGNMENT_BYTES - 1L)) + 1L

  def computeSliceRanges(totalBytes: Long,
      maxChunkBytes: Long = DEFAULT_MAX_CHUNK_BYTES): Iterator[StreamingSliceRange] = {
    require(totalBytes >= 0L && maxChunkBytes >= CHUNK_ALIGNMENT_BYTES,
      s"Invalid slice input: totalBytes=$totalBytes, maxChunkBytes=$maxChunkBytes")
    val stride = maxChunkBytes & ~(CHUNK_ALIGNMENT_BYTES - 1L)
    val count = if (totalBytes == 0L) 1 else Math.toIntExact((totalBytes - 1L) / stride + 1L)
    Iterator.tabulate(count) { i =>
      val offset = i.toLong * stride
      StreamingSliceRange(offset, math.min(stride, totalBytes - offset))
    }
  }
}
