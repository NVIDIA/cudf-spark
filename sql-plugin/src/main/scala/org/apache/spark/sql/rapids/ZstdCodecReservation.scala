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

package org.apache.spark.sql.rapids

import java.io.{InputStream, PushbackInputStream}

import scala.util.control.NonFatal

import com.nvidia.spark.rapids.Arm.closeOnExcept
import com.nvidia.spark.rapids.jni.ZstdMemoryEstimator
import org.apache.commons.io.IOUtils

import org.apache.spark.internal.Logging

/** Task-thread ownership of a reservation before the fetcher returns its stream. */
private[spark] class ZstdCodecReservation(
    val limiter: BytesInFlightLimiter,
    estimate: (Array[Byte], Int) => Long = ZstdMemoryEstimator.estimateDStreamSize)
    extends CodecReservation with Logging {
  private var overhead: Option[Long] = None
  private var pending = 0L

  override def reserve(): Boolean = {
    require(pending == 0, "Previous codec reservation was not transferred")
    overhead.forall { size =>
      if (limiter.acquireCodec(size)) {
        pending = size
        true
      } else {
        false
      }
    }
  }

  override def prepareInput: Option[InputStream => InputStream] = Some(prepare _)

  // Called after decryption but BEFORE Spark constructs its decompressor. Replaying the
  // prefix preserves the original compressed stream, including its frame header.
  def prepare(in: InputStream): InputStream = {
    if (overhead.isDefined) {
      in
    } else {
      closeOnExcept(new PushbackInputStream(in, 18)) { replay =>
        val header = new Array[Byte](18) // ZSTD_FRAMEHEADERSIZE_MAX, including magic bytes
        var length = 0
        // Only estimator failures are recoverable here. Input reads remain outside this
        // catch so truncated streams and I/O failures follow Spark's normal fetch failure path.
        def estimateOrFallback(): Long = {
          try {
            val size = estimate(header, length)
            require(size > 0 || (size < 0 && size >= -header.length && -size > length),
              "Invalid Zstd workspace estimate or header request")
            size
          } catch {
            case e @ (_: LinkageError | NonFatal(_)) =>
              logWarning("Unable to estimate Zstd decoder workspace; using a fixed 1 MiB " +
                "reservation for this reader task. This is approximate accounting, not a " +
                "memory bound.", e)
              ZstdCodecReservation.FALLBACK_BYTES
          }
        }
        var size = estimateOrFallback()
        while (size < 0) {
          val required = (-size).toInt
          IOUtils.readFully(replay, header, length, required - length)
          length = required
          size = estimateOrFallback()
        }
        replay.unread(header, 0, length)
        // The first block is opened before any batch or codec can hold this reader's quota.
        // Retain the reservation across the fetcher's internal codec-opening retries.
        require(limiter.acquireCodec(size), "First codec must be admitted on an empty reader")
        pending = size
        overhead = Some(size)
        replay
      }
    }
  }

  // POC assumption: all frames read by this task have the first frame's workspace needs.
  // This avoids scanning every compressed block. It is NOT a hard bound for mixed windows
  // or a different Zstd native build than the estimator; validate against malloc telemetry.
  override def takeReservation(): Long = {
    val size = pending
    pending = 0
    size
  }

  override def cancelReservation(): Unit = limiter.releaseCodec(takeReservation())
}

private[spark] object ZstdCodecReservation {
  val FALLBACK_BYTES: Long = 1024L * 1024L
}
