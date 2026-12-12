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

import java.io.{EOFException, InputStream, PushbackInputStream}

import com.nvidia.spark.rapids.Arm.closeOnExcept
import com.nvidia.spark.rapids.jni.ZstdMemoryEstimator

/** Task-thread ownership of a reservation before the fetcher returns its stream. */
private[spark] class ZstdCodecReservation(
    val limiter: BytesInFlightLimiter,
    estimate: (Array[Byte], Int) => Long = ZstdMemoryEstimator.estimateDStreamSize) {
  private var overhead: Option[Long] = None
  private var pending = 0L

  def reserve(): Boolean = {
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

  // Called after decryption but BEFORE Spark constructs its decompressor. Replaying the
  // prefix preserves the original compressed stream, including its frame header.
  def prepare(in: InputStream): InputStream = {
    if (overhead.isDefined) {
      in
    } else {
      closeOnExcept(new PushbackInputStream(in, 18)) { replay =>
        val header = new Array[Byte](18) // ZSTD_FRAMEHEADERSIZE_MAX, including magic bytes
        var length = 0
        var size = estimate(header, length)
        while (size < 0) {
          val required = Math.toIntExact(-size)
          require(required > length && required <= header.length, "Invalid Zstd header request")
          while (length < required) {
            val b = replay.read()
            if (b < 0) throw new EOFException("Truncated Zstd frame header")
            header(length) = b.toByte
            length += 1
          }
          size = estimate(header, length)
        }
        require(size > 0, "Invalid Zstd workspace estimate")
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
  def takeReservation(): Long = {
    val size = pending
    pending = 0
    size
  }

  def cancelReservation(): Unit = limiter.releaseCodec(takeReservation())
}
