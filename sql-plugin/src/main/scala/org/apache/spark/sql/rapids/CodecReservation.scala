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

import java.io.InputStream

import com.nvidia.spark.rapids.Arm.closeOnExcept

/** Reader-owned, codec-independent accounting for a stream before the fetcher returns it.
 * The first estimate is cached for this reader task; each stream gets its own charge.
 */
private[spark] class CodecReservation(
    limiter: BytesInFlightLimiter,
    estimator: CodecWorkspaceEstimator) {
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

  // Preserve the fetcher's original wrapStream path when no inspection is needed.
  def prepareInput: Option[InputStream => InputStream] =
    if (estimator eq NoopCodecWorkspaceEstimator) None else Some(prepare _)

  // Called after decryption and before decompressor construction. Internal fetch retries
  // reuse the pending charge; only the stream returned to the reader takes ownership.
  def prepare(in: InputStream): InputStream = {
    if (overhead.isDefined) {
      in
    } else {
      val result = estimator.estimate(in)
      closeOnExcept(result.input) { prepared =>
        require(result.bytes >= 0, "Codec workspace estimate must not be negative")
        require(limiter.acquireCodec(result.bytes),
          "First codec must be admitted on an empty reader")
        pending = result.bytes
        overhead = Some(result.bytes)
        prepared
      }
    }
  }

  def takeReservation(): Long = {
    val size = pending
    pending = 0
    size
  }

  def cancelReservation(): Unit = limiter.releaseCodec(takeReservation())
}
