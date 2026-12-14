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

/** Inspect and replay the Zstd frame header without owning reader memory accounting. */
private[spark] class ZstdWorkspaceEstimator(
    estimateSize: (Array[Byte], Int) => Long = ZstdMemoryEstimator.estimateDStreamSize)
    extends CodecWorkspaceEstimator with Logging {
  override def estimate(in: InputStream): CodecWorkspaceEstimate = {
    closeOnExcept(new PushbackInputStream(in, 18)) { replay =>
      val header = new Array[Byte](18) // ZSTD_FRAMEHEADERSIZE_MAX, including magic bytes
      var length = 0
      // Only estimator failures are recoverable here. Input reads remain outside this
      // catch so truncated streams and I/O failures follow Spark's normal fetch failure path.
      def estimateOrFallback(): Long = {
        try {
          val size = estimateSize(header, length)
          require(size > 0 || (size < 0 && size >= -header.length && -size > length),
            "Invalid Zstd workspace estimate or header request")
          size
        } catch {
          case e @ (_: LinkageError | NonFatal(_)) =>
            logWarning("Unable to estimate Zstd decoder workspace; using a fixed 1 MiB " +
              "reservation for this reader task. This is approximate accounting, not a " +
              "memory bound.", e)
            ZstdWorkspaceEstimator.FALLBACK_BYTES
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
      CodecWorkspaceEstimate(size, replay)
    }
  }
}

private[spark] object ZstdWorkspaceEstimator {
  val FALLBACK_BYTES: Long = 1024L * 1024L
}
