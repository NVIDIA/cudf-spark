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
import java.util.concurrent.atomic.AtomicBoolean

import scala.util.control.NonFatal

import com.nvidia.spark.rapids.Arm.closeOnExcept
import com.nvidia.spark.rapids.jni.ZstdMemoryEstimator
import org.apache.commons.io.IOUtils

import org.apache.spark.internal.Logging

/** Inspect and replay the Zstd frame header without owning reader memory accounting. */
private[spark] class ZstdWorkspaceEstimator(
    estimateSize: (Array[Byte], Int) => Long = ZstdMemoryEstimator.estimateDStreamSize)
    extends CodecWorkspaceEstimator {
  import ZstdWorkspaceEstimator._
  override def estimate(in: InputStream): CodecWorkspaceEstimate = {
    closeOnExcept(new PushbackInputStream(in, MAX_FRAME_HEADER_SIZE)) { replay =>
      val header = new Array[Byte](MAX_FRAME_HEADER_SIZE)
      var length = 0
      // Only estimator failures are recoverable here. Input reads remain outside this
      // catch so truncated streams and I/O failures follow Spark's normal fetch failure path.
      def estimateOrFallback(): Long = {
        try {
          // JNI returns a positive workspace size, or a negative request for the total
          // header bytes needed (not additional bytes) before it can estimate the workspace.
          val size = estimateSize(header, length)
          require(size > 0 || (size < 0 && size >= -header.length && -size > length),
            "Invalid Zstd workspace estimate or header request")
          size
        } catch {
          case e: LinkageError =>
            warnOnce(linkageWarningLogged, "Unable to link the Zstd workspace estimator", e)
            FALLBACK_BYTES
          case NonFatal(e) =>
            warnOnce(estimationWarningLogged, "Unable to estimate Zstd decoder workspace", e)
            FALLBACK_BYTES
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

private[spark] object ZstdWorkspaceEstimator extends Logging {
  // ZSTD_FRAMEHEADERSIZE_MAX, including magic bytes.
  val MAX_FRAME_HEADER_SIZE = 18
  // A positive workspace reservation for the caller, never a JNI header-size request.
  val FALLBACK_BYTES: Long = 1024L * 1024L

  // Shared across reader tasks in this executor JVM, with one warning per failure category.
  private[rapids] val linkageWarningLogged = new AtomicBoolean(false)
  private[rapids] val estimationWarningLogged = new AtomicBoolean(false)

  private def warnOnce(logged: AtomicBoolean, message: String, cause: Throwable): Unit = {
    if (logged.compareAndSet(false, true)) {
      logWarning(message + "; using a fixed 1 MiB reservation for affected reader tasks. " +
        "This is approximate accounting, not a memory bound. Further warnings of this kind " +
        "are suppressed in this executor JVM.", cause)
    }
  }
}
