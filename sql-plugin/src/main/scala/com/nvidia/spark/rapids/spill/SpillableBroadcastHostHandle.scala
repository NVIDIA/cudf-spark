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

import java.io.OutputStream

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{HostMemoryInputStream, SpillPriorities}
import com.nvidia.spark.rapids.Arm.withResource
import org.apache.commons.io.IOUtils

import org.apache.spark.sql.rapids.GpuTaskMetrics

/**
 * The handle for an executor's host copy of a broadcast's data. It spills before any task's
 * data, whichever thread read the broadcast, and `writeTo` copies it out without allocating, as
 * eviction from Spark's memory store needs. Its spills and its reads from disk count in the task
 * metrics `gpuBroadcastSpillToDiskBytes` and `gpuBroadcastBuildReadTime`.
 */
class SpillableBroadcastHostHandle private (buffer: HostMemoryBuffer)
    extends SpillableHostBufferHandle(buffer.getLength, host = Some(buffer)) {

  override protected def executeSpill(block: => Long): Long = {
    val spilledBytes = super.executeSpill(block)
    GpuTaskMetrics.get.recordBroadcastSpillToDisk(spilledBytes)
    spilledBytes
  }

  // In a task, only a GPU build reads a broadcast copy back. hostBatch reads one on driver
  // threads, where GpuTaskMetrics.get returns metrics that no task reports.
  override protected def readFromDisk(diskHandle: DiskHandle, hmb: HostMemoryBuffer): Unit =
    GpuTaskMetrics.get.broadcastBuildReadTime(super.readFromDisk(diskHandle, hmb))

  /**
   * Copy this handle's bytes to `out`, from host memory or from disk, without allocating a
   * host buffer. The caller keeps the handle open until this returns.
   */
  def writeTo(out: OutputStream): Unit = {
    val hostOrDisk: Either[HostMemoryBuffer, DiskHandle] = synchronized {
      if (closed) {
        throw new IllegalStateException("attempting to write a closed handle")
      // after spilling, the host can get removed asynchronously, so let's
      // use disk if it's defined even if host is still present
      } else if (disk.isDefined) {
        Right(disk.get)
      } else if (host.isDefined) {
        val hostBuf = host.get
        hostBuf.incRefCount()
        Left(hostBuf)
      } else {
        throw new IllegalStateException("open handle has no underlying buffer")
      }
    }
    val written = hostOrDisk match {
      case Left(hostBuf) =>
        withResource(hostBuf) { hb =>
          IOUtils.copyLarge(new HostMemoryInputStream(hb, sizeInBytes), out)
        }
      case Right(diskHandle) =>
        diskHandle.withInputWrappedStream(in => IOUtils.copyLarge(in, out))
    }
    if (written != sizeInBytes) {
      throw new IllegalStateException(
        s"Expected to write $sizeInBytes bytes, but wrote $written bytes")
    }
  }
}

object SpillableBroadcastHostHandle {
  /**
   * Track `buffer`, an executor's host copy of a broadcast's data, at
   * `SpillPriorities.BROADCAST_HOST_COPY_PRIORITY`.
   * @note This takes over ownership of buffer, and buffer should not be used after this.
   */
  def apply(buffer: HostMemoryBuffer): SpillableBroadcastHostHandle = {
    val handle = new SpillableBroadcastHostHandle(buffer)
    // Must be set before adding into the hostStore
    handle.taskPriority = SpillPriorities.BROADCAST_HOST_COPY_PRIORITY
    SpillFramework.stores.hostStore.trackNoSpill(handle)
    handle
  }
}
