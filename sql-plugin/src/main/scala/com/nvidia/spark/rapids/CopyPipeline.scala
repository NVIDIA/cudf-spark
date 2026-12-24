/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids

import ai.rapids.cudf.{BaseDeviceMemoryBuffer, ColumnVector, Cuda, HostColumnVector, HostMemoryBuffer, MemoryBuffer}

/** Selects staging and allocation policy without exposing it to copy callers. */
private[rapids] object CopyPipeline {
  // Only used after an undrained CUDA failure. Keep both native ownership and Java reachability;
  // retaining a DeviceMemoryBufferView alone cannot keep its owning column alive.
  private def quarantine(failure: Throwable, resources: Seq[AnyRef]): Unit = {
    resources.filter(_ != null).foreach { resource =>
      resource match {
        case buffer: MemoryBuffer => buffer.incRefCount()
        case column: GpuColumnVector => column.incRefCount()
        case column: RapidsHostColumnVector => column.incRefCount()
        case column: ColumnVector => column.incRefCount()
        case column: HostColumnVector => column.incRefCount()
        case _ => throw new IllegalArgumentException("Expected a refcounted copy owner")
      }
      StagedCopyService.quarantine(failure, resource)
    }
  }

  private[rapids] def synchronizeWithFallback(streamSync: () => Unit,
      deviceSync: () => Unit, onUnsafe: Throwable => Unit): Unit = {
    try {
      streamSync()
    } catch {
      case failure: Throwable =>
        try {
          deviceSync()
        } catch {
          case deviceFailure: Throwable =>
            failure.addSuppressed(deviceFailure)
            onUnsafe(failure)
        }
        throw failure
    }
  }

  def synchronize(stream: Cuda.Stream, owners: => Seq[AnyRef] = Seq.empty): Unit = {
    synchronizeWithFallback(() => stream.sync(), () => Cuda.deviceSynchronize(),
      failure => quarantine(failure, owners))
  }

  def drainOnFailure(stream: Cuda.Stream, failure: Throwable,
      owners: => Seq[AnyRef] = Seq.empty): Unit = {
    try {
      synchronize(stream, owners)
    } catch {
      case syncFailure: Throwable => failure.addSuppressed(syncFailure)
    }
    // A staged worker can have failed to drain even when the caller stream is drainable.
    if (StagedCopyService.hasTerminalFailure) {
      quarantine(failure, owners)
    }
  }

  def allocateHostDestination(bytes: Long): HostMemoryBuffer = {
    if (StagedCopyService.isDeviceToHostStagingEnabled) {
      HostAlloc.allocPageableForDeviceToHost(bytes)
    } else {
      HostMemoryBuffer.allocate(bytes)
    }
  }

  def tryAllocateHostDestination(bytes: Long): Option[HostMemoryBuffer] = {
    if (StagedCopyService.isDeviceToHostStagingEnabled) {
      HostAlloc.tryAllocPageableForDeviceToHost(bytes)
    } else {
      HostAlloc.tryAlloc(bytes)
    }
  }

  def allocateHostSource(bytes: Long): HostMemoryBuffer = {
    if (StagedCopyService.isHostToDeviceStagingEnabled && bytes > 0) {
      HostAlloc.alloc(bytes, preferPinned = false)
    } else {
      HostMemoryBuffer.allocate(bytes)
    }
  }

  private def stageToHost(dst: HostMemoryBuffer, dstOffset: Long,
      src: BaseDeviceMemoryBuffer, srcOffset: Long, length: Long, stream: Cuda.Stream): Boolean = {
    if (StagedCopyService.isDeviceToHostStagingEnabled &&
        HostAlloc.isNonPinnedBuffer(dst)) {
      StagedCopyService.copyDeviceToPageableHost(dst, dstOffset, src, srcOffset, length, stream)
      true
    } else {
      false
    }
  }

  private def stageToDevice(dst: BaseDeviceMemoryBuffer, dstOffset: Long,
      src: HostMemoryBuffer, srcOffset: Long, length: Long, stream: Cuda.Stream): Boolean = {
    if (StagedCopyService.isHostToDeviceStagingEnabled &&
        HostAlloc.isNonPinnedBuffer(src)) {
      StagedCopyService.copyPageableHostToDevice(dst, dstOffset, src, srcOffset, length, stream)
      true
    } else {
      false
    }
  }

  /** Completes the copy before returning. */
  def copyToHost(dst: HostMemoryBuffer, dstOffset: Long,
      src: BaseDeviceMemoryBuffer, srcOffset: Long, length: Long, stream: Cuda.Stream): Unit = {
    if (!stageToHost(dst, dstOffset, src, srcOffset, length, stream)) {
      dst.copyFromMemoryBuffer(dstOffset, src, srcOffset, length, stream)
    }
  }

  /**
   * Enqueues a direct copy on stream, or completes a staged copy before returning.
   * May block. Retain both buffers until stream synchronization, which is sufficient
   * for both paths: staged CPU work is already complete when this method returns.
   */
  def copyToHostAsync(dst: HostMemoryBuffer, dstOffset: Long,
      src: BaseDeviceMemoryBuffer, srcOffset: Long, length: Long, stream: Cuda.Stream): Unit = {
    if (StagedCopyService.isBelowMinimum(length) ||
        !stageToHost(dst, dstOffset, src, srcOffset, length, stream)) {
      dst.copyFromMemoryBufferAsync(dstOffset, src, srcOffset, length, stream)
    }
  }

  /** Completes the copy before returning. */
  def copyToDevice(dst: BaseDeviceMemoryBuffer, dstOffset: Long,
      src: HostMemoryBuffer, srcOffset: Long, length: Long, stream: Cuda.Stream): Unit = {
    if (!stageToDevice(dst, dstOffset, src, srcOffset, length, stream)) {
      dst.copyFromHostBuffer(dstOffset, src, srcOffset, length, stream)
    }
  }

  /** Same completion and lifetime contract as copyToHostAsync. */
  def copyToDeviceAsync(dst: BaseDeviceMemoryBuffer, dstOffset: Long,
      src: HostMemoryBuffer, srcOffset: Long, length: Long, stream: Cuda.Stream): Unit = {
    if (StagedCopyService.isBelowMinimum(length) ||
        !stageToDevice(dst, dstOffset, src, srcOffset, length, stream)) {
      dst.copyFromHostBufferAsync(dstOffset, src, srcOffset, length, stream)
    }
  }

  /** Retain the source and result until stream synchronization; staging may complete inline. */
  def copyToHostAsync(column: GpuColumnVector, stream: Cuda.Stream): RapidsHostColumnVector = {
    if (StagedCopyService.isDeviceToHostStagingEnabled) {
      try {
        new RapidsHostColumnVector(column.dataType,
          StagedHostCopy.copyToHostAsync(column.getBase, stream))
      } catch {
        case failure: Throwable =>
          if (StagedCopyService.hasTerminalFailure) {
            quarantine(failure, Seq(column))
          }
          throw failure
      }
    } else {
      column.copyToHostAsync(stream)
    }
  }
}
