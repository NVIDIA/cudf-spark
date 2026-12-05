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

package com.nvidia.spark.rapids.parquet

import ai.rapids.cudf.{ByteRange, DeviceMemoryBuffer, HostMemoryBuffer}
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange

/** How a `HybridScanFileByteSource` reads the ranges of its file that it does not have. */
private[parquet] trait HybridScanRangeReader extends AutoCloseable {
  /** Read `ranges` of `inputFile` into `buffer` at their output offsets. */
  def readToHost(
      inputFile: RapidsInputFile,
      buffer: HostMemoryBuffer,
      ranges: Seq[CopyRange]): Unit

  /** See `HybridScanByteSource.isDeviceReadDirect`. */
  def isDeviceReadDirect(ranges: Array[ByteRange]): Boolean = false

  /** Read `ranges` of the file into `buffer` at their output offsets. */
  def readToDevice(buffer: DeviceMemoryBuffer, ranges: Seq[CopyRange]): Unit =
    throw new UnsupportedOperationException("this reader cannot read to the device")

  /** The size of the file, which a device read's aligned blocks must not run past. */
  def fileSize: Long =
    throw new UnsupportedOperationException("this reader cannot read to the device")

  override def close(): Unit = { /* Nothing to close by default */ }
}
