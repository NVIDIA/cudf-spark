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

package com.nvidia.spark.rapids.fileio.hadoop

import java.io.IOException

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.fileio.hadoop.HadoopCloudReadSupport.RangeReader
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path

/**
 * GCS-backed `RapidsInputFile` for Hadoop-conf-driven (non-iceberg) reads.
 * {@code readVectored} issues batched byte-range reads through the optimized
 * PerfIO path; the other operations delegate to the standard `HadoopInputFile`.
 */
class GCSInputFile private[hadoop] (
    filePath: Path,
    conf: Configuration,
    reader: RangeReader)
  extends HadoopInputFile(filePath, conf) {

  @throws[IOException]
  override def readVectored(
      output: HostMemoryBuffer,
      copyRanges: java.util.List[RapidsInputFile.CopyRange]): Unit = {
    checkRead(reader.readVectored(output, copyRanges))
  }

  /**
   * Issue a single suffix-range read for the last {@code length} bytes. Avoids
   * the {@code getLength()} round-trip the default `RapidsInputFile#readTail`
   * would make. PerfIO resolves the GCS suffix range internally.
   */
  @throws[IOException]
  override def readTail(length: Long, output: HostMemoryBuffer): Unit = {
    require(length >= 0, s"length must be non-negative, actual: $length")
    if (length > 0) {
      checkRead(reader.readTail(length, output))
    }
  }

  @throws[IOException]
  private def checkRead(success: Boolean): Unit = {
    if (!success) {
      throw new IOException(s"expected PerfIO to read GCS file ${path()}")
    }
  }
}

object GCSInputFile {
  @throws[IOException]
  def create(filePath: Path, conf: Configuration): GCSInputFile = {
    val reader = HadoopCloudReadSupport.current.gcsReader(filePath.toUri, conf)
    new GCSInputFile(filePath, conf, reader.getOrElse(HadoopCloudReadSupport.unavailable))
  }
}
