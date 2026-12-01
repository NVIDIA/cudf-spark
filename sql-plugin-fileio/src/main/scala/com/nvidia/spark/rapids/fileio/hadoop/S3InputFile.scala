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
 * S3-backed `RapidsInputFile` for Hadoop-conf-driven (non-iceberg) reads.
 * {@code readVectored} issues batched byte-range GETs through the optimized
 * vectored-read path; the other operations delegate to the standard
 * `HadoopInputFile`.
 */
class S3InputFile private[hadoop] (
    filePath: Path,
    conf: Configuration,
    reader: RangeReader)
  extends HadoopInputFile(filePath, conf) {

  @throws[IOException]
  override def readVectored(
      output: HostMemoryBuffer,
      copyRanges: java.util.List[RapidsInputFile.CopyRange]): Unit = {
    require(reader.readVectored(output, copyRanges), "expected to use PerfIO to read")
  }

  /**
   * Issue a single suffix-range {@code GetObject} ({@code Range: bytes=-N}) for
   * the last {@code length} bytes. Avoids the {@code getLength()} round-trip the
   * default `RapidsInputFile#readTail` would make.
   */
  @throws[IOException]
  override def readTail(length: Long, output: HostMemoryBuffer): Unit = {
    if (length == 0) {
      return
    }
    if (length < 0) {
      throw new IllegalArgumentException("length must be non-negative")
    }
    require(reader.readTail(length, output), "expected to use PerfIO to read")
  }
}

object S3InputFile {
  @throws[IOException]
  def create(filePath: Path, conf: Configuration): S3InputFile = {
    val reader = HadoopCloudReadSupport.current.s3Reader(filePath.toUri, conf)
    new S3InputFile(filePath, conf, reader.getOrElse(HadoopCloudReadSupport.unavailable))
  }
}
