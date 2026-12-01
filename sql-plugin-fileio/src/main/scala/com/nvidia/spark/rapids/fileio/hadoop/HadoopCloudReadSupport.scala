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

import java.net.URI
import java.util.{List => JList}

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.conf.Configuration

/** Access to the executor's PerfIO clients and task metrics across the shim classloader. */
private[rapids] trait HadoopCloudReadSupport {
  import HadoopCloudReadSupport.RangeReader

  def s3Reader(uri: URI, conf: Configuration): Option[RangeReader] = None
  def gcsReader(uri: URI, conf: Configuration): Option[RangeReader] = None

}

private[rapids] object HadoopCloudReadSupport {
  trait RangeReader {
    def readVectored(output: HostMemoryBuffer, ranges: JList[CopyRange]): Boolean
    def readTail(length: Long, output: HostMemoryBuffer): Boolean
  }

  // Explicit cloud-file constructors can still open a Hadoop stream when PerfIO is disabled.
  private[hadoop] val unavailable: RangeReader = new RangeReader {
    override def readVectored(output: HostMemoryBuffer, ranges: JList[CopyRange]): Boolean = false
    override def readTail(length: Long, output: HostMemoryBuffer): Boolean = false
  }

  val disabled: HadoopCloudReadSupport = new HadoopCloudReadSupport {}
  @volatile var current: HadoopCloudReadSupport = disabled
}
