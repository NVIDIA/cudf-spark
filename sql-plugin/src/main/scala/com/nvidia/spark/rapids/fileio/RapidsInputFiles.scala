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

package com.nvidia.spark.rapids.fileio

import java.net.URI
import java.util.{List => JList}

import scala.collection.JavaConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{IntRangeWithOffset, PerfIO, RangeWithOffset, SuffixRangeWithOffset}
import com.nvidia.spark.rapids.fileio.hadoop.HadoopCloudReadSupport
import com.nvidia.spark.rapids.fileio.hadoop.HadoopCloudReadSupport.RangeReader
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.conf.Configuration

import org.apache.spark.sql.rapids.GpuTaskMetrics

object RapidsInputFiles extends HadoopCloudReadSupport {
  def isS3PerfEnabled: Boolean = PerfIO.isS3PerfEnabled
  def isGCSPerfEnabled: Boolean = PerfIO.isGCSPerfEnabled

  override def s3Reader(uri: URI, conf: Configuration): Option[RangeReader] = {
    val metrics = GpuTaskMetrics.get
    metrics.recordPerfioS3BackendOnce()
    if (isS3PerfEnabled) {
      Some(new PerfIORangeReader((output, ranges) =>
        PerfIO.readToHostMemory(conf, output, uri, ranges,
          metrics.perfioS3RequestLimiterMetricsRecorder).isDefined))
    } else {
      None
    }
  }

  override def gcsReader(uri: URI, conf: Configuration): Option[RangeReader] = {
    if (isGCSPerfEnabled) {
      Some(new PerfIORangeReader((output, ranges) => {
        val success = PerfIO.readToHostMemory(conf, output, uri, ranges).isDefined
        if (success) {
          GpuTaskMetrics.get.recordPerfioGCSBackendOnce()
        }
        success
      }))
    } else {
      None
    }
  }

  private class PerfIORangeReader(read: (HostMemoryBuffer, Seq[RangeWithOffset]) => Boolean)
    extends RangeReader {

    override def readVectored(output: HostMemoryBuffer, ranges: JList[CopyRange]): Boolean = {
      read(output, ranges.asScala.map { r =>
        IntRangeWithOffset(r.getInputOffset, r.getLength, r.getOutputOffset)
      }.toSeq)
    }

    override def readTail(length: Long, output: HostMemoryBuffer): Boolean = {
      read(output, Seq(SuffixRangeWithOffset(length, 0L)))
    }
  }
}
