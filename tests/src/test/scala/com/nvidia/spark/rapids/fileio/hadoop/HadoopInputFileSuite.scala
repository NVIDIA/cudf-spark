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
import java.util.{Arrays, Collections, List => JList}

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.fileio.hadoop.HadoopCloudReadSupport.RangeReader
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.{Path, RawLocalFileSystem}
import org.scalatest.funsuite.AnyFunSuite

class HadoopInputFileSuite extends AnyFunSuite {
  test("copy buffer allocation is capped by the largest range") {
    val allocationSize = HadoopInputFile.getCopyBufferAllocationSize(
      Arrays.asList(new CopyRange(0, 1024, 0), new CopyRange(4096, 2048, 1024)),
      8 * 1024 * 1024)

    assertResult(2048)(allocationSize)
  }

  test("configured copy buffer size still limits large ranges") {
    val allocationSize = HadoopInputFile.getCopyBufferAllocationSize(
      Collections.singletonList(new CopyRange(0, 16 * 1024 * 1024, 0)),
      8 * 1024 * 1024)

    assertResult(8 * 1024 * 1024)(allocationSize)
  }

  test("Hadoop cloud files route vectored and suffix reads to the enabled backend") {
    val ranges = Collections.singletonList(new CopyRange(7, 1, 1))
    val reader = new RangeReader {
      override def readVectored(output: HostMemoryBuffer, actual: JList[CopyRange]): Boolean = {
        assert(actual == ranges)
        output.setByte(1, 7.toByte)
        true
      }
      override def readTail(length: Long, output: HostMemoryBuffer): Boolean = {
        assert(length == 2)
        output.setByte(0, 9.toByte)
        true
      }
    }

    val conf = new Configuration(false)
    val io = new HadoopFileIO(conf)
    val support = new HadoopCloudReadSupport {
      override def s3Reader(uri: URI, hadoopConf: Configuration): Option[RangeReader] = {
        assert(uri.getScheme == "s3a" && (hadoopConf eq conf))
        Some(reader)
      }
      override def gcsReader(uri: URI, hadoopConf: Configuration): Option[RangeReader] = {
        assert(Set("gs", "gcs").contains(uri.getScheme) && (hadoopConf eq conf))
        Some(reader)
      }
    }
    Seq("s3a" -> classOf[S3InputFile], "gs" -> classOf[GCSInputFile],
      "gcs" -> classOf[GCSInputFile]).foreach { case (scheme, expected) =>
      conf.set(s"fs.$scheme.impl", classOf[RawLocalFileSystem].getName)
      conf.setBoolean(s"fs.$scheme.impl.disable.cache", true)
      val path = new Path(s"$scheme://bucket/key")
      val input = io.newInputFile(path, support)
      assert(input.getClass == expected)
      assert(io.newInputFile(path, HadoopCloudReadSupport.disabled).getClass ==
        classOf[HadoopInputFile])
      withResource(HostMemoryBuffer.allocate(2)) { output =>
        input.readVectored(output, ranges)
        input.readTail(0, output)
        input.readTail(2, output)
        assert(output.getByte(0) == 9 && output.getByte(1) == 7)
      }
    }
  }
}
