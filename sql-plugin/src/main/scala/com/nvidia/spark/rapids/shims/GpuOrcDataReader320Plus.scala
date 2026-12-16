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
package com.nvidia.spark.rapids.shims

import java.nio.ByteBuffer

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuMetric
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.hive.common.io.DiskRangeList
import org.apache.orc.OrcProto
import org.apache.orc.impl.{BufferChunk, BufferChunkList, DataReaderProperties, InStream, OrcCodecPool}

abstract class GpuOrcDataReader320Plus(
    props: DataReaderProperties,
    inputFile: RapidsInputFile,
    metrics: Map[String, GpuMetric]) extends GpuOrcDataReaderBase(props, inputFile, metrics) {

  override protected def parseStripeFooter(buf: ByteBuffer, size: Int): OrcProto.StripeFooter = {
    OrcProto.StripeFooter.parseFrom(
      InStream.createCodedInputStream(InStream.create("footer",
        new BufferChunk(buf, 0), 0, size, compression)))
  }

  override def getCompressionOptions: InStream.StreamOptions = compression

  override def readFileData(chunks: BufferChunkList, forceDirect: Boolean): BufferChunkList = {
    if (chunks != null) {
      val planned = new ArrayBuffer[(BufferChunk, Long, Int)]
      val ranges = new ArrayBuffer[CopyRange]
      var totalSize = 0L
      var current: DiskRangeList = chunks.get
      while (current != null) {
        val len = current.getLength
        if (len > 0) {
          planned += ((current.asInstanceOf[BufferChunk], totalSize, len))
          ranges += new CopyRange(current.getOffset, len, totalSize)
          totalSize += len
        }
        current = current.next
      }
      if (ranges.nonEmpty) {
        withResource(HostMemoryBuffer.allocate(totalSize, false)) { hmb =>
          readRangesToHostMemory(hmb, ranges.toSeq)
          planned.foreach { case (chunk, outputOffset, len) =>
            val buffer = if (forceDirect) {
              val direct = ByteBuffer.allocateDirect(len)
              direct.put(hmb.asByteBuffer(outputOffset, len))
              direct.flip()
              direct
            } else {
              val bytes = new Array[Byte](len)
              hmb.getBytes(bytes, 0, outputOffset, len)
              ByteBuffer.wrap(bytes)
            }
            chunk.setChunk(buffer)
          }
        }
      }
    }
    chunks
  }

  override def close(): Unit = {
    if (compression.getCodec != null) {
      OrcCodecPool.returnCodec(compression.getCodec.getKind, compression.getCodec)
      compression.withCodec(null)
    }
    super.close()
  }
}
