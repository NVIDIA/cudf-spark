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

import java.io.IOException
import java.nio.ByteBuffer
import java.util.{Collections, List => JList, OptionalLong}

import scala.collection.JavaConverters._
import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{GpuMetric, HostMemoryOutputStream}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.filecache.FileCache
import com.nvidia.spark.rapids.fileio.{CachedColumnarInputFile, ColumnarInputFile, OrcColumnarInputFile}
import com.nvidia.spark.rapids.jni.fileio.{RapidsInputFile, SeekableInputStream}
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.hive.common.io.DiskRangeList
import org.apache.orc.{DataReader, OrcProto, StripeInformation}
import org.apache.orc.impl.{DataReaderProperties, OrcTail}


abstract class GpuOrcDataReaderBase(
    props: DataReaderProperties,
    protected val inputFile: RapidsInputFile,
    metrics: Map[String, GpuMetric]) extends DataReader {
  protected val filePathString = props.getPath.toString
  protected def fileCache: FileCache = FileCache.get
  protected val compression = props.getCompression
  protected lazy val columnarInputFile: ColumnarInputFile[OrcTail] = {
    val withErrorContext = new RapidsInputFile {
      override def path(): String = inputFile.path()
      override def getLength: Long = inputFile.getLength
      override def getLastModificationTime: OptionalLong = inputFile.getLastModificationTime
      override def open(): SeekableInputStream = inputFile.open()
      override def readTail(length: Long, output: HostMemoryBuffer): Unit =
        inputFile.readTail(length, output)
      override def readVectored(output: HostMemoryBuffer, ranges: JList[CopyRange]): Unit = {
        try {
          inputFile.readVectored(output, ranges)
        } catch {
          case e: IOException =>
            val rangeSummary = ranges.asScala.map(r =>
              s"${r.getInputOffset}:${r.getLength}").mkString(",")
            throw new IOException(s"Failed to read $filePathString ranges $rangeSummary", e)
        }
      }
    }
    CachedColumnarInputFile.wrap(
      new OrcColumnarInputFile(withErrorContext, props.getPath, metrics), fileCache, metrics)
  }

  // cache of the last stripe footer that was read and the corresponding stripe info for it
  private var lastStripeFooter: OrcProto.StripeFooter = null
  private var lastStripeFooterInfo: StripeInformation = null

  protected def parseStripeFooter(buf: ByteBuffer, size: Int): OrcProto.StripeFooter

  override def open(): Unit = {
    // File cache may preclude need to open remote file, so open remote file lazily.
  }

  override def readStripeFooter(stripe: StripeInformation): OrcProto.StripeFooter = {
    if (stripe == lastStripeFooterInfo) {
      return lastStripeFooter
    }
    val offset = stripe.getOffset + stripe.getIndexLength + stripe.getDataLength
    val tailLength = stripe.getFooterLength.toInt
    lastStripeFooter = try {
      withResource(HostMemoryBuffer.allocate(tailLength, false)) { hmb =>
        columnarInputFile.readChunks(
          hmb, Collections.singletonList(new CopyRange(offset, tailLength, 0)))
        // A direct ByteBuffer makes ORC use Hadoop's native direct decompressor, whose JNI
        // implementation may be unavailable. Copy to heap memory to use ORC's portable path.
        val tailBuf = ByteBuffer.allocate(tailLength)
        hmb.getBytes(tailBuf.array(), 0, 0, tailLength)
        parseStripeFooter(tailBuf, tailLength)
      }
    } catch {
      case e: IOException =>
        throw new IOException(
          s"Failed to read stripe footer $filePathString $offset:$tailLength", e)
    }
    lastStripeFooterInfo = stripe
    lastStripeFooter
  }

  override def isTrackingDiskRanges: Boolean = false

  override def releaseBuffer(buffer: ByteBuffer): Unit = {
    throw new IllegalStateException("should not be trying to release buffer")
  }

  def copyFileDataToHostStream(out: HostMemoryOutputStream, ranges: DiskRangeList): Unit = {
    val startPos = out.getPos
    // Cache and remote reads write directly to the backing buffer without advancing the stream.
    copyFileDataToHostStream(out, Seq((startPos, ranges)))
    // Advance the stream after the data is written so it points to the next write position.
    out.seek(startPos + getTotalLength(ranges))
  }

  def copyFileDataToHostStream(
      out: HostMemoryOutputStream,
      rangeGroups: Seq[(Long, DiskRangeList)]): Unit = {
    val ranges = new ArrayBuffer[CopyRange]
    rangeGroups.foreach { case (startPos, diskRanges) =>
      var outputOffset = startPos
      var current = diskRanges
      while (current != null) {
        val length = current.getLength
        if (length > 0) {
          ranges += new CopyRange(current.getOffset, length, outputOffset)
        }
        outputOffset += length
        current = current.next
      }
    }
    readRangesToHostMemory(out.buffer, ranges.toSeq)
  }

  private def getTotalLength(ranges: DiskRangeList): Long = {
    var totalLength = 0L
    var current = ranges
    while (current != null) {
      totalLength += current.getLength
      current = current.next
    }
    totalLength
  }

  protected def readRangesToHostMemory(
      output: HostMemoryBuffer,
      ranges: Seq[CopyRange]): Unit = {
    if (ranges.nonEmpty) {
      columnarInputFile.readChunks(output, ranges.asJava)
    }
  }

  override def close(): Unit = { /* Streams are opened and closed per read */ }

  // [Scala 2.13] This is needed because org.apache.orc.DataReader defines a public clone() method
  // which should be overidden here as a public member. The Scala 2.13 compiler enforces this now
  // which was a bug in the compiler previously.
  override def clone(): DataReader = {
    super.clone().asInstanceOf[DataReader]
  }
}
