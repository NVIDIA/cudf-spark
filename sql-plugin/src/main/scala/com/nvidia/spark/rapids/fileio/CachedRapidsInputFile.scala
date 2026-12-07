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

import java.nio.channels.SeekableByteChannel
import java.util.{ArrayList => JArrayList, List => JList, OptionalLong}

import scala.collection.JavaConverters._
import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{GpuMetric, HostMemoryOutputStream, NoopMetric}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuMetric.{FILECACHE_DATA_RANGE_HITS, FILECACHE_DATA_RANGE_HITS_SIZE,
  FILECACHE_DATA_RANGE_MISSES, FILECACHE_DATA_RANGE_MISSES_SIZE, FILECACHE_DATA_RANGE_READ_TIME}
import com.nvidia.spark.rapids.filecache.FileCache
import com.nvidia.spark.rapids.jni.fileio.{RapidsInputFile, SeekableInputStream}
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange

/**
 * A {@link RapidsInputFile} wrapper that transparently caches {@link #readVectored} byte ranges
 * through {@link FileCache}. Callers such as Parquet dictionary and bloom filter readers benefit
 * from range caching without embedding cache lookup or population logic.
 */
final class CachedRapidsInputFile(
    val delegate: RapidsInputFile,
    metrics: Map[String, GpuMetric] = Map.empty) extends RapidsInputFile {

  private case class CachedCopy(
      channel: SeekableByteChannel,
      length: Long,
      outputOffset: Long) extends AutoCloseable {
    override def close(): Unit = channel.close()
  }

  override def path(): String = delegate.path()

  override def getLength(): Long = delegate.getLength()

  override def getLastModificationTime(): OptionalLong = delegate.getLastModificationTime()

  override def open(): SeekableInputStream = delegate.open()

  override def readTail(length: Long, output: HostMemoryBuffer): Unit = {
    delegate.readTail(length, output)
  }

  override def readVectored(output: HostMemoryBuffer, ranges: JList[CopyRange]): Unit = {
    if (!ranges.isEmpty) {
      val remoteRanges = new JArrayList[CopyRange](ranges.size())
      withResource(new ArrayBuffer[CachedCopy](ranges.size())) { cachedRanges =>
        ranges.asScala.foreach { range =>
          if (range.getLength > 0) {
            FileCache.get.getDataRangeChannel(
              delegate, range.getInputOffset, range.getLength) match {
              case Some(channel) =>
                cachedRanges += CachedCopy(channel, range.getLength, range.getOutputOffset)
              case None =>
                remoteRanges.add(range)
            }
          }
        }
        if (cachedRanges.nonEmpty) {
          val out = new HostMemoryOutputStream(output)
          val hitsMetric = metrics.getOrElse(FILECACHE_DATA_RANGE_HITS, NoopMetric)
          val hitsSizeMetric = metrics.getOrElse(FILECACHE_DATA_RANGE_HITS_SIZE, NoopMetric)
          val readTimeMetric = metrics.getOrElse(FILECACHE_DATA_RANGE_READ_TIME, NoopMetric)
          cachedRanges.foreach { cached =>
            hitsMetric += 1
            hitsSizeMetric += cached.length
            val startNs = System.nanoTime()
            try {
              out.seek(cached.outputOffset)
              out.copyFromChannel(cached.channel, cached.length)
            } finally {
              readTimeMetric += (System.nanoTime() - startNs)
            }
          }
        }
      }
      if (!remoteRanges.isEmpty) {
        delegate.readVectored(output, remoteRanges)
        val missesMetric = metrics.getOrElse(FILECACHE_DATA_RANGE_MISSES, NoopMetric)
        val missesSizeMetric = metrics.getOrElse(FILECACHE_DATA_RANGE_MISSES_SIZE, NoopMetric)
        remoteRanges.asScala.foreach { range =>
          missesMetric += 1
          missesSizeMetric += range.getLength
          FileCache.get.startDataRangeCache(delegate, range.getInputOffset, range.getLength)
            .foreach { token =>
              var completed = false
              try {
                token.complete(output.slice(range.getOutputOffset, range.getLength))
                completed = true
              } finally {
                if (!completed) {
                  token.cancel()
                }
              }
            }
        }
      }
    }
  }
}

object CachedRapidsInputFile {
  def wrap(inputFile: RapidsInputFile, metrics: Map[String, GpuMetric]): RapidsInputFile = {
    inputFile match {
      case cached: CachedRapidsInputFile => cached
      case other => new CachedRapidsInputFile(other, metrics)
    }
  }
}
