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

import java.io.IOException
import java.nio.ByteBuffer
import java.nio.channels.SeekableByteChannel
import java.util.{List => JList, OptionalLong}

import scala.collection.JavaConverters._
import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{GpuMetric, LocalGpuMetric}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.filecache.FileCache
import com.nvidia.spark.rapids.fileio.CachedRapidsInputFile.CacheKey
import com.nvidia.spark.rapids.jni.fileio.{RapidsInputFile, SeekableInputStream}
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.scalatest.funsuite.AnyFunSuite

class CachedRapidsInputFileSuite extends AnyFunSuite {

  private class ByteArrayChannel(data: Array[Byte]) extends SeekableByteChannel {
    private var pos = 0
    private var open = true

    override def read(dst: ByteBuffer): Int = {
      if (pos >= data.length) {
        return -1
      }
      val n = math.min(dst.remaining(), data.length - pos)
      dst.put(data, pos, n)
      pos += n
      n
    }

    override def write(src: ByteBuffer): Int = throw new UnsupportedOperationException
    override def position(): Long = pos.toLong
    override def position(newPosition: Long): SeekableByteChannel = {
      pos = Math.toIntExact(newPosition)
      this
    }
    override def size(): Long = data.length.toLong
    override def truncate(size: Long): SeekableByteChannel = throw new UnsupportedOperationException
    override def isOpen: Boolean = open
    override def close(): Unit = { open = false }
  }

  private class InMemoryFileCache extends FileCache {
    private val footers = mutable.HashMap.empty[String, Array[Byte]]
    private val ranges = mutable.HashMap.empty[(String, Long, Long), Array[Byte]]
    var cancelledTokens = 0

    override def getFooter(file: RapidsInputFile): Option[HostMemoryBuffer] = {
      footers.get(file.path()).map { bytes =>
        val buf = HostMemoryBuffer.allocate(bytes.length, false)
        buf.setBytes(0L, bytes, 0, bytes.length)
        buf
      }
    }

    override def startFooterCache(file: RapidsInputFile): Option[FileCacheStartedToken] = {
      Some(new FileCacheStartedToken {
        override def complete(buff: HostMemoryBuffer): Unit = {
          withResource(buff) { b =>
            val bytes = new Array[Byte](Math.toIntExact(b.getLength))
            b.getBytes(bytes, 0, 0L, bytes.length)
            footers.put(file.path(), bytes)
          }
        }
        override def cancel(): Unit = { cancelledTokens += 1 }
      })
    }

    override def getDataRangeChannel(
        file: RapidsInputFile,
        offset: Long,
        length: Long): Option[SeekableByteChannel] = {
      ranges.get((file.path(), offset, length)).map(new ByteArrayChannel(_))
    }

    override def startDataRangeCache(
        file: RapidsInputFile,
        offset: Long,
        length: Long): Option[FileCacheStartedToken] = {
      Some(new FileCacheStartedToken {
        override def complete(buff: HostMemoryBuffer): Unit = {
          withResource(buff) { b =>
            val bytes = new Array[Byte](Math.toIntExact(b.getLength))
            b.getBytes(bytes, 0, 0L, bytes.length)
            ranges.put((file.path(), offset, length), bytes)
          }
        }
        override def cancel(): Unit = { cancelledTokens += 1 }
      })
    }

    override def close(): Unit = {}
  }

  private class RecordingInputFile(filePath: String, bytes: Array[Byte]) extends RapidsInputFile {
    val vectoredCalls = new ArrayBuffer[Seq[(Long, Long, Long)]]()

    override def path(): String = filePath
    override def getLength: Long = bytes.length.toLong
    override def getLastModificationTime: OptionalLong = OptionalLong.of(1234L)
    override def open(): SeekableInputStream = throw new UnsupportedOperationException

    override def readTail(length: Long, output: HostMemoryBuffer): Unit = {
      val len = Math.toIntExact(length)
      output.setBytes(0L, bytes, bytes.length - len, len)
    }

    override def readVectored(output: HostMemoryBuffer, ranges: JList[CopyRange]): Unit = {
      val call = ranges.asScala.map(r => (r.getInputOffset, r.getLength, r.getOutputOffset)).toSeq
      vectoredCalls += call
      ranges.asScala.foreach { r =>
        output.setBytes(r.getOutputOffset, bytes, Math.toIntExact(r.getInputOffset),
          Math.toIntExact(r.getLength))
      }
    }
  }

  private def newMetrics(): Map[String, GpuMetric] = Map(
    GpuMetric.FILECACHE_FOOTER_HITS -> new LocalGpuMetric,
    GpuMetric.FILECACHE_FOOTER_HITS_SIZE -> new LocalGpuMetric,
    GpuMetric.FILECACHE_FOOTER_MISSES -> new LocalGpuMetric,
    GpuMetric.FILECACHE_FOOTER_MISSES_SIZE -> new LocalGpuMetric,
    GpuMetric.FILECACHE_FOOTER_READ_TIME -> new LocalGpuMetric,
    GpuMetric.FILECACHE_DATA_RANGE_HITS -> new LocalGpuMetric,
    GpuMetric.FILECACHE_DATA_RANGE_HITS_SIZE -> new LocalGpuMetric,
    GpuMetric.FILECACHE_DATA_RANGE_MISSES -> new LocalGpuMetric,
    GpuMetric.FILECACHE_DATA_RANGE_MISSES_SIZE -> new LocalGpuMetric,
    GpuMetric.FILECACHE_DATA_RANGE_READ_TIME -> new LocalGpuMetric
  )

  private def readBytes(buf: HostMemoryBuffer): Array[Byte] = {
    val out = new Array[Byte](Math.toIntExact(buf.getLength))
    buf.getBytes(out, 0, 0L, out.length)
    out
  }

  test("footer CacheKey misses once, populates FileCache, and hits without calling loader") {
    val cache = new InMemoryFileCache
    val metrics = newMetrics()
    val raw = new RecordingInputFile("memory:///footer.parquet", Array.tabulate[Byte](64)(_.toByte))
    val cached = new CachedRapidsInputFile(raw, cache, metrics)
    val expected = "PAR1footer-payloadPAR1".getBytes("UTF-8")
    var loaderCalls = 0

    def loadFooter(): HostMemoryBuffer = {
      loaderCalls += 1
      val buf = HostMemoryBuffer.allocate(expected.length, false)
      buf.setBytes(0L, expected, 0, expected.length)
      buf
    }

    withResource(cached.getOrLoad(CacheKey.footer(), () => loadFooter())) { first =>
      assert(readBytes(first).sameElements(expected))
    }
    assert(loaderCalls == 1)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_MISSES).value == 1L)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_MISSES_SIZE).value == expected.length.toLong)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_HITS).value == 0L)

    withResource(cached.getOrLoad(CacheKey.footer(), () => loadFooter())) { second =>
      assert(readBytes(second).sameElements(expected))
    }
    assert(loaderCalls == 1)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_HITS).value == 1L)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_HITS_SIZE).value == expected.length.toLong)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_MISSES).value == 1L)
  }

  test("footer CacheKey cancels token when loader throws") {
    val cache = new InMemoryFileCache
    val metrics = newMetrics()
    val raw = new RecordingInputFile("memory:///err.parquet", Array.fill[Byte](16)(1))
    val cached = new CachedRapidsInputFile(raw, cache, metrics)

    intercept[IOException] {
      cached.getOrLoad(CacheKey.footer(), () => throw new IOException("boom"))
    }
    assert(cache.cancelledTokens == 1)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_HITS).value == 0L)
  }

  test("dataRange CacheKey and readVectored serve hits with zero remote reads") {
    val data = Array.tabulate[Byte](128)(i => (i * 3).toByte)
    val cache = new InMemoryFileCache
    val metrics = newMetrics()
    val raw = new RecordingInputFile("memory:///ranges.parquet", data)
    val cached = new CachedRapidsInputFile(raw, cache, metrics)

    // Test single dataRange CacheKey via getOrLoad.
    var loadCount = 0
    def loadSlice(): HostMemoryBuffer = {
      loadCount += 1
      val buf = HostMemoryBuffer.allocate(16, false)
      buf.setBytes(0L, data, 8, 16)
      buf
    }
    withResource(cached.getOrLoad(CacheKey.dataRange(8L, 16L), () => loadSlice())) { first =>
      assert(readBytes(first).sameElements(data.slice(8, 24)))
    }
    withResource(cached.getOrLoad(CacheKey.dataRange(8L, 16L), () => loadSlice())) { second =>
      assert(readBytes(second).sameElements(data.slice(8, 24)))
    }
    assert(loadCount == 1)
    assert(metrics(GpuMetric.FILECACHE_DATA_RANGE_MISSES).value == 1L)
    assert(metrics(GpuMetric.FILECACHE_DATA_RANGE_HITS).value == 1L)

    // Test readVectored miss -> hit with zero delegate calls on pass 2.
    val ranges = Seq(new CopyRange(32L, 16L, 0L), new CopyRange(64L, 24L, 16L)).asJava
    withResource(HostMemoryBuffer.allocate(40, false)) { out1 =>
      cached.readVectored(out1, ranges)
      assert(readBytes(out1).sameElements(data.slice(32, 48) ++ data.slice(64, 88)))
    }
    assert(raw.vectoredCalls.size == 1)

    withResource(HostMemoryBuffer.allocate(40, false)) { out2 =>
      cached.readVectored(out2, ranges)
      assert(readBytes(out2).sameElements(data.slice(32, 48) ++ data.slice(64, 88)))
    }
    assert(raw.vectoredCalls.size == 1)
    assert(metrics(GpuMetric.FILECACHE_DATA_RANGE_HITS).value == 3L)
    assert(metrics(GpuMetric.FILECACHE_DATA_RANGE_READ_TIME).value > 0L)
  }

  test("readVectored coalesces contiguous remote misses and caches each range individually") {
    val data = Array.tabulate[Byte](64)(i => (i + 1).toByte)
    val cache = new InMemoryFileCache
    val metrics = newMetrics()
    val raw = new RecordingInputFile("memory:///coalesce.parquet", data)
    val cached = new CachedRapidsInputFile(raw, cache, metrics)

    // Pre-populate range [20, 30) in FileCache.
    withResource(HostMemoryBuffer.allocate(10, false)) { warm =>
      cached.readVectored(warm, Seq(new CopyRange(20L, 10L, 0L)).asJava)
    }
    assert(raw.vectoredCalls.size == 1)

    // Request [0,10), [10,20), [20,30) [cached], [30,40) out of order.
    val mixed = Seq(
      new CopyRange(10L, 10L, 10L),
      new CopyRange(30L, 10L, 30L),
      new CopyRange(0L, 10L, 0L),
      new CopyRange(20L, 10L, 20L)).asJava
    withResource(HostMemoryBuffer.allocate(40, false)) { out =>
      cached.readVectored(out, mixed)
      assert(readBytes(out).sameElements(data.slice(0, 40)))
    }

    // [0,10) + [10,20) coalesced into one remote read (0,20,0); [20,30) hit cache; [30,40) remote.
    assert(raw.vectoredCalls.size == 2)
    assert(raw.vectoredCalls(1) == Seq((0L, 20L, 0L), (30L, 10L, 30L)))
    assert(metrics(GpuMetric.FILECACHE_DATA_RANGE_HITS).value == 1L)

    // Follow-up read of [10,20) alone must hit FileCache with zero additional remote reads.
    withResource(HostMemoryBuffer.allocate(10, false)) { sub =>
      cached.readVectored(sub, Seq(new CopyRange(10L, 10L, 0L)).asJava)
      assert(readBytes(sub).sameElements(data.slice(10, 20)))
    }
    assert(raw.vectoredCalls.size == 2)
    assert(metrics(GpuMetric.FILECACHE_DATA_RANGE_HITS).value == 2L)
  }

  test("readVectored does not coalesce non-contiguous output slots or overlapping inputs") {
    val data = Array.tabulate[Byte](64)(i => (i + 10).toByte)
    val cache = new InMemoryFileCache
    val raw = new RecordingInputFile("memory:///gaps.parquet", data)
    val cached = new CachedRapidsInputFile(raw, cache, newMetrics())

    // Contiguous input [0,10) and [10,20), but output has a 30-byte gap [10..40).
    val gapped = Seq(new CopyRange(0L, 10L, 0L), new CopyRange(10L, 10L, 40L)).asJava
    withResource(HostMemoryBuffer.allocate(50, false)) { out =>
      out.setBytes(0L, new Array[Byte](50), 0, 50)
      cached.readVectored(out, gapped)
      val actual = readBytes(out)
      assert(actual.slice(0, 10).sameElements(data.slice(0, 10)))
      assert(actual.slice(10, 40).forall(_ == 0))
      assert(actual.slice(40, 50).sameElements(data.slice(10, 20)))
    }
    assert(raw.vectoredCalls.last == Seq((0L, 10L, 0L), (10L, 10L, 40L)))

    // Overlapping input [20,30) and [25,35) must stay separate.
    val overlapping = Seq(new CopyRange(20L, 10L, 0L), new CopyRange(25L, 10L, 10L)).asJava
    withResource(HostMemoryBuffer.allocate(20, false)) { out =>
      cached.readVectored(out, overlapping)
      assert(readBytes(out).sameElements(data.slice(20, 30) ++ data.slice(25, 35)))
    }
    assert(raw.vectoredCalls.last == Seq((20L, 10L, 0L), (25L, 10L, 10L)))
  }
}
