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

import java.io.{EOFException, IOException}
import java.nio.ByteBuffer
import java.nio.channels.SeekableByteChannel
import java.nio.charset.StandardCharsets
import java.util.{List => JList, OptionalLong}

import scala.collection.JavaConverters._
import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{GpuMetric, LocalGpuMetric}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.filecache.FileCache
import com.nvidia.spark.rapids.jni.fileio.{RapidsInputFile, SeekableInputStream}
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.scalatest.funsuite.AnyFunSuite

class CachedColumnarInputFileSuite extends AnyFunSuite {

  private class ByteArrayChannel(data: Array[Byte], onClose: () => Unit)
      extends SeekableByteChannel {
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
    override def close(): Unit = {
      if (open) {
        open = false
        onClose()
      }
    }
  }

  private class InMemoryFileCache(failOnComplete: Boolean = false) extends FileCache {
    private val footers = mutable.HashMap.empty[String, Array[Byte]]
    private val ranges = mutable.HashMap.empty[(String, Long, Long), Array[Byte]]
    var cancelledTokens = 0
    var openChannels = 0
    var maxOpenChannels = 0

    def putRange(path: String, offset: Long, length: Long, bytes: Array[Byte]): Unit = {
      ranges.put((path, offset, length), bytes)
    }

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
            if (failOnComplete) {
              throw new IllegalStateException("complete boom")
            }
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
      ranges.get((file.path(), offset, length)).map { bytes =>
        openChannels += 1
        maxOpenChannels = math.max(maxOpenChannels, openChannels)
        new ByteArrayChannel(bytes, () => { openChannels -= 1 })
      }
    }

    override def startDataRangeCache(
        file: RapidsInputFile,
        offset: Long,
        length: Long): Option[FileCacheStartedToken] = {
      Some(new FileCacheStartedToken {
        override def complete(buff: HostMemoryBuffer): Unit = {
          withResource(buff) { b =>
            if (failOnComplete) {
              throw new IllegalStateException("complete boom")
            }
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

  private class RecordingInputFile(
      filePath: String,
      bytes: Array[Byte],
      failVectored: Boolean = false) extends RapidsInputFile {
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
      if (failVectored) {
        throw new IOException("vectored boom")
      }
      ranges.asScala.foreach { r =>
        output.setBytes(r.getOutputOffset, bytes, Math.toIntExact(r.getInputOffset),
          Math.toIntExact(r.getLength))
      }
    }
  }

  private class StringFooterColumnarFile(
      raw: RapidsInputFile,
      footerPayload: Array[Byte],
      metrics: Map[String, GpuMetric],
      failFooter: Boolean = false) extends BaseColumnarInputFile[String](raw, metrics) {
    var footerReads = 0
    var footerParses = 0

    override def readFooterBuffer(): HostMemoryBuffer = {
      footerReads += 1
      if (failFooter) {
        throw new IOException("footer boom")
      }
      val buf = HostMemoryBuffer.allocate(footerPayload.length, false)
      buf.setBytes(0L, footerPayload, 0, footerPayload.length)
      buf
    }

    override def parseFooter(footerBuffer: HostMemoryBuffer): String = {
      footerParses += 1
      new String(readBytes(footerBuffer), StandardCharsets.UTF_8)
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
    GpuMetric.FILECACHE_DATA_RANGE_READ_TIME -> new LocalGpuMetric,
    GpuMetric.READ_FS_TIME -> new LocalGpuMetric
  )

  private def readBytes(buf: HostMemoryBuffer): Array[Byte] = {
    val out = new Array[Byte](Math.toIntExact(buf.getLength))
    buf.getBytes(out, 0, 0L, out.length)
    out
  }

  test("readFooterBuffer and readFooter miss once, populate FileCache, and hit transparently") {
    val cache = new InMemoryFileCache
    val metrics = newMetrics()
    val expected = "PAR1footer-payloadPAR1"
    val raw = new RecordingInputFile("memory:///footer.parquet", Array.tabulate[Byte](64)(_.toByte))
    val uncached = new StringFooterColumnarFile(
      raw, expected.getBytes(StandardCharsets.UTF_8), metrics)
    val file: ColumnarInputFile[String] = CachedColumnarInputFile.wrap(uncached, cache, metrics)

    withResource(file.readFooterBuffer()) { first =>
      assert(new String(readBytes(first), StandardCharsets.UTF_8) == expected)
    }
    assert(uncached.footerReads == 1)
    assert(uncached.footerParses == 0)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_MISSES).value == 1L)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_MISSES_SIZE).value == expected.length.toLong)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_HITS).value == 0L)

    // Parsed readFooter() hits the cached buffer without calling delegate.readFooterBuffer().
    assert(file.readFooter() == expected)
    assert(uncached.footerReads == 1)
    assert(uncached.footerParses == 1)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_HITS).value == 1L)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_HITS_SIZE).value == expected.length.toLong)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_MISSES).value == 1L)
  }

  test("readFooterBuffer cancels FileCache token when delegate throws") {
    val cache = new InMemoryFileCache
    val metrics = newMetrics()
    val raw = new RecordingInputFile("memory:///err.parquet", Array.fill[Byte](16)(1))
    val uncached = new StringFooterColumnarFile(raw, Array.emptyByteArray, metrics,
      failFooter = true)
    val file: ColumnarInputFile[String] = CachedColumnarInputFile.wrap(uncached, cache, metrics)

    intercept[IOException](file.readFooter())
    assert(cache.cancelledTokens == 1)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_MISSES).value == 1L)
    assert(metrics(GpuMetric.FILECACHE_FOOTER_HITS).value == 0L)
  }

  test("readChunks serves hits with zero remote reads and keeps at most one open channel") {
    val data = Array.tabulate[Byte](128)(i => (i * 3).toByte)
    val cache = new InMemoryFileCache
    val metrics = newMetrics()
    val raw = new RecordingInputFile("memory:///ranges.parquet", data)
    val file: ColumnarInputFile[String] = CachedColumnarInputFile.wrap(
      new StringFooterColumnarFile(raw, Array.emptyByteArray, metrics), cache, metrics)

    val ranges = Seq(new CopyRange(32L, 16L, 0L), new CopyRange(64L, 24L, 16L)).asJava
    withResource(HostMemoryBuffer.allocate(40, false)) { out1 =>
      file.readChunks(out1, ranges)
      assert(readBytes(out1).sameElements(data.slice(32, 48) ++ data.slice(64, 88)))
    }
    assert(raw.vectoredCalls.size == 1)
    assert(metrics(GpuMetric.READ_FS_TIME).value > 0L)

    withResource(HostMemoryBuffer.allocate(40, false)) { out2 =>
      file.readChunks(out2, ranges)
      assert(readBytes(out2).sameElements(data.slice(32, 48) ++ data.slice(64, 88)))
    }
    assert(raw.vectoredCalls.size == 1)
    assert(cache.maxOpenChannels == 1)
    assert(cache.openChannels == 0)
    assert(metrics(GpuMetric.FILECACHE_DATA_RANGE_HITS).value == 2L)
    assert(metrics(GpuMetric.FILECACHE_DATA_RANGE_READ_TIME).value > 0L)
  }

  test("readChunks coalesces contiguous remote misses and caches each range individually") {
    val data = Array.tabulate[Byte](64)(i => (i + 1).toByte)
    val cache = new InMemoryFileCache
    val metrics = newMetrics()
    val raw = new RecordingInputFile("memory:///coalesce.parquet", data)
    val file: ColumnarInputFile[String] = CachedColumnarInputFile.wrap(
      new StringFooterColumnarFile(raw, Array.emptyByteArray, metrics), cache, metrics)

    // Pre-populate range [20, 30) in FileCache.
    withResource(HostMemoryBuffer.allocate(10, false)) { warm =>
      file.readChunks(warm, Seq(new CopyRange(20L, 10L, 0L)).asJava)
    }
    assert(raw.vectoredCalls.size == 1)

    // Request [0,10), [10,20), [20,30) [cached], [30,40) out of order.
    val mixed = Seq(
      new CopyRange(10L, 10L, 10L),
      new CopyRange(30L, 10L, 30L),
      new CopyRange(0L, 10L, 0L),
      new CopyRange(20L, 10L, 20L)).asJava
    withResource(HostMemoryBuffer.allocate(40, false)) { out =>
      file.readChunks(out, mixed)
      assert(readBytes(out).sameElements(data.slice(0, 40)))
    }

    // [0,10) + [10,20) coalesced into one remote read (0,20,0); [20,30) hit cache; [30,40) remote.
    assert(raw.vectoredCalls.size == 2)
    assert(raw.vectoredCalls(1) == Seq((0L, 20L, 0L), (30L, 10L, 30L)))
    assert(metrics(GpuMetric.FILECACHE_DATA_RANGE_HITS).value == 1L)

    // Follow-up read of [10,20) alone must hit FileCache with zero additional remote reads.
    withResource(HostMemoryBuffer.allocate(10, false)) { sub =>
      file.readChunks(sub, Seq(new CopyRange(10L, 10L, 0L)).asJava)
      assert(readBytes(sub).sameElements(data.slice(10, 20)))
    }
    assert(raw.vectoredCalls.size == 2)
    assert(metrics(GpuMetric.FILECACHE_DATA_RANGE_HITS).value == 2L)
  }

  test("readChunks does not coalesce non-contiguous output slots or overlapping inputs") {
    val data = Array.tabulate[Byte](64)(i => (i + 10).toByte)
    val cache = new InMemoryFileCache
    val metrics = newMetrics()
    val raw = new RecordingInputFile("memory:///gaps.parquet", data)
    val file: ColumnarInputFile[String] = CachedColumnarInputFile.wrap(
      new StringFooterColumnarFile(raw, Array.emptyByteArray, metrics), cache, metrics)

    // Contiguous input [0,10) and [10,20), but output has a 30-byte gap [10..40).
    val gapped = Seq(new CopyRange(0L, 10L, 0L), new CopyRange(10L, 10L, 40L)).asJava
    withResource(HostMemoryBuffer.allocate(50, false)) { out =>
      out.setBytes(0L, new Array[Byte](50), 0, 50)
      file.readChunks(out, gapped)
      val actual = readBytes(out)
      assert(actual.slice(0, 10).sameElements(data.slice(0, 10)))
      assert(actual.slice(10, 40).forall(_ == 0))
      assert(actual.slice(40, 50).sameElements(data.slice(10, 20)))
    }
    assert(raw.vectoredCalls.last == Seq((0L, 10L, 0L), (10L, 10L, 40L)))

    // Overlapping input [20,30) and [25,35) must stay separate.
    val overlapping = Seq(new CopyRange(20L, 10L, 0L), new CopyRange(25L, 10L, 10L)).asJava
    withResource(HostMemoryBuffer.allocate(20, false)) { out =>
      file.readChunks(out, overlapping)
      assert(readBytes(out).sameElements(data.slice(20, 30) ++ data.slice(25, 35)))
    }
    assert(raw.vectoredCalls.last == Seq((20L, 10L, 0L), (25L, 10L, 10L)))
  }

  test("wrap rejects an already-cached ColumnarInputFile") {
    val cache = new InMemoryFileCache
    val metrics = newMetrics()
    val raw = new RecordingInputFile("memory:///double.parquet", Array.fill[Byte](16)(1))
    val cached = CachedColumnarInputFile.wrap(
      new StringFooterColumnarFile(raw, Array.emptyByteArray, metrics), cache, metrics)

    assert(cached.path() == raw.path())
    assert(cached.getLength == raw.getLength)
    assert(cached.getLastModificationTime == raw.getLastModificationTime)
    intercept[IllegalArgumentException](CachedColumnarInputFile.wrap(cached, metrics))
    intercept[IllegalArgumentException](CachedColumnarInputFile.wrap(cached, cache, metrics))
    intercept[IllegalArgumentException](new CachedColumnarInputFile(cached, cache, metrics))
  }

  test("readChunks raises EOFException and closes channel on truncated cache payload") {
    val cache = new InMemoryFileCache
    val metrics = newMetrics()
    val raw = new RecordingInputFile("memory:///truncated.parquet", Array.fill[Byte](64)(1))
    val file: ColumnarInputFile[String] = CachedColumnarInputFile.wrap(
      new StringFooterColumnarFile(raw, Array.emptyByteArray, metrics), cache, metrics)

    // Store fewer bytes than the requested range length to trigger early EOF.
    cache.putRange(raw.path(), 32L, 16L, Array.fill[Byte](8)(2))
    val ranges = Seq(new CopyRange(32L, 16L, 0L), new CopyRange(48L, 8L, 16L)).asJava
    withResource(HostMemoryBuffer.allocate(24, false)) { out =>
      intercept[EOFException](file.readChunks(out, ranges))
    }
    assert(cache.openChannels == 0)
    assert(raw.vectoredCalls.isEmpty)
  }

  test("readChunks records miss metrics even when delegate throws") {
    val cache = new InMemoryFileCache
    val metrics = newMetrics()
    val raw = new RecordingInputFile(
      "memory:///fail-chunks.parquet", Array.fill[Byte](64)(1), failVectored = true)
    val file: ColumnarInputFile[String] = CachedColumnarInputFile.wrap(
      new StringFooterColumnarFile(raw, Array.emptyByteArray, metrics), cache, metrics)

    val ranges = Seq(new CopyRange(4L, 12L, 0L), new CopyRange(20L, 8L, 12L)).asJava
    withResource(HostMemoryBuffer.allocate(20, false)) { out =>
      intercept[IOException](file.readChunks(out, ranges))
    }
    assert(metrics(GpuMetric.FILECACHE_DATA_RANGE_MISSES).value == 2L)
    assert(metrics(GpuMetric.FILECACHE_DATA_RANGE_MISSES_SIZE).value == 20L)
  }

  test("token.complete failure propagates without calling token.cancel") {
    val cache = new InMemoryFileCache(failOnComplete = true)
    val metrics = newMetrics()
    val raw = new RecordingInputFile("memory:///complete-fail.parquet", Array.fill[Byte](64)(3))
    val file: ColumnarInputFile[String] = CachedColumnarInputFile.wrap(
      new StringFooterColumnarFile(raw, "PAR1abcPAR1".getBytes(StandardCharsets.UTF_8), metrics),
      cache, metrics)

    val footerErr = intercept[IllegalStateException](file.readFooter())
    assert(footerErr.getMessage == "complete boom")
    assert(cache.cancelledTokens == 0)

    withResource(HostMemoryBuffer.allocate(16, false)) { out =>
      val rangeErr = intercept[IllegalStateException] {
        file.readChunks(out, Seq(new CopyRange(4L, 16L, 0L)).asJava)
      }
      assert(rangeErr.getMessage == "complete boom")
    }
    assert(cache.cancelledTokens == 0)
  }
}
