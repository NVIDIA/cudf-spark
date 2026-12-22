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

package com.nvidia.spark.rapids.gsm.store

import java.nio.ByteBuffer
import java.util.concurrent.{ConcurrentLinkedQueue, CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import scala.collection.JavaConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.gsm.GsmConf
import com.nvidia.spark.rapids.gsm.codec.{GsmCodec, GsmCompressor, GsmNoneCodec}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

/** The compressor against a recording CompressionListener, with no store: every group is
 *  reported once, onCompressed comes exactly once, partitions without rows are skipped,
 *  cancellation by the listener, by close and by dropCancelled, and close freeing the codec
 *  scratch. */
class GsmPartitionGroupedCompressorSuite extends AnyFunSuite with BeforeAndAfterAll {

  private val Parts = 8
  private val PartBytes = 1024L
  private val Offsets = Array.tabulate(Parts + 1)(_ * PartBytes)

  private var blockCache: CompressedBlockCache = _

  override def beforeAll(): Unit = {
    val conf = new GsmConf(Map("spark.cudf.gsm.maxCompressedCachedMB" -> "64").asJava)
    blockCache = new CompressedBlockCache(conf, false)
  }

  /** Records every call. Releases the blocks it is handed. */
  private class Recorder(@volatile var run: Boolean = true, emptyParts: Set[Int] = Set.empty)
      extends CompressionListener {
    val compressed = new ConcurrentLinkedQueue[Integer]()
    val failures = new ConcurrentLinkedQueue[String]()
    val groups = new AtomicInteger()
    val blocksHanded = new AtomicInteger()
    val done = new CountDownLatch(1)
    val onCompressedCalls = new AtomicInteger()
    @volatile var cancelled: Option[Boolean] = None

    override def shouldRun(start: Int, end: Int): Boolean = run
    override def isEmptyPartition(p: Int): Boolean = emptyParts.contains(p)
    override def onPartitionCompressed(p: Int, block: HostMemoryBuffer, compressedLen: Int,
                                       rawLen: Int): Unit = compressed.add(p)
    override def onFailure(where: String, cause: Throwable): Unit = failures.add(where)
    override def onGroupCompressed(blocks: Array[HostMemoryBuffer], lens: Array[Int],
                                   reduceIds: Array[Int], sizeMiB: Array[Int], n: Int,
                                   stats: GroupStats): Unit = {
      groups.incrementAndGet()
      blocksHanded.addAndGet(n)
      (0 until n).foreach(i => blocks(i).close())
    }
    override def onCompressed(c: Boolean): Unit = {
      cancelled = Some(c)
      onCompressedCalls.incrementAndGet()
      done.countDown()
    }

    def await(): Unit = assert(done.await(20, TimeUnit.SECONDS), "onCompressed not called")
  }

  /** GsmNoneCodec with {@code beforeCompress} run before each compress call. */
  private class HookedCodec(beforeCompress: () => Unit) extends GsmCodec {
    private val none = new GsmNoneCodec
    override def name(): String = none.name()
    override def maxCompressedLength(rawLen: Int): Int = none.maxCompressedLength(rawLen)
    override def compress(src: ByteBuffer, srcOff: Int, srcLen: Int, dst: ByteBuffer,
                          dstOff: Int, dstCap: Int): Int = {
      beforeCompress()
      none.compress(src, srcOff, srcLen, dst, dstOff, dstCap)
    }
    override def decompress(src: ByteBuffer, srcOff: Int, srcLen: Int, dst: ByteBuffer,
                            dstOff: Int, rawLen: Int): Unit =
      none.decompress(src, srcOff, srcLen, dst, dstOff, rawLen)
  }

  private def compressorConf(threads: Int, groupSize: Int): GsmConf =
    new GsmConf(Map(
      "spark.cudf.gsm.codecCompressThreads" -> threads.toString,
      "spark.cudf.gsm.compress.groupSize" -> groupSize.toString).asJava)

  private def withCompressor(codec: GsmCodec = new GsmNoneCodec, threads: Int = 2,
                             groupSize: Int = 2)(body: GsmPartitionGroupedCompressor => Unit)
      : Unit = {
    val c = new GsmPartitionGroupedCompressor(blockCache, new GsmCompressor(codec, 1L << 20),
      compressorConf(threads, groupSize))
    try body(c) finally c.close()
  }

  private def withSlab(body: HostMemoryBuffer => Unit): Unit = {
    val slab = HostMemoryBuffer.allocate(Parts * PartBytes, false)
    try {
      var i = 0L
      while (i < slab.getLength) { slab.setByte(i, (i % 251).toByte); i += 1 }
      body(slab)
    } finally slab.close()
  }

  test("every partition and group is reported, then onCompressed(false) once") {
    withCompressor() { c =>
      withSlab { slab =>
        val l = new Recorder
        c.submit(slab, Offsets, l)
        l.await()
        assert(l.compressed.asScala.toSeq.map(_.intValue).sorted === (0 until Parts))
        assert(l.groups.get === Parts / 2)
        assert(l.blocksHanded.get === Parts)
        assert(l.failures.isEmpty)
        assert(l.cancelled === Some(false))
        assert(l.onCompressedCalls.get === 1)
      }
    }
  }

  test("empty partitions are skipped") {
    withCompressor() { c =>
      withSlab { slab =>
        val l = new Recorder
        val offsets = Array[Long](0, 0, PartBytes, PartBytes, 2 * PartBytes)
        c.submit(slab, offsets, l)
        l.await()
        assert(l.compressed.asScala.toSeq.map(_.intValue).sorted === Seq(1, 3))
        assert(l.cancelled === Some(false))

        // Partitions without rows are skipped even with a non-empty byte range.
        val noRows = new Recorder(emptyParts = Set(1, 3))
        c.submit(slab, Offsets, noRows)
        noRows.await()
        assert(noRows.compressed.asScala.toSeq.map(_.intValue).sorted === Seq(0, 2, 4, 5, 6, 7))
        assert(noRows.blocksHanded.get === Parts - 2)
        assert(noRows.failures.isEmpty)
        assert(noRows.cancelled === Some(false))
      }
    }
  }

  test("shouldRun false cancels the batch without compressing") {
    withCompressor() { c =>
      withSlab { slab =>
        val l = new Recorder(run = false)
        c.submit(slab, Offsets, l)
        l.await()
        assert(l.compressed.isEmpty)
        assert(l.groups.get === 0)
        assert(l.cancelled === Some(true))
        assert(l.onCompressedCalls.get === 1)
      }
    }
  }

  test("a codec failure is reported per partition and the groups still finish") {
    val failing = new HookedCodec(() => throw new IllegalStateException("codec failed"))
    withCompressor(failing) { c =>
      withSlab { slab =>
        val l = new Recorder
        c.submit(slab, Offsets, l)
        l.await()
        assert(l.failures.asScala.toSeq.sorted === (0 until Parts).map(p => s"reduce=$p").sorted)
        assert(l.groups.get === Parts / 2)
        assert(l.blocksHanded.get === 0)
        assert(l.cancelled === Some(false))
      }
    }
  }

  test("close cancels the queued groups and waits for the running one to finish") {
    val entered = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    val blocking = new HookedCodec(() => {
      entered.countDown()
      release.await(20, TimeUnit.SECONDS)
    })
    withSlab { slab =>
      val l = new Recorder
      withCompressor(blocking, threads = 1, groupSize = 2) { c =>
        c.submit(slab, Offsets, l)
        assert(entered.await(20, TimeUnit.SECONDS))
        val closer = new Thread(() => c.close())
        closer.start()
        Thread.sleep(200)
        assert(closer.isAlive, "close returned while a group was running")
        release.countDown()
        closer.join(TimeUnit.SECONDS.toMillis(20))
        assert(!closer.isAlive)
        l.await()
      }
      assert(l.groups.get === 1)
      assert(l.cancelled === Some(true))
      assert(l.onCompressedCalls.get === 1)
    }
  }

  test("dropCancelled cancels the queued groups whose listener says not to run") {
    val entered = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    val blocking = new HookedCodec(() => {
      entered.countDown()
      release.await(20, TimeUnit.SECONDS)
    })
    withSlab { slab =>
      withCompressor(blocking, threads = 1, groupSize = 2) { c =>
        val a = new Recorder
        val b = new Recorder
        c.submit(slab, Offsets, a)
        c.submit(slab, Offsets, b)
        assert(entered.await(20, TimeUnit.SECONDS))
        a.run = false
        c.dropCancelled()
        release.countDown()
        a.await()
        b.await()
        assert(a.groups.get === 1)
        assert(a.cancelled === Some(true))
        assert(b.groups.get === Parts / 2)
        assert(b.cancelled === Some(false))
      }
    }
  }

  test("close frees the codec scratch once no group is running") {
    val codec = new GsmCompressor(new GsmNoneCodec, 1L << 20)
    val c = new GsmPartitionGroupedCompressor(blockCache, codec, compressorConf(2, 2))
    withSlab { slab =>
      val l = new Recorder
      c.submit(slab, Offsets, l)
      l.await()
    }
    assert(codec.retainedScratchBytes() > 0L)
    c.close()
    assert(codec.retainedScratchBytes() === 0L)
    c.close()
    assert(codec.retainedScratchBytes() === 0L)
  }

  test("submit after close reports onCompressed(true) at once") {
    withSlab { slab =>
      val l = new Recorder
      withCompressor() { c =>
        c.close()
        c.submit(slab, Offsets, l)
      }
      l.await()
      assert(l.groups.get === 0)
      assert(l.cancelled === Some(true))
      assert(l.onCompressedCalls.get === 1)
    }
  }
}
