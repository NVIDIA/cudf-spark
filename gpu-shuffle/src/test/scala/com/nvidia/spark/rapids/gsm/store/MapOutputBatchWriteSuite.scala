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

import java.io.{File, IOException}
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.util.concurrent.{CountDownLatch, CyclicBarrier, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.gsm.GsmConf
import com.nvidia.spark.rapids.gsm.codec.{GsmCodec, GsmCompressor, GsmNoneCodec}
import com.nvidia.spark.rapids.gsm.metrics.{GsmCompressionStats, GsmNvtx}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

/** The life of a MapOutputBatchWrite against a real store: commit to finalize, abort, a codec
 *  failure, an fsync failure, duplicate and mismatched batches, partitions without rows, and a
 *  shuffle or app removed while its groups are queued. Needs a GPU for the pinned slabs. */
class MapOutputBatchWriteSuite extends AnyFunSuite with BeforeAndAfterAll {

  private val App = "app_1"
  private val Exec = "1"
  private val Parts = 4
  private val PartBytes = 4096L
  private val Offsets = Array.tabulate(Parts + 1)(_ * PartBytes)

  private var dir: File = _
  private var conf: GsmConf = _
  private var fileManager: GsmFileManager = _
  private var blockCache: CompressedBlockCache = _
  private var diskSink: GsmDiskSink = _
  private var budget: IngestBudget = _
  private val shuffleIds = new AtomicInteger()

  override def beforeAll(): Unit = {
    dir = Files.createTempDirectory("gsm-write-suite").toFile
    conf = new GsmConf(Map(
      "spark.cudf.gsm.maxCompressedCachedMB" -> "64",
      "spark.cudf.gsm.compress.algo" -> "none").asJava)
    fileManager = new GsmFileManager()
    fileManager.registerExecutorDirs(App, Exec, Array(dir.getPath), 1)
    blockCache = new CompressedBlockCache(conf, false)
    diskSink = new GsmDiskSink(2, new GsmNvtx(false), false, false, false)
    budget = new IngestBudget(64L << 20)
  }

  override def afterAll(): Unit = {
    diskSink.close()
    blockCache.close()
  }

  /** A store over the shared sink and budget, with its own compressor. It uses the shared block
   *  cache, or with {@code zeroBudget} its own cache with a 0-byte pageable budget. */
  private class Store(codec: GsmCodec, threads: Int, groupSize: Int, diskOff: Boolean,
                      zeroBudget: Boolean, sink: GsmDiskSink) {
    private val storeConf = new GsmConf(Map(
      "spark.cudf.gsm.codecCompressThreads" -> threads.toString,
      "spark.cudf.gsm.compress.groupSize" -> groupSize.toString,
      "spark.cudf.gsm.diskSink.disabled" -> diskOff.toString,
      "spark.cudf.gsm.maxCompressedCachedMB" -> (if (zeroBudget) "0" else "64")).asJava)
    val cache: CompressedBlockCache =
      if (zeroBudget) new CompressedBlockCache(storeConf, false) else blockCache
    val stats = new GsmCompressionStats(200L)
    val compressor = new GsmPartitionGroupedCompressor(cache,
      new GsmCompressor(codec, 1L << 20), storeConf)
    val store = new GsmMapOutputStore(fileManager, cache, compressor, sink, budget,
      stats, storeConf)

    def close(): Unit = compressor.close()
  }

  private def withStore(codec: GsmCodec = new GsmNoneCodec, threads: Int = 2,
                        groupSize: Int = 2, diskOff: Boolean = false,
                        zeroBudget: Boolean = false, sink: GsmDiskSink = diskSink)
                       (body: Store => Unit): Unit = {
    val s = new Store(codec, threads, groupSize, diskOff, zeroBudget, sink)
    try body(s) finally s.close()
  }

  /** The .cdata file holds partitions {@code parts} of the slab {@link #fill} wrote, and no
   *  other, uncompressed (the none codec). Groups are appended in the order their drains run, so
   *  each partition is found by its first byte. */
  private def assertFileHoldsSlab(file: File, parts: Seq[Int] = 0 until Parts): Unit = {
    val bytes = Files.readAllBytes(file.toPath)
    assert(bytes.length === parts.size * PartBytes)
    val firstByte = parts.map(p => ((p * PartBytes) % 251).toByte -> p).toMap
    val found = parts.indices.map { chunk =>
      val start = (chunk * PartBytes).toInt
      val p = firstByte.getOrElse(bytes(start), fail(s"chunk $chunk starts no partition"))
      var i = 0
      while (i < PartBytes) {
        assert(bytes(start + i) === ((p * PartBytes + i) % 251).toByte, s"partition $p byte $i")
        i += 1
      }
      p
    }
    assert(found.sorted === parts.sorted)
  }

  private def begin(s: Store, shuffleId: Int, offsets: Array[Long] = Offsets,
                    isFinal: Boolean = true): MapOutputBatchWrite =
    s.store.beginBatch(App, Exec, shuffleId, 0L, 0, isFinal, Parts, offsets, null)

  private def fill(w: MapOutputBatchWrite): Unit = {
    val slab = w.slab()
    var i = 0L
    while (i < slab.getLength) {
      slab.setByte(i, (i % 251).toByte)
      i += 1
    }
  }

  private def eventually(what: String)(cond: => Boolean): Unit = {
    val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(20)
    while (!cond) {
      if (System.nanoTime() > deadline) fail(s"timed out waiting for $what")
      Thread.sleep(5)
    }
  }

  private def map(s: Store, shuffleId: Int): MapOutput = s.store.lookup(App, shuffleId, 0L)

  /** A disk sink whose fsync always fails. */
  private class FailingFsyncSink extends GsmDiskSink(2, new GsmNvtx(false), false, false, false) {
    override protected def force(ch: FileChannel): Unit =
      throw new IOException("injected fsync failure")
  }

  private def causes(t: Throwable): Seq[Throwable] =
    Iterator.iterate(t)(_.getCause).takeWhile(_ != null).toSeq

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

  test("commit compresses, drains and finalizes; removeShuffle then unlinks the file") {
    withStore() { s =>
      val sh = shuffleIds.incrementAndGet()
      val w = begin(s, sh)
      assert(w.slab() != null && w.slab().getLength === Parts * PartBytes)
      fill(w)
      w.commit()
      val m = map(s, sh)
      eventually("seal")(m.isOutputDone)
      assert(!m.isOutputFailed)
      eventually("slab returned")(budget.usedBytes() == 0L)
      val file = m.cdataFile(0)
      eventually("drained")(file.exists() && file.length() == m.compressedBytes())
      assert(m.compressedBytes() === Parts * PartBytes)
      eventually("write cost recorded")(s.stats.hasShuffle(App, sh))
      s.store.removeShuffle(App, sh)
      eventually("file unlinked")(!file.exists())
      assert(!s.stats.hasShuffle(App, sh))

      // A batch or SealMap that arrives after removeShuffle does not recreate the map.
      intercept[IllegalStateException](begin(s, sh))
      intercept[IllegalStateException](s.store.sealMap(App, Exec, sh, 0L, 1, Parts))
      assert(map(s, sh) === null)
      assert(budget.usedBytes() === 0L)
      assert(!s.stats.hasShuffle(App, sh))
    }
  }

  test("abort before commit fails the map output and returns the slab") {
    withStore() { s =>
      val sh = shuffleIds.incrementAndGet()
      val w = begin(s, sh)
      assert(budget.usedBytes() === Parts * PartBytes)
      w.abort(new RuntimeException("copy failed"))
      assert(budget.usedBytes() === 0L)
      assert(map(s, sh).isOutputFailed)
      w.abort(new RuntimeException("again"))
      intercept[IllegalStateException](w.commit())
      s.store.removeShuffle(App, sh)
    }
  }

  test("commit twice throws, abort after commit is a no-op, and a duplicate batch throws") {
    withStore() { s =>
      val sh = shuffleIds.incrementAndGet()
      val w = begin(s, sh)
      fill(w)
      w.commit()
      intercept[IllegalStateException](w.commit())
      w.abort(new RuntimeException("late"))
      val m = map(s, sh)
      eventually("seal")(m.isOutputDone)
      assert(!m.isOutputFailed)
      eventually("slab returned")(budget.usedBytes() == 0L)
      val file = m.cdataFile(0)
      eventually("drained")(file.exists() && file.length() == Parts * PartBytes)

      // The same batch again borrows nothing and leaves the first write's blocks and file.
      intercept[IllegalStateException](begin(s, sh))
      assert(budget.usedBytes() === 0L)
      assert(m.isOutputDone && !m.isOutputFailed)
      assert(m.compressedBytes() === Parts * PartBytes)
      assertFileHoldsSlab(file)
      s.store.removeShuffle(App, sh)
    }
  }

  test("a codec failure fails the map output, returns the slab and frees the blocks") {
    val failing = new HookedCodec(() => throw new IllegalStateException("codec failed"))
    withStore(failing) { s =>
      val sh = shuffleIds.incrementAndGet()
      val w = begin(s, sh)
      fill(w)
      w.commit()
      val m = map(s, sh)
      eventually("output failed")(m.isOutputFailed)
      eventually("slab returned")(budget.usedBytes() == 0L)
      s.store.removeShuffle(App, sh)
      eventually("blocks freed")(s.store.getPageableCompressedLiveBytes == 0L)
      assert(!m.cdataFile(0).exists())
    }
  }

  test("groups queued for a removed app are cancelled and the write still finalizes") {
    val entered = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    val blocking = new HookedCodec(() => {
      entered.countDown()
      release.await(20, TimeUnit.SECONDS)
    })
    withStore(blocking, threads = 1, groupSize = 1) { s =>
      val sh = shuffleIds.incrementAndGet()
      val w = begin(s, sh)
      fill(w)
      w.commit()
      assert(entered.await(20, TimeUnit.SECONDS))
      val m = map(s, sh)
      s.store.removeApp(App)
      release.countDown()
      eventually("slab returned")(budget.usedBytes() == 0L)
      assert(m.isOutputFailed)
      // Freed only by the write's finalize, after the running group published its block.
      eventually("blocks freed")(s.store.getPageableCompressedLiveBytes == 0L)
    }
    fileManager.registerExecutorDirs(App, Exec, Array(dir.getPath), 1)
  }

  test("memory-only mode seals without a file and frees every block at removal") {
    withStore(diskOff = true) { s =>
      val sh = shuffleIds.incrementAndGet()
      val w = begin(s, sh)
      fill(w)
      w.commit()
      val m = map(s, sh)
      eventually("seal")(m.isOutputDone)
      assert(!m.isOutputFailed)
      eventually("slab returned")(budget.usedBytes() == 0L)
      assert(m.compressedBytes() === Parts * PartBytes)
      assert(!m.cdataFile(0).exists())
      s.store.removeShuffle(App, sh)
      eventually("blocks freed")(s.store.getPageableCompressedLiveBytes == 0L)
    }
  }

  test("a 0-byte pageable budget: commit returns once the batch is on disk, with no block left "
      + "in memory") {
    withStore(zeroBudget = true) { s =>
      assert(s.cache.limitBytes() === 0L)
      val sh = shuffleIds.incrementAndGet()
      val w = begin(s, sh)
      fill(w)
      w.commit()

      // No eventually: everything below holds when commit returns.
      val m = map(s, sh)
      assert(m.isOutputDone && !m.isOutputFailed)
      assert(budget.usedBytes() === 0L)
      assert(s.store.getPageableCompressedLiveBytes === 0L)
      assert(m.compressedBytes() === Parts * PartBytes)
      assert(m.lifeTableSummary().contains(s"mem=0 disk=$Parts "), m.lifeTableSummary())
      assertFileHoldsSlab(m.cdataFile(0))
      s.store.removeShuffle(App, sh)
      eventually("file unlinked")(!m.cdataFile(0).exists())
    }
  }

  test("a 0-byte pageable budget compresses on several threads while the writer waits") {
    val threads = 4
    val allCompressing = new CyclicBarrier(threads)
    val release = new CountDownLatch(1)
    val compressing = new AtomicInteger()

    // Each compress call waits until all threads are compressing, so the batch compresses
    // only if its groups run on the threads at once. Then it waits for the test.
    val gated = new HookedCodec(() => {
      allCompressing.await(20, TimeUnit.SECONDS)
      compressing.incrementAndGet()
      release.await(20, TimeUnit.SECONDS)
    })
    withStore(gated, threads = threads, groupSize = 1, zeroBudget = true) { s =>
      val sh = shuffleIds.incrementAndGet()
      val w = begin(s, sh)
      fill(w)
      @volatile var committed: Throwable = null
      val writer = new Thread(() => {
        try w.commit() catch { case t: Throwable => committed = t }
      })
      writer.start()
      eventually("all threads compressing")(compressing.get == threads)
      Thread.sleep(200)
      assert(writer.isAlive, "commit returned before compression ended")
      assert(!map(s, sh).isOutputDone)
      assert(budget.usedBytes() === Parts * PartBytes)
      release.countDown()
      writer.join(TimeUnit.SECONDS.toMillis(20))
      assert(!writer.isAlive && committed == null, String.valueOf(committed))
      assert(!allCompressing.isBroken)
      val m = map(s, sh)
      assert(m.isOutputDone && !m.isOutputFailed)
      assert(budget.usedBytes() === 0L)
      assertFileHoldsSlab(m.cdataFile(0))
      s.store.removeShuffle(App, sh)
    }
  }

  test("a 0-byte pageable budget: concurrent writers each wait for their own batch") {
    withStore(threads = 4, groupSize = 1, zeroBudget = true) { s =>
      val shuffles = Array.fill(4)(shuffleIds.incrementAndGet())
      val errors = new java.util.concurrent.ConcurrentLinkedQueue[Throwable]()
      val writers = shuffles.map { sh =>
        new Thread(() => {
          try {
            val w = begin(s, sh)
            fill(w)
            w.commit()
            val m = map(s, sh)
            assert(m.isOutputDone && !m.isOutputFailed)
            assertFileHoldsSlab(m.cdataFile(0))
          } catch {
            case t: Throwable => errors.add(t)
          }
        })
      }
      writers.foreach(_.start())
      writers.foreach(_.join(TimeUnit.SECONDS.toMillis(20)))
      assert(writers.forall(!_.isAlive))
      assert(errors.isEmpty, errors.asScala.mkString("; "))
      assert(budget.usedBytes() === 0L)
      assert(s.store.getPageableCompressedLiveBytes === 0L)
      shuffles.foreach(sh => s.store.removeShuffle(App, sh))
    }
  }

  test("a 0-byte pageable budget: a codec failure fails the commit and returns the slab") {
    val failing = new HookedCodec(() => throw new IllegalStateException("codec failed"))
    withStore(failing, zeroBudget = true) { s =>
      val sh = shuffleIds.incrementAndGet()
      val w = begin(s, sh)
      fill(w)
      val e = intercept[IllegalStateException](w.commit())
      assert(e.getMessage.contains("shuffle=" + sh), e.getMessage)
      assert(map(s, sh).isOutputFailed)
      assert(budget.usedBytes() === 0L)
      assert(s.store.getPageableCompressedLiveBytes === 0L)
      s.store.removeShuffle(App, sh)
    }
  }

  test("a 0-byte pageable budget needs the disk sink") {
    intercept[IllegalArgumentException] {
      withStore(diskOff = true, zeroBudget = true)(_ => ())
    }
  }

  test("a 0-byte pageable budget allocates aligned blocks outside the pool until closed") {
    val zero = new CompressedBlockCache(new GsmConf(Map(
      "spark.cudf.gsm.maxCompressedCachedMB" -> "0").asJava), false)
    val block = zero.allocate(5000, 4096)
    try {
      assert(block.getAddress % 4096 === 0L)
      assert(block.getLength === 5000L)
      block.setByte(4999, 7.toByte)
      assert(zero.allocatedBytes() === 5000L + 4095L)
    } finally {
      block.close()
    }
    assert(zero.allocatedBytes() === 0L)
    val unaligned = zero.allocate(100)
    unaligned.close()
    assert(zero.allocatedBytes() === 0L)
  }

  test("pageablePoolBytes=0 is a 0-byte pageable budget") {
    val c = new GsmConf(Map("spark.cudf.gsm.pageablePoolBytes" -> "0").asJava)
    assert(c.maxCompressedCachedMb() === 0)
  }

  test("an empty batch borrows no slab and seals at begin") {
    withStore() { s =>
      val sh = shuffleIds.incrementAndGet()
      val w = begin(s, sh, offsets = Array.fill(Parts + 1)(0L))
      assert(w.slab() === null)
      assert(budget.usedBytes() === 0L)
      w.commit()
      val m = map(s, sh)
      assert(m.isOutputDone && !m.isOutputFailed)
      s.store.removeShuffle(App, sh)
    }
  }

  test("a batch whose partition count differs from the map's throws and borrows nothing") {
    withStore() { s =>
      val sh = shuffleIds.incrementAndGet()
      val w = begin(s, sh, isFinal = false)
      fill(w)
      w.commit()
      eventually("slab returned")(budget.usedBytes() == 0L)
      val wider = Array.tabulate(Parts + 2)(_ * PartBytes)
      intercept[IllegalArgumentException] {
        s.store.beginBatch(App, Exec, sh, 0L, 1, true, Parts + 1, wider, null)
      }
      assert(budget.usedBytes() === 0L)
      assert(!map(s, sh).isOutputDone)
      s.store.removeShuffle(App, sh)
    }
  }

  test("partitions without rows are neither compressed nor written") {
    withStore() { s =>
      val sh = shuffleIds.incrementAndGet()
      val hasRows = Array(true, false, true, true)
      val w = s.store.beginBatch(App, Exec, sh, 0L, 0, true, Parts, Offsets, hasRows)
      fill(w)
      w.commit()
      val m = map(s, sh)
      eventually("seal")(m.isOutputDone)
      assert(!m.isOutputFailed)
      val file = m.cdataFile(0)
      eventually("drained")(file.exists() && file.length() == (Parts - 1) * PartBytes)
      assert(m.compressedBytes() === (Parts - 1) * PartBytes)
      assertFileHoldsSlab(file, Seq(0, 2, 3))
      s.store.removeShuffle(App, sh)
    }
  }

  test("a write that finalizes after removeShuffle records no write cost") {
    val entered = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    val blocking = new HookedCodec(() => {
      entered.countDown()
      release.await(20, TimeUnit.SECONDS)
    })

    // One group, so it is running (not cancelled) when the shuffle is removed. A 0-byte budget,
    // so commit returns only after finalize.
    withStore(blocking, threads = 1, groupSize = Parts, zeroBudget = true) { s =>
      val sh = shuffleIds.incrementAndGet()
      val w = begin(s, sh)
      fill(w)
      val writer = new Thread(() => {
        try w.commit() catch { case _: Throwable => }
      })
      writer.start()
      assert(entered.await(20, TimeUnit.SECONDS))
      s.store.removeShuffle(App, sh)
      release.countDown()
      writer.join(TimeUnit.SECONDS.toMillis(20))
      assert(!writer.isAlive)
      assert(!s.stats.hasShuffle(App, sh))
      assert(budget.usedBytes() === 0L)
      assert(map(s, sh) === null)
    }
  }

  test("an fsync failure fails the write: with a 0-byte budget commit throws") {
    val failing = new FailingFsyncSink
    try {
      withStore(zeroBudget = true, sink = failing) { s =>
        val sh = shuffleIds.incrementAndGet()
        val w = begin(s, sh)
        fill(w)
        val e = intercept[IllegalStateException](w.commit())
        assert(causes(e).exists(c => c.isInstanceOf[IOException]
          && c.getMessage == "injected fsync failure"), e.toString)
        val m = map(s, sh)
        assert(m.isOutputFailed)
        assert(budget.usedBytes() === 0L)
        s.store.removeShuffle(App, sh)
        eventually("file unlinked")(!m.cdataFile(0).exists())
      }
    } finally failing.close()
  }
}
