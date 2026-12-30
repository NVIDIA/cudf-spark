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

import java.util.concurrent.{CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicReference, AtomicReferenceArray}

import scala.collection.JavaConverters._

import ai.rapids.cudf.{HostMemoryBuffer, PageableMemoryPool}
import com.nvidia.spark.rapids.gsm.GsmConf
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

/** CompressedBlockCache: the limit, eviction of drained groups, waiting for a drain, blocks a
 *  reader still holds, teardown, the pool's lifetime, alignment and a zero budget. The suite
 *  creates the pageable pool ({@code PoolMiB}) and shuts it down; every cache's limit is
 *  {@code LimitMiB} unless a test sets another. Order is checked through thread states, not
 *  timing. */
class CompressedBlockCacheSuite extends AnyFunSuite with BeforeAndAfterAll {

  private val MiB = 1 << 20
  private val PoolMiB = 16
  private val LimitMiB = 8

  override def beforeAll(): Unit = {
    if (PageableMemoryPool.isInitialized) {
      PageableMemoryPool.shutdown()
    }
    initSuitePool()
  }

  override def afterAll(): Unit = {
    PageableMemoryPool.shutdown()
  }

  private def initSuitePool(): Unit = {
    PageableMemoryPool.initialize(PoolMiB.toLong * MiB, 0)
    assert(PageableMemoryPool.isInitialized)
  }

  /** Run {@code body}, then bring the suite's pool back if the test shut it down. */
  private def restoringPool(body: => Unit): Unit = {
    try body finally {
      if (!PageableMemoryPool.isInitialized) {
        initSuitePool()
      }
    }
  }

  private def newCache(confs: (String, String)*): CompressedBlockCache =
    cacheOf(ownsPool = false, confs)

  /** A cache that owns the pool: its close shuts the pool down. */
  private def newOwningCache(): CompressedBlockCache = cacheOf(ownsPool = true, Seq.empty)

  private def cacheOf(ownsPool: Boolean, confs: Seq[(String, String)]): CompressedBlockCache = {
    val all = Map(
      "spark.cudf.gsm.maxCompressedCachedMB" -> LimitMiB.toString,
      "spark.cudf.gsm.compressedPoolWaitTimeoutMs" -> "30000") ++ confs.toMap
    new CompressedBlockCache(new GsmConf(all.asJava), ownsPool)
  }

  /** One batch's blocks as the cache sees them: partition p's block stays in slot p until it is
   *  taken. */
  private class Blocks(n: Int) extends EvictableBlocks {
    val slots = new AtomicReferenceArray[HostMemoryBuffer](n)
    override def numPartitions(): Int = n
    override def isResident(p: Int): Boolean = slots.get(p) != null
    override def takeBlock(p: Int): HostMemoryBuffer = slots.getAndSet(p, null)
  }

  /** {@code n} blocks of {@code mib} MiB each, allocated from {@code cache}. */
  private def fill(cache: CompressedBlockCache, n: Int, mib: Int): Blocks = {
    val blocks = new Blocks(n)
    (0 until n).foreach(p => blocks.slots.set(p, cache.allocate(mib * MiB, 1)))
    blocks
  }

  /** Queue every block of {@code blocks} as one drained group. */
  private def drain(cache: CompressedBlockCache, blocks: Blocks, mib: Int): Unit = {
    val n = blocks.numPartitions()
    cache.onDrained(blocks, Array.tabulate(n)(identity), Array.fill(n)(mib))
  }

  /** Close the blocks still in their slots. */
  private def closeAll(blocks: Blocks): Unit = {
    (0 until blocks.numPartitions()).foreach { p =>
      val b = blocks.takeBlock(p)
      if (b != null) {
        b.close()
      }
    }
  }

  /** Wait until {@code t} waits for memory in allocate. */
  private def awaitBlocked(t: Thread): Unit = {
    val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30)
    while (t.getState != Thread.State.TIMED_WAITING) {
      assert(t.isAlive, "the allocation returned instead of waiting")
      assert(System.nanoTime() < deadline, "the allocation did not wait")
      Thread.sleep(1)
    }
  }

  test("a block larger than the limit fails at once and evicts nothing") {
    val cache = newCache("spark.cudf.gsm.compressedPoolWaitTimeoutMs" -> "2000")
    val blocks = fill(cache, 1, 1)
    drain(cache, blocks, 1)
    val e = intercept[IllegalStateException](cache.allocate((LimitMiB + 1) * MiB, 1))
    assert(e.getMessage.contains("exceeds"), e.getMessage)
    assert(blocks.isResident(0))
    assert(cache.queuedGroups() === 1)
    closeAll(blocks)
    assert(cache.allocatedBytes() === 0L)
    cache.close()
  }

  test("the cache refuses a limit larger than the existing pool") {
    val e = intercept[IllegalArgumentException](
      newCache("spark.cudf.gsm.maxCompressedCachedMB" -> (PoolMiB * 2).toString))
    assert(e.getMessage.contains("maxCompressedCachedMB"), e.getMessage)
    assert(PageableMemoryPool.isInitialized)
  }

  test("the limit is maxCompressedCachedMB") {
    val cache = newCache()
    assert(cache.limitBytes() === LimitMiB.toLong * MiB)
    cache.close()
  }

  test("a full cache evicts drained groups to fit a block") {
    val cache = newCache()
    val blocks = fill(cache, 4, 2)
    assert(cache.allocatedBytes() === LimitMiB.toLong * MiB)
    drain(cache, blocks, 2)
    val block = cache.allocate(2 * MiB, 1)
    assert((0 until 4).forall(p => !blocks.isResident(p)))
    assert(cache.queuedGroups() === 0)
    assert(cache.allocatedBytes() === 2L * MiB)
    block.close()
    assert(cache.allocatedBytes() === 0L)
    cache.close()
  }

  test("with nothing drained, allocate fails after compressedPoolWaitTimeoutMs") {
    val cache = newCache("spark.cudf.gsm.compressedPoolWaitTimeoutMs" -> "200")
    val blocks = fill(cache, 4, 2)
    val e = intercept[IllegalStateException](cache.allocate(2 * MiB, 1))
    assert(e.getMessage.contains("exhausted"), e.getMessage)
    closeAll(blocks)
    assert(cache.allocatedBytes() === 0L)
    cache.close()
  }

  test("a drain wakes a waiting allocate") {
    val cache = newCache()
    val blocks = fill(cache, 4, 2)
    val result = new AtomicReference[HostMemoryBuffer]()
    val t = new Thread(() => result.set(cache.allocate(2 * MiB, 1)))
    t.setDaemon(true)
    t.start()
    awaitBlocked(t)
    drain(cache, blocks, 2)
    t.join(30000)
    assert(!t.isAlive)
    assert(result.get != null)
    result.get.close()
    assert(cache.allocatedBytes() === 0L)
    cache.close()
  }

  test("an evicted block a reader holds is counted until its last close") {
    val cache = newCache()
    val blocks = fill(cache, 4, 2)
    val read = blocks.slots.get(0)
    read.incRefCount()
    drain(cache, blocks, 2)
    val block = cache.allocate(2 * MiB, 1)
    assert(!blocks.isResident(0))
    assert(cache.allocatedBytes() === 4L * MiB)
    read.close()
    assert(cache.allocatedBytes() === 2L * MiB)
    block.close()
    assert(cache.allocatedBytes() === 0L)
    cache.close()
  }

  test("releaseSlotsFor frees an entry's blocks and removeStaleGroups drops its group") {
    val cache = newCache()
    val removed = fill(cache, 2, 1)
    val live = fill(cache, 2, 1)
    drain(cache, removed, 1)
    drain(cache, live, 1)
    cache.releaseSlotsFor(removed)
    assert(!removed.isResident(0) && !removed.isResident(1))
    assert(cache.allocatedBytes() === 2L * MiB)
    assert(cache.queuedGroups() === 2)
    cache.removeStaleGroups()
    assert(cache.queuedGroups() === 1)
    assert(live.isResident(0) && live.isResident(1))
    closeAll(live)
    assert(cache.allocatedBytes() === 0L)
    cache.close()
  }

  test("closing an owning cache with a block outstanding leaves the pool up") {
    restoringPool {
      val cache = newOwningCache()
      val block = cache.allocate(MiB, 1)
      cache.close()
      assert(PageableMemoryPool.isInitialized)
      block.close()
      assert(cache.allocatedBytes() === 0L)
    }
  }

  test("closing an owning cache with no block outstanding shuts the pool down") {
    restoringPool {
      val cache = newOwningCache()
      cache.allocate(MiB, 1).close()
      cache.close()
      assert(!PageableMemoryPool.isInitialized)
    }
  }

  test("allocate throws at once when the pool was shut down") {
    restoringPool {
      val cache = newCache("spark.cudf.gsm.compressedPoolWaitTimeoutMs" -> "2000")
      PageableMemoryPool.shutdown()
      val e = intercept[IllegalStateException](cache.allocate(MiB, 1))
      assert(e.getMessage.contains("shut down"), e.getMessage)
      cache.close()
    }
  }

  test("an interrupted allocate reports the interrupt and keeps the flag") {
    val cache = newCache()
    val blocks = fill(cache, 4, 2)
    val error = new AtomicReference[Throwable]()
    val interrupted = new AtomicBoolean()
    val t = new Thread(() =>
      try {
        cache.allocate(2 * MiB, 1)
      } catch {
        case e: Throwable =>
          error.set(e)
          interrupted.set(Thread.currentThread().isInterrupted)
      })
    t.setDaemon(true)
    t.start()
    awaitBlocked(t)
    t.interrupt()
    t.join(30000)
    assert(error.get.isInstanceOf[IllegalStateException])
    assert(error.get.getMessage.contains("interrupted"), error.get.getMessage)
    assert(error.get.getCause.isInstanceOf[InterruptedException])
    assert(interrupted.get)
    closeAll(blocks)
    assert(cache.allocatedBytes() === 0L)
    cache.close()
  }

  test("an aligned allocation starts at a multiple of the alignment") {
    val cache = newCache()
    val block = cache.allocate(5000, 4096)
    assert(block.getLength === 5000L)
    assert(block.getAddress % 4096 === 0L)
    block.close()
    assert(cache.allocatedBytes() === 0L)
    cache.close()
  }

  test("an alignment that is not a power of two throws") {
    Seq(newCache(), newCache("spark.cudf.gsm.maxCompressedCachedMB" -> "0")).foreach { cache =>
      Seq(0, 3, 4095).foreach { alignment =>
        intercept[IllegalArgumentException](cache.allocate(5000, alignment))
      }
      assert(cache.allocatedBytes() === 0L)
      cache.close()
    }
  }

  test("a zero budget allocates outside the pool and counts each block until its close") {
    val cache = newCache("spark.cudf.gsm.maxCompressedCachedMB" -> "0")
    assert(cache.isZeroBudget)
    val block = cache.allocate(5000, 4096)
    assert(block.getAddress % 4096 === 0L)
    assert(cache.allocatedBytes() === 5000L + 4095L)
    block.close()
    assert(cache.allocatedBytes() === 0L)
    cache.close()
  }

  test("dropLocalAfterDisk frees a group's blocks when it drains") {
    val cache = newCache("spark.cudf.gsm.compress.dropLocalAfterDisk" -> "true")
    val blocks = fill(cache, 2, 1)
    drain(cache, blocks, 1)
    assert(!blocks.isResident(0) && !blocks.isResident(1))
    assert(cache.queuedGroups() === 0)
    assert(cache.allocatedBytes() === 0L)
    cache.close()
  }

  test("concurrent allocations never pass the limit") {
    val cache = newCache()
    val threads = 12
    val start = new CountDownLatch(1)
    val failed = new AtomicReference[Throwable]()
    val workers = (1 to threads).map { _ =>
      val t = new Thread(() =>
        try {
          start.await()
          (1 to 50).foreach(_ => cache.allocate(MiB, 1).close())
        } catch {
          case e: Throwable => failed.compareAndSet(null, e)
        })
      t.setDaemon(true)
      t.start()
      t
    }
    start.countDown()
    workers.foreach(_.join(60000))
    assert(workers.forall(!_.isAlive))
    assert(failed.get == null, String.valueOf(failed.get))
    assert(cache.peakBytes() <= cache.limitBytes())
    assert(cache.allocatedBytes() === 0L)
    cache.close()
  }
}
