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

package com.nvidia.spark.rapids.shuffle.ucx

import java.util.concurrent.{CountDownLatch, Executors, TimeoutException, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicLong}

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.shuffle.ucx.RapidsUcxStreamingChunkController.computeSliceRanges
import org.scalatest.funsuite.AnyFunSuite

class RapidsUcxStreamingChunkControllerSuite extends AnyFunSuite {
  private final class TrackedResource extends AutoCloseable {
    val closes = new AtomicInteger(0)
    override def close(): Unit = closes.incrementAndGet()
  }

  private def chunk(
      bytes: Long, metaLen: Int = 8): (UcxPayloadChunk[TrackedResource], TrackedResource) = {
    val res = new TrackedResource()
    (UcxPayloadChunk(bytes, new Array[Byte](metaLen), res), res)
  }

  test("computeSliceRanges aligns stride to 256 bytes and handles empty payloads") {
    assertResult(Seq(UcxSliceRange(0L, 0L)))(computeSliceRanges(0L, 1024L).toSeq)
    val exp = Seq(UcxSliceRange(0L, 768L), UcxSliceRange(768L, 768L), UcxSliceRange(1536L, 464L))
    assertResult(exp)(computeSliceRanges(2000L, 1000L).toSeq)
    intercept[IllegalArgumentException](computeSliceRanges(-1L, 512L))
  }

  test("even the first chunk must fit; metadata pressure flushes pending fragments") {
    withResource(new UcxPartitionFrameCoalescer[TrackedResource](1, 512L, 512L, 4, 32)) { c =>
      Seq(chunk(513L), chunk(1L, 17)).foreach { case (bad, res) =>
        intercept[IllegalArgumentException](c.offer(bad))
        assert(res.closes.get() == 1)
      }
      assert(c.offer(chunk(1L)._1).isEmpty)
      withResource(c.offer(chunk(1L, 16)._1)) { frames =>
        assertResult(Seq(44, 52))(frames.map(_.wireMetaBytes).toSeq)
      }
    }
  }

  test("coalescer buffers tiny fragments to minFrameBytes and enforces frame limits") {
    withResource(new UcxPartitionFrameCoalescer[TrackedResource](3, 1024L, 1536L, 4)) { c =>
      val ((c1, r1), (c2, r2), (c3, r3)) = (chunk(100L, 4), chunk(0L, 4), chunk(700L, 8))
      assert(c.offer(c1).isEmpty && c.offer(c2).isEmpty)
      val frames = c.offer(c3)
      assertResult(1)(frames.length)
      withResource(frames.head) { f =>
        assertResult((3, Seq(0L, -1L, 256L), 1024L, 20 + 3 * 16 + 16, false))(
          (f.partitionId, f.alignedOffsets.toSeq, f.alignedDataBytes, f.wireMetaBytes, f.atEnd))
      }
      assert(Seq(r1, r2, r3).forall(_.closes.get() == 1) && c.flush(atEnd = false).isEmpty)
      withResource(c.flush(atEnd = true).get)(ef => assert(ef.atEnd && ef.chunks.isEmpty))
    }
  }

  test("sliceAndOffer splits oversized payloads, retains tail, and closes on mid-slice failure") {
    val created = new ArrayBuffer[TrackedResource]()
    withResource(new UcxPartitionFrameCoalescer[TrackedResource](1, 512L, 1024L)) { c =>
      def slice(offset: Long, length: Long, idx: Int): (TrackedResource, Array[Byte]) = {
        created += new TrackedResource()
        (created.last, Array(idx.toByte))
      }
      intercept[OutOfMemoryError] {
        c.sliceAndOffer(2500L) { (off, len, idx) =>
          if (idx == 2) throw new OutOfMemoryError("Direct buffer memory")
          slice(off, len, idx)
        }
      }
      assertResult(Seq(1, 1))(created.map(_.closes.get()).toSeq)
      withResource(c.sliceAndOffer(2300L)(slice)) { frames =>
        assertResult(Seq(1024L, 1024L))(frames.map(_.alignedDataBytes).toSeq)
      }
      assertResult(0)(created.last.closes.get())
    }
    assert(created.forall(_.closes.get() == 1))
  }

  test("per-peer and global credit backpressure isolates peers and unblocks on lease close") {
    val pool = Executors.newSingleThreadExecutor()
    try {
      withResource(new RapidsUcxStreamingChunkController(1024L, 1536L, 2, 5L)) { ctrl =>
        val p1Lease1 = ctrl.acquireCredit(peerId = 1L, bytes = 1024L, timeoutMs = 1000L)
        val blocked = new CountDownLatch(1)
        val fut = pool.submit[ctrl.CreditLease](() =>
          ctrl.acquireCredit(1L, 512L, 5000L, onBlocked = () => blocked.countDown()))
        assert(blocked.await(5, TimeUnit.SECONDS))
        withResource(ctrl.acquireCredit(peerId = 2L, bytes = 512L, timeoutMs = 1000L)) { _ =>
          assertResult((1536L, 1))(ctrl.totalBytesInFlight -> ctrl.peerChunksInFlight(1L))
          assert(ctrl.tryAcquireCredit(peerId = 3L, bytes = 256L).isEmpty)
        }
        p1Lease1.close()
        p1Lease1.close()
        withResource(fut.get(5, TimeUnit.SECONDS)) { _ =>
          assert(ctrl.peerBytesInFlight(1L) == 512L)
        }
        assertResult((0L, 0))(ctrl.totalBytesInFlight -> ctrl.totalChunksInFlight)
      }
    } finally {
      pool.shutdownNow()
    }
  }

  test("cancellation, timeout, fail, and dispatchWithCredit closeOnExcept safety") {
    val fakeClock = new AtomicLong(0L)
    withResource(new RapidsUcxStreamingChunkController(
        512L, 512L, 1, 5L, () => fakeClock.addAndGet(TimeUnit.MILLISECONDS.toNanos(20L)))) { c =>
      intercept[IllegalArgumentException](c.tryAcquireCredit(1L, 513L))
      val held = c.acquireCredit(1L, 0L, 100L)
      assert(c.tryAcquireCredit(1L, 0L).isEmpty)
      val (tChunk, tRes) = chunk(512L)
      val tFrame = UcxStreamingFrame(0, Array(tChunk), Array(0L), 512L, 36, atEnd = false)
      intercept[TimeoutException](c.dispatchWithCredit(1L, tFrame, timeoutMs = 30L)((_, _) => ()))
      assertResult(1)(tRes.closes.get())
      var cancelled = false
      intercept[InterruptedException](
        c.acquireCredit(1L, 256L, 1000L, () => cancelled, () => cancelled = true))
      held.close()
      val (fChunk, fRes) = chunk(256L)
      val fFrame = UcxStreamingFrame(0, Array(fChunk), Array(0L), 256L, 36, atEnd = false)
      intercept[IllegalStateException] {
        c.dispatchWithCredit(1L, fFrame, 100L)((_, _) => throw new IllegalStateException("fail"))
      }
      assertResult((1, 0L, 0))((fRes.closes.get(), c.totalBytesInFlight, c.totalChunksInFlight))
      c.fail(new RuntimeException("peer reset"))
      intercept[IllegalStateException](c.tryAcquireCredit(1L, 64L))
    }
  }
}
