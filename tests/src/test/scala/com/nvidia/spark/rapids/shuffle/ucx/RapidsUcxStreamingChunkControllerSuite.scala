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

  private def chunk(bytes: Long, metaLen: Int = 8): UcxPayloadChunk[TrackedResource] =
    UcxPayloadChunk(bytes, new Array[Byte](metaLen), new TrackedResource)

  test("computeSliceRanges aligns stride to 256 bytes and handles empty payloads") {
    assertResult(Seq(UcxSliceRange(0L, 0L)))(computeSliceRanges(0L, 1024L).toSeq)
    val exp = Seq(UcxSliceRange(0L, 768L), UcxSliceRange(768L, 768L), UcxSliceRange(1536L, 464L))
    assertResult(exp)(computeSliceRanges(2000L, 1000L).toSeq)
    intercept[IllegalArgumentException](computeSliceRanges(-1L, 512L))
  }

  test("even the first chunk must fit; metadata pressure flushes pending fragments") {
    withResource(new UcxPartitionFrameCoalescer[TrackedResource](1, 512L, 512L, 4, 32)) { c =>
      Seq(chunk(513L), chunk(1L, 17)).foreach { bad =>
        intercept[IllegalArgumentException](c.offer(bad)(_ => fail()))
        assert(bad.payload.closes.get() == 1)
      }
      c.offer(chunk(1L))(_ => fail())
      val sizes = ArrayBuffer.empty[Int]
      c.offer(chunk(1L, 16))(frame => withResource(frame)(f => sizes += f.wireMetaBytes))
      assertResult(Seq(44, 52))(sizes.toSeq)
    }
  }

  test("coalescer buffers tiny fragments to minFrameBytes and enforces frame limits") {
    withResource(new UcxPartitionFrameCoalescer[TrackedResource](3, 1024L, 1536L, 4)) { c =>
      val chunks = Seq(chunk(100L, 4), chunk(0L, 4), chunk(700L, 8))
      chunks.init.foreach(part => c.offer(part)(_ => fail()))
      c.offer(chunks.last)(frame => withResource(frame) { f =>
        assertResult((3, Seq(0L, -1L, 256L), 1024L, 20 + 3 * 16 + 16, false))(
          (f.partitionId, f.alignedOffsets.toSeq, f.alignedDataBytes, f.wireMetaBytes, f.atEnd))
      })
      assert(chunks.forall(_.payload.closes.get() == 1) && c.flush(atEnd = false).isEmpty)
      withResource(c.flush(atEnd = true).get)(ef => assert(ef.atEnd && ef.chunks.isEmpty))
    }
  }

  test("sliceAndOffer hands off each full frame before slicing again and retains the tail") {
    val slices = Array.fill(3)(new TrackedResource)
    withResource(new UcxPartitionFrameCoalescer[TrackedResource](1, 512L, 1024L)) { c =>
      c.sliceAndOffer(2300L) { (_, _, i) =>
        if (i > 0) assert(slices(i - 1).closes.get() == 1)
        (slices(i), Array(i.toByte))
      } { frame => withResource(frame)(f => assert(f.alignedDataBytes == 1024L)) }
      assertResult(Seq(1, 1, 0))(slices.map(_.closes.get()).toSeq)
    }
    assert(slices.forall(_.closes.get() == 1))
  }

  test("failed slicing closes buffered chunks, not dispatched frames, and rejects retries") {
    val slices = Array.fill(2)(new TrackedResource)
    withResource(new UcxPartitionFrameCoalescer[TrackedResource](1, 1000L, 1000L)) { c =>
      withResource(ArrayBuffer.empty[UcxStreamingFrame[TrackedResource]]) { sent =>
        intercept[OutOfMemoryError] {
          c.sliceAndOffer(2000L) { (_, _, i) =>
            if (i == 2) throw new OutOfMemoryError("Direct buffer memory")
            (slices(i), Array(i.toByte))
          }(sent += _)
        }
        assertResult(Seq(0, 1))(slices.map(_.closes.get()).toSeq)
        intercept[IllegalStateException](c.sliceAndOffer(2000L)((_, _, _) => fail())(sent += _))
      }
    }
    assert(slices.forall(_.closes.get() == 1))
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
      def frame(size: Long) = UcxStreamingFrame(0, Array(chunk(size)), Array(0L), size, 44, false)
      val tFrame = frame(512L)
      intercept[TimeoutException](c.dispatchWithCredit(1L, tFrame, timeoutMs = 30L)((_, _) => ()))
      assertResult(1)(tFrame.chunks.head.payload.closes.get())
      var cancelled = false
      intercept[InterruptedException](
        c.acquireCredit(1L, 256L, 1000L, () => cancelled, () => cancelled = true))
      held.close()
      val fFrame = frame(256L)
      intercept[IllegalStateException] {
        c.dispatchWithCredit(1L, fFrame, 100L)((_, _) => throw new IllegalStateException("fail"))
      }
      assert(fFrame.chunks.head.payload.closes.get() == 1)
      assertResult((0L, 0))(c.totalBytesInFlight -> c.totalChunksInFlight)
      c.fail(new RuntimeException("peer reset"))
      intercept[IllegalStateException](c.tryAcquireCredit(1L, 64L))
    }
  }
}
