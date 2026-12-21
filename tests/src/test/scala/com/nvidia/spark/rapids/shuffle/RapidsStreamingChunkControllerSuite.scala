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

package com.nvidia.spark.rapids.shuffle

import java.util.concurrent.{CompletableFuture, ExecutionException, Executors, TimeoutException,
  TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger, AtomicLong}

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.shuffle.RapidsStreamingChunkController.computeSliceRanges
import org.scalatest.concurrent.Eventually.eventually
import org.scalatest.concurrent.PatienceConfiguration.Timeout
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Seconds, Span}

class RapidsStreamingChunkControllerSuite extends AnyFunSuite {
  private final class TrackedResource extends AutoCloseable {
    val closes = new AtomicInteger(0)
    override def close(): Unit = closes.incrementAndGet()
  }

  private def chunk(bytes: Long, metaLen: Int = 8): StreamingPayloadChunk[TrackedResource] =
    StreamingPayloadChunk(bytes, new Array[Byte](metaLen), new TrackedResource)

  test("computeSliceRanges aligns stride to 256 bytes and handles empty payloads") {
    assertResult(Seq(StreamingSliceRange(0L, 0L)))(computeSliceRanges(0L, 1024L).toSeq)
    val exp = Seq(StreamingSliceRange(0L, 768L), StreamingSliceRange(768L, 768L),
      StreamingSliceRange(1536L, 464L))
    assertResult(exp)(computeSliceRanges(2000L, 1000L).toSeq)
    intercept[IllegalArgumentException](computeSliceRanges(-1L, 512L))
  }

  test("even the first chunk must fit; metadata pressure flushes pending fragments") {
    withResource(new StreamingPartitionFrameCoalescer[TrackedResource](1, 512L, 512L, 4, 32)) { c =>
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
    withResource(new StreamingPartitionFrameCoalescer[TrackedResource](3, 1024L, 1536L, 4)) { c =>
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
    withResource(new StreamingPartitionFrameCoalescer[TrackedResource](1, 512L, 1024L)) { c =>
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
    withResource(new StreamingPartitionFrameCoalescer[TrackedResource](1, 1000L, 1000L)) { c =>
      withResource(ArrayBuffer.empty[StreamingFrame[TrackedResource]]) { sent =>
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

  test("ten peers cannot exceed the global send limit with metadata-only frames") {
    withResource(new RapidsStreamingChunkController(512L, 512L, 1,
        maxInFlightChunks = 3, maxInFlightMetaBytes = 4 * 532L)) { ctrl =>
      val parts = Array.fill(10)(chunk(0L, 496))
      withResource(new StreamingPartitionFrameCoalescer[TrackedResource](1, 0L, 512L)) { c =>
        withResource(ArrayBuffer.empty[AutoCloseable]) { sent =>
          parts.zipWithIndex.foreach { case (part, peer) =>
            def dispatch(): Unit = c.offer(part) { frame =>
              ctrl.dispatchWithCredit(peer, frame, 0L) { (f, lease) =>
                sent += f += lease
              }
            }
            if (peer < 3) dispatch() else intercept[TimeoutException](dispatch())
          }
          assertResult((3, 0L, 3 * 532L))(
            (ctrl.totalChunksInFlight, ctrl.totalBytesInFlight, ctrl.totalMetaBytesInFlight))
          assert(parts.take(3).forall(_.payload.closes.get == 0))
          assert(parts.drop(3).forall(_.payload.closes.get == 1))
          ctrl.fail(new RuntimeException("asynchronous send failed"))
        }
        assert(parts.forall(_.payload.closes.get == 1))
        assertResult((0, 0L))(ctrl.totalChunksInFlight -> ctrl.totalMetaBytesInFlight)
      }
    }
  }

  test("empty end and mixed frames reserve wire headers separately from aligned data") {
    intercept[IllegalArgumentException](
      new RapidsStreamingChunkController(maxInFlightChunks = 0))
    intercept[IllegalArgumentException](
      new RapidsStreamingChunkController(maxInFlightMetaBytes = 0L))
    withResource(new RapidsStreamingChunkController(512L, 512L, 1,
        maxInFlightMetaBytes = 64L)) { ctrl =>
      Seq(-1, 65).foreach { n =>
        intercept[IllegalArgumentException](ctrl.tryAcquireCredit(1L, 0L, n))
      }
      withResource(new StreamingPartitionFrameCoalescer[TrackedResource](1, 512L, 512L)) { c =>
        ctrl.dispatchWithCredit(1L, c.flush(atEnd = true).get, 0L) { (end, lease) =>
          withResource(Seq[AutoCloseable](end, lease)) { _ =>
            assertResult(20L)(ctrl.totalMetaBytesInFlight)
            assert(ctrl.tryAcquireCredit(2L, 0L, 45).isEmpty)
            val mixed = chunk(511L)
            c.offer(mixed) { frame =>
              ctrl.dispatchWithCredit(2L, frame, 0L) { (f, l) =>
                withResource(Seq[AutoCloseable](f, l)) { _ =>
                  assertResult((512L, 64L))(ctrl.totalBytesInFlight -> ctrl.totalMetaBytesInFlight)
                  assert(ctrl.tryAcquireCredit(3L, 1L).isEmpty)
                }
              }
            }
            assert(mixed.payload.closes.get == 1)
          }
        }
        assertResult(0L)(ctrl.totalMetaBytesInFlight)
      }
    }
  }

  Seq("release", "fail", "close", "cancel").foreach { action =>
    test(s"parked acquireCredit waiter observes $action") {
      val pool = Executors.newSingleThreadExecutor()
      val poll = if (action == "cancel") 100L else 60000L
      try withResource(new RapidsStreamingChunkController(1024L, 1536L, 2, poll)) { ctrl =>
        val held = ctrl.acquireCredit(1L, 1024L, 0L)
        val blocked = new CompletableFuture[Thread]()
        val cancelled = new AtomicBoolean()
        val fut = pool.submit[ctrl.CreditLease](() => ctrl.acquireCredit(1L, 512L, 60000L,
          () => cancelled.get(), () => blocked.complete(Thread.currentThread())))
        val waiter = blocked.get(5, TimeUnit.SECONDS)
        eventually(Timeout(Span(5, Seconds))) {
          assert(waiter.getState == Thread.State.TIMED_WAITING)
        }
        val failure = new RuntimeException("send failed")
        val start = System.nanoTime()
        action match {
          case "release" => held.close()
          case "fail" => ctrl.fail(failure)
          case "close" => ctrl.close()
          case "cancel" => cancelled.set(true)
        }
        def result(): ctrl.CreditLease = {
          val deadline = start + TimeUnit.MILLISECONDS.toNanos(500L)
          fut.get(deadline - System.nanoTime(), TimeUnit.NANOSECONDS)
        }
        def error(): Throwable = intercept[ExecutionException](result()).getCause
        action match {
          case "release" => withResource(result())(_ => assert(ctrl.peerBytesInFlight(1L) == 512L))
          case "fail" => assert(error().getCause eq failure)
          case "close" => assert(error().isInstanceOf[IllegalStateException])
          case "cancel" => assert(error().isInstanceOf[InterruptedException])
        }
        held.close()
        assertResult((0L, 0))(ctrl.totalBytesInFlight -> ctrl.totalChunksInFlight)
      } finally {
        pool.shutdownNow()
      }
    }
  }

  test("cancellation, timeout, fail, and dispatchWithCredit closeOnExcept safety") {
    val fakeClock = new AtomicLong(0L)
    withResource(new RapidsStreamingChunkController(
        512L, 512L, 1, 5L, () => fakeClock.addAndGet(TimeUnit.MILLISECONDS.toNanos(20L)))) { c =>
      intercept[IllegalArgumentException](c.tryAcquireCredit(1L, 513L))
      val held = c.acquireCredit(1L, 0L, 100L)
      assert(c.tryAcquireCredit(1L, 0L).isEmpty)
      def frame(size: Long) = StreamingFrame(0, Array(chunk(size)), Array(0L), size, 44, false)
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
      assertResult((0L, 0, 0L))(
        (c.totalBytesInFlight, c.totalChunksInFlight, c.totalMetaBytesInFlight))
      c.fail(new RuntimeException("peer reset"))
      intercept[IllegalStateException](c.tryAcquireCredit(1L, 64L))
    }
  }
}
