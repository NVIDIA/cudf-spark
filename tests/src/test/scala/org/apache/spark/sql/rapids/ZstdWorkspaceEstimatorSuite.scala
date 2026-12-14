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

package org.apache.spark.sql.rapids

import java.io.{ByteArrayInputStream, EOFException, IOException}

import com.nvidia.spark.rapids.Arm.withResource
import org.scalatest.funsuite.AnyFunSuite

class ZstdWorkspaceEstimatorSuite extends AnyFunSuite {
  private def reservationWithEstimator(
      limiter: BytesInFlightLimiter,
      estimate: (Array[Byte], Int) => Long): CodecReservation =
    new CodecReservation(limiter, new ZstdWorkspaceEstimator(estimate))

  test("Zstd inspection returns independent estimates and owns header replay, not caching") {
    val estimator = new ZstdWorkspaceEstimator((header, length) => {
      if (length < 1) -1L else header(0).toLong * 100L
    })
    for (firstByte <- Seq[Byte](1, 2)) {
      var closed = false
      val source = new ByteArrayInputStream(Array[Byte](firstByte, 9)) {
        override def close(): Unit = { closed = true }
      }
      val result = estimator.estimate(source)
      assert(result.bytes == firstByte.toLong * 100L)
      assert(!closed)
      withResource(result.input) { replay =>
        assert(replay.read() == firstByte.toInt)
        assert(replay.read() == 9)
        assert(replay.read() == -1)
      }
      assert(closed)
    }
  }

  test("peek replays the header and holds a fixed first-frame estimate across streams") {
    val limiter = new BytesInFlightLimiter(1024)
    var estimates = 0
    val reservation = reservationWithEstimator(limiter, (_, length) => {
      estimates += 1
      if (length < 6) -6L else 100L
    })
    val bytes = Array[Byte](1, 2, 3, 4, 5, 6, 7)
    assert(reservation.reserve())
    withResource(reservation.prepare(new ByteArrayInputStream(bytes))) { in =>
      assert(bytes.map(_ => in.read()).sameElements(bytes.map(_.toInt)))
      assert(in.read() == -1)
      assert(limiter.getBytesInFlight == 100)
    }
    val first = reservation.takeReservation()
    assert(first == 100)
    assert(reservation.reserve())
    withResource(reservation.prepare(new ByteArrayInputStream(bytes))) { in =>
      assert(in.read() == 1)
    }
    assert(estimates == 2) // Only the initial incomplete and complete header were estimated.
    reservation.cancelReservation()
    assert(limiter.getBytesInFlight == 100)
    limiter.releaseCodec(first)
    assert(limiter.getBytesInFlight == 0)
  }

  test("codec-opening retries retain one charge and failed fetches release it") {
    val limiter = new BytesInFlightLimiter(1024)
    var estimates = 0
    val reservation = reservationWithEstimator(limiter, (_, _) => {
      estimates += 1
      100L
    })
    assert(reservation.reserve())
    reservation.prepare(new ByteArrayInputStream(Array.emptyByteArray)).close()
    // The fetcher can retry internally before returning a stream. Closing that failed
    // attempt must not release or duplicate the pending reservation for the next attempt.
    reservation.prepare(new ByteArrayInputStream(Array.emptyByteArray)).close()
    assert(limiter.getBytesInFlight == 100)
    assert(estimates == 1)
    reservation.cancelReservation()
    assert(limiter.getBytesInFlight == 0)

    // A subsequent fetch reuses the estimate, but must acquire its own reservation.
    assert(reservation.reserve())
    assert(limiter.getBytesInFlight == 100)
    reservation.cancelReservation()
    assert(limiter.getBytesInFlight == 0)
  }

  test("partial reads preserve the header across incremental size requests") {
    val limiter = new BytesInFlightLimiter(1024)
    val reservation = reservationWithEstimator(limiter, (header, length) => {
      if (length < 5) -5L
      else if (length < 6) -6L
      else {
        assert(header.take(length).sameElements(Array[Byte](1, 2, 3, 4, 5, 6)))
        100L
      }
    })
    val bytes = Array[Byte](1, 2, 3, 4, 5, 6, 7)
    val stream = new ByteArrayInputStream(bytes) {
      override def read(buffer: Array[Byte], offset: Int, length: Int): Int =
        super.read(buffer, offset, math.min(length, 2))
    }
    assert(reservation.reserve())
    withResource(reservation.prepare(stream)) { in =>
      assert(bytes.map(_ => in.read()).sameElements(bytes.map(_.toInt)))
      assert(in.read() == -1)
    }
    reservation.cancelReservation()
    assert(limiter.getBytesInFlight == 0)
  }

  for (failure <- Seq[Throwable](new IOException("bad header"),
      new UnsatisfiedLinkError("missing estimator"), new NoClassDefFoundError("estimator"));
      prefixLength <- Seq(0, 5)) {
    test(s"${failure.getClass.getSimpleName} after $prefixLength bytes falls back and replays") {
      val limiter = new BytesInFlightLimiter(2 * ZstdWorkspaceEstimator.FALLBACK_BYTES)
      var calls = 0
      val reservation = reservationWithEstimator(limiter, (_, length) => {
        calls += 1
        if (length < prefixLength) -prefixLength.toLong else throw failure
      })
      val bytes = Array[Byte](1, 2, 3, 4, 5, 6, 7)
      assert(reservation.reserve())
      withResource(reservation.prepare(new ByteArrayInputStream(bytes))) { in =>
        assert(bytes.map(_ => in.read()).sameElements(bytes.map(_.toInt)))
        assert(in.read() == -1)
      }
      val first = reservation.takeReservation()
      assert(first == ZstdWorkspaceEstimator.FALLBACK_BYTES)
      assert(limiter.getBytesInFlight == first)
      val callsAfterFallback = calls
      assert(reservation.reserve())
      val next = new ByteArrayInputStream(bytes)
      withResource(reservation.prepare(next)) { in => assert(in eq next) }
      assert(calls == callsAfterFallback)
      assert(limiter.getBytesInFlight == 2 * first)
      reservation.cancelReservation()
      limiter.releaseCodec(first)
      assert(limiter.getBytesInFlight == 0)
    }
  }

  for (invalid <- Seq(0L, -19L, Long.MinValue, -5L)) {
    test(s"invalid estimator result $invalid falls back without consuming more bytes") {
      val limiter = new BytesInFlightLimiter(1024)
      val reservation = reservationWithEstimator(limiter,
        (_, length) => if (length == 0) -5L else invalid)
      val bytes = Array[Byte](1, 2, 3, 4, 5, 6)
      assert(reservation.reserve())
      withResource(reservation.prepare(new ByteArrayInputStream(bytes))) { in =>
        assert(bytes.map(_ => in.read()).sameElements(bytes.map(_.toInt)))
        assert(in.read() == -1)
      }
      assert(limiter.getBytesInFlight == ZstdWorkspaceEstimator.FALLBACK_BYTES)
      reservation.cancelReservation()
      assert(limiter.getBytesInFlight == 0)
    }
  }

  for (failure <- Seq[Throwable](new EOFException("truncated"),
      new IOException("stream read failed"), new InterruptedException("cancelled"),
      new OutOfMemoryError("fatal"))) {
    test(s"${failure.getClass.getSimpleName} from stream propagates and closes it") {
      val limiter = new BytesInFlightLimiter(1024)
      val reservation = reservationWithEstimator(limiter, (_, _) => -6L)
      var closed = false
      val stream = new ByteArrayInputStream(Array[Byte](1)) {
        override def read(buffer: Array[Byte], offset: Int, length: Int): Int = throw failure
        override def close(): Unit = { closed = true }
      }
      assert(reservation.reserve())
      val thrown = intercept[Throwable](reservation.prepare(stream))
      assert(thrown eq failure)
      reservation.cancelReservation()
      assert(closed)
      assert(limiter.getBytesInFlight == 0)
    }
  }

  test("truncated header propagates EOF without retaining quota") {
    val limiter = new BytesInFlightLimiter(1024)
    val reservation = reservationWithEstimator(limiter, (_, _) => -6L)
    assert(reservation.reserve())
    intercept[EOFException](reservation.prepare(new ByteArrayInputStream(Array[Byte](1))))
    reservation.cancelReservation()
    assert(limiter.getBytesInFlight == 0)
  }

  for (failure <- Seq[Throwable](new InterruptedException("cancelled"),
      new OutOfMemoryError("fatal"))) {
    test(s"${failure.getClass.getSimpleName} from estimator is not masked") {
      val limiter = new BytesInFlightLimiter(1024)
      val reservation = reservationWithEstimator(limiter, (_, _) => throw failure)
      assert(reservation.reserve())
      val thrown = intercept[Throwable](
        reservation.prepare(new ByteArrayInputStream(Array.emptyByteArray)))
      assert(thrown eq failure)
      reservation.cancelReservation()
      assert(limiter.getBytesInFlight == 0)
    }
  }

  test("codec quota blocks another stream but does not deadlock the first oversized batch") {
    val limiter = new BytesInFlightLimiter(1)
    val reservation = reservationWithEstimator(limiter, (_, _) => 100L)
    assert(reservation.reserve())
    withResource(reservation.prepare(new ByteArrayInputStream(Array.emptyByteArray))) { _ =>
      val first = reservation.takeReservation()
      assert(!reservation.reserve())
      assert(limiter.acquire(200))
      assert(!limiter.acquire(1))
      limiter.release(200)
      limiter.releaseCodec(first)
    }
    assert(limiter.getBytesInFlight == 0)
  }
}
