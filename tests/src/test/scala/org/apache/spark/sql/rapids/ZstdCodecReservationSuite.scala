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

class ZstdCodecReservationSuite extends AnyFunSuite {
  test("peek replays the header and holds a fixed first-frame estimate across streams") {
    val limiter = new BytesInFlightLimiter(1024)
    var estimates = 0
    val reservation = new ZstdCodecReservation(limiter, (_, length) => {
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
    val reservation = new ZstdCodecReservation(limiter, (_, _) => {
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
    val reservation = new ZstdCodecReservation(limiter, (header, length) => {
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

  test("truncated and invalid headers close the stream without retaining quota") {
    for (invalid <- Seq(false, true)) {
      val limiter = new BytesInFlightLimiter(1024)
      val reservation = new ZstdCodecReservation(limiter, (_, _) => {
        if (invalid) throw new IOException("bad header") else -6L
      })
      var closed = false
      val stream = new ByteArrayInputStream(Array[Byte](1)) {
        override def close(): Unit = { closed = true }
      }
      assert(reservation.reserve())
      if (invalid) intercept[IOException](reservation.prepare(stream))
      else intercept[EOFException](reservation.prepare(stream))
      reservation.cancelReservation()
      assert(closed)
      assert(limiter.getBytesInFlight == 0)
    }
  }

  test("codec quota blocks another stream but does not deadlock the first oversized batch") {
    val limiter = new BytesInFlightLimiter(1)
    val reservation = new ZstdCodecReservation(limiter, (_, _) => 100L)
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
