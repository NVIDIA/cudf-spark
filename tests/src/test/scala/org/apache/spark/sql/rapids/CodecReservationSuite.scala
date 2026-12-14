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

import java.io.ByteArrayInputStream

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf

class CodecReservationSuite extends AnyFunSuite {
  test("Zstd selects workspace accounting for a compressed multithreaded reader") {
    val conf = new SparkConf(false).set("spark.io.compression.codec", "zstd")
    val estimator = CodecWorkspaceEstimator.create(conf, true, 2)
    val limiter = new BytesInFlightLimiter(1024L)
    val reservation = new CodecReservation(limiter, estimator)
    assert(estimator.isInstanceOf[ZstdWorkspaceEstimator])
    assert(reservation.prepareInput.isDefined)
    assert(limiter.getBytesInFlight == 0)
  }

  test("reader accounting caches an arbitrary estimator and retains quota across fetch retries") {
    val limiter = new BytesInFlightLimiter(100L)
    var estimates = 0
    val estimator = new CodecWorkspaceEstimator {
      override def estimate(in: java.io.InputStream): CodecWorkspaceEstimate = {
        estimates += 1
        CodecWorkspaceEstimate(60L, in)
      }
    }
    val reservation = new CodecReservation(limiter, estimator)
    val first = new ByteArrayInputStream(Array[Byte](1))
    val retry = new ByteArrayInputStream(Array[Byte](2))
    assert(reservation.reserve())
    assert(reservation.prepare(first) eq first)
    assert(reservation.prepare(retry) eq retry)
    assert(estimates == 1)
    assert(limiter.getBytesInFlight == 60L)
    val charge = reservation.takeReservation()
    assert(charge == 60L)
    assert(!reservation.reserve())
    limiter.releaseCodec(charge)
    assert(reservation.reserve())
    assert(limiter.getBytesInFlight == 60L)
    reservation.cancelReservation()
    reservation.cancelReservation()
    assert(limiter.getBytesInFlight == 0L)
    assert(estimates == 1)
  }

  for ((name, codec, enabled, threads, compressed) <- Seq(
      ("another codec", "lz4", true, 2, true),
      ("disabled accounting", "unavailable-codec", false, 2, true),
      ("single reader thread", "unavailable-codec", true, 1, true),
      ("uncompressed shuffle", "unavailable-codec", true, 2, false))) {
    test(s"$name preserves stream wrapping and only accounts for batches") {
      val conf = new SparkConf(false)
        .set("spark.io.compression.codec", codec)
        .set("spark.shuffle.compress", compressed.toString)
      val estimator = CodecWorkspaceEstimator.create(conf, enabled, threads)
      val limiter = new BytesInFlightLimiter(1024L)
      val reservation = new CodecReservation(limiter, estimator)
      assert(estimator eq NoopCodecWorkspaceEstimator)
      // None keeps the fetcher's original serializerManager.wrapStream path, without
      // reading or replacing the input to estimate codec workspace.
      assert(reservation.prepareInput.isEmpty)
      val stream = new ByteArrayInputStream(Array[Byte](1, 2, 3))
      val estimate = estimator.estimate(stream)
      assert(estimate.bytes == 0L)
      val prepared = estimate.input
      assert(prepared eq stream)
      assert(prepared.available() == 3)
      assert(limiter.acquire(100L))
      for (_ <- 0 until 2) {
        assert(reservation.reserve())
        assert(reservation.takeReservation() == 0L)
        reservation.cancelReservation()
        assert(limiter.getBytesInFlight == 100L)
      }
      limiter.release(100L)
      assert(limiter.getBytesInFlight == 0L)
    }
  }
}
