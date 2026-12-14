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
    val reservation = CodecReservation.create(conf, true, 2, 1024L)
    assert(reservation.isInstanceOf[ZstdCodecReservation])
    assert(reservation.prepareInput.isDefined)
    assert(reservation.limiter.getBytesInFlight == 0)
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
      val reservation = CodecReservation.create(conf, enabled, threads, 1024L)
      assert(reservation.isInstanceOf[NoopCodecReservation])
      // None keeps the fetcher's original serializerManager.wrapStream path, without
      // reading or replacing the input to estimate codec workspace.
      assert(reservation.prepareInput.isEmpty)
      val stream = new ByteArrayInputStream(Array[Byte](1, 2, 3))
      val prepared = reservation.prepareInput.fold(stream: java.io.InputStream)(_(stream))
      assert(prepared eq stream)
      assert(prepared.available() == 3)
      assert(reservation.limiter.acquire(100L))
      for (_ <- 0 until 2) {
        assert(reservation.reserve())
        assert(reservation.takeReservation() == 0L)
        reservation.cancelReservation()
        assert(reservation.limiter.getBytesInFlight == 100L)
      }
      reservation.limiter.release(100L)
      assert(reservation.limiter.getBytesInFlight == 0L)
    }
  }
}
