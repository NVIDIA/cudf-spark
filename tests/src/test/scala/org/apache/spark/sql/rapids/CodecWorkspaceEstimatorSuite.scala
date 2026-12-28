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

class CodecWorkspaceEstimatorSuite extends AnyFunSuite {
  test("Zstd selects workspace accounting for a compressed multithreaded reader") {
    val conf = new SparkConf(false).set("spark.io.compression.codec", "zstd")
    val estimator = CodecWorkspaceEstimator.create(conf, true, 2)
    assert(estimator.isInstanceOf[ZstdWorkspaceEstimator])
  }

  for ((name, codec, enabled, threads, compressed) <- Seq(
      ("another codec", "lz4", true, 2, true),
      ("disabled accounting", "unavailable-codec", false, 2, true),
      ("single reader thread", "unavailable-codec", true, 1, true),
      ("uncompressed shuffle", "unavailable-codec", true, 2, false))) {
    test(s"$name selects a no-op estimator and preserves the input") {
      val conf = new SparkConf(false)
        .set("spark.io.compression.codec", codec)
        .set("spark.shuffle.compress", compressed.toString)
      val estimator = CodecWorkspaceEstimator.create(conf, enabled, threads)
      assert(estimator eq NoopCodecWorkspaceEstimator)
      val stream = new ByteArrayInputStream(Array[Byte](1, 2, 3))
      val estimate = estimator.estimate(stream)
      assert(estimate.bytes == 0L)
      val prepared = estimate.input
      assert(prepared eq stream)
      assert(prepared.available() == 3)
    }
  }
}
