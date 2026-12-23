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

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, EOFException, IOException}
import java.util.concurrent.{Callable, CountDownLatch, Executors, TimeUnit}

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.LogCaptureUtils
import org.apache.commons.io.IOUtils
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.io.ZStdCompressionCodec

class ZstdWorkspaceEstimatorSuite extends AnyFunSuite {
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

  test("partial reads preserve the header across incremental size requests") {
    var inspectedHeader = Array.emptyByteArray
    val estimator = new ZstdWorkspaceEstimator((header, length) => {
      if (length < 5) -5L
      else if (length < 6) -6L
      else {
        inspectedHeader = header.take(length)
        100L
      }
    })
    val bytes = Array[Byte](1, 2, 3, 4, 5, 6, 7)
    val stream = new ByteArrayInputStream(bytes) {
      override def read(buffer: Array[Byte], offset: Int, length: Int): Int =
        super.read(buffer, offset, math.min(length, 2))
    }
    val result = estimator.estimate(stream)
    assert(result.bytes == 100L)
    assert(inspectedHeader.sameElements(bytes.take(6)))
    withResource(result.input) { in =>
      assert(bytes.map(_ => in.read()).sameElements(bytes.map(_.toInt)))
      assert(in.read() == -1)
    }
  }

  for (level <- Seq(1, 9)) {
    test(s"native estimate and header replay round trip Spark Zstd compression level $level") {
      val conf = new SparkConf(false).set("spark.io.compression.zstd.level", level.toString)
      val codec = new ZStdCompressionCodec(conf)
      val bytes = Array.tabulate[Byte](64 * 1024)(i => (i % 251).toByte)
      val compressed = new ByteArrayOutputStream
      withResource(codec.compressedOutputStream(compressed)) { out =>
        out.write(bytes)
      }

      val result = new ZstdWorkspaceEstimator().estimate(
        new ByteArrayInputStream(compressed.toByteArray))
      withResource(result.input) { replay =>
        assert(result.bytes > 0L)
        assert(result.bytes != ZstdWorkspaceEstimator.FALLBACK_BYTES)
        withResource(codec.compressedInputStream(replay)) { decoded =>
          assert(IOUtils.toByteArray(decoded).sameElements(bytes))
        }
      }
    }
  }

  for (failure <- Seq[Throwable](new IOException("bad header"),
      new UnsatisfiedLinkError("missing estimator"), new NoClassDefFoundError("estimator"));
      prefixLength <- Seq(0, 5)) {
    test(s"${failure.getClass.getSimpleName} after $prefixLength bytes falls back and replays") {
      val estimator = new ZstdWorkspaceEstimator((_, length) => {
        if (length < prefixLength) -prefixLength.toLong else throw failure
      })
      val bytes = Array[Byte](1, 2, 3, 4, 5, 6, 7)
      val result = estimator.estimate(new ByteArrayInputStream(bytes))
      assert(result.bytes == ZstdWorkspaceEstimator.FALLBACK_BYTES)
      withResource(result.input) { in =>
        assert(bytes.map(_ => in.read()).sameElements(bytes.map(_.toInt)))
        assert(in.read() == -1)
      }
    }
  }

  for (invalid <- Seq(0L, -19L, Long.MinValue, -5L)) {
    test(s"invalid estimator result $invalid falls back without consuming more bytes") {
      val estimator = new ZstdWorkspaceEstimator(
        (_, length) => if (length == 0) -5L else invalid)
      val bytes = Array[Byte](1, 2, 3, 4, 5, 6)
      val result = estimator.estimate(new ByteArrayInputStream(bytes))
      assert(result.bytes == ZstdWorkspaceEstimator.FALLBACK_BYTES)
      withResource(result.input) { in =>
        assert(bytes.map(_ => in.read()).sameElements(bytes.map(_.toInt)))
        assert(in.read() == -1)
      }
    }
  }

  for (failure <- Seq[Throwable](new EOFException("truncated"),
      new IOException("stream read failed"), new InterruptedException("cancelled"),
      new OutOfMemoryError("fatal"))) {
    test(s"${failure.getClass.getSimpleName} from stream propagates and closes it") {
      val estimator = new ZstdWorkspaceEstimator((_, _) => -6L)
      var closed = false
      val stream = new ByteArrayInputStream(Array[Byte](1)) {
        override def read(buffer: Array[Byte], offset: Int, length: Int): Int = throw failure
        override def close(): Unit = { closed = true }
      }
      val thrown = intercept[Throwable](estimator.estimate(stream))
      assert(thrown eq failure)
      assert(closed)
    }
  }

  test("truncated header propagates EOF") {
    val estimator = new ZstdWorkspaceEstimator((_, _) => -6L)
    intercept[EOFException](estimator.estimate(new ByteArrayInputStream(Array[Byte](1))))
  }

  for (failure <- Seq[Throwable](new InterruptedException("cancelled"),
      new OutOfMemoryError("fatal"))) {
    test(s"${failure.getClass.getSimpleName} from estimator is not masked") {
      val estimator = new ZstdWorkspaceEstimator((_, _) => throw failure)
      val thrown = intercept[Throwable](
        estimator.estimate(new ByteArrayInputStream(Array.emptyByteArray)))
      assert(thrown eq failure)
    }
  }

  test("fallback warnings are once per category across concurrent estimator instances") {
    val linkageLogged = ZstdWorkspaceEstimator.linkageWarningLogged
    val estimationLogged = ZstdWorkspaceEstimator.estimationWarningLogged
    val previousLinkage = linkageLogged.getAndSet(false)
    val previousEstimation = estimationLogged.getAndSet(false)
    val pool = Executors.newFixedThreadPool(8)
    try {
      val messages = LogCaptureUtils.captureLogsFrom(
          Seq(ZstdWorkspaceEstimator.getClass.getName.stripSuffix("$")), "WARN") {
        for (failure <- Seq[Throwable](new UnsatisfiedLinkError("missing estimator"),
            new IOException("bad header"))) {
          val ready = new CountDownLatch(8)
          val start = new CountDownLatch(1)
          val results = (1 to 8).map { _ =>
            pool.submit(new Callable[Unit] {
              override def call(): Unit = {
                ready.countDown()
                assert(start.await(10, TimeUnit.SECONDS))
                val estimator = new ZstdWorkspaceEstimator((_, _) => throw failure)
                val result = estimator.estimate(new ByteArrayInputStream(Array[Byte](1, 2)))
                assert(result.bytes == ZstdWorkspaceEstimator.FALLBACK_BYTES)
                withResource(result.input) { in =>
                  assert(in.read() == 1)
                  assert(in.read() == 2)
                  assert(in.read() == -1)
                }
              }
            })
          }
          assert(ready.await(10, TimeUnit.SECONDS))
          start.countDown()
          results.foreach(_.get(10, TimeUnit.SECONDS))
        }
      }
      assert(messages.count(_.contains("Unable to link the Zstd workspace estimator")) == 1)
      assert(messages.count(_.contains("Unable to estimate Zstd decoder workspace")) == 1)
    } finally {
      pool.shutdownNow()
      linkageLogged.set(previousLinkage)
      estimationLogged.set(previousEstimation)
    }
  }

  test("codec quota blocks another stream but does not deadlock the first oversized batch") {
    val limiter = new BytesInFlightLimiter(1)
    assert(limiter.acquireCodec(100L))
    assert(!limiter.acquireCodec(100L))
    assert(limiter.acquire(200))
    assert(!limiter.acquire(1))
    limiter.release(200)
    limiter.releaseCodec(100L)
    assert(limiter.getBytesInFlight == 0)
  }
}
