/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.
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

package org.apache.spark.storage

import java.io.{ByteArrayInputStream, InputStream, IOException}

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.serializer.{JavaSerializer, SerializerManager}

class RapidsDeferredWrapInputStreamSuite extends AnyFunSuite {
  test("uncompressed unencrypted shuffle preserves the original stream") {
    val conf = new SparkConf(false).set("spark.shuffle.compress", "false")
    val manager = new SerializerManager(new JavaSerializer(conf), conf)
    val raw = new ByteArrayInputStream(Array[Byte](1))
    val wrap = RapidsShuffleBlockFetcherIterator.deferredWrapper(
      manager, compressShuffle = false, eager = false)
    val stream = wrap(ShuffleBlockId(1, 2, 3), raw)
    try {
      assert(stream eq raw)
    } finally {
      stream.close()
    }
  }

  test("encryption initialization is eager and compression initialization is deferred") {
    val conf = new SparkConf(false)
    var decryptions = 0
    var codecOpens = 0
    val raw = new ByteArrayInputStream(Array[Byte](1))
    val decrypted = new ByteArrayInputStream(Array[Byte](2))
    val manager = new SerializerManager(new JavaSerializer(conf), conf) {
      override def wrapForEncryption(in: InputStream): InputStream = {
        assert(in eq raw)
        decryptions += 1
        decrypted
      }
      override def wrapForCompression(id: BlockId, in: InputStream): InputStream = {
        assert(in eq decrypted)
        codecOpens += 1
        in
      }
    }
    val wrap = RapidsShuffleBlockFetcherIterator.deferredWrapper(
      manager, compressShuffle = true, eager = false)
    val stream = wrap(ShuffleBlockId(1, 2, 3), raw)
    try {
      assert(decryptions == 1)
      assert(codecOpens == 0)
      assert(stream.read() == 2)
      assert(codecOpens == 1)
    } finally {
      stream.close()
      raw.close()
    }
  }

  test("encryption initialization failures stay in the fetching call") {
    val conf = new SparkConf(false)
    val failure = new IOException("invalid encryption IV")
    val manager = new SerializerManager(new JavaSerializer(conf), conf) {
      override def wrapForEncryption(in: InputStream): InputStream = throw failure
      override def wrapForCompression(id: BlockId, in: InputStream): InputStream =
        fail("Codec must not be initialized after encryption failure")
    }
    val wrap = RapidsShuffleBlockFetcherIterator.deferredWrapper(
      manager, compressShuffle = true, eager = false)
    val raw = new ByteArrayInputStream(Array.emptyByteArray)
    try {
      assert(intercept[IOException](wrap(ShuffleBlockId(1, 2, 3), raw)) eq failure)
    } finally {
      raw.close()
    }
  }

  test("capability methods do not initialize the codec and delegate after the first read") {
    var opens = 0
    val raw = new ByteArrayInputStream(Array[Byte](1, 2, 3))
    val stream = new RapidsDeferredWrapInputStream(ShuffleBlockId(1, 2, 3), raw,
      (_, in) => { opens += 1; in })
    try {
      assert(!stream.markSupported())
      stream.mark(10)
      intercept[IOException](stream.reset())
      assert(stream.available() == 0)
      assert(opens == 0)

      assert(stream.read() == 1)
      assert(stream.markSupported())
      assert(stream.available() == 2)
      stream.mark(10)
      assert(stream.read() == 2)
      stream.reset()
      assert(stream.read() == 2)
      assert(opens == 1)
    } finally {
      stream.close()
    }
  }

  test("initialized codec without mark support retains that behavior") {
    val stream = new RapidsDeferredWrapInputStream(ShuffleBlockId(1, 2, 3),
      new ByteArrayInputStream(Array.emptyByteArray), (_, _) => new InputStream {
        override def read(): Int = -1
      })
    try {
      assert(stream.read() == -1)
      assert(!stream.markSupported())
      stream.mark(10)
      intercept[IOException](stream.reset())
    } finally {
      stream.close()
    }
  }

  Seq(false, true).foreach { initialize =>
    test(s"capability methods respect close - initialized=$initialize") {
      var opens = 0
      val stream = new RapidsDeferredWrapInputStream(ShuffleBlockId(1, 2, 3),
        new ByteArrayInputStream(Array[Byte](1)), (_, in) => { opens += 1; in })
      if (initialize) assert(stream.read() == 1)
      stream.close()
      assert(!stream.markSupported())
      stream.mark(10)
      intercept[IOException](stream.reset())
      intercept[IOException](stream.available())
      intercept[IOException](stream.read())
      assert(opens == (if (initialize) 1 else 0))
    }
  }

  test("codec opens on first read, only once") {
    var opens = 0
    val raw = new ByteArrayInputStream(Array[Byte](1, 2, 3))
    val stream = new RapidsDeferredWrapInputStream(ShuffleBlockId(1, 2, 3), raw,
      (_, in) => { opens += 1; in })
    assert(opens == 0)
    assert(stream.available() == 0)
    assert(opens == 0)
    assert(stream.read() == 1)
    val bytes = new Array[Byte](2)
    assert(stream.read(bytes, 0, 2) == 2)
    assert(bytes.toSeq == Seq[Byte](2, 3))
    assert(opens == 1)
    stream.close()
  }

  test("closing an unused stream does not open the codec") {
    var closes = 0
    val raw = new ByteArrayInputStream(Array[Byte](1)) {
      override def close(): Unit = { closes += 1 }
    }
    val stream = new RapidsDeferredWrapInputStream(ShuffleBlockId(1, 2, 3), raw,
      (_, _) => fail("must not open"))
    stream.close()
    stream.close()
    assert(closes == 1)
    intercept[IOException](stream.read())
  }

  test("closing an initialized stream closes the wrapper") {
    var closes = 0
    val stream = new RapidsDeferredWrapInputStream(ShuffleBlockId(1, 2, 3),
      new ByteArrayInputStream(Array.emptyByteArray), (_, _) => new InputStream {
        override def read(): Int = -1
        override def close(): Unit = { closes += 1 }
      })
    assert(stream.read() == -1)
    stream.close()
    stream.close()
    assert(closes == 1)
  }

  test("failed codec creation leaves the raw stream available for cleanup") {
    var closes = 0
    val raw = new ByteArrayInputStream(Array.emptyByteArray) {
      override def close(): Unit = { closes += 1 }
    }
    val stream = new RapidsDeferredWrapInputStream(ShuffleBlockId(1, 2, 3), raw,
      (_, _) => throw new IOException("codec open failed"))
    intercept[IOException](stream.read())
    stream.close()
    assert(closes == 1)
  }
}
