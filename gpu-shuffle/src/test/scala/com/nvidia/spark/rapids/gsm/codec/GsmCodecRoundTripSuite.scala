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

package com.nvidia.spark.rapids.gsm.codec

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, IOException}
import java.nio.ByteBuffer
import java.util.Random

import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.io.{CompressionCodec, LZ4CompressionCodec, ZStdCompressionCodec}

/** GsmCodec.decompress reverses compress and decodes Spark's own LZ4 and ZSTD streams, and Spark's
 *  codecs decode GSM's blocks (Spark's LZ4 reader verifies each chunk's checksum). */
class GsmCodecRoundTripSuite extends AnyFunSuite with BeforeAndAfterAll {

  private val codecs: Seq[GsmCodec] = Seq(
    new GsmNoneCodec(),
    new GsmLz4Codec(32 * 1024),
    new GsmLz4Codec(64 * 1024),
    new GsmZstdCodec("1"),
    new GsmZstdCodec("-5"))

  override def afterAll(): Unit = {
    try {
      codecs.foreach(_.close())
    } finally {
      super.afterAll()
    }
  }

  /** Run `f` with `codec` and close the codec after. */
  private def withCodec[T](codec: GsmCodec)(f: GsmCodec => T): T = {
    try {
      f(codec)
    } finally {
      codec.close()
    }
  }

  private val sizes = Seq(1, 1000, 32 * 1024, 32 * 1024 + 1, 3 * 32 * 1024 + 5, 4 << 20)

  /** Bytes of three kinds: text-like (repeated words with random ones), random, and zeros. */
  private def data(kind: String, len: Int, seed: Long): Array[Byte] = {
    val r = new Random(seed)
    val out = new Array[Byte](len)
    kind match {
      case "text" =>
        val words = Array("shuffle", "partition", "block", "map", "reduce", "batch", " ", "\n")
        var i = 0
        while (i < len) {
          val w = if (r.nextInt(10) == 0) r.nextInt().toString else words(r.nextInt(words.length))
          val b = w.getBytes("UTF-8")
          val n = math.min(b.length, len - i)
          System.arraycopy(b, 0, out, i, n)
          i += n
        }
      case "random" => r.nextBytes(out)
      case "zeros" =>
    }
    out
  }

  private def direct(bytes: Array[Byte], pad: Int): ByteBuffer = {
    val b = ByteBuffer.allocateDirect(bytes.length + pad)
    b.position(pad)
    b.put(bytes)
    b.clear()
    b
  }

  private def bytesAt(b: ByteBuffer, off: Int, len: Int): Array[Byte] = {
    val d = b.duplicate()
    d.position(off)
    val out = new Array[Byte](len)
    d.get(out)
    out
  }

  /** Compress {@code raw} at offset 3 of src into offset 5 of dst; return the block bytes. */
  private def compress(codec: GsmCodec, raw: Array[Byte]): Array[Byte] = {
    val src = direct(raw, 3)
    val dst = ByteBuffer.allocateDirect(codec.maxCompressedLength(raw.length) + 5)
    val n = codec.compress(src, 3, raw.length, dst, 5, codec.maxCompressedLength(raw.length))
    bytesAt(dst, 5, n)
  }

  /** Decompress {@code block} (at offset 7 of src) into offset 11 of dst. */
  private def decompress(codec: GsmCodec, block: Array[Byte], rawLen: Int): Array[Byte] = {
    val src = direct(block, 7)
    val dst = ByteBuffer.allocateDirect(rawLen + 11)
    codec.decompress(src, 7, block.length, dst, 11, rawLen)
    bytesAt(dst, 11, rawLen)
  }

  for (codec <- codecs; kind <- Seq("text", "random", "zeros"); size <- sizes) {
    test(s"$codec round trip $kind $size") {
      val raw = data(kind, size, size.toLong * 31 + kind.hashCode)
      assert(java.util.Arrays.equals(decompress(codec, compress(codec, raw), raw.length), raw))
    }
  }

  for (codec <- codecs.filterNot(_.isInstanceOf[GsmNoneCodec])) {
    test(s"$codec concatenated blocks decode as one") {
      val a = data("text", 100000, 1L)
      val b = data("random", 50000, 2L)
      val block = compress(codec, a) ++ compress(codec, b)
      assert(java.util.Arrays.equals(decompress(codec, block, a.length + b.length), a ++ b))
    }

    test(s"$codec truncated block or wrong raw length throws IOException") {
      val raw = data("text", 200000, 3L)
      val block = compress(codec, raw)
      intercept[IOException](decompress(codec, block.take(block.length / 2), raw.length))
      intercept[IOException](decompress(codec, block, raw.length + 1))
    }
  }

  test("none: block length must equal raw length") {
    withCodec(new GsmNoneCodec()) { none =>
      intercept[IOException](decompress(none, Array[Byte](1, 2, 3), 4))
    }
  }

  private def sparkStream(codec: CompressionCodec, raw: Array[Byte]): Array[Byte] = {
    val bos = new ByteArrayOutputStream()
    val out = codec.compressedOutputStream(bos)
    out.write(raw)
    out.close()
    bos.toByteArray
  }

  test("lz4 decodes Spark's LZ4CompressionCodec stream") {
    val raw = data("text", 3 * 32 * 1024 + 5, 4L)
    val block = sparkStream(new LZ4CompressionCodec(new SparkConf(false)), raw)
    withCodec(new GsmLz4Codec(32 * 1024)) { lz4 =>
      assert(java.util.Arrays.equals(decompress(lz4, block, raw.length), raw))
    }
  }

  test("zstd decodes Spark's ZStdCompressionCodec stream") {
    val raw = data("text", 300000, 5L)
    val block = sparkStream(new ZStdCompressionCodec(new SparkConf(false)), raw)
    withCodec(new GsmZstdCodec("1")) { zstd =>
      assert(java.util.Arrays.equals(decompress(zstd, block, raw.length), raw))
    }
  }

  private def sparkDecode(codec: CompressionCodec, block: Array[Byte], rawLen: Int): Array[Byte] = {
    val in = codec.compressedInputStream(new ByteArrayInputStream(block))
    try {
      val out = new Array[Byte](rawLen)
      var off = 0
      while (off < rawLen) {
        val n = in.read(out, off, rawLen - off)
        assert(n > 0, s"stream ended after $off of $rawLen bytes")
        off += n
      }
      assert(in.read() == -1, "stream has bytes past rawLen")
      out
    } finally {
      in.close()
    }
  }

  for (blockSize <- Seq(32 * 1024, 64 * 1024); kind <- Seq("text", "random")) {
    test(s"Spark's LZ4CompressionCodec decodes GsmLz4Codec($blockSize) $kind") {
      val raw = data(kind, 3 * blockSize + 5, 6L)
      val block = withCodec(new GsmLz4Codec(blockSize))(compress(_, raw))
      val spark = new LZ4CompressionCodec(new SparkConf(false))
      assert(java.util.Arrays.equals(sparkDecode(spark, block, raw.length), raw))
    }
  }

  test("Spark's ZStdCompressionCodec decodes GsmZstdCodec") {
    val raw = data("text", 300000, 7L)
    val block = withCodec(new GsmZstdCodec("1"))(compress(_, raw))
    val spark = new ZStdCompressionCodec(new SparkConf(false))
    assert(java.util.Arrays.equals(sparkDecode(spark, block, raw.length), raw))
  }
}
