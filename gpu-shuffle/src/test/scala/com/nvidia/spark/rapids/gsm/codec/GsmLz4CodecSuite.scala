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

import java.io.IOException
import java.nio.{ByteBuffer, ByteOrder}
import java.util.Random

import net.jpountz.lz4.LZ4Exception
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

/** GsmLz4Codec.decompress rejects a malformed chunk with IOException: the compressed length
 *  against the bytes the decoder read, the header checks of lz4-java's LZ4BlockInputStream, the
 *  input and output bounds, and the checksums. A chunk header is magic (8 bytes), token (1),
 *  compressed length (4), original length (4) and checksum (4), integers little-endian. */
class GsmLz4CodecSuite extends AnyFunSuite with BeforeAndAfterAll {

  private val BlockSize = 32 * 1024
  private val codec = new GsmLz4Codec(BlockSize)

  override def afterAll(): Unit = {
    try {
      codec.close()
    } finally {
      super.afterAll()
    }
  }

  // Chunk header field offsets and methods, as GsmLz4Codec writes them.
  private val TokenAt = 8
  private val CompressedLenAt = 9
  private val OriginalLenAt = 13
  private val CheckAt = 17
  private val HeaderLen = 21
  private val MethodRaw = 0x10
  private val MethodLz4 = 0x20

  /** Token level of a 32 KiB block size: ceil(log2(32768)) - 10. */
  private val Level32k = 5

  private def text(len: Int, seed: Long): Array[Byte] = {
    val r = new Random(seed)
    val words = Array("shuffle", "partition", "block", "map", "reduce", "batch", " ", "\n")
    val out = new Array[Byte](len)
    var i = 0
    while (i < len) {
      val w = words(r.nextInt(words.length)).getBytes("UTF-8")
      val n = math.min(w.length, len - i)
      System.arraycopy(w, 0, out, i, n)
      i += n
    }
    out
  }

  private def random(len: Int, seed: Long): Array[Byte] = {
    val out = new Array[Byte](len)
    new Random(seed).nextBytes(out)
    out
  }

  private def compress(raw: Array[Byte]): Array[Byte] = {
    val src = ByteBuffer.allocateDirect(raw.length)
    src.put(raw)
    src.clear()
    val cap = codec.maxCompressedLength(raw.length)
    val dst = ByteBuffer.allocateDirect(cap)
    val n = codec.compress(src, 0, raw.length, dst, 0, cap)
    val out = new Array[Byte](n)
    dst.get(out)
    out
  }

  private def decompress(block: Array[Byte], rawLen: Int): Array[Byte] = {
    val src = ByteBuffer.allocateDirect(block.length)
    src.put(block)
    src.clear()
    val dst = ByteBuffer.allocateDirect(rawLen)
    codec.decompress(src, 0, block.length, dst, 0, rawLen)
    val out = new Array[Byte](rawLen)
    dst.get(out)
    out
  }

  private def le(b: Array[Byte]): ByteBuffer = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)

  private def getInt(b: Array[Byte], at: Int): Int = le(b).getInt(at)

  /** A copy of {@code b} with the int at {@code at} set to {@code v}. */
  private def withInt(b: Array[Byte], at: Int, v: Int): Array[Byte] = {
    val c = b.clone()
    le(c).putInt(at, v)
    c
  }

  /** A copy of {@code b} with byte {@code at} set to {@code v}. */
  private def withByte(b: Array[Byte], at: Int, v: Int): Array[Byte] = {
    val c = b.clone()
    c(at) = v.toByte
    c
  }

  /** decompress throws IOException whose message contains {@code what}. */
  private def rejects(block: Array[Byte], rawLen: Int, what: String): IOException = {
    val e = intercept[IOException](decompress(block, rawLen))
    assert(e.getMessage.contains(what), e.getMessage)
    e
  }

  /** One full lz4-method chunk then the end block: (stream, raw bytes). */
  private def lz4Chunk(): (Array[Byte], Array[Byte]) = {
    val raw = text(BlockSize, 1L)
    val block = compress(raw)
    assert((block(TokenAt) & 0xF0) === MethodLz4, "text should compress")
    assert(block.length === HeaderLen + getInt(block, CompressedLenAt) + HeaderLen)
    (block, raw)
  }

  /** One full raw-method chunk then the end block: (stream, raw bytes). */
  private def rawChunk(): (Array[Byte], Array[Byte]) = {
    val raw = random(BlockSize, 2L)
    val block = compress(raw)
    assert((block(TokenAt) & 0xF0) === MethodRaw, "random bytes should not compress")
    (block, raw)
  }

  private def header(token: Int, compressedLen: Int, originalLen: Int, check: Int)
      : Array[Byte] = {
    val h = new Array[Byte](HeaderLen)
    "LZ4Block".getBytes("US-ASCII").copyToArray(h)
    h(TokenAt) = token.toByte
    le(h).putInt(CompressedLenAt, compressedLen)
    le(h).putInt(OriginalLenAt, originalLen)
    le(h).putInt(CheckAt, check)
    h
  }

  private val endBlock = header(MethodRaw | Level32k, 0, 0, 0)

  test("unmodified lz4 and raw chunks decode") {
    for ((block, raw) <- Seq(lz4Chunk(), rawChunk())) {
      assert(java.util.Arrays.equals(decompress(block, raw.length), raw))
    }
  }

  test("a compressed length that is not the bytes the decoder read is rejected") {
    val (block, raw) = lz4Chunk()
    val compressedLen = getInt(block, CompressedLenAt)

    // Short of the chunk, or past it but still inside the input (the end block follows).
    for (stated <- Seq(compressedLen - 1, compressedLen - 8, compressedLen + 1,
        compressedLen + HeaderLen)) {
      rejects(withInt(block, CompressedLenAt, stated), raw.length,
        s"read $compressedLen compressed bytes, header says $stated")
    }
  }

  test("a compressed length past the input is rejected, including one that overflows") {
    val (block, raw) = lz4Chunk()
    val compressedLen = getInt(block, CompressedLenAt)
    for (stated <- Seq(compressedLen + HeaderLen + 1, Int.MaxValue)) {
      rejects(withInt(block, CompressedLenAt, stated), raw.length, "exceeds input")
    }
  }

  test("an original length past the output is rejected") {
    val (block, raw) = lz4Chunk()
    rejects(block, raw.length - 1, "exceeds input")
  }

  test("header fields LZ4BlockInputStream rejects are rejected") {
    val (block, raw) = lz4Chunk()
    val cases = Seq(
      "unknown method" -> withByte(block, TokenAt, 0x30 | Level32k),
      "original length above the token's block size" ->
        withInt(block, OriginalLenAt, BlockSize + 1),
      "negative compressed length" -> withInt(block, CompressedLenAt, -1),
      "negative original length" -> withInt(block, OriginalLenAt, -1),
      "original length 0, compressed length not" -> withInt(block, OriginalLenAt, 0),
      "compressed length 0, original length not" -> withInt(block, CompressedLenAt, 0))
    for ((what, bad) <- cases) {
      withClue(what) {
        rejects(bad, raw.length, "bad block header")
      }
    }
  }

  test("a raw chunk whose lengths differ is rejected") {
    val (block, raw) = rawChunk()
    rejects(withInt(block, CompressedLenAt, BlockSize - 1), raw.length, "bad block header")
  }

  test("an end block with a non-zero checksum is rejected") {
    val (block, raw) = lz4Chunk()
    rejects(withInt(block, block.length - HeaderLen + CheckAt, 1), raw.length, "end block")
  }

  test("a checksum that does not match the decoded bytes is rejected") {
    val (lz4, lz4Raw) = lz4Chunk()
    rejects(withInt(lz4, CheckAt, getInt(lz4, CheckAt) ^ 1), lz4Raw.length, "checksum")

    // A raw chunk is copied as-is, so only the checksum catches a changed payload byte.
    val (raw, rawBytes) = rawChunk()
    rejects(withByte(raw, HeaderLen + 100, raw(HeaderLen + 100) ^ 0x01), rawBytes.length,
      "checksum")
  }

  test("a payload the lz4 decoder cannot decode is rejected as IOException") {
    // All-zero lz4 sequences fail to decode at offset 24574 on lz4-java 1.8.0's JNI and Java
    // instances.
    val stream = header(MethodLz4 | Level32k, BlockSize, BlockSize, 0) ++
      new Array[Byte](BlockSize) ++ endBlock
    val e = rejects(stream, BlockSize, "does not decode")
    assert(e.getCause.isInstanceOf[LZ4Exception], String.valueOf(e.getCause))
  }
}
