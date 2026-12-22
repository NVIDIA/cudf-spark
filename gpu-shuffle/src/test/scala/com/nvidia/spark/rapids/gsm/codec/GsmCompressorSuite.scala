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

import java.nio.ByteBuffer

import org.scalatest.funsuite.AnyFunSuite

/** GsmCompressor owns its codec: close() closes it. */
class GsmCompressorSuite extends AnyFunSuite {

  /** Delegates to the none codec and counts close() calls. */
  private class CountingCodec extends GsmCodec {
    private val none = new GsmNoneCodec
    var closes = 0
    override def name(): String = none.name()
    override def maxCompressedLength(rawLen: Int): Int = none.maxCompressedLength(rawLen)
    override def compress(src: ByteBuffer, srcOff: Int, srcLen: Int, dst: ByteBuffer,
        dstOff: Int, dstCap: Int): Int = none.compress(src, srcOff, srcLen, dst, dstOff, dstCap)
    override def decompress(src: ByteBuffer, srcOff: Int, srcLen: Int, dst: ByteBuffer,
        dstOff: Int, rawLen: Int): Unit = none.decompress(src, srcOff, srcLen, dst, dstOff, rawLen)
    override def close(): Unit = {
      closes += 1
      none.close()
    }
  }

  test("close closes the codec") {
    val codec = new CountingCodec
    val compressor = new GsmCompressor(codec, 1L << 20)
    compressor.close()
    assert(codec.closes === 1)
  }

  test("close frees the zstd codec's contexts") {
    val zstd = new GsmZstdCodec("1")
    val src = ByteBuffer.allocateDirect(1024)
    val dst = ByteBuffer.allocateDirect(zstd.maxCompressedLength(1024))
    // Creates this thread's compress context.
    assert(zstd.compress(src, 0, 1024, dst, 0, dst.capacity()) > 0)
    new GsmCompressor(zstd, 1L << 20).close()
    val e = intercept[IllegalStateException](zstd.compress(src, 0, 1024, dst, 0, dst.capacity()))
    assert(e.getMessage.contains("is closed"))
  }
}
