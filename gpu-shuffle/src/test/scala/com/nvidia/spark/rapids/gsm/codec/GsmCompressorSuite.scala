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
import java.util.concurrent.{ConcurrentLinkedQueue, CountDownLatch, TimeUnit}
import java.util.function.IntFunction

import scala.collection.JavaConverters._

import ai.rapids.cudf.{HostMemoryBuffer, MemoryBuffer}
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

  private val Frame = 1 << 20

  private def withCompressor[T](codec: GsmCodec, frame: Long)(f: GsmCompressor => T): T = {
    val c = new GsmCompressor(codec, frame)
    try f(c) finally c.close()
  }

  test("the retained scratch cap is the codec's compressed bound for the frame") {
    for (codec <- Seq(new GsmNoneCodec, new GsmLz4Codec(32 * 1024), new GsmLz4Codec(64),
        new GsmZstdCodec("1"))) {
      val bound = codec.maxCompressedLength(Frame)
      withCompressor(codec, Frame) { c => assert(c.scratchRetainCap() === bound, codec) }
    }
    // lz4 with 64-byte blocks: 21 header bytes per block, above the old f + f/64 + 1024.
    withCompressor(new GsmLz4Codec(64), Frame) { c =>
      assert(c.scratchRetainCap() > Frame + Frame / 64 + 1024)
    }
  }

  test("a frame size outside [1, Int.MaxValue] or whose bound overflows an int is rejected") {
    for (frame <- Seq(0L, -1L, Int.MaxValue.toLong + 1)) {
      val codec = new GsmNoneCodec
      val e = intercept[IllegalArgumentException](new GsmCompressor(codec, frame))
      assert(e.getMessage.contains("spark.cudf.gsm.compress.scratchRetainBytes"), frame)
      codec.close()
    }
    val lz4 = new GsmLz4Codec(32 * 1024)
    intercept[IllegalArgumentException](new GsmCompressor(lz4, Int.MaxValue.toLong))
    lz4.close()
  }

  private def direct(n: Int): ByteBuffer = {
    val b = ByteBuffer.allocateDirect(n)
    var i = 0
    while (i < n) { b.put(i, (i % 251).toByte); i += 1 }
    b
  }

  test("a partition up to the frame uses the retained scratch, a larger one does not") {
    withCompressor(new GsmNoneCodec, Frame) { c =>
      val small = c.compressToScratch(direct(100), 0, 100)
      try assert(small.view.remaining() === 100) finally small.close()
      assert(c.retainedScratchBytes() === GsmCompressor.MIN_SCRATCH_BYTES)

      val full = c.compressToScratch(direct(Frame), 0, Frame)
      try assert(full.view.remaining() === Frame) finally full.close()
      assert(c.retainedScratchBytes() === c.scratchRetainCap())

      val over = c.compressToScratch(direct(Frame + 1), 0, Frame + 1)
      try assert(over.view.remaining() === Frame + 1) finally over.close()
      assert(c.retainedScratchBytes() === c.scratchRetainCap())
    }
  }

  test("the retained scratch never exceeds the cap, even below MIN_SCRATCH_BYTES") {
    withCompressor(new GsmNoneCodec, 100L) { c =>
      val s = c.compressToScratch(direct(10), 0, 10)
      try assert(s.view.remaining() === 10) finally s.close()
      assert(c.retainedScratchBytes() === 100L)
    }
  }

  /** Allocates host buffers, records each and whether it was closed, and fails on demand. */
  private class RecordingAllocator extends IntFunction[HostMemoryBuffer] {
    val allocated = new ConcurrentLinkedQueue[HostMemoryBuffer]()
    val closed = new ConcurrentLinkedQueue[HostMemoryBuffer]()
    @volatile var failNext = false
    override def apply(n: Int): HostMemoryBuffer = {
      if (failNext) {
        failNext = false
        throw new IllegalStateException("injected allocation failure")
      }
      val b = HostMemoryBuffer.allocate(n, false)
      b.setEventHandler(new MemoryBuffer.EventHandler {
        override def onClosed(refCount: Int): Unit = if (refCount == 0) closed.add(b)
      })
      allocated.add(b)
      b
    }
    def allClosed: Boolean = allocated.asScala.forall(b => closed.contains(b))
  }

  private def roundTrip(c: GsmCompressor, n: Int): Unit = {
    val src = direct(n)
    val s = c.compressToScratch(src, 0, n)
    try {
      assert(s.view.remaining() === n)
      assert(s.view.duplicate().equals(src.duplicate()))
    } finally s.close()
  }

  test("a failed scratch growth leaves the thread with no scratch, not a closed one") {
    val alloc = new RecordingAllocator
    val c = new GsmCompressor(new GsmNoneCodec, Frame, alloc)
    try {
      roundTrip(c, 100)
      assert(alloc.allocated.size === 1)
      alloc.failNext = true
      intercept[IllegalStateException](roundTrip(c, GsmCompressor.MIN_SCRATCH_BYTES + 1))
      assert(alloc.allClosed)
      assert(c.retainedScratchBytes() === 0L)
      // The next call, even one the old scratch would have held, allocates a new scratch.
      roundTrip(c, 100)
      assert(alloc.allocated.size === 2)
      assert(!alloc.closed.contains(alloc.allocated.asScala.last))
    } finally c.close()
    assert(alloc.allClosed)
  }

  test("a compression that throws closes the transient buffer") {
    val alloc = new RecordingAllocator
    val failing = new CountingCodec {
      override def compress(src: ByteBuffer, srcOff: Int, srcLen: Int, dst: ByteBuffer,
          dstOff: Int, dstCap: Int): Int = throw new IllegalStateException("codec failed")
    }
    val c = new GsmCompressor(failing, 100L, alloc)
    try {
      val e = intercept[IllegalStateException](c.compressToScratch(direct(1000), 0, 1000))
      assert(e.getMessage === "codec failed")
      assert(alloc.allocated.size === 1)
      assert(alloc.allClosed)
      assert(c.retainedScratchBytes() === 0L)
    } finally c.close()
  }

  test("a transient buffer stays open until its Scratch is closed") {
    val alloc = new RecordingAllocator
    val c = new GsmCompressor(new GsmNoneCodec, 100L, alloc)
    try {
      val src = direct(1000)
      val s = c.compressToScratch(src, 0, 1000)
      try {
        assert(alloc.allocated.size === 1)
        assert(alloc.closed.isEmpty)
        assert(c.retainedScratchBytes() === 0L)
        assert(s.view.duplicate().equals(src.duplicate()))
      } finally {
        s.close()
      }
      assert(alloc.allClosed)
    } finally {
      c.close()
    }
  }

  test("close frees every thread's retained scratch and closes the codec") {
    val alloc = new RecordingAllocator
    val codec = new CountingCodec
    val c = new GsmCompressor(codec, Frame, alloc)
    val threads = 3
    val done = new CountDownLatch(threads)
    val errors = new ConcurrentLinkedQueue[Throwable]()
    (1 to threads).foreach { _ =>
      val t = new Thread(() => {
        try roundTrip(c, 100) catch { case e: Throwable => errors.add(e) } finally done.countDown()
      })
      t.start()
    }
    assert(done.await(30, TimeUnit.SECONDS))
    assert(errors.isEmpty, errors)
    assert(alloc.allocated.size === threads)
    assert(c.retainedScratchBytes() === threads.toLong * GsmCompressor.MIN_SCRATCH_BYTES)
    c.close()
    assert(alloc.allClosed)
    assert(c.retainedScratchBytes() === 0L)
    assert(codec.closes === 1)
  }
}
