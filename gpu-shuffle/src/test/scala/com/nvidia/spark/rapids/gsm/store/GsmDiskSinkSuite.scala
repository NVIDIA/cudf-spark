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

package com.nvidia.spark.rapids.gsm.store

import java.io.{File, IOException}
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.util.concurrent.{CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.gsm.metrics.GsmNvtx
import org.scalatest.funsuite.AnyFunSuite

/** The disk sink alone: an fsync failure is reported, and close gives every append exactly one
 *  outcome, including appends still queued and appends submitted after close. */
class GsmDiskSinkSuite extends AnyFunSuite {

  private val BlockLen = 64

  /** Counts outcomes. {@code hook} runs inside onWritten, on the drain thread. */
  private class Listener(hook: () => Unit = () => ()) extends DrainListener {
    val written = new AtomicInteger()
    val failed = new AtomicInteger()
    private val outcome = new CountDownLatch(1)

    override def onWritten(firstOffset: Long, submitNs: Long, startNs: Long, endNs: Long,
                           writeNs: Long): Unit = {
      written.incrementAndGet()
      try hook() finally outcome.countDown()
    }

    override def onFailed(cause: Throwable): Unit = {
      failed.incrementAndGet()
      outcome.countDown()
    }

    def await(): Unit = assert(outcome.await(20, TimeUnit.SECONDS), "no outcome reported")
    def outcomes: Int = written.get + failed.get
  }

  private def block(): HostMemoryBuffer = {
    val b = HostMemoryBuffer.allocate(BlockLen, false)
    (0 until BlockLen).foreach(i => b.setByte(i, i.toByte))
    b
  }

  private def append(sink: GsmDiskSink, file: File, l: DrainListener): Unit =
    sink.submitAppend(file, Array(block()), Array(BlockLen), 1, l)

  private def tempFile(): File =
    new File(Files.createTempDirectory("gsm-disk-sink-suite").toFile, "b0.cdata")

  test("forceIfExists fsyncs a written file and ignores a missing one") {
    val sink = new GsmDiskSink(1, new GsmNvtx(false), false, false, false)
    try {
      val file = tempFile()
      val l = new Listener
      append(sink, file, l)
      l.await()
      assert(l.written.get === 1)
      sink.forceIfExists(file)
      assert(file.length() === BlockLen)
      sink.forceIfExists(new File(file.getParentFile, "missing.cdata"))
    } finally sink.close()
  }

  test("forceIfExists throws when the fsync fails, open or not") {
    val sink = new GsmDiskSink(1, new GsmNvtx(false), false, false, false) {
      override protected def force(ch: FileChannel): Unit =
        throw new IOException("injected fsync failure")
    }
    try {
      val file = tempFile()
      val l = new Listener
      append(sink, file, l)
      l.await()
      intercept[IOException](sink.forceIfExists(file))   // the cached channel
      intercept[IOException](sink.forceIfExists(file))   // reopened only to fsync
    } finally sink.close()
  }

  for (perFileQueue <- Seq(false, true)) {
    test(s"close gives every append exactly one outcome (perFileQueue=$perFileQueue)") {
      val sink = new GsmDiskSink(1, new GsmNvtx(false), false, perFileQueue, false)
      val file = tempFile()
      val entered = new CountDownLatch(1)

      // Hold the only drain thread until close interrupts it. The interrupt is kept, so any
      // later append on this thread fails instead of writing.
      val first = new Listener(() => {
        entered.countDown()
        try Thread.sleep(TimeUnit.SECONDS.toMillis(60))
        catch { case _: InterruptedException => Thread.currentThread().interrupt() }
      })
      append(sink, file, first)
      assert(entered.await(20, TimeUnit.SECONDS))
      val queued = Seq.fill(3)(new Listener)
      queued.foreach(append(sink, file, _))

      sink.close()   // waits for the drain pool, then interrupts it
      val late = new Listener
      append(sink, file, late)

      val all = first +: queued :+ late
      all.foreach(_.await())
      Thread.sleep(100)
      all.foreach(l => assert(l.outcomes === 1))
      assert(first.written.get === 1)
      assert(queued.forall(_.failed.get == 1))
      assert(late.failed.get === 1)
    }
  }
}
