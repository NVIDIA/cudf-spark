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
import java.nio.file.attribute.BasicFileAttributes
import java.util.concurrent.{ConcurrentLinkedQueue, CountDownLatch, Executors, Future, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicLong}

import ai.rapids.cudf.HostMemoryBuffer
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

/** The disk sink alone: the file layout in each write mode, concurrent appends, fsync and
 *  interrupt failures, and close giving every append exactly one outcome. */
class GsmDiskSinkSuite extends AnyFunSuite with BeforeAndAfterEach {

  private val BlockLen = 64

  /** Counts outcomes. {@code hook} runs inside onWritten, on the drain thread. */
  private class Listener(hook: () => Unit = () => ()) extends DrainListener {
    val written = new AtomicInteger()
    val failed = new AtomicInteger()
    val offset = new AtomicLong(-1L)
    private val outcome = new CountDownLatch(1)

    override def onWritten(firstOffset: Long): Unit = {
      offset.set(firstOffset)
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

  private def block(fill: Option[Byte] = None): HostMemoryBuffer = {
    val b = HostMemoryBuffer.allocate(BlockLen, false)
    (0 until BlockLen).foreach(i => b.setByte(i, fill.getOrElse(i.toByte)))
    b
  }

  private val Align = GsmDiskSink.DIRECT_ALIGN

  private def alignUp(v: Long): Long = (v + Align - 1) / Align * Align

  private def directAvailable: Boolean =
    try {
      Class.forName("com.sun.nio.file.ExtendedOpenOption").getField("DIRECT")
      true
    } catch { case _: ReflectiveOperationException => false }

  /** A block of {@code len} bytes of {@code fill}. With {@code aligned}, a slice of a larger
   *  buffer that starts at a DIRECT_ALIGN address and holds the length padded to it, as zeroCopy
   *  requires. The returned buffer is the only reference the caller holds. */
  private def filled(len: Int, fill: Byte, aligned: Boolean): HostMemoryBuffer = {
    val b = if (aligned) {
      val padded = alignUp(len)
      val parent = HostMemoryBuffer.allocate(padded + Align, false)
      try {
        val off = (-parent.getAddress) & (Align - 1)
        parent.slice(off, padded)
      } finally parent.close()
    } else {
      HostMemoryBuffer.allocate(len, false)
    }
    b.setMemory(0, len, fill)
    b
  }

  private def deleteRecursively(f: File): Unit = {
    Option(f.listFiles()).foreach(_.foreach(deleteRecursively))
    f.delete()
  }

  private def readAt(file: File, offset: Long, len: Int): Array[Byte] = {
    val bytes = Files.readAllBytes(file.toPath)
    java.util.Arrays.copyOfRange(bytes, offset.toInt, offset.toInt + len)
  }

  private def append(sink: GsmDiskSink, file: File, l: DrainListener): Unit =
    sink.submitAppend(file, Array(block()), Array(BlockLen), 1, l)

  /** Temporary dirs a test made, deleted after it. */
  private val tempRoots = new ConcurrentLinkedQueue[File]()

  private def tempDir(): File = {
    val d = Files.createTempDirectory("gsm-disk-sink-suite").toFile
    tempRoots.add(d)
    d
  }

  private def tempFile(): File = new File(tempDir(), "b0.cdata")

  override def afterEach(): Unit = {
    try {
      Iterator.continually(tempRoots.poll()).takeWhile(_ != null).foreach(deleteRecursively)
    } finally super.afterEach()
  }

  /** A listener whose callback blocks until {@code release}, ignoring interrupts, so its drain
   *  thread outlives close's wait. */
  private def blocking(entered: CountDownLatch, release: CountDownLatch): Listener =
    new Listener(() => {
      entered.countDown()
      var done = false
      while (!done) {
        try done = release.await(60, TimeUnit.SECONDS)
        catch { case _: InterruptedException => }
      }
    })

  for ((directIO, zeroCopy) <- Seq((false, false), (true, false), (true, true))) {
    test(s"group layout, offsets and contents (directIO=$directIO, zeroCopy=$zeroCopy)") {
      assume(!directIO || directAvailable, "ExtendedOpenOption.DIRECT unavailable")
      val sink = new GsmDiskSink(1, false, false, directIO, zeroCopy)
      try {
        val file = tempFile()
        val groups = Seq(Seq(100, 5000), Seq(300, 7))
        var fill = 0
        val written = groups.map { lens =>
          val fills = lens.map { _ => fill += 1; fill.toByte }
          val blocks = lens.zip(fills).map { case (len, f) => filled(len, f, zeroCopy) }
          val l = new Listener
          sink.submitAppend(file, blocks.toArray, lens.toArray, lens.size, l)
          l.await()
          assert(l.written.get === 1)
          (lens, fills, l.offset.get)
        }

        // Bytes one group takes in the file.
        def groupLen(lens: Seq[Int]): Long =
          if (zeroCopy) lens.map(alignUp(_)).sum
          else if (directIO) alignUp(lens.sum)
          else lens.sum.toLong

        assert(written(0)._3 === 0L)
        assert(written(1)._3 === groupLen(groups(0)))
        assert(file.length() === groups.map(groupLen).sum)
        if (directIO) {
          assert(written(1)._3 % Align === 0L)
        }
        for ((lens, fills, first) <- written) {
          var off = first
          for ((len, f) <- lens.zip(fills)) {
            assert(readAt(file, off, len).forall(_ == f))
            off += sink.fileLength(len)
          }
        }
      } finally sink.close()
    }
  }

  for (perFileQueue <- Seq(false, true)) {
    test(s"concurrent appends to one file do not overlap (perFileQueue=$perFileQueue)") {
      val sink = new GsmDiskSink(8, false, perFileQueue, false)
      val submitters = Executors.newFixedThreadPool(4)
      try {
        val file = tempFile()
        val results = new ConcurrentLinkedQueue[(Int, Listener)]()
        val futures = (0 until 4).map { t =>
          submitters.submit(new Runnable {
            override def run(): Unit = (0 until 16).foreach { j =>
              val i = t * 16 + j
              val l = new Listener
              sink.submitAppend(file, Array(filled(100 + i, i.toByte, false)),
                Array(100 + i), 1, l)
              results.add((i, l))
            }
          })
        }
        futures.foreach(_.get(20, TimeUnit.SECONDS))
        val all = Iterator.continually(results.poll()).takeWhile(_ != null).toList
        assert(all.size === 64)
        all.foreach(_._2.await())
        assert(all.forall(_._2.written.get == 1))

        val spans = all.map { case (i, l) => (l.offset.get, 100 + i, i) }.sortBy(_._1)
        spans.sliding(2).foreach { w => assert(w.head._1 + w.head._2 <= w.last._1) }
        assert(file.length() === spans.map(_._2.toLong).sum)
        spans.foreach { case (off, len, i) =>
          assert(readAt(file, off, len).forall(_ == i.toByte))
        }
      } finally {
        submitters.shutdownNow()
        sink.close()
      }
    }
  }

  test("perFileQueue writes each file's appends in submission order across many files") {
    val sink = new GsmDiskSink(4, false, true, false)
    try {
      val dir = tempDir()
      val files = (0 until 16).map(f => new File(dir, s"f$f.cdata"))
      val listeners = for (j <- 0 until 8; (file, f) <- files.zipWithIndex) yield {
        val l = new Listener
        sink.submitAppend(file, Array(filled(BlockLen, (f * 8 + j).toByte, false)),
          Array(BlockLen), 1, l)
        l
      }
      listeners.foreach(_.await())
      assert(listeners.forall(_.written.get == 1))
      for ((file, f) <- files.zipWithIndex) {
        assert(file.length() === 8L * BlockLen)
        for (j <- 0 until 8) {
          assert(readAt(file, j.toLong * BlockLen, BlockLen).forall(_ == (f * 8 + j).toByte))
        }
      }
    } finally sink.close()
  }

  test("futureAtime puts the file's atime ahead of now") {
    val sink = new GsmDiskSink(1, true, false, false)
    try {
      val file = tempFile()
      val l = new Listener
      append(sink, file, l)
      l.await()
      assert(l.written.get === 1)
      val atime = Files.readAttributes(file.toPath, classOf[BasicFileAttributes])
        .lastAccessTime().toMillis
      assert(atime > System.currentTimeMillis() + TimeUnit.MINUTES.toMillis(30))
    } finally sink.close()
  }

  test("forceIfExists fsyncs a written file and ignores a missing one") {
    val sink = new GsmDiskSink(1, false, false, false)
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
    val sink = new GsmDiskSink(1, false, false, false) {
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

  test("after an interrupted write closes a file's channel, appends and fsync fail") {
    val sink = new GsmDiskSink(1, false, true, false)
    try {
      val file = tempFile()
      val entered = new CountDownLatch(1)
      val queued = new CountDownLatch(1)

      // The first append's listener waits for the second append to queue behind it on the same
      // drainFile, then leaves the interrupt flag set. The second append's write is interrupted,
      // which closes the file's channel.
      val first = new Listener(() => {
        entered.countDown()
        assert(queued.await(20, TimeUnit.SECONDS))
        Thread.currentThread().interrupt()
      })
      append(sink, file, first)
      assert(entered.await(20, TimeUnit.SECONDS))
      val second = new Listener
      append(sink, file, second)
      queued.countDown()
      first.await()
      second.await()
      assert(first.written.get === 1)
      assert(second.failed.get === 1)

      // A later append, on a drain thread with no interrupt, does not reopen the file at
      // offset 0.
      val third = new Listener
      sink.submitAppend(file, Array(block(Some(0x7f.toByte))), Array(BlockLen), 1, third)
      third.await()
      assert(third.failed.get === 1)
      assert(third.written.get === 0)
      val bytes = Files.readAllBytes(file.toPath)
      assert(bytes.length === BlockLen)
      assert(bytes.toSeq === (0 until BlockLen).map(_.toByte))

      intercept[IOException](sink.forceIfExists(file))
    } finally sink.close()
  }

  test("a drain thread past the close wait frees its directIO staging buffer as it exits") {
    assume(directAvailable, "ExtendedOpenOption.DIRECT unavailable")
    val sink = new GsmDiskSink(1, false, false, true)
    val entered = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    try {
      append(sink, tempFile(), blocking(entered, release))
      assert(entered.await(20, TimeUnit.SECONDS))
      assert(sink.stagingBuffers() === 1)

      sink.close()   // returns after CLOSE_WAIT_SECONDS with the drain thread still running
      assert(sink.stagingBuffers() === 1)
      release.countDown()
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(20)
      while (sink.stagingBuffers() != 0 && System.nanoTime() < deadline) {
        Thread.sleep(10)
      }
      assert(sink.stagingBuffers() === 0)
    } finally {
      release.countDown()
      sink.close()
    }
  }

  test("close fails the appends of a queue that is no longer in fileQueues") {
    val sink = new GsmDiskSink(1, false, true, false)
    val entered = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    try {
      append(sink, tempFile(), blocking(entered, release))
      assert(entered.await(20, TimeUnit.SECONDS))

      // The only drain thread is held, so file b's drain waits in the pool. Taking b's queue
      // out of fileQueues is what drainFile's remove does to a queue a submitter still adds to.
      val b = tempFile()
      val queued = new Listener
      append(sink, b, queued)
      val field = classOf[GsmDiskSink].getDeclaredField("fileQueues")
      field.setAccessible(true)
      assert(field.get(sink).asInstanceOf[java.util.Map[File, _]].remove(b) != null)

      sink.close()   // forced after CLOSE_WAIT_SECONDS: b's drain is dropped
      queued.await()
      assert(queued.failed.get === 1)
      assert(queued.written.get === 0)
    } finally {
      release.countDown()
      sink.close()
    }
  }

  test("a listener that closes the sink from onFailed does not deadlock") {
    val sink = new GsmDiskSink(1, false, false, false)
    sink.close()
    val closer = Executors.newSingleThreadExecutor()
    try {
      val l = new Listener {
        override def onFailed(cause: Throwable): Unit = {
          sink.close()
          super.onFailed(cause)
        }
      }
      val f: Future[_] = closer.submit(new Runnable {
        override def run(): Unit = append(sink, tempFile(), l)
      })
      f.get(20, TimeUnit.SECONDS)
      assert(l.failed.get === 1)
    } finally closer.shutdownNow()
  }

  for (perFileQueue <- Seq(false, true)) {
    test(s"a listener throwing in close does not stop cleanup (perFileQueue=$perFileQueue)") {
      val sink = new GsmDiskSink(1, false, perFileQueue, false)
      val entered = new CountDownLatch(1)
      val release = new CountDownLatch(1)
      try {
        val file = tempFile()
        append(sink, file, blocking(entered, release))
        assert(entered.await(20, TimeUnit.SECONDS))
        val throwing = Seq.fill(2)(new Listener {
          override def onFailed(cause: Throwable): Unit = {
            super.onFailed(cause)
            throw new IllegalStateException("injected listener failure")
          }
        })
        val others = Seq.fill(2)(new Listener)
        (throwing ++ others).foreach(append(sink, file, _))

        val e = intercept[IllegalStateException](sink.close())
        assert(e.getMessage === "injected listener failure")
        assert(e.getSuppressed.length === 1)
        (throwing ++ others).foreach(l => assert(l.failed.get === 1))
        assert(others.forall(_.written.get == 0))
      } finally {
        release.countDown()
        sink.close()
      }
    }
  }

  for (perFileQueue <- Seq(false, true)) {
    test(s"an append after close fails once and releases its block (perFileQueue=$perFileQueue)") {
      val sink = new GsmDiskSink(1, false, perFileQueue, false)
      sink.close()
      val b = block()
      b.incRefCount()   // the test's own reference, so the count can be read after the release
      val l = new Listener
      sink.submitAppend(tempFile(), Array(b), Array(BlockLen), 1, l)
      try {
        assert(l.failed.get === 1)
        assert(l.written.get === 0)
        assert(b.getRefCount === 1)
      } finally b.close()
    }

    test(s"close gives every append exactly one outcome (perFileQueue=$perFileQueue)") {
      val sink = new GsmDiskSink(1, false, perFileQueue, false)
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
