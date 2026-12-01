/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.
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

import java.io.{ByteArrayInputStream, FilterInputStream, InputStream, IOException}
import java.util.concurrent.{CompletableFuture, ExecutionException}
import java.util.concurrent.atomic.AtomicInteger

import scala.collection.mutable.ArrayBuffer

import org.mockito.ArgumentMatchers.{any, anyInt, anyString, nullable}
import org.mockito.Mockito.{doAnswer, mock, when}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{MapOutputTracker, TaskContext}
import org.apache.spark.network.buffer.ManagedBuffer
import org.apache.spark.network.shuffle.{BlockFetchingListener, BlockStoreClient, DownloadFileManager}
import org.apache.spark.shuffle.{FetchFailedException, ShuffleReadMetricsReporter}

class DeferredShuffleInputSuite extends AnyFunSuite {
  test("closing unopened input releases raw block without opening codec") {
    var opens = 0
    var releases = 0
    val input = new RapidsDeferredShuffleInputStream(new ByteArrayInputStream(Array[Byte](1)),
      () => { opens += 1; new ByteArrayInputStream(Array[Byte](1)) }, () => releases += 1)
    input.close()
    input.close()
    assert(opens == 0)
    assert(releases == 1)
    intercept[IOException] { input.initialize() }
  }

  test("successful initialization transfers release ownership to wrapped stream") {
    var opens = 0
    var rawReleases = 0
    var wrappedCloses = 0
    val input = new RapidsDeferredShuffleInputStream(new ByteArrayInputStream(Array[Byte](1)),
      () => {
        opens += 1
        new ByteArrayInputStream(Array[Byte](42)) {
          override def close(): Unit = { wrappedCloses += 1 }
        }
      }, () => rawReleases += 1)
    assert(opens == 0)
    input.initialize()
    assert(input.read() == 42)
    input.initialize()
    input.close()
    input.close()
    assert(opens == 1)
    assert(rawReleases == 0)
    assert(wrappedCloses == 1)
  }

  test("initialization failure releases block exactly once and preserves error") {
    val failure = new IOException("codec failed")
    var releases = 0
    val input = new RapidsDeferredShuffleInputStream(new ByteArrayInputStream(Array[Byte](1)),
      () => throw failure, () => releases += 1)
    assert(intercept[IOException] { input.initialize() } eq failure)
    input.close()
    assert(releases == 1)
  }
  private class FetchFixture(failures: Int, failProbe: Boolean = false) extends AutoCloseable {
    val taskThread = Thread.currentThread()
    val context = TaskContext.empty()
    val opens = new AtomicInteger
    val releases = new AtomicInteger
    val requestThreads = new ArrayBuffer[Thread]
    val client = mock(classOf[BlockStoreClient])
    val manager = mock(classOf[BlockManager])
    when(manager.blockManagerId).thenReturn(BlockManagerId("local", "localhost", 1))
    when(manager.hostLocalDirManager).thenReturn(None)
    doAnswer { invocation =>
      requestThreads += Thread.currentThread()
      val ids = invocation.getArgument[Array[String]](3)
      val listener = invocation.getArgument[BlockFetchingListener](4)
      ids.foreach { id =>
        val buffer = mock(classOf[ManagedBuffer])
        when(buffer.size()).thenReturn(1L)
        when(buffer.retain()).thenReturn(buffer)
        when(buffer.release()).thenAnswer { _ => releases.incrementAndGet(); buffer }
        when(buffer.createInputStream()).thenAnswer(_ => new ByteArrayInputStream(Array[Byte](42)))
        listener.onBlockFetchSuccess(id, buffer)
      }
      null
    }.when(client).fetchBlocks(anyString(), anyInt(), anyString(), any(classOf[Array[String]]),
      any(classOf[BlockFetchingListener]), nullable(classOf[DownloadFileManager]))
    val fetcher = new RapidsShuffleBlockFetcherIterator(context, client, manager,
      mock(classOf[MapOutputTracker]),
      Iterator.single((BlockManagerId("remote", "remotehost", 2),
        Seq((ShuffleBlockId(1, 1, 0): BlockId, 1L, 0)))),
      (_, raw) => {
        assert(Thread.currentThread() ne taskThread)
        val fail = opens.incrementAndGet() <= failures
        if (fail && !failProbe) throw new IOException("bad codec header")
        if (failProbe) {
          new FilterInputStream(raw) {
            override def read(b: Array[Byte], off: Int, len: Int): Int = {
              if (fail) throw new IOException("corrupt compressed data")
              super.read(b, off, len)
            }
            override def close(): Unit = {
              super.close()
              if (fail) throw new IOException("codec close failed")
            }
          }
        } else raw
      }, 1024L, 4, 10, 1024L, 1, true, true, false, "ADLER32",
      mock(classOf[ShuffleReadMetricsReporter]), false)

    def openOnWorker(input: InputStream): Int = {
      try CompletableFuture.supplyAsync(() => input.read()).get() catch {
        case e: ExecutionException => throw e.getCause
      }
    }
    override def close(): Unit = context.markTaskCompleted(None)
  }

  test("deferred codec failure retries through the task-owned fetcher") {
    val f = new FetchFixture(1)
    try {
      val first = f.fetcher.nextDeferred()._2
      assert(f.opens.get() == 0)
      assert(!f.fetcher.hasNext)
      val failure = intercept[RapidsDeferredShuffleCorruption] { f.openOnWorker(first) }
      assert(f.releases.get() == 1)
      assert(f.requestThreads.size == 1) // worker has not submitted the retry
      f.fetcher.retryDeferredInitialization(failure)
      assert(f.fetcher.hasNext)
      val replacement = f.fetcher.nextDeferred()._2
      assert(f.openOnWorker(replacement) == 42)
      replacement.close()
      assert(f.requestThreads.size == 2)
      assert(f.requestThreads.forall(_ eq f.taskThread))
      assert(f.releases.get() == 2)
      assert(!f.fetcher.hasNext)
    } finally f.close()
  }

  test("a second codec failure becomes FetchFailedException without another retry") {
    val f = new FetchFixture(2)
    try {
      val first = f.fetcher.nextDeferred()._2
      val failure = intercept[RapidsDeferredShuffleCorruption] { f.openOnWorker(first) }
      f.fetcher.retryDeferredInitialization(failure)
      val replacement = f.fetcher.nextDeferred()._2
      intercept[FetchFailedException] { f.openOnWorker(replacement) }
      assert(f.requestThreads.size == 2)
      assert(f.releases.get() == 2)
    } finally f.close()
  }

  test("corruption probe failure survives codec close failure and releases the raw block") {
    val f = new FetchFixture(1, failProbe = true)
    try {
      val input = f.fetcher.nextDeferred()._2
      val failure = intercept[RapidsDeferredShuffleCorruption] { f.openOnWorker(input) }
      assert(failure.getCause.getMessage == "corrupt compressed data")
      assert(failure.getSuppressed.exists(_.getMessage == "codec close failed"))
      assert(f.releases.get() == 1)
      f.fetcher.retryDeferredInitialization(failure)
      val replacement = f.fetcher.nextDeferred()._2
      assert(f.openOnWorker(replacement) == 42)
      replacement.close()
      assert(f.releases.get() == 2)
    } finally f.close()
  }

}
