/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.apache.spark.storage

import java.io.{ByteArrayInputStream, IOException}
import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import org.mockito.Mockito.{mock, times, verify}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.network.buffer.ManagedBuffer

class RapidsBufferReleasingInputStreamSuite extends AnyFunSuite {
  test("a delegate close failure still releases the buffer exactly once") {
    val failure = new IOException("injected close failure")
    val closes = new AtomicInteger()
    val delegate = new ByteArrayInputStream(Array.emptyByteArray) {
      override def close(): Unit = {
        closes.incrementAndGet()
        throw failure
      }
    }
    val buffer = mock(classOf[ManagedBuffer])
    val blockId = ShuffleBlockId(1, 2, 3)
    val address = BlockManagerId("test", "localhost", 1)
    val result = RapidsShuffleBlockFetcherIterator.SuccessFetchResult(
      blockId, 0, address, 1, buffer, false)
    val stream = new RapidsBufferReleasingInputStream(delegate, null, result,
      blockId, 0, address, false, false, None, None)

    assert(intercept[IOException](stream.close()) eq failure)
    verify(buffer, times(1)).release()
    stream.close()
    assert(closes.get() == 1)
    verify(buffer, times(1)).release()
  }

  test("concurrent worker and task cleanup release the buffer only once") {
    val entered = new CountDownLatch(1)
    val unblock = new CountDownLatch(1)
    val closes = new AtomicInteger()
    val delegate = new ByteArrayInputStream(Array.emptyByteArray) {
      override def close(): Unit = {
        if (closes.incrementAndGet() == 1) {
          entered.countDown()
          assert(unblock.await(10, TimeUnit.SECONDS))
        }
        super.close()
      }
    }
    val buffer = mock(classOf[ManagedBuffer])
    val blockId = ShuffleBlockId(1, 2, 3)
    val address = BlockManagerId("test", "localhost", 1)
    val result = RapidsShuffleBlockFetcherIterator.SuccessFetchResult(
      blockId, 0, address, 1, buffer, false)
    val stream = new RapidsBufferReleasingInputStream(delegate, null, result,
      blockId, 0, address, false, false, None, None)
    val pool = Executors.newFixedThreadPool(2)
    try {
      val first = pool.submit(new Runnable {
        override def run(): Unit = stream.close()
      })
      assert(entered.await(10, TimeUnit.SECONDS))
      val second = pool.submit(new Runnable {
        override def run(): Unit = stream.close()
      })
      second.get(10, TimeUnit.SECONDS)
      unblock.countDown()
      first.get(10, TimeUnit.SECONDS)
      stream.close()
      assert(closes.get() == 1)
      verify(buffer, times(1)).release()
    } finally {
      unblock.countDown()
      pool.shutdownNow()
    }
  }
}
