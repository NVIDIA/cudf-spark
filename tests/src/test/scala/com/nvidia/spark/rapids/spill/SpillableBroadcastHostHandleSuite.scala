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

package com.nvidia.spark.rapids.spill

import java.util.concurrent.{Callable, Executors, TimeUnit}

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}

class SpillableBroadcastHostHandleSuite extends SpillUnitTestBase {

  /** A copy of `len` bytes holding the pattern `writePattern` writes. */
  private def patternCopy(len: Long): SpillableBroadcastHostHandle =
    closeOnExcept(HostMemoryBuffer.allocate(len)) { hmb =>
      writePattern(hmb)
      SpillableBroadcastHostHandle(hmb)
    }

  /** Write `copy` to a stream that checks the pattern, and return the bytes written. */
  private def bytesWritten(copy: SpillableBroadcastHostHandle): Long = {
    val checked = new PatternCheckingStream
    copy.writeTo(checked)
    checked.count
  }

  test("writeTo copies a copy over 2 GiB from host memory and from disk") {
    // Past Integer.MAX_VALUE bytes, a copy count that is an Int no longer fits
    val len = (1L << 31) + 1
    withResource(patternCopy(len)) { copy =>
      assertResult(len)(bytesWritten(copy))
      assertResult(len)(SpillFramework.stores.hostStore.spill(len))
      assertResult(1)(SpillFramework.stores.diskStore.numHandles)
      assertResult(len)(bytesWritten(copy))
    }
  }

  for {
    compressionEnabled <- Seq(false, true)
    encryptionEnabled <- Seq(false, true)
  } {
    test("writeTo copies from host memory and from disk with " +
        s"compression=$compressionEnabled encryption=$encryptionEnabled") {
      withDiskStore(spillConf(compressionEnabled, encryptionEnabled)) { diskStore =>
        val len = 3L << 20
        withResource(patternCopy(len)) { copy =>
          assertResult(len)(bytesWritten(copy))
          assertResult(len)(SpillFramework.stores.hostStore.spill(len))
          assertResult(1)(diskStore.numHandles)
          assertResult(len)(bytesWritten(copy))
        }
      }
    }
  }

  test("a copy does not spill while writeTo copies it") {
    val len = 3L << 20
    withResource(patternCopy(len)) { copy =>
      val written = new PatternCheckingStream
      // Pauses at its first write, with the whole buffer still to copy
      val pausing = new PausingStream(written)
      pausing.pauseNextWrite.set(true)
      val pool = Executors.newSingleThreadExecutor()
      try {
        val writer = pool.submit(new Callable[Unit] {
          override def call(): Unit = copy.writeTo(pausing)
        })
        assert(pausing.writing.await(30, TimeUnit.SECONDS))
        assertResult(0)(SpillFramework.stores.hostStore.spill(len))
        pausing.mayWrite.countDown()
        writer.get(30, TimeUnit.SECONDS)
        assertResult(len)(written.count)
        assertResult(len)(SpillFramework.stores.hostStore.spill(len))
      } finally {
        pausing.mayWrite.countDown()
        pool.shutdownNow()
        assert(pool.awaitTermination(30, TimeUnit.SECONDS))
      }
    }
  }
}
