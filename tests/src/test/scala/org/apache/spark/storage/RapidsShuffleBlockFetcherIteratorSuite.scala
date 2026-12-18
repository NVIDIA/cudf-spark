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

package org.apache.spark.storage

import java.io.{ByteArrayInputStream, EOFException, InputStream}

import scala.collection.mutable.ArrayBuffer

import org.mockito.ArgumentMatchers.{any, anyInt, anyString}
import org.mockito.Mockito.{doAnswer, mock, times, verify, when}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{MapOutputTracker, TaskContext}
import org.apache.spark.network.buffer.ManagedBuffer
import org.apache.spark.network.shuffle.{BlockFetchingListener, BlockStoreClient, DownloadFileManager}
import org.apache.spark.shuffle.FetchFailedException

class RapidsShuffleBlockFetcherIteratorSuite extends AnyFunSuite {
  test("corrupt batch header retries then releases buffers and registers fetch failure") {
    val context = TaskContext.empty()
    val previousContext = TaskContext.get()
    TaskContext.setTaskContext(context)
    val local = BlockManagerId("local", "local-host", 1234)
    val remote = BlockManagerId("remote", "remote-host", 1234)
    val block = ShuffleBlockBatchId(1, 2L, 3, 5)
    val manager = mock(classOf[BlockManager])
    when(manager.blockManagerId).thenReturn(local)
    when(manager.hostLocalDirManager).thenReturn(None)
    val client = mock(classOf[BlockStoreClient])
    val buffers = new ArrayBuffer[ManagedBuffer]
    var streamCloses = 0
    doAnswer { invocation =>
      val listener = invocation.getArgument[BlockFetchingListener](4)
      val buffer = mock(classOf[ManagedBuffer])
      when(buffer.size()).thenReturn(1L)
      when(buffer.retain()).thenReturn(buffer)
      when(buffer.createInputStream()).thenAnswer { _ =>
        new ByteArrayInputStream(Array[Byte](0x28)) {
          override def close(): Unit = {
            streamCloses += 1
            super.close()
          }
        }
      }
      buffers += buffer
      listener.onBlockFetchSuccess(block.toString, buffer)
      null
    }.when(client).fetchBlocks(anyString(), anyInt(), anyString(),
      any[Array[String]](), any[BlockFetchingListener](), any[DownloadFileManager]())

    var fetcher: RapidsShuffleBlockFetcherIterator = null
    try {
      fetcher = new RapidsShuffleBlockFetcherIterator(context, client, manager,
        mock(classOf[MapOutputTracker]), Iterator(remote -> Seq((block: BlockId, 1L, 7))),
        (_, in: InputStream) => {
          // Header inspection fails before a BufferReleasingInputStream can own this buffer.
          assert(in.read() == 0x28)
          assert(in.read() == -1)
          throw new EOFException("truncated zstd header")
        }, maxBytesInFlight = 1024L, maxReqsInFlight = 1,
        maxBlocksInFlightPerAddress = 1, maxReqSizeShuffleToMem = 1024L,
        maxAttemptsOnNettyOOM = 0, detectCorrupt = true, detectCorruptUseExtraMemory = false,
        checksumEnabled = true, checksumAlgorithm = "ADLER32",
        shuffleMetrics = context.taskMetrics.createTempShuffleReadMetrics(), doBatchFetch = true)
      val failure = intercept[FetchFailedException](fetcher.next())
      assert(failure.getCause.isInstanceOf[EOFException])
      assert(failure.getMessage.contains("diagnosis is skipped"))
      assert(context.fetchFailed.isDefined)
      assert(buffers.size == 2)
      buffers.foreach(buffer => verify(buffer, times(1)).release())
      assert(streamCloses == 2)
      fetcher.cleanup()
      buffers.foreach(buffer => verify(buffer, times(1)).release())
    } finally {
      if (fetcher != null) fetcher.cleanup()
      TaskContext.setTaskContext(previousContext)
    }
  }
}
