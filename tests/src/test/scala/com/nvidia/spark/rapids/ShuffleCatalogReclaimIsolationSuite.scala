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

package com.nvidia.spark.rapids

import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{BaseDeviceMemoryBuffer, DeviceMemoryBuffer, MemoryBuffer}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.ShuffleReclaimOutcome.{DEFERRED, REMOVED}
import com.nvidia.spark.rapids.format.{BufferMeta, TableMeta}
import com.nvidia.spark.rapids.jni.GpuSplitAndRetryOOM
import com.nvidia.spark.rapids.shuffle.{BounceBuffer, BufferReceiveState, PendingTransferRequest,
  RapidsShuffleFetchHandler}
import com.nvidia.spark.rapids.spill.SpillableDeviceBufferHandle
import org.mockito.Mockito.{doAnswer, when}
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.shuffle.rapids.ShuffleOutputGoneException
import org.apache.spark.sql.rapids.{GpuShuffleRegistry, UcxReclaimEventBuilder, UcxSqlEndListener}
import org.apache.spark.storage.ShuffleBlockId

class ShuffleCatalogReclaimIsolationSuite
    extends AnyFunSuite with MockitoSugar with BeforeAndAfterEach {
  override def afterEach(): Unit = {
    UcxShuffleReclaim.clearPipelinedShuffles()
    GpuShuffleRegistry.shutdown()
    super.afterEach()
  }
  private def trackMock(catalog: ShuffleBufferCatalog, blockId: ShuffleBlockId,
      bytes: Long = 1024L): (ShuffleBufferId, SpillableDeviceBufferHandle, AtomicInteger) = {
    val (closes, handle) = (new AtomicInteger(0), mock[SpillableDeviceBufferHandle])
    when(handle.sizeInBytes).thenReturn(bytes)
    doAnswer(_ => { closes.incrementAndGet(); null }).when(handle).close()
    (catalog.registerCachedHandle(blockId)(_ => (handle, mock[TableMeta])), handle, closes)
  }

  test("stage mode registration isolates materialized and pipelined shuffle IDs") {
    val catalog = new ShuffleBufferCatalog(mapIdsCanRepeat = true)
    catalog.registerShuffle(1, 5L)
    catalog.registerPipelinedShuffle(2, 6L)
    assertResult((Some(ShuffleStageMode.Materialized), Some(ShuffleStageMode.Pipelined)))(
      (catalog.shuffleMode(1), catalog.shuffleMode(2)))
    assertThrows[IllegalStateException](catalog.registerPipelinedShuffle(1, 7L))
    assertThrows[IllegalStateException](catalog.registerShuffle(2, 7L))
    val pipedId = catalog.addDegenerateRapidsBuffer(ShuffleBlockId(2, 6L, 0), mock[TableMeta])
    assertThrows[IllegalStateException](catalog.commitMapOutput(2, 6L, Seq(pipedId), Array(10L)))
    assert(catalog.unregisterShuffle(2, ShuffleStageMode.Pipelined))
    assert(catalog.unregisterShuffle(1, ShuffleStageMode.Materialized))
    assertResult((0, 0, 0))(catalog.bookkeepingSizes)
  }

  test("concurrent materialized reclaim and unregister preserve active pipelined buffers") {
    val catalog = new ShuffleBufferCatalog()
    catalog.registerPipelinedShuffle(10, 10L)
    catalog.registerShuffle(20, 20L)
    catalog.registerShuffle(21, 21L)
    val (stayId, pipedStay, stayCloses) = trackMock(catalog, ShuffleBlockId(10, 1L, 0), 2048L)
    val (_, _, chunkCloses) = trackMock(catalog, ShuffleBlockId(10, 1L, 1), 1024L)
    val (_, _, reclaimCloses) = trackMock(catalog, ShuffleBlockId(20, 2L, 0), 4096L)
    val (_, _, unregCloses) = trackMock(catalog, ShuffleBlockId(21, 3L, 0), 512L)
    val (start, pool) = (new CountDownLatch(1), Executors.newFixedThreadPool(2))
    try {
      val f1 = pool.submit(() => {
        start.await(10, TimeUnit.SECONDS)
        assertResult(1)(catalog.removeBlock(ShuffleBlockId(10, 1L, 1)))
        catalog.getShuffleBufferHandle(stayId.tableId)
      })
      val f2 = pool.submit(() => {
        start.await(10, TimeUnit.SECONDS)
        (catalog.reclaimShuffle(20, 100L), catalog.reclaimShuffle(10, 100L),
          catalog.unregisterShuffle(10, ShuffleStageMode.Materialized),
          catalog.unregisterShuffle(21, ShuffleStageMode.Materialized))
      })
      start.countDown()
      assert(f1.get(10, TimeUnit.SECONDS).spillable eq pipedStay)
      val (r20, r10, wrongMode, ok21) = f2.get(10, TimeUnit.SECONDS)
      assertResult(((REMOVED, 1, 4096L), (DEFERRED, 0, 0L), false, true))(
        ((r20.outcome, r20.buffers, r20.bytes), (r10.outcome, r10.buffers, r10.bytes),
          wrongMode, ok21))
    } finally {
      pool.shutdownNow()
    }
    assertResult((0, 1, 1, 1))(
      (stayCloses.get, chunkCloses.get, reclaimCloses.get, unregCloses.get))
    assert(catalog.unregisterShuffle(10, ShuffleStageMode.Pipelined))
    assertResult((1, (0, 0, 0)))((stayCloses.get, catalog.bookkeepingSizes))
  }

  test("task retry map eviction and job cancellation isolate sibling maps and stages") {
    val catalog = new ShuffleBufferCatalog()
    catalog.registerPipelinedShuffle(10, 1L)
    catalog.registerShuffle(30, 2L)
    val (_, _, failed0Closes) = trackMock(catalog, ShuffleBlockId(10, 101L, 0))
    val (_, _, failed1Closes) = trackMock(catalog, ShuffleBlockId(10, 101L, 1))
    val (retryId, retry, retryCloses) = trackMock(catalog, ShuffleBlockId(10, 102L, 0))
    val (reusedId, reused, reusedCloses) = trackMock(catalog, ShuffleBlockId(30, 201L, 0))
    assertResult(2)(catalog.removeMapBlocks(10, 101L))
    assertResult((1, 1, 0, 0))(
      (failed0Closes.get, failed1Closes.get, retryCloses.get, reusedCloses.get))
    assert(catalog.getShuffleBufferHandle(retryId.tableId).spillable eq retry)
    assert(catalog.unregisterShuffle(10, ShuffleStageMode.Pipelined))
    assertThrows[ShuffleOutputGoneException](catalog.getShuffleBufferHandle(retryId.tableId))
    assertResult((1, 0))((retryCloses.get, reusedCloses.get))
    assert(catalog.getShuffleBufferHandle(reusedId.tableId).spillable eq reused)
    assert(catalog.unregisterShuffle(30, ShuffleStageMode.Materialized))
    assertResult((1, (0, 0, 0)))((reusedCloses.get, catalog.bookkeepingSizes))
  }

  test("UcxShuffleReclaim excludes pipelined shuffles from driver candidate and end sweeps") {
    import UcxReclaimEventBuilder._
    GpuShuffleRegistry.init()
    Seq(40, 41, 42).foreach(GpuShuffleRegistry.add)
    assert(UcxShuffleReclaim.registerPipelinedShuffle(41))
    val handed = new ArrayBuffer[(Long, Seq[Int], Long)]()
    val listener = new UcxSqlEndListener(UcxShuffleReclaim.isReclaimCandidate, (eid, sids, w) => {
      val kept = UcxShuffleReclaim.filterReclaimable(sids)
      if (kept.nonEmpty) handed += ((eid, kept, w))
    })
    listener.onExecutionStart(9L)
    Seq((1, 40), (2, 41), (3, 42)).foreach { case (st, sid) =>
      listener.onStageSubmitted(stageSubmitted(mapStage(st, sid), 9L))
    }
    listener.onTaskStart(taskStart(stageId = 1, taskId = 50L))
    UcxShuffleReclaim.registerPipelinedShuffle(42)
    listener.onExecutionEnd(9L)
    assertResult(Seq((9L, Seq(40), 50L)))(handed)
    assert(UcxShuffleReclaim.unregisterPipelinedShuffle(41))
    assert(!UcxShuffleReclaim.isPipelinedShuffle(41) && UcxShuffleReclaim.isReclaimCandidate(41))
  }

  test("BufferReceiveState balances task associations across partial cancellation and OOM") {
    def req(size: Long, taskId: Long): PendingTransferRequest = {
      val (m, bm, h) = (mock[TableMeta], mock[BufferMeta], mock[RapidsShuffleFetchHandler])
      when(bm.size()).thenReturn(size)
      when(m.bufferMeta()).thenReturn(bm)
      when(h.getTaskIds).thenReturn(Array(taskId))
      PendingTransferRequest(null, m, h)
    }
    def makeState(bounceBytes: Long, reqs: Seq[PendingTransferRequest], failSecond: Boolean) = {
      val (working, finished, closes) =
        (new ArrayBuffer[Long](), new ArrayBuffer[Long](), new ArrayBuffer[AtomicInteger]())
      val cleaner: MemoryBuffer.MemoryBufferCleaner = null
      val raw = new BaseDeviceMemoryBuffer(0L, bounceBytes, cleaner) {
        override def slice(o: Long, l: Long): MemoryBuffer = this
      }
      val bounce = new BounceBuffer(raw) { override def free(bb: BounceBuffer): Unit = () }
      val state = new BufferReceiveState(1L, bounce, reqs, () => (), stream = null) {
        override protected def allocateReceiveBuffer(size: Long): DeviceMemoryBuffer = {
          if (failSecond && closes.nonEmpty) throw new GpuSplitAndRetryOOM("oom")
          val (buf, c) = (mock[DeviceMemoryBuffer], new AtomicInteger(0))
          doAnswer(_ => { c.incrementAndGet(); null }).when(buf).close()
          closes += c
          buf
        }
        override protected def onShuffleTasksWorking(ids: Array[Long]): Unit = working ++= ids
        override protected def onShuffleTasksFinished(ids: Array[Long]): Unit = finished ++= ids
        override protected def copyBounceSlice(d: DeviceMemoryBuffer, dOff: Long,
            s: BaseDeviceMemoryBuffer, sOff: Long, l: Long): Unit = ()
      }
      (state, working, finished, closes)
    }
    val (partial, w1, f1, c1) = makeState(512L, Seq(req(1024L, 77L)), failSecond = false)
    withResource(partial) { brs =>
      brs.getBufferWhenReady(_ => (), 512L)
      assert(brs.consumeWindow().isEmpty && (w1.toSeq, f1.toSeq) == ((Seq(77L), Seq(77L))))
    }
    assertResult(Seq(1))(c1.map(_.get).toSeq)
    val (oomState, w2, f2, c2) = makeState(1024L, Seq(req(256L, 88L), req(256L, 89L)), true)
    withResource(oomState) { brs =>
      brs.getBufferWhenReady(_ => (), 512L)
      assertThrows[GpuSplitAndRetryOOM](brs.consumeWindow().map(_.contigBuffer).safeClose())
    }
    assertResult((Seq(88L, 89L), Seq(88L, 89L), Seq(1)))((w2.toSeq, f2.toSeq, c2.map(_.get).toSeq))
  }
}
