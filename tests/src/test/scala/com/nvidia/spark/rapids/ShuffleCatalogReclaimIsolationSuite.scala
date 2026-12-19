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

import java.util.concurrent.{CompletableFuture, CyclicBarrier, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.DeviceMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.ShuffleReclaimOutcome.{DEFERRED, REMOVED}
import com.nvidia.spark.rapids.format.{BufferMeta, TableMeta}
import com.nvidia.spark.rapids.jni.GpuSplitAndRetryOOM
import com.nvidia.spark.rapids.shuffle.{BounceBuffer, BufferReceiveState, PendingTransferRequest,
  RapidsShuffleFetchHandler}
import com.nvidia.spark.rapids.spill.SpillableDeviceBufferHandle
import org.mockito.Mockito.{doAnswer, verify, when}
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.shuffle.rapids.ShuffleOutputGoneException
import org.apache.spark.sql.rapids.{GpuShuffleRegistry, UcxReclaimEventBuilder, UcxSqlEndListener}
import org.apache.spark.storage.ShuffleBlockId

class ShuffleCatalogReclaimIsolationSuite
    extends AnyFunSuite with MockitoSugar with BeforeAndAfterEach {
  override def afterEach(): Unit = {
    GpuShuffleRegistry.shutdown()
    super.afterEach()
  }
  private def trackMock(catalog: ShuffleBufferCatalog, blockId: ShuffleBlockId,
      onClose: () => Unit = () => ()) = {
    val (closes, handle) = (new AtomicInteger(0), mock[SpillableDeviceBufferHandle])
    when(handle.sizeInBytes).thenReturn(1024L)
    doAnswer(_ => { closes.incrementAndGet(); onClose(); null }).when(handle).close()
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
    val meta = mock[TableMeta]
    when(meta.rowCount()).thenReturn(7L)
    val pending = catalog.addDegenerateRapidsBuffer(ShuffleBlockId(1, 5L, 0), meta)
    assertThrows[ShuffleOutputGoneException](catalog.blockIdToMetas(pending.blockId))
    val pipedId = catalog.addDegenerateRapidsBuffer(ShuffleBlockId(2, 6L, 0), meta)
    assertResult(Seq(meta))(catalog.blockIdToMetas(pipedId.blockId))
    withResource(catalog.getColumnarBatchIterator(pipedId.blockId, Array.empty).next()) {
      batch => assertResult(7)(batch.numRows())
    }
    assertThrows[IllegalStateException](catalog.commitMapOutput(2, 6L, Seq(pipedId), Array(10L)))
    assert(catalog.unregisterShuffle(2, ShuffleStageMode.Pipelined))
    assert(catalog.unregisterShuffle(1, ShuffleStageMode.Materialized))
    assertResult((0, 0, 0))(catalog.bookkeepingSizes)
  }

  test("block removal during an add rolls back the late handle, not a replacement block") {
    val catalog = new ShuffleBufferCatalog()
    catalog.registerPipelinedShuffle(1)
    val block = ShuffleBlockId(1, 2L, 0)
    val late = mock[SpillableDeviceBufferHandle]
    val replacement = mock[TableMeta]
    assertThrows[IllegalStateException] {
      catalog.registerCachedHandle(block) { _ =>
        catalog.removeBlock(block)
        catalog.addDegenerateRapidsBuffer(block, replacement)
        (late, mock[TableMeta])
      }
    }
    verify(late).close()
    assertResult(Seq(replacement))(catalog.blockIdToMetas(block))
    catalog.unregisterShuffle(1)
    assertResult((0, 0, 0))(catalog.bookkeepingSizes)
  }

  test("map cleanup never detaches a replacement registered during the first close") {
    Seq(ShuffleStageMode.Materialized, ShuffleStageMode.Pipelined).foreach { mode =>
      val catalog = new ShuffleBufferCatalog(mapIdsCanRepeat = true)
      catalog.registerPipelinedShuffle(1, 1L)
      val blocks = Seq(0, 1).map(ShuffleBlockId(1, 1L, _))
      var replaced = false
      val kept = new ArrayBuffer[(ShuffleBufferId, SpillableDeviceBufferHandle, AtomicInteger)]()
      val old = blocks.map(b => trackMock(catalog, b, () => if (!replaced) {
        replaced = true
        assert(catalog.unregisterShuffle(1, ShuffleStageMode.Pipelined))
        catalog.registerShuffle(1, 2L, mode)
        blocks.foreach(id => kept += trackMock(catalog, id))
      }))
      assertResult(2)(catalog.removeMapBlocks(1, 1L))
      assert(old.forall(_._3.get == 1) && kept.size == 2)
      kept.foreach { case (id, handle, closes) =>
        assert(closes.get == 0 && (catalog.getShuffleBufferHandle(id.tableId).spillable eq handle))
      }
      assert(catalog.unregisterShuffle(1, mode) && kept.forall(_._3.get == 1))
      assertResult((0, 0, 0))(catalog.bookkeepingSizes)
    }
  }

  test("map cleanup attempts every close even when both throw") {
    val catalog = new ShuffleBufferCatalog()
    catalog.registerPipelinedShuffle(1)
    val old = Seq(0, 1).map(r => trackMock(catalog, ShuffleBlockId(1, 1L, r),
      () => throw new IllegalStateException(s"close $r")))
    val failure = intercept[IllegalStateException](catalog.removeMapBlocks(1, 1L))
    assert(failure.getSuppressed.length == 1 && old.forall(_._3.get == 1))
    assertResult((0, 0, 0))(catalog.bookkeepingSizes)
  }

  test("concurrent reclaim, chunk eviction and map retry isolate sibling maps and stages") {
    val catalog = new ShuffleBufferCatalog()
    catalog.registerPipelinedShuffle(10, 1L)
    catalog.registerShuffle(20, 2L)
    catalog.registerShuffle(21, 3L)
    catalog.registerShuffle(30, 2L)
    val (_, _, reclaimed) = trackMock(catalog, ShuffleBlockId(20, 2L, 0))
    val (_, _, unregistered) = trackMock(catalog, ShuffleBlockId(21, 3L, 0))
    val (chunk, _, consumed) = trackMock(catalog, ShuffleBlockId(10, 102L, 1))
    val (_, _, failed0Closes) = trackMock(catalog, ShuffleBlockId(10, 101L, 0))
    val (_, _, failed1Closes) = trackMock(catalog, ShuffleBlockId(10, 101L, 1))
    val (retryId, retry, retryCloses) = trackMock(catalog, ShuffleBlockId(10, 102L, 0))
    val (reusedId, reused, reusedCloses) = trackMock(catalog, ShuffleBlockId(30, 201L, 0))
    val start = new CyclicBarrier(2)
    val cleanup = CompletableFuture.runAsync(() => {
      start.await(10, TimeUnit.SECONDS)
      val r = catalog.reclaimShuffle(20, 100L)
      assertResult((REMOVED, 1, 1024L))((r.outcome, r.buffers, r.bytes))
      assertResult(DEFERRED)(catalog.reclaimShuffle(10, 100L).outcome)
      assert(!catalog.unregisterShuffle(10, ShuffleStageMode.Materialized))
      assert(catalog.unregisterShuffle(21, ShuffleStageMode.Materialized))
    })
    start.await(10, TimeUnit.SECONDS)
    assertResult(1)(catalog.removeBlock(chunk.blockId))
    assertResult(2)(catalog.removeMapBlocks(10, 101L))
    cleanup.get(10, TimeUnit.SECONDS)
    assertResult((1, 1, 1))((reclaimed.get, unregistered.get, consumed.get))
    assertResult((1, 1, 0, 0))(
      (failed0Closes.get, failed1Closes.get, retryCloses.get, reusedCloses.get))
    assert(catalog.getShuffleBufferHandle(retryId.tableId).spillable eq retry)
    val reader = catalog.getColumnarBatchIterator(retryId.blockId, Array.empty)
    doAnswer(_ => {
      assert(catalog.unregisterShuffle(10, ShuffleStageMode.Pipelined))
      throw new IllegalStateException("cancelled during materialization")
    }).when(retry).materialize()
    assertThrows[ShuffleOutputGoneException](withResource(reader.next())(_ => ()))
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
    assert(GpuShuffleRegistry.registerPipelinedShuffle(41))
    assert(!UcxShuffleReclaim.isReclaimCandidate(41))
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
    GpuShuffleRegistry.registerPipelinedShuffle(42)
    listener.onExecutionEnd(9L)
    assertResult(Seq((9L, Seq(40), 50L)))(handed)
    assert(GpuShuffleRegistry.unregisterPipelinedShuffle(41))
    assert(UcxShuffleReclaim.isReclaimCandidate(41))
    GpuShuffleRegistry.remove(42)
    assert(GpuShuffleRegistry.isPipelinedShuffle(42))
    GpuShuffleRegistry.shutdown()
    assert(!GpuShuffleRegistry.isPipelinedShuffle(42))
    GpuShuffleRegistry.init()
    GpuShuffleRegistry.add(42)
    assert(UcxShuffleReclaim.isReclaimCandidate(42))
  }

  test("BufferReceiveState balances partial cancellation, finish failures and OOM") {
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
      val raw = mock[DeviceMemoryBuffer]
      when(raw.getLength).thenReturn(bounceBytes)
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
        override protected def onShuffleTasksFinished(ids: Array[Long]): Unit = {
          finished ++= ids
          if (ids.head == 88L) throw new IllegalStateException("finish")
        }
      }
      (state, working, finished, closes)
    }
    val (partial, w1, f1, c1) = makeState(512L, Seq(req(1024L, 77L)), failSecond = false)
    withResource(partial) { brs =>
      brs.getBufferWhenReady(_ => (), 512L)
      assert(brs.consumeWindow().isEmpty && (w1.toSeq, f1.toSeq) == ((Seq(77L), Seq(77L))))
    }
    assertResult(Seq(1))(c1.map(_.get).toSeq)
    Seq(false, true).foreach { oom =>
      val ids = Seq(88L, 89L)
      val (state, started, finished, closes) = makeState(1024L, ids.map(req(256L, _)), oom)
      withResource(state) { brs =>
        brs.getBufferWhenReady(_ => (), 512L)
        def consume(): Unit = brs.consumeWindow().map(_.contigBuffer).safeClose()
        if (oom) {
          val error = intercept[GpuSplitAndRetryOOM](consume())
          assertResult(Seq("finish"))(error.getSuppressed.map(_.getMessage).toSeq)
        } else {
          assertResult("finish")(intercept[IllegalStateException](consume()).getMessage)
        }
      }
      assert(started.toSeq == ids && finished.toSeq == ids)
      assertResult(if (oom) Seq(1) else Seq(1, 1))(closes.map(_.get).toSeq)
    }
  }
}
