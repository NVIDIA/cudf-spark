/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

import java.util.concurrent.{Callable, Future, TimeUnit}

import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion
import com.nvidia.spark.rapids.io.async.{ThrottlingExecutor, TrafficController}

import org.apache.spark.TaskContext
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch


/**
 * Similar as GpuShuffleCoalesceIterator, but pulling in host batches asynchronously, to
 * overlap the host batch reading and the downstream GPU operations.
 *
 * @note this iterator is not thread safe.
 */
class GpuShuffleAsyncCoalesceIterator(iter: Iterator[CoalescedHostResult],
    dataTypes: Array[DataType],
    targetBatchSize: Long,
    outputBatchesMetric: GpuMetric = NoopMetric,
    outputRowsMetric: GpuMetric = NoopMetric,
    asyncReadTimeMetric: GpuMetric = NoopMetric,
    opTimeMetric: GpuMetric = NoopMetric,
    readThrottlingMetric: GpuMetric = NoopMetric,
) extends Iterator[ColumnarBatch] with AutoCloseable {

  // Don't install the callback if in a unit test
  Option(TaskContext.get()).foreach { tc =>
    onTaskCompletion(tc)(close())
  }

  private val lock = new Object
  private var closed = false
  private var exhausted = false
  private var prefetched: Option[CoalescedHostResult] = None
  private var readFutureOpt: Option[Future[Boolean]] = None

  val executor =
    new ThrottlingExecutor(
      TrampolineUtil.newDaemonCachedThreadPool(
        "async shuffle read thread for " + Thread.currentThread().getName, 1, 1),
      TrafficController.getReadInstance,
      stat => {
        readThrottlingMetric.add(stat.accumulatedThrottleTimeNs)
      }
    )

  override def close(): Unit = {
    lock.synchronized { closed = true; exhausted = true; readFutureOpt = None }
    Seq[AutoCloseable](
      () => executor.shutdownNow(10, TimeUnit.SECONDS),
      () => lock.synchronized { val r = prefetched; prefetched = None; r }.foreach(_.close()),
      () => iter match { case ac: AutoCloseable => ac.close(); case _ => }
    ).safeClose()
  }

  private lazy val readCallable = new Callable[Boolean]() {
    // The actual async read, including the host batches read and concatenation in
    // "HostCoalesceIteratorBase.next()".
    override def call(): Boolean = NvtxRegistry.ASYNC_SHUFFLE_READ {
      !lock.synchronized(closed) && iter.hasNext && {
        val res = iter.next()
        lock.synchronized {
          if (closed) { res.close(); false } else { prefetched = Some(res); true }
        }
      }
    }
  }

  override def hasNext: Boolean = GpuMetric.ns(asyncReadTimeMetric, opTimeMetric) {
    !lock.synchronized(closed) && !exhausted && {
      val hasMore = readFutureOpt match {
        case Some(readFuture) =>
          val ok = readFuture.get()
          readFutureOpt = None
          ok
        case None =>
          // Initial check before any async read has been scheduled, or already prefetched.
          lock.synchronized(prefetched.isDefined) || iter.hasNext
      }
      if (!hasMore) exhausted = true
      hasMore
    }
  }

  override def next(): ColumnarBatch = {
    if (!hasNext) {
      throw new NoSuchElementException("No more batches")
    }
    NvtxRegistry.ASYNC_SHUFFLE_READ {
      val hostConcatedRet = GpuMetric.ns(asyncReadTimeMetric, opTimeMetric) {
        lock.synchronized { val r = prefetched; prefetched = None; r }
          .getOrElse { // The first batch, just read it directly
            iter.next()
          }
      }
      val gpuCB = withResource(hostConcatedRet) { _ =>
        // We acquire the GPU regardless of whether the concatenated batch is an empty batch
        // or not, because the downstream tasks expect the `GpuShuffleCoalesceIterator`
        // to acquire the semaphore and may generate GPU data from batches that are empty.
        GpuSemaphore.acquireIfNecessary(TaskContext.get())
        opTimeMetric.ns(hostConcatedRet.toGpuBatch(dataTypes))
      }
      closeOnExcept(gpuCB) { _ =>
        opTimeMetric.ns {
          // Check iter.hasNext on the worker so a blocking header cannot hold the GPU permit.
          readFutureOpt = Some(executor.submit(
            readCallable,
            // Covers read + concat when capped; inner prefetch overlaps when unlimited.
            targetBatchSize
          ))
          outputBatchesMetric += 1
          outputRowsMetric += gpuCB.numRows()
          gpuCB
        }
      }
    }
  }

}
