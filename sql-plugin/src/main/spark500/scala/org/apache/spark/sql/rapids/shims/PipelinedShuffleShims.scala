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

/*** spark-rapids-shim-json-lines
{"spark":["500"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.shims

import com.google.common.util.concurrent.Uninterruptibles
import com.nvidia.spark.rapids.{GpuSemaphore, SparkPlanMeta}
import com.nvidia.spark.rapids.Arm.withResource

import org.apache.spark.{Partition, PipelinedShuffleDependency, ShuffleDependency, SparkEnv, TaskContext}
import org.apache.spark.rdd.ShuffleReducePartitionMapping
import org.apache.spark.shuffle.ShuffleReader
import org.apache.spark.shuffle.local.pipelined.PipelinedChannelShuffleManager
import org.apache.spark.sql.catalyst.plans.physical.RangePartitioning
import org.apache.spark.sql.execution.{CoalescedPartitionSpec, ShufflePartitionSpec}
import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec
import org.apache.spark.sql.execution.metric.SQLShuffleReadMetricsReporter
import org.apache.spark.sql.rapids.execution.ShuffledBatchRDDPartition
import org.apache.spark.sql.vectorized.ColumnarBatch

trait PipelinedShuffleRddMixin extends ShuffleReducePartitionMapping {
  protected def pipelinedPartitionSpecs: Array[ShufflePartitionSpec]

  override def reducePartitionIndex(partitionIndex: Int): Option[Int] = {
    pipelinedPartitionSpecs.lift(partitionIndex).flatMap(PipelinedShuffleShims.reducer)
  }
}

object PipelinedShuffleShims {
  def tagPipelinedShuffleForGpu(
      meta: SparkPlanMeta[ShuffleExchangeExec],
      shuffle: ShuffleExchangeExec): Unit = {
    // AQE may already have marked a local exchange. Keep normal GPU conversion (blocking
    // shuffle): a GPU join waiting on a CPU channel can starve its producers of GPU permits.
    if (shuffle.pipelined && !SparkEnv.get.pipelinedShuffleManager
        .isInstanceOf[PipelinedChannelShuffleManager]) {
      val reason = if (shuffle.outputPartitioning.isInstanceOf[RangePartitioning]) {
        "pipelined range shuffle is not supported on GPU"
      } else {
        "pipelined shuffle SQL exchange is not yet enabled on GPU"
      }
      meta.willNotWorkOnGpu(reason)
    }
  }

  def isPipelinedDependency(dependency: ShuffleDependency[_, _, _]): Boolean =
    dependency.isInstanceOf[PipelinedShuffleDependency[_, _, _]]

  private[shims] def reducer(spec: ShufflePartitionSpec): Option[Int] = spec match {
    case CoalescedPartitionSpec(start, end, _) if start >= 0 && end > start && end == start + 1 =>
      Some(start)
    case _ => None
  }

  def getReaderAndPartSize(
      split: Partition,
      context: TaskContext,
      dependency: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch],
      sqlMetricsReporter: SQLShuffleReadMetricsReporter):
      (ShuffleReader[Nothing, Nothing], Long) = {
    val spec = split.asInstanceOf[ShuffledBatchRDDPartition].spec
    // StreamingShuffleManager ignores map ranges. Accepting a split would duplicate rows.
    val start = reducer(spec).filter(_ < dependency.partitioner.numPartitions).getOrElse {
      throw new IllegalArgumentException(
        s"Pipelined shuffle ${dependency.shuffleId} requires one reducer and all maps, got $spec")
    }
    val reader = SparkEnv.get.shuffleManagerFor(dependency).getReader[Nothing, Nothing](
      dependency.shuffleHandle, start, start + 1, context, sqlMetricsReporter)
    // PARTITION_SIZE measures materialized map output bytes. Live streams have no such blocks.
    (reader, 0L)
  }

  def wrapReaderBatchIterator(
      dependency: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch],
      context: TaskContext,
      iter: Iterator[ColumnarBatch]): Iterator[ColumnarBatch] = {
    if (isPipelinedDependency(dependency)) new PipelinedBatches(context, iter) else iter
  }

  // Spark's hasNext can block, and its message queue doesn't include rows buffered in the
  // current frame. Hand off one host batch at a time so only an actual wait yields the GPU.
  private class PipelinedBatches(context: TaskContext, input: Iterator[ColumnarBatch])
    extends Iterator[ColumnarBatch] {
    private val taskThread = Thread.currentThread()
    private var pendingBatch: ColumnarBatch = _
    @volatile private var finished = false
    private var failure: Throwable = _
    private val producer = new Thread(() => produce(), "pipelined shuffle reader")
    producer.setDaemon(true)
    producer.start()
    context.addTaskPreCompletionListener { _ =>
      // Stop before Spark frees the reader's current frame, even if a read ate the interrupt.
      finished = true
      producer.interrupt()
      Uninterruptibles.joinUninterruptibly(producer)
      synchronized {
        if (pendingBatch != null) withResource(pendingBatch)(_ => ())
        pendingBatch = null
      }
    }

    private def produce(): Unit = {
      try {
        while (!finished && input.hasNext) {
          val batch = input.next()
          synchronized {
            pendingBatch = batch
            notifyAll()
            while (pendingBatch != null && !finished) wait()
          }
        }
      } catch {
        case t: Throwable => synchronized { failure = t }
      } finally {
        synchronized {
          finished = true
          notifyAll()
        }
      }
    }

    override def hasNext: Boolean = synchronized {
      if (pendingBatch == null && !finished) {
        if ((Thread.currentThread() eq taskThread) && (TaskContext.get() eq context)) {
          GpuSemaphore.releaseIfNecessary(context)
        }
        while (pendingBatch == null && !finished) wait()
      }
      if (failure != null) throw failure
      pendingBatch != null
    }

    override def next(): ColumnarBatch = synchronized {
      if (!hasNext) throw new NoSuchElementException("End of pipelined shuffle")
      val batch = pendingBatch
      pendingBatch = null
      notifyAll()
      batch
    }
  }
}
