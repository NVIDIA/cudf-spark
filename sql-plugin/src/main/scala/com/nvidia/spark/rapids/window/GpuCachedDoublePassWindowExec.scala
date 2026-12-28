/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids.window

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf
import ai.rapids.cudf.Scalar
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource, withResourceIfAllowed}
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.{splitSpillableInHalfByRows, withRestoreOnRetry, withRetry}
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.expressions.{Expression, NamedExpression, SortOrder}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.rapids.aggregate.GpuAggregateExpression
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * An iterator that can do aggregations on window queries that need a small amount of
 * information from all of the batches to update the result in a second pass. It does this by
 * having the aggregations be instances of GpuUnboundToUnboundWindowWithFixer
 * which can fix up the window output for unbounded to unbounded windows.
 * Because of this there is no requirement about how the input data is batched, but it  must
 * be sorted by both partitioning and ordering.
 */
class GpuCachedDoublePassWindowIterator(
    input: Iterator[ColumnarBatch],
    override val boundWindowOps: Seq[GpuExpression],
    override val boundPartitionSpec: Seq[GpuExpression],
    override val boundOrderSpec: Seq[SortOrder],
    val outputTypes: Array[DataType],
    numOutputBatches: GpuMetric,
    numOutputRows: GpuMetric,
    opTime: GpuMetric) extends Iterator[ColumnarBatch] with BasicWindowCalc {
  import GpuBatchedWindowIteratorUtils._

  override def isRunningBatched: Boolean = true

  // Each successful piece has a batch to cache and, if it crossed a partition boundary,
  // the new partition key. Only publish these once the attempt has succeeded.
  private type FirstPassResult = (SpillableColumnarBatch, Option[Array[Scalar]])
  private var firstPassIter: Option[Iterator[FirstPassResult] with AutoCloseable] = None
  private var postProcessedIter: Option[Iterator[ColumnarBatch] with AutoCloseable] = None
  private var readyForPostProcessing = mutable.Queue[SpillableColumnarBatch]()
  private var firstPassProcessed = mutable.Queue[SpillableColumnarBatch]()
  // This should only ever be cached in between calls to `hasNext` and `next`.
  // This is just to let us filter out empty batches.
  private var waitingForFirstPass: Option[ColumnarBatch] = None
  private var lastPartsCaching: Array[Scalar] = Array.empty
  private var lastPartsProcessing: Array[Scalar] = Array.empty
  private var isClosed: Boolean = false

  onTaskCompletion(close())

  private def saveLastPartsCaching(newLastParts: Array[Scalar]): Unit = {
    lastPartsCaching.foreach(_.close())
    lastPartsCaching = newLastParts
  }

  def close(): Unit = {
    if (!isClosed) {
      isClosed = true

      fixerIndexMap.values.foreach(_.close())

      saveLastPartsCaching(Array.empty)

      lastPartsProcessing.foreach(_.close())
      lastPartsProcessing = Array.empty

      firstPassProcessed.foreach(_.close())
      firstPassProcessed = mutable.Queue[SpillableColumnarBatch]()

      readyForPostProcessing.foreach(_.close())
      readyForPostProcessing = mutable.Queue[SpillableColumnarBatch]()

      waitingForFirstPass.foreach(_.close())
      waitingForFirstPass = None

      firstPassIter.foreach(_.close())
      firstPassIter = None
      postProcessedIter.foreach(_.close())
      postProcessedIter = None
    }
  }

  private lazy val fixerIndexMap: Map[Int, FixerPair] =
    boundWindowOps.zipWithIndex.flatMap {
      case (GpuAlias(GpuWindowExpression(func, _), _), index) =>
        func match {
          case f: GpuUnboundToUnboundWindowWithFixer =>
            Some((index, new FixerPair(f)))
          case GpuAggregateExpression(f: GpuUnboundToUnboundWindowWithFixer, _, _, _, _) =>
            Some((index, new FixerPair(f)))
          case _ => None
        }
      case _ => None
    }.toMap

  private lazy val fixers = fixerIndexMap.values.toVector

  // Do any post processing fixup for the batch before it is sent out the door
  private def postProcess(cb: ColumnarBatch, key: Array[Scalar]): ColumnarBatch = {
    val computedWindows = GpuColumnVector.extractBases(cb)
    withResource(GpuProjectExec.project(cb, boundPartitionSpec)) { parts =>
      val partColumns = GpuColumnVector.extractBases(parts)
      withResourceIfAllowed(arePartsEqual(key, partColumns)) { samePartitionMask =>
        withResource(ArrayBuffer[cudf.ColumnVector]()) { newColumns =>
          boundWindowOps.indices.foreach { idx =>
            val column = computedWindows(idx)
            fixerIndexMap.get(idx) match {
              case Some(fixer) =>
                closeOnExcept(fixer.fixUp(samePartitionMask, column)) { finalOutput =>
                  newColumns += finalOutput
                }
              case None =>
                newColumns += column.incRefCount()
            }
          }
          makeBatch(newColumns.toSeq)
        }
      }
    }
  }

  def makeBatch(columns: Seq[cudf.ColumnVector]): ColumnarBatch = {
    withResource(new cudf.Table(columns: _*)) { table =>
      GpuColumnVector.from(table, outputTypes)
    }
  }

  private def publishPartition(nextKey: Array[Scalar]): Unit = {
    closeOnExcept(nextKey) { _ =>
      // Swapping before the previous output queue drains would drop rows.
      assert(readyForPostProcessing.isEmpty)
      val nextQueue = mutable.Queue[SpillableColumnarBatch]()
      lastPartsProcessing.foreach(_.close())
      lastPartsProcessing = lastPartsCaching
      lastPartsCaching = nextKey
      readyForPostProcessing = firstPassProcessed
      firstPassProcessed = nextQueue
    }
  }

  // The last batch was already processed so everything in processed needs to be moved to
  // readyForPostProcessing
  def lastBatch(): Unit = {
    fixers.foreach(_.swap())
    publishPartition(Array.empty)
  }

  private def cacheInFixers(computedWindows: Array[cudf.ColumnVector], rowIndex: Int): Unit =
    fixerIndexMap.foreach {
      case (columnIndex, fixer) =>
        val column = computedWindows(columnIndex)
        withResource(column.getScalarElement(rowIndex)) { scalar =>
          fixer.updateState(scalar)
        }
    }

  private def computeFirstPass(basic: Array[cudf.ColumnVector],
      parts: ColumnarBatch): FirstPassResult = {
    val partColumns = GpuColumnVector.extractBases(parts)
    val last = parts.numRows() - 1
    val firstLastEqual = areRowPartsEqual(lastPartsCaching, partColumns, Seq(0, last))
    val firstEqual = firstLastEqual(0)
    val lastEqual = firstLastEqual(1)

    fixers.foreach(_.checkpoint())
    withRestoreOnRetry(fixers) {
      if (firstEqual) {
        // The first partition continues the one we were collecting.
        cacheInFixers(basic, 0)
      }
      if (!lastEqual) {
        // Finish the previous partition and start collecting the new one. The queue and
        // partition keys are still untouched, so a retry only needs to restore the fixers.
        fixers.foreach(_.swap())
        cacheInFixers(basic, last)
      }

      val output = if (firstEqual && !lastEqual) {
        // Fix the leading partition now. The trailing partition may need fixing again later.
        withResource(makeBatch(basic)) { batch =>
          postProcess(batch, lastPartsCaching)
        }
      } else {
        makeBatch(basic)
      }
      val cached = closeOnExcept(output) { _ =>
        SpillableColumnarBatch(output, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
      }
      closeOnExcept(cached) { _ =>
        val nextKey = if (lastEqual) None else Some(getScalarRow(last, partColumns))
        (cached, nextKey)
      }
    }
  }

  // Start the first pass for a batch. The result of the (possibly split) computation is
  // consumed one piece at a time by firstPassProcessNext() because every piece has to
  // update the fixer state, and possibly swap the queues, in order.
  // This method takes ownership of cb
  private[rapids] def firstPassStart(cb: ColumnarBatch): Unit = {
    closeOnExcept(cb) { _ =>
      // Starting a new batch while pieces of the previous one are pending would drop them
      assert(!firstPassHasPending, "first pass started with pending pieces of a previous batch")
    }
    val sp = SpillableColumnarBatch(cb, SpillPriorities.ACTIVE_BATCHING_PRIORITY)
    firstPassIter = Some(closeOnExcept(sp) { _ =>
      withRetry(sp, splitSpillableInHalfByRows) { attempt =>
        withResource(attempt.getColumnarBatch()) { batch =>
          withResource(computeBasicWindow(batch)) { basic =>
            withResource(GpuProjectExec.project(batch, boundPartitionSpec)) { parts =>
              computeFirstPass(basic, parts)
            }
          }
        }
      }
    })
  }

  private def firstPassHasPending: Boolean = firstPassIter.exists(_.hasNext)

  private[rapids] def firstPassProcessNext(): Unit = {
    val (cached, nextKey) = firstPassIter.get.next()
    closeOnExcept(cached) { _ =>
      nextKey.foreach(publishPartition)
      firstPassProcessed += cached
    }
    fixers.foreach(_.clearCheckpoint())
  }

  private def cacheBatchIfNeeded(): Unit = {
    while (waitingForFirstPass.isEmpty && input.hasNext) {
      closeOnExcept(input.next()) { cb =>
        if (cb.numRows() > 0) {
          waitingForFirstPass = Some(cb)
        } else {
          cb.close()
        }
      }
    }
  }

  override def hasNext: Boolean = {
    if (readyForPostProcessing.nonEmpty || firstPassProcessed.nonEmpty ||
        firstPassHasPending || postProcessedIter.exists(_.hasNext)) {
      true
    } else {
      cacheBatchIfNeeded()
      waitingForFirstPass.isDefined
    }
  }

  override def next(): ColumnarBatch = {
    if (!hasNext) {
      throw new NoSuchElementException()
    }
    postProcessedIter match {
      case Some(it) if it.hasNext =>
        it.next()
      case _ =>
        postProcessedIter = Some(withRetry(getReadyForPostProcessing(),
          splitSpillableInHalfByRows) { sb =>
          withResource(sb.getColumnarBatch()) { cb =>
            val ret = NvtxIdWithMetrics(NvtxRegistry.DOUBLE_BATCHED_WINDOW_POST, opTime) {
              postProcess(cb, lastPartsProcessing)
            }
            numOutputBatches += 1
            numOutputRows += ret.numRows()
            ret
          }
        })
        postProcessedIter.get.next()
    }
  }

  /**
   * Get the next batch that is ready for post-processing.
   */
  private def getReadyForPostProcessing(): SpillableColumnarBatch = {
    while (readyForPostProcessing.isEmpty) {
      // Keep reading and processing data until we have something to output
      if (firstPassHasPending) {
        // A split retry left more pieces of the current batch to process
        NvtxIdWithMetrics(NvtxRegistry.DOUBLE_BATCHED_WINDOW_PRE, opTime) {
          firstPassProcessNext()
        }
      } else {
        cacheBatchIfNeeded()
        if (waitingForFirstPass.isEmpty) {
          lastBatch()
        } else {
          val cb = waitingForFirstPass.get
          waitingForFirstPass = None
          NvtxIdWithMetrics(NvtxRegistry.DOUBLE_BATCHED_WINDOW_PRE, opTime) {
            // firstPassStart takes ownership of the batch passed to it
            firstPassStart(cb)
            firstPassProcessNext()
          }
        }
      }
    }
    readyForPostProcessing.dequeue()
  }
}

/**
 * This allows for batches of data to be processed without needing them to correspond to
 * the partition by boundaries. This is similar to GpuRunningWindowExec, but for operations
 * that need a small amount of information from all of the batches associated with a partition
 * instead of just the previous batch. It does this by processing a batch, collecting and
 * updating a small cache of information about the last partition in the batch, and then putting
 * that batch into a form that would let it be spilled if needed. A batch is released when the
 * last partition key in the batch is fully processed. Before it is released it will be updated
 * to include any information needed from the cached data.
 *
 * Currently this only works for unbounded to unbounded windows, but could be extended to more.
 */
case class GpuCachedDoublePassWindowExec(
    windowOps: Seq[NamedExpression],
    gpuPartitionSpec: Seq[Expression],
    gpuOrderSpec: Seq[SortOrder],
    child: SparkPlan)(
    override val cpuPartitionSpec: Seq[Expression],
    override val cpuOrderSpec: Seq[SortOrder]) extends GpuWindowBaseExec {

  override def otherCopyArgs: Seq[AnyRef] = cpuPartitionSpec :: cpuOrderSpec :: Nil

  override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    val numOutputBatches = gpuLongMetric(GpuMetric.NUM_OUTPUT_BATCHES)
    val numOutputRows = gpuLongMetric(GpuMetric.NUM_OUTPUT_ROWS)
    val opTime = gpuLongMetric(GpuMetric.OP_TIME_LEGACY)

    val boundWindowOps = GpuBindReferences.bindGpuReferences(windowOps, child.output,
      allMetrics)
    val boundPartitionSpec = GpuBindReferences.bindGpuReferences(gpuPartitionSpec,
      child.output, allMetrics)
    val boundOrderSpec = GpuBindReferences.bindReferences(gpuOrderSpec, child.output,
      allMetrics)

    child.executeColumnar().mapPartitions { iter =>
      new GpuCachedDoublePassWindowIterator(iter, boundWindowOps, boundPartitionSpec,
        boundOrderSpec, output.map(_.dataType).toArray, numOutputBatches, numOutputRows, opTime)
    }
  }
}