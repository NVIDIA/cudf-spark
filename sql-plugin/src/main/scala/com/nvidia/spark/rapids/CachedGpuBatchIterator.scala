/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.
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

import scala.collection.mutable

import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._

import org.apache.spark.TaskContext
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

class CachedGpuBatchIterator private(pending: mutable.Queue[SpillableColumnarBatch])
    extends GpuColumnarBatchIterator(true) {

  override def hasNext: Boolean = pending.nonEmpty

  override def next(): ColumnarBatch = {
    if (pending.isEmpty) {
      throw new NoSuchElementException()
    }
    RmmRapidsRetryIterator.withRetryNoSplit(pending.dequeue()) { spillable =>
      spillable.getColumnarBatch()
    }
  }

  override def doClose(): Unit = {
    try {
      pending.safeClose()
    } finally {
      pending.clear()
    }
  }
}

/**
 * Provides a transition between a GpuDataProducer[Table] and an Iterator[ColumnarBatch]. Because
 * of the disconnect in semantics between a GpuDataProducer and generally how we use
 * an Iterator[ColumnarBatch] pointing to GPU data this will drain the producer, converting the
 * data to columnar batches, and make them all spillable so the GpuSemaphore can be released
 * in between each call to next. The first table must be spillable before probing hasNext,
 * because the producer may allocate GPU memory while preparing its next chunk. If there is
 * only one table, it is materialized from its spillable form after that probe, while the
 * semaphore is still held.
 */
object CachedGpuBatchIterator {
  private[this] def makeSpillableAndClose(table: Table,
      dataTypes: Array[DataType]): SpillableColumnarBatch = {
    withResource(table) { _ =>
      SpillableColumnarBatch(GpuColumnVector.from(table, dataTypes),
        SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
    }
  }

  def apply(producer: GpuDataProducer[Table],
      dataTypes: Array[DataType]): GpuColumnarBatchIterator = {
    producer match {
      case retryable: RetryableTableProducer if RangeInputBatching.isActive =>
        new RangeGpuDataProducerIterator(retryable, dataTypes)
      case _ =>
        cacheProducer(producer, dataTypes)
    }
  }

  private def cacheProducer(producer: GpuDataProducer[Table],
      dataTypes: Array[DataType]): GpuColumnarBatchIterator = {
    val result = closeOnExcept(producer) { _ =>
      if (producer.hasNext) {
        val pending = mutable.Queue.empty[SpillableColumnarBatch]
        closeOnExcept(pending) { _ =>
          // hasNext can allocate and retry, so register the first output before calling it.
          pending += makeSpillableAndClose(producer.next, dataTypes)
          if (!producer.hasNext) {
            val batch = RmmRapidsRetryIterator.withRetryNoSplit(pending.dequeue()) { spillable =>
              spillable.getColumnarBatch()
            }
            closeOnExcept(batch)(new SingleGpuColumnarBatchIterator(_))
          } else {
            producer.foreach { t =>
              pending += makeSpillableAndClose(t, dataTypes)
            }
            new CachedGpuBatchIterator(pending)
          }
        }
      } else {
        EmptyGpuColumnarBatchIterator
      }
    }
    closeOnExcept(result) { _ =>
      withResource(producer)(_ => result)
    }
  }
}

/**
 * Streams a restartable GPU table producer one batch at a time into a range shuffle.
 *
 * CachedGpuBatchIterator normally drains a chunked file reader eagerly so the producer can be
 * closed before the GPU semaphore is released. A range shuffle consumes its input synchronously,
 * and draining a wide reader there materializes several decoded batches before any of them can be
 * partitioned. The restartable producer keeps native progress retry-safe while this
 * iterator bounds live decoded data to the batch currently being partitioned.
 */
private class RangeGpuDataProducerIterator(
    producer: RetryableTableProducer,
    dataTypes: Array[DataType]) extends GpuColumnarBatchIterator(true) {

  private def retry[T](body: => T): T = {
    producer.checkpoint()
    RmmRapidsRetryIterator.withRetryNoSplit {
      RmmRapidsRetryIterator.withRestoreOnRetry(producer)(body)
    }
  }

  override def hasNext: Boolean = closeOnExcept(this) { _ =>
    val more = retry {
      GpuSemaphore.acquireIfNecessary(TaskContext.get())
      producer.hasNext
    }
    if (!more) {
      close()
    }
    more
  }

  override def next(): ColumnarBatch = closeOnExcept(this) { _ =>
    retry {
      GpuSemaphore.acquireIfNecessary(TaskContext.get())
      withResource(producer.next) { table =>
        GpuColumnVector.from(table, dataTypes)
      }
    }
  }

  override def doClose(): Unit = producer.close()
}
