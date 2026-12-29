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

package com.nvidia.spark.rapids.shims

import java.io.FileNotFoundException
import java.util.concurrent.{ConcurrentHashMap, ExecutionException}

import com.nvidia.spark.rapids.{FileSystemBytesReadTracker, GpuFileNotFoundException}
import com.nvidia.spark.rapids.Arm.closeOnExcept
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion

import org.apache.spark.{InterruptibleIterator, Partition, SparkContext, SparkException, TaskContext}
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.connector.read.{InputPartition, PartitionReader, PartitionReaderFactory}
import org.apache.spark.sql.execution.datasources.FilePartition
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * A replacement for DataSourceRDD that combines task-thread filesystem bytes with explicit
 * bytes reported by multithreaded GPU readers. Unlike Spark's DataSourceRDD, task-thread bytes
 * are added as deltas so metric updates do not overwrite bytes reported by worker threads.
 */
class GpuDataSourceRDD(
    sc: SparkContext,
    @transient private val inputPartitions: Seq[Seq[InputPartition]],
    partitionReaderFactory: PartitionReaderFactory,
    includeRefreshHint: Boolean,
    customMetricsFactory: GpuDataSourceCustomMetricsFactory =
      NoopGpuDataSourceCustomMetricsFactory,
    prefetch: Option[InputPartition => Boolean] = None
) extends RDD[InternalRow](sc, Nil) {
  import GpuDataSourceRDD.GpuDataSourceRDDPartition

  @transient private lazy val customMetricsByTask =
    new ConcurrentHashMap[Long, GpuDataSourceCustomMetrics]()

  override protected def getPartitions: Array[Partition] = {
    inputPartitions.zipWithIndex.map { case (parts, index) =>
      GpuDataSourceRDDPartition(index, parts)
    }.toArray
  }

  override def getPreferredLocations(split: Partition): Seq[String] = {
    castPartition(split).inputPartitions.flatMap(_.preferredLocations()).distinct
  }

  private def castPartition(split: Partition): GpuDataSourceRDDPartition = split match {
    case p: GpuDataSourceRDDPartition => p
    case _ => throw new SparkException(s"[BUG] Not a GpuDataSourceRDDPartition: $split")
  }

  override def compute(split: Partition, context: TaskContext): Iterator[InternalRow] = {
    val bytesReadTracker = FileSystemBytesReadTracker.forTask(context)
    val customMetrics = customMetricsForTask(context)

    val iterator = new Iterator[Object] {
      private val inputPartitions = castPartition(split).inputPartitions
      private var currentIter: Option[Iterator[Object]] = None
      private var currentIndex: Int = 0
      private var currentInputPartition: InputPartition = _

      // Opening the reader starts asynchronous host I/O. Calling hasNext here would
      // also decode a GPU batch before the driverless join acquires its build.
      if (prefetch.exists(canStart => inputPartitions.headOption.exists(canStart)) &&
          !context.isInterrupted()) {
        withMissingFileHandling(openNextReader())
      }

      private def withMissingFileHandling[T](body: => T): T = try {
        body
      } catch {
        case e: FileNotFoundException =>
          throw GpuDataSourceRDD.missingFileError(
            e, includeRefreshHint, currentInputPartition)
        case e: ExecutionException =>
          e.getCause match {
            case cause: FileNotFoundException =>
              throw GpuDataSourceRDD.missingFileError(
                cause, includeRefreshHint, currentInputPartition)
            case _ => throw e
          }
      }

      override def hasNext: Boolean = withMissingFileHandling {
        var result = currentIter.exists(_.hasNext)
        while (!result && currentIndex < inputPartitions.length) {
          openNextReader()
          result = currentIter.get.hasNext
        }
        if (!result) {
          bytesReadTracker.update()
        }
        result
      }

      override def next(): Object = {
        if (!hasNext) {
          throw new NoSuchElementException("No more elements")
        }
        withMissingFileHandling(currentIter.get.next())
      }

      private def openNextReader(): Unit = {
        currentInputPartition = inputPartitions(currentIndex)
        currentIndex += 1
        // TODO: SPARK-25083 remove the type erasure hack in data source scan
        val reader = partitionReaderFactory.createColumnarReader(currentInputPartition)
        currentIter = Some(new ReaderIterator(reader, context, bytesReadTracker, customMetrics))
      }
    }

    new InterruptibleIterator(context, iterator).asInstanceOf[Iterator[InternalRow]]
  }

  private def customMetricsForTask(context: TaskContext): GpuDataSourceCustomMetrics = {
    val taskId = context.taskAttemptId()
    val existing = customMetricsByTask.get(taskId)
    if (existing != null) {
      existing
    } else {
      val created = customMetricsFactory.create()
      val raced = customMetricsByTask.putIfAbsent(taskId, created)
      if (raced != null) {
        raced
      } else {
        onTaskCompletion {
          customMetricsByTask.remove(taskId, created)
          ()
        }
        created
      }
    }
  }

  private class ReaderIterator(
      reader: PartitionReader[ColumnarBatch],
      context: TaskContext,
      bytesReadTracker: FileSystemBytesReadTracker,
      customMetrics: GpuDataSourceCustomMetrics) extends Iterator[Object] {
    private var valuePrepared = false
    private var hasMoreInput = true
    private var closed = false

    try {
      customMetrics.readerOpened(reader)
    } catch {
      case t: Throwable =>
        try {
          reader.close()
        } catch {
          case closeError: Throwable => t.addSuppressed(closeError)
        }
        throw t
    }

    onTaskCompletion {
      finish()
    }

    override def hasNext: Boolean = {
      if (!valuePrepared && hasMoreInput) {
        try {
          hasMoreInput = reader.next()
          if (!hasMoreInput) {
            finish()
          }
          valuePrepared = hasMoreInput
        } catch {
          case t: Throwable =>
            finishOnError(t)
            throw t
        }
      }
      valuePrepared
    }

    override def next(): Object = {
      if (!hasNext) {
        throw new NoSuchElementException("No more elements")
      }
      valuePrepared = false
      try {
        closeOnExcept(reader.get()) { batch =>
          TrampolineUtil.incInputRecordsRows(context.taskMetrics().inputMetrics, batch.numRows())
          customMetrics.readerProgress(reader)
          batch
        }
      } catch {
        case t: Throwable =>
          finishOnError(t)
          throw t
      } finally {
        bytesReadTracker.update()
      }
    }

    private def finishOnError(original: Throwable): Unit = {
      try {
        finish()
      } catch {
        case finishError: Throwable => original.addSuppressed(finishError)
      }
    }

    private def finish(): Unit = {
      if (!closed) {
        closed = true
        try {
          customMetrics.readerFinished(reader)
        } finally {
          try {
            reader.close()
          } finally {
            bytesReadTracker.update()
          }
        }
      }
    }
  }
}

object GpuDataSourceRDD {
  private def missingFileError(
      error: FileNotFoundException,
      includeRefreshHint: Boolean,
      inputPartition: InputPartition): Throwable = {
    val (filePath, originalError) = error match {
      case GpuFileNotFoundException(path, originalException) =>
        (Some(path), originalException)
      case _ =>
        (singleFilePath(inputPartition), error)
    }
    MissingFileErrorShim.convert(filePath, originalError, includeRefreshHint)
  }

  private def singleFilePath(inputPartition: InputPartition): Option[String] = {
    Option(inputPartition).collect { case filePartition: FilePartition =>
      SparkShimImpl.getPartitionFiles(filePartition)
    }.filter(_.length == 1).map(_.head.filePath.toString)
  }

  private case class GpuDataSourceRDDPartition(
      override val index: Int,
      inputPartitions: Seq[InputPartition]) extends Partition

  def apply(
      sc: SparkContext,
      inputPartitions: Seq[InputPartition],
      partitionReaderFactory: PartitionReaderFactory,
      includeRefreshHint: Boolean,
      prefetch: Option[InputPartition => Boolean] = None): GpuDataSourceRDD = {
    new GpuDataSourceRDD(
      sc, inputPartitions.map(Seq(_)), partitionReaderFactory, includeRefreshHint,
      prefetch = prefetch)
  }
}
