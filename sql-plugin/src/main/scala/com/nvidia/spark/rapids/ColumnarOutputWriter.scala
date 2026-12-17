/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.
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

import java.io.{BufferedOutputStream, DataOutputStream, OutputStream}

import scala.annotation.tailrec
import scala.collection.mutable
import scala.util.control.NonFatal

import ai.rapids.cudf.{HostBufferConsumer, HostMemoryBuffer, JCudfSerialization, TableWriter}
import ai.rapids.cudf.CudfColumnSizeOverflowException
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.{splitSpillableInHalfByRows, withRetry, withRetryNoSplit}
import com.nvidia.spark.rapids.io.async.{AsyncOutputStream, TrafficController}
import com.nvidia.spark.rapids.jni.{CpuRetryOOM, CpuSplitAndRetryOOM, GpuRetryOOM,
  GpuSplitAndRetryOOM}
import com.nvidia.spark.rapids.jni.fileio.{RapidsFileIO, RapidsOutputFile}
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.hadoop.mapreduce.TaskAttemptContext

import org.apache.spark.TaskContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.{ColumnarWriteTaskStatsTracker, GpuWriteTaskStatsTracker}
import org.apache.spark.sql.types.StructType
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * A factory that produces [[ColumnarOutputWriter]]s.  A new [[ColumnarOutputWriterFactory]] is
 * created on the driver side, and then gets serialized to executor side to create
 * [[ColumnarOutputWriter]]s. This is the columnar version of
 * `org.apache.spark.sql.execution.datasources.OutputWriterFactory`.
 */
abstract class ColumnarOutputWriterFactory extends Serializable {
  /** Returns the default partition flush size in bytes, format specific */
  def partitionFlushSize(context: TaskAttemptContext): Long = 128L * 1024L * 1024L // 128M

  /** Returns the file extension to be used when writing files out. */
  def getFileExtension(context: TaskAttemptContext): String

  /**
   * When writing to a `org.apache.spark.sql.execution.datasources.HadoopFsRelation`, this method
   * gets called by each task on executor side to instantiate new [[ColumnarOutputWriter]]s.
   *
   * @param path Path to write the file.
   * @param dataSchema Schema of the columnar data to be written. Partition columns are not
   *                   included in the schema if the relation being written is partitioned.
   * @param context The Hadoop MapReduce task context.
   */
  def newInstance(
      path: String,
      dataSchema: StructType,
      context: TaskAttemptContext,
      statsTrackers: Seq[ColumnarWriteTaskStatsTracker],
      debugOutputPath: Option[String],
      fileIO: RapidsFileIO): ColumnarOutputWriter
}

/**
 * This is used to write columnar data to a file system. Subclasses of [[ColumnarOutputWriter]]
 * must provide a zero-argument constructor. This is the columnar version of
 * `org.apache.spark.sql.execution.datasources.OutputWriter`.
 */
abstract class ColumnarOutputWriter(context: TaskAttemptContext,
    dataSchema: StructType,
    nvtxId: NvtxId,
    includeRetry: Boolean,
    statsTrackers: Seq[ColumnarWriteTaskStatsTracker],
    debugDumpPath: Option[String],
    holdGpuBetweenBatches: Boolean = false,
    useAsyncWrite: Boolean = false,
    rapidsFileIO: RapidsFileIO) extends HostBufferConsumer with Logging {

  // Length of the file written so far. This is used to track the size of the file
  private var fileLength: Long = 0L

  /** Returns length of the file written so far. */
  def getFileLength: Long = fileLength

  protected val tableWriter: TableWriter

  // Formats opt in when their GPU encoding OOMs can be retried on the same native writer.
  // Checking emitted buffers below cannot detect every native writer state change.
  protected def canRetryGpuOomFromNativeWrite: Boolean = false

  // Optional target per-write byte cap. Batches that cannot be split, including one-row
  // batches, may exceed it.
  protected def maxWriteBatchBytes: Option[Long] = None

  private lazy val debugDumpOutputStream: Option[OutputStream] = try {
    debugDumpPath.map { path =>
      val tc = TaskContext.get()
      logWarning(s"DEBUG FILE OUTPUT ${nvtxId.name} FOR " +
        s"STAGE ${tc.stageId()} TASK ${tc.taskAttemptId()} is $path")
      val hadoopPath = new Path(path)
      val fs = hadoopPath.getFileSystem(conf)
      new DataOutputStream(new BufferedOutputStream(fs.create(hadoopPath, false)))
    }
  } catch {
    case e: Exception =>
      logError(s"Could Not Write Debug Table $debugDumpPath", e)
      None
  }

  /**
   * Write out a debug batch to the debug output stream if it is configured.
   * If it is not configured, this is a noop. If an exception happens the exception
   * is ignored, but it is logged.
   */
  private def debugWriteBatch(batch: ColumnarBatch): Unit = {
    debugDumpOutputStream.foreach { output =>
      try {
        withResource(GpuColumnVector.from(batch)) { table =>
          JCudfSerialization.writeToStream(table, output, 0, table.getRowCount)
        }
        output.flush()
      } catch {
        case t: Throwable =>
          logError(s"Could Not Write Debug Table $debugDumpPath", t)
      }
    }
  }

  protected val conf: Configuration = context.getConfiguration

  private val trafficController: TrafficController = TrafficController.getWriteInstance

  private def openOutputFile(): RapidsOutputFile = {
    rapidsFileIO.newOutputFile(path())
  }

  // This is implemented as a method to make it easier to subclass
  // ColumnarOutputWriter in the tests, and override this behavior.
  protected def getOutputStream: OutputStream = {
    if (useAsyncWrite) {
      logWarning("Async output write enabled")
      AsyncOutputStream(() => openOutputFile().create(false), trafficController, statsTrackers)
    } else {
      openOutputFile().create(false)
    }
  }

  protected val outputStream: OutputStream = getOutputStream

  private[this] val tempBuffer = new Array[Byte](128 * 1024)
  private[this] var anythingWritten = false
  private[this] val buffers = mutable.Queue[(HostMemoryBuffer, Long)]()

  override
  def handleBuffer(buffer: HostMemoryBuffer, len: Long): Unit = {
    buffers += Tuple2(buffer, len)
    fileLength += len
  }

  def writeBufferedData(): Long = {
    val start = System.nanoTime()
    ColumnarOutputWriter.writeBufferedData(buffers, tempBuffer, outputStream)
    System.nanoTime() - start
  }

  def dropBufferedData(): Unit = buffers.dequeueAll {
    case (buffer, _) =>
      buffer.close()
      true
  }

  private[this] def updateStatistics(
      writeStartTime: Long,
      gpuTime: Long,
      writeIOTime: Long): Unit = {
    // Update statistics
    val writeTime = System.nanoTime - writeStartTime - gpuTime
    statsTrackers.foreach {
      case gpuTracker: GpuWriteTaskStatsTracker =>
        gpuTracker.addWriteTime(writeTime)
        gpuTracker.addGpuTime(gpuTime)
        gpuTracker.addWriteIOTime(writeIOTime)
      case _ =>
    }
  }

  protected def throwIfRebaseNeededInExceptionMode(batch: ColumnarBatch): Unit = {
    // NOOP for now, but allows a child to override this
  }


  private def shouldPreSplit(batch: SpillableColumnarBatch, maxBytes: Long): Boolean = {
    val dataTypes = batch.dataTypes
    batch.numRows() > 1 && batch.sizeInBytes > maxBytes &&
      dataTypes != null && dataTypes.nonEmpty
  }

  // protected for testing
  protected[this] def contiguousSplitBatch(
      sb: SpillableColumnarBatch,
      maxBytes: Long): Array[SpillableColumnarBatch] = {
    val numRows = sb.numRows()
    val sizeBytes = sb.sizeInBytes
    val dataTypes = sb.dataTypes
    val ceilSplits = (sizeBytes - 1L) / maxBytes + 1L
    val numSplits = math.min(numRows.toLong, ceilSplits).toInt
    val splitIndices = GpuBatchUtils.generateSplitIndices(numRows, numSplits)
    closeOnExcept(new Array[SpillableColumnarBatch](numSplits)) { slices =>
      withResource(sb.getColumnarBatch()) { cb =>
        withResource(GpuColumnVector.from(cb)) { tbl =>
          withResource(tbl.contiguousSplit(splitIndices: _*)) { cts =>
            for (i <- cts.indices) {
              val ct = cts(i)
              // The factory consumes ct even if synchronization fails.
              cts(i) = null
              slices(i) = SpillableColumnarBatch(
                ct, dataTypes, SpillPriorities.ACTIVE_BATCHING_PRIORITY)
            }
          }
        }
      }
      slices
    }
  }

  private def splitBatchForWrite(
      spillableBatch: SpillableColumnarBatch,
      maxBytes: Long): Array[SpillableColumnarBatch] = {
    if (includeRetry) {
      // The retry iterator does not own the input yet.
      val result = closeOnExcept(spillableBatch) { _ =>
        new mutable.ArrayBuffer[SpillableColumnarBatch]()
      }
      closeOnExcept(result) { _ =>
        withResource(withRetry(spillableBatch, splitSpillableInHalfByRows) { sb =>
          if (shouldPreSplit(sb, maxBytes)) {
            contiguousSplitBatch(sb, maxBytes)
          } else {
            val single = new Array[SpillableColumnarBatch](1)
            single(0) = sb.incRefCount()
            single
          }
        }) { iter =>
          iter.foreach { slices =>
            ColumnarOutputWriter.transferSlices(slices, reverse = false)(result += _)
          }
        }
        result.toArray
      }
    } else {
      withRetryNoSplit(spillableBatch) { sb =>
        contiguousSplitBatch(sb, maxBytes)
      }
    }
  }

  /**
   * Persists a columnar batch. Invoked on the executor side. When writing to dynamically
   * partitioned tables, dynamic partition columns are not included in columns to be written.
   *
   * NOTE: This method will close `spillableBatch`. We do this because we want
   * to free GPU memory after the GPU has finished encoding the data but before
   * it is written to the distributed filesystem. The GPU semaphore is released
   * during the distributed filesystem transfer to allow other tasks to start/continue
   * GPU processing.
   */
  def writeSpillableAndClose(spillableBatch: SpillableColumnarBatch): Long = {
    val writeStartTime = System.nanoTime
    val numRows = spillableBatch.numRows()
    val pending = closeOnExcept(spillableBatch) { _ =>
      val cb = withRetryNoSplit[ColumnarBatch] {
        spillableBatch.getColumnarBatch()
      }
      // run pre-flight checks and update stats
      withResource(cb) { _ =>
        throwIfRebaseNeededInExceptionMode(cb)
        // NOTE: it is imperative that `newBatch` is not in a retry block.
        // Otherwise it WILL corrupt writers that generate metadata in this method (like delta)
        statsTrackers.foreach(_.newBatch(path(), cb))
      }
      mutable.ListBuffer(spillableBatch)
    }
    val gpuTime = closeOnExcept(pending) { _ =>
      val maxBytes = maxWriteBatchBytes.filter(_ > 0)
      var totalGpuTime = 0L
      while (pending.nonEmpty) {
        if (maxBytes.exists(shouldPreSplit(pending.head, _))) {
          val splitStart = System.nanoTime
          val slices = nvtxId {
            splitBatchForWrite(pending.remove(0), maxBytes.get)
          }
          totalGpuTime += System.nanoTime - splitStart
          // Recheck skewed slices before encoding, in the original row order.
          ColumnarOutputWriter.transferSlices(slices, reverse = true)(_ +=: pending)
        } else {
          val batch = pending.remove(0)
          totalGpuTime += (if (includeRetry) {
            //TODO: we should really apply the transformations to cast timestamps
            // to the expected types before spilling but we need a SpillableTable
            // rather than a SpillableColumnBatch to be able to do that
            // See https://github.com/NVIDIA/spark-rapids/issues/8262
            withRetry(batch, splitSpillableInHalfByRows) { attempt =>
              bufferBatchAndClose(attempt.getColumnarBatch())
            }.sum
          } else {
            withResource(batch) { _ =>
              bufferBatchAndClose(batch.getColumnarBatch())
            }
          })
        }
      }
      totalGpuTime
    }
    // we successfully buffered to host memory, release the semaphore and write
    // the buffered data to the FS
    if (!holdGpuBetweenBatches) {
      logDebug("Releasing semaphore between batches")
      GpuSemaphore.releaseIfNecessary(TaskContext.get)
    }

    val ioTime = writeBufferedData()
    updateStatistics(writeStartTime, gpuTime, ioTime)
    numRows
  }

  // protected for testing
  protected[this] def bufferBatchAndClose(batch: ColumnarBatch): Long = {
    val startTimestamp = System.nanoTime
    nvtxId {
      withResource(transformAndClose(batch)) { maybeTransformed =>
        encodeAndBufferToHost(maybeTransformed)
      }
    }
    // time spent on GPU encoding to the host sink
    System.nanoTime - startTimestamp
  }

  /** Apply any necessary casts before writing batch out */
  def transformAndClose(cb: ColumnarBatch): ColumnarBatch = cb

  private def encodeAndBufferToHost(batch: ColumnarBatch): Unit = {
    withResource(GpuColumnVector.from(batch)) { table =>
      // `anythingWritten` is set here as an indication that there was data at all
      // to write, even if the `tableWriter.write` method fails. If the task fails,
      // any output is discarded.
      // If we have nothing to write, we won't flip this flag to true and we will
      // buffer an empty batch on close() to work around issues in cuDF
      // where corrupt files can be written if nothing is encoded via the writer.
      anythingWritten = true

      debugWriteBatch(batch)
      // tableWriter.write() serializes the table into the HostMemoryBuffer, and buffers it
      // by calling handleBuffer() on the ColumnarOutputWriter. It may not write to the
      // output stream just yet.
      val bufferedBeforeWrite = buffers.size
      try {
        tableWriter.write(table)
      } catch {
        case gpuOom @ (_: GpuRetryOOM | _: GpuSplitAndRetryOOM)
            if canRetryGpuOomFromNativeWrite &&
            buffers.size == bufferedBeforeWrite =>
          throw gpuOom
        case NonFatal(writeError) =>
          dropBufferedData()
          if (!ColumnarOutputWriter.isRetryableByWithRetry(writeError)) {
            // Keep fatal CUDA errors in the cause chain for the executor's task failure hook.
            throw writeError
          }
          // cuDF may have already advanced the writer or emitted buffers. Replaying the
          // batch on this writer can duplicate rows and produce an invalid Parquet file,
          // even when a retry OOM is wrapped by another exception. Keep the original
          // exception out of the cause chain so withRetry fails the task instead.
          val failure = new IllegalStateException(
            "Cannot retry a failed native file write; the task must be retried")
          failure.addSuppressed(writeError)
          throw failure
      }
    }
  }

  /**
   * Closes the [[ColumnarOutputWriter]]. Invoked on the executor side after all columnar batches
   * are persisted, before the task output is committed.
   */
  private def prepareToClose(): Unit = {
    if (!anythingWritten) {
      // This prevents writing out bad files
      bufferBatchAndClose(GpuColumnVector.emptyBatch(dataSchema))
    }
  }

  private def finishClose(): Unit = {
    GpuSemaphore.releaseIfNecessary(TaskContext.get())
    try {
      writeBufferedData()
    } catch {
      case t: Throwable =>
        closeOutputStreams(t)
        throw t
    }
    closeOutputStreams(null)
  }

  /**
   * Closes the output streams, adding their failures to `error` as suppressed when it is set.
   * An interrupt still set from earlier cleanup on this thread, such as one a safeClose
   * restored, would stop an async stream before it closes its delegate, so it is cleared for
   * the close and set again afterwards. The buffered write before this still sees it. An
   * interrupt that the output stream's close leaves set is held the same way until the debug
   * stream has closed, so it cannot stop that close either.
   */
  private def closeOutputStreams(error: Throwable): Unit = {
    val interruptedBeforeClose = Thread.interrupted()
    var interruptedDuringMainClose = false
    try {
      closeOutputStream(outputStream, error)
      interruptedDuringMainClose = Thread.interrupted()
      debugDumpOutputStream.foreach(closeOutputStream(_, error))
    } finally {
      if (interruptedBeforeClose || interruptedDuringMainClose) {
        Thread.currentThread().interrupt()
      }
    }
  }

  /**
   * Closes `stream`, suppressing its close failure into `error` when that is set. A stream that
   * keeps its write failure, as HDFS and the async stream do, can rethrow that same `error` from
   * close, and adding an exception to itself would throw instead.
   */
  private def closeOutputStream(stream: OutputStream, error: Throwable): Unit = {
    val closeExceptError: AutoCloseable = () =>
      try {
        stream.close()
      } catch {
        case t: Throwable if t eq error =>
      }
    closeExceptError.safeClose(error)
  }

  protected final def closeAndReturn[T <: AutoCloseable](closeWriter: => T): T = {
    prepareToClose()
    closeOnExcept(closeWriter) { result =>
      finishClose()
      result
    }
  }

  def close(): Unit = {
    prepareToClose()
    tableWriter.close()
    finishClose()
  }

  /**
   * The file path to write. Invoked on the executor side.
   */
  def path(): String
}

object ColumnarOutputWriter {
  // The destination owns a slice only after insertion succeeds. On failure, close the rest.
  private[rapids] def transferSlices(
      slices: Array[SpillableColumnarBatch],
      reverse: Boolean)(insert: SpillableColumnarBatch => Unit): Unit = {
    closeOnExcept(slices) { _ =>
      val indices = if (reverse) slices.indices.reverse else slices.indices
      indices.foreach { i =>
        insert(slices(i))
        slices(i) = null
      }
    }
  }

  // Match the retry and split exceptions recognized by RmmRapidsRetryIterator.withRetry.
  @tailrec
  private def isRetryableByWithRetry(t: Throwable): Boolean = t match {
    case null => false
    case _: GpuRetryOOM | _: GpuSplitAndRetryOOM | _: CpuRetryOOM | _: CpuSplitAndRetryOOM |
         _: CudfColumnSizeOverflowException => true
    case _ => isRetryableByWithRetry(t.getCause)
  }

  // write buffers to outputStream via tempBuffer and close buffers
  def writeBufferedData(buffers: mutable.Queue[(HostMemoryBuffer, Long)],
      tempBuffer: Array[Byte], outputStream: OutputStream): Unit = {
    val toProcess = buffers.dequeueAll(_ => true)
    try {
      toProcess.foreach { case (buffer, len) =>
        var offset: Long = 0
        var left = len
        while (left > 0) {
          val toCopy = math.min(tempBuffer.length, left).toInt
          buffer.getBytes(tempBuffer, 0, offset, toCopy)
          outputStream.write(tempBuffer, 0, toCopy)
          left = left - toCopy
          offset = offset + toCopy
        }
      }
    } finally {
      toProcess.map { case (buffer, _) => buffer }.safeClose()
    }
  }
}
