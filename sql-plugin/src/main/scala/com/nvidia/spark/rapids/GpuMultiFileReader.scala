/*
 * Copyright (c) 2021-2026, NVIDIA CORPORATION.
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

import java.io.{FileNotFoundException, IOException}
import java.util.concurrent.{Callable, CompletionService, ConcurrentLinkedQueue, ExecutionException}
import java.util.concurrent.{ExecutorCompletionService, Future, FutureTask, LinkedBlockingQueue}
import java.util.concurrent.{RunnableFuture, ThreadPoolExecutor, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}

import scala.annotation.tailrec
import scala.collection.JavaConverters._
import scala.collection.mutable.{ArrayBuffer, LinkedHashMap, Queue}
import scala.collection.mutable
import scala.util.control.NonFatal

import ai.rapids.cudf.{HostMemoryBuffer, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.GpuMetric._
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetryNoSplit
import com.nvidia.spark.rapids.io.async._
import com.nvidia.spark.rapids.shims.SparkShimImpl
import org.apache.commons.io.IOUtils
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path

import org.apache.spark.{SparkEnv, TaskContext}
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.connector.read.{InputPartition, PartitionReader, PartitionReaderFactory}
import org.apache.spark.sql.execution.QueryExecutionException
import org.apache.spark.sql.execution.datasources.{FilePartition, PartitionedFile}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuTaskMetrics, InputFileUtils}
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.sources.Filter
import org.apache.spark.sql.types.StructType
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.util.SerializableConfiguration

/**
 * This contains a single HostMemoryBuffer along with other metadata needed
 * for combining the buffers before sending to GPU.
 *
 * This class is shared across file and table formats, and contains only format-agnostic
 * metadata about the given host memory buffers. For example, `numRows` is strictly the
 * total row count in the buffers — not an adjusted figure accounting for format-specific
 * concepts like deleted rows in Delta Lake or Iceberg.
 *
 * @param hmbs buffers read from a file
 * @param bytes total bytes in the buffers
 * @param numRows total number of rows in the buffers
 * @param blockMeta the metadata of the data blocks read.
 *                  It can be empty after multiple [[SingleHMBAndMeta]]s are combined
 */
case class SingleHMBAndMeta(hmbs: Array[SpillableHostBuffer], bytes: Long, numRows: Long,
    blockMeta: Seq[DataBlockBase]) extends AutoCloseable {

  private val closed: AtomicBoolean = new AtomicBoolean(false)

  override def close(): Unit = {
    // Guarantee idempotence
    if (closed.compareAndSet(false, true)) {
      hmbs.safeClose()
    }
  }
}

object SingleHMBAndMeta {
  // Contains no data but could have number of rows for things like count().
  def empty(numRows: Long = 0): SingleHMBAndMeta = {
    SingleHMBAndMeta(Array.empty, 0, numRows, Seq.empty)
  }
}

/**
 * The base HostMemoryBuffer information read from a single file.
 */
trait HostMemoryBuffersWithMetaDataBase extends AutoCloseable {
  // PartitionedFile to be read
  def partitionedFile: PartitionedFile
  // An array of BlockChunk(HostMemoryBuffer and its data size) read from PartitionedFile
  def memBuffersAndSizes: Array[SingleHMBAndMeta]
  // Total bytes read
  def bytesRead: Long

  // Time spent on filtering
  private var _filterTime: Long = 0L
  // Time spent on buffering
  private var _bufferTime: Long = 0L
  // Time spent on waiting for (virtual) resource
  private var _scheduleTime: Long = 0L
  // Parquet row groups fetched, added to the metric on the task thread
  private var _rowGroupsFetched: Int = 0

  /**
   * When it is present, it indicates the partition values stored as an array of
   * pairs of (number of rows _alive_ in partition, partition value). Note that
   * the first value of the pair is not necessarily the total number of rows in
   * the partition, but the number of rows that are not deleted but alive.
   *
   * These partition values are needed if combining host memory buffers after
   * read by the multithreaded reader but before sending to GPU.
   */
  def allPartValues: Option[Array[(Long, InternalRow)]] = None

  // Called by parquet/orc/avro scanners to set the amount of time (in nanoseconds)
  // that filtering and buffering incurred in one of the scan runners.
  def setExecutionTime(filterTime: Long, bufferTime: Long): Unit = {
    _bufferTime = bufferTime
    _filterTime = filterTime
  }

  def setScheduleTime(time: Long): Unit = _scheduleTime = time

  def setRowGroupsFetched(count: Int): Unit = _rowGroupsFetched = count
  def getRowGroupsFetched: Int = _rowGroupsFetched

  /**
   * Add what the runner counted to the scan's metrics. Called on the task thread, since pool
   * threads reading the task's other files would race on the same metrics.
   */
  def addRunnerMetrics(metrics: Map[String, GpuMetric]): Unit =
    metrics.get(ROW_GROUPS_FETCHED).foreach(_ += _rowGroupsFetched)

  def getBufferTime: Long = _bufferTime
  def getFilterTime: Long = _filterTime
  def getScheduleTime: Long = _scheduleTime

  def getBufferTimePct: Double = {
    val totalTime = _filterTime + _bufferTime + _scheduleTime
    _bufferTime.toDouble / totalTime
  }

  def getFilterTimePct: Double = {
    val totalTime = _filterTime + _bufferTime + _scheduleTime
    _filterTime.toDouble / totalTime
  }

  def getScheduleTimePct: Double = {
    val totalTime = _filterTime + _bufferTime + _scheduleTime
    _scheduleTime.toDouble / totalTime
  }

  def releaseResource(): Unit = {
    while (_releaseCallback.nonEmpty)  {
      // Call the release callback to release the resources
      _releaseCallback.dequeue()()
    }
  }

  def addReleaseResourceCallback(callback: () => Unit): Unit = {
    _releaseCallback.enqueue(callback)
  }

  def combineReleaseCallbacks(
      other: HostMemoryBuffersWithMetaDataBase): Unit = {
    while (_releaseCallback.nonEmpty) {
      other._releaseCallback.enqueue(_releaseCallback.dequeue())
    }
  }

  private val _releaseCallback: mutable.Queue[() => Unit] = mutable.Queue.empty

  // This close method is idempotent, since both SingleHMBAndMeta.close and releaseResource
  // keep idempotent.
  override def close(): Unit = {
    memBuffersAndSizes.safeClose()
    releaseResource()
  }
}

// Singleton thread pool used across all tasks for multifile reading.
// Please note that the TaskContext is not set in these threads and should not be used.
object MultiFileReaderThreadPool extends Logging {
  @volatile
  private var threadPool: Option[ThreadPoolExecutor] = None

  private def initThreadPool(conf: ThreadPoolConf): ThreadPoolExecutor = synchronized {
    if (threadPool.isEmpty) {
      threadPool = Some(createThreadPool( "multithreaded file reader worker", conf))
    }
    threadPool.get
  }

  private[rapids] def createThreadPool(conf: ThreadPoolConf): ThreadPoolExecutor = {
    createThreadPool("multithreaded file reader worker", conf)
  }

  private[rapids] def createThreadPool(
      name: String,
      conf: ThreadPoolConf): ThreadPoolExecutor = {
    // Determine the number of threads to use
    val maxThreads = conf.maxThreadNumber
    val numThreads = Math.max(maxThreads, GpuDeviceManager.getNumCores)
    if (maxThreads != numThreads) {
      logWarning(s"Configuring the file reader thread pool with a max of $numThreads " +
          s"threads instead of ${RapidsConf.MULTITHREAD_READ_NUM_THREADS} = $maxThreads")
    }
    logDebug(s"Using $numThreads for the multithreaded reader thread pool")

    // Create the thread pool according to the memory bounded configuration
    val threadPoolExecutor = conf match {
      case _: DefaultThreadPoolConf =>
        val executor = new ThreadPoolExecutor(
          numThreads,
          numThreads,
          60L,
          TimeUnit.SECONDS,
          new LinkedBlockingQueue[Runnable](),
          TrampolineUtil.namedThreadFactory(name)
        ) {
          override protected def newTaskFor[T](callable: Callable[T]): RunnableFuture[T] = {
            callable match {
              case runner: AsyncRunner[_] =>
                new RapidsFutureTask(runner).asInstanceOf[RunnableFuture[T]]
              case _ =>
                super.newTaskFor(callable)
            }
          }

          override protected def newTaskFor[T](r: Runnable, result: T): RunnableFuture[T] = {
            r match {
              case futTask: RapidsFutureTask[_] =>
                futTask.asInstanceOf[RunnableFuture[T]]
              case _ =>
                super.newTaskFor(r, result)
            }
          }
        }
        executor.allowCoreThreadTimeOut(true)
        executor
      case boundedConf: MemoryBoundedPoolConf =>
        require(boundedConf.memoryCapacity > 0,
          "The memory capacity of ResourceBoundedThreadExecutor must be set before use")
        val pool = new HostMemoryPool(boundedConf.memoryCapacity)
        ResourceBoundedThreadExecutor[HostMemoryBuffersWithMetaDataBase](
          name,
          pool,
          numThreads,
          boundedConf.waitMemTimeoutMs)
    }
    threadPoolExecutor.allowCoreThreadTimeOut(true)
    threadPoolExecutor
  }

  /**
   * Get the existing thread pool or create one with the given thread count if it does not exist.
   * @note The thread number will be ignored if the thread pool is already created, or modified
   *       if it is not the right size compared to the number of cores available.
   */
  def getOrCreateThreadPool(tpc: ThreadPoolConf): ThreadPoolExecutor = {
    if (tpc.stageLevelPool) {
      val stageId = TaskContext.get().stageId()
      getOrCreateStageThreadPool(stageId, tpc)
    } else {
      // TODO: With updated PoolConf, support the extension/shrinkage of ThreadPool in flight
      threadPool.getOrElse {
        initThreadPool(tpc)
      }
    }
  }

  private lazy val stageLevelPools: java.util.concurrent.ConcurrentMap[Int, ThreadPoolExecutor] = {
    new java.util.concurrent.ConcurrentHashMap[Int, ThreadPoolExecutor]()
  }

  private def getOrCreateStageThreadPool(stageId: Int,
      conf: ThreadPoolConf): ThreadPoolExecutor = {
    stageLevelPools.computeIfAbsent(stageId, _ => {
      createThreadPool(s"stage pool of MultiFileReader for stage($stageId)", conf)
    })
  }

  // Tracking the number of running tasks for the current Executor.
  private[rapids] lazy val runningTaskNum = new AtomicInteger(0)
}

/**
 * The base multi-file partition reader factory to create the cloud reading or
 * coalescing reading respectively.
 *
 * @param sqlConf         the SQLConf
 * @param broadcastedConf the Hadoop configuration
 * @param rapidsConf      the Rapids configuration
 */
abstract class MultiFilePartitionReaderFactoryBase(
    @transient sqlConf: SQLConf,
    broadcastedConf: Broadcast[SerializableConfiguration],
    @transient rapidsConf: RapidsConf)
  extends PartitionReaderFactory with Logging {

  protected val maxReadBatchSizeRows: Int = rapidsConf.maxReadBatchSizeRows
  protected val maxReadBatchSizeBytes: Long = rapidsConf.maxReadBatchSizeBytes
  protected val targetBatchSizeBytes: Long = rapidsConf.gpuTargetBatchSizeBytes
  protected val maxGpuColumnSizeBytes: Long = rapidsConf.maxGpuColumnSizeBytes
  protected val useChunkedReader: Boolean = rapidsConf.chunkedReaderEnabled
  protected val maxChunkedReaderMemoryUsageSizeBytes: Long =
    if(rapidsConf.limitChunkedReaderMemoryUsage) {
      (rapidsConf.chunkedReaderMemoryUsageRatio * targetBatchSizeBytes).toLong
    } else {
      0L
    }
  private val allCloudSchemes = rapidsConf.getCloudSchemes.toSet

  override def createReader(partition: InputPartition): PartitionReader[InternalRow] = {
    throw new IllegalStateException("GPU column parser called to read rows")
  }

  override def supportColumnarReads(partition: InputPartition): Boolean = true

  /**
   * An abstract method to indicate if coalescing reading can be used
   */
  protected def canUseCoalesceFilesReader: Boolean

  /**
   * An abstract method to indicate if cloud reading can be used
   */
  protected def canUseMultiThreadReader: Boolean

  /**
   * Build the PartitionReader for cloud reading
   *
   * @param files files to be read
   * @param conf configuration
   * @return cloud reading PartitionReader
   */
  protected def buildBaseColumnarReaderForCloud(
      files: Array[PartitionedFile],
      conf: Configuration): PartitionReader[ColumnarBatch]

  /**
   * Build the PartitionReader for coalescing reading
   *
   * @param files files to be read
   * @param conf  the configuration
   * @return coalescing reading PartitionReader
   */
  protected def buildBaseColumnarReaderForCoalescing(
      files: Array[PartitionedFile],
      conf: Configuration): PartitionReader[ColumnarBatch]

  /**
   * File format short name used for logging and other things to uniquely identity
   * which file format is being used.
   *
   * @return the file format short name
   */
  protected def getFileFormatShortName: String

  override def createColumnarReader(partition: InputPartition): PartitionReader[ColumnarBatch] = {
    assert(partition.isInstanceOf[FilePartition])
    val filePartition = partition.asInstanceOf[FilePartition]
    val files = SparkShimImpl.getPartitionFiles(filePartition).toArray
    val filePaths = files.map(_.filePath.toString())
    val conf = broadcastedConf.value.value

    if (useMultiThread(filePaths)) {
      logInfo("Using the multi-threaded multi-file " + getFileFormatShortName + " reader, " +
        s"files: ${filePaths.mkString(",")} task attemptid: ${TaskContext.get.taskAttemptId()}")
      buildBaseColumnarReaderForCloud(files, conf)
    } else {
      logInfo("Using the coalesce multi-file " + getFileFormatShortName + " reader, files: " +
        s"${filePaths.mkString(",")} task attemptid: ${TaskContext.get.taskAttemptId()}")
      buildBaseColumnarReaderForCoalescing(files, conf)
    }
  }

  // Coalescing readers can do synchronous work at construction. Only the cloud reader
  // can enqueue file reads without advancing the GPU pipeline.
  def canPrefetch(partition: InputPartition): Boolean = partition match {
    case fp: FilePartition =>
      val files = SparkShimImpl.getPartitionFiles(fp)
      files.nonEmpty && useMultiThread(files.map(_.filePath.toString()).toArray)
    case _ => false
  }

  private[rapids] def useMultiThread(filePaths: Array[String]): Boolean =
    MultiFileReaderUtils.useMultiThreadReader(canUseCoalesceFilesReader,
      canUseMultiThreadReader, filePaths, allCloudSchemes)
}

/**
 * The base class for PartitionReader
 *
 * @param conf        Configuration
 * @param execMetrics metrics
 */
abstract class FilePartitionReaderBase(conf: Configuration, execMetrics: Map[String, GpuMetric])
    extends PartitionReader[ColumnarBatch] with Logging with ScanWithMetrics {

  metrics = execMetrics

  @volatile protected var isDone: Boolean = false
  protected var batchIter: Iterator[ColumnarBatch] = EmptyGpuColumnarBatchIterator

  override def get(): ColumnarBatch = {
    batchIter.next()
  }

  override def close(): Unit = {
    batchIter = EmptyGpuColumnarBatchIterator
    isDone = true
  }
}

class ThreadPoolConfBuilder(
    private val maxThreadNumber: Int,
    private val isMemoryBounded: Boolean,
    private val memoryCapacityFromDriver: Long,
    private val timeoutMs: Long,
    private val stageLevelPool: Boolean
) extends Logging with Serializable {

  // Finalize the ThreadPoolConf, which mainly determines the memory capacity of the
  // ResourceBoundedThreadExecutor if isMemoryBounded is true.
  //
  // The memory capacity is determined in the following order:
  // 1. Try to get the value from the latest user defined value from driver side
  // 2. If not set, figure out the value according to physical memory settings of current
  // executor via `initializePinnedPoolAndOffHeapLimits`
  // 3. if still not set, use the default value `DEFAULT_MEMORY_CAPACITY`.
  def build(): ThreadPoolConf = {
    if (!isMemoryBounded) {
      DefaultThreadPoolConf(maxThreadNumber, stageLevelPool)
    } else {
      val memCap: Long = if (memoryCapacityFromDriver > 0) {
        memoryCapacityFromDriver
      } else {
        RapidsConf.getOption(
          SparkEnv.get.conf, RapidsConf.MULTITHREAD_READ_MEMORY_LIMIT_SIZE.key) match {
          case Some(v) if v.toLong > 0 =>
            v.toLong
          case _ =>
            logWarning(s"Fallback to default memory capacity for ResourcePoolConf: " +
                s"${ThreadPoolConfBuilder.DEFAULT_MEMORY_CAPACITY}")
            // If the memory capacity is not set, use the default value.
            ThreadPoolConfBuilder.DEFAULT_MEMORY_CAPACITY
        }
      }
      logDebug(s"Setting memory capacity for ResourcePoolConf to ${memCap >> 20}MB")
      MemoryBoundedPoolConf(
        maxThreadNumber = maxThreadNumber,
        stageLevelPool = stageLevelPool,
        memoryCapacity = memCap,
        waitMemTimeoutMs = timeoutMs)
    }
  }
}

object ThreadPoolConfBuilder {

  def apply(conf: RapidsConf): ThreadPoolConfBuilder = {
    new ThreadPoolConfBuilder(
      conf.multiThreadReadNumThreads,
      conf.enableMultiThreadReadMemoryLimit,
      conf.multiThreadReadMemoryLimit,
      conf.multiThreadReadMemoryAcquireTimeout,
      conf.multiThreadReadStageLevelPool)
  }

  // Set an extremely large memory capacity by default, so that the thread pool can be used
  // without memory limit.
  private val DEFAULT_MEMORY_CAPACITY: Long = 1L << 40 // 1 TB
}

/**
 * The Abstract multi-file cloud reading framework
 *
 * The data driven:
 * next() -> if (first time) initAndStartReaders -> submit tasks (getBatchRunner)
 *        -> wait tasks done sequentially -> decode in GPU (readBatch)
 *
 * @param conf Configuration parameters
 * @param inputFiles PartitionFiles to be read
 * @param poolConf thread pool configurations
 * @param maxNumFileProcessed threshold to control the maximum file number to be
 *                            submitted to threadpool
 * @param filters push down filters
 * @param execMetrics the metrics
 * @param ignoreCorruptFiles Whether to ignore corrupt files when GPU failed to decode the files
 * @param keepReadsInOrder Whether to require the files to be read in the same order as Spark.
 *                         Defaults to true for formats that don't explicitly handle this.
 * @param combineConf configs relevant to combination
 */
abstract class MultiFileCloudPartitionReaderBase(
    conf: Configuration,
    inputFiles: Array[PartitionedFile],
    poolConf: ThreadPoolConf,
    maxNumFileProcessed: Int,
    filters: Array[Filter],
    execMetrics: Map[String, GpuMetric],
    maxReadBatchSizeRows: Int,
    maxReadBatchSizeBytes: Long,
    ignoreCorruptFiles: Boolean = false,
    keepReadsInOrder: Boolean = true,
    combineConf: CombineConf = CombineConf(-1, -1))
  extends FilePartitionReaderBase(conf, execMetrics) {

  protected type BufferInfo = HostMemoryBuffersWithMetaDataBase
  protected type RunnerResult = AsyncResult[BufferInfo]

  private var filesToRead = 0
  protected var currentFileHostBuffers: Option[BufferInfo] = None
  protected var combineLeftOverFiles: Option[Array[BufferInfo]] = None
  private val isInit: AtomicBoolean = new AtomicBoolean(false)
  private var unconsumedPrefetch = false
  private val tasks = new ConcurrentLinkedQueue[Future[RunnerResult]]()
  private val tasksToRun = new Queue[AsyncRunner[BufferInfo]]()
  private[this] val inputMetrics = Option(TaskContext.get).map(_.taskMetrics().inputMetrics)
    .getOrElse(TrampolineUtil.newInputMetrics())
  // this is used when the read order doesn't matter and in that case, the tasks queue
  // above is used to track any left being processed that need to be cleaned up if we exit early
  // like in the case of a limit call and we don't read all files
  private var fcs: CompletionService[RunnerResult] = _
  private lazy val completedReads = new LinkedBlockingQueue[Future[RunnerResult]]()

  // cancel(false) can win after a worker's last isDone check. FutureTask then discards
  // the result, so the worker must release it rather than handing it to the reader.
  // TODO: Use the shared cancellation handling from #16863 for initial and follow-on reads.
  private class PrefetchTask(runner: AsyncRunner[BufferInfo])
      extends FutureTask[RunnerResult](runner) {
    override protected def set(result: RunnerResult): Unit = {
      super.set(result)
      if (isCancelled) {
        withResource(result)(_.data.close())
      }
    }

    override protected def done(): Unit = {
      if (!keepReadsInOrder) {
        completedReads.add(this)
      }
    }
  }

  // If I/O eager prefetch is enabled, submit async reading tasks eagerly instead of triggering
  // async reading tasks when the first batch is requested.
  // TODO: manage the priority of the read tasks, on-demand tasks should have the highest priority
  def eagerPrefetchInit(): Unit = {
    val ctx = TaskContext.get()
    require(ctx != null, "MultiFileCloudPartitionReader should work as a part of Spark task")
    // The factory has not handed this reader to its task completion listener yet.
    val numTasks = closeOnExcept(this)(_ => initAndStartReaders(eager = true))
    if (numTasks > 0) {
      unconsumedPrefetch = true
    }
    logInfo(s"[${ctx.taskAttemptId()}] submit $numTasks async tasks eagerly for prefetch")
  }

  private def initAndStartReaders(eager: Boolean = false): Int = {
    // apply CAS to make sure we only init once
    if (!isInit.compareAndSet(false, true)) {
      return 0
    }
    metrics.get("numPartedFiles").foreach(_ += inputFiles.length)

    // limit the number we submit at once according to the config if set
    val limit = math.min(maxNumFileProcessed, inputFiles.length)
    val tc = TaskContext.get
    lazy val pool = MultiFileReaderThreadPool.getOrCreateThreadPool(poolConf)
    if (!keepReadsInOrder) {
      logDebug("Not keeping reads in order")
      synchronized {
        if (fcs == null) {
          fcs = pool match {
            case bounded: ResourceBoundedThreadExecutor =>
              new BoundedCompletionService[BufferInfo](bounded)
            case _ =>
              new ExecutorCompletionService[RunnerResult](pool, completedReads)
          }
        }
      }
    } else {
      logDebug("Keeping reads in same order")
    }

    // An AsyncRunner wrapper used to update related metrics
    val newTaskRunner = (file: PartitionedFile) => {
      val runner = getBatchRunner(tc, file, conf, filters)
      runner.addFailureTransformer {
        case error: FileNotFoundException =>
          GpuFileNotFoundException(file.filePath.toString, error)
        case error => error
      }
      val metrics = GpuTaskMetrics.get
      val taskId = Option(tc).map(_.taskAttemptId()).getOrElse(-1L)
      runner.addPreHook(() => {
        val onFlightTasks = MultiFileReaderThreadPool.runningTaskNum.incrementAndGet()
        metrics.updateMultithreadReaderMaxParallelism(onFlightTasks)
        logDebug(s"[$taskId] Starting a new task for file ${file.filePath} " +
          s"with $onFlightTasks tasks running in parallel")
      })
      runner.addPostHook(() => {
        val onFlightTasks = MultiFileReaderThreadPool.runningTaskNum.decrementAndGet()
        logDebug(s"[$taskId] Finished a task for file ${file.filePath} " +
          s"with $onFlightTasks tasks running in parallel")
      })
      runner
    }

    // Currently just add the files in order, we may consider doing something with the size of
    // the files in the future. ie try to start some of the larger files but we may not want
    // them all to be large
    for (i <- 0 until limit) {
      val file = inputFiles(i)
      logDebug(s"MultiFile reader using file $file")
      val runner = newTaskRunner(file)
      if (eager && !pool.isInstanceOf[ResourceBoundedThreadExecutor]) {
        val task = new PrefetchTask(runner)
        pool.execute(task)
        tasks.add(task)
      } else if (!keepReadsInOrder) {
        tasks.add(fcs.submit(runner))
      } else {
        // Add these in the order as we got them so that we can make sure
        // we process them in the same order as CPU would.
        tasks.add(pool.submit(runner))
      }
    }
    // queue up any left to add once others finish
    for (i <- limit until inputFiles.length) {
      val file = inputFiles(i)
      tasksToRun.enqueue(newTaskRunner(file))
    }
    filesToRead = inputFiles.length
    limit
  }

  // Each format should implement combineHMBs and canUseCombine if they support combining
  def combineHMBs(
      results: Array[HostMemoryBuffersWithMetaDataBase]): HostMemoryBuffersWithMetaDataBase = {
    require(results.size == 1,
        "Expected results to only have 1 element, this format doesn't support combining!")
    results.head
  }

  def canUseCombine: Boolean = false

  /**
   * File reading logic wrapped an async task which can be scheduled and executed in a
   * MemoryBoundedThreadExecutor.
   *
   * @param tc task context to use
   * @param file file to be read
   * @param conf the Configuration parameters
   * @param filters push down filters
   * @return AsyncRunner[HostMemoryBuffersWithMetaDataBase]
   */
  def getBatchRunner(
      tc: TaskContext,
      file: PartitionedFile,
      conf: Configuration,
      filters: Array[Filter]): AsyncRunner[HostMemoryBuffersWithMetaDataBase]

  /**
   * Decode HostMemoryBuffers in GPU
   * @param fileBufsAndMeta the file HostMemoryBuffer read from a PartitionedFile
   * @return an iterator of batches that were decoded
   */
  def readBatches(fileBufsAndMeta: HostMemoryBuffersWithMetaDataBase): Iterator[ColumnarBatch]

  /**
   * File format short name used for logging and other things to uniquely identity
   * which file format is being used.
   *
   * @return the file format short name
   */
  def getFileFormatShortName: String

  /**
   * Given a set of host buffers actually read have the GPU read them and update the
   * batchIter with the returned Columnar batches.
   */
  private def readBuffersToBatch(fileHostBuffers: HostMemoryBuffersWithMetaDataBase,
      addTaskIfNeeded: Boolean): Unit = {
    if (getNumRowsInHostBuffers(fileHostBuffers) == 0) {
      // Close the currentFileHostBuffers on the deck if it is the fileHostBuffers being passed
      // in, otherwise close the fileHostBuffers passed in. It assumes that we will always handle
      // the currentFileHostBuffers on the deck at first.
      if (currentFileHostBuffers.isDefined) {
        closeCurrentFileHostBuffers()
      } else {
        fileHostBuffers.close()
      }
      if (addTaskIfNeeded) addNextTaskIfNeeded()
    } else {
      val file = fileHostBuffers.partitionedFile.filePath
      batchIter = try {
        readBatches(fileHostBuffers)
      } catch {
        case e@(_: RuntimeException | _: IOException) if ignoreCorruptFiles =>
          // Skip the rest of this file and clear pending buffers before releasing them.
          currentFileHostBuffers = None
          withResource(fileHostBuffers) { _ =>
            logWarning(s"Skipped the corrupted file: $file", e)
            EmptyGpuColumnarBatchIterator
          }
      }
      // the data is copied to GPU so submit another task if we were limited
      if (addTaskIfNeeded) addNextTaskIfNeeded()
    }
  }

  // we have to check both the combine threshold and the batch size limits
  private def hasMetCombineThreshold(sizeInBytes: Long, numRows: Long): Boolean = {
    sizeInBytes >= combineConf.combineThresholdSize || sizeInBytes >= maxReadBatchSizeBytes ||
      numRows >= maxReadBatchSizeRows
  }

  // Unwrap RunnerResult to facilitate the combination of file buffers.
  private def convertAsyncResult(taskRet: RunnerResult): BufferInfo = {
    taskRet.releaseHook.foreach { callback =>
      taskRet.data match {
        // If the task result is empty, call the release callback ASAP.
        case bufWithMeta if bufWithMeta.bytesRead == 0 =>
          callback()
        // inject the release callback for deferred release
        case bufWithMeta =>
          bufWithMeta.addReleaseResourceCallback(callback)
      }
    }
    taskRet.data.setScheduleTime(taskRet.metrics.scheduleTimeMs)
    // A result that is only freed still counts, since its IO was done.
    taskRet.data.addRunnerMetrics(metrics)
    taskRet.data
  }

  /**
   * While there are files already read into host memory buffers, take up to
   * threshold size and append to the results ArrayBuffer.
   */
  private def readReadyFiles(
      initSize: Long,
      initNumRows: Long,
      results: ArrayBuffer[HostMemoryBuffersWithMetaDataBase]): Unit = {
    var takeMore = true
    var currSize = initSize
    var currNumRows = initNumRows
    while (takeMore && !hasMetCombineThreshold(currSize, currNumRows) && filesToRead > 0) {
      val hmbFuture = if (keepReadsInOrder) {
        tasks.poll()
      } else {
        val fut = fcs.poll()
        if (fut != null) {
          tasks.remove(fut)
        }
        fut
      }
      if (hmbFuture == null) {
        if (combineConf.combineWaitTime > 0) {
          // no more are ready, wait to see if any finish within wait time
          val taskResult = if (keepReadsInOrder) {
            tasks.poll().get(combineConf.combineWaitTime, TimeUnit.MILLISECONDS)
          } else {
            val fut = fcs.poll(combineConf.combineWaitTime, TimeUnit.MILLISECONDS)
            if (fut == null) {
              null
            } else {
              tasks.remove(fut)
              fut.get()
            }
          }
          if (taskResult == null) {
            // no more ready after waiting
            takeMore = false
          } else {
            val hmbAndMeta = convertAsyncResult(taskResult)
            results.append(hmbAndMeta)
            currSize += hmbAndMeta.memBuffersAndSizes.map(_.bytes).sum
            filesToRead -= 1
          }
        } else {
          // wait time is <= 0
          takeMore = false
        }
      } else {
        val hmbWithMeta = convertAsyncResult(hmbFuture.get())
        results.append(hmbWithMeta)
        currSize += hmbWithMeta.memBuffersAndSizes.map(_.bytes).sum
        currNumRows += hmbWithMeta.memBuffersAndSizes.map(_.numRows).sum
        filesToRead -= 1
      }
    }
  }

  private def getNextBuffersAndMetaAndCombine(): HostMemoryBuffersWithMetaDataBase = {
    var sizeRead = 0L
    var numRowsRead = 0L
    closeOnExcept(ArrayBuffer[HostMemoryBuffersWithMetaDataBase]()) { results =>
      readReadyFiles(0, 0, results)
      if (results.isEmpty) {
        // none were ready yet so wait as long as need for first one
        val hostBuffersWithMeta = if (keepReadsInOrder) {
          convertAsyncResult(tasks.poll().get())
        } else {
          val bufMetaFut = fcs.take()
          tasks.remove(bufMetaFut)
          convertAsyncResult(bufMetaFut.get())
        }
        // Own the result before inspecting its metadata, which may itself throw.
        results.append(hostBuffersWithMeta)
        sizeRead += hostBuffersWithMeta.memBuffersAndSizes.map(_.bytes).sum
        numRowsRead += hostBuffersWithMeta.memBuffersAndSizes.map(_.numRows).sum

        filesToRead -= 1
        // since we had to wait for one to be ready,
        // check if more are ready as well
        readReadyFiles(sizeRead, numRowsRead, results)
      }
      combineHMBs(results.toArray)
    }
  }

  private def getNextBuffersAndMetaSingleFile(): HostMemoryBuffersWithMetaDataBase = {
    val taskResult = if (keepReadsInOrder) {
      tasks.poll().get()
    } else {
      val bufMetaFut = fcs.take()
      tasks.remove(bufMetaFut)
      bufMetaFut.get()
    }
    filesToRead -= 1
    convertAsyncResult(taskResult)
  }

  private def getNextBuffersAndMeta(): HostMemoryBuffersWithMetaDataBase = {
    if (canUseCombine) {
      getNextBuffersAndMetaAndCombine()
    } else {
      getNextBuffersAndMetaSingleFile()
    }
  }

  /**
   * If we were combining host memory buffers and ran into the case we had to split them,
   * then we handle the left over ones first.
   */
  private def handleLeftOverCombineFiles(): HostMemoryBuffersWithMetaDataBase = {
    val leftOvers = combineLeftOverFiles.get
    // unset leftOverFiles because it will get reset in combineHMBs again if needed
    combineLeftOverFiles = None
    val fileBufsAndMeta = closeOnExcept(leftOvers) { _ =>
      closeOnExcept(ArrayBuffer[HostMemoryBuffersWithMetaDataBase]()) { results =>
        val curSize = leftOvers.map(_.memBuffersAndSizes.map(_.bytes).sum).sum
        val curNumRows = leftOvers.map(_.memBuffersAndSizes.map(_.numRows).sum).sum
        readReadyFiles(curSize, curNumRows, results)
        combineHMBs(leftOvers ++ results)
      }
    }

    TrampolineUtil.incBytesRead(inputMetrics, fileBufsAndMeta.bytesRead)
    // this is combine mode so input file shouldn't be used at all but update to
    // what would be closest so we at least don't have same file as last batch
    val inputFileToSet = fileBufsAndMeta.partitionedFile
    InputFileUtils.setInputFileBlock(
      inputFileToSet.filePath.toString(),
      inputFileToSet.start,
      inputFileToSet.length)
    fileBufsAndMeta
  }

  override def next(): Boolean = {
    unconsumedPrefetch = false
    NvtxRegistry.FILE_FORMAT_READ_BATCH {
      // submit async tasks if it is not done
      initAndStartReaders()

      // Execute the loop at least one time.
      var continue = true
      while (continue) {
        if (batchIter.hasNext) {
          // leave early we have something more to be read
          return true
        }

        // Temporary until we get more to read
        batchIter = EmptyGpuColumnarBatchIterator
        // if we have batch left from the last file read return it
        if (currentFileHostBuffers.isDefined) {
          readBuffersToBatch(currentFileHostBuffers.get, false)
        } else if (combineLeftOverFiles.isDefined) {
          // this means we already grabbed some while combining but something between
          // files was incompatible and couldn't be combined.
          val fileBufsAndMeta = handleLeftOverCombineFiles()
          readBuffersToBatch(fileBufsAndMeta, true)
        } else {
          if (filesToRead > 0 && !isDone) {
            // Filter time here includes the buffer time as well since those
            // happen in the same background threads. This is as close to wall
            // clock as we can get right now without further work.
            val bufTime = metrics.getOrElse(BUFFER_TIME, NoopMetric)
            val filterTime = metrics.getOrElse(FILTER_TIME, NoopMetric)
            val scheduleTime = metrics.getOrElse(SCHEDULE_TIME, NoopMetric)
            val bufGpuIdleTime = metrics.getOrElse(BUFFER_TIME_BUBBLE, NoopMetric)
            val filterGpuIdleTime = metrics.getOrElse(FILTER_TIME_BUBBLE, NoopMetric)
            val scheduleGpuIdleTime = metrics.getOrElse(SCHEDULE_TIME_BUBBLE, NoopMetric)

            val fileBufsAndMeta = {
              if (GpuMetric.isTimeMetric(bufTime) &&
                GpuMetric.isTimeMetric(filterTime) &&
                GpuMetric.isTimeMetric(bufGpuIdleTime) &&
                GpuMetric.isTimeMetric(filterGpuIdleTime)) {
                // Collect wall clock time and semaphore time
                val taskContext = TaskContext.get()
                require(taskContext != null, "TaskContext should not be null")

                val wallClockInc = new LocalGpuMetric()
                val gpuIdleTimeInc = new LocalGpuMetric()
                val ret = GpuMetric.gpuBubbleTime(gpuIdleTimeInc, Some(wallClockInc)) {
                  getNextBuffersAndMeta()
                }
                val filterPct = ret.getFilterTimePct
                val bufferPct = ret.getBufferTimePct
                val schedulePct = ret.getScheduleTimePct
                filterTime += (wallClockInc.value * filterPct).toLong
                bufTime += (wallClockInc.value * bufferPct).toLong
                scheduleTime += (wallClockInc.value * schedulePct).toLong
                filterGpuIdleTime += (gpuIdleTimeInc.value * filterPct).toLong
                bufGpuIdleTime += (gpuIdleTimeInc.value * bufferPct).toLong
                scheduleGpuIdleTime += (gpuIdleTimeInc.value * schedulePct).toLong
                ret
              } else {
                // Collect wall clock time only
                val startTime = System.nanoTime()
                val ret = getNextBuffersAndMeta()
                val blockedTime = System.nanoTime() - startTime
                filterTime += (blockedTime * ret.getFilterTimePct).toLong
                bufTime += (blockedTime * ret.getBufferTimePct).toLong
                scheduleTime += (blockedTime * ret.getScheduleTimePct).toLong
                ret
              }
            }

            TrampolineUtil.incBytesRead(inputMetrics, fileBufsAndMeta.bytesRead)
            val inputFileToSet = fileBufsAndMeta.partitionedFile
            InputFileUtils.setInputFileBlock(
              inputFileToSet.filePath.toString(),
              inputFileToSet.start,
              inputFileToSet.length)
            readBuffersToBatch(fileBufsAndMeta, true)
          } else {
            isDone = true
          }
        }

        val noPendingFiles = filesToRead == 0 && currentFileHostBuffers.isEmpty &&
          combineLeftOverFiles.isEmpty
        if (batchIter.hasNext || noPendingFiles || isDone) {
          continue = false
        }
      }
    }

    // NOTE: At this point, the task may not have yet acquired the semaphore if `batchReader` is
    // `EmptyBatchReader`. We are not acquiring the semaphore here since this next() is getting
    // called from the `PartitionReaderIterator` which implements a standard iterator pattern, and
    // advertises `hasNext` as false when we return false here. No downstream tasks should
    // try to call next after `hasNext` returns false, and any task that produces some kind of
    // data when `hasNext` is false is responsible to get the semaphore themselves.
    batchIter.hasNext
  }

  private def getNumRowsInHostBuffers(fileInfo: HostMemoryBuffersWithMetaDataBase): Long = {
    fileInfo.memBuffersAndSizes.map(_.numRows).sum
  }

  private def addNextTaskIfNeeded(): Unit = {
    if (tasksToRun.nonEmpty && !isDone) {
      val runner = tasksToRun.dequeue()
      if (!runner.isCancelled) {
        if (!keepReadsInOrder) {
          val futureRunner = fcs.submit(runner)
          tasks.add(futureRunner)
        } else {
          val threadPool = MultiFileReaderThreadPool.getOrCreateThreadPool(poolConf)
          tasks.add(threadPool.submit(runner))
        }
      }
    }
  }

  private def closeCurrentFileHostBuffers(): Unit = {
    currentFileHostBuffers.foreach { current =>
      current.close()
    }
    currentFileHostBuffers = None
  }

  private def collectForClose(
      task: Future[RunnerResult], buffers: ArrayBuffer[BufferInfo]): Unit = {
    // Do not interrupt file system operations. If completion wins, we still own the result.
    if ((!task.isDone && task.cancel(false)) || task.isCancelled) {
      task match {
        case rft: RapidsFutureTask[_] => rft.runner.cleanUpResult()
        case _ =>
      }
      return
    }
    val result = try {
      task.get()
    } catch {
      // A build failure or short circuit can leave the stream entirely unused. Only
      // discard speculative read failures, never errors converting or releasing results.
      case e: ExecutionException if unconsumedPrefetch && NonFatal(e.getCause) =>
        logDebug("Discarding failed read from an unconsumed prefetch", e)
        return
    }
    buffers += convertAsyncResult(result)
  }

  override def close(): Unit = {
    // this is more complicated because threads might still be processing files
    // in cases close got called early for like limit() calls
    isDone = true
    batchIter = EmptyGpuColumnarBatchIterator

    while (tasksToRun.nonEmpty) {
      tasksToRun.dequeue().cancel()
    }

    // clean up Async Readers being left over
    val needToClose = mutable.ArrayBuffer[BufferInfo]()
    currentFileHostBuffers.foreach(needToClose += _)
    currentFileHostBuffers = None
    combineLeftOverFiles.foreach(needToClose ++= _)
    combineLeftOverFiles = None
    closeOnExcept(needToClose) { _ =>
      var firstError: Throwable = null
      var task = tasks.poll()
      while (task != null) {
        try {
          collectForClose(task, needToClose)
        } catch {
          case t: Throwable =>
            if (firstError == null) {
              firstError = t
            } else if (firstError ne t) {
              firstError.addSuppressed(t)
            }
        }
        task = tasks.poll()
      }
      if (firstError != null) throw firstError
    }
    needToClose.safeClose()
  }
}

/**
 * The abstracted multi-file coalescing reading class, which tries to coalesce small
 * ColumnarBatch into a bigger ColumnarBatch according to maxReadBatchSizeRows,
 * maxReadBatchSizeBytes and the [[checkIfNeedToSplitDataBlock]].
 *
 * Please be note, this class is applied to below similar file format
 *
 * | HEADER |   -> optional
 * | block  |   -> repeated
 * | FOOTER |   -> optional
 *
 * The data driven:
 *
 * next() -> populateCurrentBlockChunk (try the best to coalesce ColumnarBatch)
 *        -> allocate a bigger HostMemoryBuffer for HEADER + the populated block chunks + FOOTER
 *        -> write header to HostMemoryBuffer
 *        -> launch tasks to copy the blocks to the HostMemoryBuffer
 *        -> wait all tasks finished
 *        -> write footer to HostMemoryBuffer
 *        -> decode the HostMemoryBuffer in the GPU
 *
 * @param conf                  Configuration
 * @param clippedBlocks         the block metadata from the original file that has been
 *                              clipped to only contain the column chunks to be read
 * @param partitionSchema       schema of partitions
 * @param maxReadBatchSizeRows  soft limit on the maximum number of rows the reader reads per batch
 * @param maxReadBatchSizeBytes soft limit on the maximum number of bytes the reader reads per batch
 * @param maxGpuColumnSizeBytes maximum number of bytes for a GPU column
 * @param targetBatchSizeBytes  the target size of a batch
 * @param skipReadEstimate      whether to ignore the schema based GPU memory estimate for a batch
 * @param poolConf              the thread pool configuration
 * @param execMetrics           metrics
 */
abstract class MultiFileCoalescingPartitionReaderBase(
    conf: Configuration,
    clippedBlocks: Seq[SingleDataBlockInfo],
    partitionSchema: StructType,
    maxReadBatchSizeRows: Integer,
    maxReadBatchSizeBytes: Long,
    targetBatchSizeBytes: Long,
    maxGpuColumnSizeBytes: Long,
    skipReadEstimate: Boolean,
    poolConf: ThreadPoolConf,
    execMetrics: Map[String, GpuMetric]) extends FilePartitionReaderBase(conf, execMetrics)
    with MultiFileReaderFunctions {

  private val blockIterator: BufferedIterator[SingleDataBlockInfo] =
    clippedBlocks.iterator.buffered
  private[this] val inputMetrics = TaskContext.get.taskMetrics().inputMetrics

  /**
   * A group of blocks in one coalesced read that have the same file path.
   * This may be a subset of all blocks in that file.
   */
  protected final class FileBlockGroup(
      val filePath: Path,
      val blocks: Seq[SingleDataBlockInfo]) {
    val numRows: Long = blocks.foldLeft(0L)(_ + _.dataBlock.getRowCount)
  }

  /**
   * A file block group and the partition value for that group.
   */
  protected final class FileBlockGroupWithPartition(
      val fileBlockGroup: FileBlockGroup,
      val partitionValue: InternalRow)

  /**
   * Blocks for one coalesced read, grouped by file path.
   * rowsPerPartition and allPartValues are derived from groupsByFile values.
   */
  protected final class FileMajorBlockChunk private(
      val groupsByFile: LinkedHashMap[Path, FileBlockGroupWithPartition]) {
    val rowsPerPartition: Array[Long] =
      groupsByFile.values.map(_.fileBlockGroup.numRows).toArray
    val allPartValues: Array[InternalRow] =
      groupsByFile.values.map(_.partitionValue).toArray
    def isEmpty: Boolean = groupsByFile.isEmpty

    def filterFiles(includedFiles: Path => Boolean): FileMajorBlockChunk = {
      val filtered = LinkedHashMap[Path, FileBlockGroupWithPartition]()
      groupsByFile.foreach { case (path, group) =>
        if (includedFiles(path)) {
          filtered += path -> group
        }
      }
      new FileMajorBlockChunk(filtered)
    }
  }

  protected object FileMajorBlockChunk {
    def empty: FileMajorBlockChunk =
      new FileMajorBlockChunk(LinkedHashMap.empty[Path, FileBlockGroupWithPartition])

    /**
     * Builds a chunk by grouping the given blocks by file path.
     * rowsPerPartition and allPartValues are computed from the groups.
     */
    def fromBlocks(blocks: Seq[SingleDataBlockInfo]): FileMajorBlockChunk = {
      val blocksByFile = LinkedHashMap[Path, ArrayBuffer[SingleDataBlockInfo]]()
      blocks.foreach { block =>
        blocksByFile.getOrElseUpdate(block.filePath, new ArrayBuffer[SingleDataBlockInfo]) += block
      }

      val groupsByFile = LinkedHashMap[Path, FileBlockGroupWithPartition]()

      blocksByFile.foreach { case (filePath, fileBlocks) =>
        val groupedBlocks = fileBlocks.toSeq
        val partitionValue = groupedBlocks.head.partitionValues
        require(groupedBlocks.forall(_.partitionValues == partitionValue),
          s"Blocks from the same file must share partition values: $filePath")
        val group = new FileBlockGroup(filePath, groupedBlocks)
        groupsByFile += filePath -> new FileBlockGroupWithPartition(group, partitionValue)
      }

      new FileMajorBlockChunk(groupsByFile)
    }
  }

  protected case class CurrentChunkMeta(
    clippedSchema: SchemaBase,
    readSchema: StructType,
    currentChunk: FileMajorBlockChunk,
    extraInfo: ExtraInfo) {
    def rowsPerPartition: Array[Long] = currentChunk.rowsPerPartition
    def allPartValues: Array[InternalRow] = currentChunk.allPartValues
  }

  /**
   * To check if the next block will be split into another ColumnarBatch
   *
   * @param currentBlockInfo current SingleDataBlockInfo
   * @param nextBlockInfo    next SingleDataBlockInfo
   * @return true: split the next block into another ColumnarBatch and vice versa
   */
  def checkIfNeedToSplitDataBlock(
      currentBlockInfo: SingleDataBlockInfo,
      nextBlockInfo: SingleDataBlockInfo): Boolean

  /**
   * Calculate the output size according to the block chunks and the schema, and the
   * estimated output size will be used as the initialized size of allocating HostMemoryBuffer
   *
   * Please be note, the estimated size should be at least equal to size of HEAD + Blocks + FOOTER
   *
   * @param batchContext the batch building context
   * @return Long, the estimated output size
   */
  def calculateEstimatedBlocksOutputSize(batchContext: BatchContext): Long

  /**
   * Calculate the final block output size which will be used to decide
   * if re-allocate HostMemoryBuffer
   *
   * There is no need to re-calculate the block size, just calculate the footer size and
   * plus footerOffset.
   *
   * If the size calculated by this function is bigger than the one calculated
   * by calculateEstimatedBlocksOutputSize, then it will cause HostMemoryBuffer re-allocating, and
   * cause the performance issue.
   *
   * @param footerOffset footer offset
   * @param blocks       blocks to be evaluated
   * @param batchContext the batch building context
   * @return the output size
   */
  def calculateFinalBlocksOutputSize(footerOffset: Long, blocks: collection.Seq[DataBlockBase],
      batchContext: BatchContext): Long

  /**
   * The sub-class must implement the real file reading logic in an AsyncRunner
   * which will be running in a MemoryBoundedThreadExecutor. Currently, the batch runners
   * are all unbounded, since the memory buffer has already been allocated.
   *
   * @param tc task context to use
   * @param file file to be read
   * @param outhmb the sliced HostMemoryBuffer to hold the blocks, and the implementation
   *               is in charge of closing it in sub-class
   * @param blocks blocks meta info to specify which blocks to be read
   * @param offset used as the offset adjustment
   * @param batchContext the batch building context
   * @return AsyncRunner[(Seq[DataBlockBase], Long)], which will be submitted to a
   *         MemoryBoundedThreadExecutor, and the task will return a tuple result and
   *         result._1 is block meta info with the offset adjusted
   *         result._2 is the bytes read
   */
  def getBatchRunner(
      tc: TaskContext,
      file: Path,
      outhmb: HostMemoryBuffer,
      blocks: ArrayBuffer[DataBlockBase],
      offset: Long,
      batchContext: BatchContext): AsyncRunner[(Seq[DataBlockBase], Long)]

  /**
   * File format short name used for logging and other things to uniquely identity
   * which file format is being used.
   *
   * @return the file format short name
   */
  def getFileFormatShortName: String

  /**
   * Sent host memory to GPU to decode
   *
   * @param dataBuffer the data which can be decoded in GPU
   * @param dataSize data size
   * @param clippedSchema the clipped schema
   * @param readSchema the expected schema
   * @param extraInfo the extra information for specific file format
   * @return Table
   */
  def readBufferToTablesAndClose(dataBuffer: HostMemoryBuffer,
      dataSize: Long,
      clippedSchema: SchemaBase,
      readSchema: StructType,
      extraInfo: ExtraInfo): GpuDataProducer[Table]

  /**
   * Write a header for a specific file format. If there is no header for the file format,
   * just ignore it and return 0
   *
   * @param buffer where the header will be written
   * @param batchContext the batch building context
   * @return how many bytes written
   */
  def writeFileHeader(buffer: HostMemoryBuffer, batchContext: BatchContext): Long

  /**
   * Writer a footer for a specific file format. If there is no footer for the file format,
   * just return (hmb, offset)
   *
   * Please be note, some file formats may re-allocate the HostMemoryBuffer because of the
   * estimated initialized buffer size may be a little smaller than the actual size. So in
   * this case, the hmb should be closed in the implementation.
   *
   * @param buffer         The buffer holding (header + data blocks)
   * @param bufferSize     The total buffer size which equals to size of (header + blocks + footer)
   * @param footerOffset   Where begin to write the footer
   * @param blocks         The data block meta info
   * @param batchContext   The batch building context
   * @return the buffer and the buffer size
   */
  def writeFileFooter(buffer: HostMemoryBuffer, bufferSize: Long, footerOffset: Long,
      blocks: Seq[DataBlockBase], batchContext: BatchContext): (HostMemoryBuffer, Long)

  /**
   * Return a batch context which will be shared during the process of building a memory file,
   * aka with the following APIs.
   *   - calculateEstimatedBlocksOutputSize
   *   - writeFileHeader
   *   - getBatchRunner
   *   - calculateFinalBlocksOutputSize
   *   - writeFileFooter
   * It is useful when something is needed by some or all of the above APIs.
   * Children can override this to return a customized batch context.
   * @param chunkedBlocks mapping of file path to data blocks
   * @param clippedSchema schema info
   */
  protected def createBatchContext(
      chunkedBlocks: mutable.LinkedHashMap[Path, ArrayBuffer[DataBlockBase]],
      clippedSchema: SchemaBase): BatchContext = {
    new BatchContext(chunkedBlocks, clippedSchema)
  }

  /**
   * A callback to finalize the output batch. The batch returned will be the final
   * output batch of the reader's "get" method.
   *
   * @param batch the batch after decoding, adding partitioned columns.
   * @param extraInfo the corresponding extra information of the input batch.
   * @return the finalized columnar batch.
   */
  protected def finalizeOutputBatch(
      batch: ColumnarBatch,
      extraInfo: ExtraInfo): ColumnarBatch = {
    // Equivalent to returning the input batch directly.
    GpuColumnVector.incRefCounts(batch)
  }

  override def next(): Boolean = {
    if (batchIter.hasNext) {
      return true
    }
    batchIter = EmptyGpuColumnarBatchIterator
    // Row-level deletes can empty a batch while later row groups still contain live rows.
    while (!batchIter.hasNext && !isDone) {
      if (!blockIterator.hasNext) {
        isDone = true
      } else {
        batchIter = readBatch()
      }
    }

    // NOTE: At this point, the task may not have yet acquired the semaphore if `batchReader` is
    // `EmptyColumnarBatchReader`.
    // We are not acquiring the semaphore here since this next() is getting called from
    // the `PartitionReaderIterator` which implements a standard iterator pattern, and
    // advertises `hasNext` as false when we return false here. No downstream tasks should
    // try to call next after `hasNext` returns false, and any task that produces some kind of
    // data when `hasNext` is false is responsible to get the semaphore themselves.
    batchIter.hasNext
  }

  /**
   * You can reset the target batch size if needed for splits...
   */
  def startNewBufferRetry: Unit = ()

  /**
   * Hook called when one or more files in the current chunk were skipped during
   * `readPartFiles` (e.g., due to ignoreMissingFiles or ignoreCorruptFiles) so
   * subclasses can refresh per-file metadata derived from [[CurrentChunkMeta.currentChunk]]
   * before [[prepareForDecode]] runs. Before this hook is invoked, `meta.extraInfo` is
   * refreshed from the first surviving block (closing the previous `extraInfo` if replaced).
   * Default implementation returns the meta unchanged.
   */
  protected def onChunkFilesUpdated(meta: CurrentChunkMeta): CurrentChunkMeta = meta

  /**
   * Hook called after the copy phase (readPartFiles) completes, before GPU decode.
   * Subclasses override to perform additional per-batch preparation using the copied buffer
   * The returned [[CurrentChunkMeta]] replaces the input for all subsequent decode operations.
   * Default implementation returns the meta unchanged.
   */
  protected def prepareForDecode(meta: CurrentChunkMeta): CurrentChunkMeta = meta

  /**
   * Hook called when constructing the partition-values iterator to determine the number of
   * alive rows per partition after any row-level filtering (e.g. filtering deleted rows).
   * Subclasses override to adjust the given raw row counts.
   * Default implementation returns rawRowsPerPartition unchanged.
   *
   * [[prepareForDecode]] must be called before this method so that any subclass hooks populated
   * necessary metadata in [[CurrentChunkMeta]].
   *
   * @param rawRowsPerPartition raw row counts per partition from batch assembly
   * @param allPartValues partition values per partition entry
   * @param extraInfo extra info for the current batch (may be cast to a subtype)
   */
  protected def getRowsPerPartition(
      rawRowsPerPartition: Array[Long],
      allPartValues: Array[InternalRow],
      extraInfo: ExtraInfo): Array[Long] = rawRowsPerPartition

  private def readBatch(): Iterator[ColumnarBatch] = {
    NvtxRegistry.FILE_FORMAT_READ_BATCH {
      val currentChunkMeta = populateCurrentBlockChunk()
      val (batchIter, effectiveMeta, effectiveRows) = readBatchData(currentChunkMeta)
      new GpuColumnarBatchWithPartitionValuesIterator(batchIter, effectiveMeta.allPartValues,
        effectiveRows,
        partitionSchema, maxGpuColumnSizeBytes).map { withParts =>
        withResource(withParts) { _ =>
          finalizeOutputBatch(withParts, effectiveMeta.extraInfo)
        }
      }
    }
  }

  /**
   * Reads the data for the current batch and returns a triple of (batch iterator,
   * effective [[CurrentChunkMeta]], effective rows-per-partition). The effective meta
   * reflects any changes made by [[prepareForDecode]], and the rows-per-partition array
   * is the result of [[getRowsPerPartition]] so callers do not need to invoke it again.
   */
  private def readBatchData(
      meta: CurrentChunkMeta): (Iterator[ColumnarBatch], CurrentChunkMeta, Array[Long]) = {
    if (meta.clippedSchema.isEmpty) {
      // not reading any data, so return a degenerate ColumnarBatch with the row count.
      // Still call prepareForDecode so subclass hooks are available to getRowsPerPartition.
      val decodeMeta = prepareForDecode(meta)
      // Compute effective row count.
      val effectiveRowsPerPartition = getRowsPerPartition(
        decodeMeta.rowsPerPartition, decodeMeta.allPartValues, decodeMeta.extraInfo)
      val iter = try {
        // Cap each batch like a decoded one. Partition columns are added to every batch later.
        val outputSchema = StructType(decodeMeta.readSchema.fields ++ partitionSchema.fields)
        GpuNullBatchIterator(decodeMeta.readSchema, effectiveRowsPerPartition.sum,
          GpuNullBatchIterator.maxRows(outputSchema, maxReadBatchSizeRows, targetBatchSizeBytes))
      } finally {
        // No decode phase in the empty-schema path, so close extraInfo resources directly.
        decodeMeta.extraInfo.close()
      }
      (iter, decodeMeta, effectiveRowsPerPartition)
    } else {
      val colTypes = meta.readSchema.fields.map(f => f.dataType)
      if (meta.currentChunk.isEmpty) {
        (CachedGpuBatchIterator(EmptyTableReader, colTypes), meta, meta.rowsPerPartition)
      } else {
        val (dataBufferOpt, effectiveChunk) = readPartFiles(meta.currentChunk, meta.clippedSchema)
        dataBufferOpt match {
          case Some(dataBuffer) if dataBuffer.length > 0 =>
            val decodeMeta = closeOnExcept(dataBuffer) { _ =>
              val updatedMeta = if (effectiveChunk eq meta.currentChunk) {
                meta
              } else {
                val firstSurvivingBlock = effectiveChunk.groupsByFile.valuesIterator.next()
                  .fileBlockGroup.blocks.head
                val refreshedMeta = if (firstSurvivingBlock.extraInfo eq meta.extraInfo) {
                  meta.copy(currentChunk = effectiveChunk)
                } else {
                  meta.extraInfo.close()
                  meta.copy(
                    currentChunk = effectiveChunk,
                    extraInfo = firstSurvivingBlock.extraInfo)
                }
                onChunkFilesUpdated(refreshedMeta)
              }
              prepareForDecode(updatedMeta)
            }
            val effectiveRows = getRowsPerPartition(
              decodeMeta.rowsPerPartition, decodeMeta.allPartValues, decodeMeta.extraInfo)
            startNewBufferRetry
            val iter = RmmRapidsRetryIterator.withRetryNoSplit(
                Seq[AutoCloseable](dataBuffer, decodeMeta.extraInfo)) { _ =>
              val dataBuf = dataBuffer.getDataHostBuffer()
              val tableReader = readBufferToTablesAndClose(dataBuf, dataBuf.getLength,
                decodeMeta.clippedSchema, decodeMeta.readSchema, decodeMeta.extraInfo)
              CachedGpuBatchIterator(tableReader, colTypes)
            }
            (iter, decodeMeta, effectiveRows)
          case maybeBuf =>
            maybeBuf.foreach(_.close())
            meta.extraInfo.close()
            val emptyMeta = meta.copy(currentChunk = FileMajorBlockChunk.empty)
            (CachedGpuBatchIterator(EmptyTableReader, colTypes), emptyMeta,
              emptyMeta.rowsPerPartition)
        }
      }
    }
  }

  /**
   * Read all data blocks into HostMemoryBuffer
   * @param chunk the file-major data blocks to be read
   * @param clippedSchema the clipped schema is used to calculate the estimated output size
   * @return the optional HostMemoryBuffer (None if all files were skipped) and the
   *         effective chunk containing only files whose blocks were copied
   */
  private def readPartFiles(
      chunk: FileMajorBlockChunk,
      clippedSchema: SchemaBase): (Option[SpillableHostBuffer], FileMajorBlockChunk) = {

    NvtxIdWithMetrics(NvtxRegistry.BUFFER_FILE_SPLIT, metrics("bufferTime")) {
      val filesAndBlocks = LinkedHashMap[Path, ArrayBuffer[DataBlockBase]]()
      chunk.groupsByFile.foreach { case (file, groupWithPartition) =>
        val group = groupWithPartition.fileBlockGroup
        val dataBlocks = new ArrayBuffer[DataBlockBase](group.blocks.size)
        group.blocks.foreach { block =>
          dataBlocks += block.dataBlock
        }
        filesAndBlocks += file -> dataBlocks
      }
      val tasks = new java.util.ArrayList[Future[AsyncResult[(Seq[DataBlockBase], Long)]]]()

      val batchContext = createBatchContext(filesAndBlocks, clippedSchema)
      // First, estimate the output file size for the initial allocating.
      //   the estimated size should be >= size of HEAD + Blocks + FOOTER
      val initTotalSize = calculateEstimatedBlocksOutputSize(batchContext)
      val initBuf = withRetryNoSplit[HostMemoryBuffer] {
        HostMemoryBuffer.allocate(initTotalSize)
      }
      val readResult = closeOnExcept(initBuf) { hmb =>
        // Second, write header
        var offset = writeFileHeader(hmb, batchContext)

        val allOutputBlocks = scala.collection.mutable.ArrayBuffer[DataBlockBase]()
        val tc = TaskContext.get
        val threadPool = MultiFileReaderThreadPool.getOrCreateThreadPool(poolConf)
        filesAndBlocks.foreach { case (file, blocks) =>
          val fileBlockSize = blocks.map(_.getBlockSize).sum
          // use a single buffer and slice it up for different files if we need
          val outLocal = hmb.slice(offset, fileBlockSize)
          // Third, copy the blocks for each file in parallel using background threads
          val runner = getBatchRunner(tc, file, outLocal, blocks, offset, batchContext)
          MultiFileReaderUtils.attachFilePathToMissingFile(runner, file)
          tasks.add(threadPool.submit(runner))
          offset += fileBlockSize
        }

        val fileIter = filesAndBlocks.keysIterator
        var skippedFiles: mutable.HashSet[Path] = null
        for (future <- tasks.asScala) {
          val file = fileIter.next()
          val (blocks, bytesRead) = future.get().data
          if (blocks.nonEmpty) {
            allOutputBlocks ++= blocks
          } else {
            if (skippedFiles == null) {
              skippedFiles = new mutable.HashSet[Path]()
            }
            skippedFiles += file
          }
          TrampolineUtil.incBytesRead(inputMetrics, bytesRead)
        }

        if (allOutputBlocks.isEmpty) {
          hmb.close()
          None
        } else {
          val effectiveChunk = if (skippedFiles == null) {
            chunk
          } else {
            chunk.filterFiles(file => !skippedFiles.contains(file))
          }
          // Fourth, calculate the final buffer size
          val finalBufferSize = calculateFinalBlocksOutputSize(offset, allOutputBlocks.toSeq,
            batchContext)

          Some((hmb, finalBufferSize, offset, allOutputBlocks.toSeq, effectiveChunk))
        }
      }

      readResult match {
        case None =>
          (None, FileMajorBlockChunk.empty)
        case Some((buffer, bufferSize, footerOffset, outBlocks, effectiveChunk)) =>
          // The footer size can change vs the initial estimated because we are combining more
          // blocks and offsets are larger, check to make sure we allocated enough memory before
          // writing. Not sure how expensive this is, we could throw exception instead if the
          // written size comes out > then the estimated size.
          var buf: HostMemoryBuffer = buffer
          val totalBufferSize = if (bufferSize > initTotalSize) {
            // Just ensure to close buffer when there is an exception
            closeOnExcept(buffer) { _ =>
              logWarning(s"The original estimated size $initTotalSize is too small, " +
                s"reallocating and copying data to bigger buffer size: $bufferSize")
            }
            // Copy the old buffer to a new allocated bigger buffer and close the old buffer
            buf = withResource(buffer) { _ =>
              withResource(new HostMemoryInputStream(buffer, footerOffset)) { in =>
                // realloc memory and copy
                val newBuf = withRetryNoSplit[HostMemoryBuffer] {
                  HostMemoryBuffer.allocate(bufferSize)
                }
                closeOnExcept(newBuf) { newhmb =>
                  withResource(new HostMemoryOutputStream(newhmb)) { out =>
                    IOUtils.copy(in, out)
                  }
                  newhmb
                }
              }
            }
            bufferSize
          } else {
            initTotalSize
          }

          // Fifth, write footer,
          // The implementation should be in charge of closing buf when there is an exception
          // thrown, Closing the original buf and returning a new allocated buffer is allowed,
          // but there is no reason to do that.
          // If you have to do this, please think about to add other abstract methods first.
          val (finalBuffer, finalBufferSize) = writeFileFooter(buf, totalBufferSize, footerOffset,
            outBlocks, batchContext)

          closeOnExcept(finalBuffer) { _ =>
            // triple check we didn't go over memory
            if (finalBufferSize > totalBufferSize) {
              throw new QueryExecutionException(s"Calculated buffer size $totalBufferSize is to " +
                s"small, actual written: ${finalBufferSize}")
            }
          }
          logDebug(s"$getFileFormatShortName Coalescing reading estimates the initTotalSize:" +
            s" $initTotalSize, and the true size: $finalBufferSize")
          val spillableBuf = SpillableHostBuffer(finalBuffer,
            finalBufferSize,
            SpillPriorities.ACTIVE_BATCHING_PRIORITY)
          (Some(spillableBuf), effectiveChunk)
      }
    }
  }

  /**
   * Populate block chunk with meta info according to maxReadBatchSizeRows
   * and maxReadBatchSizeBytes
   *
   * @return [[CurrentChunkMeta]]
   */
  protected def populateCurrentBlockChunk(): CurrentChunkMeta = {
    val currentChunk = new ArrayBuffer[SingleDataBlockInfo]
    var numRows: Long = 0
    var numBytes: Long = 0
    var numChunkBytes: Long = 0
    var currentFile: Path = null
    var currentClippedSchema: SchemaBase = null
    var currentReadSchema: StructType = null
    var currentDataBlock: SingleDataBlockInfo = null
    var extraInfo: ExtraInfo = null

    @tailrec
    def readNextBatch(): Unit = {
      if (blockIterator.hasNext) {
        if (currentFile == null) {
          // first time of readNextBatch
          currentDataBlock = blockIterator.head
          currentFile = blockIterator.head.filePath
          currentClippedSchema = blockIterator.head.schema
          currentReadSchema = blockIterator.head.readSchema
          extraInfo = blockIterator.head.extraInfo
        }

        val peekedRowCount = blockIterator.head.dataBlock.getRowCount
        if (peekedRowCount > Integer.MAX_VALUE) {
          throw new UnsupportedOperationException("Too many rows in split")
        }

        if (numRows == 0 || numRows + peekedRowCount <= maxReadBatchSizeRows) {
          val estimatedBytes = if (skipReadEstimate) {
            0L
          } else {
            GpuBatchUtils.estimateGpuMemory(currentReadSchema, peekedRowCount)
          }
          if (numBytes == 0 || numBytes + estimatedBytes <= maxReadBatchSizeBytes) {
            // only care to check if we are actually adding in the next chunk
            if (currentFile != blockIterator.head.filePath) {
              // check if need to split next data block into another ColumnarBatch
              if (checkIfNeedToSplitDataBlock(currentDataBlock, blockIterator.head)) {
                logInfo(s"splitting ${blockIterator.head.filePath} into another batch!")
                return
              }
              currentFile = blockIterator.head.filePath
              currentClippedSchema = blockIterator.head.schema
              currentReadSchema = blockIterator.head.readSchema
              currentDataBlock = blockIterator.head
            }

            val nextBlock = blockIterator.next()
            currentChunk += nextBlock
            numRows += currentChunk.last.dataBlock.getRowCount
            numChunkBytes += currentChunk.last.dataBlock.getReadDataSize
            numBytes += estimatedBytes
            readNextBatch()
          }
        }
      }
    }
    readNextBatch()
    val fileMajorChunk = FileMajorBlockChunk.fromBlocks(currentChunk.toSeq)
    logDebug(s"Loaded $numRows rows from ${getFileFormatShortName}. " +
      s"${getFileFormatShortName} bytes read: $numChunkBytes. Estimated GPU bytes: $numBytes. " +
      s"Number of partition entries: ${fileMajorChunk.allPartValues.length}")
    CurrentChunkMeta(currentClippedSchema, currentReadSchema, fileMajorChunk, extraInfo)
  }
}
