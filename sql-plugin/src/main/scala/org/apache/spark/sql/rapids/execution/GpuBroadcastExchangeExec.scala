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

package org.apache.spark.sql.rapids.execution

import java.io._
import java.util.UUID
import java.util.concurrent._
import java.util.concurrent.atomic.AtomicInteger

import scala.collection.mutable
import scala.concurrent.ExecutionContext
import scala.ref.WeakReference
import scala.util.control.NonFatal

import ai.rapids.cudf.{ContiguousTable, HostMemoryBuffer, JCudfSerialization}
import ai.rapids.cudf.JCudfSerialization.HostConcatResult
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.GpuMetric._
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.lore.{GpuLoreDumpRDD, SimpleRDD}
import com.nvidia.spark.rapids.lore.GpuLore.LORE_DUMP_RDD_TAG
import com.nvidia.spark.rapids.shims.{BroadcastExchangeShims, ShimBroadcastExchangeLike, ShimUnaryExecNode, SparkShimImpl}
import com.nvidia.spark.rapids.spill.{SpillableBroadcastHostHandle, SpillFramework}

import org.apache.spark.{MapOutputStatistics, SparkException}
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.internal.Logging
import org.apache.spark.launcher.SparkLauncher
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, Expression}
import org.apache.spark.sql.catalyst.plans.logical.Statistics
import org.apache.spark.sql.catalyst.plans.physical.{BroadcastMode, BroadcastPartitioning, Partitioning}
import org.apache.spark.sql.execution.{ExecSubqueryExpression, SparkPlan, SQLExecution}
import org.apache.spark.sql.execution.exchange.{BroadcastExchangeExec, Exchange}
import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, BroadcastNestedLoopJoinExec}
import org.apache.spark.sql.execution.metric.SQLMetrics
import org.apache.spark.sql.internal.{SQLConf, StaticSQLConf}
import org.apache.spark.sql.rapids.GpuBroadcastCleanerListener
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Class that is used to broadcast results (a contiguous host batch) to executors.
 *
 * This is instantiated in the driver, serialized to an output stream provided by Spark
 * to broadcast, and deserialized on the executor. Because Spark closes `AutoCloseable` broadcast
 * results after spilling to disk, this class does not subclass `AutoCloseable`. Instead
 * `closeInternal` frees a copy, at the points its own doc lists.
 *
 * @param data host data populated for a broadcast that has column, otherwise it is null.
 *             It is transient because we want the executor to deserialize its `data` from Spark's
 *             torrent-backed input stream.
 * @param output used to find the schema for this broadcast batch
 * @param numRows number of rows for this broadcast batch
 * @param dataLen size in bytes for this broadcast batch
 */
// scalastyle:off no.finalize
@SerialVersionUID(100L)
class SerializeConcatHostBuffersDeserializeBatch(
    @transient private[execution] var data: BroadcastHostData,
    output: Seq[Attribute],
    var numRows: Int,
    var dataLen: Long)
  extends Serializable with Logging {
  @transient private var dataTypes = output.map(_.dataType).toArray

  // used for memoization of deserialization to GPU on Executor
  @transient private var batchInternal: SpillableColumnarBatch = null
  // executor-local cache for build-side hash join state
  @transient private var hashBuildCacheInternal: HashBuildCache = null
  // Serializes building the GPU batch. GPU work must not hold this object's monitor, because
  // `doWriteObject` needs the monitor while Spark holds its memory manager lock.
  // Lock order: `materializeLock`, then this object's monitor.
  @transient private lazy val materializeLock = new Object
  // Set by `closeInternal` as it detaches the fields. Read under this object's monitor, so that
  // a reader fails instead of answering with no columns from the detached fields.
  @transient private var closed = false

  // Called holding this object's monitor.
  private def checkOpen(): Unit = {
    if (closed) {
      throw new IllegalStateException("attempting to use a closed broadcast")
    }
  }

  private def maybeGpuBatch: Option[SpillableColumnarBatch] = {
    checkOpen()
    Option(batchInternal)
  }

  // Visible to tests in this package.
  private[execution] def hashBuildCache: HashBuildCache = this.synchronized {
    checkOpen()
    if (hashBuildCacheInternal == null) {
      hashBuildCacheInternal = new HashBuildCache
    }
    hashBuildCacheInternal
  }

  /**
   * The GPU batch, built from `data` by the first caller. `data` is kept after the GPU batch is
   * built, so that `doWriteObject` and `hostBatch` never need the GPU.
   */
  def batch: SpillableColumnarBatch = this.synchronized(maybeGpuBatch).getOrElse {
    materializeLock.synchronized {
      this.synchronized(maybeGpuBatch).getOrElse(NvtxRegistry.BROADCAST_MANIFEST_BATCH {
        val spillable = buildGpuBatch()
        this.synchronized {
          batchInternal = spillable
        }
        spillable
      })
    }
  }

  /**
   * Build the GPU batch from `data`. Called by `batch` while holding `materializeLock` but not
   * this object's monitor. Protected for tests that pause it.
   */
  protected def buildGpuBatch(): SpillableColumnarBatch = {
    if (data == null || data.getTableHeader.getNumColumns == 0) {
      // If `data` is null or there are no columns, this is a rows-only batch
      SpillableColumnarBatch(
        new ColumnarBatch(Array.empty, numRows),
        SpillPriorities.ACTIVE_BATCHING_PRIORITY)
    } else if (data.getTableHeader.getNumRows == 0) {
      // If we have columns but no rows, we can use the emptyBatchFromTypes optimization
      SpillableColumnarBatch(
        GpuColumnVector.emptyBatchFromTypes(dataTypes),
        SpillPriorities.ACTIVE_BATCHING_PRIORITY)
    } else {
      // Regular GPU batch with rows/cols
      SpillableColumnarBatch(
        data.toContiguousTable,
        dataTypes,
        SpillPriorities.ACTIVE_BATCHING_PRIORITY)
    }
  }

  /**
   * Create host columnar batches from the serialized host buffers. This method can be safely
   * called in both driver node and executor nodes. For now, it is used on the driver side for
   * reusing GPU broadcast results in the CPU.
   *
   * NOTE: The caller is responsible to release these host columnar batches.
   */
  def hostBatch: ColumnarBatch = {
    // Build without this object's monitor, which eviction waits for while Spark holds its
    // memory manager lock: a copy on disk is read back into a new host buffer.
    withHostData { held =>
      NvtxRegistry.BROADCAST_MANIFEST_BATCH {
        if (held == null) {
          new ColumnarBatch(Array.empty, numRows)
        } else {
          held.toHostBatch(dataTypes)
        }
      }
    }
  }

  /**
   * Run `body` on `data`, or on null when there is none, holding a reference to it but not this
   * object's monitor. The reference keeps `closeInternal` from freeing `data` while `body` runs.
   */
  private def withHostData[T](body: BroadcastHostData => T): T = {
    val held = this.synchronized {
      checkOpen()
      if (data == null) null else data.incRefCount()
    }
    withResource(held)(body)
  }

  /**
   * Create the backend provider that lets a broadcast hash join choose between an on-demand
   * hash build and a reusable hash table built from this executor's broadcast data.
   *
   * Each broadcast hash join task calls this once before processing its stream partition. The
   * provider identifies reusable state by the build-side projection, join keys, and null semantics.
   * It records probe demand for the current join and stage attempt, and lazily builds or acquires
   * the executor-shared native hash table only if the join selects the broadcast side. Creating the
   * provider resolves the GPU broadcast batch but does not construct the native hash table.
   *
   * @param demandId identifies the join and stage attempt whose probe work is accumulated
   * @return the provider used to select and acquire a hash-probe backend for each stream batch
   */
  def createCachedHashBackendProvider(
      side: GpuBuildSide,
      demandId: HashBuildDemandId,
      sourceProjection: Seq[Seq[Expression]],
      boundBuiltKeys: Seq[GpuExpression],
      compareNullsEqual: Boolean,
      filterOutNulls: Boolean,
      prepareBatch: Option[ColumnarBatch => ColumnarBatch],
      metrics: HashBuildMetrics): HashBackendProvider = {
    // Resolve the broadcast batch before capturing it in the build closure.
    val buildBatch = batch
    val key = HashBuildKey.fromExpressions(
      sourceProjection, boundBuiltKeys, compareNullsEqual, filterOutNulls)
    new CachedHashBackendProvider(
      side,
      HashBuildPlanner.hasNumericKeys(boundBuiltKeys),
      demandId,
      hashBuildCache,
      key,
      isFiltered => HashBuildFactory.create(
        buildBatch, boundBuiltKeys, compareNullsEqual, filterOutNulls, prepareBatch, isFiltered),
      metrics)
  }

  private def writeObject(out: ObjectOutputStream): Unit = {
    doWriteObject(out)
  }

  private def readObject(in: ObjectInputStream): Unit = {
    doReadObject(in)
  }

  /**
   * doWriteObject is invoked from both the driver, when it is trying to write
   * a collected broadcast result on an stream to torrent broadcast to executors, and also
   * when the executor MemoryStore evicts a "broadcast_[id]" block to make room in host memory.
   *
   * The driver will have `data` populated on construction and the executor will deserialize
   * the object and, as part of the deserialization, invoke `doReadObject`.
   * This will populate `data` before any task has had a chance to call `.batch` on this class.
   *
   * `data` is kept after the batch is loaded onto the GPU, so this method only reads host
   * memory, or the file that the spill framework moved `data` to. Spark calls it while holding
   * its memory manager lock, which GPU tasks may also need, so it must not wait on the GPU
   * semaphore, a device allocation, a host allocation, or `materializeLock`.
   *
   * Public for unit tests.
   *
   * @param out the stream to write to
   */
  def doWriteObject(out: ObjectOutputStream): Unit = {
    withHostData { held =>
      if (held == null || held.getTableHeader.getNumColumns == 0) {
        JCudfSerialization.writeRowsToStream(out, numRows)
      } else if (numRows == 0) {
        // We didn't get any data back, but we need to write out an empty table that matches
        withResource(GpuColumnVector.emptyHostColumns(dataTypes)) { hostVectors =>
          JCudfSerialization.writeToStream(hostVectors, out, 0, 0)
        }
        out.writeObject(dataTypes)
      } else {
        held.writeTo(out)
        out.writeObject(dataTypes)
      }
    }
  }

  /**
   * Deserializes a broadcast result in the host into `data`, `numRows` and `dataLen`.
   * In a JVM with a spill framework, `data` can spill.
   *
   * Public for unit tests.
   */
  def doReadObject(in: ObjectInputStream): Unit = this.synchronized {
    // no-op if we already have `batchInternal` or `data` set
    if (batchInternal == null && data == null) {
      NvtxRegistry.DESERIALIZE_BATCH {
        val (header, headerBytes) = SerializedHostTableUtils.readTableHeaderAndBytes(in)
        numRows = header.getNumRows
        dataLen = header.getDataLen
        if (header.getNumColumns == 0) {
          // a rowsOnly broadcast has no host data
          withResource(SerializedHostTableUtils.readTableData(
            in, header, HostMemoryBuffer.allocate(dataLen))) { _ => }
          dataTypes = Array.empty
        } else {
          // The executor plugin starts the spill framework, so a cluster's driver has none when
          // it deserializes its own evicted broadcast. Nothing reads a copy with no rows.
          val spillable = numRows > 0 && SpillFramework.isInitialized
          // Pageable first: a copy in the pinned pool would keep its pinned memory, since a full
          // pool falls back to pageable memory rather than spill.
          val buffer = SerializedHostTableUtils.readTableData(in, header,
            if (spillable) HostMemoryBuffer.allocate(dataLen, false)
            else HostMemoryBuffer.allocate(dataLen))
          data = closeOnExcept(buffer) { _ =>
            dataTypes = in.readObject().asInstanceOf[Array[DataType]]
            // kept until GC finalizes this object, so we mark it as such
            buffer.noWarnLeakExpected()
            if (spillable) {
              new SpillableHostData(header, headerBytes, SpillableBroadcastHostHandle(buffer))
            } else {
              new RefCountedHostConcatResult(new HostConcatResult(header, buffer))
            }
          }
        }
      }
    }
  }

  def dataSize: Long = dataLen

  /** The bytes of the GPU batch and of the host copy that this holds, 0 for each it lacks. */
  private[rapids] def heldBytes: (Long, Long) = this.synchronized {
    val gpuBytes = if (batchInternal == null) 0L else batchInternal.sizeInBytes
    (gpuBytes, if (data == null) 0L else dataLen)
  }

  /**
   * Frees the GPU batch, the cached hash tables and the host copy, and makes later reads of them
   * throw, through `batch`, `hashBuildCache`, `hostBatch` and `doWriteObject`. What a reader took
   * before, such as a reference to the host copy or a ColumnarBatch of the GPU batch, stays its
   * own, and `numRows` and `dataSize` stay readable. It is not a regular AutoCloseable.close
   * because we do not want Spark to close `batchInternal` when it spills the broadcast block's
   * host torrent data. Its callers are
   * `finalize`, `GpuBroadcastHelper.asRDD` when the task that deserialized its own copy
   * completes, and `GpuBroadcastReleaser` once Spark's ContextCleaner has cleaned the broadcast,
   * when no plan can read it again.
   *
   * Reference: https://github.com/NVIDIA/spark-rapids/issues/8602
   *
   * Public for tests.
   */
  def closeInternal(): Unit = {
    // Detach the fields under both locks, then close them without the locks: closing the hash
    // build cache waits for builds in flight, which must not stall `batch` or `doWriteObject`.
    val detached = materializeLock.synchronized {
      this.synchronized {
        closed = true
        val held = Seq(hashBuildCacheInternal, data, batchInternal)
        data = null
        batchInternal = null
        hashBuildCacheInternal = null
        held
      }
    }
    detached.safeClose()
  }

  @scala.annotation.nowarn("msg=method finalize in class Object is deprecated")
  override def finalize(): Unit = {
    super.finalize()
    closeInternal()
  }
}
// scalastyle:on no.finalize

/**
 * The host data of a `SerializeConcatHostBuffersDeserializeBatch`: a serialized table, which it
 * copies to the GPU, builds on the host, or writes, without handing out its buffers. `close`
 * drops a reference.
 */
private[execution] sealed trait BroadcastHostData extends AutoCloseable {
  def getTableHeader: JCudfSerialization.SerializedTableHeader

  /** Add a reference, which a call to `close` drops. */
  def incRefCount(): BroadcastHostData

  def toContiguousTable: ContiguousTable

  /** The table's columns on the host, which the caller closes. */
  def toHostBatch(dataTypes: Array[DataType]): ColumnarBatch

  /** Write the table as `JCudfSerialization` serializes it: its header, then its data. */
  def writeTo(out: OutputStream): Unit

  protected final def buildHostBatch(
      buffer: HostMemoryBuffer,
      dataTypes: Array[DataType]): ColumnarBatch = {
    val header = getTableHeader
    val hostColumns = SerializedHostTableUtils.buildHostColumns(header, buffer, dataTypes)
    new ColumnarBatch(hostColumns.toArray, header.getNumRows)
  }
}

/**
 * A `HostConcatResult` whose host buffer counts the references. It holds the driver's own
 * object, which `makeBroadcastBatch` concatenated, and each copy `doReadObject` keeps plain: one
 * read where no spill framework runs, as on a cluster's driver, or one with no rows.
 */
private[execution] class RefCountedHostConcatResult(result: HostConcatResult)
    extends BroadcastHostData {
  override def getTableHeader: JCudfSerialization.SerializedTableHeader = result.getTableHeader

  override def incRefCount(): BroadcastHostData = {
    result.getHostBuffer.incRefCount()
    this
  }

  override def close(): Unit = result.close()

  override def toContiguousTable: ContiguousTable = result.toContiguousTable

  override def toHostBatch(dataTypes: Array[DataType]): ColumnarBatch =
    buildHostBatch(result.getHostBuffer, dataTypes)

  override def writeTo(out: OutputStream): Unit =
    JCudfSerialization.writeConcatedStream(
      Array(result.getTableHeader), Array(result.getHostBuffer), out)
}

/**
 * What `doReadObject` read: the table's header, the header's bytes as read, and the data in a
 * handle that the spill framework can move to disk. The header's bytes followed by the data are
 * the bytes that were read.
 */
private[execution] class SpillableHostData(
    header: JCudfSerialization.SerializedTableHeader,
    headerBytes: Array[Byte],
    handle: SpillableBroadcastHostHandle) extends BroadcastHostData {
  // Atomic because a reference can be dropped on another thread than the one that took it
  private val refCount = new AtomicInteger(1)

  override def getTableHeader: JCudfSerialization.SerializedTableHeader = header

  override def incRefCount(): BroadcastHostData = {
    if (refCount.getAndUpdate(count => if (count > 0) count + 1 else count) <= 0) {
      throw new IllegalStateException("Use after free on SpillableHostData")
    }
    this
  }

  // Counted here because closing a handle frees it at once, as the spill framework's shutdown
  // expects of every handle it tracks
  override def close(): Unit = {
    if (refCount.decrementAndGet() == 0) {
      handle.close()
    }
  }

  // A copy on disk is read back into a new host buffer, which this closes
  override def toContiguousTable: ContiguousTable =
    withResource(new HostConcatResult(header, handle.materialize()))(_.toContiguousTable)

  override def toHostBatch(dataTypes: Array[DataType]): ColumnarBatch =
    withResource(handle.materialize())(buildHostBatch(_, dataTypes))

  override def writeTo(out: OutputStream): Unit = {
    // The bytes `doReadObject` read
    out.write(headerBytes)
    handle.writeTo(out)
  }
}

// scalastyle:off no.finalize
/**
 * Object used for executors to serialize a result for their partition that will be collected
 * on the driver to be broadcasted out as part of the exchange.
 * @param batch - GPU batch to be serialized and sent to the driver.
 */
@SerialVersionUID(100L)
class SerializeBatchDeserializeHostBuffer(batch: ColumnarBatch)
  extends Serializable with AutoCloseable {
  @transient private var columns = GpuColumnVector.extractBases(batch).map(_.copyToHost())
  @transient var header: JCudfSerialization.SerializedTableHeader = null
  @transient var buffer: HostMemoryBuffer = null
  @transient private var numRows = batch.numRows()

  private def writeObject(out: ObjectOutputStream): Unit = {
    NvtxRegistry.SERIALIZE_BROADCAST_BATCH {
      if (buffer != null) {
        throw new IllegalStateException("Cannot re-serialize a batch this way...")
      } else {
        JCudfSerialization.writeToStream(columns, out, 0, numRows)
        // In this case an RDD, we want to close the batch once it is serialized out or we will
        // leak GPU memory (technically it will just wait for GC to release it and probably
        // not a lot because this is used for a broadcast that really should be small)
        // In the case of broadcast the life cycle of the object is tied to GC and there is no clean
        // way to separate the two right now.  So we accept the leak.
        columns.safeClose()
        columns = null
      }
    }
  }

  private def readObject(in: ObjectInputStream): Unit = {
    NvtxRegistry.HOST_DESERIALIZE_BATCH {
      val (h, b) = SerializedHostTableUtils.readTableHeaderAndBuffer(in)
      // buffer will only be cleaned up on GC, so cannot warn about leaks
      b.noWarnLeakExpected()
      header = h
      buffer = b
      numRows = h.getNumRows
    }
  }

  def dataSize: Long = {
    JCudfSerialization.getSerializedSizeInBytes(columns, 0, numRows)
  }

  override def close(): Unit = {
    columns.safeClose()
    columns = null
    buffer.safeClose()
    buffer = null
  }

  @scala.annotation.nowarn("msg=method finalize in class Object is deprecated")
  override def finalize(): Unit = {
    super.finalize()
    close()
  }
}

class GpuBroadcastMeta(
    exchange: BroadcastExchangeExec,
    conf: RapidsConf,
    parent: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule) extends
  SparkPlanMeta[BroadcastExchangeExec](exchange, conf, parent, rule) with Logging {

  override def tagPlanForGpu(): Unit = {
    if (!TrampolineUtil.isSupportedRelation(exchange.mode)) {
      willNotWorkOnGpu(
        s"unsupported BroadcastMode: ${exchange.mode}. " +
          s"GPU supports only IdentityBroadcastMode and HashedRelationBroadcastMode")
    }
    def isSupported(rm: RapidsMeta[_, _, _]): Boolean = rm.wrapped match {
      case _: BroadcastHashJoinExec => true
      case _: BroadcastNestedLoopJoinExec => true
      case _ => false
    }
    if (parent.isDefined) {
      if (!parent.exists(isSupported)) {
        willNotWorkOnGpu("BroadcastExchange only works on the GPU if being used " +
            "with a GPU version of BroadcastHashJoinExec or BroadcastNestedLoopJoinExec")
      }
    }
  }

  override def convertToGpu(): GpuExec = {
    GpuBroadcastExchangeExec(exchange.mode, childPlans.head.convertIfNeeded())(
      exchange.canonicalized.asInstanceOf[BroadcastExchangeExec])
  }

  override protected def tagConvertedPlan(converted: GpuExec): Unit = {
    if (conf.isDriverlessBroadcastEnabled) {
      DriverlessBroadcastEligibility.preserveBuildEstimate(
        exchange, converted.asInstanceOf[GpuBroadcastExchangeExec])
    }
  }
}

abstract class GpuBroadcastExchangeExecBase(
    mode: BroadcastMode,
    child: SparkPlan) extends ShimBroadcastExchangeLike with ShimUnaryExecNode with GpuExec {

  protected def prepareDriverlessBuild(): Option[Broadcast[Any]] = None

  protected def resolveBroadcast(result: Broadcast[Any]): Broadcast[Any] = result

  protected def activeBroadcastFuture: Option[Future[Broadcast[Any]]] = None

  // Metrics can be inspected after the session restores a different query's configuration.
  private val driverlessMetricsEnabled = RapidsConf.DRIVERLESS_BROADCAST_ENABLED.get(conf)

  override val outputRowsLevel: MetricsLevel = ESSENTIAL_LEVEL
  override val outputBatchesLevel: MetricsLevel = MODERATE_LEVEL
  override lazy val additionalMetrics = Map(
    "dataSize" -> createSizeMetric(ESSENTIAL_LEVEL, "data size"),
    COLLECT_TIME -> createNanoTimingMetric(ESSENTIAL_LEVEL, DESCRIPTION_COLLECT_TIME),
    BUILD_TIME -> createNanoTimingMetric(ESSENTIAL_LEVEL, DESCRIPTION_BUILD_TIME),
    "broadcastTime" -> createNanoTimingMetric(ESSENTIAL_LEVEL, "time to broadcast")) ++
    (if (driverlessMetricsEnabled) Map(
      "driverlessBuildBytes" -> createSizeMetric(ESSENTIAL_LEVEL, "driverless build data size"),
      "fallbackBroadcastBytes" -> createSizeMetric(DEBUG_LEVEL, "fallback broadcast data size"),
      "driverlessStageTime" -> createNanoTimingMetric(ESSENTIAL_LEVEL,
        "driverless shuffle build time"),
      "driverlessStageFallbacks" -> createMetric(ESSENTIAL_LEVEL, "driverless stage fallbacks"))
    else Map.empty[String, GpuMetric])

  override def outputPartitioning: Partitioning = BroadcastPartitioning(mode)

  // For now all broadcasts produce a single batch. We might need to change that at some point
  override def outputBatching: CoalesceGoal = RequireSingleBatch

  @transient
  protected val timeout: Long = SQLConf.get.broadcastTimeout

  // prior to Spark 3.5.0, runId is defined as `def` rather than `val` so
  // produces a new ID on each reference. We override with a `val` so that
  // the value is assigned once.
  override val runId: UUID = UUID.randomUUID

  override def relationFuture: Future[Broadcast[Any]] =
    activeBroadcastFuture.getOrElse(materializationFuture)

  @transient
  protected lazy val materializationFuture: Future[Broadcast[Any]] = {
    // relationFuture is used in "doExecute". Therefore we can get the execution id correctly here.
    val executionId = sparkContext.getLocalProperty(SQLExecution.EXECUTION_ID_KEY)
    val numOutputBatches = gpuLongMetric(NUM_OUTPUT_BATCHES)
    val numOutputRows = gpuLongMetric(NUM_OUTPUT_ROWS)
    val dataSize = gpuLongMetric("dataSize")
    val collectTime = gpuLongMetric(COLLECT_TIME)
    val buildTime = gpuLongMetric(BUILD_TIME)
    val broadcastTime = gpuLongMetric("broadcastTime")

    val result = new GpuBroadcastExchangeExecBase.BroadcastFuture[Broadcast[Any]]
    result.whenComplete { (value: Broadcast[Any], error: Throwable) =>
      if (error == null) {
        promise.trySuccess(value)
      } else {
        promise.tryFailure(error)
        if (result.isCancelled) {
          sparkContext.cancelJobGroup(runId.toString)
        }
      }
    }

    def completeOnError(body: => Unit): Unit = {
      try {
        body
      } catch {
        // Wrap fatal errors so Scala futures propagate them to AQE callbacks as well.
        case oe: OutOfMemoryError => result.completeExceptionally(createOutOfMemoryException(oe))
        case e if !NonFatal(e) => result.completeExceptionally(new Exception(e))
        case e: Throwable => result.completeExceptionally(e)
      }
    }

    def materialize(): Unit = completeOnError {
      if (!result.isCancelled) {
        result.track(SQLExecution.withThreadLocalCaptured[Unit](
            session, GpuBroadcastExchangeExecBase.executionContext) {
          result.runStage {
            completeOnError {
              result.complete(buildBroadcast())
            }
          }
        })
      }
    }

    def buildBroadcast(): Broadcast[Any] = {
      // Setup a job group here so later it may get cancelled by groupId if necessary.
      sparkContext.setJobGroup(runId.toString, s"broadcast exchange (runId ${runId})",
        interruptOnCancel = true)
      try {
        prepareDriverlessBuild().getOrElse(buildStandardBroadcast())
      } finally {
        SQLMetrics.postDriverMetricUpdates(sparkContext, executionId, metrics.values.toSeq)
      }
    }

    def buildStandardBroadcast(): Broadcast[Any] = {
      val broadcastResult = {
        val collected =
          NvtxIdWithMetrics(NvtxRegistry.BROADCAST_COLLECT, collectTime) {
            val childRdd = child.executeColumnar()

            // collect batches from the executors
            val data = childRdd.map(withResource(_) { cb =>
              new SerializeBatchDeserializeHostBuffer(cb)
            })
            data.collect()
          }
        NvtxIdWithMetrics(NvtxRegistry.BROADCAST_BUILD, buildTime) {
          val emptyRelation = if (collected.isEmpty) {
            SparkShimImpl.tryTransformIfEmptyRelation(mode)
          } else {
            None
          }
          emptyRelation.getOrElse {
            GpuBroadcastExchangeExecBase.makeBroadcastBatch(
              collected, output, numOutputBatches, numOutputRows, dataSize, conf)
          }
        }
      }
      val broadcasted =
        NvtxIdWithMetrics(NvtxRegistry.BROADCAST, broadcastTime) {
          // Broadcast the relation
          sparkContext.broadcast(broadcastResult)
      }
      // an empty relation holds no GPU memory
      if (broadcastResult.isInstanceOf[SerializeConcatHostBuffersDeserializeBatch]) {
        GpuBroadcastCleanerListener.register(broadcasted.id)
      }
      broadcasted
    }

    // Waiting in doPrepare serializes sibling AQE stages; waiting on the bounded broadcast
    // executor can starve nested broadcasts. Resolve every child's pending subquery (including
    // CPU fallback nodes) on a separate executor, then enqueue only materialization.
    val hasSubqueries = child.exists(_.expressions.exists(ExecSubqueryExpression.hasSubquery))
    if (hasSubqueries) {
      completeOnError {
        result.track(SQLExecution.withThreadLocalCaptured[Unit](
            session, GpuBroadcastExchangeExecBase.preparationContext) {
          result.runStage {
            completeOnError {
              child.prepare()
              child.foreach(SparkPlanSubqueries.waitForSubqueries)
              materialize()
            }
          }
        })
      }
    } else {
      materialize()
    }
    result
  }


  protected def createOutOfMemoryException(oe: OutOfMemoryError) = {
    new Exception(
      new OutOfMemoryError("Not enough memory to build and broadcast the table to all " +
        "worker nodes. As a workaround, you can either disable broadcast by setting " +
        s"${SQLConf.AUTO_BROADCASTJOIN_THRESHOLD.key} to -1 or increase the spark " +
        s"driver memory by setting ${SparkLauncher.DRIVER_MEMORY} to a higher value.")
        .initCause(oe.getCause))
  }

  override protected def doPrepare(): Unit = {
    // Materialize the future.
    relationFuture
  }

  override protected def doExecute(): RDD[InternalRow] = {
    throw new UnsupportedOperationException(
      "GpuBroadcastExchange does not support the execute() code path.")
  }

  override protected[sql] def doExecuteBroadcast[T](): Broadcast[T] = {
    try {
      resolveBroadcast(relationFuture.get(timeout, TimeUnit.SECONDS)).asInstanceOf[Broadcast[T]]
    } catch {
      case ex: TimeoutException =>
        logError(s"Could not execute broadcast in $timeout secs.", ex)
        if (!relationFuture.isDone) {
          sparkContext.cancelJobGroup(runId.toString)
          relationFuture.cancel(true)
        }
        throw new SparkException(s"Could not execute broadcast in $timeout secs. " +
          s"You can increase the timeout for broadcasts via ${SQLConf.BROADCAST_TIMEOUT.key} or " +
          s"disable broadcast join by setting ${SQLConf.AUTO_BROADCASTJOIN_THRESHOLD.key} to -1",
          ex)
    }
  }

  final def executeColumnarBroadcast[T](): Broadcast[T] = {
    if (isCanonicalizedPlan) {
      throw new IllegalStateException("A canonicalized plan is not supposed to be executed.")
    }
    try {
      val ret = resolveBroadcast(relationFuture.get(timeout, TimeUnit.SECONDS))
      doLoreDump(ret)
      ret.asInstanceOf[Broadcast[T]]
    } catch {
      case ex: TimeoutException =>
        logError(s"Could not execute broadcast in $timeout secs.", ex)
        if (!relationFuture.isDone) {
          sparkContext.cancelJobGroup(runId.toString)
          relationFuture.cancel(true)
        }
        throw new SparkException(s"Could not execute broadcast in $timeout secs. " +
          s"You can increase the timeout for broadcasts via ${SQLConf.BROADCAST_TIMEOUT.key} or " +
          s"disable broadcast join by setting ${SQLConf.AUTO_BROADCASTJOIN_THRESHOLD.key} to -1",
          ex)
    }
  }

  // We have to do this explicitly here rather than similar to the general version one in
  // [[GpuExec]] since in adaptive execution, the broadcast value has already been calculated
  // before we tag this plan to dump.
  private def doLoreDump(result: Broadcast[Any]): Unit = {
    val inner = new SimpleRDD(session.sparkContext, result, schema)
    getTagValue(LORE_DUMP_RDD_TAG).foreach { info =>
      val rdd = new GpuLoreDumpRDD(info, inner)
      rdd.saveMeta()
      rdd.foreach(_.close())
    }
  }

  override def runtimeStatistics: Statistics = {
    Statistics(
      sizeInBytes = metrics("dataSize").value,
      rowCount = Some(metrics(GpuMetric.NUM_OUTPUT_ROWS).value))
  }

  override def resetMetrics(): Unit = {
    // no-op
    // BroadcastExchangeExec after materialized won't be materialized again, so we should not
    // reset the metrics. Otherwise, we will lose the metrics collected in the broadcast job.
  }

  override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    throw new IllegalStateException(s"Internal Error ${this.getClass} has column support" +
        s" mismatch:\n$this")
  }
}

object GpuBroadcastExchangeExecBase {
  private[rapids] val broadcastExecutor =
    org.apache.spark.util.ThreadUtils.newDaemonCachedThreadPool("gpu-broadcast-exchange",
      SQLConf.get.getConf(StaticSQLConf.BROADCAST_EXCHANGE_MAX_THREAD_THRESHOLD))

  val executionContext = ExecutionContext.fromExecutorService(broadcastExecutor)

  // Bound preparation threads, but run saturated submissions on their callers instead of
  // queuing descendants behind workers waiting for them.
  private[rapids] val preparationExecutor =
    new ThreadPoolExecutor(
      0,
      SQLConf.get.getConf(StaticSQLConf.BROADCAST_EXCHANGE_MAX_THREAD_THRESHOLD),
      60L, TimeUnit.SECONDS, new SynchronousQueue[Runnable](),
      org.apache.spark.util.ThreadUtils.namedThreadFactory("gpu-broadcast-prepare"),
      new ThreadPoolExecutor.CallerRunsPolicy())

  private val preparationContext = ExecutionContext.fromExecutorService(preparationExecutor)

  /** One completion and cancellation boundary for preparation and materialization. */
  private[rapids] class BroadcastFuture[T] extends CompletableFuture[T] {
    private val tasks = mutable.ArrayBuffer.empty[Future[_]]
    private val runningThreads = mutable.Set.empty[Thread]
    private var interruptOnCancel = false

    def runStage(body: => Unit): Unit = {
      val thread = Thread.currentThread()
      val started = synchronized {
        if (isCancelled) false else runningThreads.add(thread)
      }
      if (started) {
        try {
          body
        } finally {
          synchronized { runningThreads.remove(thread) }
        }
      }
    }

    def track(task: Future[_]): Unit = synchronized {
      if (isCancelled) {
        task.cancel(interruptOnCancel)
      } else {
        tasks += task
      }
    }

    override def cancel(mayInterruptIfRunning: Boolean): Boolean = synchronized {
      if (!isCancelled) {
        interruptOnCancel = mayInterruptIfRunning
      }
      val cancelled = super.cancel(mayInterruptIfRunning)
      if (cancelled) {
        // Spark 4 returns CompletableFutures whose cancel(true) does not interrupt the task.
        if (interruptOnCancel) runningThreads.foreach(_.interrupt())
        tasks.foreach(_.cancel(mayInterruptIfRunning))
        tasks.clear()
      }
      cancelled
    }
  }

  protected def checkRowLimit(numRows: Int) = {
    // Spark restricts the size of broadcast relations to be less than 512000000 rows and we
    // enforce the same limit
    // scalastyle:off line.size.limit
    // https://github.com/apache/spark/blob/v3.1.1/sql/core/src/main/scala/org/apache/spark/sql/execution/joins/HashedRelation.scala#L586
    // scalastyle:on line.size.limit
    if (numRows >= 512000000) {
      throw new SparkException(
        s"Cannot broadcast the table with 512 million or more rows: $numRows rows")
    }
  }

  private[execution] def checkSizeLimit(sizeInBytes: Long, conf: SQLConf): Unit = {
    // Spark restricts the size of broadcast relations.
    val maxBytes = BroadcastExchangeShims.getMaxBroadcastTableBytes(conf)
    if (sizeInBytes >= maxBytes) {
      throw new SparkException(
        s"Cannot broadcast the table that is larger than" +
            s"${maxBytes >> 30}GB: ${sizeInBytes >> 30} GB")
    }
  }

  /**
   * Concatenate deserialized host buffers into a single HostConcatResult that is then
   * passed to a `SerializeConcatHostBuffersDeserializeBatch`.
   *
   * This result will in turn be broadcasted from the driver to the executors.
   */
  def makeBroadcastBatch(
      buffers: Array[SerializeBatchDeserializeHostBuffer],
      output: Seq[Attribute],
      numOutputBatches: GpuMetric,
      numOutputRows: GpuMetric,
      dataSize: GpuMetric,
      conf: SQLConf): SerializeConcatHostBuffersDeserializeBatch = {
    val rowsOnly = buffers.isEmpty || buffers.head.header.getNumColumns == 0
    var numRows = 0
    var dataLen: Long = 0
    val data = if (rowsOnly) {
      numRows = withResource(buffers) { _ =>
        require(output.isEmpty,
          "Rows-only broadcast resolved had non-empty " +
              s"output ${output.mkString(",")}")
        buffers.map(_.header.getNumRows).sum
      }
      checkRowLimit(numRows)
      null
    } else {
      val hostConcatResult = withResource(buffers) { _ =>
        JCudfSerialization.concatToHostBuffer(
          buffers.map(_.header), buffers.map(_.buffer))
      }
      closeOnExcept(hostConcatResult) { _ =>
        checkRowLimit(hostConcatResult.getTableHeader.getNumRows)
        checkSizeLimit(hostConcatResult.getTableHeader.getDataLen, conf)
      }
      // this result will be GC'ed later, so we mark it as such
      hostConcatResult.getHostBuffer.noWarnLeakExpected()
      numRows = hostConcatResult.getTableHeader.getNumRows
      dataLen = hostConcatResult.getTableHeader.getDataLen
      new RefCountedHostConcatResult(hostConcatResult)
    }
    numOutputBatches += 1
    numOutputRows += numRows
    dataSize += dataLen

    // create the batch we will broadcast out
    new SerializeConcatHostBuffersDeserializeBatch(
      data, output, numRows, dataLen)
  }
}

case class GpuBroadcastExchangeExec(
    mode: BroadcastMode,
    child: SparkPlan)
    (val cpuCanonical: BroadcastExchangeExec)
    extends GpuBroadcastExchangeExecBase(mode, child) {
  override def otherCopyArgs: Seq[AnyRef] = Seq(cpuCanonical)

  @transient private lazy val driverlessStage = {
    if (getTagValue(DriverlessBroadcastStage.eligible).contains(true) &&
        RapidsConf.DRIVERLESS_BROADCAST_ENABLED.get(conf) && sparkContext.cleaner.nonEmpty) {
      Some(new DriverlessBroadcastStage(this, sparkContext))
    } else {
      None
    }
  }

  private[execution] def admittedDriverlessBuild:
      Option[(GpuShuffleExchangeExec, Option[MapOutputStatistics])] =
    driverlessStage.filter(_.isAdmitted).map(stage => (stage.shuffle, stage.mapStatistics))

  private[execution] def admittedDriverlessShuffle: Option[GpuShuffleExchangeExec] =
    admittedDriverlessBuild.map(_._1)

  override protected def prepareDriverlessBuild(): Option[Broadcast[Any]] = {
    driverlessStage.flatMap { stage =>
      val start = System.nanoTime()
      try {
        stage.materialize()
      } finally {
        // This is driver wall time for stage preparation, separate from task operator time.
        gpuLongMetric("driverlessStageTime") += System.nanoTime() - start
      }
    }
  }

  override protected def resolveBroadcast(result: Broadcast[Any]): Broadcast[Any] =
    driverlessStage.filter(_.isAdmitted).map(_.standardBroadcast()).getOrElse(result)

  override protected def activeBroadcastFuture: Option[Future[Broadcast[Any]]] =
    driverlessStage.flatMap(_.activeBroadcastFuture)

  private var _isGpuPlanningComplete = false

  /**
   * Returns true if this node and children are finished being optimized by the RAPIDS Accelerator.
   */
  def isGpuPlanningComplete: Boolean = _isGpuPlanningComplete

  /**
   * Method to call after all RAPIDS Accelerator optimizations have been applied
   * to indicate this node and its children are done being planned by the RAPIDS Accelerator.
   * Some optimizations, such as AQE exchange reuse fixup, need to know when a node will no longer
   * be updated so it can be tracked for reuse.
   */
  def markGpuPlanningComplete(): Unit = {
    if (!_isGpuPlanningComplete) {
      _isGpuPlanningComplete = true
      ExchangeMappingCache.trackExchangeMapping(cpuCanonical, this)
    }
  }

  override def doCanonicalize(): SparkPlan = {
    GpuBroadcastExchangeExec(mode.canonicalized, child.canonicalized)(cpuCanonical)
  }
}

/** Caches the mappings from canonical CPU exchanges to the GPU exchanges that replaced them */
object ExchangeMappingCache extends Logging {
  // Cache is a mapping from CPU broadcast plan to GPU broadcast plan. The cache should not
  // artificially hold onto unused plans, so we make both the keys and values weak. The values
  // point to their corresponding keys, so the keys will not be collected unless the value
  // can be collected. The values will be held during normal Catalyst planning until those
  // plans are no longer referenced, allowing both the key and value to be reaped at that point.
  private val cache = new mutable.WeakHashMap[Exchange, WeakReference[Exchange]]

  /** Try to find a recent GPU exchange that has replaced the specified CPU canonical plan. */
  def findGpuExchangeReplacement(cpuCanonical: Exchange): Option[Exchange] = cache.synchronized {
    cache.get(cpuCanonical).flatMap(_.get)
  }

  /** Add a GPU exchange to the exchange cache */
  def trackExchangeMapping(cpuCanonical: Exchange, gpuExchange: Exchange): Unit = {
    // Concurrent planners share this map and a WeakHashMap is not thread safe.
    cache.synchronized {
      val old = findGpuExchangeReplacement(cpuCanonical)
      if (!old.exists(_.asInstanceOf[GpuBroadcastExchangeExec].isGpuPlanningComplete)) {
        cache.put(cpuCanonical, WeakReference(gpuExchange))
      }
    }
  }
}
