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

package com.nvidia.spark.rapids.parquet

import java.util.concurrent.LinkedBlockingQueue

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{ByteRange, Cuda, DeviceMemoryBuffer, DType, HostMemoryBuffer, HybridScanReader, ParquetOptions, Table}
import ai.rapids.cudf.ast.{AstExpression, CompiledExpression}
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.GpuMetric._
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.{splitTargetSizeInHalfGpu, withRetry, withRetryNoSplit}
import com.nvidia.spark.rapids.jni.{GpuSplitAndRetryOOM, PackedHostToDeviceCopy}
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import com.nvidia.spark.rapids.shims.SparkShimImpl
import com.nvidia.spark.rapids.shims.parquet.ParquetSchemaClipShims
import org.apache.hadoop.conf.Configuration

import org.apache.spark.TaskContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.util.RebaseDateTime
import org.apache.spark.sql.connector.read.PartitionReader
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.sources.Filter
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * What the plan phase hands the materialize phase: the row groups the read kept and the
 * column-chunk bytes fetched for them, one host buffer per planned range in request order.
 * `backing` is the one buffer the chunks slice, when they came straight from a fetch. A source
 * that reads straight to the device leaves the chunks unread in `deviceFetch` instead, for the
 * materialize phase to read under the GPU semaphore. The host buffers are this object's to close,
 * and closing it again does nothing.
 */
private[parquet] class FetchedColumnChunks(
    val rowGroups: Array[Int],
    val hostChunks: Array[HostMemoryBuffer],
    val backing: Option[HostMemoryBuffer] = None,
    val deviceFetch: Option[DeviceFetch] = None) extends AutoCloseable {
  private var closed = false

  def isClosed: Boolean = closed

  override def close(): Unit = {
    if (!closed) {
      closed = true
      (hostChunks ++ backing).safeClose()
    }
  }
}

/** Column-chunk ranges left for the materialize phase to read from `source` to the device. */
private[parquet] case class DeviceFetch(source: HybridScanByteSource, ranges: Array[ByteRange])

/**
 * The row groups that survive pruning. `releaseSemaphoreBeforeHostFetch` when pruning took the GPU
 * semaphore only to compare dictionary pages, so the semaphore is released if the column chunks
 * then go to host memory, and kept if they are read straight to the device.
 */
private[parquet] case class SelectedRowGroups(
    rowGroups: Array[Int],
    releaseSemaphoreBeforeHostFetch: Boolean)

/** What a hybrid read takes from its scan, the same for every file the scan reads. */
private[parquet] case class HybridScanContext(
    readDataSchema: StructType,
    scanFilters: HybridScanFilters,
    filterKeepThreshold: Double,
    maxH2DPackSize: Long,
    minH2DPackSize: Long,
    execMetrics: Map[String, GpuMetric],
    gdsMode: RapidsConf.GpuDirectStorageMode.Value,
    maxReadBatchSizeRows: Int,
    maxReadBatchSizeBytes: Long,
    skipReadEstimate: Boolean)

/** The part of one file a hybrid read owns: its row groups whose first byte is in the range. */
private[parquet] case class HybridScanSplit(
    source: HybridScanByteSource,
    start: Long,
    length: Long)

/**
 * The hybrid Parquet read pipeline, shared across the modes that drive it: prune the row groups
 * the pushed filter rules out, fetch the column chunks that survive, and materialize them into a
 * table. Built once per scan; each call is given the split it reads. It is split into a phase that
 * selects and fetches ([[planAndFetch]]) and one that decodes ([[materializeFetched]]). Dictionary
 * pruning and the decode take the GPU semaphore, so only the task thread may run them. It holds no
 * per-read state, so pool threads may share it.
 */
private[parquet] class HybridScanPipeline(context: HybridScanContext) extends Logging {
  import context.{execMetrics, filterKeepThreshold, gdsMode, maxH2DPackSize, minH2DPackSize,
    maxReadBatchSizeRows, maxReadBatchSizeBytes, skipReadEstimate, readDataSchema, scanFilters}

  private def withStagedOnDevice[T](chunks: Array[HostMemoryBuffer])(
      fn: Array[DeviceMemoryBuffer] => T): T =
    HybridScanPipeline.withCopyEvent { event =>
      HybridScanPipeline.withStagedOnDevice(chunks, maxH2DPackSize, minH2DPackSize, event)(fn)
    }

  private def totalBytes(ranges: Array[ByteRange]): Long = ranges.map(_.size()).sum

  private def addToMetric(name: String, value: Long): Unit =
    execMetrics.get(name).foreach(_ += value)

  private def metric(name: String): GpuMetric = execMetrics.getOrElse(name, NoopMetric)

  /**
   * Whether to read `ranges` from `source` straight to the device rather than through host
   * memory, which only a source that can read them direct does. ON then waits for the GPU
   * semaphore in the materialize phase. AUTO takes the semaphore here if that needs no wait; if
   * the GPU is busy it reads through host memory instead, and counts the bytes.
   */
  private def useDeviceRead(source: HybridScanByteSource, ranges: Array[ByteRange]): Boolean =
    gdsMode match {
      case RapidsConf.GpuDirectStorageMode.OFF => false
      case _ if !source.isDeviceReadDirect(ranges) => false
      case RapidsConf.GpuDirectStorageMode.ON => true
      case RapidsConf.GpuDirectStorageMode.AUTO =>
        val acquired = GpuSemaphore.tryAcquire(TaskContext.get()) == SemaphoreAcquired
        if (!acquired) {
          addToMetric(HYBRID_SCAN_GPU_BUSY_HOST_BYTES_READ, totalBytes(ranges))
        }
        acquired
    }

  /**
   * The plan phase: prune the split's row groups with the pushed filter, and if anything survives
   * fetch its column chunks into host memory, off the GPU semaphore so the read does not hold the
   * GPU from another task. None when the split owns no surviving rows. The result is the caller's.
   *
   * `allowDictionaryPruning = false` skips dictionary pruning, which copies pages to the device
   * under the semaphore. A caller off the task thread (a `MULTITHREADED` pool thread) must pass
   * it, and prunes the fetched chunks later instead ([[pruneFetchedWithDictionaries]]).
   *
   * A fetch the source can read straight to the device is left for the materialize phase, which
   * reads it under the semaphore; in AUTO mode only if the semaphore is free, which takes it here.
   */
  def planAndFetch(
      split: HybridScanSplit,
      reader: HybridScanReader,
      ast: Option[CompiledExpression],
      allowDictionaryPruning: Boolean): Option[FetchedColumnChunks] = {
    addToMetric(HYBRID_SCAN_SPLITS, 1)
    val SelectedRowGroups(rowGroups, releaseSemaphoreBeforeHostFetch) = metric(FILTER_TIME).ns {
      selectRowGroups(split, reader, ast, allowDictionaryPruning)
    }
    if (rowGroups.isEmpty || reader.totalRowsInRowGroups(rowGroups) == 0) {
      if (releaseSemaphoreBeforeHostFetch) {
        GpuSemaphore.releaseIfNecessary(TaskContext.get())
      }
      None
    } else {
      // When !allowDictionaryPruning, this also counts row groups the dictionaries would prune.
      addToMetric(ROW_GROUPS_FETCHED, rowGroups.length)
      setDecodeFilter(reader, ast)
      val ranges = NvtxRegistry.HYBRID_SCAN_GET_BYTE_RANGES {
        reader.allColumnChunksByteRanges(rowGroups)
      }
      addToMetric(HYBRID_SCAN_BYTES_REQUESTED, totalBytes(ranges))
      // Checked before any release, so a device read keeps the GPU semaphore the dictionary
      // compare took rather than releasing it and waiting for it again.
      if (useDeviceRead(split.source, ranges)) {
        Some(new FetchedColumnChunks(rowGroups, Array.empty,
          deviceFetch = Some(DeviceFetch(split.source, ranges))))
      } else {
        if (releaseSemaphoreBeforeHostFetch) {
          // Leaving the GPU for a while: reading the column chunks the pruning selected is the
          // longest IO of the read.
          GpuSemaphore.releaseIfNecessary(TaskContext.get())
        }
        // Fetches all batches' chunks at once, not per batch: the batch limits are mainly to bound
        // GPU memory not host, and this keeps the read off the semaphore instead of between
        // batches.
        val layout = HybridScanPipeline.hostBufferLayout(ranges)
        val buffer = NvtxIdWithMetrics(NvtxRegistry.HYBRID_SCAN_READ_DATA, metric(BUFFER_TIME)) {
          split.source.fetchToHostBuffer(ranges, layout)
        }
        closeOnExcept(buffer) { _ =>
          val hostChunks = HybridScanPipeline.sliceRanges(buffer, ranges, layout)
          Some(new FetchedColumnChunks(rowGroups, hostChunks, Some(buffer)))
        }
      }
    }
  }

  /**
   * The materialize phase: set the decode-time filter, materialize the fetched chunks, and apply
   * the output filter. Takes `fetched`, freeing its host chunks once they are decoded. The reader
   * stays the caller's to close.
   */
  def materializeFetched(
      reader: HybridScanReader,
      ast: Option[CompiledExpression],
      fetched: FetchedColumnChunks): Option[Table] = {
    require(!fetched.isClosed, "hybrid scan column chunks were already materialized or closed")
    val outputAst = closeOnExcept(fetched)(_ => outputFilter(ast.isDefined))
    withResource(outputAst) { o =>
      materialize(reader, fetched, ast, o)
    }
  }

  /**
   * Split `fetched` into batches the way the parquet-mr readers group row groups: add row groups
   * while their row count stays within `maxReadBatchSizeRows` and the schema estimate of their
   * decoded size within `maxReadBatchSizeBytes`. A row group over a limit is a batch of its own.
   * Takes `fetched`; the batches are the caller's.
   */
  def splitIntoBatches(
      reader: HybridScanReader,
      fetched: FetchedColumnChunks): Array[FetchedColumnChunks] = {
    val batchSizes = closeOnExcept(fetched)(f => rowGroupsPerBatch(reader, f.rowGroups))
    if (batchSizes.length == 1) {
      Array(fetched)
    } else {
      withResource(fetched) { f =>
        val starts = batchSizes.scanLeft(0)(_ + _)
        batchSizes.indices.toArray.safeMap { i =>
          rowGroupBatch(f, starts(i), starts(i) + batchSizes(i))
        }
      }
    }
  }

  /** How many of `rowGroups`, in order, go in each batch. See [[splitIntoBatches]]. */
  private def rowGroupsPerBatch(reader: HybridScanReader, rowGroups: Array[Int]): Array[Int] = {
    val counts = ArrayBuffer(0)
    var batchRows = 0L
    var batchBytes = 0L
    rowGroups.foreach { rowGroup =>
      val rows = reader.totalRowsInRowGroups(Array(rowGroup))
      val bytes =
        if (skipReadEstimate) 0L else GpuBatchUtils.estimateGpuMemory(readDataSchema, rows)
      if (counts.last > 0 && (batchRows + rows > maxReadBatchSizeRows ||
          batchBytes + bytes > maxReadBatchSizeBytes)) {
        counts += 0
        batchRows = 0L
        batchBytes = 0L
      }
      counts(counts.length - 1) += 1
      batchRows += rows
      batchBytes += bytes
    }
    counts.toArray
  }

  /**
   * Row groups `from` until `until` of `fetched` as a batch of their own, whose host slices hold
   * their own references. The chunks are in row group order, the same number for each.
   */
  private def rowGroupBatch(
      fetched: FetchedColumnChunks,
      from: Int,
      until: Int): FetchedColumnChunks = {
    val rowGroups = fetched.rowGroups.slice(from, until)
    def perRowGroup(numChunks: Int): Int = {
      val n = numChunks / fetched.rowGroups.length
      require(n * fetched.rowGroups.length == numChunks,
        "hybrid scan column chunks do not divide evenly into row groups")
      n
    }
    fetched.deviceFetch match {
      case Some(device) =>
        val n = perRowGroup(device.ranges.length)
        new FetchedColumnChunks(rowGroups, Array.empty,
          deviceFetch = Some(device.copy(ranges = device.ranges.slice(from * n, until * n))))
      case None =>
        val n = perRowGroup(fetched.hostChunks.length)
        new FetchedColumnChunks(rowGroups,
          fetched.hostChunks.slice(from * n, until * n).safeMap(c => c.slice(0, c.getLength)))
    }
  }

  /**
   * Prune the row groups this split owns down to those the pushed filter cannot rule out. The
   * reader's filter is set to `ast` here, which is what its statistics and dictionary pruning
   * compare against.
   */
  private def selectRowGroups(
      split: HybridScanSplit,
      reader: HybridScanReader,
      ast: Option[CompiledExpression],
      allowDictionaryPruning: Boolean): SelectedRowGroups = {
    ast.foreach(reader.setFilter)
    val inSplit = rowGroupsInScope(split, reader, reader.allRowGroups())
    addToMetric(ROW_GROUPS_IN_INPUT, inSplit.length)
    if (inSplit.isEmpty || ast.isEmpty) {
      // No dictionary compare ran, so pruning did not take the GPU semaphore.
      SelectedRowGroups(inSplit, releaseSemaphoreBeforeHostFetch = false)
    } else {
      // Runs on the GPU without the semaphore, as it exists to bound large allocations. This
      // only allocates a few bytes per row group and frees them before returning.
      // The retry covers an OOM when other tasks have filled the GPU.
      val afterStats = NvtxRegistry.HYBRID_SCAN_FILTER_STATS {
        withRetryNoSplit[Array[Int]] {
          reader.filterRowGroupsWithStats(inSplit)
        }
      }
      addToMetric(ROW_GROUPS_PRUNED_BY_STATS, inSplit.length - afterStats.length)
      if (afterStats.isEmpty) {
        // No dictionary compare ran, so pruning did not take the GPU semaphore.
        SelectedRowGroups(afterStats, releaseSemaphoreBeforeHostFetch = false)
      } else if (!allowDictionaryPruning ||
          !scanFilters.pushed.exists(FilterToAstConverter.canPruneWithDictionary)) {
        // Reading the dictionary pages costs an IO, a copy to the device and a semaphore hold,
        // so it is only worth doing for a filter the reader can prune with.
        // No dictionary compare ran, so pruning did not take the GPU semaphore.
        SelectedRowGroups(afterStats, releaseSemaphoreBeforeHostFetch = false)
      } else {
        NvtxRegistry.HYBRID_SCAN_FILTER_DICT {
          filterRowGroupsWithDictionaries(reader, afterStats, { dictRanges =>
            addToMetric(HYBRID_SCAN_BYTES_REQUESTED, totalBytes(dictRanges))
            val afterDict = withResource(split.source.fetch(dictRanges)) { hostPages =>
              compareDictionaryPages(reader, afterStats, hostPages)
            }
            // The GPU semaphore was taken only for the compare.
            SelectedRowGroups(afterDict, releaseSemaphoreBeforeHostFetch = true)
          })
        }
      }
    }
  }

  /**
   * Narrow the footer's row groups to the ones this split owns: those whose first byte falls in
   * its range. Splits tile a file, so every row group is claimed by exactly one split.
   *
   * The row group's first byte is the lowest column chunk offset, which costs one call per row
   * group to look up.
   */
  private def rowGroupsInScope(
      split: HybridScanSplit,
      reader: HybridScanReader,
      rowGroups: Array[Int]): Array[Int] = {
    val splitEnd = split.start + split.length
    rowGroups.filter { rowGroup =>
      val ranges = reader.allColumnChunksByteRanges(Array(rowGroup))
      if (ranges.isEmpty) {
        // A row group with no column chunks has no offset to place, so give it to the first
        // split rather than dropping it.
        split.start == 0
      } else {
        val firstByte = ranges.map(_.offset()).min
        firstByte >= split.start && firstByte < splitEnd
      }
    }
  }

  /**
   * `compareDictPages` gets the dictionary pages for the ranges the reader asks for and compares
   * them: read from the file by a single-threaded read, sliced from the fetched chunks by a
   * `MULTITHREADED` task.
   */
  private def filterRowGroupsWithDictionaries(
      reader: HybridScanReader,
      rowGroups: Array[Int],
      compareDictPages: Array[ByteRange] => SelectedRowGroups): SelectedRowGroups = {
    val dictRanges = reader.dictionaryPagesByteRanges(rowGroups)
    // The reader reports one range per filter column per row group and an empty range for a chunk
    // it will not prune with, so a list of nothing but empty ranges means there is nothing to do.
    // A chunk is skipped both when its pages are not all dictionary encoded and when the footer
    // does not say how they are encoded, which a writer is allowed to leave out, so this says
    // nothing about whether the file really has dictionary pages. The empty ranges are kept and
    // passed along, because the reader matches the buffers it is given to those ranges by position.
    if (totalBytes(dictRanges) == 0) {
      // No dictionary pages to compare, so pruning did not take the GPU semaphore.
      SelectedRowGroups(rowGroups, releaseSemaphoreBeforeHostFetch = false)
    } else {
      val selected = compareDictPages(dictRanges)
      addToMetric(ROW_GROUPS_PRUNED_BY_DICT, rowGroups.length - selected.rowGroups.length)
      selected
    }
  }

  /**
   * Prune already-fetched chunks to the row groups the filter's dictionaries cannot rule out,
   * slicing the dictionary pages out of the chunks rather than reading them again. The pruned row
   * groups' IO is already spent, but their device copy and decode are saved. Takes `fetched` and
   * returns what to decode: `fetched` itself when nothing is pruned, the surviving chunks when
   * some are, or None when no row group survives.
   */
  def pruneFetchedWithDictionaries(
      reader: HybridScanReader,
      ast: Option[CompiledExpression],
      fetched: FetchedColumnChunks): Option[FetchedColumnChunks] = {
    if (ast.isEmpty ||
        !scanFilters.pushed.exists(FilterToAstConverter.canPruneWithDictionary)) {
      Some(fetched)
    } else {
      val survivors = closeOnExcept(fetched) { f =>
        ast.foreach(reader.setFilter)
        NvtxRegistry.HYBRID_SCAN_FILTER_DICT {
          filterRowGroupsWithDictionaries(reader, f.rowGroups, { dictRanges =>
            val kept = withResource(sliceDictPagesFromChunks(reader, f.rowGroups,
                f.hostChunks, dictRanges)) { pages =>
              compareDictionaryPages(reader, f.rowGroups, pages)
            }
            // Kept after the compare: the chunks are already fetched, so the decode is next.
            SelectedRowGroups(kept, releaseSemaphoreBeforeHostFetch = false)
          }).rowGroups
        }
      }
      if (survivors.length == fetched.rowGroups.length) {
        Some(fetched)
      } else {
        withResource(fetched) { f =>
          if (survivors.isEmpty) None else Some(selectSurvivingChunks(f, survivors))
        }
      }
    }
  }

  /**
   * The dictionary pages for `dictRanges`, sliced from the fetched chunks. A dictionary page is
   * the first page of its column chunk, so a non-empty range starts where exactly one chunk does
   * and is that chunk's leading bytes. An empty range (a chunk the reader will not prune with)
   * keeps its slot as an empty buffer, since the reader matches buffers to ranges by position.
   * The slices are the caller's to close.
   */
  private def sliceDictPagesFromChunks(
      reader: HybridScanReader,
      rowGroups: Array[Int],
      chunks: Array[HostMemoryBuffer],
      dictRanges: Array[ByteRange]): Array[HostMemoryBuffer] = {
    val chunkRanges = reader.allColumnChunksByteRanges(rowGroups)
    require(chunkRanges.length == chunks.length,
      "hybrid scan column chunk count does not match the fetched buffers")
    val chunkByOffset = chunkRanges.indices.map(i => chunkRanges(i).offset() -> i).toMap
    dictRanges.safeMap { r =>
      if (r.size() == 0) {
        chunks.head.slice(0, 0)
      } else {
        chunks(chunkByOffset(r.offset())).slice(0, r.size())
      }
    }
  }

  /**
   * The chunks of the surviving row groups, in row group order, as new slices that own their own
   * references, so `fetched` can be closed independently. Every selected column has one chunk in
   * every row group, so each row group's run of chunks is the same length.
   */
  private def selectSurvivingChunks(
      fetched: FetchedColumnChunks,
      survivors: Array[Int]): FetchedColumnChunks = {
    val numRowGroups = fetched.rowGroups.length
    val chunksPerRowGroup = fetched.hostChunks.length / numRowGroups
    require(chunksPerRowGroup * numRowGroups == fetched.hostChunks.length,
      "hybrid scan column chunks do not divide evenly into row groups")
    val survivorSet = survivors.toSet
    val kept = fetched.rowGroups.indices.filter(i => survivorSet.contains(fetched.rowGroups(i)))
    val keptChunks = kept.flatMap { i =>
      fetched.hostChunks.slice(i * chunksPerRowGroup, (i + 1) * chunksPerRowGroup)
    }.toArray
    new FetchedColumnChunks(kept.map(fetched.rowGroups(_)).toArray,
      keptChunks.safeMap(c => c.slice(0, c.getLength)))
  }

  /**
   * Compare the dictionary pages against the filter and return the row groups that survive. The
   * semaphore is left held: the caller releases it only if the column chunks go to host memory.
   */
  private def compareDictionaryPages(
      reader: HybridScanReader,
      rowGroups: Array[Int],
      hostPages: Array[HostMemoryBuffer]): Array[Int] = {
    // Dictionary pages are compared on the GPU, so the semaphore is held from the copy over until
    // they are freed. They are small: a writer caps a dictionary page at 1MB and gives up on
    // dictionary encoding the chunk rather than exceed it, and only the filter columns have pages
    // here.
    GpuSemaphore.acquireIfNecessary(TaskContext.get())
    withStagedOnDevice(hostPages) { pages =>
      reader.filterRowGroupsWithDictionaryPages(pages, rowGroups)
    }
  }

  /**
   * Under the GPU semaphore, copy the already-fetched host buffers to the device, or read chunks
   * the plan phase left unread straight to it, and decode them, then check the decoded schema,
   * apply the output filter and the rebase check. The semaphore is taken only now, after any host
   * read, which is what keeps the fetch off the GPU. None when no row survives the filter.
   *
   * The reader's decode-time filter is set here too, since a reader other than the one that
   * planned may decode. Takes `fetched` and closes it as soon as it is decoded, before the output
   * filter runs.
   */
  private def materialize(
      reader: HybridScanReader,
      fetched: FetchedColumnChunks,
      ast: Option[CompiledExpression],
      outputAst: Option[CompiledExpression]): Option[Table] = {
    val table = withResource(fetched) { f =>
      setDecodeFilter(reader, ast)
      f.deviceFetch match {
        case Some(deviceFetch) => materializeFromDevice(reader, f.rowGroups, deviceFetch)
        case None => materializeFromHostBuffers(reader, f)
      }
    }
    val filtered = closeOnExcept(table) { t =>
      // Before the output filter, which references columns by index.
      checkDecodedSchema(t)
      outputAst.flatMap { compiled =>
        // The decoded table outlives each attempt, so a retry filters it again.
        withRetryNoSplit[Option[Table]] {
          NvtxIdWithMetrics(NvtxRegistry.HYBRID_SCAN_OUTPUT_FILTER,
              metric(HYBRID_SCAN_OUTPUT_FILTER_TIME)) {
            applyOutputFilter(t, compiled)
          }
        }
      }
    }
    val decoded = filtered match {
      case Some(f) => withResource(table)(_ => f)
      case None => table
    }
    val materialized = closeOnExcept(decoded) { t =>
      // Skipped when the output filter returned the rows unfiltered: it already checked the ones
      // it keeps, and checking them all would fail on rejected rows.
      val alreadyChecked = outputAst.isDefined && filtered.isEmpty
      if (!alreadyChecked) {
        throwIfRebaseNeeded(t)
      }
      t
    }
    if (materialized.getRowCount == 0) {
      // The filter accepted no row of any surviving row group. Reported as no table rather than
      // an empty one, so that every way of ending up with no rows looks the same to the caller.
      withResource(materialized) { _ =>
        None
      }
    } else {
      execMetrics(NUM_OUTPUT_BATCHES) += 1
      Some(materialized)
    }
  }

  /** Copy the fetched host buffers to the device under the semaphore and decode them. */
  private def materializeFromHostBuffers(
      reader: HybridScanReader,
      fetched: FetchedColumnChunks): Table = {
    GpuSemaphore.acquireIfNecessary(TaskContext.get())
    // Timed inside the staging, so the decode time leaves out the copies and retry waits.
    withStagedOnDevice(fetched.hostChunks) { chunks =>
      NvtxIdWithMetrics(NvtxRegistry.HYBRID_SCAN_MATERIALIZE, metric(GPU_DECODE_TIME)) {
        reader.materializeAllColumns(fetched.rowGroups, chunks)
      }
    }
  }

  /**
   * Read the column chunks straight to the device and decode them. The read writes to device
   * memory, so unlike the host path the semaphore is taken before it.
   */
  private def materializeFromDevice(
      reader: HybridScanReader,
      rowGroups: Array[Int],
      deviceFetch: DeviceFetch): Table = {
    GpuSemaphore.acquireIfNecessary(TaskContext.get())
    // The device chunks do not outlive an attempt, so a retry reads them from the file again.
    withRetryNoSplit[Table] {
      val deviceChunks =
        NvtxIdWithMetrics(NvtxRegistry.HYBRID_SCAN_READ_DATA, metric(BUFFER_TIME)) {
          deviceFetch.source.fetchToDevice(deviceFetch.ranges)
        }
      withResource(deviceChunks) { chunks =>
        NvtxIdWithMetrics(NvtxRegistry.HYBRID_SCAN_MATERIALIZE, metric(GPU_DECODE_TIME)) {
          reader.materializeAllColumns(rowGroups, chunks)
        }
      }
    }
  }

  /**
   * The reader decodes columns straight from the file by name with no schema handling of its own,
   * so a column whose stored form does not match the read schema comes back as the wrong type (an
   * unsigned or widened integer, a decimal of another scale) and a column missing from the file or
   * spelled in a different case does not come back at all. Eligibility cannot catch these without
   * the file's own schema, so fail loudly here rather than return wrong results; the full gate
   * routes such files to legacy instead. GpuColumnVector.from checks the same thing only with an
   * assert, which does not run in production.
   */
  private def checkDecodedSchema(table: Table): Unit = {
    val expected = readDataSchema.fields
    if (table.getNumberOfColumns != expected.length) {
      throw new IllegalStateException(
        s"Hybrid scan decoded ${table.getNumberOfColumns} columns but the read schema has " +
          s"${expected.length}: a column is missing from the file or named differently")
    }
    expected.zipWithIndex.foreach { case (field, i) =>
      val actual = table.getColumn(i).getType
      val wanted = GpuColumnVector.getNonNestedRapidsType(field.dataType)
      if (!wanted.equals(actual)) {
        throw new IllegalStateException(
          s"Hybrid scan decoded column ${field.name} as $actual but the read schema wants " +
            s"${field.dataType.simpleString} ($wanted)")
      }
    }
  }

  /**
   * Apply `ast` to a table the reader decoded in full, unless it keeps more than
   * `filterKeepThreshold` of the rows.
   *
   * Every projected column of every surviving row group has already been decoded, so the filter
   * saves no decoding here; it shrinks the batch handed to the rest of the query, and the rows
   * that survive have to be copied out to do it. Once nearly all of them survive, that copy of
   * the whole projection costs more than the smaller batch saves, so the rows are returned as
   * they are. Spark's filter above the scan removes the rest either way, which is what makes
   * both choices correct.
   *
   * None when the rows are returned as they are, which checks the rows the filter keeps for a
   * needed rebase, as a gather or the reader's own filter would. Never closes `table`.
   */
  private def applyOutputFilter(
      table: Table,
      ast: CompiledExpression): Option[Table] = {
    withResource(ast.computeColumn(table)) { mask =>
      // A null verdict rejects the row, matching what the reader would have done with this same
      // filter, so counting the true entries counts exactly the rows a gather would keep.
      val kept = withResource(mask.sum(DType.INT32)) { sum =>
        if (sum.isValid) sum.getInt else 0
      }
      val rows = table.getRowCount
      val keepFraction = if (rows == 0) 0.0 else kept.toDouble / rows
      if (keepFraction > filterKeepThreshold) {
        // Rejected rows are harmless to return, as Spark's filter drops them, except to the
        // rebase check: the only value check run before that filter, it would fail the read on
        // a rejected row's pre-1582 date. So check only the kept rows of the datetime columns.
        datetimeColumns(table).foreach { datetimes =>
          withResource(datetimes) { t =>
            withResource(t.filter(mask))(throwIfRebaseNeeded)
          }
        }
        None
      } else {
        Some(table.filter(mask))
      }
    }
  }

  /**
   * The file's own rebase mode is unknown without its key-value metadata, so fall back on the
   * value based check the parquet-mr path uses in EXCEPTION mode: shifted dates are reported
   * rather than returned. isEligible only allows datetime types in that mode.
   *
   * Only the datetime columns are checked, since the check allocates on the GPU for every column
   * it is given. Never closes `table`, so a retry checks it again.
   */
  private def throwIfRebaseNeeded(table: Table): Unit =
    datetimeColumns(table).foreach { datetimes =>
      withResource(datetimes) { t =>
        withRetryNoSplit[Unit] {
          GpuParquetScan.throwIfRebaseNeededInExceptionMode(t, DateTimeRebaseException,
            DateTimeRebaseException)
        }
      }
    }

  /** A table of `table`'s date and timestamp columns, sharing them, or None if it has none. */
  private def datetimeColumns(table: Table): Option[Table] = {
    val columns = (0 until table.getNumberOfColumns).map(table.getColumn).filter { c =>
      c.getType == DType.TIMESTAMP_DAYS || c.getType == DType.TIMESTAMP_MICROSECONDS
    }
    if (columns.isEmpty) None else Some(new Table(columns: _*))
  }

  /**
   * The same conjuncts the reader was given, but referencing columns by projection index rather
   * than by name, for applying the filter to the table the reader returns. Only built when there
   * is a keep threshold to decide against, since that is the only case where the filter is
   * applied outside the reader.
   *
   * Both forms push the same conjuncts: which ones convert does not depend on how a column is
   * referenced.
   */
  private def outputFilter(hasFilter: Boolean): Option[CompiledExpression] = {
    if (filtersOnOutput(hasFilter)) {
      scanFilters.outputAst.map(HybridScanPipeline.compileFilter)
    } else {
      None
    }
  }

  /** Whether the output filter applies the pushed filter, rather than the reader during decode. */
  private def filtersOnOutput(hasFilter: Boolean): Boolean =
    hasFilter && filterKeepThreshold < 1.0 && scanFilters.outputAst.isDefined

  /**
   * Set the filter the reader takes byte ranges and decodes with: none when the output filter
   * applies it instead, else `ast`. libcudf selects columns from it, so the fetch and the decode
   * must both use it.
   */
  private def setDecodeFilter(reader: HybridScanReader, ast: Option[CompiledExpression]): Unit =
    if (filtersOnOutput(ast.isDefined)) reader.setFilter(null) else ast.foreach(reader.setFilter)
}

/** The hybrid scan logic that does not need a pipeline instance. */
object HybridScanPipeline extends Logging {

  /**
   * The events host-to-device copies record, one per executor core: an event can't be shared by
   * two copies open at once, only task threads copy, and no more tasks than cores run at once.
   * Created at executor startup when the scan is enabled, so that no task creates one while
   * holding the GPU semaphore.
   */
  private val freeCopyEvents = new LinkedBlockingQueue[Cuda.Event]()
  @volatile private var copyEventsCreated = false

  /** Create the copy events. Called with the GPU memory setup. */
  def init(numCores: Int): Unit = synchronized {
    require(numCores > 0, s"hybrid scan copy events need a positive core count, got $numCores")
    if (!copyEventsCreated) {
      (0 until numCores).foreach(_ => freeCopyEvents.add(new Cuda.Event()))
      copyEventsCreated = true
    }
  }

  /**
   * Run `fn` with a copy event from the pool. The copy's close syncs the event, so it is idle
   * again when it goes back.
   */
  private[parquet] def withCopyEvent[T](fn: Cuda.Event => T): T = {
    if (!copyEventsCreated) {
      // The scan was enabled by a session after startup, which skipped creating the events.
      init(math.max(GpuDeviceManager.getNumCores, 1))
    }
    val event = freeCopyEvents.take()
    try {
      fn(event)
    } finally {
      freeCopyEvents.add(event)
    }
  }

  /** Close every copy event. Called at executor shutdown, once no task can copy. */
  def shutdown(): Unit = synchronized {
    val events = freeCopyEvents.toArray(Array.empty[Cuda.Event])
    freeCopyEvents.clear()
    copyEventsCreated = false
    events.safeClose()
  }

  /** Parse the footer into a reader. The caller owns and closes both the reader and the footer. */
  private[parquet] def openReader(
      footer: HostMemoryBuffer,
      parquetOptions: ParquetOptions,
      parseTime: GpuMetric): HybridScanReader = {
    NvtxIdWithMetrics(NvtxRegistry.HYBRID_SCAN_PARSE_FOOTER, parseTime) {
      new HybridScanReader(footer, parquetOptions)
    }
  }

  /** Compile a filter. Each literal allocates a GPU scalar, so an OOM here is retried. */
  private[parquet] def compileFilter(expr: AstExpression): CompiledExpression =
    withRetryNoSplit[CompiledExpression](expr.compile())

  /**
   * Copy `chunks` to the device in packs of at most `maxPackSize` bytes and run `fn` on the device
   * buffers, which are freed when it returns. `fn` is queued on the copy's stream, so it is
   * ordered after the copy. `event` must stay open until the copy is closed and must not be
   * shared with another open copy.
   */
  private[parquet] def withStagedOnDevice[T](
      chunks: Array[HostMemoryBuffer],
      maxPackSize: Long,
      minPackSize: Long,
      event: Cuda.Event)(fn: Array[DeviceMemoryBuffer] => T): T = {
    var copied = false
    val splitCopy = (target: AutoCloseableTargetSize) => {
      if (copied) {
        // The split OOM came from fn: smaller packs don't shrink what it allocates.
        throw new GpuSplitAndRetryOOM(
          "GPU OutOfMemory: work on the staged buffers cannot be split")
      }
      // The split OOM came from the copy: retry with half the pack size, down to minPackSize.
      if (target.targetSize > target.minSize) {
        // Clamped, since halving can step past the floor, which may still fit.
        val half = math.min(target.targetSize, target.dataSize) / 2
        Seq(AutoCloseableTargetSize(math.max(half, target.minSize), target.minSize,
          target.dataSize))
      } else {
        // Throws: already at the floor.
        splitTargetSizeInHalfGpu(target)
      }
    }
    val packSize = AutoCloseableTargetSize(maxPackSize, minPackSize, chunks.map(_.getLength).sum)
    // The copy and fn share one retry block. A retry OOM from either frees the device buffers,
    // waits, then copies again and reruns fn; the host chunks outlive each attempt.
    withRetry(packSize, splitCopy) { attempt =>
      copied = false
      withResource(PackedHostToDeviceCopy.copyAsync(chunks, Cuda.DEFAULT_STREAM,
          attempt.targetSize, event)) { staged =>
        copied = true
        fn(staged.getBuffers())
      }
    }.next()
  }

  /**
   * The reader's column selection. Only the projected columns are decoded, as microsecond
   * timestamps, which is what the parquet-mr path asks libcudf for as well.
   */
  private[parquet] def parquetOptions(columnNames: Array[String]): ParquetOptions = {
    ParquetOptions.builder()
        .withTimeUnit(DType.TIMESTAMP_MICROSECONDS)
        .includeColumn(columnNames: _*)
        .build()
  }

  /**
   * Where a set of byte ranges lands in the one host buffer that holds them all.
   *
   * @param fileOrder the range indexes ordered by where they start in the file
   * @param offsets   where each range starts in the buffer, indexed as the ranges are
   * @param totalSize how large the buffer has to be
   */
  private[parquet] case class HostBufferLayout(
      fileOrder: Array[Int],
      offsets: Array[Long],
      totalSize: Long)

  /**
   * Lay the ranges out in file order rather than in the order they were asked for, so that two
   * ranges adjacent in the file are adjacent in the buffer and their reads can be coalesced into
   * one. The layout is packed: a gap between two ranges in the file is not a gap in the buffer.
   */
  private[parquet] def hostBufferLayout(ranges: Array[ByteRange]): HostBufferLayout = {
    val fileOrder = ranges.indices.sortBy(i => ranges(i).offset()).toArray
    val offsets = new Array[Long](ranges.length)
    var totalSize = 0L
    fileOrder.foreach { i =>
      offsets(i) = totalSize
      totalSize += ranges(i).size()
    }
    HostBufferLayout(fileOrder, offsets, totalSize)
  }

  /**
   * One slice per range of a buffer laid out as `layout`, which [[hostBufferLayout]] computed for
   * `ranges`, in the order requested. Each slice holds a reference to the buffer, which stays the
   * caller's to close.
   */
  private[parquet] def sliceRanges(
      buffer: HostMemoryBuffer,
      ranges: Array[ByteRange],
      layout: HostBufferLayout): Array[HostMemoryBuffer] = {
    ranges.indices.toArray.safeMap(i => buffer.slice(layout.offsets(i), ranges(i).size()))
  }

  /**
   * cuFile's alignment for a direct read: 4 KiB. A read goes straight from storage to device
   * memory only when its file offset, its size and its device address are all multiples of this.
   * If any of the three is not, the read still succeeds, but cuFile reads the whole of it into its
   * own GPU bounce buffers and copies it from there, which adds a device copy and loses much of
   * the benefit of GPUDirect Storage.
   *
   * Meeting it costs reading up to one block of unneeded bytes on each side of every span of
   * ranges, which is small next to the column chunks a hybrid scan reads.
   */
  private[parquet] val GDS_ALIGNMENT = 4096L

  private[parquet] def alignDown(value: Long): Long = value - value % GDS_ALIGNMENT

  private[parquet] def alignUp(value: Long): Long = alignDown(value + GDS_ALIGNMENT - 1)

  /**
   * Where a set of byte ranges lands in a device buffer that starts on a [[GDS_ALIGNMENT]]
   * boundary.
   *
   * @param reads     the reads to issue, at their offsets in the buffer
   * @param offsets   where each range starts in the buffer, indexed as the ranges are
   * @param totalSize how large the buffer has to be
   */
  private[parquet] case class DeviceBufferLayout(
      reads: Seq[CopyRange],
      offsets: Array[Long],
      totalSize: Long)

  /**
   * Lay the ranges out in file order, like [[hostBufferLayout]], but read whole aligned blocks of
   * the file into spans of the buffer that start on a [[GDS_ALIGNMENT]] boundary. Ranges whose
   * blocks overlap or touch share a span, so bytes that two ranges share, or a block they both
   * touch, are read once. Each range is sliced from its span at its file offset's position within
   * the span's blocks.
   *
   * Every read's file offset, size and buffer offset are multiples of [[GDS_ALIGNMENT]], except
   * where a span runs into the end of a file whose size is not a whole number of blocks. A read
   * cannot go past the end of the file, so its size there cannot be a multiple of the block. That
   * last partial block is made a read of its own, so that only it goes through cuFile's bounce
   * buffers and the rest of the span is still read directly.
   */
  private[parquet] def deviceBufferLayout(
      ranges: Array[ByteRange],
      fileSize: Long): DeviceBufferLayout = {
    // The reads stop at the end of the file, so a range past it would slice unread memory. An
    // empty range is never read, so it may be anywhere.
    ranges.foreach { r =>
      require(r.size() == 0 ||
          (r.offset() >= 0 && r.size() > 0 && r.size() <= fileSize - r.offset()),
        s"range at ${r.offset()} of ${r.size()} bytes is not within the file of $fileSize bytes")
    }
    val offsets = new Array[Long](ranges.length)
    val reads = new ArrayBuffer[CopyRange]()
    var totalSize = 0L
    var spanStart = 0L
    var blocksStart = -1L
    var blocksEnd = -1L

    def endSpan(): Unit = {
      if (blocksStart >= 0) {
        val readEnd = math.min(blocksEnd, fileSize)
        val alignedEnd = alignDown(readEnd)
        if (alignedEnd > blocksStart) {
          reads += new CopyRange(blocksStart, alignedEnd - blocksStart, spanStart)
        }
        if (readEnd > alignedEnd) {
          reads += new CopyRange(alignedEnd, readEnd - alignedEnd,
            spanStart + alignedEnd - blocksStart)
        }
        totalSize = spanStart + blocksEnd - blocksStart
      }
    }

    // An empty range has nothing to read and keeps offset 0, which any buffer can slice.
    ranges.indices.filter(i => ranges(i).size() > 0).sortBy(i => ranges(i).offset()).foreach { i =>
      val offset = ranges(i).offset()
      if (alignDown(offset) > blocksEnd) {
        endSpan()
        spanStart = totalSize
        blocksStart = alignDown(offset)
      }
      // A range nested in an earlier one ends before it, so the span keeps the furthest end.
      blocksEnd = math.max(blocksEnd, alignUp(offset + ranges(i).size()))
      offsets(i) = spanStart + offset - blocksStart
    }
    endSpan()
    DeviceBufferLayout(reads.toSeq, offsets, totalSize)
  }

  /**
   * Whether this scan's reads can go through the hybrid scan reader, reporting why not when they
   * cannot. Reported rather than left silent: the hybrid path is off by default and needs several
   * settings to line up, so a scan that quietly stays on parquet-mr is otherwise hard to tell
   * from one that ran. See [[ineligibleReason]] for the other arguments.
   *
   * @param failOnFallback throw rather than fall back, so a test meant to run on the hybrid path
   *                       cannot pass on parquet-mr
   */
  def isEligible(
      hybridScanEnabled: Boolean,
      failOnFallback: Boolean,
      readDataSchema: StructType,
      scanFilters: HybridScanFilters,
      useChunkedReader: Boolean,
      decompressAnyCpu: Boolean,
      useFieldId: Boolean,
      ignoreCorruptFiles: Boolean,
      decryptionConfigured: Boolean,
      dateRebaseMode: DateTimeRebaseMode,
      int96RebaseMode: DateTimeRebaseMode): Boolean = {
    val reason = ineligibleReason(hybridScanEnabled, readDataSchema, scanFilters,
      useChunkedReader, decompressAnyCpu, useFieldId, ignoreCorruptFiles, decryptionConfigured,
      dateRebaseMode, int96RebaseMode)
    if (hybridScanEnabled) {
      reason.foreach(reportFallback(failOnFallback, _))
    }
    reason.isEmpty
  }

  /**
   * The hybrid scan config for a scan, or None to keep it on parquet-mr. Both Parquet factories
   * call this so they decide the same way. See [[isEligible]] for what makes a scan eligible.
   *
   * @param hybridScanAllowed whether the caller supports the hybrid scan for this scan
   */
  def configFor(
      rapidsConf: RapidsConf,
      sqlConf: SQLConf,
      hadoopConf: Configuration,
      hybridScanAllowed: Boolean,
      readDataSchema: StructType,
      filters: Array[Filter],
      useChunkedReader: Boolean,
      compressCfg: CpuCompressionConfig,
      useFieldId: Boolean): Option[HybridScanConfig] = {
    val failOnFallback = rapidsConf.testParquetHybridScanFailOnFallback
    if (!rapidsConf.isParquetHybridScanEnabled) {
      None
    } else if (!hybridScanAllowed) {
      reportFallback(failOnFallback, "the hybrid scan is not supported for this read in this " +
        s"configuration, see ${RapidsConf.PARQUET_HYBRID_SCAN_ENABLED.key}")
      None
    } else {
      val pushedFilters = if (sqlConf.parquetFilterPushDown) filters else Array.empty[Filter]
      val config = HybridScanConfig(rapidsConf,
        new HybridScanFilters(readDataSchema, sqlConf.caseSensitiveAnalysis, pushedFilters))
      val eligible = isEligible(hybridScanEnabled = true, failOnFallback, readDataSchema,
        config.filters, useChunkedReader,
        compressCfg.decompressSnappyCpu || compressCfg.decompressZstdCpu,
        useFieldId && ParquetSchemaClipShims.hasFieldIds(readDataSchema),
        sqlConf.ignoreCorruptFiles, GpuParquetFileFilterHandler.isDecryptionConfigured(hadoopConf),
        DateTimeRebaseMode.fromName(SparkShimImpl.parquetRebaseRead(sqlConf)),
        DateTimeRebaseMode.fromName(SparkShimImpl.int96ParquetRebaseRead(sqlConf)))
      if (eligible) Some(config) else None
    }
  }

  /** Whether the multi-file reader type can run the hybrid scan, which COALESCING cannot. */
  def multiFileReaderTypeAllowsHybrid(rapidsConf: RapidsConf): Boolean =
    !rapidsConf.isParquetCoalesceFileReadEnabled || rapidsConf.isParquetAutoReaderEnabled

  /** Report that a read stays on the parquet-mr path although the hybrid scan is enabled. */
  def reportFallback(failOnFallback: Boolean, reason: String): Unit = {
    if (failOnFallback) {
      throw new IllegalStateException(
        s"Hybrid scan read fell back to the parquet-mr path: $reason")
    }
    logWarning(s"Hybrid scan is enabled but this read stays on the parquet-mr path: $reason")
  }

  /**
   * Why a read cannot go through the hybrid scan reader, or None when it can. A read with a
   * reason goes to the parquet-mr path instead. The reason is worth reporting: the hybrid path
   * is off by default and needs several settings to line up, so a read that quietly stays on
   * parquet-mr is otherwise hard to tell from one that ran.
   *
   * @param hybridScanEnabled whether the hybrid scan reader is enabled
   * @param readDataSchema    the columns the scan must produce
   * @param scanFilters       the data filters Spark pushed to the scan
   * @param useChunkedReader  whether the read may be split into several batches
   * @param decompressAnyCpu  whether any codec is set to decompress on the CPU
   * @param useFieldId        whether columns are matched by Parquet field ID: field ID reads are
   *                          enabled and the read schema carries field IDs
   * @param ignoreCorruptFiles whether a file that fails to read is skipped rather than failing
   *                          the query
   * @param decryptionConfigured whether the Hadoop configuration sets up Parquet decryption
   * @param dateRebaseMode    the configured date rebase-on-read mode
   * @param int96RebaseMode   the configured INT96 timestamp rebase-on-read mode
   */
  def ineligibleReason(
      hybridScanEnabled: Boolean,
      readDataSchema: StructType,
      scanFilters: HybridScanFilters,
      useChunkedReader: Boolean,
      decompressAnyCpu: Boolean,
      useFieldId: Boolean,
      ignoreCorruptFiles: Boolean,
      decryptionConfigured: Boolean,
      dateRebaseMode: DateTimeRebaseMode,
      int96RebaseMode: DateTimeRebaseMode): Option[String] = {
    // The hybrid path decodes whole row groups per batch, reads the
    // column chunks as the file stores them (no CPU decompression pass), and matches columns by
    // name.
    if (!hybridScanEnabled) {
      Some(s"the hybrid scan reader is disabled (${RapidsConf.PARQUET_HYBRID_SCAN_ENABLED.key})")
    } else if (useChunkedReader) {
      Some(s"the chunked reader is enabled (${RapidsConf.CHUNKED_READER.key})")
    } else if (decompressAnyCpu) {
      Some("a codec is set to decompress on the CPU")
    } else if (useFieldId) {
      Some("columns are matched by Parquet field ID")
    } else if (ignoreCorruptFiles) {
      // The reader fails a file whose schema it cannot decode, which would skip a readable file.
      Some("corrupt files are ignored (spark.sql.files.ignoreCorruptFiles)")
    } else if (decryptionConfigured) {
      // libcudf skips a column's encryption metadata, so an encrypted column would fail in decode
      // with no mention of encryption. The parquet-mr path reports it as unsupported.
      Some("Parquet decryption is configured")
    } else if (readDataSchema.isEmpty) {
      Some("the read projects no columns")
    } else {
      schemaReason(readDataSchema, dateRebaseMode, int96RebaseMode)
          .orElse(scanFilters.ineligibleReason)
    }
  }

  private def schemaReason(
      readDataSchema: StructType,
      dateRebaseMode: DateTimeRebaseMode,
      int96RebaseMode: DateTimeRebaseMode): Option[String] = {
    readDataSchema.fields.find(field =>
        field.name.contains(".") || !isSupportedType(field.dataType)) match {
      case Some(field) if field.name.contains(".") =>
        // Hybrid reads keep the complete file footer, so cuDF's flattened name selection can
        // resolve a literal dotted name to an unprojected struct. Use the pruned-footer reader.
        Some(s"column ${field.name} contains a literal dot")
      case Some(field) =>
        Some(s"column ${field.name} has type ${field.dataType.simpleString}")
      case None if !rebaseCheckable(readDataSchema, dateRebaseMode, int96RebaseMode) =>
        Some(s"a datetime column is read with rebase modes ${dateRebaseMode.value}/" +
          s"${int96RebaseMode.value} rather than ${DateTimeRebaseException.value}")
      case None => None
    }
  }

  /**
   * Types the hybrid path reads with no schema handling of its own. Nested types are excluded
   * because the projection is a flat list of top-level column names, TimestampNTZType because it
   * needs the file schema to be read correctly, and BinaryType because libcudf decodes a Parquet
   * byte array as a string, so the column would come back as the wrong type.
   */
  private def isSupportedType(dataType: DataType): Boolean = dataType match {
    case BooleanType | ByteType | ShortType | IntegerType | LongType => true
    case FloatType | DoubleType => true
    case StringType => true
    case DateType | TimestampType => true
    case _: DecimalType => true
    case _ => false
  }

  /**
   * Whether a needed datetime rebase would be caught. The reader checks materialized values the
   * way the parquet-mr path does in EXCEPTION mode, so any other mode has to read the file's own
   * metadata to be correct, which this path does not parse.
   */
  private def rebaseCheckable(
      readDataSchema: StructType,
      dateRebaseMode: DateTimeRebaseMode,
      int96RebaseMode: DateTimeRebaseMode): Boolean = {
    val hasDateTime = readDataSchema.exists { field =>
      field.dataType == DateType || field.dataType == TimestampType
    }
    !hasDateTime || (dateRebaseMode == DateTimeRebaseException &&
      int96RebaseMode == DateTimeRebaseException)
  }
}

/**
 * Reads one Parquet file with the libcudf hybrid scan reader, bypassing parquet-mr.
 *
 * The footer is the only part of the file parsed on the CPU. The reader then prunes row groups
 * with the pushed filter if there is one (statistics, then dictionary pages), asks libcudf which
 * column chunk byte ranges the read still needs, fetches only those, and materializes them.
 *
 * Only the conjuncts in `HybridScanFilters.pushed` are evaluated here. The output is a
 * superset of the rows the full filter accepts, which is the same contract the parquet-mr path
 * has: it prunes row groups and returns every surviving row. Spark re-applies its data filters
 * above the scan either way.
 *
 * A `PERFILE` scan builds one per split, which owns the row groups whose first byte falls in the
 * split's byte range.
 *
 * It is gated by `isEligible` to the cases it handles: whole row groups per batch (no chunked
 * reader), a flat schema of primitive types, and no field IDs.
 * Datetime values are checked for a needed rebase after materialize, since the footer metadata
 * that records how the file was written is not parsed here.
 */
private[parquet] class HybridScanPerFileParquetPartitionReader(
    split: HybridScanSplit,
    footer: HostMemoryBuffer,
    parquetOptions: ParquetOptions,
    context: HybridScanContext)
  extends PartitionReader[ColumnarBatch] {

  import HybridScanPipeline.openReader

  private val pipeline = new HybridScanPipeline(context)
  private var batchIter: GpuColumnarBatchIterator = _
  private var footerClosed = false
  // Set before the read starts, so a read that threw or a closed reader never runs it again
  // against the freed footer.
  private var isDone = false

  override def next(): Boolean = {
    if (batchIter == null && !isDone) {
      isDone = true
      batchIter = readBatch()
    }
    batchIter != null && batchIter.hasNext
  }

  override def get(): ColumnarBatch = batchIter.next()

  override def close(): Unit = {
    isDone = true
    withResource(split.source) { _ =>
      try {
        if (batchIter != null) {
          batchIter.close()
          batchIter = null
        }
      } finally {
        closeFooter()
      }
    }
  }

  private def closeFooter(): Unit = {
    if (!footerClosed) {
      footerClosed = true
      footer.close()
    }
  }

  /**
   * The read, on one thread: parse the footer, prune and fetch what the filter leaves, and split
   * it into batches, which the iterator decodes one at a time. Empty when nothing survives,
   * either because this read owns no row groups or because the filter ruled them all out.
   */
  private def readBatch(): GpuColumnarBatchIterator = {
    val ast = context.scanFilters.ast.map(HybridScanPipeline.compileFilter)
    closeOnExcept(ast) { _ =>
      val reader = openReader(footer, parquetOptions,
        context.execMetrics.getOrElse(HYBRID_SCAN_FOOTER_PARSE_TIME, NoopMetric))
      closeOnExcept(reader) { _ =>
        // The footer bytes are only read while the reader is being constructed.
        closeFooter()
        val batches = NvtxRegistry.PARQUET_READ_BATCH {
          pipeline.planAndFetch(split, reader, ast, allowDictionaryPruning = true)
            .map(pipeline.splitIntoBatches(reader, _))
            .getOrElse(Array.empty[FetchedColumnChunks])
        }
        closeOnExcept(batches)(_ => new BatchIterator(ast, reader, batches))
      }
    }
  }

  /**
   * Decodes one batch per `next`, so a split's batches are not on the GPU at once. Owns the
   * filter, the reader and the batches, and closes them once the last batch is decoded.
   */
  private class BatchIterator(
      ast: Option[CompiledExpression],
      reader: HybridScanReader,
      batches: Array[FetchedColumnChunks]) extends GpuColumnarBatchIterator(true) {
    private var nextBatch = 0
    private var pending: Option[ColumnarBatch] = None
    private var decodeClosed = false

    override def hasNext: Boolean = {
      // A batch the filter empties gives no table, so decode on until one does.
      while (pending.isEmpty && nextBatch < batches.length) {
        val fetched = batches(nextBatch)
        nextBatch += 1
        val table = NvtxRegistry.PARQUET_READ_BATCH {
          pipeline.materializeFetched(reader, ast, fetched)
        }
        pending = table.map { t =>
          withResource(t)(GpuColumnVector.from(_, context.readDataSchema.fields.map(_.dataType)))
        }
      }
      // Freed with the last decode rather than at the next call, which may come much later.
      if (nextBatch == batches.length) {
        closeDecode()
      }
      if (pending.isEmpty) {
        this.close()
      }
      pending.isDefined
    }

    /** Close the reader, filter and fetched chunks, leaving any pending batch for `next`. */
    private def closeDecode(): Unit = if (!decodeClosed) {
      decodeClosed = true
      nextBatch = batches.length
      (Seq[AutoCloseable](reader) ++ ast ++ batches).safeClose()
    }

    override def next(): ColumnarBatch = {
      if (!hasNext) {
        throw new NoSuchElementException()
      }
      val batch = pending.get
      pending = None
      batch
    }

    override def doClose(): Unit = {
      val toClose = pending
      pending = None
      withResource(toClose)(_ => closeDecode())
    }
  }
}

/**
 * The settings that shape a hybrid read, which the read itself does not decide. Everything else
 * about it — which row groups survive, which byte ranges are needed — comes from the reader.
 */
case class HybridScanConfig(
    filters: HybridScanFilters,
    filterKeepThreshold: Double,
    maxH2DPackSize: Long,
    minH2DPackSize: Long,
    gdsMode: RapidsConf.GpuDirectStorageMode.Value)

object HybridScanConfig {
  def apply(rapidsConf: RapidsConf, filters: HybridScanFilters): HybridScanConfig = {
    val maxPackSize = rapidsConf.hybridScanMaxH2DPackSize
    val minPackSize = rapidsConf.hybridScanMinH2DPackSize
    require(minPackSize <= maxPackSize,
      s"${RapidsConf.PARQUET_HYBRID_SCAN_MIN_H2D_PACK_SIZE.key} ($minPackSize) must be at most " +
        s"${RapidsConf.PARQUET_HYBRID_SCAN_MAX_H2D_PACK_SIZE.key} ($maxPackSize)")
    HybridScanConfig(filters, rapidsConf.hybridScanSingleStageFilterKeepThreshold,
      maxPackSize, minPackSize, rapidsConf.readerGdsMode)
  }
}

/**
 * A scan's data filters as its hybrid reads use them, worked out once for the whole scan. Which
 * conjuncts to push is decided on the driver; their ASTs are built lazily on the executor, since
 * cuDF's AST does not serialize.
 *
 * @param readDataSchema  the columns the scan must produce
 * @param isCaseSensitive whether column name matching is case-sensitive
 * @param filters         the data filters Spark pushed to the scan
 */
class HybridScanFilters(
    readDataSchema: StructType,
    isCaseSensitive: Boolean,
    val filters: Array[Filter]) extends Serializable {

  private val byName = FilterToAstConverter(readDataSchema, isCaseSensitive,
    useColumnNames = true)

  private val conjuncts = FilterToAstConverter.splitConjuncts(filters)

  /**
   * Conjuncts on a timestamp column are withheld: it may be stored as INT96, whose statistics
   * cannot be compared with a literal, and only the file's schema says which. So are conjuncts
   * with a date before 1582-10-15: a file written with LEGACY rebasing stores such dates in
   * another calendar, which only its footer metadata says, so pruning could drop every row group
   * before the decode-time rebase check sees one. Spark applies the withheld ones above the scan.
   */
  private def isPushable(conjunct: Filter): Boolean =
    !FilterToAstConverter.getReferencedColumns(conjunct)
      .exists(byName.columnType(_).contains(TimestampType)) &&
      !FilterToAstConverter.getLiterals(conjunct).flatMap(FilterToAstConverter.dateLiteralDays)
        .exists(_ < RebaseDateTime.lastSwitchJulianDay)

  /** The conjuncts the reader may be given. */
  val pushable: Array[Filter] = conjuncts.filter(isPushable)

  /**
   * The conjuncts the reader applies, and those Spark applies above the scan. Eligibility decides
   * them on the driver, and they are serialized with the factory so executors do not redecide.
   */
  private lazy val split: (Array[Filter], Array[Filter]) = {
    val plan = byName.planPushdown(pushable)
    (plan.pushed, conjuncts.filterNot(isPushable) ++ plan.residual)
  }

  def pushed: Array[Filter] = split._1

  def residual: Array[Filter] = split._2

  /** `pushed`'s AST, referencing columns by name, for the reader to prune and filter with. */
  @transient lazy val ast: Option[AstExpression] = byName.pushedAst(pushed)

  /** `pushed`'s AST referencing columns by projection index, to filter the reader's output. */
  @transient lazy val outputAst: Option[AstExpression] =
    FilterToAstConverter(readDataSchema, isCaseSensitive, useColumnNames = false)
      .pushedAst(pushed)

  /**
   * Why the filter is not safe to push, or None. Every conjunct left over has to be one the
   * scan's own output can be filtered on afterwards.
   */
  def ineligibleReason: Option[String] = {
    if (!byName.resolvesAllColumns(residual)) {
      Some("a conjunct that cannot be pushed reads a column the scan does not output")
    } else {
      None
    }
  }
}
