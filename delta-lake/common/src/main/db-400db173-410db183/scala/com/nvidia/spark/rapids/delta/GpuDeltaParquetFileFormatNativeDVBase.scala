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

package com.nvidia.spark.rapids.delta

import java.io.IOException
import java.lang.reflect.{InvocationHandler, Method, Proxy}
import java.util.concurrent.{Callable, FutureTask}

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf._
import com.databricks.sql.io.{RowIndexFilterProvider, RowIndexFilterType}
import com.databricks.sql.transaction.tahoe.{
  DeltaColumnMapping,
  DeltaColumnMappingMode,
  IdMapping,
  NameMapping,
  NoMapping
}
import com.databricks.sql.transaction.tahoe.actions.{DeletionVectorDescriptor, Metadata, Protocol}
import com.databricks.sql.transaction.tahoe.deletionvectors.RoaringBitmapArray
import com.databricks.sql.transaction.tahoe.schema.SchemaMergingUtils
import com.databricks.sql.transaction.tahoe.sources.DeltaSQLConf
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.GpuMetric._
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO
import com.nvidia.spark.rapids.parquet._
import org.apache.commons.lang3.exception.ExceptionUtils
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.parquet.hadoop.metadata._
import org.apache.parquet.schema.MessageType

import org.apache.spark.TaskContext
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.internal.Logging
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.UnsafeProjection
import org.apache.spark.sql.connector.read.{InputPartition, PartitionReader, PartitionReaderFactory}
import org.apache.spark.sql.execution.QueryExecutionException
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, PartitionedFile}
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.sources._
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector => SparkVector}
import org.apache.spark.util.SerializableConfiguration

/** Optional metadata columns emitted by cuDF's Parquet deletion-vector reader. */
private case class DeletionVectorOutputColumns(rowIndexColumn: Option[Int] = None) {
  def needsRowIndex: Boolean = rowIndexColumn.isDefined

  /**
   * Replaces the synthetic row-index placeholder after Parquet schema evolution. cuDF prepends
   * source row indexes to deletion-vector reads, so callers separate that column before schema
   * evolution and transfer it here. This method takes ownership of both inputs.
   * TODO (NVIDIA/cudf-spark#16429): Skip the synthetic field during schema evolution and insert
   * the cast index afterwards, avoiding the null placeholder allocated outside the chunk limit.
   */
  def populateAndClose(table: Table, cudfRowIndex: Option[ColumnVector]): Table = {
    if (!needsRowIndex) {
      cudfRowIndex.foreach(_.safeClose())
      table
    } else {
      withResource(cudfRowIndex) { rowIndexToClose =>
        withResource(table) { tableToClose =>
          require(rowIndexToClose.isDefined,
            "cuDF row-index output does not match the requested metadata columns")
          val outputIndex = rowIndexColumn.get
          require(outputIndex >= 0 && outputIndex < tableToClose.getNumberOfColumns,
            s"Metadata column index $outputIndex is outside the " +
              s"${tableToClose.getNumberOfColumns}-column output")
          withResource(rowIndexToClose.get.castTo(DType.INT64)) { rowIndexReplacement =>
            val columns = (0 until tableToClose.getNumberOfColumns).map { index =>
              if (index == outputIndex) rowIndexReplacement else tableToClose.getColumn(index)
            }
            new Table(columns: _*)
          }
        }
      }
    }
  }
}

private object DeletionVectorOutputColumns {
  def fromDmlSchema(readDataSchema: StructType): DeletionVectorOutputColumns = {
    DeletionVectorOutputColumns(
      Option(GpuDeltaParquetFileFormatBase.findGpuRowIndexColumn(readDataSchema))
        .filter(_ >= 0))
  }

  def fromSchema(
      readDataSchema: StructType,
      rowIndexColumnName: String): DeletionVectorOutputColumns = {
    val rowIndex = readDataSchema.fieldNames.indexOf(rowIndexColumnName) match {
      case -1 => None
      case index => Some(index)
    }
    DeletionVectorOutputColumns(rowIndex)
  }
}

/**
 * Visits the rows of one window of a deletion vector that are not marked. The plugin shades
 * RoaringBitmap, but DBR's bitmap API takes the unshaded consumer interface, so the call is bridged
 * with a proxy of the interface loaded from DBR's own class loader.
 */
private object UnmarkedRowRuns {
  // The consumer type is taken from the method rather than named, because the build would also
  // relocate a class name given as a string.
  private val forAllInRange = classOf[RoaringBitmapArray].getMethods
    .find(_.getName == "forAllInRange").get
  private val consumerClass = forAllInRange.getParameterTypes()(2)

  /** Calls absent(from, until) with positions relative to start, in ascending order. */
  def foreach(bitmap: RoaringBitmapArray, start: Long, length: Int)(
      absent: (Int, Int) => Unit): Unit = {
    val handler = new InvocationHandler {
      override def invoke(proxy: AnyRef, method: Method, args: Array[AnyRef]): AnyRef = {
        method.getName match {
          case "acceptAbsent" =>
            val position = args(0).asInstanceOf[java.lang.Integer].intValue()
            absent(position, position + 1)
            null
          case "acceptAllAbsent" =>
            absent(args(0).asInstanceOf[java.lang.Integer].intValue(),
              args(1).asInstanceOf[java.lang.Integer].intValue())
            null
          case "hashCode" => Int.box(System.identityHashCode(proxy))
          case "equals" => Boolean.box(proxy eq args(0))
          case "toString" => "UnmarkedRowRuns consumer"
          case _ => null // marked rows need no work
        }
      }
    }
    val consumer = Proxy.newProxyInstance(
      consumerClass.getClassLoader, Array[Class[_]](consumerClass), handler)
    forAllInRange.invoke(bitmap, Long.box(start), Int.box(length), consumer)
  }
}

/** File-relative physical row indexes, kept as (offset, count) ranges until built on the GPU. */
private object PhysicalRowIndexes {
  /**
   * Row-group ranges minus the rows marked in a deletion vector. Only the bitmap window of each
   * row group is visited, so the cost follows the rows being read rather than the size of the
   * file's whole bitmap, and a file without a deletion vector costs nothing. Memory is bounded by
   * the number of surviving runs rather than the number of rows.
   */
  def survivingRanges(
      rowGroupOffsets: Array[Long],
      rowGroupNumRows: Array[Int],
      deletedRows: RoaringBitmapArray): Array[(Long, Int)] = {
    require(rowGroupOffsets.length == rowGroupNumRows.length)
    val ranges = ArrayBuffer.empty[(Long, Int)]
    val noDeletedRows = deletedRows.cardinality == 0
    rowGroupOffsets.indices.filter(rowGroupNumRows(_) > 0).foreach { group =>
      val offset = rowGroupOffsets(group)
      val numRows = rowGroupNumRows(group)
      if (noDeletedRows) {
        ranges += ((offset, numRows))
      } else {
        // Positions are relative to the window start. Adjacent absent runs are merged.
        var runStart = 0
        var runEnd = 0
        def flush(): Unit = {
          if (runEnd > runStart) ranges += ((offset + runStart, runEnd - runStart))
        }
        def absent(from: Int, until: Int): Unit = {
          if (from != runEnd) {
            flush()
            runStart = from
          }
          runEnd = until
        }
        UnmarkedRowRuns.foreach(deletedRows, offset, numRows)(absent)
        flush()
      }
    }
    ranges.toArray
  }

  /** Includes the temporary index chunks held while concatenating a batch. */
  def maxBatchRows(
      readSchema: StructType,
      partitionSchema: StructType,
      maxReadBatchSizeRows: Int,
      maxBatchSizeBytes: Long): Int = {
    val batchSchema = StructType(readSchema.fields ++ partitionSchema.fields)
    var low = 1L
    var high = math.max(1, maxReadBatchSizeRows).toLong
    while (low < high) {
      val mid = low + (high - low + 1) / 2
      val estimatedBytes = GpuBatchUtils.estimateGpuMemory(batchSchema, mid) +
        mid * LongType.defaultSize
      if (estimatedBytes <= maxBatchSizeBytes) {
        low = mid
      } else {
        high = mid - 1
      }
    }
    low.toInt
  }

  /** Splits on CPU, retaining file-relative offsets even when a batch ends inside a row group. */
  def batchRanges(
      rowGroupRanges: Array[(Long, Int)],
      maxBatchRows: Int): Iterator[Array[(Long, Int)]] = {
    require(maxBatchRows > 0, "Row-index batches must contain at least one row")
    new Iterator[Array[(Long, Int)]] {
      private val groups = rowGroupRanges.iterator.filter(_._2 > 0).buffered
      private var consumedRows = 0

      override def hasNext: Boolean = groups.hasNext

      override def next(): Array[(Long, Int)] = {
        if (!hasNext) {
          throw new NoSuchElementException("No more row-index ranges")
        }
        val batch = ArrayBuffer.empty[(Long, Int)]
        var batchRows = 0
        while (groups.hasNext && batchRows < maxBatchRows) {
          val (offset, numRows) = groups.head
          val rows = math.min(numRows - consumedRows, maxBatchRows - batchRows)
          batch += ((offset + consumedRows, rows))
          batchRows += rows
          consumedRows += rows
          if (consumedRows == numRows) {
            groups.next()
            consumedRows = 0
          }
        }
        batch.toArray
      }
    }
  }

  /**
   * Builds the indexes of already flattened file-relative ranges with a constant number of GPU
   * operations however many ranges there are; the caller owns the result. Fragmented deletion
   * vectors produce many short ranges, so a column per range would be needlessly expensive.
   */
  def buildColumn(rowGroupRanges: Array[(Long, Int)]): ColumnVector = {
    if (rowGroupRanges.isEmpty) {
      ColumnVector.fromLongs()
    } else if (rowGroupRanges.length == 1) {
      val (offset, numRows) = rowGroupRanges.head
      withResource(Scalar.fromLong(offset))(ColumnVector.sequence(_, numRows))
    } else {
      // index = (range start - rows in earlier ranges) repeated for each row + position in batch
      val shifts = new Array[Long](rowGroupRanges.length)
      val counts = new Array[Int](rowGroupRanges.length)
      var previousRows = 0L
      rowGroupRanges.zipWithIndex.foreach { case ((offset, numRows), i) =>
        shifts(i) = offset - previousRows
        counts(i) = numRows
        previousRows += numRows
      }
      // The inputs are closed as soon as the repeated shifts exist to keep the scopes shallow.
      val repeated = withResource(ColumnVector.fromLongs(shifts: _*)) { shiftColumn =>
        withResource(ColumnVector.fromInts(counts: _*)) { countColumn =>
          withResource(new Table(shiftColumn))(_.repeat(countColumn))
        }
      }
      withResource(repeated) { repeatedShifts =>
        withResource(Scalar.fromLong(0L)) { zero =>
          withResource(ColumnVector.sequence(zero, Math.toIntExact(previousRows))) { positions =>
            repeatedShifts.getColumn(0).add(positions)
          }
        }
      }
    }
  }
}

/**
 * This is the version 2 of the Delta Parquet file format implementation, which uses the
 * new deletion vector APIs in cuDF. Unlike the previous version where deletion vectors
 * are materialized into boolean columns and processed in a FilterExec, the deletion vectors
 * are passed to the Parquet reader and applied during reading with no materialization.
 *
 * Note that we do not support the DataSourceV2 API for Delta Lake tables yet.
 */
abstract class GpuDeltaParquetFileFormatNativeDVBase(
    @transient private val relation: HadoopFsRelation,
    private val protocol: Protocol,
    private val metadata: Metadata,
    private val generateRowIndexFilterId: Boolean = false,
    private val generateRowIndexFilterColumn: Boolean = false,
    private val nullableRowTrackingConstantFields: Boolean = false,
    private val nullableRowTrackingGeneratedFields: Boolean = false,
    private val optimizationsEnabled: Boolean = true,
    private val tablePath: Option[String] = None,
    private val isCDCRead: Boolean = false,
    private val lowShuffleMergeDiscoveryScan: Boolean,
    private val lowShuffleMergeRowIndexColumn: String,
    private val lowShuffleMergeRetentionScan: Boolean = false
) extends GpuDeltaParquetFileFormatBase with Logging {

  require(!(lowShuffleMergeDiscoveryScan && lowShuffleMergeRetentionScan),
    "A scan cannot be both a low-shuffle merge discovery scan and a retention scan")

  // Validate either we have all arguments for DV enabled read or none of them.

  if (hasDeletionVectorRead) {
    SparkSession.getActiveSession.map { session =>
      val useMetadataRowIndex =
        session.sessionState.conf.getConf(DeltaSQLConf.DELETION_VECTORS_USE_METADATA_ROW_INDEX)

      // We currently support the 'useMetadataRowIndex' mode only.
      // Tagging keeps the scan on CPU when 'useMetadataRowIndex = false'.
      require(useMetadataRowIndex,
        "useMetadataRowIndex must be enabled to support Delta table scan with deletion vectors")

      require(useMetadataRowIndex == optimizationsEnabled,
        "Wrong arguments for Delta table scan with deletion vectors")
    }
  }

  override val columnMappingMode: DeltaColumnMappingMode = metadata.columnMappingMode
  override val referenceSchema: StructType = metadata.schema

  if (columnMappingMode == IdMapping) {
    val requiredReadConf = SQLConf.PARQUET_FIELD_ID_READ_ENABLED
    require(SparkSession.getActiveSession.exists(_.sessionState.conf.getConf(requiredReadConf)),
      s"${requiredReadConf.key} must be enabled to support Delta id column mapping mode")
    val requiredWriteConf = SQLConf.PARQUET_FIELD_ID_WRITE_ENABLED
    require(SparkSession.getActiveSession.exists(_.sessionState.conf.getConf(requiredWriteConf)),
      s"${requiredWriteConf.key} must be enabled to support Delta id column mapping mode")
  }

  /**
   * Delta 3.3+ has an extra nested field-id metadata key that must not be passed into the
   * Parquet reader after name mapping rewrites.
   */
  override def prepareSchema(inputSchema: StructType): StructType = {
    // Synthetic row indexes have no table column-mapping entry. Discovery uses a
    // collision-safe name; DML metadata indexes are marked on the field itself.
    def isSyntheticRowIndex(field: StructField): Boolean =
      GpuDeltaParquetFileFormatBase.isGpuRowIndexColumn(field) ||
        (lowShuffleMergeDiscoveryScan && field.name == lowShuffleMergeRowIndexColumn)
    val mappedSchema = DeltaColumnMapping.createPhysicalSchema(
      StructType(inputSchema.filterNot(isSyntheticRowIndex)), referenceSchema, columnMappingMode)
    val physicalSchema = if (columnMappingMode == NameMapping) {
      SchemaMergingUtils.transformColumns(mappedSchema) { (_, field, _) =>
        field.copy(metadata = new MetadataBuilder()
          .withMetadata(field.metadata)
          .remove(DeltaColumnMapping.PARQUET_FIELD_ID_METADATA_KEY)
          .remove(DeltaColumnMapping.PARQUET_FIELD_NESTED_IDS_METADATA_KEY)
          .build())
      }
    } else {
      mappedSchema
    }
    val mappedFields = physicalSchema.iterator
    StructType(inputSchema.map { field =>
      if (isSyntheticRowIndex(field)) field
      else mappedFields.next()
    })
  }

  /**
   * Helper method copied from Apache Spark
   * sql/catalyst/src/main/scala/org/apache/spark/sql/connector/catalog/CatalogV2Implicits.scala
   */
  private def quoteIfNeeded(part: String): String = {
    if (part.matches("[a-zA-Z0-9_]+") && !part.matches("\\d+")) {
      part
    } else {
      s"`${part.replace("`", "``")}`"
    }
  }

  /**
   * Prepares filters so that they can be pushed down into the Parquet reader.
   *
   * If column mapping is enabled, then logical column names in the filters will be replaced with
   * their corresponding physical column names. This is necessary as the Parquet files will use
   * physical column names, and the requested schema pushed down in the Parquet reader will also use
   * physical column names.
   * File-relative row-group offsets survive filtering and splitting, including low-shuffle scans.
   */
  private def prepareFiltersForRead(filters: Seq[Filter]): Seq[Filter] = {
    if (!optimizationsEnabled) {
      Seq.empty
    } else if (columnMappingMode != NoMapping) {
      val physicalNameMap = DeltaColumnMapping.getLogicalNameToPhysicalNameMap(referenceSchema)
        .map {
          case (logicalName, physicalName) =>
            (logicalName.map(quoteIfNeeded).mkString("."),
              physicalName.map(quoteIfNeeded).mkString("."))
        }
      filters.flatMap(RapidsDeletionVectors.translateFilterForColumnMapping(_, physicalNameMap))
    } else {
      filters
    }
  }

  override def isSplitable(sparkSession: SparkSession,
      options: Map[String, String],
      path: Path): Boolean = optimizationsEnabled

  def hasTablePath: Boolean = tablePath.isDefined

  private def hasDeletionVectorRead: Boolean =
    generateRowIndexFilterId || generateRowIndexFilterColumn || tablePath.isDefined

  @transient private lazy val deletionVectorReadInfo: Option[RapidsDeletionVectorReadInfo] =
    RapidsDeletionVectors.buildDeletionVectorReadInfo(relation, tablePath)

  private def hasNonEmptyDeletionVectors(info: RapidsDeletionVectorReadInfo): Boolean = {
    info.filePathToDVMap.values.exists(_.descriptor.cardinality != 0) ||
      info.filePathToFilterProvider.values.exists(_.getCardinality != 0)
  }

  private def requiresPhysicalRowIndex(schema: StructType): Boolean =
    GpuDeltaParquetFileFormatBase.findGpuRowIndexColumn(schema) >= 0

  private def isRetentionLookup(
      dv: RapidsDeletionVectors.DeletionVectorLookupResult): Boolean =
    lowShuffleMergeRetentionScan || RapidsDeletionVectors.isRetentionFilter(dv)

  private def computeNumDeletedRows(
      serializedBitmap: HostMemoryBuffer,
      isRetention: Boolean,
      rowGroupOffsets: Array[Long],
      rowGroupNumRows: Array[Int],
      maxChunkRows: Int): Long = {
    val dvInfo = new DeletionVector.DeletionVectorInfo(
      serializedBitmap, isRetention, rowGroupOffsets, rowGroupNumRows)
    GpuSemaphore.acquireIfNecessary(TaskContext.get())
    RmmRapidsRetryIterator.withRetryNoSplit {
      DeletionVector.computeNumDeletedRows(dvInfo, maxChunkRows)
    }
  }

  private def totalNumRows(rowGroupNumRows: Array[Int]): Long =
    rowGroupNumRows.foldLeft(0L)(_ + _)

  /**
   * Builds batches holding only the surviving physical row indexes of the given row groups. Every
   * other requested column is null. The indexes are expanded on the GPU from row ranges, one
   * bounded batch at a time.
   */
  private def physicalRowIndexBatches(
      schema: StructType,
      partitionSchema: StructType,
      rowGroupOffsets: Array[Long],
      rowGroupNumRows: Array[Int],
      deletedRows: RoaringBitmapArray,
      rowLimit: Int,
      byteLimit: Long,
      expectedRows: Option[Long] = None): Iterator[ColumnarBatch] = {
    val ranges = PhysicalRowIndexes.survivingRanges(rowGroupOffsets, rowGroupNumRows, deletedRows)
    expectedRows.foreach { rows =>
      val survivors = ranges.iterator.map(_._2.toLong).sum
      require(survivors == rows, s"Expected $rows surviving rows but found $survivors")
    }
    val maxRows = PhysicalRowIndexes.maxBatchRows(schema, partitionSchema, rowLimit, byteLimit)
    PhysicalRowIndexes.batchRanges(ranges, maxRows).map { batchRanges =>
      val rows = batchRanges.iterator.map(_._2).sum
      RmmRapidsRetryIterator.withRetryNoSplit {
        GpuSemaphore.acquireIfNecessary(TaskContext.get())
        withResource(PhysicalRowIndexes.buildColumn(batchRanges)) { indexes =>
          val columns = schema.fields.safeMap { field =>
            if (GpuDeltaParquetFileFormatBase.isGpuRowIndexColumn(field)) {
              GpuColumnVector.from(indexes.incRefCount(), LongType).asInstanceOf[SparkVector]
            } else {
              GpuColumnVector.fromNull(rows, field.dataType).asInstanceOf[SparkVector]
            }
          }
          closeOnExcept(columns) { _ =>
            new ColumnarBatch(columns, rows)
          }
        }
      }
    }
  }

  override def hashCode(): Int = getClass.getCanonicalName.hashCode()

  /////////////////////////////////
  //
  // Extensions for PERFILE reader
  //
  /////////////////////////////////

  private def wrapWithRetentionRowCounter(
      reader: PartitionReader[ColumnarBatch],
      retentionRowCountMetric: Option[SQLMetric]): PartitionReader[ColumnarBatch] = {
    retentionRowCountMetric match {
      case Some(metric) =>
        new PartitionReader[ColumnarBatch] {
          private var countedCurrent = false

          override def next(): Boolean = {
            countedCurrent = false
            reader.next()
          }

          override def get(): ColumnarBatch = {
            val batch = reader.get()
            if (!countedCurrent) {
              metric.add(batch.numRows())
              countedCurrent = true
            }
            batch
          }

          override def close(): Unit = reader.close()
        }
      case None => reader
    }
  }

  private def resolveScanDvState(options: Map[String, String]): (
      Option[Broadcast[RapidsDeletionVectorReadInfo]],
      Option[RapidsDeletionVectorReadInfo],
      Option[SQLMetric]) = {
    val scanState = LowShuffleMergeScanContext.get(options)
    val broadcastedDvReadInfo = scanState.flatMap(_.broadcastedDvReadInfo)
    val inlineDvReadInfo = if (broadcastedDvReadInfo.isDefined) None else deletionVectorReadInfo
    val retentionMetric = if (lowShuffleMergeRetentionScan) {
      scanState.flatMap(_.retentionRowCountMetric)
    } else {
      None
    }
    (broadcastedDvReadInfo, inlineDvReadInfo, retentionMetric)
  }

  override def createPartitionReaderFactory(sqlConf: SQLConf,
      broadcastedConf: Broadcast[SerializableConfiguration],
      dataSchema: StructType,
      readDataSchema: StructType,
      partitionSchema: StructType,
      filters: Seq[Filter],
      rapidsConf: RapidsConf,
      metrics: Map[String, GpuMetric],
      options: Map[String, String]) : GpuParquetPartitionReaderFactoryBase = {
    val (broadcastedDvReadInfo, inlineDvReadInfo, retentionRowCountMetric) =
      resolveScanDvState(options)
    val effectiveDvInfo = broadcastedDvReadInfo.map(_.value).orElse(inlineDvReadInfo)
    val effectiveTablePath = tablePath.orElse(
      effectiveDvInfo.filter(info =>
        lowShuffleMergeRetentionScan || hasNonEmptyDeletionVectors(info) ||
          requiresPhysicalRowIndex(readDataSchema))
        .map(_.tablePath))
    GpuDeltaParquetPartitionReaderFactory(
      sqlConf,
      broadcastedConf,
      dataSchema,
      readDataSchema,
      partitionSchema,
      filters.toArray,
      rapidsConf,
      metrics,
      options,
      broadcastedDvReadInfo,
      inlineDvReadInfo,
      effectiveTablePath,
      retentionRowCountMetric)
  }

  override def buildReaderWithPartitionValuesAndMetrics(
      sparkSession: SparkSession,
      dataSchema: StructType,
      partitionSchema: StructType,
      requiredSchema: StructType,
      filters: Seq[Filter],
      options: Map[String, String],
      hadoopConf: Configuration,
      metrics: Map[String, GpuMetric])
  : PartitionedFile => Iterator[InternalRow] = {
    super.buildReaderWithPartitionValuesAndMetrics(
      sparkSession,
      dataSchema,
      partitionSchema,
      requiredSchema,
      // Prepare filters for pushdown
      prepareFiltersForRead(filters),
      options,
      hadoopConf,
      metrics)
  }

  case class GpuDeltaParquetPartitionReaderFactory(
      @transient sqlConf: SQLConf,
      broadcastedConf: Broadcast[SerializableConfiguration],
      dataSchema: StructType,
      readDataSchema: StructType,
      partitionSchema: StructType,
      filters: Array[Filter],
      @transient rapidsConf: RapidsConf,
      metrics: Map[String, GpuMetric],
      params: Map[String, String],
      broadcastedDvReadInfo: Option[Broadcast[RapidsDeletionVectorReadInfo]],
      deletionVectorReadInfo: Option[RapidsDeletionVectorReadInfo],
      tablePathOpt: Option[String],
      retentionRowCountMetric: Option[SQLMetric] = None
  ) extends GpuParquetPartitionReaderFactoryBase(sqlConf, broadcastedConf, dataSchema,
    readDataSchema, partitionSchema, rapidsConf, metrics = metrics, params = params) {

    private def effectiveDeletionVectorReadInfo: Option[RapidsDeletionVectorReadInfo] =
      broadcastedDvReadInfo.map(_.value).orElse(deletionVectorReadInfo)

    override def buildColumnarReader(
        partitionedFile: PartitionedFile): PartitionReader[ColumnarBatch] = {
      wrapWithRetentionRowCounter(super.buildColumnarReader(partitionedFile),
        retentionRowCountMetric)
    }

    protected override def buildBaseColumnarParquetReader(
        file: PartitionedFile): PartitionReader[ColumnarBatch] = {
      // we need to copy the Hadoop Configuration because filter push down can mutate it,
      // which can affect other tasks.
      val conf = new Configuration(broadcastedConf.value.value)
      val startTime = System.nanoTime()
      val singleFileInfo = filterHandler.filterBlocks(fileIO, footerReadType, file, conf, filters,
        readDataSchema)
      metrics.get(FILTER_TIME).foreach {
        _ += (System.nanoTime() - startTime)
      }
      metrics.get(ROW_GROUPS_FETCHED).foreach(_ += singleFileInfo.numRowGroups)
      new DeltaParquetPartitionReader(fileIO, conf, file, singleFileInfo.filePath,
        singleFileInfo.blocks, singleFileInfo.schema, isCaseSensitive, readDataSchema,
        partitionSchema, debugDumpPrefix, debugDumpAlways, maxReadBatchSizeRows,
        maxReadBatchSizeBytes, targetSizeBytes, maxGpuColumnSizeBytes, useChunkedReader,
        maxChunkedReaderMemoryUsageSizeBytes, skipReadEstimate, compressCfg,
        metrics, singleFileInfo.dateRebaseMode, singleFileInfo.timestampRebaseMode,
        singleFileInfo.hasInt96Timestamps, readUseFieldId,
        effectiveDeletionVectorReadInfo, tablePathOpt)
    }
  }

  class DeltaParquetPartitionReader(
      override val fileIO: RapidsFileIO,
      override val conf: Configuration,
      split: PartitionedFile,
      filePath: Path,
      clippedBlocks: Iterable[BlockMetaData],
      clippedParquetSchema: MessageType,
      override val isSchemaCaseSensitive: Boolean,
      readDataSchema: StructType,
      partitionSchema: StructType,
      debugDumpPrefix: Option[String],
      debugDumpAlways: Boolean,
      maxReadBatchSizeRows: Integer,
      maxReadBatchSizeBytes: Long,
      targetBatchSizeBytes: Long,
      maxGpuColumnSizeBytes: Long,
      useChunkedReader: Boolean,
      maxChunkedReaderMemoryUsageSizeBytes: Long,
      skipReadEstimate: Boolean,
      override val compressCfg: CpuCompressionConfig,
      override val execMetrics: Map[String, GpuMetric],
      dateRebaseMode: DateTimeRebaseMode,
      timestampRebaseMode: DateTimeRebaseMode,
      hasInt96Timestamps: Boolean,
      useFieldId: Boolean,
      deletionVectorReadInfo: Option[RapidsDeletionVectorReadInfo],
      tablePathOpt: Option[String])
    extends AbstractParquetPartitionReader(
    fileIO, conf, split, filePath, clippedBlocks, clippedParquetSchema, isSchemaCaseSensitive,
    readDataSchema, partitionSchema, debugDumpPrefix, debugDumpAlways, maxReadBatchSizeRows,
    maxReadBatchSizeBytes, targetBatchSizeBytes, skipReadEstimate, compressCfg, execMetrics,
    useFieldId) {

    override protected def readBuffer(
        parquetOpts: ParquetOptions,
        colTypes: Array[DataType],
        chunkedBlocks: Seq[BlockMetaData],
        dataBuffer: SpillableHostBuffer
    ): Iterator[ColumnarBatch] = {
      if (dataBuffer.length == 0) {
        dataBuffer.close()
        CachedGpuBatchIterator(EmptyTableReader, colTypes)
      } else {
        RmmRapidsRetryIterator.withRetryNoSplit(dataBuffer) { _ =>
          val dvLookup = tablePathOpt.map(_ =>
            RapidsDeletionVectors.lookupDeletionVector(split, deletionVectorReadInfo))
          val isRetention = dvLookup.exists(isRetentionLookup)
          val maybeSerializedDV = tablePathOpt.map { tp =>
            if (lowShuffleMergeRetentionScan) {
              val dv = dvLookup.get
              if (dv.dvDescriptor.isEmpty && dv.filterType.isEmpty &&
                  dv.rowIndexFilterProvider.isEmpty) {
                throw new IllegalStateException(
                  s"Missing retention deletion vector for low shuffle merge file: " +
                    s"${split.filePath}")
              }
            }
            RapidsDeletionVectors.loadDeletionVector(conf, split, tp, deletionVectorReadInfo)
          }
          if (lowShuffleMergeRetentionScan && maybeSerializedDV.isEmpty) {
            throw new IllegalStateException(
              s"Missing retention deletion vector table path for low shuffle merge file: " +
                s"${split.filePath}")
          }
          closeOnExcept(maybeSerializedDV) { _ =>
            val (rowGroupOffsets, rowGroupNumRows) =
              RapidsDeletionVectors.getRowGroupMetadata(chunkedBlocks)
            val maybeDvInfo = maybeSerializedDV.map(serializedDV =>
              new DeletionVector.DeletionVectorInfo(serializedDV,
                isRetention, rowGroupOffsets, rowGroupNumRows))

            val hostBuf = dataBuffer.getDataHostBuffer()
            // Duplicate request is ok, and start to use the GPU just after the host
            // buffer is ready to not block CPU things.
            GpuSemaphore.acquireIfNecessary(TaskContext.get())
            val producer = if (maybeDvInfo.isDefined) {
              // MakeParquetTableWithDVProducer will try to close the hostBuf and dvInfo
              MakeParquetTableWithDVProducer(
                useChunkedReader,
                maxChunkedReaderMemoryUsageSizeBytes, conf,
                targetBatchSizeBytes, parquetOpts,
                Array(hostBuf), metrics,
                dateRebaseMode, timestampRebaseMode,
                isSchemaCaseSensitive,
                useFieldId, readDataSchema,
                clippedParquetSchema, Array(split),
                debugDumpPrefix, debugDumpAlways,
                deletionVectorInfos = Array(maybeDvInfo.get),
                outputColumns = DeletionVectorOutputColumns.fromDmlSchema(readDataSchema)
              )
            } else {
              // MakeParquetTableProducer will try to close the hostBuf
              MakeParquetTableProducer(useChunkedReader,
                maxChunkedReaderMemoryUsageSizeBytes, conf,
                targetBatchSizeBytes, parquetOpts,
                Array(hostBuf), metrics,
                dateRebaseMode, timestampRebaseMode,
                hasInt96Timestamps, isSchemaCaseSensitive,
                useFieldId, readDataSchema,
                clippedParquetSchema, Array(split),
                debugDumpPrefix, debugDumpAlways
              )
            }
            CachedGpuBatchIterator(producer, colTypes)
          }
        }
      }
    }

    override protected def computeNumRowsAlive(
        totalNumRows: Long,
        chunkedBlocks: Seq[BlockMetaData]): Long = {
      if (totalNumRows == 0 || tablePathOpt.isEmpty) {
        if (totalNumRows > 0 && lowShuffleMergeRetentionScan) {
          throw new IllegalStateException(
            s"Missing retention deletion vector table path for low shuffle merge file: " +
              s"${split.filePath}")
        }
        totalNumRows
      } else {
        val dv = RapidsDeletionVectors.lookupDeletionVector(split, deletionVectorReadInfo)
        if (dv.dvDescriptor.isEmpty && dv.filterType.isEmpty &&
            dv.rowIndexFilterProvider.isEmpty) {
          if (lowShuffleMergeRetentionScan) {
            throw new IllegalStateException(
              s"Missing retention deletion vector for low shuffle merge file: ${split.filePath}")
          }
          totalNumRows
        } else {
          withResource(RapidsDeletionVectors.loadDeletionVector(
              conf, split, tablePathOpt.get, deletionVectorReadInfo)) { serializedBitmap =>
            val (rowGroupOffsets, rowGroupNumRows) =
              RapidsDeletionVectors.getRowGroupMetadata(chunkedBlocks)
            val numDeletedRows = computeNumDeletedRows(serializedBitmap, isRetentionLookup(dv),
              rowGroupOffsets, rowGroupNumRows, maxReadBatchSizeRows)
            require(numDeletedRows <= totalNumRows,
              s"Deletion vector cardinality ($numDeletedRows) exceeds " +
                s"file row count ($totalNumRows)")
            totalNumRows - numDeletedRows
          }
        }
      }
    }

    override protected def readEmptySchemaBatches(
        chunkedBlocks: Seq[BlockMetaData],
        rows: Long): Iterator[ColumnarBatch] = {
      if (!requiresPhysicalRowIndex(readDataSchema)) {
        super.readEmptySchemaBatches(chunkedBlocks, rows)
      } else {
        require(!lowShuffleMergeRetentionScan,
          "Physical row-index reads do not support retention vectors")
        val (offsets, counts) = RapidsDeletionVectors.getRowGroupMetadata(chunkedBlocks)
        val deletedRows = tablePathOpt.map(path =>
          RapidsDeletionVectors.loadScalaBitmap(conf, split, path, deletionVectorReadInfo))
          .getOrElse(new RoaringBitmapArray())
        physicalRowIndexBatches(readDataSchema, partitionSchema, offsets, counts, deletedRows,
          maxReadBatchSizeRows,
          math.min(maxGpuColumnSizeBytes, math.min(maxReadBatchSizeBytes, targetBatchSizeBytes)),
          Some(rows))
      }
    }
  }

  ///////////////////////////////////////
  //
  // Extensions for multi-threaded reader
  //
  ///////////////////////////////////////

  /**
   * Spillable version of DeletionVector.DeletionVectorInfo.
   */
  case class SpillableDeletionVectorInfo(
      serializedBitmap: SpillableHostBuffer,
      // The offsets and numRows below are the original row group offsets and row counts
      // in the file. The combining process in multi-threaded reader involves re-organizing
      // row groups across files, but the offsets and numRows here are not changed even
      // after the combining.
      rowGroupOffsets: Array[Long],
      rowGroupNumRows: Array[Int],
      isRetention: Boolean = false
  ) extends AutoCloseable {

    override def close(): Unit = {
      serializedBitmap.close()
    }
  }

  object SpillableDeletionVectorInfo {

    def apply(
        serializedBitmap: HostMemoryBuffer,
        rowGroupOffsets: Array[Long],
        rowGroupNumRows: Array[Int],
        isRetention: Boolean): SpillableDeletionVectorInfo = {
      new SpillableDeletionVectorInfo(
        SpillableHostBuffer(
          serializedBitmap,
          serializedBitmap.getLength(),
          SpillPriorities.ACTIVE_BATCHING_PRIORITY),
        rowGroupOffsets,
        rowGroupNumRows,
        isRetention)
    }
  }

  override def createMultiFileReaderFactory(
      broadcastedConf: Broadcast[SerializableConfiguration],
      pushedFilters: Array[Filter],
      fileScan: GpuFileSourceScanExec): PartitionReaderFactory = {
    val poolConf = ThreadPoolConfBuilder(fileScan.rapidsConf)
    val (broadcastedDvReadInfo, inlineDvReadInfo, retentionRowCountMetric) =
      resolveScanDvState(fileScan.relation.options)
    val effectiveDvInfo = broadcastedDvReadInfo.map(_.value).orElse(inlineDvReadInfo)
    val preparedDataSchema = prepareSchema(fileScan.relation.dataSchema)
    val preparedReadDataSchema = prepareSchema(fileScan.requiredSchema)
    val preparedPartitionSchema = prepareSchema(fileScan.readPartitionSchema)
    val effectiveTablePath = tablePath.orElse(
      effectiveDvInfo.filter(info =>
        lowShuffleMergeRetentionScan || hasNonEmptyDeletionVectors(info) ||
          requiresPhysicalRowIndex(preparedReadDataSchema))
        .map(_.tablePath))
    GpuDeltaParquetMultiFilePartitionReaderFactory(
      fileScan.conf,
      broadcastedConf,
      preparedDataSchema,
      preparedReadDataSchema,
      preparedPartitionSchema,
      prepareFiltersForRead(pushedFilters).toArray,
      fileScan.rapidsConf,
      poolConf,
      fileScan.allMetrics,
      fileScan.queryUsesInputFile,
      broadcastedDvReadInfo,
      inlineDvReadInfo,
      effectiveTablePath,
      retentionRowCountMetric)
  }

  /**
   * Per-block DV info attached to each `ParquetSingleDataBlockMeta`.
   * One instance per row group; multiple instances from the same file share the same
   * dvDescriptor but differ in rowGroupOffset/rowGroupNumRows.
   * Extends `ParquetExtraInfo` additively — no overrides.
   */
  class DeltaParquetExtraInfo(
      dateRebaseMode: DateTimeRebaseMode,
      timestampRebaseMode: DateTimeRebaseMode,
      hasInt96Timestamps: Boolean,
      // DV descriptor for this block's source file. None if no DV.
      // Supported filter types are RowIndexFilterType.IF_CONTAINED and IF_NOT_CONTAINED.
      val dvDescriptor: Option[DeletionVectorDescriptor],
      val rowIndexFilterProvider: Option[RowIndexFilterProvider],
      // Within-file row-index ordinal of this row group's first row.
      // Captured from BlockMetaData before any merging; invariant to computeBlockMetaData().
      val rowGroupOffset: Long,
      val rowGroupNumRows: Int,
      val isRetention: Boolean = false
  ) extends ParquetExtraInfo(dateRebaseMode, timestampRebaseMode, hasInt96Timestamps)

  /**
   * Per-file DV entry assembled during `augmentChunkMeta`.
   *
   * @param dvDescriptor DV descriptor for this file; None if no DV
   * @param rowIndexFilterProvider serialized row-index filter provider if no descriptor exists
   * @param rowGroupOffsets within-file row-index ordinals of each row group's first row
   * @param rowGroupNumRows number of rows in each row group
   * @param partitionIndex index into rowsPerPartition / allPartValues this file contributes to
   * @param isRetention true when applying the bitmap as a retention vector (IF_NOT_CONTAINED)
   */
  case class PerFileDVEntry(
      dvDescriptor: Option[DeletionVectorDescriptor],
      rowIndexFilterProvider: Option[RowIndexFilterProvider],
      rowGroupOffsets: Array[Long],
      rowGroupNumRows: Array[Int],
      partitionIndex: Int,
      isRetention: Boolean = false)

  /**
   * Per-file DV load result produced during `prepareForDecode`.
   *
   * @param gpuBitmap serialized roaring bitmap buffer for the file's deletion vector
   */
  case class SerializedRoaringBitmap(gpuBitmap: SpillableHostBuffer)

  /**
   * Per-batch DV info that replaces `ParquetExtraInfo` in `CurrentChunkMeta` after batch
   * assembly.  Two-phase construction:
   *  - [[perFileEntries]] is populated by `augmentChunkMeta`.
   *  - [[loadedDVResults]] is filled in by `prepareForDecode` after the copy phase.
   *  [[perFileEntries]] and [[loadedDVResults]] are always parallel sequences of the same length.
   */
  case class DeltaBatchExtraInfo(
      override val dateRebaseMode: DateTimeRebaseMode,
      override val timestampRebaseMode: DateTimeRebaseMode,
      override val hasInt96Timestamps: Boolean,
      val perFileEntries: Seq[PerFileDVEntry],
      // Filled by prepareForDecode() after the copy phase; empty until then.
      val loadedDVResults: Seq[SerializedRoaringBitmap] = Seq.empty,
      val aliveRowsPerPartition: Array[Long] = Array.empty[Long]
  ) extends ParquetExtraInfo(dateRebaseMode, timestampRebaseMode, hasInt96Timestamps) {
    /**
     * True if this batch must run through the native DV decode path, either because this is a
     * low-shuffle merge retention scan or at least one file carries a deletion vector descriptor.
     */
    lazy val hasDeletionVectors: Boolean = lowShuffleMergeRetentionScan ||
      perFileEntries.exists { entry =>
        entry.dvDescriptor.isDefined || entry.rowIndexFilterProvider.isDefined
      }

    /**
     * Returns a copy with the loaded bitmaps and per-partition alive row counts set.
     */
    def withLoadedDVResults(
        loadedDVResults: Seq[SerializedRoaringBitmap],
        aliveRowsPerPartition: Array[Long]): DeltaBatchExtraInfo = {
      this.copy(loadedDVResults = loadedDVResults, aliveRowsPerPartition = aliveRowsPerPartition)
    }

    /**
     * Closes the DV bitmaps in [[loadedDVResults]].
     */
    override def close(): Unit = loadedDVResults.map(_.gpuBitmap).safeClose()
  }

  case class GpuDeltaParquetMultiFilePartitionReaderFactory(
      @transient sqlConf: SQLConf,
      broadcastedConf: Broadcast[SerializableConfiguration],
      dataSchema: StructType,
      readDataSchema: StructType,
      partitionSchema: StructType,
      filters: Array[Filter],
      @transient rapidsConf: RapidsConf,
      poolConfBuilder: ThreadPoolConfBuilder,
      metrics: Map[String, GpuMetric],
      queryUsesInputFile: Boolean,
      broadcastedDvReadInfo: Option[Broadcast[RapidsDeletionVectorReadInfo]],
      deletionVectorReadInfo: Option[RapidsDeletionVectorReadInfo],
      tablePathOpt: Option[String],
      retentionRowCountMetric: Option[SQLMetric] = None)
    extends AbstractGpuParquetMultiFilePartitionReaderFactory(sqlConf, broadcastedConf,
      dataSchema, readDataSchema, partitionSchema, filters, rapidsConf, poolConfBuilder,
      metrics, queryUsesInputFile) with Logging {

    private def effectiveDeletionVectorReadInfo: Option[RapidsDeletionVectorReadInfo] =
      broadcastedDvReadInfo.map(_.value).orElse(deletionVectorReadInfo)

    override def createColumnarReader(
        partition: InputPartition): PartitionReader[ColumnarBatch] = {
      wrapWithRetentionRowCounter(super.createColumnarReader(partition), retentionRowCountMetric)
    }

    private val failedOnNotMetadataOnly =
      lowShuffleMergeDiscoveryScan && rapidsConf.isTestEnabled &&
        rapidsConf.testDeltaLowShuffleMergeFailedOnNotMetadataOnly

    // Low-shuffle discovery scans need a file-relative row index. The multithreaded reader keeps
    // per-file row-group metadata, while the coalescing reader loses those file boundaries.
    // Disabling coalescing makes MultiFileReaderUtils select the multithreaded reader.
    override val canUseCoalesceFilesReader: Boolean =
      !lowShuffleMergeDiscoveryScan && !requiresPhysicalRowIndex(readDataSchema) &&
        rapidsConf.isParquetCoalesceFileReadEnabled &&
        !(queryUsesInputFile || ignoreCorruptFiles)

    logDebug("Using GpuDeltaParquetMultiFilePartitionReaderFactory for multi-threaded Parquet " +
      "reading with deletion vectors")

    override protected def createBaseMultiFileCloudReader(
        fileIO: RapidsFileIO,
        conf: Configuration,
        files: Array[PartitionedFile],
        filterFunc: PartitionedFile => ParquetFileInfoWithBlockMeta,
        isSchemaCaseSensitive: Boolean,
        debugDumpPrefix: Option[String],
        debugDumpAlways: Boolean,
        maxReadBatchSizeRows: Integer,
        maxReadBatchSizeBytes: Long,
        targetBatchSizeBytes: Long,
        maxGpuColumnSizeBytes: Long,
        useChunkedReader: Boolean,
        maxChunkedReaderMemoryUsageSizeBytes: Long,
        skipReadEstimate: Boolean,
        compressCfg: CpuCompressionConfig,
        execMetrics: Map[String, GpuMetric],
        partitionSchema: StructType,
        poolConf: ThreadPoolConf,
        maxNumFileProcessed: Int,
        ignoreMissingFiles: Boolean,
        ignoreCorruptFiles: Boolean,
        useFieldId: Boolean,
        queryUsesInputFile: Boolean,
        keepReadsInOrder: Boolean,
        combineConf: CombineConf
    ): AbstractMultiFileCloudParquetPartitionReader = {
      new MultiFileCloudDeltaParquetPartitionReader(
        fileIO,
        conf,
        files,
        filterFunc,
        isSchemaCaseSensitive,
        debugDumpPrefix,
        debugDumpAlways,
        maxReadBatchSizeRows,
        maxReadBatchSizeBytes,
        targetBatchSizeBytes,
        maxGpuColumnSizeBytes,
        useChunkedReader,
        maxChunkedReaderMemoryUsageSizeBytes,
        skipReadEstimate,
        compressCfg,
        execMetrics,
        readDataSchema,
        partitionSchema,
        poolConf,
        maxNumFileProcessed,
        ignoreMissingFiles,
        ignoreCorruptFiles,
        useFieldId,
        queryUsesInputFile,
        keepReadsInOrder,
        combineConf,
        effectiveDeletionVectorReadInfo,
        tablePathOpt,
        failedOnNotMetadataOnly
      )
    }

    override def buildBaseColumnarReaderForCoalescing(
        files: Array[PartitionedFile],
        conf: Configuration): PartitionReader[ColumnarBatch] = {
      val poolConf = poolConfBuilder.build()
      val clippedBlocks = ArrayBuffer[ParquetSingleDataBlockMeta]()
      val dvReadInfo = effectiveDeletionVectorReadInfo

      metrics.getOrElse(FILTER_TIME, NoopMetric).ns {
        metrics.getOrElse(SCAN_TIME, NoopMetric).ns {
          val metaAndFilesArr = readBlockMetasForCoalescing(files, conf, poolConf)
          metaAndFilesArr.foreach { metaAndFile =>
            val dv = RapidsDeletionVectors.lookupDeletionVector(metaAndFile.file, dvReadInfo)
            val dvDescriptorOpt = dv.dvDescriptor
            val filterTypeOpt = dv.filterType
            val rowIndexFilterProviderOpt = dv.rowIndexFilterProvider
            if (lowShuffleMergeRetentionScan &&
                dvDescriptorOpt.isEmpty && rowIndexFilterProviderOpt.isEmpty) {
              throw new IllegalStateException(
                s"Missing retention deletion vector for low shuffle merge file: " +
                  s"${metaAndFile.file.filePath}")
            }
            filterTypeOpt.foreach { ft =>
              require(RapidsDeletionVectors.isSupportedRowIndexFilterType(ft),
                s"Unexpected DV filter type for coalescing reader: $ft")
            }
            rowIndexFilterProviderOpt.foreach { provider =>
              require(
                RapidsDeletionVectors.isSupportedRowIndexFilterType(
                  provider.getRowIndexFilterType),
                s"Unexpected DV filter type for coalescing reader: " +
                  s"${provider.getRowIndexFilterType}")
            }
            val isRetention = isRetentionLookup(dv)
            val singleFileInfo = metaAndFile.meta
            // Capture per-row-group offsets before any block merging occurs.
            val (rowGroupOffsets, rowGroupNumRows) =
              RapidsDeletionVectors.getRowGroupMetadata(singleFileInfo.blocks)
            clippedBlocks ++= singleFileInfo.blocks.zipWithIndex.map { case (block, i) =>
              ParquetSingleDataBlockMeta(
                singleFileInfo.filePath,
                ParquetDataBlock(block, compressCfg),
                metaAndFile.file.partitionValues,
                ParquetSchemaWrapper(singleFileInfo.schema),
                singleFileInfo.readSchema,
                new DeltaParquetExtraInfo(
                  singleFileInfo.dateRebaseMode,
                  singleFileInfo.timestampRebaseMode,
                  singleFileInfo.hasInt96Timestamps,
                  dvDescriptorOpt,
                  rowIndexFilterProviderOpt,
                  rowGroupOffsets(i),
                  rowGroupNumRows(i),
                  isRetention))
            }
          }
        }
      }

      new MultiFileDeltaCoalescingParquetPartitionReader(fileIO, conf, files,
        clippedBlocks.toSeq, isCaseSensitive, debugDumpPrefix, debugDumpAlways,
        maxReadBatchSizeRows, maxReadBatchSizeBytes, targetBatchSizeBytes,
        maxGpuColumnSizeBytes, useChunkedReader, maxChunkedReaderMemoryUsageSizeBytes,
        skipReadEstimate, compressCfg, metrics, readDataSchema, partitionSchema, poolConf,
        ignoreMissingFiles, ignoreCorruptFiles, readUseFieldId, tablePathOpt)
    }
  }

  class MultiFileCloudDeltaParquetPartitionReader(
      override val fileIO: RapidsFileIO,
      override val conf: Configuration,
      files: Array[PartitionedFile],
      filterFunc: PartitionedFile => ParquetFileInfoWithBlockMeta,
      override val isSchemaCaseSensitive: Boolean,
      debugDumpPrefix: Option[String],
      debugDumpAlways: Boolean,
      maxReadBatchSizeRows: Integer,
      maxReadBatchSizeBytes: Long,
      targetBatchSizeBytes: Long,
      maxGpuColumnSizeBytes: Long,
      useChunkedReader: Boolean,
      maxChunkedReaderMemoryUsageSizeBytes: Long,
      skipReadEstimate: Boolean,
      override val compressCfg: CpuCompressionConfig,
      override val execMetrics: Map[String, GpuMetric],
      readDataSchema: StructType,
      partitionSchema: StructType,
      poolConf: ThreadPoolConf,
      maxNumFileProcessed: Int,
      ignoreMissingFiles: Boolean,
      ignoreCorruptFiles: Boolean,
      useFieldId: Boolean,
      queryUsesInputFile: Boolean,
      keepReadsInOrder: Boolean,
      combineConf: CombineConf,
      deletionVectorReadInfo: Option[RapidsDeletionVectorReadInfo],
      tablePathOpt: Option[String],
      failedOnNotMetadataOnly: Boolean)
    extends AbstractMultiFileCloudParquetPartitionReader(fileIO, conf, files, filterFunc,
      isSchemaCaseSensitive, debugDumpPrefix, debugDumpAlways, maxReadBatchSizeRows,
      maxReadBatchSizeBytes, targetBatchSizeBytes, maxGpuColumnSizeBytes, useChunkedReader,
      maxChunkedReaderMemoryUsageSizeBytes, skipReadEstimate, compressCfg, execMetrics,
      partitionSchema, poolConf, maxNumFileProcessed, ignoreMissingFiles, ignoreCorruptFiles,
      useFieldId, queryUsesInputFile, keepReadsInOrder, combineConf) {

    override def canUseCombine: Boolean =
      !requiresPhysicalRowIndex(readDataSchema) && super.canUseCombine

    private def readIndexOnlyBatches(
        meta: DeltaParquetHostMemoryEmptyMetaData): Iterator[ColumnarBatch] = {
      // Capture the JVM data before closing the spillable DV metadata. The iterator creates
      // GPU batches only as they are requested, so a large split never becomes one GPU column.
      val (schema, offsets, counts, deletedRows, partitionValues) = withResource(meta) { _ =>
        require(!lowShuffleMergeRetentionScan,
          "Physical row-index reads do not support retention vectors")
        val dvInfos = meta.dvMetadata.flatMap(_.peekDvInfos)
        require(dvInfos.length == 1 && meta.allPartValues.isEmpty,
          "An index-only Delta batch must come from one file")
        val info = dvInfos.head
        require(info.rowGroupOffsets.length == info.rowGroupNumRows.length)
        val bitmap = tablePathOpt.map(path => RapidsDeletionVectors.loadScalaBitmap(
          conf, meta.partitionedFile, path, deletionVectorReadInfo))
          .getOrElse(new RoaringBitmapArray())
        (meta.readSchema, info.rowGroupOffsets, info.rowGroupNumRows, bitmap,
          meta.partitionedFile.partitionValues)
      }

      val indexBatches = physicalRowIndexBatches(schema, partitionSchema, offsets, counts,
        deletedRows, maxReadBatchSizeRows,
        math.min(maxGpuColumnSizeBytes, math.min(maxReadBatchSizeBytes, targetBatchSizeBytes)))

      indexBatches.flatMap { batch =>
        BatchWithPartitionDataUtils.addSinglePartitionValueToBatch(batch,
          partitionValues, partitionSchema, maxGpuColumnSizeBytes)
      }
    }
    private val outputColumns = if (lowShuffleMergeDiscoveryScan) {
      DeletionVectorOutputColumns.fromSchema(readDataSchema, lowShuffleMergeRowIndexColumn)
    } else {
      DeletionVectorOutputColumns.fromDmlSchema(readDataSchema)
    }
    private val useDeletionVectorReader = tablePathOpt.isDefined || outputColumns.needsRowIndex

    override def readBatches(
        fileBufsAndMeta: HostMemoryBuffersWithMetaDataBase): Iterator[ColumnarBatch] = {
      fileBufsAndMeta match {
        case meta: DeltaParquetHostMemoryEmptyMetaData
            if meta.numRows > 0 && requiresPhysicalRowIndex(meta.readSchema) =>
          readIndexOnlyBatches(meta)
        case meta: DeltaParquetHostMemoryEmptyMetaData if outputColumns.needsRowIndex =>
          withResource(meta) { metadata =>
            metadataOnlyBatches(metadata)
          }
        case meta: DeltaParquetHostMemoryEmptyMetaData =>
          withResource(meta) { _ =>
            super.readBatches(fileBufsAndMeta)
          }
        case _ =>
          // Empty reads do not distinguish metadata-only from data-reading scans.
          if (failedOnNotMetadataOnly && fileBufsAndMeta.memBuffersAndSizes.exists(_.numRows > 0)) {
            withResource(fileBufsAndMeta) { _ =>
              throw new IllegalStateException("Expected metadata-only low shuffle merge discovery")
            }
          }
          super.readBatches(fileBufsAndMeta)
      }
    }

    /**
     * Builds the file-relative row-index column when no physical Parquet columns are requested.
     * Row-group offsets stay file-relative after splitting and predicate pushdown. Combined
     * metadata can contain several files, so each file contributes its own row-group sequences,
     * concatenated in the same order as the multithreaded reader metadata.
     * This path does not apply DVs: LowShuffleMergeExecutor.shouldFallback requires the
     * transaction snapshot to be DV-free before discovery. Keep that guard if this path changes.
     */
    private def metadataOnlyBatches(
        metadata: DeltaParquetHostMemoryEmptyMetaData): Iterator[ColumnarBatch] = {
      // Defensive guard: outputColumns.needsRowIndex limits the caller to discovery scans.
      require(lowShuffleMergeDiscoveryScan,
        "Row-index-only reads are supported only for low-shuffle merge discovery")
      val rowGroupMetadata = metadata.dvMetadata.flatMap(_.peekDvInfos)
      rowGroupMetadata.foreach { info =>
        require(info.rowGroupOffsets.length == info.rowGroupNumRows.length,
          "Row-group offsets and row counts must have the same length")
      }
      val rowGroupRanges = rowGroupMetadata.flatMap { info =>
        info.rowGroupOffsets.zip(info.rowGroupNumRows).filter(_._2 > 0)
      }
      val totalRows = rowGroupRanges.iterator.map(_._2.toLong).sum
      require(totalRows == metadata.numRows,
        s"Row-group metadata contains $totalRows rows for ${metadata.numRows} input rows")
      if (totalRows == 0) {
        EmptyGpuColumnarBatchIterator
      } else {
        // Snapshot CPU metadata before readBatches closes the serialized deletion vectors.
        val schema = metadata.readSchema
        val partitionRowsAndValues = metadata.allPartValues.getOrElse(
          Array((totalRows, metadata.partitionedFile.partitionValues)))
        require(partitionRowsAndValues.iterator.map(_._1).sum == totalRows,
          "Partition row counts must match row-group metadata")
        val parts = partitionRowsAndValues.iterator.filter(_._1 > 0).buffered
        var consumedPartRows = 0L
        val byteLimit = math.min(maxGpuColumnSizeBytes,
          math.min(maxReadBatchSizeBytes, targetBatchSizeBytes))
        val batchRowLimit = PhysicalRowIndexes.maxBatchRows(
          schema, partitionSchema, maxReadBatchSizeRows, byteLimit)
        PhysicalRowIndexes.batchRanges(rowGroupRanges, batchRowLimit).flatMap { ranges =>
          val numRows = ranges.iterator.map(_._2).sum
          val batchPartitions = ArrayBuffer.empty[(Long, InternalRow)]
          var remainingRows = numRows.toLong
          while (remainingRows > 0) {
            val (partRows, value) = parts.head
            val rows = math.min(remainingRows, partRows - consumedPartRows)
            batchPartitions += ((rows, value))
            remainingRows -= rows
            consumedPartRows += rows
            if (consumedPartRows == partRows) {
              parts.next()
              consumedPartRows = 0
            }
          }
          val (rowsPerPartition, partitionValues) = batchPartitions.toArray.unzip
          // CPU iterator progress is outside the retry; every attempt rebuilds only this batch.
          RmmRapidsRetryIterator.withRetryNoSplit {
            GpuSemaphore.acquireIfNecessary(TaskContext.get())
            withResource(PhysicalRowIndexes.buildColumn(ranges)) { indexes =>
              val columns = schema.fields.zipWithIndex.safeMap { case (field, index) =>
                if (outputColumns.rowIndexColumn.contains(index)) {
                  GpuColumnVector.from(indexes.incRefCount(), field.dataType)
                    .asInstanceOf[SparkVector]
                } else {
                  GpuColumnVector.fromNull(numRows, field.dataType).asInstanceOf[SparkVector]
                }
              }
              val batch = closeOnExcept(columns) { _ =>
                new ColumnarBatch(columns, numRows)
              }
              // This helper owns batch on success and failure, and retries lazy partition columns.
              BatchWithPartitionDataUtils.addPartitionValuesToBatch(
                batch, rowsPerPartition, partitionValues, partitionSchema, maxGpuColumnSizeBytes)
            }
          }
        }
      }
    }

    override protected def readBufferToBatches(
        buffer: HostMemoryBuffersWithMetaData): Iterator[ColumnarBatch] = {
      val deltaBuffer = buffer.asInstanceOf[DeltaParquetHostMemoryBuffersWithMetaData]
      val memBuffersAndSize = deltaBuffer.memBuffersAndSizes
      val hmbAndInfo = memBuffersAndSize.head

      val dateRebaseMode: DateTimeRebaseMode = deltaBuffer.dateRebaseMode
      val timestampRebaseMode: DateTimeRebaseMode = deltaBuffer.timestampRebaseMode
      val hasInt96Timestamps: Boolean = deltaBuffer.hasInt96Timestamps
      val clippedSchema: MessageType = deltaBuffer.clippedSchema
      val readDataSchema: StructType = deltaBuffer.readSchema
      val partedFile: PartitionedFile = deltaBuffer.partitionedFile
      val hostBuffers = hmbAndInfo.hmbs
      val allPartValues: Option[Array[(Long, InternalRow)]] = deltaBuffer.allPartValues
      val dvMetadata: DeletionVectorMetadata = deltaBuffer.dvMetadata.head

      val (parseOpts, colTypes, dvInfos) = closeOnExcept(hostBuffers) { _ =>
        val parsedOptions = getParquetOptions(readDataSchema, clippedSchema, useFieldId)
        val columnTypes = readDataSchema.fields.map(f => f.dataType)
        val deletionVectorInfos: Array[SpillableDeletionVectorInfo] =
          if (useDeletionVectorReader) {
            val filteredDvInfos = dvMetadata.takeDvInfos()

            closeOnExcept(filteredDvInfos) { _ =>
              require(filteredDvInfos.length == dvMetadata.metadatas.length,
                "Every Parquet buffer must have deletion-vector metadata")
            }
            filteredDvInfos
          } else {
            Array()
          }
        (parsedOptions, columnTypes, deletionVectorInfos)
      }

      withResource(hostBuffers) { _ =>
        withResource(dvInfos) { _ =>
          RmmRapidsRetryIterator.withRetryNoSplit {
            val hostBufs = hostBuffers.safeMap(_.getDataHostBuffer())
            val hostDvInfos = dvInfos
              .map(spillableDvInfo =>
                new DeletionVector.DeletionVectorInfo(
                  spillableDvInfo.serializedBitmap.getDataHostBuffer(),
                  spillableDvInfo.isRetention,
                  spillableDvInfo.rowGroupOffsets,
                  spillableDvInfo.rowGroupNumRows
                ))
            // Duplicate request is ok, and start to use the GPU just after the host
            // buffer is ready to not block CPU things.
            GpuSemaphore.acquireIfNecessary(TaskContext.get())

            val tableReader = if (useDeletionVectorReader) {
              // The MakeParquetTableWithDVProducer will close the input buffers
              MakeParquetTableWithDVProducer(
                useChunkedReader,
                maxChunkedReaderMemoryUsageSizeBytes,
                conf, targetBatchSizeBytes,
                parseOpts,
                hostBufs, metrics,
                dateRebaseMode, timestampRebaseMode,
                isSchemaCaseSensitive, useFieldId, readDataSchema, clippedSchema, files,
                debugDumpPrefix, debugDumpAlways,
                hostDvInfos, outputColumns)
            } else {
              // The MakeParquetTableProducer will close the input buffers
              MakeParquetTableProducer(
                useChunkedReader,
                maxChunkedReaderMemoryUsageSizeBytes,
                conf, targetBatchSizeBytes,
                parseOpts, hostBufs, metrics,
                dateRebaseMode, timestampRebaseMode,
                hasInt96Timestamps, isSchemaCaseSensitive,
                useFieldId, readDataSchema, clippedSchema,
                files, debugDumpPrefix, debugDumpAlways
              )
            }

            val batchIter = CachedGpuBatchIterator(tableReader, colTypes)

            if (allPartValues.isDefined) {
              val allPartInternalRows = allPartValues.get.map(_._2)
              // rowsPerPartition has been adjusted already to account only the alive rows.
              val rowsPerPartition = allPartValues.get.map(_._1)
              new GpuColumnarBatchWithPartitionValuesIterator(batchIter, allPartInternalRows,
                rowsPerPartition, partitionSchema, maxGpuColumnSizeBytes)
            } else {
              // this is a bit weird, we don't have number of rows when allPartValues isn't
              // filled in so can't use GpuColumnarBatchWithPartitionValuesIterator
              batchIter.flatMap { batch =>
                // we have to add partition values here for this batch, we already verified that
                // its not different for all the blocks in this batch
                BatchWithPartitionDataUtils.addSinglePartitionValueToBatch(batch,
                  partedFile.partitionValues, partitionSchema, maxGpuColumnSizeBytes)
              }
            }
          }
        }
      }
    }

    private def closeWithDVMetadata(
        dvMetadata: Array[DeletionVectorMetadata],
        closeBase: => Unit): Unit = {
      var closeException: Throwable = null
      try {
        dvMetadata.safeClose()
      } catch {
        case t: Throwable => closeException = t
      }
      try {
        closeBase
      } catch {
        case t: Throwable if closeException != null => closeException.addSuppressed(t)
        case t: Throwable => closeException = t
      }
      if (closeException != null) {
        throw closeException
      }
    }

    /**
     * Deletion vector metadata for a single host memory buffer containing a part of data.
     */
    private class SingleBufferDVMetadata(
        private var maybeDvInfo: Option[SpillableDeletionVectorInfo]) {
      def peekDvInfo: Option[SpillableDeletionVectorInfo] = maybeDvInfo

      def takeDvInfo(): Option[SpillableDeletionVectorInfo] = {
        val ret = maybeDvInfo
        maybeDvInfo = None
        ret
      }
    }

    private case class DeletionVectorMetadata(
        metadatas: Array[SingleBufferDVMetadata]
    ) extends AutoCloseable {
      def takeDvInfos(): Array[SpillableDeletionVectorInfo] =
        metadatas.flatMap(_.takeDvInfo())

      def peekDvInfos: Array[SpillableDeletionVectorInfo] =
        metadatas.flatMap(_.peekDvInfo)

      override def close(): Unit = {
        takeDvInfos().safeClose()
      }
    }

    private object DeletionVectorMetadata {
      def forSingleBuffer(maybeDvInfo: Option[SpillableDeletionVectorInfo]) = {
        DeletionVectorMetadata(
          Array(
            new SingleBufferDVMetadata(maybeDvInfo)
          )
        )
      }

      def combine(metadatas: Array[DeletionVectorMetadata]): DeletionVectorMetadata = {
        DeletionVectorMetadata(metadatas.flatMap(_.metadatas))
      }
    }

    private def loadDeletionVectorForFile(
        partitionedFile: PartitionedFile): Option[(HostMemoryBuffer, Boolean)] = {
      tablePathOpt match {
        case Some(tablePath) =>
          val dv = RapidsDeletionVectors.lookupDeletionVector(
            partitionedFile, deletionVectorReadInfo)
          if (lowShuffleMergeRetentionScan &&
              dv.dvDescriptor.isEmpty && dv.filterType.isEmpty &&
              dv.rowIndexFilterProvider.isEmpty) {
            throw new IllegalStateException(
              s"Missing retention deletion vector for low shuffle merge file: " +
                s"${partitionedFile.filePath}")
          }
          val bitmap = RapidsDeletionVectors.loadDeletionVector(
            conf, partitionedFile, tablePath, deletionVectorReadInfo)
          Some((bitmap, isRetentionLookup(dv)))
        case None if lowShuffleMergeRetentionScan =>
          throw new IllegalStateException(
            s"Missing retention deletion vector table path for low shuffle merge file: " +
              s"${partitionedFile.filePath}")
        case None if outputColumns.needsRowIndex =>
          // cuDF's deletion-vector reader produces source row indexes. An empty bitmap selects
          // every row while retaining that index output for touched-file discovery.
          Some((RapidsDeletionVectors.serializedEmptyBitmap(), false))
        case None => None
      }
    }

    private case class DeltaParquetHostMemoryEmptyMetaData(
        override val partitionedFile: PartitionedFile,
        bufferSize: Long,
        override val bytesRead: Long,
        dateRebaseMode: DateTimeRebaseMode,
        timestampRebaseMode: DateTimeRebaseMode,
        hasInt96Timestamps: Boolean,
        clippedSchema: MessageType,
        readSchema: StructType,
        numRows: Long,
        dvMetadata: Array[DeletionVectorMetadata],
        override val allPartValues: Option[Array[(Long, InternalRow)]] = None)
      extends HostMemoryEmptyMetaData {
      override def close(): Unit = closeWithDVMetadata(dvMetadata, super.close())
    }

    private case class DeltaParquetHostMemoryBuffersWithMetaData(
        override val partitionedFile: PartitionedFile,
        override val memBuffersAndSizes: Array[SingleHMBAndMeta],
        override val bytesRead: Long,
        dateRebaseMode: DateTimeRebaseMode,
        timestampRebaseMode: DateTimeRebaseMode,
        hasInt96Timestamps: Boolean,
        clippedSchema: MessageType,
        readSchema: StructType,
        override val allPartValues: Option[Array[(Long, InternalRow)]],
        // deletion vector metadata. should be aligned with memBuffersAndSizes if deletion vectors
        // are present.
        dvMetadata: Array[DeletionVectorMetadata]
    ) extends HostMemoryBuffersWithMetaData {

      override def consumeHeadBuffer(): HostMemoryBuffersWithMetaData = {
        require(memBuffersAndSizes.nonEmpty,
          "consumeHeadBuffer called on HostMemoryBuffersWithMetaData with no buffers")
        require(memBuffersAndSizes.length == dvMetadata.length,
          "memBuffersAndSizes and dvMetadata should have the same length")
        val (remainingBuffers, newDvMetadata) = if (memBuffersAndSizes.length > 1) {
          (memBuffersAndSizes.drop(1), dvMetadata.drop(1))
        } else {
          (Array.empty[SingleHMBAndMeta], Array.empty[DeletionVectorMetadata])
        }
        this.copy(memBuffersAndSizes = remainingBuffers, dvMetadata = newDvMetadata)
      }

      override def close(): Unit = closeWithDVMetadata(dvMetadata, super.close())
    }

    override protected def newHMEmptyMetadataForChunks(
        partitionedFile: PartitionedFile,
        bufferSize: Long,
        bytesRead: Long,
        dateRebaseMode: DateTimeRebaseMode,
        timestampRebaseMode: DateTimeRebaseMode,
        hasInt96Timestamps: Boolean,
        clippedSchema: MessageType,
        readSchema: StructType,
        numRows: Long,
        blocks: collection.Seq[BlockMetaData]
    ): HostMemoryEmptyMetaData = {
      val maybeSerializedDV = if (numRows > 0) {
        // numRows == 0 means the data is empty because of an empty file,
        // file not found, or a corrupted file. In all these cases, we don't
        // need to load deletion vectors.
        loadDeletionVectorForFile(partitionedFile)
      } else {
        None
      }

      closeOnExcept(maybeSerializedDV.map(_._1)) { _ =>
        val dvMetadata = DeletionVectorMetadata.forSingleBuffer(
          maybeSerializedDV.map { case (serializedDV, isRetention) =>
            val (rowGroupOffsets, rowGroupNumRows) = RapidsDeletionVectors
              .getRowGroupMetadata(blocks)
            SpillableDeletionVectorInfo(
              serializedDV,
              rowGroupOffsets,
              rowGroupNumRows,
              isRetention)
          }
        )
        DeltaParquetHostMemoryEmptyMetaData(
          partitionedFile,
          bufferSize,
          bytesRead,
          dateRebaseMode,
          timestampRebaseMode,
          hasInt96Timestamps,
          clippedSchema,
          readSchema,
          numRows,
          Array(dvMetadata)
        )
      }
    }

    override protected def newCombinedHMEmptyMetadata(emptyMeta: CombinedEmptyMeta,
        nonEmptyMeta: CombinedMeta): HostMemoryEmptyMetaData = {
      val metaForEmpty = emptyMeta.metaForEmpty
      val toCombine = emptyMeta.emptyMetas.map(_.asInstanceOf[DeltaParquetHostMemoryEmptyMetaData])
      val combinedDVMeta = DeletionVectorMetadata.combine(toCombine.flatMap(_.dvMetadata))

      DeltaParquetHostMemoryEmptyMetaData(
        metaForEmpty.partitionedFile, // retain the combined group's representative
        emptyMeta.emptyBufferSize,
        emptyMeta.emptyTotalBytesRead,
        metaForEmpty.dateRebaseMode, // these shouldn't matter since data is empty
        metaForEmpty.timestampRebaseMode, // these shouldn't matter since data is empty
        metaForEmpty.hasInt96Timestamps, // these shouldn't matter since data is empty
        metaForEmpty.clippedSchema,
        metaForEmpty.readSchema,
        emptyMeta.emptyNumRows,
        Array(combinedDVMeta),
        Some(nonEmptyMeta.allPartValues)
      )
    }

    override protected def newHMBWithMetaDataForChunks(
        partitionedFile: PartitionedFile,
        memBuffersAndSize: Array[SingleHMBAndMeta],
        bytesRead: Long,
        fileBlockMeta: ParquetFileInfoWithBlockMeta
    ): HostMemoryBuffersWithMetaData = {
      val maybeSerializedDV = loadDeletionVectorForFile(partitionedFile)
      withResource(maybeSerializedDV.map(_._1)) { _ =>
        val dvMetadataBuffer = ArrayBuffer.empty[DeletionVectorMetadata]
        val dvMetadataArray = closeOnExcept(dvMetadataBuffer) { dvMetadata =>
          memBuffersAndSize.foreach { singleHMBAndMeta =>
            val dataBlocks = singleHMBAndMeta.blockMeta
              .map(_.asInstanceOf[ParquetDataBlock].dataBlock)
            val (rowGroupOffsets, rowGroupNumRows) = RapidsDeletionVectors
              .getRowGroupMetadata(dataBlocks)
            val singleDvMetadata = DeletionVectorMetadata.forSingleBuffer(
              maybeSerializedDV.map { case (serializedDV, isRetention) =>
                serializedDV.incRefCount()
                closeOnExcept(serializedDV) { bitmap =>
                  SpillableDeletionVectorInfo(
                    bitmap,
                    rowGroupOffsets,
                    rowGroupNumRows,
                    isRetention)
                }
              })
            closeOnExcept(singleDvMetadata) { metadata =>
              dvMetadata += metadata
            }
          }
          dvMetadata.toArray
        }

        closeOnExcept(dvMetadataArray) { _ =>
          DeltaParquetHostMemoryBuffersWithMetaData(
            partitionedFile,
            memBuffersAndSize,
            bytesRead,
            fileBlockMeta.dateRebaseMode,
            fileBlockMeta.timestampRebaseMode,
            fileBlockMeta.hasInt96Timestamps,
            fileBlockMeta.schema,
            fileBlockMeta.readSchema,
            None,
            dvMetadataArray
          )
        }
      }
    }

    override protected def newCombinedHMBWithMetaData(
        combinedMeta: CombinedMeta,
        newHmbBufferInfo: SingleHMBAndMeta,
        offset: Long
    ): HostMemoryBuffersWithMetaData = {
      val metaToUse = combinedMeta.firstNonEmpty
      val toCombine = combinedMeta.toCombine
        .collect { case hmb: DeltaParquetHostMemoryBuffersWithMetaData => hmb }
      val combinedDVMeta = DeletionVectorMetadata.combine(toCombine.flatMap(_.dvMetadata))

      DeltaParquetHostMemoryBuffersWithMetaData(
        metaToUse.partitionedFile,
        Array(newHmbBufferInfo),
        offset,
        metaToUse.dateRebaseMode,
        metaToUse.timestampRebaseMode,
        metaToUse.hasInt96Timestamps,
        metaToUse.clippedSchema,
        metaToUse.readSchema,
        Some(combinedMeta.allPartValues),
        Array(combinedDVMeta)
      )
    }

    override protected def computeNumRowsAlive(
        totalNumRows: Long,
        metadata: HostMemoryBuffersWithMetaDataBase
    ): Long = {
      // totalNumRows can be 0 if the file is not found but ignoreMissingFiles is true,
      // or the file is empty.
      if (totalNumRows == 0) {
        return 0
      }

      val dvInfos = metadata match {
        case emptyMeta: DeltaParquetHostMemoryEmptyMetaData =>
          emptyMeta.dvMetadata.flatMap(_.peekDvInfos)
        case buffersMeta: DeltaParquetHostMemoryBuffersWithMetaData =>
          buffersMeta.dvMetadata.flatMap(_.peekDvInfos)
        case _ =>
          throw new IllegalArgumentException(s"Unexpected metadata type ${metadata.getClass()}")
      }

      val numDeletedRows = if (dvInfos.isEmpty) {
        if (lowShuffleMergeRetentionScan) {
          throw new IllegalStateException(
            s"Missing retention deletion vector metadata for low shuffle merge file: " +
              s"${metadata.partitionedFile.filePath}")
        }
        0L
      } else {
        withResource(dvInfos.safeMap(_.serializedBitmap.getDataHostBuffer())) { bitmaps =>
          val hostDvInfos = bitmaps.zip(dvInfos).map { case (bitmap, info) =>
            new DeletionVector.DeletionVectorInfo(
              bitmap, info.isRetention, info.rowGroupOffsets, info.rowGroupNumRows)
          }
          GpuSemaphore.acquireIfNecessary(TaskContext.get())
          RmmRapidsRetryIterator.withRetryNoSplit {
            hostDvInfos.map { info =>
              DeletionVector.computeNumDeletedRows(info, maxReadBatchSizeRows)
            }.sum
          }
        }
      }
      require(numDeletedRows <= totalNumRows,
        s"Deletion vector cardinality ($numDeletedRows) exceeds " +
          s"partition row count ($totalNumRows)")
      totalNumRows - numDeletedRows
    }
  }

  /////////////////////////////////////
  //
  // Extensions for coalescing reader
  //
  /////////////////////////////////////

  // Pipeline overview — DV metadata flows through four phases of the coalescing reader:
  //
  // ┌───────────────────────────────────────────────────────────────────────────────────┐
  // │ BLOCK COLLECTION PHASE  (serial)                                                  │
  // │                                                                                   │
  // │  buildBaseColumnarReaderForCoalescing()                                           │
  // │                                                                                   │
  // │  for each file:                                                                   │
  // │    dvDesc ← extractDVDescriptor(partitionedFile)                                  │
  // │    for each row group:                                                            │
  // │      ParquetSingleDataBlockMeta(...,                                              │
  // │        DeltaParquetExtraInfo(dvDesc, rowGroupOffset, rowGroupNumRows))            │
  // └──────────────────────────────────┬────────────────────────────────────────────────┘
  //                                    │ flat Seq[ParquetSingleDataBlockMeta]
  //                                    ▼
  // ┌───────────────────────────────────────────────────────────────────────────────────┐
  // │ BATCH ASSEMBLY PHASE  (serial)                                                    │
  // │                                                                                   │
  // │  augmentChunkMeta()                                                               │
  // │    builds Seq[PerFileDVEntry] from file-major block groups                        │
  // │    returns meta.copy(extraInfo = DeltaBatchExtraInfo(perFileEntries))              │
  // └──────────────────────────────────┬────────────────────────────────────────────────┘
  //                                    │ CurrentChunkMeta with DeltaBatchExtraInfo
  //                                    ▼
  // ┌───────────────────────────────────────────────────────────────────────────────────┐
  // │ COPY PHASE  (parallel, per-file — existing thread pool)                           │
  // │                                                                                   │
  // │  pre-allocate combined HostMemoryBuffer                                           │
  // │  ParquetCopyBlocksRunner per file → col_data slices in combined buffer            │
  // │  await all futures; write combined footer                                         │
  // └──────────────────────────────────┬────────────────────────────────────────────────┘
  //                                    │ combined buffer
  //                                    ▼
  // ┌───────────────────────────────────────────────────────────────────────────────────┐
  // │ DV LOAD PHASE  (parallel, per-file — thread pool)                                 │
  // │                                                                                   │
  // │  prepareForDecode()                                                               │
  // │  for each file (concurrent):                                                      │
  // │    loadDeletionVector() → SpillableHostBuffer (gpuBitmap)                         │
  // │  for each partition:                                                              │
  // │    computeNumDeletedRows() on GPU for all its files → alive row count             │
  // │  attach results: batchExtra.withLoadedDVResults(loaded)                           │
  // └──────────────────────────────────┬────────────────────────────────────────────────┘
  //                                    │ combined buffer + updated CurrentChunkMeta
  //                                    ▼
  // ┌───────────────────────────────────────────────────────────────────────────────────┐
  // │ GPU DECODE PHASE  (serial)                                                        │
  // │                                                                                   │
  // │  readBufferToTablesAndClose()                                                     │
  // │    loadedDVResults.map(_.gpuBitmap.getDataHostBuffer()) → DeletionVectorInfo[]    │
  // │    MakeParquetTableWithDVProducer(combinedBuffer, dvInfos) → filtered Table       │
  // │                                                                                   │
  // │  getRowsPerPartition()                                                            │
  // │    return the pre-computed alive row counts                                       │
  // └───────────────────────────────────────────────────────────────────────────────────┘

  /**
   * Coalescing Parquet reader for Delta tables with Deletion Vector support.
   *
   * Overrides the standard coalescing pipeline hooks to:
   *  - collect per-block DV descriptors during batch assembly (`augmentChunkMeta`)
   *  - load DV bitmaps concurrently after the copy phase (`prepareForDecode`)
   *  - pass DV info to the cuDF Parquet reader ([[readBufferToTablesAndClose]])
   *  - substitute DV-filtered alive row counts for partition routing (`getRowsPerPartition`)
   */
  class MultiFileDeltaCoalescingParquetPartitionReader(
      fileIO: RapidsFileIO,
      conf: Configuration,
      splits: Array[PartitionedFile],
      clippedBlocks: Seq[ParquetSingleDataBlockMeta],
      isSchemaCaseSensitive: Boolean,
      debugDumpPrefix: Option[String],
      debugDumpAlways: Boolean,
      maxReadBatchSizeRows: Integer,
      maxReadBatchSizeBytes: Long,
      targetBatchSizeBytes: Long,
      maxGpuColumnSizeBytes: Long,
      useChunkedReader: Boolean,
      maxChunkedReaderMemoryUsageSizeBytes: Long,
      skipReadEstimate: Boolean,
      compressCfg: CpuCompressionConfig,
      execMetrics: Map[String, GpuMetric],
      readDataSchema: StructType,
      partitionSchema: StructType,
      poolConf: ThreadPoolConf,
      ignoreMissingFiles: Boolean,
      ignoreCorruptFiles: Boolean,
      useFieldId: Boolean,
      tablePathOpt: Option[String])
    extends MultiFileCoalescingParquetPartitionReaderBase(fileIO, conf, clippedBlocks,
      isSchemaCaseSensitive, maxReadBatchSizeRows, maxReadBatchSizeBytes, targetBatchSizeBytes,
      maxGpuColumnSizeBytes, skipReadEstimate, compressCfg, execMetrics, partitionSchema,
      poolConf, ignoreMissingFiles, ignoreCorruptFiles) {

    private val needsPhysicalRowIndex =
      GpuDeltaParquetFileFormatBase.findGpuRowIndexColumn(readDataSchema) >= 0

    override protected def augmentChunkMeta(meta: CurrentChunkMeta): CurrentChunkMeta = {
      if (meta.currentChunk.isEmpty) return meta

      val fileEntries = meta.currentChunk.groupsByFile.values.zipWithIndex.map {
        case (groupWithPartition, partitionIndex) =>
          val group = groupWithPartition.fileBlockGroup
          require(group.blocks.nonEmpty, s"File group must contain blocks: ${group.filePath}")
          val firstExtra = group.blocks.head.extraInfo.asInstanceOf[DeltaParquetExtraInfo]
          val fileDesc = firstExtra.dvDescriptor
          val fileProvider = firstExtra.rowIndexFilterProvider
          val fileIsRetention = firstExtra.isRetention
          val fileOffsets = ArrayBuffer[Long]()
          val fileNumRows = ArrayBuffer[Int]()

          group.blocks.foreach { block =>
            val extra = block.extraInfo.asInstanceOf[DeltaParquetExtraInfo]
            require(fileDesc == extra.dvDescriptor,
              s"Row groups within the same file must share the same DV descriptor: " +
                s"${group.filePath}")
            require(fileProvider == extra.rowIndexFilterProvider,
              s"Row groups within the same file must share the same DV filter provider: " +
                s"${group.filePath}")
            require(fileIsRetention == extra.isRetention,
              s"Row groups within the same file must share the same DV retention mode: " +
                s"${group.filePath}")
            fileOffsets += extra.rowGroupOffset
            fileNumRows += extra.rowGroupNumRows
          }

          PerFileDVEntry(
            fileDesc, fileProvider, fileOffsets.toArray, fileNumRows.toArray, partitionIndex,
            fileIsRetention)
      }.toSeq

      val batchExtra = new DeltaBatchExtraInfo(
        meta.extraInfo.dateRebaseMode, meta.extraInfo.timestampRebaseMode,
        meta.extraInfo.hasInt96Timestamps, fileEntries)
      meta.copy(extraInfo = batchExtra)
    }

    private def computeAliveRowsPerPartition(
        batchExtra: DeltaBatchExtraInfo,
        loaded: Seq[SerializedRoaringBitmap],
        allPartValues: Array[InternalRow]): Array[Long] = {
      require(loaded.length == batchExtra.perFileEntries.length,
        "Loaded DV results must match the per-file entries")
      require(allPartValues.length == batchExtra.perFileEntries.length,
        "Partition values must match the per-file entries")

      val partitionProjection = UnsafeProjection.create(partitionSchema)
      val partitionKeys = allPartValues.map(row => partitionProjection(row).copy())
      // Only combine adjacent equal partition values so counts stay aligned with decode order.
      val partitionGroups =
        ArrayBuffer.empty[ArrayBuffer[(SerializedRoaringBitmap, PerFileDVEntry)]]
      loaded.zip(batchExtra.perFileEntries).foreach { fileEntry =>
        val currentIndex = fileEntry._2.partitionIndex
        val sameAsPrevious = partitionGroups.lastOption.exists { previousGroup =>
          val previousIndex = previousGroup.head._2.partitionIndex
          partitionKeys(previousIndex) == partitionKeys(currentIndex)
        }
        if (sameAsPrevious) {
          partitionGroups.last += fileEntry
        } else {
          partitionGroups += ArrayBuffer(fileEntry)
        }
      }

      val aliveRows = Array.fill(allPartValues.length)(0L)
      GpuSemaphore.acquireIfNecessary(TaskContext.get())
      partitionGroups.foreach { partitionEntries =>
        val totalRows = partitionEntries.foldLeft(0L) { case (sum, (_, entry)) =>
          sum + totalNumRows(entry.rowGroupNumRows)
        }
        val (entriesWithDV, entriesWithoutDV) = partitionEntries.partition { case (_, entry) =>
          entry.dvDescriptor.isDefined || entry.rowIndexFilterProvider.isDefined
        }
        if (lowShuffleMergeRetentionScan && entriesWithoutDV.nonEmpty) {
          throw new IllegalStateException(
            "Missing retention deletion vector for one or more files in coalesced low shuffle " +
              "merge batch")
        }
        val numDeleted = if (entriesWithDV.isEmpty) {
          0L
        } else {
          withResource(entriesWithDV.toSeq.safeMap(
              _._1.gpuBitmap.getDataHostBuffer())) { bitmaps =>
            val dvInfos = bitmaps.zip(entriesWithDV).map { case (bitmap, (_, entry)) =>
              new DeletionVector.DeletionVectorInfo(
                bitmap, entry.isRetention, entry.rowGroupOffsets, entry.rowGroupNumRows)
            }.toArray
            RmmRapidsRetryIterator.withRetryNoSplit {
              dvInfos.map { info =>
                DeletionVector.computeNumDeletedRows(info, maxReadBatchSizeRows)
              }.sum
            }
          }
        }
        require(numDeleted <= totalRows,
          s"Deletion vector cardinality ($numDeleted) exceeds " +
            s"partition row count ($totalRows)")
        aliveRows(partitionEntries.head._2.partitionIndex) = totalRows - numDeleted
      }
      aliveRows
    }

    /**
     * Loads DV bitmaps for all files in the batch concurrently after the copy phase.
     * Also computes the rows remaining in each partition after applying all of its deletion
     * vectors (used later by `getRowsPerPartition`).
     * Fast path: if no file has a DV and no physical row index was requested, returns unchanged.
     */
    override protected def prepareForDecode(meta: CurrentChunkMeta): CurrentChunkMeta = {
      val batchExtra = meta.extraInfo.asInstanceOf[DeltaBatchExtraInfo]
      if (!batchExtra.hasDeletionVectors && !needsPhysicalRowIndex) return meta

      val tp = tablePathOpt.getOrElse(
        throw new IllegalStateException(
          "tablePath must be set when deletion-vector decoding is required"))

      // Submit all DV load tasks concurrently before awaiting any result.
      val threadPool = MultiFileReaderThreadPool.getOrCreateThreadPool(poolConf)
      val loadFutures = batchExtra.perFileEntries.map { entry =>
        val loadTask = new FutureTask[SpillableHostBuffer](new Callable[SpillableHostBuffer] {
          override def call(): SpillableHostBuffer = {
            val filterTypeOpt = entry.dvDescriptor.map { _ =>
              if (entry.isRetention) {
                RowIndexFilterType.IF_NOT_CONTAINED
              } else {
                RowIndexFilterType.IF_CONTAINED
              }
            }
            val rawBitmap = RapidsDeletionVectors.loadDeletionVectorDescriptor(
              conf, entry.dvDescriptor, filterTypeOpt, entry.rowIndexFilterProvider, tp)
            // DeltaBatchExtraInfo.close() releases the SpillableHostBuffer when the decode
            // phase completes (via withRetryNoSplit in readBatchData).
            closeOnExcept(rawBitmap) { raw =>
              SpillableHostBuffer(raw, raw.getLength,
                SpillPriorities.ACTIVE_BATCHING_PRIORITY)
            }
          }
        }) {
          override protected def set(gpuBitmap: SpillableHostBuffer): Unit = {
            super.set(gpuBitmap)
            // FutureTask discards the result when cancellation wins the race with set().
            if (isCancelled) {
              gpuBitmap.safeClose(new java.util.concurrent.CancellationException(
                "Deletion vector load was cancelled"))
            }
          }
        }
        threadPool.execute(loadTask)
        loadTask
      }

      // Await results; close all bitmaps (collected + completed futures) on failure.
      val loaded = new ArrayBuffer[SerializedRoaringBitmap]()
      var firstFailure: Throwable = null
      var wasInterrupted = false
      def recordFailure(t: Throwable): Unit = {
        if (firstFailure == null) {
          firstFailure = t
          loadFutures.foreach(_.cancel(true))
        } else {
          firstFailure.addSuppressed(t)
        }
      }

      loadFutures.foreach { future =>
        try {
          val gpuBitmap = future.get()
          if (firstFailure == null) {
            closeOnExcept(gpuBitmap) { _ =>
              loaded += SerializedRoaringBitmap(gpuBitmap)
            }
          } else {
            gpuBitmap.safeClose(firstFailure)
          }
        } catch {
          case t: InterruptedException =>
            wasInterrupted = true
            recordFailure(t)
          case t: java.util.concurrent.CancellationException =>
            if (firstFailure == null) {
              recordFailure(t)
            }
          case t: Throwable =>
            recordFailure(t)
        }
      }
      if (firstFailure != null) {
        loaded.map(_.gpuBitmap).safeClose(firstFailure)
        if (wasInterrupted) {
          Thread.currentThread().interrupt()
        }
        throw firstFailure
      }

      try {
        val aliveRowsPerPartition =
          computeAliveRowsPerPartition(batchExtra, loaded.toSeq, meta.allPartValues)
        meta.copy(extraInfo =
          batchExtra.withLoadedDVResults(loaded.toSeq, aliveRowsPerPartition))
      } catch {
        case t: Throwable =>
          loaded.map(_.gpuBitmap).safeClose(t)
          throw t
      }
    }

    /**
     * Decodes the combined Parquet buffer, applying deletion vectors when present.
     * GPU bitmaps were pre-loaded by `prepareForDecode`; one entry per file in batch order.
     */
    override def readBufferToTablesAndClose(dataBuffer: HostMemoryBuffer, dataSize: Long,
        clippedSchema: SchemaBase, readDataSchema: StructType,
        extraInfo: ExtraInfo): GpuDataProducer[Table] = {
      val batchExtra = extraInfo.asInstanceOf[DeltaBatchExtraInfo]
      val parseOpts = getParquetOptions(readDataSchema, clippedSchema, useFieldId)
      GpuSemaphore.acquireIfNecessary(TaskContext.get())

      if (batchExtra.hasDeletionVectors || needsPhysicalRowIndex) {
        require(tablePathOpt.isDefined,
          "tablePath must be set when deletion-vector decoding is required")
        // loadedDVResults is parallel to perFileEntries: one bitmap per file in batch order.
        val dvInfos = batchExtra.loadedDVResults
          .zip(batchExtra.perFileEntries)
          .map { case (loaded, entry) =>
            new DeletionVector.DeletionVectorInfo(
              loaded.gpuBitmap.getDataHostBuffer(),
              entry.isRetention, entry.rowGroupOffsets, entry.rowGroupNumRows)
          }.toArray
        // MakeParquetTableWithDVProducer closes the dataBuffer and the bitmaps in dvInfos.
        MakeParquetTableWithDVProducer(useChunkedReader, maxChunkedReaderMemoryUsageSizeBytes,
          conf, currentTargetBatchSize, parseOpts,
          Array(dataBuffer), metrics,
          batchExtra.dateRebaseMode, batchExtra.timestampRebaseMode,
          isSchemaCaseSensitive, useFieldId, readDataSchema, clippedSchema,
          splits, debugDumpPrefix, debugDumpAlways, dvInfos,
          DeletionVectorOutputColumns.fromDmlSchema(readDataSchema))
      } else {
        // MakeParquetTableProducer closes the dataBuffer.
        MakeParquetTableProducer(useChunkedReader, maxChunkedReaderMemoryUsageSizeBytes,
          conf, currentTargetBatchSize, parseOpts,
          Array(dataBuffer), metrics,
          batchExtra.dateRebaseMode, batchExtra.timestampRebaseMode,
          batchExtra.hasInt96Timestamps, isSchemaCaseSensitive, useFieldId,
          readDataSchema, clippedSchema, splits, debugDumpPrefix, debugDumpAlways)
      }
    }

    /**
     * Returns per-partition alive row counts pre-computed by `prepareForDecode`.
     * Fast path: if no file has a DV, returns raw row counts unchanged (no I/O).
     */
    override protected def getRowsPerPartition(
        rawRowsPerPartition: Array[Long],
        allPartValues: Array[InternalRow],
        extraInfo: ExtraInfo): Array[Long] = {
      val batchExtra = extraInfo.asInstanceOf[DeltaBatchExtraInfo]
      if (!batchExtra.hasDeletionVectors) return rawRowsPerPartition

      require(batchExtra.aliveRowsPerPartition.length == rawRowsPerPartition.length,
        s"Expected ${rawRowsPerPartition.length} partition row counts, found " +
          s"${batchExtra.aliveRowsPerPartition.length}")
      batchExtra.aliveRowsPerPartition.clone()
    }
  }
}

/**
 * A simple wrapper to adapt the DeletionVector.ParquetChunkedReader to the ChunkedReader interface
 * expected by AbstractParquetTableReader.
 */
private case class DeltaParquetChunkedReader(delegate: DeletionVector.ParquetChunkedReader)
  extends ChunkedReader {
  override def hasNext: Boolean = delegate.hasNext
  override def next: Table = delegate.readChunk()
  override def close(): Unit = delegate.close()
}

/**
 * A chunked reader for Parquet files with deletion vectors.
 */
private case class DeltaParquetTableReader(
    conf: Configuration,
    chunkSizeByteLimit: Long,
    maxChunkedReaderMemoryUsageSizeBytes: Long,
    opts: ParquetOptions,
    buffers: Array[HostMemoryBuffer],
    metrics : Map[String, GpuMetric],
    dateRebaseMode: DateTimeRebaseMode,
    timestampRebaseMode: DateTimeRebaseMode,
    isSchemaCaseSensitive: Boolean,
    useFieldId: Boolean,
    readDataSchema: StructType,
    clippedParquetSchema: MessageType,
    splits: Array[PartitionedFile],
    debugDumpPrefix: Option[String],
    debugDumpAlways: Boolean,
    dvInfos: Array[DeletionVector.DeletionVectorInfo],
    outputColumns: DeletionVectorOutputColumns) extends AbstractParquetTableReader(
  conf, chunkSizeByteLimit, maxChunkedReaderMemoryUsageSizeBytes, opts, buffers, metrics,
  dateRebaseMode, timestampRebaseMode, isSchemaCaseSensitive, useFieldId, readDataSchema,
  clippedParquetSchema, splits, debugDumpPrefix, debugDumpAlways
) {

  logDebug("Using DeltaParquetTableReader for reading Parquet with deletion vectors")

  override protected def createReader(): ChunkedReader = DeltaParquetChunkedReader(
    DeletionVector.newParquetChunkedReader(chunkSizeByteLimit,
      maxChunkedReaderMemoryUsageSizeBytes, opts, buffers, dvInfos)
  )

  override protected def additionalResources: Seq[AutoCloseable] =
    dvInfos.map(_.serializedBitmap)

  private lazy val deletionVectorSkipRowIndexes =
    MakeParquetTableWithDVProducer.deletionVectorSkipRowIndexes(readDataSchema)
  private var currentRowIndex: Option[ColumnVector] = None

  override protected def postProcessChunk(chunk: Table): Table = {
    require(currentRowIndex.isEmpty, "Previous cuDF row-index column was not consumed")
    val rowIndex = if (outputColumns.needsRowIndex) {
      Some(chunk.getColumn(0).incRefCount())
    } else {
      None
    }
    closeOnExcept(rowIndex) { _ =>
      val table = RapidsDeletionVectors.dropFirstColumn(chunk)
      currentRowIndex = rowIndex
      table
    }
  }

  private def cleanupAndRethrow(original: Throwable)(cleanup: => Unit): Nothing = {
    try {
      cleanup
    } catch {
      // Keep fatal CUDA cleanup errors visible to retry and executor failure handling.
      // Shared cleanup handling: https://github.com/NVIDIA/cudf-spark/issues/16393.
      case failure: Throwable
          if ExceptionUtils.indexOfType(failure, classOf[CudaFatalException]) >= 0 =>
        failure.addSuppressed(original)
        throw failure
      case failure: Throwable => original.addSuppressed(failure)
    }
    throw original
  }

  override def next: Table = {
    try {
      val table = super.next
      val rowIndex = currentRowIndex
      currentRowIndex = None
      val tableWithRowIndex = outputColumns.populateAndClose(table, rowIndex)
      MakeParquetTableWithDVProducer.materializeDeletionVectorSkipRowColumnsAsFalseIfNeeded(
        tableWithRowIndex, deletionVectorSkipRowIndexes)
    } catch {
      case t: Throwable =>
        val rowIndex = currentRowIndex
        currentRowIndex = None
        cleanupAndRethrow(t) {
          rowIndex.foreach(_.safeClose())
        }
    }
  }

  override def close(): Unit = {
    val rowIndex = currentRowIndex
    currentRowIndex = None
    try {
      rowIndex.foreach(_.safeClose())
    } catch {
      case t: Throwable => cleanupAndRethrow(t) { super.close() }
    }
    super.close()
  }
}

private object MakeParquetTableWithDVProducer extends Logging {
  private[delta] def deletionVectorSkipRowIndexes(readDataSchema: StructType): Array[Int] =
    readDataSchema.fields.zipWithIndex.collect {
      case (field, index) if DeltaReadSupport.isDeletionVectorSkipRowColumn(field.name) => index
    }

  // Returns the input table unchanged when the planner has pruned skip-row columns.
  // If replacement is needed, this closes the input table and returns a new one.
  private[delta] def materializeDeletionVectorSkipRowColumnsAsFalseIfNeeded(
      table: Table,
      skipRowIndexes: Array[Int]): Table = {
    if (skipRowIndexes.nonEmpty) {
      withResource(table) { tableToClose =>
        materializeDeletionVectorSkipRowColumnsAsFalse(tableToClose, skipRowIndexes)
      }
    } else {
      table
    }
  }

  private[delta] def materializeDeletionVectorSkipRowColumnsAsFalse(
      table: Table,
      skipRowIndexes: Array[Int]): Table = {
    require(skipRowIndexes.forall(_ < table.getNumberOfColumns),
      s"Expected skip-row indexes ${skipRowIndexes.mkString(",")} within " +
        s"${table.getNumberOfColumns} output columns")
    val numRows = Math.toIntExact(table.getRowCount)
    withResource(Scalar.fromBool(false)) { falseScalar =>
      val columns = new Array[ColumnVector](table.getNumberOfColumns)
      val replacementColumns = new ArrayBuffer[ColumnVector](skipRowIndexes.length)
      try {
        var i = 0
        while (i < table.getNumberOfColumns) {
          columns(i) = if (skipRowIndexes.contains(i)) {
            val replacement = ColumnVector.fromScalar(falseScalar, numRows)
            replacementColumns += replacement
            replacement
          } else {
            table.getColumn(i)
          }
          i += 1
        }
        new Table(columns: _*)
      } finally {
        replacementColumns.safeClose()
      }
    }
  }

  def apply(
      useChunkedReader: Boolean,
      maxChunkedReaderMemoryUsageSizeBytes: Long,
      conf: Configuration,
      chunkSizeByteLimit: Long,
      opts: ParquetOptions,
      buffers: Array[HostMemoryBuffer],
      metrics : Map[String, GpuMetric],
      dateRebaseMode: DateTimeRebaseMode,
      timestampRebaseMode: DateTimeRebaseMode,
      isSchemaCaseSensitive: Boolean,
      useFieldId: Boolean,
      readDataSchema: StructType,
      clippedParquetSchema: MessageType,
      splits: Array[PartitionedFile],
      debugDumpPrefix: Option[String],
      debugDumpAlways: Boolean,
      deletionVectorInfos: Array[DeletionVector.DeletionVectorInfo],
      outputColumns: DeletionVectorOutputColumns = DeletionVectorOutputColumns()
  ): GpuDataProducer[Table] = {

    require(deletionVectorInfos.nonEmpty,
      "MakeParquetTableWithDVProducer should be used only when deletion vectors are present")

    debugDumpPrefix.foreach { prefix =>
      if (debugDumpAlways) {
        val p = DumpUtils.dumpBuffer(conf, buffers, prefix, ".parquet")
        logWarning(s"Wrote data for ${splits.mkString(", ")} to $p")
      }
    }
    if (useChunkedReader) {
      DeltaParquetTableReader(conf, chunkSizeByteLimit, maxChunkedReaderMemoryUsageSizeBytes,
        opts, buffers, metrics, dateRebaseMode, timestampRebaseMode,
        isSchemaCaseSensitive, useFieldId, readDataSchema, clippedParquetSchema,
        splits, debugDumpPrefix, debugDumpAlways, deletionVectorInfos, outputColumns)
    } else {
      val skipRowIndexes = deletionVectorSkipRowIndexes(readDataSchema)
      val table = withResource(buffers) { _ =>
        withResource(deletionVectorInfos.map(_.serializedBitmap)) { _ =>
          try {
            RmmRapidsRetryIterator.withRetryNoSplit[Table] {
              NvtxIdWithMetrics(NvtxRegistry.PARQUET_DECODE, metrics(GPU_DECODE_TIME)) {
                DeletionVector.readParquet(opts, buffers, deletionVectorInfos)
              }
            }
          } catch {
            case e: Exception =>
              val dumpMsg = debugDumpPrefix.map { prefix =>
                if (!debugDumpAlways) {
                  val p = DumpUtils.dumpBuffer(conf, buffers, prefix, ".parquet")
                  s", data dumped to $p"
                } else {
                  ""
                }
              }.getOrElse("")
              throw new IOException(s"Error when processing ${splits.mkString("; ")}$dumpMsg", e)
          }
        }
      }
      val rowIndex = if (outputColumns.needsRowIndex) {
        Some(table.getColumn(0).incRefCount())
      } else {
        None
      }
      withResource(rowIndex) { _ =>
        val tableWithoutIndex = RapidsDeletionVectors.dropFirstColumn(table)
        closeOnExcept(tableWithoutIndex) { _ =>
          GpuParquetScan.throwIfRebaseNeededInExceptionMode(tableWithoutIndex, dateRebaseMode,
            timestampRebaseMode)
          if (readDataSchema.length < tableWithoutIndex.getNumberOfColumns) {
            throw new QueryExecutionException(s"Expected ${readDataSchema.length} columns " +
              s"but read ${tableWithoutIndex.getNumberOfColumns} from ${splits.mkString("; ")}")
          }
        }
        metrics(NUM_OUTPUT_BATCHES) += 1
        val evolvedSchemaTable = ParquetSchemaUtils.evolveSchemaIfNeededAndClose(tableWithoutIndex,
          clippedParquetSchema, readDataSchema, isSchemaCaseSensitive, useFieldId)
        val rebasedTable = GpuParquetScan.rebaseDateTime(evolvedSchemaTable, dateRebaseMode,
          timestampRebaseMode)
        val outputTable = outputColumns.populateAndClose(
          rebasedTable, rowIndex.map(_.incRefCount()))
        // Recorded before materialization to match the chunked reader, whose next() records in
        // super.next and materializes afterwards.
        GpuMetric.recordOutputBatchBytes(outputTable, metrics.get(GPU_OUTPUT_BATCH_BYTES))
        new SingleGpuDataProducer(
          materializeDeletionVectorSkipRowColumnsAsFalseIfNeeded(outputTable, skipRowIndexes))
      }
    }
  }
}
