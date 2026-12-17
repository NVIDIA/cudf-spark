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

import com.databricks.sql.transaction.tahoe.{
  DeltaColumnMapping,
  DeltaColumnMappingMode,
  DeltaParquetFileFormat,
  IdMapping,
  NameMapping,
  NoMapping,
  VariantShreddingPreviewTableFeature,
  VariantShreddingTableFeature
}
import com.databricks.sql.transaction.tahoe.actions.{Metadata, Protocol}
import com.databricks.sql.transaction.tahoe.files.TahoeFileIndex
import com.databricks.sql.transaction.tahoe.schema.SchemaMergingUtils
import com.nvidia.spark.rapids.{GpuColumnVector, GpuMetric, RapidsConf, SparkPlanMeta}
import com.nvidia.spark.rapids.delta.GpuDeltaParquetFileFormatUtils.{
  addMetadataColumnToIterator,
  METADATA_ROW_IDX_COL}
import com.nvidia.spark.rapids.parquet.GpuParquetScan
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.Literal.TrueLiteral
import org.apache.spark.sql.execution.FileSourceScanExec
import org.apache.spark.sql.execution.datasources.{HadoopFsRelation, PartitionedFile}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims
import org.apache.spark.sql.sources.Filter
import org.apache.spark.sql.types.{MetadataBuilder, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * GPU Delta Parquet file format for Databricks 17.3 and 18.3.
 *
 * Applies Delta column mapping and validates GPU scan support. The relation supplies file-index
 * metadata for deletion-vector eligibility checks; per-file bitmap lookup is handled by the
 * shared deletion-vector utilities.
 */
case class GpuDeltaParquetFileFormat(
    @transient relation: HadoopFsRelation,
    protocol: Protocol,
    metadata: Metadata,
    generateRowIndexFilterId: Boolean = false,
    generateRowIndexFilterColumn: Boolean = false,
    generateDeltaFileInScanId: Boolean = false,
    nullableRowTrackingConstantFields: Boolean = false,
    nullableRowTrackingGeneratedFields: Boolean = false,
    optimizationsEnabled: Boolean = true,
    tablePath: Option[String] = None,
    isCDCRead: Boolean = false,
    lowShuffleMergeDiscoveryScan: Boolean = false,
    lowShuffleMergeRowIndexColumn: String = METADATA_ROW_IDX_COL
  ) extends GpuDeltaParquetFileFormatBase {

  override val columnMappingMode: DeltaColumnMappingMode = metadata.columnMappingMode
  override val referenceSchema: StructType = metadata.schema

  if (columnMappingMode == IdMapping) {
    val requiredReadConf = SQLConf.PARQUET_FIELD_ID_READ_ENABLED
    require(TrampolineConnectShims.getActiveSession.sessionState.conf.getConf(requiredReadConf),
      s"${requiredReadConf.key} must be enabled to support Delta id column mapping mode")
    val requiredWriteConf = SQLConf.PARQUET_FIELD_ID_WRITE_ENABLED
    require(TrampolineConnectShims.getActiveSession.sessionState.conf.getConf(requiredWriteConf),
      s"${requiredWriteConf.key} must be enabled to support Delta id column mapping mode")
  }

  /**
   * Delta 3.3+ has an extra nested field-id metadata key that must not be passed into the
   * Parquet reader after name mapping rewrites.
   */
  override def prepareSchema(inputSchema: StructType): StructType = {
    // The discovery row index is synthetic, so it has no entry in the table's column mapping.
    // Match its collision-safe name only on marked scans; similarly named user columns still
    // need physical mapping. The base reader also calls this method for schemas without it.
    val rowIndexOrdinal = if (lowShuffleMergeDiscoveryScan) {
      inputSchema.fields.indexWhere(_.name == lowShuffleMergeRowIndexColumn)
    } else {
      -1
    }
    val tableSchema = if (rowIndexOrdinal >= 0) {
      StructType(inputSchema.fields.patch(rowIndexOrdinal, Nil, 1))
    } else {
      inputSchema
    }
    val schema = DeltaColumnMapping.createPhysicalSchema(
      tableSchema, referenceSchema, columnMappingMode)
    val physicalSchema = if (columnMappingMode == NameMapping) {
      SchemaMergingUtils.transformColumns(schema) { (_, field, _) =>
        field.copy(metadata = new MetadataBuilder()
          .withMetadata(field.metadata)
          .remove(DeltaColumnMapping.PARQUET_FIELD_ID_METADATA_KEY)
          .remove(DeltaColumnMapping.PARQUET_FIELD_NESTED_IDS_METADATA_KEY)
          .build())
      }
    } else {
      schema
    }
    if (rowIndexOrdinal >= 0) {
      StructType(physicalSchema.fields.patch(
        rowIndexOrdinal, Seq(inputSchema.fields(rowIndexOrdinal)), 0))
    } else {
      physicalSchema
    }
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
   * Translates pushed filters to physical column names when Delta column mapping is enabled.
   */
  private def prepareFiltersForRead(filters: Seq[Filter]): Seq[Filter] = {
    if (lowShuffleMergeDiscoveryScan || !effectiveOptimizationsEnabled) {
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

  override def isSplitable(
      sparkSession: SparkSession,
      options: Map[String, String],
      path: Path): Boolean = !lowShuffleMergeDiscoveryScan && effectiveOptimizationsEnabled

  private def hasDeletionVectorRead: Boolean =
    GpuDeltaParquetFileFormat.isDeletionVectorRead(
      generateRowIndexFilterId, generateRowIndexFilterColumn, tablePath)

  @transient private lazy val tahoeFileIndexOpt: Option[TahoeFileIndex] = relation.location match {
    case t: TahoeFileIndex => Some(t)
    case _ => None
  }

  private lazy val hasDeletionVectorsInTahoeFileIndex: Boolean = {
    tahoeFileIndexOpt.exists { tahoeFileIndex =>
      tahoeFileIndex.rowIndexFilters.exists(_.nonEmpty) ||
        tahoeFileIndex
          .matchingFiles(partitionFilters = Seq.empty, dataFilters = Seq(TrueLiteral))
          .exists(_.deletionVector != null)
    }
  }

  private def effectiveOptimizationsEnabled: Boolean =
    optimizationsEnabled && !hasDeletionVectorRead && !hasDeletionVectorsInTahoeFileIndex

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
    val dataReader = super.buildReaderWithPartitionValuesAndMetrics(
      sparkSession,
      dataSchema,
      partitionSchema,
      requiredSchema,
      prepareFiltersForRead(filters),
      options,
      hadoopConf,
      metrics)

    if (lowShuffleMergeDiscoveryScan) {
      val maxBatchSize = RapidsConf.DELTA_LOW_SHUFFLE_MERGE_SCATTER_DEL_VECTOR_BATCH_SIZE
        .get(sparkSession.sessionState.conf)
      val scatterTime = metrics(GpuMetric.DELETION_VECTOR_SCATTER_TIME)
      (file: PartitionedFile) => {
        addMetadataColumnToIterator(
          prepareSchema(requiredSchema),
          None,
          dataReader(file).asInstanceOf[Iterator[ColumnarBatch]],
          maxBatchSize,
          scatterTime,
          lowShuffleMergeRowIndexColumn).asInstanceOf[Iterator[InternalRow]]
      }
    } else {
      dataReader
    }
  }
}

object GpuDeltaParquetFileFormat {
  private[delta] val EDGE_COMPUTED_COLUMN_SKIP_ROW =
    "_databricks_internal_edge_computed_column_skip_row"

  def hasPhysicalDeletionVectorSkipRowColumn(schema: StructType): Boolean =
    schema.exists { field =>
      Seq(field.name, DeltaColumnMapping.getPhysicalName(field)).exists { name =>
        name == EDGE_COMPUTED_COLUMN_SKIP_ROW ||
          name == DeltaParquetFileFormat.IS_ROW_DELETED_COLUMN_NAME
      }
    }

  val LOW_SHUFFLE_MERGE_REWRITE_SCAN_OPTION =
    DeltaReadSupport.LOW_SHUFFLE_MERGE_REWRITE_SCAN_OPTION
  val LOW_SHUFFLE_MERGE_RETENTION_SCAN_OPTION =
    DeltaReadSupport.LOW_SHUFFLE_MERGE_RETENTION_SCAN_OPTION
  val LOW_SHUFFLE_MERGE_SCAN_STATE_ID_OPTION =
    DeltaReadSupport.LOW_SHUFFLE_MERGE_SCAN_STATE_ID_OPTION
  val LOW_SHUFFLE_MERGE_DISCOVERY_SCAN_OPTION =
    DeltaReadSupport.LOW_SHUFFLE_MERGE_DISCOVERY_SCAN_OPTION
  val LOW_SHUFFLE_MERGE_ROW_INDEX_COLUMN_OPTION =
    DeltaReadSupport.LOW_SHUFFLE_MERGE_ROW_INDEX_COLUMN_OPTION

  def isLowShuffleMergeRewriteScan(options: Map[String, String]): Boolean =
    options.get(LOW_SHUFFLE_MERGE_REWRITE_SCAN_OPTION).contains("true")

  def isLowShuffleMergeRetentionScan(options: Map[String, String]): Boolean =
    options.get(LOW_SHUFFLE_MERGE_RETENTION_SCAN_OPTION).contains("true")

  def isLowShuffleMergeDiscoveryScan(options: Map[String, String]): Boolean =
    options.get(LOW_SHUFFLE_MERGE_DISCOVERY_SCAN_OPTION).contains("true")

  def isDeletionVectorRead(format: DeltaParquetFileFormat): Boolean =
    isDeletionVectorRead(
      format.generateRowIndexFilterId,
      format.generateRowIndexFilterColumn,
      format.tablePath)

  def isDeletionVectorRead(
      generateRowIndexFilterId: Boolean,
      generateRowIndexFilterColumn: Boolean,
      tablePath: Option[String]): Boolean =
    generateRowIndexFilterId || generateRowIndexFilterColumn || tablePath.isDefined

  def tagSupportForGpuFileSourceScan(meta: SparkPlanMeta[FileSourceScanExec]): Unit = {
    val requiredSchema = meta.wrapped.requiredSchema
    val hasDeletionVectorSkipRowColumn = requiredSchema.exists { field =>
      field.name == EDGE_COMPUTED_COLUMN_SKIP_ROW ||
        field.name == DeltaParquetFileFormat.IS_ROW_DELETED_COLUMN_NAME
    }
    val isGpuDvFilterScan = DeltaReadSupport.isDVScan(meta)
    if (requiredSchema.exists { field =>
      field.name.startsWith("_databricks_internal") &&
        field.name != EDGE_COMPUTED_COLUMN_SKIP_ROW
    }) {
      meta.willNotWorkOnGpu(
        s"reading metadata columns starting with prefix _databricks_internal is not supported")
    }
    val format = meta.wrapped.relation.fileFormat.asInstanceOf[DeltaParquetFileFormat]
    val mayContainShreddedVariant =
      format.protocol.isFeatureSupported(VariantShreddingPreviewTableFeature) ||
        format.protocol.isFeatureSupported(VariantShreddingTableFeature)
    if (mayContainShreddedVariant && requiredSchema.exists { field =>
      TrampolineUtil.dataTypeExistsRecursively(field.dataType, GpuColumnVector.isVariantType)
    }) {
      // The protocol can retain this feature after shredded writes are disabled, because
      // existing files can still be shredded. Keep their VARIANT consumers on CPU as well.
      GpuParquetScan.tagVariantScanPrefixForCpu(meta,
        "GPU Delta reader does not support VARIANT columns when the table protocol " +
          "supports variant shredding")
    }
    val hasRowIndexFilters = hasRowIndexFiltersInTahoeFileIndex(meta.wrapped.relation)
    if (hasDeletionVectorSkipRowColumn &&
        DeltaReadSupport.isDmlMetricDVScan(meta)) {
      meta.willNotWorkOnGpu(
        "Delta deletion vector skip-row columns are not supported on GPU for DBR 17.3/18.3")
    }
    if (hasUnsupportedRowIndexFiltersInTahoeFileIndex(meta.wrapped.relation)) {
      meta.willNotWorkOnGpu(
        "DBR 17.3/18.3 native deletion vector reads on GPU support only IF_CONTAINED and " +
          "IF_NOT_CONTAINED row-index filters")
    }
    if (isDeletionVectorRead(format) ||
        hasDeletionVectorSkipRowColumn ||
        isGpuDvFilterScan ||
        hasRowIndexFilters) {
      if (format.isCDCRead) {
        meta.willNotWorkOnGpu(
          "CDC reads with deletion vectors are not yet supported on GPU for DBR 17.3/18.3")
      }
      if (!DeltaReadSupport.isPushDVPredicateDownEnabled(meta.conf)) {
        meta.willNotWorkOnGpu(
          "DBR 17.3/18.3 deletion vector reads on GPU require native cuDF deletion-vector " +
            "support with spark.databricks.delta.deletionVectors.useMetadataRowIndex " +
            "and spark.cudf.sql.delta.deletionVectors.predicatePushdown.enabled set to true")
      }
      if (!format.optimizationsEnabled) {
        meta.willNotWorkOnGpu(
          "DBR 17.3/18.3 native deletion vector reads require Delta scan optimizations enabled")
      }
    }
    if (format.generateDeltaFileInScanId) {
      meta.willNotWorkOnGpu(
        "Delta file-in-scan metadata columns are not supported on GPU for DBR 17.3/18.3")
    }
    if (format.nullableRowTrackingConstantFields) {
      meta.willNotWorkOnGpu(
        "nullable Delta row-tracking constant fields are not supported on GPU for DBR 17.3/18.3")
    }
    if (format.nullableRowTrackingGeneratedFields) {
      meta.willNotWorkOnGpu(
        "nullable Delta row-tracking generated fields are not supported on GPU for DBR 17.3/18.3")
    }
  }

  /**
   * Convert a CPU Delta Parquet file format to the GPU version.
   * Preserves the CPU format settings and relation for reader construction.
   */
  def convertToGpu(relation: HadoopFsRelation): GpuDeltaParquetFileFormat = {
    val fmt = relation.fileFormat.asInstanceOf[DeltaParquetFileFormat]
    GpuDeltaParquetFileFormat(
      relation = relation,
      protocol = fmt.protocol,
      metadata = fmt.metadata,
      generateRowIndexFilterId = fmt.generateRowIndexFilterId,
      generateRowIndexFilterColumn = fmt.generateRowIndexFilterColumn,
      generateDeltaFileInScanId = fmt.generateDeltaFileInScanId,
      nullableRowTrackingConstantFields = fmt.nullableRowTrackingConstantFields,
      nullableRowTrackingGeneratedFields = fmt.nullableRowTrackingGeneratedFields,
      optimizationsEnabled = fmt.optimizationsEnabled,
      tablePath = fmt.tablePath,
      isCDCRead = fmt.isCDCRead,
      lowShuffleMergeDiscoveryScan = isLowShuffleMergeDiscoveryScan(relation.options),
      lowShuffleMergeRowIndexColumn = relation.options
        .getOrElse(LOW_SHUFFLE_MERGE_ROW_INDEX_COLUMN_OPTION, METADATA_ROW_IDX_COL))
  }

  private def hasRowIndexFiltersInTahoeFileIndex(relation: HadoopFsRelation): Boolean = {
    relation.location match {
      case tahoeFileIndex: TahoeFileIndex =>
        tahoeFileIndex.rowIndexFilters.exists(_.nonEmpty)
      case _ => false
    }
  }

  private def hasUnsupportedRowIndexFiltersInTahoeFileIndex(
      relation: HadoopFsRelation): Boolean = {
    relation.location match {
      case tahoeFileIndex: TahoeFileIndex =>
        val hasUnsupportedCachedFilter = tahoeFileIndex.rowIndexFilters.exists { filters =>
          filters.values.exists(p =>
            !RapidsDeletionVectors.isSupportedRowIndexFilterType(p.getRowIndexFilterType))
        }
        hasUnsupportedCachedFilter || tahoeFileIndex.matchingFiles(
          Seq.empty, Seq(TrueLiteral)).exists { addFile =>
          val provider = try {
            tahoeFileIndex.getRowIndexFilterForFile(addFile.path)
          } catch {
            case e: AssertionError
                if RapidsDeletionVectors.isMissingRowIndexFilterAssertion(e) =>
              None
          }
          provider.exists { p =>
            !RapidsDeletionVectors.isSupportedRowIndexFilterType(p.getRowIndexFilterType)
          }
        }
      case _ => false
    }
  }
}
