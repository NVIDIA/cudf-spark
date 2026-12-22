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

package com.nvidia.spark.rapids.delta.delta43x

import scala.annotation.tailrec

import com.nvidia.spark.rapids.{GpuMetric, GpuReadParquetFileFormat, RapidsConf, RapidsMeta,
  SparkPlanMeta}
import com.nvidia.spark.rapids.parquet.GpuParquetPartitionReaderFactory
import org.apache.hadoop.conf.Configuration

import org.apache.spark.broadcast.Broadcast
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, AttributeReference, AttributeSet, Coalesce,
  CreateNamedStruct, Expression, ExprId, FileSourceConstantMetadataAttribute,
  FileSourceConstantMetadataStructField, FileSourceGeneratedMetadataAttribute,
  FileSourceGeneratedMetadataStructField, FileSourceMetadataAttribute, GetStructField, JoinedRow,
  KnownNotNull}
import org.apache.spark.sql.delta.{DeltaParquetFileFormat, NoMapping, RowCommitVersion, RowId,
  RowTracking}
import org.apache.spark.sql.execution.{FileSourceScanExec, FilterExec, ProjectExec}
import org.apache.spark.sql.execution.datasources.{FileFormat, PartitionedFile}
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.sources.Filter
import org.apache.spark.sql.types.{StructField, StructType}
import org.apache.spark.util.SerializableConfiguration

/**
 * Supplies the stored values and file defaults to Delta's row tracking projection.
 * */
private[delta43x] case class GpuDelta43xRowTrackingRead(
    format: DeltaParquetFileFormat,
    fileConstants: StructType) extends GpuReadParquetFileFormat {

  private def readLayout = (format, fileConstants)

  // ParquetFileFormat's equality accepts every Parquet format, regardless of its read layout.
  override def equals(other: Any): Boolean = other match {
    case that: GpuDelta43xRowTrackingRead => readLayout == that.readLayout
    case _ => false
  }

  override def hashCode(): Int = readLayout.hashCode()

  override def toString: String = "Delta Parquet with row tracking"

  override def readsFileConstantMetadata: Boolean = true

  override def createPartitionReaderFactory(
      sqlConf: SQLConf,
      broadcastedConf: Broadcast[SerializableConfiguration],
      dataSchema: StructType,
      readDataSchema: StructType,
      constantSchema: StructType,
      filters: Seq[Filter],
      rapidsConf: RapidsConf,
      metrics: Map[String, GpuMetric],
      options: Map[String, String]): GpuParquetPartitionReaderFactory = {
    // A scan copied for range sampling can prune or move the generated column.
    val rowIndexColumnIndex = readDataSchema.fields.indexWhere {
      case FileSourceGeneratedMetadataStructField(_, internalName) =>
        internalName == ParquetFileFormat.ROW_INDEX_TEMPORARY_COLUMN_NAME
      case _ => false
    }
    GpuParquetPartitionReaderFactory(sqlConf, broadcastedConf, dataSchema, readDataSchema,
      constantSchema, filters.toArray, rapidsConf, metrics, options,
      rowIndexColumnIndex = rowIndexColumnIndex)
  }

  override def buildReaderWithConstantValuesAndMetrics(
      sparkSession: SparkSession,
      dataSchema: StructType,
      partitionSchema: StructType,
      requiredSchema: StructType,
      filters: Seq[Filter],
      options: Map[String, String],
      hadoopConf: Configuration,
      metrics: Map[String, GpuMetric]): PartitionedFile => Iterator[InternalRow] = {
    val constantSchema = StructType(partitionSchema.fields ++ fileConstants.fields)
    val read = super.buildReaderWithConstantValuesAndMetrics(sparkSession, dataSchema,
      constantSchema, requiredSchema, filters, options, hadoopConf, metrics)
    val extractors = format.fileConstantMetadataExtractors
    file => {
      val fileConstantValues = fileConstants.map { field =>
        FileFormat.getFileConstantMetadataColumnValue(field.name, file, extractors).value
      }
      val constantValues = new JoinedRow(file.partitionValues,
        InternalRow.fromSeq(fileConstantValues))
      // Spark's PartitionedFile carries the values to append through its partitionValues field.
      read(file.copy(partitionValues = constantValues))
    }
  }
}

private[delta43x] object GpuDelta43xRowTrackingRead {
  case class ReadInfo(format: DeltaParquetFileFormat, fileConstants: StructType)

  private val storedFields = Set(RowId.ROW_ID, RowCommitVersion.METADATA_STRUCT_FIELD_NAME)
  // Delta copies the whole metadata struct. Follow projected aliases to distinguish fields the
  // query uses from those copied through the struct or used internally to resolve row tracking.
  @tailrec
  private def usesRowTrackingWithoutOtherMetadata(
      parent: Option[RapidsMeta[_, _, _]],
      projected: Map[ExprId, Expression],
      stored: AttributeSet,
      otherFileMetadata: AttributeSet): Boolean = {
    def resolve(expr: Expression): Expression = expr.transformUp {
      case attr: AttributeReference => projected.getOrElse(attr.exprId, attr)
      case GetStructField(struct: CreateNamedStruct, index, _) => struct.valExprs(index)
      case GetStructField(KnownNotNull(struct: CreateNamedStruct), index, _) =>
        struct.valExprs(index)
      case alias @ Alias(Coalesce(Seq(attr: AttributeReference, _)), name)
          if storedFields.contains(name) && stored.contains(attr) &&
            alias.explicitMetadata.contains(
              FileSourceMetadataAttribute.cleanupFileSourceMetadataInformation(attr).metadata) =>
        // For scan eligibility, treat Delta's row-tracking coalesce as a reference
        // to the stored field. This lets the check distinguish metadata used by
        // Delta's fallback calculation from metadata the query references directly.
        // The GPU projection still evaluates the full coalesce.
        attr
      case Alias(child, _) => child
    }

    parent match {
      case Some(meta) => meta.wrapped match {
        case project: ProjectExec =>
          val output = project.projectList.map(expr => expr.exprId -> resolve(expr)).toMap
          if (output.values.exists(_.references.intersect(otherFileMetadata).nonEmpty)) {
            usesRowTrackingWithoutOtherMetadata(meta.parent, output, stored, otherFileMetadata)
          } else {
            output.values.exists(_.references.intersect(stored).nonEmpty)
          }
        case filter: FilterExec
            if resolve(filter.condition).references.intersect(otherFileMetadata).isEmpty =>
          usesRowTrackingWithoutOtherMetadata(meta.parent, projected, stored, otherFileMetadata)
        case _ => false
      }
      case _ => false
    }
  }

  def getReadInfo(meta: SparkPlanMeta[FileSourceScanExec]): Option[ReadInfo] = {
    val scan = meta.wrapped
    val conf = meta.conf
    scan.relation.fileFormat match {
      case format: DeltaParquetFileFormat if
          conf.isDeltaRowTrackingReadEnabled &&
          conf.isParquetPerFileReadEnabled && !conf.chunkedReaderEnabled &&
          scan.tableIdentifier.isEmpty && !format.isCDCRead && !format.hasTablePath &&
          format.nullableRowTrackingGeneratedFields && !format.nullableRowTrackingConstantFields &&
          format.optimizationsEnabled && format.metadata.columnMappingMode == NoMapping &&
          RowTracking.isEnabled(format.protocol, format.metadata) =>
        val metadata = scan.output.collect { case FileSourceMetadataAttribute(attr) => attr }
        val generatedFields = format.metadataSchemaFields.collect {
          case FileSourceGeneratedMetadataStructField(field, internalName) => internalName ->
            field.name
        }.toMap
        val declaredConstants = format.metadataSchemaFields.collect {
          case FileSourceConstantMetadataStructField(field) => field.name -> field.dataType
        }.toMap
        val constants = metadata.collect { case FileSourceConstantMetadataAttribute(attr) => attr }
        val allowedGenerated = storedFields + ParquetFileFormat.ROW_INDEX
        val supportedOutput = metadata.forall {
          case FileSourceGeneratedMetadataAttribute(_, internalName) =>
            generatedFields.get(internalName).exists(allowedGenerated.contains)
          case FileSourceConstantMetadataAttribute(attr) =>
            declaredConstants.get(attr.name).contains(attr.dataType)
          case _ => false
        }
        val stored = AttributeSet(metadata.collect {
          case FileSourceGeneratedMetadataAttribute(attr, internalName)
              if generatedFields.get(internalName).exists(storedFields.contains) => attr
        })
        // All file metadata in the scan output except the stored row_id and row_commit_version.
        // Includes file_path and inputs to Delta's fallback, such as base_row_id and row_index.
        val otherFileMetadata = AttributeSet(metadata.filterNot(stored.contains))
        if (stored.nonEmpty && supportedOutput &&
            usesRowTrackingWithoutOtherMetadata(meta.parent, Map.empty, stored,
              otherFileMetadata)) {
          val constantSchema = StructType(constants.map { attr =>
            StructField(attr.name, attr.dataType, attr.nullable)
          })
          Some(ReadInfo(format, constantSchema))
        } else {
          None
        }
      case _ => None
    }
  }
}
