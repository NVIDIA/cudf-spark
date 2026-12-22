/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids.iceberg.parquet

import java.net.URI
import java.util.{Map => JMap, Objects}

import scala.collection.JavaConverters._
import scala.collection.mutable

import com.nvidia.spark.rapids.{CombineConf, DateTimeRebaseCorrected, GpuColumnVector, GpuMetric,
  NoopMetric, ThreadPoolConfBuilder}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.iceberg.ShimUtils
import com.nvidia.spark.rapids.parquet.{GpuParquetUtils, ParquetFileInfoWithBlockMeta,
  ParquetSchemaUtils}
import com.nvidia.spark.rapids.shims.PartitionedFileUtilsShim
import com.nvidia.spark.rapids.shims.parquet.GpuParquetUtilsShims
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.iceberg.{MetadataColumns, PartitionSpec, Schema, Table}
import org.apache.iceberg.expressions.Expression
import org.apache.iceberg.mapping.NameMapping
import org.apache.iceberg.parquet._
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.{BlockMetaData => ShadedBlockMetaData}
import org.apache.iceberg.shaded.org.apache.parquet.schema.{GroupType => ShadedGroupType,
  MessageType => ShadedMessageType, PrimitiveType => ShadedPrimitiveType, Type => ShadedType,
  Types => ShadedTypes}
import org.apache.iceberg.shaded.org.apache.parquet.schema.LogicalTypeAnnotation.{ListLogicalTypeAnnotation, MapKeyValueTypeAnnotation, MapLogicalTypeAnnotation}
import org.apache.iceberg.spark.SparkSchemaUtil
import org.apache.iceberg.types.{Type, Types}
import org.apache.parquet.hadoop.metadata.BlockMetaData
import org.apache.parquet.schema.MessageType

import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.GenericInternalRow
import org.apache.spark.sql.execution.datasources.PartitionedFile
import org.apache.spark.sql.execution.datasources.parquet.ParquetToSparkSchemaConverter
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.StructType
import org.apache.spark.sql.vectorized.ColumnarBatch

case class IcebergPartitionedFile(
    file: IcebergInputFile,
    split: Option[(Long, Long)] = None,
    filter: Option[Expression] = None) {

  lazy val urlEncodedPath: String = new Path(file.getDelegate.location()).toUri.toString
  lazy val path: Path = new Path(new URI(urlEncodedPath))

  def parquetReadOptions: ParquetReadOptions = {
    GpuIcebergParquetReaderUtils.buildReaderOptions(file.getDelegate, split)
  }

  def newReader(metrics: Map[String, GpuMetric] = Map.empty,
      options: ParquetReadOptions = parquetReadOptions): GpuParquetFileReader = {
    new GpuParquetFileReader(file, path, options, metrics)
  }

  def sparkPartitionedFile: PartitionedFile = sparkPartitionedFile(InternalRow.empty)

  /**
   * Converts this Iceberg file split into a Spark [[PartitionedFile]] with the given partition
   * values attached.
   *
   * @param partitionValues Spark internal row of partition values matching the base Parquet
   *                        reader's `partitionSchema`.
   * @return Spark [[PartitionedFile]] spanning this file's split range (or the entire file when
   *         `split` is `None`) with `partitionValues` attached.
   */
  def sparkPartitionedFile(partitionValues: InternalRow): PartitionedFile = {
    split match {
      case Some((start, length)) =>
        PartitionedFileUtilsShim.newPartitionedFile(partitionValues,
          file.getDelegate.location(),
          start,
          length)
      case None =>
        PartitionedFileUtilsShim.newPartitionedFile(partitionValues,
          file.getDelegate.location(),
          0,
          file.getLength)
    }
  }

  def start: Long = split.map(_._1).getOrElse(0L)

  def length: Long = split.map(_._2).getOrElse(file.getLength)

  def isSame(p: PartitionedFile) = {
    this.urlEncodedPath == p.filePath.urlEncoded &&
      this.start == p.start &&
      this.length == p.length
  }

  override def hashCode(): Int = {
    Objects.hash(urlEncodedPath, split)
  }

  override def equals(obj: Any): Boolean = {
    obj match {
      case that: IcebergPartitionedFile =>
        urlEncodedPath == that.urlEncodedPath &&
          split == that.split
      case _ => false
    }
  }
}

case class MultiThread(
    poolConfBuilder: ThreadPoolConfBuilder,
    maxNumFilesProcessed: Int,
    combineConf: CombineConf,
    disableCombining: Boolean,
    hasFilePathMetadata: Boolean,
    hasRowPositionMetadata: Boolean) extends ThreadConf

case class MultiFile(
    poolConfBuilder: ThreadPoolConfBuilder,
    hasFilePathMetadata: Boolean,
    hasRowPositionMetadata: Boolean) extends ThreadConf


case class GpuIcebergParquetReaderConf(
    caseSensitive: Boolean,
    conf: Configuration,
    maxBatchSizeRows: Int,
    maxBatchSizeBytes: Long,
    targetBatchSizeBytes: Long,
    maxGpuColumnSizeBytes: Long,
    useChunkedReader: Boolean,
    maxChunkedReaderMemoryUsageSizeBytes: Long,
    skipReadEstimate: Boolean,
    parquetDebugDumpPrefix: Option[String],
    parquetDebugDumpAlways: Boolean,
    metrics: Map[String, GpuMetric],
    threadConf: ThreadConf,
    expectedSchema: Schema,
    nameMapping: Option[NameMapping],
    validateDeletionVectorCrc: Boolean,
    dictionaryHeaderReadBytes: Int,
    dictionaryMaxInitialReadBytes: Int,
    dictionaryMaxPageBytes: Int,
    partitionProjection: IcebergPartitionProjection = IcebergPartitionProjection.empty,
)

/**
 * Pushes required top-level fields whose values come from Iceberg's per-file constants map into
 * the base Parquet reader's `partitionSchema`, the same way Spark's Parquet scan handles partition
 * columns. This covers identity-partition source columns and metadata columns such as `_spec_id`
 * and `_partition`, so files with different values can combine into a single GPU decode.
 * Row-lineage fields are inherited per row rather than constant, so they stay in
 * [[GpuParquetReaderPostProcessor]].
 *
 * A pushed field can be absent from a file's constants after partition spec evolution. That file
 * gets a null placeholder in the partition slot, and the field is resolved from the Parquet file
 * by the post-processor as before.
 *
 * @param fields          Ordered top-level Iceberg fields from `expectedSchema` pushed into the
 *                        base Parquet reader's `partitionSchema` because they can be supplied by
 *                        Iceberg's per-file partition or metadata constants across the table's
 *                        partition specs.
 * @param partitionSchema Spark `StructType` corresponding 1-to-1 with `fields` and passed to the
 *                        base Parquet reader. All fields are marked nullable so files lacking a
 *                        constant for a slot after partition spec evolution can supply `null`.
 */
final class IcebergPartitionProjection private (
    fields: Seq[Types.NestedField],
    val partitionSchema: StructType) {

  /**
   * Returns whether any fields are pushed into `partitionSchema`.
   *
   * @return `true` if no fields are pushed; `false` otherwise.
   */
  def isEmpty: Boolean = fields.isEmpty

  private lazy val partitionParquetFields: Seq[ShadedType] =
    ParquetSchemaUtil.convert(new Schema(fields.asJava), "partition").getFields.asScala.toSeq

  private def activeFieldIds(constants: JMap[Integer, _]): Set[Int] =
    fields.iterator.map(_.fieldId()).filter(constants.containsKey(_)).toSet

  /**
   * Builds the per-file `InternalRow` of partition values aligned with `partitionSchema`. Values
   * in `constants` are already in Spark's internal representation, and `GpuScalar.from` handles
   * type-promotion widening when the base reader materializes the partition columns.
   *
   * @param constants Per-file map from Iceberg field ID to Spark-internal constant value.
   * @return `InternalRow.empty` when `isEmpty` is `true`; otherwise a `GenericInternalRow`
   *         containing each pushed field's constant value, or `null` when absent from `constants`.
   * @throws java.lang.NullPointerException if `constants` is `null` and this projection is
   *                                        non-empty.
   */
  def partitionValues(constants: JMap[Integer, _]): InternalRow = if (isEmpty) {
    InternalRow.empty
  } else {
    new GenericInternalRow(fields.map(f => constants.get(f.fieldId()): Any).toArray)
  }

  /**
   * Drops top-level fields supplied as partition values for this file from `requiredSchema` so
   * the Parquet reader does not decode them from the physical file.
   *
   * @param requiredSchema Full Iceberg schema required for reading this file (including any
   *                       columns needed by delete filters).
   * @param constants      Per-file map from Iceberg field ID to Spark-internal constant value.
   * @return `requiredSchema` without the pushed fields present in `constants`, or `requiredSchema`
   *         unchanged if no pushed field is active for this file.
   * @throws java.lang.NullPointerException if `constants` is `null` when this projection is
   *                                        non-empty, or if `requiredSchema` is `null` when at
   *                                        least one pushed field is active.
   */
  def parquetRequiredSchema(requiredSchema: Schema, constants: JMap[Integer, _]): Schema = {
    val active = activeFieldIds(constants)
    if (active.isEmpty) {
      requiredSchema
    } else {
      new Schema(requiredSchema.columns().asScala.filterNot(f => active(f.fieldId())).asJava)
    }
  }

  /**
   * Appends the shaded Parquet definitions for the partition columns that the base reader appends
   * after the decoded Parquet columns, so [[GpuParquetReaderPostProcessor]] binds active partition
   * columns as file columns. Inactive slots (absent from `constants` after partition spec
   * evolution) receive optional `INT32` placeholders with fresh unused field IDs so positional
   * column indices stay aligned while the post-processor ignores those slots.
   *
   * @param fileReadSchema Shaded Parquet read schema decoded from the data file.
   * @param constants      Per-file map from Iceberg field ID to Spark-internal constant value.
   * @return `fileReadSchema` unchanged when `isEmpty` is `true`; otherwise a new
   *         `ShadedMessageType` with the partition columns (or unused placeholders) appended in
   *         `partitionSchema` order.
   * @throws java.lang.NullPointerException          if `fileReadSchema` or `constants` is `null`
   *                                                 and this projection is non-empty.
   * @throws java.lang.UnsupportedOperationException if `ParquetSchemaUtil.convert` encounters a
   *                                                 pushed Iceberg type that cannot be converted
   *                                                 to Parquet.
   */
  def postProcessorFileSchema(fileReadSchema: ShadedMessageType,
      constants: JMap[Integer, _]): ShadedMessageType = if (isEmpty) {
    fileReadSchema
  } else {
    val usedIds = mutable.Set[Int](fields.map(_.fieldId()): _*)
    def collectIds(t: ShadedType): Unit = {
      Option(t.getId).foreach(id => usedIds += id.intValue())
      if (!t.isPrimitive) {
        t.asGroupType().getFields.asScala.foreach(collectIds)
      }
    }
    fileReadSchema.getFields.asScala.foreach(collectIds)
    partitionParquetFields.foreach(collectIds)
    var nextId = 1
    val appended = fields.zip(partitionParquetFields).zipWithIndex.map {
      case ((field, parquetField), _) if constants.containsKey(field.fieldId()) => parquetField
      case (_, idx) =>
        while (usedIds.contains(nextId)) {
          nextId += 1
        }
        usedIds += nextId
        ShadedTypes.optional(ShadedPrimitiveType.PrimitiveTypeName.INT32)
          .id(nextId)
          .named(s"_rapids_unused_partition_$idx")
    }
    new ShadedMessageType(fileReadSchema.getName,
      (fileReadSchema.getFields.asScala ++ appended).asJava)
  }

  /**
   * Removes pushed field IDs that are active for this file from `constants` so
   * [[GpuParquetReaderPostProcessor]] reads those columns from the batch instead of synthesizing
   * them from constants. In particular, `BaseActionBuildingVisitor.struct` checks `idToConstant`
   * before checking the file partner schema, so leaving `_partition` in `constants` would emit
   * `FetchConstant` using only one representative file's value instead of passing through the
   * per-file column appended by the base Parquet reader.
   *
   * @param constants Per-file map from Iceberg field ID to Spark-internal constant value.
   * @return A copy of `constants` with active pushed field IDs removed, or `constants` unchanged
   *         if no pushed field is active for this file.
   * @throws java.lang.NullPointerException if `constants` is `null` and this projection is
   *                                        non-empty.
   */
  def postProcessorConstants(constants: JMap[Integer, _]): JMap[Integer, _] = {
    val active = activeFieldIds(constants)
    if (active.isEmpty) {
      constants
    } else {
      val remaining = new java.util.HashMap[Integer, Any](constants)
      active.foreach(id => remaining.remove(id))
      remaining
    }
  }
}

object IcebergPartitionProjection {
  /** No-op projection that pushes no fields into `partitionSchema`. */
  val empty: IcebergPartitionProjection =
    new IcebergPartitionProjection(Seq.empty, new StructType())

  /**
   * Creates an [[IcebergPartitionProjection]] for all required top-level fields in
   * `expectedSchema` that can be supplied from Iceberg's per-file partition or metadata constants
   * across all partition spec versions of `table`.
   *
   * @param expectedSchema Iceberg schema expected by the scan.
   * @param table          Iceberg table providing all partition spec versions (`table.specs()`).
   * @return [[empty]] if no required top-level field can be supplied from partition constants;
   *         otherwise a projection covering all matching fields in `expectedSchema` order.
   * @throws java.lang.NullPointerException if `expectedSchema` or `table` is `null`.
   */
  def create(
      expectedSchema: Schema,
      table: Table): IcebergPartitionProjection = {
    create(expectedSchema, table.specs().values().asScala)
  }

  /**
   * Creates an [[IcebergPartitionProjection]] for all required top-level fields in
   * `expectedSchema` that can be supplied from Iceberg's per-file partition or metadata constants:
   *  - Top-level columns whose field ID is in `PartitionSpec.identitySourceIds()` of any spec in
   *    `partitionSpecs` (files whose spec omits that field receive `null` in the partition slot
   *    and resolve the column from Parquet).
   *  - `MetadataColumns.SPEC_ID` (`_spec_id`), which is constant per file.
   *  - `MetadataColumns.PARTITION_COLUMN_ID` (`_partition`) whenever its struct type is non-empty
   *    (Parquet cannot represent an empty struct). Iceberg's `SparkScanBuilder` already populates
   *    `_partition` in `expectedSchema` with the combined `Partitioning.partitionType(table)`
   *    struct and reassigned non-colliding child field IDs.
   *
   * Row-lineage metadata columns (`_row_id`, `_last_updated_sequence_number`) are computed per row
   * and remain in [[GpuParquetReaderPostProcessor]].
   *
   * @param expectedSchema Iceberg schema expected by the scan.
   * @param partitionSpecs All partition spec versions applicable to the table.
   * @return [[empty]] if no required top-level field can be supplied from partition constants;
   *         otherwise a projection covering all matching fields in `expectedSchema` order.
   * @throws java.lang.NullPointerException if `expectedSchema` or `partitionSpecs` is `null`.
   */
  def create(
      expectedSchema: Schema,
      partitionSpecs: Iterable[PartitionSpec]): IcebergPartitionProjection = {
    val identitySourceIds: Set[Int] =
      partitionSpecs.iterator.flatMap(_.identitySourceIds().asScala).map(_.intValue()).toSet
    val fields = expectedSchema.columns().asScala.filter { field =>
      val id = field.fieldId()
      id == MetadataColumns.SPEC_ID.fieldId() ||
        identitySourceIds.contains(id) ||
        (id == MetadataColumns.PARTITION_COLUMN_ID &&
          field.`type`().isStructType && !field.`type`().asStructType().fields().isEmpty)
    }.toSeq
    if (fields.isEmpty) {
      empty
    } else {
      val partitionSchema = SparkSchemaUtil.convert(new Schema(fields.map(_.asOptional()).asJava))
      new IcebergPartitionProjection(fields, partitionSchema)
    }
  }
}

object GpuIcebergParquetReader {
  /**
   * Prepare the file read schema for Spark's Parquet schema converter. Projection may retain
   * unrequested helper fields to preserve the validity and cardinality of requested containers,
   * including fields needed by deletion-vector reads. Only the helpers' definition and repetition
   * levels are used; their values are not part of the requested output. Decode them by physical
   * type so unsupported logical annotations do not prevent reading an otherwise supported query.
   * Fields in the original required schema retain their logical types.
   */
  private[iceberg] def physicalHelperSchema(
      readSchema: ShadedMessageType,
      requiredSchema: Schema): ShadedMessageType = {
    val visitor = new PhysicalHelperVisitor(readSchema, requiredSchema)
    new ShadedMessageType(readSchema.getName,
      PhysicalParquetSchemaVisitor.visitFields(readSchema, visitor).asJava)
  }

  /**
   * Rewrites unrequested physical fields while preserving requested fields and the Parquet
   * LIST/MAP wrappers needed to interpret their structure. Removes unsupported logical annotations
   * from helper leaves and opaque helper groups, and assigns unused IDs to unmapped helper fields
   * so they cannot be mistaken for requested Iceberg fields during schema conversion.
   */
  private class PhysicalHelperVisitor(readSchema: ShadedMessageType, requiredSchema: Schema)
      extends PhysicalParquetSchemaVisitor[ShadedType] {
    private val usedIds = mutable.HashSet.empty[Int]
    usedIds ++= requiredSchema.idToName().keySet().asScala.map(_.toInt)
    usedIds ++= PhysicalParquetSchemaVisitor.fieldIds(readSchema)
    private var nextHelperId = 1

    override def primitive(primitive: ShadedPrimitiveType): ShadedType = {
      if (primitive.getId != null &&
          requiredSchema.findField(primitive.getId.intValue()) != null) {
        primitive
      } else {
        // An unprojected UUID, TIME or nanosecond timestamp can carry a parent's validity,
        // although Spark's Parquet schema converter cannot decode its logical type.
        val builder = ShadedTypes.primitive(primitive.getPrimitiveTypeName, primitive.getRepetition)
          .length(primitive.getTypeLength)
        Option(primitive.getId).foreach(id => builder.id(id.intValue()))
        builder.named(primitive.getName)
      }
    }

    override def group(group: ShadedGroupType, children: Seq[ShadedType]): ShadedType = {
      val annotation = group.getLogicalTypeAnnotation
      val isCollection = annotation.isInstanceOf[ListLogicalTypeAnnotation] ||
        annotation.isInstanceOf[MapLogicalTypeAnnotation] ||
        annotation.isInstanceOf[MapKeyValueTypeAnnotation]
      if (annotation != null && !isCollection &&
          (group.getId == null || requiredSchema.findField(group.getId.intValue()) == null)) {
        // Opaque logical groups such as VARIANT are only needed for their validity here.
        // Decode their retained children as an ordinary struct. Collection annotations must
        // remain intact to preserve the physical LIST/MAP structure.
        val builder = ShadedTypes.buildGroup(group.getRepetition)
        children.foreach(child => builder.addField(child))
        Option(group.getId).foreach(id => builder.id(id.intValue()))
        builder.named(group.getName)
      } else {
        group.withNewFields(children.asJava)
      }
    }

    override def field(
        field: ShadedType, parent: ShadedGroupType, physical: ShadedType): ShadedType = {
      val annotation = parent.getLogicalTypeAnnotation
      val isWrapper = annotation.isInstanceOf[MapLogicalTypeAnnotation] ||
        (annotation.isInstanceOf[ListLogicalTypeAnnotation] &&
          !(ParquetSchemaUtil.determineListElementType(parent) eq parent.getType(0)))
      if (physical.getId == null && !isWrapper) {
        // convert() invents IDs starting at 1000 for unmapped fields. Such an ID can bind a
        // helper to a real projected field, replacing its initial default with unrelated data.
        while (usedIds.contains(nextHelperId)) {
          nextHelperId += 1
        }
        val helperId = nextHelperId
        usedIds += helperId
        physical.withId(helperId)
      } else {
        physical
      }
    }
  }

  /**
   * Validate Variant leaves with the Raw Parquet predicate and normalize their child order.
   * Field IDs, including those from name mapping, have already been assigned. Run before
   * Iceberg pruning so even a primitive stored in a Variant field gets an actionable error.
   * This transforms only in-memory schema objects and performs no additional file I/O.
   */
  private def normalizeVariantLayout(physical: ShadedType, expected: Type): ShadedType = {
    if (expected.isStructType && !physical.isPrimitive) {
      val fields = physical.asGroupType().getFields.asScala.map { field =>
        Option(field.getId).flatMap { id =>
          Option(expected.asStructType().field(id.intValue()))
        }.map { required => normalizeVariantLayout(field, required.`type`()) }.getOrElse(field)
      }
      physical.asGroupType().withNewFields(fields.asJava)
    } else if (expected.isListType && !physical.isPrimitive) {
      val group = physical.asGroupType()
      val repeated = group.getType(0)
      val element = ParquetSchemaUtil.determineListElementType(group)
      val normalized = normalizeVariantLayout(element, expected.asListType().elementType())
      // Preserve both legacy LIST encodings and the standard three-level wrapper.
      val child = if (repeated eq element) {
        normalized
      } else {
        repeated.asGroupType().withNewFields(normalized)
      }
      group.withNewFields(child)
    } else if (expected.isMapType && !physical.isPrimitive) {
      val group = physical.asGroupType()
      val keyValue = group.getType(0).asGroupType()
      group.withNewFields(keyValue.withNewFields(
        normalizeVariantLayout(keyValue.getType(0), expected.asMapType().keyType()),
        normalizeVariantLayout(keyValue.getType(1), expected.asMapType().valueType())))
    } else if (!expected.isNestedType &&
        GpuColumnVector.isVariantType(SparkSchemaUtil.convert(expected))) {
      val unshaded = ShimUtils.getParquetUnshader().unshade(physical)
      if (!ParquetSchemaUtils.isVariantPhysicalType(unshaded)) {
        throw new UnsupportedOperationException(
          s"GPU Iceberg reader does not support shredded or incompatible Variant input " +
            s"(column: ${physical.getName}). Expected exactly two REQUIRED BINARY fields " +
            "named value and metadata. Set spark.cudf.sql.format.iceberg.read.enabled=false " +
            "and rerun the query to read Variant with the CPU reader.")
      }
      val group = physical.asGroupType()
      group.withNewFields(group.getType("value"), group.getType("metadata"))
    } else {
      physical
    }
  }
}

trait GpuIcebergParquetReader extends Iterator[ColumnarBatch] with AutoCloseable with Logging {
  def conf: GpuIcebergParquetReaderConf

  def projectSchema(fileSchema: ShadedMessageType, requiredSchema: Schema):
  (ShadedMessageType, ShadedMessageType) = {
    val (typeWithIds, fileReadSchema) =
      GpuParquetIO.projectAndPruneSchema(fileSchema, requiredSchema, conf.nameMapping, schema => {
        val normalized = GpuIcebergParquetReader.normalizeVariantLayout(
            schema, requiredSchema.asStruct()).asGroupType()
        new ShadedMessageType(schema.getName, normalized.getFields)
      })

    logDebug(s"Doing project schema, parquet file schema:\n$fileSchema " +
      s"\niceberg required schema:\n$requiredSchema " +
      s"\nfile reade schema:\n$fileReadSchema")
    (typeWithIds, fileReadSchema)
  }

  def filterRowGroups(reader: GpuParquetFileReader,
      requiredSchema: Schema,
      typeWithIds: ShadedMessageType,
      filter: Option[Expression])
  : Seq[(ShadedBlockMetaData, Int)] = {
    val blocks = reader.getRowGroups.asScala
      .zipWithIndex

    filter.map { f =>
      val rowGroupFilter = new GpuRowGroupFilterBuilder()
        .reader(reader)
        .requiredSchema(requiredSchema)
        .fileSchema(typeWithIds)
        .filter(f)
        .caseSensitive(conf.caseSensitive)
        .metrics(conf.metrics)
        .recordTimeMetric((name: String, value: java.lang.Long) => addTimeByMetric(name, value))
        .dictionaryReadSizes(conf.dictionaryHeaderReadBytes, conf.dictionaryMaxInitialReadBytes,
          conf.dictionaryMaxPageBytes)
        .build()
      withResource(rowGroupFilter) { rgFilter =>
        blocks.filter { case (block, _) => rgFilter.shouldRead(block) }
      }
    }.getOrElse(blocks)
      .toSeq
  }

  protected def addTimeByMetric(metricName: String, value: Long): Unit = {
    conf.metrics.getOrElse(metricName, NoopMetric) += value
  }

  def clipBlocksToSchema(fileReadSchema: MessageType,
      blocks: Seq[ShadedBlockMetaData]): Seq[BlockMetaData] = {
    val unshader = ShimUtils.getParquetUnshader()
    GpuParquetUtils.clipBlocksToSchema(fileReadSchema,
      blocks.map(unshader.unshade).asJava)
  }

  /**
   * Reads a file's Parquet footer, projects its physical schema, filters row groups using the
   * file's Iceberg filter, and computes file-global starting row indices when row positions or
   * deletion vectors are required.
   *
   * @param file                     Iceberg Parquet file (with optional split range and filter).
   * @param requiredSchema           Full Iceberg schema required for row-group filtering and
   *                                 row-position/lineage detection.
   * @param hasDeletionVector        Whether a deletion vector is applied to this file; forces a
   *                                 physical carrier column on metadata-only reads and computes
   *                                 file-global row indices.
   * @param parquetRequiredSchemaOpt Optional reduced Iceberg schema to project physically from
   *                                 Parquet (for example, after dropping fields supplied via
   *                                 `partitionSchema`); defaults to `requiredSchema`.
   * @return A pair `(ParquetFileInfoWithBlockMeta, ShadedMessageType)` containing the clipped
   *         block metadata for the base Parquet reader and the shaded Parquet file read schema
   *         for [[GpuParquetReaderPostProcessor]].
   * @throws java.lang.IllegalStateException if a filtered row group's offset cannot be matched in
   *                                         the full Parquet footer while computing file-global
   *                                         row indices for a split file.
   * @throws java.io.IOException             if opening or reading the Parquet footer or filter
   *                                         metadata fails.
   */
  def filterParquetBlocks(file: IcebergPartitionedFile,
      requiredSchema: Schema,
      hasDeletionVector: Boolean = false,
      parquetRequiredSchemaOpt: Option[Schema] = None)
  : (ParquetFileInfoWithBlockMeta, ShadedMessageType) = {
    withResource(file.newReader(conf.metrics)) { reader =>
      val fileSchema = reader.getFileMetaData.getSchema
      val parquetRequiredSchema = parquetRequiredSchemaOpt.getOrElse(requiredSchema)
      val needsRowPosition = {
        requiredSchema.findField(MetadataColumns.ROW_POSITION.fieldId()) != null ||
          requiredSchema.findField(ShimUtils.rowIdFieldId()) != null
      }
      val initialProjection = projectSchema(fileSchema, parquetRequiredSchema)
      val (typeWithIds, projectedSchema) =
        // cuDF's deletion-vector Parquet path needs at least one physical data column. Force one
        // into metadata-only and count projections so native row-index filtering can determine
        // the surviving row count; the post-processor drops it from the requested output.
        if (hasDeletionVector && initialProjection._2.getFieldCount == 0 &&
            fileSchema.getFieldCount > 0) {
          // The carrier is not a requested Iceberg value. Project its physical leaves directly
          // so an unrequested shredded Variant does not require validation or reconstruction.
          (initialProjection._1, GpuParquetIO.projectRowCountSchema(initialProjection._1))
        } else {
          initialProjection
        }
      // Use the Parquet required schema so deletion-vector helpers are also decoded physically.
      val fileReadSchema =
        GpuIcebergParquetReader.physicalHelperSchema(projectedSchema, parquetRequiredSchema)
      val filteredBlocks = filterRowGroups(
        reader, requiredSchema, typeWithIds, file.filter)
      val blockFirstRowIndices: Seq[Long] = if (needsRowPosition || hasDeletionVector) {
        // `_pos` and inherited `_row_id` are file-global. When file.split is set the reader is
        // opened with
        // ParquetReadOptions.withRange, which makes the footer expose only the row groups
        // that intersect the range, so the ranged reader's own footer is not usable for
        // file-global accounting. Open a second reader without the range to enumerate every
        // row group and map its absolute byte offset to its file-global first-row index.
        // getStartingPos is stable across filtering, so it remains a valid key when looking
        // up the ranged reader's filtered blocks.
        val firstRowIndexByStartingPos =
          scala.collection.mutable.HashMap.empty[Long, Long]
        def populateFromAllBlocks(allBlocks: java.util.List[ShadedBlockMetaData]): Unit = {
          var accumulatedRowCount = 0L
          var i = 0
          while (i < allBlocks.size()) {
            val b = allBlocks.get(i)
            firstRowIndexByStartingPos(b.getStartingPos) = accumulatedRowCount
            accumulatedRowCount += b.getRowCount
            i += 1
          }
        }
        if (file.split.isDefined) {
          withResource(file.copy(split = None).newReader(conf.metrics)) { fullReader =>
            populateFromAllBlocks(fullReader.getFooter.getBlocks)
          }
        } else {
          populateFromAllBlocks(reader.getFooter.getBlocks)
        }
        filteredBlocks.map { case (block, _) =>
          firstRowIndexByStartingPos.getOrElse(block.getStartingPos,
            throw new IllegalStateException(
              s"Row group at offset ${block.getStartingPos} in ${file.path} was not found " +
                s"in the full Parquet footer; the footer or reader state may be inconsistent."))
        }
      } else {
        // No row-position-dependent projection or positional deletes — the values are not used,
        // so skip the extra full-file reader open and emit per-task running counts.
        var acc = 0L
        filteredBlocks.map { case (block, _) =>
          val start = acc
          acc += block.getRowCount
          start
        }
      }
      val sqlConf = SQLConf.get
      val unshadedFileReadSchema = ShimUtils.getParquetUnshader().unshade(fileReadSchema)
      val partReaderSparkSchema = new ParquetToSparkSchemaConverter(
        sqlConf.isParquetBinaryAsString,
        sqlConf.isParquetINT96AsTimestamp,
        conf.caseSensitive,
        sqlConf.parquetInferTimestampNTZEnabled,
        sqlConf.legacyParquetNanosAsLong
      ).convert(unshadedFileReadSchema)
      // Iceberg's Variant schema follows the Parquet spec's metadata/value child order. Spark's
      // physical Variant column uses value/metadata, so apply the same normalization as the
      // standard GPU Parquet reader after Iceberg has finished field-ID projection.
      // These Spark names came from this physical schema; session name resolution must not
      // conflate distinct physical names that Iceberg has already resolved by field ID.
      val gpuFileReadSchema = ParquetSchemaUtils.clipParquetSchema(
        unshadedFileReadSchema,
        partReaderSparkSchema,
        caseSensitive = true,
        useFieldId = false)
      val blocks = clipBlocksToSchema(gpuFileReadSchema, filteredBlocks.map(_._1))
      blocks.zip(blockFirstRowIndices).foreach { case (block, firstRowIndex) =>
        GpuParquetUtilsShims.setRowIndexOffset(block, firstRowIndex)
      }

      val parquetFileInfo = ParquetFileInfoWithBlockMeta(file.path,
        blocks,
        InternalRow.empty, // Iceberg handles partition values but itself
        gpuFileReadSchema,
        partReaderSparkSchema,
        DateTimeRebaseCorrected,
        DateTimeRebaseCorrected,
        hasInt96Timestamps = true,
        blockFirstRowIndices,
      )

      val postProcessorReadSchema = if (hasDeletionVector) {
        GpuIcebergParquetReaderUtils.withNativeRowIndex(fileReadSchema)
      } else {
        fileReadSchema
      }
      (parquetFileInfo, postProcessorReadSchema)
    }
  }
}
