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

import java.io.{IOException, UncheckedIOException}
import java.net.URI
import java.nio.ByteBuffer
import java.time.{Instant, LocalDate, OffsetDateTime}
import java.util.{Map => JMap, Objects}

import scala.collection.JavaConverters._
import scala.collection.mutable

import com.nvidia.spark.rapids.{CombineConf, DateTimeRebaseCorrected, GpuColumnVector, GpuMetric,
  GpuScalar, LocalGpuMetric, NoopMetric, ThreadPoolConfBuilder}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuMetric.{ICEBERG_BLOOM_FILTER_TIME, ICEBERG_BLOOM_LOAD_TIME,
  ICEBERG_DICT_FILTER_TIME}
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.iceberg.ShimUtils
import com.nvidia.spark.rapids.parquet.{GpuParquetUtils, ParquetFileInfoWithBlockMeta,
  ParquetSchemaUtils}
import com.nvidia.spark.rapids.shims.PartitionedFileUtilsShim
import com.nvidia.spark.rapids.shims.parquet.GpuParquetUtilsShims
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.iceberg.{MetadataColumns, Schema}
import org.apache.iceberg.expressions.Expression
import org.apache.iceberg.mapping.NameMapping
import org.apache.iceberg.parquet._
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader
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
import org.apache.spark.sql.types.{BinaryType, DataType, DateType, Decimal, DecimalType, DoubleType, IntegerType, LongType, ShortType, StringType, StructField, StructType, TimestampType}
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.unsafe.types.UTF8String

case class IcebergPartitionedFile(
    file: IcebergInputFile,
    split: Option[(Long, Long)] = None,
    filter: Option[Expression] = None) {

  lazy val urlEncodedPath: String = new Path(file.getDelegate.location()).toUri.toString
  lazy val path: Path = new Path(new URI(urlEncodedPath))

  def parquetReadOptions: ParquetReadOptions = {
    GpuIcebergParquetReaderUtils.buildReaderOptions(file.getDelegate, split)
  }

  def newReader(metrics: Map[String, GpuMetric] = Map.empty): ParquetFileReader = {
    try {
      GpuParquetIO.openReader(file, path, parquetReadOptions, metrics)
    } catch {
      case e: IOException =>
        throw new UncheckedIOException(s"Failed to newInputFile Parquet file: " +
          s"${file.getDelegate.location()}", e)
    }
  }

  def sparkPartitionedFile: PartitionedFile = sparkPartitionedFile(InternalRow.empty)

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
)

/**
 * Projects required top-level identity-partition spec columns into the base Parquet reader's
 * `partitionSchema` so files from different partitions can combine into a single GPU decode.
 * Metadata columns (such as `_spec_id` and `_partition`), lineage columns, and nested struct
 * fields remain in `GpuParquetReaderPostProcessor`.
 */
private[iceberg] final class IcebergPartitionProjection private (
    val fields: Seq[Types.NestedField],
    val partitionSchema: StructType) {

  def isEmpty: Boolean = fields.isEmpty

  def partitionValues(constants: JMap[Integer, _]): InternalRow = {
    if (fields.isEmpty) {
      InternalRow.empty
    } else {
      val values = new Array[Any](fields.length)
      var i = 0
      while (i < fields.length) {
        val fieldId = fields(i).fieldId()
        values(i) = if (constants.containsKey(fieldId)) {
          IcebergPartitionProjection.coerceValue(
            constants.get(fieldId), partitionSchema(i).dataType)
        } else {
          null
        }
        i += 1
      }
      new GenericInternalRow(values)
    }
  }

  def parquetRequiredSchema(requiredSchema: Schema, constants: JMap[Integer, _]): Schema = {
    if (fields.isEmpty) {
      requiredSchema
    } else {
      val activeIds = fields.iterator.map(_.fieldId()).filter(constants.containsKey(_)).toSet
      if (activeIds.isEmpty) {
        requiredSchema
      } else {
        new Schema(requiredSchema.asStruct().fields().asScala
          .filterNot(f => activeIds.contains(f.fieldId()))
          .asJava)
      }
    }
  }

  def appendedFieldsForPostProcessor(constants: JMap[Integer, _]): Seq[Option[Types.NestedField]] =
    fields.map { field =>
      if (constants.containsKey(field.fieldId())) Some(field) else None
    }
}

private[iceberg] object IcebergPartitionProjection {
  val empty: IcebergPartitionProjection =
    new IcebergPartitionProjection(Seq.empty, new StructType())

  private def isIdentityPartitionCandidate(field: Types.NestedField): Boolean = {
    val id = field.fieldId()
    field.`type`().isPrimitiveType &&
      !MetadataColumns.isMetadataColumn(id) &&
      id != ShimUtils.rowIdFieldId() &&
      id != ShimUtils.lastUpdatedSequenceNumberFieldId()
  }

  def create(
      expectedSchema: Schema,
      files: Seq[IcebergPartitionedFile],
      fileConstants: Map[IcebergPartitionedFile, JMap[Integer, _]],
      enabled: Boolean): IcebergPartitionProjection = {
    if (!enabled || files.isEmpty) {
      empty
    } else {
      val projectedFields = expectedSchema.asStruct().fields().asScala.filter { field =>
        isIdentityPartitionCandidate(field) &&
          files.exists(f => fileConstants(f).containsKey(field.fieldId()))
      }.toSeq
      if (projectedFields.isEmpty) {
        empty
      } else {
        val sparkFields = projectedFields.map { field =>
          StructField(field.name(), SparkSchemaUtil.convert(field.`type`()), nullable = true)
        }
        new IcebergPartitionProjection(projectedFields, StructType(sparkFields))
      }
    }
  }

  private def coerceValue(value: Any, sparkType: DataType): Any = {
    if (value == null) {
      null
    } else {
      sparkType match {
        case LongType => value match {
          case l: java.lang.Long => l
          case i: java.lang.Integer => Long.box(i.longValue())
          case s: java.lang.Short => Long.box(s.longValue())
          case b: java.lang.Byte => Long.box(b.longValue())
          case other => other
        }
        case IntegerType => value match {
          case i: java.lang.Integer => i
          case s: java.lang.Short => Int.box(s.intValue())
          case b: java.lang.Byte => Int.box(b.intValue())
          case other => other
        }
        case ShortType => value match {
          case s: java.lang.Short => s
          case b: java.lang.Byte => Short.box(b.shortValue())
          case other => other
        }
        case DoubleType => value match {
          case d: java.lang.Double => d
          case f: java.lang.Float => Double.box(f.doubleValue())
          case other => other
        }
        case DateType => value match {
          case i: java.lang.Integer => i
          case ld: LocalDate => Int.box(ld.toEpochDay.toInt)
          case other => other
        }
        case TimestampType => value match {
          case l: java.lang.Long => l
          case odt: OffsetDateTime =>
            val inst = odt.toInstant
            Long.box(Math.addExact(Math.multiplyExact(inst.getEpochSecond, 1000000L),
              inst.getNano / 1000L))
          case inst: Instant =>
            Long.box(Math.addExact(Math.multiplyExact(inst.getEpochSecond, 1000000L),
              inst.getNano / 1000L))
          case other => other
        }
        case StringType => value match {
          case u: UTF8String => u
          case s: CharSequence => UTF8String.fromString(s.toString)
          case other => other
        }
        case dt: DecimalType =>
          val dec = value match {
            case d: Decimal => d
            case jbd: java.math.BigDecimal => Decimal(jbd)
            case bd: BigDecimal => Decimal(bd)
            case i: java.lang.Integer => Decimal(i.intValue())
            case l: java.lang.Long => Decimal(l.longValue())
            case other =>
              throw new IllegalArgumentException(
                s"Unsupported decimal partition value: ${other.getClass.getName}")
          }
          GpuScalar.normalizeDecimal(dec, dt)
        case BinaryType => value match {
          case bytes: Array[Byte] => bytes
          case buf: ByteBuffer =>
            val copy = new Array[Byte](buf.remaining())
            buf.duplicate().get(copy)
            copy
          case other => other
        }
        case _ => value
      }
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

  def filterRowGroups(reader: ParquetFileReader,
      inputFile: IcebergInputFile,
      requiredSchema: Schema,
      typeWithIds: ShadedMessageType,
      filter: Option[Expression])
  : Seq[(ShadedBlockMetaData, Int)] = {
    val blocks = reader.getRowGroups.asScala
      .zipWithIndex

    filter.map { f =>
      val needRecordDictFilterTimer =
        conf.metrics.get(ICEBERG_DICT_FILTER_TIME).exists(GpuMetric.isTimeMetric)
      val needRecordBloomFilterTimer =
        conf.metrics.get(ICEBERG_BLOOM_FILTER_TIME).exists(GpuMetric.isTimeMetric)
      val needRecordBloomLoadTimer =
        conf.metrics.get(ICEBERG_BLOOM_LOAD_TIME).exists(GpuMetric.isTimeMetric)
      // GpuMetric.ns has mutable timer state, so each file needs its own timer.
      val localDictFilterTime = if (needRecordDictFilterTimer) new LocalGpuMetric else NoopMetric
      val localBloomFilterTime = if (needRecordBloomFilterTimer) new LocalGpuMetric else NoopMetric
      val localBloomLoadTime = if (needRecordBloomLoadTimer) new LocalGpuMetric else NoopMetric
      try {
        val shouldRead = ShimUtils.rowGroupFilter(
          reader, inputFile, requiredSchema, typeWithIds, f,
          conf.caseSensitive, localDictFilterTime, localBloomFilterTime, localBloomLoadTime)
        blocks.filter { case (_, index) => shouldRead.test(index) }
      } finally {
        if (needRecordDictFilterTimer) {
          addTimeByMetric(ICEBERG_DICT_FILTER_TIME, localDictFilterTime.value)
        }
        if (needRecordBloomFilterTimer) {
          addTimeByMetric(ICEBERG_BLOOM_FILTER_TIME, localBloomFilterTime.value)
        }
        if (needRecordBloomLoadTimer) {
          addTimeByMetric(ICEBERG_BLOOM_LOAD_TIME, localBloomLoadTime.value)
        }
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

  def filterParquetBlocks(file: IcebergPartitionedFile,
      requiredSchema: Schema,
      hasDeletionVector: Boolean = false,
      parquetRequiredSchemaOpt: Option[Schema] = None,
      partitionValues: InternalRow = InternalRow.empty)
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
        reader, file.file, requiredSchema, typeWithIds, file.filter)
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
        partitionValues,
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
