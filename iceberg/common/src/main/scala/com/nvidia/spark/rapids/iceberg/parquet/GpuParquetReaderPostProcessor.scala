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

import java.util.{Arrays, List => JList, Map => JMap, Objects, Optional}

import scala.collection.JavaConverters._
import scala.collection.mutable.Stack

import ai.rapids.cudf.{BinaryOp, ColumnVector => CudfColumnVector, ColumnView, DType}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.CastOptions
import com.nvidia.spark.rapids.GpuCast
import com.nvidia.spark.rapids.GpuColumnVector
import com.nvidia.spark.rapids.GpuMetric.GPU_OUTPUT_BATCH_BYTES
import com.nvidia.spark.rapids.GpuScalar
import com.nvidia.spark.rapids.NoopMetric
import com.nvidia.spark.rapids.RapidsPluginImplicits.{AutoCloseableColumn, AutoCloseableProducingSeq}
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetryNoSplit
import com.nvidia.spark.rapids.SpillableColumnarBatch
import com.nvidia.spark.rapids.SpillPriorities.ACTIVE_ON_DECK_PRIORITY
import com.nvidia.spark.rapids.iceberg.ShimUtils
import com.nvidia.spark.rapids.jni.RangeSequence
import com.nvidia.spark.rapids.parquet.ParquetFileInfoWithBlockMeta
import org.apache.iceberg.{MetadataColumns, Schema}
import org.apache.iceberg.parquet.ParquetSchemaUtil
import org.apache.iceberg.schema.SchemaWithPartnerVisitor
import org.apache.iceberg.shaded.org.apache.parquet.schema.{MessageType => ShadedMessageType}
import org.apache.iceberg.spark.SparkSchemaUtil
import org.apache.iceberg.types.{Type, Types}

import org.apache.spark.sql.rapids.GpuTaskMetrics
import org.apache.spark.sql.types.{DataType, LongType, StringType}
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector}

/**
 * Pre-computed action tree for processing columnar batches.
 * Built once at construction time by comparing expected schema with file schema.
 */
private[iceberg] sealed trait ColumnAction {
  def execute(ctx: ColumnActionContext): CudfColumnVector

  /**
   * Display this action as a tree structure for debugging and testing.
   * @param indent The indentation level (number of spaces).
   * @return A string representation of the action tree.
   */
  def display(indent: Int = 0): String
}

/**
 * Context for executing column actions.
 *
 * @param processor The processor instance for accessing metadata, constants, and numRows.
 * @param column    The current column to operate on (None for constant/null actions).
 * @param numRows   Row count to use for actions that need to generate a column. Nested contexts
 *                  inherit this from their parent when a child column is missing.
 */
private[iceberg] class ColumnActionContext(
    val processor: GpuParquetReaderPostProcessor,
    val column: Option[CudfColumnVector],
    val numRows: Int
) {
  private def checkedRowCountToInt(rowCount: Long): Int = {
    if (rowCount > Int.MaxValue || rowCount < Int.MinValue) {
      throw new IllegalStateException(
        s"Row count $rowCount exceeds the supported Int range")
    }
    rowCount.toInt
  }

  def requireColumn(actionName: String): CudfColumnVector = {
    column.getOrElse(throw new IllegalStateException(s"$actionName requires an input column"))
  }

  def withColumn(col: CudfColumnVector): ColumnActionContext = {
    new ColumnActionContext(processor, Some(col), checkedRowCountToInt(col.getRowCount))
  }

  def withoutColumn(numRows: Int): ColumnActionContext = {
    new ColumnActionContext(processor, None, numRows)
  }
}

/** Pass through column directly (schemas match exactly). */
private[iceberg] case object PassThrough extends ColumnAction {
  override def execute(ctx: ColumnActionContext): CudfColumnVector = {
    ctx.requireColumn("PassThrough").incRefCount()
  }

  override def display(indent: Int): String = {
    " " * indent + "PassThrough"
  }
}

/** Upcast column to target type. */
private[iceberg] case class UpCast(
    fromType: DataType,
    toType: DataType
) extends ColumnAction {
  override def execute(ctx: ColumnActionContext): CudfColumnVector = {
    val col = ctx.requireColumn("UpCast")
    GpuCast.doCast(col, fromType, toType, CastOptions.DEFAULT_CAST_OPTIONS)
  }

  override def display(indent: Int): String = {
    " " * indent + s"UpCast(${fromType.simpleString} -> ${toType.simpleString})"
  }
}

/** Fetch constant value from idToConstant map. */
private[iceberg] case class FetchConstant(
    fieldId: Int,
    sparkType: DataType
) extends ColumnAction {
  override def execute(ctx: ColumnActionContext): CudfColumnVector = {
    val value = ctx.processor.idToConstant.get(fieldId)
    withResource(GpuScalar.from(value, sparkType)) { scalar =>
      CudfColumnVector.fromScalar(scalar, ctx.numRows)
    }
  }

  override def display(indent: Int): String = {
    " " * indent + s"FetchConstant(fieldId=$fieldId, ${sparkType.simpleString})"
  }
}

/** Fill a field missing from an old data file with its Iceberg initial default. */
private[iceberg] case class FillDefault(
    fieldId: Int,
    value: Any,
    sparkType: DataType
) extends ColumnAction {
  override def execute(ctx: ColumnActionContext): CudfColumnVector = {
    withResource(GpuScalar.from(value, sparkType)) { scalar =>
      CudfColumnVector.fromScalar(scalar, ctx.numRows)
    }
  }

  override def display(indent: Int): String = {
    " " * indent + s"FillDefault(fieldId=$fieldId, ${sparkType.simpleString})"
  }
}

/** Fill with null values for missing optional column. */
private[iceberg] case class FillNull(sparkType: DataType) extends ColumnAction {
  override def execute(ctx: ColumnActionContext): CudfColumnVector = {
    GpuColumnVector.columnVectorFromNull(ctx.numRows, sparkType)
  }

  override def display(indent: Int): String = {
    " " * indent + s"FillNull(${sparkType.simpleString})"
  }
}

/** Fetch FILE_PATH metadata column. */
private[iceberg] case object FetchFilePath extends ColumnAction {
  override def execute(ctx: ColumnActionContext): CudfColumnVector = {
    withResource(GpuScalar.from(ctx.processor.filePath, StringType)) { scalar =>
      CudfColumnVector.fromScalar(scalar, ctx.numRows)
    }
  }

  override def display(indent: Int): String = {
    " " * indent + "FetchFilePath"
  }
}

/** Fetch ROW_POSITION metadata column. */
private[iceberg] case object FetchRowPosition extends ColumnAction {
  override def execute(ctx: ColumnActionContext): CudfColumnVector = {
    ctx.processor.getRowPositions(ctx.numRows)
  }

  override def display(indent: Int): String = {
    " " * indent + "FetchRowPosition"
  }
}

/** Materialize or inherit Iceberg's `_row_id` metadata column. */
private[iceberg] case object InheritRowId extends ColumnAction {
  override def execute(ctx: ColumnActionContext): CudfColumnVector = {
    val fieldId = ShimUtils.rowIdFieldId()
    val firstRowId = Option(ctx.processor.idToConstant.get(fieldId)).map {
      case number: Number => number.longValue()
      case value => throw new IllegalStateException(
        s"Expected a Long first_row_id for field $fieldId, but found ${value.getClass.getName}")
    }

    firstRowId match {
      case None => GpuColumnVector.columnVectorFromNull(ctx.numRows, LongType)
      case Some(base) =>
        ctx.column match {
          case Some(col) if col.getNullCount == 0 =>
            // Unlike InheritLastUpdatedSequenceNumber, still advance file-global row offsets for
            // later batches with nulls and preserve overflow and shared-`_pos` semantics.
            ctx.processor.advanceRowIdPositions(ctx.numRows, base)
            col.incRefCount()
          case Some(col) if col.getNullCount == col.getRowCount =>
            ctx.processor.getInheritedRowIds(ctx.numRows, base)
          case Some(col) =>
            withResource(ctx.processor.getInheritedRowIds(ctx.numRows, base)) { inherited =>
              col.replaceNulls(inherited)
            }
          case None =>
            ctx.processor.getInheritedRowIds(ctx.numRows, base)
        }
    }
  }

  override def display(indent: Int): String = " " * indent + "InheritRowId"
}

/** Fill null lineage sequence numbers from the data file's sequence number. */
private[iceberg] case class InheritLastUpdatedSequenceNumber(fieldId: Int) extends ColumnAction {
  override def execute(ctx: ColumnActionContext): CudfColumnVector = {
    val firstRowId = ctx.processor.idToConstant.get(ShimUtils.rowIdFieldId())
    val value = ctx.processor.idToConstant.get(fieldId)
    if (firstRowId == null || value == null) {
      GpuColumnVector.columnVectorFromNull(ctx.numRows, LongType)
    } else {
      ctx.column match {
        case Some(col) if col.getNullCount == 0 => col.incRefCount()
        case _ => withResource(GpuScalar.from(value, LongType)) { scalar =>
          ctx.column match {
            case Some(col) => col.replaceNulls(scalar)
            case None => CudfColumnVector.fromScalar(scalar, ctx.numRows)
          }
        }
      }
    }
  }

  override def display(indent: Int): String =
    " " * indent + s"InheritLastUpdatedSequenceNumber(fieldId=$fieldId)"
}

/** Process list column, applying action to elements if needed. */
private[iceberg] case class ProcessList(
    elementAction: ColumnAction
) extends ColumnAction {
  override def execute(ctx: ColumnActionContext): CudfColumnVector = {
    val col = ctx.requireColumn("ProcessList")
    if (elementAction == PassThrough) {
      col.incRefCount()
    } else {
      val elementCol = withResource(col.getChildColumnView(0)) { childView =>
        // Nested actions may replace the child column, so detach it from the temporary view first.
        childView.copyToColumnVector()
      }
      withResource(elementCol) { _ =>
        withResource(elementAction.execute(ctx.withColumn(elementCol))) { transformed =>
          withResource(col.replaceListChild(transformed)) { view =>
            view.copyToColumnVector()
          }
        }
      }
    }
  }

  override def display(indent: Int): String = {
    val sb = new StringBuilder
    sb.append(" " * indent).append("ProcessList\n")
    sb.append(" " * (indent + 2)).append("element:\n")
    sb.append(elementAction.display(indent + 4))
    sb.toString()
  }
}

/** Process map column, applying actions to key/value if needed. */
private[iceberg] case class ProcessMap(
    keyAction: ColumnAction,
    valueAction: ColumnAction
) extends ColumnAction {
  override def execute(ctx: ColumnActionContext): CudfColumnVector = {
    val col = ctx.requireColumn("ProcessMap")
    if (keyAction == PassThrough && valueAction == PassThrough) {
      col.incRefCount()
    } else {
      // Map in cuDF is list<struct<key,value>>
      val structCol = withResource(col.getChildColumnView(0)) { childView =>
        childView.copyToColumnVector()
      }
      val transformedCols = withResource(structCol) { _ =>
        Seq((0, keyAction), (1, valueAction)).safeMap { case (idx, action) =>
          withResource(structCol.getChildColumnView(idx)) { childView =>
            withResource(childView.copyToColumnVector()) { childCol =>
              action.execute(ctx.withColumn(childCol))
            }
          }
        }
      }
      withResource(transformedCols) { cols =>
        val newKey = cols(0)
        val newValue = cols(1)
        // No validity buffer needed: in Iceberg/cuDF map representation,
        // key-value struct entries are never null — only individual
        // keys or values can be null.
        withResource(CudfColumnVector.makeStruct(newKey, newValue)) { kvStruct =>
          withResource(col.replaceListChild(kvStruct)) { view =>
            view.copyToColumnVector()
          }
        }
      }
    }
  }

  override def display(indent: Int): String = {
    val sb = new StringBuilder
    sb.append(" " * indent).append("ProcessMap\n")
    sb.append(" " * (indent + 2)).append("key:\n")
    sb.append(keyAction.display(indent + 4))
    sb.append("\n")
    sb.append(" " * (indent + 2)).append("value:\n")
    sb.append(valueAction.display(indent + 4))
    sb.toString()
  }
}

/**
 * Process struct column, applying actions to fields if needed.
 * @param fieldActions Actions for each expected field (in expected schema order)
 * @param inputIndices Mapping from expected field position to input child position.
 *                     inputIndices(i) = Some(j) means expected field i maps to input child j.
 *                     inputIndices(i) = None means field doesn't exist in input (needs generation).
 */
private[iceberg] case class ProcessStruct(
    fieldActions: Seq[ColumnAction],
    inputIndices: Seq[Option[Int]]
) extends ColumnAction {
  require(fieldActions.size == inputIndices.size,
    s"fieldActions size ${fieldActions.size} must match inputIndices size ${inputIndices.size}")

  override def execute(ctx: ColumnActionContext): CudfColumnVector = {
    val col = ctx.requireColumn("ProcessStruct")
    val childCols = fieldActions.zip(inputIndices).safeMap { case (action, inputIdx) =>
      inputIdx match {
        case Some(idx) =>
          // Field exists in input - get child at the correct index
          val childCol = withResource(col.getChildColumnView(idx)) { childView =>
            childView.copyToColumnVector()
          }
          if (action == PassThrough) {
            childCol
          } else {
            withResource(childCol) { _ =>
              action.execute(ctx.withColumn(childCol))
            }
          }
        case None =>
          // Field doesn't exist in input - action must generate the column
          // (FillNull, FetchConstant, etc.)
          action.execute(ctx.withoutColumn(ctx.numRows))
      }
    }
    withResource(childCols) { cols =>
      withResource(col.getValid) { valid =>
        withResource(new ColumnView(
            DType.STRUCT,
            col.getRowCount,
            Optional.empty[java.lang.Long](),
            valid,
            null,
            cols.map(_.asInstanceOf[ColumnView]).toArray)) { view =>
          view.copyToColumnVector()
        }
      }
    }
  }

  override def display(indent: Int): String = {
    val sb = new StringBuilder
    sb.append(" " * indent).append("ProcessStruct\n")
    fieldActions.zip(inputIndices).zipWithIndex.foreach { case ((action, inputIdx), i) =>
      val inputInfo = inputIdx.map(idx => s"input[$idx]").getOrElse("generated")
      sb.append(" " * (indent + 2)).append(s"field[$i] ($inputInfo):\n")
      sb.append(action.display(indent + 4))
      if (i < fieldActions.size - 1) sb.append("\n")
    }
    sb.toString()
  }
}

/**
 * Helper object for building column actions when field is missing from file schema.
 * Shared between BaseActionBuildingVisitor and GpuParquetReaderPostProcessor.
 */
private[iceberg] object MissingFieldActionBuilder {
  /**
   * Build action for a field missing from file schema.
   * Checks constants, metadata columns, and optionality.
   */
  def buildAction(
      field: Types.NestedField,
      sparkType: DataType,
      idToConstant: JMap[Integer, _]): ColumnAction = {
    val fieldId = field.fieldId()
    // Row-lineage metadata needs per-row inheritance rather than ordinary constants.
    if (fieldId == ShimUtils.rowIdFieldId()) {
      return InheritRowId
    }
    if (fieldId == ShimUtils.lastUpdatedSequenceNumberFieldId()) {
      return InheritLastUpdatedSequenceNumber(fieldId)
    }

    // 1. Check constant map
    if (idToConstant.containsKey(fieldId)) {
      return FetchConstant(fieldId, sparkType)
    }

    // 2. Check metadata columns
    if (fieldId == MetadataColumns.FILE_PATH.fieldId) {
      return FetchFilePath
    }
    if (fieldId == MetadataColumns.ROW_POSITION.fieldId) {
      return FetchRowPosition
    }
    if (fieldId == MetadataColumns.IS_DELETED.fieldId) {
      throw new UnsupportedOperationException("IS_DELETED meta column is not supported yet")
    }

    // 3. Materialize Iceberg's initial default for data written before this field was added.
    if (ShimUtils.hasInitialDefault(field)) {
      return FillDefault(fieldId, ShimUtils.initialDefaultToSpark(field), sparkType)
    }

    // 4. Check if optional - fill null
    if (field.isOptional) {
      FillNull(sparkType)
    } else {
      // 5. Required field without an initial default is invalid.
      throw new IllegalArgumentException(s"Missing required field: $fieldId")
    }
  }
}

/**
 * Visitor to build column action tree by comparing expected schema with file schema.
 * Uses SchemaWithPartnerVisitor where partner is the corresponding file schema type.
 * Tracks current field context to handle missing leaf fields and containers.
 */
private[iceberg] class BaseActionBuildingVisitor(
    idToConstant: JMap[Integer, _],
    partitionSchema: Schema = new Schema()
) extends SchemaWithPartnerVisitor[Type, ColumnAction] {

  // Track the current field, its partner type in the file schema (null when the
  // field is missing from the file), and whether we are inside a constant or
  // appended-partition struct.
  // The partner is stored so that strict-ancestor "inside a missing container"
  // can be detected by descendants — see isInsideMissingContainer below.
  private val fieldStack = Stack.empty[(Types.NestedField, Type, Boolean)]
  private def currentField: Types.NestedField =
    fieldStack.headOption.map(_._1).orNull
  private def isInsideConstantStruct: Boolean =
    fieldStack.headOption.exists(_._3)
  // Top-level partition fields appended after the Parquet columns by the base Parquet reader.
  // File schema takes precedence; when a top-level field is absent from the Parquet file schema
  // (partner == null), the visitor falls back to partitionSchema and passes it through.
  private def isTopLevelPartitionField: Boolean =
    fieldStack.size == 1 &&
      partitionSchema.asStruct().field(currentField.fieldId()) != null
  // True iff a STRICT ancestor of the current field is missing from the file
  // schema (partner == null at an ancestor level). The current field's own
  // missing-ness is reflected by the visitor method's `partner` parameter and
  // is intentionally excluded here, so the missing container's own handler
  // still runs the normal partner==null logic (constant lookup, fill-null for
  // optional, or throw for required).
  private def isInsideMissingContainer: Boolean =
    fieldStack.size > 1 && fieldStack.tail.exists(_._2 == null)

  override def schema(
      schema: Schema,
      partner: Type,
      structResult: ColumnAction): ColumnAction = {
    throw new IllegalStateException("Visiting schema not supported in column action builder")
  }

  override def struct(
      struct: Types.StructType,
      partner: Type,
      fieldResults: JList[ColumnAction]): ColumnAction = {
    if (partner == null && isTopLevelPartitionField) {
      return PassThrough
    }

    val sparkType = SparkSchemaUtil.convert(struct)

    // Check if the entire struct is a constant (e.g., partition struct)
    // This must be checked BEFORE processing children because the constant
    // is for the whole struct, not individual fields
    if (currentField != null && idToConstant.containsKey(currentField.fieldId())) {
      return FetchConstant(currentField.fieldId(), sparkType)
    }

    if (partner == null) {
      // Inside a missing ancestor: the parent's own handler will emit
      // FillNull for the whole container and discard this result, so any
      // safe placeholder works — FillNull mirrors the isInsideConstantStruct
      // path and never requires an input column at execute time.
      if (isInsideConstantStruct || isInsideMissingContainer) {
        return FillNull(sparkType)
      }
      return MissingFieldActionBuilder.buildAction(
        currentField,
        sparkType,
        idToConstant)
    }

    val actions = fieldResults.asScala.toSeq
    val expectedFields = struct.fields().asScala
    val partnerFields = partner.asStructType().fields().asScala

    // Build input indices mapping from expected field ID to partner (file) field position
    val partnerFieldIdToIndex: Map[Int, Int] =
      partnerFields.zipWithIndex.map { case (f, i) =>
        (f.fieldId(), i)
      }.toMap

    // At the root struct (currentField == null), the incoming ColumnarBatch has decoded Parquet
    // columns at [0, partnerFields.size) followed by appended partitionSchema columns at
    // [partnerFields.size, partnerFields.size + partFields.size). Give Parquet columns precedence
    // over partition slots when a field appears in both (e.g. after partition spec evolution), and
    // track the full incoming batch width (inputColCount) so unused trailing partition slots
    // prevent PassThrough and are dropped by ProcessStruct.
    val (inputIdToIndex, inputColCount) =
      if (currentField == null && !partitionSchema.columns().isEmpty) {
        val partOffset = partnerFields.size
        val partFields = partitionSchema.columns().asScala
        val partFieldIdToIndex = partFields.zipWithIndex.map { case (f, idx) =>
          (f.fieldId(), partOffset + idx)
        }.toMap
        (partFieldIdToIndex ++ partnerFieldIdToIndex, partOffset + partFields.size)
      } else {
        (partnerFieldIdToIndex, partnerFields.size)
      }

    // Map each expected field to its input index (if exists in partner/file or partition schema)
    val inputIndices = expectedFields.map { f =>
      inputIdToIndex.get(f.fieldId())
    }.toSeq

    // Check if all PassThrough AND indices are sequential - can simplify to PassThrough
    // Note: must have at least one field and all must come from input to pass through
    val canPassThrough = actions.nonEmpty &&
      expectedFields.size == inputColCount &&
      actions.forall(_ == PassThrough) &&
      inputIndices.forall(_.isDefined) &&
      inputIndices.zipWithIndex.forall { case (optIdx, i) => optIdx.contains(i) }

    if (canPassThrough) {
      PassThrough
    } else {
      ProcessStruct(actions, inputIndices)
    }
  }

  override def beforeField(field: Types.NestedField, partner: Type): Unit = {
    val isPartitionStruct =
      fieldStack.isEmpty && partner == null &&
        field.`type`().isStructType &&
        partitionSchema.asStruct().field(field.fieldId()) != null
    fieldStack.push((field, partner,
      isInsideConstantStruct ||
        isPartitionStruct ||
        (field.`type`().isStructType && idToConstant.containsKey(field.fieldId()))))
  }

  override def afterField(field: Types.NestedField, partner: Type): Unit = {
    fieldStack.pop()
  }

  override def field(
      field: Types.NestedField,
      partner: Type,
      fieldResult: ColumnAction): ColumnAction = fieldResult

  override def list(
      list: Types.ListType,
      partner: Type,
      elementResult: ColumnAction): ColumnAction = {
    if (partner == null) {
      val sparkType = SparkSchemaUtil.convert(list)
      if (isInsideConstantStruct || isInsideMissingContainer) {
        return FillNull(sparkType)
      }
      return MissingFieldActionBuilder.buildAction(
        currentField,
        sparkType,
        idToConstant)
    }

    if (elementResult == PassThrough) {
      PassThrough
    } else {
      ProcessList(elementResult)
    }
  }

  override def map(
      map: Types.MapType,
      partner: Type,
      keyResult: ColumnAction,
      valueResult: ColumnAction): ColumnAction = {
    if (partner == null) {
      val sparkType = SparkSchemaUtil.convert(map)
      if (isInsideConstantStruct || isInsideMissingContainer) {
        return FillNull(sparkType)
      }
      return MissingFieldActionBuilder.buildAction(
        currentField,
        sparkType,
        idToConstant)
    }

    if (keyResult == PassThrough && valueResult == PassThrough) {
      PassThrough
    } else {
      ProcessMap(keyResult, valueResult)
    }
  }

  /** Builds an action for a primitive or a logical leaf supplied by a version-specific visitor. */
  protected def buildLeafAction(expectedType: Type, partner: Type): ColumnAction = {
    val expectedSparkType = SparkSchemaUtil.convert(expectedType)
    val fieldId = currentField.fieldId()

    // Lineage columns may be physically present but contain nulls that must inherit
    // file-level values, so they can never use the ordinary PassThrough path.
    if (fieldId == ShimUtils.rowIdFieldId()) {
      return InheritRowId
    }
    if (fieldId == ShimUtils.lastUpdatedSequenceNumberFieldId()) {
      return InheritLastUpdatedSequenceNumber(fieldId)
    }

    if (partner != null) {
      // Partner exists in Parquet file - check for type promotion
      val fileSparkType = SparkSchemaUtil.convert(partner)
      if (DataType.equalsStructurally(expectedSparkType, fileSparkType)) {
        PassThrough
      } else {
        UpCast(fileSparkType, expectedSparkType)
      }
    } else if (isTopLevelPartitionField) {
      // Field is appended by the base Parquet reader with expectedSchema's type.
      PassThrough
    } else if (isInsideConstantStruct || isInsideMissingContainer) {
      // Children of a missing container — see struct() for rationale.
      FillNull(expectedSparkType)
    } else {
      MissingFieldActionBuilder.buildAction(
        currentField,
        expectedSparkType,
        idToConstant)
    }
  }

  override def primitive(
      primitive: Type.PrimitiveType,
      partner: Type): ColumnAction = {
    buildLeafAction(primitive, partner)
  }
}

/** Processes columnar batch after reading from parquet file.
 *
 * Apache iceberg uses a lazy approach to deal with schema evolution, e.g. when you
 * add/remove/rename a column, it's essentially just metadata operation, without touching data
 * files. So after reading from parquet, we need to deal with missing column, type promotion,
 * etc. And these are all handled in [[GpuParquetReaderPostProcessor]].
 *
 * For details of schema evolution, please refer to
 * [[https://iceberg.apache.org/spec/#schema-evolution iceberg spec]].
 *
 * The processor builds an action tree at construction time by comparing the expected schema
 * with the file schema using SchemaWithPartnerVisitor. This avoids repeated schema
 * comparisons during batch processing.
 *
 * @param parquetInfo           Parquet file info with block metadata.
 * @param idToConstant          Constant fields.
 * @param expectedSchema        Iceberg schema required by reader.
 * @param shadedFileReadSchema  Shaded parquet file read schema (to avoid conversion overhead).
 * @param metrics               SQL metrics map for timing and output byte accounting.
 * @param partitionSchema       Iceberg schema of partition columns appended after the decoded
 *                              Parquet columns by the base Parquet reader (empty if none).
 */
class GpuParquetReaderPostProcessor(
    private[iceberg] val parquetInfo: ParquetFileInfoWithBlockMeta,
    private[iceberg] val idToConstant: JMap[Integer, _],
    private[iceberg] val expectedSchema: Schema,
    shadedFileReadSchema: ShadedMessageType,
    metrics: Map[String, com.nvidia.spark.rapids.GpuMetric],
    partitionSchema: Schema = new Schema()
) {
  private val icebergBuildActionTimeMetricName = "icebergBuildActionTime"
  private val icebergPostProcessTimeMetricName = "icebergPostProcessTime"

  private val buildActionTimeMetric: com.nvidia.spark.rapids.GpuMetric =
    metrics.getOrElse(icebergBuildActionTimeMetricName, NoopMetric)
  private val postProcessTimeMetric: com.nvidia.spark.rapids.GpuMetric =
    metrics.getOrElse(icebergPostProcessTimeMetricName, NoopMetric)
  private val outputBatchBytesMetric: com.nvidia.spark.rapids.GpuMetric =
    metrics.getOrElse(GPU_OUTPUT_BATCH_BYTES, NoopMetric)
  require(parquetInfo != null, "parquetInfo cannot be null")
  require(parquetInfo.blocks.size == parquetInfo.blocksFirstRowIndices.size,
    s"Parquet info block count ${parquetInfo.blocks.size} not matching parquet info block " +
      s"first row index count ${parquetInfo.blocksFirstRowIndices.size}")
  require(idToConstant != null, "idToConstant cannot be null")
  require(expectedSchema != null, "expectedSchema cannot be null")
  require(shadedFileReadSchema != null, "shadedFileReadSchema cannot be null")
  require(partitionSchema != null, "partitionSchema cannot be null")

  private[iceberg] val fileReadSchema = parquetInfo.schema
  private[iceberg] val filePath: String = parquetInfo.filePath.toString
  // Total rows already emitted from completed blocks while generating `_pos`.
  private[iceberg] var processedBlockRowCounts = 0L
  // Total rows emitted from the file so far, including the current block.
  private[iceberg] var processedRowCount = 0L
  // Current parquet block index while generating `_pos`.
  private[iceberg] var curBlockIndex = 0
  // Top-level batch row count for actions that generate a column without an input column.
  private[iceberg] var currentNumRows = 0
  // One file-global row-position vector shared by `_pos` and `_row_id` actions in this batch.
  private var currentRowPositions: CudfColumnVector = _
  private var currentMaxRowPosition = -1L

  private[iceberg] case class RowPositionPlan(
      starts: Array[Long],
      sizes: Array[Int],
      nextBlockIndex: Int,
      nextProcessedRowCount: Long,
      nextProcessedBlockRowCounts: Long) {
    def maxPosition: Long = if (starts.isEmpty) {
      -1L
    } else {
      val last = starts.length - 1
      starts(last) + sizes(last) - 1L
    }
  }

  private[iceberg] def planRowPositions(numRows: Int): RowPositionPlan = {
    if (numRows == 0) {
      RowPositionPlan(
        Array.empty[Long],
        Array.empty[Int],
        curBlockIndex,
        processedRowCount,
        processedBlockRowCounts)
    } else {
      // Predicate filtering can remove row groups, so ranges use file-global positions.
      var starts = new Array[Long](4)
      var sizes = new Array[Int](4)
      var rangeCount = 0

      // Advance state in locals and commit only after position materialization succeeds.
      // process() restores the matching snapshot when withRetryNoSplit retries a later allocation.
      var localBlockIndex = curBlockIndex
      var localProcessedRowCount = processedRowCount
      var localProcessedBlockRowCounts = processedBlockRowCounts

      var curBlockRowCount = parquetInfo.blocks(localBlockIndex).getRowCount
      var curBlockRowStart = parquetInfo.blocksFirstRowIndices(localBlockIndex)
      var curBlockRowEnd = curBlockRowStart + curBlockRowCount
      var curRowPos = curBlockRowStart + localProcessedRowCount - localProcessedBlockRowCounts

      var remainingRows = numRows
      while (remainingRows > 0) {
        while (curRowPos >= curBlockRowEnd) {
          localBlockIndex += 1
          localProcessedBlockRowCounts += curBlockRowCount

          curBlockRowCount = parquetInfo.blocks(localBlockIndex).getRowCount
          curBlockRowStart = parquetInfo.blocksFirstRowIndices(localBlockIndex)
          curBlockRowEnd = curBlockRowStart + curBlockRowCount
          curRowPos = curBlockRowStart
        }

        val rangeLength = Math.min(remainingRows.toLong, curBlockRowEnd - curRowPos).toInt
        if (rangeCount > 0 &&
            starts(rangeCount - 1) + sizes(rangeCount - 1) == curRowPos) {
          sizes(rangeCount - 1) += rangeLength
        } else {
          if (rangeCount == starts.length) {
            val newCapacity = starts.length * 2
            starts = Arrays.copyOf(starts, newCapacity)
            sizes = Arrays.copyOf(sizes, newCapacity)
          }
          starts(rangeCount) = curRowPos
          sizes(rangeCount) = rangeLength
          rangeCount += 1
        }
        curRowPos += rangeLength
        localProcessedRowCount += rangeLength
        remainingRows -= rangeLength
      }

      val finalStarts = if (rangeCount == starts.length) {
        starts
      } else {
        Arrays.copyOf(starts, rangeCount)
      }
      val finalSizes = if (rangeCount == sizes.length) {
        sizes
      } else {
        Arrays.copyOf(sizes, rangeCount)
      }
      RowPositionPlan(
        finalStarts,
        finalSizes,
        localBlockIndex,
        localProcessedRowCount,
        localProcessedBlockRowCounts)
    }
  }

  private def materializePositionPlan(
      plan: RowPositionPlan,
      offset: Long): CudfColumnVector = {
    if (offset == 0L || plan.starts.isEmpty) {
      RangeSequence.generate(plan.starts, plan.sizes)
    } else {
      val starts = new Array[Long](plan.starts.length)
      var i = 0
      while (i < plan.starts.length) {
        starts(i) = Math.addExact(offset, plan.starts(i))
        i += 1
      }
      RangeSequence.generate(starts, plan.sizes)
    }
  }

  private def commitPositionPlan(plan: RowPositionPlan): Unit = {
    curBlockIndex = plan.nextBlockIndex
    processedRowCount = plan.nextProcessedRowCount
    processedBlockRowCounts = plan.nextProcessedBlockRowCounts
  }

  private[iceberg] def getRowPositions(numRows: Int): CudfColumnVector = {
    if (currentRowPositions == null) {
      val plan = planRowPositions(numRows)
      currentRowPositions = materializePositionPlan(plan, offset = 0L)
      currentMaxRowPosition = plan.maxPosition
      commitPositionPlan(plan)
    } else {
      require(currentRowPositions.getRowCount == numRows,
        s"Cached row-position count ${currentRowPositions.getRowCount} did not match $numRows")
    }
    currentRowPositions.incRefCount()
  }

  private def checkRowIdRange(firstRowId: Long, maxRowPosition: Long): Unit = {
    if (maxRowPosition >= 0) {
      try {
        Math.addExact(firstRowId, maxRowPosition)
      } catch {
        case _: ArithmeticException => throw new ArithmeticException(
          s"Iceberg row ID overflow: first_row_id=$firstRowId, _pos=$maxRowPosition")
      }
    }
  }

  private def checkRowIdRange(firstRowId: Long): Unit = {
    if (firstRowId != 0L) {
      if (currentMaxRowPosition < 0 && currentRowPositions != null &&
          currentRowPositions.getRowCount > 0) {
        // Native row indices are emitted in file order, so the last retained row has the maximum
        // position even when deletion vectors introduce gaps.
        currentMaxRowPosition = withResource(
          currentRowPositions.getScalarElement(currentRowPositions.getRowCount.toInt - 1)) {
          _.getLong
        }
      }
      checkRowIdRange(firstRowId, currentMaxRowPosition)
    }
  }

  private lazy val projectsRowPosition: Boolean =
    expectedSchema.idToName().containsKey(MetadataColumns.ROW_POSITION.fieldId())

  private def resolveRowIdPositions[T](
      numRows: Int,
      firstRowId: Long)(
      onShared: CudfColumnVector => T,
      onDirect: RowPositionPlan => T): T = {
    // If `_pos` is also projected, cache and share its vector. A native deletion-vector row
    // index must also be reused because deleted rows make generated positions incorrect.
    if (projectsRowPosition || currentRowPositions != null) {
      withResource(getRowPositions(numRows)) { positions =>
        checkRowIdRange(firstRowId)
        onShared(positions)
      }
    } else {
      // The common `_row_id`-only path generates inherited IDs directly, avoiding an
      // intermediate GPU `_pos` column and a separate GPU addition.
      val plan = planRowPositions(numRows)
      checkRowIdRange(firstRowId, plan.maxPosition)
      val result = onDirect(plan)
      commitPositionPlan(plan)
      result
    }
  }

  private[iceberg] def advanceRowIdPositions(
      numRows: Int,
      firstRowId: Long): Unit = {
    resolveRowIdPositions(numRows, firstRowId)(
      onShared = _ => (),
      onDirect = _ => ())
  }

  private[iceberg] def getInheritedRowIds(
      numRows: Int,
      firstRowId: Long): CudfColumnVector = {
    resolveRowIdPositions(numRows, firstRowId)(
      onShared = positions => {
        if (firstRowId == 0L) {
          positions.incRefCount()
        } else {
          withResource(GpuScalar.from(firstRowId, LongType)) { scalar =>
            positions.binaryOp(BinaryOp.ADD, scalar, DType.INT64)
          }
        }
      },
      onDirect = plan => materializePositionPlan(plan, offset = firstRowId))
  }

  // Convert shaded parquet schema to Iceberg schema for comparison
  private lazy val fileIcebergSchema: Schema = ParquetSchemaUtil.convert(shadedFileReadSchema)

  // The deletion-vector reader prepends the file-global row index to every batch and mirrors it
  // in shadedFileReadSchema. Reuse that column for inherited `_row_id`; deleted rows make locally
  // generated consecutive positions incorrect.
  private lazy val nativeRowPositionInputIndex: Option[Int] = {
    val index = fileIcebergSchema.columns().asScala
      .indexWhere(_.fieldId() == MetadataColumns.ROW_POSITION.fieldId())
    if (index >= 0) Some(index) else None
  }

  private def cacheNativeRowPositions(batch: ColumnarBatch): Unit = {
    nativeRowPositionInputIndex.foreach { index =>
      require(index < batch.numCols(),
        s"Native row-position input index $index exceeds batch column count ${batch.numCols()}")
      currentRowPositions = batch.column(index).asInstanceOf[GpuColumnVector].getBase.incRefCount()
    }
  }

  // Pre-compute action tree by visiting expected schema with file schema as partner
  private lazy val rootAction: ColumnAction = buildActionTimeMetric.ns {
    val visitor = ShimUtils.newActionBuildingVisitor(idToConstant, partitionSchema)
    val accessors = new FileSchemaAccessors()
    SchemaWithPartnerVisitor.visit(
      expectedSchema.asStruct(),
      fileIcebergSchema.asStruct(),
      visitor,
      accessors)
  }

  private lazy val expectedFields = expectedSchema.asStruct().fields().asScala
  private lazy val expectedSparkTypes = expectedFields.map(f => SparkSchemaUtil.convert(f.`type`()))

  // Check if we can pass through the entire batch without any processing.
  private lazy val canPassThroughBatch: Boolean = rootAction == PassThrough

  // Only constants that affect projected output need to participate in combining checks. Physical
  // Parquet fields and appended partitionSchema columns are read from the batch rather than
  // synthesized from constants (except physical lineage fields, which fill inherited nulls).
  private[iceberg] lazy val outputConstantFieldIdsForCombining: Set[Integer] =
    idToConstant.keySet().asScala.filter { fieldId =>
      expectedSchema.idToName().containsKey(fieldId) &&
        ((!fileIcebergSchema.idToName().containsKey(fieldId) &&
          partitionSchema.asStruct().field(fieldId.intValue()) == null) ||
          (fieldId == ShimUtils.rowIdFieldId() ||
            fieldId == ShimUtils.lastUpdatedSequenceNumberFieldId()))
    }.toSet

  private def hasMatchingConstant(
      other: GpuParquetReaderPostProcessor,
      key: Integer): Boolean = {
    idToConstant.containsKey(key) == other.idToConstant.containsKey(key) &&
      Objects.equals(idToConstant.get(key), other.idToConstant.get(key))
  }

  private[iceberg] def compatibleForCombining(other: GpuParquetReaderPostProcessor): Boolean = {
    // Iceberg's constants map can include entries for projected fields that are read from Parquet
    // or appended via partitionSchema, such as identity partition source columns, `_spec_id`, and
    // `_partition`. Those entries should not block combining because the post-processor never
    // materializes them from constants.
    //
    // Only expected fields that are synthesized from constants for either file can affect the
    // combined output, so compatibility checks are limited to that subset.
    (outputConstantFieldIdsForCombining ++ other.outputConstantFieldIdsForCombining)
      .forall(hasMatchingConstant(other, _))
  }

  // Expose for testing - displays the action tree
  private[iceberg] def displayActionPlan(): String = {
    rootAction match {
      case ProcessStruct(fieldActions, inputIndices) =>
        val fields = expectedFields
        val sb = new StringBuilder
        sb.append("ProcessStruct")
        fieldActions.zip(inputIndices).zip(fields).foreach { case ((action, inputIdx), field) =>
          sb.append("\n")
          val inputInfo = inputIdx.map(idx => s"input[$idx]").getOrElse("generated")
          sb.append(s"  ${field.name()} ($inputInfo):\n")
          sb.append(action.display(4))
        }
        sb.toString()
      case PassThrough =>
        "PassThrough"
      case other =>
        throw new IllegalStateException(
          "Root action must be ProcessStruct or PassThrough, but got: " +
            other.getClass.getSimpleName)
    }
  }

  /**
   * Process columnar batch to match expected schema.
   *
   * @param originalBatch Columnar batch read from parquet. This method takes ownership
   *                      of the batch, which should not be used afterward.
   * @return Processed columnar batch.
   */
  def process(originalBatch: ColumnarBatch): ColumnarBatch = {
    require(originalBatch != null, "Columnar batch can't be null")

    val passThrough = closeOnExcept(originalBatch) { _ =>
      canPassThroughBatch
    }
    // Fast path: if schemas match exactly, pass through without processing
    if (passThrough) {
      currentNumRows = originalBatch.numRows()
      originalBatch
    } else {
      val (decodedBytes, spillableBatch) = closeOnExcept(originalBatch) { _ =>
        // The DV path injects unprojected columns that get dropped below; charging them goes
        // negative.
        val bytes = rootAction match {
          case ProcessStruct(_, indices) =>
            indices.flatten.distinct.map { i =>
              originalBatch.column(i).asInstanceOf[GpuColumnVector].getBase.getDeviceMemorySize
            }.sum
          case _ => GpuColumnVector.getTotalDeviceMemoryUsed(originalBatch)
        }
        (bytes, SpillableColumnarBatch(originalBatch, ACTIVE_ON_DECK_PRIORITY))
      }

      val outputBatch = postProcessTimeMetric.ns {
        // Snapshot the _pos counters before withRetryNoSplit. Position generation commits its
        // advance to the processor after materialization succeeds, but a later field action in
        // the same safeMap iteration (UpCast, FillNull, GpuColumnVector.from, ...) can still
        // OOM and cause withRetryNoSplit to rerun this whole block. Without a restore, the
        // retry would see already-advanced counters and produce wrong _pos values.
        val snapBlockIndex = curBlockIndex
        val snapProcessedRowCount = processedRowCount
        val snapProcessedBlockRowCounts = processedBlockRowCounts
        withRetryNoSplit(spillableBatch) { scb =>
          curBlockIndex = snapBlockIndex
          processedRowCount = snapProcessedRowCount
          processedBlockRowCounts = snapProcessedBlockRowCounts
          require(currentRowPositions == null, "Row-position cache leaked across retry attempts")
          // getColumnarBatch() returns a batch with refcounts incremented.
          // We MUST close it to balance the refcounts, even if an exception occurs.
          withResource(scb.getColumnarBatch()) { batch =>
            var primaryError: Throwable = null
            try {
              currentNumRows = batch.numRows()
              cacheNativeRowPositions(batch)

              // Execute actions on batch (rootAction must be ProcessStruct here since
              // PassThrough is handled by canPassThroughBatch early return)
              val (fieldActions, inputIndices) = rootAction match {
                case ProcessStruct(actions, indices) => (actions, indices)
                case _ => throw new IllegalStateException(
                  "Root action must be ProcessStruct, but got: " +
                    rootAction.getClass.getSimpleName)
              }

              // Root-level columns are not wrapped in a single struct column, so we cannot
              // execute ProcessStruct directly here. Instead we run each field action against
              // the matching batch column (or None for generated fields) and assemble the output
              // batch ourselves.
              val columns: Seq[ColumnVector] =
                fieldActions.zip(inputIndices).zipWithIndex.safeMap {
                case ((action, inputIndex), idx) =>
                  val col = inputIndex.map(i =>
                    batch.column(i).asInstanceOf[GpuColumnVector].getBase)
                  val ctx = new ColumnActionContext(this, col, currentNumRows)
                  val result = action.execute(ctx)
                  closeOnExcept(result) { _ =>
                    GpuColumnVector.from(result, expectedSparkTypes(idx)).asInstanceOf[ColumnVector]
                  }
              }
              new ColumnarBatch(columns.toArray[ColumnVector], currentNumRows)
            } catch {
              case t: Throwable =>
                primaryError = t
                throw t
            } finally {
              val rowPositions = currentRowPositions
              currentRowPositions = null
              currentMaxRowPosition = -1L
              rowPositions.safeClose(primaryError)
            }
          }
        }
      }

      closeOnExcept(outputBatch) { _ =>
        // Pass-through columns cancel out; getTotalDeviceMemoryUsed dedupes by native view.
        val fabricatedBytes = math.max(0L,
          GpuColumnVector.getTotalDeviceMemoryUsed(outputBatch) - decodedBytes)
        outputBatchBytesMetric += fabricatedBytes
        GpuTaskMetrics.get.recordOutputBatchBytes(fabricatedBytes)
        outputBatch
      }
    }
  }
}
