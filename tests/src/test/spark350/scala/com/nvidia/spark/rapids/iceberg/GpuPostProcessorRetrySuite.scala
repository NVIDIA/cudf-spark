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

/*** spark-rapids-shim-json-lines
{"spark":["350"],"carryForward":"sameMinor"}
{"spark":["400","411"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.iceberg

import java.util.{HashMap => JHashMap}

import scala.collection.JavaConverters._

import ai.rapids.cudf.{ColumnVector => CudfColumnVector}
import com.nvidia.spark.rapids.{GpuColumnVector, RmmSparkRetrySuiteBase}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.iceberg.parquet._
import com.nvidia.spark.rapids.jni.RmmSpark
import com.nvidia.spark.rapids.parquet.ParquetFileInfoWithBlockMeta
import org.apache.hadoop.fs.Path
import org.apache.iceberg.{MetadataColumns, Schema}
import org.apache.iceberg.shaded.org.apache.parquet.schema.{
  MessageType => ShadedMessageType,
  Type => ShadedType,
  Types => ShadedTypes
}
import org.apache.iceberg.shaded.org.apache.parquet.schema.PrimitiveType.{
  PrimitiveTypeName => ShadedPrimitiveTypeName
}
import org.apache.iceberg.shaded.org.apache.parquet.schema.Type.{Repetition => ShadedRepetition}
import org.apache.iceberg.types.Types
import org.apache.parquet.hadoop.metadata.BlockMetaData

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.types.{LongType, StructType}
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector => SparkColumnVector}

/**
 * Verifies the snapshot/restore around `withRetryNoSplit` in
 * GpuParquetReaderPostProcessor.process under simulated retry. Position generation commits its
 * counter advance to the processor as soon as GPU sequence generation succeeds; if a later field
 * action in the same safeMap iteration OOMs, withRetryNoSplit reruns the whole block. Without the
 * snapshot/restore the rerun would see already-advanced counters and emit wrong positions or IDs.
 */
class GpuPostProcessorRetrySuite extends RmmSparkRetrySuiteBase {
  import GpuPostProcessorSuite.supportsRowLineageInheritance

  private def createBlockMetaData(rowCount: Long): BlockMetaData = {
    val block = new BlockMetaData()
    block.setRowCount(rowCount)
    block
  }

  private def assertCountersSurviveRetry(
      fieldId: Int,
      fieldName: String,
      offset: Long): Unit = {
    // A second projected field that does NOT exist in the file schema and is not in
    // idToConstant. BaseActionBuildingVisitor lowers this to FillNull, whose execute() allocates
    // a fresh GPU column. That second allocation is what we OOM, so position generation is the
    // earlier action that has already committed counter state when the retry fires.
    // Use an ordinary field ID to avoid accidentally selecting another metadata action.
    val fillFieldId = 1

    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)

    val expectedSchema = new Schema(
      Types.NestedField.optional(fieldId, fieldName, Types.LongType.get()),
      Types.NestedField.optional(fillFieldId, "fill", Types.LongType.get())
    )

    // Two blocks of 200 + 400 rows starting at file-global row 500 so the 300-row retry batch
    // crosses the block boundary and advances curBlockIndex and processedBlockRowCounts before OOM.
    val blockRowCounts = Seq(200L, 400L)
    val blocks = blockRowCounts.map(createBlockMetaData)
    val firstRowIndices = blockRowCounts.scanLeft(500L)(_ + _).dropRight(1)
    val parquetInfo = ParquetFileInfoWithBlockMeta(
      filePath = new Path("/test/file.parquet"),
      blocks = blocks,
      constantValues = InternalRow.empty,
      schema = ShimUtils.getParquetUnshader().unshade(parquetSchema),
      readSchema = StructType(Seq.empty),
      dateRebaseMode = null,
      timestampRebaseMode = null,
      hasInt96Timestamps = false,
      blocksFirstRowIndices = firstRowIndices
    )
    val constants = new JHashMap[Integer, Any]()
    if (fieldName == "_row_id") {
      constants.put(fieldId, offset)
    }
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      constants,
      expectedSchema,
      parquetSchema,
      Map.empty)

    def emptyBatch(rows: Int): ColumnarBatch =
      new ColumnarBatch(Array.empty[SparkColumnVector], rows)

    def assertColumnRange(batch: ColumnarBatch, expectedStart: Long): Unit = {
      val column = batch.column(0).asInstanceOf[GpuColumnVector]
      withResource(column.copyToHost()) { hostCol =>
        val base = hostCol.getBase
        var i = 0
        while (i < batch.numRows()) {
          val actual = base.getLong(i)
          val expected = expectedStart + i
          assert(actual == expected,
            s"$fieldName[$i] expected $expected, got $actual")
          i += 1
        }
      }
    }

    // Skip 1 GPU allocation (RangeSequence output, which commits counters as soon as
    // it succeeds), then OOM on the next allocation (FillNull's columnVectorFromNull).
    // withRetryNoSplit catches it and reruns the whole block; snapshot/restore must reset
    // position counters back to their pre-block values so the rerun uses 500..799, not
    // 800..1099.
    RmmSpark.getAndResetNumRetryThrow(1)
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 1)
    withResource(processor.process(emptyBatch(300))) { batch =>
      assert(RmmSpark.getAndResetNumRetryThrow(1) == 1)
      assert(batch.numRows() == 300)
      assertColumnRange(batch, offset + 500L)
    }

    // Follow-up call without OOM injection: counters should now be exactly where a single
    // successful 300-row call would leave them. If the snapshot/restore double-restored or
    // failed to re-advance, the next batch's start would be wrong.
    withResource(processor.process(emptyBatch(200))) { batch =>
      assert(RmmSpark.getAndResetNumRetryThrow(1) == 0)
      assert(batch.numRows() == 200)
      assertColumnRange(batch, offset + 800L)
    }
  }

  test("FetchRowPosition counters survive a retry when a later action OOMs") {
    assertCountersSurviveRetry(MetadataColumns.ROW_POSITION.fieldId(), "_pos", offset = 0L)
  }

  test("Inherited row ID counters survive a retry when a later action OOMs") {
    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    assertCountersSurviveRetry(ShimUtils.rowIdFieldId(), "_row_id", offset = 1000L)
  }

  test("Shared _row_id and _pos counters survive a retry after positions are cached") {
    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val rowPosId = MetadataColumns.ROW_POSITION.fieldId()
    val firstRowId = 1000L
    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val rowIdField = Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get())
    val rowPosField = Types.NestedField.optional(rowPosId, "_pos", Types.LongType.get())

    def emptyBatch(rows: Int): ColumnarBatch =
      new ColumnarBatch(Array.empty[SparkColumnVector], rows)

    def assertColumnRange(batch: ColumnarBatch, colIdx: Int, expectedStart: Long): Unit = {
      val column = batch.column(colIdx).asInstanceOf[GpuColumnVector]
      withResource(column.copyToHost()) { hostCol =>
        val base = hostCol.getBase
        var i = 0
        while (i < batch.numRows()) {
          assert(base.getLong(i) == expectedStart + i)
          i += 1
        }
      }
    }

    val schemas = Seq(
      (new Schema(rowIdField, rowPosField), 0, 1),
      (new Schema(rowPosField, rowIdField), 1, 0))
    schemas.foreach { case (expectedSchema, rowIdColIdx, posColIdx) =>
      // 200 + 400 rows so the 300-row retry batch crosses the block boundary before OOM.
      val blockRowCounts = Seq(200L, 400L)
      val blocks = blockRowCounts.map(createBlockMetaData)
      val firstRowIndices = blockRowCounts.scanLeft(500L)(_ + _).dropRight(1)
      val parquetInfo = ParquetFileInfoWithBlockMeta(
        filePath = new Path("/test/file.parquet"),
        blocks = blocks,
        constantValues = InternalRow.empty,
        schema = ShimUtils.getParquetUnshader().unshade(parquetSchema),
        readSchema = StructType(Seq.empty),
        dateRebaseMode = null,
        timestampRebaseMode = null,
        hasInt96Timestamps = false,
        blocksFirstRowIndices = firstRowIndices
      )
      val constants = new JHashMap[Integer, Any]()
      constants.put(rowIdFieldId, firstRowId)
      val processor = new GpuParquetReaderPostProcessor(
        parquetInfo, constants, expectedSchema, parquetSchema, Map.empty)

      // Skip 1 GPU allocation (getRowPositions' RangeSequence output, which caches
      // currentRowPositions and commits counters), then OOM on the next GPU allocation while
      // computing _row_id. Running both projection orders also exercises safeMap cleanup of an
      // already-emitted `_pos` column.
      RmmSpark.getAndResetNumRetryThrow(1)
      RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, 1)
      withResource(processor.process(emptyBatch(300))) { batch =>
        assert(RmmSpark.getAndResetNumRetryThrow(1) == 1)
        assert(batch.numRows() == 300)
        assertColumnRange(batch, rowIdColIdx, firstRowId + 500L)
        assertColumnRange(batch, posColIdx, 500L)
      }

      withResource(processor.process(emptyBatch(200))) { batch =>
        assert(RmmSpark.getAndResetNumRetryThrow(1) == 0)
        assert(batch.numRows() == 200)
        assertColumnRange(batch, rowIdColIdx, firstRowId + 800L)
        assertColumnRange(batch, posColIdx, 800L)
      }
    }
  }

  test("FetchRowPosition retries range metadata allocation across a row-group gap") {
    val batchRows = 8
    val rowsPerFullBlock = batchRows / 2
    val secondBlockStart = 1000000L
    val rowPosId = MetadataColumns.ROW_POSITION.fieldId()
    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowPosId, "_pos", Types.LongType.get()))

    // The gap between the two blocks forces two ranges in one native output column.
    val blocks = Seq(rowsPerFullBlock.toLong, rowsPerFullBlock.toLong + 50L)
      .map(createBlockMetaData)
    val parquetInfo = ParquetFileInfoWithBlockMeta(
      filePath = new Path("/test/file.parquet"),
      blocks = blocks,
      constantValues = InternalRow.empty,
      schema = ShimUtils.getParquetUnshader().unshade(parquetSchema),
      readSchema = StructType(Seq.empty),
      dateRebaseMode = null,
      timestampRebaseMode = null,
      hasInt96Timestamps = false,
      blocksFirstRowIndices = Seq(500L, secondBlockStart)
    )
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      parquetSchema,
      Map.empty)

    def emptyBatch(rows: Int): ColumnarBatch =
      new ColumnarBatch(Array.empty[SparkColumnVector], rows)

    def assertPositions(batch: ColumnarBatch, expected: Seq[Long]): Unit = {
      val posCol = batch.column(0).asInstanceOf[GpuColumnVector]
      withResource(posCol.copyToHost()) { hostCol =>
        val base = hostCol.getBase
        expected.zipWithIndex.foreach { case (position, index) =>
          assert(base.getLong(index) == position,
            s"_pos[$index] expected $position, got ${base.getLong(index)}")
        }
      }
    }

    // Skip output and starts allocations, then fail the ends metadata allocation.
    // Position counters must remain unchanged until the whole column is generated.
    RmmSpark.getAndResetNumRetryThrow(1)
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 2)
    withResource(processor.process(emptyBatch(batchRows))) { batch =>
      assert(RmmSpark.getAndResetNumRetryThrow(1) == 1)
      assertPositions(batch,
        (500L until 500L + rowsPerFullBlock) ++
          (secondBlockStart until secondBlockStart + rowsPerFullBlock))
    }

    // Verify that the successful retry committed the counters exactly once.
    withResource(processor.process(emptyBatch(50))) { batch =>
      assert(RmmSpark.getAndResetNumRetryThrow(1) == 0)
      assertPositions(batch,
        secondBlockStart + rowsPerFullBlock until secondBlockStart + rowsPerFullBlock + 50L)
    }
  }

  test("Physical non-null row ID skips GPU materialization and survives retry") {
    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val firstRowId = 1000L
    val rowIdType = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(rowIdFieldId).named("_row_id")
    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](rowIdType).asJava)

    def physicalRowIdBatch(values: Seq[java.lang.Long]): ColumnarBatch = {
      val col = closeOnExcept(CudfColumnVector.fromBoxedLongs(values: _*)) { cudf =>
        GpuColumnVector.from(cudf, LongType)
      }
      new ColumnarBatch(Array(col), values.length)
    }

    def assertRowIds(batch: ColumnarBatch, expected: Seq[Long]): Unit = {
      assert(batch.numRows() == expected.length)
      val col = batch.column(0).asInstanceOf[GpuColumnVector]
      withResource(col.copyToHost()) { hostCol =>
        val actual = expected.indices.map(i => hostCol.getBase.getLong(i))
        assert(actual == expected)
      }
    }

    def newProcessor(expectedSchema: Schema): GpuParquetReaderPostProcessor = {
      val blocks = Seq(2L, 3L).map(createBlockMetaData)
      val parquetInfo = ParquetFileInfoWithBlockMeta(
        filePath = new Path("/test/file.parquet"),
        blocks = blocks,
        constantValues = InternalRow.empty,
        schema = ShimUtils.getParquetUnshader().unshade(parquetSchema),
        readSchema = StructType(Seq.empty),
        dateRebaseMode = null,
        timestampRebaseMode = null,
        hasInt96Timestamps = false,
        blocksFirstRowIndices = Seq(500L, 502L)
      )
      val constants = new JHashMap[Integer, Any]()
      constants.put(rowIdFieldId, firstRowId)
      new GpuParquetReaderPostProcessor(
        parquetInfo, constants, expectedSchema, parquetSchema, Map.empty)
    }

    // Short-circuit path: a physical non-null `_row_id`-only batch performs zero GPU allocations.
    val rowIdOnlyProcessor = newProcessor(new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get())))
    val nonNullBatch = physicalRowIdBatch(Seq[java.lang.Long](10L, 11L, 12L))
    RmmSpark.getAndResetNumRetryThrow(1)
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    val processedNonNull = try {
      rowIdOnlyProcessor.process(nonNullBatch)
    } finally {
      RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 0)
    }
    withResource(processedNonNull) { batch =>
      assert(RmmSpark.getAndResetNumRetryThrow(1) == 0)
      assertRowIds(batch, Seq(10L, 11L, 12L))
    }
    withResource(rowIdOnlyProcessor.process(
      physicalRowIdBatch(Seq[java.lang.Long](null, null)))) { batch =>
      assertRowIds(batch, Seq(firstRowId + 503L, firstRowId + 504L))
    }

    // Retry path: physical non-null `_row_id` commits its counter advance without GPU allocation,
    // then the next column (FillNull) OOMs on the first GPU allocation (skipCount = 0).
    // Snapshot/restore must roll back the counters so the follow-up batch inherits from 503.
    val retryProcessor = newProcessor(new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()),
      Types.NestedField.optional(1, "fill", Types.LongType.get())))
    val retryInputBatch = physicalRowIdBatch(Seq[java.lang.Long](10L, 11L, 12L))
    RmmSpark.getAndResetNumRetryThrow(1)
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 0)
    withResource(retryProcessor.process(retryInputBatch)) { batch =>
      assert(RmmSpark.getAndResetNumRetryThrow(1) == 1)
      assertRowIds(batch, Seq(10L, 11L, 12L))
    }
    withResource(retryProcessor.process(
      physicalRowIdBatch(Seq[java.lang.Long](null, null)))) { batch =>
      assert(RmmSpark.getAndResetNumRetryThrow(1) == 0)
      assertRowIds(batch, Seq(firstRowId + 503L, firstRowId + 504L))
    }
  }

  test("Physical _row_id with nulls survives OOM in replaceNulls and all-null skips it") {
    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val firstRowId = 1000L
    val rowIdType = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(rowIdFieldId).named("_row_id")
    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](rowIdType).asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()))

    def physicalRowIdBatch(values: Seq[java.lang.Long]): ColumnarBatch = {
      val col = closeOnExcept(CudfColumnVector.fromBoxedLongs(values: _*)) { cudf =>
        GpuColumnVector.from(cudf, LongType)
      }
      new ColumnarBatch(Array(col), values.length)
    }

    def assertRowIds(batch: ColumnarBatch, expected: Seq[Long]): Unit = {
      assert(batch.numRows() == expected.length)
      val col = batch.column(0).asInstanceOf[GpuColumnVector]
      withResource(col.copyToHost()) { hostCol =>
        val actual = expected.indices.map(i => hostCol.getBase.getLong(i))
        assert(actual == expected)
      }
    }

    def newProcessor(): GpuParquetReaderPostProcessor = {
      // 2 + 3 contiguous rows so the 3-row batch crosses the block boundary in a single range.
      val blocks = Seq(2L, 3L).map(createBlockMetaData)
      val parquetInfo = ParquetFileInfoWithBlockMeta(
        filePath = new Path("/test/file.parquet"),
        blocks = blocks,
        constantValues = InternalRow.empty,
        schema = ShimUtils.getParquetUnshader().unshade(parquetSchema),
        readSchema = StructType(Seq.empty),
        dateRebaseMode = null,
        timestampRebaseMode = null,
        hasInt96Timestamps = false,
        blocksFirstRowIndices = Seq(500L, 502L)
      )
      val constants = new JHashMap[Integer, Any]()
      constants.put(rowIdFieldId, firstRowId)
      new GpuParquetReaderPostProcessor(
        parquetInfo, constants, expectedSchema, parquetSchema, Map.empty)
    }

    // Mixed-null physical `_row_id`: skip 1 GPU allocation (RangeSequence output, which commits
    // counters across the block boundary), then OOM in col.replaceNulls(inherited).
    val mixedNullProcessor = newProcessor()
    val mixedNullBatch = physicalRowIdBatch(Seq[java.lang.Long](null, 11L, null))
    RmmSpark.getAndResetNumRetryThrow(1)
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 1)
    withResource(mixedNullProcessor.process(mixedNullBatch)) { batch =>
      assert(RmmSpark.getAndResetNumRetryThrow(1) == 1)
      assertRowIds(batch, Seq(firstRowId + 500L, 11L, firstRowId + 502L))
    }
    withResource(mixedNullProcessor.process(
      physicalRowIdBatch(Seq[java.lang.Long](null, null)))) { batch =>
      assert(RmmSpark.getAndResetNumRetryThrow(1) == 0)
      assertRowIds(batch, Seq(firstRowId + 503L, firstRowId + 504L))
    }

    // All-null physical `_row_id`: skips replaceNulls, so only RangeSequence allocates GPU memory
    // and skipCount = 1 triggers zero retries.
    val allNullProcessor = newProcessor()
    val allNullBatch = physicalRowIdBatch(Seq[java.lang.Long](null, null, null))
    RmmSpark.getAndResetNumRetryThrow(1)
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, 1)
    val processedAllNull = try {
      allNullProcessor.process(allNullBatch)
    } finally {
      RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 0)
    }
    withResource(processedAllNull) { batch =>
      assert(RmmSpark.getAndResetNumRetryThrow(1) == 0)
      assertRowIds(batch, Seq(firstRowId + 500L, firstRowId + 501L, firstRowId + 502L))
    }
    withResource(allNullProcessor.process(
      physicalRowIdBatch(Seq[java.lang.Long](null, null)))) { batch =>
      assertRowIds(batch, Seq(firstRowId + 503L, firstRowId + 504L))
    }
  }
}
