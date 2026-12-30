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

/*** spark-rapids-shim-json-lines
{"spark":["350"],"carryForward":"sameMinor"}
{"spark":["400","411"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.iceberg

import java.util.{HashMap => JHashMap}

import scala.collection.JavaConverters._
import scala.util.Try

import ai.rapids.cudf.{ColumnVector => CudfColumnVector}
import com.nvidia.spark.rapids.{GpuColumnVector, RapidsConf}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.iceberg.parquet._
import com.nvidia.spark.rapids.parquet.ParquetFileInfoWithBlockMeta
import com.nvidia.spark.rapids.spill.SpillFramework
import org.apache.hadoop.fs.Path
import org.apache.iceberg.{MetadataColumns, PartitionSpec, Schema}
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
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.types.{LongType, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Unit tests for GpuParquetReaderPostProcessor to verify that the correct
 * ColumnAction tree is built based on schema comparison.
 */
class GpuPostProcessorSuite extends AnyFunSuite with BeforeAndAfterAll {
  import GpuPostProcessorSuite.supportsRowLineageInheritance
  import IcebergDefaultTestUtils.fieldWithDefaults

  override def beforeAll(): Unit = {
    super.beforeAll()
    SpillFramework.initialize(new RapidsConf(new SparkConf()))
  }

  override def afterAll(): Unit = {
    try {
      SpillFramework.shutdown()
    } finally {
      super.afterAll()
    }
  }

  private def createBlockMetaData(rowCount: Long): BlockMetaData = {
    val block = new BlockMetaData()
    block.setRowCount(rowCount)
    block
  }

  private def createParquetInfo(
      shadedSchema: ShadedMessageType,
      rowCount: Long = 10): (ParquetFileInfoWithBlockMeta, ShadedMessageType) = {
    val block = createBlockMetaData(rowCount)
    val info = ParquetFileInfoWithBlockMeta(
      filePath = new Path("/test/file.parquet"),
      blocks = Seq(block),
      constantValues = InternalRow.empty,
      schema = ShimUtils.getParquetUnshader().unshade(shadedSchema),
      readSchema = StructType(Seq.empty),
      dateRebaseMode = null,
      timestampRebaseMode = null,
      hasInt96Timestamps = false,
      blocksFirstRowIndices = Seq(0L)
    )
    (info, shadedSchema)
  }

  /**
   * Build a `ParquetFileInfoWithBlockMeta` that simulates a split scan task whose blocks
   * begin somewhere in the middle of the file (i.e. `blocksFirstRowIndices` does not start
   * at 0). `firstFileGlobalRowIndex` is the file-global first-row index of the first block
   * in `blockRowCounts`. By default subsequent blocks are placed contiguously after it; when
   * `blockFirstRowIndices` is supplied, its explicit offsets (e.g. across pruned row groups)
   * are used instead and its first element (if non-empty) must match `firstFileGlobalRowIndex`.
   */
  private def createMultiBlockParquetInfo(
      shadedSchema: ShadedMessageType,
      blockRowCounts: Seq[Long],
      firstFileGlobalRowIndex: Long,
      blockFirstRowIndices: Option[Seq[Long]] = None
  ): (ParquetFileInfoWithBlockMeta, ShadedMessageType) = {
    require(
      blockFirstRowIndices.forall(_.headOption.forall(_ == firstFileGlobalRowIndex)),
      s"First element of blockFirstRowIndices ($blockFirstRowIndices) must match " +
        s"firstFileGlobalRowIndex ($firstFileGlobalRowIndex)")
    val blocks = blockRowCounts.map(createBlockMetaData)
    val firstRowIndices = blockFirstRowIndices.getOrElse {
      blockRowCounts.scanLeft(firstFileGlobalRowIndex)(_ + _).dropRight(1)
    }
    require(
      firstRowIndices.length == blockRowCounts.length,
      s"blockFirstRowIndices length (${firstRowIndices.length}) must match " +
        s"blockRowCounts length (${blockRowCounts.length})")
    val info = ParquetFileInfoWithBlockMeta(
      filePath = new Path("/test/file.parquet"),
      blocks = blocks,
      constantValues = InternalRow.empty,
      schema = ShimUtils.getParquetUnshader().unshade(shadedSchema),
      readSchema = StructType(Seq.empty),
      dateRebaseMode = null,
      timestampRebaseMode = null,
      hasInt96Timestamps = false,
      blocksFirstRowIndices = firstRowIndices
    )
    (info, shadedSchema)
  }

  /**
   * Test 1: When file schema exactly matches expected schema, the entire batch passes through.
   * Tests primitive types, arrays, maps, and structs with exact type matching.
   */
  test("PassThrough when schemas match exactly") {
    // Use types that definitely map 1:1 between Parquet and Iceberg
    val longFieldId = 1
    val doubleFieldId = 2
    val boolFieldId = 3
    // Array type
    val arrayFieldId = 10
    val arrayElementId = 11
    // Map type  
    val mapFieldId = 20
    val mapKeyId = 21
    val mapValueId = 22
    // Struct type
    val structFieldId = 30
    val structField1Id = 31
    val structField2Id = 32

    // Build shaded parquet schema - use INT64, DOUBLE, BOOLEAN which map directly
    val longType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(longFieldId).named("long_col")
    val doubleType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.DOUBLE, ShadedRepetition.OPTIONAL)
      .id(doubleFieldId).named("double_col")
    val boolType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.BOOLEAN, ShadedRepetition.OPTIONAL)
      .id(boolFieldId).named("bool_col")

    val arrayElementType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(arrayElementId).named("element")
    val arrayType = ShadedTypes.optionalList().element(arrayElementType)
      .id(arrayFieldId).named("array_col")

    val mapKeyType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.REQUIRED)
      .id(mapKeyId).named("key")
    val mapValueType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.DOUBLE, ShadedRepetition.OPTIONAL)
      .id(mapValueId).named("value")
    val mapType = ShadedTypes.optionalMap().key(mapKeyType).value(mapValueType)
      .id(mapFieldId).named("map_col")

    val structField1 =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(structField1Id).named("x")
    val structField2 =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.DOUBLE, ShadedRepetition.OPTIONAL)
      .id(structField2Id).named("y")
    val structType = ShadedTypes.optionalGroup().addField(structField1).addField(structField2)
      .id(structFieldId).named("struct_col")

    val parquetSchema = new ShadedMessageType("test",
      Seq(longType, doubleType, boolType, arrayType, mapType, structType).asJava)

    // Build expected Iceberg schema with exact same types
    val expectedSchema = new Schema(
      Types.NestedField.optional(longFieldId, "long_col", Types.LongType.get()),
      Types.NestedField.optional(doubleFieldId, "double_col", Types.DoubleType.get()),
      Types.NestedField.optional(boolFieldId, "bool_col", Types.BooleanType.get()),
      Types.NestedField.optional(arrayFieldId, "array_col",
        Types.ListType.ofOptional(arrayElementId, Types.LongType.get())),
      Types.NestedField.optional(mapFieldId, "map_col",
      Types.MapType.ofOptional(
        mapKeyId,
        mapValueId,
        Types.LongType.get(),
        Types.DoubleType.get())),
      Types.NestedField.optional(structFieldId, "struct_col",
        Types.StructType.of(
          Types.NestedField.optional(structField1Id, "x", Types.LongType.get()),
          Types.NestedField.optional(structField2Id, "y", Types.DoubleType.get())
        ))
    )

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)

    // When all types match exactly, the entire batch passes through
    assert(processor.displayActionPlan() == "PassThrough")
  }

  /**
   * Test 2: Comprehensive test with all kinds of operations:
   * - PassThrough columns for primitives AND complex types (struct, list, map)
   * - Type promotion (INT -> LONG, FLOAT -> DOUBLE, BINARY -> STRING)
   * - FetchConstant for partition columns
   * - FillNull for missing optional columns
   * - FetchFilePath for _file metadata column
   * - FetchRowPosition for _pos metadata column
   * - Nested type transformations with deep nesting:
   *   - array<struct> with field promotion
   *   - struct containing array with element promotion
   *   - map with key/value promotion
   *   - struct with mixed passthrough and promoted fields
   */
  test("All operations: passthrough, promotion, constants, metadata, deeply nested types") {
    // === Passthrough primitive columns (exact match, no transformation needed) ===
    val ptLongId = 1      // INT64 -> LONG (passthrough)
    val ptDoubleId = 2    // DOUBLE -> DOUBLE (passthrough)

    // === Passthrough complex columns (entire complex type matches exactly) ===
    // Passthrough list: array<INT64> -> array<LONG>
    val ptListId = 50
    val ptListElementId = 51
    // Passthrough map: map<INT64, DOUBLE> -> map<LONG, DOUBLE>
    val ptMapId = 60
    val ptMapKeyId = 61
    val ptMapValueId = 62
    // Passthrough struct: struct<x: INT64, y: DOUBLE> -> struct<x: LONG, y: DOUBLE>
    val ptStructId = 70
    val ptStructFieldXId = 71
    val ptStructFieldYId = 72

    // === Type promotion columns ===
    val promoIntId = 3    // INT32 -> LONG (promotion)
    val promoFloatId = 4  // FLOAT -> DOUBLE (promotion)
    val promoBinaryId = 5 // BINARY -> STRING (promotion)

    // === Generated columns ===
    val constColId = 6    // Missing, has constant value
    val missingColId = 7  // Missing, optional -> FillNull
    val filePathId = MetadataColumns.FILE_PATH.fieldId()
    val rowPosId = MetadataColumns.ROW_POSITION.fieldId()

    // === Deeply nested: array<struct<a: INT32->LONG, b: INT64 (passthrough)>> ===
    val arrayOfStructId = 100
    val arrayOfStructElementId = 101
    val aosFieldAId = 102  // INT32 -> LONG (promotion)
    val aosFieldBId = 103  // INT64 -> LONG (passthrough)

    // === Deeply nested: struct<x: array<INT32->LONG>, y: DOUBLE (passthrough)> ===
    val structWithArrayId = 200
    val swaFieldXId = 201
    val swaArrayElementId = 202  // INT32 -> LONG (promotion)
    val swaFieldYId = 203        // DOUBLE -> DOUBLE (passthrough)

    // === Map with key promotion, value passthrough ===
    val mapId = 300
    val mapKeyId = 301    // BINARY -> STRING (promotion)
    val mapValueId = 302  // DOUBLE -> DOUBLE (passthrough)

    // === Struct with mixed: one field passthrough, one field promotion ===
    val mixedStructId = 400
    val msFieldAId = 401  // INT64 -> LONG (passthrough)
    val msFieldBId = 402  // INT32 -> LONG (promotion)

    // Build shaded parquet schema
    val ptLongType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(ptLongId).named("pt_long")
    val ptDoubleType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.DOUBLE, ShadedRepetition.OPTIONAL)
      .id(ptDoubleId).named("pt_double")

    // Passthrough list: array<INT64>
    val ptListElement =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(ptListElementId).named("element")
    val ptListType = ShadedTypes.optionalList().element(ptListElement)
      .id(ptListId).named("pt_list")

    // Passthrough map: map<INT64, DOUBLE>
    val ptMapKey =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.REQUIRED)
      .id(ptMapKeyId).named("key")
    val ptMapValue =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.DOUBLE, ShadedRepetition.OPTIONAL)
      .id(ptMapValueId).named("value")
    val ptMapType = ShadedTypes.optionalMap().key(ptMapKey).value(ptMapValue)
      .id(ptMapId).named("pt_map")

    // Passthrough struct: struct<x: INT64, y: DOUBLE>
    val ptStructFieldX =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(ptStructFieldXId).named("x")
    val ptStructFieldY =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.DOUBLE, ShadedRepetition.OPTIONAL)
      .id(ptStructFieldYId).named("y")
    val ptStructType = ShadedTypes.optionalGroup().addField(ptStructFieldX).addField(ptStructFieldY)
      .id(ptStructId).named("pt_struct")

    val promoIntType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT32, ShadedRepetition.OPTIONAL)
      .id(promoIntId).named("promo_int")
    val promoFloatType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.FLOAT, ShadedRepetition.OPTIONAL)
      .id(promoFloatId).named("promo_float")
    val promoBinaryType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.BINARY, ShadedRepetition.OPTIONAL)
      .id(promoBinaryId).named("promo_binary")

    // array<struct<a: INT32, b: INT64>>
    val aosFieldA = ShadedTypes.primitive(ShadedPrimitiveTypeName.INT32, ShadedRepetition.OPTIONAL)
      .id(aosFieldAId).named("a")
    val aosFieldB = ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(aosFieldBId).named("b")
    val aosStructElement = ShadedTypes.optionalGroup().addField(aosFieldA).addField(aosFieldB)
      .id(arrayOfStructElementId).named("element")
    val arrayOfStructType = ShadedTypes.optionalList().element(aosStructElement)
      .id(arrayOfStructId).named("array_of_struct")

    // struct<x: array<INT32>, y: DOUBLE>
    val swaArrayElement =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT32, ShadedRepetition.OPTIONAL)
      .id(swaArrayElementId).named("element")
    val swaFieldX = ShadedTypes.optionalList().element(swaArrayElement)
      .id(swaFieldXId).named("x")
    val swaFieldY = ShadedTypes.primitive(ShadedPrimitiveTypeName.DOUBLE, ShadedRepetition.OPTIONAL)
      .id(swaFieldYId).named("y")
    val structWithArrayType = ShadedTypes.optionalGroup().addField(swaFieldX).addField(swaFieldY)
      .id(structWithArrayId).named("struct_with_array")

    // map<BINARY, DOUBLE>
    val mapKeyType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.BINARY, ShadedRepetition.REQUIRED)
      .id(mapKeyId).named("key")
    val mapValueType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.DOUBLE, ShadedRepetition.OPTIONAL)
      .id(mapValueId).named("value")
    val mapType = ShadedTypes.optionalMap().key(mapKeyType).value(mapValueType)
      .id(mapId).named("map_col")

    // struct<a: INT64, b: INT32>
    val msFieldA = ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(msFieldAId).named("a")
    val msFieldB = ShadedTypes.primitive(ShadedPrimitiveTypeName.INT32, ShadedRepetition.OPTIONAL)
      .id(msFieldBId).named("b")
    val mixedStructType = ShadedTypes.optionalGroup().addField(msFieldA).addField(msFieldB)
      .id(mixedStructId).named("mixed_struct")

    val parquetSchema = new ShadedMessageType("test", Seq(
      ptLongType, ptDoubleType, ptListType, ptMapType, ptStructType,
      promoIntType, promoFloatType, promoBinaryType,
      arrayOfStructType, structWithArrayType, mapType, mixedStructType).asJava)

    // Build expected Iceberg schema
    val defaultField = fieldWithDefaults(
      500, "default_col", Types.IntegerType.get(), required = true,
      initialDefault = Some(Int.box(7)))
    val baseSchema = new Schema(
      // Passthrough primitive columns
      Types.NestedField.optional(ptLongId, "pt_long", Types.LongType.get()),
      Types.NestedField.optional(ptDoubleId, "pt_double", Types.DoubleType.get()),
      // Passthrough complex columns (entire type matches exactly)
      Types.NestedField.optional(ptListId, "pt_list",
        Types.ListType.ofOptional(ptListElementId, Types.LongType.get())),
      Types.NestedField.optional(ptMapId, "pt_map",
        Types.MapType.ofOptional(ptMapKeyId, ptMapValueId,
          Types.LongType.get(), Types.DoubleType.get())),
      Types.NestedField.optional(ptStructId, "pt_struct",
        Types.StructType.of(
          Types.NestedField.optional(ptStructFieldXId, "x", Types.LongType.get()),
          Types.NestedField.optional(ptStructFieldYId, "y", Types.DoubleType.get())
        )),
      // Promotion columns
      Types.NestedField.optional(promoIntId, "promo_int", Types.LongType.get()),
      Types.NestedField.optional(promoFloatId, "promo_float", Types.DoubleType.get()),
      Types.NestedField.optional(promoBinaryId, "promo_binary", Types.StringType.get()),
      // Generated columns
      Types.NestedField.optional(constColId, "partition_col", Types.LongType.get()),
      Types.NestedField.optional(missingColId, "missing_col", Types.StringType.get()),
      Types.NestedField.optional(filePathId, "_file", Types.StringType.get()),
      Types.NestedField.optional(rowPosId, "_pos", Types.LongType.get()),
      // array<struct<a: LONG, b: LONG>> - element struct has mixed passthrough/promotion
      Types.NestedField.optional(arrayOfStructId, "array_of_struct",
        Types.ListType.ofOptional(arrayOfStructElementId,
          Types.StructType.of(
            Types.NestedField.optional(aosFieldAId, "a", Types.LongType.get()),
            Types.NestedField.optional(aosFieldBId, "b", Types.LongType.get())
          ))),
      // struct<x: array<LONG>, y: DOUBLE> - has nested list with promotion
      Types.NestedField.optional(structWithArrayId, "struct_with_array",
        Types.StructType.of(
          Types.NestedField.optional(swaFieldXId, "x",
            Types.ListType.ofOptional(swaArrayElementId, Types.LongType.get())),
          Types.NestedField.optional(swaFieldYId, "y", Types.DoubleType.get())
        )),
      // map<STRING, DOUBLE> - key promoted, value passthrough
      Types.NestedField.optional(mapId, "map_col",
        Types.MapType.ofOptional(mapKeyId, mapValueId,
          Types.StringType.get(), Types.DoubleType.get())),
      // struct<a: LONG (passthrough), b: LONG (promotion)>
      Types.NestedField.optional(mixedStructId, "mixed_struct",
        Types.StructType.of(
          Types.NestedField.optional(msFieldAId, "a", Types.LongType.get()),
          Types.NestedField.optional(msFieldBId, "b", Types.LongType.get())
        ))
    )

    val expectedSchema = new Schema(
      (baseSchema.columns().asScala ++ defaultField).asJava)

    val idToConstant = new JHashMap[Integer, Any]()
    idToConstant.put(constColId, 42L)

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      idToConstant,
      expectedSchema,
      shadedSchema,
      Map.empty)

    val expected =
      """ProcessStruct
        |  pt_long (input[0]):
        |    PassThrough
        |  pt_double (input[1]):
        |    PassThrough
        |  pt_list (input[2]):
        |    PassThrough
        |  pt_map (input[3]):
        |    PassThrough
        |  pt_struct (input[4]):
        |    PassThrough
        |  promo_int (input[5]):
        |    UpCast(int -> bigint)
        |  promo_float (input[6]):
        |    UpCast(float -> double)
        |  promo_binary (input[7]):
        |    UpCast(binary -> string)
        |  partition_col (generated):
        |    FetchConstant(fieldId=6, bigint)
        |  missing_col (generated):
        |    FillNull(string)
        |  _file (generated):
        |    FetchFilePath
        |  _pos (generated):
        |    FetchRowPosition
        |  array_of_struct (input[8]):
        |    ProcessList
        |      element:
        |        ProcessStruct
        |          field[0] (input[0]):
        |            UpCast(int -> bigint)
        |          field[1] (input[1]):
        |            PassThrough
        |  struct_with_array (input[9]):
        |    ProcessStruct
        |      field[0] (input[0]):
        |        ProcessList
        |          element:
        |            UpCast(int -> bigint)
        |      field[1] (input[1]):
        |        PassThrough
        |  map_col (input[10]):
        |    ProcessMap
        |      key:
        |        UpCast(binary -> string)
        |      value:
        |        PassThrough
        |  mixed_struct (input[11]):
        |    ProcessStruct
        |      field[0] (input[0]):
        |        PassThrough
        |      field[1] (input[1]):
        |        UpCast(int -> bigint)""".stripMargin

    val defaultPlan = defaultField.map(_ =>
      "\n  default_col (generated):\n    FillDefault(fieldId=500, int)").getOrElse("")
    assert(processor.displayActionPlan() == expected + defaultPlan)

    // Exercise FillDefault as well as planning it. Older runtimes still run the other actions.
    defaultField.foreach { field =>
      val emptySchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
      val (info, shaded) = createParquetInfo(emptySchema)
      val defaultProcessor = new GpuParquetReaderPostProcessor(
        info, new JHashMap[Integer, Any](), new Schema(field), shaded, Map.empty)
      withResource(defaultProcessor.process(new ColumnarBatch(
          Array.empty[org.apache.spark.sql.vectorized.ColumnVector], 3))) { output =>
        assert(output.numRows() == 3)
        assert(output.numCols() == 1)
        withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
          (0 until output.numRows()).foreach(row => assert(host.getBase.getInt(row) == 7))
        }
      }
    }
  }

  /**
   * Test 3: Error when required field is missing from file schema.
   */
  test("Throws exception for missing required field") {
    val col1Id = 1
    val col2Id = 2  // Required but missing from file

    val col1Type: ShadedType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(col1Id).named("col1")
    val parquetSchema = new ShadedMessageType("test", Seq(col1Type).asJava)

    val expectedSchema = new Schema(
      Types.NestedField.optional(col1Id, "col1", Types.LongType.get()),
      Types.NestedField.required(col2Id, "required_col", Types.StringType.get())
    )

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)
    val ex = intercept[IllegalArgumentException] {
      // The action tree is built lazily, so missing required fields surface when it is accessed.
      processor.displayActionPlan()
    }
    assert(ex.getMessage.contains("Missing required field"))
  }

  test("Throws exception for missing required list field") {
    val listFieldId = 1
    val listElementId = 2

    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.required(listFieldId, "required_list",
        Types.ListType.ofOptional(listElementId, Types.LongType.get()))
    )

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)
    val ex = intercept[IllegalArgumentException] {
      processor.displayActionPlan()
    }
    assert(ex.getMessage.contains("Missing required field"))
  }

  test("Throws exception for missing required map field") {
    val mapFieldId = 1
    val mapKeyId = 2
    val mapValueId = 3

    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.required(mapFieldId, "required_map",
        Types.MapType.ofOptional(
          mapKeyId,
          mapValueId,
          Types.LongType.get(),
          Types.StringType.get()))
    )

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)
    val ex = intercept[IllegalArgumentException] {
      processor.displayActionPlan()
    }
    assert(ex.getMessage.contains("Missing required field"))
  }

  /**
   * Test 4: Process a columnar batch with array type (passthrough, no promotion needed)
   */
  test("Process columnar batch with array<long> passthrough") {
    import com.nvidia.spark.rapids.SpillableColumnarBatch
    import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
    import com.nvidia.spark.rapids.SpillPriorities
    import org.apache.spark.sql.types._

    val arrayFieldId = 1
    val arrayElementId = 2

    // Build shaded parquet schema: array<INT64>
    val arrayElementType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(arrayElementId).named("element")
    val arrayType = ShadedTypes.optionalList().element(arrayElementType)
      .id(arrayFieldId).named("array_col")

    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](arrayType).asJava)

    // Expected schema: array<LONG> (exact match, passthrough)
    val expectedSchema = new Schema(
      Types.NestedField.optional(arrayFieldId, "array_col",
        Types.ListType.ofOptional(arrayElementId, Types.LongType.get()))
    )

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 10)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)

    // Verify action plan is PassThrough (no transformation needed)
    assert(processor.displayActionPlan() == "PassThrough")

    // Create a columnar batch with array<long> data using FuzzerUtils
    import com.nvidia.spark.rapids.FuzzerUtils
    val schema =
      StructType(Array(StructField("array_col", ArrayType(LongType, true), true)))
    val inputBatch = FuzzerUtils.createColumnarBatch(schema, rowCount = 3, seed = 42)
    val spillable = closeOnExcept(inputBatch) { batch =>
      SpillableColumnarBatch(batch, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
    }

    // Process the batch - it should pass through without errors
    withResource(spillable) { _ =>
      withResource(processor.process(spillable.getColumnarBatch())) { outputBatch =>
        // Verify basic properties
        assert(outputBatch.numRows() == 3)
        assert(outputBatch.numCols() == 1)
      }
    }
  }

  /**
   * Test 5: Process a columnar batch with struct type (passthrough)
   */
  test("Process columnar batch with struct<long, double> passthrough") {
    import com.nvidia.spark.rapids.SpillableColumnarBatch
    import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
    import com.nvidia.spark.rapids.SpillPriorities
    import org.apache.spark.sql.types._

    val structFieldId = 1
    val fieldAId = 2
    val fieldBId = 3

    // Build shaded parquet schema: struct<a: INT64, b: DOUBLE>
    val fieldA =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(fieldAId).named("a")
    val fieldB =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.DOUBLE, ShadedRepetition.OPTIONAL)
      .id(fieldBId).named("b")
    val structType =
      ShadedTypes.optionalGroup().addField(fieldA).addField(fieldB)
      .id(structFieldId).named("struct_col")

    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](structType).asJava)

    // Expected schema: struct<a: LONG, b: DOUBLE> (exact match, passthrough)
    val expectedSchema = new Schema(
      Types.NestedField.optional(structFieldId, "struct_col",
        Types.StructType.of(
          Types.NestedField.optional(fieldAId, "a", Types.LongType.get()),
          Types.NestedField.optional(fieldBId, "b", Types.DoubleType.get())
        ))
    )

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 10)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)

    // Verify action plan is PassThrough
    assert(processor.displayActionPlan() == "PassThrough")

    // Create a columnar batch with struct<long, double> data using FuzzerUtils
    import com.nvidia.spark.rapids.FuzzerUtils
    val schema = StructType(Array(StructField(
      "struct_col",
      StructType(Seq(
        StructField("a", LongType, true),
        StructField("b", DoubleType, true)
      )),
      true)))
    val inputBatch = FuzzerUtils.createColumnarBatch(schema, rowCount = 2, seed = 42)
    val spillable = closeOnExcept(inputBatch) { batch =>
      SpillableColumnarBatch(batch, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
    }

    // Process the batch - it should pass through without errors
    withResource(spillable) { _ =>
      withResource(processor.process(spillable.getColumnarBatch())) { outputBatch =>
        // Verify basic properties
        assert(outputBatch.numRows() == 2)
        assert(outputBatch.numCols() == 1)
      }
    }
  }

  /**
   * Test 6: Process a columnar batch with map type (passthrough)
   */
  test("Process columnar batch with map<long, double> passthrough") {
    import com.nvidia.spark.rapids.SpillableColumnarBatch
    import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
    import com.nvidia.spark.rapids.SpillPriorities
    import org.apache.spark.sql.types._

    val mapFieldId = 1
    val mapKeyId = 2
    val mapValueId = 3

    // Build shaded parquet schema: map<INT64, DOUBLE>
    val mapKeyType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.REQUIRED)
      .id(mapKeyId).named("key")
    val mapValueType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.DOUBLE, ShadedRepetition.OPTIONAL)
      .id(mapValueId).named("value")
    val mapType = ShadedTypes.optionalMap().key(mapKeyType).value(mapValueType)
      .id(mapFieldId).named("map_col")

    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](mapType).asJava)

    // Expected schema: map<LONG, DOUBLE> (exact match, passthrough)
    val expectedSchema = new Schema(
      Types.NestedField.optional(mapFieldId, "map_col",
        Types.MapType.ofOptional(mapKeyId, mapValueId,
          Types.LongType.get(), Types.DoubleType.get()))
    )

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 10)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)

    // Verify action plan is PassThrough
    assert(processor.displayActionPlan() == "PassThrough")

    // Create a columnar batch with map<long, double> data using FuzzerUtils
    import com.nvidia.spark.rapids.FuzzerUtils
    val schema =
      StructType(Array(StructField("map_col", MapType(LongType, DoubleType, true), true)))
    val inputBatch = FuzzerUtils.createColumnarBatch(schema, rowCount = 2, seed = 42)
    val spillable = closeOnExcept(inputBatch) { batch =>
      SpillableColumnarBatch(batch, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
    }

    // Process the batch - it should pass through without errors
    withResource(spillable) { _ =>
      withResource(processor.process(spillable.getColumnarBatch())) { outputBatch =>
        // Verify basic properties
        assert(outputBatch.numRows() == 2)
        assert(outputBatch.numCols() == 1)
      }
    }
  }

  /**
   * Test 7: Process struct with type promotion (INT32 -> INT64 on a field)
   * This exercises the ProcessStruct code path with non-passthrough transformations
   */
  test("Process columnar batch with struct<int, double> promoted to struct<long, double>") {
    import com.nvidia.spark.rapids.SpillableColumnarBatch
    import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
    import com.nvidia.spark.rapids.GpuColumnVector
    import com.nvidia.spark.rapids.SpillPriorities
    import ai.rapids.cudf.{ColumnVector => CudfColumnVector, DType, HostColumnVector}
    import org.apache.spark.sql.types._

    val structFieldId = 1
    val fieldAId = 2
    val fieldBId = 3

    // Build shaded parquet schema: struct<a: INT32, b: DOUBLE>
    val fieldA = ShadedTypes.primitive(ShadedPrimitiveTypeName.INT32, ShadedRepetition.OPTIONAL)
      .id(fieldAId).named("a")
    val fieldB = ShadedTypes.primitive(ShadedPrimitiveTypeName.DOUBLE, ShadedRepetition.OPTIONAL)
      .id(fieldBId).named("b")
    val structType = ShadedTypes.optionalGroup().addField(fieldA).addField(fieldB)
      .id(structFieldId).named("struct_col")

    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](structType).asJava)

    // Expected schema: struct<a: LONG, b: DOUBLE> (promotion needed for field a)
    val expectedSchema = new Schema(
      Types.NestedField.optional(structFieldId, "struct_col",
        Types.StructType.of(
          Types.NestedField.optional(fieldAId, "a", Types.LongType.get()),
          Types.NestedField.optional(fieldBId, "b", Types.DoubleType.get())
        ))
    )

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 10)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)

    // Verify action plan involves ProcessStruct with UpCast for field a
    val actionPlan = processor.displayActionPlan()
    assert(actionPlan.contains("ProcessStruct"))
    assert(actionPlan.contains("UpCast"))

    val sparkStructType = StructType(Seq(
      StructField("a", IntegerType, true),
      StructField("b", DoubleType, true)
    ))
    def struct(vals: Object*): HostColumnVector.StructData =
      new HostColumnVector.StructData(vals: _*)
    val hostStructType = new HostColumnVector.StructType(
      true,
      new HostColumnVector.BasicType(true, DType.INT32),
      new HostColumnVector.BasicType(true, DType.FLOAT64))
    val inputCol = closeOnExcept(CudfColumnVector.fromStructs(
      hostStructType,
      struct(Integer.valueOf(1), Double.box(1.25)),
      null,
      struct(Integer.valueOf(3), Double.box(3.5)))) { cudfCol =>
      GpuColumnVector.from(cudfCol, sparkStructType)
    }
    val inputBatch = new org.apache.spark.sql.vectorized.ColumnarBatch(Array(inputCol), 3)
    val spillable = closeOnExcept(inputBatch) { batch =>
      SpillableColumnarBatch(batch, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
    }

    // Process the batch - this should exercise ProcessStruct with transformation
    withResource(spillable) { _ =>
      withResource(processor.process(spillable.getColumnarBatch())) { outputBatch =>
        // Verify basic properties
        assert(outputBatch.numRows() == 3)
        assert(outputBatch.numCols() == 1)

        val gpuCol = outputBatch.column(0).asInstanceOf[GpuColumnVector]
        withResource(gpuCol.copyToHost()) { hostCol =>
          assert(!hostCol.getBase.isNull(0))
          assert(hostCol.getBase.isNull(1))
          assert(!hostCol.getBase.isNull(2))
        }

        val cudfCol = gpuCol.getBase
        assert(cudfCol.getNumChildren == 2)
        withResource(cudfCol.getChildColumnView(0)) { child =>
          assert(child.getType.equals(DType.INT64))
        }
        withResource(cudfCol.getChildColumnView(1)) { child =>
          assert(child.getType.equals(DType.FLOAT64))
        }
      }
    }
  }

  test("Missing optional struct is filled with null parent values") {
    import com.nvidia.spark.rapids.Arm.withResource
    import com.nvidia.spark.rapids.GpuColumnVector

    val structFieldId = 1
    val fieldAId = 2
    val fieldBId = 3

    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(structFieldId, "struct_col",
        Types.StructType.of(
          Types.NestedField.optional(fieldAId, "a", Types.LongType.get()),
          Types.NestedField.optional(fieldBId, "b", Types.StringType.get())
        ))
    )

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)

    assert(processor.displayActionPlan().contains("FillNull(struct<"))

    withResource(processor.process(
      new org.apache.spark.sql.vectorized.ColumnarBatch(
        Array.empty[org.apache.spark.sql.vectorized.ColumnVector],
        3))) { outputBatch =>
      assert(outputBatch.numRows() == 3)
      assert(outputBatch.numCols() == 1)

      withResource(outputBatch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
        (0 until outputBatch.numRows()).foreach { i =>
          assert(hostCol.getBase.isNull(i))
        }
      }
    }
  }

  test("Present struct children take precedence over defaults for missing children") {
    val structId = 1
    val presentId = 2
    val defaultId = 3
    val defaultField = fieldWithDefaults(
      defaultId,
      "added",
      Types.IntegerType.get(),
      required = true,
      initialDefault = Some(Int.box(11))).getOrElse {
      cancel("Iceberg runtime does not expose v3 field defaults")
    }

    val presentParquetField =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
        .id(presentId).named("present")
    val parquetStruct = ShadedTypes.optionalGroup().addField(presentParquetField)
      .id(structId).named("s")
    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](parquetStruct).asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(structId, "s", Types.StructType.of(
        Types.NestedField.optional(presentId, "present", Types.LongType.get()),
        defaultField)))
    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)

    assert(processor.displayActionPlan() ==
      s"""ProcessStruct
         |  s (input[0]):
         |    ProcessStruct
         |      field[0] (input[0]):
         |        PassThrough
         |      field[1] (generated):
         |        FillDefault(fieldId=$defaultId, int)""".stripMargin)
  }

  test("Whole-struct constants build a FetchConstant action") {
    val structFieldId = 1
    val fieldAId = 2
    val fieldBId = 3

    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(structFieldId, "struct_col",
        Types.StructType.of(
          Types.NestedField.optional(fieldAId, "a", Types.LongType.get()),
          Types.NestedField.optional(fieldBId, "b", Types.StringType.get())
        ))
    )

    val idToConstant = new JHashMap[Integer, Any]()
    idToConstant.put(structFieldId, null)

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      idToConstant,
      expectedSchema,
      shadedSchema,
      Map.empty)

    assert(processor.displayActionPlan().contains(
      s"FetchConstant(fieldId=$structFieldId, struct<"))
  }

  test("FetchRowPosition emits file-global _pos across multiple blocks") {
    import com.nvidia.spark.rapids.Arm.withResource
    import com.nvidia.spark.rapids.GpuColumnVector
    import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector => SparkColumnVector}

    val rowPosId = MetadataColumns.ROW_POSITION.fieldId()

    // Empty parquet schema: _pos is a generated metadata column, no input column is read
    // from parquet for it.
    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)

    val expectedSchema = new Schema(
      Types.NestedField.optional(rowPosId, "_pos", Types.LongType.get())
    )

    // Simulate a split task whose first block starts at file-global row 500 (this is the
    // scenario the reader.scala fix exists for; before that fix the task-local first-row
    // index would be 0). Two blocks of 500 + 400 rows: file-global rows [500, 999] and
    // [1000, 1399].
    val (parquetInfo, shadedSchema) =
      createMultiBlockParquetInfo(parquetSchema, Seq(500L, 400L), firstFileGlobalRowIndex = 500L)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)

    def emptyBatch(rows: Int): ColumnarBatch =
      new ColumnarBatch(Array.empty[SparkColumnVector], rows)

    // Check every row, not just first/last — a middle-row off-by-one would otherwise slip
    // past, and the cross-block batch below relies on knowing the exact transition row.
    def assertPosRange(batch: ColumnarBatch, expectedStart: Long, expectedEnd: Long): Unit = {
      assert(batch.numRows() == (expectedEnd - expectedStart + 1).toInt)
      assert(batch.numCols() == 1)
      withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
        val base = hostCol.getBase
        var i = 0
        while (i < batch.numRows()) {
          val actual = base.getLong(i)
          val expected = expectedStart + i
          assert(actual == expected,
            s"_pos[$i] expected $expected, got $actual")
          i += 1
        }
      }
    }

    // Batch 1: 300 rows entirely inside block 0 → file-global _pos = 500..799.
    withResource(processor.process(emptyBatch(300))) { batch =>
      assertPosRange(batch, 500L, 799L)
    }

    // Batch 2: 100 rows still inside block 0 (100 rows of block 0 remain after this batch).
    // → file-global _pos = 800..899.
    withResource(processor.process(emptyBatch(100))) { batch =>
      assertPosRange(batch, 800L, 899L)
    }

    // Batch 3: 350 rows straddle the block 0 → block 1 boundary (100 from block 0 + 250 from
    // block 1). This exercises the `if (curRowPos >= curBlockRowEnd)` branch inside the
    // per-row loop in FetchRowPosition.execute — a single process() call that crosses
    // blocks. → file-global _pos = 900..1249.
    withResource(processor.process(emptyBatch(350))) { batch =>
      assertPosRange(batch, 900L, 1249L)
    }

    // Batch 4: 150 rows entirely inside block 1 → file-global _pos = 1250..1399.
    withResource(processor.process(emptyBatch(150))) { batch =>
      assertPosRange(batch, 1250L, 1399L)
    }
  }

  test("Row lineage field IDs use Iceberg reserved IDs") {
    assert(ShimUtils.rowIdFieldId() == 2147483540)
    assert(ShimUtils.lastUpdatedSequenceNumberFieldId() == 2147483539)
  }

  test("FetchRowPosition generates ranges across filtered row-group gaps") {
    import org.apache.spark.sql.vectorized.{ColumnVector => SparkColumnVector}

    val rowPosId = MetadataColumns.ROW_POSITION.fieldId()
    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowPosId, "_pos", Types.LongType.get()))

    // The row group between file positions 600 and 899 was filtered out. The last two
    // selected row groups are adjacent so their position ranges can be coalesced.
    val (parquetInfo, shadedSchema) = createMultiBlockParquetInfo(
      parquetSchema,
      blockRowCounts = Seq(100L, 100L, 50L),
      firstFileGlobalRowIndex = 500L,
      blockFirstRowIndices = Some(Seq(500L, 900L, 1000L)))
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)

    def emptyBatch(rows: Int): ColumnarBatch =
      new ColumnarBatch(Array.empty[SparkColumnVector], rows)

    def assertPositions(batch: ColumnarBatch, expected: Seq[Long]): Unit = {
      assert(batch.numRows() == expected.length)
      withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
        val base = hostCol.getBase
        expected.zipWithIndex.foreach { case (position, index) =>
          assert(base.getLong(index) == position,
            s"_pos[$index] expected $position, got ${base.getLong(index)}")
        }
      }
    }

    // This batch expands two non-contiguous file-position ranges through JNI.
    val gapPlan = processor.planRowPositions(150)
    assert(gapPlan.starts.toSeq == Seq(500L, 900L))
    assert(gapPlan.sizes.toSeq == Seq(100, 50))
    withResource(processor.process(emptyBatch(150))) { batch =>
      assertPositions(batch, (500L until 600L) ++ (900L until 950L))
    }

    // This batch crosses two adjacent selected row groups and coalesces into one range.
    val coalescedPlan = processor.planRowPositions(100)
    assert(coalescedPlan.starts.toSeq == Seq(950L))
    assert(coalescedPlan.sizes.toSeq == Seq(100))
    withResource(processor.process(emptyBatch(100))) { batch =>
      assertPositions(batch, 950L until 1050L)
    }
  }

  test("Row lineage directly generates inherited IDs across row-group gaps") {
    import org.apache.spark.sql.vectorized.{ColumnVector => SparkColumnVector}

    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()))
    val constants = new JHashMap[Integer, Any]()
    constants.put(rowIdFieldId, 1000L)

    val (parquetInfo, shadedSchema) = createMultiBlockParquetInfo(
      parquetSchema,
      blockRowCounts = Seq(100L, 100L, 50L),
      firstFileGlobalRowIndex = 500L,
      blockFirstRowIndices = Some(Seq(500L, 900L, 1000L)))
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)

    def emptyBatch(rows: Int): ColumnarBatch =
      new ColumnarBatch(Array.empty[SparkColumnVector], rows)

    def assertRowIds(batch: ColumnarBatch, expected: Seq[Long]): Unit = {
      assert(batch.numRows() == expected.length)
      withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
        val base = hostCol.getBase
        expected.zipWithIndex.foreach { case (rowId, index) =>
          assert(base.getLong(index) == rowId,
            s"_row_id[$index] expected $rowId, got ${base.getLong(index)}")
        }
      }
    }

    // Generate row IDs directly from first_row_id + file position, including a filtered gap.
    val gapPlan = processor.planRowPositions(150)
    assert(gapPlan.starts.toSeq == Seq(500L, 900L))
    assert(gapPlan.sizes.toSeq == Seq(100, 50))
    withResource(processor.process(emptyBatch(150))) { batch =>
      assertRowIds(batch, (1500L until 1600L) ++ (1900L until 1950L))
    }

    // Adjacent position ranges are coalesced into one direct GPU sequence.
    val coalescedPlan = processor.planRowPositions(100)
    assert(coalescedPlan.starts.toSeq == Seq(950L))
    assert(coalescedPlan.sizes.toSeq == Seq(100))
    withResource(processor.process(emptyBatch(100))) { batch =>
      assertRowIds(batch, 1950L until 2050L)
    }
  }

  test("Row position planning skips empty row groups") {
    import org.apache.spark.sql.vectorized.{ColumnVector => SparkColumnVector}

    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedPositions = Seq(500L, 501L, 900L, 901L, 902L)

    def emptyBatch(rows: Int): ColumnarBatch =
      new ColumnarBatch(Array.empty[SparkColumnVector], rows)

    def assertValues(
        fieldId: Int,
        fieldName: String,
        offset: Long,
        includeConstant: Boolean): Unit = {
      val expectedSchema = new Schema(
        Types.NestedField.optional(fieldId, fieldName, Types.LongType.get()))
      val constants = new JHashMap[Integer, Any]()
      if (includeConstant) {
        constants.put(fieldId, offset)
      }
      val (parquetInfo, shadedSchema) = createMultiBlockParquetInfo(
        parquetSchema,
        blockRowCounts = Seq(0L, 2L, 0L, 3L),
        firstFileGlobalRowIndex = 500L,
        blockFirstRowIndices = Some(Seq(500L, 500L, 900L, 900L)))
      val processor = new GpuParquetReaderPostProcessor(
        parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)

      withResource(processor.process(emptyBatch(0))) { batch =>
        assert(batch.numRows() == 0)
      }
      withResource(processor.process(emptyBatch(expectedPositions.length))) { batch =>
        assert(batch.numRows() == expectedPositions.length)
        withResource(batch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
          val actual = (0 until batch.numRows()).map(i => hostCol.getBase.getLong(i))
          assert(actual == expectedPositions.map(_ + offset))
        }
      }
      withResource(processor.process(emptyBatch(0))) { batch =>
        assert(batch.numRows() == 0)
      }

      // A fully pruned file has no blocks; the numRows == 0 early return must handle it safely.
      val (emptyFileInfo, emptyFileSchema) = createMultiBlockParquetInfo(
        parquetSchema,
        blockRowCounts = Seq.empty,
        firstFileGlobalRowIndex = 0L,
        blockFirstRowIndices = Some(Seq.empty))
      val emptyFileProcessor = new GpuParquetReaderPostProcessor(
        emptyFileInfo, constants, expectedSchema, emptyFileSchema, Map.empty)
      val emptyPlan = emptyFileProcessor.planRowPositions(0)
      assert(emptyPlan.starts.isEmpty && emptyPlan.sizes.isEmpty && emptyPlan.maxPosition == -1L)
      withResource(emptyFileProcessor.process(emptyBatch(0))) { batch =>
        assert(batch.numRows() == 0)
      }
    }

    assertValues(MetadataColumns.ROW_POSITION.fieldId(), "_pos", offset = 0L,
      includeConstant = false)
    if (supportsRowLineageInheritance) {
      assertValues(ShimUtils.rowIdFieldId(), "_row_id", offset = 1000L,
        includeConstant = true)
    }
  }

  test("Row lineage reuses file-global positions and materializes missing columns") {
    import org.apache.spark.sql.vectorized.{ColumnVector => SparkColumnVector}

    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val sequenceFieldId = ShimUtils.lastUpdatedSequenceNumberFieldId()

    val rowPosFieldId = MetadataColumns.ROW_POSITION.fieldId()
    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()),
      Types.NestedField.optional(rowPosFieldId, "_pos", Types.LongType.get()),
      Types.NestedField.optional(sequenceFieldId, "_last_updated_sequence_number",
        Types.LongType.get()))
    val constants = new JHashMap[Integer, Any]()
    constants.put(rowIdFieldId, 1000L)
    constants.put(sequenceFieldId, 7L)

    val (parquetInfo, shadedSchema) =
      createMultiBlockParquetInfo(parquetSchema, Seq(500L), firstFileGlobalRowIndex = 500L)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)

    assert(processor.displayActionPlan().contains("InheritRowId"))
    assert(processor.displayActionPlan().contains("InheritLastUpdatedSequenceNumber"))

    withResource(processor.process(
      new ColumnarBatch(Array.empty[SparkColumnVector], 0))) { output =>
      assert(output.numRows() == 0)
      assert(output.numCols() == 3)
    }

    val emptyBatch = new ColumnarBatch(Array.empty[SparkColumnVector], 4)
    withResource(processor.process(emptyBatch)) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { rowIds =>
        withResource(output.column(1).asInstanceOf[GpuColumnVector].copyToHost()) { positions =>
          withResource(output.column(2).asInstanceOf[GpuColumnVector].copyToHost()) { sequences =>
            (0 until output.numRows()).foreach { i =>
              // `_row_id` is evaluated before `_pos`; sharing the cached vector prevents the
              // second action from advancing file positions a second time.
              assert(rowIds.getBase.getLong(i) == 1500L + i)
              assert(positions.getBase.getLong(i) == 500L + i)
              assert(sequences.getBase.getLong(i) == 7L)
            }
          }
        }
      }
    }
  }

  test("Row lineage fills physical nulls and preserves physical values") {
    import ai.rapids.cudf.{ColumnVector => CudfColumnVector}
    import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
    import com.nvidia.spark.rapids.GpuColumnVector
    import org.apache.spark.sql.types.LongType
    import org.apache.spark.sql.vectorized.ColumnarBatch

    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val sequenceFieldId = ShimUtils.lastUpdatedSequenceNumberFieldId()

    val rowIdType = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(rowIdFieldId).named("_row_id")
    val sequenceType = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(sequenceFieldId).named("_last_updated_sequence_number")
    val parquetSchema = new ShadedMessageType(
      "test", Seq[ShadedType](rowIdType, sequenceType).asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()),
      Types.NestedField.optional(sequenceFieldId, "_last_updated_sequence_number",
        Types.LongType.get()))
    val constants = new JHashMap[Integer, Any]()
    constants.put(rowIdFieldId, 1000L)
    constants.put(sequenceFieldId, 7L)
    val (parquetInfo, shadedSchema) =
      createMultiBlockParquetInfo(parquetSchema, Seq(3L), firstFileGlobalRowIndex = 500L)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)

    val rowIds = closeOnExcept(CudfColumnVector.fromBoxedLongs(null, 900L, null)) { cudf =>
      GpuColumnVector.from(cudf, LongType)
    }
    val sequences = closeOnExcept(CudfColumnVector.fromBoxedLongs(null, 3L, null)) { cudf =>
      GpuColumnVector.from(cudf, LongType)
    }
    val input = new ColumnarBatch(Array(rowIds, sequences), 3)

    withResource(processor.process(input)) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { actualRowIds =>
        withResource(output.column(1).asInstanceOf[GpuColumnVector].copyToHost()) { actualSeqs =>
          assert((0 until 3).map(i => actualRowIds.getBase.getLong(i)) ==
            Seq(1500L, 900L, 1502L))
          assert((0 until 3).map(i => actualSeqs.getBase.getLong(i)) == Seq(7L, 3L, 7L))
        }
      }
    }
  }

  test("Physical row IDs advance inheritance positions across batches") {
    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val rowIdType = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(rowIdFieldId).named("_row_id")
    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](rowIdType).asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()))
    val constants = new JHashMap[Integer, Any]()
    constants.put(rowIdFieldId, 1000L)
    val (parquetInfo, shadedSchema) =
      createMultiBlockParquetInfo(parquetSchema, Seq(6L), firstFileGlobalRowIndex = 500L)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)

    def processAndCheck(inputValues: Seq[java.lang.Long], expected: Seq[Long]): Unit = {
      val rowIds = closeOnExcept(CudfColumnVector.fromBoxedLongs(inputValues: _*)) { cudf =>
        GpuColumnVector.from(cudf, LongType)
      }
      val input = new ColumnarBatch(Array(rowIds), inputValues.length)
      withResource(processor.process(input)) { output =>
        withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { actual =>
          assert(expected.indices.map(i => actual.getBase.getLong(i)) == expected)
        }
      }
    }

    // Even when no values need inheritance, the first batch must advance position state.
    processAndCheck(
      Seq[java.lang.Long](900L, 901L, 902L), Seq(900L, 901L, 902L))
    processAndCheck(
      Seq[java.lang.Long](null, 904L, null), Seq(1503L, 904L, 1505L))
  }

  test("Physical non-null row IDs share _pos and enforce overflow across batches") {
    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val rowPosFieldId = MetadataColumns.ROW_POSITION.fieldId()
    val rowIdType = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(rowIdFieldId).named("_row_id")
    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](rowIdType).asJava)
    val rowIdField = Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get())
    val rowPosField = Types.NestedField.optional(rowPosFieldId, "_pos", Types.LongType.get())

    def physicalRowIdBatch(values: Seq[java.lang.Long]): ColumnarBatch = {
      val rowIds = closeOnExcept(CudfColumnVector.fromBoxedLongs(values: _*)) { cudf =>
        GpuColumnVector.from(cudf, LongType)
      }
      new ColumnarBatch(Array(rowIds), values.length)
    }

    val schemas = Seq(
      (new Schema(rowIdField, rowPosField), 0, 1),
      (new Schema(rowPosField, rowIdField), 1, 0))
    schemas.foreach { case (expectedSchema, rowIdColIdx, posColIdx) =>
      val constants = new JHashMap[Integer, Any]()
      constants.put(rowIdFieldId, 1000L)
      val (parquetInfo, shadedSchema) = createMultiBlockParquetInfo(
        parquetSchema,
        blockRowCounts = Seq(2L, 3L),
        firstFileGlobalRowIndex = 500L,
        blockFirstRowIndices = Some(Seq(500L, 900L)))
      val processor = new GpuParquetReaderPostProcessor(
        parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)

      withResource(processor.process(
        physicalRowIdBatch(Seq[java.lang.Long](10L, 11L)))) { output =>
        withResource(output.column(rowIdColIdx).asInstanceOf[GpuColumnVector].copyToHost()) { ids =>
          assert((0 until 2).map(i => ids.getBase.getLong(i)) == Seq(10L, 11L))
        }
        withResource(output.column(posColIdx).asInstanceOf[GpuColumnVector].copyToHost()) { pos =>
          assert((0 until 2).map(i => pos.getBase.getLong(i)) == Seq(500L, 501L))
        }
      }

      withResource(processor.process(
        physicalRowIdBatch(Seq[java.lang.Long](null, 20L, null)))) { output =>
        withResource(output.column(rowIdColIdx).asInstanceOf[GpuColumnVector].copyToHost()) { ids =>
          assert((0 until 3).map(i => ids.getBase.getLong(i)) == Seq(1900L, 20L, 1902L))
        }
        withResource(output.column(posColIdx).asInstanceOf[GpuColumnVector].copyToHost()) { pos =>
          assert((0 until 3).map(i => pos.getBase.getLong(i)) == Seq(900L, 901L, 902L))
        }
      }

      // Shared physical non-null `_row_id` + `_pos` enforces 64-bit overflow in both orders,
      // and first_row_id == 0L shares positions without GPU addition.
      val maxSharedPos = 902L
      val exactSharedMaxFirstRowId = Long.MaxValue - maxSharedPos
      def newSharedProcessor(firstRowId: Long): GpuParquetReaderPostProcessor = {
        val c = new JHashMap[Integer, Any]()
        c.put(rowIdFieldId, firstRowId)
        val (pInfo, sSchema) = createMultiBlockParquetInfo(
          parquetSchema,
          blockRowCounts = Seq(2L, 3L),
          firstFileGlobalRowIndex = 500L,
          blockFirstRowIndices = Some(Seq(500L, 900L)))
        new GpuParquetReaderPostProcessor(pInfo, c, expectedSchema, sSchema, Map.empty)
      }

      val sharedNonNullIds = Seq[java.lang.Long](10L, 11L, 12L, 13L, 14L)
      withResource(newSharedProcessor(exactSharedMaxFirstRowId).process(
        physicalRowIdBatch(sharedNonNullIds))) { output =>
        withResource(output.column(rowIdColIdx).asInstanceOf[GpuColumnVector].copyToHost()) { ids =>
          assert((0 until 5).map(i => ids.getBase.getLong(i)) == Seq(10L, 11L, 12L, 13L, 14L))
        }
        withResource(output.column(posColIdx).asInstanceOf[GpuColumnVector].copyToHost()) { pos =>
          assert((0 until 5).map(i => pos.getBase.getLong(i)) == Seq(500L, 501L, 900L, 901L, 902L))
        }
      }
      val sharedOverflow = intercept[ArithmeticException] {
        newSharedProcessor(exactSharedMaxFirstRowId + 1L).process(
          physicalRowIdBatch(sharedNonNullIds))
      }
      assert(sharedOverflow.getMessage.contains("Iceberg row ID overflow"))
      assert(sharedOverflow.getMessage.contains(s"_pos=$maxSharedPos"))

      // first_row_id == 0L with all-null physical `_row_id` + `_pos` shares positions directly.
      withResource(newSharedProcessor(0L).process(
        physicalRowIdBatch(Seq[java.lang.Long](null, null, null, null, null)))) { output =>
        withResource(output.column(rowIdColIdx).asInstanceOf[GpuColumnVector].copyToHost()) { ids =>
          assert((0 until 5).map(i => ids.getBase.getLong(i)) == Seq(500L, 501L, 900L, 901L, 902L))
        }
        withResource(output.column(posColIdx).asInstanceOf[GpuColumnVector].copyToHost()) { pos =>
          assert((0 until 5).map(i => pos.getBase.getLong(i)) == Seq(500L, 501L, 900L, 901L, 902L))
        }
      }
    }

    // Physical non-null `_row_id`-only batches still enforce the 64-bit overflow check.
    val rowIdOnlySchema = new Schema(rowIdField)
    val maxPos = 902L
    val exactMaxFirstRowId = Long.MaxValue - maxPos
    def newRowIdOnlyProcessor(firstRowId: Long): GpuParquetReaderPostProcessor = {
      val constants = new JHashMap[Integer, Any]()
      constants.put(rowIdFieldId, firstRowId)
      val (parquetInfo, shadedSchema) = createMultiBlockParquetInfo(
        parquetSchema,
        blockRowCounts = Seq(2L, 3L),
        firstFileGlobalRowIndex = 500L,
        blockFirstRowIndices = Some(Seq(500L, 900L)))
      new GpuParquetReaderPostProcessor(
        parquetInfo, constants, rowIdOnlySchema, shadedSchema, Map.empty)
    }

    val nonNullIds = Seq[java.lang.Long](10L, 11L, 12L, 13L, 14L)
    withResource(newRowIdOnlyProcessor(exactMaxFirstRowId).process(
      physicalRowIdBatch(nonNullIds))) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { ids =>
        assert((0 until 5).map(i => ids.getBase.getLong(i)) == Seq(10L, 11L, 12L, 13L, 14L))
      }
    }
    val directOverflow = intercept[ArithmeticException] {
      newRowIdOnlyProcessor(exactMaxFirstRowId + 1L).process(physicalRowIdBatch(nonNullIds))
    }
    assert(directOverflow.getMessage.contains("Iceberg row ID overflow"))
    assert(directOverflow.getMessage.contains(s"_pos=$maxPos"))

    // Native deletion-vector path with physical `_row_id` (non-null overflow, mixed nulls, and
    // all-null with first_row_id == 0L).
    val nativePositions = Seq(0L, 2L, 5L)
    val nativeMaxPos = nativePositions.last
    val exactNativeMaxFirstRowId = Long.MaxValue - nativeMaxPos
    def newNativeDvProcessor(firstRowId: Long): GpuParquetReaderPostProcessor = {
      val constants = new JHashMap[Integer, Any]()
      constants.put(rowIdFieldId, firstRowId)
      val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 6)
      new GpuParquetReaderPostProcessor(
        parquetInfo,
        constants,
        rowIdOnlySchema,
        GpuIcebergParquetReaderUtils.withNativeRowIndex(shadedSchema),
        Map.empty)
    }
    def nativeDvPhysicalBatch(values: Seq[java.lang.Long]): ColumnarBatch = {
      val rowPositions = closeOnExcept(CudfColumnVector.fromLongs(nativePositions: _*)) { col =>
        GpuColumnVector.from(col, LongType)
      }
      val rowIds = closeOnExcept(rowPositions) { _ =>
        closeOnExcept(CudfColumnVector.fromBoxedLongs(values: _*)) { col =>
          GpuColumnVector.from(col, LongType)
        }
      }
      new ColumnarBatch(Array(rowPositions, rowIds), values.length)
    }

    withResource(newNativeDvProcessor(exactNativeMaxFirstRowId).process(
      nativeDvPhysicalBatch(Seq[java.lang.Long](30L, 31L, 32L)))) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { ids =>
        assert((0 until 3).map(i => ids.getBase.getLong(i)) == Seq(30L, 31L, 32L))
      }
    }
    val nativeOverflow = intercept[ArithmeticException] {
      newNativeDvProcessor(exactNativeMaxFirstRowId + 1L).process(
        nativeDvPhysicalBatch(Seq[java.lang.Long](30L, 31L, 32L)))
    }
    assert(nativeOverflow.getMessage.contains("Iceberg row ID overflow"))
    assert(nativeOverflow.getMessage.contains(s"_pos=$nativeMaxPos"))

    withResource(newNativeDvProcessor(1000L).process(
      nativeDvPhysicalBatch(Seq[java.lang.Long](null, 31L, null)))) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { ids =>
        assert((0 until 3).map(i => ids.getBase.getLong(i)) == Seq(1000L, 31L, 1005L))
      }
    }
    withResource(newNativeDvProcessor(0L).process(
      nativeDvPhysicalBatch(Seq[java.lang.Long](null, null, null)))) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { ids =>
        assert((0 until 3).map(i => ids.getBase.getLong(i)) == nativePositions)
      }
    }
  }

  test("native deletion-vector row index supplies _pos and shifts physical columns") {
    val dataFieldId = 1
    val rowPositionFieldId = MetadataColumns.ROW_POSITION.fieldId()
    val dataField = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(dataFieldId)
      .named("data")
    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](dataField).asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(dataFieldId, "data", Types.LongType.get()),
      Types.NestedField.optional(rowPositionFieldId, "_pos", Types.LongType.get()))
    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 6)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      GpuIcebergParquetReaderUtils.withNativeRowIndex(shadedSchema),
      Map.empty)

    assert(!processor.displayActionPlan().contains("FetchRowPosition"))

    val rowPositions = closeOnExcept(CudfColumnVector.fromLongs(0L, 2L, 5L)) { column =>
      GpuColumnVector.from(column, LongType)
    }
    val data = closeOnExcept(CudfColumnVector.fromLongs(10L, 12L, 15L)) { column =>
      GpuColumnVector.from(column, LongType)
    }
    val inputBatch = new ColumnarBatch(Array(rowPositions, data), 3)

    withResource(processor.process(inputBatch)) { outputBatch =>
      assert(outputBatch.numRows() == 3)
      assert(outputBatch.numCols() == 2)
      withResource(outputBatch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
        assert((0 until 3).map(i => host.getBase.getLong(i)) == Seq(10L, 12L, 15L))
      }
      withResource(outputBatch.column(1).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
        assert((0 until 3).map(i => host.getBase.getLong(i)) == Seq(0L, 2L, 5L))
      }
    }
  }

  test("native deletion-vector row index drops forced columns for _pos-only reads") {
    val dataFieldId = 1
    val rowPositionFieldId = MetadataColumns.ROW_POSITION.fieldId()
    val dataField = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(dataFieldId)
      .named("data")
    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](dataField).asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowPositionFieldId, "_pos", Types.LongType.get()))
    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 6)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      GpuIcebergParquetReaderUtils.withNativeRowIndex(shadedSchema),
      Map.empty)

    assert(processor.displayActionPlan() ==
      "ProcessStruct\n  _pos (input[0]):\n    PassThrough")

    val rowPositions = closeOnExcept(CudfColumnVector.fromLongs(0L, 2L, 5L)) { column =>
      GpuColumnVector.from(column, LongType)
    }
    val forcedData = closeOnExcept(CudfColumnVector.fromLongs(10L, 12L, 15L)) { column =>
      GpuColumnVector.from(column, LongType)
    }
    val inputBatch = new ColumnarBatch(Array(rowPositions, forcedData), 3)

    withResource(processor.process(inputBatch)) { outputBatch =>
      assert(outputBatch.numRows() == 3)
      assert(outputBatch.numCols() == 1)
      withResource(outputBatch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
        assert((0 until 3).map(i => host.getBase.getLong(i)) == Seq(0L, 2L, 5L))
      }
    }
  }

  test("native deletion-vector row index supplies inherited row IDs") {
    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()))
    val constants = new JHashMap[Integer, Any]()
    constants.put(rowIdFieldId, 1000L)
    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 6)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      constants,
      expectedSchema,
      GpuIcebergParquetReaderUtils.withNativeRowIndex(shadedSchema),
      Map.empty)

    val rowPositions = closeOnExcept(CudfColumnVector.fromLongs(0L, 2L, 5L)) { column =>
      GpuColumnVector.from(column, LongType)
    }
    val inputBatch = new ColumnarBatch(Array(rowPositions), 3)

    withResource(processor.process(inputBatch)) { outputBatch =>
      assert(outputBatch.numRows() == 3)
      assert(outputBatch.numCols() == 1)
      withResource(outputBatch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
        assert((0 until 3).map(i => host.getBase.getLong(i)) == Seq(1000L, 1002L, 1005L))
      }
    }
  }

  test("native deletion-vector row index is dropped through the root action tree") {
    val dataFieldId = 1
    val dataField = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(dataFieldId)
      .named("data")
    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](dataField).asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(dataFieldId, "data", Types.LongType.get()))
    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 6)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      GpuIcebergParquetReaderUtils.withNativeRowIndex(shadedSchema),
      Map.empty)

    assert(processor.displayActionPlan() ==
      "ProcessStruct\n  data (input[1]):\n    PassThrough")

    val rowPositions = closeOnExcept(CudfColumnVector.fromLongs(0L, 2L, 5L)) { column =>
      GpuColumnVector.from(column, LongType)
    }
    val data = closeOnExcept(CudfColumnVector.fromLongs(10L, 12L, 15L)) { column =>
      GpuColumnVector.from(column, LongType)
    }
    val inputBatch = new ColumnarBatch(Array(rowPositions, data), 3)

    withResource(processor.process(inputBatch)) { outputBatch =>
      assert(outputBatch.numRows() == 3)
      assert(outputBatch.numCols() == 1)
      withResource(outputBatch.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
        assert((0 until 3).map(i => host.getBase.getLong(i)) == Seq(10L, 12L, 15L))
      }
    }
  }

  test("Row lineage preserves fully materialized physical values") {
    import ai.rapids.cudf.{ColumnVector => CudfColumnVector}
    import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
    import com.nvidia.spark.rapids.GpuColumnVector
    import org.apache.spark.sql.types.LongType
    import org.apache.spark.sql.vectorized.ColumnarBatch

    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val sequenceFieldId = ShimUtils.lastUpdatedSequenceNumberFieldId()

    val rowIdType = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(rowIdFieldId).named("_row_id")
    val sequenceType = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(sequenceFieldId).named("_last_updated_sequence_number")
    val parquetSchema = new ShadedMessageType(
      "test", Seq[ShadedType](rowIdType, sequenceType).asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()),
      Types.NestedField.optional(sequenceFieldId, "_last_updated_sequence_number",
        Types.LongType.get()))
    val constants = new JHashMap[Integer, Any]()
    constants.put(rowIdFieldId, 1000L)
    constants.put(sequenceFieldId, 7L)
    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 3)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)

    val rowIds = closeOnExcept(CudfColumnVector.fromLongs(10L, 11L, 12L)) { cudf =>
      GpuColumnVector.from(cudf, LongType)
    }
    val sequences = closeOnExcept(CudfColumnVector.fromLongs(3L, 4L, 5L)) { cudf =>
      GpuColumnVector.from(cudf, LongType)
    }

    withResource(processor.process(new ColumnarBatch(Array(rowIds, sequences), 3))) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { actualRowIds =>
        withResource(output.column(1).asInstanceOf[GpuColumnVector].copyToHost()) { actualSeqs =>
          assert((0 until 3).map(i => actualRowIds.getBase.getLong(i)) == Seq(10L, 11L, 12L))
          assert((0 until 3).map(i => actualSeqs.getBase.getLong(i)) == Seq(3L, 4L, 5L))
        }
      }
    }
  }

  test("Physical row IDs are null when first_row_id is unavailable") {
    import ai.rapids.cudf.{ColumnVector => CudfColumnVector}
    import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
    import com.nvidia.spark.rapids.GpuColumnVector
    import org.apache.spark.sql.types.LongType
    import org.apache.spark.sql.vectorized.ColumnarBatch

    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()

    val rowIdType = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(rowIdFieldId).named("_row_id")
    val parquetSchema = new ShadedMessageType("test", Seq[ShadedType](rowIdType).asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()))
    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 3)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo, new JHashMap[Integer, Any](), expectedSchema, shadedSchema, Map.empty)
    val rowIds = closeOnExcept(CudfColumnVector.fromBoxedLongs(10L, null, 12L)) { cudf =>
      GpuColumnVector.from(cudf, LongType)
    }

    withResource(processor.process(new ColumnarBatch(Array(rowIds), 3))) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { actual =>
        assert((0 until 3).forall(i => actual.getBase.isNull(i)))
      }
    }
  }

  test("Lineage sequence remains null when its inherited constant is unavailable") {
    import com.nvidia.spark.rapids.Arm.withResource
    import com.nvidia.spark.rapids.GpuColumnVector
    import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector => SparkColumnVector}

    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val sequenceFieldId = ShimUtils.lastUpdatedSequenceNumberFieldId()

    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(sequenceFieldId, "_last_updated_sequence_number",
        Types.LongType.get()))
    val constants = new JHashMap[Integer, Any]()
    constants.put(rowIdFieldId, 1000L)
    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 3)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)

    withResource(processor.process(
      new ColumnarBatch(Array.empty[SparkColumnVector], 3))) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { sequences =>
        assert((0 until 3).forall(i => sequences.getBase.isNull(i)))
      }
    }
  }

  test("Lineage projection order advances positions once across blocks and batches") {
    import com.nvidia.spark.rapids.Arm.withResource
    import com.nvidia.spark.rapids.GpuColumnVector
    import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector => SparkColumnVector}

    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val sequenceFieldId = ShimUtils.lastUpdatedSequenceNumberFieldId()

    val rowPosFieldId = MetadataColumns.ROW_POSITION.fieldId()
    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    // Put the sequence first and the row position before the row ID to exercise a different
    // action order from the other lineage test.
    val expectedSchema = new Schema(
      Types.NestedField.optional(sequenceFieldId, "_last_updated_sequence_number",
        Types.LongType.get()),
      Types.NestedField.optional(rowPosFieldId, "_pos", Types.LongType.get()),
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()))
    val constants = new JHashMap[Integer, Any]()
    constants.put(rowIdFieldId, 1000L)
    constants.put(sequenceFieldId, 7L)
    val (parquetInfo, shadedSchema) =
      createMultiBlockParquetInfo(parquetSchema, Seq(3L, 3L), firstFileGlobalRowIndex = 500L)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)

    def assertBatch(numRows: Int, firstPosition: Long): Unit = {
      withResource(processor.process(
        new ColumnarBatch(Array.empty[SparkColumnVector], numRows))) { output =>
        withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { sequences =>
          withResource(output.column(1).asInstanceOf[GpuColumnVector].copyToHost()) { positions =>
            withResource(output.column(2).asInstanceOf[GpuColumnVector].copyToHost()) { rowIds =>
              (0 until numRows).foreach { i =>
                assert(sequences.getBase.getLong(i) == 7L)
                assert(positions.getBase.getLong(i) == firstPosition + i)
                assert(rowIds.getBase.getLong(i) == 1000L + firstPosition + i)
              }
            }
          }
        }
      }
    }

    assertBatch(numRows = 2, firstPosition = 500L)
    assertBatch(numRows = 4, firstPosition = 502L)
  }

  test("Metadata-only partition constants prevent incompatible file combining") {
    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(1, "a", Types.LongType.get()))
    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema)

    def processor(value: Long): GpuParquetReaderPostProcessor = {
      val constants = new JHashMap[Integer, Any]()
      constants.put(1, value)
      new GpuParquetReaderPostProcessor(
        parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)
    }

    val first = processor(10L)
    val same = processor(10L)
    val different = processor(20L)
    assert(first.compatibleForCombining(same))
    assert(same.compatibleForCombining(first))
    assert(!first.compatibleForCombining(different))
    assert(!different.compatibleForCombining(first))
  }

  test("Physical lineage constants prevent incompatible file combining") {
    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val sequenceFieldId = ShimUtils.lastUpdatedSequenceNumberFieldId()

    val rowIdType = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(rowIdFieldId).named("_row_id")
    val sequenceType = ShadedTypes
      .primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(sequenceFieldId).named("_last_updated_sequence_number")
    val parquetSchema = new ShadedMessageType(
      "test", Seq[ShadedType](rowIdType, sequenceType).asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()),
      Types.NestedField.optional(sequenceFieldId, "_last_updated_sequence_number",
        Types.LongType.get()))
    val firstConstants = new JHashMap[Integer, Any]()
    firstConstants.put(rowIdFieldId, 1000L)
    firstConstants.put(sequenceFieldId, 7L)
    val sameConstants = new JHashMap[Integer, Any]()
    sameConstants.put(rowIdFieldId, 1000L)
    sameConstants.put(sequenceFieldId, 7L)
    val differentRowIdConstants = new JHashMap[Integer, Any]()
    differentRowIdConstants.put(rowIdFieldId, 2000L)
    differentRowIdConstants.put(sequenceFieldId, 7L)
    val differentSequenceConstants = new JHashMap[Integer, Any]()
    differentSequenceConstants.put(rowIdFieldId, 1000L)
    differentSequenceConstants.put(sequenceFieldId, 8L)
    val (firstParquetInfo, firstShadedSchema) =
      createParquetInfo(parquetSchema, rowCount = 3)
    val (sameParquetInfo, sameShadedSchema) =
      createParquetInfo(parquetSchema, rowCount = 3)
    val (differentRowIdParquetInfo, differentRowIdShadedSchema) =
      createParquetInfo(parquetSchema, rowCount = 3)
    val (differentSequenceParquetInfo, differentSequenceShadedSchema) =
      createParquetInfo(parquetSchema, rowCount = 3)
    val firstProcessor = new GpuParquetReaderPostProcessor(
      firstParquetInfo, firstConstants, expectedSchema, firstShadedSchema, Map.empty)
    val sameProcessor = new GpuParquetReaderPostProcessor(
      sameParquetInfo, sameConstants, expectedSchema, sameShadedSchema, Map.empty)
    val differentRowIdProcessor = new GpuParquetReaderPostProcessor(
      differentRowIdParquetInfo, differentRowIdConstants,
      expectedSchema, differentRowIdShadedSchema, Map.empty)
    val differentSequenceProcessor = new GpuParquetReaderPostProcessor(
      differentSequenceParquetInfo, differentSequenceConstants,
      expectedSchema, differentSequenceShadedSchema, Map.empty)

    assert(firstProcessor.compatibleForCombining(sameProcessor))
    assert(sameProcessor.compatibleForCombining(firstProcessor))
    assert(!firstProcessor.compatibleForCombining(differentRowIdProcessor))
    assert(!differentRowIdProcessor.compatibleForCombining(firstProcessor))
    assert(!firstProcessor.compatibleForCombining(differentSequenceProcessor))
    assert(!differentSequenceProcessor.compatibleForCombining(firstProcessor))
  }

  test("Missing row ID remains null when first_row_id is unavailable") {
    import com.nvidia.spark.rapids.Arm.withResource
    import com.nvidia.spark.rapids.GpuColumnVector
    import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector => SparkColumnVector}

    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()

    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()))
    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 3)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo, new JHashMap[Integer, Any](), expectedSchema, shadedSchema, Map.empty)

    withResource(processor.process(
      new ColumnarBatch(Array.empty[SparkColumnVector], 3))) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { rowIds =>
        assert((0 until 3).forall(i => rowIds.getBase.isNull(i)))
      }
    }
  }

  test("Missing lineage sequence remains null when first_row_id is unavailable") {
    import com.nvidia.spark.rapids.Arm.withResource
    import com.nvidia.spark.rapids.GpuColumnVector
    import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector => SparkColumnVector}

    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val sequenceFieldId = ShimUtils.lastUpdatedSequenceNumberFieldId()

    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(sequenceFieldId, "_last_updated_sequence_number",
        Types.LongType.get()))
    val constants = new JHashMap[Integer, Any]()
    constants.put(sequenceFieldId, 7L)
    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 3)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)

    withResource(processor.process(
      new ColumnarBatch(Array.empty[SparkColumnVector], 3))) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { sequences =>
        assert((0 until 3).forall(i => sequences.getBase.isNull(i)))
      }
    }
  }

  test("Inherited row ID enforces 64-bit boundary on direct generation") {
    import org.apache.spark.sql.vectorized.{ColumnVector => SparkColumnVector}

    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()))
    val expectedPositions = Seq(500L, 501L, 900L, 901L, 902L)
    val maxPos = expectedPositions.last

    def newProcessor(firstRowId: Long): GpuParquetReaderPostProcessor = {
      val constants = new JHashMap[Integer, Any]()
      constants.put(rowIdFieldId, firstRowId)
      val (parquetInfo, shadedSchema) = createMultiBlockParquetInfo(
        parquetSchema,
        blockRowCounts = Seq(2L, 3L),
        firstFileGlobalRowIndex = 500L,
        blockFirstRowIndices = Some(Seq(500L, 900L)))
      new GpuParquetReaderPostProcessor(
        parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)
    }

    val exactMaxFirstRowId = Long.MaxValue - maxPos
    withResource(newProcessor(exactMaxFirstRowId).process(
      new ColumnarBatch(Array.empty[SparkColumnVector], expectedPositions.length))) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
        val actual = (0 until output.numRows()).map(i => hostCol.getBase.getLong(i))
        assert(actual == expectedPositions.map(_ + exactMaxFirstRowId))
        assert(actual.last == Long.MaxValue)
      }
    }

    val error = intercept[ArithmeticException] {
      newProcessor(exactMaxFirstRowId + 1L).process(
        new ColumnarBatch(Array.empty[SparkColumnVector], expectedPositions.length))
    }
    assert(error.getMessage.contains("Iceberg row ID overflow"))
    assert(error.getMessage.contains(s"_pos=$maxPos"))
  }

  test("Inherited row ID enforces 64-bit boundary when sharing _pos") {
    import org.apache.spark.sql.vectorized.{ColumnVector => SparkColumnVector}

    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val rowPosFieldId = MetadataColumns.ROW_POSITION.fieldId()
    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedPositions = Seq(500L, 501L, 900L, 901L, 902L)
    val maxPos = expectedPositions.last
    val exactMaxFirstRowId = Long.MaxValue - maxPos

    val rowIdField = Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get())
    val rowPosField = Types.NestedField.optional(rowPosFieldId, "_pos", Types.LongType.get())
    val schemas = Seq(
      (new Schema(rowIdField, rowPosField), 0, 1),
      (new Schema(rowPosField, rowIdField), 1, 0))

    schemas.foreach { case (expectedSchema, rowIdColIdx, posColIdx) =>
      def newProcessor(firstRowId: Long): GpuParquetReaderPostProcessor = {
        val constants = new JHashMap[Integer, Any]()
        constants.put(rowIdFieldId, firstRowId)
        val (parquetInfo, shadedSchema) = createMultiBlockParquetInfo(
          parquetSchema,
          blockRowCounts = Seq(2L, 3L),
          firstFileGlobalRowIndex = 500L,
          blockFirstRowIndices = Some(Seq(500L, 900L)))
        new GpuParquetReaderPostProcessor(
          parquetInfo, constants, expectedSchema, shadedSchema, Map.empty)
      }

      withResource(newProcessor(exactMaxFirstRowId).process(
        new ColumnarBatch(Array.empty[SparkColumnVector], expectedPositions.length))) { output =>
        withResource(output.column(rowIdColIdx).asInstanceOf[GpuColumnVector].copyToHost()) {
          rowIds =>
            val actualIds = (0 until output.numRows()).map(i => rowIds.getBase.getLong(i))
            assert(actualIds == expectedPositions.map(_ + exactMaxFirstRowId))
            assert(actualIds.last == Long.MaxValue)
        }
        withResource(output.column(posColIdx).asInstanceOf[GpuColumnVector].copyToHost()) {
          positions =>
            val actualPositions = (0 until output.numRows()).map(i => positions.getBase.getLong(i))
            assert(actualPositions == expectedPositions)
        }
      }

      val error = intercept[ArithmeticException] {
        newProcessor(exactMaxFirstRowId + 1L).process(
          new ColumnarBatch(Array.empty[SparkColumnVector], expectedPositions.length))
      }
      assert(error.getMessage.contains("Iceberg row ID overflow"))
      assert(error.getMessage.contains(s"_pos=$maxPos"))
    }
  }

  test("Inherited row ID enforces 64-bit boundary with native deletion-vector positions") {
    assume(supportsRowLineageInheritance,
      "The selected Iceberg runtime does not support row lineage inheritance")
    val rowIdFieldId = ShimUtils.rowIdFieldId()
    val parquetSchema = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(rowIdFieldId, "_row_id", Types.LongType.get()))
    val nativePositions = Seq(0L, 2L, 5L)
    val maxPos = nativePositions.last
    val exactMaxFirstRowId = Long.MaxValue - maxPos

    def newProcessor(firstRowId: Long): GpuParquetReaderPostProcessor = {
      val constants = new JHashMap[Integer, Any]()
      constants.put(rowIdFieldId, firstRowId)
      val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount = 6)
      new GpuParquetReaderPostProcessor(
        parquetInfo,
        constants,
        expectedSchema,
        GpuIcebergParquetReaderUtils.withNativeRowIndex(shadedSchema),
        Map.empty)
    }

    def nativePositionBatch(positions: Seq[Long]): ColumnarBatch = {
      val rowPositions = closeOnExcept(CudfColumnVector.fromLongs(positions: _*)) { column =>
        GpuColumnVector.from(column, LongType)
      }
      new ColumnarBatch(Array(rowPositions), positions.length)
    }

    withResource(newProcessor(exactMaxFirstRowId).process(
      nativePositionBatch(nativePositions))) { output =>
      withResource(output.column(0).asInstanceOf[GpuColumnVector].copyToHost()) { hostCol =>
        val actual = (0 until output.numRows()).map(i => hostCol.getBase.getLong(i))
        assert(actual == nativePositions.map(_ + exactMaxFirstRowId))
        assert(actual.last == Long.MaxValue)
      }
    }

    withResource(newProcessor(Long.MaxValue).process(nativePositionBatch(Seq.empty))) { output =>
      assert(output.numRows() == 0)
    }

    val error = intercept[ArithmeticException] {
      newProcessor(exactMaxFirstRowId + 1L).process(nativePositionBatch(nativePositions))
    }
    assert(error.getMessage.contains("Iceberg row ID overflow"))
    assert(error.getMessage.contains(s"_pos=$maxPos"))
  }

  test("Constant struct with required children does not throw") {
    val structFieldId = 1
    val fieldAId = 2
    val fieldBId = 3

    val parquetSchema = new ShadedMessageType("test",
      Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(structFieldId, "partition_struct",
        Types.StructType.of(
          Types.NestedField.required(fieldAId, "a",
            Types.IntegerType.get()),
          Types.NestedField.required(fieldBId, "b",
            Types.StringType.get())
        ))
    )

    val idToConstant = new JHashMap[Integer, Any]()
    idToConstant.put(structFieldId, null)

    val (parquetInfo, shadedSchema) =
      createParquetInfo(parquetSchema)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      idToConstant,
      expectedSchema,
      shadedSchema,
      Map.empty)

    val plan = processor.displayActionPlan()
    assert(plan.contains(
      s"FetchConstant(fieldId=$structFieldId, struct<"))
  }

  // Regression: ALTER TABLE ADD COLUMN of an optional nested MAP must not
  // throw when reading old data files that pre-date the ADD. Iceberg map
  // keys are intrinsically required, so the post-order visitor used to call
  // MissingFieldActionBuilder for the key with isOptional=false and throw
  // "Missing required field" before the missing-container's own map() handler
  // could emit FillNull.
  test("Missing nested optional map with required key does not throw") {
    val infoStructId = 1
    val scoreFieldId = 2
    val propsMapId = 3  // newly-added MAP, missing from file
    val propsKeyId = 4
    val propsValueId = 5

    // Parquet file: info STRUCT<score: BIGINT> — no props
    val scoreType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(scoreFieldId).named("score")
    val infoStruct = ShadedTypes.optionalGroup().addField(scoreType)
      .id(infoStructId).named("info")
    val parquetSchema = new ShadedMessageType("test",
      Seq[ShadedType](infoStruct).asJava)

    // Expected: info STRUCT<score, props: MAP<STRING, BIGINT>>
    val expectedSchema = new Schema(
      Types.NestedField.optional(infoStructId, "info",
        Types.StructType.of(
          Types.NestedField.optional(scoreFieldId, "score", Types.LongType.get()),
          Types.NestedField.optional(propsMapId, "props",
            Types.MapType.ofOptional(propsKeyId, propsValueId,
              Types.StringType.get(), Types.LongType.get()))
        ))
    )

    val rowCount = 3
    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema, rowCount.toLong)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)

    val plan = processor.displayActionPlan()
    // The missing map itself must emit FillNull (it's the only valid behavior
    // for an optional missing field). Children are discarded by the parent.
    assert(plan.contains("FillNull(map<"),
      s"expected FillNull for missing map in plan:\n$plan")

    // Exercise process() too: action-tree construction succeeding is not the
    // same guarantee as execute() succeeding for FillNull(map<...>).
    import com.nvidia.spark.rapids.{FuzzerUtils, GpuColumnVector, SpillableColumnarBatch}
    import com.nvidia.spark.rapids.SpillPriorities
    import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
    import org.apache.spark.sql.types.{LongType, StructField, StructType => SparkStructType}

    val inputSparkSchema = SparkStructType(Array(StructField(
      "info",
      SparkStructType(Seq(StructField("score", LongType, true))),
      true)))
    val inputBatch = FuzzerUtils.createColumnarBatch(inputSparkSchema, rowCount, seed = 42)
    val spillable = closeOnExcept(inputBatch) { batch =>
      SpillableColumnarBatch(batch, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
    }
    withResource(spillable) { _ =>
      withResource(processor.process(spillable.getColumnarBatch())) { outputBatch =>
        assert(outputBatch.numRows() == rowCount)
        assert(outputBatch.numCols() == 1)
        val infoCol = outputBatch.column(0).asInstanceOf[GpuColumnVector].getBase
        // info struct gains props as a second child.
        assert(infoCol.getNumChildren == 2,
          s"expected info struct to have 2 children, got ${infoCol.getNumChildren}")
        withResource(infoCol.getChildColumnView(1)) { propsCol =>
          assert(propsCol.getNullCount == rowCount,
            s"props should be all-null; nullCount=${propsCol.getNullCount} rowCount=$rowCount")
        }
      }
    }
  }

  // Same defect, with LIST<required element> as the missing container.
  test("Missing nested optional list with required element does not throw") {
    val outerStructId = 1
    val keepFieldId = 2
    val newListId = 3   // newly-added list, missing from file
    val newListElementId = 4

    val keepType =
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
      .id(keepFieldId).named("keep")
    val outerStruct = ShadedTypes.optionalGroup().addField(keepType)
      .id(outerStructId).named("outer")
    val parquetSchema = new ShadedMessageType("test",
      Seq[ShadedType](outerStruct).asJava)

    val expectedSchema = new Schema(
      Types.NestedField.optional(outerStructId, "outer",
        Types.StructType.of(
          Types.NestedField.optional(keepFieldId, "keep", Types.LongType.get()),
          // List with a REQUIRED element — the bug also fires here because the
          // required element primitive is visited before the parent list().
          Types.NestedField.optional(newListId, "new_list",
            Types.ListType.ofRequired(newListElementId, Types.LongType.get()))
        ))
    )

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)

    val plan = processor.displayActionPlan()
    assert(plan.contains("FillNull(array<"),
      s"expected FillNull for missing list in plan:\n$plan")
  }

  // Doubly-nested: a missing struct that itself contains a missing map with
  // a required key. Exercises strict-ancestor isInsideMissingContainer when
  // multiple levels above also have partner == null.
  test("Doubly nested missing container with required descendant does not throw") {
    val metaStructId = 1   // missing struct
    val propsMapId = 2     // missing map (inside metaStruct)
    val propsKeyId = 3
    val propsValueId = 4

    val parquetSchema = new ShadedMessageType("test",
      Seq.empty[ShadedType].asJava)
    val expectedSchema = new Schema(
      Types.NestedField.optional(metaStructId, "meta",
        Types.StructType.of(
          Types.NestedField.optional(propsMapId, "props",
            Types.MapType.ofOptional(propsKeyId, propsValueId,
              Types.StringType.get(), Types.LongType.get()))
        ))
    )

    val (parquetInfo, shadedSchema) = createParquetInfo(parquetSchema)
    val processor = new GpuParquetReaderPostProcessor(
      parquetInfo,
      new JHashMap[Integer, Any](),
      expectedSchema,
      shadedSchema,
      Map.empty)

    val plan = processor.displayActionPlan()
    // Outer struct is missing; its child map is also missing — only the
    // outer FillNull(struct<...>) is composed into the plan.
    assert(plan.contains("FillNull(struct<"),
      s"expected FillNull for outer missing struct in plan:\n$plan")
  }

  test("Output batch bytes metric counts a column absent from the file") {
    import com.nvidia.spark.rapids.LocalGpuMetric
    import com.nvidia.spark.rapids.GpuMetric.GPU_OUTPUT_BATCH_BYTES
    import org.apache.spark.sql.vectorized.{ColumnVector => SparkColumnVector}

    val fieldId = 1
    val expectedSchema = new Schema(
      Types.NestedField.optional(fieldId, "long_col", Types.LongType.get()))
    val (parquetInfo, shadedSchema) = createParquetInfo(
      new ShadedMessageType("test", Seq.empty[ShadedType].asJava))
    val metric = new LocalGpuMetric
    val processor = new GpuParquetReaderPostProcessor(parquetInfo, new JHashMap[Integer, Any](),
      expectedSchema, shadedSchema, Map(GPU_OUTPUT_BATCH_BYTES -> metric))

    // The input batch has no columns, so every output byte is fabricated and none of it was
    // seen by the parquet reader.
    val numRows = 100
    withResource(processor.process(
      new ColumnarBatch(Array.empty[SparkColumnVector], numRows))) { outputBatch =>
      assert(outputBatch.numCols() == 1)
    }
    // At least the 8-byte long payload for every row, before null mask and buffer padding.
    assert(metric.value >= numRows * 8L, s"metric ${metric.value} too small for $numRows longs")
  }

  test("Output batch bytes metric skips a column present in the file") {
    import com.nvidia.spark.rapids.{FuzzerUtils, LocalGpuMetric, SpillableColumnarBatch,
      SpillPriorities}
    import com.nvidia.spark.rapids.GpuMetric.GPU_OUTPUT_BATCH_BYTES
    import org.apache.spark.sql.types.StructField

    val fieldId = 1
    val expectedSchema = new Schema(
      Types.NestedField.optional(fieldId, "long_col", Types.LongType.get()))
    val (parquetInfo, shadedSchema) = createParquetInfo(
      new ShadedMessageType("test", Seq[ShadedType](
        ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
          .id(fieldId).named("long_col")).asJava))
    val metric = new LocalGpuMetric
    val processor = new GpuParquetReaderPostProcessor(parquetInfo, new JHashMap[Integer, Any](),
      expectedSchema, shadedSchema, Map(GPU_OUTPUT_BATCH_BYTES -> metric))
    // Pass-through columns were already recorded by the parquet reader; recording them here
    // would double count.
    assert(processor.displayActionPlan() == "PassThrough")

    val schema = StructType(Array(StructField("long_col", LongType, true)))
    val inputBatch = FuzzerUtils.createColumnarBatch(schema, rowCount = 3, seed = 42)
    val spillable = closeOnExcept(inputBatch) { batch =>
      SpillableColumnarBatch(batch, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
    }
    withResource(spillable) { _ =>
      withResource(processor.process(spillable.getColumnarBatch())) { _ => }
    }
    assert(metric.value == 0)
  }

  test("Output batch bytes metric skips the dropped _pos column") {
    import com.nvidia.spark.rapids.{FuzzerUtils, LocalGpuMetric}
    import com.nvidia.spark.rapids.GpuMetric.GPU_OUTPUT_BATCH_BYTES
    import org.apache.spark.sql.types.StructField

    val fieldId = 1
    val expectedSchema = new Schema(
      Types.NestedField.optional(fieldId, "long_col", Types.LongType.get()))
    val (info, shaded) = createParquetInfo(new ShadedMessageType("test", Seq[ShadedType](
      ShadedTypes.primitive(ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL)
        .id(fieldId).named("long_col")).asJava))
    val metric = new LocalGpuMetric
    // The _pos column the DV path injects is dropped, so it must not count as decoded.
    val processor = new GpuParquetReaderPostProcessor(info, new JHashMap[Integer, Any](),
      expectedSchema, GpuIcebergParquetReaderUtils.withNativeRowIndex(shaded),
      Map(GPU_OUTPUT_BATCH_BYTES -> metric))
    val withPos = StructType(Array(
      StructField("_pos", LongType, true), StructField("long_col", LongType, true)))
    withResource(processor.process(
      FuzzerUtils.createColumnarBatch(withPos, rowCount = 3, seed = 42))) { _ => }
    assert(metric.value == 0)
  }

  test("Partition values bind as appended file columns and gate combining") {
    import com.nvidia.spark.rapids.FuzzerUtils
    import org.apache.spark.sql.types.{IntegerType, StructField}

    val dataField = Types.NestedField.optional(1, "data_col", Types.LongType.get())
    val partField = Types.NestedField.optional(2, "part_col", Types.IntegerType.get())
    val tableSchema = new Schema(dataField, partField)
    val specWithPart = PartitionSpec.builderFor(tableSchema).identity("part_col").build()
    val unpartSpec = PartitionSpec.unpartitioned()
    val expected = new Schema(dataField, partField, MetadataColumns.SPEC_ID)
    val specId = MetadataColumns.SPEC_ID.fieldId()
    def constants(entries: (Int, Any)*): JHashMap[Integer, Any] = {
      val map = new JHashMap[Integer, Any]()
      entries.foreach { case (id, value) => map.put(id, value) }
      map
    }
    val day1 = constants(2 -> 2451545, specId -> 0)
    val day2 = constants(2 -> 2451546, specId -> 1)
    // After partition spec evolution, part_col has no partition value in this file.
    val unpartitioned = constants(specId -> 1)
    val projection = IcebergPartitionProjection.create(expected, Seq(specWithPart, unpartSpec))
    assert(projection.partitionSchema.fieldNames.toSeq == Seq("part_col", "_spec_id"))
    def requiredNames(consts: JHashMap[Integer, Any]): Seq[String] =
      projection.parquetRequiredSchema(expected, consts).columns().asScala.map(_.name()).toSeq
    assert(requiredNames(day1) == Seq("data_col"))
    assert(requiredNames(unpartitioned) == Seq("data_col", "part_col"))

    def parquetSchema(withPart: Boolean): ShadedMessageType = {
      val dataCol: ShadedType = ShadedTypes.primitive(
        ShadedPrimitiveTypeName.INT64, ShadedRepetition.OPTIONAL).id(1).named("data_col")
      val partCol: ShadedType = ShadedTypes.primitive(
        ShadedPrimitiveTypeName.INT32, ShadedRepetition.OPTIONAL).id(2).named("part_col")
      new ShadedMessageType("test", (if (withPart) Seq(dataCol, partCol) else Seq(dataCol)).asJava)
    }
    def processor(fileSchema: ShadedMessageType,
        consts: JHashMap[Integer, Any]): GpuParquetReaderPostProcessor = {
      val (info, shaded) = createParquetInfo(fileSchema)
      new GpuParquetReaderPostProcessor(
        info, consts, expected, shaded, Map.empty, projection.partitionIcebergSchema)
    }

    val p1 = processor(parquetSchema(withPart = false), day1)
    val p2 = processor(parquetSchema(withPart = false), day2)
    assert(p1.displayActionPlan() == "PassThrough")
    assert(p1.compatibleForCombining(p2) && p2.compatibleForCombining(p1))

    // Same Parquet read schema as p1, with part_col absent from both Parquet and constants:
    // partitionValues supplies the fallback (null or v3 initialDefault), so it binds via
    // PassThrough and can combine with p1.
    val missing = processor(parquetSchema(withPart = false), unpartitioned)
    assert(missing.displayActionPlan() == "PassThrough")
    assert(p1.compatibleForCombining(missing) && missing.compatibleForCombining(p1))
    val missingPartValues = projection.partitionValues(unpartitioned)
    assert(missingPartValues.isNullAt(0))
    assert(missingPartValues.getInt(1) == 1)

    // When a pushed field has an Iceberg v3 initialDefault, partitionValues uses it when absent
    // from constants while preserving explicit null partition values.
    IcebergDefaultTestUtils.fieldWithDefaults(
      id = 2,
      name = "part_col",
      icebergType = Types.IntegerType.get(),
      required = false,
      initialDefault = Some(Int.box(42))).foreach { partWithDefault =>
      val defaultTable = new Schema(dataField, partWithDefault)
      val defaultSpec = PartitionSpec.builderFor(defaultTable).identity("part_col").build()
      val defaultExpected = new Schema(dataField, partWithDefault, MetadataColumns.SPEC_ID)
      val defaultProj = IcebergPartitionProjection.create(
        defaultExpected, Seq(defaultSpec, unpartSpec))
      val fallbackRow = defaultProj.partitionValues(unpartitioned)
      assert(fallbackRow.getInt(0) == 42)
      assert(fallbackRow.getInt(1) == 1)
      val nullPartRow = defaultProj.partitionValues(constants(2 -> null, specId -> 0))
      assert(nullPartRow.isNullAt(0))
      assert(nullPartRow.getInt(1) == 0)
      val activeRow = defaultProj.partitionValues(day1)
      assert(activeRow.getInt(0) == 2451545)
      assert(activeRow.getInt(1) == 0)
    }

    // A physical part_col is decoded from Parquet and the trailing partition slot is dropped.
    val physical = processor(parquetSchema(withPart = true), unpartitioned)
    assert(physical.displayActionPlan() ==
      """ProcessStruct
        |  data_col (input[0]):
        |    PassThrough
        |  part_col (input[1]):
        |    PassThrough
        |  _spec_id (input[3]):
        |    PassThrough""".stripMargin)
    val batchSchema = StructType(Array(
      StructField("data_col", LongType, true),
      StructField("part_col", IntegerType, true),
      StructField("part_col_slot", IntegerType, true),
      StructField("_spec_id", IntegerType, true)))
    val input = FuzzerUtils.createColumnarBatch(batchSchema, rowCount = 10, seed = 3)
    def hostInts(batch: ColumnarBatch, col: Int): Seq[Option[Int]] =
      withResource(batch.column(col).asInstanceOf[GpuColumnVector].copyToHost()) { host =>
        (0 until batch.numRows()).map(i => if (host.isNullAt(i)) None else Some(host.getInt(i)))
      }
    val (expectedPart, expectedSpec) = closeOnExcept(input) { _ =>
      (hostInts(input, 1), hostInts(input, 3))
    }
    withResource(physical.process(input)) { out =>
      assert(out.numCols() == 3)
      assert(hostInts(out, 1) == expectedPart)
      assert(hostInts(out, 2) == expectedSpec)
    }

    // Even when Parquet alone matches expectedSchema, a trailing partition slot must be dropped
    // instead of passing through the wider batch.
    val noMetaExpected = new Schema(dataField, partField)
    val noMetaProj = IcebergPartitionProjection.create(
      noMetaExpected, Seq(specWithPart, unpartSpec))
    val (physInfo, physShaded) = createParquetInfo(parquetSchema(withPart = true))
    val dropSlotProc = new GpuParquetReaderPostProcessor(
      physInfo,
      constants(),
      noMetaExpected,
      physShaded,
      Map.empty,
      noMetaProj.partitionIcebergSchema)
    assert(dropSlotProc.displayActionPlan() ==
      """ProcessStruct
        |  data_col (input[0]):
        |    PassThrough
        |  part_col (input[1]):
        |    PassThrough""".stripMargin)
    val dropSlotBatch = FuzzerUtils.createColumnarBatch(
      StructType(Array(
        StructField("data_col", LongType, true),
        StructField("part_col", IntegerType, true),
        StructField("part_col_slot", IntegerType, true))),
      rowCount = 5,
      seed = 7)
    val expectedDropPart = closeOnExcept(dropSlotBatch)(hostInts(_, 1))
    withResource(dropSlotProc.process(dropSlotBatch)) { out =>
      assert(out.numCols() == 2)
      assert(hostInts(out, 1) == expectedDropPart)
    }

    // `_partition` with reassigned child field IDs (as built by SparkScanBuilder) binds cleanly.
    val partExpected = new Schema(
      Types.NestedField.optional(MetadataColumns.PARTITION_COLUMN_ID, "_partition",
        Types.StructType.of(
          Types.NestedField.optional(3, "a_bucket", Types.IntegerType.get()),
          Types.NestedField.optional(4, "b_bucket", Types.IntegerType.get()))))
    val partProj = IcebergPartitionProjection.create(partExpected, Seq(unpartSpec))
    val partStruct = partProj.partitionSchema.fields.head.dataType.asInstanceOf[StructType]
    assert(partStruct.fieldNames.toSeq == Seq("a_bucket", "b_bucket"))
    val partConst = constants(MetadataColumns.PARTITION_COLUMN_ID -> InternalRow(10, 20))
    val emptyFile = new ShadedMessageType("test", Seq.empty[ShadedType].asJava)
    val (emptyInfo, _) = createParquetInfo(emptyFile)
    val partProc = new GpuParquetReaderPostProcessor(
      emptyInfo,
      partConst,
      partExpected,
      emptyFile,
      Map.empty,
      partProj.partitionIcebergSchema)
    assert(partProc.displayActionPlan() == "PassThrough")
  }

}

object GpuPostProcessorSuite {
  lazy val supportsRowLineageInheritance: Boolean = {
    IcebergProvider.detectedVersion.split("\\.") match {
      case Array(major, minor, _*) =>
        Try((major.toInt, minor.toInt)).toOption.exists {
          case (maj, min) => maj > 1 || (maj == 1 && min >= 10)
        }
      case _ => false
    }
  }
}
