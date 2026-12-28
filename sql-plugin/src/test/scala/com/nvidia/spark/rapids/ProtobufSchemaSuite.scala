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

package com.nvidia.spark.rapids

import ai.rapids.cudf.DType
import com.nvidia.spark.rapids.jni.Protobuf._
import org.mockito.Mockito.{mock, when, withSettings}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, And, Ascending, Attribute,
  AttributeReference, ElementAt, Explode, Expression, GetArrayItem, GetArrayStructFields,
  GetStructField, GreaterThan, Inline, IsNotNull, IsNull, Literal, NamedExpression, PosExplode,
  Size, SortOrder, UnaryExpression}
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateExpression, Count, Partial}
import org.apache.spark.sql.catalyst.expressions.codegen.{CodegenContext, ExprCode}
import org.apache.spark.sql.execution.{FilterExec, GenerateExec, LeafExecNode, LocalLimitExec,
  ProjectExec, SortExec, SparkPlan}
import org.apache.spark.sql.execution.aggregate.BaseAggregateExec
import org.apache.spark.sql.rapids.protobuf._
import org.apache.spark.sql.types._

class ProtobufSchemaSuite extends AnyFunSuite {
  private case class FakeMessageDescriptor(
      syntax: String,
      fields: Map[String, ProtobufFieldDescriptor],
      override val javaStringCheckUtf8: Boolean = false) extends ProtobufMessageDescriptor {
    override def findField(name: String): Option[ProtobufFieldDescriptor] = fields.get(name)
    override def fieldNames: Seq[String] = fields.keys.toSeq
  }

  private case class FakeFieldDescriptor(
      name: String,
      fieldNumber: Int,
      protoTypeName: String,
      isRepeated: Boolean = false,
      isRequired: Boolean = false,
      isInOneof: Boolean = false,
      defaultValue: Option[ProtobufDefaultValue] = None,
      defaultValueError: Option[String] = None,
      enumMetadata: Option[ProtobufEnumMetadata] = None,
      messageDescriptor: Option[ProtobufMessageDescriptor] = None,
      referencedTypeSyntax: Option[String] = None) extends ProtobufFieldDescriptor {
    override lazy val explicitDefaultValue: Either[String, Option[ProtobufDefaultValue]] =
      defaultValueError match {
        case Some(reason) => Left(reason)
        case None => Right(defaultValue)
      }
  }

  test("extractor preserves typed enum defaults") {
    val enumMeta = ProtobufEnumMetadata(Seq(
      ProtobufEnumValue(0, "UNKNOWN"),
      ProtobufEnumValue(1, "EN"),
      ProtobufEnumValue(2, "ZH")))
    val msgDesc = FakeMessageDescriptor(
      syntax = "PROTO2",
      fields = Map(
        "language" -> FakeFieldDescriptor(
          name = "language",
          fieldNumber = 1,
          protoTypeName = "ENUM",
          defaultValue = Some(ProtobufDefaultValue.EnumValue(1, "EN")),
          enumMetadata = Some(enumMeta))))
    val schema = StructType(Seq(StructField("language", StringType, nullable = true)))

    val infos = ProtobufSchemaExtractor.analyzeAllFields(
      schema, msgDesc, enumsAsInts = false, "test.Message")

    assert(infos.isRight)
    assert(infos.toOption.get("language").defaultValue.contains(
      ProtobufDefaultValue.EnumValue(1, "EN")))
  }

  test("extractor does not synthesize implicit enum defaults") {
    val enumMeta = ProtobufEnumMetadata(Seq(
      ProtobufEnumValue(10, "TEN"),
      ProtobufEnumValue(1, "ONE"),
      ProtobufEnumValue(5, "FIVE")))
    val msgDesc = FakeMessageDescriptor(
      syntax = "PROTO2",
      fields = Map(
        "status" -> FakeFieldDescriptor(
          name = "status",
          fieldNumber = 1,
          protoTypeName = "ENUM",
          defaultValue = None,
          enumMetadata = Some(enumMeta))))
    val schema = StructType(Seq(StructField("status", StringType, nullable = true)))

    val infos = ProtobufSchemaExtractor.analyzeAllFields(
      schema, msgDesc, enumsAsInts = false, "test.Message")

    assert(infos.isRight)
    assert(infos.toOption.get("status").defaultValue.isEmpty)
  }

  test("enum metadata sorts values and names by number") {
    val enumMeta = ProtobufEnumMetadata(Seq(
      ProtobufEnumValue(10, "TEN"),
      ProtobufEnumValue(1, "ONE"),
      ProtobufEnumValue(5, "FIVE")))

    assert(enumMeta.validValues.sameElements(Array(1, 5, 10)))
    assert(enumMeta.orderedNames.map(new String(_, "UTF-8"))
      .sameElements(Array("ONE", "FIVE", "TEN")))
    assert(!enumMeta.hasAliases)
  }

  test("prepared enum schemas do not share mutable metadata arrays") {
    val enumMeta = ProtobufEnumMetadata(Seq(
      ProtobufEnumValue(1, "EN"),
      ProtobufEnumValue(0, "UNKNOWN")))
    val field = StructField("language", StringType)
    val info = ProtobufSchemaExtractor.extractFieldInfo(field,
      FakeFieldDescriptor("language", 1, "ENUM", enumMetadata = Some(enumMeta)),
      enumsAsInts = false).fold(fail(_), identity)

    def prepareSchema(): FlattenedSchemaArrays = {
      val flat = ProtobufSchemaValidator.toFlattenedFieldDescriptor(
        "language", field, info, -1, 0, DType.STRING.getTypeId.getNativeId, isOutput = true)
        .fold(fail(_), identity)
      ProtobufSchemaValidator.toFlattenedSchemaArrays(Array(flat))
    }

    val first = prepareSchema()
    val second = prepareSchema()
    first.enumValidValues(0)(0) = 99
    first.enumNames(0)(0)(0) = 'X'.toByte
    first.enumNames(0)(1) = "REPLACED".getBytes("UTF-8")

    val third = prepareSchema()
    for (schema <- Seq(second, third)) {
      assert(schema.enumValidValues(0).sameElements(Array(0, 1)))
      assert(schema.enumNames(0).map(new String(_, "UTF-8"))
        .sameElements(Array("UNKNOWN", "EN")))
      assert(schema.toJniDescriptor.numFields() == 1)
    }
  }

  test("flattened fields and schemas support hash lookup by array contents") {
    for (defaultFloat <- Seq(Double.NaN, 0.0, -0.0)) {
      val field = FlattenedFieldDescriptor(1, -1, 0, WT_VARINT,
        DType.STRING.getTypeId.getNativeId, ENC_ENUM_STRING,
        false, false, true, true, 1L, defaultFloat, false,
        "EN".getBytes("UTF-8"), Array(0, 1),
        Array("UNKNOWN".getBytes("UTF-8"), "EN".getBytes("UTF-8")))
      val equalField = field.copy(defaultString = field.defaultString.clone(),
        enumValidValues = field.enumValidValues.clone(),
        enumNames = field.enumNames.map(_.clone()))
      assert(field == equalField)
      assert(field.hashCode() == equalField.hashCode())
      assert(scala.collection.immutable.HashSet(field).contains(equalField))
      val schema = ProtobufSchemaValidator.toFlattenedSchemaArrays(Array(field))
      val equalSchema = ProtobufSchemaValidator.toFlattenedSchemaArrays(Array(equalField))
      assert(schema == equalSchema)
      assert(schema.hashCode() == equalSchema.hashCode())
      assert(scala.collection.immutable.HashSet(schema).contains(equalSchema))
      val withoutPayload = field.copy(defaultString = null, enumValidValues = null,
        enumNames = null)
      assert(scala.collection.immutable.HashSet(withoutPayload).contains(withoutPayload.copy()))
      val schemaWithoutPayload = ProtobufSchemaValidator.toFlattenedSchemaArrays(
        Array(withoutPayload))
      val equalSchemaWithoutPayload = ProtobufSchemaValidator.toFlattenedSchemaArrays(
        Array(withoutPayload.copy()))
      assert(schemaWithoutPayload == equalSchemaWithoutPayload)
      assert(schemaWithoutPayload.hashCode() == equalSchemaWithoutPayload.hashCode())
      assert(scala.collection.immutable.HashSet(schemaWithoutPayload)
        .contains(equalSchemaWithoutPayload))
    }
  }

  test("extractor records reflection failures as unsupported field info") {
    val msgDesc = FakeMessageDescriptor(
      syntax = "PROTO2",
      fields = Map(
        "ok" -> FakeFieldDescriptor(
          name = "ok",
          fieldNumber = 1,
          protoTypeName = "INT32"),
        "id" -> FakeFieldDescriptor(
          name = "id",
          fieldNumber = 2,
          protoTypeName = "INT32",
          defaultValueError =
            Some("Failed to read protobuf default value for field 'id': unsupported type"))))
    val schema = StructType(Seq(
      StructField("ok", IntegerType, nullable = true),
      StructField("id", IntegerType, nullable = true)))

    val infos = ProtobufSchemaExtractor.analyzeAllFields(
      schema, msgDesc, enumsAsInts = true, "test.Message")

    assert(infos.isRight)
    assert(infos.toOption.get("ok").isSupported)
    assert(!infos.toOption.get("id").isSupported)
    assert(infos.toOption.get("id").unsupportedReason.exists(
      _.contains("Failed to read protobuf default value for field 'id'")))
  }

  test("extractor preserves type mismatch reason over default reflection failure") {
    val fieldInfo = ProtobufSchemaExtractor.extractFieldInfo(
      StructField("id", StringType, nullable = true),
      FakeFieldDescriptor(
        name = "id",
        fieldNumber = 1,
        protoTypeName = "INT32",
        defaultValueError =
          Some("Failed to read protobuf default value for field 'id': unsupported type")),
      enumsAsInts = true)

    assert(fieldInfo.isRight)
    assert(!fieldInfo.toOption.get.isSupported)
    assert(fieldInfo.toOption.get.unsupportedReason.contains(
      "type mismatch: Spark StringType vs Protobuf INT32"))
  }

  test("extractor rejects oneof fields") {
    val fieldInfo = ProtobufSchemaExtractor.extractFieldInfo(
      StructField("value", IntegerType, nullable = true),
      FakeFieldDescriptor(
        name = "value",
        fieldNumber = 1,
        protoTypeName = "INT32",
        isInOneof = true),
      enumsAsInts = true)

    assert(fieldInfo.isRight)
    assert(!fieldInfo.toOption.get.isSupported)
    assert(fieldInfo.toOption.get.unsupportedReason.contains(
      "protobuf oneof fields are not supported on GPU"))
  }

  test("validator preserves integer default semantics when widening uint32") {
    for {
      protoType <- Seq("UINT32", "INT32", "SINT32")
      (rawDefault, unsignedDefault) <- Seq(
        (0, 0L), (Int.MaxValue, Int.MaxValue.toLong),
        (Int.MinValue, 1L << 31), (-1, (1L << 32) - 1))
      sparkType <- Seq(IntegerType, LongType)
    } {
      withClue(s"$protoType raw default=$rawDefault output=$sparkType: ") {
        val field = StructField("value", sparkType)
        val info = ProtobufSchemaExtractor.extractFieldInfo(field,
          FakeFieldDescriptor("value", 1, protoType,
            defaultValue = Some(ProtobufDefaultValue.IntValue(rawDefault.toLong))),
          enumsAsInts = false).fold(fail(_), identity)
        assert(info.isSupported)
        val outputType = if (sparkType == LongType) DType.INT64 else DType.INT32
        val flat = ProtobufSchemaValidator.toFlattenedFieldDescriptor(
          "value", field, info, -1, 0, outputType.getTypeId.getNativeId, isOutput = true)
          .fold(fail(_), identity)
        val expected = if (protoType == "UINT32" && sparkType == LongType) {
          unsignedDefault
        } else {
          rawDefault.toLong
        }
        assert(flat.hasDefaultValue)
        assert(flat.defaultInt == expected)
      }
    }
  }

  test("validator encodes enum-string defaults into both numeric and string payloads") {
    val enumMeta = ProtobufEnumMetadata(Seq(
      ProtobufEnumValue(0, "UNKNOWN"),
      ProtobufEnumValue(1, "EN")))
    val info = ProtobufFieldInfo(
      fieldNumber = 2,
      protoTypeName = "ENUM",
      sparkType = StringType,
      encoding = ENC_ENUM_STRING,
      isSupported = true,
      unsupportedReason = None,
      isRequired = false,
      defaultValue = Some(ProtobufDefaultValue.EnumValue(1, "EN")),
      enumMetadata = Some(enumMeta),
      isRepeated = false)

    val flat = ProtobufSchemaValidator.toFlattenedFieldDescriptor(
      path = "common.language",
      field = StructField("language", StringType, nullable = true),
      fieldInfo = info,
      parentIdx = -1,
      depth = 0,
      outputTypeId = DType.STRING.getTypeId.getNativeId,
      isOutput = true)

    assert(flat.isRight)
    assert(flat.toOption.get.defaultInt == 1L)
    assert(new String(flat.toOption.get.defaultString, "UTF-8") == "EN")
    assert(flat.toOption.get.enumValidValues.sameElements(Array(0, 1)))
    assert(flat.toOption.get.enumNames
      .map(new String(_, "UTF-8"))
      .sameElements(Array("UNKNOWN", "EN")))
    assert(ProtobufSchemaValidator.toFlattenedSchemaArrays(
      Array(flat.toOption.get)).toJniDescriptor.numFields() == 1)
  }

  test("validator rejects enum-string field without enum metadata") {
    val info = ProtobufFieldInfo(
      fieldNumber = 2,
      protoTypeName = "ENUM",
      sparkType = StringType,
      encoding = ENC_ENUM_STRING,
      isSupported = true,
      unsupportedReason = None,
      isRequired = false,
      defaultValue = Some(ProtobufDefaultValue.EnumValue(1, "EN")),
      enumMetadata = None,
      isRepeated = false)

    val flat = ProtobufSchemaValidator.toFlattenedFieldDescriptor(
      path = "common.language",
      field = StructField("language", StringType, nullable = true),
      fieldInfo = info,
      parentIdx = -1,
      depth = 0,
      outputTypeId = DType.STRING.getTypeId.getNativeId,
      isOutput = true)

    assert(flat.left.toOption.exists(_.contains("missing enum metadata")))
  }

  test("validator rejects enum aliases before JNI construction") {
    val enumMeta = ProtobufEnumMetadata(Seq(
      ProtobufEnumValue(0, "UNKNOWN"),
      ProtobufEnumValue(1, "FIRST"),
      ProtobufEnumValue(1, "ALIAS")))
    val info = ProtobufFieldInfo(
      fieldNumber = 1,
      protoTypeName = "ENUM",
      sparkType = StringType,
      encoding = ENC_ENUM_STRING,
      isSupported = true,
      unsupportedReason = None,
      isRequired = false,
      defaultValue = None,
      enumMetadata = Some(enumMeta))

    val flat = ProtobufSchemaValidator.toFlattenedFieldDescriptor(
      path = "status",
      field = StructField("status", StringType, nullable = true),
      fieldInfo = info,
      parentIdx = -1,
      depth = 0,
      outputTypeId = DType.STRING.getTypeId.getNativeId,
      isOutput = true)

    assert(flat.left.toOption.exists(_.contains("Enum aliases are not supported")))
  }

  test("validator distinguishes raw, empty and absent bytes defaults in the JNI payload") {
    val field = StructField("payload", BinaryType)
    val raw = Array[Byte](0, 0x80.toByte, 0xff.toByte)
    for (bytes <- Seq(Some(raw), Some(Array.empty[Byte]), None)) {
      val info = ProtobufSchemaExtractor.extractFieldInfo(field,
        FakeFieldDescriptor("payload", 1, "BYTES",
          defaultValue = bytes.map(ProtobufDefaultValue.BinaryValue(_))),
        enumsAsInts = false).fold(fail(_), identity)
      val flat = ProtobufSchemaValidator.toFlattenedFieldDescriptor(
        "payload", field, info, -1, 0, DType.LIST.getTypeId.getNativeId, isOutput = true)
        .fold(fail(_), identity)
      assert(flat.hasDefaultValue == bytes.isDefined)
      bytes match {
        case Some(value) => assert(flat.defaultString.sameElements(value))
        case None => assert(flat.defaultString == null)
      }
      assert(ProtobufSchemaValidator.toFlattenedSchemaArrays(
        Array(flat)).toJniDescriptor.numFields() == 1)
    }
  }

  test("validator checks unread bytes and string defaults without retaining their payloads") {
    for ((sparkType, protoType, dtype, default) <- Seq(
      (BinaryType, "BYTES", DType.LIST, ProtobufDefaultValue.BinaryValue(Array[Byte](1))),
      (StringType, "STRING", DType.STRING, ProtobufDefaultValue.StringValue("abc")))) {
      val field = StructField("payload", sparkType)
      val info = ProtobufSchemaExtractor.extractFieldInfo(field,
        FakeFieldDescriptor("payload", 1, protoType, defaultValue = Some(default)),
        enumsAsInts = false).fold(fail(_), identity)
      def flatten(fieldInfo: ProtobufFieldInfo) =
        ProtobufSchemaValidator.toFlattenedFieldDescriptor(
          "payload", field, fieldInfo, -1, 0, dtype.getTypeId.getNativeId, isOutput = false)

      val flat = flatten(info).fold(fail(_), identity)
      assert(!flat.hasDefaultValue)
      assert(flat.defaultString == null)
      assert(flatten(info.copy(defaultValue = Some(ProtobufDefaultValue.IntValue(1L))))
        .left.toOption.exists(_.contains("Incompatible default value")))
    }
  }

  test("validator returns Left for incompatible default type instead of throwing") {
    val info = ProtobufFieldInfo(
      fieldNumber = 3,
      protoTypeName = "DOUBLE",
      sparkType = DoubleType,
      encoding = ENC_DEFAULT,
      isSupported = true,
      unsupportedReason = None,
      isRequired = false,
      defaultValue = Some(ProtobufDefaultValue.FloatValue(1.5f)),
      enumMetadata = None,
      isRepeated = false)

    val flat = ProtobufSchemaValidator.toFlattenedFieldDescriptor(
      path = "common.score",
      field = StructField("score", DoubleType, nullable = true),
      fieldInfo = info,
      parentIdx = -1,
      depth = 0,
      outputTypeId = DType.FLOAT64.getTypeId.getNativeId,
      isOutput = true)

    assert(flat.left.toOption.exists(
      _.contains("Incompatible default value for protobuf field 'common.score'")))
  }

  test("extractor maps scalar and repeated wire encodings") {
    for ((sparkType, protoType, encoding, wireType) <- Seq(
      (BooleanType, "BOOL", ENC_DEFAULT, WT_VARINT),
      (IntegerType, "SINT32", ENC_ZIGZAG, WT_VARINT),
      (IntegerType, "FIXED32", ENC_FIXED, WT_32BIT),
      (IntegerType, "SFIXED32", ENC_FIXED, WT_32BIT),
      (LongType, "FIXED64", ENC_FIXED, WT_64BIT),
      (FloatType, "FLOAT", ENC_DEFAULT, WT_32BIT),
      (DoubleType, "DOUBLE", ENC_DEFAULT, WT_64BIT),
      (StringType, "STRING", ENC_DEFAULT, WT_LEN),
      (BinaryType, "BYTES", ENC_DEFAULT, WT_LEN))) {
      for (repeated <- Seq(false, true)) {
        val dataType = if (repeated) ArrayType(sparkType) else sparkType
        assert(ProtobufSchemaExtractor.checkFieldSupport(
          dataType, protoType, repeated, enumsAsInts = false) == ((true, None, encoding)))
        assert(ProtobufSchemaExtractor.getWireType(protoType, encoding) == Right(wireType))
      }
    }
  }

  test("extractor accepts messages but rejects groups, maps, proto3, and strict UTF-8 schemas") {
    val nested = StructType(Seq(StructField("value", IntegerType)))
    for (dataType <- Seq(nested, ArrayType(nested))) {
      val repeated = dataType.isInstanceOf[ArrayType]
      assert(ProtobufSchemaExtractor.checkFieldSupport(
        dataType, "MESSAGE", repeated, enumsAsInts = false) == ((true, None, ENC_DEFAULT)))
      assert(!ProtobufSchemaExtractor.checkFieldSupport(
        dataType, "GROUP", repeated, enumsAsInts = false)._1)
    }
    // Spark decodes protobuf map fields, which are repeated messages, as MapType.
    assert(!ProtobufSchemaExtractor.checkFieldSupport(
      MapType(StringType, IntegerType), "MESSAGE", isRepeated = true, enumsAsInts = false)._1)
    val schema = StructType(Seq(StructField("value", StringType)))
    for (descriptor <- Seq(
      FakeMessageDescriptor("PROTO3", Map.empty),
      FakeMessageDescriptor("PROTO2", Map("value" -> FakeFieldDescriptor(
        "value", 1, "STRING")), javaStringCheckUtf8 = true))) {
      assert(ProtobufSchemaExtractor.analyzeAllFields(
        schema, descriptor, enumsAsInts = false, "test.Message").isLeft)
    }
    val field = FakeFieldDescriptor("status", 1, "ENUM", referencedTypeSyntax = Some("PROTO3"))
    assert(!ProtobufSchemaExtractor.extractFieldInfo(
      StructField("status", StringType), field, enumsAsInts = false).toOption.get.isSupported)
  }

  test("nested extracted schemas satisfy the JNI descriptor contract") {
    val childSchema = StructType(Seq(StructField("id", IntegerType)))
    val childDescriptor = FakeMessageDescriptor("PROTO2",
      Map("id" -> FakeFieldDescriptor("id", 1, "INT32")))
    val schema = StructType(Seq(StructField("single", childSchema),
      StructField("items", ArrayType(childSchema))))
    val descriptor = FakeMessageDescriptor("PROTO2", Map(
      "single" -> FakeFieldDescriptor("single", 1, "MESSAGE",
        messageDescriptor = Some(childDescriptor), referencedTypeSyntax = Some("PROTO2")),
      "items" -> FakeFieldDescriptor("items", 2, "MESSAGE", isRepeated = true,
        messageDescriptor = Some(childDescriptor), referencedTypeSyntax = Some("PROTO2"))))
    val infos = ProtobufSchemaExtractor.analyzeAllFields(
      schema, descriptor, enumsAsInts = false, "test.Message").fold(fail(_), identity)
    val childField = childSchema.fields.head
    val childInfo = ProtobufSchemaExtractor.extractFieldInfo(childField,
      childDescriptor.fields("id"), enumsAsInts = false).fold(fail(_), identity)
    val fields = schema.fields.zipWithIndex.flatMap { case (field, index) =>
      val parent = ProtobufSchemaValidator.toFlattenedFieldDescriptor(field.name,
        field, infos(field.name), -1, 0, DType.STRUCT.getTypeId.getNativeId, isOutput = true)
        .fold(fail(_), identity)
      val child = ProtobufSchemaValidator.toFlattenedFieldDescriptor(s"${field.name}.id",
        childField, childInfo, index * 2, 1, DType.INT32.getTypeId.getNativeId, isOutput = true)
        .fold(fail(_), identity)
      Array(parent, child)
    }
    val arrays = ProtobufSchemaValidator.toFlattenedSchemaArrays(fields)
    assert(arrays.parentIndices.toSeq == Seq(-1, 0, -1, 2))
    assert(arrays.depthLevels.toSeq == Seq(0, 1, 0, 1))
    assert(arrays.isRepeated.toSeq == Seq(false, false, true, false))
    assert(arrays.toJniDescriptor.numFields() == 4)
  }

  test("repeated fields per message are not capped by the occurrence-scan batch size") {
    val info = ProtobufFieldInfo(1, "INT32", ArrayType(IntegerType), ENC_DEFAULT,
      isSupported = true, None, isRequired = false, None, None, isRepeated = true)
    val flat = ProtobufSchemaValidator.toFlattenedFieldDescriptor("items",
      StructField("items", ArrayType(IntegerType)), info, -1, 0,
      DType.INT32.getTypeId.getNativeId, isOutput = true).toOption.get
    val fields = (1 to 33).map(number => flat.copy(fieldNumber = number))
    val arrays = ProtobufSchemaValidator.toFlattenedSchemaArrays(fields.toArray)
    assert(arrays.fieldNumbers.toSeq == (1 to 33))
    assert(arrays.isRepeated.forall(identity))
    assert(arrays.parentIndices.forall(_ == -1))
    assert(arrays.toJniDescriptor.numFields() == 33)
  }

  test("extractor rejects fixed32 widening to LongType") {
    for (protoType <- Seq("FIXED32", "SFIXED32")) {
      for (dataType <- Seq(LongType, ArrayType(LongType))) {
        val result = ProtobufSchemaExtractor.checkFieldSupport(
          dataType, protoType, dataType.isInstanceOf[ArrayType], enumsAsInts = false)
        assert(!result._1)
        assert(result._2.exists(_.contains("type mismatch")))
      }
    }
  }

  test("extractor preserves metadata failures without retrying failed enum reads") {
    val reason = "Failed to read protobuf default: enum read failed"
    for (defaultResult <- Seq(Left(reason), Right(None))) {
      var enumReads = 0
      val field = new ProtobufFieldDescriptor {
        def name: String = "status"
        def fieldNumber: Int = 1
        def protoTypeName: String = "ENUM"
        def isRepeated: Boolean = false
        def isRequired: Boolean = false
        def isInOneof: Boolean = false
        def explicitDefaultValue: Either[String, Option[ProtobufDefaultValue]] = defaultResult
        def enumMetadata: Option[ProtobufEnumMetadata] = {
          enumReads += 1
          throw new UnsupportedOperationException("enum read failed")
        }
        def messageDescriptor: Option[ProtobufMessageDescriptor] = None
        def referencedTypeSyntax: Option[String] = Some("PROTO2")
      }
      val schema = StructType(Seq(StructField("status", StringType)))
      val result = ProtobufSchemaExtractor.analyzeAllFields(schema,
        FakeMessageDescriptor("PROTO2", Map("status" -> field)), false, "test.Message")
      val info = result.toOption.get("status")
      assert(!info.isSupported && info.enumMetadata.isEmpty)
      assert(info.unsupportedReason.exists(_.contains("enum read failed")))
      assert(enumReads == (if (defaultResult.isLeft) 0 else 1))
      assert(ProtobufSchemaExtractor.extractFieldInfo(
        schema.fields.head, field, enumsAsInts = false).isLeft)
    }
  }

  test("extractor reports message descriptor lookup failures as Left") {
    val descriptor = new ProtobufMessageDescriptor {
      def syntax: String = "PROTO2"
      def findField(name: String): Option[ProtobufFieldDescriptor] =
        throw new UnsupportedOperationException("field lookup failed")
      def fieldNames: Seq[String] = Seq("id")
    }
    val result = ProtobufSchemaExtractor.analyzeAllFields(
      StructType(Seq(StructField("id", IntegerType))), descriptor, false, "test.Message")
    assert(result.left.toOption.exists(message =>
      message.contains("test.Message") && message.contains("field lookup failed")))
  }

  test("top-level extracted schemas satisfy the JNI descriptor contract") {
    val enumMeta = ProtobufEnumMetadata(Seq(
      ProtobufEnumValue(1, "EN"), ProtobufEnumValue(0, "UNKNOWN")))
    val schema = StructType(Seq(
      StructField("id", IntegerType), StructField("name", StringType),
      StructField("language", StringType), StructField("items", ArrayType(IntegerType))))
    val descriptor = FakeMessageDescriptor("PROTO2", Map(
      "id" -> FakeFieldDescriptor("id", 1, "INT32",
        defaultValue = Some(ProtobufDefaultValue.IntValue(7))),
      "name" -> FakeFieldDescriptor("name", 2, "STRING", isRequired = true),
      "language" -> FakeFieldDescriptor("language", 3, "ENUM",
        defaultValue = Some(ProtobufDefaultValue.EnumValue(1, "EN")),
        enumMetadata = Some(enumMeta)),
      "items" -> FakeFieldDescriptor("items", 4, "SINT32", isRepeated = true)))
    val infos = ProtobufSchemaExtractor.analyzeAllFields(
      schema, descriptor, enumsAsInts = false, "test.Message").toOption.get
    val types = Seq(DType.INT32, DType.STRING, DType.STRING, DType.INT32)
    val fields = schema.fields.zip(types).map { case (field, dtype) =>
      ProtobufSchemaValidator.toFlattenedFieldDescriptor(field.name, field, infos(field.name),
        -1, 0, dtype.getTypeId.getNativeId, isOutput = true).toOption.get
    }
    val arrays = ProtobufSchemaValidator.toFlattenedSchemaArrays(fields)
    assert(arrays.fieldNumbers.toSeq == Seq(1, 2, 3, 4))
    assert(arrays.defaultInts.toSeq == Seq(7L, 0L, 1L, 0L))
    assert(arrays.isRequired.toSeq == Seq(false, true, false, false))
    assert(arrays.hasDefaultValue.toSeq == Seq(true, false, true, false))
    assert(arrays.isRepeated.toSeq == Seq(false, false, false, true))
    assert(arrays.encodings.toSeq == Seq(ENC_DEFAULT, ENC_DEFAULT, ENC_ENUM_STRING, ENC_ZIGZAG))
    assert(new String(arrays.defaultStrings(2), "UTF-8") == "EN")
    assert(arrays.toJniDescriptor.numFields() == 4)
  }

  test("field reads merge paths and keep whole reads whole") {
    import FieldReads._
    val reads = path(Seq("a", "b")).merge(path(Seq("a", "c"))).merge(path(Seq("d")))
    assert(reads.child("a").flatMap(_.child("b")).contains(All))
    assert(reads.child("a").flatMap(_.child("c")).contains(All))
    assert(reads.child("a").flatMap(_.child("e")).isEmpty)
    assert(reads.child("d").flatMap(_.child("anything")).contains(All))
    assert(reads.child("e").isEmpty)
    assert(path(Seq("a")).merge(path(Seq("a", "b"))).child("a").contains(All))
    assert(Unread.merge(path(Seq.empty)) == All)
  }

  test("a JNI schema may hide the children of an output message") {
    // message Outer { Inner inner = 1; }  message Inner { int32 read = 1; int32 unread = 2; }
    val fields = Seq(
      FlattenedFieldDescriptor(1, -1, 0, WT_LEN, DType.STRUCT.getTypeId.getNativeId,
        ENC_DEFAULT, isRepeated = false, isRequired = false, hasDefaultValue = false,
        isOutput = true, defaultInt = 0, defaultFloat = 0, defaultBool = false,
        defaultString = null, enumValidValues = null, enumNames = null),
      FlattenedFieldDescriptor(1, 0, 1, WT_VARINT, DType.INT32.getTypeId.getNativeId,
        ENC_DEFAULT, isRepeated = false, isRequired = false, hasDefaultValue = false,
        isOutput = true, defaultInt = 0, defaultFloat = 0, defaultBool = false,
        defaultString = null, enumValidValues = null, enumNames = null),
      FlattenedFieldDescriptor(2, 0, 1, WT_VARINT, DType.INT32.getTypeId.getNativeId,
        ENC_DEFAULT, isRepeated = false, isRequired = false, hasDefaultValue = false,
        isOutput = false, defaultInt = 0, defaultFloat = 0, defaultBool = false,
        defaultString = null, enumValidValues = null, enumNames = null))
    val arrays = ProtobufSchemaValidator.toFlattenedSchemaArrays(fields.toArray)
    assert(arrays.toJniDescriptor.numFields() == 3)
  }

  private case class FakeScan(override val output: Seq[Attribute]) extends LeafExecNode {
    override protected def doExecute(): RDD[InternalRow] =
      throw new UnsupportedOperationException("not needed")
  }

  private case class FakeDecode(
      child: Expression,
      override val dataType: StructType,
      isDeterministic: Boolean = true) extends UnaryExpression {
    override lazy val deterministic: Boolean = isDeterministic
    override def nullable: Boolean = true
    override protected def doGenCode(ctx: CodegenContext, ev: ExprCode): ExprCode =
      throw new UnsupportedOperationException("not needed")
    override protected def withNewChildInternal(newChild: Expression): Expression =
      copy(child = newChild)
  }

  private def analyzeReads(
      plans: Seq[SparkPlan],
      decode: Expression,
      isDecode: Option[Expression => Boolean] = None): FieldReads = {
    val pred = isDecode.getOrElse((e: Expression) => (e eq decode) || e.semanticEquals(decode))
    FieldReads.analyzePlans(plans, pred)
  }

  private def mockAggregate(
      grouping: Seq[NamedExpression],
      aggregates: Seq[AggregateExpression],
      results: Seq[NamedExpression]): SparkPlan = {
    val aggExec = mock(classOf[SparkPlan],
      withSettings().extraInterfaces(classOf[BaseAggregateExec]))
      .asInstanceOf[SparkPlan with BaseAggregateExec]
    when(aggExec.groupingExpressions).thenReturn(grouping)
    when(aggExec.aggregateExpressions).thenReturn(aggregates)
    when(aggExec.resultExpressions).thenReturn(results)
    when(aggExec.output).thenReturn(results.map(_.toAttribute))
    aggExec
  }

  private val itemStructType = StructType(Seq(
    StructField("a", IntegerType, nullable = true),
    StructField("b", StringType, nullable = true)))
  private val nestedRootType = StructType(Seq(
    StructField("top", IntegerType, nullable = true),
    StructField("child", itemStructType, nullable = true),
    StructField("items", ArrayType(itemStructType, containsNull = false), nullable = true)))

  test("field reads trace carried struct through project, filter, sort, and aggregate") {
    import FieldReads._
    val bin = AttributeReference("bin", BinaryType, nullable = true)()
    val scan = FakeScan(Seq(bin))
    val decode = FakeDecode(bin, nestedRootType)
    val decodedAlias = Alias(decode, "d")()
    val d = decodedAlias.toAttribute
    val decodeProj = ProjectExec(Seq(decodedAlias), scan)

    // Project (alias) -> Project (pass-through) -> Filter -> Sort -> Project
    val passProj = ProjectExec(Seq(d), decodeProj)
    val itemsA = GetArrayStructFields(GetStructField(d, 2, Some("items")),
      itemStructType("a"), 0, 2, containsNull = true)
    val filter = FilterExec(IsNotNull(itemsA), passProj)
    val child = GetStructField(d, 1, Some("child"))
    val childA = GetStructField(child, 0, Some("a"))
    val order = SortOrder(GetStructField(d, 0, Some("top")), Ascending,
      sameOrderExpressions = Seq(childA))
    val sort = SortExec(Seq(order), global = false, filter)
    val topProj = ProjectExec(
      Seq(Alias(GetStructField(child, 1, Some("b")), "cb")()), sort)
    assert(analyzeReads(Seq(decodeProj, passProj, filter, sort, topProj), decode) ==
      path(Seq("top")).merge(path(Seq("child", "b"))).merge(pathTo(Seq("items"), Unread)))

    // Project (alias) -> BaseAggregateExec (grouping, aggregate function arg, aggregate filter).
    // Mock BaseAggregateExec rather than constructing HashAggregateExec so the test stays
    // independent of Spark/Databricks HashAggregateExec constructor differences.
    val groupKey = Alias(childA, "ca")()
    val itemsB = GetArrayStructFields(GetStructField(d, 2, Some("items")),
      itemStructType("b"), 1, 2, containsNull = true)
    val aggFilter = GreaterThan(GetStructField(d, 0, Some("top")), Literal(0))
    val aggExpr = AggregateExpression(Count(Seq(itemsB)), Partial, isDistinct = false,
      filter = Some(aggFilter))
    val agg = mockAggregate(
      grouping = Seq(groupKey),
      aggregates = Seq(aggExpr),
      results = Seq(groupKey.toAttribute, aggExpr.resultAttribute))
    assert(analyzeReads(Seq(decodeProj, agg), decode) ==
      path(Seq("top")).merge(path(Seq("child", "a"))).merge(path(Seq("items", "b"))))

    // Whole struct as a grouping key reads every field.
    val wholeAgg = mockAggregate(
      grouping = Seq(d),
      aggregates = Nil,
      results = Seq(d))
    assert(analyzeReads(Seq(decodeProj, wholeAgg), decode) == All)
  }

  test("field reads trace ElementAt, dynamic indices, boundaries, and non-deterministic decodes") {
    import FieldReads._
    val bin = AttributeReference("bin", BinaryType, nullable = true)()
    val scan = FakeScan(Seq(bin))
    val decode = FakeDecode(bin, nestedRootType)

    // ElementAt on an array with a dynamic index that reads another field of the same struct.
    val elemAt = new ElementAt(GetStructField(decode, 2, Some("items")),
      GetStructField(decode, 0, Some("top")))
    val elemProj = ProjectExec(Seq(Alias(GetStructField(elemAt, 1, Some("b")), "b")()), scan)
    assert(analyzeReads(Seq(elemProj), decode) == path(Seq("top")).merge(path(Seq("items", "b"))))

    // GetArrayItem on an array element.
    val arrayItem = GetArrayItem(GetStructField(decode, 2, Some("items")), Literal(0),
      failOnError = false)
    val itemProj = ProjectExec(Seq(Alias(GetStructField(arrayItem, 0, Some("a")), "a")()), scan)
    assert(analyzeReads(Seq(itemProj), decode) == path(Seq("items", "a")))

    val decodedAlias = Alias(decode, "d")()
    val decodeProj = ProjectExec(Seq(decodedAlias), scan)
    // Query output and unsupported plans read the struct as a whole.
    assert(analyzeReads(Seq(decodeProj), decode) == All)
    assert(analyzeReads(Seq(decodeProj, LocalLimitExec(5, decodeProj)), decode) == All)
    // Carrying the struct to a projection that drops it leaves every field unread.
    val dropProj = ProjectExec(Seq(Alias(Literal(1), "one")()), decodeProj)
    assert(analyzeReads(Seq(decodeProj, dropProj), decode) == Unread)
    // Missing the plan or the decode expression in it fails closed to All.
    assert(analyzeReads(Seq.empty, decode) == All)
    assert(analyzeReads(Seq(elemProj), decode, isDecode = Some(_ => false)) == All)

    // GetArrayStructFields must resolve the canonical schema field name via ordinal, not
    // the query spelling carried in g.field.name (which differs under caseSensitive=false).
    val upperField = itemStructType("a").copy(name = "A")
    val mixedCaseArray = GetArrayStructFields(GetStructField(decode, 2, Some("ITEMS")),
      upperField, 0, 2, containsNull = true)
    val mixedCaseProj = ProjectExec(Seq(Alias(mixedCaseArray, "item_a")()), scan)
    assert(analyzeReads(Seq(mixedCaseProj), decode) == path(Seq("items", "a")))

    // Non-deterministic decode expressions do not match semanticEquals, so reference identity
    // must still trace their field reads (and never fall through to Unread).
    val nonDetDecode = FakeDecode(bin, nestedRootType, isDeterministic = false)
    val nonDetProj = ProjectExec(
      Seq(Alias(GetStructField(nonDetDecode, 0, Some("top")), "top")()), scan)
    assert(analyzeReads(Seq(nonDetProj), nonDetDecode) == path(Seq("top")))
    assert(analyzeReads(Seq(nonDetProj), nonDetDecode,
      isDecode = Some(_.semanticEquals(nonDetDecode))) == All)
  }

  test("field reads prune unread children for IsNull, IsNotNull, and Size") {
    import FieldReads._
    val bin = AttributeReference("bin", BinaryType, nullable = true)()
    val scan = FakeScan(Seq(bin))
    val decode = FakeDecode(bin, nestedRootType)

    // Root null check does not read any child field (neither in Project nor in Filter).
    val isNotNullProj = ProjectExec(Seq(Alias(IsNotNull(decode), "ok")()), scan)
    val isNullProj = ProjectExec(Seq(Alias(IsNull(decode), "is_null")()), scan)
    val isNotNullFilter = FilterExec(IsNotNull(decode), scan)
    assert(analyzeReads(Seq(isNotNullProj), decode) == Unread)
    assert(analyzeReads(Seq(isNullProj), decode) == Unread)
    assert(analyzeReads(Seq(isNotNullFilter), decode) == Unread)
    // Fail-closed guard still triggers when the decode expression is absent.
    assert(analyzeReads(Seq(isNotNullProj), decode, isDecode = Some(_ => false)) == All)

    // Root null check paired with a top-level read keeps only the read field.
    val topAndNullProj = ProjectExec(Seq(
      Alias(GetStructField(decode, 0, Some("top")), "top")(),
      Alias(IsNotNull(decode), "ok")()), scan)
    assert(analyzeReads(Seq(topAndNullProj), decode) == path(Seq("top")))

    // Child struct null check and array size/null check keep the container visible with
    // Unread children so its validity/offsets are materialized without decoding subfields.
    val childNullProj = ProjectExec(
      Seq(Alias(IsNotNull(GetStructField(decode, 1, Some("child"))), "has_child")()), scan)
    assert(analyzeReads(Seq(childNullProj), decode) == pathTo(Seq("child"), Unread))

    val items = GetStructField(decode, 2, Some("items"))
    val itemsSizeProj = ProjectExec(Seq(Alias(Size(items), "cnt")()), scan)
    assert(analyzeReads(Seq(itemsSizeProj), decode) == pathTo(Seq("items"), Unread))

    val itemsA = GetArrayStructFields(items, itemStructType("a"), 0, 2, containsNull = true)
    Seq(Size(itemsA), IsNull(itemsA), IsNotNull(itemsA)).foreach { expr =>
      val proj = ProjectExec(Seq(Alias(expr, "result")()), scan)
      assert(analyzeReads(Seq(proj), decode) == pathTo(Seq("items"), Unread))
    }
    // Unlike the array itself, an individual element can be null because its field is null.
    val firstA = GetArrayItem(itemsA, Literal(0), failOnError = false)
    val firstNull = ProjectExec(Seq(Alias(IsNull(firstA), "is_null")()), scan)
    assert(analyzeReads(Seq(firstNull), decode) == path(Seq("items", "a")))

    // Typical Spark-generated filter pushed below Project for explode(parsed.items).
    val explodeFilter = FilterExec(
      And(And(IsNotNull(decode), GreaterThan(Size(items), Literal(0))), IsNotNull(items)), scan)
    assert(analyzeReads(Seq(explodeFilter), decode) == pathTo(Seq("items"), Unread))

    // Dynamic index reads inside IsNotNull(items[top]) are still recorded.
    val elemAt = new ElementAt(items, GetStructField(decode, 0, Some("top")))
    val elemNullProj = ProjectExec(Seq(Alias(IsNotNull(elemAt), "ok")()), scan)
    assert(analyzeReads(Seq(elemNullProj), decode) ==
      pathTo(Seq("items"), Unread).merge(path(Seq("top"))))
  }

  test("field reads trace carried sub-structs and GenerateExec explode/posexplode") {
    import FieldReads._
    val bin = AttributeReference("bin", BinaryType, nullable = true)()
    val otherArr = AttributeReference("other", ArrayType(IntegerType), nullable = true)()
    val scan = FakeScan(Seq(bin, otherArr))
    val decode = FakeDecode(bin, nestedRootType)

    // Carried sub-struct alias through ProjectExec -> FilterExec -> ProjectExec.
    val childAlias = Alias(GetStructField(decode, 1, Some("child")), "c")()
    val childAttr = childAlias.toAttribute
    val childProj = ProjectExec(Seq(childAlias), scan)
    val childFilter = FilterExec(IsNotNull(childAttr), childProj)
    val childRead = ProjectExec(
      Seq(Alias(GetStructField(childAttr, 1, Some("b")), "cb")()), childFilter)
    assert(analyzeReads(Seq(childProj, childFilter, childRead), decode) == path(Seq("child", "b")))
    // Carried sub-struct reaching query output reads only that sub-struct as a whole.
    assert(analyzeReads(Seq(childProj), decode) == path(Seq("child")))
    assert(analyzeReads(Seq(childProj, LocalLimitExec(5, childProj)), decode) ==
      path(Seq("child")))
    // Carried sub-struct dropped by an outer projection or null-checked in an aggregate
    // keeps the container visible with Unread children.
    val dropChildProj = ProjectExec(Seq(Alias(Literal(1), "one")()), childProj)
    assert(analyzeReads(Seq(childProj, dropChildProj), decode) == pathTo(Seq("child"), Unread))
    val childNullKey = Alias(IsNotNull(childAttr), "has_c")()
    val aggChildNull = mockAggregate(
      grouping = Seq(childNullKey),
      aggregates = Seq(AggregateExpression(Count(Seq(Literal(1))), Partial, isDistinct = false)),
      results = Seq(childNullKey.toAttribute))
    assert(analyzeReads(Seq(childProj, aggChildNull), decode) == pathTo(Seq("child"), Unread))

    // Carried array element with dynamic index preserves both the index read and element pruning.
    val firstItemAlias = Alias(
      new ElementAt(GetStructField(decode, 2, Some("items")),
        GetStructField(decode, 0, Some("top"))),
      "first_item")()
    val firstItemProj = ProjectExec(Seq(firstItemAlias), scan)
    val firstItemRead = ProjectExec(
      Seq(Alias(GetStructField(firstItemAlias.toAttribute, 0, Some("a")), "fa")()), firstItemProj)
    assert(analyzeReads(Seq(firstItemProj, firstItemRead), decode) ==
      path(Seq("items", "a")).merge(path(Seq("top"))))

    // Project([decode.items AS items]) -> GenerateExec(Explode/PosExplode, outer=false/true)
    // -> Project([item.a]).
    val itemsAlias = Alias(GetStructField(decode, 2, Some("items")), "items")()
    val itemsAttr = itemsAlias.toAttribute
    val extractProj = ProjectExec(Seq(itemsAlias, childAlias), scan)
    assert(analyzeReads(Seq(extractProj), decode) == path(Seq("items")).merge(path(Seq("child"))))

    val itemAttr = AttributeReference("item", itemStructType, nullable = false)()
    val posAttr = AttributeReference("pos", IntegerType, nullable = false)()

    for (outer <- Seq(false, true)) {
      val genExplode = GenerateExec(Explode(itemsAttr), requiredChildOutput = Seq(childAttr),
        outer = outer, generatorOutput = Seq(itemAttr), child = extractProj)
      val readItemAndChild = ProjectExec(Seq(
        Alias(GetStructField(itemAttr, 0, Some("a")), "ia")(),
        Alias(GetStructField(childAttr, 1, Some("b")), "cb")()), genExplode)
      assert(analyzeReads(Seq(extractProj, genExplode, readItemAndChild), decode) ==
        path(Seq("items", "a")).merge(path(Seq("child", "b"))))

      val genPosExplode = GenerateExec(PosExplode(itemsAttr), requiredChildOutput = Nil,
        outer = outer, generatorOutput = Seq(posAttr, itemAttr), child = extractProj)
      val readPosAndItemB = ProjectExec(Seq(
        posAttr, Alias(GetStructField(itemAttr, 1, Some("b")), "ib")()), genPosExplode)
      assert(analyzeReads(Seq(extractProj, genPosExplode, readPosAndItemB), decode) ==
        path(Seq("items", "b")).merge(pathTo(Seq("child"), Unread)))

      // No element fields read (e.g., count(*) after explode): keep items visible with Unread
      // children so array lengths still determine the output row count.
      val itemsOnlyProj = ProjectExec(Seq(itemsAlias), scan)
      val genCount = GenerateExec(Explode(itemsAttr), requiredChildOutput = Nil,
        outer = outer, generatorOutput = Seq(itemAttr), child = itemsOnlyProj)
      val countProj = ProjectExec(Seq(Alias(Literal(1), "one")()), genCount)
      assert(analyzeReads(Seq(itemsOnlyProj, genCount, countProj), decode) ==
        pathTo(Seq("items"), Unread))
    }

    // Explode directly on decode.items without an intermediate ProjectExec.
    val directGen = GenerateExec(Explode(GetStructField(decode, 2, Some("items"))),
      requiredChildOutput = Nil, outer = false, generatorOutput = Seq(itemAttr), child = scan)
    val directRead = ProjectExec(
      Seq(Alias(GetStructField(itemAttr, 0, Some("a")), "ia")()), directGen)
    assert(analyzeReads(Seq(directGen, directRead), decode) == path(Seq("items", "a")))

    // Exploded element reaching query output reads all of items, while top/child stay pruned.
    val itemsOnlyProj = ProjectExec(Seq(itemsAlias), scan)
    val genOut = GenerateExec(Explode(itemsAttr), requiredChildOutput = Nil,
      outer = false, generatorOutput = Seq(itemAttr), child = itemsOnlyProj)
    assert(analyzeReads(Seq(itemsOnlyProj, genOut), decode) == path(Seq("items")))

    // Exploding an unrelated array while carrying d through requiredChildOutput keeps pruning.
    val dAlias = Alias(decode, "d")()
    val dAttr = dAlias.toAttribute
    val carryProj = ProjectExec(Seq(dAlias, otherArr), scan)
    val unrelatedElem = AttributeReference("u", IntegerType, nullable = true)()
    val unrelatedGen = GenerateExec(Explode(otherArr), requiredChildOutput = Seq(dAttr),
      outer = false, generatorOutput = Seq(unrelatedElem), child = carryProj)
    val readTop = ProjectExec(
      Seq(Alias(GetStructField(dAttr, 0, Some("top")), "top")(), unrelatedElem), unrelatedGen)
    assert(analyzeReads(Seq(carryProj, unrelatedGen, readTop), decode) == path(Seq("top")))

    // Unsupported generator (Inline) fails closed on the referenced items subtree, keeping
    // unrelated fields pruned.
    val inlineGen = GenerateExec(Inline(itemsAttr), requiredChildOutput = Nil,
      outer = false,
      generatorOutput = Seq(
        AttributeReference("a", IntegerType, nullable = true)(),
        AttributeReference("b", StringType, nullable = true)()),
      child = itemsOnlyProj)
    val inlineProj = ProjectExec(Seq(inlineGen.generatorOutput.head), inlineGen)
    assert(analyzeReads(Seq(itemsOnlyProj, inlineGen, inlineProj), decode) == path(Seq("items")))

    // Two levels of nested repeated message explodes prune unused fields at both levels.
    val subType = StructType(Seq(
      StructField("k", IntegerType, nullable = true),
      StructField("v", StringType, nullable = true)))
    val midType = StructType(Seq(
      StructField("mid_unused", StringType, nullable = true),
      StructField("subs", ArrayType(subType, containsNull = false), nullable = true)))
    val deepRootType = StructType(Seq(
      StructField("mid_index", IntegerType, nullable = true),
      StructField("mids", ArrayType(midType, containsNull = false), nullable = true)))
    val deepDecode = FakeDecode(bin, deepRootType)
    val mids = GetStructField(deepDecode, 1, Some("mids"))
    val midsAlias = Alias(mids, "mids")()
    val p0 = ProjectExec(Seq(midsAlias), scan)
    val midAttr = AttributeReference("mid", midType, nullable = false)()
    val g1 = GenerateExec(Explode(midsAlias.toAttribute), Nil, outer = false, Seq(midAttr), p0)
    val subsAlias = Alias(GetStructField(midAttr, 1, Some("subs")), "subs")()
    val p1 = ProjectExec(Seq(subsAlias), g1)
    val subAttr = AttributeReference("sub", subType, nullable = false)()
    val g2 = GenerateExec(Explode(subsAlias.toAttribute), Nil, outer = false, Seq(subAttr), p1)
    val readK = Seq(Alias(GetStructField(subAttr, 0, Some("k")), "k")())
    val p2 = ProjectExec(readK, g2)
    assert(analyzeReads(Seq(p0, g1, p1, g2, p2), deepDecode) == path(Seq("mids", "subs", "k")))

    // Only GenerateExec reads the index in explode(mids[mid_index].subs).
    val midIndex = GetStructField(deepDecode, 0, Some("mid_index"))
    val mid = GetArrayItem(mids, midIndex, failOnError = false)
    val indexedGen = GenerateExec(Explode(GetStructField(mid, 1, Some("subs"))),
      Nil, outer = false, Seq(subAttr), scan)
    val indexedRead = ProjectExec(readK, indexedGen)
    assert(analyzeReads(Seq(indexedGen, indexedRead), deepDecode) ==
      path(Seq("mids", "subs", "k")).merge(path(Seq("mid_index"))))

    // Exploding a scalar array records canonical path(Seq("nums")) (same leaf as Size/IsNotNull).
    val scalarArrRootType = StructType(Seq(
      StructField("nums", ArrayType(IntegerType, containsNull = false), nullable = true),
      StructField("unused", StringType, nullable = true)))
    val scalarArrDecode = FakeDecode(bin, scalarArrRootType)
    val numAttr = AttributeReference("n", IntegerType, nullable = false)()
    val scalarGen = GenerateExec(Explode(GetStructField(scalarArrDecode, 0, Some("nums"))),
      Nil, outer = false, Seq(numAttr), scan)
    val scalarRead = ProjectExec(Seq(numAttr), scalarGen)
    assert(analyzeReads(Seq(scalarGen, scalarRead), scalarArrDecode) == path(Seq("nums")))
  }
}
