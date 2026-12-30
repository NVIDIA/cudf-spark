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
{"spark":["400","420"],"carryForward":"all"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids

import java.nio.{ByteBuffer, ByteOrder}
import java.util.{Arrays, Optional}

import scala.collection.mutable

import ai.rapids.cudf.{ColumnVector, ColumnView, DType, HostColumnVector, VariantOperationResult}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuVariantExtraction.{BatchCheck, ExceedsSizeLimit,
  InvalidMetadataHeader, UnrecognizedPrimitiveAt}
import com.nvidia.spark.rapids.spill.SpillFramework
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, AttributeSeq,
  BoundReference, Expression, Literal, NamedExpression}
import org.apache.spark.sql.catalyst.expressions.variant.VariantGet
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuAnd, GpuContains, GpuGetStructField, GpuMultiContains,
  GpuNot, GpuOr}
import org.apache.spark.sql.rapids.catalyst.expressions.GpuEquivalentExpressions
import org.apache.spark.sql.types.{BooleanType, ByteType, DataType, Decimal, DecimalType,
  DoubleType, FloatType, IntegerType, LongType, ShortType, StringType, TimestampType, VariantType}
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.unsafe.types.{UTF8String, VariantVal}

class GpuMultiVariantGetSuite extends AnyFunSuite with BeforeAndAfterAll {
  override def beforeAll(): Unit = {
    super.beforeAll()
    // The CPU bridge uses spillable columnar-to-row conversion, even for small batches.
    SpillFramework.initialize(new RapidsConf(Map(
      RapidsConf.CHUNKED_PACK_BOUNCE_BUFFER_SIZE.key -> "1MB",
      RapidsConf.CHUNKED_PACK_BOUNCE_BUFFER_COUNT.key -> "1",
      RapidsConf.SPILL_TO_DISK_BOUNCE_BUFFER_SIZE.key -> "1MB",
      RapidsConf.SPILL_TO_DISK_BOUNCE_BUFFER_COUNT.key -> "1")))
  }

  override def afterAll(): Unit = {
    try {
      SpillFramework.shutdown()
    } finally {
      super.afterAll()
    }
  }

  // A small Variant encoder: one-byte field ids, offsets and sizes, and keys sorted by name, so
  // that a field's id order is its name order. Databricks does not expose Spark's VariantBuilder.
  private val keys = Seq("a", "b", "c", "d", "f", "h", "n", "s", "t", "x", "y")
  private val metadata: Array[Byte] = {
    val bytes = keys.map(_.getBytes("UTF-8"))
    Array[Byte](1, keys.length.toByte) ++ bytes.scanLeft(0)(_ + _.length).map(_.toByte) ++
      bytes.flatten
  }

  private def obj(fields: (String, Array[Byte])*): Array[Byte] = {
    val sorted = fields.sortBy(_._1)
    val offsets = sorted.scanLeft(0)(_ + _._2.length)
    Array[Byte](2, sorted.length.toByte) ++ sorted.map(f => keys.indexOf(f._1).toByte) ++
      offsets.map(_.toByte) ++ sorted.flatMap(_._2)
  }

  private def arr(elements: Array[Byte]*): Array[Byte] = {
    val offsets = elements.scanLeft(0)(_ + _.length)
    Array[Byte](3, elements.length.toByte) ++ offsets.map(_.toByte) ++ elements.flatten
  }

  private def littleEndian(width: Int)(put: ByteBuffer => ByteBuffer): Array[Byte] =
    put(ByteBuffer.allocate(width).order(ByteOrder.LITTLE_ENDIAN)).array

  private def int8(v: Int): Array[Byte] = Array[Byte](12, v.toByte)
  private def int16(v: Int): Array[Byte] = Array[Byte](16) ++ littleEndian(2)(_.putShort(v.toShort))
  private def dbl(v: Double): Array[Byte] = Array[Byte](28) ++ littleEndian(8)(_.putDouble(v))
  private def flt(v: Float): Array[Byte] = Array[Byte](56) ++ littleEndian(4)(_.putFloat(v))
  private def dec4(unscaled: Int, scale: Int): Array[Byte] =
    Array[Byte](32, scale.toByte) ++ littleEndian(4)(_.putInt(unscaled))
  private def timestamp(micros: Long): Array[Byte] =
    Array[Byte](48) ++ littleEndian(8)(_.putLong(micros))
  private def str(s: String): Array[Byte] = {
    val utf8 = s.getBytes("UTF-8")
    Array(((utf8.length << 2) | 1).toByte) ++ utf8
  }
  private def unknownPrimitive(id: Int): Array[Byte] = Array((id << 2).toByte) ++ new Array[Byte](8)
  private val variantNull = Array[Byte](0)
  private val variantTrue = Array[Byte](4)

  private type Rows = Seq[Option[Array[Byte]]]

  // Covers decoded values, missing paths, Variant nulls, a SQL-null parent (None), type
  // mismatches that need the CPU, non-ASCII strings, arrays, decimals and timestamps.
  private val rows: Rows = Seq(
    Some(obj("a" -> obj("b" -> int8(1), "c" -> str("x")), "b" -> int16(300),
      "d" -> arr(int8(1), int8(2)), "f" -> flt(2.5f), "h" -> int8(3),
      "n" -> dec4(12345, 2), "s" -> str("hi"),
      "t" -> timestamp(1500000L), "x" -> dbl(1.5), "y" -> variantTrue)),
    Some(obj("a" -> obj("b" -> int8(-7)), "b" -> int8(5), "d" -> arr(int8(4)),
      "h" -> str("oops"), "n" -> dec4(-5, 1), "s" -> str("été"),
      "t" -> str("1970-01-01 00:00:00"), "x" -> dbl(-0.25), "y" -> variantTrue)),
    Some(obj("a" -> variantNull, "b" -> variantNull, "s" -> variantNull, "n" -> dec4(1, 0))),
    None,
    Some(obj()),
    Some(obj("a" -> obj("c" -> str("y")), "b" -> int16(-32000), "h" -> str("12"),
      "n" -> dec4(99, 3), "t" -> variantTrue)))

  private case class Field(path: String, dataType: DataType, zone: String = "UTC",
      castStringToTimestamp: Boolean = true) {
    // The path as the planner passes it on.
    def gpuPath: String = GpuVariantGet.parseSupportedPath(path).get
    def cpu: VariantGet = VariantGet(BoundReference(0, VariantType, nullable = true),
      Literal(path), dataType, failOnError = false, timeZoneId = Some(zone))
    def gpu(child: Expression): GpuVariantGet =
      GpuVariantGet(child, gpuPath, dataType, cpu, castStringToTimestamp)
  }

  // Fields that stay on the GPU, $.b read as two types, $.b as a string and $.h, which need the
  // CPU, a decimal with missing rows, which needs the CPU, timestamps, a missing path, and an
  // object and an array whose elements are read too. Those two need the CPU as strings.
  private val fields = Seq(
    Field("$.a.b", IntegerType), Field("$.a.c", StringType), Field("$.b", LongType),
    Field("$.b", ShortType), Field("$.b", StringType), Field("$.d[0]", ByteType),
    Field("$.d[1]", IntegerType), Field("$.h", IntegerType), Field("$.n", DecimalType(10, 2)),
    Field("$.s", StringType), Field("$.t", TimestampType, "America/Los_Angeles"),
    Field("$.x", DoubleType), Field("$.y", BooleanType), Field("$.f", FloatType),
    Field("$.missing", FloatType), Field("$.a", StringType), Field("$.d", StringType))
  private val cpuOrdinals = Seq(4, 7, 8, 15, 16)

  private val inputRef =
    GpuBoundReference(0, VariantType, nullable = true)(NamedExpression.newExprId, "v")

  private val byteListType = new HostColumnVector.ListType(
    true, new HostColumnVector.BasicType(false, DType.UINT8))

  private def binaries(values: Seq[Array[Byte]], asString: Boolean): ColumnVector =
    if (asString) {
      ColumnVector.fromUTF8Strings(values: _*)
    } else {
      ColumnVector.fromLists(byteListType,
        values.map(b => Arrays.asList(b.map(Byte.box): _*)): _*)
    }

  /** A batch of one Variant column; a None row has a SQL-null parent over `hidden`. */
  private def withBatch[T](
      input: Rows,
      hidden: Array[Byte] = obj(),
      asString: Boolean = false,
      meta: Array[Byte] = metadata)(f: ColumnarBatch => T): T = {
    val values = input.map(_.getOrElse(hidden))
    val variant = withResource(binaries(values, asString)) { value =>
      withResource(binaries(values.map(_ => meta), asString)) { metas =>
        val validity = input.map(_.map(_ => Int.box(1)).orNull)
        withResource(ColumnVector.fromBoxedInts(validity: _*)) { mask =>
          withResource(new ColumnView(DType.STRUCT, input.length,
              Optional.of[java.lang.Long](mask.getNullCount), mask.getValid, null,
              Array[ColumnView](value, metas)))(_.copyToColumnVector())
        }
      }
    }
    withResource(new ColumnarBatch(Array(new GpuColumnVector(VariantType, variant)),
      input.length))(f)
  }

  private def hostValues(column: ColumnView, dataType: DataType): Seq[Any] = {
    withResource(column.copyToHost()) { host =>
      (0 until host.getRowCount.toInt).map { i =>
        if (host.isNull(i)) {
          null
        } else {
          dataType match {
            case BooleanType => host.getBoolean(i)
            case ByteType => host.getByte(i)
            case ShortType => host.getShort(i)
            case IntegerType => host.getInt(i)
            case LongType | TimestampType => host.getLong(i)
            case FloatType => host.getFloat(i)
            case DoubleType => host.getDouble(i)
            case StringType => host.getJavaString(i)
            case _: DecimalType => host.getBigDecimal(i)
            case other => fail(s"unexpected type $other")
          }
        }
      }
    }
  }

  private def sparkValues(
      input: Rows,
      field: Field,
      meta: Array[Byte] = metadata): Seq[Any] = {
    val cpu = field.cpu
    input.map { row =>
      cpu.eval(InternalRow(row.map(new VariantVal(_, meta)).orNull)) match {
        case s: UTF8String => s.toString
        case d: Decimal => d.toJavaBigDecimal
        case other => other
      }
    }
  }

  private val DefaultExtraBytes =
    RapidsConf.VARIANT_MULTI_FIELD_MAX_EXTRA_BYTES_PER_CALL.get(new SQLConf)

  private def multi(
      gets: Seq[GpuVariantGet],
      maxExtraBytes: Long = DefaultExtraBytes): GpuMultiVariantGet =
    GpuMultiVariantGet(inputRef, gets)(maxExtraBytes)

  /** Records which extractions a field decodes and when it is evaluated on the CPU. */
  private class RecordingGet(
      field: Field,
      onDecode: GpuVariantExtraction.Extraction => Unit = _ => (),
      onCpu: () => Unit = () => ())
    extends GpuVariantGet(inputRef, field.gpuPath, field.dataType, field.cpu,
      field.castStringToTimestamp) {
    var extraction: GpuVariantExtraction.Extraction = _
    var decoded: Option[ColumnVector] = None
    var cpuCalls = 0

    override private[rapids] def decode(
        extraction: GpuVariantExtraction.Extraction): Option[ColumnVector] = {
      this.extraction = extraction
      onDecode(extraction)
      decoded = super.decode(extraction)
      decoded
    }

    override private[rapids] def evaluateOnCpu(input: GpuColumnVector): ColumnVector = {
      cpuCalls += 1
      onCpu()
      super.evaluateOnCpu(input)
    }
  }

  private def evaluate(
      gets: Seq[GpuVariantGet],
      batch: ColumnarBatch,
      maxExtraBytes: Long = DefaultExtraBytes): Seq[Seq[Any]] =
    withResource(multi(gets, maxExtraBytes).columnarEval(batch)) { result =>
      assert(result.getBase.getNumChildren == gets.length)
      assert(result.getBase.getNullCount == 0)
      gets.zipWithIndex.map { case (get, i) =>
        withResource(result.getBase.getChildColumnView(i))(hostValues(_, get.dataType))
      }
    }

  /** Checks each combined field against Spark and against the field's own evaluation. */
  private def assertMatchesSpark(
      input: Rows,
      fs: Seq[Field] = fields,
      maxExtraBytes: Long = DefaultExtraBytes,
      hidden: Array[Byte] = obj(),
      asString: Boolean = false): Unit = {
    withBatch(input, hidden, asString) { batch =>
      val combined = evaluate(fs.map(_.gpu(inputRef)), batch, maxExtraBytes)
      fs.zip(combined).foreach { case (field, values) =>
        withClue(field) {
          val alone = withResource(field.gpu(inputRef).columnarEval(batch)) { column =>
            hostValues(column.getBase, field.dataType)
          }
          assert(values == sparkValues(input, field))
          assert(values == alone)
        }
      }
    }
  }

  test("combined fields match Spark and the separate expressions") {
    Seq(false, true).foreach { asString =>
      withClue(s"asString=$asString")(assertMatchesSpark(rows, asString = asString))
    }
    assertMatchesSpark(Seq(None, None))
    assertMatchesSpark(Seq.empty)
    // The same bytes are malformed, but hidden, under a SQL-null parent.
    assertMatchesSpark(Seq(rows.head, None), hidden = Array.emptyByteArray)
  }

  test("a path and the paths inside it decode on the GPU together") {
    val input: Rows = Seq(Some(obj("a" -> str("x"))), Some(obj("a" -> variantNull)), Some(obj()),
      None)
    val fs = Seq(Field("$.a.b", IntegerType), Field("$.a", StringType), Field("$.a[0]", LongType))
    withBatch(input) { batch =>
      Seq(0L, Long.MaxValue).foreach { maxExtraBytes =>
        val gets = fs.map(new RecordingGet(_))
        assert(evaluate(gets, batch, maxExtraBytes) == fs.map(sparkValues(input, _)))
        assert(gets.forall(_.cpuCalls == 0))
      }
    }
  }

  test("array indexes with leading zeros read the same value") {
    val input: Rows = Seq(Some(obj("d" -> arr(int8(1), obj("x" -> int8(2))))),
      Some(obj("d" -> arr(int8(3)))), Some(obj()), None)
    val fs = Seq("$.d[0]", "$.d[00]", "$.d[1].x", "$.d[001].x").map(Field(_, IntegerType))
    val first = Seq(1, 3, null, null)
    val second = Seq(2, null, null, null)
    assert(fs.map(sparkValues(input, _)) == Seq(first, first, second, second))
    withBatch(input) { batch =>
      Seq(0L, Long.MaxValue).foreach { maxExtraBytes =>
        val gets = fs.map(new RecordingGet(_))
        assert(evaluate(gets, batch, maxExtraBytes) == Seq(first, first, second, second))
        assert(gets.forall(_.cpuCalls == 0))
        // Both spellings of a path share its extraction.
        assert(gets.map(_.extraction.path) == Seq("$.d[0]", "$.d[0]", "$.d[1].x", "$.d[1].x"))
        assert(gets(0).extraction eq gets(1).extraction)
        assert(gets(2).extraction eq gets(3).extraction)
      }
    }
  }

  test("the number of calls does not change results") {
    // No second path, a few paths, and every path in one call.
    Seq(0L, 3 * 14L * rows.length, Long.MaxValue).foreach { maxExtraBytes =>
      withClue(s"maxExtraBytes=$maxExtraBytes") {
        assertMatchesSpark(rows, maxExtraBytes = maxExtraBytes)
      }
    }
  }

  /** Records the paths of each native call. */
  private class RecordingMulti(
      gets: Seq[GpuVariantGet],
      maxExtraBytes: Long,
      layoutOk: Boolean = true)
    extends GpuMultiVariantGet(inputRef, gets)(maxExtraBytes) {
    val calls = mutable.ArrayBuffer[Seq[String]]()

    override private[rapids] def extract(
        cudfVariant: ColumnView,
        callPaths: Seq[String]): Array[VariantOperationResult] = {
      calls += callPaths
      super.extract(cudfVariant, callPaths)
    }

    override private[rapids] def supportsLayout(variant: ColumnView): Boolean =
      layoutOk && super.supportsLayout(variant)
  }

  test("each native call takes the next paths while they fit the limit") {
    val fs = Seq(Field("$.a", StringType), Field("$.s", StringType), Field("$.a.b", IntegerType),
      Field("$.s", IntegerType))
    // The null row has no bytes left in a struct column that cuDF has copied.
    val valueBytes = rows.flatten.map(_.length).sum
    // $.s needs 14 bytes per row, and $.a.b, inside $.a, the value bytes as well.
    val sBytes = 14L * rows.length
    val allBytes = 2 * sBytes + valueBytes
    withBatch(rows) { batch =>
      Seq(
        0L -> Seq(Seq("$.a"), Seq("$.s"), Seq("$.a.b")),
        sBytes - 1 -> Seq(Seq("$.a"), Seq("$.s"), Seq("$.a.b")),
        sBytes -> Seq(Seq("$.a", "$.s"), Seq("$.a.b")),
        allBytes - 1 -> Seq(Seq("$.a", "$.s"), Seq("$.a.b")),
        allBytes -> Seq(Seq("$.a", "$.s", "$.a.b"))).foreach { case (maxExtraBytes, calls) =>
        withClue(s"maxExtraBytes=$maxExtraBytes") {
          val get = new RecordingMulti(fs.map(_.gpu(inputRef)), maxExtraBytes)
          withResource(get.columnarEval(batch))(_ => ())
          assert(get.calls == calls)
        }
      }
    }
  }

  test("an unsupported layout uses every field's CPU bridge") {
    val gets = fields.map(new RecordingGet(_))
    val get = new RecordingMulti(gets, DefaultExtraBytes, layoutOk = false)
    withBatch(rows) { batch =>
      withResource(get.columnarEval(batch)) { result =>
        fields.zipWithIndex.foreach { case (field, i) =>
          val values = withResource(result.getBase.getChildColumnView(i))(
            hostValues(_, field.dataType))
          withClue(field)(assert(values == sparkValues(rows, field)))
        }
      }
    }
    assert(get.calls.isEmpty)
    assert(gets.forall(g => g.cpuCalls == 1 && g.extraction == null))
  }

  test("calls take paths while the estimate of their extra memory fits") {
    def planCalls(
        paths: Seq[String],
        rows: Long,
        valueBytes: Long,
        maxExtraBytes: Long): Seq[Seq[String]] =
      new GpuVariantExtraction.CallPlanner(paths).plan(rows, valueBytes, maxExtraBytes)
    val disjoint = (0 until 16).map(i => s"$$.f$i")
    // Each path after the first needs 14 bytes per row, and no value bytes.
    assert(planCalls(disjoint, 100, 1L << 30, 15 * 1400) == Seq(disjoint))
    assert(planCalls(disjoint, 100, 1L << 30, 15 * 1400 - 1) ==
      Seq(disjoint.take(15), disjoint.drop(15)))
    assert(planCalls(disjoint, 100, 1L << 30, 1400).map(_.length) == Seq.fill(8)(2))
    assert(planCalls(disjoint, 100, 1L << 30, 1399) == disjoint.map(Seq(_)))
    assert(planCalls(disjoint, 0, 0, 0) == Seq(disjoint))
    assert(planCalls(Seq.empty, 100, 100, 0).isEmpty)
    assert(planCalls(disjoint, Int.MaxValue, Int.MaxValue, Long.MaxValue) == Seq(disjoint))
    // A path above or below another one of the call copies the value bytes again.
    Seq(Seq("$.a", "$.a.b"), Seq("$.a[0]", "$.a"), Seq("$[0]", "$[0][1]"),
        Seq("$.a[10][2]", "$.a[10]")).foreach { nested =>
      withClue(nested) {
        assert(planCalls(nested, 1, 1000, 1014) == Seq(nested))
        assert(planCalls(nested, 1, 1000, 1013) == nested.map(Seq(_)))
      }
    }
    // Also when the two are not next to each other.
    val interleaved = Seq("$.a", "$.c", "$.a.b")
    assert(planCalls(interleaved, 1, 1000, 1028) == Seq(interleaved))
    assert(planCalls(interleaved, 1, 1000, 1027) == Seq(Seq("$.a", "$.c"), Seq("$.a.b")))
    // Only the paths of the same call count: $.a.d overlaps $.a, which is in the call before.
    assert(planCalls(interleaved :+ "$.a.d", 1, 1000, 1027) ==
      Seq(Seq("$.a", "$.c"), Seq("$.a.b", "$.a.d")))
    // $.a.b overlaps $.a in its own call as well as $.a.b.c in the call before.
    assert(planCalls(Seq("$.a.b.c", "$.a", "$.a.b"), 1, 1000, 1013) ==
      Seq(Seq("$.a.b.c"), Seq("$.a"), Seq("$.a.b")))
    // A planner is used for every batch, and keeps nothing from one to the next.
    val planner = new GpuVariantExtraction.CallPlanner(interleaved)
    Seq(1027 -> Seq(2, 1), 1028 -> Seq(3), 0 -> Seq(1, 1, 1), 1027 -> Seq(2, 1)).foreach {
      case (limit, lengths) => assert(planner.plan(1, 1000, limit).map(_.length) == lengths)
    }
    intercept[IllegalArgumentException](new GpuVariantExtraction.CallPlanner(Seq("$.a", "$.a")))
    // A shared name prefix is not a path prefix.
    Seq(Seq("$.a", "$.ab"), Seq("$.a.b", "$.a.c"), Seq("$[1]", "$[10]"),
        Seq("$.a0[1]", "$.a[1]")).foreach { apart =>
      withClue(apart)(assert(planCalls(apart, 1, 1000, 14) == Seq(apart)))
    }
  }

  test("only the fields that need Spark's semantics use their CPU bridge") {
    withBatch(rows) { batch =>
      val gets = fields.map(new RecordingGet(_))
      val values = evaluate(gets, batch)
      assert(gets.indices.filter(gets(_).cpuCalls > 0) == cpuOrdinals)
      assert(gets.map(_.cpuCalls).max == 1)
      fields.zip(values).foreach { case (field, v) =>
        withClue(field)(assert(v == sparkValues(rows, field)))
      }
    }
  }

  test("no extraction is open while a CPU bridge runs") {
    val raw = mutable.ArrayBuffer[ColumnVector]()
    var cpuCalls = 0
    def record(extraction: GpuVariantExtraction.Extraction): Unit = {
      // The results before this one were closed when their fields were decoded.
      raw.filterNot(extraction.getValue eq _).foreach(c => assert(c.getRefCount == 0))
      raw += extraction.getValue
    }
    val gets = Seq(Field("$.h", IntegerType), Field("$.s", StringType),
      Field("$.x", DoubleType)).map(new RecordingGet(_, record, () => {
        cpuCalls += 1
        raw.foreach(c => assert(c.getRefCount == 0))
      }))
    withBatch(rows)(evaluate(gets, _))
    assert(raw.length == 3 && cpuCalls == 1)
  }

  test("a path is extracted once and the checks of a batch are shared") {
    val fs = Seq(Field("$.a.b", IntegerType), Field("$.a.c", StringType),
      Field("$[0]", IntegerType), Field("$.x.y", IntegerType), Field("$.a.b", LongType))
    val gets = fs.map(new RecordingGet(_))
    withBatch(rows)(evaluate(gets, _))
    assert(gets.forall(_.cpuCalls == 0))
    assert(gets.head.extraction eq gets.last.extraction)
    assert(!(gets.head.extraction eq gets(1).extraction))
    val checks = gets.head.extraction.checks
    assert(gets.forall(_.extraction.checks eq checks))
    // Every field has missing rows, so they all ask about the size, the root and the prefixes.
    val ids = GpuVariantGet.UnrecognizedPrimitiveTypeIds
    assert(checks.answered == Set(ExceedsSizeLimit(GpuVariantExtraction.SparkVariantSizeLimit),
      InvalidMetadataHeader, UnrecognizedPrimitiveAt("$", ids),
      UnrecognizedPrimitiveAt("$.a", ids), UnrecognizedPrimitiveAt("$.x", ids)))
  }

  test("a shared check is asked once and each answer is kept apart") {
    val checks = new GpuVariantExtraction.BatchChecks
    var asked = 0
    def ask(check: BatchCheck, answer: Boolean): Boolean = checks.once(check) {
      asked += 1
      answer
    }
    val Seq(one, two) = Seq(1, 2).map(id => UnrecognizedPrimitiveAt("$.a", Seq(id)))
    assert(ask(one, answer = true) && ask(one, answer = false))
    assert(!ask(two, answer = false) && !ask(two, answer = true))
    assert(asked == 2)
    // A check that fails, as on an out-of-memory error, leaves no answer.
    intercept[IllegalStateException](
      checks.once(InvalidMetadataHeader)(throw new IllegalStateException("oom")))
    assert(ask(InvalidMetadataHeader, answer = true))
  }

  test("combined TIMESTAMP fields keep their time zone and string cast setting") {
    val input: Rows = Seq(
      Some(obj("a" -> str("1970-01-01 00:00:00"), "b" -> str("2026-11-29"), "t" -> timestamp(7))),
      Some(obj("a" -> str("2026-03-08T02:30:00"), "b" -> str("abc"), "t" -> variantTrue)),
      None)
    // $.t has no string, so it stays on the GPU whatever the setting and the time zone.
    def check(zone: String, castStrings: Boolean, stringsOnGpu: Boolean): Unit = {
      withClue(s"$zone castStrings=$castStrings") {
        val fs = Seq("$.a", "$.b", "$.t").map(Field(_, TimestampType, zone, castStrings))
        val gets = fs.map(new RecordingGet(_))
        val values = withBatch(input)(evaluate(gets, _))
        val calls = if (stringsOnGpu) 0 else 1
        assert(gets.map(_.cpuCalls) == Seq(calls, calls, 0))
        assert(values == fs.map(sparkValues(input, _)))
      }
    }
    check("UTC", castStrings = true, stringsOnGpu = true)
    check("America/Los_Angeles", castStrings = true, stringsOnGpu = true)
    check("America/Los_Angeles", castStrings = false, stringsOnGpu = false)
    // The GPU does not parse strings in a zone whose offset is not a whole hour.
    check("+05:30", castStrings = true, stringsOnGpu = false)
    // The zone matters for these strings.
    val a = Field("$.a", TimestampType)
    assert(sparkValues(input, a) != sparkValues(input, a.copy(zone = "+05:30")))
  }

  test("malformed rows raise Spark's error") {
    def errors(input: Rows, fs: Seq[Field]): (Set[String], String) = {
      val cpu = fs.flatMap(f => scala.util.Try(sparkValues(input, f)).failed.toOption)
      val gpu = withBatch(input) { batch =>
        intercept[Exception](evaluate(fs.map(_.gpu(inputRef)), batch))
      }
      (cpu.map(_.getMessage).toSet, gpu.getMessage)
    }
    // One field fails while the others decode.
    val oneBad = Seq(rows.head, Some(obj("a" -> obj(), "b" -> unknownPrimitive(17))))
    val (cpuOne, gpuOne) = errors(oneBad,
      Seq(Field("$.a.b", IntegerType), Field("$.b.x", IntegerType), Field("$.s", StringType)))
    assert(cpuOne.size == 1 && gpuOne == cpuOne.head)
    assert(gpuOne.contains("UNKNOWN_PRIMITIVE_TYPE_IN_VARIANT"))
    // Two fields fail with different errors, and either one is Spark's.
    val twoBad = Seq(Some(obj("a" -> unknownPrimitive(18), "b" -> unknownPrimitive(17))))
    val (cpuTwo, gpuTwo) = errors(twoBad,
      Seq(Field("$.a.x", IntegerType), Field("$.b.x", IntegerType)))
    assert(cpuTwo.size == 2 && cpuTwo.contains(gpuTwo))
    // An empty value fails Spark's constructor for every field.
    val (cpuEmpty, gpuEmpty) = errors(Seq(rows.head, Some(Array.emptyByteArray)), fields)
    assert(cpuEmpty == Set(gpuEmpty) && gpuEmpty.contains("MALFORMED_VARIANT"))
  }

  test("unreadable metadata raises Spark's error for object and array paths together") {
    // The metadata version is 2, which Spark's constructor rejects whatever the path is.
    val badMetadata = Array[Byte](2) ++ metadata.drop(1)
    val fs = Seq(Field("$.x", DoubleType), Field("$[0]", IntegerType))
    val input: Rows = Seq(Some(arr(int8(1))))
    Seq(fs, fs.reverse, fs.take(1), fs.drop(1)).foreach { combined =>
      withClue(combined) {
        val cpu = intercept[Exception](sparkValues(input, combined.head, badMetadata))
        val gpu = withBatch(input, meta = badMetadata) { batch =>
          intercept[Exception](evaluate(combined.map(_.gpu(inputRef)), batch))
        }
        assert(gpu.getMessage == cpu.getMessage)
        assert(gpu.getMessage.contains("MALFORMED_VARIANT"))
      }
    }
  }

  test("a failing field closes the fields decoded before it") {
    val failure = new IllegalStateException("injected")
    val fs = Seq(Field("$.s", StringType), Field("$.h", IntegerType), Field("$.x", DoubleType))
    // $.h fails while it is decoded, and then in its CPU bridge, after every field is decoded.
    val failingDecode = Seq(new RecordingGet(fs(0)),
      new RecordingGet(fs(1), onDecode = _ => throw failure), new RecordingGet(fs(2)))
    val failingCpu = Seq(new RecordingGet(fs(0)),
      new RecordingGet(fs(1), onCpu = () => throw failure), new RecordingGet(fs(2)))
    withBatch(rows) { batch =>
      Seq(failingDecode -> 1, failingCpu -> 2).foreach { case (gets, decodedFields) =>
        assert(intercept[IllegalStateException](evaluate(gets, batch)) eq failure)
        val decoded = gets.flatMap(_.decoded)
        assert(decoded.length == decodedFields && decoded.forall(_.getRefCount == 0))
        gets.filter(_.extraction != null).foreach { get =>
          // cuDF refuses to hand out the columns of a closed result.
          assert(intercept[IllegalStateException](get.extraction.getValue)
            .getMessage.contains("is closed"))
        }
      }
      // The input stays usable.
      assert(evaluate(fs.map(_.gpu(inputRef)), batch) == fs.map(sparkValues(rows, _)))
    }
  }

  test("every result is closed once when the callback or a close fails") {
    class Resource(failure: Option[Throwable]) extends AutoCloseable {
      var closes = 0
      override def close(): Unit = {
        closes += 1
        failure.foreach(throw _)
      }
    }
    val n = 3
    // `failCallback` is the index whose callback fails; `failClose` the ones whose close fails.
    def run(failCallback: Option[Int], failClose: Set[Int]): (Option[Throwable], Seq[Int]) = {
      val resources = Array.tabulate(n) { i =>
        new Resource(if (failClose(i)) Some(new IllegalStateException(s"close $i")) else None)
      }
      val all = resources.toList
      val seen = mutable.ArrayBuffer[Int]()
      val thrown = scala.util.Try {
        GpuVariantExtraction.consumeEach(resources) { (r, i) =>
          assert(r eq all(i))
          // Each earlier result is closed by now, and no later one.
          assert(all.map(_.closes) == Seq.tabulate(n)(j => if (j < i) 1 else 0))
          seen += i
          if (failCallback.contains(i)) throw new IllegalArgumentException(s"callback $i")
        }
      }.failed.toOption
      assert(all.forall(_.closes == 1))
      (thrown, seen.toSeq)
    }
    assert(run(None, Set.empty) == (None, Seq(0, 1, 2)))
    (0 until n).foreach { i =>
      withClue(s"failure at $i") {
        val (callback, seen) = run(Some(i), Set.empty)
        assert(callback.get.getMessage == s"callback $i" && callback.get.getSuppressed.isEmpty)
        assert(seen == (0 to i))
        // The callback's error is kept, and those of the closes after it are suppressed in order.
        val (kept, _) = run(Some(i), (i until n).toSet)
        assert(kept.get.getMessage == s"callback $i")
        assert(kept.get.getSuppressed.map(_.getMessage).toSeq == (i until n).map(j => s"close $j"))
        val (close, closeSeen) = run(None, (i until n).toSet)
        assert(close.get.getMessage == s"close $i")
        assert(close.get.getSuppressed.map(_.getMessage).toSeq ==
          (i + 1 until n).map(j => s"close $j"))
        assert(closeSeen == (0 to i))
      }
    }
  }

  test("the CPU bridge of a combined field reports its metrics") {
    val processing = new LocalGpuMetric
    val waiting = new LocalGpuMetric
    val expression = multi(
      Seq(Field("$.h", IntegerType), Field("$.a.b", IntegerType)).map(_.gpu(inputRef)))
    GpuMetric.injectMetrics(Seq(expression), Map(
      GpuMetric.CPU_BRIDGE_PROCESSING_TIME -> processing,
      GpuMetric.CPU_BRIDGE_WAIT_TIME -> waiting))
    withBatch(rows.take(1))(batch => withResource(expression.columnarEval(batch))(_ => ()))
    assert(processing.value == 0 && waiting.value == 0)
    withBatch(rows)(batch => withResource(expression.columnarEval(batch))(_ => ()))
    assert(processing.value > 0 && waiting.value > 0)
  }

  // Grouping, through the entry point that the tiered projection uses.

  private val v = AttributeReference("v", VariantType)()
  private val w = AttributeReference("w", VariantType)()

  private def combine(exprs: Seq[Expression], conf: SQLConf = new SQLConf): Seq[Expression] =
    GpuEquivalentExpressions.replaceMultiExpressions(exprs, conf)

  private def multis(exprs: Seq[Expression]): Seq[GpuMultiVariantGet] =
    exprs.flatMap(_.collect { case m: GpuMultiVariantGet => m })

  /** The paths of the only combined expression, however often it is referenced. */
  private def combinedPaths(exprs: Seq[Expression]): Set[String] = {
    val found = multis(exprs)
    assert(found.nonEmpty && found.forall(_ eq found.head), s"in $exprs")
    found.head.gets.map(_.path).toSet
  }

  private def separatePaths(expr: Expression): Seq[String] =
    expr.collect { case g: GpuVariantGet => g.path }

  private def get(path: String, dataType: DataType = IntegerType): GpuVariantGet =
    Field(path, dataType).gpu(v)

  test("expressions over the same input are combined and read back their own field") {
    val gets = Seq(get("$.a"), get("$.b.c", StringType), get("$.a", DecimalType(10, 2)),
      get("$.a"))
    val result = combine(gets)
    assert(combinedPaths(result) == Set("$.a", "$.b.c"))
    result.zip(gets).foreach {
      case (replaced @ GpuGetStructField(m: GpuMultiVariantGet, ordinal, _), original) =>
        assert(m.gets.length == 3)
        assert(m.child == v)
        assert(m.gets(ordinal).copy(child = v) == original)
        assert(replaced.dataType == original.dataType && replaced.nullable)
      case (other, _) => fail(s"not combined: $other")
    }
    // Binding the same expressions again, as a plan that runs again does, combines them again.
    assert(combinedPaths(combine(gets.take(2))) == Set("$.a", "$.b.c"))
  }

  test("a combined field keeps every setting of its expression") {
    val variations = Seq(Field("$.t", TimestampType), Field("$.t", TimestampType, "+05:30"),
      Field("$.t", TimestampType, castStringToTimestamp = false)).map(_.gpu(v))
    val result = combine(variations)
    assert(multis(result).head.gets.map(_.copy(child = v)).toSet == variations.toSet)
  }

  test("a single expression and expressions over different inputs are not combined") {
    val onW = Field("$.a", IntegerType).gpu(w)
    Seq(Seq(get("$.a")), Seq(get("$.a"), get("$.a")), Seq(get("$.a"), onW)).foreach { exprs =>
      assert(combine(exprs) == exprs)
    }
    val two = combine(Seq(get("$.a"), onW, get("$.b"), Field("$.c", IntegerType).gpu(w)))
    assert(combinedPaths(Seq(two(0), two(2))) == Set("$.a", "$.b"))
    assert(combinedPaths(Seq(two(1), two(3))) == Set("$.a", "$.c"))
  }

  test("expressions that a conditional may skip are not combined") {
    val Seq(p, q, r, s, t) = Seq("$.p", "$.q", "$.r", "$.s", "$.t").map(get(_))
    def isNull(e: Expression): Expression = GpuIsNull(e)
    // $.t is always evaluated, as is $.p, the first operand of each expression.
    def check(conditional: Expression, skipped: String*): Unit = withClue(conditional) {
      val result = combine(Seq(conditional, t))
      assert(combinedPaths(result) == Set("$.p", "$.t"))
      assert(separatePaths(result.head) == skipped)
    }
    check(GpuIf(isNull(p), q, r), "$.q", "$.r")
    check(GpuCaseWhen(Seq((isNull(p), q)), Some(r)), "$.q", "$.r")
    check(GpuCoalesce(Seq(p, q, r)), "$.q", "$.r")
    Seq[(Expression, Expression) => Expression](GpuAnd(_, _), GpuOr(_, _)).foreach { op =>
      check(op(isNull(p), isNull(q)), "$.q")
      // Chains nested to the left, as Spark parses them, and to the right.
      check(op(op(isNull(p), isNull(q)), isNull(r)), "$.q", "$.r")
      check(op(isNull(p), op(isNull(q), isNull(r))), "$.q", "$.r")
      // Repeated in the operand that may be skipped.
      check(op(isNull(p), op(isNull(q), isNull(q))), "$.q", "$.q")
      check(GpuIf(op(isNull(p), isNull(q)), r, s), "$.q", "$.r", "$.s")
    }
    check(GpuOr(GpuAnd(isNull(p), isNull(q)), GpuAnd(isNull(r), isNull(s))),
      "$.q", "$.r", "$.s")
    // Spark puts the null check that it infers for a filter in front of the filter's own condition.
    val filter = Seq(GpuAnd(GpuIsNotNull(v), GpuOr(isNull(p), isNull(q))))
    assert(combine(filter) == filter)
    // Nothing is left to combine $.p with.
    val guarded = Seq(GpuAnd(isNull(p), isNull(q)))
    assert(combine(guarded) == guarded)
    // An operand that is evaluated for every row elsewhere is read from the combined result.
    val both = combine(Seq(GpuAnd(isNull(p), isNull(t)), t))
    assert(combinedPaths(both) == Set("$.p", "$.t") && both.flatMap(separatePaths).isEmpty)
    // Every row evaluates $.q, in one branch or the other.
    val common = combine(Seq(GpuIf(isNull(p), isNull(q), GpuNot(isNull(q))), t))
    assert(combinedPaths(common) == Set("$.p", "$.q", "$.t"))
  }

  test("other combinable expressions are combined in AND and OR operands as before") {
    val c = AttributeReference("c", StringType)()
    def contains(s: String) = GpuContains(c, GpuLiteral(UTF8String.fromString(s), StringType))
    // The right operand has side effects because of $.p, so the operand is skipped for some rows.
    val right = GpuAnd(contains("y"), GpuIsNull(get("$.p")))
    val result = combine(Seq(GpuAnd(contains("x"), right), get("$.q"), get("$.r")))
    assert(result.head.collect { case m: GpuMultiContains => m }.length == 2)
    assert(separatePaths(result.head) == Seq("$.p"))
    assert(combinedPaths(result.tail) == Set("$.q", "$.r"))
  }

  test("nothing is combined when it is turned off or cuDF lacks the multi-path extraction") {
    val exprs = Seq(get("$.a"), get("$.b", StringType))
    Seq("spark.cudf.sql.expression.combined.GpuVariantGet",
      "spark.rapids.sql.expression.combined.GpuVariantGet").foreach { key =>
      val off = new SQLConf
      off.setConfString(key, "false")
      withClue(key)(assert(combine(exprs, off) == exprs))
    }
    val Seq(a, b) = exprs
    def combiner(e: GpuVariantGet, canCombine: Boolean) =
      new VariantGetCombiner(e, new SQLConf, canCombine)
    assert(combiner(a, true) == combiner(b, true))
    assert(combiner(a, true).hashCode == combiner(b, true).hashCode)
    Seq((false, false), (false, true), (true, false)).foreach { case (first, second) =>
      assert(combiner(a, first) != combiner(b, second))
      assert(combiner(a, first) != combiner(a, second))
    }
    Seq(true, false).foreach { canCombine =>
      val one = combiner(a, canCombine)
      assert(one == one && one.hashCode == one.hashCode)
    }
    // Combiners that never match do not share one hash bucket.
    assert(Seq.fill(10)(combiner(a, false)).map(_.hashCode).distinct.length > 1)
  }

  test("the limit of a call comes from the conf that is passed in") {
    val key = RapidsConf.VARIANT_MULTI_FIELD_MAX_EXTRA_BYTES_PER_CALL.key
    val Seq(passed, active) = Seq("1k", "2k").map { limit =>
      val conf = new SQLConf
      conf.setConfString(key, limit)
      conf
    }
    val result = SQLConf.withExistingConf(active)(combine(Seq(get("$.a"), get("$.b")), passed))
    assert(multis(result).head.otherCopyArgs == Seq(1024L))
  }

  private def bind(exprs: Seq[Expression], settings: (String, String)*): GpuTieredProject = {
    val conf = new SQLConf
    settings.foreach { case (key, value) => conf.setConfString(key, value) }
    GpuBindReferences.bindGpuReferencesTieredNoMetrics(
      exprs.zipWithIndex.map { case (e, i) => GpuAlias(e, s"f$i")() }, AttributeSeq(Seq(v)),
      conf, enableAst = RapidsConf.ENABLE_PROJECT_AST.get(conf),
      enableAstJit = RapidsConf.ENABLE_PROJECT_AST_JIT.get(conf))
  }

  private def project(tiered: GpuTieredProject, input: Rows, types: Seq[DataType]): Seq[Seq[Any]] =
    withBatch(input) { batch =>
      withResource(tiered.project(batch)) { out =>
        types.zipWithIndex.map { case (dataType, i) =>
          hostValues(out.column(i).asInstanceOf[GpuColumnVector].getBase, dataType)
        }
      }
    }

  test("a tiered projection evaluates the combined expression once") {
    val gets = fields.map(_.gpu(v))
    val types = fields.map(_.dataType)
    val expected = fields.map(sparkValues(rows, _))
    val combined = Seq(
      Seq.empty -> DefaultExtraBytes,
      Seq(RapidsConf.VARIANT_MULTI_FIELD_MAX_EXTRA_BYTES_PER_CALL.key -> "0") -> 0L,
      Seq(RapidsConf.ENABLE_PROJECT_AST.key -> "true",
        RapidsConf.ENABLE_PROJECT_AST_JIT.key -> "true") -> DefaultExtraBytes)
    combined.foreach { case (settings, maxExtraBytes) =>
      withClue(settings) {
        val tiered = bind(gets, settings: _*)
        val found = multis(tiered.exprTiers.flatten)
        assert(found.length == 1)
        // The only other argument is the limit of a call.
        assert(found.head.otherCopyArgs == Seq(maxExtraBytes))
        assert(tiered.areAllRetryable)
        assert(project(tiered, rows, types) == expected)
      }
    }
    val separate = bind(gets, "spark.cudf.sql.expression.combined.GpuVariantGet" -> "false")
    assert(multis(separate.exprTiers.flatten).isEmpty)
    assert(project(separate, rows, types) == expected)
  }

  test("AND and OR do not evaluate combined extractions for the rows they skip") {
    // Spark rejects a step into $.b of the second row, which the left operands rule out.
    val input: Rows = Seq(Some(obj("a" -> int8(1), "b" -> obj("x" -> int8(1)))),
      Some(obj("b" -> unknownPrimitive(17))))
    val a = get("$.a")
    val b = get("$.b.x")
    assert(intercept[Exception](sparkValues(input, Field("$.b.x", IntegerType))).getMessage
      .contains("UNKNOWN_PRIMITIVE_TYPE_IN_VARIANT"))
    val isSet = GpuIsNotNull(a)
    val conditions = Seq(
      GpuAnd(isSet, GpuIsNotNull(b)) -> Seq(true, false),
      GpuOr(GpuIsNull(a), GpuIsNull(b)) -> Seq(false, true),
      GpuAnd(GpuAnd(isSet, GpuIsNotNull(a)), GpuIsNotNull(b)) -> Seq(true, false),
      GpuAnd(isSet, GpuOr(GpuIsNull(b), GpuIsNotNull(get("$.b.y")))) -> Seq(false, false))
    conditions.foreach { case (condition, expected) =>
      withClue(condition) {
        // $.a is read as two types, so there is something to combine it with.
        val tiered = bind(Seq(condition, a, get("$.a", LongType)))
        assert(combinedPaths(tiered.exprTiers.flatten) == Set("$.a"))
        assert(project(tiered, input, Seq(BooleanType, IntegerType, LongType)) ==
          Seq(expected, Seq(1, null), Seq(1L, null)))
      }
    }
  }
}
