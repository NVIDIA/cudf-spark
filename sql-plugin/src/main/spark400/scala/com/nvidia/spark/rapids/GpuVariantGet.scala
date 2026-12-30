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

import scala.util.Try

import ai.rapids.cudf.{ColumnVector, ColumnView, DType, Scalar, VariantOperationStatus,
  VariantUtils}
import com.nvidia.spark.Retryable
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}

import org.apache.spark.SparkThrowable
import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{BoundReference, Expression, Literal,
  NamedExpression}
import org.apache.spark.sql.catalyst.expressions.variant.VariantGet
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.catalyst.expressions.{GpuCombinable, GpuExpressionCombiner}
import org.apache.spark.sql.types.{BooleanType, ByteType, DataType, DecimalType, DoubleType,
  FloatType, IntegerType, LongType, ShortType, StringType, TimestampType, VariantType}
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.unsafe.types.{UTF8String, VariantVal}

case class GpuVariantGetMeta(
    expr: VariantGet,
    override val conf: RapidsConf,
    p: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
  extends BinaryExprMeta[VariantGet](expr, conf, p, rule) {

  override def isTimeZoneSupported: Boolean = true

  override def tagExprForGpu(): Unit = {
    if (!GpuColumnVector.isVariantType(expr.child.dataType)) {
      willNotWorkOnGpu(s"input type ${expr.child.dataType.simpleString} is not VariantType")
    }

    if (!GpuVariantGet.isSupportedTargetType(expr.targetType)) {
      willNotWorkOnGpu(s"target type ${expr.targetType.simpleString} is not supported; " +
        "supported types are boolean, tinyint, smallint, int, bigint, float, double, string, " +
        "timestamp, and decimal with nonnegative scale")
    }

    GpuVariantGet.parseSupportedPath(expr.path) match {
      case Some(_) =>
      case None =>
        willNotWorkOnGpu("path must be a literal object-field/array-index path like " +
          "$.field, $.nested.field, or $.items[0].field")
    }

    if (expr.failOnError) {
      willNotWorkOnGpu("strict variant_get is not supported; use try_variant_get")
    }

    if (!GpuVariantGet.isVariantCudfAvailable) {
      willNotWorkOnGpu("cuDF Java lacks the Variant status extraction APIs " +
        "(VariantUtils.getVariantFieldValueWithStatus and castVariantValue)")
    } else if (expr.targetType.isInstanceOf[DecimalType] &&
        !GpuVariantGet.isVariantDecimalCudfAvailable) {
      willNotWorkOnGpu("decimal targets need VariantUtils.castVariantValueWithStatus and " +
        "VariantOperationStatus.ROW_NULL, which this cuDF Java lacks")
    } else if (expr.targetType == TimestampType &&
        !GpuVariantGet.isVariantTimestampCudfAvailable) {
      willNotWorkOnGpu("timestamp targets need VariantUtils.castVariantValueWithStatus, " +
        "VariantUtils.getVariantTypeId and VariantLogicalType, which this cuDF Java lacks")
    }

    if (!conf.isCpuBridgeEnabled) {
      willNotWorkOnGpu("Variant extraction requires the CPU bridge for runtime coercion fallback")
    }
  }

  override def convertToGpu(lhs: Expression, rhs: Expression): GpuExpression = {
    val path = GpuVariantGet.parseSupportedPath(expr.path).get
    val cpuFallback = expr.copy(
      child = BoundReference(0, expr.child.dataType, expr.child.nullable))
    // Strings read as TIMESTAMP are converted with the plugin's cast of a string to a timestamp,
    // so they follow its config. Other targets keep the default, which they never read.
    GpuVariantGet(lhs, path, expr.targetType, cpuFallback,
      castStringToTimestamp =
        expr.targetType != TimestampType || conf.isCastStringToTimestampEnabled)
  }
}

/**
 * Evaluates `try_variant_get`.
 *
 * @param path the path as `GpuVariantGet.parseSupportedPath` returns it, so that expressions that
 *             read the same location have the same path; `cpuFallback` keeps the original one
 */
case class GpuVariantGet(
    child: Expression,
    path: String,
    override val dataType: DataType,
    cpuFallback: VariantGet,
    castStringToTimestamp: Boolean = true)
  extends GpuUnaryExpression
  with GpuCombinable
  with Retryable
  with GpuMetricsInjectable {

  override def nullable: Boolean = true
  override def hasSideEffects: Boolean = true

  override def getCombiner(conf: SQLConf): GpuExpressionCombiner =
    new VariantGetCombiner(this, conf)
  // Malformed input raises Spark's error even from a try extraction.
  override def combineOnlyIfUnconditional: Boolean = true

  private var bridgeMetrics: Map[String, GpuMetric] = Map.empty

  override def injectMetrics(metrics: Map[String, GpuMetric]): Unit = {
    bridgeMetrics = metrics
  }

  @transient private lazy val fallbackBridge = {
    val bridge = GpuCpuBridgeExpression(Seq(GpuVariantGet.inputReference(child)), cpuFallback,
      dataType, nullable)
    bridge.injectMetrics(bridgeMetrics)
    bridge
  }

  /** See `GpuVariantGet.decodeVariantField`. */
  private[rapids] def decode(
      extraction: GpuVariantExtraction.Extraction): Option[ColumnVector] =
    GpuVariantGet.decodeVariantField(extraction, dataType,
      Option(cpuFallback).flatMap(_.timeZoneId), castStringToTimestamp)

  private[rapids] def evaluateOnCpu(input: GpuColumnVector): ColumnVector =
    GpuVariantGet.evaluateOnCpu(input, fallbackBridge)

  override def doColumnar(input: GpuColumnVector): ColumnVector = {
    if (!GpuVariantExtraction.supportsLayout(input.getBase)) {
      evaluateOnCpu(input)
    } else {
      GpuVariantExtraction.extractOrElse(input.getBase, path)(decode) {
        // Extraction and decoding temporaries are released before CPU conversion starts.
        evaluateOnCpu(input)
      }
    }
  }

  override def checkpoint(): Unit = ()

  override def restore(): Unit = ()
}

object GpuVariantGet extends Logging {
  // One grammar for both validating a path and splitting it into steps.
  private val PathStepPattern = """\.[A-Za-z_][A-Za-z0-9_]*|\[[0-9]+\]"""
  private val SupportedPath = ("^\\$(?:" + PathStepPattern + ")+$").r
  private val PathStep = PathStepPattern.r
  private val ArrayIndex = """\[([0-9]+)\]""".r
  // The zeros that do not change an array index, with the bracket before them.
  private val LeadingZeros = """\[0+(?=[0-9])""".r

  def isSupportedTargetType(dt: DataType): Boolean = dt match {
    case BooleanType | ByteType | ShortType | IntegerType | LongType | FloatType |
        DoubleType | StringType | TimestampType => true
    case target: DecimalType => GpuVariantDecimal.isSupportedTargetType(target)
    case _ => false
  }

  // Checked against this class's defining loader, which also resolves the expression's cuDF
  // classes, rather than the tagging thread's context loader. Only a positive answer is cached; a
  // negative one is recomputed on each tagging pass, which costs a few reflective lookups.
  @volatile private var variantCudfAvailable = false
  @volatile private var variantDecimalCudfAvailable = false
  @volatile private var variantTimestampCudfAvailable = false
  @volatile private var variantMultiFieldCudfAvailable = false

  private def loadCudfClass(name: String): Class[_] =
    Class.forName(name, false, getClass.getClassLoader)

  def isVariantCudfAvailable: Boolean = variantCudfAvailable || {
    val available = GpuVariantExtraction.hasRequiredApis(loadCudfClass)
    variantCudfAvailable = available
    available
  }

  def isVariantDecimalCudfAvailable: Boolean = variantDecimalCudfAvailable || {
    val available = GpuVariantExtraction.hasDecimalApis(loadCudfClass)
    variantDecimalCudfAvailable = available
    available
  }

  def isVariantTimestampCudfAvailable: Boolean = variantTimestampCudfAvailable || {
    val available = GpuVariantExtraction.hasTimestampApis(loadCudfClass)
    variantTimestampCudfAvailable = available
    available
  }

  /** Refers to the only column of an input that holds nothing but the values of `child`. */
  private[rapids] def inputReference(child: Expression): GpuBoundReference =
    GpuBoundReference(0, child.dataType, child.nullable)(NamedExpression.newExprId, "_variant")

  /** Whether `try_variant_get`s of one Variant can be combined into one cuDF extraction. */
  def isVariantMultiFieldCudfAvailable: Boolean = variantMultiFieldCudfAvailable || {
    val available = GpuVariantExtraction.hasMultiFieldApis(loadCudfClass)
    variantMultiFieldCudfAvailable = available
    available
  }

  /**
   * Decodes the extracted field on the GPU into an owning column, or returns None when any row
   * needs Spark's CPU semantics, so that the caller evaluates the whole batch on the CPU.
   *
   * The batch stays on the GPU when every row is a SQL-null parent, a missing path, a Variant null,
   * or a value the target's decoder accepts. Decimal targets are stricter: a missing path or
   * Variant null also falls back (see `GpuVariantDecimal.decode`). Spark returns NULL for a
   * Variant null whatever the target type, and no decoder accepts one. Extraction leaves the raw
   * value null only for ROW_NULL, MISSING_PATH and MALFORMED_VARIANT, and a decoder leaves a row
   * valid only when it decoded the row. Malformed bytes found during extraction, and rows that
   * Spark's Variant constructor rejects, fall back so that Spark raises its error. So do missing
   * paths where a step met a primitive type ID that Spark does not recognize.
   *
   * A TIMESTAMP target also decodes strings, cast in the session time zone `timeZoneId` when
   * `castStringToTimestamp` allows it, and values that Spark reads as null for it (see
   * `GpuVariantTimestamp`).
   */
  private[rapids] def decodeVariantField(
      extraction: GpuVariantExtraction.Extraction,
      dt: DataType,
      timeZoneId: Option[String] = None,
      castStringToTimestamp: Boolean = true): Option[ColumnVector] = {
    def covered(decoded: ColumnView) = isCovered(extraction, decoded)
    dt match {
      case BooleanType => decodeExactType(extraction, DType.BOOL8, covered)
      case FloatType => decodeExactType(extraction, DType.FLOAT32, covered)
      case DoubleType => decodeExactType(extraction, DType.FLOAT64, covered)
      case StringType => decodeExactType(extraction, DType.STRING, covered)
      case target: DecimalType => GpuVariantDecimal.decode(extraction, target)
      case TimestampType =>
        GpuVariantTimestamp.decode(extraction, timeZoneId, castStringToTimestamp)
      case ByteType | ShortType | IntegerType | LongType =>
        // The INT64 cast accepts every encoded integer width (NVIDIA/cudf#25770). A value outside
        // the target's range still counts as covered, and narrowInteger turns it into NULL. A cast
        // straight to a narrower type would need the cast's status to tell such a value from a
        // type mismatch.
        withResource(VariantUtils.castVariantValue(extraction.getValue, DType.INT64)) { longs =>
          if (covered(longs)) Some(narrowInteger(longs, dt)) else None
        }
      case other =>
        throw new IllegalArgumentException(s"unsupported variant target type: $other")
    }
  }

  private def decodeExactType(
      extraction: GpuVariantExtraction.Extraction,
      targetType: DType,
      covered: ColumnView => Boolean): Option[ColumnVector] = {
    withResource(VariantUtils.castVariantValue(extraction.getValue, targetType)) { decoded =>
      if (covered(decoded)) Some(decoded.incRefCount()) else None
    }
  }

  private[rapids] def isCovered(
      extraction: GpuVariantExtraction.Extraction,
      decoded: ColumnView): Boolean =
    isCovered(extraction, decoded.getRowCount - decoded.getNullCount)

  /** As above, for a decoder that accepted `decodedRows` rows, none of them a Variant null. */
  private[rapids] def isCovered(
      extraction: GpuVariantExtraction.Extraction,
      decodedRows: Long): Boolean = {
    val rows = extraction.rowCount
    val parentNullCount = extraction.parentNullCount
    val rawNulls = extraction.getValue.getNullCount
    val status = extraction.getStatus
    // The status reductions and byte checks run only when the null counts leave a question open.
    // When every raw null is a SQL-null parent, no row is missing or malformed at extraction.
    mayBeCovered(extraction, decodedRows) &&
      (rawNulls == parentNullCount ||
        (!containsStatus(status, VariantOperationStatus.MALFORMED_VARIANT) &&
          !extraction.hasUnrecognizedPrimitiveStep)) &&
      (parentNullCount == rows || !extraction.failsVariantConstructor())
  }

  /**
   * The first condition of `isCovered`, which needs no decoded column: whether every row that a
   * decoder did not accept, when it accepted `decodedRows` rows, none of them a Variant null, is a
   * raw null (a SQL-null parent, a missing path or a malformed row, which `isCovered` checks
   * further) or a Variant null. A decoder that knows only a bound on the rows it would accept can
   * ask this first and skip decoding a batch that falls back anyway.
   */
  private[rapids] def mayBeCovered(
      extraction: GpuVariantExtraction.Extraction,
      decodedRows: Long): Boolean = {
    val undecoded = extraction.rowCount - extraction.getValue.getNullCount - decodedRows
    undecoded == 0 ||
      undecoded == countStatus(extraction.getStatus, VariantOperationStatus.VARIANT_NULL)
  }

  // The status column is non-nullable UINT8. If cuDF changes that, contains fails the query
  // rather than reading the wrong width.
  private def statusScalar(status: VariantOperationStatus): Scalar =
    Scalar.fromUnsignedByte(status.getNativeId.toByte)

  private def containsStatus(statuses: ColumnView, status: VariantOperationStatus): Boolean = {
    withResource(statusScalar(status))(needle => statuses.contains(needle))
  }

  private def countStatus(statuses: ColumnView, status: VariantOperationStatus): Long = {
    withResource(statusScalar(status)) { needle =>
      withResource(statuses.equalTo(needle)) { matches =>
        withResource(matches.sum(DType.INT64)) { count =>
          if (count.isValid) count.getLong else 0L
        }
      }
    }
  }

  private def narrowInteger(input: ColumnVector, dt: DataType): ColumnVector = dt match {
    case LongType => input.incRefCount()
    case ByteType =>
      nullifyOutOfRangeAndCast(input, Byte.MinValue.toLong, Byte.MaxValue.toLong, DType.INT8)
    case ShortType =>
      nullifyOutOfRangeAndCast(input, Short.MinValue.toLong, Short.MaxValue.toLong, DType.INT16)
    case IntegerType =>
      nullifyOutOfRangeAndCast(input, Int.MinValue.toLong, Int.MaxValue.toLong, DType.INT32)
    case other =>
      throw new IllegalArgumentException(s"unsupported integral Variant target type: $other")
  }

  private def nullifyOutOfRangeAndCast(
      input: ColumnView,
      minValue: Long,
      maxValue: Long,
      targetType: DType): ColumnVector = {
    val aboveMin = withResource(Scalar.fromLong(minValue)) { min =>
      input.greaterOrEqualTo(min)
    }
    val belowMax = closeOnExcept(aboveMin) { _ =>
      withResource(Scalar.fromLong(maxValue)) { max =>
        input.lessOrEqualTo(max)
      }
    }
    val inRange = withResource(Seq(aboveMin, belowMax)) { _ =>
      aboveMin.and(belowMax)
    }
    val masked = withResource(inRange) { inRange =>
      withResource(Scalar.fromNull(DType.INT64)) { nullValue =>
        inRange.ifElse(input, nullValue)
      }
    }
    withResource(masked)(_.castTo(targetType))
  }

  private[rapids] def evaluateOnCpu(
      input: GpuColumnVector,
      fallbackBridge: GpuCpuBridgeExpression): ColumnVector = {
    val inputColumns = Array[org.apache.spark.sql.vectorized.ColumnVector](input.incRefCount())
    withResource(new ColumnarBatch(inputColumns, input.getBase.getRowCount.toInt)) { batch =>
      withResource(fallbackBridge.columnarEval(batch)) { result =>
        result.getBase.incRefCount()
      }
    }
  }

  /** The steps of a supported path, so `$.a[0]` gives `.a` and `[0]`; None for other paths. */
  def supportedPathSteps(path: String): Option[Seq[String]] =
    parseSupportedPath(path).map(p => PathStep.findAllIn(p.substring(1)).toSeq)

  /**
   * The primitive type IDs (0 to 63) that this JVM's Spark rejects, found by evaluating Spark's own
   * `try_variant_get` once per ID on a one-byte primitive at the root. A path step that meets a
   * primitive reads only its type, so Spark throws exactly for the IDs it does not recognize.
   * Spark 4.0 to 4.2 recognize 0 to 16 and 20. Asking Spark keeps the GPU in step with any build,
   * including Databricks, that recognizes a different set.
   */
  private[rapids] lazy val UnrecognizedPrimitiveTypeIds: Seq[Int] = {
    val probe = VariantGet(BoundReference(0, VariantType, nullable = true), Literal("$[0]"),
      IntegerType, failOnError = false, timeZoneId = Some("UTC"))
    val metadata = Array[Byte](1, 0, 0)
    probeUnrecognizedIds { id =>
      probe.eval(InternalRow(new VariantVal(Array((id << 2).toByte), metadata)))
    }
  }

  private val UnknownPrimitiveCondition = "UNKNOWN_PRIMITIVE_TYPE_IN_VARIANT"

  /**
   * The IDs for which `eval` throws Spark's unknown-primitive error. Any other failure says nothing
   * about the ID, so it is logged and the ID is treated as unrecognized: that costs a CPU fallback
   * for batches with missing rows but never returns NULL where Spark would throw.
   */
  private[rapids] def probeUnrecognizedIds(eval: Int => Unit): Seq[Int] = {
    val unexpected = scala.collection.mutable.ArrayBuffer[(Int, Throwable)]()
    val ids = (0 until 64).filter { id =>
      try {
        eval(id)
        false
      } catch {
        case e: SparkThrowable if e.getCondition == UnknownPrimitiveCondition => true
        case e @ (_: Exception | _: LinkageError) =>
          unexpected += id -> e
          true
      }
    }
    unexpected.headOption.foreach { case (id, e) =>
      logWarning("Probing Spark's Variant primitive type IDs failed unexpectedly for " +
        s"${unexpected.size} of 64 IDs (${unexpected.map(_._1).mkString(", ")}). " +
        "try_variant_get batches with missing paths fall back to the CPU when they meet those " +
        s"IDs. First failure, for ID $id:", e)
    }
    ids
  }

  def parseSupportedPath(pathExpr: Expression): Option[String] = pathExpr match {
    case Literal(path: UTF8String, _) => parseSupportedPath(path.toString)
    case Literal(path: String, _) => parseSupportedPath(path)
    case _ => None
  }

  /**
   * Returns the path if it is supported, without leading zeros in its array indexes, so that two
   * paths read the same location only if they are equal.
   */
  def parseSupportedPath(path: String): Option[String] = {
    val validIndexes =
      ArrayIndex.findAllMatchIn(path).forall(index => Try(index.group(1).toInt).isSuccess)
    if (SupportedPath.pattern.matcher(path).matches && validIndexes) {
      Some(LeadingZeros.replaceAllIn(path, "["))
    } else {
      None
    }
  }
}
