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

import java.lang.reflect.Modifier
import java.util.Optional

import scala.collection.mutable

import ai.rapids.cudf.{ColumnVector, ColumnView, DType, Scalar, Table, VariantOperationResult,
  VariantUtils}
import ai.rapids.cudf.ast.{AstExpression, BinaryOperation, BinaryOperator, ColumnReference,
  Literal}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}

/**
 * Adapts Spark's physical Variant layout to cuDF and scopes ownership of raw extraction results.
 * This is not a validator for the complete Variant encoding or an implementation of Spark casts.
 */
private[rapids] object GpuVariantExtraction {
  /** Extraction and the cast without a status, which are checked for every target. */
  def hasRequiredApis(loadClass: String => Class[_]): Boolean =
    hasApis(loadClass, statusCastRequired = false)

  /** The APIs above plus the status-aware cast, which only decimal targets decode through. */
  def hasDecimalApis(loadClass: String => Class[_]): Boolean =
    hasApis(loadClass, statusCastRequired = true)

  /**
   * The decimal APIs plus the logical type of each value, which TIMESTAMP targets read to tell
   * TIMESTAMP from TIMESTAMP_NTZ values, to find the types that Spark reads as null, and to count
   * the timestamps and strings before decoding them. No method signature shows that the plain
   * cast decodes microsecond timestamps; cuDF Java gained that just before the status-aware cast,
   * so the status-aware cast stands for it.
   */
  def hasTimestampApis(loadClass: String => Class[_]): Boolean =
    hasDecimalApis(loadClass) && {
      try {
        val utils = loadClass("ai.rapids.cudf.VariantUtils")
        val logicalType = loadClass("ai.rapids.cudf.VariantLogicalType")
        val typeId = utils.getMethod("getVariantTypeId", classOf[ColumnView])
        typeId.getReturnType == classOf[ColumnVector] &&
          Modifier.isStatic(typeId.getModifiers) &&
          logicalType.getMethod("getNativeId").getReturnType == java.lang.Integer.TYPE &&
          Seq("OBJECT", "ARRAY", "BOOLEAN", "STRING", "TIMESTAMP", "UUID")
            .forall(logicalType.getField(_).getType == logicalType)
      } catch {
        case _: ClassNotFoundException | _: NoSuchMethodException | _: NoSuchFieldException |
            _: LinkageError => false
      }
    }

  /** The required APIs plus the extraction of several paths, which combined expressions use. */
  def hasMultiFieldApis(loadClass: String => Class[_]): Boolean =
    hasRequiredApis(loadClass) && {
      try {
        val result = loadClass("ai.rapids.cudf.VariantOperationResult")
        val extract = loadClass("ai.rapids.cudf.VariantUtils").getMethod(
          "getVariantFieldValuesWithStatus", classOf[ColumnView], classOf[Array[String]])
        extract.getReturnType.getComponentType == result &&
          Modifier.isStatic(extract.getModifiers)
      } catch {
        case _: ClassNotFoundException | _: NoSuchMethodException | _: LinkageError => false
      }
    }

  private def hasApis(loadClass: String => Class[_], statusCastRequired: Boolean): Boolean = {
    try {
      val utils = loadClass("ai.rapids.cudf.VariantUtils")
      val result = loadClass("ai.rapids.cudf.VariantOperationResult")
      val status = loadClass("ai.rapids.cudf.VariantOperationStatus")
      val extract = utils.getMethod("getVariantFieldValueWithStatus", classOf[ColumnView],
        classOf[String])
      val cast = utils.getMethod("castVariantValue", classOf[ColumnView], classOf[DType])
      val statusCast = if (statusCastRequired) {
        Seq(utils.getMethod("castVariantValueWithStatus", classOf[ColumnView], classOf[DType],
          classOf[ColumnView]))
      } else {
        Seq.empty
      }
      // Status constants read by the coverage check; the decimal decoder also reads ROW_NULL.
      val statusFields = Seq("VARIANT_NULL", "MALFORMED_VARIANT") ++
        (if (statusCastRequired) Seq("ROW_NULL") else Seq.empty)
      extract.getReturnType == result &&
        cast.getReturnType == classOf[ColumnVector] &&
        statusCast.forall(_.getReturnType == result) &&
        (Seq(extract, cast) ++ statusCast).forall(m => Modifier.isStatic(m.getModifiers)) &&
        classOf[AutoCloseable].isAssignableFrom(result) &&
        result.getMethod("getValue").getReturnType == classOf[ColumnVector] &&
        result.getMethod("getStatus").getReturnType == classOf[ColumnVector] &&
        result.getMethod("close").getReturnType == java.lang.Void.TYPE &&
        status.getMethod("getNativeId").getReturnType == java.lang.Integer.TYPE &&
        statusFields.forall(status.getField(_).getType == status)
    } catch {
      case _: ClassNotFoundException | _: NoSuchMethodException | _: NoSuchFieldException |
          _: LinkageError => false
    }
  }

  /** A check below whose answer depends only on the input batch, or on a prefix of the path. */
  private[rapids] sealed trait BatchCheck
  private[rapids] case class ExceedsSizeLimit(sizeLimit: Long) extends BatchCheck
  private[rapids] case object InvalidMetadataHeader extends BatchCheck
  /** The root has the prefix `$`. */
  private[rapids] case class UnrecognizedPrimitiveAt(prefix: String, typeIds: Seq[Int])
    extends BatchCheck

  /** The answers of these checks, so that extractions from the same batch ask each one once. */
  private[rapids] final class BatchChecks {
    private val answers = mutable.HashMap.empty[BatchCheck, Boolean]

    def once(check: BatchCheck)(answer: => Boolean): Boolean =
      answers.getOrElseUpdate(check, answer)

    /** The checks answered so far, for tests. */
    def answered: collection.Set[BatchCheck] = answers.keySet
  }

  /**
   * The extraction result for one batch, together with the normalized cuDF Variant view it was
   * computed from, so that the checks below reuse that view instead of rebuilding it, and the
   * answers of those checks that other extractions from the same view share.
   */
  final class Extraction private[GpuVariantExtraction] (
      result: VariantOperationResult,
      cudfVariant: ColumnView,
      val path: String,
      private[rapids] val checks: BatchChecks) {
    def getValue: ColumnVector = result.getValue
    def getStatus: ColumnVector = result.getStatus
    def rowCount: Long = cudfVariant.getRowCount
    def parentNullCount: Long = cudfVariant.getNullCount

    /**
     * Returns true when a row could fail Spark's Variant constructor, which runs before Spark
     * reads the path. The constructor rejects metadata that is empty or has a version other than
     * 1, and a value or metadata longer than `sizeLimit` bytes. cuDF never checks the sizes, and
     * checks the metadata header only when it resolves an object key, which for a path that
     * starts with an object key happens for every row with a non-null parent. Rows under a
     * SQL-null parent are ignored by the header check; the size check may count them, which only
     * costs a fallback.
     */
    def failsVariantConstructor(sizeLimit: Long = SparkVariantSizeLimit): Boolean = {
      checks.once(ExceedsSizeLimit(sizeLimit))(exceedsSizeLimit(cudfVariant, sizeLimit)) ||
        (!path.startsWith("$.") &&
          checks.once(InvalidMetadataHeader)(hasInvalidMetadataHeader(cudfVariant)))
    }

    /**
     * Returns true when a row may have reported MISSING_PATH because a path step met a primitive
     * with a type ID that Spark does not recognize. Spark raises an error for such a row, while
     * cuDF reports the step as missing. Checks the root value of every row with a non-null parent,
     * and the value at every proper prefix of the path: a prefix that resolves to such a primitive
     * leaves the next step missing. A leaf with such a type ID is rejected by every decoder, so
     * it is not checked here.
     */
    def hasUnrecognizedPrimitiveStep: Boolean = {
      hasUnrecognizedPrimitiveStep(GpuVariantGet.UnrecognizedPrimitiveTypeIds)
    }

    private[rapids] def hasUnrecognizedPrimitiveStep(unrecognizedIds: Seq[Int]): Boolean = {
      // Rows under a SQL-null parent can carry any bytes, so the root is read through a view
      // with the parent's validity. Every other row reaches the root: a decoded value, a Variant
      // null or a missing step under an object or array root cannot have such a root, and the
      // caller has already ruled out malformed rows.
      def root = withResource(cudfVariant.getChildColumnView(1)) { value =>
        withResource(value.getChildColumnView(0)) { bytes =>
          withResource(new ColumnView(DType.LIST, cudfVariant.getRowCount,
              Optional.of[java.lang.Long](cudfVariant.getNullCount), cudfVariant.getValid,
              value.getOffsets, Array(bytes))) { parentValue =>
            withResource(parentValue.extractListElement(0)) { header =>
              anyUnrecognizedPrimitive(header, unrecognizedIds)
            }
          }
        }
      }
      def atPrefix(prefix: String) =
        withResource(VariantUtils.getVariantFieldValueWithStatus(cudfVariant, prefix)) { step =>
          withResource(step.getValue.extractListElement(0)) { header =>
            anyUnrecognizedPrimitive(header, unrecognizedIds)
          }
        }
      unrecognizedIds.nonEmpty && (pathPrefixes(path) match {
        // A path the shared parser cannot split falls back rather than skipping the prefixes.
        case None => true
        case Some(prefixes) =>
          checks.once(UnrecognizedPrimitiveAt("$", unrecognizedIds))(root) ||
            prefixes.exists { prefix =>
              checks.once(UnrecognizedPrimitiveAt(prefix, unrecognizedIds))(atPrefix(prefix))
            }
      })
    }
  }

  /**
   * Returns false when a binary child cannot be viewed as LIST<UINT8>: a STRING child that holds
   * Int.MaxValue bytes or more uses 64-bit offsets, which a LIST view cannot read. Such a batch
   * has to be evaluated on the CPU.
   */
  def supportsLayout(variantStruct: ColumnView): Boolean = {
    (0 until variantStruct.getNumChildren).forall { i =>
      withResource(variantStruct.getChildColumnView(i)) { child =>
        child.getType != DType.STRING || dataLength(child) < Int.MaxValue
      }
    }
  }

  /**
   * Returns the decoder's owning column, or invokes fallback after extraction temporaries close.
   * Production and lifecycle tests share this boundary, so fallback never runs while extraction,
   * decoded columns, or STRING-to-LIST views are still held. Callers check `supportsLayout` first.
   */
  def extractOrElse(
      variantStruct: ColumnView,
      path: String)(decode: Extraction => Option[ColumnVector])
      (fallback: => ColumnVector): ColumnVector = {
    withRawExtraction(variantStruct, path)(decode).getOrElse(fallback)
  }

  /**
   * The callback borrows both result columns. Retain any returned column before this scope closes.
   * Callers check `supportsLayout` first.
   */
  def withRawExtraction[T](
      variantStruct: ColumnView,
      path: String)(f: Extraction => T): T = {
    withCudfVariantView(variantStruct) { cudfVariant =>
      withResource(VariantUtils.getVariantFieldValueWithStatus(cudfVariant, path)) { result =>
        f(new Extraction(result, cudfVariant, path, new BatchChecks))
      }
    }
  }

  /**
   * Extracts each path of `planner` from one batch, in the calls that it gives, and passes each
   * result to `f` in path order. As above, `f` borrows the result columns, which are closed when
   * it returns. Callers check `supportsLayout` first.
   *
   * @param extract makes one call, given the cuDF Variant view and the paths of the call
   */
  def withRawExtractions(
      variantStruct: ColumnView,
      planner: CallPlanner,
      maxExtraBytesPerCall: Long,
      extract: (ColumnView, Seq[String]) => Array[VariantOperationResult] = extractAll)(
      f: Extraction => Unit): Unit = {
    withCudfVariantView(variantStruct) { cudfVariant =>
      val valueBytes = withResource(cudfVariant.getChildColumnView(1)) { value =>
        withResource(value.getChildColumnView(0))(_.getRowCount)
      }
      val checks = new BatchChecks
      planner.plan(cudfVariant.getRowCount, valueBytes, maxExtraBytesPerCall).foreach { call =>
        consumeEach(extract(cudfVariant, call)) { (result, i) =>
          f(new Extraction(result, cudfVariant, call(i), checks))
        }
      }
    }
  }

  /** Extracts all of `paths`, at least one, in one native call. */
  private[rapids] def extractAll(
      cudfVariant: ColumnView,
      paths: Seq[String]): Array[VariantOperationResult] = paths match {
    case Seq(path) => Array(VariantUtils.getVariantFieldValueWithStatus(cudfVariant, path))
    case _ => VariantUtils.getVariantFieldValuesWithStatus(cudfVariant, paths.toArray)
  }

  /**
   * Passes each element and its index to `f` in order, and closes it when `f` returns. After a
   * failure, the elements not closed yet are closed too, and the first error is the one thrown,
   * where `safeConsume` would throw the last one. Clears the array as it goes.
   */
  private[rapids] def consumeEach[R <: AutoCloseable](
      results: Array[R])(f: (R, Int) => Unit): Unit = {
    closeOnExcept(results) { _ =>
      results.indices.foreach { i =>
        f(results(i), i)
        // Cleared before it is closed, so that a failing close is not repeated.
        withResource(results(i)) { _ =>
          results(i) = null.asInstanceOf[R]
        }
      }
    }
  }

  // The device bytes that a call holds for each row and path besides the extracted values: the
  // value's source offset, size and output offset, four bytes each, its status and its validity,
  // rounded up. The scratch space of cuDF's copy is not included, because cuDF caps it at 96 MiB
  // for a call, whatever the number of paths.
  private val BytesPerRowAndPath = 14L

  /**
   * Groups `paths`, in order, into the native calls that extract them. The paths are distinct and
   * come from `GpuVariantGet.parseSupportedPath`, so that no two of them read the same location.
   * How they overlap is found once, here, and planning the calls of a batch compares no paths.
   */
  private[rapids] final class CallPlanner(paths: Seq[String]) {
    private val pathArray = paths.toArray
    require(pathArray.toSet.size == pathArray.length, "the paths must be distinct")

    // For each path, the index of the last one before it that it is a prefix of, or that is a
    // prefix of it; -1 if there is none.
    private val lastOverlaps: Array[Int] = pathArray.indices.map { i =>
      pathArray.lastIndexWhere(
        other => isPrefix(other, pathArray(i)) || isPrefix(pathArray(i), other), i - 1)
    }.toArray

    /**
     * Returns the paths of each call for one batch. A call takes its first path, and then the next
     * ones while the estimate of their extra memory stays within `maxExtraBytes`.
     *
     * The estimate leaves out one copy of the input's `valueBytes`. In a well-formed value, the
     * parts at paths of which none is a prefix of another are disjoint, so all of them together
     * need no more than that copy, which is also the most that a single path can need. A path that
     * is a prefix of another one in the call, or the other way round, copies bytes again, and is
     * charged `valueBytes` for it.
     */
    def plan(rows: Long, valueBytes: Long, maxExtraBytes: Long): Seq[Seq[String]] = {
      val calls = mutable.ArrayBuffer.empty[Seq[String]]
      var start = 0
      var extraBytes = 0L
      (1 until pathArray.length).foreach { i =>
        val copiesAgain = lastOverlaps(i) >= start
        val pathBytes = BytesPerRowAndPath * rows + (if (copiesAgain) valueBytes else 0L)
        if (pathBytes <= maxExtraBytes - extraBytes) {
          extraBytes += pathBytes
        } else {
          calls += pathArray.slice(start, i).toSeq
          start = i
          extraBytes = 0L
        }
      }
      if (pathArray.nonEmpty) {
        calls += pathArray.drop(start).toSeq
      }
      calls.toList
    }
  }

  /** Whether the steps of `prefix` begin `path`; `$.a` begins `$.a.b` and `$.a[0]`, not `$.ab`. */
  private def isPrefix(prefix: String, path: String): Boolean =
    path.length > prefix.length && path.startsWith(prefix) &&
      (path.charAt(prefix.length) == '.' || path.charAt(prefix.length) == '[')

  /**
   * Spark's VariantUtil.SIZE_LIMIT as this JVM sees it: 128 MiB in Spark 4.0, and in 4.1 unless
   * spark.testing lowers it to 16 MiB. Where VariantUtil is not visible, as on Databricks, the
   * smallest known limit keeps the check conservative; a lower limit only costs a fallback.
   */
  private[rapids] lazy val SparkVariantSizeLimit: Long = {
    try {
      Class.forName("org.apache.spark.types.variant.VariantUtil", true, getClass.getClassLoader)
        .getField("SIZE_LIMIT").getInt(null).toLong
    } catch {
      case _: ReflectiveOperationException | _: LinkageError => SmallestSparkVariantSizeLimit
    }
  }
  private val SmallestSparkVariantSizeLimit = 16L * 1024 * 1024
  private val VersionMask: Byte = 0x0F
  private val MetadataVersion: Byte = 1

  /**
   * The proper prefixes of a path, from the same parser that accepted it: `$.a.b[0]` gives `$.a`
   * and `$.a.b`. None for a path that parser does not accept.
   */
  private[rapids] def pathPrefixes(path: String): Option[Seq[String]] = {
    GpuVariantGet.supportedPathSteps(path).map { steps =>
      (1 until steps.length).map(n => "$" + steps.take(n).mkString)
    }
  }

  /** Groups sorted IDs into inclusive runs: 17, 18, 19, 21, 22 gives (17, 19) and (21, 22). */
  private[rapids] def idRanges(ids: Seq[Int]): Seq[(Int, Int)] = {
    ids.sorted.foldLeft(List.empty[(Int, Int)]) {
      case ((lo, hi) :: rest, id) if id == hi + 1 => (lo, id) :: rest
      case (acc, id) => (id, id) :: acc
    }.reverse
  }

  // A primitive (basic type 0) has its type ID in the upper six bits of the header byte, so a run
  // of IDs is a range of header values with the low two bits clear.
  // The AST is compiled per call: a CompiledExpression kept for the JVM's lifetime is reported
  // as leaked, and compiling costs about 0.1 ms.
  private def anyUnrecognizedPrimitive(header: ColumnView, unrecognizedIds: Seq[Int]): Boolean = {
    val h = new ColumnReference(0)
    val inRange = idRanges(unrecognizedIds).map { case (lo, hi) =>
      new BinaryOperation(BinaryOperator.NULL_LOGICAL_AND,
        new BinaryOperation(BinaryOperator.GREATER_EQUAL, h, Literal.ofInt(lo << 2)),
        new BinaryOperation(BinaryOperator.LESS_EQUAL, h, Literal.ofInt(hi << 2)))
    }.reduce[AstExpression](new BinaryOperation(BinaryOperator.NULL_LOGICAL_OR, _, _))
    val unrecognized = new BinaryOperation(BinaryOperator.NULL_LOGICAL_AND,
      new BinaryOperation(BinaryOperator.EQUAL,
        new BinaryOperation(BinaryOperator.BITWISE_AND, h, Literal.ofInt(3)), Literal.ofInt(0)),
      inRange)
    // AST literals are signed, so the UINT8 header is widened first.
    val flags = withResource(header.castTo(DType.INT32)) { widened =>
      withResource(new Table(widened)) { table =>
        withResource(unrecognized.compile())(_.computeColumn(table))
      }
    }
    withResource(flags) { f =>
      withResource(f.any()) { any => any.isValid && any.getBoolean }
    }
  }

  private def exceedsSizeLimit(cudfVariant: ColumnView, sizeLimit: Long): Boolean = {
    (0 until cudfVariant.getNumChildren).exists { i =>
      withResource(cudfVariant.getChildColumnView(i)) { bytes =>
        // No row can be longer than all of the child's bytes, so most batches need no kernel.
        val totalBytes = withResource(bytes.getChildColumnView(0))(_.getRowCount)
        totalBytes > sizeLimit && withResource(bytes.countElements()) { lengths =>
          withResource(lengths.max()) { longest => longest.isValid && longest.getInt > sizeLimit }
        }
      }
    }
  }

  // Counts the rows with a valid header under a non-null parent. The metadata list is viewed with
  // the parent's validity, so rows under a SQL-null parent give a null header, as does empty
  // metadata. The metadata's own null mask is not consulted: Spark never writes null metadata
  // under a non-null Variant, and such a row is read through its offsets.
  private def hasInvalidMetadataHeader(cudfVariant: ColumnView): Boolean = {
    val expected = cudfVariant.getRowCount - cudfVariant.getNullCount
    expected > 0 && expected != withResource(metadataHeaders(cudfVariant))(countVersionOne)
  }

  /** The first metadata byte of each row; null under a SQL-null parent or for empty metadata. */
  private def metadataHeaders(cudfVariant: ColumnView): ColumnVector = {
    withResource(cudfVariant.getChildColumnView(0)) { metadata =>
      withResource(metadata.getChildColumnView(0)) { bytes =>
        withResource(new ColumnView(DType.LIST, cudfVariant.getRowCount,
            Optional.of[java.lang.Long](cudfVariant.getNullCount), cudfVariant.getValid,
            metadata.getOffsets, Array(bytes))) { parentMetadata =>
          parentMetadata.extractListElement(0)
        }
      }
    }
  }

  private def countVersionOne(header: ColumnView): Long = {
    val version = withResource(Scalar.fromUnsignedByte(VersionMask)) { mask =>
      header.bitAnd(mask)
    }
    val matches = withResource(version) { v =>
      withResource(Scalar.fromUnsignedByte(MetadataVersion))(one => v.equalTo(one))
    }
    withResource(matches) { m =>
      withResource(m.sum(DType.INT64)) { count => if (count.isValid) count.getLong else 0L }
    }
  }

  // Keep physical access separate from extraction policy: is_variant_null, for example, must not
  // validate metadata or traverse a path.
  private def withCudfVariantView[T](variantStruct: ColumnView)(f: ColumnView => T): T = {
    require(variantStruct.getType == DType.STRUCT,
      s"expected Variant struct input, got ${variantStruct.getType}")
    require(variantStruct.getNumChildren == 2,
      s"expected Variant struct with value and metadata children, got " +
        s"${variantStruct.getNumChildren} children")

    variantStruct match {
      case owned: ColumnVector => withNormalizedVariantView(owned)(f)
      case _ =>
        // A borrowed view can carry a nonzero parent offset. getChildColumnView and getValid
        // expose unsliced children and the original mask, so rebuilding it directly loses that
        // offset. Materialize views first; the normal owning-column execution path needs no copy.
        withResource(variantStruct.copyToColumnVector()) { normalized =>
          withNormalizedVariantView(normalized)(f)
        }
    }
  }

  private def withNormalizedVariantView[T](variantStruct: ColumnVector)(f: ColumnView => T): T = {
    withResource(variantStruct.getChildColumnView(0)) { value =>
      withResource(variantStruct.getChildColumnView(1)) { metadata =>
        withByteList(metadata) { metadataBytes =>
          withByteList(value) { valueBytes =>
            withResource(new ColumnView(DType.STRUCT, variantStruct.getRowCount,
              Optional.of[java.lang.Long](variantStruct.getNullCount), variantStruct.getValid,
              null.asInstanceOf[ai.rapids.cudf.BaseDeviceMemoryBuffer],
              Array[ColumnView](metadataBytes, valueBytes)))(f)
          }
        }
      }
    }
  }

  private def withByteList[T](cv: ColumnView)(f: ColumnView => T): T = {
    cv.getType match {
      case DType.LIST => f(cv)
      case DType.STRING => withByteListView(cv)(f)
      case other =>
        throw new IllegalArgumentException(
          s"expected Variant physical binary child to be STRING or LIST, got $other")
    }
  }

  // Reinterprets STRING as LIST<UINT8> without a copy. The native LIST view copies the child view
  // by value and borrows the string buffers, which the owning input keeps alive during f.
  private def withByteListView[T](cv: ColumnView)(f: ColumnView => T): T = {
    val dataBuf = cv.getData
    val length = dataLength(cv)
    // A LIST view reads 32-bit offsets. cuDF switches to 64-bit offsets from Int.MaxValue bytes
    // by default; LIBCUDF_LARGE_STRINGS_THRESHOLD can lower that, which cudf-spark does not do.
    // supportsLayout sends larger children to the CPU before extraction.
    require(length < Int.MaxValue,
      s"Variant binary child with $length bytes needs 64-bit offsets, which is not supported")
    withResource(new ColumnView(DType.UINT8, length, Optional.of(0L), dataBuf,
        null)) { data =>
      withResource(new ColumnView(DType.LIST, cv.getRowCount,
          Optional.of[java.lang.Long](cv.getNullCount), cv.getValid, cv.getOffsets,
          Array(data)))(f)
    }
  }

  private def dataLength(cv: ColumnView): Long = Option(cv.getData).map(_.getLength).getOrElse(0L)
}
