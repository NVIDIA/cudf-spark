/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

package org.apache.spark.sql.rapids

import java.util.Locale

import scala.util.Try

import ai.rapids.cudf
import com.nvidia.spark.rapids.{DataFromReplacementRule, GpuColumnVector, GpuExpression,
  GpuUnaryExpression, NvtxRegistry, RapidsConf, RapidsMeta, UnaryExprMeta, VersionUtils}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.JSONUtils
import com.nvidia.spark.rapids.shims.NullIntolerantShim

import org.apache.spark.sql.catalyst.expressions.{ExpectsInputTypes, Expression, JsonToStructs,
  TimeZoneAwareExpression}
import org.apache.spark.sql.catalyst.json.JSONOptions
import org.apache.spark.sql.catalyst.json.rapids.GpuJsonScan
import org.apache.spark.sql.catalyst.json.rapids.GpuJsonScan.JsonToStructsReaderType
import org.apache.spark.sql.catalyst.util.CaseInsensitiveMap
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.types._

/**
 * GPU implementation of Spark's `from_json` (`JsonToStructs`).
 *
 * For `MAP<STRING, STRING>` and `MAP<STRING, ARRAY<STRING>>` schemas, keys, values, and array
 * elements are rendered to match Spark CPU's Jackson output (see `docs/compatibility.md`):
 *  - string keys, values, and elements are de-quoted and JSON-unescaped;
 *  - integers strip leading zeros and `-0`, floats re-render via Java `Double.toString` semantics,
 *    and `NaN`/`Infinity` spellings accepted by `allowNonNumericNumbers` render quoted;
 *  - nested object/array values and elements are re-serialized compactly in document order (inner
 *    keys/strings re-escaped, inner numbers re-rendered).
 *
 * Null and bad-record semantics: a JSON `null` map value keeps its pair with a SQL NULL value (a
 * null inner list for `ARRAY<STRING>`); a non-null, non-array value for `ARRAY<STRING>` nulls the
 * whole row (PERMISSIVE bad-record); a number exceeding the fixed 1,000-digit cap (excluding
 * signs, `.`, `e`/`E`, and leading zeros; including exponent digits) nulls the whole row at any
 * depth (direct value, array element, or nested value). Duplicate keys are kept in document order
 * on every supported Spark version because `JacksonParser.convertMap` builds `ArrayBasedMapData`
 * directly, bypassing `spark.sql.mapKeyDedupPolicy`.
 *
 * Rendering is identical across Spark versions, including 4.0.0+: `from_json` on a string column
 * parses via a `Reader` (`CreateJacksonParser.utf8String`), so Spark 4.0's
 * `spark.sql.json.enableExactStringParsing` (default `true`, byte-array/file sources only) never
 * applies; CPU always re-serializes non-string tokens via `copyCurrentStructure` and unescapes
 * string tokens via `getText`.
 *
 * Known caveats (see `docs/compatibility.md`):
 *  - invalid UTF-8 bytes are copied through unchanged instead of replaced with U+FFFD;
 *  - float parsing is correctly rounded, but formatting uses Ryu (`ftos_converter`) for plain
 *    short decimals (<= 15 significant digits, scale in `[-22, 22]`) and OpenJDK 11 legacy `dtoa`
 *    outside that zone (which can differ from JDK 19+ Schubfach on rare boundary bit patterns);
 *  - the fixed 1,000-digit cap matches Spark 3.5.0+ default `maxNumLen`; on Spark 3.5.0+, an
 *    explicit `maxNumLen` other than 1000 falls back to CPU, whereas on Spark < 3.5.0 CPU has no
 *    number-length cap so GPU rejects >1,000-digit numbers that CPU accepts.
 */
case class GpuJsonToStructs(
    schema: DataType,
    options: Map[String, String],
    child: Expression,
    timeZoneId: Option[String] = None)
    extends GpuUnaryExpression with TimeZoneAwareExpression with ExpectsInputTypes
        with NullIntolerantShim {
  import GpuJsonReadCommon._

  private lazy val parsedOptions = new JSONOptions(
    options,
    timeZoneId.get,
    SQLConf.get.columnNameOfCorruptRecord)

  private lazy val cudfOptions = GpuJsonReadCommon.cudfJsonOptions(parsedOptions)

  override protected def doColumnar(input: GpuColumnVector): cudf.ColumnVector = {
    NvtxRegistry.JSON_TO_STRUCTS {
      schema match {
        // The JNI name keeps its historical "Raw"; the output here is Spark-rendered, not raw.
        case MapType(StringType, ArrayType(StringType, _), _) =>
          JSONUtils.extractRawMapFromJsonString(input.getBase, cudfOptions,
            JSONUtils.MapValueType.ARRAY_OF_STRING)
        case MapType(StringType, StringType, _) =>
          JSONUtils.extractRawMapFromJsonString(input.getBase, cudfOptions,
            JSONUtils.MapValueType.STRING)
        // Defensive: GpuOverrides.tagExprForGpu gates the allowed map shapes, so any other map
        // value type is unreachable today. Fail loudly if that gating is ever widened without
        // teaching this dispatch the new MapValueType, instead of silently extracting as STRING.
        case MapType(_, valueType, _) =>
          throw new IllegalArgumentException(
            s"GpuJsonToStructs does not support map value type $valueType (schema $schema).")
        case struct: StructType =>
          val parsedStructs = JSONUtils.fromJSONToStructs(input.getBase, makeSchema(struct),
            cudfOptions, parsedOptions.locale == Locale.US)
          val hasDateTime = TrampolineUtil.dataTypeExistsRecursively(struct, t =>
            t.isInstanceOf[DateType] || t.isInstanceOf[TimestampType]
          )
          if (hasDateTime) {
            withResource(parsedStructs) { _ =>
              convertDateTimeType(parsedStructs, struct, parsedOptions)
            }
          } else {
            parsedStructs
          }
        case _ => throw new IllegalArgumentException(
          s"GpuJsonToStructs currently does not support schema of type $schema.")
      }
    }
  }

  override def withTimeZone(timeZoneId: String): TimeZoneAwareExpression =
    copy(timeZoneId = Option(timeZoneId))

  override def inputTypes: Seq[AbstractDataType] = StringType :: Nil

  override def dataType: DataType = schema.asNullable

  override def nullable: Boolean = true
}

case class GpuJsonToStructsMeta(
    jsonToStructs: JsonToStructs,
    override val conf: RapidsConf,
    parentMeta: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
    extends UnaryExprMeta[JsonToStructs](jsonToStructs, conf, parentMeta, rule) {

  // Spark 3.5+'s default `maxNumLen` cap, matching the fixed digit limit enforced by the GPU map
  // renderer.
  private val MAX_NUM_LEN_DEFAULT = 1000

  // Returns true if `options` sets `maxNumLen` (resolved via `CaseInsensitiveMap` and `.toInt` to
  // match Spark's `JSONOptions`) to a value other than `MAX_NUM_LEN_DEFAULT`, requiring CPU
  // fallback because the GPU renderer has no knob to override its fixed cap. `null` or malformed
  // values return true here without throwing `NullPointerException`, falling through to
  // `GpuJsonScan.tagSupport` -> `JSONOptionsInRead` (which throws `NumberFormatException`).
  private def isNonDefaultMaxNumLen(options: Map[String, String]): Boolean =
    CaseInsensitiveMap(options).get("maxNumLen").exists { v =>
      v == null || Try(v.toInt).toOption.forall(_ != MAX_NUM_LEN_DEFAULT)
    }

  private def hasDuplicateFieldNames(dataType: DataType): Boolean =
    TrampolineUtil.dataTypeExistsRecursively(dataType, {
      case struct: StructType =>
        val fieldNames = struct.fieldNames
        fieldNames.length != fieldNames.distinct.length
      case _ => false
    })

  private def hasDateTimeType(dataType: DataType): Boolean =
    TrampolineUtil.dataTypeExistsRecursively(dataType, dataType =>
      dataType.isInstanceOf[DateType] || dataType.isInstanceOf[TimestampType])

  override def tagExprForGpu(): Unit = {
    jsonToStructs.schema match {
      // Supported map schemas render to match Spark's Jackson output; see `GpuJsonToStructs`.
      case MapType(StringType, StringType, _) => ()
      case MapType(StringType, ArrayType(StringType, _), _) => ()
      case struct: StructType =>
        if (hasDuplicateFieldNames(struct)) {
          willNotWorkOnGpu("from_json on GPU does not support duplicate field names in a struct")
        }
        if (hasDateTimeType(struct) && !conf.isJsonDateTimeReadEnabled) {
          willNotWorkOnGpu("from_json on GPU does not support DateType or TimestampType " +
            "by default due to compatibility. Set " +
            "`spark.rapids.sql.json.read.datetime.enabled` to `true` to enable them.")
        }
      case _ =>
        willNotWorkOnGpu("from_json on GPU only supports MapType<StringType, StringType>, " +
          "MapType<StringType, ArrayType[StringType]>, or StructType schema")
    }
    // Spark releases before 3.5.0 ignore `maxNumLen`, so setting it does not change CPU behavior
    // and no option-driven fallback is needed there.
    if (jsonToStructs.schema.isInstanceOf[MapType] &&
        VersionUtils.cmpSparkVersion(3, 5, 0) >= 0 &&
        isNonDefaultMaxNumLen(jsonToStructs.options)) {
      willNotWorkOnGpu("from_json on GPU only enforces the Spark default maxNumLen of 1000 " +
        "for map schemas; an explicit nondefault maxNumLen runs on the CPU")
    }
    GpuJsonScan.tagSupport(SQLConf.get, JsonToStructsReaderType, jsonToStructs.dataType,
      jsonToStructs.dataType, jsonToStructs.options, this)
  }

  override def convertToGpu(child: Expression): GpuExpression =
    // Map schemas keep duplicate keys in document order (matching `JacksonParser`); struct schemas
    // fall back on duplicate field names in `tagExprForGpu`.
    GpuJsonToStructs(
      jsonToStructs.schema, jsonToStructs.options, child, jsonToStructs.timeZoneId)
}
