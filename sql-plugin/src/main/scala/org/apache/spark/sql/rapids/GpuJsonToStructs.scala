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
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.types._

/**
 * GPU implementation of Spark's `from_json` (`JsonToStructs`).
 *
 * For a `MAP<STRING, STRING>` or `MAP<STRING, ARRAY<STRING>>` schema the map's keys, values and
 * array elements are rendered to match Spark CPU's Jackson output (see docs/compatibility.md):
 * string tokens are de-quoted and JSON-unescaped; numbers are re-rendered canonically (integer
 * leading zeros and `-0` stripped, floats in Java `Double.toString` form); the `NaN`/`Infinity`
 * spellings accepted with `allowNonNumericNumbers` render as their quoted canonical forms; nested
 * object/array values and elements are re-serialized compactly in document order. A map value that
 * is the JSON `null` literal keeps its pair and yields a SQL NULL value (for `ARRAY<STRING>`, a
 * null inner list), while for `ARRAY<STRING>` a value that is non-null but not a JSON array (a
 * scalar or object) nulls the whole row (PERMISSIVE bad-record). A number the JSON parser refuses
 * nulls the whole row the same way: the parser caps a number's digit count (signs, `.`, `e`/`E`,
 * and leading zeros excluded) and applies that cap to integers and floats alike, so a number past
 * it makes the record a Spark bad record whether it is a value, an array element, or buried inside
 * a nested value. Duplicate keys are kept in document order on every supported Spark version:
 * `JacksonParser.convertMap` builds `ArrayBasedMapData` directly, so `spark.sql.mapKeyDedupPolicy`
 * never applies to `from_json`.
 *
 * The rendering is the same on every Spark version, including 4.0.0+: `from_json` on a string
 * column parses via a Reader (Spark's `CreateJacksonParser.utf8String`), so Spark 4.0.0's
 * `spark.sql.json.enableExactStringParsing` (default `true`) does not apply. Its raw-source-byte
 * path (`JacksonParser`) fires only for `Array[Byte]` / file sources (e.g. `spark.read.json`),
 * never a Reader, so the CPU always re-serializes non-string tokens (via `copyCurrentStructure`)
 * and always unescapes string tokens (via `getText`) -- the same rendering produced here. Known
 * caveats (docs/compatibility.md): invalid UTF-8 is out of scope (Spark's `InputStreamReader`
 * replaces invalid byte sequences with U+FFFD while the GPU copies raw bytes through unchanged),
 * float parity is approximate in both parsing (mantissas beyond 2^53 are not correctly rounded,
 * so an adversarial double can differ by 1 ULP) and formatting (the GPU's shortest-repr renderer
 * does not reproduce Java `Double.toString` for every double, e.g. `5e-324`), and the shared
 * `json_parser.cuh` nested-string handling diverges from Spark CPU -- nested keys and values can
 * re-emit a decoded quote/backslash/control character unescaped (which can produce syntactically
 * invalid JSON) and carry literal astral UTF-8 where Spark writes a surrogate escape pair. An
 * explicit `maxNumLen` option other than the Spark default 1000 also runs on the CPU because the
 * GPU renderer enforces only the fixed default cap.
 */
object GpuJsonToStructs {
  // The GPU map renderer enforces the Spark 3.5+ default number-length cap (1000), but it has
  // no knob to follow a nondefault `maxNumLen` from_json option, so any explicit nondefault
  // value must run on the CPU where Jackson honors the option. Option keys are matched
  // case-insensitively the same way Spark's `JSONOptions` resolves them.
  private val MAX_NUM_LEN_DEFAULT = 1000

  private def isNonDefaultMaxNumLen(options: Map[String, String]): Boolean =
    options.exists { case (k, v) =>
      k.equalsIgnoreCase("maxNumLen") && v.trim != MAX_NUM_LEN_DEFAULT.toString
    }
}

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
      // Both map schemas render to match Spark's Jackson output, so nothing to flag here.
      // See `GpuJsonToStructs` and docs/compatibility.md for the contract and its caveats.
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
    // Spark releases before 3.5.0 do not honor maxNumLen at all, so the GPU there matches the
    // CPU that ignores the option and no fallback is needed.
    if (jsonToStructs.schema.isInstanceOf[MapType] &&
        VersionUtils.cmpSparkVersion(3, 5, 0) >= 0 &&
        GpuJsonToStructs.isNonDefaultMaxNumLen(jsonToStructs.options)) {
      willNotWorkOnGpu("from_json on GPU only enforces the Spark default maxNumLen of 1000 " +
        "for map schemas; an explicit nondefault maxNumLen runs on the CPU")
    }
    GpuJsonScan.tagSupport(SQLConf.get, JsonToStructsReaderType, jsonToStructs.dataType,
      jsonToStructs.dataType, jsonToStructs.options, this)
  }

  override def convertToGpu(child: Expression): GpuExpression =
    // Map schemas keep duplicate keys in document order, matching Spark's `JacksonParser`; the
    // struct path falls back on duplicate field names instead (see `tagExprForGpu`).
    GpuJsonToStructs(
      jsonToStructs.schema, jsonToStructs.options, child, jsonToStructs.timeZoneId)
}
