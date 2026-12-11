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

import java.time.{DateTimeException, ZoneId}
import java.util.concurrent.ConcurrentHashMap

import ai.rapids.cudf.{ColumnVector, ColumnView, DType, Scalar, VariantLogicalType, VariantUtils}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.jni.{GpuOOM, GpuTimeZoneDB, OffHeapOOM}

import org.apache.spark.internal.Logging

/**
 * Decodes `try_variant_get` to TIMESTAMP on the GPU.
 *
 * cuDF decodes a value stored as a microsecond TIMESTAMP, and the plugin casts a STRING in the
 * session time zone, which gives Spark's result for every format Spark reads (checked against CPU
 * Spark 4.0 and 4.1.1 for ISO 8601 with `Z`, offsets and zone names, 0 to 9 fractional digits, a
 * space for `T`, dates alone, surrounding whitespace and control characters, invalid text and DST
 * gaps and overlaps), with one exception: strings in the earliest second Spark holds, which
 * starts at -290308-12-21T19:59:05Z. The plugin's own cast of a string to a timestamp, which
 * `spark.rapids.sql.castStringToTimestamp.enabled` gates (it gates these rows too), checks that
 * second for overflow the other way round: it returns null for the instants Spark holds, from
 * the one of `Long.MinValue` microseconds on, and a value wrapped past `Long.MaxValue` for the
 * earlier ones, which Spark returns as null (NVIDIA/cudf-spark-jni#5598). A BOOLEAN, OBJECT,
 * ARRAY or UUID is null, as in Spark: `Cast.canAnsiCast` rejects a BOOLEAN, and Spark reads no
 * payload for any of them.
 *
 * Every other stored type needs Spark's CPU semantics: LONG, DECIMAL, DOUBLE and FLOAT, which
 * Spark reads as seconds; DATE and TIMESTAMP_NTZ, which Spark shifts by the session time zone
 * (cuDF decodes a TIMESTAMP_NTZ value as a timestamp, so its rows are told apart by their logical
 * type); BINARY; the nanosecond timestamps and TIME, which Spark 4.0 to 4.2 reject; and a
 * timestamp or string whose payload is truncated, which Spark reports as malformed.
 *
 * Only cuDF builds with the logical type APIs reach this object (see
 * `GpuVariantGet.isVariantTimestampCudfAvailable`), so it may refer to `VariantLogicalType`.
 */
private[rapids] object GpuVariantTimestamp extends Logging {
  private val TimestampId = VariantLogicalType.TIMESTAMP.getNativeId
  private val NullIds = Seq(VariantLogicalType.OBJECT, VariantLogicalType.ARRAY,
    VariantLogicalType.BOOLEAN, VariantLogicalType.UUID).map(_.getNativeId)

  /**
   * The extracted field as an owning TIMESTAMP column, or None when a row needs Spark's CPU
   * semantics, so that the caller evaluates the whole batch on the CPU. Strings are cast only
   * when `castStringToTimestamp` allows it and the GPU parses strings in the session time zone
   * `timeZoneId` (see `gpuParsesStringsIn`, asked only for a batch that holds strings);
   * otherwise a batch with a string needs the CPU. Coverage is decided before the cast, so a
   * batch that falls back casts nothing.
   */
  def decode(
      extraction: GpuVariantExtraction.Extraction,
      timeZoneId: Option[String],
      castStringToTimestamp: Boolean): Option[ColumnVector] = {
    val value = extraction.getValue
    val (stored, nullTypes) = withResource(VariantUtils.getVariantTypeId(value)) { ids =>
      closeOnExcept(storedTimestamps(value, ids))(stored => (stored, countNullTypes(ids)))
    }
    withResource(stored) { _ =>
      val strings = if (castStringToTimestamp) {
        Some(VariantUtils.castVariantValue(value, DType.STRING))
      } else {
        None
      }
      withResource(strings) { _ =>
        def valid(cv: ColumnView) = cv.getRowCount - cv.getNullCount
        val castable =
          strings.filter(s => valid(s) > 0 && timeZoneId.exists(gpuParsesStringsIn))
        val storedRows = valid(stored)
        // The rows of the three are disjoint, as each row has a single logical type.
        val decoded = storedRows + castable.map(valid).getOrElse(0L) + nullTypes
        if (!GpuVariantGet.isCovered(extraction, decoded)) {
          None
        } else {
          castable match {
            case Some(s) =>
              val cast = GpuCast.castStringToTimestamp(s, ansiMode = false, timeZoneId)
              // Rows other than strings are null in the cast, so with no stored timestamp it is
              // the result.
              if (storedRows == 0) Some(cast)
              else withResource(cast)(c => Some(c.replaceNulls(stored)))
            case None => Some(stored.incRefCount())
          }
        }
      }
    }
  }

  /**
   * Values stored as microsecond TIMESTAMP, and null for every other row. `ids` are the rows'
   * logical types: cuDF also decodes TIMESTAMP_NTZ values, which Spark shifts by the session
   * time zone.
   */
  private def storedTimestamps(value: ColumnView, ids: ColumnView): ColumnVector = {
    withResource(VariantUtils.castVariantValue(value, DType.TIMESTAMP_MICROSECONDS)) { decoded =>
      val isTimestamp = withResource(Scalar.fromUnsignedByte(TimestampId.toByte))(ids.equalTo)
      withResource(isTimestamp) { _ =>
        withResource(Scalar.fromNull(DType.TIMESTAMP_MICROSECONDS)) { nul =>
          isTimestamp.ifElse(decoded, nul)
        }
      }
    }
  }

  /** The rows whose logical type in `ids` Spark reads as a null TIMESTAMP. */
  private def countNullTypes(ids: ColumnView): Long = {
    val nullTypes = withResource(ColumnVector.fromUnsignedBytes(NullIds.map(_.toByte): _*)) {
      types => ids.contains(types)
    }
    withResource(nullTypes) { _ =>
      withResource(nullTypes.sum(DType.INT64)) { count =>
        if (count.isValid) count.getLong else 0L
      }
    }
  }

  /** `timeZoneId` as the plugin's cast of a string to a timestamp passes it to the parser. */
  private def parserTimeZone(timeZoneId: String): String =
    ZoneId.of(timeZoneId, ZoneId.SHORT_IDS).normalized().toString

  private val parsesStringsIn = new ConcurrentHashMap[String, java.lang.Boolean]()
  private val warnedTimeZones = ConcurrentHashMap.newKeySet[String]()

  /**
   * Whether the GPU parses strings to timestamps in the session time zone `timeZoneId`: the
   * parser takes the time zones of its time zone database, which has the region time zones and
   * the whole-hour offsets (`-08:00`, `GMT+8`), and fails the whole batch for any other session
   * time zone, such as a fixed offset that is not a whole hour (`+05:30`). Strings read as
   * TIMESTAMP in such a zone are converted on the CPU.
   *
   * The answer for a zone is kept for the JVM, as an executor loads the database once and closes
   * it only when it shuts down. The first question for a zone loads the database unless it is
   * loaded already: an executor loads it in the background when it starts, and its first
   * batches can come sooner. When the load fails, no answer is kept, so a later batch with
   * strings tries again, as the plugin's own cast does; until then those strings are converted
   * on the CPU, and the failure is logged once per zone. An out-of-memory error while loading it
   * is rethrown, so that the retry framework handles it as for any other allocation.
   */
  def gpuParsesStringsIn(timeZoneId: String): Boolean = {
    val known = parsesStringsIn.get(timeZoneId)
    if (known != null) {
      known.booleanValue()
    } else {
      try {
        GpuTimeZoneDB.cacheDatabase()
        parsesStringsIn.computeIfAbsent(timeZoneId,
          zone => java.lang.Boolean.valueOf(parserHasTimeZone(zone))).booleanValue()
      } catch {
        case oom @ (_: GpuOOM | _: OffHeapOOM) => throw oom
        case e @ (_: Exception | _: LinkageError) =>
          if (warnedTimeZones.add(timeZoneId)) {
            logWarning(s"Checking whether the GPU parses timestamps in time zone $timeZoneId " +
              "failed; strings read as TIMESTAMP in that zone are converted on the CPU.", e)
          }
          false
      }
    }
  }

  /**
   * Whether the loaded database has `timeZoneId` as the parser names it. A session time zone
   * that `ZoneId.of` rejects (Spark also accepts `+8:00`) is not, as the plugin's cast would
   * fail on it too.
   */
  private def parserHasTimeZone(timeZoneId: String): Boolean =
    try {
      GpuTimeZoneDB.getIndexToTransitionTable(parserTimeZone(timeZoneId)) != null
    } catch {
      case _: DateTimeException => false
    }
}
