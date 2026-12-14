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
import java.util.concurrent.{ConcurrentHashMap, TimeUnit}

import ai.rapids.cudf.{ColumnVector, ColumnView, DType, Scalar, VariantLogicalType, VariantUtils}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.{GpuOOM, GpuTimeZoneDB, OffHeapOOM}

import org.apache.spark.internal.Logging

/**
 * Decodes `try_variant_get` to TIMESTAMP on the GPU.
 *
 * cuDF decodes a value stored as a microsecond TIMESTAMP, and the plugin casts a STRING in the
 * session time zone, which gives Spark's result for every format Spark reads (checked against CPU
 * Spark 4.0 and 4.1.1 for ISO 8601 with `Z`, offsets and zone names, 0 to 9 fractional digits, a
 * space for `T`, dates alone, surrounding whitespace and control characters, invalid text and DST
 * gaps and overlaps), with two exceptions. Both come from the plugin's own cast of a string to a
 * timestamp, which `spark.rapids.sql.castStringToTimestamp.enabled` gates (it gates these rows
 * too):
 *  - Strings in the earliest second Spark holds, which starts at -290308-12-21T19:59:05Z. The
 *    cast checks that second for overflow the other way round: it returns null for the instants
 *    Spark holds, from the one of `Long.MinValue` microseconds on, and a value wrapped past
 *    `Long.MaxValue` for the earlier ones, which Spark returns as null
 *    (NVIDIA/cudf-spark-jni#5598).
 *  - Strings with a DEL character (0x7F) before the time zone. Spark trims the zone with
 *    `String.trim`, which keeps DEL, so the zone id does not parse and Spark returns null; the
 *    plugin's cast trims DEL as well as whitespace, so it reads the zone.
 *
 * A BOOLEAN, OBJECT, ARRAY or UUID is null, as in Spark: `Cast.canAnsiCast` rejects a BOOLEAN,
 * and Spark reads no payload for any of them.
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
  private val TimestampIds = Seq(VariantLogicalType.TIMESTAMP.getNativeId)
  private val StringIds = Seq(VariantLogicalType.STRING.getNativeId)
  private val NullIds = Seq(VariantLogicalType.OBJECT, VariantLogicalType.ARRAY,
    VariantLogicalType.BOOLEAN, VariantLogicalType.UUID).map(_.getNativeId)

  /**
   * The extracted field as an owning TIMESTAMP column, or None when a row needs Spark's CPU
   * semantics, so that the caller evaluates the whole batch on the CPU. Strings are cast only
   * when `castStringToTimestamp` allows it and the GPU parses strings in the session time zone
   * `timeZoneId` (see `gpuParsesStringsIn`, asked only for a batch that holds strings);
   * otherwise a batch with a string needs the CPU.
   *
   * The rows' logical types bound the rows that the decoders can accept, so a batch that holds a
   * type needing the CPU falls back before anything is decoded, and a kind of value that the
   * batch lacks is not decoded. Coverage is decided before the cast, so a batch that falls back
   * casts nothing.
   */
  def decode(
      extraction: GpuVariantExtraction.Extraction,
      timeZoneId: Option[String],
      castStringToTimestamp: Boolean): Option[ColumnVector] = {
    val value = extraction.getValue
    withResource(VariantUtils.getVariantTypeId(value)) { ids =>
      val timestampRows = countTypes(ids, TimestampIds)
      val nullTypes = countTypes(ids, NullIds)
      val stringRows = if (castStringToTimestamp) countTypes(ids, StringIds) else 0L
      // The rows of the three kinds are disjoint, as each row has a single logical type. A
      // truncated value has its type but does not decode, so this is only a bound. The time
      // zone is asked about only for a batch that may stay on the GPU and holds strings, whose
      // rows need the CPU when the GPU does not parse strings in it.
      if (!GpuVariantGet.mayBeCovered(extraction, timestampRows + nullTypes + stringRows) ||
          (stringRows > 0 && !timeZoneId.exists(gpuParsesStringsIn))) {
        None
      } else {
        val castsStrings = stringRows > 0
        val stored = if (timestampRows > 0) Some(storedTimestamps(value, ids)) else None
        withResource(stored) { _ =>
          val storedRows = stored.map(valid).getOrElse(0L)
          val strings =
            if (castsStrings) Some(VariantUtils.castVariantValue(value, DType.STRING)) else None
          // The strings are closed as soon as they are cast.
          val cast = withResource(strings) { _ =>
            val decoded = storedRows + nullTypes + strings.map(valid).getOrElse(0L)
            if (GpuVariantGet.isCovered(extraction, decoded)) {
              Some(strings.map(GpuCast.castStringToTimestamp(_, ansiMode = false, timeZoneId)))
            } else {
              None
            }
          }
          cast.map {
            // Rows other than strings are null in the cast, so with no stored timestamp it is
            // the result.
            case Some(c) if storedRows == 0 => c
            case Some(c) => withResource(c)(_.replaceNulls(stored.get))
            case None => stored.map(_.incRefCount()).getOrElse(allNull(value.getRowCount))
          }
        }
      }
    }
  }

  private def valid(cv: ColumnView): Long = cv.getRowCount - cv.getNullCount

  private def allNull(rows: Long): ColumnVector =
    withResource(Scalar.fromNull(DType.TIMESTAMP_MICROSECONDS)) { nul =>
      ColumnVector.fromScalar(nul, Math.toIntExact(rows))
    }

  /**
   * Values stored as microsecond TIMESTAMP, and null for every other row. `ids` are the rows'
   * logical types: cuDF also decodes TIMESTAMP_NTZ values, which Spark shifts by the session
   * time zone.
   */
  private def storedTimestamps(value: ColumnView, ids: ColumnView): ColumnVector = {
    withResource(VariantUtils.castVariantValue(value, DType.TIMESTAMP_MICROSECONDS)) { decoded =>
      val isTimestamp = withResource(Scalar.fromUnsignedByte(TimestampIds.head.toByte))(ids.equalTo)
      withResource(isTimestamp) { _ =>
        withResource(Scalar.fromNull(DType.TIMESTAMP_MICROSECONDS)) { nul =>
          isTimestamp.ifElse(decoded, nul)
        }
      }
    }
  }

  /** The rows whose logical type in `ids` is one of `types`. */
  private def countTypes(ids: ColumnView, types: Seq[Int]): Long = {
    val matches = withResource(ColumnVector.fromUnsignedBytes(types.map(_.toByte): _*)) {
      t => ids.contains(t)
    }
    withResource(matches) { _ =>
      withResource(matches.sum(DType.INT64)) { count =>
        if (count.isValid) count.getLong else 0L
      }
    }
  }

  /** `timeZoneId` as the plugin's cast of a string to a timestamp passes it to the parser. */
  private def parserTimeZone(timeZoneId: String): String =
    ZoneId.of(timeZoneId, ZoneId.SHORT_IDS).normalized().toString

  private val parsesStringsIn = new ConcurrentHashMap[String, java.lang.Boolean]()

  /** How long strings are converted on the CPU after the time zone database failed to load. */
  private val LoadRetryNanos = TimeUnit.MINUTES.toNanos(1)

  /** The `System.nanoTime` of the last failed load, if any. */
  @volatile private var lastLoadFailure: Option[Long] = None

  /**
   * Whether the GPU parses strings to timestamps in the session time zone `timeZoneId`: the
   * parser takes the time zones of its time zone database, which has the region time zones and
   * the whole-hour offsets (`-08:00`, `GMT+8`), and fails the whole batch for any other session
   * time zone, such as a fixed offset that is not a whole hour (`+05:30`). Strings read as
   * TIMESTAMP in such a zone are converted on the CPU. This works around NVIDIA/cudf-spark#16908;
   * once the cast handles those zones, this check can be simplified.
   *
   * The answer for a zone is kept for the JVM, as an executor loads the database once and closes
   * it only when it shuts down. The first question for a zone loads the database unless it is
   * loaded already: an executor loads it in the background when it starts, its first batches can
   * come sooner, and the plugin's cast throws when the database is not loaded. When the load,
   * or the lookup of the zone in it, fails, no answer is kept and strings are converted on the
   * CPU in every zone not yet answered; the database is tried again only after a minute, so that
   * one that keeps failing costs about one attempt and one warning a minute, not one per batch.
   * An out-of-memory error, which the database wraps in another exception, is rethrown
   * unwrapped, so that the retry framework handles it as for any other allocation.
   */
  def gpuParsesStringsIn(timeZoneId: String): Boolean =
    checkParsesStringsIn(timeZoneId, () => GpuTimeZoneDB.cacheDatabase())

  /** `gpuParsesStringsIn`, loading the database with `loadDatabase`, which tests replace. */
  private[rapids] def checkParsesStringsIn(
      timeZoneId: String,
      loadDatabase: () => Unit): Boolean = {
    val known = parsesStringsIn.get(timeZoneId)
    if (known != null) {
      known.booleanValue()
    } else if (failedRecently) {
      false
    } else {
      // One task tries at a time, and the failure is recorded before the next one enters, so
      // that tasks that waited for a failing attempt do not each try again.
      loadLock.synchronized {
        !failedRecently && {
          try {
            loadDatabase()
            parsesStringsIn.computeIfAbsent(timeZoneId,
              zone => java.lang.Boolean.valueOf(parserHasTimeZone(zone))).booleanValue()
          } catch {
            case e @ (_: Exception | _: LinkageError) =>
              outOfMemory(e).foreach(oom => throw oom)
              lastLoadFailure = Some(System.nanoTime())
              logWarning("Loading the GPU time zone database, or looking up time zone " +
                s"$timeZoneId in it, failed; strings read as TIMESTAMP are converted on the " +
                "CPU, and the database is tried again after a minute.", e)
              false
          }
        }
      }
    }
  }

  private val loadLock = new Object

  private def failedRecently: Boolean =
    lastLoadFailure.exists(failed => System.nanoTime() - failed < LoadRetryNanos)

  /** Lets a test set when the last load failed, in `System.nanoTime`, or forget it. */
  private[rapids] def setLastLoadFailure(nanoTime: Option[Long]): Unit =
    lastLoadFailure = nanoTime

  /** The out-of-memory error that `e` is or wraps, if any. */
  private def outOfMemory(e: Throwable): Option[Throwable] =
    Iterator.iterate(e)(_.getCause).takeWhile(_ != null).take(16).collectFirst {
      case oom @ (_: GpuOOM | _: OffHeapOOM) => oom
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
