/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.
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

import java.time.ZoneId
import java.time.format.DateTimeParseException
import java.util.concurrent.TimeUnit

import scala.concurrent.duration.DAYS
import scala.util.Try

import ai.rapids.cudf.{BinaryOp, CaptureGroups, ColumnVector, ColumnView, DateTimeRoundingFrequency, DType, RegexProgram, Scalar, Table}
import com.nvidia.spark.rapids.{BinaryExprMeta, BoolUtils, DataFromReplacementRule, DateUtils, GpuBinaryExpression, GpuBinaryExpressionArgsAnyScalar, GpuCast, GpuColumnVector, GpuExpression, GpuOverrides, GpuScalar, GpuUnaryExpression, RapidsConf, RapidsMeta}
import com.nvidia.spark.rapids.Arm._
import com.nvidia.spark.rapids.ExprMeta
import com.nvidia.spark.rapids.GpuOverrides.{extractStringLit, getTimeParserPolicy}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.{Arithmetic, CastException, CastStrings, DateTimeUtils,
  GpuTimeZoneDB}
import com.nvidia.spark.rapids.shims.{NullIntolerantShim, ShimBinaryExpression, ShimExpression,
  TruncTimestampShims}

import org.apache.spark.sql.catalyst.expressions.{BinaryExpression, ExpectsInputTypes, Expression, FromUnixTime, FromUTCTimestamp, ImplicitCastInputTypes, MonthsBetween, TimeZoneAwareExpression, ToUTCTimestamp, TruncDate, TruncTimestamp}
import org.apache.spark.sql.catalyst.util.{DateTimeConstants, LegacyDateFormats, TimestampFormatter}
import org.apache.spark.sql.errors.QueryExecutionErrors
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.unsafe.types.CalendarInterval

trait GpuDateUnaryExpression extends GpuUnaryExpression with ImplicitCastInputTypes {
  override def inputTypes: Seq[AbstractDataType] = Seq(DateType)

  override def dataType: DataType = IntegerType

  override def outputTypeOverride: DType = DType.INT32
}

trait GpuTimeUnaryExpression extends GpuUnaryExpression with TimeZoneAwareExpression
   with ImplicitCastInputTypes with NullIntolerantShim {
  override def inputTypes: Seq[AbstractDataType] = Seq(TimestampType)

  override def dataType: DataType = IntegerType

  override def outputTypeOverride: DType = DType.INT32

  override lazy val resolved: Boolean = childrenResolved && checkInputDataTypes().isSuccess
}

case class GpuWeekDay(child: Expression)
    extends GpuDateUnaryExpression {

  override protected def doColumnar(input: GpuColumnVector): ColumnVector = {
    withResource(Scalar.fromShort(1.toShort)) { one =>
      withResource(input.getBase.weekDay()) { weekday => // We want Monday = 0, CUDF Monday = 1
        weekday.sub(one)
      }
    }
  }
}

case class GpuDayOfWeek(child: Expression)
    extends GpuDateUnaryExpression {

  override protected def doColumnar(input: GpuColumnVector): ColumnVector = {
    // Cudf returns Monday = 1, ...
    // We want Sunday = 1, ..., so add a day before we extract the day of the week
    val nextInts = withResource(Scalar.fromInt(1)) { one =>
      withResource(input.getBase.asInts()) { ints =>
        ints.add(one)
      }
    }
    withResource(nextInts) { nextInts =>
      withResource(nextInts.asTimestampDays()) { daysAgain =>
        daysAgain.weekDay()
      }
    }
  }
}

case class GpuMinute(child: Expression, timeZoneId: Option[String] = None)
    extends GpuTimeUnaryExpression {

  override def withTimeZone(timeZoneId: String): TimeZoneAwareExpression =
    copy(timeZoneId = Option(timeZoneId))

  override protected def doColumnar(input: GpuColumnVector): ColumnVector =
    if (GpuOverrides.isUTCTimezone(zoneId)) {
      input.getBase.minute()
    } else {
      // Non-UTC time zone
      withResource(GpuTimeZoneDB.fromUtcTimestampToTimestamp(input.getBase, zoneId)) {
        shifted => shifted.minute()
      }
    }
}

case class GpuSecond(child: Expression, timeZoneId: Option[String] = None)
    extends GpuTimeUnaryExpression {

  override def withTimeZone(timeZoneId: String): TimeZoneAwareExpression =
    copy(timeZoneId = Option(timeZoneId))

  override protected def doColumnar(input: GpuColumnVector): ColumnVector =
    if (GpuOverrides.isUTCTimezone(zoneId)) {
      input.getBase.second()
    } else {
      // Non-UTC time zone
      withResource(GpuTimeZoneDB.fromUtcTimestampToTimestamp(input.getBase, zoneId)) {
        shifted => shifted.second()
      }
    }
}

case class GpuHour(child: Expression, timeZoneId: Option[String] = None)
  extends GpuTimeUnaryExpression {

  override def withTimeZone(timeZoneId: String): TimeZoneAwareExpression =
    copy(timeZoneId = Option(timeZoneId))

  override protected def doColumnar(input: GpuColumnVector): ColumnVector =
    if (GpuOverrides.isUTCTimezone(zoneId)) {
      input.getBase.hour()
    } else {
      // Non-UTC time zone
      withResource(GpuTimeZoneDB.fromUtcTimestampToTimestamp(input.getBase, zoneId)) {
        shifted => shifted.hour()
      }
    }
}

case class GpuYear(child: Expression) extends GpuDateUnaryExpression {
  override def doColumnar(input: GpuColumnVector): ColumnVector =
    input.getBase.year()
}

abstract class GpuTimeMath(
    start: Expression,
    interval: Expression,
    timeZoneId: Option[String] = None)
   extends ShimBinaryExpression
       with GpuExpression
       with TimeZoneAwareExpression
       with ExpectsInputTypes
       with Serializable {

  def this(start: Expression, interval: Expression) = this(start, interval, None)

  override def left: Expression = start
  override def right: Expression = interval

  override def toString: String = s"$left - $right"
  override def sql: String = s"${left.sql} - ${right.sql}"
  override def inputTypes: Seq[AbstractDataType] = Seq(TimestampType, CalendarIntervalType)

  override def dataType: DataType = TimestampType

  override lazy val resolved: Boolean = childrenResolved && checkInputDataTypes().isSuccess

  val microSecondsInOneDay: Long = TimeUnit.DAYS.toMicros(1)

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    withResourceIfAllowed(left.columnarEval(batch)) { lhs =>
      withResourceIfAllowed(right.columnarEvalAny(batch)) { rhs =>
        (lhs, rhs) match {
          case (l, intvlS: GpuScalar)
              if intvlS.dataType.isInstanceOf[CalendarIntervalType] =>
            // Scalar does not support 'CalendarInterval' now, so use
            // the Scala value instead.
            // Skip the null check because it wll be detected by the following calls.
            val intvl = intvlS.getValue.asInstanceOf[CalendarInterval]
            if (intvl.months != 0) {
              throw new UnsupportedOperationException("Months aren't supported at the moment")
            }
            val usToSub = intvl.days * microSecondsInOneDay + intvl.microseconds
            if (usToSub != 0) {
              withResource(Scalar.fromLong(usToSub)) { us_s =>
                withResource(l.getBase.bitCastTo(DType.INT64)) { us =>
                  withResource(intervalMath(us_s, us)) { longResult =>
                    GpuColumnVector.from(longResult.castTo(DType.TIMESTAMP_MICROSECONDS), dataType)
                  }
                }
              }
            } else {
              l.incRefCount()
            }
          case _ =>
            throw new UnsupportedOperationException("only column and interval arguments " +
              s"are supported, got left: ${lhs.getClass} right: ${rhs.getClass}")
        }
      }
    }
  }

  def intervalMath(us_s: Scalar, us: ColumnView): ColumnVector
}

case class GpuDateAddInterval(start: Expression,
    interval: Expression,
    timeZoneId: Option[String] = None,
    ansiEnabled: Boolean = SQLConf.get.ansiEnabled)
    extends GpuTimeMath(start, interval, timeZoneId) {

  override def withTimeZone(timeZoneId: String): TimeZoneAwareExpression = {
    copy(timeZoneId = Option(timeZoneId))
  }

  override def intervalMath(us_s: Scalar, us: ColumnView): ColumnVector = {
    us.add(us_s)
  }

  override def inputTypes: Seq[AbstractDataType] = Seq(DateType, CalendarIntervalType)

  override def dataType: DataType = DateType

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {

    withResourceIfAllowed(left.columnarEval(batch)) { lhs =>
      withResourceIfAllowed(right.columnarEvalAny(batch)) {
        case intvlS: GpuScalar if intvlS.dataType.isInstanceOf[CalendarIntervalType] =>
          // Scalar does not support 'CalendarInterval' now, so use
          // the Scala value instead.
          // Skip the null check because it will be detected by the following calls.
          val intvl = intvlS.getValue.asInstanceOf[CalendarInterval]

          // ANSI mode checking
          if (ansiEnabled && intvl.microseconds != 0) {
            val msg = "IllegalArgumentException: Cannot add hours, minutes or seconds" +
                ", milliseconds, microseconds to a date. " +
                "If necessary set spark.sql.ansi.enabled to false to bypass this error."
            throw new IllegalArgumentException(msg)
          }

          if (intvl.months != 0) {
            throw new UnsupportedOperationException("Months aren't supported at the moment")
          }
          val microSecToDays = if (intvl.microseconds < 0) {
            // This is to calculate when subtraction is performed. Need to take into account the
            // interval( which are less than days). Convert it into days which needs to be
            // subtracted along with intvl.days(if provided).
            (intvl.microseconds.abs.toDouble / microSecondsInOneDay).ceil.toInt * -1
          } else {
            (intvl.microseconds.toDouble / microSecondsInOneDay).toInt
          }
          val daysToAdd = intvl.days + microSecToDays
          if (daysToAdd != 0) {
            withResource(Scalar.fromInt(daysToAdd)) { us_s =>
              withResource(lhs.getBase.bitCastTo(DType.INT32)) { us =>
                withResource(intervalMath(us_s, us)) { intResult =>
                  GpuColumnVector.from(intResult.castTo(DType.TIMESTAMP_DAYS), dataType)
                }
              }
            }
          } else {
            lhs.incRefCount()
          }
        case _ =>
          throw new UnsupportedOperationException("GpuDateAddInterval requires a scalar " +
              "for the interval")
      }
    }
  }
}

case class GpuDateDiff(endDate: Expression, startDate: Expression)
  extends GpuBinaryExpression with ImplicitCastInputTypes {

  override def left: Expression = endDate

  override def right: Expression = startDate

  override def inputTypes: Seq[AbstractDataType] = Seq(DateType, DateType)

  override def dataType: DataType = IntegerType

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuColumnVector): ColumnVector = {
    withResource(lhs.getBase.asInts()) { lhsDays =>
      withResource(rhs.getBase.asInts()) { rhsDays =>
        lhsDays.sub(rhsDays)
      }
    }
  }

  override def doColumnar(lhs: GpuScalar, rhs: GpuColumnVector): ColumnVector = {
    // if one of the operands is a scalar, they have to be explicitly casted by the caller
    // before the operation can be run. This is an issue being tracked by
    // https://github.com/rapidsai/cudf/issues/4180
    withResource(GpuScalar.from(lhs.getValue, IntegerType)) { intScalar =>
      withResource(rhs.getBase.asInts()) { intVector =>
        intScalar.sub(intVector)
      }
    }
  }

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuScalar): ColumnVector = {
    // if one of the operands is a scalar, they have to be explicitly casted by the caller
    // before the operation can be run. This is an issue being tracked by
    // https://github.com/rapidsai/cudf/issues/4180
    withResource(GpuScalar.from(rhs.getValue, IntegerType)) { intScalar =>
      withResource(lhs.getBase.asInts()) { intVector =>
        intVector.sub(intScalar)
      }
    }
  }

  override def doColumnar(numRows: Int, lhs: GpuScalar, rhs: GpuScalar): ColumnVector = {
    withResource(GpuColumnVector.from(lhs, numRows)) { expandedLhs =>
      doColumnar(expandedLhs, rhs)
    }
  }
}

case class GpuDateFormatClass(timestamp: Expression,
    format: Expression,
    strfFormat: String,
    timeZoneId: Option[String] = None)
  extends GpuBinaryExpressionArgsAnyScalar
      with TimeZoneAwareExpression with ImplicitCastInputTypes {

  override def dataType: DataType = StringType
  override def inputTypes: Seq[AbstractDataType] = Seq(TimestampType, StringType)
  override def left: Expression = timestamp

  // we aren't using this "right" GpuExpression, as it was already converted in the GpuOverrides
  // while creating the expressions map and passed down here as strfFormat
  override def right: Expression = format
  override def prettyName: String = "date_format"

  override lazy val resolved: Boolean = childrenResolved && checkInputDataTypes().isSuccess

  override def withTimeZone(timeZoneId: String): TimeZoneAwareExpression =
    copy(timeZoneId = Option(timeZoneId))

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuScalar): ColumnVector = {
    // we aren't using rhs as it was already converted in the GpuOverrides while creating the
    // expressions map and passed down here as strfFormat
    withResource(lhs.getBase.asTimestampMicroseconds()) { tsVector =>
      if (GpuOverrides.isUTCTimezone(zoneId)) {
        // UTC time zone
        tsVector.asStrings(strfFormat)
      } else {
        // Non-UTC TZ
        withResource(GpuTimeZoneDB.fromUtcTimestampToTimestamp(tsVector, zoneId.normalized())) {
          shifted => shifted.asStrings(strfFormat)
        }
      }
    }
  }

  override def doColumnar(numRows: Int, lhs: GpuScalar, rhs: GpuScalar): ColumnVector = {
    withResource(GpuColumnVector.from(lhs, numRows)) { expandedLhs =>
      doColumnar(expandedLhs, rhs)
    }
  }
}

case class GpuQuarter(child: Expression) extends GpuDateUnaryExpression {
  override def doColumnar(input: GpuColumnVector): ColumnVector = {
    val tmp = withResource(Scalar.fromInt(2)) { two =>
      withResource(input.getBase.month()) { month =>
        month.add(two)
      }
    }
    withResource(tmp) { tmp =>
      withResource(Scalar.fromInt(3)) { three =>
        tmp.div(three)
      }
    }
  }
}

case class GpuMonth(child: Expression) extends GpuDateUnaryExpression {
  override def doColumnar(input: GpuColumnVector): ColumnVector =
    input.getBase.month()
}

case class GpuDayOfMonth(child: Expression) extends GpuDateUnaryExpression {
  override def doColumnar(input: GpuColumnVector): ColumnVector =
    input.getBase.day()
}

case class GpuDayOfYear(child: Expression) extends GpuDateUnaryExpression {
  override def doColumnar(input: GpuColumnVector): ColumnVector =
    input.getBase.dayOfYear()
}

abstract class UnixTimeExprMeta[A <: BinaryExpression with TimeZoneAwareExpression]
   (expr: A, conf: RapidsConf,
   parent: Option[RapidsMeta[_, _, _]],
   rule: DataFromReplacementRule)
  extends BinaryExprMeta[A](expr, conf, parent, rule) {

  var sparkFormat: String = _
  var strfFormat: String = _

  protected def allowLegacyFormattingOnlyFormats: Boolean = false

  override def tagExprForGpu(): Unit = {
    // Date and Timestamp work too
    if (expr.right.dataType == StringType) {
      extractStringLit(expr.right) match {
        case Some(rightLit) =>
          sparkFormat = rightLit
          strfFormat = DateUtils.tagAndGetCudfFormat(this,
            sparkFormat,
            expr.left.dataType == DataTypes.StringType,
            allowLegacyFormattingOnlyFormats = allowLegacyFormattingOnlyFormats)
        case None =>
          willNotWorkOnGpu("format has to be a string literal")
      }
    }
  }
}

trait GpuNumberToTimestampUnaryExpression extends GpuUnaryExpression {
  override def dataType: DataType = TimestampType
  override def outputTypeOverride: DType = DType.TIMESTAMP_MICROSECONDS

  /**
   * Test whether if input * multiplier will cause Long-overflow. In Math.multiplyExact,
   * if there is an integer-overflow, then it will throw an ArithmeticException "long overflow"
   */
  def checkLongMultiplicationOverflow(input: ColumnVector, multiplier: Long): Unit = {
    withResource(input.max()) { maxValue =>
      if (maxValue.isValid) {
        Math.multiplyExact(maxValue.getLong, multiplier)
      }
    }
    withResource(input.min()) { minValue =>
      if (minValue.isValid) {
        Math.multiplyExact(minValue.getLong, multiplier)
      }
    }
  }

  protected val convertTo : GpuColumnVector => ColumnVector

  override def doColumnar(input: GpuColumnVector): ColumnVector = {
    convertTo(input)
  }
}

case class GpuSecondsToTimestamp(child: Expression) extends GpuNumberToTimestampUnaryExpression {

  // Overflow and decimal rounding checks can throw even when ANSI mode is disabled.
  override def hasSideEffects: Boolean = super.hasSideEffects || (child.dataType match {
    case LongType => true
    // Up to 12 integer digits fit in Long microseconds; scales above 6 may need rounding.
    case dt: DecimalType => dt.scale > 6 || dt.precision - dt.scale > 12
    case _ => false
  })

  override def nullable: Boolean = child.dataType match {
    case _: FloatType | _: DoubleType => true
    case _ => child.nullable
  }

  private def checkRoundingNecessary(input: ColumnVector, dt: DecimalType): Unit = {
    // SecondsToTimestamp supports decimals with a scale of 6 or less, which can be represented
    // as microseconds. An exception will be thrown if the scale is more than 6.
    val decimalTypeSupported = DType.create(DType.DTypeEnum.DECIMAL128, -6)
    if (dt.scale > 6) {
      // Match the behavior of `BigDecimal.longValueExact()`, if decimal is equal to the value
      // casted to decimal128 with scale 6, then no rounding is necessary.
      val decimalTypeAllScale = DType.create(DType.DTypeEnum.DECIMAL128, -dt.scale)
      val castedAllScale = withResource(input.castTo(decimalTypeSupported)) { casted =>
        casted.castTo(decimalTypeAllScale)
      }
      val isEqual = withResource(castedAllScale) { _ =>
        withResource(input.castTo(decimalTypeAllScale)) { original =>
          original.equalTo(castedAllScale)
        }
      }
      val roundUnnecessity = withResource(isEqual) { _ =>
        withResource(isEqual.all()) { all =>
          all.isValid && all.getBoolean()
        }
      }
      if (!roundUnnecessity) {
        throw new ArithmeticException("Rounding necessary")
      }
    }
  }

  @transient
  protected lazy val convertTo: GpuColumnVector => ColumnVector = child.dataType match {
    case LongType =>
      (input: GpuColumnVector) => {
        checkLongMultiplicationOverflow(input.getBase, DateTimeConstants.MICROS_PER_SECOND)
        val mul = withResource(Scalar.fromLong(DateTimeConstants.MICROS_PER_SECOND)) { scalar =>
          input.getBase.mul(scalar)
        }
        withResource(mul) { _ =>
          mul.asTimestampMicroseconds()
        }
      }
    case DoubleType | FloatType =>
      (input: GpuColumnVector) => {
        GpuCast.doCast(input.getBase, input.dataType, TimestampType)
      }
    case dt: DecimalType =>
      (input: GpuColumnVector) => {
        checkRoundingNecessary(input.getBase, dt)
        // Cast to decimal128 to avoid overflow, scala of 6 is enough after rounding check.
        val decimalTypeSupported = DType.create(DType.DTypeEnum.DECIMAL128, -6)
        val mul = withResource(input.getBase.castTo(decimalTypeSupported)) { decimal =>
          withResource(Scalar.fromLong(DateTimeConstants.MICROS_PER_SECOND)) { scalar =>
            decimal.mul(scalar, decimalTypeSupported)
          }
        }
        // Match the behavior of `BigDecimal.longValueExact()`:
        closeOnExcept(mul) { _ =>
          val greaterThanMax = withResource(Scalar.fromLong(Long.MaxValue)) { longMax =>
              mul.greaterThan(longMax)
          }
          val largerThanLongMax = withResource(greaterThanMax) { greaterThanMax =>
            withResource(greaterThanMax.any()) { any =>
              any.isValid && any.getBoolean()
            }
          }
          lazy val smallerThanLongMin: Boolean = {
            val lessThanMin = withResource(Scalar.fromLong(Long.MinValue)) { longMin =>
                mul.lessThan(longMin)
            }
            withResource(lessThanMin) { lessThanMin =>
              withResource(lessThanMin.any()) { any =>
                any.isValid && any.getBoolean()
              }
            }
          }
          if (largerThanLongMax || smallerThanLongMin) {
            throw new java.lang.ArithmeticException("Overflow")
          }
        }
        val longs = withResource(mul) { _ =>
          mul.castTo(DType.INT64)
        }
        withResource(longs) { _ =>
          longs.asTimestampMicroseconds()
        }
      }
    case IntegerType | ShortType | ByteType =>
      (input: GpuColumnVector) =>
        withResource(input.getBase.castTo(DType.INT64)) { longs =>
          // Not possible to overflow for Int, Short and Byte
          longs.asTimestampSeconds()
        }
    case _ =>
      throw new UnsupportedOperationException(s"Unsupport type ${child.dataType} " +
          s"for SecondsToTimestamp ")
  }
}

case class GpuMillisToTimestamp(child: Expression) extends GpuNumberToTimestampUnaryExpression {
  override def hasSideEffects: Boolean =
    super.hasSideEffects || child.dataType == LongType

  protected lazy val convertTo: GpuColumnVector => ColumnVector = child.dataType match {
    case LongType =>
      (input: GpuColumnVector) => {
        checkLongMultiplicationOverflow(input.getBase, DateTimeConstants.MICROS_PER_MILLIS)
        input.getBase.asTimestampMilliseconds()
      }
    case IntegerType | ShortType | ByteType =>
      (input: GpuColumnVector) => {
        withResource(input.getBase.castTo(DType.INT64)) { longs =>
          longs.asTimestampMilliseconds()
        }
      }
    case _ =>
      throw new UnsupportedOperationException(s"Unsupport type ${child.dataType} " +
          s"for MillisToTimestamp ")
  }
}

case class GpuMicrosToTimestamp(child: Expression) extends GpuNumberToTimestampUnaryExpression {
  protected lazy val convertTo: GpuColumnVector => ColumnVector = child.dataType match {
    case LongType =>
      (input: GpuColumnVector) => {
        input.getBase.asTimestampMicroseconds()
      }
    case IntegerType | ShortType | ByteType =>
      (input: GpuColumnVector) => {
        withResource(input.getBase.castTo(DType.INT64)) { longs =>
          longs.asTimestampMicroseconds()
        }
      }
    case _ =>
      throw new UnsupportedOperationException(s"Unsupport type ${child.dataType} " +
          s"for MicrosToTimestamp ")
  }
}

sealed trait TimeParserPolicy extends Serializable
object LegacyTimeParserPolicy extends TimeParserPolicy
object ExceptionTimeParserPolicy extends TimeParserPolicy
object CorrectedTimeParserPolicy extends TimeParserPolicy

object GpuToTimestamp {
  private[rapids] final val ISO_DATE_FORMAT = "yyyy-MM-dd"

  // We are compatible with Spark for these formats when the timeParserPolicy is CORRECTED.
  // It is possible that other formats may be supported but these are the only ones that we
  // have tests for.
  val CORRECTED_COMPATIBLE_FORMATS = Set(
    ISO_DATE_FORMAT,
    "yyyy/MM/dd",
    "yyyy-MM",
    "yyyy/MM",
    "dd/MM/yyyy",
    "yyyy-MM-dd HH:mm:ss",
    "MM-dd",
    "MM/dd",
    "dd-MM",
    "dd/MM",
    "MM/yyyy",
    "MM-yyyy",
    "MM/dd/yyyy",
    "MM-dd-yyyy",
    "yyyyMMdd",
    "MMyyyy"
  )

  // EXCEPTION first tries CORRECTED parsing and then probes LEGACY parsing on failure. Formats
  // in this set must therefore match Spark under both parsers, including success/failure behavior.
  // yyyyMMdd is excluded: its CORRECTED parse needs the checked parser for signed and extended
  // years, which cannot also probe LEGACY.
  val EXCEPTION_COMPATIBLE_FORMATS = Set(
    ISO_DATE_FORMAT,
    "yyyy/MM/dd",
    "yyyy-MM",
    "yyyy/MM",
    "dd/MM/yyyy",
    "yyyy-MM-dd HH:mm:ss",
    "MM-dd",
    "MM/dd",
    "dd-MM",
    "dd/MM",
    "MM/yyyy",
    "MM-yyyy",
    "MM/dd/yyyy",
    "MM-dd-yyyy",
    "MMyyyy"
  )

  // These patterns use the JNI parser's fractional-second and offset tokens. Their
  // SimpleDateFormat equivalents have different semantics, so only CORRECTED is supported.
  val CORRECTED_TIMESTAMP_FORMATS: Set[String] = (for {
    separator <- Set(" ", "'T'")
    fraction <- Set("", ".SSS")
    offset <- Set("", "X", "XX", "XXX")
  } yield s"yyyy-MM-dd${separator}HH:mm:ss$fraction$offset") -- CORRECTED_COMPATIBLE_FORMATS

  // CORRECTED formats parsed by the checked JNI entry point. It accepts signed and extended
  // years like Spark's formatter and propagates arithmetic overflow.
  val CORRECTED_CHECKED_FORMATS: Set[String] = CORRECTED_TIMESTAMP_FORMATS + "yyyyMMdd"

  // Formatting fractions does not depend on timeParserPolicy. Offsets need a separate
  // formatter: cuDF's %z would describe UTC even after shifting to the session timezone.
  // Keep the base formats explicit so certifying a parsing format cannot certify formatting.
  val CORRECTED_FORMATTING_FORMATS: Set[String] = Set(
    ISO_DATE_FORMAT,
    "yyyy/MM/dd",
    "yyyy-MM",
    "yyyy/MM",
    "dd/MM/yyyy",
    "yyyy-MM-dd HH:mm:ss",
    "MM-dd",
    "MM/dd",
    "dd-MM",
    "dd/MM",
    "MM/yyyy",
    "MM-yyyy",
    "MM/dd/yyyy",
    "MM-dd-yyyy",
    "MMyyyy"
  ) ++ CORRECTED_TIMESTAMP_FORMATS.filterNot(_.endsWith("X"))

  // We are compatible with Spark for these formats when the timeParserPolicy is LEGACY. It
  // is possible that other formats may be supported but these are the only ones that we have
  // tests for.
  val LEGACY_COMPATIBLE_FORMATS = Set(
    ISO_DATE_FORMAT,
    "yyyy-mm-dd",
    "yyyy/MM/dd",
    "dd-MM-yyyy",
    "dd/MM/yyyy",
    "yyyy-MM-dd HH:mm:ss",
    "yyyy/MM/dd HH:mm:ss",
    "yyyyMMdd HH:mm:ss",
    "yyyyMMdd",
    "yyyymmdd"
  )

  val LEGACY_FORMATTING_COMPATIBLE_FORMATS = LEGACY_COMPATIBLE_FORMATS ++ Set(
    "yyyy-MM-dd HH:mm:ss.SSS"
  )

  def daysEqual(col: ColumnVector, name: String): ColumnVector = {
    withResource(Scalar.fromString(name)) { scalarName =>
      col.equalTo(scalarName)
    }
  }

  /**
   * Replace special date strings such as "now" with timestampDays. This method does not
   * close the `stringVector`.
   */
  def replaceSpecialDates(
      stringVector: ColumnVector,
      chronoVector: ColumnVector,
      specialDates: Map[String, () => Scalar]): ColumnVector = {
    specialDates.foldLeft(chronoVector) { case (buffer, (name, scalarBuilder)) =>
      withResource(buffer) { bufVector =>
        withResource(daysEqual(stringVector, name)) { isMatch =>
          withResource(scalarBuilder()) { scalar =>
            isMatch.ifElse(scalar, bufVector)
          }
        }
      }
    }
  }

  // True iff the fused JNI parser handles this (sparkFormat, policy) combination.
  private def isSimpleSparkFormat(
      sparkFormat: String,
      timeParserPolicy: TimeParserPolicy): Boolean = {
    timeParserPolicy match {
      case LegacyTimeParserPolicy => LEGACY_COMPATIBLE_FORMATS.contains(sparkFormat)
      case ExceptionTimeParserPolicy => EXCEPTION_COMPATIBLE_FORMATS.contains(sparkFormat)
      case CorrectedTimeParserPolicy =>
        CORRECTED_COMPATIBLE_FORMATS.contains(sparkFormat) ||
          CORRECTED_TIMESTAMP_FORMATS.contains(sparkFormat)
    }
  }

  private def isAscii(s: String): Boolean = s.forall(_ < 0x80)

  /**
   * Returns the first string before `rowLimit` that CORRECTED parsing rejected, that contains
   * a multi-byte character, and that `legacyParses` accepts.
   */
  private def firstNonAsciiLegacyParsable(
      input: ColumnVector,
      corrected: ColumnView,
      rowLimit: Int,
      legacyParses: String => Boolean): Option[String] = {
    if (corrected.getNullCount == input.getNullCount) {
      None
    } else {
      val candidates = withResource(input.getByteCount) { bytes =>
        withResource(input.getCharLengths) { chars =>
          withResource(bytes.notEqualTo(chars)) { nonAscii =>
            withResource(corrected.isNull) { failed =>
              nonAscii.and(failed)
            }
          }
        }
      }
      withResource(candidates) { _ =>
        if (!BoolUtils.isAnyValidTrue(candidates)) {
          None
        } else {
          val filtered = withResource(Scalar.fromInt(0)) { zero =>
            withResource(ColumnVector.sequence(zero, input.getRowCount.toInt)) { rows =>
              withResource(new Table(input, rows)) { _.filter(candidates) }
            }
          }
          withResource(filtered) { _ =>
            withResource(filtered.getColumn(0).copyToHost()) { strings =>
              withResource(filtered.getColumn(1).copyToHost()) { rowIndices =>
                (0 until filtered.getRowCount.toInt).iterator
                  .takeWhile(i => rowIndices.getInt(i) < rowLimit)
                  .map(i => strings.getJavaString(i))
                  .find(legacyParses)
              }
            }
          }
        }
      }
    }
  }

  /**
   * Parses a format certified for the fused JNI parser under CORRECTED or EXCEPTION.
   *
   * Under EXCEPTION, Spark probes its LEGACY SimpleDateFormat parser after CORRECTED parsing
   * fails and raises SparkUpgradeException if LEGACY succeeds. SimpleDateFormat accepts any
   * Unicode decimal digit, while the JNI probe reads only ASCII digits, so JNI never reports a
   * disagreement for a row with a multi-byte character. Rows that CORRECTED parsing rejected and
   * whose byte count differs from their character count are checked on the host with Spark's own
   * LEGACY formatter, in row order. JNI decides invalid UTF-8 without continuation bytes, which
   * decodes to U+FFFD on the host, a non-digit with JDK 9+ default locale data (#16433 covers
   * JDK 8).
   */
  private def parseWithFusedParser(
      input: ColumnVector,
      sparkFormat: String,
      failOnError: Boolean,
      exceptionPolicy: Boolean,
      zoneId: ZoneId): ColumnVector = {
    lazy val legacyFormatter = TimestampFormatter.getLegacyFormatter(sparkFormat, zoneId,
      TimestampFormatter.defaultLocale, LegacyDateFormats.SIMPLE_DATE_FORMAT)
    def legacyParses(s: String): Boolean =
      exceptionPolicy && !isAscii(s) && Try(legacyFormatter.parse(s)).isSuccess
    def upgradeError(s: String, cause: Throwable): Throwable =
      QueryExecutionErrors.failToParseDateTimeInNewParserError(s, cause)

    val parserPolicy = if (exceptionPolicy) {
      CastStrings.TIME_PARSER_POLICY_EXCEPTION
    } else {
      CastStrings.TIME_PARSER_POLICY_CORRECTED
    }
    val parsed = try {
      CastStrings.parseTimestampWithFormat(input, sparkFormat, parserPolicy, failOnError)
    } catch {
      case e: CastException if failOnError =>
        // The reported row is the first invalid row. JNI decides only rows without multi-byte
        // characters.
        if (e.isTimeParserPolicyDisagreement || legacyParses(e.getStringWithError)) {
          throw upgradeError(e.getStringWithError, e)
        }
        // CPU may throw DateTimeParseException, DateTimeException or ParseException.
        throw new IllegalArgumentException(
          "Exception occurred when parsing timestamp in ANSI mode", e)
      case e: CastException =>
        // Without ANSI, JNI reports the first disagreement among rows without multi-byte
        // characters. An earlier row with one may disagree first.
        val earlier = withResource(CastStrings.parseTimestampWithFormat(input, sparkFormat,
            CastStrings.TIME_PARSER_POLICY_CORRECTED, false)) { corrected =>
          firstNonAsciiLegacyParsable(input, corrected, e.getRowWithError, legacyParses)
        }
        throw upgradeError(earlier.getOrElse(e.getStringWithError), e)
    }
    if (exceptionPolicy && !failOnError) {
      closeOnExcept(parsed) { _ =>
        firstNonAsciiLegacyParsable(input, parsed, parsed.getRowCount.toInt, legacyParses)
          .foreach { s =>
            throw upgradeError(s, new DateTimeParseException(s"Text '$s' could not be parsed",
              s, 0))
          }
      }
    }
    parsed
  }

  def isTimestamp(col: ColumnVector, strfFormat: String) : ColumnVector = {
    // This is the incompatibleDateFormats case where we do not guarantee full
    // compatibility with Spark. However, we still reject inputs where the
    // date-time separator doesn't match the format: cuDF treats 'T' and space
    // as interchangeable, but Spark's DateTimeFormatter requires an exact match.
    // We also use cuDF isTimestamp to reject truly unparseable strings.
    //
    // Compatible fractional formats use JNI for Spark's fraction-width and separator
    // validation rather than the permissive cuDF parsing path.
    if (strfFormat.startsWith("%Y-%m-%d %H") || strfFormat.startsWith("%Y/%m/%d %H")) {
      // The 4 element-wise GPU kernels below (matchesRe, not, isTimestamp, and) add
      // negligible overhead compared to the downstream parseStringAsTimestamp which
      // performs full cuDF timestamp parsing. The regex is trivial (single fixed-position
      // character check) and withResource is just RAII for prompt GPU memory release.
      val tProg = new RegexProgram(raw"\A.{10}T", CaptureGroups.NON_CAPTURE)
      val noT = withResource(col.matchesRe(tProg)) { hasT =>
        hasT.not()
      }
      withResource(noT) { noT =>
        withResource(col.isTimestamp(strfFormat)) { cudfValid =>
          noT.and(cudfValid)
        }
      }
    } else {
      withResource(Scalar.fromBool(true)) { s =>
        ColumnVector.fromScalar(s, col.getRowCount.toInt)
      }
    }
  }

  def parseStringAsTimestamp(
      lhs: GpuColumnVector,
      sparkFormat: String,
      strfFormat: String,
      dtype: DType,
      failOnError: Boolean,
      exceptionPolicy: Boolean,
      zoneId: ZoneId): ColumnVector = {

    val timeParserPolicy = if (exceptionPolicy) {
      ExceptionTimeParserPolicy
    } else {
      CorrectedTimeParserPolicy
    }
    // `tsVector` will be closed in replaceSpecialDates
    val tsVector = if (!exceptionPolicy && CORRECTED_CHECKED_FORMATS.contains(sparkFormat)) {
      // Resolve local seconds in the session zone before checked microsecond arithmetic.
      // Numeric offsets in the input override that zone, matching Spark's formatter.
      closeOnExcept(CastStrings.parseTimestampWithFormatChecked(lhs.getBase, sparkFormat,
          zoneId)) { parsed =>
        if (failOnError && parsed.getNullCount > lhs.getBase.getNullCount) {
          // ANSI mode + a row that was non-null in input but failed to parse.
          // CPU may throw DateTimeParseException, DateTimeException or ParseException
          throw new IllegalArgumentException(
            "Exception occurred when parsing timestamp in ANSI mode")
        }
        parsed
      }
    } else if (isSimpleSparkFormat(sparkFormat, timeParserPolicy)) {
      // Fused kernel skips the regex+length+cuDF-asTimestamp chain.
      parseWithFusedParser(lhs.getBase, sparkFormat, failOnError, exceptionPolicy, zoneId)
    } else {
      // Fallback for incompatibleDateFormats: keep the legacy regex+cuDF chain.
      withResource(isTimestamp(lhs.getBase, strfFormat)) { isTs =>
        if(failOnError && !BoolUtils.isAllValidTrue(isTs)) {
          throw new IllegalArgumentException(
            "Exception occurred when parsing timestamp in ANSI mode")
        }
        withResource(Scalar.fromNull(dtype)) { nullValue =>
          withResource(lhs.getBase.asTimestamp(dtype, strfFormat)) { tsVec =>
            isTs.ifElse(tsVec, nullValue)
          }
        }
      }
    }

    // in addition to date/timestamp strings, we also need to check for special dates and null
    // values, since anything else is invalid and should throw an error or be converted to null
    // depending on the policy
    closeOnExcept(tsVector) { tsVector =>
      DateUtils.fetchSpecialDates(dtype) match {
        case specialDates if specialDates.nonEmpty =>
          // `tsVector` will be closed in replaceSpecialDates
          replaceSpecialDates(lhs.getBase, tsVector, specialDates)
        case _ =>
          tsVector
      }
    }
  }

  /**
   * Parse string to timestamp when timeParserPolicy is LEGACY. This was the default behavior
   * prior to Spark 3.0
   */
  def parseStringAsTimestampWithLegacyParserPolicy(
      lhs: GpuColumnVector,
      sparkFormat: String): ColumnVector = {
    if (!isSimpleSparkFormat(sparkFormat, LegacyTimeParserPolicy)) {
      throw new IllegalStateException(s"Unsupported format $sparkFormat")
    }
    CastStrings.parseTimestampWithFormat(lhs.getBase, sparkFormat, true)
  }

}

/**
 * A direct conversion of Spark's ToTimestamp class which converts time to UNIX timestamp by
 * first converting to microseconds and then dividing by the downScaleFactor
 */
abstract class GpuToTimestamp
  extends GpuBinaryExpressionArgsAnyScalar with TimeZoneAwareExpression with ExpectsInputTypes {

  import GpuToTimestamp._

  def downScaleFactor = DateUtils.ONE_SECOND_MICROSECONDS

  def sparkFormat: String
  def strfFormat: String

  override def inputTypes: Seq[AbstractDataType] =
    Seq(TypeCollection(StringType, DateType, TimestampType), StringType)

  override def dataType: DataType = LongType
  override def nullable: Boolean = true

  override lazy val resolved: Boolean = childrenResolved && checkInputDataTypes().isSuccess

  val timeParserPolicy = getTimeParserPolicy

  val failOnError: Boolean = SQLConf.get.ansiEnabled

  private def usesCheckedParser: Boolean = timeParserPolicy == CorrectedTimeParserPolicy &&
    CORRECTED_CHECKED_FORMATS.contains(sparkFormat)

  // Spark propagates arithmetic overflow even when ANSI is disabled or for try_to_timestamp.
  // EXCEPTION can raise SparkUpgradeException even when ANSI is disabled. Conditional
  // expressions must evaluate this only on the rows they select.
  override def hasSideEffects: Boolean = super.hasSideEffects || failOnError ||
    (left.dataType == StringType &&
      (usesCheckedParser || timeParserPolicy == ExceptionTimeParserPolicy))

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuScalar): ColumnVector = {
    val tmp = lhs.dataType match {
      case StringType =>
        // rhs is ignored we already parsed the format
        val res = if (timeParserPolicy == LegacyTimeParserPolicy) {
          parseStringAsTimestampWithLegacyParserPolicy(lhs, sparkFormat)
        } else {
          parseStringAsTimestamp(
            lhs,
            sparkFormat,
            strfFormat,
            DType.TIMESTAMP_MICROSECONDS,
            failOnError,
            timeParserPolicy == ExceptionTimeParserPolicy,
            zoneId)
        }
        if (GpuOverrides.isUTCTimezone(zoneId) || usesCheckedParser) {
          res
        } else {
          withResource(res) { _ =>
            GpuTimeZoneDB.fromTimestampToUtcTimestamp(res, zoneId)
          }
        }
      case _: DateType =>
        timeZoneId match {
          case Some(_) =>
            if (GpuOverrides.isUTCTimezone(zoneId)) {
              lhs.getBase.asTimestampMicroseconds()
            } else {
              withResource(lhs.getBase.asTimestampMicroseconds) { tsInMs =>
                GpuTimeZoneDB.fromTimestampToUtcTimestamp(tsInMs, zoneId)
              }
            }
          case None => lhs.getBase.asTimestampMicroseconds()
        }
      case _ =>
        // Consistent with Spark's behavior which ignores timeZone for other types like timestamp
        // and timestampNtp.
        lhs.getBase.asTimestampMicroseconds()
    }
    // Return Timestamp value if dataType it is expecting is of TimestampType
    if (dataType.equals(TimestampType)) {
      tmp
    } else {
      withResource(tmp) { tmp =>
        // The type we are returning is a long not an actual timestamp
        withResource(Scalar.fromInt(downScaleFactor)) { downScaleFactor =>
          withResource(tmp.asLongs()) { longMicroSecs =>
            longMicroSecs.div(downScaleFactor)
          }
        }
      }
    }
  }

  override def doColumnar(numRows: Int, lhs: GpuScalar, rhs: GpuScalar): ColumnVector = {
    withResource(GpuColumnVector.from(lhs, numRows)) { expandedLhs =>
      doColumnar(expandedLhs, rhs)
    }
  }
}

case class GpuUnixTimestamp(strTs: Expression,
    format: Expression,
    sparkFormat: String,
    strf: String,
    timeZoneId: Option[String] = None) extends GpuToTimestamp {
  override def strfFormat = strf

  override def withTimeZone(timeZoneId: String): TimeZoneAwareExpression = {
    copy(timeZoneId = Option(timeZoneId))
  }

  override def left: Expression = strTs
  override def right: Expression = format

}

case class GpuToUnixTimestamp(strTs: Expression,
    format: Expression,
    sparkFormat: String,
    strf: String,
    timeZoneId: Option[String] = None) extends GpuToTimestamp {
  override def strfFormat = strf

  override def withTimeZone(timeZoneId: String): TimeZoneAwareExpression = {
    copy(timeZoneId = Option(timeZoneId))
  }

  override def left: Expression = strTs
  override def right: Expression = format

}

case class GpuGetTimestamp(
    strTs: Expression,
    format: Expression,
    sparkFormat: String,
    strf: String,
    timeZoneId: Option[String] = None,
    override val failOnError: Boolean = SQLConf.get.ansiEnabled) extends GpuToTimestamp {

  override def strfFormat = strf
  override val downScaleFactor = 1
  override def dataType: DataType = TimestampType

  override def withTimeZone(timeZoneId: String): TimeZoneAwareExpression =
    copy(timeZoneId = Option(timeZoneId))

  override def left: Expression = strTs
  override def right: Expression = format
}

class FromUnixTimeMeta(a: FromUnixTime,
    override val conf: RapidsConf,
    val p: Option[RapidsMeta[_, _, _]],
    r: DataFromReplacementRule) extends UnixTimeExprMeta[FromUnixTime](a, conf, p, r) {

  private type FmtConverter = ColumnView => ColumnVector

  private var colConverter: Option[FmtConverter] = None

  override protected def allowLegacyFormattingOnlyFormats: Boolean = true

  /**
   * More supported formats by post conversions. The idea is
   *  1) Map the unsupported target format to a supported format as
   *     the intermediate format,
   *  2) Call into cuDF with this intermediate format,
   *  3) Run a post conversion to get the right output for the target format.
   *
   * NOTE: Need to remove the entry if the key format is supported by cuDF.
   */
  private val FORMATS_BY_CONVERSION: Map[String, (String, FmtConverter)] = Map(
    // spark format -> (intermediate format, converter)
    "yyyyMMdd" -> ((GpuToTimestamp.ISO_DATE_FORMAT,
      col => {
        withResource(Scalar.fromString("-")) { dashStr =>
          withResource(Scalar.fromString("")) { emptyStr =>
            col.stringReplace(dashStr, emptyStr)
          }
        }
      }
    ))
  )

  override def tagExprForGpu(): Unit = {
    extractStringLit(a.right) match {
      case Some(rightLit) =>
        sparkFormat = rightLit
        var inputFormat: Option[String] = None
        FORMATS_BY_CONVERSION.get(sparkFormat).foreach { case (tempFormat, converter) =>
            colConverter = Some(converter)
            inputFormat = Some(tempFormat)
        }
        strfFormat = DateUtils.tagAndGetCudfFormat(this, sparkFormat,
          a.left.dataType == DataTypes.StringType,
          inputFormat,
          allowLegacyFormattingOnlyFormats = allowLegacyFormattingOnlyFormats)
      case None =>
        willNotWorkOnGpu("format has to be a string literal")
    }
  }

  override def isTimeZoneSupported = true
  override def convertToGpu(lhs: Expression, rhs: Expression): GpuExpression = {
    // passing the already converted strf string for a little optimization
    GpuFromUnixTime(lhs, rhs, strfFormat, colConverter, a.timeZoneId)
  }
}

case class GpuFromUnixTime(
    sec: Expression,
    format: Expression,
    strfFormat: String,
    colConverter: Option[ColumnView => ColumnVector],
    timeZoneId: Option[String])
  extends GpuBinaryExpressionArgsAnyScalar
    with TimeZoneAwareExpression
    with ImplicitCastInputTypes {

  // To avoid duplicated "if...else" for each input batch
  private val convertFunc: ColumnVector => ColumnVector = {
    if (colConverter.isDefined) {
      col => withResource(col)(colConverter.get.apply)
    } else {
      identity[ColumnVector]
    }
  }

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuScalar): ColumnVector = {
    // we aren't using rhs as it was already converted in the GpuOverrides while creating the
    // expressions map and passed down here as strfFormat
    val ret = withResource(lhs.getBase.asTimestampSeconds) { secondCV =>
      if (GpuOverrides.isUTCTimezone(zoneId)) {
        // UTC time zone
        secondCV.asStrings(strfFormat)
      } else {
        // Non-UTC TZ
        withResource(GpuTimeZoneDB.fromUtcTimestampToTimestamp(secondCV, zoneId.normalized())) {
          shifted => shifted.asStrings(strfFormat)
        }
      }
    }
    convertFunc(ret)
  }

  override def doColumnar(numRows: Int, lhs: GpuScalar, rhs: GpuScalar): ColumnVector = {
    withResource(GpuColumnVector.from(lhs, numRows)) { expandedLhs =>
      doColumnar(expandedLhs, rhs)
    }
  }

  override def withTimeZone(timeZoneId: String): TimeZoneAwareExpression = {
    copy(timeZoneId = Option(timeZoneId))
  }

  override def inputTypes: Seq[AbstractDataType] = Seq(LongType, StringType)

  override def left: Expression = sec

  // we aren't using this "right" GpuExpression, as it was already converted in the GpuOverrides
  // while creating the expressions map and passed down here as strfFormat
  override def right: Expression = format

  override def dataType: DataType = StringType

  override lazy val resolved: Boolean = childrenResolved && checkInputDataTypes().isSuccess
}

abstract class ConvertUTCTimestampExprMetaBase[INPUT <: BinaryExpression](
    expr: INPUT,
    override val conf: RapidsConf,
    override val parent: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
  extends BinaryExprMeta[INPUT](expr, conf, parent, rule) {

  protected[this] var timezoneId: ZoneId = null

  override def tagExprForGpu(): Unit = {
    extractStringLit(expr.right) match {
      case None =>
        willNotWorkOnGpu("timezone input must be a literal string")
      case Some(timezoneShortID) =>
        if (timezoneShortID != null) {
          // check that this timezoneID is valid
          timezoneId = GpuTimeZoneDB.getZoneId(timezoneShortID)
        }
    }
  }
}

class FromUTCTimestampExprMeta(
    expr: FromUTCTimestamp,
    override val conf: RapidsConf,
    override val parent: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
  extends ConvertUTCTimestampExprMetaBase[FromUTCTimestamp](expr, conf, parent, rule) {

  override def convertToGpu(timestamp: Expression, timezone: Expression): GpuExpression =
    GpuFromUTCTimestamp(timestamp, timezone, timezoneId)
}

case class GpuFromUTCTimestamp(
    timestamp: Expression, timezone: Expression, zoneId: ZoneId)
  extends GpuBinaryExpressionArgsAnyScalar
      with ImplicitCastInputTypes
      with NullIntolerantShim {

  override def left: Expression = timestamp
  override def right: Expression = timezone
  override def inputTypes: Seq[AbstractDataType] = Seq(TimestampType, StringType)
  override def dataType: DataType = TimestampType

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuScalar): ColumnVector = {
    if (rhs.getBase.isValid) {
      if (GpuOverrides.isUTCTimezone(zoneId)) {
        // For UTC timezone, just a no-op bypassing GPU computation.
        lhs.getBase.incRefCount()
      } else {
        GpuTimeZoneDB.fromUtcTimestampToTimestamp(lhs.getBase, zoneId)
      }
    } else {
      // All-null output column.
      GpuColumnVector.columnVectorFromNull(lhs.getRowCount.toInt, dataType)
    }
  }

  override def doColumnar(numRows: Int, lhs: GpuScalar, rhs: GpuScalar): ColumnVector = {
    withResource(GpuColumnVector.from(lhs, numRows)) { lhsCol =>
      doColumnar(lhsCol, rhs)
    }
  }
}

class ToUTCTimestampExprMeta(
    expr: ToUTCTimestamp,
    override val conf: RapidsConf,
    override val parent: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
  extends ConvertUTCTimestampExprMetaBase[ToUTCTimestamp](expr, conf, parent, rule) {

  override def convertToGpu(timestamp: Expression, timezone: Expression): GpuExpression =
    GpuToUTCTimestamp(timestamp, timezone, timezoneId)
}

case class GpuToUTCTimestamp(
    timestamp: Expression, timezone: Expression, zoneId: ZoneId)
  extends GpuBinaryExpressionArgsAnyScalar
      with ImplicitCastInputTypes
      with NullIntolerantShim {

  override def left: Expression = timestamp
  override def right: Expression = timezone
  override def inputTypes: Seq[AbstractDataType] = Seq(TimestampType, StringType)
  override def dataType: DataType = TimestampType

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuScalar): ColumnVector = {
    if (rhs.getBase.isValid) {
      if (GpuOverrides.isUTCTimezone(zoneId)) {
        // For UTC timezone, just a no-op bypassing GPU computation.
        lhs.getBase.incRefCount()
      } else {
        GpuTimeZoneDB.fromTimestampToUtcTimestamp(lhs.getBase, zoneId)
      }
    } else {
      // All-null output column.
      GpuColumnVector.columnVectorFromNull(lhs.getRowCount.toInt, dataType)
    }
  }

  override def doColumnar(numRows: Int, lhs: GpuScalar, rhs: GpuScalar): ColumnVector = {
    withResource(GpuColumnVector.from(lhs, numRows)) { lhsCol =>
      doColumnar(lhsCol, rhs)
    }
  }
}

class MonthsBetweenExprMeta(expr: MonthsBetween,
                            override val conf: RapidsConf,
                            override val parent: Option[RapidsMeta[_, _, _]],
                            rule: DataFromReplacementRule)
  extends ExprMeta[MonthsBetween](expr, conf, parent, rule) {

  // See https://github.com/NVIDIA/spark-rapids/issues/11800
  override def isTimeZoneSupported = false

  override def convertToGpuImpl(): GpuExpression = {
    val gpuChildren = childExprs.map(_.convertToGpu())
    assert(gpuChildren.length == 3)
    GpuMonthsBetween(gpuChildren(0), gpuChildren(1), gpuChildren(2), expr.timeZoneId)
  }
}

object GpuMonthsBetween {
  val UTC = GpuOverrides.UTC_TIMEZONE_ID

  /**
   * Convert the given timestamp in UTC to a specific time zone and close the original input.
   * @param micros the timestamp in micros to convert
   * @param normalizedZoneId the time zone to convert it to. Note that this should have
   *                         already been normalized.
   * @return the converted timestamp.
   */
  private def convertToZoneAndClose(micros: GpuColumnVector,
                                    normalizedZoneId: ZoneId): ColumnVector = {
    withResource(micros) { _ =>
      if (normalizedZoneId.equals(UTC)) {
        micros.getBase.incRefCount()
      } else {
        GpuTimeZoneDB.fromUtcTimestampToTimestamp(micros.getBase, normalizedZoneId)
      }
    }
  }

  private def calcMonths(converted: ColumnVector): ColumnVector = {
    val yearInMonths = withResource(converted.year()) { year =>
      withResource(Scalar.fromInt(12)) { monthsPerYear =>
        year.mul(monthsPerYear)
      }
    }
    withResource(yearInMonths) { _ =>
      withResource(converted.month()) { month =>
        yearInMonths.add(month)
      }
    }
  }

  /**
   * When a timestamp is truncated to a month, calculate how many months are different
   * between the two timestamps.
   * @param converted1 the first timestamp (in the desired time zone)
   * @param converted2 the second timestamp (in the desired time zone)
   * @return the number of months different as a float64
   */
  private def calcMonthDiff(converted1: ColumnVector, converted2: ColumnVector): ColumnVector = {
    withResource(calcMonths(converted1)) { months1 =>
      withResource(calcMonths(converted2)) { months2 =>
        months1.sub(months2, DType.FLOAT64)
      }
    }
  }

  private def isLastDayOfTheMonth(converted: ColumnVector, day: ColumnVector): ColumnVector = {
    val lastDay = withResource(converted.lastDayOfMonth()) { ldm =>
      ldm.day()
    }
    withResource(lastDay) { _ =>
      lastDay.equalTo(day)
    }
  }

  private def calcSecondsInDay(converted: ColumnVector): ColumnVector = {
    // Find the number of seconds that are not counted for in a day

    // Rounding down to the current day, only works if you are in a time zone with no
    // transition rules. This is because if a transition happens in between the start
    // of the day and the timestamp we will be off. As such this will need to change to
    // support other time zones, and it will need to take the timezone into account when
    // calculating this.
    // https://github.com/NVIDIA/spark-rapids/issues/11800

    // find the micros over by finding the part that is not days
    val microsInDay = withResource(converted.dateTimeFloor(DateTimeRoundingFrequency.DAY)) { days =>
      // But we cannot subtract timestamps directly. They are both micros
      assert(days.getType == DType.TIMESTAMP_MICROSECONDS)
      assert(converted.getType == DType.TIMESTAMP_MICROSECONDS)
      withResource(days.bitCastTo(DType.INT64)) { longDays =>
        withResource(converted.bitCastTo(DType.INT64)) { longConverted =>
          longConverted.sub(longDays)
        }
      }
    }

    // Then convert that to seconds (java does not round so we can be simple about it)
    withResource(microsInDay) { _ =>
      withResource(Scalar.fromLong(DateTimeConstants.MICROS_PER_SECOND)) { mps =>
        microsInDay.div(mps, DType.INT64)
      }
    }
  }

  /**
   * In Spark if both dates have the same day of the month, or if both are
   * the end of the month then we ignore diffs for days and below, otherwise
   * we need to calculate that partial part of the month.
   *
   * @param converted1 the first timestamp (in the desired time zone)
   * @param converted2 the second timestamp (in the desired time zone)
   * @return a boolean column where true is return just the whole number months diff
   *         and false is return the diff with days/time taken into account.
   */
  private def calcJustMonth(converted1: ColumnVector,
                            converted2: ColumnVector): ColumnVector = {
    withResource(converted1.day()) { dayOfMonth1 =>
      withResource(converted2.day()) { dayOfMonth2 =>
        val bothLastDay = withResource(isLastDayOfTheMonth(converted1, dayOfMonth1)) { isLastDay1 =>
          withResource(isLastDayOfTheMonth(converted2, dayOfMonth2)) { isLastDay2 =>
            isLastDay1.and(isLastDay2)
          }
        }
        withResource(bothLastDay) { _ =>
          withResource(dayOfMonth1.equalTo(dayOfMonth2)) { sameDayOfMonth =>
            sameDayOfMonth.or(bothLastDay)
          }
        }
      }
    }
  }

  /**
   * Calculate the number of seconds that are different between the two timestamps
   * ignoring the year and the month. This is because calcMonthDiff will have
   * already calculated that part.
   *
   * @param converted1 the first timestamp (in the desired time zone)
   * @param converted2 the second timestamp (in the desired time zone)
   * @return an INT64 column containing the diff in seconds.
   */
  private def calcSecondsDiff(converted1: ColumnVector,
                              converted2: ColumnVector): ColumnVector = {
    // In theory, we could go directly to seconds in the month, but there
    // may be some overflow issues according to Spark. Also,
    // CUDF does not have a way to floor a timestamp to MONTHS, so it would
    // be a two-step process anyway.
    val daysDiffAsSeconds = withResource(converted1.day()) { day1 =>
      withResource(converted2.day()) { day2 =>
        withResource(day1.sub(day2)) { daysDiff =>
          withResource(Scalar.fromLong(DateTimeConstants.SECONDS_PER_DAY)) { secsPerDay =>
            daysDiff.mul(secsPerDay)
          }
        }
      }
    }
    withResource(daysDiffAsSeconds) { _ =>
      val secsInDayDiff = withResource(calcSecondsInDay(converted1)) { sid1 =>
        withResource(calcSecondsInDay(converted2)) { sid2 =>
          sid1.sub(sid2)
        }
      }
      withResource(secsInDayDiff) { _ =>
        daysDiffAsSeconds.add(secsInDayDiff)
      }
    }
  }
}

case class GpuMonthsBetween(ts1: Expression,
                            ts2: Expression,
                            roundOff: Expression,
                            timeZoneId: Option[String] = None) extends GpuExpression
  with ShimExpression with TimeZoneAwareExpression with ImplicitCastInputTypes
  with NullIntolerantShim {
  import GpuMonthsBetween._

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    val needsRoundOff = withResourceIfAllowed(roundOff.columnarEvalAny(batch)) {
      case s: GpuScalar if (s.isValid) => Some(s.getBase.getBoolean)
      case _: GpuScalar => None
      case other =>
        throw new IllegalArgumentException(s"Only literal roundoff values are supported $other")
    }
    if (needsRoundOff.isEmpty) {
      // Special case so we always return null for this.
      withResource(Scalar.fromNull(DType.FLOAT64)) { s =>
        closeOnExcept(ColumnVector.fromScalar(s, batch.numRows())) { result =>
          return GpuColumnVector.from(result, dataType)
        }
      }
    }

    val zoneId = timeZoneId.map(s => ZoneId.of(s).normalized()).getOrElse(UTC)
    val monthParts = withResource(convertToZoneAndClose(ts1.columnarEval(batch), zoneId)) {
      converted1 =>
      withResource(convertToZoneAndClose(ts2.columnarEval(batch), zoneId)) { converted2 =>
        val monthDiff = calcMonthDiff(converted1, converted2)
        closeOnExcept(monthDiff) { _ =>
          val justMonthDiff = calcJustMonth(converted1, converted2)
          closeOnExcept(justMonthDiff) { _ =>
            val partialMonth = withResource(calcSecondsDiff(converted1, converted2)) {
              secondsDiff =>
                withResource(Scalar.fromDouble(DAYS.toSeconds(31))) { secondsInMonth =>
                  secondsDiff.trueDiv(secondsInMonth)
                }
            }
            closeOnExcept(partialMonth) { _ =>
              Seq(monthDiff, justMonthDiff, partialMonth)
            }
          }
        }
      }
    }
    withResource(monthParts) { parts =>
      val monthDiff = parts(0)
      val justMonthDiff = parts(1)
      val partialMonth = parts(2)
      val diff = if (needsRoundOff.get) {
        withResource(Arithmetic.round(partialMonth, 8)) { roundedPartialMonth =>
          roundedPartialMonth.add(monthDiff)
        }
      } else {
        partialMonth.add(monthDiff)
      }
      withResource(diff) { _ =>
        GpuColumnVector.from(justMonthDiff.ifElse(monthDiff, diff), dataType)
      }
    }
  }

  override def withTimeZone(timeZoneId: String): TimeZoneAwareExpression =
    copy(timeZoneId = Option(timeZoneId))

  override def inputTypes: Seq[AbstractDataType] = Seq(TimestampType, TimestampType, BooleanType)

  override def dataType: DataType = DoubleType

  override def foldable: Boolean = children.forall(_.foldable)

  override def nullable: Boolean = children.exists(_.nullable)

  override def children: Seq[Expression] = Seq(ts1, ts2, roundOff)

  override def prettyName: String = "months_between"
}

trait GpuDateMathBase extends GpuBinaryExpression with ExpectsInputTypes {
  override def inputTypes: Seq[AbstractDataType] =
    Seq(DateType, TypeCollection(IntegerType, ShortType, ByteType))

  override def dataType: DataType = DateType

  def binaryOp: BinaryOp

  override lazy val resolved: Boolean = childrenResolved && checkInputDataTypes().isSuccess

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuColumnVector): ColumnVector = {
    withResource(lhs.getBase.castTo(DType.INT32)) { daysSinceEpoch =>
      withResource(daysSinceEpoch.binaryOp(binaryOp, rhs.getBase, daysSinceEpoch.getType)) {
        daysAsInts => daysAsInts.castTo(DType.TIMESTAMP_DAYS)
      }
    }
  }

  override def doColumnar(lhs: GpuScalar, rhs: GpuColumnVector): ColumnVector = {
    withResource(GpuScalar.from(lhs.getValue, IntegerType)) { daysAsInts =>
      withResource(daysAsInts.binaryOp(binaryOp, rhs.getBase, daysAsInts.getType)) { ints =>
        ints.castTo(DType.TIMESTAMP_DAYS)
      }
    }
  }

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuScalar): ColumnVector = {
    withResource(lhs.getBase.castTo(DType.INT32)) { daysSinceEpoch =>
      withResource(daysSinceEpoch.binaryOp(binaryOp, rhs.getBase, daysSinceEpoch.getType)) {
        daysAsInts => daysAsInts.castTo(DType.TIMESTAMP_DAYS)
      }
    }
  }

  override def doColumnar(numRows: Int, lhs: GpuScalar, rhs: GpuScalar): ColumnVector = {
    withResource(GpuColumnVector.from(lhs, numRows)) { expandedLhs =>
      doColumnar(expandedLhs, rhs)
    }
  }
}

case class GpuDateSub(startDate: Expression, days: Expression)
  extends GpuDateMathBase {

  override def left: Expression = startDate
  override def right: Expression = days

  override def prettyName: String = "date_sub"

  override def binaryOp: BinaryOp = BinaryOp.SUB
}

case class GpuDateAdd(startDate: Expression, days: Expression) extends GpuDateMathBase {

  override def left: Expression = startDate
  override def right: Expression = days

  override def prettyName: String = "date_add"

  override def binaryOp: BinaryOp = BinaryOp.ADD
}

case class GpuLastDay(startDate: Expression)
    extends GpuUnaryExpression with ImplicitCastInputTypes {
  override def child: Expression = startDate

  override def inputTypes: Seq[AbstractDataType] = Seq(DateType)

  override def dataType: DataType = DateType

  override def prettyName: String = "last_day"

  override protected def doColumnar(input: GpuColumnVector): ColumnVector =
    input.getBase.lastDayOfMonth()
}

abstract class GpuTruncDateTime(fmtStr: Option[String]) extends GpuBinaryExpression
  with ImplicitCastInputTypes with Serializable {
  override def nullable: Boolean = true

  protected def truncate(datetimeCol: GpuColumnVector, fmtCol: GpuColumnVector): ColumnVector = {
    DateTimeUtils.truncate(datetimeCol.getBase, fmtCol.getBase)
  }

  protected def truncate(datetimeVal: GpuScalar, fmtCol: GpuColumnVector): ColumnVector = {
    withResource(ColumnVector.fromScalar(datetimeVal.getBase, 1)) { datetimeCol =>
      DateTimeUtils.truncate(datetimeCol, fmtCol.getBase)
    }
  }

  protected def truncate(datetimeCol: GpuColumnVector, fmtVal: GpuScalar): ColumnVector = {
    fmtStr match {
      case Some(fmt) => DateTimeUtils.truncate(datetimeCol.getBase, fmt)
      case None =>
        GpuColumnVector.columnVectorFromNull(datetimeCol.getRowCount.toInt, dataType)
    }
  }

  protected def truncate(numRows: Int, datetimeVal: GpuScalar, fmtVal: GpuScalar): ColumnVector = {
    fmtStr match {
      case Some(fmt) =>
        withResource(ColumnVector.fromScalar(datetimeVal.getBase, 1)) { datetimeCol =>
          val truncated = DateTimeUtils.truncate(datetimeCol, fmt)
          if (numRows == 1) {
            truncated
          } else {
            withResource(truncated) { _ =>
              withResource(truncated.getScalarElement(0)) { truncatedScalar =>
                ColumnVector.fromScalar(truncatedScalar, numRows)
              }
            }
          }
        }
      case None => GpuColumnVector.columnVectorFromNull(numRows, dataType)
    }
  }
}

case class GpuTruncDate(date: Expression, fmt: Expression, fmtStr: Option[String])
  extends GpuTruncDateTime(fmtStr) {
  override def left: Expression = date

  override def right: Expression = fmt

  override def inputTypes: Seq[AbstractDataType] = Seq(DateType, StringType)

  override def dataType: DataType = DateType

  override def prettyName: String = "trunc"

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuColumnVector): ColumnVector = {
    truncate(lhs, rhs)
  }

  override def doColumnar(lhs: GpuScalar, rhs: GpuColumnVector): ColumnVector = {
    truncate(lhs, rhs)
  }

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuScalar): ColumnVector = {
    truncate(lhs, rhs)
  }

  override def doColumnar(numRows: Int, lhs: GpuScalar, rhs: GpuScalar): ColumnVector = {
    truncate(numRows, lhs, rhs)
  }
}

case class GpuTruncTimestamp(fmt: Expression, timestamp: Expression, timeZoneId: Option[String],
                             fmtStr: Option[String])
  extends GpuTruncDateTime(fmtStr) with TimeZoneAwareExpression {

  override def withTimeZone(timeZoneId: String): TimeZoneAwareExpression = {
    copy(timeZoneId = Option(timeZoneId))
  }

  override def left: Expression = fmt

  override def right: Expression = timestamp

  override def inputTypes: Seq[AbstractDataType] = Seq(StringType, TimestampType)

  override def dataType: DataType = TimestampType

  override def prettyName: String = "date_trunc"

  override protected def truncate(datetimeCol: GpuColumnVector, fmtCol: GpuColumnVector)
      : ColumnVector = {
    closeOnExcept(DateTimeUtils.truncate(datetimeCol.getBase, fmtCol.getBase)) { truncated =>
      TruncTimestampShims.checkOverflow(datetimeCol.getBase, truncated)
      truncated
    }
  }

  override protected def truncate(datetimeVal: GpuScalar, fmtCol: GpuColumnVector): ColumnVector = {
    // Keep the one-row scalar broadcast into JNI truncate, and compare the multi-row result
    // against the scalar via TruncTimestampShims.checkOverflow(Scalar, ColumnVector).
    withResource(ColumnVector.fromScalar(datetimeVal.getBase, 1)) { datetimeCol =>
      closeOnExcept(DateTimeUtils.truncate(datetimeCol, fmtCol.getBase)) { truncated =>
        TruncTimestampShims.checkOverflow(datetimeVal.getBase, truncated)
        truncated
      }
    }
  }

  override protected def truncate(datetimeCol: GpuColumnVector, fmtVal: GpuScalar): ColumnVector = {
    fmtStr match {
      case Some(fmt) =>
        closeOnExcept(DateTimeUtils.truncate(datetimeCol.getBase, fmt)) { truncated =>
          TruncTimestampShims.checkOverflow(datetimeCol.getBase, truncated)
          truncated
        }
      case None =>
        GpuColumnVector.columnVectorFromNull(datetimeCol.getRowCount.toInt, dataType)
    }
  }

  override protected def truncate(numRows: Int, datetimeVal: GpuScalar, fmtVal: GpuScalar)
      : ColumnVector = {
    fmtStr match {
      case Some(fmt) =>
        withResource(ColumnVector.fromScalar(datetimeVal.getBase, 1)) { datetimeCol =>
          closeOnExcept(DateTimeUtils.truncate(datetimeCol, fmt)) { truncated =>
            TruncTimestampShims.checkOverflow(datetimeVal.getBase, truncated)
            if (numRows == 1) {
              truncated
            } else {
              withResource(truncated) { _ =>
                withResource(truncated.getScalarElement(0)) { truncatedScalar =>
                  ColumnVector.fromScalar(truncatedScalar, numRows)
                }
              }
            }
          }
        }
      case None => GpuColumnVector.columnVectorFromNull(numRows, dataType)
    }
  }

  // Since the input order of this class is opposite compared to the `GpuTruncDate` class,
  // we need to switch `lhs` and `rhs` in the `doColumnar` methods below.

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuColumnVector): ColumnVector = {
    truncate(rhs, lhs)
  }

  override def doColumnar(lhs: GpuScalar, rhs: GpuColumnVector): ColumnVector = {
    truncate(rhs, lhs)
  }

  override def doColumnar(lhs: GpuColumnVector, rhs: GpuScalar): ColumnVector = {
    truncate(rhs, lhs)
  }

  override def doColumnar(numRows: Int, lhs: GpuScalar, rhs: GpuScalar): ColumnVector = {
    truncate(numRows, rhs, lhs)
  }
}

class TruncDateExprMeta(expr: TruncDate,
                        override val conf: RapidsConf,
                        override val parent: Option[RapidsMeta[_, _, _]],
                        rule: DataFromReplacementRule)
  extends BinaryExprMeta[TruncDate](expr, conf, parent, rule) {

  // Store the format string as we need to process it on the CPU later on.
  private val fmtStr = extractStringLit(expr.format)

  override def convertToGpu(date: Expression, format: Expression): GpuExpression = {
    GpuTruncDate(date, format, fmtStr)
  }
}

class TruncTimestampExprMeta(expr: TruncTimestamp,
                             override val conf: RapidsConf,
                             override val parent: Option[RapidsMeta[_, _, _]],
                             rule: DataFromReplacementRule)
  extends BinaryExprMeta[TruncTimestamp](expr, conf, parent, rule) {

  // Store the format string as we need to process it on the CPU later on.
  private val fmtStr = extractStringLit(expr.format)

  override def convertToGpu(format: Expression, timestamp: Expression): GpuExpression = {
    GpuTruncTimestamp(format, timestamp, expr.timeZoneId, fmtStr)
  }
}
