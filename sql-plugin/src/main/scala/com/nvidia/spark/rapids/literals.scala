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

package com.nvidia.spark.rapids

import java.lang.{Boolean => JBoolean, Byte => JByte, Double => JDouble, Float => JFloat, Long => JLong, Short => JShort}
import java.lang.ref.WeakReference
import java.math.BigInteger
import java.time.{LocalDate, OffsetDateTime}
import java.util
import java.util.{List => JList, Objects}
import java.util.concurrent.{CountDownLatch, ExecutorService, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicLong}

import scala.collection.JavaConverters._
import scala.reflect.runtime.universe.TypeTag
import scala.util.control.NonFatal

import ai.rapids.cudf.{ColumnVector, Cuda, DType, HostColumnVector, Scalar}
import ai.rapids.cudf.ast
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits.AutoCloseableProducingArray
import com.nvidia.spark.rapids.shims.{GpuTypeShims, SparkShimImpl}
import org.apache.commons.codec.binary.{Hex => ApacheHex}
import org.json4s.JsonAST.{JField, JNull, JString}

import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Literal, UnsafeArrayData}
import org.apache.spark.sql.catalyst.util.{ArrayData, DateTimeUtils, MapData, TimestampFormatter}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.unsafe.types.UTF8String



/**
 * Per-thread LRU cache for fixed-width GPU scalars. Even on legacy streams, cuDF scalar reads
 * mutate a host bounce buffer (cudf#26404).
 *
 * Lock order: `GpuScalarCache` monitor before any `Lru` monitor. Never acquire `GpuScalarCache`
 * while holding an `Lru` monitor, and never nest two `Lru` monitors. Scalar allocation (`create`),
 * CUDA device synchronization, and native `close` calls must remain outside `Lru` monitors, and
 * scalar allocation must remain outside `GpuScalarCache` so RMM OOM retries can proceed.
 */
private[rapids] object GpuScalarCache extends Logging {
  private case class Key(device: Int, dataType: DataType, bits: Any)
  private val defaultSelect: Int => Unit = device =>
    if (Cuda.getDevice != device) Cuda.setDevice(device)
  @volatile private var generation = 0L
  private val reapEpoch = new AtomicLong()
  private[rapids] def reapCount: Long = reapEpoch.get()
  private[rapids] def hasPendingReap: Boolean = pending.get() > 0
  private class Lru(owner: Thread, reap: Long = 0L)
      extends util.LinkedHashMap[Key, Scalar](16, 0.75f, true) {
    private val ownerRef = if (owner == null) null else new WeakReference(owner)
    val isDisabled: Boolean = owner == null
    val epoch: Long = generation
    private var cooldown = 1024
    def isDead: Boolean = {
      val t = if (ownerRef == null) null else ownerRef.get()
      t == null || !t.isAlive
    }
    def isStale: Boolean = epoch != generation || (isDisabled && {
      val stale = reap != reapEpoch.get() || cooldown <= 0
      if (!stale) cooldown -= 1
      stale
    })
    def detach(): List[(Key, Scalar)] = synchronized {
      val retained = this.asScala.toList
      clear()
      retained
    }
  }
  private val local = new ThreadLocal[Lru]
  private val pending = new AtomicInteger()
  private val reaper: ExecutorService =
    TrampolineUtil.newDaemonSingleThreadExecutor("GpuScalarCache")
  private val defaultDrainTimeoutMs = 30000L
  private var drainTimeoutMs = defaultDrainTimeoutMs
  private var pendingDrain: CountDownLatch = _
  private var caches = List.empty[Lru]
  private var selectDevice: Int => Unit = defaultSelect
  private var maxOwners = 64
  @volatile private var capacity = 0

  def initialize(
      maxEntries: Int,
      select: Int => Unit = defaultSelect,
      owners: Int = 64,
      timeoutMs: Long = -1L): Unit = synchronized {
    val nextTimeoutMs = if (timeoutMs < 0) defaultDrainTimeoutMs else timeoutMs
    if (capacity > 0 || caches.nonEmpty || pending.get() > 0 || pendingDrain != null) {
      shutdown(timeoutMs = if (timeoutMs < 0) drainTimeoutMs else timeoutMs)
    }
    generation += 1
    selectDevice = select
    maxOwners = owners
    drainTimeoutMs = nextTimeoutMs
    capacity = maxEntries
  }

  private def release(expired: List[Lru], select: Int => Unit): Unit = {
    expired.flatMap(_.detach()).groupBy(_._1.device).foreach { case (device, retained) =>
      try {
        withResource(retained.map(_._2)) { _ =>
          select(device)
          Cuda.deviceSynchronize()
        }
      } catch {
        case NonFatal(e) => logWarning(s"Failed to drain scalars on device $device", e)
      }
    }
  }

  private def awaitReaper(timeoutMs: Long): Unit = {
    val done = if (pendingDrain != null) pendingDrain else {
      val latch = new CountDownLatch(1)
      reaper.execute(() => latch.countDown())
      pendingDrain = latch
      latch
    }
    val waitMs = math.max(0L, timeoutMs)
    val deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(waitMs)
    var interrupted = false
    var finished = done.getCount == 0
    try {
      while (!finished && System.nanoTime() - deadline < 0) {
        try {
          finished = done.await(math.max(1L, deadline - System.nanoTime()), TimeUnit.NANOSECONDS)
        } catch {
          case _: InterruptedException =>
            interrupted = true
            finished = done.getCount == 0
        }
      }
      if (!finished) finished = done.getCount == 0
      if (finished) {
        pendingDrain = null
      } else {
        drainTimeoutMs = waitMs
        throw new IllegalStateException(
          s"Timed out after ${waitMs}ms waiting for GpuScalarCache reaper to drain")
      }
    } finally if (interrupted) Thread.currentThread().interrupt()
  }

  def shutdown(
      select: Int => Unit = defaultSelect,
      timeoutMs: Long = drainTimeoutMs): Unit = synchronized {
    capacity = 0
    generation += 1
    val retained = caches
    caches = Nil
    release(retained, select)
    // Registration enqueues under this monitor. Await the FIFO tail even if interrupted.
    if (pending.get() > 0 || pendingDrain != null) awaitReaper(timeoutMs)
    selectDevice = defaultSelect
    maxOwners = 64
    drainTimeoutMs = defaultDrainTimeoutMs
  }

  private def register(): Lru = synchronized {
    val observedReap = reapEpoch.get()
    val (dead, live) = caches.partition(_.isDead)
    if (dead.nonEmpty) {
      val select = selectDevice
      pendingDrain = null
      pending.addAndGet(dead.size)
      reaper.execute(() => {
        try release(dead, select) finally {
          pending.addAndGet(-dead.size)
          reapEpoch.incrementAndGet()
        }
      })
      caches = live
    }
    val entries = if (capacity <= 0 || live.size + pending.get() >= maxOwners) {
      new Lru(null, observedReap)
    } else {
      caches = new Lru(Thread.currentThread()) :: live
      caches.head
    }
    local.set(entries)
    entries
  }

  def get(t: DataType, bits: Any)(create: => Scalar): Scalar = {
    if (capacity <= 0) create else {
      val current = local.get()
      val entries = if (current == null || current.isStale) register() else current
      if (entries.isDisabled) create else {
        val key = Key(Cuda.getDevice, t, bits)
        val hit = entries.synchronized { Option(entries.get(key)).map(_.incRefCount()) }
        hit.getOrElse {
          // RMM may block or request a retry. Never allocate under the cache lock.
          withResource(create) { fresh =>
            var evicted: Scalar = null
            val result = entries.synchronized {
              if (entries.epoch != generation) fresh.incRefCount() else {
                Option(entries.get(key)).getOrElse {
                  closeOnExcept(fresh.incRefCount())(entries.put(key, _))
                  if (entries.size() > capacity) {
                    val oldest = entries.values().iterator()
                    evicted = oldest.next()
                    oldest.remove()
                  }
                  fresh
                }.incRefCount()
              }
            }
            closeOnExcept(result)(borrowed => withResource(evicted)(_ => borrowed))
          }
        }
      }
    }
  }
}

object GpuScalar extends Logging {

  // TODO Support interpreting the value to a Spark DataType
  def extract(v: Scalar): Any = {
    if (v != null && v.isValid) {
      logDebug(s"Extracting data from the Scalar $v.")
      v.getType match {
        case DType.BOOL8 => v.getBoolean
        case DType.FLOAT32 => v.getFloat
        case DType.FLOAT64 => v.getDouble
        case DType.INT8 => v.getByte
        case DType.INT16 => v.getShort
        case DType.INT32 | DType.UINT32 => v.getInt
        case DType.INT64 | DType.UINT64 => v.getLong
        case DType.TIMESTAMP_DAYS => v.getInt
        case DType.TIMESTAMP_MICROSECONDS => v.getLong
        case DType.STRING => UTF8String.fromBytes(v.getUTF8)
        case dt: DType if dt.isDecimalType => Decimal(v.getBigDecimal)
        // Extracting data for a list scalar is not supported, until there is a requirement
        // from expression computations on host side.
        // For now, it is only used to expand to a list column vector.
        case t => throw new UnsupportedOperationException(s"Extracting data from a cudf Scalar" +
          s" is not supported for type $t.")
      }
    } else {
      null
    }
  }

  /**
   * Resolves a cudf `HostColumnVector.DataType` from a Spark `DataType`.
   * The returned type will be used by the `ColumnVector.fromXXX` family.
   */
  private[rapids] def resolveElementType(dt: DataType,
      nullable: Boolean = true): HostColumnVector.DataType = {
    GpuColumnVector.convertFrom(dt, nullable)
  }

  /*
   * The "convertXXXTo" functions are used to convert the data from Catalyst type
   * to the Java type required by the `ColumnVector.fromXXX` family.
   *
   * The data received from the CPU `Literal` has been converted to Catalyst type already.
   * The mapping from DataType to Catalyst data type can be found in the function
   * 'validateLiteralValue' in Spark.
   */

  /** Normalizes a non-null `dec` to `dt`'s precision and scale without mutating `dec`. */
  private[rapids] def normalizeDecimal(dec: Decimal, dt: DecimalType): Decimal = {
    if (dec.scale > dt.scale) {
      throw new IllegalArgumentException(s"Unexpected decimals rounding.")
    }
    if (dec.precision == dt.precision && dec.scale == dt.scale) {
      dec
    } else {
      val copy = dec.clone()
      if (!copy.changePrecision(dt.precision, dt.scale)) {
        throw new IllegalArgumentException(s"Cannot change precision to $dt for decimal: $dec")
      }
      copy
    }
  }

  /** Converts a decimal, `dec` should not be null. */
  private def convertDecimalTo(dec: Decimal, dt: DecimalType): Any = {
    val normalized = normalizeDecimal(dec, dt)
    if (DecimalType.is32BitDecimalType(dt)) {
      normalized.toUnscaledLong.toInt
    } else if (DecimalType.is64BitDecimalType(dt)) {
      normalized.toUnscaledLong
    } else {
      normalized.toBigDecimal.bigDecimal.unscaledValue()
    }
  }

  private[this] def getArrayData(data: ArrayData, eType: DataType): Array[_ >: AnyRef] = {
    data match {
      case udata: UnsafeArrayData =>
        udata.toObjectArray(eType)
      case adata: ArrayData =>
        adata.array
    }
  }

  /** Converts an element for nested lists */
  private def convertElementTo(element: Any, elementType: DataType): Any = elementType match {
    case _ if element == null => null
    case StringType => element.asInstanceOf[UTF8String].getBytes
    case dt: DecimalType => convertDecimalTo(element.asInstanceOf[Decimal], dt) match {
      case element: Int => element
      case element: Long => element
      case element: BigInteger => element
    }
    case ArrayType(eType, _) =>
      val data = getArrayData(element.asInstanceOf[ArrayData], eType)
      data.map(convertElementTo(_, eType)).toList.asJava
    case StructType(fields) =>
      val data = element.asInstanceOf[InternalRow]
      val row = fields.zipWithIndex.map { case (f, id) =>
        convertElementTo(data.get(id, f.dataType), f.dataType)
      }
      new HostColumnVector.StructData(row.asInstanceOf[Array[Object]]: _*)
    case MapType(keyType, valueType, _) =>
      val data = element.asInstanceOf[MapData]
      val keyData = getArrayData(data.keyArray(), keyType)
      val valueData = getArrayData(data.valueArray(), valueType)
      val keys = keyData.map(convertElementTo(_, keyType)).toList
      val values = valueData.map(convertElementTo(_, valueType)).toList
      keys.zip(values).map {
        case (k, v) => new HostColumnVector.StructData(
          k.asInstanceOf[Object],
          v.asInstanceOf[Object])
      }.asJava
    case BinaryType =>
      element.asInstanceOf[Array[Byte]].toList.asJava
    case _ => element
  }

  /**
   * Creates a cudf ColumnVector from the literal values in `seq`.
   *
   * @param seq the sequence of the literal values.
   * @param elementType the data type of each value in the `seq`
   * @return a cudf ColumnVector, its length is equal to the size of the `seq`.
   */
  def columnVectorFromLiterals(seq: Seq[Any], elementType: DataType): ColumnVector = {
    elementType match {
      // Uses the boxed version for primitive types to keep the nulls.
      case ByteType => ColumnVector.fromBoxedBytes(seq.asInstanceOf[Seq[JByte]]: _*)
      case LongType => ColumnVector.fromBoxedLongs(seq.asInstanceOf[Seq[JLong]]: _*)
      case ShortType => ColumnVector.fromBoxedShorts(seq.asInstanceOf[Seq[JShort]]: _*)
      case FloatType => ColumnVector.fromBoxedFloats(seq.asInstanceOf[Seq[JFloat]]: _*)
      case DoubleType => ColumnVector.fromBoxedDoubles(seq.asInstanceOf[Seq[JDouble]]: _*)
      case IntegerType => ColumnVector.fromBoxedInts(seq.asInstanceOf[Seq[Integer]]: _*)
      case BooleanType => ColumnVector.fromBoxedBooleans(seq.asInstanceOf[Seq[JBoolean]]: _*)
      case DateType => ColumnVector.timestampDaysFromBoxedInts(seq.asInstanceOf[Seq[Integer]]: _*)
      case TimestampType =>
        ColumnVector.timestampMicroSecondsFromBoxedLongs(seq.asInstanceOf[Seq[JLong]]: _*)
      case StringType =>
        ColumnVector.fromUTF8Strings(seq.asInstanceOf[Seq[UTF8String]].map {
          case null => null
          case us => us.getBytes
        }: _*)
      case dt: DecimalType =>
        val decs = seq.asInstanceOf[Seq[Decimal]]
        if (DecimalType.is32BitDecimalType(dt)) {
          val rows = decs.map {
            case null => null
            case d => convertDecimalTo(d, dt)
          }
          ColumnVector.decimalFromBoxedInts(-dt.scale,
            rows.asInstanceOf[Seq[java.lang.Integer]]: _*)
        } else if (DecimalType.is64BitDecimalType(dt)){
          val rows = decs.map {
            case null => null
            case d => convertDecimalTo(d, dt)
          }
          ColumnVector.decimalFromBoxedLongs(-dt.scale, rows.asInstanceOf[Seq[java.lang.Long]]: _*)
        }  else {
          val rows = decs.map {
            case null => null
            case d => convertDecimalTo(d, dt)
          }
          ColumnVector.decimalFromBigInt(-dt.scale, rows.asInstanceOf[Seq[BigInteger]]: _*)
        }
      case ArrayType(_, _) =>
        val colType = resolveElementType(elementType)
        val rows = seq.map(convertElementTo(_, elementType))
        ColumnVector.fromLists(colType, rows.asInstanceOf[Seq[JList[_]]]: _*)
      case StructType(_) =>
        val colType = resolveElementType(elementType)
        val rows = seq.map(convertElementTo(_, elementType))
        ColumnVector.fromStructs(colType, rows.asInstanceOf[Seq[HostColumnVector.StructData]]: _*)
      case MapType(_, _, _) =>
        val colType = resolveElementType(elementType)
        val rows = seq.map(convertElementTo(_, elementType))
        ColumnVector.fromLists(colType, rows.asInstanceOf[Seq[JList[_]]]: _*)
      case BinaryType =>
        val colType = GpuColumnVector.convertFrom(elementType, true)
        val rows = seq.map(convertElementTo(_, elementType))
        ColumnVector.fromLists(colType, rows.asInstanceOf[Seq[JList[_]]]: _*)
      case NullType =>
        GpuColumnVector.columnVectorFromNull(seq.size, NullType)
      case u =>
        throw new IllegalArgumentException(s"Unsupported element type ($u) to create a" +
          s" ColumnVector.")
    }
  }

  /**
   * Creates a cudf Scalar from a 'Any' according to the DataType.
   *
   * Many expressions (e.g. nodes handling strings and predictions) require a cudf Scalar
   * created from a literal value to run their computations. We do not want to go through
   * the GpuLiteral or the GpuScalar to get one.
   *
   * @param v the Scala value
   * @param t the data type of the scalar
   * @return a cudf Scalar. It should be closed to avoid memory leak.
   */
  def from(v: Any, t: DataType): Scalar = (t, v) match {
    // Only key accepted inputs. Numeric equality must not turn an invalid cast into a hit.
    case (LongType, _: Long | _: Int | _: Short | _: Byte) |
         (IntegerType, _: Int | _: Short | _: Byte) | (ShortType, _: Short | _: Byte) |
         (ByteType, _: Byte) | (BooleanType, _: Boolean) |
         (TimestampType, _: Long | _: OffsetDateTime) | (DateType, _: Int | _: LocalDate) =>
      GpuScalarCache.get(t, v)(create(v, t))
    case (DoubleType, d: Double) => doubleScalar(d)
    case (DoubleType, f: Float) => doubleScalar(f.toDouble)
    case (FloatType, f: Float) => GpuScalarCache.get(t, JFloat.floatToRawIntBits(f))(create(v, t))
    case _ => create(v, t)
  }

  private def doubleScalar(d: Double): Scalar =
    GpuScalarCache.get(DoubleType, JDouble.doubleToRawLongBits(d))(Scalar.fromDouble(d))

  private def create(v: Any, t: DataType): Scalar = t match {
    case nullType if v == null => nullType match {
      // Typed nulls are required for null-column materialization. Non-null Variant literals are
      // not registered for GPU execution and require Spark-4-specific VariantVal conversion.
      case variantType if GpuColumnVector.isVariantType(variantType) =>
        Scalar.structFromNull(GpuColumnVector.variantHostChildren(): _*)
      case ArrayType(elementType, _) =>
        Scalar.listFromNull(resolveElementType(elementType))
      case StructType(fields) =>
        Scalar.structFromNull(
          fields.map(f => resolveElementType(f.dataType)): _*)
      case MapType(keyType, valueType, _) =>
        Scalar.listFromNull(
          resolveElementType(StructType(
            Seq(StructField("key", keyType), StructField("value", valueType)))))
      case BinaryType =>
        Scalar.listFromNull(
          new HostColumnVector.BasicType(false, DType.UINT8))
      case _ => Scalar.fromNull(GpuColumnVector.getNonNestedRapidsType(nullType))
    }
    case decType: DecimalType =>
      val dec = v match {
        case de: Decimal => de
        case vb: Byte => Decimal(vb)
        case vs: Short => Decimal(vs)
        case vi: Int => Decimal(vi)
        case vl: Long => Decimal(vl)
        case vd: Double => Decimal(vd)
        case vs: String => Decimal(vs)
        case bd: BigDecimal => Decimal(bd)
        case jbd: java.math.BigDecimal => Decimal(jbd)
        case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
          s" for DecimalType, expecting Decimal, Int, Long, Double, String, BigDecimal, or " +
          s" java.math.BigDecimal")
      }
      convertDecimalTo(dec, decType) match {
        case n: Int => GpuScalarCache.get(t, n)(Scalar.fromDecimal(-decType.scale, n))
        case n: Long => GpuScalarCache.get(t, n)(Scalar.fromDecimal(-decType.scale, n))
        case n: BigInteger => GpuScalarCache.get(t, n)(Scalar.fromDecimal(-decType.scale, n))
        case _ => throw new IllegalArgumentException(s"Expecting Long, Int or BigInteger")
      }
    case LongType => v match {
      case l: Long => Scalar.fromLong(l)
      case i: Int => Scalar.fromLong(i.toLong)
      case s: Short => Scalar.fromLong(s.toLong)
      case b: Byte => Scalar.fromLong(b.toLong)
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
        s" for LongType, expecting Long, or Int.")
    }
    case DoubleType => v match {
        case d: Double => Scalar.fromDouble(d)
        case f: Float => Scalar.fromDouble(f.toDouble)
        case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
          s" for DoubleType, expecting Double or Float.")
    }
    case TimestampType => v match {
      // Usually the timestamp will be used by the `add/sub` operators for date/time related
      // calculations. But cuDF native does not support these for timestamp type, needing to
      // cast to long type.
      case l: Long => Scalar.timestampFromLong(DType.TIMESTAMP_MICROSECONDS, l)
      case t: OffsetDateTime =>
        val instant = t.toInstant
        val micros = instant.getEpochSecond * 1000000L + instant.getNano / 1000L
        Scalar.timestampFromLong(DType.TIMESTAMP_MICROSECONDS, micros)
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
        s" for TimestampType, expecting Long or OffsetDateTime")
    }
    case IntegerType => v match {
      case i: Int =>  Scalar.fromInt(i)
      case s: Short =>  Scalar.fromInt(s.toInt)
      case b: Byte =>  Scalar.fromInt(b.toInt)
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
        s" for IntegerType, expecting Int.")
    }
    case DateType => v match {
      // Usually the days will be used by the `add/sub` operators for date/time related
      // calculations. But cuDF native does not support these for timestamp days type, needing
      // to cast to int type.
      case i: Int =>  Scalar.timestampDaysFromInt(i)
      case t: LocalDate => Scalar.timestampDaysFromInt(t.toEpochDay.toInt)
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
        s" for DateType, expecting Int or LocalDate")
    }
    case FloatType => v match {
      case f: Float => Scalar.fromFloat(f)
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
        s" for FloatType, expecting Float.")
    }
    case ShortType => v match {
      case s: Short => Scalar.fromShort(s)
      case b: Byte => Scalar.fromShort(b.toShort)
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
        s" for ShortType, expecting Short.")
    }
    case ByteType => v match {
      case b: Byte => Scalar.fromByte(b)
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
        s" for ByteType, expecting Byte.")
    }
    case BooleanType => v match {
      case b: Boolean => Scalar.fromBool(b)
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
        s" for BooleanType, expecting Boolean.")
    }
    case StringType => v match {
      case s: String => Scalar.fromString(s)
      case us: UTF8String => Scalar.fromUTF8String(us.getBytes)
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
        s" for StringType, expecting String or UTF8String.")
    }
    case ArrayType(elementType, _) => v match {
      case array: ArrayData =>
        val data = getArrayData(array, elementType)
        withResource(columnVectorFromLiterals(data, elementType)) { list =>
          Scalar.listFromColumnView(list)
        }
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
        s" for ArrayType, expecting ArrayData")
    }
    case StructType(fields) => v match {
      case row: InternalRow =>
        val cvs = fields.zipWithIndex.safeMap {
          case (f, i) =>
            val dt = f.dataType
            columnVectorFromLiterals(Seq(row.get(i, dt)), dt)
        }
        withResource(cvs) { cvs =>
          Scalar.structFromColumnViews(cvs: _*)
        }
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
          s" for StructType, expecting InternalRow")
    }
    case MapType(keyType, valueType, _) => v match {
      case map: MapData =>
        val keyArray = getArrayData(map.keyArray(), keyType)
        val valueArray = getArrayData(map.valueArray(), valueType)
        val struct = withResource(columnVectorFromLiterals(keyArray, keyType)) { keys =>
          withResource(columnVectorFromLiterals(valueArray, valueType)) { values =>
            ColumnVector.makeStruct(map.numElements(), keys, values)
          }
        }
        withResource(struct) { struct =>
          Scalar.listFromColumnView(struct)
        }
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
          s" for MapType, expecting MapData")
    }
    case BinaryType => v match {
      case data: Array[Byte] =>
        withResource(ColumnVector.fromUnsignedBytes(data: _*)) { list =>
          Scalar.listFromColumnView(list)
        }

      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
        s" for BinaryType, expecting Array[Byte]")
    }
    case GpuUnsignedIntegerType => v match {
      case i: Int =>  Scalar.fromUnsignedInt(i)
      case s: Short =>  Scalar.fromUnsignedInt(s.toInt)
      case b: Byte =>  Scalar.fromUnsignedInt(b.toInt)
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
          s" for IntegerType, expecting Int.")
    }
    case GpuUnsignedLongType => v match {
      case l: Long => Scalar.fromUnsignedLong(l)
      case i: Int => Scalar.fromUnsignedLong(i.toLong)
      case s: Short => Scalar.fromUnsignedLong(s.toLong)
      case b: Byte => Scalar.fromUnsignedLong(b.toLong)
      case _ => throw new IllegalArgumentException(s"'$v: ${v.getClass}' is not supported" +
          s" for LongType, expecting Long, or Int.")
    }
    case other if GpuTypeShims.supportToScalarForType(other) =>
      GpuTypeShims.toScalarForType(other, v)
    case _ => throw new UnsupportedOperationException(s"${v.getClass} '$v' is not supported" +
        s" as a Scalar yet")
  }

  def isNan(s: Scalar): Boolean = s.getType match {
    case DType.FLOAT32 => s.isValid && s.getFloat.isNaN
    case DType.FLOAT64 => s.isValid && s.getDouble.isNaN
    case t => throw new IllegalStateException(s"$t is doesn't support NaNs")
  }

  /**
   * Creates a GpuScalar from a 'Any' according to the DataType.
   *
   * If the Any is a cudf Scalar, it will be taken over by the returned GpuScalar,
   * so no need to close it.
   * But the returned GpuScalar should be closed to avoid memory leak.
   */
  def apply(any: Any, dataType: DataType): GpuScalar = any match {
    case s: Scalar => wrap(s, dataType)
    case o => new GpuScalar(None, Some(o), dataType)
  }

  /**
   * Creates a GpuScalar from a cudf Scalar.
   *
   * This will not increase the reference count of the input cudf Scalar. Users should
   * close either the cudf Scalar or the returned GpuScalar, not both.
   */
  def wrap(scalar: Scalar, dataType: DataType): GpuScalar = {
    assert(scalar != null, "The cudf Scalar should NOT be null.")
    assert(typeConversionAllowed(scalar, dataType), s"Type conversion is not allowed from " +
      s" $scalar to $dataType")
    new GpuScalar(Some(scalar), None, dataType)
  }

  private def typeConversionAllowed(s: Scalar, sType: DataType): Boolean = {
    s.getType match {
      case DType.LIST =>
        sType match {
          case ArrayType(elementType, _) =>
            withResource(s.getListAsColumnView) { elementView =>
              GpuColumnVector.typeConversionAllowed(elementView, elementType)
            }
          case MapType(keyType, valueType, _) =>
            withResource(s.getListAsColumnView) { elementView =>
              GpuColumnVector.typeConversionAllowed(elementView,
                StructType(Seq(StructField("key", keyType), StructField("value", valueType))))
            }
          case BinaryType =>
            withResource(s.getListAsColumnView) { childView =>
              DType.UINT8.equals(childView.getType)
            }
          case _ => false // Unsupported type
        }
      case DType.STRUCT =>
        sType match {
          case st: StructType =>
            withResource(s.getChildrenFromStructScalar) { children =>
              if (children.length == st.length) {
                children.zip(st.map(_.dataType)).forall {
                  case (cv, dt) =>
                    GpuColumnVector.typeConversionAllowed(cv, dt)
                }
              } else {
                false
              }
            }
          case _ => false
        }
      case nonNested =>
        GpuColumnVector.getNonNestedRapidsType(sType).equals(nonNested)
    }
  }
}

/**
 * The wrapper of a Scala value and its corresponding cudf Scalar, along with its DataType.
 *
 * This class is introduced because many expressions require both the cudf Scalar and its
 * corresponding Scala value to complete their computations. e.g. 'GpuStringSplit',
 * 'GpuStringLocate', 'GpuDivide', 'GpuDateAddInterval', 'GpuTimeMath' ...
 * So only either a cudf Scalar or a Scala value can not support such cases, unless copying data
 * between the host and the device each time being asked for.
 *
 * This GpuScalar can be created from either a cudf Scalar or a Scala value. By initializing the
 * cudf Scalar or the Scala value lazily and caching them after being created, it can reduce the
 * unnecessary data copies.
 *
 * If a GpuScalar is created from a Scala value and is used only on the host side, there will be
 * no data copy and no cudf Scalar created. And if it is used on the device side, only need to
 * copy data to the device once to create a cudf Scalar.
 *
 * Similarly, if a GpuScalar is created from a cudf Scalar, no need to copy data to the host if
 * it is used only on the device side (This is the ideal case we like, since all is on the GPU).
 * And only need to copy the data to the host once if it is used on the host side.
 *
 * So a GpuScalar will have at most one data copy but support all the cases. No round-trip
 * happens.
 *
 * Another reason why storing the Scala value in addition to the cudf Scalar is
 * `GpuDateAddInterval` and 'GpuTimeMath' have different algorithms with the 3 members of
 * a `CalendarInterval`, which can not be supported by a single cudf Scalar now.
 *
 * Do not create a GpuScalar from the constructor, instead call the factory APIs above.
 */
class GpuScalar private(
    private var scalar: Option[Scalar],
    private var value: Option[Any],
    val dataType: DataType) extends AutoCloseable {

  private var refCount: Int = 0

  if (scalar.isEmpty && value.isEmpty) {
    throw new IllegalArgumentException("GpuScalar requires at least a value or a Scalar")
  }
  if (value.isDefined && value.get.isInstanceOf[Scalar]) {
    throw new IllegalArgumentException("Value should not be Scalar")
  }

  override def toString: String = s"GPU_SCALAR $dataType $value $scalar"

  /**
   * Gets the internal cudf Scalar of this GpuScalar.
   *
   * This will not increase any reference count. So users need to close either the GpuScalar or
   * the return cudf Scalar, not both.
   */
  def getBase: Scalar = {
    if (scalar.isEmpty) {
      scalar = Some(GpuScalar.from(value.get, dataType))
    }
    scalar.get
  }

  /**
   * Gets the internal Scala value of this GpuScalar.
   */
  def getValue: Any = {
    if (value.isEmpty) {
      value = Some(GpuScalar.extract(scalar.get))
    }
    value.get
  }

  /**
   * GpuScalar is valid when
   *   the Scala value is not null if it is defined, or
   *   the cudf Scalar is valid if the Scala value is not defined.
   * Because a cudf Scalar created from a null is invalid.
   */
  def isValid: Boolean = value.map(_ != null).getOrElse(getBase.isValid)

  /**
   * Whether the GpuScalar is Nan. It works only for float and double types, otherwise
   * an exception will be raised.
   */
  def isNan: Boolean = dataType match {
    case FloatType => getValue.asInstanceOf[Float].isNaN
    case DoubleType => getValue.asInstanceOf[Double].isNaN
    case o => throw new IllegalStateException(s"$o is doesn't support NaNs")
  }

  /**
   * Whether the GpuScalar is not a Nan. It works only for float and double types, otherwise
   * an exception will be raised.
   */
  def isNotNan: Boolean = !isNan

  /**
   * Increment the reference count for this scalar. You need to call close on this
   * to decrement the reference count again.
   */
  def incRefCount: this.type = incRefCountInternal(false)

  override def close(): Unit = {
    this.synchronized {
      refCount -= 1
      if (refCount == 0) {
        scalar.foreach(_.close())
        scalar = null
        value = null
      } else if (refCount < 0) {
        throw new IllegalStateException(s"Close called too many times $this")
      }
    }
  }

  private def incRefCountInternal(isFirstTime: Boolean): this.type = {
    this.synchronized {
      if (refCount <= 0 && !isFirstTime) {
        throw new IllegalStateException("GpuScalar is already closed")
      }
      refCount += 1
    }
    this
  }
  incRefCountInternal(true)
}

object GpuLiteral {
  /**
   * Create a `GpuLiteral` from a Scala value, by leveraging the corresponding CPU
   * APIs to do the data conversion and type checking, which are quite complicated.
   * Fortunately Spark does this for us.
   */
  def apply(v: Any): GpuLiteral = {
    val cpuLiteral = Literal(v)
    GpuLiteral(cpuLiteral.value, cpuLiteral.dataType)
  }

  /**
   * Create a `GpuLiteral` from a value according to the data type.
   */
  def create(value: Any, dataType: DataType): GpuLiteral = {
    val cpuLiteral = Literal.create(value, dataType)
    GpuLiteral(cpuLiteral.value, cpuLiteral.dataType)
  }

  def create[T : TypeTag](v: T): GpuLiteral = {
    val cpuLiteral = Literal.create(v)
    GpuLiteral(cpuLiteral.value, cpuLiteral.dataType)
  }

  /**
   * Create a GPU literal with default value for given DataType
   */
  def default(dataType: DataType): GpuLiteral = {
    dataType match {
      case GpuUnsignedIntegerType => GpuLiteral(0, dataType)
      case GpuUnsignedLongType => GpuLiteral(0L, dataType)
      case _ =>
        val cpuLiteral = Literal.default(dataType)
        GpuLiteral(cpuLiteral.value, cpuLiteral.dataType)
    }
  }
}

/**
 * In order to do type conversion and checking, use GpuLiteral.create() instead of constructor.
 */
case class GpuLiteral (value: Any, dataType: DataType) extends GpuLeafExpression {

  override def selfSupportsAstJit: Boolean = GpuAstJitExpression.isSupportedDataType(dataType)

  // Assume this came from Spark Literal and no need to call Literal.validateLiteralValue here.

  override def foldable: Boolean = true
  override def nullable: Boolean = value == null

  override def toString: String = value match {
    case null => "null"
    case binary: Array[Byte] => s"0x${ApacheHex.encodeHex(binary, false).mkString}"
    case other => other.toString
  }

  override def hashCode(): Int = {
    val valueHashCode = value match {
      case null => 0
      case binary: Array[Byte] => util.Arrays.hashCode(binary)
      case other => other.hashCode()
    }
    31 * Objects.hashCode(dataType) + valueHashCode
  }

  override def equals(other: Any): Boolean = other match {
    case o: GpuLiteral if !dataType.equals(o.dataType) => false
    case o: GpuLiteral =>
      (value, o.value) match {
        case (null, null) => true
        case (a: Array[Byte], b: Array[Byte]) => util.Arrays.equals(a, b)
        case (a, b) => a != null && a == b
      }
    case _ => false
  }

  override protected def jsonFields: List[JField] = {
    // Turns all kinds of literal values to string in json field, as the type info is hard to
    // retain in json format, e.g. {"a": 123} can be an int, or double, or decimal, etc.
    val jsonValue = (value, dataType) match {
      case (null, _) => JNull
      case (i: Int, DateType) => JString(DateTimeUtils.toJavaDate(i).toString)
      case (l: Long, TimestampType) => JString(DateTimeUtils.toJavaTimestamp(l).toString)
      case (other, _) => JString(other.toString)
    }
    ("value" -> jsonValue) :: ("dataType" -> TrampolineUtil.jsonValue(dataType)) :: Nil
  }

  override def sql: String = (value, dataType) match {
    case (_, NullType | _: ArrayType | _: MapType | _: StructType) if value == null => "NULL"
    case _ if value == null => s"CAST(NULL AS ${dataType.sql})"
    case (v: UTF8String, StringType) =>
      // Escapes all backslashes and single quotes.
      "'" + v.toString.replace("\\", "\\\\").replace("'", "\\'") + "'"
    case (v: Byte, ByteType) => v + "Y"
    case (v: Short, ShortType) => v + "S"
    case (v: Long, LongType) => v + "L"
    // Float type doesn't have a suffix
    case (v: Float, FloatType) =>
      val castedValue = v match {
        case _ if v.isNaN => "'NaN'"
        case Float.PositiveInfinity => "'Infinity'"
        case Float.NegativeInfinity => "'-Infinity'"
        case _ => v
      }
      s"CAST($castedValue AS ${FloatType.sql})"
    case (v: Double, DoubleType) =>
      v match {
        case _ if v.isNaN => s"CAST('NaN' AS ${DoubleType.sql})"
        case Double.PositiveInfinity => s"CAST('Infinity' AS ${DoubleType.sql})"
        case Double.NegativeInfinity => s"CAST('-Infinity' AS ${DoubleType.sql})"
        case _ => v + "D"
      }
    case (v: Decimal, _: DecimalType) => v + "BD"
    case (v: Int, DateType) =>
      val formatter = SparkShimImpl.getDateFormatter()
      s"DATE '${formatter.format(v)}'"
    case (v: Long, TimestampType) =>
      val formatter = TimestampFormatter.getFractionFormatter(
        DateTimeUtils.getZoneId(SQLConf.get.sessionLocalTimeZone))
      s"TIMESTAMP('${formatter.format(v)}')"
    case (v: Array[Byte], BinaryType) => s"X'${ApacheHex.encodeHex(v, false).mkString}'"
    case _ => value.toString
  }

  override def columnarEvalAny(batch: ColumnarBatch): Any = {
    // Returns a Scalar instead of the value to support the scalar of nested type, and
    // simplify the handling of result from a `expr.columnarEval`.
    GpuScalar(value, dataType)
  }

  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    GpuExpressionsUtils.resolveColumnVector(columnarEvalAny(batch), batch.numRows())
  }

  override def selfConvertsToAst: Boolean = dataType match {
    case BooleanType | ByteType | ShortType | IntegerType | LongType | FloatType | DoubleType |
         StringType | TimestampType | DateType => true
    case dt: DecimalType => dt.precision <= Decimal.MAX_LONG_DIGITS
    case _ => false
  }

  override def convertToAst(numFirstTableColumns: Int): ast.AstExpression = {
    dataType match {
      case BooleanType => ast.Literal.ofBoolean(value.asInstanceOf[java.lang.Boolean])
      case ByteType => ast.Literal.ofByte(value.asInstanceOf[java.lang.Byte])
      case ShortType => ast.Literal.ofShort(value.asInstanceOf[java.lang.Short])
      case IntegerType => ast.Literal.ofInt(value.asInstanceOf[java.lang.Integer])
      case LongType => ast.Literal.ofLong(value.asInstanceOf[java.lang.Long])
      case FloatType => ast.Literal.ofFloat(value.asInstanceOf[java.lang.Float])
      case DoubleType => ast.Literal.ofDouble(value.asInstanceOf[java.lang.Double])
      case StringType =>
        if (value == null) {
          ast.Literal.ofNull(DType.STRING)
        } else {
          ast.Literal.ofString(value.asInstanceOf[UTF8String].toString)
        }
      case dt: DecimalType =>
        val cudfType = DecimalUtil.createCudfDecimal(dt)
        if (value == null) {
          ast.Literal.ofNull(cudfType)
        } else {
          val normalized = GpuScalar.normalizeDecimal(value.asInstanceOf[Decimal], dt)
          ast.Literal.ofDecimal(cudfType, normalized.toJavaBigDecimal.unscaledValue)
        }
      case TimestampType =>
        ast.Literal.ofTimestampFromLong(DType.TIMESTAMP_MICROSECONDS,
          value.asInstanceOf[java.lang.Long])
      case DateType => ast.Literal.ofTimestampDaysFromInt(value.asInstanceOf[java.lang.Integer])
      case _ => throw new IllegalStateException(s"$dataType is an unsupported literal type")
    }
  }
}

class LiteralExprMeta(
    lit: Literal,
    conf: RapidsConf,
    p: Option[RapidsMeta[_, _, _]],
    r: DataFromReplacementRule) extends ExprMeta[Literal](lit, conf, p, r) {

  def withNewLiteral(newLiteral: Literal): LiteralExprMeta =
    new LiteralExprMeta(newLiteral, conf, p, r)

  override def convertToGpuImpl(): GpuExpression = GpuLiteral(lit.value, lit.dataType)

  // There are so many of these that we don't need to print them out, unless it
  // will not work on the GPU
  override def print(append: StringBuilder, depth: Int, all: Boolean): Unit = {
    if (!this.canThisBeReplaced || cannotRunOnGpuBecauseOfSparkPlan) {
      super.print(append, depth, all)
    }
  }
}
