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

package com.nvidia.spark.rapids.perf

import java.net.URI

import scala.collection.mutable
import scala.util.Try
import scala.util.control.NonFatal

import com.nvidia.spark.rapids.shims.AnsiCastShim
import org.apache.hadoop.fs.Path

import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.{And, AttributeReference, Cast, Contains,
  DynamicPruningExpression, EndsWith, EqualNullSafe, EqualTo, Expression, GreaterThan,
  GreaterThanOrEqual, In, InSet, IsNotNull, IsNull, LessThan, LessThanOrEqual, Literal, Not, Or,
  PredicateHelper, StartsWith, XXH64}
import org.apache.spark.sql.execution.{InSubqueryExec, ScalarSubquery}
import org.apache.spark.sql.execution.datasources.{CatalogFileIndex, FileIndex, InMemoryFileIndex}
import org.apache.spark.sql.sources
import org.apache.spark.sql.types.{DataType, Decimal, StructType}
import org.apache.spark.unsafe.Platform
import org.apache.spark.unsafe.types.{CalendarInterval, UTF8String}

/**
 * What a plan node reads, as two 64-bit hashes that identify it in history.
 *
 * Equal if the hashes are equal. `source` and `describe` only serve the logs.
 *
 * @param plan the table or path, the columns read and the shape of the filters, without any
 *             literal
 * @param literals the literals that `plan` leaves out, each paired with its filter, and the
 *                 resolved key set of each dynamic partition pruning filter; `PlanKey.NONE` if
 *                 there are none
 * @param source the table name or the last segment of the path, for the logs
 * @param describe the readable text behind the hashes: its literals (true: all of it); not built
 *                 until asked for
 */
final class PlanKey(
    val plan: Long,
    val literals: Long,
    val source: String = "",
    describe: Boolean => String = _ => "") {

  /** The literals as text, capped; built on first use only. */
  lazy val literalsText: String = describe(false)

  /** The source, columns, filter shapes and literals as text, each part capped. */
  def text: String = describe(true)

  /** The hashes as 16 hex digits each, as logged. */
  def planHex: String = f"$plan%016x"

  def literalsHex: String = f"$literals%016x"

  override def equals(other: Any): Boolean = other match {
    case k: PlanKey => k.plan == plan && k.literals == literals
    case _ => false
  }

  override def hashCode: Int = java.lang.Long.hashCode(plan * 31 + literals)

  override def toString: String = s"PlanKey($planHex,$literalsHex)"
}

/**
 * Derives the `PlanKey` of a file scan.
 *
 * One query gives the same key in every run: what the scan reads is hashed with Spark's `XXH64`,
 * without per-run ids, and columns, filters and set members in any order. `plan` stays the same
 * when only a value changes, so a query on a new date finds the scans of earlier days.
 *
 * Fails closed: the key holds the filters that change what the scan reads, pushed
 * (`fromPushed`) and file index (`fromIndex`) ones. A filter or value off those allowlists, or
 * `hashOfValue`'s, gives the scan no key.
 */
object PlanKey extends PredicateHelper with Logging {

  def apply(plan: Long, literals: Long): PlanKey = new PlanKey(plan, literals)

  /** The literals hash of a plan without literals. */
  val NONE: Long = 0L

  /** Longest text of a part of `PlanKey.text`, and of `PlanKey.literalsText`. */
  private val MaxPartChars = 300
  private val MaxLiteralChars = 100

  /**
   * The key of a file scan.
   *
   * @param table the catalog name; the scan is identified by its root paths if there is none
   * @param roots root paths of the scan
   * @param readSchema the data columns read; partition columns are not in it
   * @param indexFilters the filters the file index uses to pick files (`fileIndexFilters`)
   * @param pushedFilters the filters the reader gets
   * @return None if there are neither a name nor roots, or a filter is not handled
   */
  def forFileScan(
      table: Option[String],
      roots: => Seq[Path],
      readSchema: StructType,
      indexFilters: Seq[Expression],
      pushedFilters: Seq[sources.Filter]): Option[PlanKey] = try {
    val index = indexFilters.flatMap(splitConjunctivePredicates).map(fromIndex)
    val pushed = pushedFilters.map(fromPushed)
    sourceHash(table, roots).map { case (id, source) =>
      val columns = hashIgnoringOrder(
        readSchema.fields.iterator.map(f => columnHash(f.name, f.dataType)))
      val indexHash = hashFilters(index)
      val pushedHash = hashFilters(pushed)
      val literals = if (indexHash.hasLiterals || pushedHash.hasLiterals) {
        addToHash(indexHash.literals, pushedHash.literals)
      } else {
        NONE
      }
      val plan = addToHash(addToHash(addToHash(id, columns), indexHash.shapes), pushedHash.shapes)
      new PlanKey(plan, literals, source,
        readableText(source, readSchema.fields.map(f => s"${f.name}:${f.dataType.catalogString}")
          .distinct.sorted, index ++ pushed))
    }
  } catch {
    case n: NoKey =>
      logInfo(s"no plan key: ${n.getMessage}")
      None
  }

  /** Thrown, without a stack trace, by a filter or value that the key does not handle. */
  private final class NoKey(reason: String) extends Exception(reason, null, false, false)

  /**
   * Spark's own file indexes, by exact class: they pick files by partition filters, and by data
   * filters only on hidden `_metadata` columns. `ScanExecShims` keeps scans of those on the CPU;
   * running them on the GPU would need those data filters in the key.
   */
  private val SparkFileIndexes: Set[Class[_]] =
    Set(classOf[InMemoryFileIndex], classOf[CatalogFileIndex])

  /**
   * The filters `index` may use to pick files: partition filters, with dynamic pruning, and data
   * filters unless `index` is Spark's own (Delta's uses them).
   */
  def fileIndexFilters(
      index: FileIndex,
      partitionFilters: Seq[Expression],
      dataFilters: Seq[Expression]): Seq[Expression] =
    if (SparkFileIndexes.contains(index.getClass)) partitionFilters
    else partitionFilters ++ dataFilters

  /**
   * The hash of the catalog name, else of "path:" and the distinct roots, and the source for the
   * logs. None when there are no roots.
   */
  private def sourceHash(table: Option[String], roots: => Seq[Path]): Option[(Long, String)] =
    table.map(t => (addStringToHash(EmptyHash, t), t)).orElse {
      val paths = roots
      if (paths.isEmpty) {
        None
      } else {
        val rootsHash = hashIgnoringOrder(
          paths.iterator.map(p => addStringToHash(EmptyHash, normalizedPath(p))))
        Some((addToHash(addStringToHash(EmptyHash, "path:"), rootsHash), paths.head.getName))
      }
    }

  /** URI without user info or a trailing "/". */
  private[perf] def normalizedPath(path: Path): String = {
    val u = path.toUri
    val clean = if (u.getRawUserInfo == null) {
      u
    } else {
      new URI(u.getScheme, null, u.getHost, u.getPort, u.getPath, u.getQuery, u.getFragment)
    }
    clean.toString.stripSuffix("/")
  }

  /**
   * A filter as the key sees it. Both kinds of filter a scan holds are translated to it, so one
   * hash and one text cover them.
   */
  private sealed trait KeyFilter

  /** An operator: its name, which carries anything besides its operands, goes into the shape. */
  private final case class Op(name: String, operands: Seq[KeyFilter]) extends KeyFilter

  /** A column: its name, and its type when the filter has one, go into the shape. */
  private final case class Column(name: String, dataType: Option[DataType]) extends KeyFilter

  /**
   * A value, or a set of values in any order, in Spark's internal form: a `?` in the shape, the
   * value in the literals. `shown` is what the logs print.
   */
  private final case class Value(value: Any, shown: Any) extends KeyFilter

  private final case class ValueSet(values: Iterable[Any], shown: Iterable[Any]) extends KeyFilter

  private def op(name: String, operands: KeyFilter*): KeyFilter = Op(name, operands)

  /**
   * The allowlist of pushed filters: comparisons, string matches, `IN`, null checks, `AND`, `OR`,
   * `NOT` and constants. Their columns have no type here; the read schema holds it.
   */
  private def fromPushed(f: sources.Filter): KeyFilter = {
    def compare(name: String, column: String, v: Any): KeyFilter =
      op(name, Column(column, None), Value(internalValue(v), v))
    f match {
      case sources.EqualTo(c, v) => compare("EqualTo", c, v)
      case sources.EqualNullSafe(c, v) => compare("EqualNullSafe", c, v)
      case sources.GreaterThan(c, v) => compare("GreaterThan", c, v)
      case sources.GreaterThanOrEqual(c, v) => compare("GreaterThanOrEqual", c, v)
      case sources.LessThan(c, v) => compare("LessThan", c, v)
      case sources.LessThanOrEqual(c, v) => compare("LessThanOrEqual", c, v)
      case sources.StringStartsWith(c, v) => compare("StringStartsWith", c, v)
      case sources.StringEndsWith(c, v) => compare("StringEndsWith", c, v)
      case sources.StringContains(c, v) => compare("StringContains", c, v)
      case sources.In(c, vs) => op("In", Column(c, None), ValueSet(vs.map(internalValue), vs))
      case sources.IsNull(c) => op("IsNull", Column(c, None))
      case sources.IsNotNull(c) => op("IsNotNull", Column(c, None))
      case sources.And(l, r) => op("And", fromPushed(l), fromPushed(r))
      case sources.Or(l, r) => op("Or", fromPushed(l), fromPushed(r))
      case sources.Not(c) => op("Not", fromPushed(c))
      case _: sources.AlwaysTrue => op("AlwaysTrue")
      case _: sources.AlwaysFalse => op("AlwaysFalse")
      case other => throw new NoKey(s"pushed filter ${other.getClass.getName}")
    }
  }

  /**
   * Catalyst operators keyed by their class and operands alone, by exact class: none holds
   * anything else. String matches are here because Spark rewrites `LIKE 'x%'` to `StartsWith`.
   */
  private val IndexOperators: Set[Class[_]] = Set(classOf[EqualTo], classOf[EqualNullSafe],
    classOf[GreaterThan], classOf[GreaterThanOrEqual], classOf[LessThan],
    classOf[LessThanOrEqual], classOf[And], classOf[Or], classOf[Not], classOf[IsNull],
    classOf[IsNotNull], classOf[StartsWith], classOf[EndsWith], classOf[Contains])

  /**
   * The allowlist of file index filters: columns, literals, the `IndexOperators`, `IN` lists of
   * literals and sets, casts (by type, time zone and mode), and dynamic pruning and scalar
   * subqueries by their values; one that has not run yet means no key.
   */
  private def fromIndex(e: Expression): KeyFilter = e match {
    case a: AttributeReference => Column(a.name, Some(a.dataType))
    case l: Literal => Value(l.value, l)
    case c: Cast =>
      // The mode too: a legacy cast wraps a value that overflows, a TRY cast makes it null.
      op(s"Cast[${c.dataType.catalogString},${c.timeZoneId.getOrElse("")}," +
        s"${AnsiCastShim.getEvalMode(c)}]", fromIndex(c.child))
    case i: In if i.list.forall(_.isInstanceOf[Literal]) =>
      op("In", fromIndex(i.value), ValueSet(i.list.map(_.asInstanceOf[Literal].value), i.list))
    case i: InSet => op("In", fromIndex(i.child), ValueSet(i.hset, i.hset))
    case s: InSubqueryExec =>
      // The key set the broadcast produced; none until the subquery has run: no key.
      val vs = s.values().getOrElse(throw new NoKey("dynamic pruning set not known yet"))
      op("In", fromIndex(s.child), ValueSet(vs, vs))
    case d: DynamicPruningExpression => op("DynamicPruning", fromIndex(d.child))
    case s: ScalarSubquery =>
      val v = Try(s.eval(null)).getOrElse(throw new NoKey("scalar subquery not known yet"))
      Value(v, v)
    case _ if IndexOperators.contains(e.getClass) =>
      Op(e.getClass.getSimpleName, e.children.map(fromIndex))
    case _ => throw new NoKey(s"file index filter ${e.getClass.getName}")
  }

  /** A pushed value in Spark's internal form, as `Literal` builds it; one it rejects: no key. */
  private def internalValue(v: Any): Any = try Literal(v).value catch {
    case NonFatal(_) => throw new NoKey(s"pushed value of ${v.getClass.getName}")
  }

  /** The hashes of some filters, over the distinct ones. */
  private final case class FilterHashes(shapes: Long, literals: Long, hasLiterals: Boolean)

  /**
   * One filter at a time, so their order does not matter. A value stays with its own filter: the
   * literals hash sums the hash of each filter's shape and values together.
   */
  private def hashFilters(filters: Seq[KeyFilter]): FilterHashes = {
    val seen = new mutable.HashSet[Long]
    var shapes = 0L
    var literals = 0L
    var hasLiterals = false
    filters.foreach { f =>
      val hasher = new Hasher
      hasher.add(f)
      val both = addToHash(hasher.shape, hasher.literals)
      if (seen.add(both)) {
        shapes += hasher.shape
        if (hasher.hasLiterals) {
          literals += both
          hasLiterals = true
        }
      }
    }
    FilterHashes(shapes, literals, hasLiterals)
  }

  private def columnHash(name: String, dataType: DataType): Long =
    addTypeToHash(addStringToHash(EmptyHash, name), dataType)

  /** One filter: its shape, and its values in the order of the tree. */
  private final class Hasher {
    var shape: Long = EmptyHash
    var literals: Long = EmptyHash
    var hasLiterals = false

    private def addValue(hash: Long): Unit = {
      shape = addToHash(shape, ValueTag)
      literals = addToHash(literals, hash)
      hasLiterals = true
    }

    def add(f: KeyFilter): Unit = f match {
      case Op(name, operands) =>
        shape = addToHash(addStringToHash(addToHash(shape, OpTag), name), operands.length)
        operands.foreach(add)
      case Column(name, dataType) =>
        shape = addStringToHash(addToHash(shape, ColumnTag), name)
        dataType.foreach(t => shape = addTypeToHash(shape, t))
      case Value(v, _) => addValue(hashOfValue(v))
      case ValueSet(vs, _) => addValue(hashIgnoringOrder(vs.iterator.map(hashOfValue)))
    }
  }

  // The kind of each part of a filter's shape, and what stands for null.
  private val OpTag = 1L
  private val ColumnTag = 2L
  private val ValueTag = 3L
  private val NullValue = 6L

  /** The first of every hash. */
  private val EmptyHash = 0L

  /** Adds the number `v` to the running hash `h` (XXH64 of `v` seeded with `h`); order matters. */
  private def addToHash(h: Long, v: Long): Long = XXH64.hashLong(v, h)

  /** Adds the string `s` to the running hash `h`, one character at a time, then its length. */
  private def addStringToHash(h: Long, s: String): Long = {
    var x = h
    var i = 0
    while (i < s.length) {
      x = XXH64.hashInt(s.charAt(i), x)
      i += 1
    }
    addToHash(x, s.length)
  }

  /** Adds a column type to the running hash, as its full text, for example `decimal(11,2)`. */
  private def addTypeToHash(h: Long, t: DataType): Long = addStringToHash(h, t.catalogString)

  /**
   * The allowlist of values, in Spark's internal form and without their type (the column's type
   * is in the plan): numbers, strings, small decimals and bytes hashed directly; booleans,
   * characters, other decimals and intervals by their exact text. Any other value, such as an
   * array, a struct or an object, means no key.
   */
  private def hashOfValue(v: Any): Long = v match {
    case null => NullValue
    case s: UTF8String => XXH64.hashUTF8String(s, EmptyHash)
    case n @ (_: Byte | _: Short | _: Int | _: Long) =>
      addToHash(EmptyHash, n.asInstanceOf[Number].longValue)
    case d: Double => addToHash(EmptyHash, java.lang.Double.doubleToLongBits(d))
    case f: Float => addToHash(EmptyHash, java.lang.Float.floatToIntBits(f))
    case d: Decimal if d.precision <= Decimal.MAX_LONG_DIGITS =>
      addToHash(addToHash(EmptyHash, d.scale), d.toUnscaledLong)
    case bytes: Array[Byte] =>
      XXH64.hashUnsafeBytes(bytes, Platform.BYTE_ARRAY_OFFSET, bytes.length, EmptyHash)
    case other @ (_: Boolean | _: Char | _: Decimal | _: CalendarInterval) =>
      addStringToHash(EmptyHash, String.valueOf(other))
    case other => throw new NoKey(s"value of ${other.getClass.getName}")
  }

  /** Distinct hashes in any order: their sum. */
  private def hashIgnoringOrder(hashes: Iterator[Long]): Long = hashes.toSet.foldLeft(0L)(_ + _)

  /** The readable text of a key: only built when asked for, each part capped. */
  private def readableText(
      source: String,
      columns: => Seq[String],
      filters: Seq[KeyFilter]): Boolean => String = all => {
    val literals = joinCapped(filters.iterator.flatMap(valuesText),
      if (all) MaxPartChars else MaxLiteralChars)
    if (all) {
      s"$source columns=[${joinCapped(columns.iterator, MaxPartChars)}] " +
        s"filters=[${joinCapped(filters.iterator.map(shapeText), MaxPartChars)}] " +
        s"literals=[$literals]"
    } else {
      literals
    }
  }

  /** `parts` joined by commas, up to `max` characters, then "..."; "-" if there are none. */
  private def joinCapped(parts: Iterator[String], max: Int): String = {
    val sb = new StringBuilder
    while (parts.hasNext && sb.length <= max) {
      if (sb.nonEmpty) {
        sb.append(',')
      }
      sb.append(parts.next())
    }
    if (sb.length > max) {
      sb.setLength(max)
      sb.append("...")
    }
    if (sb.isEmpty) "-" else sb.toString
  }

  /** A filter as text with `?` for each value and each set, for example `GreaterThan(d,?)`. */
  private def shapeText(f: KeyFilter): String = f match {
    case Op(name, operands) => s"$name(${operands.map(shapeText).mkString(",")})"
    case Column(name, _) => name
    case _: Value | _: ValueSet => "?"
  }

  /** The values of a filter as text, in the order of the tree. */
  private def valuesText(f: KeyFilter): Iterator[String] = f match {
    case Op(_, operands) => operands.iterator.flatMap(valuesText)
    case _: Column => Iterator.empty
    case Value(_, shown) => Iterator.single(String.valueOf(shown))
    case ValueSet(_, shown) => shown.iterator.map(String.valueOf)
  }
}
