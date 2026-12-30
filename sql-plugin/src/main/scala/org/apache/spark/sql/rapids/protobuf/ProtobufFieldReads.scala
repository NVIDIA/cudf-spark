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

package org.apache.spark.sql.rapids.protobuf

import scala.annotation.tailrec

import com.nvidia.spark.rapids.{RapidsMeta, SparkPlanMeta}

import org.apache.spark.sql.catalyst.expressions.{Alias, Attribute, ElementAt, Explode,
  Expression, ExprId, GetArrayItem, GetArrayStructFields, GetStructField, IsNotNull, IsNull,
  PosExplode, Size}
import org.apache.spark.sql.execution.{FilterExec, GenerateExec, ProjectExec, SortExec, SparkPlan}
import org.apache.spark.sql.execution.aggregate.BaseAggregateExec
import org.apache.spark.sql.types.{ArrayType, DataType, StructType}

/** The fields of a decoded protobuf struct that a query reads. */
sealed trait FieldReads {
  def merge(other: FieldReads): FieldReads

  /** Reads of the named child field, or None when the query does not read it. */
  def child(name: String): Option[FieldReads]
}

object FieldReads {
  /** The value is read as a whole, so every field below it is read. */
  case object All extends FieldReads {
    override def merge(other: FieldReads): FieldReads = All
    override def child(name: String): Option[FieldReads] = Some(All)
  }

  case class Fields(children: Map[String, FieldReads]) extends FieldReads {
    override def merge(other: FieldReads): FieldReads = other match {
      case All => All
      case Fields(others) if others.isEmpty => this
      case Fields(_) if children.isEmpty => other
      case Fields(others) =>
        val (base, incoming) =
          if (children.size >= others.size) (children, others) else (others, children)
        Fields(incoming.foldLeft(base) { case (acc, (name, reads)) =>
          acc.updated(name, acc.get(name).map(_.merge(reads)).getOrElse(reads))
        })
    }
    override def child(name: String): Option[FieldReads] = children.get(name)
  }

  val Unread: FieldReads = Fields(Map.empty)

  def path(names: Seq[String]): FieldReads = pathTo(names, All)

  def pathTo(names: Seq[String], leaf: FieldReads): FieldReads =
    names.foldRight(leaf)((name, reads) => Fields(Map(name -> reads)))

  private type SourceLookup = Expression => Option[Seq[String]]

  /**
   * The fields read from the struct that `isDecode` matches, by the plan that evaluates the
   * expression of `meta` and by the plans above it that receive the struct.
   *
   * Reads are traced through struct field, array element, null-check, array-size, and explode
   * accesses in projections, filters, generates, sorts and aggregates. Any other use of a tracked
   * value, a plan of another kind receiving it, or the value reaching the query output reads that
   * carried subtree as a whole.
   */
  def analyze(meta: RapidsMeta[_, _, _], isDecode: Expression => Boolean): FieldReads =
    planMetaOf(meta).map(pm => analyzePlans(planChain(pm), isDecode)).getOrElse(All)

  /**
   * Traces field reads along a bottom-up chain of plans starting from the plan that evaluates
   * `isDecode` up to the root of the plan tree.
   */
  def analyzePlans(plans: Seq[SparkPlan], isDecode: Expression => Boolean): FieldReads =
    if (plans.isEmpty) {
      All
    } else {
      val initialSource: SourceLookup = expr => if (isDecode(expr)) Some(Seq.empty) else None
      trace(plans.toList, initialSource, Map.empty, Unread)
    }

  @tailrec
  private def trace(
      plans: List[SparkPlan],
      sourcePath: SourceLookup,
      carriedIn: Map[ExprId, Seq[String]],
      reads: FieldReads): FieldReads = plans match {
    // Carried values reach the query output, so each carried subtree is read as a whole.
    case Nil => readAllCarried(carriedIn, reads)
    case plan :: rest =>
      stepPlan(plan, sourcePath, carriedIn, reads) match {
        case None =>
          if (carriedIn.isEmpty) All else readAllCarried(carriedIn, reads)
        case Some((nextReads, hit, nextCarried)) =>
          // Only the plan evaluating the decode starts without carried attributes.
          if (carriedIn.isEmpty && !hit) {
            All
          } else if (nextReads == All || nextCarried.isEmpty) {
            nextReads
          } else {
            val nextSource: SourceLookup = {
              case attr: Attribute => nextCarried.get(attr.exprId)
              case _ => None
            }
            trace(rest, nextSource, nextCarried, nextReads)
          }
      }
  }

  private def readAllCarried(
      carried: Map[ExprId, Seq[String]],
      reads: FieldReads): FieldReads =
    carried.values.foldLeft(reads)((r, prefix) => r.merge(path(prefix)))

  private def stepPlan(
      plan: SparkPlan,
      sourcePath: SourceLookup,
      carriedIn: Map[ExprId, Seq[String]],
      reads: FieldReads): Option[(FieldReads, Boolean, Map[ExprId, Seq[String]])] = plan match {
    case p: ProjectExec =>
      Some(p.projectList.foldLeft((reads, false, Map.empty[ExprId, Seq[String]])) {
        case ((accReads, accHit, accCarried), expr) =>
          carryCandidate(expr, sourcePath) match {
            case Some((exprId, fullPath, indices)) =>
              val nextReads = mergeIndexReads(
                accReads.merge(pathTo(fullPath, Unread)), indices, sourcePath)
              (nextReads, true, accCarried.updated(exprId, fullPath))
            case None =>
              readsIn(expr, sourcePath) match {
                case Some(r) => (accReads.merge(r), true, accCarried)
                case None => (accReads, accHit, accCarried)
              }
          }
      })

    case g: GenerateExec =>
      val passthrough = g.requiredChildOutput.flatMap(a =>
        carriedIn.get(a.exprId).map(a.exprId -> _)).toMap
      val (genReads, genHit, genCarried) = explodedArrayTarget(g)
        .flatMap { case (genChild, elemAttr) =>
          accessPath(genChild, sourcePath).map { case (fullPath, indices) =>
            val elemHasStruct = hasStruct(elemAttr.dataType)
            val leaf = if (elemHasStruct) Unread else All
            val nextReads = mergeIndexReads(
              reads.merge(pathTo(fullPath, leaf)), indices, sourcePath)
            val elemCarried = if (elemHasStruct) {
              Map(elemAttr.exprId -> fullPath)
            } else {
              Map.empty[ExprId, Seq[String]]
            }
            (nextReads, true, elemCarried)
          }
        }
        .getOrElse {
          readsIn(g.generator, sourcePath) match {
            case Some(r) => (reads.merge(r), true, Map.empty[ExprId, Seq[String]])
            case None => (reads, false, Map.empty[ExprId, Seq[String]])
          }
        }
      Some((genReads, genHit, passthrough ++ genCarried))

    case f: FilterExec =>
      val (nextReads, hit) = mergeExprReads(reads, Seq(f.condition), sourcePath)
      val nextCarried = f.output.flatMap(a => carriedIn.get(a.exprId).map(a.exprId -> _)).toMap
      Some((nextReads, hit, nextCarried))

    case s: SortExec =>
      // SortOrder.children also includes sameOrderExpressions, which are not evaluated.
      val (nextReads, hit) = mergeExprReads(reads, s.sortOrder.map(_.child), sourcePath)
      val nextCarried = s.output.flatMap(a => carriedIn.get(a.exprId).map(a.exprId -> _)).toMap
      Some((nextReads, hit, nextCarried))

    case a: BaseAggregateExec =>
      val exprs = a.groupingExpressions ++ a.aggregateExpressions ++ a.resultExpressions
      val (nextReads, hit) = mergeExprReads(reads, exprs, sourcePath)
      Some((nextReads, hit, Map.empty))

    case _ => None
  }

  private def carryCandidate(
      expr: Expression,
      sourcePath: SourceLookup): Option[(ExprId, Seq[String], Seq[Expression])] = expr match {
    case a @ Alias(child, _) if hasStruct(child.dataType) =>
      accessPath(child, sourcePath).map { case (names, indices) => (a.exprId, names, indices) }
    case attr: Attribute if hasStruct(attr.dataType) =>
      sourcePath(attr).map(names => (attr.exprId, names, Seq.empty))
    case _ => None
  }

  private def explodedArrayTarget(g: GenerateExec): Option[(Expression, Attribute)] =
    g.generator match {
      case e: Explode
          if e.child.dataType.isInstanceOf[ArrayType] && g.generatorOutput.size == 1 =>
        Some((e.child, g.generatorOutput.head))
      case p: PosExplode
          if p.child.dataType.isInstanceOf[ArrayType] && g.generatorOutput.size == 2 =>
        Some((p.child, g.generatorOutput(1)))
      case _ => None
    }

  @tailrec
  private def hasStruct(dt: DataType): Boolean = dt match {
    case _: StructType => true
    case ArrayType(elemType, _) => hasStruct(elemType)
    case _ => false
  }

  @tailrec
  private def planChain(
      planMeta: SparkPlanMeta[_],
      acc: List[SparkPlan] = Nil): List[SparkPlan] = {
    val next = planMeta.wrapped.asInstanceOf[SparkPlan] :: acc
    planMeta.parent match {
      case Some(p: SparkPlanMeta[_]) => planChain(p, next)
      case _ => next.reverse
    }
  }

  @tailrec
  private def planMetaOf(meta: RapidsMeta[_, _, _]): Option[SparkPlanMeta[_]] =
    meta.parent match {
      case Some(p: SparkPlanMeta[_]) => Some(p)
      case Some(p) => planMetaOf(p)
      case None => None
    }

  private def mergeExprReads(
      base: FieldReads,
      exprs: Seq[Expression],
      sourcePath: SourceLookup): (FieldReads, Boolean) =
    exprs.foldLeft((base, false)) { case ((accReads, accHit), expr) =>
      readsIn(expr, sourcePath) match {
        case Some(r) => (accReads.merge(r), true)
        case None => (accReads, accHit)
      }
    }

  private def mergeIndexReads(
      base: FieldReads,
      indices: Seq[Expression],
      sourcePath: SourceLookup): FieldReads =
    indices.foldLeft(base) { (r, index) =>
      readsIn(index, sourcePath).map(r.merge).getOrElse(r)
    }

  @tailrec
  private def shallowReadsIn(
      target: Expression,
      sourcePath: SourceLookup): Option[FieldReads] = target match {
    // Projecting a field from each element preserves the array's offsets and validity.
    case g: GetArrayStructFields => shallowReadsIn(g.child, sourcePath)
    case _ if hasStruct(target.dataType) =>
      accessPath(target, sourcePath).map { case (names, indices) =>
        mergeIndexReads(pathTo(names, Unread), indices, sourcePath)
      }
    case _ => None
  }

  private def readsInChildren(expr: Expression, sourcePath: SourceLookup): Option[FieldReads] = {
    val (reads, hit) = mergeExprReads(Unread, expr.children, sourcePath)
    if (hit) Some(reads) else None
  }

  private def readsIn(expr: Expression, sourcePath: SourceLookup): Option[FieldReads] = expr match {
    case IsNull(child) =>
      shallowReadsIn(child, sourcePath).orElse(readsInChildren(expr, sourcePath))
    case IsNotNull(child) =>
      shallowReadsIn(child, sourcePath).orElse(readsInChildren(expr, sourcePath))
    case s: Size if s.child.dataType.isInstanceOf[ArrayType] =>
      shallowReadsIn(s.child, sourcePath).orElse(readsInChildren(expr, sourcePath))
    case _ =>
      accessPath(expr, sourcePath) match {
        case Some((names, indices)) =>
          Some(mergeIndexReads(path(names), indices, sourcePath))
        case None =>
          readsInChildren(expr, sourcePath)
      }
  }

  /**
   * The field names that `expr` reads from a tracked source through field and element accesses,
   * with the index expressions of those accesses, or None when `expr` is not such an access.
   */
  private def accessPath(
      expr: Expression,
      sourcePath: SourceLookup): Option[(Seq[String], Seq[Expression])] =
    sourcePath(expr).map(prefix => (prefix, Seq.empty)).orElse {
      expr match {
        case g: GetStructField =>
          accessPath(g.child, sourcePath).map { case (names, indices) =>
            (names :+ g.child.dataType.asInstanceOf[StructType](g.ordinal).name, indices)
          }
        case g: GetArrayStructFields =>
          accessPath(g.child, sourcePath).map { case (names, indices) =>
            val elementStruct = g.child.dataType.asInstanceOf[ArrayType].elementType
              .asInstanceOf[StructType]
            (names :+ elementStruct(g.ordinal).name, indices)
          }
        // An array element has the fields of the array's element type.
        case g: GetArrayItem =>
          accessPath(g.child, sourcePath).map { case (names, indices) =>
            (names, indices :+ g.ordinal)
          }
        case e: ElementAt if e.left.dataType.isInstanceOf[ArrayType] =>
          accessPath(e.left, sourcePath).map { case (names, indices) =>
            (names, indices :+ e.right)
          }
        case _ => None
      }
    }
}
