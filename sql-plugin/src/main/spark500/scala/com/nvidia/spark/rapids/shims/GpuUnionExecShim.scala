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
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims

import com.nvidia.spark.rapids.GpuMetric

import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeMap, Expression}
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioningLike, KeyedPartitioning, Partitioning, PartitioningCollection, SinglePartition, UnknownPartitioning}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Spark 5.0 implementation of union for GpuUnionExec.
 *
 * Uses partitioner-aware union (SPARK-52921) which groups partitions at corresponding
 * indices across child RDDs for co-locatable partitionings (SinglePartition and
 * HashPartitioningLike), and concatenates child partitions via sc.union for
 * UnknownPartitioning and merged KeyedPartitioning.
 *
 * Mirrors Spark 5.0 UnionExec behavior:
 * - KeyedPartitioning: Merges compatible KeyedPartitionings via KeyedPartitioning.concat
 *   when all children report KeyedPartitioning with matching expressions, key types, and
 *   mergeable marked-key metadata.
 * - SPARK-58317: Flattens each child's PartitioningCollection, intersects the
 *   index-co-locatable candidates (SinglePartition and HashPartitioningLike), and
 *   returns UnknownPartitioning(0), the single common candidate, or a PartitioningCollection.
 * - SPARK-58819 & SPARK-61211: Maps every child's partitioning (including the first child)
 *   directly to union output attributes using AttributeMap (keyed by ExprId) before comparison,
 *   dropping partitioning members whose attributes are not in the child's outputSet.
 */
object GpuUnionExecShim {
  def unionColumnarRdds(
      sc: SparkContext,
      rdds: Seq[RDD[ColumnarBatch]],
      outputPartitioning: Partitioning,
      numOutputRows: GpuMetric,
      numOutputBatches: GpuMetric): RDD[ColumnarBatch] = {
    if (outputPartitioning.isInstanceOf[UnknownPartitioning] ||
        outputPartitioning.isInstanceOf[KeyedPartitioning]) {
      sc.union(rdds).map { batch =>
        numOutputBatches += 1
        numOutputRows += batch.numRows
        batch
      }
    } else {
      val nonEmptyRdds = rdds.filter(!_.partitions.isEmpty)
      new GpuPartitionerAwareUnionRDD(sc, nonEmptyRdds, outputPartitioning.numPartitions,
        numOutputRows, numOutputBatches)
    }
  }

  /**
   * Returns the output partitionings of the children, with the attributes converted to this
   * union's output attributes at the same position using AttributeMap (keyed by ExprId).
   * Members referencing attributes absent from child.outputSet are dropped (SPARK-61211).
   */
  private def prepareOutputPartitioning(
      children: Seq[SparkPlan],
      unionOutput: Seq[Attribute]): Seq[Partitioning] = {
    children.map { child =>
      child.outputPartitioning match {
        case p: Expression =>
          val attributeMap = AttributeMap(child.output.zip(unionOutput))
          if (p.references.subsetOf(child.outputSet)) {
            remapPartitioning(p, attributeMap)
          } else {
            PartitioningCollection.flatten(p).filter {
              case e: Expression => e.references.subsetOf(child.outputSet)
              case _ => true
            } match {
              case Seq() => UnknownPartitioning(p.numPartitions)
              case survivors =>
                PartitioningCollection.fromPartitionings(
                  survivors.map(remapPartitioning(_, attributeMap)))
            }
          }
        case p => p
      }
    }
  }

  private def remapPartitioning(
      partitioning: Partitioning,
      attributeMap: AttributeMap[Attribute]): Partitioning = {
    partitioning match {
      case pc: PartitioningCollection =>
        PartitioningCollection.fromPartitionings(
          pc.partitionings.map(remapPartitioning(_, attributeMap)))
      case e: Expression =>
        e.transform {
          case a: Attribute if attributeMap.contains(a) =>
            attributeMap(a)
        }.asInstanceOf[Partitioning]
      case other => other
    }
  }

  private def comparePartitioning(left: Partitioning, right: Partitioning): Boolean = {
    (left, right) match {
      case (SinglePartition, SinglePartition) => true
      case (l: HashPartitioningLike, r: HashPartitioningLike) => l == r
      case (l: KeyedPartitioning, r: KeyedPartitioning) =>
        l.expressions.length == r.expressions.length &&
          l.keyDataTypes == r.keyDataTypes &&
          l.expressions.zip(r.expressions).forall { case (le, re) => le.semanticEquals(re) }
      case _ => false
    }
  }

  private def canMergeMarkedKeys(kps: Seq[KeyedPartitioning]): Boolean = {
    val marked = kps.filter(_.mayContainUnknownPartitionKeys)
    if (marked.isEmpty) {
      true
    } else {
      val declared = marked.head.partitionKeys
      marked.tail.forall(_.partitionKeys == declared) &&
        (marked.size == 1 || marked.forall(_.unknownKeysRouted)) && {
          val unmarked = kps.filterNot(_.mayContainUnknownPartitionKeys)
          if (unmarked.isEmpty) {
            true
          } else {
            val declaredSet = declared.toSet
            unmarked.forall(_.partitionKeys.forall(declaredSet.contains))
          }
        }
    }
  }

  private def childOutputRepeatsExprId(children: Seq[SparkPlan]): Boolean = {
    children.exists { child =>
      val exprIds = child.output.map(_.exprId)
      exprIds.distinct.size < exprIds.size
    }
  }

  /**
   * Returns the output partitioning for GpuUnionExec.
   * Mirrors Spark 5.0's UnionExec.outputPartitioning behavior.
   */
  def getOutputPartitioning(
      children: Seq[SparkPlan],
      unionOutput: Seq[Attribute],
      conf: SQLConf): Partitioning = {
    if (children.isEmpty || childOutputRepeatsExprId(children)) {
      UnknownPartitioning(0)
    } else if (conf.getConf(SQLConf.UNION_OUTPUT_PARTITIONING)) {
      val partitionings = prepareOutputPartitioning(children, unionOutput)

      // Case A: every child is a single KeyedPartitioning. Merge keys via concatenation
      // (numPartitions = sum), which unionColumnarRdds executes with sc.union.
      if (partitionings.forall(_.isInstanceOf[KeyedPartitioning])) {
        val kps = partitionings.map(_.asInstanceOf[KeyedPartitioning])
        val headKp = kps.head
        val compatible = kps.forall(comparePartitioning(_, headKp)) && canMergeMarkedKeys(kps)
        if (compatible) {
          KeyedPartitioning.concat(kps)
        } else {
          UnknownPartitioning(0)
        }
      } else {
        // Case B: flatten each child's PartitioningCollection and intersect the
        // index-co-locatable candidates (SinglePartition and HashPartitioningLike).
        val candidateSets = partitionings.map { p =>
          PartitioningCollection.flatten(p).filter {
            case _: HashPartitioningLike => true
            case SinglePartition => true
            case _ => false
          }
        }

        val head = candidateSets.head
        val intersection = head.filter { c =>
          candidateSets.tail.forall(_.exists(comparePartitioning(c, _)))
        }

        intersection.distinct match {
          case Seq() => UnknownPartitioning(0)
          case Seq(p) => p
          case ps => PartitioningCollection.fromPartitionings(ps)
        }
      }
    } else {
      UnknownPartitioning(0)
    }
  }
}
