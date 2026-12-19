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

package com.nvidia.spark.rapids

import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeSet, Expression}
import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Partial}
import org.apache.spark.sql.catalyst.plans.{FullOuter, InnerLike, LeftAnti, LeftOuter, LeftSemi, RightOuter}
import org.apache.spark.sql.catalyst.plans.physical.{Partitioning, PartitioningCollection, SinglePartition, UnknownPartitioning}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.rapids.execution.{GpuBroadcastHashJoinExec, GpuHashJoinOutput, JoinOutputColumns}

object JoinOutputAnalysis {
  def prune(plan: SparkPlan): SparkPlan = plan.transformUp {
    case project: GpuProjectExec =>
      project.withNewChildren(Seq(pruneChild(project.child, project.references)))
    case agg: GpuHashAggregateExec
        if agg.aggregateExpressions.forall(a => a.mode == Partial || a.mode == Complete) =>
      agg.withNewChildren(Seq(pruneChild(agg.child, agg.references)))
  }

  private def pruneChild(child: SparkPlan, required: AttributeSet): SparkPlan = child match {
    case filter: GpuFilterExec =>
      filter.withNewChildren(Seq(pruneChild(filter.child, required ++ filter.references)))
    case join: GpuHashJoinOutput =>
      join.joinType match {
        case _: InnerLike | LeftOuter | RightOuter | FullOuter | LeftSemi | LeftAnti =>
          val columns = JoinOutputColumns(
            indices(join.left.output, required),
            join.joinType match {
              case LeftSemi | LeftAnti => None
              case _ => indices(join.right.output, required)
            })
          if (columns == JoinOutputColumns()) {
            join
          } else {
            val pruned = join match {
              case j: GpuBroadcastHashJoinExec if !j.isNullAwareAntiJoin =>
                j.copy(gatherOutputColumns = columns)
              case j: GpuShuffledHashJoinExec =>
                j.copy(gatherOutputColumns = columns)(j.cpuLeftKeys, j.cpuRightKeys)
              case j: GpuShuffledSymmetricHashJoinExec =>
                j.copy(gatherOutputColumns = columns)(j.cpuLeftKeys, j.cpuRightKeys)
              case j: GpuShuffledAsymmetricHashJoinExec =>
                j.copy(gatherOutputColumns = columns)(
                  j.cpuLeftKeys, j.cpuRightKeys, j.magnificationThreshold)
              case _ => join
            }
            if (pruned ne join) {
              pruned.copyTagsFrom(join)
            }
            pruned
          }
        case _ => join
      }
    case _ => child
  }

  private def indices(output: Seq[Attribute], required: AttributeSet): Option[Seq[Int]] = {
    val kept = output.zipWithIndex.collect { case (attr, index) if required.contains(attr) =>
      index
    }
    if (kept.size < output.size) Some(kept) else None
  }

  def restrictPartitioning(partitioning: Partitioning, output: AttributeSet): Partitioning = {
    def valid(p: Partitioning): Seq[Partitioning] = p match {
      case xs: PartitioningCollection => xs.partitionings.flatMap(valid)
      case e: Expression if e.references.subsetOf(output) => Seq(p)
      case SinglePartition | _: UnknownPartitioning => Seq(p)
      case _ => Seq.empty
    }
    valid(partitioning) match {
      case Seq() => UnknownPartitioning(partitioning.numPartitions)
      case Seq(one) => one
      case many => PartitioningCollection(many)
    }
  }
}
