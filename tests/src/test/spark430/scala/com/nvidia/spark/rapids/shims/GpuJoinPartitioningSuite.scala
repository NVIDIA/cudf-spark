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
{"spark":["430"],"carryForward":"sameMinor"}
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims

import com.nvidia.spark.rapids.{CoalesceReadOption, GpuBuildLeft, GpuShuffledHashJoinExec,
  GpuShuffledSymmetricHashJoinExec}
import org.mockito.Mockito.{doReturn, spy}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.AttributeReference
import org.apache.spark.sql.catalyst.optimizer.BuildLeft
import org.apache.spark.sql.catalyst.plans.Inner
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioning, KeyedPartitioning,
  Partitioning, PartitioningCollection}
import org.apache.spark.sql.execution.{LocalTableScanExec, SparkPlan}
import org.apache.spark.sql.execution.joins.ShuffledHashJoinExec
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.IntegerType

class GpuJoinPartitioningSuite extends AnyFunSuite {
  private val a = AttributeReference("a", IntegerType, nullable = false)()
  private val b = AttributeReference("b", IntegerType, nullable = false)()

  private def plan(attr: AttributeReference, partitioning: Partitioning): SparkPlan = {
    val child = spy(LocalTableScanExec(Seq(attr), Nil, None))
    doReturn(partitioning).when(child).outputPartitioning
    child
  }

  for (symmetric <- Seq(false, true); nested <- Seq(false, true);
      leftMarked <- Seq(false, true); rightMarked <- Seq(false, true)) {
    test(s"keyed inner join matches CPU with symmetric=$symmetric nested=$nested " +
        s"leftMarked=$leftMarked rightMarked=$rightMarked") {
      val leftKeys = GpuJoinPartitioningTestShim.withUnknownKeys(
        KeyedPartitioning(Seq(a), Vector(InternalRow(1), InternalRow(2))), leftMarked)
      val rightKeys = GpuJoinPartitioningTestShim.withUnknownKeys(
        KeyedPartitioning(Seq(b), Vector(InternalRow(1), InternalRow(2))), rightMarked)
      assert(leftKeys.partitionKeys == rightKeys.partitionKeys)
      assert(!(leftKeys.partitionKeys eq rightKeys.partitionKeys))
      val rightPartitioning = if (nested) {
        PartitioningCollection(Seq(rightKeys, HashPartitioning(Seq(b), 2)))
      } else {
        rightKeys
      }
      val left = plan(a, leftKeys)
      val right = plan(b, rightPartitioning)
      val readOption = CoalesceReadOption(new SQLConf())
      val gpu = if (symmetric) {
        GpuShuffledSymmetricHashJoinExec(Inner, Seq(a), Seq(b), None, left, right,
          isGpuShuffle = false, gpuBatchSizeBytes = 1024L, partitionNumAmplification = 1.0,
          readOption = readOption, isSkewJoin = false)(Seq(a), Seq(b))
      } else {
        GpuShuffledHashJoinExec(Seq(a), Seq(b), Inner, GpuBuildLeft, None, left, right,
          readOption, isSkewJoin = false)(Seq(a), Seq(b))
      }
      val cpu = ShuffledHashJoinExec(Seq(a), Seq(b), Inner, BuildLeft, None, left, right)
      assert(gpu.outputPartitioning == cpu.outputPartitioning)
      val keyed = PartitioningCollection.flatten(gpu.outputPartitioning).collect {
        case key: KeyedPartitioning => key
      }
      assert(keyed.size == 2)
      assert(keyed.forall(_.partitionKeys eq keyed.head.partitionKeys))
      assert(keyed.forall(_.mayContainUnknownPartitionKeys == (leftMarked && rightMarked)))
    }
  }
}
