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
{"spark":["330","350","400","420"],"carryForward":"all"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.shims

import com.nvidia.spark.rapids.SparkPlanMeta

import org.apache.spark.{Partition, ShuffleDependency, TaskContext}
import org.apache.spark.shuffle.ShuffleReader
import org.apache.spark.sql.execution.ShufflePartitionSpec
import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec
import org.apache.spark.sql.execution.metric.SQLShuffleReadMetricsReporter
import org.apache.spark.sql.rapids.GpuShuffleDependency
import org.apache.spark.sql.vectorized.ColumnarBatch

trait PipelinedShuffleRddMixin {
  protected def pipelinedPartitionSpecs: Array[ShufflePartitionSpec]
}

object PipelinedShuffleShims {
  def unsupportedPipelinedReasons(shuffle: ShuffleExchangeExec): Seq[String] = Nil
  def tagPipelinedShuffleForGpu(
      meta: SparkPlanMeta[ShuffleExchangeExec], shuffle: ShuffleExchangeExec): Unit = {}
  def isPipelinedDependency(dependency: ShuffleDependency[_, _, _]): Boolean = false

  private[rapids] def markReaderSubmitted(
      dependency: ShuffleDependency[_, _, _]): Unit = dependency match {
    case gpuDep: GpuShuffleDependency[_, _, _] =>
      gpuDep.roundRobinRetryGuard.foreach(_.markReaderSubmitted())
    case _ =>
  }

  def getReaderAndPartSize(
      split: Partition, context: TaskContext,
      dependency: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch],
      sqlMetricsReporter: SQLShuffleReadMetricsReporter): (ShuffleReader[Nothing, Nothing], Long) =
    throw new UnsupportedOperationException("Pipelined shuffle requires Spark 5.0+")

  def wrapReaderBatchIterator(
      dependency: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch],
      context: TaskContext, iter: Iterator[ColumnarBatch]): Iterator[ColumnarBatch] = iter
}
