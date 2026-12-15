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
{"spark":["500"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.shims

import scala.collection.mutable.ArrayBuffer
import scala.reflect.ClassTag

import com.nvidia.spark.rapids.{GpuSemaphore, ScalableTaskCompletion, SparkPlanMeta}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}

import org.apache.spark.{Aggregator, Partition, Partitioner, PipelinedShuffleDependency, ShuffleDependency, SparkEnv, TaskContext}
import org.apache.spark.rdd.{RDD, ShuffleReducePartitionMapping}
import org.apache.spark.serializer.Serializer
import org.apache.spark.shuffle.{ShuffleReader, ShuffleWriteProcessor}
import org.apache.spark.shuffle.streaming.StreamingShuffleManager
import org.apache.spark.sql.catalyst.plans.physical.RangePartitioning
import org.apache.spark.sql.execution.{CoalescedMapperPartitionSpec, CoalescedPartitionSpec, PartialMapperPartitionSpec, PartialReducerPartitionSpec, ShufflePartitionSpec}
import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec
import org.apache.spark.sql.execution.metric.{SQLMetric, SQLShuffleReadMetricsReporter}
import org.apache.spark.sql.rapids.{GpuRoundRobinShuffleRetry, GpuShuffleDependency}
import org.apache.spark.sql.rapids.execution.ShuffledBatchRDDPartition
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuPipelinedShuffleDependency[K: ClassTag, V: ClassTag, C: ClassTag](
    rdd: RDD[_ <: Product2[K, V]], partitioner: Partitioner, val sparkTypes: Array[DataType],
    serializer: Serializer = SparkEnv.get.serializer, keyOrdering: Option[Ordering[K]] = None,
    aggregator: Option[Aggregator[K, V, C]] = None, mapSideCombine: Boolean = false,
    shuffleWriterProcessor: ShuffleWriteProcessor = new ShuffleWriteProcessor,
    val metrics: Map[String, SQLMetric] = Map.empty)
  extends PipelinedShuffleDependency[K, V, C](
    rdd, partitioner, serializer, keyOrdering, aggregator, mapSideCombine, shuffleWriterProcessor) {
  private[rapids] var roundRobinRetryGuard: Option[GpuRoundRobinShuffleRetry] = None
  override def toString: String = "GPU Pipelined Shuffle Dependency"
}

trait PipelinedShuffleRddMixin extends ShuffleReducePartitionMapping {
  protected def pipelinedPartitionSpecs: Array[ShufflePartitionSpec]

  override def reducePartitionIndex(partitionIndex: Int): Option[Int] = {
    val specs = pipelinedPartitionSpecs
    if (partitionIndex < 0 || partitionIndex >= specs.length) None
    else specs(partitionIndex) match {
      case CoalescedPartitionSpec(start, end, _) if end - start == 1 => Some(start)
      case PartialReducerPartitionSpec(reducerIndex, _, _, _) => Some(reducerIndex)
      case _ => None
    }
  }
}

object PipelinedShuffleShims {
  def unsupportedPipelinedReasons(shuffle: ShuffleExchangeExec): Seq[String] = {
    if (!shuffle.pipelined) return Nil
    val reasons = new ArrayBuffer[String](2)
    val managerOpt = Option(SparkEnv.get).flatMap(env => Option(env.pipelinedShuffleManager))
    if (!managerOpt.exists(_.isInstanceOf[StreamingShuffleManager])) {
      val mgrName = managerOpt.map(_.getClass.getName).getOrElse("none")
      reasons += s"pipelined shuffle on GPU requires StreamingShuffleManager, found $mgrName"
    }
    if (shuffle.outputPartitioning.isInstanceOf[RangePartitioning]) {
      reasons += "pipelined range shuffle is not supported on GPU"
    }
    reasons.toSeq
  }

  def tagPipelinedShuffleForGpu(
      meta: SparkPlanMeta[ShuffleExchangeExec],
      shuffle: ShuffleExchangeExec): Unit = {
    if (shuffle.pipelined) {
      val reasons = unsupportedPipelinedReasons(shuffle)
      if (reasons.nonEmpty) reasons.foreach(meta.willNotWorkOnGpu)
      else meta.willNotWorkOnGpu("pipelined shuffle SQL exchange is not yet enabled on GPU")
    }
  }

  def isPipelinedDependency(dependency: ShuffleDependency[_, _, _]): Boolean =
    dependency.isInstanceOf[PipelinedShuffleDependency[_, _, _]]

  private[rapids] def markReaderSubmitted(
      dependency: ShuffleDependency[_, _, _]): Unit = dependency match {
    case gpuDep: GpuShuffleDependency[_, _, _] =>
      gpuDep.roundRobinRetryGuard.foreach(_.markReaderSubmitted())
    case pipeDep: GpuPipelinedShuffleDependency[_, _, _] =>
      pipeDep.roundRobinRetryGuard.foreach(_.markReaderSubmitted())
    case _ =>
  }

  def getReaderAndPartSize(
      split: Partition,
      context: TaskContext,
      dependency: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch],
      sqlMetricsReporter: SQLShuffleReadMetricsReporter):
      (ShuffleReader[Nothing, Nothing], Long) = {
    val manager = SparkEnv.get.shuffleManagerFor(dependency)
    val handle = dependency.shuffleHandle
    val reader = split.asInstanceOf[ShuffledBatchRDDPartition].spec match {
      case CoalescedPartitionSpec(start, end, _) =>
        manager.getReader(handle, start, end, context, sqlMetricsReporter)
      case PartialReducerPartitionSpec(rIdx, sMap, eMap, _) =>
        manager.getReader(handle, sMap, eMap, rIdx, rIdx + 1, context, sqlMetricsReporter)
      case s: PartialMapperPartitionSpec =>
        manager.getReader(handle, s.mapIndex, s.mapIndex + 1,
          s.startReducerIndex, s.endReducerIndex, context, sqlMetricsReporter)
      case s: CoalescedMapperPartitionSpec =>
        manager.getReader(handle, s.startMapIndex, s.endMapIndex,
          0, s.numReducers, context, sqlMetricsReporter)
    }
    (reader.asInstanceOf[ShuffleReader[Nothing, Nothing]], 0L)
  }

  def wrapReaderBatchIterator(
      dependency: ShuffleDependency[Int, ColumnarBatch, ColumnarBatch],
      context: TaskContext,
      iter: Iterator[ColumnarBatch]): Iterator[ColumnarBatch] = {
    if (!isPipelinedDependency(dependency)) return iter
    new Iterator[ColumnarBatch] {
      private var pendingBatch: ColumnarBatch = null
      private var exhausted: Boolean = false
      private val cleanupHandle = Option(context).map { tc =>
        ScalableTaskCompletion.onTaskCompletion(tc) {
          val batch = pendingBatch
          pendingBatch = null
          if (batch != null) withResource(batch)(_ => ())
        }
      }

      override def hasNext: Boolean = {
        if (pendingBatch == null && !exhausted) {
          GpuSemaphore.releaseIfNecessary(context)
          if (iter.hasNext) {
            pendingBatch = iter.next()
          } else {
            exhausted = true
            cleanupHandle.foreach(_.removeCallback())
            GpuSemaphore.releaseIfNecessary(context)
          }
        }
        pendingBatch != null
      }

      override def next(): ColumnarBatch = {
        if (!hasNext) throw new NoSuchElementException("Walked off of the end...")
        val batch = pendingBatch; pendingBatch = null
        closeOnExcept(batch) { _ =>
          GpuSemaphore.acquireIfNecessary(context)
          batch
        }
      }
    }
  }
}
