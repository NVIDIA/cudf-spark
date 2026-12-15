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

import ai.rapids.cudf.{JCudfSerialization, Table}
import com.nvidia.spark.rapids.{AcquireFailed, GpuColumnarBatchSerializer, GpuColumnVector, GpuDeviceManager, GpuMetric, GpuOverrides, GpuSemaphore, NoopMetric, RapidsConf, ScalableTaskCompletion, SemaphoreAcquired, SerializedTableColumn}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsConf.ShuffleKudoMode
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{HashPartitioner, SparkEnv, TaskContext}
import org.apache.spark.rdd.RDD
import org.apache.spark.shuffle.local.pipelined.PipelinedChannelShuffleManager
import org.apache.spark.shuffle.streaming.StreamingShuffleManager
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{Ascending, AttributeReference, ExprId, SortOrder}
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioning, RangePartitioning}
import org.apache.spark.sql.execution.{CoalescedMapperPartitionSpec, CoalescedPartitionSpec, LocalTableScanExec, PartialMapperPartitionSpec, PartialReducerPartitionSpec, ShufflePartitionSpec}
import org.apache.spark.sql.execution.exchange.{ENSURE_REQUIREMENTS, ShuffleExchangeExec}
import org.apache.spark.sql.execution.metric.{SQLMetrics, SQLShuffleReadMetricsReporter, SQLShuffleWriteMetricsReporter}
import org.apache.spark.sql.rapids.GpuRoundRobinShuffleRetry
import org.apache.spark.sql.rapids.execution.{ShuffledBatchRDD, TrampolineUtil}
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types.{DataType, IntegerType}
import org.apache.spark.sql.vectorized.ColumnarBatch

object PipelinedShuffleShimsSuite {
  def intBatch(vals: Int*): ColumnarBatch =
    withResource(new Table.TestBuilder().column(vals.map(Int.box): _*).build()) { tbl =>
      GpuColumnVector.from(tbl, Array[DataType](IntegerType))
    }
}

class PipelinedShuffleShimsSuite extends AnyFunSuite with BeforeAndAfterEach {
  import PipelinedShuffleShimsSuite.intBatch

  override def afterEach(): Unit = {
    TaskContext.unset(); ScalableTaskCompletion.reset(); GpuSemaphore.shutdown()
    TrampolineUtil.cleanupAnyExistingSession(); super.afterEach()
  }

  private def withSpark(mgr: String)(f: SparkSession => Unit): Unit = {
    val spark = SparkSession.builder().master("local[4]").appName("PipelinedShuffleShimsSuite")
      .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .config(RapidsConf.ALLOW_MULTIPLE_JARS.key, "ALWAYS")
      .config(RapidsConf.CONCURRENT_GPU_TASKS.key, "2")
      .config(RapidsConf.RMM_ALLOC_FRACTION.key, "0.10")
      .config("spark.cudf.memory.gpu.minAllocFraction", "0.01")
      .config("spark.cudf.memory.gpu.maxAllocFraction", "0.20")
      .config("spark.shuffle.manager.incremental", mgr)
      .config("spark.ui.enabled", "false").getOrCreate()
    try { f(spark) } finally { spark.stop() }
  }

  test("partition mapping and pipelined eligibility guards") {
    val specs: Array[ShufflePartitionSpec] = Array(
      CoalescedPartitionSpec(3, 4), CoalescedPartitionSpec(4, 6),
      PartialReducerPartitionSpec(7, 0, 2, 0L), PartialMapperPartitionSpec(0, 0, 2),
      CoalescedMapperPartitionSpec(0, 2, 4))
    val mixin = new PipelinedShuffleRddMixin {
      override protected def pipelinedPartitionSpecs: Array[ShufflePartitionSpec] = specs
    }
    assert(Seq(-1, 0, 1, 2, 3, 4, 5).map(mixin.reducePartitionIndex) ==
      Seq(None, Some(3), None, Some(7), None, None, None))

    val attr = AttributeReference("a", IntegerType, nullable = false)(ExprId(1))
    val leaf = LocalTableScanExec(Seq(attr), Nil, None)
    val pipeHash = ShuffleExchangeExec(
      HashPartitioning(Seq(attr), 2), leaf, ENSURE_REQUIREMENTS, pipelined = true)
    withSpark(classOf[PipelinedChannelShuffleManager].getName) { spark =>
      assert(PipelinedShuffleShims.unsupportedPipelinedReasons(pipeHash)
        .exists(_.contains("requires StreamingShuffleManager")))
      val meta = GpuOverrides.wrapPlan(pipeHash, new RapidsConf(spark.sessionState.conf), None)
      meta.tagForGpu()
      assert(!meta.canThisBeReplaced)
    }
    withSpark(classOf[StreamingShuffleManager].getName) { spark =>
      val conf = new RapidsConf(spark.sessionState.conf)
      assert(PipelinedShuffleShims.unsupportedPipelinedReasons(pipeHash).isEmpty)
      val pipeRange = ShuffleExchangeExec(
        RangePartitioning(Seq(SortOrder(attr, Ascending)), 2),
        leaf, ENSURE_REQUIREMENTS, pipelined = true)
      assert(PipelinedShuffleShims.unsupportedPipelinedReasons(pipeRange)
        .contains("pipelined range shuffle is not supported on GPU"))
      val pipeMeta = GpuOverrides.wrapPlan(pipeHash, conf, None)
      pipeMeta.tagForGpu()
      assert(!pipeMeta.canThisBeReplaced)
      val regMeta = GpuOverrides.wrapPlan(pipeHash.copy(pipelined = false), conf, None)
      regMeta.tagForGpu()
      assert(regMeta.canThisBeReplaced)
    }
  }

  test("StreamingShuffleManager RDD routing, semaphore release, and prefetched batch cleanup") {
    withSpark(classOf[StreamingShuffleManager].getName) { spark =>
      val sc = spark.sparkContext
      sc.setLocalProperty("spark.sql.execution.id", "101")
      val mapRdd = sc.parallelize(0 until 2, 2).mapPartitionsWithIndex { (mIdx, _) =>
        val tc = TaskContext.get()
        val batches = (0 until 2).map { bIdx =>
          GpuSemaphore.acquireIfNecessary(tc)
          (bIdx, intBatch(mIdx * 10 + bIdx * 2, mIdx * 10 + bIdx * 2 + 1))
        }
        GpuSemaphore.releaseIfNecessary(tc)
        tc.addTaskCompletionListener[Unit](_ => batches.foreach(p => withResource(p._2)(_ => ())))
        batches.iterator
      }
      val ser = new GpuColumnarBatchSerializer(
        Map.empty[String, GpuMetric].withDefaultValue(NoopMetric),
        Array(IntegerType), ShuffleKudoMode.CPU, useKudo = false, kudoMeasureBufferCopy = false)
      val writeMetrics = SQLShuffleWriteMetricsReporter.createShuffleWriteMetrics(sc)
      val dep = new GpuPipelinedShuffleDependency[Int, ColumnarBatch, ColumnarBatch](
        mapRdd.asInstanceOf[RDD[Product2[Int, ColumnarBatch]]], new HashPartitioner(2),
        Array(IntegerType), ser,
        shuffleWriterProcessor = ShuffleExchangeExec.createShuffleWriteProcessor(writeMetrics))
      assert(SparkEnv.get.shuffleManagerFor(dep).isInstanceOf[StreamingShuffleManager])
      val guard = new GpuRoundRobinShuffleRetry
      dep.roundRobinRetryGuard = Some(guard)
      val readMetrics = SQLShuffleReadMetricsReporter.createShuffleReadMetrics(sc) ++
        Seq(GpuMetric.NUM_PARTITIONS, GpuMetric.PARTITION_SIZE).map(n =>
          n -> SQLMetrics.createMetric(sc, n))
      val shuffled = new ShuffledBatchRDD(dep, readMetrics)
      assert(shuffled.preferredLocations(shuffled.partitions(0)).isEmpty)
      val rows = shuffled.mapPartitionsWithIndex { (rIdx, it) =>
        val buf = new ArrayBuffer[(Int, Int)]()
        while (it.hasNext) {
          withResource(it.next()) { cb =>
            val col = cb.column(0).asInstanceOf[SerializedTableColumn]
            withResource(JCudfSerialization.readTableFrom(col.header, col.hostBuffer)) { p =>
              withResource(p.getTable.getColumn(0).copyToHost()) { h =>
                (0 until cb.numRows()).foreach(i => buf += ((rIdx, h.getInt(i.toLong))))
              }
            }
          }
        }
        buf.iterator
      }.collect().sorted
      assert(guard.hasSubmittedReader)
      assert(rows.toSeq == Seq((0, 0), (0, 1), (0, 10), (0, 11), (1, 2), (1, 3), (1, 12), (1, 13)))

      GpuDeviceManager.setRmmTaskInitEnabled(false)
      GpuSemaphore.shutdown(); GpuSemaphore.initialize(1)
      val (t1, t2) = (new MockTaskContext(1L, 0), new MockTaskContext(2L, 1))
      GpuSemaphore.acquireIfNecessary(t1)
      val (b1, b2, b3) = (intBatch(7), intBatch(8), intBatch(9))
      val wrapped = PipelinedShuffleShims.wrapReaderBatchIterator(dep, t1, Iterator(b1, b2, b3))
      assert(wrapped.hasNext && GpuSemaphore.tryAcquire(t2) == SemaphoreAcquired)
      GpuSemaphore.releaseIfNecessary(t2)
      withResource(wrapped.next()) { _ =>
        assert(GpuSemaphore.tryAcquire(t2).isInstanceOf[AcquireFailed])
      }
      assert(wrapped.hasNext)
      GpuSemaphore.acquireIfNecessary(t2)
      Thread.currentThread().interrupt()
      try { intercept[InterruptedException](wrapped.next()) } finally {
        Thread.interrupted(); GpuSemaphore.releaseIfNecessary(t2)
      }
      assert(b2.column(0).asInstanceOf[GpuColumnVector].getBase.getRefCount == 0)
      assert(wrapped.hasNext)
      ScalableTaskCompletion.reset()
      assert(b3.column(0).asInstanceOf[GpuColumnVector].getBase.getRefCount == 0)
    }
  }
}
