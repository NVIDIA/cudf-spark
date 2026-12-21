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

import java.nio.file.Files
import java.util.concurrent.atomic.AtomicInteger

import com.nvidia.spark.rapids.shims.ShimLeafExecNode
import org.apache.commons.io.{FileUtils => CommonsFileUtils}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{Partition, SparkConf, SparkContext, TaskContext}
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.Attribute
import org.apache.spark.sql.rapids.GpuTaskMetrics
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.storage.StorageLevel

object GpuTaskMetricsRegistrationRDDSuite {
  private val persistComputeCalls = new AtomicInteger(0)
  private val checkpointComputeCalls = new AtomicInteger(0)

  private class DummyPartition(override val index: Int) extends Partition

  private class CountingBatchRDD(
      sc: SparkContext,
      numPartitions: Int,
      locs: Seq[String],
      counterKey: String,
      emitBatch: Boolean,
      recordSemHoldNs: Long = 0L) extends RDD[ColumnarBatch](sc, Nil) {

    override def compute(split: Partition, context: TaskContext): Iterator[ColumnarBatch] = {
      if (counterKey == "persist") {
        persistComputeCalls.incrementAndGet()
      } else if (counterKey == "checkpoint") {
        checkpointComputeCalls.incrementAndGet()
      }
      if (recordSemHoldNs > 0L) {
        GpuTaskMetrics.get.addSemaphoreHoldingTime(recordSemHoldNs)
      }
      if (emitBatch) {
        Iterator.single(new ColumnarBatch(Array.empty, 1))
      } else {
        Iterator.empty
      }
    }

    override def getPartitions: Array[Partition] =
      Array.tabulate(numPartitions)(new DummyPartition(_))

    override def getPreferredLocations(split: Partition): Seq[String] =
      locs.map(loc => s"$loc-${split.index}")
  }

  private case class TestGpuLeafExec(
      @transient parent: RDD[ColumnarBatch]) extends ShimLeafExecNode with GpuExec {
    override def output: Seq[Attribute] = Nil

    override lazy val allMetrics: Map[String, GpuMetric] = Map.empty

    override protected def doExecute(): RDD[InternalRow] =
      throw new UnsupportedOperationException("Row execution is not supported")

    override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] = parent
  }
}

class GpuTaskMetricsRegistrationRDDSuite extends AnyFunSuite with BeforeAndAfterAll {

  private var sc: SparkContext = _

  override def beforeAll(): Unit = {
    super.beforeAll()
    val conf = new SparkConf(false)
      .setMaster("local[1]")
      .setAppName("GpuTaskMetricsRegistrationRDDSuite")
      .set("spark.ui.enabled", "false")
      .set("spark.driver.host", "127.0.0.1")
      .set("spark.driver.bindAddress", "127.0.0.1")
    sc = new SparkContext(conf)
  }

  override def afterAll(): Unit = {
    try {
      if (sc != null) {
        sc.stop()
      }
    } finally {
      super.afterAll()
    }
  }

  test("preserves parent partitions, preferred locations, and registers GpuTaskMetrics on tasks") {
    val taskMetrics = new GpuTaskMetrics()
    taskMetrics.register(sc)
    val parent = new GpuTaskMetricsRegistrationRDDSuite.CountingBatchRDD(
      sc,
      numPartitions = 2,
      locs = Seq("hostA", "hostB"),
      counterKey = "none",
      emitBatch = true,
      recordSemHoldNs = 42L)
    val wrapped = new GpuTaskMetricsRegistrationRDD(parent, taskMetrics)

    assert(wrapped.partitions.length == 2)
    assert(wrapped.preferredLocations(wrapped.partitions(0)) == Seq("hostA-0", "hostB-0"))
    assert(wrapped.preferredLocations(wrapped.partitions(1)) == Seq("hostA-1", "hostB-1"))

    assert(wrapped.count() == 2L)
    assert(taskMetrics.getSemaphoreHoldingTime == 84L)
  }

  test("uses parent iterator so persisted parent RDDs are cached and not recomputed") {
    GpuTaskMetricsRegistrationRDDSuite.persistComputeCalls.set(0)
    val taskMetrics = new GpuTaskMetrics()
    taskMetrics.register(sc)
    val parent = new GpuTaskMetricsRegistrationRDDSuite.CountingBatchRDD(
      sc,
      numPartitions = 2,
      locs = Nil,
      counterKey = "persist",
      emitBatch = true).persist(StorageLevel.MEMORY_ONLY)
    try {
      val wrapped = new GpuTaskMetricsRegistrationRDD(parent, taskMetrics)
      assert(wrapped.count() == 2L)
      assert(GpuTaskMetricsRegistrationRDDSuite.persistComputeCalls.get() == 2)
      assert(wrapped.count() == 2L)
      assert(GpuTaskMetricsRegistrationRDDSuite.persistComputeCalls.get() == 2)
    } finally {
      parent.unpersist(blocking = true)
    }
  }

  test("uses parent iterator so checkpointed parent RDDs read from checkpoint") {
    GpuTaskMetricsRegistrationRDDSuite.checkpointComputeCalls.set(0)
    val taskMetrics = new GpuTaskMetrics()
    taskMetrics.register(sc)
    val checkpointDir = Files.createTempDirectory("gpu-task-metrics-rdd-ckpt").toFile
    try {
      sc.setCheckpointDir(checkpointDir.getAbsolutePath)
      val parent = new GpuTaskMetricsRegistrationRDDSuite.CountingBatchRDD(
        sc,
        numPartitions = 2,
        locs = Nil,
        counterKey = "checkpoint",
        emitBatch = false)
      parent.checkpoint()
      assert(parent.count() == 0L)
      val callsAfterCheckpoint = GpuTaskMetricsRegistrationRDDSuite.checkpointComputeCalls.get()
      assert(callsAfterCheckpoint > 0)

      val wrapped = new GpuTaskMetricsRegistrationRDD(parent, taskMetrics)
      assert(wrapped.count() == 0L)
      assert(
        GpuTaskMetricsRegistrationRDDSuite.checkpointComputeCalls.get() == callsAfterCheckpoint)
    } finally {
      CommonsFileUtils.deleteQuietly(checkpointDir)
    }
  }

  test("GpuExec.executeColumnarRDD wraps with task metrics RDD only when metrics are set") {
    val taskMetrics = new GpuTaskMetrics()
    taskMetrics.register(sc)
    val parent = new GpuTaskMetricsRegistrationRDDSuite.CountingBatchRDD(
      sc,
      numPartitions = 2,
      locs = Seq("hostA", "hostB"),
      counterKey = "none",
      emitBatch = true,
      recordSemHoldNs = 42L)

    val execWithMetrics = GpuTaskMetricsRegistrationRDDSuite.TestGpuLeafExec(parent)
    execWithMetrics.setTaskMetrics(taskMetrics)
    val wrapped = execWithMetrics.doExecuteColumnar()
    assert(wrapped.isInstanceOf[GpuTaskMetricsRegistrationRDD])
    assert(wrapped.partitions.length == 2)
    assert(wrapped.preferredLocations(wrapped.partitions(0)) == Seq("hostA-0", "hostB-0"))
    assert(wrapped.preferredLocations(wrapped.partitions(1)) == Seq("hostA-1", "hostB-1"))
    assert(wrapped.count() == 2L)
    assert(taskMetrics.getSemaphoreHoldingTime == 84L)

    val execWithoutMetrics = GpuTaskMetricsRegistrationRDDSuite.TestGpuLeafExec(parent)
    val unwrapped = execWithoutMetrics.doExecuteColumnar()
    assert(unwrapped eq parent)
    assert(!unwrapped.isInstanceOf[GpuTaskMetricsRegistrationRDD])
    assert(unwrapped.count() == 2L)
    assert(taskMetrics.getSemaphoreHoldingTime == 84L)
  }
}
