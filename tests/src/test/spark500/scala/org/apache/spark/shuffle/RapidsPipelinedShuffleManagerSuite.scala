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
package org.apache.spark.shuffle

import com.nvidia.spark.rapids.ShimLoader
import com.nvidia.spark.rapids.spark500.{RapidsPipelinedShuffleManager, RapidsShuffleManager}
import org.mockito.Mockito.{verify, when}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.{Dependency, HashPartitioner, Partition, PipelinedShuffleDependency,
  ShuffleDependency, SparkConf, SparkContext, TaskContext}
import org.apache.spark.rdd.ShuffledRDD
import org.apache.spark.shuffle.streaming.StreamingShuffleHandle
import org.apache.spark.sql.rapids.execution.TrampolineUtil

class RapidsPipelinedShuffleManagerSuite extends AnyFunSuite {
  test("Spark routes by dependency and runs a blocking shuffle after a pipelined round trip") {
    TrampolineUtil.cleanupAnyExistingSession()
    val conf = new SparkConf(false)
      .setMaster("local[4]") // Two writers and two readers must run concurrently.
      .setAppName("dual-shuffle-managers")
      .set("spark.ui.enabled", "false")
      .set("spark.driver.host", "127.0.0.1")
      .set("spark.driver.bindAddress", "127.0.0.1")
      .set("spark.shuffle.streaming.writerConnectionTimeout", "15s")
      .set("spark.shuffle.manager", ShimLoader.getRapidsShuffleManagerClass)
      .set("spark.shuffle.manager.incremental", ShimLoader.getRapidsPipelinedShuffleManagerClass)
    val sc = new SparkContext(conf)
    try {
      val env = sc.env
      val blocking = env.blockingShuffleManager
      val pipelined = env.pipelinedShuffleManager
      assert(blocking.isInstanceOf[RapidsShuffleManager])
      assert(pipelined.isInstanceOf[RapidsPipelinedShuffleManager])
      assert(env.shuffleBlockResolver.contains(blocking.shuffleBlockResolver))
      assert(pipelined.usesStreamingShuffleOutputTracker)
      assert(env.streamingShuffleOutputTracker.isDefined)

      val input = sc.parallelize(Seq(1 -> 2, 1 -> 3, 2 -> 4), 2)
      val sums = input.reduceByKey(_ + _)
      val regular = sums.dependencies.head.asInstanceOf[ShuffleDependency[Int, Int, Int]]
      val stream = new PipelinedShuffleDependency[Int, Int, Int](input, new HashPartitioner(2))
      assert(env.shuffleManagerFor(regular) eq blocking)
      assert(env.shuffleManagerFor(stream) eq pipelined)
      assert(!regular.shuffleHandle.isInstanceOf[StreamingShuffleHandle[_, _, _]])
      val handle = stream.shuffleHandle.asInstanceOf[StreamingShuffleHandle[Int, Int, Int]]
      assert(handle.shuffleId == stream.shuffleId)
      assert(handle.dependency eq stream)

      val error = intercept[IllegalArgumentException] {
        pipelined.registerShuffle(regular.shuffleId, regular)
      }
      assert(error.getMessage.contains("requires a PipelinedShuffleDependency"))

      val shuffled = new ShuffledRDD[Int, Int, Int](input, stream.partitioner) {
        override def getDependencies: Seq[Dependency[_]] = List(stream)
        // Pipelined outputs have no materialized map blocks to locate.
        override def getPreferredLocations(split: Partition): Seq[String] = Nil
      }
      sc.setLocalProperty("spark.sql.execution.id", "1")
      try {
        val partitions = shuffled.glom().collect().map(_.sorted.toList).toList
        assert(partitions == List(List(2 -> 4), List(1 -> 2, 1 -> 3)))
      } finally {
        sc.setLocalProperty("spark.sql.execution.id", null)
        env.unregisterShuffleFromAllManagers(stream.shuffleId)
      }
      assert(sums.collect().toMap == Map(1 -> 5, 2 -> 4))
    } finally {
      sc.stop()
    }
  }

  test("the executor proxy preserves writer identity and both reader ranges") {
    val transport = mock[PipelinedShuffleManager]
    val manager = new RapidsPipelinedShuffleManagerBase(transport) {}
    val handle = mock[ShuffleHandle]
    val context = mock[TaskContext]
    val writes = mock[ShuffleWriteMetricsReporter]
    val reads = mock[ShuffleReadMetricsReporter]
    val writer = mock[ShuffleWriter[Int, Int]]
    val reader = mock[ShuffleReader[Int, Int]]
    val mapId = Int.MaxValue.toLong + 1
    when(transport.getWriter[Int, Int](handle, mapId, context, writes)).thenReturn(writer)
    when(transport.getReader[Int, Int](handle, 2, 5, 7, 8, context, reads)).thenReturn(reader)

    assert(manager.getWriter[Int, Int](handle, mapId, context, writes) eq writer)
    assert(manager.getReader[Int, Int](handle, 2, 5, 7, 8, context, reads) eq reader)
  }

  test("the proxy forwards transport capabilities, run boundaries and cleanup") {
    val transport = mock[PipelinedShuffleManager]
    val manager = new RapidsPipelinedShuffleManagerBase(transport) {}
    when(transport.usesStreamingShuffleOutputTracker).thenReturn(false)
    when(transport.requiresDetachedRecords).thenReturn(true)
    when(transport.supportsLiveReducePartitionHints).thenReturn(true)
    when(transport.holdsShuffle(23)).thenReturn(true)
    when(transport.unregisterShuffle(23)).thenReturn(true)

    assert(!manager.usesStreamingShuffleOutputTracker())
    assert(manager.requiresDetachedRecords())
    assert(manager.supportsLiveReducePartitionHints())
    manager.startRun(17)
    verify(transport).startRun(17)
    assert(manager.holdsShuffle(23))
    assert(manager.unregisterShuffle(23))
    assert(!manager.unregisterShuffle(24))
    verify(transport).unregisterShuffle(24)
    manager.endRun(17)
    verify(transport).endRun(17)
    manager.stop()
    verify(transport).stop()
  }
}
