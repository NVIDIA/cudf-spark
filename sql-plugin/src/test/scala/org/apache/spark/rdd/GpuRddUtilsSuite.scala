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
package org.apache.spark.rdd

import scala.reflect.ClassTag

import com.nvidia.spark.rapids.NoopMetric
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{HashPartitioner, SparkConf, SparkContext, TaskContext}
import org.apache.spark.internal.config.EVENT_LOG_CALLSITE_LONG_FORM
import org.apache.spark.util.CallSite

object GpuRddUtilsSuite {
  private val multiplyWithPartitionMeta: (TaskContext, Int, Iterator[Int]) => Iterator[(Int, Int)] =
    (tc, pid, it) => {
      require(tc != null, "TaskContext must not be null")
      require(tc.partitionId() == pid, s"Expected pid $pid, got ${tc.partitionId()}")
      it.map(v => (pid, v * 10))
    }

  private val passthroughPairs:
      (TaskContext, Int, Iterator[(Int, Int)]) => Iterator[(Int, Int)] =
    (_, _, it) => it
}

class GpuRddUtilsSuite extends AnyFunSuite with BeforeAndAfterAll {

  private var sc: SparkContext = _

  override def beforeAll(): Unit = {
    super.beforeAll()
    val conf = new SparkConf(false)
      .setMaster("local[1]")
      .setAppName("GpuRddUtilsSuite")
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

  private def inScope[T](body: => T): T =
    RDDOperationScope.withScope(sc, "op", allowNesting = false, ignoreParent = true)(body)

  private def timingSite(input: RDD[Int]): CallSite =
    GpuRddUtils.newTimingRDD(input, NoopMetric, Nil).creationSite

  test("timing labels apply only to a map created in the current scope") {
    val unscopedMap = GpuRddUtils.mapPartitionsNoClean(
      sc.parallelize(Seq(1)), (_: TaskContext, _: Int, it: Iterator[Int]) => it)
    assert(unscopedMap.scope.isEmpty)
    assert(timingSite(unscopedMap).longForm.contains("GpuOpTimeTrackingRDD"))

    val scopedMap = inScope {
      val source = sc.parallelize(Seq(1))
      val mapped = source.map(_ + 1)
      val subclass = new MapPartitionsRDD[Int, Int](source, (_, _, it) => it) {}
      assert(subclass.scope == mapped.scope)

      val labeled = timingSite(mapped)
      assert(labeled.shortForm == s"Timing for ${mapped.creationSite.shortForm}")
      assert(labeled.longForm.startsWith(s"Timing wrapper for RDD ${mapped.id};"))
      assert(labeled.longForm.endsWith(mapped.creationSite.longForm))
      assert(timingSite(source).longForm.contains("GpuOpTimeTrackingRDD"))
      assert(timingSite(subclass).longForm.contains("GpuOpTimeTrackingRDD"))
      assert(timingSite(unscopedMap).longForm.contains("GpuOpTimeTrackingRDD"))
      // A different scope can have the same name.
      inScope {
        assert(timingSite(mapped).longForm.contains("GpuOpTimeTrackingRDD"))
      }
      mapped
    }
    assert(scopedMap.scope.nonEmpty)
    assert(timingSite(scopedMap).longForm.contains("GpuOpTimeTrackingRDD"))
  }

  test("timing wrappers honor explicit call sites and long-form event logging") {
    inScope {
      val input = sc.parallelize(Seq(1)).map(_ + 1)
      Seq(
        CallSite("caller", "trace"),
        CallSite("caller", null),
        CallSite(null, "trace")
      ).foreach { caller =>
        sc.setCallSite(caller)
        try {
          val site = timingSite(input)
          if (caller.shortForm != null) {
            assert(site.shortForm == caller.shortForm)
          } else {
            assert(!site.shortForm.startsWith("Timing for "))
          }
          if (caller.longForm != null) {
            assert(site.longForm == caller.longForm)
          } else {
            assert(site.longForm.contains("GpuOpTimeTrackingRDD"))
          }
          assert(sc.getLocalProperty(CallSite.SHORT_FORM) == caller.shortForm)
          assert(sc.getLocalProperty(CallSite.LONG_FORM) == caller.longForm)
        } finally {
          sc.clearCallSite()
        }
      }
      sc.conf.set(EVENT_LOG_CALLSITE_LONG_FORM, true)
      try {
        assert(timingSite(input).longForm.contains("GpuOpTimeTrackingRDD"))
      } finally {
        sc.conf.remove(EVENT_LOG_CALLSITE_LONG_FORM)
      }
    }
  }

  test("timing wrappers clear temporary call site on constructor failure") {
    inScope {
      val input = sc.parallelize(Seq(1)).map(_ + 1)
      intercept[NullPointerException] {
        GpuRddUtils.newTimingRDD[Int](input, NoopMetric, Nil)(null: ClassTag[Int])
      }
      assert(sc.getLocalProperty(CallSite.SHORT_FORM) == null)
      assert(sc.getLocalProperty(CallSite.LONG_FORM) == null)
    }
  }

  test("mapPartitionsNoClean executes with TaskContext, partition id, and preservesPartitioning") {
    val base = sc.parallelize(Seq(1, 2, 3, 4), 2)
    assert(base.scope.nonEmpty)
    val mapped = GpuRddUtils.mapPartitionsNoClean(base, GpuRddUtilsSuite.multiplyWithPartitionMeta)
    assert(mapped.scope.isEmpty)
    val collected = mapped.collect()
    assert(collected.map(_._2).sorted.sameElements(Array(10, 20, 30, 40)))
    assert(collected.map(_._1).toSet == Set(0, 1))

    val partitioner = new HashPartitioner(2)
    val partitioned = sc.parallelize(Seq((1, 10), (2, 20)), 2).partitionBy(partitioner)
    val dropped = GpuRddUtils.mapPartitionsNoClean(
      partitioned,
      GpuRddUtilsSuite.passthroughPairs,
      preservesPartitioning = false)
    assert(dropped.scope.isEmpty)
    assert(dropped.partitioner.isEmpty)

    val preserved = GpuRddUtils.mapPartitionsNoClean(
      partitioned,
      GpuRddUtilsSuite.passthroughPairs,
      preservesPartitioning = true)
    assert(preserved.scope.isEmpty)
    assert(preserved.partitioner.contains(partitioner))
    assert(preserved.collect().sorted.sameElements(Array((1, 10), (2, 20))))

    intercept[NullPointerException] {
      GpuRddUtils.mapPartitionsNoClean[Int, Int](null, (_, _, it) => it)
    }
    intercept[NullPointerException] {
      GpuRddUtils.mapPartitionsNoClean[Int, Int](base, null)
    }
  }
}
