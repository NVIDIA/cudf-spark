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

import java.util.Objects

import scala.reflect.ClassTag

import com.nvidia.spark.rapids.{GpuMetric, GpuOpTimeTrackingRDD}

import org.apache.spark.{SparkContext, TaskContext}
import org.apache.spark.internal.config.EVENT_LOG_CALLSITE_LONG_FORM
import org.apache.spark.util.CallSite

object GpuRddUtils {
  /**
   * Constructs a MapPartitionsRDD directly without invoking Spark's ClosureCleaner or
   * RDDOperationScope.withScope. Callers MUST pass a closure defined inside a top-level
   * object/companion helper that does not capture any enclosing SparkPlan or non-serializable
   * instance.
   */
  def mapPartitionsNoClean[T: ClassTag, U: ClassTag](
      rdd: RDD[T],
      f: (TaskContext, Int, Iterator[T]) => Iterator[U],
      preservesPartitioning: Boolean = false): RDD[U] = {
    Objects.requireNonNull(rdd, "rdd must not be null")
    Objects.requireNonNull(f, "f must not be null")
    new MapPartitionsRDD[U, T](rdd, f, preservesPartitioning)
  }

  /** Label only the timing wrapper, never the work that builds its input. */
  def newTimingRDD[T: ClassTag](
      input: RDD[T],
      opTime: GpuMetric,
      descendantTimes: Seq[GpuMetric]): RDD[T] = {
    def wrap() = new GpuOpTimeTrackingRDD(input, opTime, descendantTimes)
    def canLabel(sc: SparkContext): Boolean =
      sc.getLocalProperty(CallSite.SHORT_FORM) == null &&
        sc.getLocalProperty(CallSite.LONG_FORM) == null &&
        !sc.conf.get(EVENT_LOG_CALLSITE_LONG_FORM) &&
        input.scope.exists(_.toJson == sc.getLocalProperty(SparkContext.RDD_SCOPE_KEY))

    // Spark calls input.context in the RDD constructor. A subclass could run arbitrary code.
    if (input.getClass == classOf[MapPartitionsRDD[_, _]] &&
        input.creationSite != null && canLabel(input.sparkContext)) {
      val sc = input.sparkContext
      val site = input.creationSite
      try {
        sc.setCallSite(CallSite(s"Timing for ${site.shortForm}",
          s"Timing wrapper for RDD ${input.id}; parent creation site:\n${site.longForm}"))
        wrap()
      } finally {
        sc.clearCallSite()
      }
    } else {
      wrap()
    }
  }

  /**
   * Caches Spark's thread-local CallSite for the duration of `body` so nested RDD
   * constructors reuse it instead of repeatedly capturing full JVM stack traces.
   *
   * `body` must execute synchronously on the calling thread: Spark local properties are
   * inherited by child threads, whereas restoration in `finally` only applies to the calling
   * thread.
   */
  def withCachedCallSite[T](sc: SparkContext)(body: => T): T = {
    if (sc == null) {
      body
    } else {
      val shortKey = CallSite.SHORT_FORM
      val longKey = CallSite.LONG_FORM
      val prevShort = sc.getLocalProperty(shortKey)
      val prevLong = sc.getLocalProperty(longKey)
      if (prevShort != null && prevLong != null) {
        body
      } else {
        val cs = sc.getCallSite()
        try {
          sc.setLocalProperty(shortKey, cs.shortForm)
          sc.setLocalProperty(longKey, cs.longForm)
          body
        } finally {
          sc.setLocalProperty(shortKey, prevShort)
          sc.setLocalProperty(longKey, prevLong)
        }
      }
    }
  }
}
