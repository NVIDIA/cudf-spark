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

package org.apache.spark.sql.rapids

import java.lang.reflect.Method
import java.util.{Map => JMap}
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantReadWriteLock

import scala.util.control.NonFatal

import org.apache.spark.SparkEnv
import org.apache.spark.broadcast.BroadcastManager
import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.execution.SerializeConcatHostBuffersDeserializeBatch
import org.apache.spark.storage.BroadcastBlockId

/**
 * Releases this executor's values of the GPU broadcasts that Spark's ContextCleaner cleaned,
 * which the UCX query-end reclaim's poll names. Spark keeps the one live value of each broadcast
 * it read in BroadcastManager.cachedValues, which holds it weakly, so the release finds the value
 * there and keeps none alive. A value that the release misses waits for its finalizer.
 *
 * Note: This file is placed in org.apache.spark.sql.rapids package to access the private[spark]
 * BroadcastManager.
 */
object GpuBroadcastReleaser extends Logging {
  // cachedValues is private[broadcast], so it is found at run time, which also keeps the
  // BroadcastManager of Databricks, whose source is not checked, out of the build
  private lazy val cachedValuesAccessor: Option[Method] =
    try {
      Some(classOf[BroadcastManager].getMethod("cachedValues"))
    } catch {
      case e: NoSuchMethodException =>
        logWarning("Spark's BroadcastManager has no cachedValues, so only their finalizers " +
          "free GPU broadcasts", e)
        None
    }

  // A release closes a value only while it holds this for reading, which it takes while the
  // reclaim endpoint is open. The endpoint's close takes it for writing, so that device shutdown
  // follows the last close, which can wait on locks that an interrupt does not end.
  private val closing = new ReentrantReadWriteLock()

  /**
   * Closes this executor's value of each broadcast, in order, until `isStopped` reads true. A
   * broadcast that this executor never read, or whose value its GC took, has none to close. A
   * value whose block is still in Spark's memory store stays open for its finalizer, since
   * evicting that block writes the value.
   *
   * @param broadcastIds the ids of the GPU broadcasts that Spark's ContextCleaner cleaned
   * @param isStopped the reclaim endpoint's closed check, which device shutdown waits for
   */
  def release(broadcastIds: Array[Long], isStopped: () => Boolean): Unit = {
    for (accessor <- cachedValuesAccessor; env <- Option(SparkEnv.get)) {
      val values = accessor.invoke(env.broadcastManager).asInstanceOf[JMap[Any, Any]]
      val ids = broadcastIds.iterator
      while (ids.hasNext && !isStopped()) {
        val id = ids.next()
        val blockId = BroadcastBlockId(id)
        values.get(blockId) match {
          case value: SerializeConcatHostBuffersDeserializeBatch =>
            // the driver reports a broadcast cleaned even when an executor's removal failed
            if (env.blockManager.memoryStore.contains(blockId)) {
              logDebug(s"GPU broadcast $id waits for its finalizer, since its block is in memory")
            } else {
              whileOpen(isStopped)(releaseOne(id, value))
            }
          case _ =>
        }
      }
    }
  }

  /** Runs `closeValue` holding `closing` for reading, unless the endpoint has closed. */
  private def whileOpen(isStopped: () => Boolean)(closeValue: => Unit): Unit = {
    // a try, since the endpoint takes it for writing only once it has closed
    if (closing.readLock().tryLock()) {
      try {
        if (!isStopped()) {
          closeValue
        }
      } finally {
        closing.readLock().unlock()
      }
    }
  }

  /**
   * Waits for each release that found the reclaim endpoint open to finish its close. The endpoint
   * calls this once its closed check reads true, right before device shutdown. Like the hash build
   * cache's close, it waits through interrupts, and keeps the interrupt status.
   */
  def awaitReleases(): Unit = {
    closing.writeLock().lock()
    closing.writeLock().unlock()
  }

  private def releaseOne(id: Long, value: SerializeConcatHostBuffersDeserializeBatch): Unit = {
    val startNanos = System.nanoTime()
    try {
      val (gpuBytes, hostBytes) = value.heldBytes
      value.closeInternal()
      logDebug(s"Released GPU broadcast $id: its GPU batch, $gpuBytes bytes, and its host copy, " +
        s"$hostBytes bytes, in ${TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNanos)} ms")
    } catch {
      // the driver names each broadcast once, so one failed close must not skip the rest
      case NonFatal(e) => logWarning(s"Failed to release GPU broadcast $id", e)
    }
  }
}
