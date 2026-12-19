/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.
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

import java.util.PriorityQueue
import java.util.concurrent.locks.{Condition, ReentrantLock}

import scala.collection.JavaConverters.asScalaIteratorConverter

import org.apache.spark.sql.rapids.GpuTaskMetrics

class PrioritySemaphore[T](
    maxPermitsProvider: () => Long,
    val maxConcurrentGpuTasksLimit: Int)(implicit ordering: Ordering[T]) {

  def this(maxPermits: Long, maxConcurrentGpuTasksLimit: Int)(implicit ordering: Ordering[T]) =
    this(() => maxPermits, maxConcurrentGpuTasksLimit)

  def maxPermits: Long = maxPermitsProvider()
  // This lock is used to generate condition variables, which affords us the flexibility to notify
  // specific threads at a time. If we use the regular synchronized pattern, we have to either
  // notify randomly, or if we try creating condition variables not tied to a shared lock, they
  // won't work together properly, and we see things like deadlocks.
  private val lock = new ReentrantLock()
  private var occupiedSlots: Long = 0
  private var currentConcurrentGpuTasksNum: Long = 0

  private case class ThreadInfo(priority: T,
                                condition: Condition,
                                computeNumPermits: () => Long,
                                wasOnGpuBefore: () => Boolean,
                                taskId: Long) {
    var signaled: Boolean = false
    var permitsUsed: Long = 0
  }

  // use task id as tie breaker when priorities are equal (both are 0 because never hold lock)
  private val priorityComp = Ordering.by[ThreadInfo, T](_.priority).reverse.
    thenComparing((a, b) => a.taskId.compareTo(b.taskId))

  // We expect a relatively small number of threads to be contending for this lock at any given
  // time, therefore we are not concerned with the insertion/removal time complexity.
  private val waitingQueue: PriorityQueue[ThreadInfo] =
    new PriorityQueue[ThreadInfo](priorityComp)

  private def snapshotPermitsAndMax(computePermits: () => Long): (Long, Long) = {
    val maxBefore = maxPermits
    val requested = computePermits()
    val maxAfter = maxPermits
    if (maxAfter == maxBefore) (requested, maxAfter) else (computePermits(), maxPermits)
  }

  def tryAcquire(numPermits: Long,
                 priority: T,
                 wasOnGpuBefore: () => Boolean,
                 taskAttemptId: Long): Boolean = {
    tryAcquireWithPermits(() => numPermits, priority, wasOnGpuBefore, taskAttemptId).isDefined
  }

  private[rapids] def tryAcquireWithPermits(
      computePermits: () => Long,
      priority: T,
      wasOnGpuBefore: () => Boolean,
      taskAttemptId: Long): Option[Long] = {
    lock.lock()
    try {
      val (numPermits, currentMaxPermits) = snapshotPermitsAndMax(computePermits)
      if (waitingQueue.size() > 0 &&
        priorityComp.compare(
          waitingQueue.peek(),
          ThreadInfo(priority, null, computePermits, wasOnGpuBefore, taskAttemptId)
        ) < 0) {
        None
      } else if (!canAcquire(numPermits, currentMaxPermits)) {
        None
      } else {
        commitAcquire(numPermits)
        Some(numPermits)
      }
    } finally {
      lock.unlock()
    }
  }

  def acquire(computePermits: () => Long, wasOnGpuBefore: () => Boolean,
              priority: T, taskAttemptId: Long): Long = {
    lock.lock()
    try {
      val acquired = tryAcquireWithPermits(computePermits, priority, wasOnGpuBefore, taskAttemptId)
      if (acquired.isEmpty) {
        val condition = lock.newCondition()
        val info = ThreadInfo(priority, condition, computePermits, wasOnGpuBefore, taskAttemptId)
        try {
          waitingQueue.add(info)
          // only count tasks that had held semaphore before,
          // so they're very likely to have remaining data on GPU
          GpuTaskMetrics.get.recordOnGpuTasksWaitingNumber(
            waitingQueue.iterator().asScala.count(_.wasOnGpuBefore()))

          while (!info.signaled) {
            info.condition.await()
          }
          info.permitsUsed
        } catch {
          case e: Exception =>
            waitingQueue.remove(info)
            if (info.signaled) {
              release(info.permitsUsed)
            }
            throw e
        }
      } else {
        acquired.get
      }
    } finally {
      lock.unlock()
    }
  }

  private def commitAcquire(numPermits: Long): Unit = {
    occupiedSlots += numPermits
    currentConcurrentGpuTasksNum += 1
    // Report current concurrent tasks to GpuTaskMetrics, let it handle max tracking
    GpuTaskMetrics.get.recordConcurrentGpuTasks(currentConcurrentGpuTasksNum)
  }

  private[rapids] def adjustOccupiedPermits(delta: Long): Unit = {
    lock.lock()
    try { occupiedSlots += delta } finally { lock.unlock() }
  }

  def release(numPermits: Long): Unit = {
    lock.lock()
    try {
      occupiedSlots -= numPermits
      currentConcurrentGpuTasksNum -= 1
      wakeUpWaiters()
    } finally {
      lock.unlock()
    }
  }

  private[rapids] def wakeUpWaiters(): Unit = {
    lock.lock()
    try {
      // acquire and wakeup for all threads that now have enough permits
      var done = false
      while (!done && waitingQueue.size() > 0) {
        val nextThread = waitingQueue.peek()
        val (threadPermits, currentMaxPermits) =
          snapshotPermitsAndMax(nextThread.computeNumPermits)
        if (canAcquire(threadPermits, currentMaxPermits)) {
          val popped = waitingQueue.poll()
          assert(popped eq nextThread)
          commitAcquire(threadPermits)
          nextThread.signaled = true
          nextThread.permitsUsed = threadPermits
          nextThread.condition.signal()
        } else {
          done = true
        }
      }
    } finally {
      lock.unlock()
    }
  }

  private def canAcquire(numPermits: Long, currentMaxPermits: Long): Boolean = {
    val hasPermits = occupiedSlots + numPermits <= currentMaxPermits
    val withinTaskLimit = maxConcurrentGpuTasksLimit <= 0 ||
      currentConcurrentGpuTasksNum < maxConcurrentGpuTasksLimit
    hasPermits && withinTaskLimit
  }
}
