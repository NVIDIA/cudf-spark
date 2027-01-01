/*
 * Copyright (c) 2023-2027, NVIDIA CORPORATION.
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

import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.LongAdder

import scala.collection.mutable

import ai.rapids.cudf.{DefaultHostMemoryAllocator, HostMemoryAllocator, HostMemoryBuffer, MemoryBuffer, PageableMemoryPool, PinnedMemoryPool, RawHostMemoryBufferAllocator}
import com.nvidia.spark.rapids.Arm.closeOnExcept
import com.nvidia.spark.rapids.HostAlloc.bookkeepHostMemoryFree
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.{BOOKKEEP_MEMORY, BOOKKEEP_MEMORY_CALLSTACK}
import com.nvidia.spark.rapids.jni.{CpuRetryOOM, RmmSpark}
import com.nvidia.spark.rapids.spill.SpillFramework

import org.apache.spark.TaskContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.GpuTaskMetrics

case class HostAllocResult(buffer: HostMemoryBuffer, isPinned: Boolean)

private abstract class HostAlloc(
    protected val nonPinnedLimit: Long,
    protected val pageableLimit: Long)
    extends HostMemoryAllocator with Logging {
  protected var currentNonPinnedAllocated: Long = 0L
  protected var currentPageableAllocated: Long = 0L
  protected var pendingNonPinnedAllocated: Long = 0L
  private val pinnedLimit: Long = PinnedMemoryPool.getTotalPoolSizeBytes
  // For now we are going to assume that we are the only ones calling into the pinned pool
  // That is not really true, but should be okay.
  private var currentPinnedAllocated: Long = 0L
  val isUnlimited: Boolean = nonPinnedLimit < 0
  private val isPinnedOnly = nonPinnedLimit == 0

  protected def usageBelowThresholdLocked(
      threshold: Double,
      additionalBytes: Long): Boolean = {
    if (isUnlimited) {
      threshold > 0.0
    } else {
      // Convert before summing so neither the demand nor the combined budget can wrap.
      val limit = pinnedLimit.toDouble + pageableLimit + nonPinnedLimit
      val projected = currentPinnedAllocated.toDouble + currentPageableAllocated +
        currentNonPinnedAllocated + pendingNonPinnedAllocated + additionalBytes
      limit > 0.0 && projected < threshold * limit
    }
  }

  def isUsageBelowThreshold(threshold: Double, additionalBytes: Long): Boolean = synchronized {
    usageBelowThresholdLocked(threshold, additionalBytes)
  }

  // Expose for usage ratio calculation
  def getCurrentAllocated: Long = synchronized {
    currentNonPinnedAllocated + currentPageableAllocated + currentPinnedAllocated +
      pendingNonPinnedAllocated
  }

  def getTotalLimit: Long = {
    if (isUnlimited) Long.MaxValue
    else pinnedLimit + pageableLimit + nonPinnedLimit
  }

  /**
   * A callback class so we know when a non-pinned host buffer was released
   */
  private class OnRawCloseCallback(ptr: Long, amount: Long)
      extends MemoryBuffer.EventHandler {
    override def onClosed(refCount: Int): Unit = {
      if (refCount == 0) {
        releaseRawAllocation(ptr, amount)
        if (BOOKKEEP_MEMORY) {
          bookkeepHostMemoryFree(ptr, amount)
        }
      }
    }
  }

  /**
   * A callback so we know when a pinned host buffer was released.
   */
  private class OnPinnedCloseCallback(ptr: Long, amount: Long) extends MemoryBuffer.EventHandler {
    override def onClosed(refCount: Int): Unit = {
      if (refCount == 0) {
        releasePinned(ptr, amount)
        if (BOOKKEEP_MEMORY) {
          bookkeepHostMemoryFree(ptr, amount)
        }
      }
    }
  }

  private def getHostAllocMetricsLogStr(metrics: GpuTaskMetrics): String = {
    Option(TaskContext.get()).map { context =>
      val taskId = context.taskAttemptId()
      val totalSize = metrics.getHostBytesAllocated
      val maxSize = metrics.getMaxHostBytesAllocated
      s"total size for task $taskId is $totalSize, max size is $maxSize"
    }.getOrElse("allocated memory outside of a task context")
  }

  private def releasePinned(ptr: Long, amount: Long): Unit = {
    synchronized {
      currentPinnedAllocated -= amount
    }
    val metrics = GpuTaskMetrics.get
    metrics.decHostBytesAllocated(amount, isPinned = true)
    logTrace(getHostAllocMetricsLogStr(metrics))
    RmmSpark.cpuDeallocate(ptr, amount)
  }

  protected final def releaseNonPinned(ptr: Long, amount: Long): Unit = {
    val metrics = GpuTaskMetrics.get
    metrics.decHostBytesAllocated(amount, isPinned = false)
    logTrace(getHostAllocMetricsLogStr(metrics))
    RmmSpark.cpuDeallocate(ptr, amount)
  }

  private def releaseRawAllocation(ptr: Long, amount: Long): Unit = {
    synchronized {
      currentNonPinnedAllocated -= amount
    }
    releaseNonPinned(ptr, amount)
  }

  private def tryAllocPinned(amount: Long): Option[HostMemoryBuffer] = {
    val ret = Option(PinnedMemoryPool.tryAllocate(amount))
    ret.foreach { b =>
      synchronized {
        currentPinnedAllocated += amount
      }
      HostAlloc.addEventHandler(b, new OnPinnedCloseCallback(b.getAddress, amount))
    }
    ret
  }

  protected final def trackPageableAllocation(amount: Long): Unit = synchronized {
    currentPageableAllocated += amount
  }

  protected final def releasePageableAllocation(ptr: Long, amount: Long): Unit = {
    synchronized {
      currentPageableAllocated -= amount
    }
    releaseNonPinned(ptr, amount)
  }

  protected final def bookkeepFree(ptr: Long, amount: Long): Unit = {
    bookkeepHostMemoryFree(ptr, amount)
  }

  /**
   * Reserve raw budget and, when `threshold` is set, verify projected usage under the same
   * monitor. Budget or threshold refusal returns None. Native allocation outside the monitor
   * also returns None when `declineRawRefusal` is set; a Java heap failure after native
   * allocation frees the native address and propagates.
   */
  protected def tryAllocNonPinned(
      amount: Long,
      declineRawRefusal: Boolean = false,
      threshold: Option[Double] = None): Option[HostMemoryBuffer] = {
    val permitted = synchronized {
      if (threshold.exists(t => !usageBelowThresholdLocked(t, amount))) {
        false
      } else if (isUnlimited || amount <= nonPinnedLimit - currentNonPinnedAllocated) {
        currentNonPinnedAllocated += amount
        true
      } else {
        false
      }
    }
    if (!permitted) return None
    allocateRawReserved(amount, declineRawRefusal)
  }

  /** Allocate a raw buffer whose budget is already reserved in `currentNonPinnedAllocated`. */
  protected final def allocateRawReserved(
      amount: Long,
      declineRawRefusal: Boolean): Option[HostMemoryBuffer] = {
    var buffer: HostMemoryBuffer = null
    try {
      buffer = RawHostMemoryBufferAllocator.allocateRaw(amount, declineRawRefusal)
      if (buffer == null) {
        synchronized { currentNonPinnedAllocated -= amount }
        None
      } else {
        val result = Some(buffer)
        HostAlloc.addEventHandler(buffer, new OnRawCloseCallback(buffer.getAddress, amount))
        result
      }
    } catch {
      case t: Throwable =>
        synchronized { currentNonPinnedAllocated -= amount }
        buffer.safeClose(t)
        throw t
    }
  }

  def tryAllocNonPinnedNoSpill(
      amount: Long,
      threshold: Option[Double] = None): Option[HostMemoryBuffer] = {
    if (!isUnlimited && amount > pageableLimit && amount > nonPinnedLimit) return None

    val isRecursive = RmmSpark.preCpuAlloc(amount, false)
    val result = try {
      tryAllocNonPinned(amount, true, threshold)
    } catch {
      case t: Throwable =>
        try RmmSpark.postCpuAllocFailed(false, false, isRecursive) catch {
          case hookFailure: Throwable => if (hookFailure ne t) t.addSuppressed(hookFailure)
        }
        throw t
    }
    result match {
      case Some(buffer) =>
        closeOnExcept(buffer) { _ =>
          postCpuAllocSuccess(buffer, amount, isPinned = false, blocking = false,
            isRecursive = isRecursive)
        }
      case None => RmmSpark.postCpuAllocFailed(true, false, isRecursive)
    }
    result
  }

  private def canNeverSucceed(amount: Long, preferPinned: Boolean): Boolean = synchronized {
    val pinnedFailed = (isPinnedOnly || preferPinned) && (amount > pinnedLimit)
    val nonPinnedFailed = isPinnedOnly || (amount > nonPinnedLimit)
    val pageableFailed = amount > pageableLimit
    !isUnlimited && pinnedFailed && nonPinnedFailed && pageableFailed
  }

  private def checkSize(amount: Long, preferPinned: Boolean): Unit = synchronized {
    if (canNeverSucceed(amount, preferPinned)) {
      throw new IllegalArgumentException(s"The amount requested $amount is larger than the " +
          s"maximum pool size ${math.max(math.max(pinnedLimit, pageableLimit), nonPinnedLimit)}")
    }
  }

  private def spillAndCheckRetry(allocSize: Long, retryCount: Long): Boolean = {
    // check arguments for good measure
    require(allocSize >= 0,
      s"spillAndCheckRetry invoked with invalid allocSize $allocSize")

    require(retryCount >= 0,
      s"spillAndCheckRetry invoked with invalid retryCount $retryCount")

    val store = SpillFramework.stores.hostStore
    val totalSize: Long = synchronized {
      currentPinnedAllocated + currentPageableAllocated + currentNonPinnedAllocated
    }

    val attemptMsg = if (retryCount > 0) {
      s"Attempt $retryCount"
    } else {
      "First attempt"
    }

    val amountSpilled = store.spill(allocSize)

    if (amountSpilled == 0) {
      val shouldRetry = store.numHandles > 0
      val exhaustedMsg = s"Host store exhausted, unable to allocate $allocSize bytes. " +
          s"Total host allocated is $totalSize bytes. $attemptMsg."
      if (!shouldRetry) {
        logWarning(exhaustedMsg)
      } else {
        logWarning(s"$exhaustedMsg Attempting a retry.")
      }
      shouldRetry
    } else {
      logInfo(s"Spilled $amountSpilled bytes from the host store")
      true
    }
  }

  private def postCpuAllocSuccess(
      buffer: HostMemoryBuffer,
      amount: Long,
      isPinned: Boolean,
      blocking: Boolean,
      isRecursive: Boolean): Unit = {
    val metrics = GpuTaskMetrics.get
    metrics.incHostBytesAllocated(amount, isPinned)
    if (BOOKKEEP_MEMORY) {
      HostAlloc.bookkeepHostMemoryAlloc(buffer.getAddress, amount)
    }
    // Check retry coverage for host memory allocation
    AllocationRetryCoverageTracker.checkHostAllocation()
    logTrace(getHostAllocMetricsLogStr(metrics))
    RmmSpark.postCpuAllocSuccess(buffer.getAddress, amount, blocking, isRecursive)
  }

  private def tryAllocInternal(amount: Long,
      preferPinned: Boolean,
      blocking: Boolean): (Option[HostMemoryBuffer], Boolean) = {
    var retryCount = 0L
    var ret = Option.empty[HostAllocResult]
    var shouldRetry = false
    var shouldRetryInternal = true
    val isRecursive = RmmSpark.preCpuAlloc(amount, blocking)
    var allocAttemptFinishedWithoutException = false
    try {
      do {
        ret = (
          if (preferPinned) {
            tryAllocPinned(amount).map(HostAllocResult(_, isPinned = true))
          } else {
            tryAllocNonPinned(amount).map(HostAllocResult(_, isPinned = false))
          }).orElse {
          if (preferPinned) {
            tryAllocNonPinned(amount).map(HostAllocResult(_, isPinned = false))
          } else {
            tryAllocPinned(amount).map(HostAllocResult(_, isPinned = true))
          }
        }
        if (ret.isEmpty) {
          // We could not make it work so try and spill enough to make it work
          shouldRetryInternal = spillAndCheckRetry(amount, retryCount)
          if (shouldRetryInternal) {
            retryCount += 1
          }
        }
      } while(ret.isEmpty && shouldRetryInternal && retryCount < 10)
      allocAttemptFinishedWithoutException = true
    } finally {
      ret match {
        case Some(HostAllocResult(buffer, isPinned)) =>
          postCpuAllocSuccess(buffer, amount, isPinned, blocking, isRecursive)
        case None =>
          // shouldRetry should indicate if spill did anything for us and we should try again.
          shouldRetry = RmmSpark.postCpuAllocFailed(allocAttemptFinishedWithoutException,
            blocking, isRecursive)
      }
    }
    (ret.map(_.buffer), shouldRetry)
  }

  def tryAlloc(amount: Long, preferPinned: Boolean = true): Option[HostMemoryBuffer] = {
    if (canNeverSucceed(amount, preferPinned)) {
      return None
    }
    var shouldRetry = true
    var ret = Option.empty[HostMemoryBuffer]
    while (shouldRetry) {
      val (r, sr) = tryAllocInternal(amount, preferPinned, blocking = false)
      ret = r
      shouldRetry = sr
    }
    ret
  }

  def alloc(amount: Long, preferPinned: Boolean = true): HostMemoryBuffer = {
    checkSize(amount, preferPinned)
    var ret = Option.empty[HostMemoryBuffer]
    var count = 0
    while (ret.isEmpty && count < 1000) {
      val (r, _) = tryAllocInternal(amount, preferPinned, blocking = true)
      ret = r
      count += 1
    }
    if (ret.isEmpty) {
      // This can happen if someone broke the rules and not all host memory is
      // spillable when doing an allocation, like if not all of the code has
      // been updated yet.
      throw new CpuRetryOOM("Could not complete allocation after 1000 retries")
    }
    ret.get
  }

  override def allocate(amount: Long, preferPinned: Boolean): HostMemoryBuffer =
    alloc(amount, preferPinned)

  override def allocate(amount: Long): HostMemoryBuffer =
    alloc(amount)
}

private class RawHostAlloc(nonPinnedLimit: Long) extends HostAlloc(nonPinnedLimit, 0)

private class PooledHostAlloc(nonPinnedLimit: Long, poolLimit: Long)
    extends HostAlloc(nonPinnedLimit, poolLimit) {
  private class OnPooledCloseCallback(ptr: Long, amount: Long)
      extends MemoryBuffer.EventHandler {
    override def onClosed(refCount: Int): Unit = {
      if (refCount == 0) {
        releasePageableAllocation(ptr, amount)
        if (BOOKKEEP_MEMORY) {
          bookkeepFree(ptr, amount)
        }
      }
    }
  }

  override protected def tryAllocNonPinned(
      amount: Long,
      declineRawRefusal: Boolean,
      threshold: Option[Double]): Option[HostMemoryBuffer] = {
    // Reserve projected usage atomically before trying either arena so concurrent threshold
    // checks cannot all pass the same snapshot.
    val pendingReserved = synchronized {
      if (threshold.exists(t => !usageBelowThresholdLocked(t, amount))) {
        false
      } else {
        pendingNonPinnedAllocated += amount
        true
      }
    }
    if (!pendingReserved) return None

    var pendingReservation = true
    try {
      // Pool sub-allocations use the reserved pool budget, not the raw budget.
      val pooled = Option(PageableMemoryPool.tryAllocate(amount))
      if (pooled.isDefined) {
        closeOnExcept(pooled) { _ =>
          pooled.foreach { b =>
            HostAlloc.addEventHandler(b, new OnPooledCloseCallback(b.getAddress, amount))
            synchronized {
              pendingNonPinnedAllocated -= amount
              pendingReservation = false
              currentPageableAllocated += amount
            }
          }
        }
        pooled
      } else {
        val rawReserved = synchronized {
          if (isUnlimited || amount <= nonPinnedLimit - currentNonPinnedAllocated) {
            pendingNonPinnedAllocated -= amount
            pendingReservation = false
            currentNonPinnedAllocated += amount
            true
          } else {
            false
          }
        }
        if (rawReserved) {
          allocateRawReserved(amount, declineRawRefusal)
        } else {
          synchronized {
            if (pendingReservation) {
              pendingNonPinnedAllocated -= amount
              pendingReservation = false
            }
          }
          None
        }
      }
    } catch {
      case t: Throwable =>
        synchronized {
          if (pendingReservation) {
            pendingNonPinnedAllocated -= amount
            pendingReservation = false
          }
        }
        throw t
    }
  }
}

/**
 * A new API for host memory allocation. This can be used to limit the amount of host memory.
 */
object HostAlloc extends Logging {
  private var singleton: HostAlloc = new RawHostAlloc(-1)

  private def getSingleton: HostAlloc = synchronized {
    singleton
  }

  def initialize(nonPinnedLimit: Long): Unit = synchronized {
    val pageableLimit = PageableMemoryPool.getTotalPoolSizeBytes
    singleton = if (pageableLimit > 0) {
      new PooledHostAlloc(nonPinnedLimit, pageableLimit)
    } else {
      new RawHostAlloc(nonPinnedLimit)
    }
    DefaultHostMemoryAllocator.set(singleton)
  }

  def tryAlloc(amount: Long, preferPinned: Boolean = true): Option[HostMemoryBuffer] = {
    getSingleton.tryAlloc(amount, preferPinned)
  }

  def alloc(amount: Long, preferPinned: Boolean = true): HostMemoryBuffer = {
    getSingleton.alloc(amount, preferPinned)
  }

  /**
   * Try one non-pinned allocation without spilling or retrying. Budget or raw allocation
   * refusal returns None; other failures propagate.
   */
  private[rapids] def tryAllocNonPinnedNoSpill(
      amount: Long,
      threshold: Option[Double] = None): Option[HostMemoryBuffer] = {
    getSingleton.tryAllocNonPinnedNoSpill(amount, threshold)
  }

  /** Whether the allocator runs in unlimited mode (`nonPinnedLimit < 0`). */
  def isUnlimited: Boolean = getSingleton.isUnlimited

  /**
   * Get current host memory usage ratio (0.0 to 1.0).
   * Returns current allocated / limit.
   */
  def getUsageRatio(): Double = {
    val alloc = getSingleton
    val currentAllocated = alloc.getCurrentAllocated
    val totalLimit = alloc.getTotalLimit
    if (totalLimit == Long.MaxValue) {
      0.0  // Unlimited, consider as 0% used
    } else {
      currentAllocated.toDouble / totalLimit.toDouble
    }
  }

  /**
   * Check if host memory usage is below the given threshold (0.0 to 1.0).
   */
  def isUsageBelowThreshold(threshold: Double): Boolean = {
    getUsageRatio() < threshold
  }

  /**
   * Check projected host usage against a fraction of the current allocator's limit. This is a
   * snapshot, not a reservation. Unlimited allocators return `threshold > 0.0`.
   */
  private[rapids] def isUsageBelowThreshold(threshold: Double, additionalBytes: Long): Boolean = {
    getSingleton.isUsageBelowThreshold(threshold, additionalBytes)
  }

  def addEventHandler(buff: HostMemoryBuffer,
                      handler: MemoryBuffer.EventHandler): HostMemoryBuffer = {
    buff.synchronized {
      val previous = Option(buff.getEventHandler)
      val handlerToSet = previous.map { p =>
        MultiEventHandler(p, handler)
      }.getOrElse {
        handler
      }
      buff.setEventHandler(handlerToSet)
      buff
    }
  }

  private def removeEventHandlerFrom(
      multiEventHandler: MultiEventHandler,
      handler: MemoryBuffer.EventHandler): MemoryBuffer.EventHandler = {
    if (multiEventHandler.a == handler) {
      multiEventHandler.b
    } else if (multiEventHandler.b == handler) {
      multiEventHandler.a
    } else multiEventHandler.a match {
      case oldA: MultiEventHandler =>
        // From how the MultiEventHandler is set up we know that b cannot be one
        val newA = removeEventHandlerFrom(oldA, handler)
        MultiEventHandler(newA, multiEventHandler.b)
      case _ =>
        multiEventHandler
    }
  }

  def removeEventHandler(buff: HostMemoryBuffer,
                         handler: MemoryBuffer.EventHandler): HostMemoryBuffer = {
    buff.synchronized {
      val newHandler = buff.getEventHandler match {
        case multi: MultiEventHandler =>
          removeEventHandlerFrom(multi, handler)
        case other =>
          if (other == handler) null else other
      }
      buff.setEventHandler(newHandler)
      buff
    }
  }

  private def findEventHandlerInternal[K](handler: MemoryBuffer.EventHandler,
    eh: PartialFunction[MemoryBuffer.EventHandler, K]): Option[K] = handler match {
    case multi: MultiEventHandler =>
      findEventHandlerInternal(multi.a, eh)
        .orElse(findEventHandlerInternal(multi.b, eh))
    case other =>
      eh.lift(other)
  }

  def findEventHandler[K](buff: HostMemoryBuffer)(
    eh: PartialFunction[MemoryBuffer.EventHandler, K]): Option[K] = {
    buff.synchronized {
      findEventHandlerInternal(buff.getEventHandler, eh)
    }
  }

  private case class MultiEventHandler(a: MemoryBuffer.EventHandler,
                                       b: MemoryBuffer.EventHandler)
    extends MemoryBuffer.EventHandler {
    override def onClosed(i: Int): Unit = {
      var t: Option[Throwable] = None
      try {
        a.onClosed(i)
      } catch {
        case e: Throwable =>
          t = Some(e)
      }
      try {
        b.onClosed(i)
      } catch {
        case e: Throwable =>
          t match {
            case Some(previousError) =>
              previousError.addSuppressed(e)
            case None =>
              t = Some(e)
          }
      }
      t.foreach { error =>
        throw error
      }
    }
  }


  /**
   * For bookkeeping host memory usage per thread
   */
  private trait PerThreadMemoryUsage {
    def add(addr: Long, amount: Long, callstack: String): Unit
    def remove(addr: Long, amount: Long): Unit
  }
  private class SimplePerThreadMemoryUsage extends PerThreadMemoryUsage {
    private val totalMem: LongAdder = new LongAdder()
    override def toString: String = s"${totalMem.sum()} bytes in total"
    override def add(addr: Long, amount: Long, callstack: String): Unit = {
      totalMem.add(amount)
    }
    override def remove(addr: Long, amount: Long): Unit = totalMem.add(-amount)
  }
  private case class MemoryUsageDetail(addr: Long, amount: Long, callStack: String) {
    override def toString: String = s"$amount bytes behind address $addr at $callStack"
  }

  private class PerThreadMemoryUsageInDetails extends PerThreadMemoryUsage {
    private val details: mutable.Map[Long, MemoryUsageDetail] = mutable.Map()
    override def toString: String =
      s"Total ${details.values.map(_.amount).sum} bytes from below callstacks:\n" +
        s"${details.values.mkString("\n")}"

    override def add(addr: Long, amount: Long, callstack: String): Unit =
      details.put(addr, MemoryUsageDetail(addr, amount, callstack))

    override def remove(addr: Long, amount: Long): Unit =
      details.remove(addr)
  }
  private val muPerThreads = new ConcurrentHashMap[Long, PerThreadMemoryUsage]()
  private val addr2threadId = new ConcurrentHashMap[Long, java.lang.Long]()

  private def bookkeepHostMemoryAlloc(addr: Long, amount: Long): Unit = {
    val threadId = Thread.currentThread().getId
    HostAlloc.addr2threadId.put(addr, threadId)
    if (BOOKKEEP_MEMORY_CALLSTACK) {
      val mu = muPerThreads.computeIfAbsent(threadId, _ => new PerThreadMemoryUsageInDetails)
      val callstack = Thread.currentThread().getStackTrace.mkString(" at ")
      mu.add(addr, amount, callstack)
    } else {
      val mu = muPerThreads.computeIfAbsent(threadId, _ => new SimplePerThreadMemoryUsage)
      mu.add(addr, amount, null)
    }
  }

  private def bookkeepHostMemoryFree(ptr: Long, amount: Long) = {
    val threadId = HostAlloc.addr2threadId.get(ptr)
    if (threadId != null) {
      val mu = HostAlloc.muPerThreads.get(threadId)
      if (mu != null) {
        mu.remove(ptr, amount)
      } else {
        logWarning(s"Could not find MemoryUsage for thread $threadId from address $ptr, " +
          s"bytes: $amount")
      }
      HostAlloc.addr2threadId.remove(ptr)
    } else {
      logWarning(s"Could not find thread id for address $ptr, bytes: $amount")
    }
  }

  def getHostAllocBookkeepSummary(): String = {
    val sb = new StringBuilder
    sb.append("<<Host Memory Bookkeeping>>\n")
    muPerThreads.forEach((threadId, mu) => {
      sb.append(s"Thread with ID $threadId memory usage: ${mu.toString}\n\n")
    })
    sb.toString()
  }
}
