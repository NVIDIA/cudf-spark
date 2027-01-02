/*
 * Copyright (c) 2026-2027, NVIDIA CORPORATION.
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

import java.util.concurrent.{Executors, ScheduledExecutorService, TimeUnit}

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids.jni.RmmSpark

import org.apache.spark.api.plugin.PluginContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.{GpuBroadcastReleaser, GpuShuffleEnv}
import org.apache.spark.sql.rapids.execution.TrampolineUtil

/**
 * Executor-side endpoint for shuffle cleanup coordination.
 *
 * This endpoint periodically polls the driver for shuffles that need cleanup,
 * performs the cleanup on the executor's MultithreadedShuffleBufferCatalog,
 * and reports statistics back to the driver.
 *
 * With a UCX reclaimer, it reclaims UCX shuffles from the shuffle buffer catalog instead.
 *
 * @param pluginContext the plugin context for RPC communication
 * @param pollIntervalMs interval between polls to driver (in milliseconds)
 * @param ucxReclaimer when set, the endpoint polls for UCX reclaims through it, in place of the
 *                     MULTITHREADED cleanup
 * @param executorService runs the polls, by default on one daemon thread on the executor's GPU
 */
class ShuffleCleanupEndpoint(
    pluginContext: PluginContext,
    pollIntervalMs: Long = 1000,
    ucxReclaimer: Option[UcxCatalogReclaimer] = None,
    executorService: ScheduledExecutorService = ShuffleCleanupEndpoint.newPollThread())
  extends Logging with AutoCloseable {

  private val executorId: String = pluginContext.executorID()
  private val isClusterExecutor: Boolean = TrampolineUtil.isClusterExecutorId(executorId)

  private val pollTask = new Runnable {
    override def run(): Unit = {
      if (closed) {
        return
      }
      try {
        ucxReclaimer match {
          case Some(reclaimer) => reclaimer.poll(executorId, pluginContext.ask, () => closed)
          case None => pollAndCleanup()
        }
      } catch {
        // close() interrupts a poll that outlives its wait, and the pool is ending then
        case _: InterruptedException =>
          Thread.currentThread().interrupt()
        case e: Exception =>
          logWarning("Error during shuffle cleanup poll", e)
        // a throwable that leaves a periodic task ends it for good, and its future keeps the
        // throwable unread
        case t: Throwable =>
          logError(s"Shuffle cleanup polling on executor $executorId stops after a fatal error",
            t)
          throw t
      }
    }
  }

  @volatile private var shutdownHookAdded = false
  @volatile private var closed = false

  /** Whether `start` added the JVM shutdown hook, for tests. */
  private[rapids] def isShutdownHookAdded: Boolean = shutdownHookAdded

  /**
   * Start the periodic polling for shuffle cleanup.
   */
  def start(): Unit = {
    logInfo(s"Starting ShuffleCleanupEndpoint on executor $executorId " +
      s"with poll interval ${pollIntervalMs}ms")
    executorService.scheduleWithFixedDelay(
      pollTask,
      pollIntervalMs, // initial delay
      pollIntervalMs,
      TimeUnit.MILLISECONDS)
    
    // Add the JVM shutdown hook to run final cleanup; a UCX endpoint has no final cleanup.
    synchronized {
      if (!shutdownHookAdded && ucxReclaimer.isEmpty) {
        shutdownHookAdded = true
        Runtime.getRuntime.addShutdownHook(new Thread("rapids-shuffle-cleanup-shutdown") {
          override def run(): Unit = runShutdownHook { finalCleanup() }
        })
      }
    }
  }

  /**
   * Runs `cleanup` unless the endpoint is closed or its owning executor is a cluster executor,
   * where tasks may still be using the shuffle catalog. The role comes from the endpoint's
   * plugin context, not the mutable global environment.
   */
  private[rapids] def runShutdownHook(cleanup: => Unit): Unit = {
    if (!closed && !isClusterExecutor) {
      logInfo("Shutdown hook triggered, performing final cleanup")
      try {
        cleanup
      } catch {
        case e: Exception =>
          logWarning("Error during shutdown hook cleanup", e)
      }
    }
  }

  /**
   * Poll driver for shuffles to clean up and process them.
   */
  private def pollAndCleanup(): Unit = {
    if (closed) {
      return
    }
    // Ask driver for shuffles that need cleanup
    val response = pluginContext.ask(RapidsShuffleCleanupPollMsg(executorId))
    if (closed) {
      logDebug("Ignoring late shuffle cleanup reply after endpoint closed")
      return
    }

    response match {
      case RapidsShuffleCleanupResponseMsg(shuffleIds) if shuffleIds.nonEmpty =>
        logDebug(s"Received ${shuffleIds.length} shuffles to clean up: " +
          s"${shuffleIds.mkString(", ")}")
        processCleanup(shuffleIds)

      case RapidsShuffleCleanupResponseMsg(_) =>
        // No shuffles to clean up
        logTrace("No shuffles to clean up")

      case other =>
        logWarning(s"Unexpected response from driver: $other")
    }
  }

  /**
   * Process cleanup for the given shuffle IDs and report statistics.
   */
  private def processCleanup(shuffleIds: Array[Int]): Unit = {
    if (closed) {
      return
    }
    val catalog = GpuShuffleEnv.getMultithreadedCatalog
    if (catalog.isEmpty) {
      logDebug("MultithreadedShuffleBufferCatalog not available, skipping cleanup")
      // Still report empty stats so driver knows we processed the request
      val emptyStats = shuffleIds.map(id => ShuffleCleanupStats(id, 0, 0))
      reportStats(emptyStats)
      return
    }

    val mtCatalog = catalog.get
    val statsBuffer = new ArrayBuffer[ShuffleCleanupStats]()

    var index = 0
    while (index < shuffleIds.length && !closed) {
      val shuffleId = shuffleIds(index)
      try {
        val stats = mtCatalog.unregisterShuffle(shuffleId)
        stats match {
          case Some(s) =>
            logDebug(s"Cleaned up shuffle $shuffleId: " +
              s"bytesFromMemory=${s.bytesFromMemory}, bytesFromDisk=${s.bytesFromDisk}")
            statsBuffer += s
          case None =>
            // This executor didn't have data for this shuffle
            logDebug(s"No data for shuffle $shuffleId on this executor")
            // Report zero stats so driver knows we processed it
            statsBuffer += ShuffleCleanupStats(shuffleId, 0, 0)
        }
      } catch {
        case e: Exception =>
          logWarning(s"Failed to clean up shuffle $shuffleId", e)
          // Report zero stats on error
          statsBuffer += ShuffleCleanupStats(shuffleId, 0, 0)
      }
      index += 1
    }

    if (!closed && statsBuffer.nonEmpty) {
      reportStats(statsBuffer.toArray)
    }
  }

  /**
   * Report cleanup statistics to driver.
   */
  private def reportStats(stats: Array[ShuffleCleanupStats]): Unit = {
    try {
      val nonZeroStats = stats.filter(s => s.bytesFromMemory > 0 || s.bytesFromDisk > 0)
      if (nonZeroStats.nonEmpty) {
        logDebug(s"Reporting cleanup stats to driver for ${nonZeroStats.length} shuffle(s)")
      }
      pluginContext.send(RapidsShuffleCleanupStatsMsg(executorId, stats))
    } catch {
      case e: Exception =>
        logWarning("Failed to report cleanup stats to driver", e)
    }
  }

  override def close(): Unit = close(performFinalCleanup = true)

  /**
   * Marks the endpoint closed and cancels its polling without sweeping the catalog. Used on a
   * cluster executor exit, where tasks can still hold shuffle data; the process exits after
   * shutdown.
   */
  private[rapids] def closeWithoutCleanup(): Unit = close(performFinalCleanup = false)

  private def close(performFinalCleanup: Boolean): Unit = {
    val alreadyClosed = synchronized {
      if (closed) {
        true
      } else {
        closed = true
        false
      }
    }
    if (alreadyClosed) {
      return
    }
    logInfo(s"Shutting down ShuffleCleanupEndpoint on executor $executorId")

    if (!performFinalCleanup) {
      executorService.shutdownNow()
      return
    }

    // Stop the scheduled polling first
    executorService.shutdown()

    // Perform a final cleanup of any remaining data in the catalog
    // This ensures no data is left behind when executor shuts down
    try {
      // UCX mode builds no multithreaded catalog, so a UCX endpoint has no final cleanup
      if (ucxReclaimer.isEmpty) {
        finalCleanup()
      }
    } catch {
      case e: Exception =>
        logWarning("Error during final shuffle cleanup", e)
    }

    if (ucxReclaimer.isDefined) {
      awaitPollThreadThroughInterrupts()
      // a broadcast release that found the endpoint open closes its value even past that wait
      GpuBroadcastReleaser.awaitReleases()
    } else {
      // MULTITHREADED's endpoint closes after device shutdown, so its wait guards no free, and
      // an interrupt may end it
      try {
        if (!executorService.awaitTermination(ShuffleCleanupEndpoint.CLOSE_WAIT_SECONDS,
            TimeUnit.SECONDS)) {
          executorService.shutdownNow()
        }
      } catch {
        case _: InterruptedException =>
          executorService.shutdownNow()
      }
    }
  }

  /**
   * Waits up to `CLOSE_WAIT_SECONDS` for the poll thread to end, and then stops it. A UCX shuffle
   * reclaim frees no further buffer once `closed` is set, so this waits for one free or one ask
   * at most, and `close()` then waits for a broadcast release past this bound. An interrupt does
   * not end the wait, since the UCX endpoint closes right before device shutdown, which must not
   * overlap a free. The interrupt status is restored after.
   */
  private def awaitPollThreadThroughInterrupts(): Unit = {
    val deadline =
      System.nanoTime() + TimeUnit.SECONDS.toNanos(ShuffleCleanupEndpoint.CLOSE_WAIT_SECONDS)
    var terminated = false
    var interrupted = false
    while (!terminated && deadline - System.nanoTime() > 0) {
      try {
        terminated = executorService.awaitTermination(deadline - System.nanoTime(),
          TimeUnit.NANOSECONDS)
      } catch {
        case _: InterruptedException => interrupted = true
      }
    }
    if (!terminated) {
      executorService.shutdownNow()
    }
    if (interrupted) {
      Thread.currentThread().interrupt()
    }
  }

  /**
   * Cleans all remaining shuffles when the endpoint closes or a non-cluster shutdown hook runs,
   * so no catalog data is left behind.
   */
  private def finalCleanup(): Unit = {
    val catalog = GpuShuffleEnv.getMultithreadedCatalog
    if (catalog.isEmpty) {
      return
    }

    val mtCatalog = catalog.get
    // Get all active shuffle IDs and clean them up
    val activeShuffleIds = mtCatalog.getActiveShuffleIds
    if (activeShuffleIds.isEmpty) {
      logDebug("No active shuffles to clean up during shutdown")
      return
    }

    logInfo(s"Final cleanup: cleaning ${activeShuffleIds.size} active shuffle(s)")
    val statsBuffer = new ArrayBuffer[ShuffleCleanupStats]()

    activeShuffleIds.foreach { shuffleId =>
      try {
        val stats = mtCatalog.unregisterShuffle(shuffleId)
        stats.foreach { s =>
          logDebug(s"Final cleanup: shuffle $shuffleId - " +
            s"bytesFromMemory=${s.bytesFromMemory}, bytesFromDisk=${s.bytesFromDisk}")
          statsBuffer += s
        }
      } catch {
        case e: Exception =>
          logWarning(s"Failed to clean up shuffle $shuffleId during shutdown", e)
      }
    }

    // Report final stats to driver (best effort)
    if (statsBuffer.nonEmpty) {
      val nonZeroStats = statsBuffer.filter(s => s.bytesFromMemory > 0 || s.bytesFromDisk > 0)
      if (nonZeroStats.nonEmpty) {
        try {
          logInfo(s"Reporting final cleanup stats for ${nonZeroStats.size} shuffle(s)")
          pluginContext.send(RapidsShuffleCleanupStatsMsg(executorId, nonZeroStats.toArray))
        } catch {
          case e: Exception =>
            logWarning("Failed to report final cleanup stats to driver", e)
        }
      }
    }
  }
}

object ShuffleCleanupEndpoint {
  /** How long `close()` waits for the poll thread to end. */
  private[rapids] val CLOSE_WAIT_SECONDS = 5L

  private def newPollThread(): ScheduledExecutorService =
    Executors.newSingleThreadScheduledExecutor(
      GpuDeviceManager.wrapThreadFactory(
        new ThreadFactoryBuilder()
          .setNameFormat("rapids-shuffle-cleanup")
          .setDaemon(true)
          .build(),
        null,
        () => RmmSpark.removeAllCurrentThreadAssociation()))
}
