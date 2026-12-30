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

import java.util.{Set => JSet}
import java.util.concurrent.{ConcurrentHashMap, CountDownLatch, Executors,
  RejectedExecutionException, ScheduledExecutorService, TimeUnit}

import scala.collection.JavaConverters._
import scala.collection.mutable.ArrayBuffer
import scala.util.control.NonFatal

import org.apache.spark.SparkContext
import org.apache.spark.internal.Logging
import org.apache.spark.scheduler.SparkListenerEvent
import org.apache.spark.sql.rapids.execution.TrampolineUtil

/**
 * Manager for coordinating shuffle cleanup between driver and executors.
 *
 * When a shuffle is unregistered on the driver, this manager:
 * 1. Records the shuffle ID for cleanup
 * 2. Responds to executor polls with the list of shuffles to clean up
 * 3. Posts SparkRapidsShuffleDiskSavingsEvent immediately when executor reports stats
 *
 * This solves the problem where shuffle data is stored in executor-side catalogs,
 * but unregisterShuffle is called on the driver. By using a polling mechanism,
 * executors can learn about shuffles that need cleanup and report their statistics.
 *
 * For information on aggregating SparkRapidsShuffleDiskSavingsEvent from eventlogs,
 * see docs/dev/shuffle-metrics.md.
 *
 * == Design Rationale: Why Pull (Polling) Instead of Push ==
 *
 * This implementation uses a pull model (executors poll driver) rather than a push model
 * (driver pushes to executors). Here's why:
 *
 * '''1. Spark Plugin API Limitation'''
 *
 * The Spark Plugin API only supports executor-to-driver communication:
 * {{{
 * // PluginContext (executor side)
 * def send(message: Any): Unit      // executor -> driver (fire-and-forget)
 * def ask(message: Any): AnyRef     // executor -> driver (request-response)
 *
 * // DriverPlugin (driver side)
 * def receive(message: Any): AnyRef // can only respond to executor requests
 * }}}
 *
 * There is NO `driver.sendToExecutor(executorId, message)` API available.
 *
 * '''2. Alternative: Spark's RemoveShuffle Mechanism'''
 *
 * Spark has a built-in RemoveShuffle mechanism triggered by GC:
 * {{{
 * ContextCleaner.doCleanupShuffle(shuffleId)
 *   -> mapOutputTrackerMaster.unregisterShuffle(shuffleId)  // clears map output info
 *   -> shuffleDriverComponents.removeShuffle(shuffleId)     // sends RemoveShuffle to executors
 * }}}
 *
 * This calls `shuffleManager.unregisterShuffle(shuffleId)` on each executor. However:
 * - It's GC-triggered, so timing is unpredictable (often too late for short jobs)
 * - Calling it manually risks clearing map output info too early, causing FetchFailedException
 * - It's one-way (no return value), so we'd still need Plugin RPC to report stats back
 *
 * '''3. Benefits of Pull Model'''
 *
 * - Uses standard Plugin API, no dependency on Spark internals
 * - Safe timing: we control when cleanup happens (after SQL execution ends)
 * - Naturally handles executor failures (failed executors just stop polling)
 * - No need to track executor list on driver side
 * - 1-second polling overhead is negligible
 *
 * == UCX Shuffle Reclaim ==
 *
 * Under UCX, the manager clears the map outputs of each GPU shuffle that an ended SQL execution
 * wrote, on its own thread, and keeps the shuffle registered. Each executor then gets the
 * shuffle, with the execution's task-id watermark, at its polls until it reports a result.
 * Each executor also gets, at one poll, the id of each GPU broadcast that Spark's ContextCleaner
 * cleaned.
 *
 * @param clock the current time in milliseconds
 * @param postEvent posts an event to the listener bus
 * @param driverStep clears a shuffle's map outputs on the driver, and returns true when the
 *                   shuffle's status existed. It may throw.
 * @param staleEntryMaxAgeMs maximum age for pending entries before they are removed
 * @param cleanupIntervalMs interval for running stale entry cleanup
 */
class ShuffleCleanupManager(
    clock: () => Long,
    postEvent: SparkListenerEvent => Unit,
    driverStep: Int => Boolean,
    staleEntryMaxAgeMs: Long = 300000,  // 5 minutes
    cleanupIntervalMs: Long = 60000     // 1 minute
) extends Logging {

  /**
   * Builds the manager that the driver plugin uses, from its SparkContext.
   *
   * @param sc SparkContext whose listener bus the manager posts events to
   */
  def this(sc: SparkContext) = this(
    clock = () => System.currentTimeMillis(),
    postEvent = event => TrampolineUtil.postEvent(sc, event),
    driverStep = TrampolineUtil.clearMapOutputs)

  /**
   * Shuffles pending cleanup. Maps shuffleId -> timestamp when unregister was called.
   */
  private val pendingCleanup = new ConcurrentHashMap[Int, Long]()

  /**
   * Track which executors have reported stats for each shuffle.
   * Maps shuffleId -> Set of executorIds that have reported.
   * Used to avoid sending cleanup requests multiple times to the same executor.
   */
  private val reportedExecutors =
    new ConcurrentHashMap[Int, JSet[String]]()

  /**
   * UCX shuffles whose map outputs the driver cleared, by shuffle id, until each request
   * expires. A later execution's clear of the same shuffle replaces its request.
   */
  private val pendingReclaims = new ConcurrentHashMap[Int, ShuffleCleanupManager.PendingReclaim]()

  /** The GPU broadcasts that Spark's ContextCleaner cleaned, by id, until each expires. */
  private val cleanedBroadcasts =
    new ConcurrentHashMap[Long, ShuffleCleanupManager.CleanedBroadcast]()

  /**
   * Scheduled executor for periodic stale entry cleanup.
   */
  private val cleanupExecutor: ScheduledExecutorService =
    Executors.newSingleThreadScheduledExecutor(
      new ThreadFactoryBuilder()
        .setNameFormat("shuffle-cleanup-manager")
        .setDaemon(true)
        .build())

  // Start periodic cleanup
  cleanupExecutor.scheduleWithFixedDelay(
    new Runnable {
      override def run(): Unit = {
        try {
          runTick()
        } catch {
          case e: Exception =>
            logWarning("Error during stale entry cleanup", e)
        }
      }
    },
    cleanupIntervalMs,
    cleanupIntervalMs,
    TimeUnit.MILLISECONDS)

  /**
   * Register a shuffle for cleanup. Called from driver when unregisterShuffle is invoked.
   *
   * @param shuffleId the shuffle ID to clean up
   */
  def registerForCleanup(shuffleId: Int): Unit = {
    logDebug(s"Registering shuffle $shuffleId for cleanup")
    pendingCleanup.put(shuffleId, System.currentTimeMillis())
    reportedExecutors.put(shuffleId, ConcurrentHashMap.newKeySet[String]())
  }

  /**
   * Handle poll from executor asking for shuffles to clean up.
   *
   * @param executorId the executor polling for work
   * @return list of shuffle IDs that need cleanup
   */
  def handlePoll(executorId: String): RapidsShuffleCleanupResponseMsg = {
    val shuffleIds = new ArrayBuffer[Int]()
    val iter = pendingCleanup.keySet().iterator()
    while (iter.hasNext) {
      val shuffleId = iter.next()
      val reported = reportedExecutors.get(shuffleId)
      // Only send to executors that haven't reported yet
      if (reported != null && !reported.contains(executorId)) {
        shuffleIds += shuffleId
      }
    }
    if (shuffleIds.nonEmpty) {
      logDebug(s"Sending ${shuffleIds.size} shuffles to executor $executorId for cleanup: " +
        s"${shuffleIds.mkString(", ")}")
    }
    RapidsShuffleCleanupResponseMsg(shuffleIds.toArray)
  }

  /**
   * Handle cleanup statistics from executor.
   * Immediately posts a SparkRapidsShuffleDiskSavingsEvent for each non-zero stat.
   *
   * @param executorId the executor reporting stats
   * @param stats cleanup statistics
   */
  def handleStats(executorId: String, stats: Array[ShuffleCleanupStats]): Unit = {
    stats.foreach { stat =>
      val shuffleId = stat.shuffleId
      logDebug(s"Received cleanup stats from executor $executorId for shuffle $shuffleId: " +
        s"bytesFromMemory=${stat.bytesFromMemory}, bytesFromDisk=${stat.bytesFromDisk}")

      // Mark this executor as having reported for this shuffle
      val reported = reportedExecutors.get(shuffleId)
      if (reported != null) {
        reported.add(executorId)
      }

      // Immediately emit event if there are non-zero bytes
      if (stat.bytesFromMemory > 0 || stat.bytesFromDisk > 0) {
        logDebug(s"Emitting SparkRapidsShuffleDiskSavingsEvent for shuffle $shuffleId " +
          s"from executor $executorId: " +
          s"bytesFromMemory=${stat.bytesFromMemory}, bytesFromDisk=${stat.bytesFromDisk}")

        try {
          postEvent(
            SparkRapidsShuffleDiskSavingsEvent(shuffleId, stat.bytesFromMemory, stat.bytesFromDisk,
              stat.numExpansions, stat.numSpills, stat.numForcedFileOnly))
        } catch {
          case e: Exception =>
            logWarning(s"Failed to post shuffle disk savings event for shuffle $shuffleId", e)
        }
      }
    }
  }

  /**
   * Cleanup stale entries that haven't been processed.
   * Called periodically to prevent memory leaks.
   *
   * @param maxAgeMs maximum age in milliseconds before an entry is considered stale
   */
  def cleanupStaleEntries(maxAgeMs: Long = 300000): Unit = {
    val now = System.currentTimeMillis()
    val iter = pendingCleanup.entrySet().iterator()
    while (iter.hasNext) {
      val entry = iter.next()
      val shuffleId = entry.getKey
      val timestamp = entry.getValue
      if (now - timestamp > maxAgeMs) {
        val reported = reportedExecutors.get(shuffleId)
        val numReported = if (reported != null) reported.size() else 0
        if (numReported > 0) {
          // At least some executors reported cleanup - this is normal, just metadata cleanup
          logDebug(s"Removing stale shuffle cleanup entry for shuffle $shuffleId " +
            s"(registered ${now - timestamp}ms ago, $numReported executor(s) reported cleanup)")
        } else {
          // No executor ever reported cleanup - potential resource leak
          logWarning(s"Removing stale shuffle cleanup entry for shuffle $shuffleId " +
            s"with NO executor cleanup reported (registered ${now - timestamp}ms ago). " +
            s"Shuffle resources may not have been cleaned up properly.")
        }
        iter.remove()
        reportedExecutors.remove(shuffleId)
      }
    }
  }

  /** The body of the periodic tick: MULTITHREADED's stale entries, then UCX's. */
  private[rapids] def runTick(): Unit = {
    cleanupStaleEntries(staleEntryMaxAgeMs)
    expireReclaims()
  }

  /**
   * Clears the map outputs of an ended SQL execution's UCX shuffles on the driver, and asks
   * every executor to reclaim each one that the driver held up to `watermark`. It returns at
   * once, and the manager's thread does the work.
   *
   * The clear can cross a job that judged a shuffle available just before it: a second action on
   * the same DataFrame, a concurrent query that shares the shuffle, or a job of toLocalIterator.
   * That job can read part of the old output and rerun the rest, and the jobs of one
   * toLocalIterator can read different outputs. Either way, a map side that depends on input
   * order can return duplicated or missing rows, and a job's fetch failure can drop the other map
   * outputs on that executor.
   *
   * @param executionId the SQL execution that wrote the shuffles
   * @param shuffleIds the shuffles to reclaim
   * @param watermark the largest task id seen before the execution ended
   */
  def reclaimAfterExecution(executionId: Long, shuffleIds: Seq[Int], watermark: Long): Unit = {
    try {
      cleanupExecutor.execute(() => {
        // open at once, unless a test holds the driver's clears
        driverStepsOpen.await()
        shuffleIds.foreach(clearOnDriver(executionId, _, watermark))
      })
    } catch {
      // the manager has stopped
      case _: RejectedExecutionException =>
        logDebug(s"Dropped the UCX shuffle reclaim of SQL execution $executionId at shutdown")
    }
  }

  /**
   * Clears one shuffle's map outputs on the driver, and opens its request when the driver held
   * the shuffle. A shuffle the driver no longer holds is already removed, by GC or by Spark.
   */
  private def clearOnDriver(executionId: Long, shuffleId: Int, watermark: Long): Unit = {
    try {
      if (driverStep(shuffleId)) {
        pendingReclaims.put(shuffleId,
          new ShuffleCleanupManager.PendingReclaim(watermark, clock()))
        logDebug(s"Cleared the map outputs of shuffle $shuffleId of SQL execution " +
          s"$executionId, which executors reclaim up to task $watermark")
      } else {
        logDebug(s"Shuffle $shuffleId of SQL execution $executionId is already removed")
      }
    } catch {
      // without this catch the throwable stays in the future that `execute` discards
      case NonFatal(e) =>
        logWarning(s"UCX shuffle reclaim could not clear shuffle $shuffleId of SQL execution " +
          s"$executionId on the driver, so it waits for GC", e)
      // shutdownNow interrupts the manager's thread, and its pool is ending then
      case e: InterruptedException => throw e
      case t: Throwable =>
        logError(s"UCX shuffle reclaim of SQL execution $executionId stops at shuffle " +
          s"$shuffleId after a fatal error", t)
        throw t
    }
  }

  /**
   * Hands a GPU broadcast that Spark's ContextCleaner cleaned to each executor at its next poll,
   * so that the executor can release its value. ContextCleaner's thread calls this, so it neither
   * blocks nor throws.
   *
   * @param broadcastId the cleaned broadcast's id
   */
  def releaseBroadcast(broadcastId: Long): Unit = {
    cleanedBroadcasts.put(broadcastId, new ShuffleCleanupManager.CleanedBroadcast(clock()))
    logDebug(s"Cleaned GPU broadcast $broadcastId goes to each executor at its next poll")
  }

  /**
   * Handle a UCX executor's poll for shuffles to reclaim and broadcasts to release.
   *
   * @param executorId the executor polling for work
   * @return the requests that the executor has not reported a result for, and the cleaned
   *         broadcasts that no earlier reply to the executor named
   */
  def handleReclaimPoll(executorId: String): RapidsShuffleReclaimResponseMsg = {
    val requests = new ArrayBuffer[ShuffleReclaimRequest]()
    val broadcastIds = new ArrayBuffer[Long]()
    if (!reclaimPollsHeld) {
      val iter = pendingReclaims.entrySet().iterator()
      while (iter.hasNext) {
        val entry = iter.next()
        val pending = entry.getValue
        if (!pending.reported.contains(executorId)) {
          requests += ShuffleReclaimRequest(entry.getKey, pending.watermark)
        }
      }
      // no result comes back for a broadcast, so its id goes to each executor once
      val broadcasts = cleanedBroadcasts.entrySet().iterator()
      while (broadcasts.hasNext) {
        val entry = broadcasts.next()
        if (entry.getValue.sentTo.add(executorId)) {
          broadcastIds += entry.getKey
        }
      }
    }
    if (requests.nonEmpty) {
      logDebug(s"Sending ${requests.size} shuffles to executor $executorId to reclaim: " +
        s"${requests.map(_.shuffleId).mkString(", ")}")
    }
    if (broadcastIds.nonEmpty) {
      logDebug(s"Sending ${broadcastIds.size} cleaned broadcasts to executor $executorId to " +
        s"release: ${broadcastIds.mkString(", ")}")
    }
    RapidsShuffleReclaimResponseMsg(requests.toArray, broadcastIds.toArray)
  }

  /**
   * Handle the results of a UCX executor's reclaims.
   *
   * @param executorId the executor reporting results
   * @param results the result of each reclaim
   */
  def handleReclaimResult(executorId: String, results: Array[ShuffleReclaimResult]): Unit = {
    results.foreach { result =>
      val pending = pendingReclaims.get(result.shuffleId)
      // a result for a watermark that a later request replaced leaves that request open
      if (pending != null && pending.watermark == result.watermark) {
        pending.reported.add(executorId)
      }
      if (result.outcome == ShuffleReclaimOutcome.FAILED) {
        logWarning(s"UCX shuffle reclaim failed on executor $executorId for shuffle " +
          s"${result.shuffleId}, which waits for GC there: ${result.error.getOrElse("")}")
      } else {
        logDebug(s"Executor $executorId reclaimed shuffle ${result.shuffleId} up to task " +
          s"${result.watermark}: ${result.outcome}, ${result.buffers} buffers, " +
          s"${result.bytes} bytes")
      }
    }
  }

  /**
   * Removes each UCX request older than `staleEntryMaxAgeMs`, answered or not, and each cleaned
   * broadcast as old, whichever executors it reached.
   */
  private def expireReclaims(): Unit = {
    val now = clock()
    val iter = pendingReclaims.entrySet().iterator()
    while (iter.hasNext) {
      val entry = iter.next()
      val pending = entry.getValue
      val ageMs = now - pending.registeredAtMs
      if (ageMs > staleEntryMaxAgeMs) {
        val numReported = pending.reported.size()
        if (numReported > 0) {
          logDebug(s"Removing the UCX reclaim request of shuffle ${entry.getKey} " +
            s"(registered ${ageMs}ms ago, $numReported executor(s) reported)")
        } else {
          logWarning(s"Removing the UCX reclaim request of shuffle ${entry.getKey} with NO " +
            s"executor result reported (registered ${ageMs}ms ago). Its executors may still " +
            "hold its buffers until GC.")
        }
        // by value, so a later request for the shuffle stays
        pendingReclaims.remove(entry.getKey, pending)
      }
    }
    val broadcasts = cleanedBroadcasts.values().iterator()
    while (broadcasts.hasNext) {
      if (now - broadcasts.next().cleanedAtMs > staleEntryMaxAgeMs) {
        broadcasts.remove()
      }
    }
  }

  /**
   * Shutdown the manager.
   */
  def shutdown(): Unit = {
    logInfo("Shutting down ShuffleCleanupManager")

    // Stop the cleanup executor
    cleanupExecutor.shutdown()
    try {
      if (!cleanupExecutor.awaitTermination(5, TimeUnit.SECONDS)) {
        cleanupExecutor.shutdownNow()
      }
    } catch {
      case _: InterruptedException =>
        cleanupExecutor.shutdownNow()
        // the interrupt that ended the wait is the caller's to act on
        Thread.currentThread().interrupt()
    }

    pendingCleanup.clear()
    reportedExecutors.clear()
    pendingReclaims.clear()
    cleanedBroadcasts.clear()
  }

  // Test hooks for the UCX reclaim. The driver's clear, the executors' polls and a running job
  // race each other, so a test that pins one order holds a step until the job is where the
  // order needs it: the clear until a job has judged its shuffle available, and the polls until
  // a rerun writer has registered. Nothing outside tests holds a step.

  /** Set while a test holds the UCX polls. */
  @volatile private var reclaimPollsHeld = false

  /** Open unless a test holds the driver's clears. */
  @volatile private var driverStepsOpen = new CountDownLatch(0)

  /** Makes each UCX poll hand out no request and no broadcast, until the release below. */
  private[rapids] def holdReclaimPollsForTesting(): Unit = {
    reclaimPollsHeld = true
  }

  /** Ends the hold that `holdReclaimPollsForTesting` set. */
  private[rapids] def releaseReclaimPollsForTesting(): Unit = {
    reclaimPollsHeld = false
  }

  /** Makes the manager's thread wait before its next driver clear, until the release below. */
  private[rapids] def holdDriverStepsForTesting(): Unit = {
    driverStepsOpen = new CountDownLatch(1)
  }

  /** Ends the hold that `holdDriverStepsForTesting` set. */
  private[rapids] def releaseDriverStepsForTesting(): Unit = {
    driverStepsOpen.countDown()
  }

  /** The watermark of a shuffle's open request, and the executors that reported a result. */
  private[rapids] def pendingReclaimForTesting(shuffleId: Int): Option[(Long, Set[String])] =
    Option(pendingReclaims.get(shuffleId)).map(p => (p.watermark, p.reported.asScala.toSet))
}

object ShuffleCleanupManager {
  @volatile private var instance: ShuffleCleanupManager = _
  // the context that built `instance`. A context whose plugin init failed never shuts its
  // plugins down, so the next context replaces the manager it left.
  private var instanceContext: SparkContext = _

  def init(sc: SparkContext): Unit = synchronized {
    shutdownIfOtherContext(sc)
    if (instance == null) {
      instance = new ShuffleCleanupManager(sc)
      instanceContext = sc
    }
  }

  def get: ShuffleCleanupManager = instance

  /** Shuts down a manager that a context other than `sc` built. */
  def shutdownIfOtherContext(sc: SparkContext): Unit = synchronized {
    if (instance != null && (instanceContext ne sc)) {
      instance.shutdown()
      instance = null
      instanceContext = null
    }
  }

  def shutdown(): Unit = synchronized {
    if (instance != null) {
      instance.shutdown()
      instance = null
      instanceContext = null
    }
  }

  /**
   * A UCX shuffle whose map outputs the driver cleared, which each executor reclaims up to
   * `watermark`.
   *
   * @param watermark the largest task id seen before the shuffle's SQL execution ended
   * @param registeredAtMs when the driver cleared the shuffle
   */
  private final class PendingReclaim(val watermark: Long, val registeredAtMs: Long) {
    /** The executors that reported a result for this watermark. */
    val reported: JSet[String] = ConcurrentHashMap.newKeySet[String]()
  }

  /**
   * A GPU broadcast that Spark's ContextCleaner cleaned, which each executor releases.
   *
   * @param cleanedAtMs when the driver learned of the cleaning
   */
  private final class CleanedBroadcast(val cleanedAtMs: Long) {
    /** The executors whose poll replies named the broadcast. */
    val sentTo: JSet[String] = ConcurrentHashMap.newKeySet[String]()
  }
}
