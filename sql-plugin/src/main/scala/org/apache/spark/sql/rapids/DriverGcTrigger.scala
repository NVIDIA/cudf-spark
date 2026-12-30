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

import java.lang.management.{GarbageCollectorMXBean, ManagementFactory}
import java.util.concurrent.{ScheduledExecutorService, TimeUnit}
import javax.management.{ListenerNotFoundException, Notification, NotificationEmitter,
  NotificationListener}
import javax.management.openmbean.CompositeData

import scala.collection.JavaConverters._
import scala.util.control.NonFatal

import com.nvidia.spark.rapids.Arm.closeOnExcept
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.sun.management.{GarbageCollectionNotificationInfo, HotSpotDiagnosticMXBean}

import org.apache.spark.SparkContext
import org.apache.spark.internal.Logging
import org.apache.spark.scheduler.{SparkListener, SparkListenerEvent}
import org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionEnd
import org.apache.spark.util.ThreadUtils

/**
 * Forces a GC on the driver shortly after a SQL execution ends, while a GPU broadcast awaits its
 * cleaning, so that Spark's ContextCleaner finds the broadcasts that nothing references within
 * seconds of the end, rather than at Spark's periodic GC. The same GC lets the cleaner free the
 * shuffles and RDDs that nothing references anymore.
 *
 * Each end posts an event that no listener handles, since a listener queue keeps the last event
 * it took, and an execution's end event holds the execution's plan. Each end then asks for a GC
 * after `delayMs`, and an end that comes while a GC waits shares it. A GC that comes due within
 * `minIntervalMs` of the end of the last System.gc() collection that the trigger knows of,
 * whoever called it, Spark's periodic GC included, waits until then. The JVM reports a
 * collection only after it ends, so a GC that comes due while a collection's report has not come
 * waits for that report, for at most a second. The interval is a target: another caller's
 * System.gc() can still start within it, as Spark's periodic GC does on a timer of its own.
 *
 * A due GC runs only while a GPU broadcast awaits its cleaning, or when one was cleaned since the
 * last forced GC started: the cleaner removes the driver's block of a broadcast only after the GC
 * that found it, so the driver's copy needs one more GC to be finalized. Otherwise the GC is
 * skipped, and leaves the interval as it was.
 *
 * Note: This file is placed in org.apache.spark.sql.rapids package to override the
 * protected[spark] SparkListenerEvent.logEvent, which keeps the event out of the event log.
 *
 * @param delayMs the time from the end that schedules a GC to the GC
 * @param minIntervalMs the time from the end of the last System.gc() collection that the
 *                      trigger knows of to the start of the next forced GC
 * @param clock the current time in milliseconds
 * @param executor the one thread that runs the GCs
 * @param postEvent posts an event to the listener bus
 * @param gc runs a GC
 * @param collectionCounts each garbage collector's count of the collections it ran, by name
 * @param broadcasts whether a GPU broadcast awaits its cleaning, and how many were cleaned
 */
private[rapids] class DriverGcTrigger(
    delayMs: Long,
    minIntervalMs: Long,
    clock: () => Long,
    executor: ScheduledExecutorService,
    postEvent: SparkListenerEvent => Unit,
    gc: () => Unit,
    collectionCounts: () => Map[String, Long],
    broadcasts: () => GpuBroadcastCleanerListener.Tracking)
  extends SparkListener with NotificationListener with Logging {

  private val fireTask: Runnable = new Runnable {
    override def run(): Unit = fire()
  }

  /** Whether a GC is scheduled and has not started. Guarded by this object's lock. */
  private var pending = false

  /** Whether the driver plugin shut the trigger down. Guarded by this object's lock. */
  private var stopped = false

  /**
   * The latest time by which the last System.gc() collection ended: for the trigger's own, when
   * it had read the collectors' counts after the call returned, and for another caller's, when
   * the JVM's report came. Guarded by this object's lock.
   */
  private var lastGcEndMs: Option[Long] = None

  /**
   * Each collector's count read after the trigger's last GC returned. The JVM numbers each
   * collector's collections, and can report the trigger's own GC after the call returns, so a
   * report numbered at or below this count is of a collection that ended by `lastGcEndMs`.
   * Guarded by this object's lock.
   */
  private var countsAtLastGc = Map.empty[String, Long]

  /**
   * The highest collection id the JVM has reported for each collector, of any cause. A count
   * above it is a collection whose report has not come. Guarded by this object's lock.
   */
  private var reportedIds = Map.empty[String, Long]

  /** When the due GC began to wait for reports, while it waits. Guarded by this object's lock. */
  private var reportWaitStartMs: Option[Long] = None

  /** The count of cleaned GPU broadcasts when the last forced GC started. Guarded by the lock. */
  private var cleanedAtLastGc = 0L

  // The INFO line's counts since start: its forced GCs count calls of System.gc(), which do
  // nothing under DisableExplicitGC. Guarded by this object's lock.
  private var requestsMerged = 0L
  private var gcsRun = 0L
  private var gcsSkipped = 0L

  override def onOtherEvent(event: SparkListenerEvent): Unit = event match {
    // match by type, since the SQL events' extractors change arity between Spark versions
    case _: SparkListenerSQLExecutionEnd => onExecutionEnd()
    case _ => // ignore other events, the trigger's own included
  }

  /**
   * A SQL execution ended: moves every listener queue past its end event, and asks for a GC.
   * Spark posts an event to its queues one at a time, so a queue that takes the end event after
   * the trigger posted the advance keeps the end event last, until the next event.
   */
  def onExecutionEnd(): Unit = synchronized {
    if (!stopped) {
      // at every end, since an end that shares a waiting GC could otherwise be the last event in
      // a queue when that GC runs
      postEvent(DriverGcTrigger.QueueAdvance)
      if (!pending) {
        pending = true
        executor.schedule(fireTask, delayMs, TimeUnit.MILLISECONDS)
      } else {
        requestsMerged += 1
      }
    }
  }

  private def fire(): Unit = {
    val run = try {
      admit(collectionCounts())
    } catch {
      case NonFatal(e) =>
        // a request left pending would keep every later end from asking for a GC, and the
        // scheduler would keep this failure where nobody reads it
        synchronized {
          pending = false
          reportWaitStartMs = None
        }
        logWarning("Failed to force a driver GC, so the next SQL execution end asks again", e)
        false
    }
    if (run && freesBroadcasts()) {
      val startMs = clock()
      gc()
      val returnedMs = clock()
      val counts = collectionCounts()
      // after the counts, so that each collection they include, another caller's too, has ended
      val countedMs = clock()
      val (gcs, skipped, merged, cleaned) = synchronized {
        // a report that came meanwhile can have set a later end already
        lastGcEndMs = Some(lastGcEndMs.fold(countedMs)(math.max(_, countedMs)))
        countsAtLastGc = counts
        gcsRun += 1
        (gcsRun, gcsSkipped, requestsMerged, cleanedAtLastGc)
      }
      logInfo(s"Forced a driver GC in ${returnedMs - startMs} ms. Since start: $gcs forced GCs, " +
        s"$skipped skipped with no GPU broadcast to free, $merged requests merged into a " +
        s"waiting GC, $cleaned GPU broadcasts cleaned before this GC started")
    }
  }

  /**
   * Whether the GC that `admit` let run can free a GPU broadcast, as the class comment says, and
   * counts it as skipped when it cannot.
   */
  private def freesBroadcasts(): Boolean = {
    val tracking = broadcasts()
    val frees = synchronized {
      val found = tracking.awaitingCleaning || tracking.cleaned != cleanedAtLastGc
      if (found) {
        cleanedAtLastGc = tracking.cleaned
      } else {
        gcsSkipped += 1
      }
      found
    }
    if (!frees) {
      logDebug("Skipped a driver GC: no GPU broadcast awaits its cleaning, and none was cleaned " +
        "since the last forced GC started")
    }
    frees
  }

  /**
   * Whether the due GC runs now. Otherwise it schedules itself again, unless the trigger stopped.
   *
   * @param countsNow each collector's count of the collections it ran, read just before
   */
  private def admit(countsNow: Map[String, Long]): Boolean = synchronized {
    // a collection whose report has not come can be another caller's System.gc()
    val unreported = countsNow.exists { case (collector, count) =>
      count > reportedIds.getOrElse(collector, count)
    }
    val nowMs = clock()
    // by the time that has passed, since a check can run long after it asked to
    val waitingSinceMs = reportWaitStartMs.getOrElse(nowMs)
    val waitMs = if (unreported && nowMs - waitingSinceMs < DriverGcTrigger.MAX_REPORT_WAIT_MS) {
      reportWaitStartMs = Some(waitingSinceMs)
      DriverGcTrigger.REPORT_CHECK_MS
    } else {
      if (unreported) {
        // a report that never came, so the next GC does not wait for it again
        markReported(countsNow)
      }
      reportWaitStartMs = None
      lastGcEndMs.fold(0L)(_ + minIntervalMs - nowMs)
    }
    if (stopped) {
      false
    } else if (waitMs > 0) {
      executor.schedule(fireTask, waitMs, TimeUnit.MILLISECONDS)
      false
    } else {
      // an execution that ends from now on needs a GC that starts after its end
      pending = false
      true
    }
  }

  /**
   * The JVM's report that a collection ended. A System.gc() that another caller ran restarts the
   * interval.
   */
  private[rapids] def onGcEnd(collector: String, collectionId: Long, systemGc: Boolean): Unit =
    synchronized {
      markReported(Map(collector -> collectionId))
      if (systemGc && collectionId > countsAtLastGc.getOrElse(collector, 0L)) {
        lastGcEndMs = Some(clock())
      }
    }

  /** Takes every collection so far as reported, once the JVM reports each later one. */
  private[rapids] def markReportedNow(): Unit = {
    val counts = collectionCounts()
    synchronized(markReported(counts))
  }

  /** Takes each collector's collections up to its count as reported. Called holding the lock. */
  private def markReported(counts: Map[String, Long]): Unit = {
    reportedIds = counts.foldLeft(reportedIds) { case (ids, (collector, count)) =>
      ids.updated(collector, math.max(count, ids.getOrElse(collector, count)))
    }
  }

  /** Takes the JVM's report of each collection, on the JVM's notification thread. */
  override def handleNotification(notification: Notification, handback: Any): Unit =
    notification.getUserData match {
      // the raw items, with no GcInfo built, since the JVM reports every young collection too
      case data: CompositeData if notification.getType ==
          GarbageCollectionNotificationInfo.GARBAGE_COLLECTION_NOTIFICATION =>
        onGcEnd(data.get("gcName").toString,
          data.get("gcInfo").asInstanceOf[CompositeData].get("id").asInstanceOf[Long],
          data.get("gcCause") == "System.gc()")
      case _ =>
    }

  /**
   * Stops the GCs, when the driver plugin shuts down. A GC that the trigger has admitted can
   * still run after this returns, since an interrupt does not end System.gc().
   */
  def shutdown(): Unit = {
    synchronized {
      stopped = true
    }
    executor.shutdownNow()
  }
}

object DriverGcTrigger extends Logging {
  /** An event that no listener handles and the event log skips. */
  private object QueueAdvance extends SparkListenerEvent {
    override protected[spark] def logEvent: Boolean = false
  }

  /** How soon a due GC checks again for a report that has not come, in milliseconds. */
  private[rapids] val REPORT_CHECK_MS = 10L

  /**
   * How long a due GC waits for reports at most, in milliseconds. A report comes within
   * milliseconds of its collection's end, so a longer wait is for one that will not come.
   */
  private[rapids] val MAX_REPORT_WAIT_MS = 1000L

  @volatile private var running: DriverGcTrigger = _

  /** The JVM's garbage collectors, each of which reports every collection it runs. */
  private lazy val gcBeans: Seq[GarbageCollectorMXBean] =
    ManagementFactory.getGarbageCollectorMXBeans.asScala.toSeq

  /**
   * Starts the trigger when the driver plugin admits the broadcast part of the UCX query-end
   * reclaim, and logs the two JVM flags that change what a forced GC does: without
   * ExplicitGCInvokesConcurrent it stops the whole driver on G1, and with DisableExplicitGC it
   * does nothing.
   */
  def start(sc: SparkContext, delayMs: Long, minIntervalMs: Long): Unit = {
    val trigger = new DriverGcTrigger(delayMs, minIntervalMs,
      clock = () => TimeUnit.NANOSECONDS.toMillis(System.nanoTime()),
      executor = ThreadUtils.newDaemonSingleThreadScheduledExecutor("query-end-driver-gc"),
      postEvent = event => sc.listenerBus.post(event),
      gc = () => System.gc(),
      collectionCounts = () => gcBeans.map(bean => bean.getName -> bean.getCollectionCount).toMap,
      broadcasts = () => GpuBroadcastCleanerListener.tracking)
    listen(trigger)
    sc.addSparkListener(trigger)
    logInfo(s"Forcing a driver GC $delayMs ms after a SQL execution ends while a GPU broadcast " +
      s"awaits cleaning, and at least $minIntervalMs ms after the last System.gc() collection " +
      s"ends, with ExplicitGCInvokesConcurrent=${vmFlag("ExplicitGCInvokesConcurrent")} and " +
      s"DisableExplicitGC=${vmFlag("DisableExplicitGC")}")
  }

  /**
   * Makes `trigger` the running one, in place of any earlier one, and has the JVM report each
   * collection to it. A System.gc() arrives on the old generation's collector, or on the young
   * one's under ExplicitGCInvokesConcurrent, so the trigger hears every collector. A failure
   * leaves no collector reporting to it.
   */
  private[rapids] def listen(trigger: DriverGcTrigger): Unit = synchronized {
    shutdown()
    running = trigger
    val stopReports: AutoCloseable = () => shutdown()
    closeOnExcept(stopReports) { _ =>
      gcEmitters.foreach(_.addNotificationListener(trigger, null, null))
      // after the listener, so that the JVM reports every later collection to the trigger
      trigger.markReportedNow()
    }
  }

  /**
   * Stops the GCs and the JVM's reports, when the driver plugin shuts down. Each step runs
   * whatever an earlier one throws, and the first failure is thrown once all have run.
   */
  def shutdown(): Unit = synchronized {
    val trigger = running
    running = null
    if (trigger != null) {
      val stops = Seq[AutoCloseable](() => trigger.shutdown()) ++ gcEmitters.map { emitter =>
        val stopReports: AutoCloseable = () =>
          try {
            emitter.removeNotificationListener(trigger)
          } catch {
            // a collector that a failed listen never reached
            case _: ListenerNotFoundException =>
          }
        stopReports
      }
      stops.safeClose()
    }
  }

  private def gcEmitters: Seq[NotificationEmitter] =
    gcBeans.collect { case emitter: NotificationEmitter => emitter }

  /** A HotSpot flag's value, or unknown on a JVM that lacks it or will not tell. */
  private def vmFlag(name: String): String =
    try {
      Option(ManagementFactory.getPlatformMXBean(classOf[HotSpotDiagnosticMXBean]))
        .map(_.getVMOption(name).getValue)
        .getOrElse("unknown")
    } catch {
      case _: IllegalArgumentException | _: SecurityException => "unknown"
    }
}
