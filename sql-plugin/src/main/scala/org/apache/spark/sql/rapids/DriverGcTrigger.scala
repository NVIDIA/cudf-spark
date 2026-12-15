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

import java.lang.management.ManagementFactory
import java.util.concurrent.{ScheduledExecutorService, TimeUnit}

import com.sun.management.HotSpotDiagnosticMXBean

import org.apache.spark.SparkContext
import org.apache.spark.internal.Logging
import org.apache.spark.scheduler.{SparkListener, SparkListenerEvent}
import org.apache.spark.sql.execution.ui.SparkListenerSQLExecutionEnd
import org.apache.spark.util.ThreadUtils

/**
 * Forces a GC on the driver shortly after each SQL execution ends, so that Spark's
 * ContextCleaner finds the execution's broadcasts unreachable within seconds of its end, rather
 * than at Spark's periodic GC. The same GC lets the cleaner free the shuffles and RDDs that
 * nothing references anymore.
 *
 * Each end posts an event that no listener handles, since a listener queue keeps the last event
 * it took, and an execution's end event holds the execution's plan. Each end then asks for a GC
 * after `delayMs`, and an end that comes while a GC waits shares it. A GC that comes due within
 * `minIntervalMs` of the end of the last one waits until then. Nothing is skipped.
 *
 * Note: This file is placed in org.apache.spark.sql.rapids package to override the
 * protected[spark] SparkListenerEvent.logEvent, which keeps the event out of the event log.
 *
 * @param delayMs the time from the end that schedules a GC to the GC
 * @param minIntervalMs the least time from the end of one GC to the start of the next
 * @param clock the current time in milliseconds
 * @param executor the one thread that runs the GCs
 * @param postEvent posts an event to the listener bus
 * @param gc runs a GC
 */
private[rapids] class DriverGcTrigger(
    delayMs: Long,
    minIntervalMs: Long,
    clock: () => Long,
    executor: ScheduledExecutorService,
    postEvent: SparkListenerEvent => Unit,
    gc: () => Unit) extends SparkListener with Logging {

  private val fireTask: Runnable = new Runnable {
    override def run(): Unit = fire()
  }

  /** Whether a GC is scheduled and has not started. Guarded by this object's lock. */
  private var pending = false

  /** Whether the driver plugin shut the trigger down. Guarded by this object's lock. */
  private var stopped = false

  /** When the last GC ended. Read and written on the executor's one thread only. */
  private var lastGcEndMs: Option[Long] = None

  override def onOtherEvent(event: SparkListenerEvent): Unit = event match {
    // match by type, since the SQL events' extractors change arity between Spark versions
    case _: SparkListenerSQLExecutionEnd => onExecutionEnd()
    case _ => // ignore other events, the trigger's own included
  }

  /** A SQL execution ended: moves every listener queue past its end event, and asks for a GC. */
  def onExecutionEnd(): Unit = synchronized {
    if (!stopped) {
      // at every end, since an end that shares a waiting GC could otherwise be the last event in
      // a queue when that GC runs
      postEvent(DriverGcTrigger.QueueAdvance)
      if (!pending) {
        pending = true
        executor.schedule(fireTask, delayMs, TimeUnit.MILLISECONDS)
      }
    }
  }

  private def fire(): Unit = {
    val waitMs = lastGcEndMs.fold(0L)(_ + minIntervalMs - clock())
    val run = synchronized {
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
    if (run) {
      val startMs = clock()
      gc()
      val endMs = clock()
      lastGcEndMs = Some(endMs)
      logInfo(s"Forced a driver GC in ${endMs - startMs} ms")
    }
  }

  /** Stops the GCs, when the driver plugin shuts down. */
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

  @volatile private var running: DriverGcTrigger = _

  /**
   * Starts forcing a driver GC after each SQL execution ends, when the driver plugin admits the
   * broadcast part of the UCX query-end reclaim, and logs the two JVM flags that change what a
   * forced GC does: without ExplicitGCInvokesConcurrent it stops the whole driver on G1, and
   * with DisableExplicitGC it does nothing.
   */
  def start(sc: SparkContext, delayMs: Long, minIntervalMs: Long): Unit = {
    val trigger = new DriverGcTrigger(delayMs, minIntervalMs,
      clock = () => TimeUnit.NANOSECONDS.toMillis(System.nanoTime()),
      executor = ThreadUtils.newDaemonSingleThreadScheduledExecutor("query-end-driver-gc"),
      postEvent = event => sc.listenerBus.post(event),
      gc = () => System.gc())
    running = trigger
    sc.addSparkListener(trigger)
    logInfo(s"Forcing a driver GC $delayMs ms after each SQL execution ends, and at least " +
      s"$minIntervalMs ms after the last one ends, with " +
      s"ExplicitGCInvokesConcurrent=${vmFlag("ExplicitGCInvokesConcurrent")} and " +
      s"DisableExplicitGC=${vmFlag("DisableExplicitGC")}")
  }

  /** Stops the GCs, when the driver plugin shuts down. */
  def shutdown(): Unit = {
    val trigger = running
    running = null
    if (trigger != null) {
      trigger.shutdown()
    }
  }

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
