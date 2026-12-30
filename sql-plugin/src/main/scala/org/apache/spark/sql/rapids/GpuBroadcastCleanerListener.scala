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

import java.util.{HashSet => JHashSet}

import org.apache.spark.{CleanerListener, SparkContext}

/**
 * Hands the id of each GPU broadcast that Spark's ContextCleaner cleaned to the UCX query-end
 * reclaim. The cleaner reports a broadcast once no plan can read it and its removal requests
 * returned, though a request that failed can leave a block. It calls this on its one thread,
 * inside a catch that skips the listeners after a throw, so this does not throw.
 *
 * Note: This file is placed in org.apache.spark.sql.rapids package to access the private[spark]
 * CleanerListener and SparkContext.cleaner.
 *
 * @param broadcasts the GPU broadcasts not yet cleaned, and a count of those cleaned
 * @param forward hands a cleaned GPU broadcast's id to the reclaim
 */
private[rapids] class GpuBroadcastCleanerListener(
    broadcasts: GpuBroadcastCleanerListener.TrackedIds,
    forward: Long => Unit) extends CleanerListener {
  override def broadcastCleaned(broadcastId: Long): Unit = {
    if (broadcasts.clean(broadcastId)) {
      forward(broadcastId)
    }
  }

  override def rddCleaned(rddId: Int): Unit = {}

  override def shuffleCleaned(shuffleId: Int): Unit = {}

  override def accumCleaned(accId: Long): Unit = {}

  override def checkpointCleaned(rddId: Long): Unit = {}
}

/**
 * The driver's ids of the GPU broadcasts that the UCX query-end reclaim releases, and their
 * cleaner listener. They exist only while a driver plugin that admitted the broadcast part runs.
 */
object GpuBroadcastCleanerListener {
  /**
   * What the driver's GC trigger reads before it forces a GC: whether a GPU broadcast awaits its
   * cleaning, and how many GPU broadcasts were cleaned since the broadcast part started.
   */
  private[rapids] final case class Tracking(awaitingCleaning: Boolean, cleaned: Long)

  /**
   * The ids of the GPU broadcasts not yet cleaned, and a count of those cleaned. One lock covers
   * both, so a reader never finds an id gone before the count that records its cleaning.
   */
  private[rapids] final class TrackedIds {
    private val ids = new JHashSet[Long]()
    private var cleaned = 0L

    def add(broadcastId: Long): Unit = synchronized {
      ids.add(broadcastId)
    }

    /** Takes out and counts the id of a cleaned broadcast, and says whether it was tracked. */
    def clean(broadcastId: Long): Boolean = synchronized {
      val tracked = ids.remove(broadcastId)
      if (tracked) {
        cleaned += 1
      }
      tracked
    }

    def clear(): Unit = synchronized {
      ids.clear()
    }

    def read: Tracking = synchronized {
      Tracking(!ids.isEmpty, cleaned)
    }
  }

  @volatile private var state: State = _

  private final class State(val sc: SparkContext, val forward: Long => Unit) {
    val broadcasts = new TrackedIds
  }

  /**
   * Starts recording GPU broadcasts, when the driver plugin admits the broadcast part. Recording
   * that an earlier start left stops, as `shutdown` stops it.
   */
  def init(sc: SparkContext, forward: Long => Unit): Unit = synchronized {
    shutdown()
    state = new State(sc, forward)
  }

  /**
   * Attaches the listener to the context's ContextCleaner, which Spark builds after the driver
   * plugin's init and before its registerMetrics, which calls this. A context without a cleaner
   * cleans nothing, so the recording stops.
   */
  def attach(): Unit = synchronized {
    val s = state
    if (s != null) {
      s.sc.cleaner match {
        case Some(cleaner) =>
          cleaner.attachListener(new GpuBroadcastCleanerListener(s.broadcasts, s.forward))
        case None =>
          state = null
      }
    }
  }

  /** Records a GPU broadcast, while the broadcast part runs. */
  def register(broadcastId: Long): Unit = {
    val s = state
    if (s != null) {
      s.broadcasts.add(broadcastId)
    }
  }

  /** What the recording holds now, or nothing awaiting and nothing cleaned without one. */
  def tracking: Tracking = {
    val s = state
    if (s != null) s.broadcasts.read else Tracking(awaitingCleaning = false, cleaned = 0L)
  }

  /**
   * Stops the recording, when the driver plugin shuts down. ContextCleaner cannot detach its
   * listener, so the set empties and the listener forwards nothing more.
   */
  def shutdown(): Unit = synchronized {
    val s = state
    state = null
    if (s != null) {
      s.broadcasts.clear()
    }
  }
}
