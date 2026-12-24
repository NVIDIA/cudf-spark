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

import com.nvidia.spark.rapids.QueryEndReclaimPolicy.Part

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.api.plugin.PluginContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.rapids.{DriverGcTrigger, GpuBroadcastCleanerListener,
  GpuBroadcastReleaser, GpuShuffleEnv, GpuShuffleRegistry, UcxSqlEndListener}

/** The checks that decide which parts of the query-end reclaim run in UCX mode. */
private[rapids] object UcxShuffleReclaim {
  private val CleanerTrackingKey = "spark.cleaner.referenceTracking"
  private val CleanerBlockingKey = "spark.cleaner.referenceTracking.blocking"

  def isReclaimCandidate(shuffleId: Int): Boolean = {
    val ids = GpuShuffleRegistry.get
    ids != null && ids.contains(shuffleId) && !GpuShuffleRegistry.isPipelinedShuffle(shuffleId)
  }
  def filterReclaimable(shuffleIds: Seq[Int]): Seq[Int] =
    shuffleIds.filterNot(GpuShuffleRegistry.isPipelinedShuffle)

  /**
   * Why the UCX reclaim of a part must not run, or None when it may. The driver plugin and the
   * executor plugin both call this, so the two sides agree. It reads the configured shuffle
   * manager, since Spark 4 has not built one when the driver plugin starts.
   *
   * @param part the part of the policy to check
   * @param policy the parts that the policy names
   * @param conf the RAPIDS configuration
   * @param sparkConf the Spark configuration, which names the shuffle manager and how Spark's
   *                  ContextCleaner runs
   * @param isDataBricks whether the plugin runs on a Databricks shim
   * @return the first check that failed, with the configured value it found, or None
   */
  def refusal(
      part: Part.Value,
      policy: QueryEndReclaimPolicy,
      conf: RapidsConf,
      sparkConf: SparkConf,
      isDataBricks: Boolean): Option[String] = {
    val policyKey = RapidsConf.RECLAIM_ON_QUERY_END.key
    val notRun = s"$policyKey names $part, but its UCX reclaim does not run"
    if (!policy.parts.contains(part)) {
      Some(s"$policyKey does not name $part")
    } else if (!conf.isUCXShuffleManagerMode) {
      Some(s"$notRun: ${RapidsConf.SHUFFLE_MANAGER_MODE.key} is ${conf.shuffleManagerMode}, " +
        "and it runs only in UCX mode")
    } else if (!GpuShuffleEnv.isRapidsShuffleConfigured(sparkConf)) {
      val manager = sparkConf.getOption("spark.shuffle.manager").getOrElse("unset")
      Some(s"$notRun: spark.shuffle.manager is $manager, and it needs " +
        GpuShuffleEnv.RAPIDS_SHUFFLE_CLASS)
    } else if (isDataBricks) {
      Some(s"$notRun on Databricks")
    } else if (!conf.isSqlExecuteOnGPU) {
      // no GPU is set up then, so the executor's reclaim endpoint could not start its thread
      Some(s"$notRun: ${RapidsConf.SQL_MODE.key} is not executeOnGPU")
    } else if (part == Part.Broadcast && !sparkConf.getBoolean(CleanerTrackingKey, true)) {
      Some(s"$notRun: $CleanerTrackingKey is false, so Spark cleans no broadcast")
    } else if (part == Part.Broadcast && !sparkConf.getBoolean(CleanerBlockingKey, true)) {
      // an executor could release a value while its block stays, and evicting that block fails
      Some(s"$notRun: $CleanerBlockingKey is false, so Spark can report a broadcast cleaned " +
        "before the executors removed its blocks")
    } else {
      None
    }
  }

  /**
   * Whether the executors poll the driver for the query-end reclaim, which they do when any part
   * of the policy runs. The driver plugin starts the manager that answers the polls on the same
   * check, so the two sides agree.
   */
  def pollAdmitted(
      policy: QueryEndReclaimPolicy,
      conf: RapidsConf,
      sparkConf: SparkConf,
      isDataBricks: Boolean): Boolean =
    Part.values.exists(refusal(_, policy, conf, sparkConf, isDataBricks).isEmpty)
}

/** The driver side of the UCX shuffle reclaim, which the driver plugin starts and calls. */
private[rapids] object UcxShuffleReclaimDriver extends Logging {
  /**
   * Starts the manager that answers the executors' polls when `UcxShuffleReclaim.pollAdmitted`
   * admits them. When `UcxShuffleReclaim.refusal` admits the broadcast part, starts recording
   * GPU broadcasts, whose cleaner listener the driver plugin attaches in registerMetrics, and
   * forcing the driver GC that lets the cleaner find them. When it admits the shuffle part,
   * starts the GPU shuffle registry and the UCX listener on the shared listener queue, as
   * MULTITHREADED's listener is. Logs each part's refusal when the policy names it. First it
   * shuts down what another context started, since Spark never shuts down the plugins of a
   * context whose plugin init failed.
   *
   * @return the listener it registered, which the driver plugin shuts down
   */
  def start(
      sc: SparkContext,
      conf: RapidsConf,
      sparkConf: SparkConf): Option[UcxSqlEndListener] = {
    DriverGcTrigger.shutdown()
    GpuBroadcastCleanerListener.shutdown()
    ShuffleCleanupManager.shutdownIfOtherContext(sc)
    GpuShuffleRegistry.shutdown()
    val policy = conf.queryEndReclaimPolicy
    val isDataBricks = VersionUtils.isDataBricks
    val broadcastRefusal =
      UcxShuffleReclaim.refusal(Part.Broadcast, policy, conf, sparkConf, isDataBricks)
    // read before anything starts, so that a value they reject fails the start with nothing to
    // undo, and unused when the broadcast part is refused
    val (driverGcDelayMs, driverGcMinIntervalMs) = if (broadcastRefusal.isEmpty) {
      (conf.queryEndReclaimDriverGcDelayMs, conf.queryEndReclaimDriverGcMinIntervalMs)
    } else {
      (0, 0)
    }
    if (UcxShuffleReclaim.pollAdmitted(policy, conf, sparkConf, isDataBricks)) {
      ShuffleCleanupManager.init(sc)
    }
    broadcastRefusal match {
      case None =>
        GpuBroadcastCleanerListener.init(sc, broadcastId =>
          Option(ShuffleCleanupManager.get).foreach(_.releaseBroadcast(broadcastId)))
        DriverGcTrigger.start(sc, driverGcDelayMs, driverGcMinIntervalMs)
        logInfo("Recording GPU broadcasts for UCX broadcast reclaim")
      case Some(reason) =>
        if (policy.parts.contains(Part.Broadcast)) {
          logWarning(reason)
        }
    }
    UcxShuffleReclaim.refusal(Part.Shuffle, policy, conf, sparkConf, isDataBricks) match {
      case None =>
        GpuShuffleRegistry.init()
        val listener = new UcxSqlEndListener(
          isCandidate = UcxShuffleReclaim.isReclaimCandidate,
          reclaim = (executionId, shuffleIds, watermark) => {
            val materialized = UcxShuffleReclaim.filterReclaimable(shuffleIds)
            if (materialized.nonEmpty) {
              Option(ShuffleCleanupManager.get).foreach(
                _.reclaimAfterExecution(executionId, materialized, watermark))
            }
          })
        sc.addSparkListener(listener)
        logInfo("ShuffleCleanupManager and listener initialized for UCX shuffle reclaim")
        Some(listener)
      case Some(reason) =>
        if (policy.parts.contains(Part.Shuffle)) {
          logWarning(reason)
        }
        None
    }
  }

  /** Answers an executor's poll, with no request when no manager runs. */
  def handlePoll(msg: RapidsShuffleReclaimPollMsg): RapidsShuffleReclaimResponseMsg = {
    val manager = ShuffleCleanupManager.get
    if (manager != null) {
      manager.handleReclaimPoll(msg.executorId)
    } else {
      RapidsShuffleReclaimResponseMsg(Array.empty)
    }
  }

  /** Hands an executor's reclaim results to the manager, if one runs. */
  def handleResult(msg: RapidsShuffleReclaimResultMsg): Unit = {
    val manager = ShuffleCleanupManager.get
    if (manager != null) {
      manager.handleReclaimResult(msg.executorId, msg.results)
    }
  }
}

/** The executor side of the UCX shuffle reclaim, which the executor plugin starts. */
private[rapids] object UcxShuffleReclaimExecutor extends Logging {
  /**
   * Starts the executor's reclaim endpoint when `UcxShuffleReclaim.pollAdmitted` admits it. The
   * driver starts its manager on the same check, so the endpoint's polls find one. The executor
   * plugin calls this only where it sets up the GPU, which the test-only per-task RMM init skips,
   * and then the driver's requests expire.
   *
   * @return the started endpoint, which the executor plugin closes before the device shutdown
   */
  def start(
      pluginContext: PluginContext,
      conf: RapidsConf,
      sparkConf: SparkConf): Option[ShuffleCleanupEndpoint] = {
    if (UcxShuffleReclaim.pollAdmitted(conf.queryEndReclaimPolicy, conf, sparkConf,
        VersionUtils.isDataBricks)) {
      logInfo("Initializing shuffle reclaim endpoint for UCX mode")
      // the driver names cleaned GPU broadcasts only when it admits the broadcast part
      val endpoint = new ShuffleCleanupEndpoint(pluginContext, ucxReclaimer =
        Some(new UcxCatalogReclaimer(send = UcxCatalogReclaimer.sendTo(pluginContext),
          releaseBroadcasts = GpuBroadcastReleaser.release)))
      endpoint.start()
      Some(endpoint)
    } else {
      None
    }
  }
}
