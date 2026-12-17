/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.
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

import java.util.Locale

import scala.util.control.NonFatal

import ai.rapids.cudf.Cuda
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.RowBasedShuffleChecksumConf
import com.nvidia.spark.rapids.shims.ShuffleManagerShimUtils

import org.apache.spark.{SparkConf, SparkEnv}
import org.apache.spark.internal.{config, Logging}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.ExecutorBroadcastCache
import org.apache.spark.util.Utils

class GpuShuffleEnv(rapidsConf: RapidsConf) extends Logging {
  private var initializedBroadcastCache:
      Option[ExecutorBroadcastCache[SpillableColumnarBatch]] = None
  private var broadcastCacheClosed = false

  protected def createBroadcastCache(): ExecutorBroadcastCache[SpillableColumnarBatch] =
    new ExecutorBroadcastCache[SpillableColumnarBatch](owned => {
      // Unregister can run on an RPC thread that has not selected this executor's device.
      GpuDeviceManager.getDeviceId().foreach(Cuda.setDevice)
      Arm.withResource(owned)(_ => ())
    })

  private[rapids] def broadcastCache:
      ExecutorBroadcastCache[SpillableColumnarBatch] = synchronized {
    require(!broadcastCacheClosed, "Executor broadcast cache is closed")
    initializedBroadcastCache.getOrElse {
      val cache = createBroadcastCache()
      initializedBroadcastCache = Some(cache)
      cache
    }
  }

  private[rapids] def isBroadcastCacheInitialized: Boolean = synchronized {
    initializedBroadcastCache.nonEmpty
  }

  private[rapids] def invalidateBroadcastAndThen(id: Int)(cleanup: => Unit): Unit = {
    // Cleanup must not initialize an unused feature, or consult task-local SQL configuration.
    val cache = synchronized { initializedBroadcastCache }
    Utils.tryWithSafeFinally {
      cache.foreach(_.invalidate(id))
    } {
      cleanup
    }
  }

  private[rapids] def reclaimBroadcastAndThen(id: Int, isStopped: () => Boolean)(
      catalogReclaim: => ShuffleReclaimResult): (ShuffleReclaimResult, Int, Long) = {
    val cache = synchronized { initializedBroadcastCache }
    var detached = (0, 0L)
    var result: ShuffleReclaimResult = null
    Utils.tryWithSafeFinally {
      try {
        cache.foreach { c => detached = c.reclaim(id, isStopped, _.sizeInBytes) }
      } catch {
        // Thrown on, it would report the reclaim FAILED for a catalog that freed its buffers.
        case NonFatal(e) =>
          logWarning(s"Failed to dispose a cached broadcast build of shuffle $id while " +
            "reclaiming it", e)
      }
    } {
      result = catalogReclaim
    }
    (result, detached._1, detached._2)
  }

  private[rapids] def closeBroadcastCacheAndThen(cleanup: => Unit): Unit = {
    val cache = synchronized {
      broadcastCacheClosed = true
      val initialized = initializedBroadcastCache
      initializedBroadcastCache = None
      initialized
    }
    Utils.tryWithSafeFinally {
      cache.foreach(_.close())
    } {
      cleanup
    }
  }

  private var shuffleCatalog: ShuffleBufferCatalog = _
  private var shuffleReceivedBufferCatalog: ShuffleReceivedBufferCatalog = _
  private var multithreadedCatalog: MultithreadedShuffleBufferCatalog = _

  private lazy val isRapidsShuffleConfigured: Boolean = {
    val conf = SparkEnv.get.conf
    conf.contains(GpuShuffleEnv.SHUFFLE_MANAGER_CONF) &&
      conf.get(GpuShuffleEnv.SHUFFLE_MANAGER_CONF) == GpuShuffleEnv.RAPIDS_SHUFFLE_CLASS
  }

  lazy val rapidsShuffleCodec: Option[TableCompressionCodec] = {
    val codecName = rapidsConf.shuffleCompressionCodec.toLowerCase(Locale.ROOT)
    if (codecName == "none") {
      None
    } else {
      val codecConfigs = TableCompressionCodec.makeCodecConfig(rapidsConf)
      Some(TableCompressionCodec.getCodec(codecName, codecConfigs))
    }
  }

  def init(): Unit = {
    if (isRapidsShuffleConfigured) {
      shuffleCatalog = new ShuffleBufferCatalog(
        mapIdsCanRepeat = SparkEnv.get.conf.get(config.SHUFFLE_USE_OLD_FETCH_PROTOCOL))
      shuffleReceivedBufferCatalog =
          new ShuffleReceivedBufferCatalog()
      // Initialize MultithreadedShuffleBufferCatalog for MULTITHREADED mode when:
      // 1. skipMerge is enabled
      // 2. External Shuffle Service is disabled (ESS cannot access in-memory catalog)
      // 3. Off-heap memory limits are enabled (prevents OOM from unbounded buffer growth)
      // 4. IO encryption is disabled (a block must be a single encrypted stream)
      if (rapidsConf.isMultiThreadedShuffleManagerMode) {
        if (!rapidsConf.isMultithreadedShuffleSkipMergeEnabled) {
          logInfo(GpuShuffleEnv.MT_SHUFFLE_CATALOG_DISABLED_PREFIX +
            "spark.cudf.shuffle.multithreaded.skipMerge is false")
        } else if (GpuShuffleEnv.isExternalShuffleEnabled) {
          logWarning(GpuShuffleEnv.MT_SHUFFLE_CATALOG_DISABLED_PREFIX +
            "External Shuffle Service (ESS) is enabled. ESS cannot access in-memory catalog. " +
            "Disable ESS (spark.shuffle.service.enabled=false) to use skipMerge feature.")
        } else if (!rapidsConf.offHeapLimitEnabled) {
          logWarning(GpuShuffleEnv.MT_SHUFFLE_CATALOG_DISABLED_PREFIX +
            "spark.cudf.memory.host.offHeapLimit.enabled is false. " +
            "Without off-heap memory limits, shuffle buffers could grow unbounded and cause OOM. " +
            "Set spark.cudf.memory.host.offHeapLimit.enabled=true to use skipMerge feature.")
        } else if (GpuShuffleEnv.isIoEncryptionEnabled(SparkEnv.get.conf)) {
          logWarning(GpuShuffleEnv.MT_SHUFFLE_CATALOG_DISABLED_PREFIX +
            "spark.io.encryption.enabled is true. The catalog serves a block from several " +
            "separately encrypted segments, which a reader cannot decrypt as one stream. " +
            "Partial shuffle files are merged instead.")
        } else {
          multithreadedCatalog = new MultithreadedShuffleBufferCatalog()
          logInfo("MultithreadedShuffleBufferCatalog enabled (ESS disabled, off-heap limits on)")
        }
      }
    }
  }

  def getCatalog: ShuffleBufferCatalog = shuffleCatalog

  def getReceivedCatalog: ShuffleReceivedBufferCatalog = shuffleReceivedBufferCatalog

  def getMultithreadedCatalog: Option[MultithreadedShuffleBufferCatalog] = {
    Option(multithreadedCatalog)
  }

  def getShuffleFetchTimeoutSeconds: Long = {
    SparkEnv.get.conf.getTimeAsSeconds("spark.network.timeout", "120s")
  }
}

@scala.annotation.nowarn("cat=deprecation&origin=org.apache.spark.SparkEnv.shuffleManager")
object GpuShuffleEnv extends Logging {
  private final val SHUFFLE_MANAGER_CONF = "spark.shuffle.manager"
  private final val MT_SHUFFLE_CATALOG_DISABLED_PREFIX =
    "MultithreadedShuffleBufferCatalog disabled - "

  def isUCXShuffleAndEarlyStart(conf: RapidsConf): Boolean = {
    conf.isUCXShuffleManagerMode &&
      conf.shuffleTransportEarlyStart
  }

  val RAPIDS_SHUFFLE_CLASS: String = ShimLoader.getRapidsShuffleManagerClass

  /**
   * Check if the RAPIDS shuffle manager is configured via spark.shuffle.manager
   * and matches the current shim. This check doesn't require the shuffle manager
   * to be instantiated yet.
   */
  def isRapidsShuffleConfigured(sparkConf: SparkConf): Boolean = {
    sparkConf.contains(SHUFFLE_MANAGER_CONF) &&
      sparkConf.get(SHUFFLE_MANAGER_CONF) == RAPIDS_SHUFFLE_CLASS
  }

  @volatile private var env: GpuShuffleEnv = _

  def shutdown() = {
    // check for nulls in tests
    Option(SparkEnv.get)
      .map(_.shuffleManager)
      .collect { case sm: RapidsShuffleManagerLike => sm }
      .foreach(_.stop())

    // when we shut down, make sure we clear `env`, as the convention is that
    // `GpuShuffleEnv.init` will be called to re-establish it
    env = null
  }

  //
  // Functions below get called from the driver or executors
  //

  def isExternalShuffleEnabled: Boolean = {
    SparkEnv.get.blockManager.externalShuffleServiceEnabled
  }

  /** Whether Spark encrypts shuffle and spill data on local disk (spark.io.encryption.enabled). */
  def isIoEncryptionEnabled(conf: SparkConf): Boolean = conf.get(config.IO_ENCRYPTION_ENABLED)

  // Returns true if authentication is requested, which is not supported
  // by the RAPIDS Shuffle Manager
  def isSparkAuthenticateEnabled: Boolean = {
    val conf = SparkEnv.get.conf
    conf.getBoolean("spark.authenticate", false)
  }

  // Returns true if the order-independent (row-based) checksum feature is enabled.
  // This Spark 4.1+ feature (SPARK-51756, SPARK-53575) computes row-based checksums
  // in shuffle writers to detect non-deterministic output across task retries.
  // Not yet supported by the RAPIDS Shuffle Manager (would require GPU-side checksum).
  // Note: this is different from the older spark.shuffle.checksum.enabled (since Spark 3.2)
  // which is for IO-level corruption diagnosis and IS supported by RAPIDS shuffle.
  def isRowBasedChecksumEnabled: Boolean = {
    val conf = SparkEnv.get.conf
    RowBasedShuffleChecksumConf.isEnabled(SQLConf.get, conf)
  }

  //
  // The actual instantiation of the RAPIDS Shuffle Manager is lazy, and
  // this forces the initialization when we know we are ready in the driver and executor.
  //
  def initShuffleManager(): Unit = {
    val shuffleManager = SparkEnv.get.shuffleManager
    if (ShuffleManagerShimUtils.eagerlyInitialized) {
      // skip deferred init
    } else {
      shuffleManager match {
        case rapidsShuffleManager: RapidsShuffleManagerLike =>
          rapidsShuffleManager.initialize
        case _ =>
          val rsmLoaderViaShuffleManager = shuffleManager.getClass.getSuperclass.getInterfaces
            .collectFirst {
              case c if c.getName == classOf[RapidsShuffleManagerLike].getName => c.getClassLoader
            }
          val rsmLoaderDirect = classOf[RapidsShuffleManagerLike].getClassLoader
  
          throw new IllegalStateException(s"Cannot initialize the RAPIDS Shuffle Manager " +
            s"${shuffleManager}! Expected: an instance of RapidsShuffleManagerLike loaded by " +
            s"${rsmLoaderDirect}. Actual: ${shuffleManager} tagged with RapidsShuffleManagerLike " +
            s"loaded by: ${rsmLoaderViaShuffleManager}"
          )
      }
    }
  }

  private def isRapidsShuffleAvailable(
      mode: => RapidsConf.RapidsShuffleManagerMode.Value,
      isSqlExecuteOnGPU: => Boolean): Boolean = {
    // the driver has `mgr` defined when this is checked
    val sparkEnv = SparkEnv.get
    if (sparkEnv == null) {
      // we may hit this in some tests that don't need to use the RAPIDS shuffle manager.
      false
    } else {
      val isRapidsManager = sparkEnv.shuffleManager.isInstanceOf[RapidsShuffleManagerLike]
      if (isRapidsManager) {
        validateRapidsShuffleManager(sparkEnv.shuffleManager.getClass.getName)
      }
      // executors have `env` defined when this is checked
      // in tests
      val isConfiguredInEnv = Option(env).exists(_.isRapidsShuffleConfigured)
      if (isConfiguredInEnv || isRapidsManager) {
        val resolvedMode = mode
        (resolvedMode == RapidsConf.RapidsShuffleManagerMode.MULTITHREADED ||
          (resolvedMode == RapidsConf.RapidsShuffleManagerMode.UCX && !isExternalShuffleEnabled &&
            !isSparkAuthenticateEnabled)) &&
          isSqlExecuteOnGPU
      } else {
        false
      }
    }
  }

  def isRapidsShuffleAvailable(conf: RapidsConf): Boolean =
    isRapidsShuffleAvailable(
      RapidsConf.RapidsShuffleManagerMode.withName(conf.shuffleManagerMode),
      conf.isSqlExecuteOnGPU)

  def useGPUShuffle(conf: RapidsConf): Boolean = {
    conf.shuffleManagerEnabled &&
      conf.isUCXShuffleManagerMode &&
        isRapidsShuffleAvailable(conf)
  }

  def useGPUShuffle(conf: SQLConf): Boolean = {
    RapidsConf.SHUFFLE_MANAGER_ENABLED.get(conf) && {
      val mode = RapidsConf.getShuffleManagerMode(conf)
      mode == RapidsConf.RapidsShuffleManagerMode.UCX &&
        isRapidsShuffleAvailable(mode, RapidsConf.isSqlExecuteOnGPU(conf))
    }
  }

  def useMultiThreadedShuffle(conf: RapidsConf): Boolean = {
    conf.shuffleManagerEnabled &&
      conf.isMultiThreadedShuffleManagerMode &&
      isRapidsShuffleAvailable(conf)
  }

  def useMultiThreadedShuffle(conf: SQLConf): Boolean = {
    RapidsConf.SHUFFLE_MANAGER_ENABLED.get(conf) && {
      val mode = RapidsConf.getShuffleManagerMode(conf)
      mode == RapidsConf.RapidsShuffleManagerMode.MULTITHREADED &&
        isRapidsShuffleAvailable(mode, RapidsConf.isSqlExecuteOnGPU(conf))
    }
  }

  def getCatalog: ShuffleBufferCatalog = if (env == null) {
    null
  } else {
    env.getCatalog
  }

  private[rapids] def getBroadcastCache: ExecutorBroadcastCache[SpillableColumnarBatch] = {
    require(env != null, "GPU shuffle environment has not been initialized")
    env.broadcastCache
  }

  def invalidateBroadcastAndThen(shuffleId: Int)(cleanup: => Unit): Unit = {
    Option(env) match {
      case Some(current) => current.invalidateBroadcastAndThen(shuffleId)(cleanup)
      case None => cleanup
    }
  }

  /**
   * Detaches the cached builds of `shuffleId`, then runs `catalogReclaim`, whatever the detach
   * did. A disposal failure is logged, and a fatal one is thrown once `catalogReclaim` has run.
   *
   * @return what `catalogReclaim` returned, how many builds were detached, and their bytes
   */
  def reclaimBroadcastAndThen(shuffleId: Int, isStopped: () => Boolean)(
      catalogReclaim: => ShuffleReclaimResult): (ShuffleReclaimResult, Int, Long) = {
    Option(env) match {
      case Some(current) => current.reclaimBroadcastAndThen(shuffleId, isStopped)(catalogReclaim)
      case None => (catalogReclaim, 0, 0L)
    }
  }

  /** Retire cached builds before teardown, preserving errors while still running cleanup. */
  def closeBroadcastCacheAndThen(cleanup: => Unit): Unit = {
    Option(env) match {
      case Some(current) => current.closeBroadcastCacheAndThen(cleanup)
      case None => cleanup
    }
  }

  def getMultithreadedCatalog: Option[MultithreadedShuffleBufferCatalog] = {
    Option(env).flatMap(_.getMultithreadedCatalog)
  }

  private def validateRapidsShuffleManager(shuffManagerClassName: String): Unit = {
    if (shuffManagerClassName != RAPIDS_SHUFFLE_CLASS) {
      throw new IllegalStateException(s"RapidsShuffleManager class mismatch (" +
          s"${shuffManagerClassName} != $RAPIDS_SHUFFLE_CLASS). " +
          s"Check that configuration setting spark.shuffle.manager is correct for the Spark " +
          s"version being used.")
    }
  }

  //
  // Functions below only get called from the executor
  //

  def init(conf: RapidsConf): Unit = {
    val shuffleEnv = new GpuShuffleEnv(conf)
    shuffleEnv.init()
    env = shuffleEnv
  }

  def getReceivedCatalog: ShuffleReceivedBufferCatalog = env.getReceivedCatalog

  def rapidsShuffleCodec: Option[TableCompressionCodec] = env.rapidsShuffleCodec

  def shuffleFetchTimeoutSeconds: Long = env.getShuffleFetchTimeoutSeconds
}
