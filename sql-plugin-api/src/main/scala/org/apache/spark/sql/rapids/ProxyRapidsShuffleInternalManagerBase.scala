/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

import com.nvidia.spark.rapids.ShimLoader

import org.apache.spark.{ShuffleDependency, SparkConf, TaskContext}
import org.apache.spark.shuffle._


/**
 * Trait that makes it easy to check whether we are dealing with a RAPIDS Shuffle Manager.
 */
trait RapidsShuffleManagerLike {
  def isDriver: Boolean
  def initialize: Unit
}

/**
 * Delegation trait for getReader. This trait has a version-independent
 * signature that works across all Spark versions.
 */
trait ProxyShuffleReaderDelegate {
  def getReaderImpl[K, C](
      handle: ShuffleHandle,
      startMapIndex: Int,
      endMapIndex: Int,
      startPartition: Int,
      endPartition: Int,
      context: TaskContext,
      metrics: ShuffleReadMetricsReporter): ShuffleReader[K, C]

  def shuffleBlockResolver: ShuffleBlockResolver
}

/**
 * A simple proxy wrapper allowing to delay loading of the
 * real implementation to a later point when ShimLoader
 * has already updated Spark classloaders.
 *
 * The bytecode will differ across Spark versions where ShuffleManager's
 * abstract methods change (e.g., DB 17.3 adds prismMapStatusEnabled to getReader).
 * The binary-dedupe check exempts this class.
 *
 * @param conf
 * @param isDriver
 */
class ProxyRapidsShuffleInternalManagerBase(
    conf: SparkConf,
    override val isDriver: Boolean
) extends RapidsShuffleManagerLike with ShuffleManager {

  // Set once `realImpl` exists so `stop()` can tell an initialized manager from one never loaded.
  @volatile private var realImplInitialized = false

  // Touched in the plugin code after the shim initialization is complete.
  protected lazy val realImpl: ShuffleManager = {
    val impl = ShimLoader.newInternalShuffleManager(conf, isDriver).asInstanceOf[ShuffleManager]
    realImplInitialized = true
    impl
  }

  // This function touches the lazy val `realImpl` so we actually instantiate
  // the manager. This is called from both the driver and executor.
  // In the driver, it's mostly to display information on how to enable/disable the manager.
  // In the executor it does not start the UCXShuffleTransport: the transport and its bounce
  // buffers are created on first use, after the RMM pool is sized.
  override def initialize: Unit = realImpl

  /**
   * Return the real implementation
   */
  def getRealImpl: ShuffleManager = realImpl

  def getWriter[K, V](
      handle: ShuffleHandle,
      mapId: Long,
      context: TaskContext,
      metrics: ShuffleWriteMetricsReporter
  ): ShuffleWriter[K, V] = {
    realImpl.getWriter(handle, mapId, context, metrics)
  }

  // 7-parameter getReader (Spark 3.x / 4.x OSS).
  // Implements ShuffleManager.getReader for non-DB-17.3 versions.
  def getReader[K, C](
      handle: ShuffleHandle,
      startMapIndex: Int,
      endMapIndex: Int,
      startPartition: Int,
      endPartition: Int,
      context: TaskContext,
      metrics: ShuffleReadMetricsReporter): ShuffleReader[K, C] = {
    realImpl.asInstanceOf[ProxyShuffleReaderDelegate]
      .getReaderImpl(handle, startMapIndex, endMapIndex,
        startPartition, endPartition, context, metrics)
  }

  // 8-parameter getReader (Databricks 17.3 with prismMapStatusEnabled).
  // Implements ShuffleManager.getReader for DB 17.3.
  def getReader[K, C](
      handle: ShuffleHandle,
      startMapIndex: Int,
      endMapIndex: Int,
      startPartition: Int,
      endPartition: Int,
      context: TaskContext,
      metrics: ShuffleReadMetricsReporter,
      prismMapStatusEnabled: Boolean): ShuffleReader[K, C] = {
    realImpl.asInstanceOf[ProxyShuffleReaderDelegate]
      .getReaderImpl(handle, startMapIndex, endMapIndex,
        startPartition, endPartition, context, metrics)
  }

  def registerShuffle[K, V, C](
      shuffleId: Int,
      dependency: ShuffleDependency[K, V, C]
  ): ShuffleHandle = {
    realImpl.registerShuffle(shuffleId, dependency)
  }

  def unregisterShuffle(shuffleId: Int): Boolean = realImpl.unregisterShuffle(shuffleId)

  private lazy val realShuffleBlockResolver: ShuffleBlockResolver =
    realImpl.asInstanceOf[ProxyShuffleReaderDelegate].shuffleBlockResolver

  def shuffleBlockResolver: ShuffleBlockResolver = realShuffleBlockResolver

  def stop(): Unit = {
    // Spark may stop a manager it never initialized, so read the flag without forcing `realImpl`.
    // Stop outside the monitor so a slow teardown does not hold this proxy's lock.
    val impl = synchronized {
      if (realImplInitialized) realImpl else null
    }
    if (impl != null) {
      impl.stop()
    }
  }
}
