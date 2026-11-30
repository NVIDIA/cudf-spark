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


/*** spark-rapids-shim-json-lines
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids

import java.io.IOException

import scala.collection.mutable.ArrayBuffer
import scala.util.control.NonFatal

import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.shuffle.{RapidsShuffleServer, RapidsShuffleTransport}

import org.apache.spark.internal.Logging
import org.apache.spark.scheduler.MapStatusWithStats
import org.apache.spark.shuffle.ShuffleWriter
import org.apache.spark.shuffle.api.ShuffleMapOutputWriter
import org.apache.spark.storage._

abstract class RapidsShuffleWriter[K, V]()
      extends ShuffleWriter[K, V]
        with Logging {
  protected var myMapStatus: Option[MapStatusWithStats] = None
  
  // Track all ShuffleMapOutputWriters created during write
  // Needed for proper cleanup on error or for partial files
  protected val mapOutputWriters = new ArrayBuffer[ShuffleMapOutputWriter]()
  /**
   * Are we in the process of stopping? Because map tasks can call stop() with success = true
   * and then call stop() with success = false if they get an exception, we want to make sure
   * we don't try deleting files, etc twice.
   */
  private var stopping = false

  def getMapStatus(
    loc: BlockManagerId,
    uncompressedSizes: Array[Long],
    mapTaskId: Long): MapStatusWithStats = {
    MapStatusWithStats(loc, uncompressedSizes, mapTaskId)
  }

  protected def registerMapOutputWriter(writer: ShuffleMapOutputWriter): Unit = {
    val alreadyStopping = mapOutputWriters.synchronized {
      if (stopping) {
        true
      } else {
        mapOutputWriters += writer
        false
      }
    }
    if (alreadyStopping) {
      try {
        writer.abort(null)
      } catch {
        case NonFatal(e) =>
          logWarning(s"Failed to abort map output writer: ${e.getMessage}")
      }
      throw new IOException("Shuffle writer has already been stopped")
    }
  }

  /** Hook called before aborting map output writers so subclasses can stop background tasks. */
  protected def onAbort(): Unit = ()

  /**
   * Atomically run `publish` and release ownership of tracked map output writers only if the
   * writer has not started stopping. Prevents a concurrent `stop(false)` from closing handles
   * that are being handed off to the shuffle catalog, and prevents publishing handles that
   * `stop(false)` has already begun aborting.
   */
  protected def transferMapOutputWritersIfNotStopping[T](publish: => T): T = {
    mapOutputWriters.synchronized {
      if (stopping) {
        throw new IOException("Shuffle writer has already been stopped")
      }
      val result = publish
      mapOutputWriters.clear()
      result
    }
  }

  override def stop(success: Boolean): Option[MapStatusWithStats] = {
    val shouldStop = mapOutputWriters.synchronized {
      if (stopping) {
        false
      } else {
        stopping = true
        true
      }
    }
    if (!shouldStop) {
      None
    } else if (success) {
      if (myMapStatus.isEmpty) {
        // should not happen, but adding it just in case (this differs from Spark)
        cleanupTempData()
        throw new IllegalStateException("Cannot call stop(true) without having called write()");
      }
      myMapStatus
    } else {
      cleanupTempData()
      None
    }
  }

  private def cleanupTempData(): Unit = {
    onAbort()
    val writersToAbort = mapOutputWriters.synchronized {
      val copy = mapOutputWriters.toArray
      mapOutputWriters.clear()
      copy
    }
    // Abort all map output writers to clean up temp files
    writersToAbort.foreach { writer =>
      try {
        writer.abort(null)
      } catch {
        case e: Exception =>
          logWarning(s"Failed to abort map output writer: ${e.getMessage}")
      }
    }
  }
}

abstract class RapidsCachingWriterBase[K, V](
   blockManager: BlockManager,
   handle: GpuShuffleHandle[K, V],
   mapId: Long,
   rapidsShuffleServer: Option[RapidsShuffleServer],
   catalog: ShuffleBufferCatalog)
  extends ShuffleWriter[K, V]
    with Logging {
  protected val numParts = handle.dependency.partitioner.numPartitions
  protected val sizes = new Array[Long](numParts)
  /** The buffers this writer added to the catalog, the only ones it may remove on failure. */
  protected val writtenBufferIds = new ArrayBuffer[ShuffleBufferId]()

  /**
   * Used to remove shuffle buffers when the writing task detects an error, calling `stop(false)`
   */
  private def cleanStorage(): Unit = {
    catalog.removeCachedHandles(writtenBufferIds)
    writtenBufferIds.clear()
  }

  override def stop(success: Boolean): Option[MapStatusWithStats] = {
    NvtxRegistry.RAPIDS_CACHING_WRITER_CLOSE.push()
    try {
      if (!success) {
        cleanStorage()
        None
      } else {
        // upon seeing this port, the other side will try to connect to the port
        // in order to establish an UCX endpoint (on demand), if the topology has "rapids" in it.
        val shuffleServerId = if (rapidsShuffleServer.isDefined) {
          val originalShuffleServerId = rapidsShuffleServer.get.originalShuffleServerId
          val server = rapidsShuffleServer.get
          BlockManagerId(
            originalShuffleServerId.executorId,
            originalShuffleServerId.host,
            originalShuffleServerId.port,
            Some(s"${RapidsShuffleTransport.BLOCK_MANAGER_ID_TOPO_PREFIX}=${server.getPort}"))
        } else {
          blockManager.shuffleServerId
        }
        logInfo(s"Done caching shuffle success=$success, server_id=$shuffleServerId, "
          + s"map_id=$mapId, sizes=${sizes.mkString(",")}")
        Some(MapStatusWithStats(shuffleServerId, sizes, mapId))
      }
    } finally {
      NvtxRegistry.RAPIDS_CACHING_WRITER_CLOSE.pop()
    }
  }

}
