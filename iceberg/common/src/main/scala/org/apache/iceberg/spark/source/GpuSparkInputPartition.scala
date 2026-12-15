/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

package org.apache.iceberg.spark.source

import scala.collection.JavaConverters._
import scala.collection.mutable
import scala.util.control.NonFatal

import com.nvidia.spark.rapids.RapidsConf
import com.nvidia.spark.rapids.filecache.FileCacheLocalityManager
import com.nvidia.spark.rapids.iceberg.ShimUtils
import org.apache.iceberg.{Schema, SchemaParser}

import org.apache.spark.broadcast.Broadcast
import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.connector.read.{HasPartitionKey, InputPartition}
import org.apache.spark.util.SerializableConfiguration

class GpuSparkInputPartition(val cpuPartition: InputPartition,
    rapidsConf: RapidsConf,
    val hadoopConf: Broadcast[SerializableConfiguration],
    val expectedSchemaStr: String,
    useCacheLocations: Boolean) extends
  InputPartition with HasPartitionKey with Serializable {

  private val cpuPartitionWithKey: HasPartitionKey = cpuPartition match {
    case withKey: HasPartitionKey => withKey
    case other =>
      throw new IllegalArgumentException(
        s"Iceberg input partition ${other.getClass.getName} does not provide a partition key")
  }

  val maxReadBatchSizeRows: Int = rapidsConf.maxReadBatchSizeRows
  val maxReadBatchSizeBytes: Long = rapidsConf.maxReadBatchSizeBytes
  val gpuTargetBatchSizeBytes: Long = rapidsConf.gpuTargetBatchSizeBytes
  val maxGpuColumnSizeBytes: Long = rapidsConf.maxGpuColumnSizeBytes
  val chunkedReaderEnabled: Boolean = rapidsConf.chunkedReaderEnabled
  val skipReadEstimate: Boolean = rapidsConf.skipReadEstimate(chunkedReaderEnabled)
  val validateDeletionVectorCrc: Boolean = rapidsConf.validateIcebergDeletionVectorCrc
  val dictionaryHeaderReadBytes: Int = rapidsConf.icebergDictionaryHeaderReadBytes
  val dictionaryMaxInitialReadBytes: Int = rapidsConf.icebergDictionaryMaxInitialReadBytes
  val dictionaryMaxPageBytes: Int = rapidsConf.icebergDictionaryMaxPageBytes
  val parquetDebugDumpPrefix: Option[String] = rapidsConf.parquetDebugDumpPrefix
  val parquetDebugDumpAlways: Boolean = rapidsConf.parquetDebugDumpAlways

  val maxChunkedReaderMemoryUsageSizeBytes: Long = {
    if (rapidsConf.limitChunkedReaderMemoryUsage) {
      val limitRatio = rapidsConf.chunkedReaderMemoryUsageRatio
      (limitRatio * rapidsConf.gpuTargetBatchSizeBytes).toLong
    } else {
      0L
    }
  }

  val multiThreadReadNumThreads: Int = rapidsConf.multiThreadReadNumThreads
  val maxNumParquetFilesParallel: Int = rapidsConf.maxNumParquetFilesParallel

  // Resolve hints during partition planning to keep cache lookups off the scheduler thread.
  @transient private val locations = if (useCacheLocations) {
    GpuSparkInputPartition.preferredLocations(cpuPartition,
      file => FileCacheLocalityManager.get.getLocations(file))
  } else {
    cpuPartition.preferredLocations()
  }

  override def preferredLocations(): Array[String] = locations
  override def partitionKey(): InternalRow = cpuPartitionWithKey.partitionKey()

  @transient lazy val expectedSchema: Schema = {
    SchemaParser.fromJson(expectedSchemaStr)
  }
}

object GpuSparkInputPartition extends Logging {
  // On EMR, one of Spark Parquet's three location hints is often an S3 wildcard.
  private val MaxCacheLocations = 2

  /**
   * The cache advertises whole file names. Weight each candidate
   * by the bytes of that file assigned to this partition, as Spark does for Parquet splits.
   */
  private[source] def preferredLocations(partition: InputPartition,
      locationsFor: String => Seq[String]): Array[String] = {
    val weights = mutable.HashMap.empty[String, Long]
    try {
      GpuSparkScanAccess.taskGroup(partition).tasks().asScala.foreach { task =>
        if (task.isFileScanTask) {
          val range = task.asFileScanTask()
          locationsFor(ShimUtils.locationOf(range.file())).foreach { host =>
            if (host != "localhost") {
              weights(host) = weights.getOrElse(host, 0L) + range.length()
            }
          }
        }
      }
    } catch {
      case NonFatal(e) =>
        logDebug("Could not determine Iceberg file cache locations", e)
        weights.clear()
    }
    if (weights.isEmpty) {
      partition.preferredLocations()
    } else {
      weights.toSeq.sortBy(_._2).reverse.take(MaxCacheLocations).map(_._1).toArray
    }
  }
}
