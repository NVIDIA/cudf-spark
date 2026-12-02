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

import java.util.Objects
import java.util.concurrent.atomic.AtomicBoolean

import scala.util.control.NonFatal

import com.nvidia.spark.rapids.perf.ScanSplitHeuristic
import org.apache.iceberg.SchemaParser

import org.apache.spark.SparkContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.connector.read.{Batch, InputPartition, PartitionReaderFactory, Scan}
import org.apache.spark.util.SerializableConfiguration

class GpuSparkBatch(
    val cpuBatch: Batch,
    val parentScan: GpuSparkScan,
) extends Batch  {
  override def createReaderFactory(): PartitionReaderFactory = {
    new GpuReaderFactory(
      parentScan.metrics,
      parentScan.rapidsConf,
      parentScan.queryUsesInputFile,
      parentScan.splitTotals.filter(_ => GpuSparkBatch.sizable(parentScan.cpuScan)))
  }

  override def planInputPartitions(): Array[InputPartition] = {
    val expectedSchema = GpuSparkScanAccess.expectedSchema(cpuBatch)
    val expectedSchemaString = SchemaParser.toJson(expectedSchema)

    // Spark can plan a scan from a background thread where the thread-local active
    // SparkSession is not set. The application SparkContext is not thread-local.
    val sparkContext = SparkContext.getOrCreate()
    val hadoopConf = sparkContext.broadcast(
      new SerializableConfiguration(sparkContext.hadoopConfiguration))

    // The same key and size are used to decide and to record; no key, nothing recorded.
    val key = if (GpuSparkBatch.sizable(parentScan.cpuScan)) parentScan.historyKey() else None
    lazy val listedBytes =
      GpuSparkScanAccess.dataBytes(GpuSparkScanAccess.tasks(parentScan.cpuScan))
    val cpuPartitions = key.flatMap { k =>
      GpuSparkBatch.regroup(parentScan.cpuScan, cpuBatch, listedBytes, (listed, icebergSplit) =>
        // Planning can run without an active session.
        SparkSession.getActiveSession.orElse(SparkSession.getDefaultSession)
          .fold(icebergSplit) { spark =>
            // Like an explicit split size, a learned split is not held to Iceberg's adaptive
            // parallelism; it keeps the parallelism Spark keeps for file scans.
            ScanSplitHeuristic.learnedFileSplit(Some(k), spark, listed, icebergSplit)
          })
    }.getOrElse(cpuBatch.planInputPartitions())
    val partitions: Array[InputPartition] = cpuPartitions.map { partition =>
      new GpuSparkInputPartition(partition,
        parentScan.rapidsConf,
        hadoopConf,
        expectedSchemaString)
    }
    parentScan.notePlanning(partitions.length, listedBytes, key)
    partitions
  }

  override def hashCode(): Int = {
    Objects.hash(cpuBatch, parentScan)
  }

  override def equals(obj: Any): Boolean = {
    obj match {
      case that: GpuSparkBatch =>
        this.cpuBatch == that.cpuBatch && this.parentScan == that.parentScan
      case _ => false
    }
  }
}

object GpuSparkBatch extends Logging {

  private val warnedNotRegrouped = new AtomicBoolean(false)

  /**
   * Whether history sizes and records this scan. Not metadata tables, scans grouped by partition
   * key, or scans with delete files (merge-on-read, deletion vectors): their delete files' bytes
   * and columns are not the data files' ratio, and the GPU reader disables coalescing for them.
   * A `split-size` read option keeps Iceberg's groups (see `regroup`) but is still recorded.
   */
  def sizable(cpuScan: Scan): Boolean =
    try {
      GpuSparkScanAccess.isBatchQueryScan(cpuScan) &&
        !GpuSparkScanAccess.isMetadataScan(cpuScan) &&
        GpuSparkScanAccess.groupingKeyType(cpuScan).fields().isEmpty &&
        !GpuSparkScanAccess.hasDeletes(GpuSparkScanAccess.tasks(cpuScan))
    } catch {
      case NonFatal(e) =>
        logDebug(s"Iceberg scan not sized by history: $e")
        false
    }

  /**
   * The scan's tasks regrouped by `decide(listedBytes, icebergSplit)`, or None to keep Iceberg's
   * groups: for a scan that is not `sizable`, or has a `split-size` read option.
   */
  def regroup(
      cpuScan: Scan,
      cpuBatch: Batch,
      listedBytes: => Long,
      decide: (Long, Long) => Long): Option[Array[InputPartition]] = {
    try {
      if (!sizable(cpuScan) || GpuSparkScanAccess.hasExplicitSplitSize(cpuScan)) {
        None
      } else {
        val icebergSplit = GpuSparkScanAccess.splitSize(cpuScan)
        val split = decide(listedBytes, icebergSplit)
        if (split == icebergSplit) {
          None
        } else {
          val partitions = GpuSparkScanAccess.planInputPartitions(cpuScan, cpuBatch, split)
          logInfo(s"scan.split: table=${GpuSparkScanAccess.table(cpuScan).name()} regrouped " +
            s"into ${partitions.length} partitions, split=$split")
          Some(partitions)
        }
      }
    } catch {
      case NonFatal(e) =>
        if (warnedNotRegrouped.compareAndSet(false, true)) {
          logWarning("Iceberg scan not regrouped, keeping Iceberg's groups; later failures " +
            "are logged at debug level", e)
        } else {
          logDebug(s"Iceberg scan not regrouped, keeping Iceberg's groups: $e")
        }
        None
    }
  }
}
