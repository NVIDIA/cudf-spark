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

import scala.collection.JavaConverters._
import scala.collection.mutable
import scala.util.control.NonFatal

import com.nvidia.spark.rapids.iceberg.ShimUtils
import com.nvidia.spark.rapids.perf.ScanSplitHeuristic
import org.apache.iceberg.{ScanTask, SchemaParser}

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
      // The GPU batch scan exec creates the reader factory after the scan's final planning.
      parentScan.splitTotals.filter(_ => parentScan.plannedForRecording))
  }

  override def planInputPartitions(): Array[InputPartition] = {
    val expectedSchema = GpuSparkScanAccess.expectedSchema(cpuBatch)
    val expectedSchemaString = SchemaParser.toJson(expectedSchema)

    // Spark can plan a scan from a background thread where the thread-local active
    // SparkSession is not set. The application SparkContext is not thread-local.
    val sparkContext = SparkContext.getOrCreate()
    val hadoopConf = sparkContext.broadcast(
      new SerializableConfiguration(sparkContext.hadoopConfiguration))

    // Runtime filters may change both the selected files and their associated deletes.
    val scan = parentScan.cpuScan
    val canRegroup = parentScan.sizable && GpuSparkBatch.withoutDeletes(scan)
    val key = if (canRegroup) parentScan.historyKey() else None
    lazy val tasks = GpuSparkScanAccess.tasks(scan)
    lazy val listedBytes = GpuSparkScanAccess.dataBytes(tasks)
    val regrouped = if (canRegroup) {
      GpuSparkBatch.regroup(scan, cpuBatch, icebergSplit => {
        val spark = GpuSparkScanAccess.sparkSession(scan)
        // A learned split takes precedence. Keep the history key and size bucket based on
        // actual data bytes, without the synthetic cost of opening each file.
        val defaultSplit = if (GpuSparkScanAccess.usesAdaptiveSplitSize(scan)) {
          GpuSparkBatch.fileSplitBytes(spark, tasks.asScala, icebergSplit)
        } else {
          icebergSplit
        }
        ScanSplitHeuristic.learnedFileSplit(key, spark, listedBytes, defaultSplit)
      })
    } else {
      None
    }
    val cpuPartitions = regrouped.getOrElse(cpuBatch.planInputPartitions())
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
   * Spark FilePartition.maxSplitBytes for the files left after Iceberg pruning. Count each
   * file once even if several tasks refer to it. Leave empty and non-file scans unchanged.
   */
  private[source] def fileSplitBytes(spark: SparkSession, tasks: Iterable[ScanTask],
      icebergSplit: Long): Long = {
    val conf = spark.sessionState.conf
    val openCost = conf.filesOpenCostInBytes
    if (tasks.isEmpty || !tasks.forall(_.isFileScanTask)) {
      icebergSplit
    } else {
      val seen = mutable.HashSet.empty[String]
      val total = tasks.iterator.map(_.asFileScanTask().file())
        .filter(file => seen.add(ShimUtils.locationOf(file)))
        .map(_.fileSizeInBytes() + openCost).sum
      val target = math.min(conf.filesMaxPartitionBytes,
        math.max(openCost, total / ScanSplitHeuristic.minPartitionNum(spark)))
      // Iceberg requires a positive target even when Spark's open cost is zero.
      if (target > 0) target else icebergSplit
    }
  }

  /**
   * Whether the scan's tasks have no delete files (merge-on-read, deletion vectors). History
   * neither sizes nor records a scan with delete files: their bytes and columns are not the data
   * files' ratio, and the GPU reader disables coalescing for them.
   */
  def withoutDeletes(cpuScan: Scan): Boolean =
    try {
      !GpuSparkScanAccess.hasDeletes(GpuSparkScanAccess.tasks(cpuScan))
    } catch {
      case NonFatal(e) =>
        logDebug(s"Iceberg scan not regrouped: $e")
        false
    }

  /**
   * The tasks of a sizable scan without delete files (see `GpuSparkScan.sizable` and
   * `withoutDeletes`) regrouped by `decide(icebergSplit)`. Keep the original groups on an
   * explicit read option, an unchanged target or a planning failure.
   */
  def regroup(
      cpuScan: Scan,
      cpuBatch: Batch,
      decide: Long => Long): Option[Array[InputPartition]] = {
    try {
      if (GpuSparkScanAccess.hasExplicitSplitSize(cpuScan)) {
        None
      } else {
        val icebergSplit = GpuSparkScanAccess.splitSize(cpuScan)
        val split = decide(icebergSplit)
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
