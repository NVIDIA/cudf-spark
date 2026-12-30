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
import scala.util.{Failure, Success, Try}
import scala.util.control.NonFatal

import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.iceberg.{IcebergEncryptionSupport, IcebergFormatVersionSupport, ShimUtils}
import com.nvidia.spark.rapids.parquet.GpuParquetScan
import com.nvidia.spark.rapids.perf.{ExecutionEndCallbacks, PlanKey, RegistersForExecution,
  ScanContext, ScanHistoryKey, ScanSplitHeuristic, SplitTotals}
import org.apache.iceberg.{MetadataColumns, ScanTaskGroup}
import org.apache.iceberg.spark.GpuSparkReadConf
import org.apache.iceberg.spark.source.grouping.SparkAdaptiveGroupingPolicy
import org.apache.iceberg.types.Types

import org.apache.spark.SparkContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.connector.metric.{CustomMetric, CustomTaskMetric}
import org.apache.spark.sql.connector.read.{Batch, Scan, Statistics, SupportsReportStatistics}
import org.apache.spark.sql.connector.read.streaming.MicroBatchStream
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.StructType


abstract class GpuSparkScan(val cpuScan: Scan,
    val rapidsConf: RapidsConf,
    val queryUsesInputFile: Boolean,
) extends GpuScan with SupportsReportStatistics with RegistersForExecution {
  private val readConf: GpuSparkReadConf = new GpuSparkReadConf(
    GpuSparkScanAccess.readConf(cpuScan))

  def readTimestampWithoutZone: Boolean = readConf.handleTimestampWithoutZone()

  override def readSchema(): StructType = cpuScan.readSchema()

  // Spark input-file expressions use the current split's path and offsets for the whole batch.
  override lazy val coalesceAfter: Boolean = !queryUsesInputFile && projectsMetadataOrIdentityColumn

  private def projectsMetadataOrIdentityColumn: Boolean = {
    val schema = GpuSparkScanAccess.expectedSchema(cpuScan)
    val columns = schema.columns().asScala
    if (columns.isEmpty) {
      false
    } else if (columns.exists(field => MetadataColumns.isMetadataColumn(field.fieldId()))) {
      true
    } else {
      // Older files can still supply an identity value after the table's partition spec changes.
      val specs = GpuSparkScanAccess.table(cpuScan).specs().values().asScala
      specs.exists { spec =>
        spec.fields().asScala.exists { field =>
          field.transform().isIdentity() && schema.findField(field.sourceId()) != null
        }
      }
    }
  }

  override def estimateStatistics(): Statistics = GpuSparkScanAccess.estimateStatistics(cpuScan)

  override def toBatch: Batch = {
    new GpuSparkBatch(this)
  }

  // Reuse the scan's settings across batches, even when runtime filters change the files.
  @transient private[source] lazy val adaptiveSettings =
    new SparkAdaptiveGroupingPolicy.Settings(GpuSparkScanAccess.sparkSession(cpuScan))

  /** Preserve the original file boundaries for input file expressions. */
  @transient private[source] lazy val sizable: Boolean =
    !queryUsesInputFile && GpuSparkScan.sizable(cpuScan)

  /**
   * History estimates the ratio of decoded bytes to data bytes. Delete reads can change that
   * ratio, so they skip history lookup and recording. A runtime filter may prune every file
   * with deletes, so check the current tasks on each lookup.
   */
  def historyKey(): Option[PlanKey] = ScanSplitHeuristic.historyKey {
    if (!sizable || GpuSparkScanAccess.hasDeletes(GpuSparkScanAccess.tasks(cpuScan))) {
      None
    } else {
      // History sizes only batch query scans; read their runtime filters, and no other scan's.
      val runtimeFilters =
        if (GpuSparkScanAccess.isBatchQueryScan(cpuScan)) {
          Option(GpuSparkScanAccess.runtimeFilterExpressions(cpuScan))
            .map(_.asScala.toSeq).getOrElse(Seq.empty)
        } else {
          Seq.empty
        }
      val table = GpuSparkScanAccess.table(cpuScan)
      IcebergPlanKey.of(table.name(), table.uuid().toString, readSchema(),
        GpuSparkScanAccess.filterExpressions(cpuScan).asScala.toSeq, runtimeFilters)
    }
  }

  /** Bytes of the splits read; None when history is off or the scan is not sizable. */
  @transient lazy val splitTotals: Option[SplitTotals] =
    if (ScanSplitHeuristic.instance.isEnabled && sizable) {
      Some(SplitTotals.create(SparkContext.getOrCreate()))
    } else {
      None
    }

  /** What to record if this scan runs: its newest planning, since runtime filters re-plan it. */
  @transient @volatile private var planned: Option[ScanContext] = None

  /** Notes a planning; the scan's exec queues the newest for recording when it runs. */
  def notePlanning(plannedSplits: Int, listedBytes: => Long, key: Option[PlanKey]): Unit =
    planned = for {
      scanKey <- key
      totals <- splitTotals
      sized <- ScanHistoryKey.of(scanKey, listedBytes)
    } yield ScanContext.forObservation(sized, plannedSplits, () => totals.drain())

  /** Whether a planning of this scan is to be recorded; its readers then count their bytes. */
  def plannedForRecording: Boolean = planned.isDefined

  override def registerForExecution(sc: SparkContext): Unit = planned.foreach { ctx =>
    ScanSplitHeuristic.instance.register(ExecutionEndCallbacks.currentExecutionId(sc), ctx)
  }

  override def toMicroBatchStream(checkpointLocation: String): MicroBatchStream =
    throw new UnsupportedOperationException(
      "GpuSparkScan does not support toMicroBatchStream()")

  override def description(): String = cpuScan.description()

  override def reportDriverMetrics(): Array[CustomTaskMetric] = cpuScan.reportDriverMetrics()

  override def supportedCustomMetrics(): Array[CustomMetric] = cpuScan.supportedCustomMetrics()

  protected def groupingKeyType(): Types.StructType

  protected def taskGroups(): Seq[_ <: ScanTaskGroup[_]]

  def hasNestedType: Boolean = {
    GpuSparkScanAccess.expectedSchema(cpuScan)
      .asStruct()
      .fields()
      .asScala
      .exists { field => field.`type`().isNestedType }
  }
}


object GpuSparkScan extends Logging {
  def isMetadataScan(scan: Scan): Boolean = {
    GpuSparkScanAccess.isMetadataScan(scan)
  }

  /**
   * Only batch query scans without partition-key grouping are eligible for split sizing.
   * This check is stable for the lifetime of the scan. Delete files affect only history.
   */
  def sizable(cpuScan: Scan): Boolean =
    try {
      GpuSparkScanAccess.isBatchQueryScan(cpuScan) &&
        GpuSparkScanAccess.groupingKeyType(cpuScan).fields().isEmpty
    } catch {
      case NonFatal(e) =>
        logDebug(s"Iceberg scan not sized by history: $e")
        false
    }

  def tryConvert(cpuScan: Scan, rapidsConf: RapidsConf): Try[GpuSparkScan] = {
    Try {
      if (GpuSparkScanAccess.isBatchQueryScan(cpuScan)) {
        new GpuSparkBatchQueryScan(cpuScan, rapidsConf, false)
      } else if (GpuSparkScanAccess.isCopyOnWriteScan(cpuScan)) {
        ShimUtils.newCopyOnWriteScan(cpuScan, rapidsConf, false)
      } else {
        throw new IllegalArgumentException(
          s"Currently iceberg support only supports batch query scan and copy-on-write scan, " +
            s"but got ${cpuScan.getClass.getName}")
      }
    }
  }

  def tagForGpu(meta: ScanMeta[Scan], gpuScan: Try[GpuSparkScan]): Unit = {
    if (!meta.conf.isIcebergEnabled) {
      meta.willNotWorkOnGpu("Iceberg input and output has been disabled. To enable set " +
        s"${RapidsConf.ENABLE_ICEBERG} to true")
    }

    if (!meta.conf.isIcebergReadEnabled) {
      meta.willNotWorkOnGpu("Iceberg input has been disabled. To enable set " +
        s"${RapidsConf.ENABLE_ICEBERG_READ} to true")
    }

    Try {
      IcebergFormatVersionSupport.tagForScan(
        GpuSparkScanAccess.table(meta.wrapped), meta)
    } match {
      case Failure(e) => meta.willNotWorkOnGpu(s"error examining Iceberg table version: $e")
      case _ =>
    }

    val readSchema = meta.wrapped.readSchema()
    GpuParquetScan.tagVariantSupport(readSchema, meta, SQLConf.get)
    FileFormatChecks.tag(meta, readSchema, IcebergFormatType, ReadFileOp)

    Try {
      GpuSparkScan.isMetadataScan(meta.wrapped)
    } match {
      case Success(true) => meta.willNotWorkOnGpu("scan is a metadata scan")
      case Failure(e) => meta.willNotWorkOnGpu(s"error examining CPU Iceberg scan: $e")
      case _ =>
    }

    gpuScan match {
      case Success(_) =>
        IcebergEncryptionSupport.tagForScan(meta.wrapped, meta)
      case Failure(e) => meta.willNotWorkOnGpu(s"conversion to GPU scan failed: ${e.getMessage}")
    }
  }
}
