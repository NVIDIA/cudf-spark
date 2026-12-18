/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
 *
 * This file was derived from OptimisticTransaction.scala and TransactionalWrite.scala
 * in the Delta Lake project at https://github.com/delta-io/delta.
 *
 * Copyright (2021) The Delta Lake Project Authors.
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

package org.apache.spark.sql.delta.hooks

import com.nvidia.spark.rapids.RapidsConf

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.catalog.CatalogTable
import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.delta._
import org.apache.spark.sql.delta.actions._
import org.apache.spark.sql.delta.commands.{DeletionVectorUtils, DeltaOptimizeContext}
import org.apache.spark.sql.delta.commands.optimize._
import org.apache.spark.sql.delta.logging.DeltaLogKeys
import org.apache.spark.sql.delta.rapids.{DeltaRuntimeShim33x, GpuOptimisticTransactionBase}
import org.apache.spark.sql.delta.rapids.DeltaMdcShims.mdc
import org.apache.spark.sql.delta.rapids.commands.GpuOptimizeExecutor
import org.apache.spark.sql.delta.sources.DeltaSQLConf
import org.apache.spark.sql.delta.stats.AutoCompactPartitionStats
import org.apache.spark.sql.rapids.shims.SparkSessionUtils
import org.apache.spark.util.{Utils => SparkUtils}

/** Runs a block on a cloned session with the plugin disabled, i.e. on the CPU. */
private[delta] object GpuAutoCompactCpuSession {
  def run[T](spark: SparkSession,
      release: SparkSession => Unit = SparkSessionUtils.releaseClonedSession)
      (body: SparkSession => T): T = {
    val cpuSpark = SparkSessionUtils.cloneSession(spark)
    // A failure to release the clone is attached to, and must not mask, the body's failure.
    SparkUtils.tryWithSafeFinally {
      cpuSpark.conf.set(RapidsConf.SQL_ENABLED.key, "false")
      SparkSessionUtils.withActiveSession(cpuSpark)(body(cpuSpark))
    } {
      release(cpuSpark)
    }
  }
}

trait GpuAutoCompactBase extends AutoCompactBase {
  protected def getTableId(deltaLog: DeltaLog): String

  /**
   * Execute a prepared auto-compaction request. Version-specific shims are responsible for
   * constructing the request with the correct Delta API.
   */
  protected final def executeAutoCompactRequest(
      spark: SparkSession,
      deltaLog: DeltaLog,
      catalogTable: Option[CatalogTable],
      autoCompactRequest: AutoCompactRequest,
      opType: String,
      maxDeletedRowsRatio: Option[Double]
  ): Seq[OptimizeMetrics] = {
    val tableId = getTableId(deltaLog)
    if (autoCompactRequest.shouldCompact) {
      try {
        val metrics = compact(
            spark,
            deltaLog,
            catalogTable,
            autoCompactRequest.targetPartitionsPredicate,
            opType,
            maxDeletedRowsRatio
          )
        val partitionsStats = AutoCompactPartitionStats.instance(spark)
        // Mark partitions as compacted before releasing them.
        // Otherwise an already compacted partition might get picked up by a concurrent thread.
        // But only marks it as compacted, if no exception was thrown by auto compaction so that the
        // partitions stay eligible for subsequent auto compactions.
        partitionsStats.markPartitionsAsCompacted(
          tableId,
          autoCompactRequest.allowedPartitions
        )
        metrics
      } catch {
        case e: Throwable =>
          logError(log"Auto Compaction failed with: ${mdc(DeltaLogKeys.ERROR, e.getMessage)}")
          DeltaRuntimeShim33x.emitDeltaEvent(
            deltaLog,
            opType = "delta.autoCompaction.error",
            data = getErrorData(e))
          throw e
      } finally {
        if (AutoCompactUtils.reservePartitionEnabled(spark)) {
          AutoCompactPartitionReserve.releasePartitions(
            tableId,
            autoCompactRequest.allowedPartitions
          )
        }
      }
    } else {
      Seq.empty[OptimizeMetrics]
    }
  }

  /**
   * Launch Auto Compaction jobs if there is sufficient capacity.
   * @param spark The spark session of the parent transaction that triggers this Auto Compaction.
   * @param deltaLog The delta log of the parent transaction.
   * @return the optimize metrics of this compaction job.
   */
  private[delta] override def compact(
      spark: SparkSession,
      deltaLog: DeltaLog,
      catalogTable: Option[CatalogTable],
      partitionPredicates: Seq[Expression] = Nil,
      opType: String = OP_TYPE,
      maxDeletedRowsRatio: Option[Double] = None)
  : Seq[OptimizeMetrics] = {
    // Take one snapshot for both the check and the GPU executor so they cannot disagree.
    val snapshot = deltaLog.update(catalogTableOpt = catalogTable)
    if (DeletionVectorUtils.deletionVectorsWritable(snapshot)) {
      // GpuOptimizeExecutor cannot compact tables that have deletion vectors, so run Delta's own
      // CPU auto-compaction. Use a cloned session so that the plugin is only disabled for this
      // compaction and the caller's session, which may be shared with other threads, is untouched.
      logInfo("Auto Compaction is falling back to the CPU because deletion vector writes " +
        "are enabled")
      GpuAutoCompactCpuSession.run(spark) { cpuSpark =>
        super.compact(cpuSpark, deltaLog, catalogTable, partitionPredicates, opType,
          maxDeletedRowsRatio)
      }
    } else {
      gpuCompact(spark, deltaLog, snapshot, catalogTable, partitionPredicates, opType,
        maxDeletedRowsRatio)
    }
  }

  private def gpuCompact(
      spark: SparkSession,
      deltaLog: DeltaLog,
      snapshot: Snapshot,
      catalogTable: Option[CatalogTable],
      partitionPredicates: Seq[Expression],
      opType: String,
      maxDeletedRowsRatio: Option[Double])
  : Seq[OptimizeMetrics] = DeltaRuntimeShim33x.runDeltaOperation(deltaLog, opType) {
    val maxFileSize = spark.conf.get(DeltaSQLConf.DELTA_AUTO_COMPACT_MAX_FILE_SIZE)
    val minFileSizeOpt = Some(spark.conf.get(DeltaSQLConf.DELTA_AUTO_COMPACT_MIN_FILE_SIZE)
      .getOrElse(maxFileSize / 2))
    val maxFileSizeOpt = Some(maxFileSize)
    DeltaRuntimeShim33x.runDeltaOperation(deltaLog, s"$opType.execute") {
      val optimizeContext = DeltaOptimizeContext(
        reorg = None,
        minFileSizeOpt,
        maxFileSizeOpt,
        maxDeletedRowsRatio = maxDeletedRowsRatio
      )
      val rows = new GpuOptimizeExecutor(
        spark,
        snapshot,
        catalogTable,
        partitionPredicates,
        zOrderByColumns = Seq(),
        isAutoCompact = true,
        optimizeContext
      ).optimize()
      val metrics = rows.map(_.getAs[OptimizeMetrics](1))
      metrics.headOption.foreach { metric =>
        DeltaRuntimeShim33x.emitDeltaEvent(deltaLog, s"$opType.execute.metrics", data = metric)
      }
      metrics
    }
  }
}

trait GpuTransactionalAutoCompactBase extends GpuAutoCompactBase {
  /**
   * Run the auto-compaction hook against the live GPU transaction API used by Delta 3.3/4.0.
   */
  def run(
      spark: SparkSession,
      txn: GpuOptimisticTransactionBase,
      committedVersion: Long,
      postCommitSnapshot: Snapshot,
      actions: Seq[Action]): Unit
}
