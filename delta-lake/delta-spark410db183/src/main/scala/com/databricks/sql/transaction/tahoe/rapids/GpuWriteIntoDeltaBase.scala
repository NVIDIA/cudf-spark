/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
 *
 * This file was derived from WriteIntoDelta.scala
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

package com.databricks.sql.transaction.tahoe.rapids

import scala.util.Try

import com.databricks.sql.transaction.tahoe.{DeltaOperations, OptimisticTransaction}
import com.databricks.sql.transaction.tahoe.actions.Action
import com.databricks.sql.transaction.tahoe.commands.WriteIntoDeltaEdge

import org.apache.spark.sql._
import org.apache.spark.sql.execution.command.LeafRunnableCommand
import org.apache.spark.sql.execution.metric.SQLMetric

/** Common GPU version of Delta Lake's WriteIntoDelta. */
abstract class GpuWriteIntoDeltaBase(
    gpuDeltaLog: GpuDeltaLog,
    cpuWrite: WriteIntoDeltaEdge)
    extends LeafRunnableCommand {

  @volatile private var commitSqlMetrics: Map[String, SQLMetric] = Map.empty

  /** SQL metrics registered with the committed transaction, like WriteIntoDeltaEdge. */
  def getCommitSqlMetrics: Map[String, SQLMetric] = commitSqlMetrics

  override def run(sparkSession: SparkSession): Seq[Row] = {
    gpuDeltaLog.withNewTransaction { txn =>
      if (!hasBeenExecuted(txn)) {
        val actions = cpuWrite.write(txn, sparkSession)
        val operation = DeltaOperations.Write(
          cpuWrite.mode,
          Option(cpuWrite.partitionColumns),
          cpuWrite.options.replaceWhere,
          cpuWrite.options.userMetadata,
          isDynamicPartitionOverwrite =
            Option.when(
              Try(cpuWrite.options.isDynamicPartitionOverwriteMode).getOrElse(false))(true),
          canOverwriteSchema = Option.when(cpuWrite.options.canOverwriteSchema)(true),
          canMergeSchema = Option.when(cpuWrite.options.canMergeSchema)(true))
        try {
          commitActions(txn, actions, operation)
        } finally {
          commitSqlMetrics = txn.getSqlMetrics
        }
      }
    }
    Seq.empty
  }

  protected def commitActions(
      txn: OptimisticTransaction,
      actions: Seq[Action],
      operation: DeltaOperations.Operation): Unit

  /**
   * Returns true if there is information in the spark session that indicates that this write, which
   * is part of a streaming query and a batch, has already been successfully written.
   */
  private def hasBeenExecuted(txn: OptimisticTransaction): Boolean = {
    val txnVersion = cpuWrite.options.txnVersion
    val txnAppId = cpuWrite.options.txnAppId
    val executed = for {
      version <- txnVersion
      appId <- txnAppId
      if txn.txnVersion(appId) >= version
    } yield {
      logInfo(s"Transaction write of version $version for application id $appId " +
          s"has already been committed in Delta table id ${txn.deltaLog.unsafeVolatileTableId}. " +
          s"Skipping this write.")
      true
    }
    executed.getOrElse(false)
  }
}
