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

package com.nvidia.spark.rapids.delta.common

import com.nvidia.spark.rapids.{DataFromReplacementRule, RapidsConf, RapidsMeta, RunnableCommandMeta}
import com.nvidia.spark.rapids.delta.RapidsDeltaUtils

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.delta.{DeltaLog, Snapshot}
import org.apache.spark.sql.delta.commands.{DeletionVectorUtils, OptimizeTableCommand}

/**
 * Shared base for OptimizeTableCommandMeta across OSS Delta 3.3.x through 4.3.x.
 */
abstract class OptimizeTableCommandMetaBase(
    cmd: OptimizeTableCommand,
    conf: RapidsConf,
    parent: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
  extends RunnableCommandMeta[OptimizeTableCommand](cmd, conf, parent, rule) {

  /** Implement to fetch the DeltaLog for the table being optimized. */
  protected def getDeltaLogForOptimize(): DeltaLog

  /** Hook for version-specific snapshot checks during GPU tagging. */
  protected def tagSnapshotForGpu(snapshot: Snapshot): Unit = ()

  override def tagSelfForGpu(): Unit = {
    if (!conf.isDeltaWriteEnabled) {
      willNotWorkOnGpu("Delta Lake output acceleration has been disabled. To enable set " +
        s"${RapidsConf.ENABLE_DELTA_WRITE} to true")
    }

    val deltaLog = getDeltaLogForOptimize()
    val snapshot = deltaLog.unsafeVolatileSnapshot

    // DV write unsupported on GPU. Z-ORDER reads the live rows through the deletion vectors and
    // rewrites them into files without DVs, so only compaction needs the fallback.
    if (cmd.zOrderBy.isEmpty &&
        DeletionVectorUtils.deletionVectorsWritable(snapshot)) {
      willNotWorkOnGpu("Deletion vectors are not supported on GPU")
    }

    // Ensure write path generally OK
    RapidsDeltaUtils.tagForDeltaWrite(
      this,
      snapshot.schema,
      Some(deltaLog),
      Map.empty,
      SparkSession.active)

    tagSnapshotForGpu(snapshot)
  }
}
