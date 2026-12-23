/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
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
{"spark":["430"],"carryForward":"sameMinor"}
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.shims

import org.apache.hadoop.fs.{FileSystem, Path}

import org.apache.spark.sql.rapids.shims.TrampolineConnectShims.SparkSession

object GpuWriteCacheShim {
  def refreshAfterWrite(spark: SparkSession, path: Path, fs: FileSystem): Unit = {
    // SPARK-59631: a write updates live relations while immutable snapshots stay pinned.
    spark.sharedState.cacheManager.recacheByPath(spark, path, fs, includeTimeTravel = false)
  }
}
