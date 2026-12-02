/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.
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
{"spark":["340"],"carryForward":"sameMinor"}
{"spark":["350","400","420"],"carryForward":"all"}
{"spark":["350db143"],"carryForward":"none"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package com.nvidia.spark.rapids.shims

import com.nvidia.spark.rapids.fileio.FileIOConfig
import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO

import org.apache.spark.broadcast.Broadcast
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.FileSourceOptions
import org.apache.spark.sql.catalyst.util.CaseInsensitiveMap
import org.apache.spark.sql.execution.datasources.v2.FilePartitionReaderFactory
import org.apache.spark.util.SerializableConfiguration

abstract class ShimFilePartitionReaderFactory(
    @transient private val parameters: Map[String, String],
    @transient fileIOConfig: FileIOConfig,
    broadcastedConf: Broadcast[SerializableConfiguration])
  extends FilePartitionReaderFactory {

  private val broadcastedFileIOConfig = SparkSession.active.sparkContext.broadcast(fileIOConfig)

  // Defer Hadoop configuration access and FileIO construction until a task needs them (#13353).
  @transient protected lazy val fileIO: RapidsFileIO =
    broadcastedFileIOConfig.value.load(broadcastedConf.value.value)

  // Implement this new method added in Spark 340.
  // This is a quick fix to enable the 340 shims, later we may add a shim for
  // this new added 'FileSourceOptions'.
  override val options = new FileSourceOptions(CaseInsensitiveMap(parameters))
}
