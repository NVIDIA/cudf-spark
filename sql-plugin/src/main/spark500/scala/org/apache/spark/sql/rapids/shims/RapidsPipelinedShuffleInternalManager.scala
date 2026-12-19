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
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.shims

import org.apache.spark.{PipelinedShuffleDependency, ShuffleDependency, SparkConf}
import org.apache.spark.shuffle.ShuffleHandle
import org.apache.spark.shuffle.streaming.StreamingShuffleManager

/** Use Spark's streaming transport and output tracker for pipelined dependencies. */
final class RapidsPipelinedShuffleInternalManager(conf: SparkConf, isDriver: Boolean)
    extends StreamingShuffleManager {
  override def registerShuffle[K, V, C](
      shuffleId: Int,
      dependency: ShuffleDependency[K, V, C]): ShuffleHandle = {
    require(dependency.isInstanceOf[PipelinedShuffleDependency[_, _, _]],
      s"RapidsPipelinedShuffleManager requires a PipelinedShuffleDependency for shuffle $shuffleId")
    super.registerShuffle(shuffleId, dependency)
  }
}
