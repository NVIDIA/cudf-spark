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

/*** spark-rapids-shim-json-lines
{"spark": "400"}
{"spark": "400db173"}
{"spark": "401"}
{"spark": "402"}
{"spark": "403"}
{"spark": "404"}
{"spark": "411"}
{"spark": "412"}
{"spark": "413"}
{"spark": "420"}
{"spark": "500"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.shims

import org.apache.spark.sql.classic.SparkSession
import org.apache.spark.sql.execution.SparkPlan

object SparkSessionUtils {
  def sessionFromPlan(plan: SparkPlan): SparkSession = {
    plan.session
  }

  def leafNodeDefaultParallelism(ss: SparkSession): Int = {
    ss.leafNodeDefaultParallelism
  }

  def withActiveSession[T](ss: org.apache.spark.sql.SparkSession)(body: => T): T = {
    ss.asInstanceOf[SparkSession].withActive(body)
  }

  def cloneSession(ss: org.apache.spark.sql.SparkSession): org.apache.spark.sql.SparkSession = {
    ss.asInstanceOf[SparkSession].cloneSession()
  }

  /**
   * Releases the per-session artifact state (e.g. cached blocks referenced by the clone) of a
   * session created by `cloneSession`. The session itself is not stopped, because that would
   * stop the shared SparkContext.
   */
  def releaseClonedSession(ss: org.apache.spark.sql.SparkSession): Unit = {
    ss.asInstanceOf[SparkSession].artifactManager.close()
  }
}
