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
package org.apache.spark.sql.rapids.metrics.source

import org.apache.spark.TaskContext
import org.apache.spark.util.{PostStatusUpdateListener, TaskCompletionListener}
import org.apache.spark.util.TaskInterruptListener

class MockTaskContext(taskAttemptId: Long, partitionId: Int)
    extends MockTaskContextBase(taskAttemptId, partitionId) {

  // Spark 4.2 makes the TaskInterruptListener overload abstract.
  override def addTaskInterruptListener(
      listener: TaskInterruptListener): TaskContext = this

  override private[spark] def addTaskPreCompletionListener(
      listener: TaskCompletionListener): TaskContext =
    super.addTaskPreCompletionListener(listener)

  override private[spark] def addPostStatusUpdateListener(
      listener: PostStatusUpdateListener): TaskContext = this

  override private[spark] def invokePostStatusUpdateListeners(): Unit = {}

  override def cpuAmount(): BigDecimal = BigDecimal(cpus())
}
