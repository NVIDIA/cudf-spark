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
{"spark":["420"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.execution.python

import java.io.{DataInputStream, DataOutputStream}
import java.util.concurrent.atomic.AtomicBoolean

import org.apache.spark.sql.rapids.execution.python.shims.GpuArrowPythonRunner
import org.apache.spark.sql.vectorized.ColumnarBatch

trait GpuArrowPythonOutputTestShim { _: GpuArrowPythonRunner =>
  def writeInitResponsePrefix(dataOut: DataOutputStream): Unit = ()

  def newTestReader(stream: DataInputStream): Iterator[ColumnarBatch] = {
    setMinReadTargetNumRows(1)
    val writer = newWriter(null, null, Iterator.empty, 0, null)
    newReaderIterator(
      stream,
      writer,
      0L,
      null,
      null,
      None,
      new AtomicBoolean(true),
      null)
  }
}
