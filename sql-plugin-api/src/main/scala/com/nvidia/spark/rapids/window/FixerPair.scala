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

package com.nvidia.spark.rapids.window

import ai.rapids.cudf
import ai.rapids.cudf.Scalar
import com.nvidia.spark.Retryable

class FixerPair(op: GpuUnboundToUnboundWindowWithFixer) extends AutoCloseable with Retryable {
  var fixing: BatchedUnboundedToUnboundedWindowFixer = op.newUnboundedToUnboundedFixer
  var collecting: BatchedUnboundedToUnboundedWindowFixer = op.newUnboundedToUnboundedFixer

  // First-pass work only resumes once the previous output queue has drained. The old
  // fixing state is no longer needed, but the collector must survive even a retry after swap().
  private var savedCollector = collecting

  override def checkpoint(): Unit = {
    if (savedCollector ne collecting) {
      // After a swap, the new collector cannot release the old collector's checkpoint.
      savedCollector.clearCheckpoint()
    }
    savedCollector = collecting
    savedCollector.checkpoint()
  }

  override def restore(): Unit = {
    if (fixing eq savedCollector) {
      // Drop the new partition's partial state and undo the swap.
      fixing = collecting
      collecting = savedCollector
      fixing.reset()
    }
    collecting.restore()
  }

  def clearCheckpoint(): Unit = savedCollector.clearCheckpoint()

  def updateState(scalar: Scalar): Unit = {
    collecting.updateState(scalar)
  }

  def fixUp(samePartitionMask: Either[cudf.ColumnVector, Boolean],
      column: cudf.ColumnVector): cudf.ColumnVector =
    fixing.fixUp(samePartitionMask, column)

  def swap(): Unit = {
    val tmp = fixing
    tmp.reset()
    fixing = collecting
    collecting = tmp
  }

  override def close(): Unit = {
    fixing.close()
    collecting.close()
  }
}
