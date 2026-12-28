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
import ai.rapids.cudf.{ColumnVector, Scalar}
import com.nvidia.spark.Retryable

/**
 * Provides a way to process running window operations without needing to buffer and split the
 * batches on partition by boundaries. When this happens part of a partition by key set may
 * have been processed in the last batch, and the rest of it will need to be updated. For example
 * if we are doing a running min operation. We may first get in something like
 * <code>
 * PARTS:  1, 1,  2, 2
 * VALUES: 2, 3, 10, 9
 * </code>
 *
 * The output of processing this would result in a new column that would look like
 * <code>
 *   MINS: 2, 2, 10, 9
 * </code>
 *
 * But we don't know if the group with 2 in PARTS is done or not. So the fixer saved
 * the last value in MINS, which is a 9. When the next batch shows up
 *
 * <code>
 *  PARTS:  2,  2,  3,  3
 * VALUES: 11,  5, 13, 14
 * </code>
 *
 * We generate the window result again and get
 *
 * <code>
 *    MINS: 11, 5, 13, 13
 * </code>
 *
 * But we cannot output this yet because there may have been overlap with the previous batch.
 * The framework will figure that out and pass data into `fixUp` to do the fixing. It will
 * pass in MINS, and also a column of boolean values `true, true, false, false` to indicate
 * which rows overlapped with the previous batch.  In our min example `fixUp` will do a min
 * between the last value in the previous batch and the values that could overlap with it.
 *
 * <code>
 * RESULT: 9, 5, 13, 13
 * </code>
 * which can be output.
 */
trait BatchedRunningWindowFixer extends AutoCloseable with Retryable {
  /**
   * Fix up `windowedColumnOutput` with any stored state from previous batches.
   * Like all window operations the input data will have been sorted by the partition
   * by columns and the order by columns.
   *
   * @param samePartitionMask a mask that uses `true` to indicate the row
   *                          is for the same partition by keys that was the last row in the
   *                          previous batch or `false` to indicate it is not. If this is known
   *                          to be all true or all false values a single boolean is used. If
   *                          it can change for different rows than a column vector is provided.
   *                          Only values that are for the same partition by keys should be
   *                          modified. Because the input data is sorted by the partition by
   *                          columns the boolean values will be grouped together.
   * @param sameOrderMask a mask just like `samePartitionMask` but for ordering. This happens
   *                      for some operations like `rank` and `dense_rank` that use the ordering
   *                      columns in a row based query. This is not needed for all fixers and is not
   *                      free to calculate, so you must set `needsOrderMask` to true if you are
   *                      going to use it.
   * @param windowedColumnOutput the output of the windowAggregation without anything
   *                             fixed/modified. This should not be closed by `fixUp` as it will be
   *                             handled by the framework.
   * @return a fixed ColumnVector that was with outputs updated for items that were in the same
   *         group by key as the last row in the previous batch.
   */
  def fixUp(
      samePartitionMask: Either[cudf.ColumnVector, Boolean],
      sameOrderMask: Option[Either[cudf.ColumnVector, Boolean]],
      windowedColumnOutput: cudf.ColumnView): cudf.ColumnVector

  def needsOrderMask: Boolean = false

  def clearCheckpoint(): Unit = ()

  protected def incRef(col: cudf.ColumnView): cudf.ColumnVector = col.copyToColumnVector()
}

/**
 * Holds a window Scalar state with safe checkpoint/restore semantics across OOM retries.
 * A checkpointed Scalar remains open until restored or explicitly cleared after batch completion.
 */
private[window] final class RetryableScalar extends AutoCloseable {
  private var current: Option[Scalar] = None
  private var checkpointed: Option[Scalar] = None
  private var hasCheckpoint: Boolean = false

  // Compare by reference identity: Scalar.equals compares values, so Option.contains would treat
  // two distinct equal-valued Scalar instances as the same handle and skip closing one.
  private def containsRef(opt: Option[Scalar], target: Scalar): Boolean =
    opt.exists(_ eq target)

  def get: Option[Scalar] = current

  // Expects either a freshly owned Scalar (refCount 1) or the already-owned current/checkpointed
  // reference without an extra incRefCount().
  def update(next: Option[Scalar]): Unit = {
    current.foreach { prev =>
      if (!containsRef(next, prev) && (!hasCheckpoint || !containsRef(checkpointed, prev))) {
        prev.close()
      }
    }
    current = next
  }

  def checkpoint(): Unit = {
    clearCheckpoint()
    checkpointed = current
    hasCheckpoint = true
  }

  def restore(): Unit = {
    if (hasCheckpoint) {
      current.foreach { cur =>
        if (!containsRef(checkpointed, cur)) {
          cur.close()
        }
      }
      current = checkpointed
      checkpointed = None
      hasCheckpoint = false
    }
  }

  def clearCheckpoint(): Unit = {
    if (hasCheckpoint) {
      checkpointed.foreach { ckpt =>
        if (!containsRef(current, ckpt)) {
          ckpt.close()
        }
      }
      checkpointed = None
      hasCheckpoint = false
    }
  }

  override def close(): Unit = {
    clearCheckpoint()
    current.foreach(_.close())
    current = None
  }
}

/**
 * Provides a way to process window operations without needing to buffer and split the
 * batches on partition by boundaries. When this happens part of a partition by key set may
 * have been processed in the previous batches, and may need to be updated. For example
 * if we are doing a min operation with unbounded preceding and unbounded following.
 * We may first get in something like
 * <code>
 * PARTS:  1, 1,  2, 2
 * VALUES: 2, 3, 10, 9
 * </code>
 *
 * The output of processing this would result in a new column that would look like
 * <code>
 *   MINS: 2, 2, 9, 9
 * </code>
 *
 * But we don't know if the group with 2 in PARTS is done or not. So the fixer saved
 * the last value in MINS, which is a 9, and caches the batch. When the next batch shows up
 *
 * <code>
 *  PARTS:  2,  2,  3,  3
 * VALUES: 11,  5, 13, 14
 * </code>
 *
 * We generate the window result again and get
 *
 * <code>
 *    MINS: 5, 5, 13, 13
 * </code>
 *
 * And now we need to grab the first entry which is a 5 and update the cached data with another min.
 * The cached data for PARTS=2 is now 5. We then need to go back and fix up all of the previous
 * batches that had something to do with PARTS=2. The first batch will be pulled from the cache
 * and updated to look like
 *
 * <code>
 *  PARTS: 1, 1,  2, 2
 * VALUES: 2, 3, 10, 9
 *   MINS: 2, 2,  5, 5
 * </code>
 * which can be output because we were able to fix up all of the PARTS in that batch.
 */
trait BatchedUnboundedToUnboundedWindowFixer extends AutoCloseable with Retryable {
  /** Release any resources retained by checkpoint() after a successful attempt. */
  def clearCheckpoint(): Unit = ()

  /**
   * Called to fix up a batch. There is no guarantee on the order the batches are fixed. The only
   * ordering guarantee is that the state will be updated for all batches before any are "fixed"
   * @param samePartitionMask indicates which rows are a part of the same partition.
   * @param column the column of data to be fixed.
   * @return a column of data that was fixed.
   */
  def fixUp(samePartitionMask: Either[ColumnVector, Boolean], column: ColumnVector): ColumnVector

  /**
   * Clear any state so that updateState can be called again for a new partition by group.
   */
  def reset(): Unit

  /**
   * Cache and update any state needed. Because this is specific to unbounded preceding to
   * unbounded following the result should be the same for any row within a batch. As such, this is
   * only guaranteed to be called once per batch with the value from a row within the batch.
   * @param scalar the value to use to update what is cached.
   */
  def updateState(scalar: Scalar): Unit
}

/**
 * For many operations a running window (unbounded preceding to current row) can
 * process the data without dividing the data up into batches that contain all of the data
 * for a given group by key set. Instead we store a small amount of state from a previous result
 * and use it to fix the final result. This is a memory optimization.
 */
trait GpuBatchedRunningWindowWithFixer {

  /**
   * Checks whether the running window can be fixed up. This should be called before
   * newFixer(), to check whether the fixer would work.
   */
  def canFixUp: Boolean = true

  /**
   * Get a new class that can be used to fix up batched running window operations.
   */
  def newFixer(): BatchedRunningWindowFixer
}

/**
 * For many window operations the results in earlier rows depends on the results from the last
 * or later rows. In many of these cases we chunk the data based off of the partition by groups
 * and process the data at once. But this can lead to out of memory errors, or hitting the
 * row limit on some columns. Doing two passes through the data where the first pass processes
 * the data and a second pass fixes up the data can let us keep the data in the original batches
 * and reduce total memory usage. But this requires that some of the batches be made spillable
 * while we wait for the end of the partition by group.
 *
 * Right now this is written to be specific to windows that are unbounded preceding to unbounded
 * following, but it could be adapted to also work for current row to unbounded following, and
 * possibly more situations.
 */
trait GpuUnboundToUnboundWindowWithFixer {
  def newUnboundedToUnboundedFixer: BatchedUnboundedToUnboundedWindowFixer
}
