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
package com.nvidia.spark.rapids.gsm.store;

import ai.rapids.cudf.HostMemoryBuffer;

/**
 * What {@code GsmPartitionGroupedCompressor} reports for one submitted batch.
 *
 * <p>The compressor splits the batch into groups of partitions and runs each group on a
 * compressor thread. For a group it calls, in order: {@code #shouldRun} once, unless the batch is
 * already cancelled; {@code #onPartitionCompressed} for each non-empty partition it compressed;
 * {@code #onFailure} for each failure; and {@code #onGroupCompressed} once if the group ran. A
 * group that does not run is cancelled. After every group is done, run or cancelled, it calls
 * {@code #onCompressed} exactly once. Different groups call from different threads.
 */
interface CompressionListener {

    /** Whether group [start, end) should still be compressed. False cancels this group and
     *  every group of the batch that has not started. */
    boolean shouldRun(int start, int end);

    /** Partition p has no rows: skip it even if its byte range is not empty. */
    boolean isEmptyPartition(int p);

    /** Partition p was compressed into {@code block}, {@code compressedLen} bytes from
     *  {@code rawLen}. The compressor keeps its reference on the block and hands it over in
     *  {@code #onGroupCompressed}, so a listener that keeps the block retains it. */
    void onPartitionCompressed(int p, HostMemoryBuffer block, int compressedLen, int rawLen);

    /** A partition or a group failed. {@code where} names it, e.g. {@code reduce=3} or
     *  {@code range=[0,4)}. */
    void onFailure(String where, Throwable cause);

    /** The group ran. {@code blocks[0..n)} are its compressed partitions, each carrying one
     *  reference that the listener now owns. */
    void onGroupCompressed(HostMemoryBuffer[] blocks, int[] lens, int[] reduceIds,
                           int[] sizeMiB, int n, GroupStats stats);

    /** Every group is done. {@code cancelled} is true if any group did not run. */
    void onCompressed(boolean cancelled);
}
