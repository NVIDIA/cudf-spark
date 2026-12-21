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
 * The partitions' compressed blocks of one batch, as {@link CompressedBlockCache} sees them. The
 * cache queues groups of them once they are on disk, takes a block when it evicts it, and takes
 * every remaining block when the batch is removed.
 */
interface EvictableBlocks {

    int numPartitions();

    /** True while partition p's block is in memory. */
    boolean isResident(int p);

    /** Take partition p's block out of memory, or null if it is not in memory or another
     *  taker won. The caller owns the release of the returned reference. */
    HostMemoryBuffer takeBlock(int p);

    /** Partition p's compressed size rounded up to MiB, the unit the cache counts in. */
    int blockMiB(int p);
}
