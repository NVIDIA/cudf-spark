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

import com.nvidia.spark.rapids.gsm.metrics.GsmCompressionStats;

/**
 * The shared parts every {@code MapOutputBatchWrite} goes through: the ingest budget its slab is
 * borrowed from, the compressor, the disk sink, the block cache its drained blocks go back to,
 * and the write-cost stats. Built once by {@code GsmMapOutputStore}.
 */
final class WritePipeline {

    final IngestBudget ingestBudget;
    final GsmPartitionGroupedCompressor compressor;
    /** The drain pool, or null in memory-only mode
     *  ({@code spark.cudf.gsm.diskSink.disabled}), where compressed blocks are not drained.
     *  This is the only place that mode is decided. */
    final GsmDiskSink diskSink;

    final CompressedBlockCache blockCache;

    final GsmCompressionStats compressionStats;

    /** The block cache has a zero budget: each write holds its slab until its blocks are on disk,
     *  seals only then, and {@code MapOutputBatchWrite#commit} returns only then. This is the only
     *  place that mode is decided. */
    final boolean waitForDisk;

    WritePipeline(IngestBudget ingestBudget, GsmPartitionGroupedCompressor compressor,
                  GsmDiskSink diskSink, CompressedBlockCache blockCache,
                  GsmCompressionStats compressionStats) {
        this.ingestBudget = ingestBudget;
        this.compressor = compressor;
        this.diskSink = diskSink;
        this.blockCache = blockCache;
        this.compressionStats = compressionStats;
        this.waitForDisk = blockCache.isZeroBudget();
        if (waitForDisk && diskSink == null) {
            throw new IllegalArgumentException("maxCompressedCachedMB=0 holds no compressed block "
                + "in memory, so it needs the disk sink (diskSink.disabled=true)");
        }
    }
}
