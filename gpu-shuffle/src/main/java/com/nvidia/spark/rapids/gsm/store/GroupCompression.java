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

import com.nvidia.spark.rapids.gsm.GsmUtil;
import com.nvidia.spark.rapids.gsm.metrics.GsmStat;

import ai.rapids.cudf.HostMemoryBuffer;

import java.util.concurrent.atomic.AtomicLong;
import java.util.logging.Logger;

/**
 * The compression stage of one {@code MapOutputBatchWrite}, created when the write commits. It
 * is the {@code CompressionListener} of the write's batch: it passes each compressed partition
 * and each finished group to the write, sums the groups' timings, and tells the write when the
 * batch is compressed. It talks only to its write.
 */
final class GroupCompression implements CompressionListener {

    private static final Logger LOG = Logger.getLogger(GroupCompression.class.getName());

    private final MapOutputBatchWrite write;

    /** Number of compress groups the batch is split into. */
    private final int groupCount;

    /** Partitions per group, except the last. */
    private final int groupSize;

    /** Set by {@code #onCompressed} if a group did not run. */
    private volatile boolean cancelled;

    // ---- Timing ----
    // Summed or min/max over the batch's concurrently running groups.

    /** When this was created, as the write was handed to the compressor. */
    private final long startNs = System.nanoTime();

    /** When the last group finished. Set once. */
    private volatile long compressDoneNs;

    /** Longest compressor-queue wait among the groups. */
    private final AtomicLong queueNsMax = new AtomicLong();

    /** Earliest group start. The compress stage starts here (queue wait excluded). */
    private final AtomicLong firstGroupStartNs = new AtomicLong(Long.MAX_VALUE);

    /** CompressedBlockCache.allocate time, summed. */
    private final AtomicLong allocNs = new AtomicLong();

    /** Codec time, summed over partitions. */
    private final AtomicLong codecNs = new AtomicLong();

    GroupCompression(MapOutputBatchWrite write, int groupCount, int groupSize) {
        this.write = write;
        this.groupCount = groupCount;
        this.groupSize = groupSize;
    }

    // ---- CompressionListener ----

    @Override
    public boolean shouldRun(int start, int end) {
        return write.wantsCompression();
    }

    @Override
    public boolean isEmptyPartition(int p) {
        return write.isEmptyPartition(p);
    }

    @Override
    public void onPartitionCompressed(int p, HostMemoryBuffer block, int compressedLen,
                                      int rawLen) {
        write.partitionCompressed(p, block, compressedLen, rawLen);
    }

    @Override
    public void onFailure(String where, Throwable cause) {
        LOG.severe(String.format("[GSM] compress failed %s %s: %s",
            write.describe(), where, cause.getMessage()));
        write.fail(cause);
    }

    /** Sum the group's timings and hand its blocks to the write. */
    @Override
    public void onGroupCompressed(HostMemoryBuffer[] blocks, int[] lens, int[] reduceIds,
                                  int[] sizeMiB, int n, GroupStats stats) {
        GsmStat.updateMax(queueNsMax, stats.queueNs);
        GsmStat.updateMin(firstGroupStartNs, stats.startNs);
        allocNs.addAndGet(stats.allocNs);
        codecNs.addAndGet(stats.codecNs);
        write.groupCompressed(blocks, lens, reduceIds, sizeMiB, n, stats);
    }

    @Override
    public void onCompressed(boolean cancelled) {
        this.cancelled = cancelled;
        compressDoneNs = System.nanoTime();
        write.onCompressed(cancelled, GsmUtil.nanosToMillis(compressDoneNs - startNs));
    }

    // ---- Totals, read at finalize ----

    boolean isCancelled() {
        return cancelled;
    }

    int groupCount() {
        return groupCount;
    }

    int groupSize() {
        return groupSize;
    }

    /** When the write was handed to the compressor. */
    long startNs() {
        return startNs;
    }

    /** When the last group finished, 0 before. */
    long compressDoneNs() {
        return compressDoneNs;
    }

    /** Earliest group start, Long.MAX_VALUE if no group ran. */
    long firstGroupStartNs() {
        return firstGroupStartNs.get();
    }

    long queueNsMax() {
        return queueNsMax.get();
    }

    long allocNs() {
        return allocNs.get();
    }

    long codecNs() {
        return codecNs.get();
    }

    /** Created until now, in ms. */
    long elapsedMs() {
        return GsmUtil.nanosToMillis(System.nanoTime() - startNs);
    }
}
