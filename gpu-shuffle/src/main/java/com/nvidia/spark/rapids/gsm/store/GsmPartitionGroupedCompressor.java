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

import com.nvidia.spark.rapids.gsm.GsmConf;
import com.nvidia.spark.rapids.gsm.GsmPools;
import com.nvidia.spark.rapids.gsm.GsmUtil;
import com.nvidia.spark.rapids.gsm.codec.GsmCompressor;
import com.nvidia.spark.rapids.gsm.metrics.GsmGauges;

import ai.rapids.cudf.HostMemoryBuffer;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.logging.Logger;

/**
 * Compresses batches partition by partition, in groups of partitions.
 *
 * <p>A batch is one host slab holding N partitions at {@code partitionOffsets[p]..[p+1]}.
 * {@code #submit} splits it into groups of {@code #compressGroupSize} partitions and queues one
 * {@code GroupTask} per group on a pool of {@code #compressorThreads} threads. Groups wait in the
 * pool's queue in arrival order, and a batch's groups are queued together.
 *
 * <p>Per partition: one codec call into per-thread scratch, copied into an exact-size
 * {@code CompressedBlockCache} block. Everything else goes to the batch's
 * {@code CompressionListener}: each block, each failure, each finished group, and the end of
 * the batch. The compressor does not know about map outputs, tiers or the disk.
 *
 * <p>Memory backpressure is not applied here. {@code CompressedBlockCache#allocate} evicts and
 * blocks the compressor thread until the pageable pool has room.
 */
public final class GsmPartitionGroupedCompressor {

    private static final Logger LOG =
        Logger.getLogger(GsmPartitionGroupedCompressor.class.getName());

    /** Allocates the compressed blocks. */
    private final CompressedBlockCache blockCache;

    /** Codec and per-thread scratch. Owned: {@code #close} closes it. */
    private final GsmCompressor compressor;

    /** How long {@code #close} waits for running groups before leaving the scratch allocated. */
    private static final long CLOSE_WAIT_SECONDS = 30L;

    /** Compressor pool size. */
    private final int compressorThreads;

    /** Block address alignment and length padding: 4096 when the disk sink writes blocks
     *  straight from their buffers (directIO zero-copy), else 1. */
    private final int blockAlign;

    /** Maximum number of partitions compressed as one group within a batch. */
    private final int compressGroupSize;

    /** {@code #compressorThreads} threads. Groups wait in its FIFO queue for a free thread. */
    private final ThreadPoolExecutor compressPool;

    /** Held while one batch's groups are queued, so the groups of two batches do not
     *  interleave, and while {@code #close} shuts the pool. */
    private final Object enqueueLock = new Object();

    public GsmPartitionGroupedCompressor(CompressedBlockCache blockCache,
                                          GsmCompressor compressor, GsmConf conf) {
        this.blockCache = blockCache;
        this.compressor = compressor;
        this.compressorThreads = Math.max(1, conf.codecCompressThreads());
        this.blockAlign = conf.diskSinkDirectIO() && conf.diskSinkDirectIOZeroCopy()
            && !conf.diskSinkDisabled() ? GsmDiskSink.DIRECT_ALIGN : 1;

        // Default ~threads/4 partitions per group.
        int defaultCompressGroupSize = Math.max(2, this.compressorThreads / 4);
        this.compressGroupSize =
            Math.max(1, conf.compressGroupSize(defaultCompressGroupSize));
        LOG.info(String.format(
            "[GSM] compression %s threads=%d blockAlign=%d", compressor,
            this.compressorThreads, blockAlign));
        this.compressPool = GsmPools.newFixed(this.compressorThreads, "gsm-codec-compress");
    }

    /** Partitions per group, except the last. */
    int groupSize() {
        return compressGroupSize;
    }

    /** Number of groups a batch of {@code numPartitions} is split into. */
    int groupCount(int numPartitions) {
        return Math.max(1, (numPartitions + compressGroupSize - 1) / compressGroupSize);
    }

    /**
     * Queue the groups of the batch in {@code slab} together. The slab must stay valid until
     * {@code CompressionListener#onCompressed}. Groups that are not queued, because the pool is
     * closed or the queue threw, are cancelled, so {@code listener} always hears
     * {@code onCompressed}.
     *
     * @param partitionOffsets numPartitions + 1 offsets into the slab
     */
    void submit(HostMemoryBuffer slab, long[] partitionOffsets, CompressionListener listener) {
        int numPartitions = partitionOffsets.length - 1;
        Batch batch = new Batch(slab, partitionOffsets, listener, groupCount(numPartitions),
            System.nanoTime());
        int queued = 0;
        try {
            synchronized (enqueueLock) {
                if (!compressPool.isShutdown()) {
                    try {
                        for (int start = 0; start < numPartitions; start += compressGroupSize) {
                            int end = Math.min(numPartitions, start + compressGroupSize);
                            compressPool.execute(new GroupTask(batch, start, end));
                            queued++;
                        }
                    } catch (RejectedExecutionException e) {
                        LOG.severe("[GSM] compression group rejected: " + e.getMessage());
                    }
                }
            }
        } finally {
            for (int i = queued; i < batch.groups; i++) {
                batch.cancelGroup();
            }
        }
    }

    /** Cancel the queued groups and shut the pool down. Groups already running finish. */
    public void close() {
        List<Runnable> unstarted = new ArrayList<>();
        synchronized (enqueueLock) {
            compressPool.shutdown();
            compressPool.getQueue().drainTo(unstarted);
        }
        for (Runnable r : unstarted) {
            ((GroupTask) r).batch.cancelGroup();
        }

        // The codec's per-thread scratch is freed only once no group is running.
        boolean terminated = false;
        try {
            terminated = compressPool.awaitTermination(CLOSE_WAIT_SECONDS, TimeUnit.SECONDS);
        } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
        }
        if (terminated) {
            compressor.close();
        } else {
            LOG.warning("[GSM] compress pool did not terminate in " + CLOSE_WAIT_SECONDS
                + "s, leaving the codec scratch allocated");
        }
    }

    /** Remove and cancel every queued group whose listener no longer wants it to run
     *  ({@code CompressionListener#shouldRun} false). A group a thread already took asks the
     *  same question before it compresses. */
    void dropCancelled() {
        for (Runnable r : compressPool.getQueue().toArray(new Runnable[0])) {
            GroupTask task = (GroupTask) r;
            if (!task.batch.listener.shouldRun(task.startPartition, task.endPartition)
                    && compressPool.remove(task)) {
                task.batch.cancelGroup();
            }
        }
    }

    // ---- One submitted batch ----

    /** A submitted batch: its input, its listener and the countdown of its groups. */
    private static final class Batch {
        final HostMemoryBuffer slab;
        final long[] partitionOffsets;
        final CompressionListener listener;
        final int groups;

        /** Groups not yet done. The listener hears onCompressed at 0. */
        final AtomicInteger remaining;

        /** Set when a group is cancelled. Groups not started yet then do not run. */
        final AtomicBoolean cancelled = new AtomicBoolean(false);

        /** When the batch's groups were queued. */
        final long enqueueNs;

        Batch(HostMemoryBuffer slab, long[] partitionOffsets, CompressionListener listener,
              int groups, long enqueueNs) {
            this.slab = slab;
            this.partitionOffsets = partitionOffsets;
            this.listener = listener;
            this.groups = groups;
            this.remaining = new AtomicInteger(groups);
            this.enqueueNs = enqueueNs;
        }

        /** One group is done. Called exactly once per group. */
        void groupDone() {
            if (remaining.decrementAndGet() == 0) {
                try {
                    listener.onCompressed(cancelled.get());
                } catch (Throwable t) {
                    LOG.severe("[GSM] compression listener onCompressed failed: " + t);
                }
            }
        }

        /** A group that will not run. */
        void cancelGroup() {
            cancelled.set(true);
            groupDone();
        }

        /** Report a failure to the listener. Never throws. */
        void fail(String where, Throwable cause) {
            try {
                listener.onFailure(where, cause);
            } catch (Throwable t) {
                LOG.severe("[GSM] compression listener onFailure failed: " + t);
            }
        }
    }

    /** Partitions [startPartition, endPartition) of one batch. */
    private final class GroupTask implements Runnable {
        final Batch batch;
        final int startPartition;
        final int endPartition;

        GroupTask(Batch batch, int startPartition, int endPartition) {
            this.batch = batch;
            this.startPartition = startPartition;
            this.endPartition = endPartition;
        }

        /** Compress the group unless the batch is cancelled or the listener says not to. The
         *  group counts itself done exactly once, in the finally. */
        @Override
        public void run() {
            GroupStats stats = null;
            ArrayList<CompressedPartition> ready = new ArrayList<>(endPartition - startPartition);
            try {
                if (batch.cancelled.get()
                        || !batch.listener.shouldRun(startPartition, endPartition)) {
                    batch.cancelled.set(true);
                    return;
                }
                long startNs = System.nanoTime();
                stats = new GroupStats(startNs - batch.enqueueNs, startNs);
                for (int p = startPartition; p < endPartition; p++) {
                    CompressedPartition part = compressPartition(batch, p, stats);
                    if (part != null) {
                        ready.add(part);
                    }
                }
            } catch (Throwable t) {
                batch.fail("range=[" + startPartition + "," + endPartition + ")", t);
            } finally {
                try {
                    if (stats != null) {
                        stats.endNs = System.nanoTime();
                        handOver(batch, ready, stats);
                    }
                } catch (Throwable t) {
                    batch.fail("range=[" + startPartition + "," + endPartition + ")", t);
                } finally {
                    batch.groupDone();
                }
            }
        }
    }

    private static final class CompressedPartition {
        final int reduceId;
        final HostMemoryBuffer bb;
        final int written;

        CompressedPartition(int reduceId, HostMemoryBuffer bb, int written) {
            this.reduceId = reduceId;
            this.bb = bb;
            this.written = written;
        }
    }

    /** Hand a finished group's blocks, with their references, to the listener. */
    private static void handOver(Batch batch, List<CompressedPartition> ready, GroupStats stats) {
        int n = ready.size();
        HostMemoryBuffer[] blocks = new HostMemoryBuffer[n];
        int[] lens = new int[n];
        int[] reduceIds = new int[n];
        int[] sizeMiB = new int[n];
        for (int i = 0; i < n; i++) {
            CompressedPartition part = ready.get(i);
            blocks[i] = part.bb;
            lens[i] = part.written;
            reduceIds[i] = part.reduceId;
            sizeMiB[i] = GsmUtil.mibOf(part.written);
        }
        batch.listener.onGroupCompressed(blocks, lens, reduceIds, sizeMiB, n, stats);
    }

    /** {@code len} rounded up to {@code #blockAlign}. */
    private int padded(int len) {
        return (int) GsmUtil.alignUp(len, blockAlign);
    }

    /** Zero {@code block} past {@code written}: the padding the disk sink writes with it. */
    private static void zeroPadding(HostMemoryBuffer block, int written) {
        if (block.getLength() > written) {
            block.setMemory(written, block.getLength() - written, (byte) 0);
        }
    }

    /** Compress partition p into an exact-size block. Returns null for an empty partition (no
     *  rows, or no bytes) or a failure, which is reported to the listener. Throws for a
     *  partition over 2 GiB, which fails the whole group. */
    private CompressedPartition compressPartition(Batch batch, int p, GroupStats stats) {
        // A partition without rows is skipped whatever its byte range (a GPU split header).
        if (batch.listener.isEmptyPartition(p)) {
            return null;
        }

        // The raw span is compressed through an int-indexed ByteBuffer. A span over 2 GiB would
        // be truncated, so fail instead.
        long rawOffset = batch.partitionOffsets[p];
        long rawLenL = batch.partitionOffsets[p + 1] - rawOffset;
        if (rawLenL > Integer.MAX_VALUE) {
            throw new IllegalStateException(String.format(
                "[GSM] compress partition %d raw span %d bytes exceeds the 2GiB "
                + "single-buffer limit; increase spark.sql.shuffle.partitions to split "
                + "this key (silent truncation refused)", p, rawLenL));
        }
        int rawLen = (int) rawLenL;
        if (rawLen == 0) {
            return null;
        }

        HostMemoryBuffer exactBuffer = null;
        GsmCompressor.Scratch scratch = null;
        try {
            ByteBuffer src = batch.slab.asByteBuffer(rawOffset, rawLen);
            long codecStartNs = System.nanoTime();

            // The scratch view is valid only until the next compress on this thread, so it is
            // copied into the exact-size pool buffer below.
            scratch = compressor.compressToScratch(src, 0, rawLen);
            long codecNs = System.nanoTime() - codecStartNs;
            GsmGauges.addCompressCodec(rawLen, codecNs);
            ByteBuffer compressedView = scratch.view;
            int written = compressedView.remaining();
            if (written <= 0) {
                throw new IllegalStateException(
                    "compressed non-empty partition to zero bytes");
            }

            long allocStartNs = System.nanoTime();
            exactBuffer = blockCache.allocate(padded(written), blockAlign);
            stats.allocNs += System.nanoTime() - allocStartNs;
            exactBuffer.asByteBuffer().put(compressedView);
            zeroPadding(exactBuffer, written);

            stats.addCodecCall(rawLen, codecNs);
            GsmGauges.addCompress(rawLen);
            batch.listener.onPartitionCompressed(p, exactBuffer, written, rawLen);
            CompressedPartition part = new CompressedPartition(p, exactBuffer, written);
            exactBuffer = null;
            return part;
        } catch (Throwable t) {
            batch.fail("reduce=" + p, t);
            return null;
        } finally {
            if (scratch != null) {
                try { scratch.close(); } catch (Throwable ignored) {}
            }
            if (exactBuffer != null) {
                try { exactBuffer.close(); } catch (Throwable ignored) {}
            }
        }
    }
}
