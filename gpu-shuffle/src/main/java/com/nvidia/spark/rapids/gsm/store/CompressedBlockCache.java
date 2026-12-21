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
import com.nvidia.spark.rapids.gsm.GsmUtil;

import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.PageableMemoryPool;

import java.io.Closeable;
import java.io.IOException;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * The compressed blocks held in host memory. They live in cudf's {@link PageableMemoryPool}, one
 * per JVM. This class creates the pool if it does not exist yet, allocates each compressed block
 * from it, and evicts drained blocks to make room. It shuts the pool down at {@link #close} only
 * when it was created as the pool's owner.
 *
 * <p>Limit: the blocks allocated here hold at most {@code spark.cudf.gsm.maxCompressedCachedMB}
 * of the pool, or the whole pool if it is smaller. The limit applies when the pool was created
 * elsewhere with a different size.
 *
 * <p>Allocation: {@link #allocate} tries the pool. When the limit is reached, the pool is full,
 * or no free block is large enough (the native pool's best-fit free list fragments), it evicts
 * and retries. When
 * nothing can be evicted it waits for a drain to queue a group. It fails after
 * {@code spark.cudf.gsm.compressedPoolWaitTimeoutMs} (default 5 minutes, 0 waits without a
 * deadline).
 *
 * <p>Eviction: once a compression group is written to disk, {@link #onDrained} queues it.
 * Eviction takes groups from the head, so blocks are evicted in the order their drains finished.
 * Reads do not reorder the queue. A block not yet on disk is not queued, so it is not evicted.
 * An evicted block's memory returns to the pool when its last reference is released, which can
 * be a serve still in flight.
 *
 * <p>Accounting: cudf's pool does not report its allocated bytes, so this class counts them
 * until each buffer's last close. The native pool ({@code pageable_pool_resource}) rounds every
 * allocation up to {@link #ALIGNMENT} bytes, and the count uses the same rounding.
 *
 * <p>Zero budget ({@code maxCompressedCachedMB} 0): no block is held in memory once it is on
 * disk. The pool is not created. Each block is allocated with malloc, without a limit or a wait,
 * and is released as soon as its drain has written it, as with dropLocalAfterDisk. The blocks in
 * memory are then those between compression and their drain, which the writes bound: see
 * {@link MapOutputBatchWrite}.
 */
public final class CompressedBlockCache implements Closeable {

    private static final Logger LOG = Logger.getLogger(CompressedBlockCache.class.getName());

    // ---- Pool ----

    /** The native pool's allocation granularity, {@code rmm::CUDA_ALLOCATION_ALIGNMENT}. */
    static final long ALIGNMENT = 256L;

    /** The most pool bytes the blocks allocated here may hold. */
    private final long limitBytes;

    /** Pool bytes held by blocks allocated here and not yet closed, plus the reservations of
     *  allocations in progress. */
    private final AtomicLong allocatedBytes = new AtomicLong();

    /** Peak of {@link #allocatedBytes}. */
    private final AtomicLong peakBytes = new AtomicLong();

    // ---- Allocation wait ----

    /** How long one wait for freed memory lasts. It bounds the delay after a missed signal. */
    private static final long FREE_WAIT_MS = 50L;

    /** Shut the pool down at {@link #close}. */
    private final boolean ownsPool;

    /** Allocation deadline in ms. 0 waits without a deadline. */
    private final long waitTimeoutMs;

    /** Signalled when a group is queued or an evict frees memory. Threads blocked in
     *  {@link #allocate} wait on it. */
    private final ReentrantLock waitLock = new ReentrantLock();
    private final Condition freed = waitLock.newCondition();

    // ---- Eviction queue ----

    /** Drained groups, the oldest drain at the head. */
    private final ConcurrentLinkedQueue<Group> queue = new ConcurrentLinkedQueue<>();

    /** Release a block as soon as it is on disk instead of queueing it for eviction
     *  ({@code spark.cudf.gsm.compress.dropLocalAfterDisk}, or a zero budget). Fetches then
     *  read the disk tier. */
    private final boolean dropLocalAfterDisk;

    /** maxCompressedCachedMB is 0: blocks are malloc'd and released once on disk. */
    private final boolean zeroBudget;

    /** Queue node for the blocks of one compression group, which drain to disk together.
     *  {@code sizeMiB[i]} is partition {@code partitions[i]}'s compressed size, rounded up to
     *  MiB. There is one node per group, not per partition, because every node appended between
     *  young GCs is copied as one serial chain off the queue's tail. */
    private static final class Group {
        final EvictableBlocks entry;
        final int[] partitions;
        final int[] sizeMiB;

        Group(EvictableBlocks entry, int[] partitions, int[] sizeMiB) {
            this.entry = entry;
            this.partitions = partitions;
            this.sizeMiB = sizeMiB;
        }
    }

    /**
     * Create the pageable pool unless it already exists. Reads
     * {@code spark.cudf.gsm.maxCompressedCachedMB} (pool size),
     * {@code spark.cudf.gsm.compressedPoolWaitTimeoutMs} and
     * {@code spark.cudf.gsm.compress.dropLocalAfterDisk}.
     *
     * @param ownsPool true when GSM owns the pool and {@link #close} shuts it down: GSM as the
     *     NodeManager's auxiliary service, or a standalone bench. False in local mode, where GSM
     *     runs in the executor and leaves the pool to the executor's process.
     * @throws IOException if the pool cannot be created
     */
    public CompressedBlockCache(GsmConf conf, boolean ownsPool) throws IOException {
        long timeoutMs = conf.compressedPoolWaitTimeoutMs();
        if (timeoutMs < 0L) {
            throw new IllegalArgumentException("compressedPoolWaitTimeoutMs < 0: " + timeoutMs);
        }
        this.ownsPool = ownsPool;
        this.waitTimeoutMs = timeoutMs;
        int limitMiB = conf.maxCompressedCachedMb();
        if (limitMiB < 0) {
            throw new IllegalArgumentException("maxCompressedCachedMB < 0: " + limitMiB);
        }
        this.zeroBudget = limitMiB == 0;
        this.dropLocalAfterDisk = zeroBudget || conf.dropLocalAfterDisk();
        if (zeroBudget) {
            this.limitBytes = 0L;
            LOG.info("[GSM] compressed block cache: zero budget, blocks are malloc'd and "
                + "released once on disk");
            return;
        }
        initPool(limitMiB);
        long poolSize = PageableMemoryPool.getTotalPoolSizeBytes();
        this.limitBytes = Math.min(GsmUtil.mibToBytes(limitMiB), poolSize);
        LOG.info(String.format(
            "[GSM] compressed block cache: limit=%d MiB (maxCompressedCachedMB=%d, pool=%d MiB) "
                + "ownsPool=%b",
            GsmUtil.toMiB(limitBytes), limitMiB, GsmUtil.toMiB(poolSize), ownsPool));
    }

    /** True when maxCompressedCachedMB is 0: no block stays in memory once it is on disk. */
    boolean isZeroBudget() {
        return zeroBudget;
    }

    /** Create the pool unless it exists, and fail here rather than in a later allocate. An
     *  existing pool keeps its size, and the cache's limit bounds the cache's share of it. */
    private static void initPool(int poolMiB) throws IOException {
        if (PageableMemoryPool.isInitialized()) {
            long existing = PageableMemoryPool.getTotalPoolSizeBytes();
            if (existing != GsmUtil.mibToBytes(poolMiB)) {
                LOG.info(String.format("[GSM] pageable memory pool already initialized with "
                    + "%d MiB, maxCompressedCachedMB=%d", GsmUtil.toMiB(existing), poolMiB));
            }
            return;
        }
        long poolBytes = GsmUtil.mibToBytes(poolMiB);
        LOG.info(String.format("[GSM] initializing pageable memory pool: %d MiB (%d bytes)",
            poolMiB, poolBytes));
        try {
            // No pre-touch threads.
            PageableMemoryPool.initialize(poolBytes, 0);
            if (!PageableMemoryPool.isInitialized()) {
                throw new IllegalStateException(
                    "PageableMemoryPool.initialize returned but isInitialized() is false");
            }
        } catch (Exception e) {
            LOG.log(Level.SEVERE, String.format(
                "[GSM] FAILED to initialize pageable memory pool (requested %d MiB). Check "
                    + "that the host has enough free memory and that native libs "
                    + "(libcudf/librmm) are on the classpath.", poolMiB), e);
            throw new IOException("Pageable memory pool init failed", e);
        }
    }

    /** Shut down the pageable pool if this cache owns it, else leave it. Call after every block
     *  is released. */
    @Override
    public void close() {
        if (ownsPool && !zeroBudget && PageableMemoryPool.isInitialized()) {
            PageableMemoryPool.shutdown();
        }
    }

    // ---- Allocation ----

    /**
     * Allocate a {@code bytes} block. When the pool cannot fit it, evict and park the compressor
     * (backpressure on compression) until an evict or a queued group frees memory.
     *
     * @throws IllegalStateException if no memory frees within compressedPoolWaitTimeoutMs
     */
    HostMemoryBuffer allocate(int bytes) {
        return allocate(bytes, 1);
    }

    /** As {@link #allocate(int)}, with the block's address a multiple of {@code alignment} (a
     *  power of two). */
    HostMemoryBuffer allocate(int bytes, int alignment) {
        if (zeroBudget) {
            return allocateUnpooled(bytes, alignment);
        }
        HostMemoryBuffer buffer = tryAllocate(bytes, alignment);
        if (buffer != null) {
            return buffer;
        }

        // The pool is full, or no free block is large enough. Evict this request's size (in MiB,
        // the queue's unit) and retry. Only blocks already on disk are queued, so when there are
        // none, wait for a drain to queue one.
        int needMiB = GsmUtil.mibOf(bytes);
        EvictTotals totals = new EvictTotals();

        long startNs = System.nanoTime();
        long deadlineNs = waitTimeoutMs == 0L ? Long.MAX_VALUE
            : startNs + TimeUnit.MILLISECONDS.toNanos(waitTimeoutMs);
        long nextLogNs = startNs + TimeUnit.SECONDS.toNanos(5);
        long waitedMs = 0L;
        int iterations = 0;
        while (buffer == null && System.nanoTime() < deadlineNs) {
            iterations++;
            EvictResult evicted = evict(needMiB);
            totals.add(evicted);
            if (evicted.freedMiB == 0) {
                long waitStartNs = System.nanoTime();
                try {
                    awaitFreed(FREE_WAIT_MS);
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    break;
                }
                waitedMs += GsmUtil.nanosToMillis(System.nanoTime() - waitStartNs);
            }
            buffer = tryAllocate(bytes, alignment);
            long nowNs = System.nanoTime();
            if (buffer == null && nowNs > nextLogNs) {
                LOG.info(String.format(
                    "[GSM] compress waiting for pool: waited=%ds requested=%dMiB "
                        + "pool=[live:%dMiB cap:%dMiB] %s iters=%d",
                    TimeUnit.NANOSECONDS.toSeconds(nowNs - startNs), needMiB,
                    GsmUtil.toMiB(allocatedBytes()), GsmUtil.toMiB(limitBytes()),
                    totals.describe(), iterations));

                // Log at 5 s, 15 s, 35 s, ... at most once a minute.
                nextLogNs = nowNs + Math.min(TimeUnit.SECONDS.toNanos(60), (nowNs - startNs) * 2L);
            }
        }

        long elapsedMs = GsmUtil.nanosToMillis(System.nanoTime() - startNs);
        if (buffer != null && elapsedMs == 0) {
            return buffer;
        }

        // Only built for the log line or the failure: describe() walks the eviction queue.
        // footprint repeats live: cudf does not report the pool's mapped bytes. The field stays
        // so existing log parsers still find it.
        String state = String.format(
            "sleepMs=%d iterations=%d pool=[live:%dMiB peak:%dMiB footprint:%dMiB cap:%dMiB] %s",
            waitedMs, iterations, GsmUtil.toMiB(allocatedBytes()), GsmUtil.toMiB(peakBytes()),
            GsmUtil.toMiB(allocatedBytes()), GsmUtil.toMiB(limitBytes()),
            totals.describe());
        if (buffer == null) {
            // A deadline, not JVM memory exhaustion: an Error would bypass handlers that catch
            // Exception and would read as a heap OOM.
            throw new IllegalStateException(String.format(
                "[GSM] pageable compressed pool exhausted after %dms requested=%d (%dMiB) %s",
                elapsedMs, bytes, needMiB, state));
        }
        if (elapsedMs > 0) {
            LOG.info(String.format("[GSM_ALLOC] ts=%d requestedMiB=%d waitMs=%d %s",
                System.currentTimeMillis(), needMiB, elapsedMs, state));
        }
        return buffer;
    }

    /** A {@code bytes} block from the pool, or null when it would exceed the limit or the pool
     *  cannot fit it. */
    private HostMemoryBuffer tryAllocate(long bytes, int alignment) {
        long held = heldBytes(bytes);

        // Reserve under the limit first, so concurrent allocations cannot pass it together.
        long now;
        do {
            long cur = allocatedBytes.get();
            now = cur + held;
            if (now > limitBytes) {
                return null;
            }
        } while (!allocatedBytes.compareAndSet(now - held, now));

        HostMemoryBuffer buffer;
        try {
            buffer = alignment > 1 ? PageableMemoryPool.tryAllocate(bytes, alignment)
                : PageableMemoryPool.tryAllocate(bytes);
        } catch (Throwable t) {
            allocatedBytes.addAndGet(-held);
            throw t;
        }
        if (buffer == null) {
            allocatedBytes.addAndGet(-held);
            return null;
        }
        peakBytes.accumulateAndGet(now, Math::max);
        buffer.setEventHandler(refCount -> {
            if (refCount == 0) {
                allocatedBytes.addAndGet(-held);
            }
        });
        return buffer;
    }

    /** A malloc'd {@code bytes} block at a multiple of {@code alignment}, for a zero budget. The
     *  allocation is {@code alignment - 1} bytes larger, and the block is a slice of it that
     *  frees it on its last close. */
    private HostMemoryBuffer allocateUnpooled(int bytes, int alignment) {
        long extra = alignment > 1 ? alignment - 1 : 0;
        HostMemoryBuffer block;
        try (HostMemoryBuffer whole = HostMemoryBuffer.allocate(bytes + extra, false)) {
            long offset = GsmUtil.alignUp(whole.getAddress(), alignment) - whole.getAddress();
            block = whole.slice(offset, bytes);
        }
        long held = bytes + extra;
        long now = allocatedBytes.addAndGet(held);
        peakBytes.accumulateAndGet(now, Math::max);
        block.setEventHandler(refCount -> {
            if (refCount == 0) {
                allocatedBytes.addAndGet(-held);
            }
        });
        return block;
    }

    /** Bytes the native pool holds for a request of {@code bytes}. */
    static long heldBytes(long bytes) {
        return GsmUtil.alignUp(bytes, ALIGNMENT);
    }

    private void awaitFreed(long timeoutMs) throws InterruptedException {
        waitLock.lock();
        try {
            freed.await(timeoutMs, TimeUnit.MILLISECONDS);
        } finally {
            waitLock.unlock();
        }
    }

    private void signalFreed() {
        waitLock.lock();
        try {
            freed.signalAll();
        } finally {
            waitLock.unlock();
        }
    }

    // ---- After a drain ----

    /** A group's blocks are on disk, so they can leave memory. Queue them for eviction as one
     *  node, or with dropLocalAfterDisk release them now. Wakes threads blocked in
     *  {@link #allocate}. */
    void onDrained(EvictableBlocks entry, int[] partitions, int[] sizeMiB) {
        if (dropLocalAfterDisk) {
            for (int i = 0; i < partitions.length; i++) {
                HostMemoryBuffer taken = entry.takeBlock(partitions[i]);
                if (taken != null) {
                    release(taken);
                }
            }
        } else {
            queue.offer(new Group(entry, partitions, sizeMiB));
        }
        signalFreed();
    }

    // ---- Eviction ----

    /** What one {@link #evict} call did. A released block can stay pinned by another holder, so
     *  the allocator retries the pool to learn whether memory became available. */
    private static final class EvictResult {

        /** The refcount reached 0, so the pool memory was freed. */
        final int freedMiB;

        /** Released from its mem slot, but another holder keeps the refcount above 0. */
        final int stillPinnedMiB;

        /** Queue entries whose mem slot was already empty. */
        final int staleSkipped;

        EvictResult(int freedMiB, int stillPinnedMiB, int staleSkipped) {
            this.freedMiB = freedMiB;
            this.stillPinnedMiB = stillPinnedMiB;
            this.staleSkipped = staleSkipped;
        }
    }

    /**
     * Evict groups from the head until {@code needMiB} is freed or the queue is empty. Wakes
     * waiters if anything was freed.
     *
     * <p>Every queued block is on disk: a group is queued by {@link #onDrained} only after the
     * drain thread published its file offsets, and the queue's offer happens-before the poll
     * here. So no block is evicted from its only servable tier.
     */
    private EvictResult evict(int needMiB) {
        int freedMiB = 0;
        int stillPinnedMiB = 0;
        int stale = 0;
        while (freedMiB < needMiB) {
            Group g = queue.poll();
            if (g == null) {
                break;
            }
            for (int i = 0; i < g.partitions.length; i++) {
                int sizeMiB = g.sizeMiB[i];
                HostMemoryBuffer taken = g.entry.takeBlock(g.partitions[i]);
                if (taken == null) {
                    stale++;
                } else if (release(taken)) {
                    freedMiB += sizeMiB;
                } else {
                    stillPinnedMiB += sizeMiB;
                }
            }
        }
        if (freedMiB > 0) {
            signalFreed();
        }
        return new EvictResult(freedMiB, stillPinnedMiB, stale);
    }

    /** What the evictions of one allocation freed, for its log lines. */
    private final class EvictTotals {
        long freedMiB;
        long stillPinnedMiB;
        long staleSkipped;

        void add(EvictResult result) {
            freedMiB += result.freedMiB;
            stillPinnedMiB += result.stillPinnedMiB;
            staleSkipped += result.staleSkipped;
        }

        String describe() {
            return String.format("evict=[freedMiB:%d stillPinnedMiB:%d staleSkipped:%d "
                + "slotsQueued:%d]", freedMiB, stillPinnedMiB, staleSkipped, queuedGroups());
        }
    }

    // ---- Teardown ----

    /** Release the entry's blocks still in memory (removeShuffle, removeApp, close). Its queue
     *  nodes become stale: evict skips them and {@link #removeStaleGroups} drops them. */
    void releaseSlotsFor(EvictableBlocks entry) {
        boolean freedAny = false;
        for (int p = 0; p < entry.numPartitions(); p++) {
            HostMemoryBuffer bb = entry.takeBlock(p);
            if (bb != null && release(bb)) {
                freedAny = true;
            }
        }
        if (freedAny) {
            signalFreed();
        }
    }

    /** Drop queue nodes whose blocks were all taken or whose entry was torn down. */
    void removeStaleGroups() {
        queue.removeIf(g -> {
            for (int p : g.partitions) {
                if (g.entry.isResident(p)) {
                    return false;
                }
            }
            return true;
        });
    }

    // ---- Gauges ----

    /** Pool bytes held by blocks not yet closed, rounded as the native pool rounds them. */
    long allocatedBytes() {
        return allocatedBytes.get();
    }

    /** Peak of {@link #allocatedBytes}. */
    long peakBytes() {
        return peakBytes.get();
    }

    /** The cache's limit: maxCompressedCachedMB, or the pool's size if smaller. */
    long limitBytes() {
        return limitBytes;
    }

    /** Groups in the eviction queue, stale ones included. */
    int queuedGroups() {
        return queue.size();
    }

    // ---- Release ----

    /** Drop the mem slot's reference on {@code block}. Returns true if that was the last one,
     *  so the pool memory was freed. A failed close is logged and counts as not freed. */
    private static boolean release(HostMemoryBuffer block) {
        try {
            synchronized (block) {
                block.close();
                return block.getRefCount() == 0;
            }
        } catch (Throwable t) {
            LOG.severe("[GSM] compressed block release failed: " + t);
            return false;
        }
    }
}
