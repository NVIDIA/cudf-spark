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
import com.nvidia.spark.rapids.gsm.metrics.GsmLife;

import ai.rapids.cudf.HostMemoryBuffer;

import java.io.IOException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * The write of one {@code MapOutputBatch}, from {@code GsmMapOutputStore#beginBatch} until it
 * is finalized. The write owns the batch's ingest slab, its reference on the map, its first
 * failure, its two stages ({@code GroupCompression}, {@code GroupDiskSink}) and the countdown that
 * ends it.
 *
 * <p>The caller copies the batch into {@code #slab} and then calls {@code #commit}, or calls
 * {@code #abort} if anything fails before the commit:
 * <pre>
 * BEGUN --commit--&gt; COMMITTED --last group--&gt; compressed --last drain--&gt; finalized
 *   |
 * abort --&gt; ABORTED
 * </pre>
 *
 * <p>Commit takes the write's map reference, publishes the slab as the raw-mem serve tier and
 * queues the compression. Each compressed group comes back through {@code #groupCompressed},
 * and the write hands it to its {@code GroupDiskSink}. When the last group is done
 * ({@code #onCompressed}) the slab goes back to the budget and the map can seal. The countdown
 * holds 1 for compression plus one per submitted drain. At 0 the write finalizes itself: the
 * group disk sink fsyncs the file, the cost is recorded and logged, and the map reference is
 * dropped.
 *
 * <p>With a zero pageable budget ({@code WritePipeline#waitForDisk}) the write behaves as a
 * blocking shuffle write. The slab is not served and is held until finalize, the map seals only
 * after the file is fsynced, and {@code #commit} returns only then. Compression still runs on
 * the compressor threads and the drains on the disk sink's threads. Holding the slab bounds the
 * compressed blocks in memory by the ingest budget.
 */
public final class MapOutputBatchWrite {

    private static final Logger LOG = Logger.getLogger(MapOutputBatchWrite.class.getName());

    private enum State { BEGUN, COMMITTED, ABORTED }

    // ---- Batch ----

    private final MapOutputBatch batch;

    /** The batch's map output. The write holds a reference on it from commit to finalize. */
    private final MapOutput map;

    private final WritePipeline pipeline;

    private final AtomicReference<State> state = new AtomicReference<>(State.BEGUN);

    // ---- Slab ----

    /** The ingest slab, held from beginBatch until compression is done or the write aborts. */
    private final AtomicReference<HostMemoryBuffer> slab = new AtomicReference<>();

    // ---- Stages, set by commit ----

    private volatile GroupCompression compression;

    private volatile GroupDiskSink sink;

    // ---- Outcome ----

    /** The first failure of the ingest, a partition compress, a group or a drain. Null while
     *  ok. */
    private final AtomicReference<Throwable> firstFailure = new AtomicReference<>();

    /** Write-path instants and codec sums for the [GSM_TPUT] line. */
    private final WriteTimeline timeline = new WriteTimeline();

    // ---- Countdown to finalized ----

    /** Drains not yet ended, plus 1 until {@code #onCompressed}. Finalized at 0. */
    private final AtomicInteger pending = new AtomicInteger(1);

    private final AtomicBoolean finalized = new AtomicBoolean(false);

    /** Completed when finalize ends. {@code #commit} waits on it with a zero budget. */
    private final CompletableFuture<Void> done = new CompletableFuture<>();

    /**
     * Start the write of {@code batch}: borrow its ingest slab, blocking while the ingest budget
     * is exhausted. An empty batch gets no slab and is finished (sealed if complete) here. If
     * the borrow throws, the write aborts itself before rethrowing.
     *
     * @param arrivedNs when beginBatch was entered, for the write's timeline
     */
    static MapOutputBatchWrite begin(MapOutputBatch batch, WritePipeline pipeline,
                                     long arrivedNs) {
        MapOutputBatchWrite write = new MapOutputBatchWrite(batch, pipeline);
        write.timeline.recordArrived(arrivedNs);
        if (write.totalBytes() == 0L) {
            write.finish();
            return write;
        }
        try {
            write.borrowSlab();
        } catch (RuntimeException | Error e) {
            write.abort(e);
            throw e;
        }
        return write;
    }

    private MapOutputBatchWrite(MapOutputBatch batch, WritePipeline pipeline) {
        this.batch = batch;
        this.map = batch.map();
        this.pipeline = pipeline;
    }

    // ---- Caller API ----

    /** The ingest slab to copy the batch into, {@code #totalBytes} long. Null for an empty
     *  batch. */
    public HostMemoryBuffer slab() {
        return slab.get();
    }

    /**
     * The slab holds the batch: start its compression. On return the write owns every resource,
     * and the caller does not call {@code #abort}. If this throws before compression is queued,
     * the write has already aborted itself. An empty batch was finished at begin, so its commit
     * only changes the state.
     *
     * <p>With a zero pageable budget this returns once the batch is on disk and the write has
     * finalized.
     *
     * @throws java.lang.IllegalStateException if the write was already committed or aborted,
     *     or, with a zero budget, if the write failed
     */
    public void commit() {
        if (!state.compareAndSet(State.BEGUN, State.COMMITTED)) {
            throw new IllegalStateException("write is " + state.get() + ": " + describe());
        }
        timeline.recordSubmit(System.nanoTime());
        if (totalBytes() == 0L) {
            return;
        }
        HostMemoryBuffer s = slab.get();
        try {
            if (s == null) {
                throw new IllegalStateException("no ingest slab: " + describe());
            }
            if (pipeline.diskSink != null) {
                sink = new GroupDiskSink(this, pipeline.diskSink, batch.cdataFile());
            }
            if (!map.retain()) {
                throw new IllegalStateException("map output already removed " + map.describe());
            }
        } catch (RuntimeException | Error e) {
            state.set(State.ABORTED);
            failAndReleaseSlab(e);
            throw e;
        }

        // From here every path ends in finalize, which drops the map reference.
        if (!pipeline.waitForDisk) {
            batch.rawSlab = s;
        }
        GsmPartitionGroupedCompressor compressor = pipeline.compressor;
        compression = new GroupCompression(this, compressor.groupCount(numPartitions()),
            compressor.groupSize());
        try {
            compressor.submit(s, batch.partitionOffsets(), compression);
        } catch (RuntimeException | Error e) {
            fail(e);
            throw e;
        }
        if (pipeline.waitForDisk) {
            awaitFinalized();
        }
    }

    /** Wait for finalize, then throw if the write failed. */
    private void awaitFinalized() {
        try {
            done.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("[GSM] interrupted waiting for the write of "
                + describe(), e);
        } catch (ExecutionException e) {
            throw new IllegalStateException("[GSM] write finalize failed: " + describe(),
                e.getCause());
        }
        Throwable failure = firstFailure.get();
        if (failure != null) {
            throw new IllegalStateException("[GSM] write failed: " + describe(), failure);
        }
    }

    /** The ingest failed before {@code #commit}: fail the map output and return the slab. A
     *  no-op once the write is committed or aborted. */
    public void abort(Throwable cause) {
        if (state.compareAndSet(State.BEGUN, State.ABORTED)) {
            failAndReleaseSlab(cause);
        }
    }

    // ---- Batch ----

    /** {@code shuffle=S map=M batch=B}, for log lines. */
    String describe() {
        return map.describe() + " batch=" + batch.batchIndex();
    }

    /** The batch's {@code sh<shuffle>/m<map>/b<batch>} lifecycle tag. */
    String lifeTag() {
        return map.lifeBatch(batch.batchIndex());
    }

    int numPartitions() {
        return batch.numPartitions();
    }

    /** True if partition p has no rows. */
    boolean isEmptyPartition(int p) {
        return batch.isEmptyPartition(p);
    }

    /** Raw bytes of the batch, the size of its slab. */
    long totalBytes() {
        return batch.rawBytes();
    }

    // ---- Slab ----

    /** Borrow the ingest slab, blocking while the budget is exhausted. */
    private void borrowSlab() {
        long borrowStartNs = System.nanoTime();
        HostMemoryBuffer s = pipeline.ingestBudget.borrow(totalBytes());
        timeline.recordBorrow(borrowStartNs, System.nanoTime());
        slab.set(s);
    }

    /** Stop raw-mem serves, then return the slab to the budget. Only the first call releases.
     *  A reader of the raw tier takes its own reference on the slab (incRefCount), so the buffer
     *  outlives the release until the reader closes it. */
    private void releaseSlab() {
        batch.rawSlab = null;
        HostMemoryBuffer s = slab.getAndSet(null);
        if (s != null) {
            pipeline.ingestBudget.release(s);
        }
    }

    // ---- Failure and seal ----

    /** Record a failure. Only the first is kept. */
    void fail(Throwable cause) {
        firstFailure.compareAndSet(null, cause);
    }

    boolean isFailed() {
        return firstFailure.get() != null;
    }

    /** Fail the map output now, then return the slab. Used before compression owns the slab. */
    private void failAndReleaseSlab(Throwable cause) {
        try {
            Throwable failure = cause == null ? new IllegalStateException("batch failed") : cause;
            if (firstFailure.compareAndSet(null, failure)) {
                map.failOutput(failure);
            }
        } finally {
            releaseSlab();
        }
    }

    /** If a failure was recorded, fail the map output, and so its waiting reducers, with it as
     *  the cause. */
    private void failMapOutputIfFailed(String reason) {
        Throwable first = firstFailure.get();
        if (first == null) {
            return;
        }
        IllegalStateException cause = new IllegalStateException(
            "[GSM] map output incomplete" + (reason == null ? "" : " (" + reason + ")") + ": "
                + describe(), first);
        LOG.warning(cause.getMessage());
        map.failOutput(cause);
    }

    /** Seal the map if it is complete, unless this write failed or the map was removed.
     *  Idempotent. It runs for an empty batch at begin, when the batch is compressed, so
     *  reducers can fetch before the drains end, and again at finalize. */
    private void finish() {
        batch.rawSlab = null;
        if (isFailed() || map.isRemoved()) {
            return;
        }
        map.trySeal();
    }

    // ---- Stage callbacks ----

    /** Whether the batch's groups should still be compressed: not once the map was removed or
     *  its output is done. */
    boolean wantsCompression() {
        return !map.isRemoved() && !map.isOutputDone();
    }

    /** Partition p was compressed: publish it to the compressed-mem tier, which takes its own
     *  reference on the block. */
    void partitionCompressed(int p, HostMemoryBuffer block, int compressedLen, int rawLen) {
        block.incRefCount();
        batch.publishCompressed(p, block, compressedLen);
        if (GsmLife.partitions()) {
            GsmLife.event(lifeTag() + "/p" + p, "COMPRESSED",
                "raw=" + rawLen + " comp=" + compressedLen);
        }
    }

    /** A compress group finished with these blocks. Hand them to the disk sink, or release the
     *  write's reference on each when the disk sink is disabled. Runs before the group counts
     *  itself done, so the drain is counted before compression can end. */
    void groupCompressed(HostMemoryBuffer[] blocks, int[] lens, int[] reduceIds, int[] sizeMiB,
                         int n, GroupStats stats) {
        timeline.addGroup(stats);
        if (n == 0) {
            return;
        }
        if (sink == null) {
            // Memory-only mode: the mem slot keeps its own reference.
            for (int i = 0; i < n; i++) {
                try { blocks[i].close(); } catch (Throwable ignored) {}
            }
            return;
        }
        pending.incrementAndGet();
        sink.drain(blocks, lens, reduceIds, sizeMiB, n);
    }

    /** A drain was submitted at {@code submitNs} and started at {@code startNs}. */
    void drainStarted(long submitNs, long startNs) {
        timeline.addDrain(submitNs, startNs);
    }

    /** A group's blocks are in the .cdata file from {@code firstOffset}: publish them to the
     *  disk tier, then hand them to the block cache, which decides when they leave memory. */
    void groupOnDisk(int[] reduceIds, int[] lens, int n, long firstOffset, int[] sizeMiB) {
        batch.publishOnDisk(reduceIds, lens, n, firstOffset, pipeline.diskSink.blockAlignment());
        pipeline.blockCache.onDrained(batch, reduceIds, sizeMiB);
    }

    /** A drain of this write ended, written or failed. */
    void drainDone() {
        countDown();
    }

    /**
     * The last compress group is done: return the slab, seal if complete, and count compression
     * done. No more drains will be submitted. With a zero budget the slab and the seal wait for
     * finalize. A batch with a cancelled group cannot be
     * complete, so unless its map was removed or already sealed cleanly, a failure is recorded
     * for finalize to fail the map output with.
     */
    void onCompressed(boolean cancelled, long compMs) {
        GsmLife.event(lifeTag(), "COMPRESS-DONE", "compMs=" + compMs);
        if (cancelled && !map.isRemoved()) {
            boolean cleanSeal = map.isOutputDone() && !map.isOutputFailed();
            LOG.warning(String.format("[GSM] compression cancelled %s cleanSeal=%b",
                describe(), cleanSeal));
            if (!cleanSeal) {
                fail(new IllegalStateException("compression cancelled: " + describe()));
            }
        }
        if (!pipeline.waitForDisk) {
            releaseSlab();
            finish();
        }
        countDown();
    }

    private void countDown() {
        if (pending.decrementAndGet() == 0 && finalized.compareAndSet(false, true)) {
            finalizeWrite();
        }
    }

    /** Compression and every drain have ended: fsync the file, record and log the cost, seal
     *  if complete, release the blocks of a removed map, then drop the write's map reference.
     *  The fsync comes first because on a
     *  removed map the last reference unlinks the .cdata file. */
    private void finalizeWrite() {
        long fsyncNs = 0L;
        BatchWriteReport report = null;
        try {
            if (sink != null) {
                try {
                    fsyncNs = sink.sync();
                } catch (IOException | RuntimeException e) {
                    LOG.severe("[GSM] fsync failed " + describe() + ": " + e);
                    fail(e);
                }
            }
            long compMs = compression.elapsedMs();
            if (compression.isCancelled()) {
                failMapOutputIfFailed("compress cancelled");
            } else {
                GsmLife.event(lifeTag(), "FINALIZED", "compMs=" + compMs);
                map.lifeTable();
                report = new BatchWriteReport(describe(), batch.rawBytes(),
                    batch.compressedBytes(), !isFailed(), timeline, compression, sink);
                // A removed map's shuffle has already been dropped from the stats.
                if (!map.isRemoved()) {
                    map.recordWriteCost(pipeline.compressionStats, compMs,
                        GsmUtil.nanosToMillis(compression.queueNsMax()),
                        GsmUtil.nanosToMillis(compression.codecNs()), report.fileWriteMs(),
                        batch.rawBytes(), batch.compressedBytes());
                }
                BatchWriteReport r = report;
                pipeline.compressionStats.logBatch(compMs, () -> r.summary(compMs));
                failMapOutputIfFailed(null);
            }
        } finally {
            try {
                releaseSlab();
                finish();
                map.releaseLateSlots(batch);
            } finally {
                try {
                    map.release();
                } finally {
                    done.complete(null);
                }
            }
        }
        if (report != null && !isFailed() && LOG.isLoggable(Level.INFO)) {
            LOG.info(report.throughputLine(fsyncNs));
        }
    }
}
