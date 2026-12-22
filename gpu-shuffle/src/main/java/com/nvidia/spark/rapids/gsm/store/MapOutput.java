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
import com.nvidia.spark.rapids.gsm.metrics.GsmLife;

import java.io.File;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentSkipListMap;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * One map output, keyed by (appId, shuffleId, mapId): its {@code MapOutputBatch}es, each served
 * per partition from the compressed-mem or compressed-disk tier.
 *
 * <p>Lifecycle: the state is registered (refs = 1), then batches are added and compressed. The
 * batch count is recorded (SealMap or a final batch). Once every batch is in memory or on disk,
 * {@code #trySeal} completes {@code #outputFuture}. When refs reaches 0, {@code #release}
 * unlinks the .cdata files.
 */
final class MapOutput {

    // ---- Identity ----

    /** (appId, shuffleId, mapId), the store's key for this map. */
    private final MapOutputId id;

    /** Executor that produced this map. Its registered dirs hold the .cdata files. */
    private final String execId;

    private final int numPartitions;

    // ---- Services ----

    /** Resolves and cleans this map's .cdata paths. */
    private final GsmFileManager fileManager;

    /** Holds this map's compressed blocks. */
    private final CompressedBlockCache blockCache;

    // ---- Batches ----

    private final ConcurrentSkipListMap<Integer, MapOutputBatch> batches =
        new ConcurrentSkipListMap<>();

    /** -1 until the batch count is known (SealMap, or a data batch tagged final), then the
     *  number of batches 0..n-1 that make up the map. 0 is a map with no batches. It is written
     *  under this object's monitor, and is volatile because the fast path reads it without the
     *  lock. */
    private volatile int numBatches = -1;

    // ---- Lifecycle ----

    /** Starts at 1, the registration reference, which removeShuffle or removeApp releases. Each
     *  in-flight batch holds one more reference. {@code #release} unlinks the files when the count
     *  reaches 0. */
    private final AtomicInteger refs = new AtomicInteger(1);

    /** Set by {@code #cleanup} and {@code #cleanupForAppRemoval}. Queued compression groups
     *  discard themselves once it is set. */
    private volatile boolean removed;

    /** Set by {@code #cleanupForAppRemoval}: the executor dirs' owner deletes the .cdata files,
     *  so the last reference does not unlink them. */
    private volatile boolean filesLeftToDirOwner;

    /** Completed by {@code #trySeal}, or failed by {@code #failOutput} on tear-down. */
    private final CompletableFuture<MapOutput> outputFuture = new CompletableFuture<>();

    /** Created by the writer's first beginBatch, so numPartitions is known. */
    MapOutput(GsmFileManager fileManager, CompressedBlockCache blockCache, MapOutputId id,
              String execId, int numPartitions) {
        this.fileManager = fileManager;
        this.blockCache = blockCache;
        this.id = id;
        this.execId = execId;
        this.numPartitions = numPartitions;
    }

    // ---- Identity ----

    /** {@code shuffle=S map=M}, for log lines. */
    String describe() {
        return "shuffle=" + id.shuffleId + " map=" + id.mapId;
    }

    /** This map's .cdata file for {@code batchIndex}, in its executor's registered dirs. Use
     *  {@code MapOutputBatch#cdataFile}. */
    File cdataFile(int batchIndex) {
        return fileManager.partFileCompressedBatch(id.appId, execId, id.shuffleId, id.mapId,
            batchIndex);
    }

    // ---- Batches ----

    /** Add batch {@code batchIndex}. {@code partitionOffsets} holds numPartitions + 1 offsets.
     *  {@code hasRows} may be null, see {@code MapOutputBatch}.
     *
     *  @throws IllegalArgumentException if the batch's partition count differs from the map's
     *  @throws IllegalStateException if batch {@code batchIndex} was already added */
    MapOutputBatch addBatch(int batchIndex, long[] partitionOffsets, boolean[] hasRows) {
        if (partitionOffsets.length - 1 != numPartitions) {
            throw new IllegalArgumentException("[GSM] batch " + batchIndex + " has "
                + (partitionOffsets.length - 1) + " partitions, map has " + numPartitions
                + ": " + describe());
        }
        MapOutputBatch fresh = new MapOutputBatch(this, batchIndex, partitionOffsets, hasRows);
        if (batches.putIfAbsent(batchIndex, fresh) != null) {
            throw new IllegalStateException("[GSM] duplicate batch " + batchIndex + ": "
                + describe());
        }
        return fresh;
    }

    /** Return every batch's compressed-mem slots. */
    void releaseSlots() {
        for (MapOutputBatch be : batches.values()) {
            blockCache.releaseSlotsFor(be);
        }
    }

    /** Compressed bytes of every batch of this map. Call once the map has sealed. */
    long compressedBytes() {
        long total = 0L;
        for (MapOutputBatch e : batches.values()) {
            total += e.compressedBytes();
        }
        return total;
    }

    // ---- Lifecycle: references, removal, output future and seal ----

    /** Take a reference. Returns false if refs already reached 0 (the state must not be used). */
    boolean retain() {
        while (true) {
            int n = refs.get();
            if (n <= 0) return false;
            if (refs.compareAndSet(n, n + 1)) return true;
        }
    }

    /** Drop a reference. The last one unlinks this map's .cdata files, unless the map was
     *  removed with its app. */
    void release() {
        if (refs.decrementAndGet() == 0 && !filesLeftToDirOwner) {
            unlinkFiles();
        }
    }

    /** Unlink this map's .cdata files. Called once, when refs reaches 0. */
    private void unlinkFiles() {
        Set<Integer> batchKeys = batches.keySet();
        int[] batchIdx = new int[batchKeys.size()];
        int bki = 0;
        for (Integer k : batchKeys) batchIdx[bki++] = k;
        fileManager.unlinkCdataFiles(id.appId, execId, id.shuffleId, id.mapId, batchIdx);
    }

    /** Tear down this state once it is out of the store's registry (removeShuffle): mark it
     *  removed, release its mem slots, fail its output future, and drop the registration
     *  reference. Each committed batch holds its own reference until its write finalizes, and
     *  the last reference unlinks the .cdata files. */
    void cleanup(Throwable cause) {
        tearDown("REMOVED", null, cause);
    }

    /** Tear down this state at removeApp: as {@code #cleanup}, but the .cdata files are left to
     *  the executor dirs' owner (YARN, or DiskBlockManager in local mode), which deletes them at
     *  app end. */
    void cleanupForAppRemoval(Throwable cause) {
        filesLeftToDirOwner = true;
        tearDown("REMOVED", "app", cause);
    }

    private void tearDown(String event, String detail, Throwable cause) {
        lifeTable();
        GsmLife.event(lifeMap(), event, detail);
        removed = true;
        failOutput(cause);
        releaseSlots();
        release();
    }

    /** Release {@code batch}'s blocks still in memory if this map was removed. Removal releases
     *  the blocks published until then. A group that was already compressing publishes its
     *  blocks after that, so its write calls this at finalize, when no group or drain of the
     *  batch is running. */
    void releaseLateSlots(MapOutputBatch batch) {
        if (removed) {
            blockCache.releaseSlotsFor(batch);
        }
    }

    boolean isRemoved() {
        return removed;
    }

    /** Fail the output future so anything chained on it fails instead of hanging. Idempotent. */
    boolean failOutput(Throwable cause) {
        return outputFuture.completeExceptionally(cause);
    }

    /** Whether trySeal or failOutput has fired. Lock-free. */
    boolean isOutputDone() {
        return outputFuture.isDone();
    }

    /** True if the output future failed (tear-down), as opposed to a clean seal. */
    boolean isOutputFailed() {
        return outputFuture.isCompletedExceptionally();
    }

    /** Run {@code r} once the output future completes: sealed, or failed. It runs
     *  synchronously if the future is already complete. */
    void onOutputDone(Runnable r) {
        outputFuture.whenComplete((v, t) -> r.run());
    }

    /** Record the batch count (SealMap) and seal if ready. A duplicate is a no-op. */
    void markFinal(int numBatches) {
        if (!recordNumBatches(numBatches)) return;

        // If not ready yet, a later batch completion seals it.
        trySeal();
    }

    /** Set {@code #numBatches} once. Returns false for a duplicate. */
    synchronized boolean recordNumBatches(int n) {
        if (numBatches >= 0) return false;
        numBatches = n;
        return true;
    }

    /** Complete the output future if {@code #readyToSeal}. Idempotent, and one caller wins. */
    void trySeal() {
        if (readyToSeal() && outputFuture.complete(this)) {
            GsmLife.event(lifeMap(), "SEALED", null);
        }
    }

    /** True if the batch count is known and every partition of batches 0..numBatches-1 is
     *  serveable. Does not wait for the disk drain. */
    private synchronized boolean readyToSeal() {
        return numBatches >= 0 && allBatchesReady(0, numPartitions);
    }

    /** True if every non-empty (partition, batch) in [start, end) is in compressed-mem or
     *  compressed-disk for batches 0..numBatches-1. Requires {@code numBatches >= 0}. */
    private boolean allBatchesReady(int startReduceId, int endReduceId) {
        for (int b = 0; b < numBatches; b++) {
            MapOutputBatch e = batches.get(b);
            if (e == null || e.numPartitions() == 0) return false;
            if (!e.rangeReady(startReduceId, endReduceId)) return false;
        }
        return true;
    }

    // ---- Logging and diagnostics ----

    String lifeMap() {
        return GsmLife.map(id.shuffleId, id.mapId);
    }

    String lifeBatch(int batchIndex) {
        return GsmLife.batch(id.shuffleId, id.mapId, batchIndex);
    }

    void lifeCreated() {
        GsmLife.event(lifeMap(), "CREATED", "parts=" + numPartitions);
    }

    void lifeTable() {
        GsmLife.table(lifeMap(), lifeTableSummary());
    }

    /** One line per batch for [GSM_TABLE], e.g. "  b0: mem=200 disk=200 empty=0 notReady=0
     *  np=200". A partition can count in both mem and disk, and notReady counts non-empty
     *  partitions in neither tier. */
    String lifeTableSummary() {
        StringBuilder sb = new StringBuilder();
        for (MapOutputBatch e : new TreeMap<>(batches).values()) {
            if (sb.length() > 0) sb.append('\n');
            sb.append("  b").append(e.batchIndex()).append(": ").append(e.tierSummary());
        }
        return sb.toString();
    }

    void recordWriteCost(GsmCompressionStats stats, long compMs, long queueMs, long codecMs,
                         long fileWriteMs, long rawBytes, long compressedBytes) {
        stats.recordMapWriteCost(id.appId, id.shuffleId, id.mapId, numPartitions, compMs, queueMs,
            codecMs, fileWriteMs, rawBytes, compressedBytes);
    }
}
