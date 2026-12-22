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
import com.nvidia.spark.rapids.gsm.metrics.GsmCompressionStats;
import com.nvidia.spark.rapids.gsm.metrics.GsmLife;

import java.io.Closeable;
import java.util.Iterator;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Store for the map outputs that executors write to GSM. There is one per GSM service: per
 * NodeManager when GSM runs as a YARN auxiliary service, per executor in local mode.
 *
 * <p>A batch is written as:
 * <pre>
 * MapOutputBatchWrite w = store.beginBatch(...); // registers the batch, borrows the slab
 * copy the batch into w.slab()                   // the caller's device-to-host copy
 * w.commit();                                    // or w.abort(cause) if anything failed
 * </pre>
 * The caller copies by CUDA IPC (YARN auxiliary service) or by a local device-to-host copy
 * (local mode). From {@code MapOutputBatchWrite#commit} on, the write runs compression
 * ({@code GsmPartitionGroupedCompressor}) into {@code CompressedBlockCache}, the drains to a
 * per-(map, batch) {@code .cdata} file ({@code GsmDiskSink}), and its own finalize. Drained
 * blocks leave memory as the block cache evicts them.
 *
 * <p>Owns the registry of {@code MapOutput}s: created by {@code #beginBatch} or {@code #sealMap},
 * removed by {@code #removeShuffle} or {@code #removeApp}.
 *
 * <p>Each task attempt writes its own map output. GSM does not support
 * {@code spark.shuffle.useOldFetchProtocol=true}. With the default protocol Spark's mapId is the
 * task attempt id, so two attempts of a map never share a {@code MapOutputId} and the store never
 * chooses between attempts. Under the old protocol the mapId is the partition id and attempts
 * would collide, so the executor must not use GSM with it.
 *
 * <p>Thread-safe. A fetch arriving before all of a map's batches commit blocks on that map's
 * output {@code CompletableFuture}.
 */
public class GsmMapOutputStore implements Closeable {

    // ---- Registry ----

    /** One map output per (appId, shuffleId, mapId), the only index of a map's batches. It is
     *  created on the map's first batch or SealMap, and removed at removeApp or removeShuffle. */
    private final ConcurrentHashMap<MapOutputId, MapOutput> mapOutputs =
        new ConcurrentHashMap<>();

    /** Removed (appId, shuffleId)s, keyed with mapId -1. A batch or SealMap for one throws, so
     *  a message that arrives after removeShuffle cannot recreate a map. Dropped at removeApp. */
    private final Set<MapOutputId> removedShuffles = ConcurrentHashMap.newKeySet();

    // ---- Parts ----

    private final GsmFileManager fileManager;

    /** The compressed blocks in host memory: the pageable pool, allocation and eviction. */
    private final CompressedBlockCache blockCache;

    /** Compresses each committed batch. */
    private final GsmPartitionGroupedCompressor compressor;

    /** Write-cost stats, logged and dropped at removeShuffle and removeApp. */
    private final GsmCompressionStats compressionStats;

    /** The parts every write goes through. */
    private final WritePipeline pipeline;

    /** The parts are built, started and closed by the caller (the bench, or the GSM service).
     *  The store uses them and closes none of them. */
    public GsmMapOutputStore(GsmFileManager fileManager, CompressedBlockCache blockCache,
                              GsmPartitionGroupedCompressor compressor, GsmDiskSink diskSink,
                              IngestBudget ingestBudget, GsmCompressionStats compressionStats,
                              GsmConf conf) {
        this.fileManager = fileManager;
        this.blockCache = blockCache;
        this.compressor = compressor;
        this.compressionStats = compressionStats;
        this.pipeline = new WritePipeline(ingestBudget, compressor,
            conf.diskSinkDisabled() ? null : diskSink, blockCache, compressionStats);
    }

    // ---- Writing ----

    /**
     * Register one batch of a map output and borrow its ingest slab, blocking while the ingest
     * budget is exhausted. The caller copies the batch into {@code MapOutputBatchWrite#slab}
     * and calls {@code MapOutputBatchWrite#commit}, or {@code MapOutputBatchWrite#abort}. An
     * empty batch gets no slab and is finished here. If the borrow throws, the write has
     * aborted itself.
     */
    public MapOutputBatchWrite beginBatch(
            String appId, String execId, int shuffleId, long mapId,
            int batchIndex, boolean isFinalBatch,
            int numPartitions, long[] partitionOffsets, boolean[] hasRows) {
        long arrivedNs = System.nanoTime();
        validatePartitionOffsets(numPartitions, partitionOffsets);
        MapOutput map = getOrCreate(appId, execId, shuffleId, mapId, numPartitions);
        long totalBytes = partitionOffsets[numPartitions];

        // A duplicate batch, or a partition count unlike the map's, throws before anything is
        // borrowed.
        MapOutputBatch batch = map.addBatch(batchIndex, partitionOffsets, hasRows);
        GsmLife.event(GsmLife.batch(shuffleId, mapId, batchIndex), "INGESTED",
            "parts=" + numPartitions + " raw=" + totalBytes);
        if (isFinalBatch) {
            map.recordNumBatches(batchIndex + 1);
        }
        return MapOutputBatchWrite.begin(batch, pipeline, arrivedNs);
    }

    /**
     * SealMap: the map is made of batches 0..numBatches-1 (0 = no batches). Records the count and
     * seals the map if every counted batch is already serveable. {@code execId} and
     * {@code numPartitions} are used only when SealMap is the map's first message, for a map
     * with no batches.
     */
    public void sealMap(
            String appId, String execId, int shuffleId, long mapId,
            int numBatches, int numPartitions) {
        getOrCreate(appId, execId, shuffleId, mapId, numPartitions).markFinal(numBatches);
    }

    private static void validatePartitionOffsets(int numPartitions, long[] partitionOffsets) {
        if (partitionOffsets == null || partitionOffsets.length != numPartitions + 1) {
            throw new IllegalArgumentException(
                "partition offsets length mismatch: numPartitions=" + numPartitions
                    + " offsets=" + (partitionOffsets == null ? 0 : partitionOffsets.length));
        }
        if (partitionOffsets[0] != 0L) {
            throw new IllegalArgumentException(
                "partition offsets must start at zero, got " + partitionOffsets[0]);
        }
        for (int p = 0; p < numPartitions; p++) {
            if (partitionOffsets[p + 1] < partitionOffsets[p]) {
                throw new IllegalArgumentException(String.format(
                    "partition offsets must be non-decreasing at %d: %d < %d",
                    p + 1, partitionOffsets[p + 1], partitionOffsets[p]));
            }
        }
    }

    // ---- Registry access ----

    static MapOutputId key(String appId, int shuffleId, long mapId) {
        return new MapOutputId(appId, shuffleId, mapId);
    }

    /** The registered state for (appId, shuffleId, mapId), or null. */
    MapOutput lookup(String appId, int shuffleId, long mapId) {
        return mapOutputs.get(key(appId, shuffleId, mapId));
    }

    /** The map output, created on its first message (a batch or SealMap).
     *
     *  @throws IllegalStateException if the map's shuffle was removed */
    private MapOutput getOrCreate(
            String appId, String execId, int shuffleId, long mapId, int numPartitions) {
        MapOutputId shuffleKey = shuffleKey(appId, shuffleId);
        if (removedShuffles.contains(shuffleKey)) {
            throw shuffleRemoved(shuffleKey);
        }
        MapOutputId k = key(appId, shuffleId, mapId);
        AtomicBoolean created = new AtomicBoolean(false);
        MapOutput map = mapOutputs.computeIfAbsent(k, id -> {
            created.set(true);
            return new MapOutput(fileManager, blockCache, id, execId, numPartitions);
        });
        if (created.get()) {

            // removeShuffle adds the tombstone before it sweeps, so either its sweep saw this
            // map or this check sees the tombstone. remove(k, map) picks one tear-down.
            if (removedShuffles.contains(shuffleKey)) {
                IllegalStateException e = shuffleRemoved(shuffleKey);
                if (mapOutputs.remove(k, map)) {
                    map.cleanup(e);
                }
                throw e;
            }
            map.lifeCreated();
        }
        return map;
    }

    private static MapOutputId shuffleKey(String appId, int shuffleId) {
        return key(appId, shuffleId, -1L);
    }

    private static IllegalStateException shuffleRemoved(MapOutputId shuffleKey) {
        return new IllegalStateException("[GSM] shuffle removed: app=" + shuffleKey.appId
            + " shuffle=" + shuffleKey.shuffleId);
    }

    // ---- Removal ----

    /** Remove every map output of an application (ApplicationRemoved), and its app dir.
     *  Returns the number of map outputs removed. */
    public int removeApp(String appId) {
        IllegalStateException cause = new IllegalStateException(
            "[GSM] map output cleanup: app=" + appId);

        int removed = 0;
        Iterator<Map.Entry<MapOutputId, MapOutput>> it =
            mapOutputs.entrySet().iterator();
        while (it.hasNext()) {
            Map.Entry<MapOutputId, MapOutput> e = it.next();
            if (!e.getKey().appId.equals(appId)) {
                continue;
            }
            it.remove();
            e.getValue().cleanupForAppRemoval(cause);
            removed++;
        }
        afterRemoval(removed);
        removedShuffles.removeIf(k -> k.appId.equals(appId));
        compressionStats.removeApp(appId);
        fileManager.removeApp(appId);
        return removed;
    }

    /** Remove every map output of (appId, shuffleId) owned by this GSM, whichever executor on
     *  this host ingested it. Returns the number removed. */
    public int removeShuffle(String appId, int shuffleId) {
        removedShuffles.add(shuffleKey(appId, shuffleId));
        int removed = 0;
        for (MapOutputId k : mapOutputs.keySet()) {
            if (!(k.appId.equals(appId) && k.shuffleId == shuffleId)) {
                continue;
            }
            MapOutput state = mapOutputs.remove(k);
            if (state != null) {
                state.cleanup(new IllegalStateException(
                    "[GSM] map output cleanup: shuffle=" + shuffleId + " map=" + k.mapId));
                removed++;
            }
        }

        afterRemoval(removed);
        compressionStats.removeShuffle(appId, shuffleId);
        return removed;
    }

    /** The removed maps' mem slots are released, so their eviction-queue nodes are stale: drop
     *  them, or they pin torn-down batches and slow every evict. Their queued compress groups
     *  are cancelled now, so their slabs go back to the ingest budget without waiting for a
     *  compressor thread. */
    private void afterRemoval(int removed) {
        if (removed > 0) {
            blockCache.removeStaleGroups();
            compressor.dropCancelled();
        }
    }

    // ---- Gauges ----

    public long getPageableCompressedLiveBytes() {
        return blockCache.allocatedBytes();
    }

    /** The block cache's limit: maxCompressedCachedMB, or the pool's size if smaller. */
    public long getPageableCompressedPoolBytes() {
        return blockCache.limitBytes();
    }

    // ---- Shutdown ----

    /** Release every map's blocks still in memory. The owner closes the compressor and the
     *  disk sink before this, so nothing is compressing or writing, and the block cache after. */
    @Override
    public void close() {
        for (MapOutput state : mapOutputs.values()) {
            state.releaseSlots();
        }
    }
}
