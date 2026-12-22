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

package com.nvidia.spark.rapids.gsm.metrics;

import com.nvidia.spark.rapids.gsm.GsmUtil;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Supplier;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * The store's compression write cost per shuffle and per map: batches, partitions, raw and
 * compressed bytes, and compress, queue, codec and file-write time. The executor's write time
 * does not include this cost, because compression runs after the store has taken the batch.
 *
 * <p>Each finalized batch is recorded with {@code #recordMapWriteCost}, and its
 * {@code [GSM] compressed} line is logged with {@code #logBatch}: at INFO if its compression
 * took at least {@code spark.cudf.gsm.compress.logMs}, else at FINE. A shuffle's totals are
 * logged as {@code [GSM_COMP_SHUFFLE]} at most every 5 s while it is written, and once more as
 * {@code [GSM_WRITE_COST]}, with its most expensive maps, when it is removed
 * ({@code #removeShuffle}, {@code #removeApp}).
 */
public final class GsmCompressionStats {

    private static final Logger LOG = Logger.getLogger(GsmCompressionStats.class.getName());

    /** Least time between two {@code [GSM_COMP_SHUFFLE]} lines of one shuffle. */
    private static final long PROGRESS_LOG_NS = 5_000_000_000L;

    /** Maps tracked one by one per shuffle. Later maps count only in the shuffle's totals. */
    private static final int MAX_TRACKED_MAPS = 50_000;

    /** Maps named in {@code [GSM_WRITE_COST]}, most expensive first. */
    private static final int TOP_MAPS_REPORTED = 10;

    /** {@code appId/shuffleId} -> that shuffle's write cost. */
    private final ConcurrentHashMap<String, ShuffleWriteCost> shuffles = new ConcurrentHashMap<>();

    /** A batch whose compression took at least this many ms logs its line at INFO, others at
     *  FINE ({@code spark.cudf.gsm.compress.logMs}). */
    private final long batchLogMs;

    public GsmCompressionStats(long batchLogMs) {
        this.batchLogMs = batchLogMs;
    }

    /** Log one finalized batch's {@code [GSM] compressed} line, built only if it is logged. */
    public void logBatch(long compMs, Supplier<String> line) {
        Level level = compMs >= batchLogMs ? Level.INFO : Level.FINE;
        if (LOG.isLoggable(level)) {
            LOG.log(level, line.get());
        }
    }

    // ---- Recording ----

    /** Add one finalized batch of map {@code mapId} to its shuffle's and its map's cost. */
    public void recordMapWriteCost(String appId, int shuffleId, long mapId, int numPartitions,
                                   long compMs, long queueMs, long codecMs, long fileWriteMs,
                                   long rawBytes, long compBytes) {
        ShuffleWriteCost shuffle = shuffles.computeIfAbsent(key(appId, shuffleId),
            ignored -> new ShuffleWriteCost(appId, shuffleId));
        shuffle.add(rawBytes, compBytes, compMs, codecMs, fileWriteMs);
        shuffle.partitions.addAndGet(numPartitions);
        shuffle.queueMs.record(queueMs);
        WriteCost map = shuffle.maps.get(mapId);
        if (map == null && shuffle.maps.size() < MAX_TRACKED_MAPS) {
            map = shuffle.maps.computeIfAbsent(mapId, ignored -> new WriteCost());
        }
        if (map != null) {
            map.add(rawBytes, compBytes, compMs, codecMs, fileWriteMs);
        }
        maybeLogProgress(shuffle);
    }

    /** Whether (appId, shuffleId) has write cost recorded and not yet removed. */
    public boolean hasShuffle(String appId, int shuffleId) {
        return shuffles.containsKey(key(appId, shuffleId));
    }

    // ---- Removal ----

    /** The shuffle was removed: log its write cost and drop it. */
    public void removeShuffle(String appId, int shuffleId) {
        logWriteCost(shuffles.remove(key(appId, shuffleId)));
    }

    /** The app was removed: log the write cost of each of its shuffles still tracked and drop
     *  them. */
    public void removeApp(String appId) {
        String prefix = appPrefix(appId);
        for (String key : shuffles.keySet()) {
            if (key.startsWith(prefix)) {
                logWriteCost(shuffles.remove(key));
            }
        }
    }

    // ---- Log lines ----

    /** Log {@code [GSM_COMP_SHUFFLE]} for {@code shuffle} if its last one is at least
     *  {@code #PROGRESS_LOG_NS} old. One caller wins a race. */
    private static void maybeLogProgress(ShuffleWriteCost shuffle) {
        long now = System.nanoTime();
        long last = shuffle.lastLogNs.get();
        if (last != 0L && now - last < PROGRESS_LOG_NS) {
            return;
        }
        if (!shuffle.lastLogNs.compareAndSet(last, now)) {
            return;
        }
        long raw = shuffle.rawBytes.get();
        long comp = shuffle.compBytes.get();
        long compMsSum = shuffle.compMs.sum();
        long codecMsSum = shuffle.codecMs.sum();
        LOG.info(String.format(
            "[GSM_COMP_SHUFFLE] appTail=%s app=%s shuffle=%d batches=%d partitions=%d "
                + "rawMiB=%d compMiB=%d ratioPermille=%d compMsSum=%d compMsMax=%d "
                + "queueMsSum=%d queueMsMax=%d codecMsSum=%d codecMsMax=%d "
                + "fileWriteMsSum=%d fileWriteMsMax=%d maps=%d "
                + "wallBwKiBs=%d codecBwKiBs=%d",
            appTail(shuffle.appId), shuffle.appId, shuffle.shuffleId, shuffle.batches.get(),
            shuffle.partitions.get(), GsmUtil.toMiB(raw), GsmUtil.toMiB(comp),
            permille(comp, raw), compMsSum, shuffle.compMs.max(), shuffle.queueMs.sum(),
            shuffle.queueMs.max(), codecMsSum, shuffle.codecMs.max(), shuffle.fileWriteMs.sum(),
            shuffle.fileWriteMs.max(), shuffle.maps.size(), kibPerSec(raw, compMsSum),
            kibPerSec(raw, codecMsSum)));
    }

    /** Log {@code [GSM_WRITE_COST]} for a removed shuffle: its totals and its
     *  {@code #TOP_MAPS_REPORTED} most expensive maps by compress time. Nothing for null or a
     *  shuffle with no batches. */
    private static void logWriteCost(ShuffleWriteCost shuffle) {
        if (shuffle == null || shuffle.batches.get() == 0L) {
            return;
        }
        long raw = shuffle.rawBytes.get();
        long comp = shuffle.compBytes.get();
        StringBuilder sb = new StringBuilder(String.format(
            "[GSM_WRITE_COST] appTail=%s app=%s shuffle=%d maps=%d batches=%d partitions=%d "
                + "rawMiB=%d compMiB=%d ratioPermille=%d compMsSum=%d codecMsSum=%d "
                + "fileWriteMsSum=%d queueMsSum=%d",
            appTail(shuffle.appId), shuffle.appId, shuffle.shuffleId, shuffle.maps.size(),
            shuffle.batches.get(), shuffle.partitions.get(), GsmUtil.toMiB(raw),
            GsmUtil.toMiB(comp), permille(comp, raw), shuffle.compMs.sum(),
            shuffle.codecMs.sum(), shuffle.fileWriteMs.sum(), shuffle.queueMs.sum()));

        List<Map.Entry<Long, WriteCost>> top = new ArrayList<>(shuffle.maps.entrySet());
        top.sort(Comparator.comparingLong(
            (Map.Entry<Long, WriteCost> e) -> e.getValue().compMs.sum()).reversed());
        for (Map.Entry<Long, WriteCost> e : top.subList(0, Math.min(TOP_MAPS_REPORTED,
                top.size()))) {
            WriteCost m = e.getValue();
            sb.append(String.format(
                " map=%d:batches=%d,compMs=%d,codecMs=%d,fileWriteMs=%d,rawMiB=%d,compMiB=%d",
                e.getKey(), m.batches.get(), m.compMs.sum(), m.codecMs.sum(),
                m.fileWriteMs.sum(), GsmUtil.toMiB(m.rawBytes.get()),
                GsmUtil.toMiB(m.compBytes.get())));
        }
        LOG.info(sb.toString());
    }

    // ---- Helpers ----

    private static String key(String appId, int shuffleId) {
        return appPrefix(appId) + shuffleId;
    }

    /** The prefix of every key of {@code appId}. */
    private static String appPrefix(String appId) {
        return appId + "/";
    }

    /** The part of {@code appId} after its last '_' (the application number of a YARN app id),
     *  or the whole id if it has none. */
    private static String appTail(String appId) {
        int idx = appId.lastIndexOf('_');
        return idx >= 0 && idx + 1 < appId.length() ? appId.substring(idx + 1) : appId;
    }

    /** {@code part / whole} in thousandths, 0 when {@code whole} is 0. */
    private static long permille(long part, long whole) {
        return whole == 0L ? 0L : part * 1000L / whole;
    }

    /** {@code bytes} over {@code ms} in KiB/s, 0 when {@code ms} is 0. */
    private static long kibPerSec(long bytes, long ms) {
        return ms == 0L ? 0L : (bytes >> 10) * 1000L / ms;
    }

    // ---- Accumulators ----

    /** Write cost summed over the batches of one map, or of one shuffle. Negative values are
     *  counted as 0. */
    private static class WriteCost {
        final AtomicLong batches = new AtomicLong();
        final AtomicLong rawBytes = new AtomicLong();
        final AtomicLong compBytes = new AtomicLong();
        final GsmStat compMs = new GsmStat();
        final GsmStat codecMs = new GsmStat();
        final GsmStat fileWriteMs = new GsmStat();

        void add(long raw, long comp, long compMsValue, long codecMsValue, long fileWriteMsValue) {
            batches.incrementAndGet();
            rawBytes.addAndGet(Math.max(0L, raw));
            compBytes.addAndGet(Math.max(0L, comp));
            compMs.record(compMsValue);
            codecMs.record(codecMsValue);
            fileWriteMs.record(fileWriteMsValue);
        }
    }

    /** One shuffle's write cost, with its per-map breakdown and progress-log state. */
    private static final class ShuffleWriteCost extends WriteCost {
        final String appId;
        final int shuffleId;

        /** Partitions across all batches, including empty ones (no codec call). */
        final AtomicLong partitions = new AtomicLong();

        /** Compressor-queue wait per batch. Tracked per shuffle only. */
        final GsmStat queueMs = new GsmStat();

        /** When the last {@code [GSM_COMP_SHUFFLE]} line was logged, 0 before the first. */
        final AtomicLong lastLogNs = new AtomicLong();

        /** Per-map cost, at most {@code #MAX_TRACKED_MAPS} maps. */
        final ConcurrentHashMap<Long, WriteCost> maps = new ConcurrentHashMap<>();

        ShuffleWriteCost(String appId, int shuffleId) {
            this.appId = appId;
            this.shuffleId = shuffleId;
        }
    }
}
