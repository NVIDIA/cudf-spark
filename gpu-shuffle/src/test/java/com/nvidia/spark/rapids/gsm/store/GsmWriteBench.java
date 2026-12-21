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
import com.nvidia.spark.rapids.gsm.GsmConf;
import com.nvidia.spark.rapids.gsm.codec.GsmCodec;
import com.nvidia.spark.rapids.gsm.codec.GsmCompressor;
import com.nvidia.spark.rapids.gsm.metrics.GsmCompressionStats;
import com.nvidia.spark.rapids.gsm.metrics.GsmMetrics;
import com.nvidia.spark.rapids.gsm.metrics.GsmNvtx;
import com.nvidia.spark.rapids.gsm.metrics.GsmThroughputMetrics;

import ai.rapids.cudf.Cuda;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.PinnedMemoryPool;
import com.codahale.metrics.Metered;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.LongSupplier;
import java.util.stream.Stream;

/**
 * GSM write-path benchmark: the store alone, no Spark task and no network. One JVM builds the
 * store and its parts and writes synthetic maps through the ingest steps:
 * {@code beginBatch} (which borrows the slab), a device-to-host copy into the slab,
 * {@code commit}. Each map is its own shuffle.
 *
 * <p>A map is {@code batches} batches, each one slab holding all {@code parts} partitions, as
 * the plugin's batches do. The map's bytes are split evenly over its batches: a partition is
 * {@code partKB} per map, so {@code partKB / batches} per batch, and the map size does not
 * depend on {@code batches}. With
 * {@code seal=final} the last batch carries {@code isFinalBatch}, so the store learns the batch
 * count at its begin. With {@code seal=sealMap} no batch carries it and the bench calls
 * {@code sealMap} after the last submit, as the plugin's writer does when the upstream operator
 * does not tag a final batch.
 *
 * <p>Each writer thread owns one device buffer of synthetic bytes (every 4 KiB: {@code zeroFrac}
 * zero bytes, then random bytes) and copies it into every slab it borrows on its own CUDA stream.
 *
 * <p>With {@code corpus=<file>} the device buffers hold the bytes of any file instead: writer w's
 * buffer is the batch-sized slice starting at byte {@code w * batchBytes} of the file, wrapping
 * at its end. Each partition is one codec call, so {@code partKB} sets the size of the
 * independently compressed blocks.
 *
 * <p>{@code zeroFrac} sets the compression ratio. The zeros compress to almost nothing and the
 * random bytes not at all, so compressed/raw is about {@code 1 - zeroFrac}. Such data is not
 * representative of real bytes for codec speed: lz4 compresses zeros and incompressible bytes
 * faster than text or columnar data. Use {@code corpus} to measure the codec.
 *
 * <p>With {@code removeAfterWrite=true} (default) a map is removed once it seals, with
 * {@code removeShuffle}. The store unlinks its .cdata files after their last drain and fsync, so
 * every byte reaches the device. Device bytes come from /proc/diskstats for the devices under
 * {@code dirs}. After the writes the bench calls {@code removeApp}, which removes the maps still
 * registered: all of them with {@code removeAfterWrite=false}, none otherwise.
 *
 * <p>Arguments, key=value ({@code seconds} or {@code maps} is required):
 * <pre>
 * key               default                meaning
 * ----------------  ---------------------  ---------------------------------------------------
 * seconds           -                      start maps until this many seconds have passed
 * maps              -                      write this many maps
 * batches           1                      batches per map
 * seal              final                  final: the last batch carries isFinalBatch.
 *                                          sealMap: no batch does, sealMap follows the last
 * parts             200                    partitions (every batch has all of them)
 * partKB            1024                   KiB per partition per map, split evenly over the
 *                                          batches
 * ingestThreads     8                      writer threads, one device buffer and stream each
 * zeroFrac          0.333                  fraction of each 4 KiB that is zero bytes
 * corpus            -                      file whose bytes fill the buffers instead
 * dirs              /tmp/gsm_write_bench   comma list of dirs for .cdata files
 * subDirs           64                     sub-dirs per dir, as spark.diskStore.subDirectories
 * removeAfterWrite  true                   remove each map once it seals
 * disk              true                   false sets spark.cudf.gsm.diskSink.disabled=true
 * nvtx              false                  NVTX ranges for nsys (bench and store)
 * conf.KEY          -                      GSM conf KEY, e.g.
 *                                          conf.spark.cudf.gsm.diskSink.directIO=true
 * </pre>
 *
 * <p>Example: build the module, then write lz4 maps for 30 seconds to two dirs with direct I/O, 
 * 4 batches per map, sealed with {@code sealMap}, on GPU 0:
 * <pre>
 * mvn -pl gpu-shuffle -Dbuildver=357 -DskipTests package
 * CUDA_VISIBLE_DEVICES=0 gpu-shuffle/bench/run-write-bench.sh seconds=30 batches=4 seal=sealMap \
 *   dirs=/nvme0/tmp/gsm,/nvme1/tmp/gsm \
 *   conf.spark.cudf.gsm.compress.algo=lz4 \
 *   conf.spark.cudf.gsm.diskSink.directIO=true
 * </pre>
 * The results print at the end as {@code [BENCH] RESULT} lines: maps written, raw and compressed
 * GB, and GB/s for seal, drain, on disk and device writes.
 *
 * <p>{@code subDirs} is a bench-only parameter. The bench registers its dirs itself, the way an
 * executor does, so it supplies the sub-directory count. In a deployment GSM gets the count from
 * the executor's registration, or asks the executor's DiskBlockManager, and has no setting for
 * it.
 */
public final class GsmWriteBench {
    private GsmWriteBench() {}

    /** A fake app id: the bench registers its dirs under it and removes it with
     *  {@code removeApp} once every map is written. */
    private static final String APP = "gsmwritebench";

    private static final String EXEC_ID = "bench";
    /** mapId 0 in every shuffle: with mapId = shuffleId the names shuffle_N_N_b0 all hash odd
     *  and Spark's dir choice used only the odd dirs of 8. */
    private static final long MAP_ID = 0L;
    private static final String CUDF_NVTX_PROP = "ai.rapids.cudf.nvtx.enabled";

    public static void main(String[] argv) {
        int exitCode = 0;
        try {
            Settings settings = Settings.parse(argv);
            Harness harness = Harness.start(settings);
            harness.run();
            harness.printResults();
            harness.close();
        } catch (Throwable t) {
            exitCode = 1;
            log("RESULT FAILED: " + t);
            t.printStackTrace(System.out);
        }
        System.exit(exitCode);
    }

    /** Command-line arguments (see the class comment) and the GSM confs they give. */
    private static final class Settings {
        int maps;
        long seconds;
        int batches;

        /** Seal with {@code sealMap} after the last batch, instead of tagging it final. */
        boolean sealWithSealMap;

        int parts;
        long partBytes;

        /** Bytes of one partition in one batch: partBytes / batches. */
        long partBatchBytes;

        /** Bytes of one batch, the size of each writer's device buffer. */
        long batchBytes;

        long mapBytes;
        int writerCount;
        double zeroFrac;

        /** File whose bytes fill the device buffers instead of synthetic bytes, or null. */
        String corpus;
        String[] dirs;

        /** Bench only: sub-dirs per dir passed to registerExecutorDirs (see the class comment). */
        int subDirs;

        boolean removeAfterWrite;
        boolean nvtx;
        final Map<String, String> confs = new HashMap<>();

        static Settings parse(String[] argv) {
            Map<String, String> args = new HashMap<>();
            for (String arg : argv) {
                int eq = arg.indexOf('=');
                if (eq > 0) args.put(arg.substring(0, eq), arg.substring(eq + 1));
            }
            Settings s = new Settings();
            s.maps = Integer.parseInt(args.getOrDefault("maps", "0"));
            s.seconds = Long.parseLong(args.getOrDefault("seconds", "0"));
            if (s.maps <= 0 && s.seconds <= 0) {
                throw new IllegalArgumentException("set maps= or seconds=");
            }
            s.batches = Integer.parseInt(args.getOrDefault("batches", "1"));
            if (s.batches <= 0) {
                throw new IllegalArgumentException("batches must be > 0: " + s.batches);
            }
            String seal = args.getOrDefault("seal", "final");
            if (!seal.equals("final") && !seal.equals("sealMap")) {
                throw new IllegalArgumentException("seal must be final or sealMap: " + seal);
            }
            s.sealWithSealMap = seal.equals("sealMap");
            s.parts = Integer.parseInt(args.getOrDefault("parts", "200"));
            s.partBytes = Long.parseLong(args.getOrDefault("partKB", "1024")) << 10;
            if (s.partBytes % s.batches != 0) {
                throw new IllegalArgumentException(String.format(
                    "partKB=%d does not split evenly over batches=%d", s.partBytes >> 10,
                    s.batches));
            }
            s.partBatchBytes = s.partBytes / s.batches;
            s.batchBytes = s.partBatchBytes * s.parts;
            s.mapBytes = s.partBytes * s.parts;
            s.writerCount = Integer.parseInt(args.getOrDefault("ingestThreads", "8"));
            s.zeroFrac = Double.parseDouble(args.getOrDefault("zeroFrac", "0.333"));
            s.corpus = args.get("corpus");
            s.dirs = args.getOrDefault("dirs", "/tmp/gsm_write_bench").split(",");
            s.subDirs = Integer.parseInt(args.getOrDefault("subDirs", "64"));
            s.removeAfterWrite =
                Boolean.parseBoolean(args.getOrDefault("removeAfterWrite", "true"));
            s.nvtx = Boolean.parseBoolean(args.getOrDefault("nvtx", "false"));
            args.forEach((key, value) -> {
                if (key.startsWith("conf.")) s.confs.put(key.substring(5), value);
            });
            if (s.nvtx) s.confs.putIfAbsent("spark.cudf.gsm.nvtx.enabled", "true");
            if (args.containsKey("disk")) {
                s.confs.putIfAbsent("spark.cudf.gsm.diskSink.disabled",
                    Boolean.toString(!Boolean.parseBoolean(args.get("disk"))));
            }
            return s;
        }
    }

    /**
     * The GSM service plus what the bench needs around it: the writers' device buffers, the
     * memory sampler, and the counters and timings the results come from.
     */
    private static final class Harness {
        private final Settings settings;
        private final GsmConf conf;
        private final GsmMapOutputStore store;

        // The store's parts. The bench owns them: it starts the compressor and closes them all.
        private final CompressedBlockCache blockCache;
        private final GsmDiskSink diskSink;
        private final GsmPartitionGroupedCompressor groupedCompressor;
        private final IngestBudget staging;
        private final GsmNvtx nvtx;
        private final DeviceMemoryBuffer[] deviceData;
        private final List<String> devices;

        // Counters the writers and the seal callbacks update.
        private final AtomicInteger nextMap = new AtomicInteger();
        private final AtomicLong submittedMaps = new AtomicLong();
        private final AtomicLong sealedMaps = new AtomicLong();
        private final AtomicLong removedMaps = new AtomicLong();

        /** removeShuffle calls that did not remove exactly the bench's one map. */
        private final AtomicLong removeMismatches = new AtomicLong();
        private final AtomicLong failedMaps = new AtomicLong();
        /** Summed per sealed map: counts with the disk sink disabled too. */
        private final AtomicLong compressedBytes = new AtomicLong();
        private final AtomicLong copyNs = new AtomicLong();

        /** Bytes copied device to host, summed over batches. */
        private final AtomicLong copiedBytes = new AtomicLong();
        private final AtomicLong borrowNs = new AtomicLong();
        private final AtomicReference<Throwable> writeError = new AtomicReference<>();

        private static final String[] PEAK_NAMES =
            {"ingestStaging", "compressedPool", "pendingDrain", "rss"};
        private final long[] peaks = new long[PEAK_NAMES.length];

        // Measured by run().
        private long started;
        private double sealS;
        private double drainS;
        private double doneS;
        private long rawBytes;
        private long drainedBytes;
        private long deviceBytes;
        private long[] heldAfterRemove;

        private Harness(Settings settings) throws Exception {
            this.settings = settings;

            // cudf reads its NVTX gate once, when NvtxRange initializes: set it before any cudf
            // use.
            if (settings.nvtx) System.setProperty(CUDF_NVTX_PROP, "true");

            // The store and its parts.
            conf = new GsmConf(settings.confs);
            GsmFileManager fileManager = new GsmFileManager();

            // The bench is standalone, so it owns the pageable pool.
            blockCache = new CompressedBlockCache(conf, true);
            GsmNvtx storeNvtx = new GsmNvtx(conf.nvtxEnabled());
            diskSink = new GsmDiskSink(conf.diskSinkThreads(), storeNvtx,
                conf.diskFutureAtime(), conf.diskSinkPerFileQueue(), conf.diskSinkDirectIO(),
                conf.diskSinkDirectIOZeroCopy());
            GsmCompressor compressor =
                new GsmCompressor(GsmCodec.fromConf(conf), conf.ipcCompressFrameBytes());
            GsmCompressionStats compressionStats = new GsmCompressionStats(conf.compressLogMs());
            groupedCompressor = new GsmPartitionGroupedCompressor(blockCache, compressor, conf);
            staging = new IngestBudget(conf.ingestBudgetBytes());
            store = new GsmMapOutputStore(fileManager, blockCache, groupedCompressor, diskSink,
                staging, compressionStats, conf);
            if (!PinnedMemoryPool.isInitialized()) {
                PinnedMemoryPool.initialize(conf.pinnedPoolSize());
            }
            for (String dir : settings.dirs) new File(dir).mkdirs();
            fileManager.registerExecutorDirs(APP, EXEC_ID, settings.dirs, settings.subDirs);
            log(String.format("store: codec=%s compressThreads=%d drainThreads=%d "
                    + "pinnedPool=%d MiB ingestBudget=%d MiB "
                    + "compressedPool=%d MiB disk=%b dirs=%s",
                compressor, conf.codecCompressThreads(), conf.diskSinkThreads(),
                GsmUtil.toMiB(conf.pinnedPoolSize()),
                GsmUtil.toMiB(staging.budgetBytes()),
                GsmUtil.toMiB(store.getPageableCompressedPoolBytes()),
                !conf.diskSinkDisabled(), String.join(",", settings.dirs)));

            // Bench NVTX ranges follow nvtx=, the store's follow spark.cudf.gsm.nvtx.enabled.
            if (settings.nvtx && !cudfNvtxGate()) {
                throw new IllegalStateException("nvtx=true but cudf's NVTX gate is off");
            }
            nvtx = new GsmNvtx(settings.nvtx);

            // One device buffer of synthetic bytes per writer.
            deviceData = new DeviceMemoryBuffer[settings.writerCount];
            byte[] corpus = settings.corpus == null ? null
                : Files.readAllBytes(Paths.get(settings.corpus));
            try (HostMemoryBuffer host = HostMemoryBuffer.allocate(settings.batchBytes, false)) {
                int zeroBytes = (int) Math.round(4096 * settings.zeroFrac);
                for (int writer = 0; writer < deviceData.length; writer++) {
                    if (corpus != null) {
                        fillFromCorpus(host, settings.batchBytes, corpus,
                            writer * settings.batchBytes);
                    } else {
                        SplittableRandom random = new SplittableRandom(7919L * (writer + 1));
                        fillSynthetic(host, settings.batchBytes, zeroBytes, random);
                    }
                    deviceData[writer] = DeviceMemoryBuffer.allocate(settings.batchBytes);
                    deviceData[writer].copyFromHostBuffer(host);
                }
            }
            devices = devicesOf(settings.dirs);
        }

        /** Start the GSM service and fill the writers' device buffers. */
        static Harness start(Settings settings) throws Exception {
            return new Harness(settings);
        }

        /** Write maps until {@code maps} are written or {@code seconds} pass, then wait until
         *  every map is sealed, drained and (with removeAfterWrite) on the device. */
        void run() throws Exception {
            log(String.format("write %s batches=%d seal=%s parts=%d partKB=%d (%.2f GB per map) "
                    + "ingestThreads=%d zeroFrac=%.3f corpus=%s removeAfterWrite=%b devices=%s",
                settings.seconds > 0 ? "for " + settings.seconds + " s" : settings.maps + " maps",
                settings.batches, settings.sealWithSealMap ? "sealMap" : "final",
                settings.parts, settings.partBytes >> 10, gb(settings.mapBytes),
                settings.writerCount, settings.zeroFrac, settings.corpus, settings.removeAfterWrite,
                devices));
            final long deviceStart = deviceBytesWritten(devices);
            final long rawStart = meterCount("compressRawBytes");
            final long drainStart = meterCount("drainCompBytes");
            ScheduledExecutorService sampler = startSampler(rawStart, drainStart, deviceStart);
            ExecutorService remover = Executors.newSingleThreadExecutor();

            final long startNs = System.nanoTime();
            Thread[] writers = startWriters(startNs, remover);
            for (Thread writer : writers) writer.join();
            if (writeError.get() != null) {
                throw new IllegalStateException("write failed", writeError.get());
            }
            started = submittedMaps.get();
            while (sealedMaps.get() < started) Thread.sleep(10);
            sealS = (System.nanoTime() - startNs) / 1e9;

            // Every group queues its drain before its map seals.
            while (GsmMetrics.pendingDrainBytes() > 0) Thread.sleep(10);
            drainS = (System.nanoTime() - startNs) / 1e9;

            // Files are fsynced before the store unlinks them: no .cdata left means on the device.
            if (settings.removeAfterWrite) {
                while (removedMaps.get() < started || countCdata(settings.dirs) > 0) {
                    Thread.sleep(10);
                }
            }
            doneS = (System.nanoTime() - startNs) / 1e9;
            deviceBytes = deviceBytesWritten(devices) - deviceStart;
            sampler.shutdown();
            sampler.awaitTermination(10, TimeUnit.SECONDS);
            for (DeviceMemoryBuffer buffer : deviceData) buffer.close();
            rawBytes = meterCount("compressRawBytes") - rawStart;
            drainedBytes = meterCount("drainCompBytes") - drainStart;

            // Remove the app, which removes every map still registered (all of them unless
            // removeAfterWrite already removed each one with removeShuffle). What the budgets
            // still hold is what removal did not return.
            remover.submit(() -> { }).get();
            long expected = started - removedMaps.get();
            int removedByApp = store.removeApp(APP);
            if (removeMismatches.get() > 0 || removedByApp != expected) {
                throw new IllegalStateException(String.format(
                    "map removal mismatch: removeShuffle mismatches=%d, removeApp removed %d "
                        + "map outputs, expected %d", removeMismatches.get(), removedByApp,
                    expected));
            }
            heldAfterRemove = new long[] {staging.usedBytes(),
                store.getPageableCompressedLiveBytes()};
        }

        /** Shut down in dependency order: stop compression, finish the drains, release the
         *  store's blocks, then close the block cache, which shuts the pageable pool. */
        void close() {
            groupedCompressor.close();
            diskSink.close();
            store.close();
            blockCache.close();
        }

        void printResults() {
            long compressed = compressedBytes.get();
            if (failedMaps.get() > 0) {
                log(String.format("RESULT failed maps=%d of %d", failedMaps.get(), started));
            }
            log(String.format("RESULT maps=%d raw=%.2f GB compressed=%.2f GB ratio=%.3f",
                started, gb(rawBytes), gb(compressed),
                compressed > 0 ? (double) rawBytes / compressed : 0.0));
            log(String.format("RESULT seal (all maps compressed): %.2f s, %.2f GB/s raw",
                sealS, gb(rawBytes) / sealS));
            if (conf.diskSinkDisabled()) {
                log("RESULT disk sink disabled: blocks stayed in the compressed-memory pool");
            } else {
                log(String.format("RESULT drain (all blocks written to the page cache): %.2f s, "
                        + "%.2f GB/s raw, %.2f GB/s compressed (%.2f GB drained)", drainS,
                    gb(rawBytes) / drainS, gb(drainedBytes) / drainS, gb(drainedBytes)));
                if (settings.removeAfterWrite) {
                    log(String.format("RESULT on disk (fsynced and removed): %.2f s, %.2f GB/s "
                        + "raw, %.2f GB/s compressed", doneS, gb(rawBytes) / doneS,
                        gb(compressed) / doneS));
                }
            }
            log(String.format("RESULT device writes (/proc/diskstats %s): %.2f GB in %.2f s, "
                    + "%.2f GB/s; %.3f x the compressed bytes", devices, gb(deviceBytes), doneS,
                gb(deviceBytes) / doneS, compressed > 0 ? (double) deviceBytes / compressed : 0.0));
            int writers = settings.writerCount;
            log(String.format("RESULT beginBatch (ingest budget): %.2f s per ingest thread, "
                    + "%.1f ms per batch", borrowNs.get() / 1e9 / writers,
                started > 0 ? GsmUtil.nanosToMillisDouble(borrowNs.get())
                    / (started * settings.batches) : 0.0));
            double copyS = copyNs.get() / 1e9 / writers;
            log(String.format("RESULT d2h (device to pinned slab): %.2f s per ingest thread, "
                    + "%.2f GB/s per thread", copyS,
                copyS > 0 ? gb(copiedBytes.get()) / writers / copyS : 0.0));
            for (int i = 0; i < peaks.length; i++) {
                log(String.format("RESULT peak %s=%d MiB", PEAK_NAMES[i], peaks[i] >> 20));
            }
            log(String.format("RESULT after removing all maps: staging=%d MiB "
                    + "compressedPool=%d MiB", heldAfterRemove[0] >> 20,
                heldAfterRemove[1] >> 20));
            if (failedMaps.get() > 0) {
                throw new IllegalStateException(failedMaps.get() + " map outputs failed");
            }
        }

        /** Every 100 ms record the memory peaks, and every second log progress. */
        private ScheduledExecutorService startSampler(long rawStart, long drainStart,
                                                      long deviceStart) {
            final LongSupplier[] sources = {staging::usedBytes,
                store::getPageableCompressedLiveBytes, GsmMetrics::pendingDrainBytes,
                GsmWriteBench::rssBytes};
            final long[] last = {System.nanoTime(), rawStart, drainStart, deviceStart};
            final int[] ticks = {0};
            ScheduledExecutorService sampler = Executors.newSingleThreadScheduledExecutor();
            sampler.scheduleAtFixedRate(() -> {
                long[] now = new long[peaks.length];
                for (int i = 0; i < peaks.length; i++) {
                    now[i] = sources[i].getAsLong();
                    peaks[i] = Math.max(peaks[i], now[i]);
                }
                if (++ticks[0] % 10 != 0) return;
                long nowNs = System.nanoTime();
                long raw = meterCount("compressRawBytes");
                long drained = meterCount("drainCompBytes");
                long device = deviceBytesWritten(devices);
                double elapsed = (nowNs - last[0]) / 1e9;
                log(String.format("progress maps sealed=%d removed=%d | compress %.2f GB/s raw, "
                        + "drain %.2f GB/s, device write %.2f GB/s | staging=%d MiB "
                        + "compressedPool=%d MiB pendingDrain=%d MiB rss=%d MiB",
                    sealedMaps.get(), removedMaps.get(), gb(raw - last[1]) / elapsed,
                    gb(drained - last[2]) / elapsed, gb(device - last[3]) / elapsed,
                    now[0] >> 20, now[1] >> 20, now[2] >> 20, now[3] >> 20));
                last[0] = nowNs;
                last[1] = raw;
                last[2] = drained;
                last[3] = device;
            }, 0, 100, TimeUnit.MILLISECONDS);
            return sampler;
        }

        /** One writer thread per device buffer. Each takes the next map id and writes it until
         *  {@code maps} are taken, {@code seconds} pass, or a write fails. */
        private Thread[] startWriters(long startNs, ExecutorService remover) {
            final long deadlineNs = settings.seconds > 0
                ? startNs + TimeUnit.SECONDS.toNanos(settings.seconds) : Long.MAX_VALUE;
            final long[] offsets = new long[settings.parts + 1];
            for (int p = 0; p <= settings.parts; p++) offsets[p] = p * settings.partBatchBytes;
            Thread[] writers = new Thread[deviceData.length];
            for (int writer = 0; writer < writers.length; writer++) {
                final DeviceMemoryBuffer source = deviceData[writer];
                writers[writer] = new Thread(() -> {
                    try (Cuda.Stream stream = new Cuda.Stream(true)) {
                        while (writeError.get() == null && System.nanoTime() < deadlineNs) {
                            int shuffleId = nextMap.getAndIncrement();
                            if (settings.maps > 0 && shuffleId >= settings.maps) break;
                            writeMap(shuffleId, source, stream, offsets, remover);
                        }
                    }
                }, "bench-writer-" + writer);
                writers[writer].start();
            }
            return writers;
        }

        /** Write one map as ingest does, batch by batch: beginBatch, the device-to-host copy
         *  into the slab, commit. With seal=sealMap, sealMap follows the last batch. The
         *  store paces the writers: beginBatch blocks while the
         *  ingest budget is full, compression while the compressed pool is. A failure is
         *  recorded in writeError. */
        private void writeMap(int shuffleId, DeviceMemoryBuffer source, Cuda.Stream stream,
                              long[] offsets, ExecutorService remover) {
            MapOutputBatchWrite write = null;
            nvtx.push("GSM:Bench:map", () -> "map=" + shuffleId);
            try {
                for (int b = 0; b < settings.batches; b++) {
                    boolean isFinal = !settings.sealWithSealMap && b == settings.batches - 1;
                    nvtx.push("GSM:Bench:beginBatch");
                    long borrowStart = System.nanoTime();
                    write = store.beginBatch(APP, EXEC_ID, shuffleId, MAP_ID, b, isFinal,
                        settings.parts, offsets, null);
                    HostMemoryBuffer slab = write.slab();
                    borrowNs.addAndGet(System.nanoTime() - borrowStart);
                    nvtx.pop();

                    long copyStart = System.nanoTime();
                    nvtx.push("GSM:Bench:d2h");
                    slab.copyFromDeviceBuffer(source, stream);
                    nvtx.pop();
                    copyNs.addAndGet(System.nanoTime() - copyStart);
                    copiedBytes.addAndGet(settings.batchBytes);

                    nvtx.push("GSM:Bench:commit");
                    MapOutputBatchWrite committing = write;
                    write = null;
                    committing.commit();
                    nvtx.pop();
                }
                if (settings.sealWithSealMap) {
                    store.sealMap(APP, EXEC_ID, shuffleId, MAP_ID, settings.batches,
                        settings.parts);
                }

                MapOutput state = store.lookup(APP, shuffleId, MAP_ID);
                if (state == null) throw new IllegalStateException("no state for " + shuffleId);
                state.onOutputDone(() -> onSealed(state, shuffleId, remover));
                submittedMaps.incrementAndGet();
            } catch (Throwable t) {
                if (write != null) write.abort(t);
                writeError.compareAndSet(null, t);
                log("write map " + shuffleId + " FAILED: " + t);
            } finally {
                nvtx.pop();
            }
        }

        /** A map's output sealed (or failed): count it and, with removeAfterWrite or on failure,
         *  remove it. A failed output is removed as Spark cleans up a failed attempt, so its
         *  compressed slots return to the pool. */
        private void onSealed(MapOutput state, int shuffleId, ExecutorService remover) {
            boolean failed = state.isOutputFailed();
            if (failed) {
                failedMaps.incrementAndGet();
                log("map " + shuffleId + " output FAILED");
            } else {
                compressedBytes.addAndGet(Math.max(0L, state.compressedBytes()));
            }
            sealedMaps.incrementAndGet();
            if (settings.removeAfterWrite || failed) {
                remover.execute(() -> {

                    // Each shuffle holds one map, so removeShuffle removes exactly one.
                    int removed = store.removeShuffle(APP, shuffleId);
                    if (removed != 1) {
                        removeMismatches.incrementAndGet();
                        log(String.format("removeShuffle shuffle=%d removed %d map outputs, "
                            + "expected 1", shuffleId, removed));
                    }
                    removedMaps.incrementAndGet();
                });
            }
        }
    }

    private static void log(String message) {
        System.out.printf("%.3f [BENCH] %s%n", System.currentTimeMillis() / 1e3, message);
        System.out.flush();
    }

    private static double gb(long bytes) {
        return bytes / 1e9;
    }

    private static long meterCount(String name) {
        Object metric = GsmThroughputMetrics.registry().getMetrics().get(name);
        return metric instanceof Metered ? ((Metered) metric).getCount() : 0L;
    }

    /** cudf's NVTX gate as NvtxRange read it at class init. */
    private static boolean cudfNvtxGate() throws Exception {
        java.lang.reflect.Field enabled =
            Class.forName("ai.rapids.cudf.NvtxRange").getDeclaredField("isEnabled");
        enabled.setAccessible(true);
        return enabled.getBoolean(null);
    }

    /** Fill [0, len) with {@code corpus} from byte {@code start}, wrapping at its end. */
    private static void fillFromCorpus(HostMemoryBuffer buffer, long len, byte[] corpus,
                                       long start) {
        int pos = (int) (start % corpus.length);
        for (long offset = 0; offset < len; ) {
            int n = (int) Math.min(len - offset, corpus.length - pos);
            buffer.setBytes(offset, corpus, pos, n);
            offset += n;
            pos = (pos + n) % corpus.length;
        }
    }

    /** Fill [0, len) with 4 KiB segments: zeroBytes zeros, then random bytes. */
    private static void fillSynthetic(HostMemoryBuffer buffer, long len, int zeroBytes,
                                      SplittableRandom random) {
        final int segment = 4096;
        byte[] chunk = new byte[4 << 20];
        byte[] randomBytes = new byte[segment];
        for (long offset = 0; offset < len; offset += chunk.length) {
            int chunkLen = (int) Math.min(chunk.length, len - offset);
            for (int pos = 0; pos < chunkLen; pos += segment) {
                int segmentLen = Math.min(segment, chunkLen - pos);
                int zeros = Math.min(zeroBytes, segmentLen);
                Arrays.fill(chunk, pos, pos + zeros, (byte) 0);
                for (int i = 0; i < segment; i += 8) {
                    long value = random.nextLong();
                    for (int b = 0; b < 8; b++) randomBytes[i + b] = (byte) (value >>> (8 * b));
                }
                System.arraycopy(randomBytes, 0, chunk, pos + zeros, segmentLen - zeros);
            }
            buffer.setBytes(offset, chunk, 0, chunkLen);
        }
    }

    /** Resident set size of this process, from /proc/self/status (0 if unavailable). */
    private static long rssBytes() {
        try {
            for (String line : Files.readAllLines(Paths.get("/proc/self/status"))) {
                if (line.startsWith("VmRSS:")) {
                    return Long.parseLong(line.replaceAll("[^0-9]", "")) << 10;
                }
            }
        } catch (Exception ignored) {
        }
        return 0L;
    }

    /** Block devices (as named in /proc/diskstats) holding {@code dirs}. */
    private static List<String> devicesOf(String[] dirs) throws java.io.IOException {
        List<String> devices = new ArrayList<>();
        for (String dir : dirs) {
            String device = Files.getFileStore(Paths.get(dir)).name();
            if (device.startsWith("/dev/")) {
                device = Paths.get(device).toRealPath().getFileName().toString();
            }
            if (!devices.contains(device)) devices.add(device);
        }
        return devices;
    }

    /** Bytes written to {@code devices} since boot: /proc/diskstats sectors written x 512. */
    private static long deviceBytesWritten(List<String> devices) {
        long total = 0L;
        try {
            for (String line : Files.readAllLines(Paths.get("/proc/diskstats"))) {
                String[] fields = line.trim().split("\\s+");
                if (fields.length > 9 && devices.contains(fields[2])) {
                    total += Long.parseLong(fields[9]) * 512L;
                }
            }
        } catch (Exception ignored) {
        }
        return total;
    }

    private static long countCdata(String[] dirs) throws java.io.IOException {
        long count = 0;
        for (String dir : dirs) {
            try (Stream<Path> files = Files.walk(Paths.get(dir))) {
                count += files.filter(file -> file.toString().endsWith(".cdata")).count();
            }
        }
        return count;
    }
}
