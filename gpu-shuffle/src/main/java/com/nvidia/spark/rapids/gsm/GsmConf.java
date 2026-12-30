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

package com.nvidia.spark.rapids.gsm;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.logging.Logger;

import org.apache.spark.network.util.JavaUtils;

/**
 * All GSM configuration. Each typed accessor owns its key, default and parsing. A value
 * resolves as: the conf map ({@code --conf} / yarn-site.xml), then the default. System
 * properties, env vars and aliases are not read.
 *
 * <p>A {@code spark.cudf.gsm.*} key in the conf map that no accessor reads is logged as a
 * warning at construction (a typo or a renamed key).
 */
public final class GsmConf {

    private static final Logger LOG = Logger.getLogger(GsmConf.class.getName());

    /** Namespace every GSM option lives under. */
    private static final String GSM_PREFIX = "spark.cudf.gsm.";

    /** Every GSM key an accessor reads. Filled by {@code #gsmKey}, so it is declared first. */
    private static final Set<String> KNOWN_KEYS = new HashSet<>();

    /** Register a GSM key as known and return it. */
    private static String gsmKey(String suffix) {
        String key = GSM_PREFIX + suffix;
        KNOWN_KEYS.add(key);
        return key;
    }

    // ---- Keys ----

    // Memory: pools and budgets.
    private static final String PINNED_POOL_SIZE_KEY = gsmKey("pinnedPoolSize");
    private static final String INGEST_BUDGET_BYTES_KEY = gsmKey("ingestBudgetBytes");
    private static final String PAGEABLE_POOL_BYTES_KEY = gsmKey("pageablePoolBytes");
    private static final String MAX_COMPRESSED_CACHED_MB_KEY = gsmKey("maxCompressedCachedMB");
    private static final String COMPRESSED_POOL_WAIT_TIMEOUT_MS_KEY =
        gsmKey("compressedPoolWaitTimeoutMs");

    // Compression.
    private static final String COMPRESS_ALGO_KEY = gsmKey("compress.algo");
    private static final String COMPRESS_ZSTD_LEVEL_KEY = gsmKey("compress.zstdLevel");
    private static final String COMPRESS_LZ4_BLOCK_SIZE_KEY = gsmKey("compress.lz4BlockSize");
    private static final String COMPRESS_THREADS_KEY = gsmKey("codecCompressThreads");
    private static final String COMPRESS_GROUP_SIZE_KEY = gsmKey("compress.groupSize");
    private static final String COMPRESS_LOG_MS_KEY = gsmKey("compress.logMs");
    private static final String COMPRESS_SCRATCH_RETAIN_BYTES_KEY =
        gsmKey("compress.scratchRetainBytes");
    private static final String DROP_LOCAL_AFTER_DISK_KEY = gsmKey("compress.dropLocalAfterDisk");

    // Disk sink.
    private static final String DISK_SINK_DISABLED_KEY = gsmKey("diskSink.disabled");
    private static final String DRAIN_THREADS_KEY = gsmKey("diskSinkThreads");
    private static final String DISK_SINK_PER_FILE_QUEUE_KEY = gsmKey("diskSink.perFileQueue");
    private static final String DISK_SINK_DIRECT_IO_KEY = gsmKey("diskSink.directIO");
    private static final String DISK_SINK_DIRECT_IO_ZERO_COPY_KEY =
        gsmKey("diskSink.directIOZeroCopy");
    private static final String DISK_FUTURE_ATIME_KEY = gsmKey("disk.futureAtime");

    // Diagnostics.
    private static final String NVTX_ENABLED_KEY = gsmKey("nvtx.enabled");

    private final Map<String, String> conf;

    public GsmConf(Map<String, String> conf) {
        this.conf = conf;
        for (String key : unrecognizedKeys(conf)) {
            LOG.warning(String.format(
                "[GSM_CONF] unrecognized option %s=%s -- NOT read by GSM; it will have no "
                    + "effect. Check for a typo or a renamed key.", key, conf.get(key)));
        }
    }

    // ---- Memory ----

    /** Pinned host pool size in bytes (default 2g). */
    public long pinnedPoolSize() {
        return byteConf(PINNED_POOL_SIZE_KEY, "2g");
    }

    /** Pinned bytes GSM ingest may borrow (default {@code #pinnedPoolSize()}). A larger budget
     *  admits work that preferPinned silently serves from pageable memory the pinned pool does
     *  not account for. 0 admits one ingest slab at a time, so pinnedPoolSize 0 without this key
     *  does too. */
    public long ingestBudgetBytes() {
        return byteConf(INGEST_BUDGET_BYTES_KEY, String.valueOf(pinnedPoolSize()));
    }

    /** Compressed block cache limit in MiB. The default is {@code pageablePoolBytes} in MiB when
     *  that is set, else 28000. 0 holds no compressed block in memory. A pageable pool created
     *  elsewhere must be at least this large: see
     *  {@code com.nvidia.spark.rapids.gsm.store.CompressedBlockCache}. */
    public int maxCompressedCachedMb() {
        String pageable = resolve(PAGEABLE_POOL_BYTES_KEY, null);
        String def = pageable == null ? "28000"
            : String.valueOf(GsmUtil.mibOf(byteConf(PAGEABLE_POOL_BYTES_KEY, pageable)));
        return intConf(MAX_COMPRESSED_CACHED_MB_KEY, def);
    }

    /** Deadline in ms for a compressor thread waiting on the full compressed block cache
     *  (default 300000, 0 waits without a deadline). */
    public long compressedPoolWaitTimeoutMs() {
        return longConf(COMPRESSED_POOL_WAIT_TIMEOUT_MS_KEY, "300000");
    }


    // ---- Compression ----

    /** Codec GSM compresses with: none, lz4 or zstd (default lz4). */
    public String compressAlgo() {
        return resolve(COMPRESS_ALGO_KEY, "lz4").trim().toLowerCase();
    }

    /** zstd compression level (default 1). */
    public String compressZstdLevel() {
        return resolve(COMPRESS_ZSTD_LEVEL_KEY, "1");
    }

    /** LZ4 block size in bytes (default 32k). */
    public long lz4BlockSize() {
        return byteConf(COMPRESS_LZ4_BLOCK_SIZE_KEY, "32k");
    }

    /** Compressor thread count (default half the cores, at most 16). */
    public int codecCompressThreads() {
        int halfCores = Math.max(1, Runtime.getRuntime().availableProcessors() / 2);
        return intConf(COMPRESS_THREADS_KEY, String.valueOf(Math.min(16, halfCores)));
    }

    /** Partitions per compress group. The caller gives the default, derived from the compressor
     *  thread count. */
    public int compressGroupSize(int def) {
        return intConf(COMPRESS_GROUP_SIZE_KEY, String.valueOf(def));
    }

    /** Batches whose compression takes longer than this many ms log at INFO (default 200). */
    public long compressLogMs() {
        return longConf(COMPRESS_LOG_MS_KEY, "200");
    }

    /** Partitions up to this many raw bytes compress into a scratch buffer each compressor
     *  thread keeps, sized to the codec's compressed bound for this many bytes; larger ones use a
     *  buffer freed after the copy (default 128m). */
    public long compressScratchRetainBytes() {
        return byteConf(COMPRESS_SCRATCH_RETAIN_BYTES_KEY, "128m");
    }

    /** Free a block's memory as soon as it drains to disk instead of queueing it for eviction
     *  (default false). */
    public boolean dropLocalAfterDisk() {
        return boolConf(DROP_LOCAL_AFTER_DISK_KEY, "false");
    }

    // ---- Disk sink ----

    /** Memory-only mode: skip the disk drain (default false). */
    public boolean diskSinkDisabled() {
        return boolConf(DISK_SINK_DISABLED_KEY, "false");
    }

    /** Drain thread count (default 128). Without perFileQueue, the drains of one .cdata file wait
     *  on its write lock and hold their threads, so other files' drains need threads to spare. */
    public int diskSinkThreads() {
        return intConf(DRAIN_THREADS_KEY, "128");
    }

    /** Queue drains per .cdata file, at most one running per file (default false: one FIFO
     *  queue, and drains of one file wait on its write lock). See GsmDiskSink. */
    public boolean diskSinkPerFileQueue() {
        return boolConf(DISK_SINK_PER_FILE_QUEUE_KEY, "false");
    }

    /** Write .cdata files with O_DIRECT through an aligned staging copy (default false: buffered
     *  writes through the page cache). Needs JDK 10+, and is ignored with a warning otherwise. */
    public boolean diskSinkDirectIO() {
        return boolConf(DISK_SINK_DIRECT_IO_KEY, "false");
    }

    /** With {@code #diskSinkDirectIO}, write each block straight from its pool buffer instead of
     *  through the staging copy (default false). Blocks are then allocated 4096-aligned and
     *  4096-padded, and each starts at a 4096-aligned file offset. */
    public boolean diskSinkDirectIOZeroCopy() {
        return boolConf(DISK_SINK_DIRECT_IO_ZERO_COPY_KEY, "false");
    }

    /** Set each .cdata file's atime one hour ahead when the drain opens it, so a relatime mount
     *  never updates atime when the file is served (default false). That update needs an ext4
     *  journal handle, and it blocked serve event loops in do_get_write_access for 250-350 ms
     *  while map output was being flushed. */
    public boolean diskFutureAtime() {
        return boolConf(DISK_FUTURE_ATIME_KEY, "false");
    }

    // ---- Diagnostics ----

    /** NVTX ranges (default true). */
    public boolean nvtxEnabled() {
        return boolConf(NVTX_ENABLED_KEY, "true");
    }

    // ---- Resolution ----

    /** Keys under the GSM namespace that no accessor reads. Package-private for tests. */
    static List<String> unrecognizedKeys(Map<String, String> conf) {
        List<String> unknown = new ArrayList<>();
        if (conf != null) {
            for (String key : conf.keySet()) {
                if (key != null && key.startsWith(GSM_PREFIX) && !KNOWN_KEYS.contains(key)) {
                    unknown.add(key);
                }
            }
        }
        Collections.sort(unknown);
        return unknown;
    }

    /** The conf map's value, else {@code defaultValue}. */
    private String resolve(String key, String defaultValue) {
        String v = conf == null ? null : conf.get(key);
        return v == null ? defaultValue : v;
    }

    private int intConf(String key, String def) {
        String v = resolve(key, def);
        try {
            return Integer.parseInt(v.trim());
        } catch (NumberFormatException e) {
            throw invalid(key, v, "an int", e);
        }
    }

    private long longConf(String key, String def) {
        String v = resolve(key, def);
        try {
            return Long.parseLong(v.trim());
        } catch (NumberFormatException e) {
            throw invalid(key, v, "a long", e);
        }
    }

    private long byteConf(String key, String def) {
        String v = resolve(key, def);
        try {
            return JavaUtils.byteStringAsBytes(v);
        } catch (NumberFormatException e) {
            throw invalid(key, v, "a byte size such as 512k, 128m or 2g", e);
        }
    }

    private static IllegalArgumentException invalid(String key, String value, String expected,
                                                    NumberFormatException cause) {
        return new IllegalArgumentException(
            key + "=" + value + " is not " + expected, cause);
    }

    /** true or false, case-insensitive and trimmed, as {@code RapidsConf} parses booleans.
     *  Any other value throws, naming the key. */
    private boolean boolConf(String key, String def) {
        String v = resolve(key, def).trim();
        if (v.equalsIgnoreCase("true")) {
            return true;
        }
        if (v.equalsIgnoreCase("false")) {
            return false;
        }
        throw new IllegalArgumentException(key + "=" + v + " is not true or false");
    }
}
