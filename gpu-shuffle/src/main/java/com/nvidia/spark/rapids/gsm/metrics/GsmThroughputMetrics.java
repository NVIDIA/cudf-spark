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

import com.codahale.metrics.Gauge;
import com.codahale.metrics.Meter;
import com.codahale.metrics.MetricRegistry;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.LongSupplier;

/**
 * The GSM store's throughput counters, in one Dropwizard {@link MetricRegistry}. They are
 * cumulative and never reset. Writers go through {@link GsmGauges}. Every metric is registered
 * in the static initializer, so an idle store reports 0 rather than nothing.
 */
public final class GsmThroughputMetrics {

    private GsmThroughputMetrics() {}

    private static final MetricRegistry REGISTRY = new MetricRegistry();

    /** Raw bytes fed through the compressor. */
    static final Meter COMPRESS_RAW_BYTES = REGISTRY.meter("compressRawBytes");

    /** Compressed bytes the disk drain finished writing. */
    static final Meter DRAIN_COMP_BYTES = REGISTRY.meter("drainCompBytes");

    /** Codec-only bytes and nanos, per compressor thread. */
    static final PerThreadBytesNanos COMPRESS_CODEC = new PerThreadBytesNanos();

    /** Bytes written to disk and nanos in the write calls, per drain thread. */
    static final PerThreadBytesNanos DISK_WRITE = new PerThreadBytesNanos();

    static {
        REGISTRY.register("compressCodecBytes", (Gauge<Long>) COMPRESS_CODEC::totalBytes);
        REGISTRY.register("compressCodecNanos", (Gauge<Long>) COMPRESS_CODEC::totalNanos);
        REGISTRY.register("diskWriteBytes", (Gauge<Long>) DISK_WRITE::totalBytes);
        REGISTRY.register("diskWriteNanos", (Gauge<Long>) DISK_WRITE::totalNanos);
    }

    /** The registry every reader uses. */
    public static MetricRegistry registry() {
        return REGISTRY;
    }

    /** Register (or replace) a gauge backed by a supplier owned elsewhere. */
    static synchronized void registerGauge(String name, LongSupplier supplier) {
        REGISTRY.remove(name);
        REGISTRY.register(name, (Gauge<Long>) supplier::getAsLong);
    }

    /** Cumulative bytes and nanos, kept per thread so each thread's rate can be read. */
    public static final class PerThreadBytesNanos {

        private static final class Acc {
            final AtomicLong bytes = new AtomicLong();
            final AtomicLong nanos = new AtomicLong();
        }

        private final ConcurrentHashMap<Long, Acc> byThread = new ConcurrentHashMap<>();

        /** Add to the calling thread's totals. */
        public void add(long bytes, long nanos) {
            Acc a = byThread.computeIfAbsent(Thread.currentThread().getId(), k -> new Acc());
            a.bytes.addAndGet(bytes);
            a.nanos.addAndGet(nanos);
        }

        public long totalBytes() {
            long sum = 0L;
            for (Acc a : byThread.values()) {
                sum += a.bytes.get();
            }
            return sum;
        }

        public long totalNanos() {
            long sum = 0L;
            for (Acc a : byThread.values()) {
                sum += a.nanos.get();
            }
            return sum;
        }
    }
}
