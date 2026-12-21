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

import java.util.function.IntSupplier;
import java.util.function.LongSupplier;

/**
 * Writers for the GSM store's counters in {@link GsmThroughputMetrics}, and registration of the
 * ingest budget gauges.
 */
public final class GsmGauges {

    private GsmGauges() {}

    /** Register the ingest budget's gauges: MiB held, the cap in MiB and the blocked
     *  borrowers. */
    public static void setIpcBudgetGauges(LongSupplier usedMB, LongSupplier totalMB,
                                          IntSupplier waiters) {
        GsmThroughputMetrics.registerGauge("ipcBudgetUsedMB", usedMB);
        GsmThroughputMetrics.registerGauge("ipcBudgetTotalMB", totalMB);
        GsmThroughputMetrics.registerGauge("ipcBudgetWaiters", waiters::getAsInt);
    }

    /** Raw bytes fed through the compressor. */
    public static void addCompress(long n) {
        if (n > 0) {
            GsmThroughputMetrics.COMPRESS_RAW_BYTES.mark(n);
        }
    }

    /** Raw bytes compressed by the codec call alone, and its time on the calling thread. */
    public static void addCompressCodec(long n, long codecNanos) {
        if (n > 0 && codecNanos > 0) {
            GsmThroughputMetrics.COMPRESS_CODEC.add(n, codecNanos);
        }
    }

    /** Bytes written to disk, and the time in the write calls on the calling thread. */
    public static void addDiskWrite(long n, long writeNanos) {
        if (n > 0 && writeNanos > 0) {
            GsmThroughputMetrics.DISK_WRITE.add(n, writeNanos);
        }
    }

    /** Compressed bytes the disk drain finished writing. */
    public static void addDrain(long n) {
        if (n > 0) {
            GsmThroughputMetrics.DRAIN_COMP_BYTES.mark(n);
        }
    }
}
