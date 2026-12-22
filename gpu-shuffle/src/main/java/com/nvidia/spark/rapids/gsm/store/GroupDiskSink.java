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
import com.nvidia.spark.rapids.gsm.metrics.GsmGauges;
import com.nvidia.spark.rapids.gsm.metrics.GsmLife;
import com.nvidia.spark.rapids.gsm.metrics.GsmMetrics;
import com.nvidia.spark.rapids.gsm.metrics.GsmStat;

import ai.rapids.cudf.HostMemoryBuffer;

import java.io.File;
import java.io.IOException;
import java.util.concurrent.atomic.AtomicLong;
import java.util.logging.Logger;

/**
 * The disk stage of one {@code MapOutputBatchWrite}. Each compressed group the write hands it
 * ({@code #drain}) is appended to the batch's .cdata file by {@code GsmDiskSink}. When the
 * group append is written, the write publishes the blocks to the compressed-disk tier
 * ({@code MapOutputBatchWrite#groupOnDisk}) and counts the drain done. At finalize the write
 * calls {@code #sync} to fsync the file. The write has no GroupDiskSink in memory-only mode.
 *
 * <p>The countdown of drains is the write's, because the write lives until the last drain ends.
 */
final class GroupDiskSink {

    private static final Logger LOG = Logger.getLogger(GroupDiskSink.class.getName());

    private final MapOutputBatchWrite write;

    /** The shared drain pool that appends and fsyncs. */
    private final GsmDiskSink diskSink;

    /** Set when any drain wrote to the .cdata file. The file is fsynced only then. */
    private volatile boolean wroteToDisk;

    /** The batch's .cdata file, resolved when the write commits. Resolved once, so drains and
     *  the fsync still find it after removeApp has dropped the app's executor dirs. */
    private final File cdataFile;

    // ---- Timing ----

    /** Earliest drain start and latest drain end. */
    private final AtomicLong firstDrainStartNs = new AtomicLong(Long.MAX_VALUE);
    private final AtomicLong lastDrainEndNs = new AtomicLong();

    /** Drain task time, summed. */
    private final AtomicLong fileWriteNs = new AtomicLong();

    /** Time in the disk write calls, summed (file-lock wait excluded). */
    private final AtomicLong diskWriteCallNs = new AtomicLong();

    GroupDiskSink(MapOutputBatchWrite write, GsmDiskSink diskSink, File cdataFile) {
        this.write = write;
        this.diskSink = diskSink;
        this.cdataFile = cdataFile;
    }

    // ---- Drains ----

    /** Append one group's blocks to the .cdata file. Takes the write's reference on each block,
     *  which the disk sink releases after the write. */
    void drain(HostMemoryBuffer[] blocks, int[] lens, int[] reduceIds, int[] sizeMiB, int n) {
        long totalBytes = 0L;
        for (int i = 0; i < n; i++) {
            totalBytes += lens[i];
        }
        GsmLife.event(write.lifeTag(), "DRAIN-SUBMIT", "blocks=" + n + " bytes=" + totalBytes);
        GsmMetrics.addPendingDrainBytes(totalBytes);
        diskSink.submitAppend(cdataFile, blocks, lens, n,
            new GroupDrain(reduceIds, lens, sizeMiB, n, totalBytes));
    }

    /** Fsync the .cdata file if any drain wrote to it. Returns the time it took.
     *
     *  @throws IOException if the fsync fails */
    long sync() throws IOException {
        if (!wroteToDisk) {
            return 0L;
        }
        long startNs = System.nanoTime();
        diskSink.forceIfExists(cdataFile);
        return System.nanoTime() - startNs;
    }

    /** One group's append. On success it publishes the disk tier and hands the blocks to
     *  eviction. Either way it counts the drain done on the write. The sink has already released
     *  the write's block references. */
    private final class GroupDrain implements DrainListener {
        private final int[] reduceIds;
        private final int[] lens;
        private final int[] sizeMiB;
        private final int n;
        private final long totalBytes;

        GroupDrain(int[] reduceIds, int[] lens, int[] sizeMiB, int n, long totalBytes) {
            this.reduceIds = reduceIds;
            this.lens = lens;
            this.sizeMiB = sizeMiB;
            this.n = n;
            this.totalBytes = totalBytes;
        }

        @Override
        public void onWritten(long firstOffset, long submitNs, long startNs, long endNs,
                              long writeNs) {
            try {
                write.drainStarted(submitNs, startNs);
                fileWriteNs.addAndGet(endNs - startNs);
                diskWriteCallNs.addAndGet(writeNs);
                GsmStat.updateMin(firstDrainStartNs, startNs);
                GsmStat.updateMax(lastDrainEndNs, endNs);
                wroteToDisk = true;
                write.groupOnDisk(reduceIds, lens, n, firstOffset, sizeMiB);
                GsmGauges.addDrain(totalBytes);
                GsmLife.event(write.lifeTag(), "DRAINED",
                    "blocks=" + n + " wroteMs=" + GsmUtil.nanosToMillis(endNs - startNs));
            } catch (Throwable t) {
                LOG.severe(String.format("[GSM] publishing drained blocks failed %s: %s",
                    write.describe(), t.getMessage()));
                write.fail(t);
            } finally {
                drainFinished();
            }
        }

        @Override
        public void onFailed(Throwable cause) {
            try {
                LOG.severe(String.format(
                    "[GSM] compressed-disk group append failed %s blocks=%d: %s",
                    write.describe(), n, cause.getMessage()));
                write.fail(cause);
            } finally {
                drainFinished();
            }
        }

        private void drainFinished() {
            GsmMetrics.addPendingDrainBytes(-totalBytes);
            write.drainDone();
        }
    }

    // ---- Timing ----

    /** Drain task time, summed. */
    long fileWriteNs() {
        return fileWriteNs.get();
    }

    /** Time in the disk write calls, summed. */
    long diskWriteCallNs() {
        return diskWriteCallNs.get();
    }

    /** First drain start to last drain end, 0 if nothing drained. */
    long drainSpanNs() {
        long start = firstDrainStartNs.get();
        return start == Long.MAX_VALUE ? 0L : lastDrainEndNs.get() - start;
    }
}
