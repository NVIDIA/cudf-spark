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

/**
 * The per-batch log lines of a finalized {@code MapOutputBatchWrite}, built from the totals of
 * its two stages and its {@code WriteTimeline}. The write builds one at finalize.
 */
final class BatchWriteReport {

    private final String describe;
    private final long rawBytes;
    private final long compressedBytes;
    private final boolean allOk;
    private final WriteTimeline timeline;
    private final GroupCompression compression;

    /** Disk totals: 0 when nothing was drained (the disk sink is disabled). */
    private final long fileWriteNs;
    private final long diskWriteCallNs;
    private final long drainSpanNs;

    BatchWriteReport(String describe, long rawBytes, long compressedBytes, boolean allOk,
                     WriteTimeline timeline, GroupCompression compression, GroupDiskSink sink) {
        this.describe = describe;
        this.rawBytes = rawBytes;
        this.compressedBytes = compressedBytes;
        this.allOk = allOk;
        this.timeline = timeline;
        this.compression = compression;
        this.fileWriteNs = sink == null ? 0L : sink.fileWriteNs();
        this.diskWriteCallNs = sink == null ? 0L : sink.diskWriteCallNs();
        this.drainSpanNs = sink == null ? 0L : sink.drainSpanNs();
    }

    /** Drain task time summed over the batch's drains, in ms. */
    long fileWriteMs() {
        return GsmUtil.nanosToMillis(fileWriteNs);
    }

    /** The per-batch {@code [GSM] compressed} line. */
    String summary(long compMs) {
        // Handed to the compressor to last group done. Includes the queue wait, excludes the
        // drains.
        long wallNs = compression.compressDoneNs() - compression.startNs();
        long compressKiBs = wallNs <= 0L ? 0L
            : (long) (rawBytes * 1_000_000_000.0 / wallNs / 1024.0);
        return String.format(
            "[GSM] compressed %s raw=%d compressed=%d "
                + "ratio=%.2f tasks=%d groupSize=%d "
                + "compressMs=%d queueMs=%d compressWallMs=%d compressKiBs=%d "
                + "codecMs=%d fileWriteMs=%d allocMs=%d "
                + "allOk=%b",
            describe, rawBytes, compressedBytes,
            rawBytes == 0 ? 0.0 : (double) compressedBytes / (double) rawBytes,
            compression.groupCount(), compression.groupSize(),
            compMs, GsmUtil.nanosToMillis(compression.queueNsMax()),
            GsmUtil.nanosToMillis(wallNs), compressKiBs,
            GsmUtil.nanosToMillis(compression.codecNs()), fileWriteMs(),
            GsmUtil.nanosToMillis(compression.allocNs()), allOk);
    }

    /**
     * The per-batch {@code [GSM_TPUT]} line, logged after the fsync. Each stage is bytes over
     * stage time, in GB/s.
     * <ul>
     *   <li>d2h: raw bytes over slab borrow start to commit. It includes the IngestBudget wait,
     *       the allocate and the copy.</li>
     *   <li>compress: raw bytes over first group start to last group done. It includes the
     *       compressed-buffer allocate and excludes the queue wait before the first group.</li>
     *   <li>disk: compressed bytes over first drain start to last drain end, plus the fsync.</li>
     * </ul>
     * {@code allocMsSum} is the compressed-buffer allocate time summed over compressor threads.
     * {@code drainMsSum} minus {@code writeMsSum} is the drains' file-lock wait and open time.
     * The {@code WriteTimeline} fields follow (time in each pool, codec-call sums).
     */
    String throughputLine(long fsyncNs) {
        long d2hNs = timeline.d2hNs();
        long groupStart = compression.firstGroupStartNs();
        long compressNs = groupStart == Long.MAX_VALUE ? 0L
            : compression.compressDoneNs() - groupStart;
        long diskNs = drainSpanNs + fsyncNs;
        return String.format(
            "[GSM_TPUT] %s rawBytes=%d compBytes=%d "
                + "d2hGBs=%.3f d2hMs=%.3f "
                + "compressGBs=%.3f compressMs=%.3f allocMsSum=%.3f "
                + "diskGBs=%.3f diskMs=%.3f fsyncMs=%.3f drainMsSum=%.3f writeMsSum=%.3f",
            describe, rawBytes, compressedBytes,
            GsmUtil.gbPerSec(rawBytes, d2hNs), GsmUtil.nanosToMillisDouble(d2hNs),
            GsmUtil.gbPerSec(rawBytes, compressNs), GsmUtil.nanosToMillisDouble(compressNs),
            GsmUtil.nanosToMillisDouble(compression.allocNs()),
            GsmUtil.gbPerSec(compressedBytes, diskNs), GsmUtil.nanosToMillisDouble(diskNs),
            GsmUtil.nanosToMillisDouble(fsyncNs),
            GsmUtil.nanosToMillisDouble(fileWriteNs),
            GsmUtil.nanosToMillisDouble(diskWriteCallNs))
            + timeline.fields(compression.startNs(), groupStart, compression.compressDoneNs(),
                System.nanoTime(), System.currentTimeMillis());
    }
}
