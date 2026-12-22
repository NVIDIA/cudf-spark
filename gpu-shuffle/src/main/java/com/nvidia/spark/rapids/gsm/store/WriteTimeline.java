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
 * One batch's instants on the write path and its codec-call sums, appended to the per-batch
 * {@code [GSM_TPUT]} line. A log reader gets the time each raw byte is held (slab borrow start
 * -> compress-done), the ingest wait at the {@code IngestBudget}, and per-call codec sums that
 * add across batches, so the fixed per-call cost and the codec rate can be fit by least squares
 * over a whole run.
 *
 * <p>The store records the ingest instants itself: beginBatch entry ({@code #recordArrived}),
 * the slab borrow in beginBatch, and the copy end at {@code MapOutputBatchWrite#commit}, the
 * first store call after the device-to-host copy. Group and codec records come from compressor
 * threads, drain records from drain threads.
 */
public final class WriteTimeline {

    /** When beginBatch was entered. */
    private volatile long arrivedNs;

    /** Slab borrow start and end: the IngestBudget wait and the allocate. */
    private volatile long borrowStartNs;
    private volatile long borrowEndNs;

    /** commit: the device-to-host copy into the slab has finished. */
    private volatile long submitNs;

    private int groups;
    private long groupBusyNs;
    private long groupMaxNs;

    private int drains;
    private long drainQueueNs;
    private long drainQueueMaxNs;

    private long codecN;
    private long codecSumB;
    private long codecSumNs;
    private double codecSumBB;
    private double codecSumBNs;

    /** beginBatch was entered at {@code ns}. The time from here to the slab borrow (registering
     *  the batch) is reported as {@code ingestQueueMs}. */
    void recordArrived(long ns) {
        this.arrivedNs = ns;
    }

    void recordBorrow(long startNs, long endNs) {
        this.borrowStartNs = startNs;
        this.borrowEndNs = endNs;
    }

    void recordSubmit(long ns) {
        this.submitNs = ns;
    }

    /** Slab borrow start to submit: the IngestBudget wait, the allocate and the copy. 0 until
     *  the batch is submitted. */
    long d2hNs() {
        return submitNs == 0L || borrowStartNs == 0L ? 0L : submitNs - borrowStartNs;
    }

    /** One compress group ran on a compressor thread. Adds its run time and its codec sums. */
    synchronized void addGroup(GroupStats g) {
        long d = g.endNs - g.startNs;
        groups++;
        groupBusyNs += d;
        if (d > groupMaxNs) groupMaxNs = d;
        codecN += g.codecCalls;
        codecSumB += g.codecBytes;
        codecSumNs += g.codecNs;
        codecSumBB += g.codecBytesSquared;
        codecSumBNs += g.codecBytesTimesNs;
    }

    /** One group drain was submitted to the disk sink at {@code submitNs} and started at
     *  {@code startNs}. */
    synchronized void addDrain(long submitNs, long startNs) {
        long d = startNs - submitNs;
        drains++;
        drainQueueNs += d;
        if (d > drainQueueMaxNs) drainQueueMaxNs = d;
    }

    private static String ms(long ns) {
        return String.format("%.3f", GsmUtil.nanosToMillisDouble(ns));
    }

    /** {@code to - from} in ms, or -1 when {@code to} was never recorded. */
    private static String msOrUnset(long from, long to) {
        return to == 0L || to == Long.MAX_VALUE ? "-1" : ms(to - from);
    }

    /**
     * The fields, each prefixed by a space.
     *
     * @param submittedNs       when the batch was handed to the compressor
     * @param firstGroupStartNs when the first group started, Long.MAX_VALUE if none ran
     * @param compressDoneNs    when the last group finished, 0 if it did not
     * @param endNs             now, after the fsync
     * @param nowEpochMs        wall clock at {@code endNs}, used to place the slab borrow start
     *                          on the wall clock
     */
    synchronized String fields(long submittedNs, long firstGroupStartNs, long compressDoneNs,
                               long endNs, long nowEpochMs) {
        long t0EpochMs = nowEpochMs - GsmUtil.nanosToMillis(endNs - borrowStartNs);
        return String.format(
            " t0EpochMs=%d ingestQueueMs=%s slabWaitMs=%s copyMs=%s queueMs=%s"
                + " wRawMs=%s wTotalMs=%s"
                + " groups=%d groupBusyMs=%s groupMaxMs=%s"
                + " drains=%d drainQueueMsSum=%s drainQueueMsMax=%s"
                + " codecN=%d codecSumB=%d codecSumNs=%d codecSumBB=%.0f codecSumBNs=%.0f",
            t0EpochMs, arrivedNs == 0L ? "-1" : ms(borrowStartNs - arrivedNs),
            ms(borrowEndNs - borrowStartNs), ms(submitNs - borrowEndNs),
            msOrUnset(submittedNs, firstGroupStartNs),
            msOrUnset(borrowStartNs, compressDoneNs), ms(endNs - borrowStartNs),
            groups, ms(groupBusyNs), ms(groupMaxNs),
            drains, ms(drainQueueNs), ms(drainQueueMaxNs),
            codecN, codecSumB, codecSumNs, codecSumBB, codecSumBNs);
    }
}
