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
import com.nvidia.spark.rapids.gsm.metrics.GsmStall;

import ai.rapids.cudf.HostMemoryBuffer;

import java.util.concurrent.atomic.AtomicInteger;
import java.util.logging.Logger;

/**
 * Byte budget for the ingest staging slabs (the host buffers the device-to-host copy writes
 * into). It is a gate, not a pool: each borrow allocates a pinned-preferred
 * {@link HostMemoryBuffer} from cuDF's PinnedMemoryPool, and each release closes it back. The
 * cap bounds GSM ingest's share of the pinned pool, which in local mode is shared with cuDF and
 * the plugin.
 *
 * <p>It is the only ingest gate. A batch's slab is borrowed before the device-to-host copy and
 * released at compress-done, so the budget also bounds the raw bytes not yet compressed.
 *
 * <p>Blocked borrowers are not ordered. A release wakes all of them and they race.
 */
public final class IngestBudget {

    private static final Logger LOG = Logger.getLogger(IngestBudget.class.getName());

    private final long budgetBytes;

    /** Bytes borrowed and not yet released. Guarded by this object's monitor. */
    private long usedBytes = 0L;

    /** Threads blocked in {@link #borrow}. */
    private final AtomicInteger waiters = new AtomicInteger();

    public IngestBudget(long budgetBytes) {
        this.budgetBytes = Math.max(1L, budgetBytes);
        LOG.info(String.format(
            "[GSM] ingest host budget=%d (%dMiB), pinned allocs from PinnedMemoryPool, "
                + "closed back on release",
            this.budgetBytes, GsmUtil.toMiB(this.budgetBytes)));

        // Bytes held, the cap and the blocked threads, as the ipcBudget* gauges.
        GsmGauges.setIpcBudgetGauges(
            () -> GsmUtil.toMiB(usedBytes()),
            () -> GsmUtil.toMiB(budgetBytes),
            waiters::get);
    }

    public long budgetBytes() {
        return budgetBytes;
    }

    public synchronized long usedBytes() {
        return usedBytes;
    }

    /**
     * Borrow a {@code size}-byte slab, blocking until it fits in the budget. A borrow larger than
     * the whole budget is admitted only when nothing else is held, and blocks every other borrow
     * until it is released. The caller must return the slab with {@link #release}.
     */
    public HostMemoryBuffer borrow(long size) {
        if (size <= 0L) {
            throw new IllegalArgumentException("borrow size must be > 0: " + size);
        }
        boolean overBudget = size > budgetBytes;
        long stallStartMs = 0L;
        long usedAfter;
        synchronized (this) {

            // Untimed wait. Liveness relies on a thread that already holds budget never blocking
            // for more, so a release always follows.
            while (overBudget ? usedBytes != 0L : usedBytes + size > budgetBytes) {
                if (stallStartMs == 0L) {
                    stallStartMs = System.currentTimeMillis();
                }
                waiters.incrementAndGet();
                try {
                    wait();
                } catch (InterruptedException ie) {
                    notifyAll();
                    Thread.currentThread().interrupt();
                    throw new IllegalStateException(
                        "[GSM] interrupted waiting for ingest host budget", ie);
                } finally {
                    waiters.decrementAndGet();
                }
            }
            usedBytes += size;
            usedAfter = usedBytes;
        }
        if (stallStartMs != 0L) {
            GsmStall.proceed("ingest-pinned", System.currentTimeMillis() - stallStartMs,
                GsmUtil.toMiB(usedAfter), GsmUtil.toMiB(budgetBytes), waiters.get(),
                "size=" + GsmUtil.toMiB(size) + "MiB");
        }

        // If the allocation fails, refund the budget.
        try {
            return HostMemoryBuffer.allocate(size, true);
        } catch (Throwable t) {
            refund(size);
            throw t;
        }
    }

    /** Close {@code slab} back to the PinnedMemoryPool and refund its bytes. Null is a no-op. */
    public void release(HostMemoryBuffer slab) {
        if (slab == null) {
            return;
        }
        long size = slab.getLength();
        try {
            slab.close();
        } catch (Throwable ignored) {
        }
        refund(size);
    }

    /** Return {@code size} bytes to the budget and wake the blocked borrowers. */
    private synchronized void refund(long size) {
        usedBytes -= size;
        notifyAll();
    }
}
