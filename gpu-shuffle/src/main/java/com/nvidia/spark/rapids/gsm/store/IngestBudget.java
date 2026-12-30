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

import ai.rapids.cudf.HostMemoryBuffer;

import java.util.logging.Logger;

/**
 * Byte budget for the ingest staging slabs (host buffers that a device-to-host copy writes
 * into). It is a gate, not a pool: each borrow allocates a pinned-preferred
 * {@code HostMemoryBuffer} from cuDF's PinnedMemoryPool, and each release closes it back. The
 * cap bounds the slabs' share of the pinned pool, which the rest of the process also uses.
 *
 * <p>A borrow larger than the budget is admitted only when nothing else is held. While one waits,
 * no new borrow is admitted ahead of it. Other blocked borrowers are not ordered: a release wakes
 * all of them and they race.
 *
 * <p>A budget of 0 admits one slab at a time: every borrow is larger than the budget.
 */
public final class IngestBudget {

  private static final Logger LOG = Logger.getLogger(IngestBudget.class.getName());

  private final long budgetBytes;

  /** Bytes borrowed and not yet released. Guarded by this object's monitor. */
  private long usedBytes = 0L;

  /** Borrows larger than the budget that are waiting. Guarded by this object's monitor. */
  private int largeWaiting = 0;

  /** @param budgetBytes the most bytes borrowed at once; 0 admits one slab at a time */
  public IngestBudget(long budgetBytes) {
    if (budgetBytes < 0L) {
      throw new IllegalArgumentException("ingest budget must be >= 0: " + budgetBytes);
    }
    this.budgetBytes = budgetBytes;
    LOG.info(String.format(
      "[GSM] ingest host budget=%d (%dMiB), pinned allocs from PinnedMemoryPool, "
        + "closed back on release",
      this.budgetBytes, GsmUtil.toMiB(this.budgetBytes)));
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
   * from the time it starts waiting until it is released. The caller must return the slab with
   * {@code #release}.
   */
  public HostMemoryBuffer borrow(long size) {
    if (size <= 0L) {
      throw new IllegalArgumentException("borrow size must be > 0: " + size);
    }
    boolean overBudget = size > budgetBytes;
    synchronized (this) {
      if (overBudget) {
        largeWaiting++;
      }
      try {
        // Untimed wait. Liveness relies on a thread that already holds budget never
        // blocking for more, so a release always follows.
        while (overBudget ? usedBytes != 0L
            : largeWaiting > 0 || usedBytes + size > budgetBytes) {
          try {
            wait();
          } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(
              "[GSM] interrupted waiting for ingest host budget", ie);
          }
        }
        usedBytes += size;
      } finally {
        if (overBudget) {
          // Admitted or gone: the borrows held back behind it check again.
          largeWaiting--;
          notifyAll();
        }
      }
    }

    // If the allocation fails, refund the budget.
    try {
      return HostMemoryBuffer.allocate(size, true);
    } catch (Throwable t) {
      refund(size);
      throw t;
    }
  }

  /** Close {@code slab} back to the PinnedMemoryPool and refund its bytes. Null is a no-op.
   *  A failed close still refunds, since the slab cannot be closed again, and the close failure
   *  reaches the caller, with a failed refund suppressed in it. */
  public void release(HostMemoryBuffer slab) {
    if (slab == null) {
      return;
    }
    long size = slab.getLength();
    try {
      slab.close();
    } catch (Throwable t) {
      try {
        refund(size);
      } catch (Throwable r) {
        t.addSuppressed(r);
      }
      throw t;
    }
    refund(size);
  }

  /** Return {@code size} bytes to the budget and wake the blocked borrowers.
   *
   *  @throws IllegalStateException if {@code size} is more than the bytes held, which leaves
   *      the count unchanged */
  private synchronized void refund(long size) {
    if (size > usedBytes) {
      throw new IllegalStateException(String.format(
        "[GSM] ingest budget refund of %d bytes exceeds the %d bytes held", size, usedBytes));
    }
    usedBytes -= size;
    notifyAll();
  }
}
