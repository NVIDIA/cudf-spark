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

import java.io.File;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicLongArray;
import java.util.concurrent.atomic.AtomicReferenceArray;
import java.util.concurrent.atomic.AtomicReferenceFieldUpdater;

/**
 * One ingested batch of a {@code MapOutput}, created by {@code MapOutput#addBatch} before
 * compression. Readers serve each partition from {@code #compressedMemSlots} or from
 * {@code #compressedFileOffsets}.
 */
final class MapOutputBatch implements EvictableBlocks {

    /** The map output this batch belongs to. */
    private final MapOutput map;

    private final int batchIndex;

    // ---- Partition layout and lengths ----

    /** Partition offsets within this batch, as passed to beginBatch. Partition p occupies
     *  [partitionOffsetsInBatch[p], partitionOffsetsInBatch[p+1]) of the raw slab. */
    private final long[] partitionOffsetsInBatch;

    /** Per-partition raw length. The reducer gets it as {@code rawLen} to size decompression. */
    private final long[] partitionRawLengths;

    // ---- Buffers ----
    // Per-partition lifecycle: compressPartitionExactly publishes compressedMemSlots[p]. The
    // group drain writes it to the .cdata file and sets compressedFileOffsets[p], and the block
    // cache takes the group (CompressedBlockCache.onDrained). The cache takes and releases the
    // slot's buffer on evict (only once it is on disk), at once with dropLocalAfterDisk, or on
    // releaseSlotsFor. Readers check memory first, then disk.

    /** Raw ingest slab (the whole batch, uncompressed host bytes) for the RAW-MEM serve tier.
     *  It is published at commit and nulled at compress-done, before the slab goes back
     *  to the ingest pool. A reader takes its own reference on it (incRefCount), so the buffer
     *  outlives the pool release until the reader closes it.
     *
     *  <p>Nothing in the store reads it yet. The serve path, added later, reads it to serve a
     *  partition before the partition is compressed. */
    volatile HostMemoryBuffer rawSlab;

    /** Partition p's compressed block, null until it is compressed (and for an empty
     *  partition). The slot stays after eviction takes its buffer, so the block's length is still
     *  known for the disk tier. */
    private final AtomicReferenceArray<CompressedMemSlot> compressedMemSlots;

    // ---- Disk tier ----

    /** Value of {@code #compressedFileOffsets} for a partition not on disk yet. */
    static final long NOT_ON_DISK = -1L;

    /** Per-partition offset of the compressed block in this batch's .cdata file. It is
     *  {@code #NOT_ON_DISK} until the block is written, and 0 for an empty partition. One atomic
     *  element carries both "on disk" and the offset, so a reader never sees one without the
     *  other. */
    private final AtomicLongArray compressedFileOffsets;

    /** {@code partitionOffsetsInBatch} holds numPartitions + 1 offsets, as validated by
     *  beginBatch. The entry keeps a copy of it. {@code hasRows} (nullable) marks partitions
     *  without rows: such a partition is empty (raw length 0) even though the GPU split gave it a
     *  header and so a non-zero byte range. It is read only here, so the entry keeps nothing of
     *  it. */
    MapOutputBatch(MapOutput map, int batchIndex, long[] partitionOffsetsInBatch,
                   boolean[] hasRows) {
        if (partitionOffsetsInBatch == null || partitionOffsetsInBatch.length == 0) {
            throw new IllegalArgumentException("batch " + batchIndex + " has no partition offsets");
        }
        this.map = map;
        this.batchIndex = batchIndex;

        // Defensive copy: the batch outlives the request, and must keep the validated values.
        this.partitionOffsetsInBatch =
            Arrays.copyOf(partitionOffsetsInBatch, partitionOffsetsInBatch.length);
        int numPartitions = this.partitionOffsetsInBatch.length - 1;
        this.partitionRawLengths = new long[numPartitions];
        this.compressedMemSlots = new AtomicReferenceArray<>(numPartitions);
        this.compressedFileOffsets = new AtomicLongArray(numPartitions);
        for (int p = 0; p < numPartitions; p++) {
            partitionRawLengths[p] = hasRows != null && p < hasRows.length && !hasRows[p]
                ? 0L
                : this.partitionOffsetsInBatch[p + 1] - this.partitionOffsetsInBatch[p];

            // An empty partition is ready from the start: on disk at offset 0, nothing to read.
            compressedFileOffsets.set(p, partitionRawLengths[p] == 0L ? 0L : NOT_ON_DISK);
        }
    }

    // ---- Partition layout and lengths ----

    MapOutput map() {
        return map;
    }

    int batchIndex() {
        return batchIndex;
    }

    /** This batch's .cdata file. */
    File cdataFile() {
        return map.cdataFile(batchIndex);
    }

    @Override
    public int numPartitions() {
        return partitionOffsetsInBatch.length - 1;
    }

    /** A copy of this batch's partition offsets (numPartitions + 1 entries). */
    long[] partitionOffsets() {
        return Arrays.copyOf(partitionOffsetsInBatch, partitionOffsetsInBatch.length);
    }

    /** True if partition p has no rows (raw length 0), as recorded at construction. */
    boolean isEmptyPartition(int p) {
        return partitionRawLengths[p] == 0L;
    }

    /** Raw bytes of the whole batch. */
    long rawBytes() {
        return partitionOffsetsInBatch[partitionOffsetsInBatch.length - 1];
    }

    // ---- Compressed-mem tier ----

    /** Publishes partition p to the compressed-mem tier. The slot carries the block and its
     *  length, so a reader that sees the slot sees both. */
    void publishCompressed(int p, HostMemoryBuffer block, int compressedLen) {
        compressedMemSlots.set(p, new CompressedMemSlot(compressedLen, block));
    }

    @Override
    public boolean isResident(int p) {
        CompressedMemSlot slot = memSlot(p);
        return slot != null && slot.inMemory();
    }

    /** Takes partition p's compressed buffer, or null if it is not in memory or another taker
     *  won. The winner owns the release. */
    @Override
    public HostMemoryBuffer takeBlock(int p) {
        CompressedMemSlot slot = memSlot(p);
        return slot == null ? null : slot.take();
    }

    /** Compressed length of partition p, 0 until it is published. */
    int compressedLen(int p) {
        CompressedMemSlot slot = memSlot(p);
        return slot == null ? 0 : slot.length;
    }

    /** Compressed bytes of the whole batch. Call after every partition is published. */
    long compressedBytes() {
        long total = 0L;
        for (int p = 0; p < numPartitions(); p++) {
            total += compressedLen(p);
        }
        return total;
    }

    /** Partition p's slot, or null if p is out of range or not compressed yet. */
    private CompressedMemSlot memSlot(int p) {
        return p >= 0 && p < numPartitions() ? compressedMemSlots.get(p) : null;
    }

    // ---- Disk tier ----

    /** Publishes {@code reduceIds[0..n)}, back to back from {@code firstOffset}, to the disk
     *  tier. Each block starts at a multiple of {@code fileAlign} after the previous one. */
    void publishOnDisk(int[] reduceIds, int[] lens, int n, long firstOffset, int fileAlign) {
        long offset = firstOffset;
        for (int i = 0; i < n; i++) {
            compressedFileOffsets.set(reduceIds[i], offset);
            offset += GsmUtil.alignUp(lens[i], fileAlign);
        }
    }

    /** True once partition p is readable from the compressed-disk tier (or is empty). */
    boolean isOnDisk(int p) {
        return p >= 0 && p < numPartitions() && compressedFileOffsets.get(p) >= 0L;
    }

    // ---- Readiness and diagnostics ----

    /** True if every non-empty partition in [start, end) is in memory or on disk. */
    boolean rangeReady(int startReduceId, int endReduceId) {
        int end = Math.min(endReduceId, numPartitions());
        for (int p = Math.max(0, startReduceId); p < end; p++) {
            if (partitionRawLengths[p] <= 0) {
                continue;
            }
            if (!isResident(p) && !isOnDisk(p)) {
                return false;
            }
        }
        return true;
    }

    /** Partition counts per tier. A partition can count in both mem and disk, and notReady
     *  counts non-empty partitions in neither. */
    String tierSummary() {
        int mem = 0;
        int disk = 0;
        int empty = 0;
        int notReady = 0;
        int np = numPartitions();
        for (int p = 0; p < np; p++) {
            boolean m = isResident(p);
            boolean d = isOnDisk(p);
            if (partitionRawLengths[p] == 0L) {
                empty++;
            } else if (m || d) {
                if (m) mem++;
                if (d) disk++;
            } else {
                notReady++;
            }
        }
        return "mem=" + mem + " disk=" + disk + " empty=" + empty + " notReady=" + notReady
            + " np=" + np;
    }

    // ---- Size in MiB (the unit the eviction queue counts in) ----

    /** Partition p's compressed length rounded up to MiB, or 0 if p is out of range. */
    @Override
    public int blockMiB(int p) {
        return GsmUtil.mibOf(compressedLen(p));
    }

    /** Partition p's compressed block: its length, and its buffer while it is in memory. */
    static final class CompressedMemSlot {

        private static final AtomicReferenceFieldUpdater<CompressedMemSlot, HostMemoryBuffer>
            BUFFER = AtomicReferenceFieldUpdater.newUpdater(
                CompressedMemSlot.class, HostMemoryBuffer.class, "buffer");

        /** Compressed length in bytes. */
        final int length;

        /** The compressed bytes, null once eviction or cleanup took them. */
        private volatile HostMemoryBuffer buffer;

        CompressedMemSlot(int length, HostMemoryBuffer buffer) {
            this.length = length;
            this.buffer = buffer;
        }

        boolean inMemory() {
            return buffer != null;
        }

        /** Takes the buffer, or null if another taker won. The winner owns the release. */
        HostMemoryBuffer take() {
            return BUFFER.getAndSet(this, null);
        }
    }
}
