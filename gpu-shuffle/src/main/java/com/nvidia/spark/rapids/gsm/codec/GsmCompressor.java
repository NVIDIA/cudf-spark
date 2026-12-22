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

package com.nvidia.spark.rapids.gsm.codec;

import ai.rapids.cudf.HostMemoryBuffer;

import java.nio.ByteBuffer;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.function.IntFunction;

/**
 * Compresses one partition with a {@code GsmCodec} into a per-thread cuDF
 * {@code HostMemoryBuffer} scratch (outside MaxDirectMemorySize, so no System.gc() via
 * java.nio.Bits). The scratch is reused per thread and grown up to {@code scratchRetainCap},
 * the codec's compressed bound for an {@code ipcCompressFrameBytes} input. Larger inputs get a
 * transient buffer so one oversized partition cannot pin a huge scratch.
 * The compressor owns its codec and closes it in {@code #close}.
 */
public final class GsmCompressor implements AutoCloseable {

    /**
     * Smallest retained scratch. A thread whose first partitions are small would otherwise
     * reallocate its scratch for each slightly larger one; this floor covers lz4's default
     * 32 KiB block plus its header. Capped at {@code scratchRetainCap}.
     */
    static final int MIN_SCRATCH_BYTES = 64 * 1024;

    private final GsmCodec codec;
    private final IntFunction<HostMemoryBuffer> allocate;
    private final int scratchRetainCap;
    private final ThreadLocal<HostMemoryBuffer> threadScratch = new ThreadLocal<>();

    /** Every live retained scratch, so {@code #close} can free them. A ThreadLocal cannot be
     *  reached from another thread. */
    private final ConcurrentLinkedQueue<HostMemoryBuffer> allScratch =
        new ConcurrentLinkedQueue<>();

    /**
     * @param codec the codec Spark's reader expects ({@code GsmCodec#fromConf}); the compressor
     *     takes ownership and closes it in {@code #close}
     * @param ipcCompressFrameBytes {@code spark.cudf.gsm.ipcCompressFrameBytes}: the retained
     *     scratch holds {@code codec.maxCompressedLength} of this many bytes
     * @throws IllegalArgumentException if {@code ipcCompressFrameBytes} is not in
     *     [1, Integer.MAX_VALUE] or its compressed bound does not fit in an int; the caller
     *     then still owns {@code codec}
     */
    public GsmCompressor(GsmCodec codec, long ipcCompressFrameBytes) {
        this(codec, ipcCompressFrameBytes, n -> HostMemoryBuffer.allocate(n, false));
    }

    /** {@code allocate} supplies every scratch buffer; tests inject failures through it. */
    GsmCompressor(GsmCodec codec, long ipcCompressFrameBytes,
                  IntFunction<HostMemoryBuffer> allocate) {
        if (ipcCompressFrameBytes < 1 || ipcCompressFrameBytes > Integer.MAX_VALUE) {
            throw new IllegalArgumentException(
                "spark.cudf.gsm.ipcCompressFrameBytes must be in [1, " + Integer.MAX_VALUE
                    + "], got " + ipcCompressFrameBytes);
        }
        this.codec = codec;
        this.allocate = allocate;
        this.scratchRetainCap = codec.maxCompressedLength((int) ipcCompressFrameBytes);
    }

    int scratchRetainCap() { return scratchRetainCap; }

    @Override
    public String toString() {
        return codec + " scratchRetainCap=" + scratchRetainCap;
    }

    /**
     * Compresses {@code src[srcOff, srcOff+srcLen)} and returns a view of {@code [0, written)}.
     * The view aliases the thread scratch: valid until the next call on this thread (retained) or
     * {@code Scratch#close()} (transient). Callers copy the bytes out before compressing again.
     */
    public Scratch compressToScratch(ByteBuffer src, int srcOff, int srcLen) {
        if (srcLen == 0) {
            return new Scratch(ByteBuffer.allocate(0), null);
        }
        int maxComp = codec.maxCompressedLength(srcLen);
        if (maxComp <= scratchRetainCap) {
            return new Scratch(compressInto(retainedScratch(maxComp), src, srcOff, srcLen,
                maxComp), null);
        }
        HostMemoryBuffer transientBuf = allocate.apply(maxComp);
        try {
            return new Scratch(compressInto(transientBuf, src, srcOff, srcLen, maxComp),
                transientBuf);
        } catch (Throwable t) {
            // No Scratch reaches the caller, so nothing else can free the buffer.
            try {
                transientBuf.close();
            } catch (Throwable c) {
                t.addSuppressed(c);
            }
            throw t;
        }
    }

    /** This thread's scratch, grown to at least {@code maxComp} bytes. */
    private HostMemoryBuffer retainedScratch(int maxComp) {
        HostMemoryBuffer scratchBuf = threadScratch.get();
        if (scratchBuf != null && scratchBuf.getLength() >= maxComp) {
            return scratchBuf;
        }
        if (scratchBuf != null) {
            // Drop every reference before closing, so if the allocation below throws this thread
            // has no scratch and the next call allocates one, instead of reusing a closed buffer.
            threadScratch.remove();
            allScratch.remove(scratchBuf);
            scratchBuf.close();
        }
        int size = Math.min(scratchRetainCap, Math.max(maxComp, MIN_SCRATCH_BYTES));
        scratchBuf = allocate.apply(size);
        allScratch.add(scratchBuf);
        threadScratch.set(scratchBuf);
        return scratchBuf;
    }

    private ByteBuffer compressInto(HostMemoryBuffer buf, ByteBuffer src, int srcOff, int srcLen,
                                    int maxComp) {
        ByteBuffer scratch = buf.asByteBuffer();
        int written = codec.compress(src, srcOff, srcLen, scratch, 0, maxComp);
        ByteBuffer view = scratch.duplicate();
        view.position(0);
        view.limit(written);
        return view;
    }

    /** Bytes of the retained per-thread scratch buffers. */
    public long retainedScratchBytes() {
        long total = 0L;
        for (HostMemoryBuffer b : allScratch) {
            total += b.getLength();
        }
        return total;
    }

    /**
     * Free every thread's retained scratch and close the codec. Call only once no thread is
     * compressing. Idempotent. Every buffer and the codec are closed even if one close throws;
     * the first failure is thrown with the others suppressed.
     */
    @Override
    public void close() {
        Throwable failure = null;
        HostMemoryBuffer b;
        while ((b = allScratch.poll()) != null) {
            try {
                b.close();
            } catch (Throwable t) {
                failure = addFailure(failure, t);
            }
        }
        try {
            codec.close();
        } catch (Throwable t) {
            failure = addFailure(failure, t);
        }
        if (failure instanceof Error) {
            throw (Error) failure;
        }
        if (failure != null) {
            // HostMemoryBuffer.close and GsmCodec.close declare no checked exceptions.
            throw (RuntimeException) failure;
        }
    }

    private static Throwable addFailure(Throwable first, Throwable next) {
        if (first == null) {
            return next;
        }
        first.addSuppressed(next);
        return first;
    }

    /** Compressed-bytes view plus the optional transient buffer that {@code #close()} frees. */
    public static final class Scratch implements AutoCloseable {
        public final ByteBuffer view;
        private final HostMemoryBuffer transientBuf;

        Scratch(ByteBuffer view, HostMemoryBuffer transientBuf) {
            this.view = view;
            this.transientBuf = transientBuf;
        }

        @Override
        public void close() {
            if (transientBuf != null) {
                transientBuf.close();
            }
        }
    }
}
