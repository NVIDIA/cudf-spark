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

/**
 * Compresses one partition with a {@code GsmCodec} into a per-thread cuDF
 * {@code HostMemoryBuffer} scratch (outside MaxDirectMemorySize, so no System.gc() via
 * java.nio.Bits). The scratch is reused per thread and grown up to {@code scratchRetainCap}.
 * Larger inputs get a transient buffer so one oversized partition cannot pin a huge scratch.
 * The compressor owns its codec and closes it in {@code #close}.
 */
public final class GsmCompressor implements AutoCloseable {

    private final GsmCodec codec;
    private final int scratchRetainCap;
    private final ThreadLocal<HostMemoryBuffer> threadScratch = new ThreadLocal<>();

    /** Every live retained scratch, so {@code #close} can free them. A ThreadLocal cannot be
     *  reached from another thread. */
    private final ConcurrentLinkedQueue<HostMemoryBuffer> allScratch =
        new ConcurrentLinkedQueue<>();

    /**
     * @param codec the codec Spark's reader expects ({@code GsmCodec#fromConf}); the compressor
     *     takes ownership and closes it in {@code #close}
     * @param ipcCompressFrameBytes the retained scratch holds the compressed bound of this size
     */
    public GsmCompressor(GsmCodec codec, long ipcCompressFrameBytes) {
        this.codec = codec;
        long f = Math.max(1L, ipcCompressFrameBytes);
        this.scratchRetainCap = (int) Math.min((long) Integer.MAX_VALUE - 64, f + f / 64L + 1024L);
    }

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
        HostMemoryBuffer transientBuf = null;
        HostMemoryBuffer scratchBuf;
        if (maxComp <= scratchRetainCap) {
            scratchBuf = threadScratch.get();
            if (scratchBuf == null || scratchBuf.getLength() < maxComp) {
                if (scratchBuf != null) {
                    allScratch.remove(scratchBuf);
                    try { scratchBuf.close(); } catch (Throwable ignored) {}
                }
                scratchBuf = HostMemoryBuffer.allocate(Math.max(maxComp, 64 * 1024), false);
                allScratch.add(scratchBuf);
                threadScratch.set(scratchBuf);
            }
        } else {
            scratchBuf = HostMemoryBuffer.allocate(maxComp, false);
            transientBuf = scratchBuf;
        }
        ByteBuffer scratch = scratchBuf.asByteBuffer();
        int written = codec.compress(src, srcOff, srcLen, scratch, 0, maxComp);
        ByteBuffer view = scratch.duplicate();
        view.position(0);
        view.limit(written);
        return new Scratch(view, transientBuf);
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
     * compressing. Idempotent.
     */
    @Override
    public void close() {
        try {
            HostMemoryBuffer b;
            while ((b = allScratch.poll()) != null) {
                try { b.close(); } catch (Throwable ignored) {}
            }
        } finally {
            codec.close();
        }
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
                try { transientBuf.close(); } catch (Throwable ignored) {}
            }
        }
    }
}
