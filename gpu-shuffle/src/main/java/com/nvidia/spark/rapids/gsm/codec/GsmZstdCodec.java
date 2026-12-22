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

import com.github.luben.zstd.Zstd;
import com.github.luben.zstd.ZstdCompressCtx;
import com.github.luben.zstd.ZstdDecompressCtx;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;

/**
 * One standard zstd frame per partition. Spark's {@code ZstdInputStreamNoFinalizer} decodes
 * concatenated standard frames.
 *
 * <p>Each thread that compresses or decompresses gets its own {@code ZstdCompressCtx} /
 * {@code ZstdDecompressCtx} (neither is thread-safe). zstd-jni frees a context's native memory
 * only in {@code close()} (no finalizer), so the codec records every context it creates and
 * {@code #close} closes them all.
 */
public final class GsmZstdCodec implements GsmCodec {

    private final int level;
    private final ThreadLocal<ZstdCompressCtx> cctx;
    private final ThreadLocal<ZstdDecompressCtx> dctx;

    /** Every context created by this codec; closed by {@code #close}. Guarded by {@code this}. */
    private final List<AutoCloseable> contexts = new ArrayList<>();
    private volatile boolean closed;

    /** Fastest level accepted: zstd's negative "fast" levels (zstd --fast=N is level -N). */
    static final int MIN_FAST_LEVEL = -100;

    /** @param level {@code spark.cudf.gsm.compress.zstdLevel}: 1..22, or a negative fast level
     *  -1..-100 (zstd --fast=N). 0 (zstd's "default") is rejected so the level is explicit. */
    public GsmZstdCodec(String level) {
        this.level = parseLevel(level);
        this.cctx = ThreadLocal.withInitial(() -> {
            ZstdCompressCtx c = register(new ZstdCompressCtx());
            c.setLevel(this.level);
            return c;
        });
        this.dctx = ThreadLocal.withInitial(() -> register(new ZstdDecompressCtx()));
    }

    /** Record {@code c} for {@code #close}; closes it and throws if the codec is closed. */
    private synchronized <T extends AutoCloseable> T register(T c) {
        if (closed) {
            closeRejected(c);
            throw new IllegalStateException(this + " is closed");
        }
        contexts.add(c);
        return c;
    }

    private static void closeRejected(AutoCloseable c) {
        try {
            c.close();
        } catch (Exception e) {
            throw new IllegalStateException("closing a zstd context failed", e);
        }
    }

    private void checkOpen() {
        if (closed) {
            throw new IllegalStateException(this + " is closed");
        }
    }

    /**
     * Close every context this codec created. A context still in use makes zstd-jni throw
     * {@code IllegalStateException}; the remaining contexts are still closed and the first
     * failure is thrown with the others suppressed.
     */
    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;
        RuntimeException failure = null;
        for (AutoCloseable c : contexts) {
            try {
                c.close();
            } catch (Exception e) {
                if (failure == null) {
                    failure = new IllegalStateException("closing " + this + " failed", e);
                } else {
                    failure.addSuppressed(e);
                }
            }
        }
        contexts.clear();
        if (failure != null) {
            throw failure;
        }
    }

    int level() { return level; }

    private static int parseLevel(String raw) {
        int level;
        try {
            level = Integer.parseInt(raw == null ? "1" : raw.trim());
        } catch (NumberFormatException nfe) {
            throw new IllegalArgumentException(
                "Invalid zstd compression level: " + raw + " (expected 1..22 or -1..-100)", nfe);
        }
        if (level == 0 || level > 22 || level < MIN_FAST_LEVEL) {
            throw new IllegalArgumentException(
                "Invalid zstd compression level: " + raw + " (expected 1..22 or -1..-100)");
        }
        return level;
    }

    @Override
    public String name() { return "zstd"; }

    @Override
    public String toString() { return "zstd(level=" + level + ")"; }

    @Override
    public int maxCompressedLength(int rawLen) {
        return GsmCodec.checkedLength("zstd", Zstd.compressBound(rawLen));
    }

    @Override
    public int compress(ByteBuffer src, int srcOff, int srcLen,
                        ByteBuffer dst, int dstOff, int dstCap) {
        if (!src.isDirect() || !dst.isDirect()) {
            throw new IllegalArgumentException("zstd buffers must be direct");
        }
        checkOpen();
        return cctx.get().compressDirectByteBuffer(dst, dstOff, dstCap, src, srcOff, srcLen);
    }

    /** Decodes the block's zstd frames (concatenated frames decode as one stream). */
    @Override
    public void decompress(ByteBuffer src, int srcOff, int srcLen, ByteBuffer dst, int dstOff,
                           int rawLen) throws IOException {
        if (!src.isDirect() || !dst.isDirect()) {
            throw new IllegalArgumentException("zstd buffers must be direct");
        }
        checkOpen();
        ZstdDecompressCtx d = dctx.get();
        int produced;
        try {
            produced = d.decompressDirectByteBuffer(dst, dstOff, rawLen, src, srcOff,
                srcLen);
        } catch (RuntimeException e) {
            throw new IOException("zstd: block of " + srcLen + " bytes does not decode", e);
        }
        if (produced != rawLen) {
            throw new IOException("zstd: block decoded to " + produced + " bytes, expected "
                + rawLen);
        }
    }
}
