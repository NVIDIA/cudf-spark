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

import com.nvidia.spark.rapids.gsm.GsmConf;

import java.io.IOException;
import java.nio.ByteBuffer;

/**
 * Compresses one partition in the stream format of Spark's compression codec of the same name.
 * Blocks of one partition from different
 * batches are concatenated on the wire and must decode as one stream. Thread-safe.
 *
 * <p>A codec may hold native state (zstd contexts). Its owner closes it once no thread uses it.
 */
public interface GsmCodec extends AutoCloseable {

    /** Spark codec short name: {@code lz4}, {@code zstd}, or {@code none}. */
    String name();

    /** Upper bound on the bytes {@code #compress} writes for a {@code rawLen}-byte input. */
    int maxCompressedLength(int rawLen);

    /**
     * Compress {@code src[srcOff, srcOff+srcLen)} into {@code dst[dstOff, dstOff+dstCap)} and
     * return the number of bytes written. Both buffers must be direct. Positions and limits are
     * not changed.
     */
    int compress(ByteBuffer src, int srcOff, int srcLen, ByteBuffer dst, int dstOff, int dstCap);

    /**
     * Decompress one block written by {@code #compress}, {@code src[srcOff, srcOff+srcLen)}, into
     * exactly {@code rawLen} bytes at {@code dst[dstOff, dstOff+rawLen)}. Both buffers must be
     * direct. Positions and limits are not changed.
     *
     * @throws java.io.IOException if the block is malformed or does not decode to
     *     {@code rawLen} bytes
     */
    void decompress(ByteBuffer src, int srcOff, int srcLen, ByteBuffer dst, int dstOff,
                    int rawLen) throws IOException;

    /**
     * Free the codec's native state. Call once no thread is in {@code #compress} or
     * {@code #decompress}; the codec must not be used afterwards. Idempotent. The default frees
     * nothing: lz4 and none hold no per-codec native state.
     */
    @Override
    default void close() {}

    /** The codec named by {@code GsmConf#compressAlgo()}. */
    static GsmCodec fromConf(GsmConf conf) {
        String algo = conf.compressAlgo();
        switch (algo) {
            case "none": return new GsmNoneCodec();
            case "lz4":  return new GsmLz4Codec(conf.lz4BlockSize());
            case "zstd": return new GsmZstdCodec(conf.compressZstdLevel());
            default:
                throw new IllegalArgumentException(
                    "Unsupported compression codec for GSM: " + algo
                        + " (expected none|lz4|zstd)");
        }
    }

    /** {@code bound} as an int buffer length; throws if it does not fit. */
    static int checkedLength(String codec, long bound) {
        if (bound > Integer.MAX_VALUE) {
            throw new IllegalArgumentException(
                codec + " max compressed length exceeds Integer.MAX_VALUE: " + bound);
        }
        return (int) bound;
    }
}
