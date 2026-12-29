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

import java.io.IOException;
import java.nio.ByteBuffer;

/** {@code compress.algo=none}: bytes are copied as-is. */
public final class GsmNoneCodec implements GsmCodec {

    @Override
    public String name() { return "none"; }

    @Override
    public String toString() { return "none"; }

    @Override
    public int maxCompressedLength(int rawLen) { return rawLen; }

    @Override
    public int compress(ByteBuffer src, int srcOff, int srcLen,
                        ByteBuffer dst, int dstOff, int dstCap) {
        if (srcLen > dstCap) {
            throw new IllegalArgumentException(
                "destination too small: " + dstCap + " < " + srcLen);
        }
        ByteBuffer s = src.duplicate();
        s.limit(srcOff + srcLen);
        s.position(srcOff);
        ByteBuffer d = dst.duplicate();
        d.limit(dstOff + dstCap);
        d.position(dstOff);
        d.put(s);
        return srcLen;
    }

    @Override
    public void decompress(ByteBuffer src, int srcOff, int srcLen, ByteBuffer dst, int dstOff,
                           int rawLen) throws IOException {
        if (srcLen != rawLen) {
            throw new IOException("none: block length " + srcLen + " != raw length " + rawLen);
        }
        ByteBuffer s = src.duplicate();
        s.limit(srcOff + srcLen);
        s.position(srcOff);
        ByteBuffer d = dst.duplicate();
        d.limit(dstOff + rawLen);
        d.position(dstOff);
        d.put(s);
    }
}
