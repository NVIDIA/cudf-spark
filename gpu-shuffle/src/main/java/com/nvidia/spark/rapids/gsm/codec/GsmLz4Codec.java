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

import net.jpountz.lz4.LZ4Compressor;
import net.jpountz.lz4.LZ4Factory;
import net.jpountz.lz4.LZ4FastDecompressor;
import net.jpountz.xxhash.XXHash32;
import net.jpountz.xxhash.XXHashFactory;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Writes the same stream as Spark's {@code LZ4CompressionCodec.compressedOutputStream}
 * ({@code LZ4BlockOutputStream} with fastCompressor, streaming xxHash32 with DEFAULT_SEED, and
 * a configurable block size) directly into a direct buffer. Per input chunk:
 * <pre>
 *   "LZ4Block"                     8 bytes
 *   token                          1 byte: method (0x20 lz4, 0x10 raw) | block-size level
 *   compressed length              int, little-endian
 *   original length                int, little-endian
 *   xxHash32(original, seed) & 0xFFFFFFF   int, little-endian (asChecksum keeps 28 bits)
 *   payload                        lz4 block, or the original bytes when lz4 does not shrink them
 * </pre>
 * followed by the empty end block written by {@code finish()} (raw, lengths 0, checksum 0).
 *
 * <p>lz4-java's {@code LZ4BlockOutputStream} / {@code LZ4BlockInputStream} write and read the same
 * stream, but only through {@code byte[]}. Wrapping the direct buffers in streams for them is
 * slower per codec call than this direct implementation, so the framing is written here.
 */
public final class GsmLz4Codec implements GsmCodec {

    private static final byte[] MAGIC = {'L', 'Z', '4', 'B', 'l', 'o', 'c', 'k'};
    private static final int HEADER_LENGTH = MAGIC.length + 1 + 4 + 4 + 4;
    private static final int METHOD_RAW = 0x10;
    private static final int METHOD_LZ4 = 0x20;
    private static final int LEVEL_BASE = 10;

    /** Spark's seed, {@code LZ4CompressionCodec.defaultSeed}: lz4-java's
     *  {@code LZ4BlockOutputStream.DEFAULT_SEED}. Spark's reader verifies each chunk's checksum
     *  with it. */
    private static final int SEED = 0x9747b28c;

    private final int blockSize;
    private final int level;
    private final LZ4Compressor compressor = LZ4Factory.fastestInstance().fastCompressor();
    private final XXHash32 xxHash32 = XXHashFactory.fastestInstance().hash32();

    /** @param blockSize {@code spark.cudf.gsm.compress.lz4BlockSize} */
    public GsmLz4Codec(long blockSize) {
        if (blockSize < 64 || blockSize > (1 << (LEVEL_BASE + 0x0F))) {
            throw new IllegalArgumentException(
                "spark.cudf.gsm.compress.lz4BlockSize must be in [64, 32MiB], got "
                    + blockSize);
        }
        this.blockSize = (int) blockSize;
        int ceilLog2 = 32 - Integer.numberOfLeadingZeros(this.blockSize - 1);
        this.level = Math.max(0, ceilLog2 - LEVEL_BASE);
    }

    @Override
    public String name() { return "lz4"; }

    @Override
    public String toString() { return "lz4(blockSize=" + blockSize + ")"; }

    @Override
    public int maxCompressedLength(int rawLen) {
        long full = rawLen / blockSize;
        int rest = rawLen % blockSize;
        long bound = full * (HEADER_LENGTH + compressor.maxCompressedLength(blockSize))
            + (rest > 0 ? HEADER_LENGTH + compressor.maxCompressedLength(rest) : 0)
            + HEADER_LENGTH;
        return GsmCodec.checkedLength("lz4", bound);
    }

    @Override
    public int compress(ByteBuffer src, int srcOff, int srcLen,
                        ByteBuffer dst, int dstOff, int dstCap) {
        ByteBuffer out = dst.duplicate().order(ByteOrder.LITTLE_ENDIAN);
        int end = dstOff + dstCap;
        int o = dstOff;
        for (int off = 0; off < srcLen; off += blockSize) {
            int n = Math.min(blockSize, srcLen - off);
            int payload = o + HEADER_LENGTH;
            int maxPayload = compressor.maxCompressedLength(n);
            if (payload + maxPayload > end) {
                throw new IllegalArgumentException("destination too small for lz4 block");
            }

            // asChecksum().getValue() keeps only the low 28 bits.
            int check = xxHash32.hash(src, srcOff + off, n, SEED) & 0xFFFFFFF;
            int compressedLen = compressor.compress(src, srcOff + off, n, out, payload, maxPayload);
            int method;
            if (compressedLen >= n) {
                method = METHOD_RAW;
                compressedLen = n;
                ByteBuffer s = src.duplicate();
                s.limit(srcOff + off + n);
                s.position(srcOff + off);
                ByteBuffer d = out.duplicate();
                d.limit(payload + n);
                d.position(payload);
                d.put(s);
            } else {
                method = METHOD_LZ4;
            }
            writeHeader(out, o, method, compressedLen, n, check);
            o = payload + compressedLen;
        }
        if (o + HEADER_LENGTH > end) {
            throw new IllegalArgumentException("destination too small for lz4 end block");
        }
        writeHeader(out, o, METHOD_RAW, 0, 0, 0);
        return o + HEADER_LENGTH - dstOff;
    }

    private static final LZ4FastDecompressor DECOMPRESSOR =
        LZ4Factory.fastestInstance().fastDecompressor();

    /**
     * Decodes one LZ4Block stream ({@link #compress}'s output, or Spark's
     * {@code LZ4CompressionCodec}) of {@code srcLen} bytes at {@code srcOff} into exactly
     * {@code rawLen} bytes at {@code dstOff}. Concatenated streams decode as one. Checksums are
     * not verified. The block size is read from each chunk header, so any block size decodes.
     */
    @Override
    public void decompress(ByteBuffer src, int srcOff, int srcLen,
                           ByteBuffer dst, int dstOff, int rawLen) throws IOException {
        ByteBuffer in = src.duplicate().order(ByteOrder.LITTLE_ENDIAN);
        int end = srcOff + srcLen;
        int i = srcOff;
        int o = dstOff;
        int produced = 0;
        while (i + HEADER_LENGTH <= end) {
            for (int m = 0; m < MAGIC.length; m++) {
                if (in.get(i + m) != MAGIC[m]) {
                    throw new IOException("lz4: bad block magic at offset " + (i - srcOff));
                }
            }
            int method = in.get(i + MAGIC.length) & 0xF0;
            int compressedLen = in.getInt(i + MAGIC.length + 1);
            int originalLen = in.getInt(i + MAGIC.length + 5);
            int payload = i + HEADER_LENGTH;
            if (originalLen == 0) {
                i = payload;
                continue;  // end block of one stream; concatenated streams may follow
            }
            if (compressedLen < 0 || originalLen < 0 || payload + compressedLen > end
                    || produced + originalLen > rawLen) {
                throw new IOException(String.format(
                    "lz4: block at offset %d (compressed %d, original %d) exceeds input %d or "
                        + "output %d", i - srcOff, compressedLen, originalLen, srcLen, rawLen));
            }
            decodePayload(src, payload, method, compressedLen, dst, o, originalLen);
            o += originalLen;
            produced += originalLen;
            i = payload + compressedLen;
        }
        if (i != end || produced != rawLen) {
            throw new IOException(String.format(
                "lz4: stream decoded %d of %d bytes, consumed %d of %d input bytes",
                produced, rawLen, i - srcOff, srcLen));
        }
    }

    private static void decodePayload(ByteBuffer src, int at, int method, int compressedLen,
                                      ByteBuffer dst, int dstOff, int originalLen)
            throws IOException {
        if (method == METHOD_RAW) {
            if (compressedLen != originalLen) {
                throw new IOException("lz4: raw block length " + compressedLen + " != "
                    + originalLen);
            }
            ByteBuffer s = src.duplicate();
            s.limit(at + originalLen);
            s.position(at);
            ByteBuffer d = dst.duplicate();
            d.limit(dstOff + originalLen);
            d.position(dstOff);
            d.put(s);
        } else if (method == METHOD_LZ4) {
            DECOMPRESSOR.decompress(src, at, dst, dstOff, originalLen);
        } else {
            throw new IOException("lz4: unknown block method " + method);
        }
    }

    private void writeHeader(ByteBuffer out, int at, int method, int compressedLen,
                             int originalLen, int check) {
        for (int i = 0; i < MAGIC.length; i++) {
            out.put(at + i, MAGIC[i]);
        }
        out.put(at + MAGIC.length, (byte) (method | level));
        out.putInt(at + MAGIC.length + 1, compressedLen);
        out.putInt(at + MAGIC.length + 5, originalLen);
        out.putInt(at + MAGIC.length + 9, check);
    }
}
