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

/**
 * Timings and codec sums of one compress group, filled by the compressor thread that ran it and
 * passed to {@link CompressionListener#onGroupCompressed}. The codec sums are kept so the fixed
 * per-call cost and the codec rate can be fit by least squares over many groups.
 */
final class GroupStats {

    /** From the batch's submit to the group's start. */
    final long queueNs;

    /** When the group started and ended on its thread. */
    final long startNs;
    long endNs;

    /** {@link CompressedBlockCache#allocate} time, summed. */
    long allocNs;

    long codecCalls;
    long codecBytes;
    long codecNs;
    double codecBytesSquared;
    double codecBytesTimesNs;

    GroupStats(long queueNs, long startNs) {
        this.queueNs = queueNs;
        this.startNs = startNs;
    }

    /** One codec call compressed {@code bytes} raw bytes in {@code ns}. */
    void addCodecCall(long bytes, long ns) {
        codecCalls++;
        codecBytes += bytes;
        codecNs += ns;
        codecBytesSquared += (double) bytes * (double) bytes;
        codecBytesTimesNs += (double) bytes * (double) ns;
    }
}
