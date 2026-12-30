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

package com.nvidia.spark.rapids.gsm;

/** Small helpers shared across gpu-shuffle. */
public final class GsmUtil {

    private GsmUtil() {}

    // ---- Bytes ----

    /** {@code bytes} rounded up to MiB, 0 for a negative value. */
    public static int mibOf(long bytes) {
        return (int) ((Math.max(0L, bytes) + (1L << 20) - 1) >>> 20);
    }

    /** {@code bytes} in whole MiB, rounded down. */
    public static long toMiB(long bytes) {
        return bytes >> 20;
    }

    /** {@code mib} MiB in bytes. */
    public static long mibToBytes(long mib) {
        return mib << 20;
    }

    /** {@code value} rounded up to a multiple of {@code alignment}, a power of two. */
    public static long alignUp(long value, long alignment) {
        return (value + alignment - 1) & -alignment;
    }

    // ---- Time ----

    /** {@code nanos} in whole milliseconds, rounded down. */
    public static long nanosToMillis(long nanos) {
        return nanos / 1_000_000L;
    }

    /** {@code nanos} in milliseconds, with the fraction. */
    public static double nanosToMillisDouble(long nanos) {
        return nanos / 1e6;
    }

    // ---- Rates ----

    /** Bytes per nanosecond, which is GB/s (1 GB = 1e9 bytes). 0 when {@code nanos <= 0}. */
    public static double gbPerSec(long bytes, long nanos) {
        return nanos <= 0L ? 0.0 : (double) bytes / (double) nanos;
    }
}
