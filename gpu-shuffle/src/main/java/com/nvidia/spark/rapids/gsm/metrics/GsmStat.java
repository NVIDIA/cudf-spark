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

package com.nvidia.spark.rapids.gsm.metrics;

import java.util.concurrent.atomic.AtomicLong;

/** Thread-safe sum and max of a recorded value; negative values are recorded as 0. */
public final class GsmStat {
    private final AtomicLong sum = new AtomicLong();
    private final AtomicLong max = new AtomicLong();

    public void record(long value) {
        long v = Math.max(0L, value);
        sum.addAndGet(v);
        updateMax(max, v);
    }

    public long sum() { return sum.get(); }

    public long max() { return max.get(); }

    /** Lower {@code target} to {@code value} if {@code value} is smaller. */
    public static void updateMin(AtomicLong target, long value) {
        long old;
        do {
            old = target.get();
            if (value >= old) return;
        } while (!target.compareAndSet(old, value));
    }

    /** Raise {@code target} to {@code value} if {@code value} is larger. */
    public static void updateMax(AtomicLong target, long value) {
        long old;
        do {
            old = target.get();
            if (value <= old) return;
        } while (!target.compareAndSet(old, value));
    }
}
