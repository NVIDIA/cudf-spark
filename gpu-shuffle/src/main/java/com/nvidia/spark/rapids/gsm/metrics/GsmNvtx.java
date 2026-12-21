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

import java.util.function.Supplier;
import ai.rapids.cudf.NvtxColor;
import ai.rapids.cudf.NvtxRange;
import ai.rapids.cudf.NvtxUniqueRange;

import java.util.logging.Logger;

/**
 * Wrapper around cudf's JNI NVTX bindings ({@code NvtxRange}). Ranges are emitted only when
 * this config gate ({@code spark.cudf.gsm.nvtx.enabled}) is on and cudf's own gate
 * ({@code -Dai.rapids.cudf.nvtx.enabled=true}, read once at cudf class init) is set on the JVM.
 */
public class GsmNvtx {
    private static final Logger LOG = Logger.getLogger(GsmNvtx.class.getName());

    /** cudf's NvtxRange requires a color; one constant for all GSM ranges. */
    private static final NvtxColor DEFAULT_COLOR = NvtxColor.PURPLE;

    private final boolean enabled;

    /** @param enabled {@code spark.cudf.gsm.nvtx.enabled} */
    public GsmNvtx(boolean enabled) {
        // cudf's gate is not set here: cudf classes may already be loaded before GsmNvtx runs.
        this.enabled = enabled;
        if (!enabled) {
            LOG.info("[GSM] NVTX disabled by config (spark.cudf.gsm.nvtx.enabled) "
                + "— pushRange/popRange become no-ops");
        } else {
            LOG.info("[GSM] NVTX enabled via cudf JNI (ai.rapids.cudf.NvtxRange)");
        }
    }

    public boolean enabled() { return enabled; }

    /** Push a sync range (must be popped on the same thread). */
    public void push(String name) {
        if (enabled) NvtxRange.pushRange(name, DEFAULT_COLOR);
    }

    /** Push {@code name[detail]}; {@code detail} is only built when NVTX is enabled. */
    public void push(String name, Supplier<String> detail) {
        if (enabled) NvtxRange.pushRange(name + "[" + detail.get() + "]", DEFAULT_COLOR);
    }

    /** Pop the most recently pushed sync range. */
    public void pop() {
        if (enabled) NvtxRange.popRange();
    }

    /** Start an async range that may end on another thread; null when disabled. Close with
     *  {@link #endRange(AutoCloseable)}. */
    public AutoCloseable startRange(String name) {
        return enabled ? new NvtxUniqueRange(name, DEFAULT_COLOR) : null;
    }

    /** {@link #startRange(String)} for {@code name[detail]}; {@code detail} is only built when
     *  NVTX is enabled. */
    public AutoCloseable startRange(String name, Supplier<String> detail) {
        return enabled ? new NvtxUniqueRange(name + "[" + detail.get() + "]", DEFAULT_COLOR) : null;
    }

    /** End an async range previously returned by {@link #startRange(String)}. */
    public void endRange(AutoCloseable handle) {
        if (handle != null) {
            try { handle.close(); } catch (Throwable ignored) { /* benign */ }
        }
    }
}
