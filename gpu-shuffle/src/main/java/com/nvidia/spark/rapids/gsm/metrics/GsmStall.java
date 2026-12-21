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

import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * One greppable {@code [GSM_STALL]} log line for every budget stall in the GSM server. Every
 * blocking admission budget reports here.
 *
 * <p>{@link #proceed} logs when a caller acquires after waiting. Format:
 * <pre>[GSM_STALL] budget=&lt;name&gt; op=proceed waitedMs=&lt;ms&gt; held=&lt;used&gt;/&lt;limit&gt;MiB waiters=&lt;n&gt; ctx=&lt;who&gt;</pre>
 * Unknown numbers are {@code -1}, and a null context prints {@code -}. Nothing is formatted
 * when the logger is disabled.
 */
public final class GsmStall {
    private GsmStall() {}

    private static final Logger LOG =
        Logger.getLogger("com.nvidia.spark.rapids.gsm.GSM_STALL");

    /**
     * A caller acquired {@code budget} after waiting {@code waitedMs}.
     *
     * @param budget   budget name, e.g. "ingest-pinned"
     * @param waitedMs how long the caller blocked
     * @param heldMiB  budget in use in MiB, or -1 if unknown
     * @param limitMiB budget cap in MiB, or -1 if unbounded or unknown
     * @param waiters  callers blocked on this budget, or -1 if unknown
     * @param ctx      optional context, e.g. "size=64MiB", null prints "-"
     */
    public static void proceed(String budget, long waitedMs, long heldMiB, long limitMiB,
                               int waiters, String ctx) {
        emit(budget, "proceed", waitedMs, heldMiB, limitMiB, waiters, ctx);
    }

    private static void emit(String budget, String op, long waitedMs, long heldMiB,
                             long limitMiB, int waiters, String ctx) {
        if (!LOG.isLoggable(Level.INFO)) {
            return;
        }
        LOG.info(String.format(
            "[GSM_STALL] budget=%s op=%s waitedMs=%d held=%d/%dMiB waiters=%d ctx=%s",
            budget, op, waitedMs, heldMiB, limitMiB, waiters, ctx == null ? "-" : ctx));
    }
}
