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

import java.util.logging.Logger;

/**
 * Map-output lifecycle tracing. Each line carries a correlation tag {@code sh<shuffle>/m<map>
 * [/b<batch>[/p<partition>]]} so one grep follows a batch from ingest to removal.
 * {@code [GSM_LIFE]} lines are transitions, and {@code [GSM_TABLE]} lines are per-batch tier
 * residency. Batch events are on unless env {@code GSM_LIFE_LOG=0}. Per-partition events are
 * off unless {@code GSM_LIFE_PARTITIONS=1}.
 */
public final class GsmLife {
    private GsmLife() {}

    private static final Logger LOG =
        Logger.getLogger("com.nvidia.spark.rapids.gsm.GSM_LIFE");

    private static final boolean ENABLED = !"0".equals(System.getenv("GSM_LIFE_LOG"));
    private static final boolean PARTITIONS = "1".equals(System.getenv("GSM_LIFE_PARTITIONS"));

    /** True when per-partition events are logged. They need batch events on as well. */
    public static boolean partitions() { return ENABLED && PARTITIONS; }

    public static String map(int shuffleId, long mapId) {
        return "sh" + shuffleId + "/m" + mapId;
    }
    public static String batch(int shuffleId, long mapId, int batchIndex) {
        return "sh" + shuffleId + "/m" + mapId + "/b" + batchIndex;
    }

    /** A lifecycle transition, e.g. {@code event(batch(..), "COMPRESS-DONE", "mem=200")}. */
    public static void event(String tag, String stage, String detail) {
        if (!ENABLED) return;
        LOG.info("[GSM_LIFE] " + tag + " " + stage
            + (detail == null || detail.isEmpty() ? "" : " " + detail));
    }

    /** Per-map-output tier-residency table (one row per batch). */
    public static void table(String tag, String body) {
        if (!ENABLED || body == null || body.isEmpty()) return;
        LOG.info("[GSM_TABLE] " + tag + "\n" + body);
    }
}
