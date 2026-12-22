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
 * Identity of one map output, {@code (appId, shuffleId, mapId)}: the key for the store's per-map
 * registries. Includes appId because one store can serve many apps (one store per NodeManager
 * in the YARN auxiliary service). The mapId is Spark's task attempt id, so each attempt of a map
 * has its own key. GSM does not support {@code spark.shuffle.useOldFetchProtocol=true}, where
 * the mapId is the partition id. {@code #toString()} renders {@code appId/shuffleId/mapId}.
 */
public final class MapOutputId {
    final String appId;
    final int shuffleId;
    final long mapId;

    MapOutputId(String appId, int shuffleId, long mapId) {
        this.appId = appId;
        this.shuffleId = shuffleId;
        this.mapId = mapId;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof MapOutputId)) return false;
        MapOutputId that = (MapOutputId) o;
        return shuffleId == that.shuffleId && mapId == that.mapId && appId.equals(that.appId);
    }

    @Override
    public int hashCode() {
        int h = appId.hashCode();
        h = 31 * h + shuffleId;
        h = 31 * h + (int) (mapId ^ (mapId >>> 32));
        return h;
    }

    @Override
    public String toString() {
        return appId + "/" + shuffleId + "/" + mapId;
    }
}
