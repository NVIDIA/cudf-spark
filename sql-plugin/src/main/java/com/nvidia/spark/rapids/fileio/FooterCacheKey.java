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

package com.nvidia.spark.rapids.fileio;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.GpuMetric$;
import com.nvidia.spark.rapids.filecache.FileCache;
import com.nvidia.spark.rapids.filecache.FileCache.FileCacheStartedToken;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import scala.Option;
import scala.collection.immutable.Map;

final class FooterCacheKey extends CacheKey {
  static final FooterCacheKey INSTANCE = new FooterCacheKey();

  private FooterCacheKey() {}

  @Override
  HostMemoryBuffer get(
      FileCache cache,
      RapidsInputFile file,
      Map<String, GpuMetric> metrics) {
    long startNs = System.nanoTime();
    Option<HostMemoryBuffer> cached = cache.getFooter(file);
    if (!cached.isDefined()) {
      return null;
    }
    HostMemoryBuffer buffer = cached.get();
    CachedRapidsInputFile.metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_HITS())
        .add(1L);
    CachedRapidsInputFile.metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_HITS_SIZE())
        .add(buffer.getLength());
    CachedRapidsInputFile.metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_READ_TIME())
        .add(System.nanoTime() - startNs);
    return buffer;
  }

  @Override
  Option<FileCacheStartedToken> startCache(FileCache cache, RapidsInputFile file) {
    return cache.startFooterCache(file);
  }

  @Override
  void recordMiss(Map<String, GpuMetric> metrics, long bytes) {
    CachedRapidsInputFile.metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_MISSES())
        .add(1L);
    CachedRapidsInputFile.metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_MISSES_SIZE())
        .add(bytes);
  }
}
