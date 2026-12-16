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

import java.io.IOException;
import java.nio.channels.SeekableByteChannel;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.GpuMetric$;
import com.nvidia.spark.rapids.filecache.FileCache;
import com.nvidia.spark.rapids.filecache.FileCache.FileCacheStartedToken;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import scala.Option;
import scala.collection.immutable.Map;

final class DataRangeCacheKey extends CacheKey {
  private final long offset;
  private final long length;

  DataRangeCacheKey(long offset, long length) {
    this.offset = offset;
    this.length = length;
  }

  @Override
  HostMemoryBuffer get(
      FileCache cache,
      RapidsInputFile file,
      Map<String, GpuMetric> metrics) throws IOException {
    Option<SeekableByteChannel> chOpt = cache.getDataRangeChannel(file, offset, length);
    if (!chOpt.isDefined()) {
      return null;
    }
    long startNs = System.nanoTime();
    HostMemoryBuffer buffer = HostMemoryBuffer.allocate(length, false);
    boolean success = false;
    try (SeekableByteChannel channel = chOpt.get()) {
      CachedRapidsInputFile.copyFromChannel(channel, buffer, 0L, length);
      success = true;
      return buffer;
    } finally {
      if (!success) {
        buffer.close();
      } else {
        CachedRapidsInputFile.metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_HITS())
            .add(1L);
        CachedRapidsInputFile.metricOrNoop(
            metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_HITS_SIZE()).add(length);
        CachedRapidsInputFile.metricOrNoop(
            metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_READ_TIME())
            .add(System.nanoTime() - startNs);
      }
    }
  }

  @Override
  Option<FileCacheStartedToken> startCache(FileCache cache, RapidsInputFile file) {
    return cache.startDataRangeCache(file, offset, length);
  }

  @Override
  void recordMiss(Map<String, GpuMetric> metrics, long bytes) {
    CachedRapidsInputFile.metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_MISSES())
        .add(1L);
    CachedRapidsInputFile.metricOrNoop(
        metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_MISSES_SIZE()).add(bytes);
  }
}
