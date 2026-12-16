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

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.filecache.FileCache;
import com.nvidia.spark.rapids.filecache.FileCache.FileCacheStartedToken;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import scala.Option;
import scala.collection.immutable.Map;

/** Identifies a cached entry in {@code FileCache} for a file. */
public abstract class CacheKey {
  CacheKey() {}

  /** Framed file footer entry (e.g. Parquet {@code MAGIC + footer + footerLen + MAGIC}). */
  public static CacheKey footer() {
    return FooterCacheKey.INSTANCE;
  }

  /** Exact byte-range entry {@code [offset, offset + length)}. */
  public static CacheKey dataRange(long offset, long length) {
    if (offset < 0 || length < 0) {
      throw new IllegalArgumentException(
          "Invalid data range cache key: offset=" + offset + ", length=" + length);
    }
    return new DataRangeCacheKey(offset, length);
  }

  abstract HostMemoryBuffer get(
      FileCache cache,
      RapidsInputFile file,
      Map<String, GpuMetric> metrics) throws IOException;

  abstract Option<FileCacheStartedToken> startCache(FileCache cache, RapidsInputFile file);

  abstract void recordMiss(Map<String, GpuMetric> metrics, long bytes);
}
