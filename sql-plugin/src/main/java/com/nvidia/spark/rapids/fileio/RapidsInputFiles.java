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

import java.nio.channels.SeekableByteChannel;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.GpuMetric$;
import com.nvidia.spark.rapids.NoopMetric$;
import com.nvidia.spark.rapids.filecache.FileCache;
import com.nvidia.spark.rapids.filecache.FileCache.FileCacheStartedToken;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import scala.Option;
import scala.collection.immutable.Map;

/**
 * Static helpers shared by {@code com.nvidia.spark.rapids.jni.fileio.RapidsInputFile}
 * implementations.
 */
public final class RapidsInputFiles {
    private static final CachedRapidsInputFile.RangeCache FILE_CACHE_BACKEND =
            new CachedRapidsInputFile.RangeCache() {
                @Override
                public SeekableByteChannel getRange(
                        RapidsInputFile file,
                        long offset,
                        long length) {
                    Option<SeekableByteChannel> ch =
                            FileCache.get().getDataRangeChannel(file, offset, length);
                    return ch.isDefined() ? ch.get() : null;
                }

                @Override
                public WriteHandle startCache(
                        RapidsInputFile file,
                        long offset,
                        long length) {
                    Option<FileCacheStartedToken> tokenOpt =
                            FileCache.get().startDataRangeCache(file, offset, length);
                    if (!tokenOpt.isDefined()) {
                        return null;
                    }
                    FileCacheStartedToken token = tokenOpt.get();
                    return new WriteHandle() {
                        @Override
                        public void complete(HostMemoryBuffer data) {
                            token.complete(data);
                        }

                        @Override
                        public void cancel() {
                            token.cancel();
                        }
                    };
                }
            };

    private RapidsInputFiles() {}

    /**
     * Wrap {@code inputFile} in {@code CachedRapidsInputFile} backed by {@code FileCache}
     * and wired to FileCache SQL metrics.
     */
    public static RapidsInputFile cached(
            RapidsInputFile inputFile,
            Map<String, GpuMetric> metrics) {
        GpuMetric hits = metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_HITS());
        GpuMetric hitsSize =
                metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_HITS_SIZE());
        GpuMetric readTime =
                metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_READ_TIME());
        GpuMetric misses = metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_MISSES());
        GpuMetric missesSize =
                metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_MISSES_SIZE());
        return CachedRapidsInputFile.wrap(
                inputFile,
                FILE_CACHE_BACKEND,
                new CachedRapidsInputFile.CacheMetrics() {
                    @Override
                    public void onHit(long bytes, long readTimeNs) {
                        hits.add(1L);
                        hitsSize.add(bytes);
                        readTime.add(readTimeNs);
                    }

                    @Override
                    public void onMiss(long bytes) {
                        misses.add(1L);
                        missesSize.add(bytes);
                    }
                });
    }

    private static GpuMetric metricOrNoop(Map<String, GpuMetric> metrics, String name) {
        Option<GpuMetric> metric = metrics.get(name);
        return metric.isDefined() ? metric.get() : NoopMetric$.MODULE$;
    }

    /**
     * True iff PerfIO initialized S3 support on this executor. Returns false until
     * PerfIO is initialized.
     */
    public static boolean isS3PerfEnabled() {
        return com.nvidia.spark.rapids.PerfIO$.MODULE$.isS3PerfEnabled();
    }

    /**
     * True iff PerfIO initialized GCS support on this executor. Returns false until
     * PerfIO is initialized.
     */
    public static boolean isGCSPerfEnabled() {
        return com.nvidia.spark.rapids.PerfIO$.MODULE$.isGCSPerfEnabled();
    }

}
