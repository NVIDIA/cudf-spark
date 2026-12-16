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

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.SeekableByteChannel;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.OptionalLong;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.GpuMetric$;
import com.nvidia.spark.rapids.filecache.FileCache;
import com.nvidia.spark.rapids.filecache.FileCache.FileCacheStartedToken;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
import scala.Option;
import scala.collection.immutable.Map;

/**
 * {@code ColumnarInputFile} decorator backed directly by {@code FileCache} for both footer buffers
 * and logical byte chunks. Coalescing and storage I/O are delegated to the wrapped file on misses.
 *
 * @param <F> parsed footer type
 */
public final class CachedColumnarInputFile<F> implements ColumnarInputFile<F> {

  private final ColumnarInputFile<F> delegate;
  private final FileCache cache;
  private final GpuMetric footerHits;
  private final GpuMetric footerHitsSize;
  private final GpuMetric footerReadTime;
  private final GpuMetric footerMisses;
  private final GpuMetric footerMissesSize;
  private final GpuMetric dataRangeHits;
  private final GpuMetric dataRangeHitsSize;
  private final GpuMetric dataRangeReadTime;
  private final GpuMetric dataRangeMisses;
  private final GpuMetric dataRangeMissesSize;

  public CachedColumnarInputFile(
      ColumnarInputFile<F> delegate,
      Map<String, GpuMetric> metrics) {
    this(delegate, FileCache.get(), metrics);
  }

  public CachedColumnarInputFile(
      ColumnarInputFile<F> delegate,
      FileCache cache,
      Map<String, GpuMetric> metrics) {
    this.delegate = Objects.requireNonNull(delegate, "delegate can't be null");
    this.cache = Objects.requireNonNull(cache, "cache can't be null");
    Objects.requireNonNull(metrics, "metrics can't be null");
    this.footerHits = BaseColumnarInputFile.metricOrNoop(
        metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_HITS());
    this.footerHitsSize = BaseColumnarInputFile.metricOrNoop(
        metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_HITS_SIZE());
    this.footerReadTime = BaseColumnarInputFile.metricOrNoop(
        metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_READ_TIME());
    this.footerMisses = BaseColumnarInputFile.metricOrNoop(
        metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_MISSES());
    this.footerMissesSize = BaseColumnarInputFile.metricOrNoop(
        metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_MISSES_SIZE());
    this.dataRangeHits = BaseColumnarInputFile.metricOrNoop(
        metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_HITS());
    this.dataRangeHitsSize = BaseColumnarInputFile.metricOrNoop(
        metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_HITS_SIZE());
    this.dataRangeReadTime = BaseColumnarInputFile.metricOrNoop(
        metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_READ_TIME());
    this.dataRangeMisses = BaseColumnarInputFile.metricOrNoop(
        metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_MISSES());
    this.dataRangeMissesSize = BaseColumnarInputFile.metricOrNoop(
        metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_MISSES_SIZE());
  }

  public static <F> CachedColumnarInputFile<F> wrap(
      ColumnarInputFile<F> inputFile,
      Map<String, GpuMetric> metrics) {
    if (inputFile instanceof CachedColumnarInputFile<?>) {
      return (CachedColumnarInputFile<F>) inputFile;
    }
    return new CachedColumnarInputFile<>(inputFile, metrics);
  }

  public static <F> CachedColumnarInputFile<F> wrap(
      ColumnarInputFile<F> inputFile,
      FileCache cache,
      Map<String, GpuMetric> metrics) {
    if (inputFile instanceof CachedColumnarInputFile<?>) {
      return (CachedColumnarInputFile<F>) inputFile;
    }
    return new CachedColumnarInputFile<>(inputFile, cache, metrics);
  }

  @Override
  public String path() {
    return delegate.path();
  }

  @Override
  public long getLength() throws IOException {
    return delegate.getLength();
  }

  @Override
  public OptionalLong getLastModificationTime() throws IOException {
    return delegate.getLastModificationTime();
  }

  @Override
  public RapidsInputFile rawInputFile() {
    return delegate.rawInputFile();
  }

  @Override
  public HostMemoryBuffer readFooterBuffer() throws IOException {
    RapidsInputFile raw = delegate.rawInputFile();
    long startNs = System.nanoTime();
    Option<HostMemoryBuffer> cached = cache.getFooter(raw);
    if (cached.isDefined()) {
      HostMemoryBuffer buffer = cached.get();
      footerHits.add(1L);
      footerHitsSize.add(buffer.getLength());
      footerReadTime.add(System.nanoTime() - startNs);
      return buffer;
    }
    Option<FileCacheStartedToken> tokenOpt = cache.startFooterCache(raw);
    FileCacheStartedToken token = tokenOpt.isDefined() ? tokenOpt.get() : null;
    boolean needCancel = token != null;
    HostMemoryBuffer loaded = null;
    boolean returnLoaded = false;
    try {
      loaded = delegate.readFooterBuffer();
      long len = loaded.getLength();
      footerMisses.add(1L);
      footerMissesSize.add(len);
      if (token != null) {
        token.complete(loaded.slice(0L, len));
        needCancel = false;
      }
      returnLoaded = true;
      return loaded;
    } finally {
      if (!returnLoaded && loaded != null) {
        loaded.close();
      }
      if (needCancel) {
        token.cancel();
      }
    }
  }

  @Override
  public F parseFooter(HostMemoryBuffer footerBuffer) throws IOException {
    return delegate.parseFooter(footerBuffer);
  }

  @Override
  public void readChunks(HostMemoryBuffer output, List<CopyRange> ranges) throws IOException {
    if (ranges.isEmpty()) {
      return;
    }
    RapidsInputFile raw = delegate.rawInputFile();
    List<CopyRange> missedRanges = new ArrayList<>(ranges.size());
    for (CopyRange range : ranges) {
      long len = range.getLength();
      if (len > 0) {
        Option<SeekableByteChannel> chOpt =
            cache.getDataRangeChannel(raw, range.getInputOffset(), len);
        if (chOpt.isDefined()) {
          // Read and close each cached channel immediately so at most one channel stays open.
          long startNs = System.nanoTime();
          try (SeekableByteChannel channel = chOpt.get()) {
            copyFromChannel(channel, output, range.getOutputOffset(), len);
          } finally {
            dataRangeHits.add(1L);
            dataRangeHitsSize.add(len);
            dataRangeReadTime.add(System.nanoTime() - startNs);
          }
        } else {
          missedRanges.add(range);
        }
      }
    }

    if (!missedRanges.isEmpty()) {
      // Delegate coalescing and storage reads to the underlying ColumnarInputFile, then cache each
      // original missed range individually under its own (offset, length) key.
      delegate.readChunks(output, missedRanges);
      for (CopyRange range : missedRanges) {
        dataRangeMisses.add(1L);
        dataRangeMissesSize.add(range.getLength());
        Option<FileCacheStartedToken> tokenOpt =
            cache.startDataRangeCache(raw, range.getInputOffset(), range.getLength());
        if (tokenOpt.isDefined()) {
          FileCacheStartedToken token = tokenOpt.get();
          boolean completed = false;
          try {
            token.complete(output.slice(range.getOutputOffset(), range.getLength()));
            completed = true;
          } finally {
            if (!completed) {
              token.cancel();
            }
          }
        }
      }
    }
  }

  private static void copyFromChannel(
      SeekableByteChannel channel,
      HostMemoryBuffer output,
      long outputOffset,
      long length) throws IOException {
    long remaining = length;
    long dstOffset = outputOffset;
    while (remaining > 0) {
      int chunk = (int) Math.min(remaining, Integer.MAX_VALUE);
      ByteBuffer dst = output.asByteBuffer(dstOffset, chunk);
      while (dst.hasRemaining()) {
        int read = channel.read(dst);
        if (read < 0) {
          throw new EOFException("Unexpected EOF reading cached range at " + dstOffset);
        }
      }
      dstOffset += chunk;
      remaining -= chunk;
    }
  }
}
