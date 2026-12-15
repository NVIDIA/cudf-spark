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
import java.util.Comparator;
import java.util.List;
import java.util.Objects;
import java.util.OptionalLong;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.GpuMetric$;
import com.nvidia.spark.rapids.NoopMetric$;
import com.nvidia.spark.rapids.filecache.FileCache;
import com.nvidia.spark.rapids.filecache.FileCache.FileCacheStartedToken;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.SeekableInputStream;
import scala.Option;
import scala.collection.immutable.Map;

/**
 * A {@code RapidsInputFile} wrapper backed directly by {@code FileCache} for both footer entries
 * ({@code CacheKey.footer()}) and byte-range entries ({@code CacheKey.dataRange(long, long)} /
 * {@code readVectored}).
 */
public final class CachedRapidsInputFile implements RapidsInputFile {

  @FunctionalInterface
  public interface IOSupplier<T> {
    T get() throws IOException;
  }

  /** Identifies a cached entry in {@code FileCache} for a file. */
  public abstract static class CacheKey {
    private CacheKey() {}

    /** Framed file footer entry (e.g. Parquet {@code MAGIC + footer + footerLen + MAGIC}). */
    public static CacheKey footer() {
      return FooterKey.INSTANCE;
    }

    /** Exact byte-range entry {@code [offset, offset + length)}. */
    public static CacheKey dataRange(long offset, long length) {
      if (offset < 0 || length < 0) {
        throw new IllegalArgumentException(
            "Invalid data range cache key: offset=" + offset + ", length=" + length);
      }
      return new DataRangeKey(offset, length);
    }

    abstract HostMemoryBuffer get(
        FileCache cache,
        RapidsInputFile file,
        Map<String, GpuMetric> metrics) throws IOException;

    abstract Option<FileCacheStartedToken> startCache(FileCache cache, RapidsInputFile file);

    abstract void recordMiss(Map<String, GpuMetric> metrics, long bytes);

    private static final class FooterKey extends CacheKey {
      static final FooterKey INSTANCE = new FooterKey();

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
        metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_HITS()).add(1L);
        metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_HITS_SIZE())
            .add(buffer.getLength());
        metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_READ_TIME())
            .add(System.nanoTime() - startNs);
        return buffer;
      }

      @Override
      Option<FileCacheStartedToken> startCache(FileCache cache, RapidsInputFile file) {
        return cache.startFooterCache(file);
      }

      @Override
      void recordMiss(Map<String, GpuMetric> metrics, long bytes) {
        metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_MISSES()).add(1L);
        metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_FOOTER_MISSES_SIZE()).add(bytes);
      }
    }

    private static final class DataRangeKey extends CacheKey {
      final long offset;
      final long length;

      DataRangeKey(long offset, long length) {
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
          copyFromChannel(channel, buffer, 0L, length);
          success = true;
          return buffer;
        } finally {
          if (!success) {
            buffer.close();
          } else {
            metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_HITS()).add(1L);
            metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_HITS_SIZE()).add(length);
            metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_READ_TIME())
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
        metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_MISSES()).add(1L);
        metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_MISSES_SIZE()).add(bytes);
      }
    }
  }

  private static final class CachedCopy implements AutoCloseable {
    final SeekableByteChannel channel;
    final long length;
    final long outputOffset;

    CachedCopy(SeekableByteChannel channel, long length, long outputOffset) {
      this.channel = channel;
      this.length = length;
      this.outputOffset = outputOffset;
    }

    @Override
    public void close() throws IOException {
      channel.close();
    }
  }

  private static final Comparator<CopyRange> BY_INPUT_THEN_OUTPUT =
      Comparator.comparingLong(CopyRange::getInputOffset)
          .thenComparingLong(CopyRange::getOutputOffset);

  private final RapidsInputFile delegate;
  private final FileCache cache;
  private final Map<String, GpuMetric> metrics;
  private final GpuMetric dataRangeHits;
  private final GpuMetric dataRangeHitsSize;
  private final GpuMetric dataRangeReadTime;
  private final GpuMetric dataRangeMisses;
  private final GpuMetric dataRangeMissesSize;

  public CachedRapidsInputFile(RapidsInputFile delegate, Map<String, GpuMetric> metrics) {
    this(delegate, FileCache.get(), metrics);
  }

  public CachedRapidsInputFile(
      RapidsInputFile delegate,
      FileCache cache,
      Map<String, GpuMetric> metrics) {
    this.delegate = Objects.requireNonNull(delegate, "delegate can't be null");
    this.cache = Objects.requireNonNull(cache, "cache can't be null");
    this.metrics = Objects.requireNonNull(metrics, "metrics can't be null");
    this.dataRangeHits = metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_HITS());
    this.dataRangeHitsSize =
        metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_HITS_SIZE());
    this.dataRangeReadTime =
        metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_READ_TIME());
    this.dataRangeMisses = metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_MISSES());
    this.dataRangeMissesSize =
        metricOrNoop(metrics, GpuMetric$.MODULE$.FILECACHE_DATA_RANGE_MISSES_SIZE());
  }

  public static CachedRapidsInputFile wrap(
      RapidsInputFile inputFile,
      Map<String, GpuMetric> metrics) {
    if (inputFile instanceof CachedRapidsInputFile) {
      return (CachedRapidsInputFile) inputFile;
    }
    return new CachedRapidsInputFile(inputFile, metrics);
  }

  public static CachedRapidsInputFile wrap(
      RapidsInputFile inputFile,
      FileCache cache,
      Map<String, GpuMetric> metrics) {
    if (inputFile instanceof CachedRapidsInputFile) {
      return (CachedRapidsInputFile) inputFile;
    }
    return new CachedRapidsInputFile(inputFile, cache, metrics);
  }

  public RapidsInputFile getDelegate() {
    return delegate;
  }

  /**
   * Returns a cached {@code HostMemoryBuffer} for {@code key}, or invokes {@code loader} on miss
   * and populates {@code FileCache} before returning the buffer.
   */
  public HostMemoryBuffer getOrLoad(
      CacheKey key,
      IOSupplier<HostMemoryBuffer> loader) throws IOException {
    Objects.requireNonNull(key, "key can't be null");
    Objects.requireNonNull(loader, "loader can't be null");
    HostMemoryBuffer hit = key.get(cache, delegate, metrics);
    if (hit != null) {
      return hit;
    }
    Option<FileCacheStartedToken> tokenOpt = key.startCache(cache, delegate);
    FileCacheStartedToken token = tokenOpt.isDefined() ? tokenOpt.get() : null;
    boolean needCancel = token != null;
    HostMemoryBuffer loaded = null;
    boolean returnLoaded = false;
    try {
      loaded = loader.get();
      long len = loaded.getLength();
      key.recordMiss(metrics, len);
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
  public SeekableInputStream open() throws IOException {
    return delegate.open();
  }

  @Override
  public void readTail(long length, HostMemoryBuffer output) throws IOException {
    delegate.readTail(length, output);
  }

  @Override
  public void readVectored(HostMemoryBuffer output, List<CopyRange> ranges) throws IOException {
    if (ranges.isEmpty()) {
      return;
    }
    List<CopyRange> remoteRanges = new ArrayList<>(ranges.size());
    List<CachedCopy> cachedRanges = new ArrayList<>(ranges.size());
    try {
      for (CopyRange range : ranges) {
        if (range.getLength() > 0) {
          Option<SeekableByteChannel> chOpt =
              cache.getDataRangeChannel(delegate, range.getInputOffset(), range.getLength());
          if (chOpt.isDefined()) {
            cachedRanges.add(
                new CachedCopy(chOpt.get(), range.getLength(), range.getOutputOffset()));
          } else {
            remoteRanges.add(range);
          }
        }
      }
      for (CachedCopy cached : cachedRanges) {
        long startNs = System.nanoTime();
        try {
          copyFromChannel(cached.channel, output, cached.outputOffset, cached.length);
        } finally {
          dataRangeHits.add(1L);
          dataRangeHitsSize.add(cached.length);
          dataRangeReadTime.add(System.nanoTime() - startNs);
        }
      }
    } finally {
      closeAll(cachedRanges);
    }

    if (!remoteRanges.isEmpty()) {
      // Coalesce contiguous remote misses for fewer remote reads, then cache each original range
      // individually under its own (offset, length) key so future single-range reads still hit.
      List<CopyRange> coalesced = coalesceRemoteRanges(remoteRanges);
      delegate.readVectored(output, coalesced);
      for (CopyRange range : remoteRanges) {
        dataRangeMisses.add(1L);
        dataRangeMissesSize.add(range.getLength());
        Option<FileCacheStartedToken> tokenOpt =
            cache.startDataRangeCache(delegate, range.getInputOffset(), range.getLength());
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

  /**
   * Coalesces remote ranges only when both input and output offsets are strictly contiguous,
   * preventing overwrites across gaps (such as cached ranges or out-of-order output slots).
   */
  static List<CopyRange> coalesceRemoteRanges(List<CopyRange> ranges) {
    if (ranges.size() <= 1) {
      return ranges;
    }
    List<CopyRange> sorted = new ArrayList<>(ranges);
    sorted.sort(BY_INPUT_THEN_OUTPUT);

    List<CopyRange> coalesced = new ArrayList<>(sorted.size());
    CopyRange first = sorted.get(0);
    long curInStart = first.getInputOffset();
    long curOutStart = first.getOutputOffset();
    long curLen = first.getLength();
    CopyRange curOriginal = first;

    for (int i = 1; i < sorted.size(); i++) {
      CopyRange next = sorted.get(i);
      long nextIn = next.getInputOffset();
      long nextOut = next.getOutputOffset();
      long nextLen = next.getLength();
      if (nextIn == curInStart + curLen
          && nextOut == curOutStart + curLen
          && curLen <= Long.MAX_VALUE - nextLen) {
        curLen += nextLen;
        curOriginal = null;
      } else {
        coalesced.add(curOriginal != null
            ? curOriginal
            : new CopyRange(curInStart, curLen, curOutStart));
        curInStart = nextIn;
        curOutStart = nextOut;
        curLen = nextLen;
        curOriginal = next;
      }
    }
    coalesced.add(curOriginal != null
        ? curOriginal
        : new CopyRange(curInStart, curLen, curOutStart));
    return coalesced;
  }

  private static GpuMetric metricOrNoop(Map<String, GpuMetric> metrics, String name) {
    Option<GpuMetric> metric = metrics.get(name);
    return metric.isDefined() ? metric.get() : NoopMetric$.MODULE$;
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

  private static void closeAll(List<CachedCopy> copies) throws IOException {
    IOException firstFailure = null;
    for (CachedCopy copy : copies) {
      try {
        copy.close();
      } catch (IOException failure) {
        if (firstFailure == null) {
          firstFailure = failure;
        } else {
          firstFailure.addSuppressed(failure);
        }
      }
    }
    if (firstFailure != null) {
      throw firstFailure;
    }
  }
}
