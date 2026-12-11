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
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.SeekableInputStream;

/**
 * A {@code RapidsInputFile} wrapper that transparently caches {@code readVectored} byte ranges
 * through a caller-supplied {@code RangeCache}.
 */
public final class CachedRapidsInputFile implements RapidsInputFile {

  /** Pluggable byte-range cache backend (implemented in sql-plugin over FileCache). */
  public interface RangeCache {
    /** Returns an open channel positioned at the start of the cached range, or null on miss. */
    SeekableByteChannel getRange(RapidsInputFile file, long offset, long length) throws IOException;

    /** Starts caching a newly fetched range, or returns null if the range is not cached. */
    WriteHandle startCache(RapidsInputFile file, long offset, long length) throws IOException;

    interface WriteHandle {
      void complete(HostMemoryBuffer data) throws IOException;

      void cancel();
    }
  }

  /** Callbacks for recording range cache hits and misses without coupling to SQL metrics. */
  public interface CacheMetrics {
    CacheMetrics NOOP = new CacheMetrics() {
      @Override
      public void onHit(long bytes, long readTimeNs) {}

      @Override
      public void onMiss(long bytes) {}
    };

    void onHit(long bytes, long readTimeNs);

    void onMiss(long bytes);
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

  private final RapidsInputFile delegate;
  private final RangeCache cache;
  private final CacheMetrics metrics;

  public CachedRapidsInputFile(
      RapidsInputFile delegate,
      RangeCache cache,
      CacheMetrics metrics) {
    this.delegate = Objects.requireNonNull(delegate, "delegate can't be null");
    this.cache = Objects.requireNonNull(cache, "cache can't be null");
    this.metrics = Objects.requireNonNull(metrics, "metrics can't be null");
  }

  public static RapidsInputFile wrap(
      RapidsInputFile inputFile,
      RangeCache cache,
      CacheMetrics metrics) {
    if (inputFile instanceof CachedRapidsInputFile) {
      return inputFile;
    }
    return new CachedRapidsInputFile(inputFile, cache, metrics);
  }

  public RapidsInputFile getDelegate() {
    return delegate;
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
          SeekableByteChannel channel =
              cache.getRange(delegate, range.getInputOffset(), range.getLength());
          if (channel != null) {
            cachedRanges.add(
                new CachedCopy(channel, range.getLength(), range.getOutputOffset()));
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
          metrics.onHit(cached.length, System.nanoTime() - startNs);
        }
      }
    } finally {
      closeAll(cachedRanges);
    }

    if (!remoteRanges.isEmpty()) {
      delegate.readVectored(output, remoteRanges);
      for (CopyRange range : remoteRanges) {
        metrics.onMiss(range.getLength());
        RangeCache.WriteHandle handle =
            cache.startCache(delegate, range.getInputOffset(), range.getLength());
        if (handle != null) {
          boolean completed = false;
          try {
            handle.complete(output.slice(range.getOutputOffset(), range.getLength()));
            completed = true;
          } finally {
            if (!completed) {
              handle.cancel();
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
