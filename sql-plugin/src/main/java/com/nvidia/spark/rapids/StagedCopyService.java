/*
 * Copyright (c) 2020-2024, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids;

import ai.rapids.cudf.BaseDeviceMemoryBuffer;
import ai.rapids.cudf.Cuda;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.PinnedMemoryPool;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/** Executor-owned staging. No unpublished cuDF or JNI APIs are required. */
public final class StagedCopyService {
  private static final String PREFIX = "ai.rapids.cudf.pageable.staged.copy.";
  private static final ReentrantReadWriteLock LIFECYCLE = new ReentrantReadWriteLock(true);
  private static final List<Worker> WORKERS = new ArrayList<>();
  private static final ConcurrentLinkedQueue<Worker> AVAILABLE = new ConcurrentLinkedQueue<>();
  private static ExecutorService executor;
  private static volatile boolean toHost;
  private static volatile boolean toDevice;
  private static long chunkSize;
  private static long minSize;
  private static volatile Throwable terminalFailure;
  // A refcount alone cannot prevent the cleaner running after Java reachability is lost.
  private static final List<Object> QUARANTINED = new ArrayList<>();
  private static final AtomicLong D2H_CALLS = new AtomicLong();
  private static final AtomicLong H2D_CALLS = new AtomicLong();

  private StagedCopyService() {}

  private static final class Worker implements AutoCloseable {
    final int deviceId;
    final HostMemoryBuffer buffer;
    final Cuda.Stream stream;

    Worker(long bytes, int device) {
      deviceId = device;
      buffer = PinnedMemoryPool.tryAllocate(bytes);
      if (buffer == null) {
        throw new IllegalStateException("Insufficient pinned pool capacity for staging");
      }
      Cuda.Stream created = null;
      try {
        created = new Cuda.Stream(true);
        stream = created;
      } catch (RuntimeException | Error e) {
        if (created != null) {
          created.close();
        }
        buffer.close();
        throw e;
      }
    }

    @Override
    public void close() {
      try {
        stream.close();
      } finally {
        buffer.close();
      }
    }
  }

  public static void initialize() {
    LIFECYCLE.writeLock().lock();
    try {
      if (!WORKERS.isEmpty()) {
        return;
      }
      boolean enabled = Boolean.getBoolean(PREFIX + "enabled") &&
          !Boolean.getBoolean(PREFIX + "disabled");
      boolean h2d = enabled && !Boolean.getBoolean(PREFIX + "h2d.disabled");
      boolean d2h = enabled && !Boolean.getBoolean(PREFIX + "d2h.disabled");
      if (!h2d && !d2h) {
        return;
      }
      int threads = Integer.getInteger(PREFIX + "threads", 8);
      chunkSize = Long.getLong(PREFIX + "chunk.bytes", 64L * 1024 * 1024);
      minSize = Long.getLong(PREFIX + "min.bytes", 16L * 1024 * 1024);
      if (threads <= 0 || chunkSize <= 0 || minSize < 0) {
        throw new IllegalArgumentException("Invalid staged copy worker/chunk configuration");
      }
      int device = Cuda.getDevice();
      try {
        for (int i = 0; i < threads; i++) {
          WORKERS.add(new Worker(chunkSize, device));
        }
        AVAILABLE.addAll(WORKERS);
        executor = Executors.newFixedThreadPool(threads, task -> {
          Thread thread = new Thread(task, "rapids staged copy");
          thread.setDaemon(true);
          return thread;
        });
      } catch (RuntimeException | Error e) {
        for (Worker worker : WORKERS) {
          try {
            worker.close();
          } catch (RuntimeException | Error cleanup) {
            e.addSuppressed(cleanup);
          }
        }
        AVAILABLE.clear();
        WORKERS.clear();
        throw e;
      }
      terminalFailure = null;
      D2H_CALLS.set(0);
      H2D_CALLS.set(0);
      toHost = d2h;
      toDevice = h2d;
    } finally {
      LIFECYCLE.writeLock().unlock();
    }
  }

  public static boolean isDeviceToHostStagingEnabled() { return toHost; }
  public static boolean isHostToDeviceStagingEnabled() { return toDevice; }
  public static boolean isBelowMinimum(long bytes) {
    return bytes < minSize;
  }

  static boolean hasTerminalFailure() { return terminalFailure != null; }

  static void quarantine(Throwable failure, Object resource) {
    synchronized (QUARANTINED) {
      QUARANTINED.add(resource);
      terminalFailure = failure;
    }
  }

  public static long getDeviceToHostCalls() { return D2H_CALLS.get(); }
  public static long getHostToDeviceCalls() { return H2D_CALLS.get(); }

  public static void shutdown() {
    LIFECYCLE.writeLock().lock();
    try {
      toHost = false;
      toDevice = false;
      if (terminalFailure != null) {
        // Do not let the caller destroy host pools while an undrained DMA may use them.
        throw new IllegalStateException("Cannot release undrained staging resources", terminalFailure);
      }
      if (executor != null) {
        executor.shutdown();
        executor = null;
      }
      AVAILABLE.clear();
      for (Worker worker : WORKERS) {
        worker.close();
      }
      WORKERS.clear();
    } finally {
      LIFECYCLE.writeLock().unlock();
    }
  }

  public static void copyDeviceToPageableHost(HostMemoryBuffer host, long hostOffset,
      BaseDeviceMemoryBuffer device, long deviceOffset, long bytes, Cuda.Stream caller) {
    copy(host, hostOffset, device, deviceOffset, bytes, caller, true);
  }

  public static void copyPageableHostToDevice(BaseDeviceMemoryBuffer device, long deviceOffset,
      HostMemoryBuffer host, long hostOffset, long bytes, Cuda.Stream caller) {
    copy(host, hostOffset, device, deviceOffset, bytes, caller, false);
  }

  private static void checkRange(long offset, long bytes, long size) {
    if (offset < 0 || bytes < 0 || offset > size || bytes > size - offset) {
      throw new IllegalArgumentException("Staged copy range is outside the buffer");
    }
  }

  private static void copy(HostMemoryBuffer host, long hostOffset,
      BaseDeviceMemoryBuffer device, long deviceOffset, long bytes, Cuda.Stream caller,
      boolean d2h) {
    checkRange(hostOffset, bytes, host.getLength());
    checkRange(deviceOffset, bytes, device.getLength());
    LIFECYCLE.readLock().lock();
    try {
      if (!(d2h ? toHost : toDevice)) {
        throw new IllegalStateException("Staged copying is not enabled");
      }
      if (terminalFailure != null) {
        throw new IllegalStateException("Staged copying failed", terminalFailure);
      }
      if (bytes == 0) {
        return;
      }
      if (bytes < minSize) {
        if (d2h) {
          host.copyFromMemoryBuffer(hostOffset, device, deviceOffset, bytes, caller);
        } else {
          device.copyFromHostBuffer(deviceOffset, host, hostOffset, bytes, caller);
        }
        return;
      }
      try (Cuda.Event ready = new Cuda.Event(false, false)) {
        ready.record(caller);
        List<Future<?>> accepted = new ArrayList<>();
        Throwable failure = null;
        AtomicLong next = new AtomicLong();
        long chunks = 1 + (bytes - 1) / chunkSize;
        try {
          for (int i = 0; i < Math.min(chunks, WORKERS.size()); i++) {
            accepted.add(executor.submit(() -> {
              // The shared executor has exactly as many threads as staging buffers. Lease a
              // buffer only while running, so small copies can use any available worker.
              Worker worker = AVAILABLE.remove();
              try {
                // A previous task may have quarantined this bounce buffer after submission.
                if (terminalFailure != null) {
                  throw new IllegalStateException("Staged copying failed", terminalFailure);
                }
                Cuda.setDevice(worker.deviceId);
                worker.stream.waitOn(ready);
                if (!d2h) {
                  // A stream wait orders DMA, not the CPU read of the host source. Its producer
                  // may be an earlier D2H on the caller stream, so wait before the H2H fill too.
                  ready.sync();
                }
                long index;
                while ((index = next.getAndIncrement()) < chunks) {
                  long offset = index * chunkSize;
                  long length = Math.min(chunkSize, bytes - offset);
                  try {
                    if (d2h) {
                      worker.buffer.copyFromMemoryBufferAsync(0, device,
                          deviceOffset + offset, length, worker.stream);
                      worker.stream.sync();
                      host.copyFromHostBuffer(hostOffset + offset, worker.buffer, 0, length);
                    } else {
                      worker.buffer.copyFromHostBuffer(0, host, hostOffset + offset, length);
                      device.copyFromHostBufferAsync(deviceOffset + offset, worker.buffer,
                          0, length, worker.stream);
                      worker.stream.sync();
                    }
                  } catch (RuntimeException | Error error) {
                    try {
                      worker.stream.sync();
                    } catch (RuntimeException | Error syncFailure) {
                      error.addSuppressed(syncFailure);
                      try {
                        Cuda.deviceSynchronize();
                      } catch (RuntimeException | Error deviceFailure) {
                        error.addSuppressed(deviceFailure);
                        // Retain caller allocations as well as bounce buffers after an unsafe DMA.
                        synchronized (QUARANTINED) {
                          host.incRefCount();
                          device.incRefCount();
                          QUARANTINED.add(host);
                          QUARANTINED.add(device);
                          terminalFailure = error;
                        }
                      }
                    }
                    throw error;
                  }
                }
              } finally {
                AVAILABLE.add(worker);
              }
            }));
          }
        } catch (RuntimeException | Error e) {
          failure = e;
        }
        // Never cancel accepted tasks: they still borrow ready and the caller's buffers.
        failure = drain(accepted, failure);
        if (failure != null) {
          if (failure instanceof Error) {
            throw (Error) failure;
          }
          throw new IllegalStateException("Staged copy failed after draining accepted work", failure);
        }
        (d2h ? D2H_CALLS : H2D_CALLS).incrementAndGet();
      }
    } finally {
      LIFECYCLE.readLock().unlock();
    }
  }

  static Throwable drain(List<Future<?>> futures, Throwable failure) {
    boolean interrupted = false;
    for (Future<?> future : futures) {
      boolean done = false;
      while (!done) {
        try {
          future.get();
          done = true;
        } catch (InterruptedException e) {
          interrupted = true;
          if (failure == null) {
            failure = e;
          }
        } catch (ExecutionException e) {
          done = true;
          if (failure == null) {
            failure = e.getCause();
          } else if (failure != e.getCause()) {
            failure.addSuppressed(e.getCause());
          }
        }
      }
    }
    if (interrupted) {
      Thread.currentThread().interrupt();
    }
    return failure;
  }
}
