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

import com.nvidia.spark.rapids.gsm.GsmPools;
import com.nvidia.spark.rapids.gsm.GsmUtil;

import ai.rapids.cudf.HostMemoryBuffer;

import java.io.Closeable;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.OpenOption;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.BasicFileAttributeView;
import java.nio.file.attribute.FileTime;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.logging.Logger;

/**
 * Writes compressed blocks to the batches' {@code .cdata} files on a pool of drain threads
 * ({@code spark.cudf.gsm.diskSinkThreads}), so compressor threads do not wait on disk. A
 * compressed partition is served from memory as soon as it is published, and from its file once
 * it is written and the eviction queue has evicted it from memory.
 *
 * <p>A group append is one compress group's blocks, appended back to back to one file. The
 * caller hands it to {@code #submitAppend} with one reference per block for the write. A drain
 * thread writes it, releases those references, and reports the outcome to the caller's
 * {@code DrainListener}. The caller keeps its own references (the compressed-mem slots) and does
 * the store bookkeeping in the listener.
 *
 * <p>Each open file has a write lock ({@code OpenFile}), so a file takes one group append at a
 * time. Without {@code spark.cudf.gsm.diskSink.perFileQueue} the pool has one FIFO queue. A
 * batch's appends are queued back to back, and the threads that take them wait on that file's lock
 * (GsmWriteBench, 8 drives: about 95% of drain-thread time waiting, about 6 writes in progress
 * out of 128 threads). With perFileQueue, appends are queued per file and at most one thread
 * runs a file's queue at a time, so drain threads do not wait on the lock and the pool writes as
 * many files at once as have appends queued.
 *
 * <p>With {@code spark.cudf.gsm.diskSink.directIO}, files are opened O_DIRECT
 * ({@code com.sun.nio.file.ExtendedOpenOption.DIRECT}, JDK 10+, looked up by reflection so the
 * module still builds for Java 8). A group append is copied into a per-thread staging buffer
 * aligned to {@code #DIRECT_ALIGN}, zero-padded to a multiple of it, and written at an aligned
 * offset.
 * The file's next offset advances by the padded length, so every group starts aligned. The
 * padding is never read, because readers use the recorded block offsets.
 */
public class GsmDiskSink implements Closeable {

    private static final Logger LOG = Logger.getLogger(GsmDiskSink.class.getName());

    /** O_DIRECT alignment of the buffer address, file offset and length. 4096 B covers drives
     *  with 512 B logical or 4096 B physical sectors, and 4096 B ext4 blocks. */
    static final int DIRECT_ALIGN = 4096;

    /** ExtendedOpenOption.DIRECT, or null below JDK 10. */
    private static final OpenOption DIRECT_OPTION = lookupDirectOption();

    /** How long {@code #close} waits for running drains before interrupting them. */
    private static final long CLOSE_WAIT_SECONDS = 5L;

    /** A directIO staging buffer's capacity is rounded up to this, so a thread reallocates
     *  rarely. */
    private static final long STAGING_ROUND_BYTES = GsmUtil.mibToBytes(1);

    /** How far ahead of now {@code #setFutureAtime} puts a file's atime. */
    private static final long FUTURE_ATIME_AHEAD_MS = TimeUnit.HOURS.toMillis(1);

    // ---- Settings ----

    private final boolean perFileQueue;
    private final boolean directIO;

    /** directIO without the staging copy: each block is written from its own buffer, which
     *  must be DIRECT_ALIGN-aligned and hold its length padded to DIRECT_ALIGN. */
    private final boolean zeroCopy;

    /** {@code spark.cudf.gsm.disk.futureAtime}, see {@code #setFutureAtime}. */
    private final boolean futureAtime;

    // ---- Drain pool and queues ----

    /** The drain threads. Without perFileQueue, {@code #enqueue} hands each group append to this
     *  pool directly. With perFileQueue, {@code #enqueue} adds the group append to its file's
     *  {@code FileQueue}, and the pool runs one {@code #drainFile} task per file with appends
     *  queued, which runs that file's appends one after another. */
    private final ExecutorService pool;

    /** Per-file append queues (perFileQueue only). A queue is removed when it empties. */
    private final ConcurrentHashMap<File, FileQueue> fileQueues = new ConcurrentHashMap<>();

    /** Set first in {@code #close}. {@code #submitAppend} fails an append once it is set, so
     *  close can find and fail every append that will not run. */
    private volatile boolean closed;

    /** Read-held by {@code #submitAppend} across its {@code closed} check and pool submit;
     *  write-held by {@code #close} to set {@code closed} and shut the pool down. A submit then
     *  never reaches a shut-down pool. */
    private final ReentrantReadWriteLock closeLock = new ReentrantReadWriteLock();

    /** A file's queued appends. Guarded by this object's monitor. */
    private static final class FileQueue {
        final ArrayDeque<Runnable> tasks = new ArrayDeque<>();

        /** True while a {@code #drainFile} task is running this queue. */
        boolean running;
    }

    // ---- Open files ----

    /** Open channel per .cdata file, reused across appends and closed by
     *  {@code #forceIfExists}. Get-or-create and remove run under this map's monitor. */
    private final ConcurrentHashMap<File, OpenFile> channelCache = new ConcurrentHashMap<>();

    /** An open .cdata file. Its monitor is the file's write lock. */
    private static final class OpenFile {
        final FileChannel ch;

        /** Offset of the next append. Guarded by this object's monitor. */
        long nextOffset;

        OpenFile(FileChannel ch) {
            this.ch = ch;
        }
    }

    // ---- directIO staging ----

    /** Per drain thread, a staging buffer DIRECT_ALIGN bytes larger than needed, so an aligned
     *  start fits in it. The thread frees it as it exits ({@code #freeStaging}). */
    private final ThreadLocal<HostMemoryBuffer> directStaging = new ThreadLocal<>();

    /** Staging buffers allocated and not yet freed. */
    private final AtomicInteger stagingBuffers = new AtomicInteger();

    public GsmDiskSink(int threadCount, boolean futureAtime,
                        boolean perFileQueue, boolean directIO) {
        this(threadCount, futureAtime, perFileQueue, directIO, false);
    }

    /** {@code zeroCopy} applies with {@code directIO} only. */
    public GsmDiskSink(int threadCount, boolean futureAtime,
                        boolean perFileQueue, boolean directIO, boolean zeroCopy) {
        if (directIO && DIRECT_OPTION == null) {
            LOG.warning("[GSM] diskSink.directIO requested but ExtendedOpenOption.DIRECT is not "
                + "available (needs JDK 10+), writing through the page cache");
        }
        this.perFileQueue = perFileQueue;
        this.directIO = directIO && DIRECT_OPTION != null;
        this.zeroCopy = this.directIO && zeroCopy;
        this.futureAtime = futureAtime;
        this.pool = GsmPools.newFixed(threadCount, "gsm-drain", this::freeStaging);
    }

    /** Alignment a block's buffer needs for {@code #submitAppend}: DIRECT_ALIGN with zeroCopy
     *  (and its buffer must hold its length padded to it), else 1. */
    public int blockAlignment() {
        return zeroCopy ? DIRECT_ALIGN : 1;
    }

    /** Bytes a block of {@code len} takes in the file: block i of a group starts at
     *  {@code firstOffset + sum(fileLength(lens[0..i)))}. */
    long fileLength(int len) {
        return zeroCopy ? GsmUtil.alignUp(len, DIRECT_ALIGN) : len;
    }

    // ---- Submitting group appends ----

    /**
     * Append {@code blocks[0..n)} back to back to {@code file} on a drain thread, then call
     * {@code listener}. Takes ownership of one reference per block and releases it after the
     * write, or on failure. Appends to one file are not ordered (each reports its own offset).
     */
    public void submitAppend(File file, HostMemoryBuffer[] blocks, int[] lens, int n,
                             DrainListener listener) {
        AppendTask task = new AppendTask(file, blocks, lens, n, listener);
        boolean rejected;
        closeLock.readLock().lock();
        try {
            rejected = closed;
            if (!rejected) {
                enqueue(file, task);
            }
        } finally {
            closeLock.readLock().unlock();
        }

        // Outside the lock, so a listener that calls close does not wait on its own read lock.
        if (rejected) {
            task.reject(new RejectedExecutionException("[GSM] disk sink closed"));
        }
    }

    /** One group append. {@code #reject} reports it failed without running it. */
    private final class AppendTask implements Runnable {
        private final File file;
        private final HostMemoryBuffer[] blocks;
        private final int[] lens;
        private final int n;
        private final DrainListener listener;

        AppendTask(File file, HostMemoryBuffer[] blocks, int[] lens, int n,
                   DrainListener listener) {
            this.file = file;
            this.blocks = blocks;
            this.lens = lens;
            this.n = n;
            this.listener = listener;
        }

        @Override
        public void run() {
            runAppend(file, blocks, lens, n, listener);
        }

        /** Release the block references and report {@code cause} to the listener. */
        void reject(Throwable cause) {
            releaseAll(blocks, n);
            listener.onFailed(cause);
        }
    }

    /** Drain-thread body of one group append: write, release the references, report. */
    private void runAppend(File file, HostMemoryBuffer[] blocks, int[] lens, int n,
                           DrainListener listener) {
        long firstOffset;
        try {
            firstOffset = appendGroup(file, blocks, lens, n);
        } catch (Throwable t) {
            releaseAll(blocks, n);
            listener.onFailed(t);
            return;
        }

        // Release before the listener runs, so with dropLocalAfterDisk the listener's mem-slot
        // drop does the final release.
        releaseAll(blocks, n);
        listener.onWritten(firstOffset);
    }

    private static void releaseAll(HostMemoryBuffer[] blocks, int n) {
        for (int i = 0; i < n; i++) {
            try {
                blocks[i].close();
            } catch (Throwable ignored) {
            }
        }
    }

    /** Run {@code task} on the drain pool. With perFileQueue it goes on the file's queue.
     *  Called with the read lock of {@code closeLock} held and the sink open, so the pool is not
     *  shut down. */
    private void enqueue(File file, AppendTask task) {
        if (!perFileQueue) {

            // execute, not submit: shutdownNow then returns the AppendTask, not a FutureTask.
            pool.execute(task);
            return;
        }
        FileQueue q = fileQueues.computeIfAbsent(file, f -> new FileQueue());
        boolean start;
        synchronized (q) {
            q.tasks.add(task);
            start = !q.running;
            q.running = true;
        }
        if (!start) {
            return;
        }

        // execute, not submit: shutdownNow then returns the DrainFile, so close can fail the
        // appends on its queue even if the queue is no longer in fileQueues.
        pool.execute(new DrainFile(file, q));
    }

    /** Pool task that runs one file queue ({@code #drainFile}). */
    private final class DrainFile implements Runnable {
        private final File file;
        private final FileQueue q;

        DrainFile(File file, FileQueue q) {
            this.file = file;
            this.q = q;
        }

        @Override
        public void run() {
            drainFile(file, q);
        }
    }

    /** Run {@code file}'s queued appends in order until the queue is empty, then remove it. */
    private void drainFile(File file, FileQueue q) {
        while (true) {
            Runnable task;
            synchronized (q) {
                task = q.tasks.poll();
                if (task == null) {
                    q.running = false;

                    // A submitter that took this queue before the remove still adds to it and
                    // starts a DrainFile for it, alongside one for a new queue of the same
                    // file. The file's write lock still serializes their writes, and close
                    // reaches the queue through that DrainFile.
                    fileQueues.remove(file, q);
                    return;
                }
            }
            try {
                task.run();
            } catch (Throwable t) {

                // runAppend reports its own failures. Keep running the file's other appends.
                LOG.warning("[GSM] drain task threw for " + file + ": " + t);
            }
        }
    }

    // ---- Writing ----

    /**
     * Append {@code n} blocks back to back to {@code file} under its write lock. Returns the
     * first block's offset. Block i is at {@code firstOffset + sum(fileLength(lens[0..i)))}.
     * Does not touch block refcounts.
     */
    private long appendGroup(File file, HostMemoryBuffer[] blocks, int[] lens, int n)
            throws IOException {
        ByteBuffer[] slices = new ByteBuffer[n];
        long total = 0L;
        long writeLen;
        ByteBuffer[] toWrite;
        if (zeroCopy) {

            // Each block is written from its own aligned buffer, padded to DIRECT_ALIGN.
            writeLen = 0L;
            for (int i = 0; i < n; i++) {
                int padded = (int) fileLength(lens[i]);
                if ((blocks[i].getAddress() & (DIRECT_ALIGN - 1)) != 0
                        || blocks[i].getLength() < padded) {
                    throw new IOException("zero-copy block " + i + " is not " + DIRECT_ALIGN
                        + "-aligned or shorter than " + padded + " bytes");
                }
                slices[i] = blocks[i].asByteBuffer(0, padded);
                total += lens[i];
                writeLen += padded;
            }
            toWrite = slices;
        } else {
            for (int i = 0; i < n; i++) {
                slices[i] = blocks[i].asByteBuffer(0, lens[i]);
                total += lens[i];
            }

            // With directIO the group is one aligned, padded buffer, and the file advances by
            // the padded length.
            toWrite = directIO ? new ByteBuffer[] {stageDirect(slices, total)} : slices;
            writeLen = directIO ? GsmUtil.alignUp(total, DIRECT_ALIGN) : total;
        }

        // The lock covers the write, not only the offset reservation. Concurrent pwrites to one
        // inode serialize on the kernel's i_rwsem anyway and lose page-cache write-behind
        // coalescing.
        OpenFile of = openFile(file);
        long writeOffset;
        synchronized (of) {
            writeOffset = of.nextOffset;
            long pos = writeOffset;
            if (zeroCopy) {

                // One gathering write per group (pwritev): the channel position is only used
                // under this file's lock.
                of.ch.position(pos);
                long target = pos + writeLen;
                while (pos < target) {
                    long w = of.ch.write(toWrite);
                    if (w <= 0) {
                        break;
                    }
                    pos += w;
                }
            } else {
                for (ByteBuffer buf : toWrite) {
                    while (buf.hasRemaining()) {
                        int w = of.ch.write(buf, pos);
                        if (w <= 0) {
                            break;
                        }
                        pos += w;
                    }
                }
            }
            if (pos - writeOffset < writeLen) {
                throw new IOException("group append short write: "
                    + (writeLen - (pos - writeOffset)) + " of " + writeLen + " for " + file);
            }
            of.nextOffset = writeOffset + writeLen;
        }
        return writeOffset;
    }

    /** Copy {@code slices} into this thread's staging buffer at an aligned address and zero-pad
     *  to a multiple of DIRECT_ALIGN. Returns the padded view, valid until this thread's next
     *  group append. */
    private ByteBuffer stageDirect(ByteBuffer[] slices, long total) throws IOException {
        long padded = GsmUtil.alignUp(total, DIRECT_ALIGN);
        if (padded > Integer.MAX_VALUE - DIRECT_ALIGN) {
            throw new IOException(
                "group append of " + total + " bytes too large for a direct write");
        }
        HostMemoryBuffer staging = directStaging.get();
        if (staging == null || staging.getLength() < padded + DIRECT_ALIGN) {
            freeStaging();

            long capacity = GsmUtil.alignUp(padded + DIRECT_ALIGN, STAGING_ROUND_BYTES);
            staging = HostMemoryBuffer.allocateRaw(capacity);
            stagingBuffers.incrementAndGet();
            directStaging.set(staging);
        }
        long alignOff = (-staging.getAddress()) & (DIRECT_ALIGN - 1);
        ByteBuffer buf = staging.asByteBuffer(alignOff, (int) padded);
        for (ByteBuffer slice : slices) {
            buf.put(slice);
        }
        if (padded > total) {
            staging.setMemory(alignOff + total, padded - total, (byte) 0);
        }
        buf.clear();
        return buf;
    }

    /** Free this thread's staging buffer, if it has one. Each drain thread runs this as it
     *  exits, so a buffer is freed only by the thread that writes from it. */
    private void freeStaging() {
        HostMemoryBuffer staging = directStaging.get();
        if (staging != null) {
            directStaging.remove();
            stagingBuffers.decrementAndGet();
            staging.close();
        }
    }

    /** Staging buffers allocated and not yet freed. */
    int stagingBuffers() {
        return stagingBuffers.get();
    }

    // ---- Files ----

    /** The open channel for {@code file}, opened on first use (O_DIRECT with directIO).
     *
     *  @throws IOException if the cached channel is closed. An interrupted write closes it, and
     *      a reopened channel would not know the file's next offset. */
    private OpenFile openFile(File file) throws IOException {
        synchronized (channelCache) {
            OpenFile of = channelCache.get(file);
            if (of != null && !of.ch.isOpen()) {
                throw new IOException("[GSM] channel for " + file
                    + " is closed, an earlier write was interrupted");
            }
            if (of == null) {
                of = new OpenFile(directIO
                    ? FileChannel.open(file.toPath(), StandardOpenOption.CREATE,
                        StandardOpenOption.WRITE, DIRECT_OPTION)
                    : FileChannel.open(file.toPath(), StandardOpenOption.CREATE,
                        StandardOpenOption.WRITE));
                channelCache.put(file, of);
                if (futureAtime) {
                    setFutureAtime(file);
                }
            }
            return of;
        }
    }

    /** Put {@code file}'s atime {@code FUTURE_ATIME_AHEAD_MS} ahead. Later appends move mtime
     *  and ctime to now, which stays below it, so a relatime mount does not update atime when
     *  the file is read (sendfile on a serve event loop). That update takes an ext4 journal
     *  handle and waits in do_get_write_access while the journal is busy with map-output writes
     *  and fsyncs. A failure only loses the optimization. */
    private static void setFutureAtime(File file) {
        try {
            Files.getFileAttributeView(file.toPath(), BasicFileAttributeView.class)
                .setTimes(null,
                    FileTime.fromMillis(System.currentTimeMillis() + FUTURE_ATIME_AHEAD_MS), null);
        } catch (Throwable ignored) {
        }
    }

    /** fsync and close a batch's .cdata file, once per batch at finalize. Readers do not wait
     *  for it, because a block is served once its write returns. If the file is not open here
     *  but exists, it is opened only to fsync it. The channel is closed even if the fsync fails.
     *
     *  @throws java.io.IOException if the fsync fails, or if the cached channel is closed (an
     *      interrupted write closed it, so the fsync cannot run on it) */
    public void forceIfExists(File file) throws IOException {
        if (file == null) {
            return;
        }
        OpenFile cached;
        synchronized (channelCache) {
            cached = channelCache.remove(file);
        }
        if (cached != null) {

            // The write lock waits for a group append still writing to the file.
            synchronized (cached) {
                try (FileChannel ch = cached.ch) {
                    if (!ch.isOpen()) {
                        throw new IOException("[GSM] channel for " + file
                            + " is closed, an earlier write was interrupted; not fsynced");
                    }
                    force(ch);
                }
            }
        } else if (file.exists()) {
            try (RandomAccessFile raf = new RandomAccessFile(file, "rw");
                 FileChannel ch = raf.getChannel()) {
                force(ch);
            }
        }
    }

    /** fsync {@code ch}'s data. Overridden by tests to fail it. */
    protected void force(FileChannel ch) throws IOException {
        ch.force(false);
    }

    /** {@code ExtendedOpenOption.DIRECT}, looked up by reflection so the module builds for
     *  Java 8. Null when it is not available. */
    private static OpenOption lookupDirectOption() {
        try {
            Class<?> c = Class.forName("com.sun.nio.file.ExtendedOpenOption");
            return (OpenOption) c.getField("DIRECT").get(null);
        } catch (Throwable t) {
            return null;
        }
    }

    // ---- Close ----

    /** Stop the drain pool, fail every append that will not run, and close the open files.
     *  Every append's listener hears exactly one outcome. Each drain thread frees its directIO
     *  staging buffer as it exits, which for a thread still running past the wait is after
     *  close returns.
     *
     *  @throws java.lang.RuntimeException the first exception a listener threw from
     *      {@code onFailed}, with later ones suppressed, after every append is failed and the
     *      files are closed */
    @Override
    public void close() {
        closeLock.writeLock().lock();
        try {
            closed = true;
            pool.shutdown();
        } finally {
            closeLock.writeLock().unlock();
        }
        List<Runnable> dropped = Collections.emptyList();
        try {
            if (!pool.awaitTermination(CLOSE_WAIT_SECONDS, TimeUnit.SECONDS)) {
                LOG.warning("[GSM] drain pool did not terminate in " + CLOSE_WAIT_SECONDS
                    + "s, forcing");
                dropped = pool.shutdownNow();
            }
        } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
            dropped = pool.shutdownNow();
        }

        // Appends that will not run report onFailed, so their writes finalize. With
        // perFileQueue they are still on their file's queue: each is taken under the queue's
        // lock, so a drainFile still running either took it already or never will.
        RejectedExecutionException cause =
            new RejectedExecutionException("[GSM] disk sink closed");
        Throwable failure = null;
        for (Runnable r : dropped) {
            if (r instanceof AppendTask) {
                failure = reject((AppendTask) r, cause, failure);
            } else if (r instanceof DrainFile) {
                failure = rejectQueued(((DrainFile) r).q, cause, failure);
            }
        }
        for (FileQueue q : fileQueues.values()) {
            failure = rejectQueued(q, cause, failure);
        }
        fileQueues.clear();
        for (OpenFile of : channelCache.values()) {
            try {
                of.ch.close();
            } catch (Throwable ignored) {
            }
        }
        channelCache.clear();
        if (failure instanceof RuntimeException) {
            throw (RuntimeException) failure;
        }
        if (failure instanceof Error) {
            throw (Error) failure;
        }
        if (failure != null) {
            throw new IllegalStateException("[GSM] a drain listener failed during close",
                failure);
        }
    }

    /** Fail every append on {@code q}. Returns {@code failure} with any listener exception
     *  added (see {@code #reject}). */
    private static Throwable rejectQueued(FileQueue q, Throwable cause, Throwable failure) {
        List<Runnable> left;
        synchronized (q) {
            left = new ArrayList<>(q.tasks);
            q.tasks.clear();
        }
        for (Runnable r : left) {
            failure = reject((AppendTask) r, cause, failure);
        }
        return failure;
    }

    /** Fail {@code task}. A listener exception becomes the returned failure, or is suppressed
     *  into {@code failure}, so close still fails the other appends and closes the files. */
    private static Throwable reject(AppendTask task, Throwable cause, Throwable failure) {
        try {
            task.reject(cause);
        } catch (Throwable t) {
            if (failure == null) {
                return t;
            }
            failure.addSuppressed(t);
        }
        return failure;
    }
}
