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

package com.nvidia.spark.rapids.gsm;

import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Factory for every GSM server thread and thread pool. Every thread is a daemon thread.
 */
public final class GsmPools {

    private GsmPools() {}

    /** An unstarted daemon thread named {@code threadName} that runs {@code body}. */
    public static Thread newThread(String threadName, Runnable body) {
        Thread t = new Thread(body, threadName);
        t.setDaemon(true);
        return t;
    }

    /** A fixed pool of {@code threads} daemon threads named {@code threadName-1..N}. */
    public static ThreadPoolExecutor newFixed(int threads, String threadName) {
        return newFixed(threads, threadName, null);
    }

    /** {@code #newFixed(int, String)}, where each thread runs {@code onThreadExit}, if not
     *  null, as its last step before it exits. */
    public static ThreadPoolExecutor newFixed(int threads, String threadName,
                                              Runnable onThreadExit) {
        AtomicInteger threadId = new AtomicInteger();
        return new ThreadPoolExecutor(threads, threads, 0L, TimeUnit.MILLISECONDS,
            new LinkedBlockingQueue<Runnable>(),
            r -> newThread(threadName + "-" + threadId.incrementAndGet(),
                onThreadExit == null ? r : () -> {
                    try {
                        r.run();
                    } finally {
                        onThreadExit.run();
                    }
                }));
    }
}
