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

/**
 * Outcome of one {@code GsmDiskSink#submitAppend}. Exactly one method is called, on the drain
 * thread, or on the submitting thread when the sink is closed. The references the append was
 * given are released before it is called.
 */
public interface DrainListener {

    /** The blocks are in the file. Block i is at
     *  {@code firstOffset + sum(GsmDiskSink.fileLength(lens[0..i)))}.
     *  {@code submitNs}, {@code startNs} and {@code endNs} are when the append was submitted,
     *  started and finished. {@code writeNs} is the time in the write calls, without the lock
     *  wait. */
    void onWritten(long firstOffset, long submitNs, long startNs, long endNs, long writeNs);

    /** The write failed, or the sink was closed before it ran. */
    void onFailed(Throwable cause);
}
