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

import java.io.File;
import java.util.concurrent.ConcurrentHashMap;

import org.apache.spark.network.shuffle.ExecutorDiskUtils;

/**
 * Resolves and removes the on-disk paths of GSM map output.
 *
 * <p>Files go into the {@code DiskBlockManager} dirs the executor registered
 * ({@code #registerExecutorDirs}), at the path its {@code DiskBlockManager} would use
 * ({@code ExecutorDiskUtils#getFilePath}). YARN deletes those dirs at app end. An unregistered
 * (app, exec) fails. There is no fallback dir.
 *
 * <p>The NodeManager user must be able to write the executor's dirs. That holds when the
 * NodeManager and the containers run as the same OS user. Under secure YARN with
 * {@code LinuxContainerExecutor}, writes can fail with {@code AccessDeniedException}.
 */
public final class GsmFileManager {

    /** An executor's registered DiskBlockManager roots and sub-directory count. */
    private static final class ExecutorDirs {
        final String[] localDirs;
        final int subDirsPerLocalDir;
        ExecutorDirs(String[] localDirs, int subDirsPerLocalDir) {
            this.localDirs = localDirs;
            this.subDirsPerLocalDir = subDirsPerLocalDir;
        }
    }

    // appId -> (execId -> dirs). Registered on the caller's threads, read on compressor and
    // drain threads.
    private final ConcurrentHashMap<String, ConcurrentHashMap<String, ExecutorDirs>> executorDirs =
        new ConcurrentHashMap<>();

    public GsmFileManager() {
    }

    /** Record the dirs an executor registered. Null/empty is ignored. */
    public void registerExecutorDirs(String appId, String execId, String[] dirs,
                                     int subDirsPerLocalDir) {
        if (appId == null || execId == null || dirs == null || dirs.length == 0) {
            return;
        }
        executorDirs.computeIfAbsent(appId, k -> new ConcurrentHashMap<>())
            .put(execId, new ExecutorDirs(dirs.clone(), subDirsPerLocalDir));
    }

    /** Forget an app's registration. Files are left to the dirs' owner (YARN appcache cleanup,
     *  or the local-mode DiskBlockManager on stop), as with Spark's external shuffle service. */
    void removeApp(String appId) {
        executorDirs.remove(appId);
    }

    /** Registered dirs for (app, exec), or null if unregistered or the app was removed. */
    private ExecutorDirs lookup(String appId, String execId) {
        ConcurrentHashMap<String, ExecutorDirs> perExec = executorDirs.get(appId);
        return perExec == null ? null : perExec.get(execId);
    }

    private static String cdataName(int shuffleId, long mapId, int batchIndex) {
        return "shuffle_" + shuffleId + "_" + mapId + "_b" + batchIndex + ".cdata";
    }

    /** Where the executor's DiskBlockManager would put {@code filename}. */
    private static File sparkPath(ExecutorDirs d, String filename) {
        return new File(ExecutorDiskUtils.getFilePath(d.localDirs, d.subDirsPerLocalDir, filename));
    }

    /** Path to the per-(map,batch) .cdata file; creates its sub-directory.
     *  @throws java.lang.IllegalStateException if the executor never registered its dirs */
    File partFileCompressedBatch(String appId, String execId, int shuffleId,
                                 long mapId, int batchIndex) {
        ExecutorDirs d = lookup(appId, execId);
        if (d == null) {
            throw new IllegalStateException(
                "GSM: no shuffle dirs registered for app=" + appId + " exec=" + execId
                + "; the executor did not report its DiskBlockManager dirs "
                + "(registerExecutorDirs)");
        }
        File f = sparkPath(d, cdataName(shuffleId, mapId, batchIndex));
        f.getParentFile().mkdirs();
        return f;
    }

    /** Delete a map's .cdata files. No-op once the app is removed (YARN / the executor own
     *  the dirs then). */
    void unlinkCdataFiles(String appId, String execId, int shuffleId,
                           long mapId, int[] batchIndices) {
        if (batchIndices == null) {
            return;
        }
        ExecutorDirs d = lookup(appId, execId);
        if (d == null) {
            return;
        }
        for (int b : batchIndices) {
            File f = sparkPath(d, cdataName(shuffleId, mapId, b));
            if (f.exists()) {
                f.delete();
            }
        }
    }
}
