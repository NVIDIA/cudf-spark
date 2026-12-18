/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids.fileio.hadoop;

import com.nvidia.spark.rapids.fileio.RapidsInputFiles;
import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.spark.TaskContext;
import org.apache.spark.sql.rapids.GpuTaskMetrics;
import org.apache.spark.util.SerializableConfiguration;

import java.io.IOException;
import java.util.Objects;

/**
 * Implementation {@code RapidsFileIO} using the hadoop file system.
 * <br/>
 */
public class HadoopFileIO implements RapidsFileIO {
    private final SerializableConfiguration hadoopConf;

    public HadoopFileIO(Configuration hadoopConf) {
        Objects.requireNonNull(hadoopConf, "hadoopConf can't be null");
        this.hadoopConf = new SerializableConfiguration(hadoopConf);
    }

    @Override
    public RapidsInputFile newInputFile(String path) throws IOException {
        return this.newInputFile(new Path(path));
    }

    @Override
    public RapidsInputFile newInputFile(String path, long length) throws IOException {
        return this.newInputFile(new Path(path), length);
    }

    @Override
    public RapidsInputFile newInputFile(Path path) throws IOException {
        return createInputFile(path, -1L);
    }

    @Override
    public RapidsInputFile newInputFile(Path path, long length) throws IOException {
        if (length < 0) {
            throw new IllegalArgumentException("File length must be non-negative: " + length);
        }
        return createInputFile(path, length);
    }

    private RapidsInputFile createInputFile(Path path, long length) throws IOException {
        String scheme = path.toUri().getScheme();
        if (scheme != null && scheme.startsWith("s3")) {
            if (RapidsInputFiles.isS3PerfEnabled()) {
                return length >= 0
                        ? S3InputFile.create(path, hadoopConf.value(), length)
                        : S3InputFile.create(path, hadoopConf.value());
            }
            if (TaskContext.get() != null) {
                GpuTaskMetrics.get().recordPerfioS3BackendOnce();
            }
        }
        if (scheme != null && (scheme.equals("gs") || scheme.equals("gcs")) &&
                RapidsInputFiles.isGCSPerfEnabled()) {
            return length >= 0
                    ? GCSInputFile.create(path, hadoopConf.value(), length)
                    : GCSInputFile.create(path, hadoopConf.value());
        }
        return length >= 0
                ? HadoopInputFile.create(path, hadoopConf.value(), length)
                : HadoopInputFile.create(path, hadoopConf.value());
    }

    @Override
    public HadoopOutputFile newOutputFile(String path) throws IOException {
        Objects.requireNonNull(path, "path can't be null");
        Path outputPath = new Path(path);
        String scheme = outputPath.toUri().getScheme();
        if (isPerfIOS3OutputScheme(scheme) && RapidsInputFiles.isS3PerfEnabled()) {
            return new PerfIOOutputFile(outputPath, hadoopConf.value());
        }
        return HadoopOutputFile.create(outputPath, hadoopConf.value());
    }

    static boolean isPerfIOS3OutputScheme(String scheme) {
        return "s3".equalsIgnoreCase(scheme) || "s3a".equalsIgnoreCase(scheme);
    }
}
