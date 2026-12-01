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

import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.spark.util.SerializableConfiguration;
import scala.Option;

import java.io.IOException;
import java.net.URI;
import java.util.Objects;

/**
 * Hadoop-backed FileIO using the job's filesystem configuration.
 */
public class HadoopFileIO implements RapidsFileIO {
    // Preserve instances serialized by the SQL plugin before this class moved to FileIO.
    private static final long serialVersionUID = 8083356750845075727L;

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
    public RapidsInputFile newInputFile(Path path) throws IOException {
        return newInputFile(path, HadoopCloudReadSupport.current());
    }

    RapidsInputFile newInputFile(Path path, HadoopCloudReadSupport cloud) throws IOException {
        URI uri = path.toUri();
        String scheme = uri.getScheme();
        Configuration conf = hadoopConf.value();
        if (scheme != null && scheme.startsWith("s3")) {
            Option<HadoopCloudReadSupport.RangeReader> reader = cloud.s3Reader(uri, conf);
            if (reader.isDefined()) {
                return new S3InputFile(path, conf, reader.get());
            }
        } else if ("gs".equals(scheme) || "gcs".equals(scheme)) {
            Option<HadoopCloudReadSupport.RangeReader> reader = cloud.gcsReader(uri, conf);
            if (reader.isDefined()) {
                return new GCSInputFile(path, conf, reader.get());
            }
        }
        return HadoopInputFile.create(path, conf);
    }

    @Override
    public HadoopOutputFile newOutputFile(String path) throws IOException {
        Objects.requireNonNull(path, "path can't be null");
        return HadoopOutputFile.create(new Path(path), hadoopConf.value());
    }
}
