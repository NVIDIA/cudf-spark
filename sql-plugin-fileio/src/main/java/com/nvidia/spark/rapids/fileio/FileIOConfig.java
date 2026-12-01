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

import com.nvidia.spark.rapids.ShimReflectionUtils;
import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO;
import org.apache.hadoop.conf.Configuration;
import scala.Tuple2;

import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.Serializable;
import java.lang.reflect.Constructor;
import java.lang.reflect.InvocationTargetException;
import java.util.Collections;
import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;
import java.util.Objects;

/** Serializable snapshot of a session's FileIO settings. */
public final class FileIOConfig implements Serializable {
    private static final long serialVersionUID = 1545272137029420318L;
    static final String PREFIX = "spark.sql.rapids.fileio.";
    public static final String IMPL_KEY = PREFIX + "impl";
    // HadoopFileIO lives in the SQL plugin with its optimized readers and task metrics.
    static final String HADOOP_IMPL = "com.nvidia.spark.rapids.fileio.hadoop.HadoopFileIO";

    private final String impl;
    private final String selector;
    private final Map<String, String> options;
    // Reflection objects are local to a JVM and must be resolved again after shipping the config.
    private transient Constructor<? extends RapidsFileIO> customConstructor;

    public FileIOConfig(String impl, Iterator<Tuple2<String, String>> settings) {
        this(impl, IMPL_KEY, HADOOP_IMPL.equals(impl) ? Collections.emptyMap() : options(settings));
    }

    // Callers supply a newly scoped map, so custom implementations receive a read-only snapshot.
    FileIOConfig(String impl, String selector, Map<String, String> options) {
        this.impl = Objects.requireNonNull(impl, "impl");
        this.selector = selector;
        this.options = Collections.unmodifiableMap(options);
        this.customConstructor = resolveCustomConstructor();
    }

    private void readObject(ObjectInputStream in) throws IOException, ClassNotFoundException {
        in.defaultReadObject();
        customConstructor = resolveCustomConstructor();
    }

    private static Map<String, String> options(Iterator<Tuple2<String, String>> settings) {
        Map<String, String> options = new HashMap<>();
        settings.forEachRemaining(entry -> {
            String key = entry._1();
            if (key.startsWith(PREFIX) && !key.equals(IMPL_KEY)) {
                options.put(key.substring(PREFIX.length()), entry._2());
            }
        });
        return options;
    }

    private boolean isResolver() {
        return impl.equals(ResolvingRapidsFileIO.class.getName())
                || impl.equals(ResolvingRapidsFileIO.class.getSimpleName());
    }

    private Constructor<? extends RapidsFileIO> resolveCustomConstructor() {
        if (HADOOP_IMPL.equals(impl) || isResolver()) {
            return null;
        }
        try {
            ClassLoader loader = Thread.currentThread().getContextClassLoader();
            if (loader == null) {
                loader = FileIOConfig.class.getClassLoader();
            }
            return Class.forName(impl, false, loader).asSubclass(RapidsFileIO.class)
                    .getConstructor(Map.class);
        } catch (ReflectiveOperationException | ClassCastException | LinkageError e) {
            throw new IllegalArgumentException(selector + "=" + impl
                    + " must implement RapidsFileIO and have a public java.util.Map constructor", e);
        }
    }

    public RapidsFileIO load(Configuration hadoopConf) {
        if (isResolver()) {
            return new ResolvingRapidsFileIO(options, hadoopConf);
        }
        try {
            if (HADOOP_IMPL.equals(impl)) {
                return ShimReflectionUtils.loadClass(impl).asSubclass(RapidsFileIO.class)
                        .getConstructor(Configuration.class).newInstance(hadoopConf);
            }
            return customConstructor.newInstance(options);
        } catch (InvocationTargetException e) {
            throw new IllegalArgumentException("Failed to initialize " + selector + "=" + impl,
                    e.getCause());
        } catch (ReflectiveOperationException | ClassCastException | LinkageError e) {
            throw new IllegalArgumentException("Failed to instantiate " + selector + "=" + impl, e);
        }
    }
}
