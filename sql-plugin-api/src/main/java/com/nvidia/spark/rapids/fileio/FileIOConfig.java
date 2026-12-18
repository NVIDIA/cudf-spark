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
import com.nvidia.spark.rapids.internal.config.CudfConfKeys;
import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO;
import org.apache.hadoop.conf.Configuration;
import org.apache.spark.sql.rapids.execution.UnshimmedTrampolineUtil;
import scala.Tuple2;

import java.io.Serializable;
import java.lang.reflect.Constructor;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Modifier;
import java.util.Collections;
import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;
import java.util.Objects;

/** Serializable snapshot of a session's FileIO settings. */
public final class FileIOConfig implements Serializable {
    public static final String PREFIX = "spark.cudf.sql.fileio.";
    public static final String IMPL_KEY = PREFIX + "impl";
    // HadoopFileIO lives in the SQL plugin with its optimized readers and task metrics.
    public static final String HADOOP_IMPL = "com.nvidia.spark.rapids.fileio.hadoop.HadoopFileIO";
    private static final String HADOOP_SIMPLE_NAME = "HadoopFileIO";

    private final String impl;
    private final String selector;
    private final Map<String, String> options;
    // Reflection objects are local to a JVM and resolved lazily after shipping the config.
    private transient volatile Constructor<? extends RapidsFileIO> customConstructor;

    public FileIOConfig(String impl, Iterator<Tuple2<String, String>> settings) {
        this(impl, IMPL_KEY, isHadoopImpl(impl) ? new HashMap<>() : options(settings));
    }

    // Callers supply a newly scoped map, so custom implementations receive a read-only snapshot.
    FileIOConfig(String impl, String selector, Map<String, String> options) {
        this.impl = Objects.requireNonNull(impl, "impl");
        this.selector = selector;
        this.options = options;
        if (isResolver()) {
            ResolvingRapidsFileIO.parseRoutes(options);
        } else {
            this.customConstructor = resolveCustomConstructor();
        }
    }

    private static boolean isHadoopImpl(String impl) {
        return HADOOP_IMPL.equals(impl) || HADOOP_SIMPLE_NAME.equals(impl);
    }

    boolean isHadoop() {
        return isHadoopImpl(impl);
    }

    private Constructor<? extends RapidsFileIO> customConstructor() {
        Constructor<? extends RapidsFileIO> ctor = customConstructor;
        if (ctor == null) {
            ctor = resolveCustomConstructor();
            customConstructor = ctor;
        }
        return ctor;
    }

    private static Map<String, String> options(Iterator<Tuple2<String, String>> settings) {
        Map<String, String> canonicalValues = new HashMap<>();
        settings.forEachRemaining(entry -> {
            String key = entry._1();
            String canonical = CudfConfKeys.canonicalKey(key);
            if (canonical.startsWith(PREFIX) && !canonical.equals(IMPL_KEY)) {
                CudfConfKeys.putCanonical(canonicalValues, key, entry._2());
            }
        });
        Map<String, String> options = new HashMap<>();
        canonicalValues.forEach((key, value) ->
                options.put(key.substring(PREFIX.length()), value));
        return options;
    }

    private boolean isResolver() {
        return impl.equals(ResolvingRapidsFileIO.class.getName())
                || impl.equals(ResolvingRapidsFileIO.class.getSimpleName());
    }

    private Constructor<? extends RapidsFileIO> resolveCustomConstructor() {
        if (isHadoop() || isResolver()) {
            return null;
        }
        Class<?> rawClass;
        try {
            ClassLoader loader = UnshimmedTrampolineUtil.sparkClassLoader();
            rawClass = Class.forName(impl, false, loader);
        } catch (ClassNotFoundException e) {
            throw new IllegalArgumentException(selector + "=" + impl + " class not found", e);
        } catch (LinkageError e) {
            throw new IllegalArgumentException(selector + "=" + impl + " failed to load", e);
        }
        try {
            Class<? extends RapidsFileIO> ioClass = rawClass.asSubclass(RapidsFileIO.class);
            int modifiers = ioClass.getModifiers();
            if (!Modifier.isPublic(modifiers) || Modifier.isAbstract(modifiers)
                    || ioClass.isInterface()) {
                throw new IllegalArgumentException(selector + "=" + impl
                        + " must be a public concrete RapidsFileIO implementation");
            }
            return ioClass.getConstructor(Map.class);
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
            if (isHadoop()) {
                return ShimReflectionUtils.loadClass(HADOOP_IMPL).asSubclass(RapidsFileIO.class)
                        .getConstructor(Configuration.class).newInstance(hadoopConf);
            }
            return customConstructor().newInstance(Collections.unmodifiableMap(options));
        } catch (InvocationTargetException e) {
            throw new IllegalArgumentException("Failed to initialize " + selector + "=" + impl,
                    e.getCause());
        } catch (ReflectiveOperationException | ClassCastException | LinkageError e) {
            throw new IllegalArgumentException("Failed to instantiate " + selector + "=" + impl, e);
        }
    }
}
