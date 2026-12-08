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

import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsOutputFile;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.spark.util.SerializableConfiguration;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.net.URI;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/** Chooses a FileIO when an input or output file is created. */
public final class ResolvingRapidsFileIO implements RapidsFileIO, AutoCloseable {
    private static final Logger LOG = LoggerFactory.getLogger(ResolvingRapidsFileIO.class);
    private static final String IMPL_SUFFIX = ".impl";

    // All unconfigured schemes use this resolver's Hadoop fallback with the supplied job settings.
    private final RapidsFileIO defaultFileIO;

    // Per-scheme implementations and their scoped options, validated during construction.
    private final Map<String, FileIOConfig> routes;
    // The job configuration supplies Hadoop credentials, filesystems, and path qualification.
    private final SerializableConfiguration hadoopConf;
    // Paths without a scheme are routed using the job's default filesystem URI.
    private final URI defaultUri;
    // Thread-safe cache of lazily created clients; rebuilt lazily after deserialization.
    private transient volatile Map<FileIOConfig, RapidsFileIO> delegates =
            new ConcurrentHashMap<>();
    // Marked true on close() so concurrent delegate creation releases its delegate instead of
    // leaving it unclosed in the cache.
    private transient volatile boolean closed;

    ResolvingRapidsFileIO(Map<String, String> options, Configuration conf) {
        this.hadoopConf = new SerializableConfiguration(conf);
        this.defaultUri = FileSystem.getDefaultUri(conf);
        this.defaultFileIO = new FileIOConfig(FileIOConfig.HADOOP_IMPL, FileIOConfig.IMPL_KEY,
                new HashMap<>()).load(conf);
        this.routes = parseRoutes(options);
    }

    static Map<String, FileIOConfig> parseRoutes(Map<String, String> options) {
        List<String> implKeys = new ArrayList<>();
        for (String key : options.keySet()) {
            if (key.endsWith(IMPL_SUFFIX)) {
                implKeys.add(key);
            }
        }
        // Check shorter prefixes first so dotted options like s3.client.impl remain scoped under
        // s3 when s3.impl is set, while custom.io.impl registers dotted scheme custom.io.
        implKeys.sort(Comparator.comparingInt(String::length)
                .thenComparing(Comparator.naturalOrder()));

        Map<String, String> routeOriginalSchemes = new HashMap<>();
        for (String key : implKeys) {
            String rawScheme = key.substring(0, key.length() - IMPL_SUFFIX.length());
            if (rawScheme.isEmpty() || rawScheme.startsWith(".") || rawScheme.endsWith(".")
                    || rawScheme.contains("..")) {
                throw new IllegalArgumentException("Invalid scheme in "
                        + FileIOConfig.PREFIX + key);
            }
            String scheme = rawScheme.toLowerCase(Locale.ROOT);
            if (hasDeclaredPrefix(scheme, routeOriginalSchemes)) {
                continue;
            }
            String existing = routeOriginalSchemes.putIfAbsent(scheme, rawScheme);
            if (existing != null && !existing.equals(rawScheme)) {
                throw new IllegalArgumentException(
                        "Conflicting scheme key casing for '" + scheme + "': "
                                + FileIOConfig.PREFIX + existing + ".* and "
                                + FileIOConfig.PREFIX + rawScheme + ".*");
            }
        }

        Map<String, Map<String, String>> scopes = new HashMap<>();
        routeOriginalSchemes.keySet().forEach(scheme -> scopes.put(scheme, new HashMap<>()));
        Map<String, String> nonRouteSchemes = new HashMap<>();

        options.forEach((key, value) -> {
            String matchedScheme = findDeclaredScheme(key, routeOriginalSchemes);
            if (matchedScheme != null) {
                String rawPrefix = key.substring(0, matchedScheme.length());
                String canonicalRaw = routeOriginalSchemes.get(matchedScheme);
                if (!canonicalRaw.equals(rawPrefix)) {
                    throw new IllegalArgumentException(
                            "Conflicting scheme key casing for '" + matchedScheme + "': "
                                    + FileIOConfig.PREFIX + canonicalRaw + ".* and "
                                    + FileIOConfig.PREFIX + rawPrefix + ".*");
                }
                scopes.get(matchedScheme).put(key.substring(matchedScheme.length() + 1), value);
            } else {
                int dot = key.indexOf('.');
                if (dot > 0) {
                    String rawScheme = key.substring(0, dot);
                    String scheme = rawScheme.toLowerCase(Locale.ROOT);
                    String existing = nonRouteSchemes.putIfAbsent(scheme, rawScheme);
                    if (existing != null && !existing.equals(rawScheme)) {
                        throw new IllegalArgumentException(
                                "Conflicting scheme key casing for '" + scheme + "': "
                                        + FileIOConfig.PREFIX + existing + ".* and "
                                        + FileIOConfig.PREFIX + rawScheme + ".*");
                    }
                }
            }
        });

        Map<String, FileIOConfig> routes = new HashMap<>();
        scopes.forEach((scheme, settings) -> {
            String impl = settings.remove("impl");
            if (impl != null) {
                String selector = FileIOConfig.PREFIX + routeOriginalSchemes.get(scheme)
                        + IMPL_SUFFIX;
                routes.put(scheme, new FileIOConfig(impl, selector, settings));
            }
        });
        return routes;
    }

    private static boolean hasDeclaredPrefix(
            String scheme, Map<String, String> declaredSchemes) {
        int dot = scheme.indexOf('.');
        while (dot > 0) {
            if (declaredSchemes.containsKey(scheme.substring(0, dot))) {
                return true;
            }
            dot = scheme.indexOf('.', dot + 1);
        }
        return false;
    }

    private static String findDeclaredScheme(
            String key, Map<String, String> declaredSchemes) {
        String lower = key.toLowerCase(Locale.ROOT);
        int dot = lower.indexOf('.');
        while (dot > 0) {
            String candidate = lower.substring(0, dot);
            if (declaredSchemes.containsKey(candidate)) {
                return candidate;
            }
            dot = lower.indexOf('.', dot + 1);
        }
        return null;
    }

    private Map<FileIOConfig, RapidsFileIO> delegates() {
        Map<FileIOConfig, RapidsFileIO> map = delegates;
        if (map == null) {
            synchronized (this) {
                map = delegates;
                if (map == null) {
                    map = new ConcurrentHashMap<>();
                    delegates = map;
                }
            }
        }
        return map;
    }

    private FileIOConfig routeFor(Path path) {
        String scheme = path.toUri().getScheme();
        if (scheme == null) {
            scheme = defaultUri.getScheme();
        }
        if (scheme == null) {
            return null;
        }
        return routes.get(scheme.toLowerCase(Locale.ROOT));
    }

    /** Returns true when {@code path} resolves to HadoopFileIO (default fallback or route). */
    public boolean usesHadoop(Path path) {
        FileIOConfig route = routeFor(path);
        return route == null || route.isHadoop();
    }

    RapidsFileIO delegateFor(Path path) {
        if (closed) {
            throw new IllegalStateException("ResolvingRapidsFileIO is closed");
        }
        FileIOConfig route = routeFor(path);
        if (route == null) {
            return defaultFileIO;
        }
        Map<FileIOConfig, RapidsFileIO> map = delegates();
        RapidsFileIO io = map.computeIfAbsent(route, config -> config.load(hadoopConf.value()));
        if (closed) {
            if (map.remove(route, io) && io instanceof AutoCloseable) {
                try {
                    ((AutoCloseable) io).close();
                } catch (Exception e) {
                    LOG.warn("Failed to close delegate created during ResolvingRapidsFileIO "
                            + "shutdown", e);
                }
            }
            throw new IllegalStateException("ResolvingRapidsFileIO is closed");
        }
        return io;
    }

    private Path qualify(Path path) throws IOException {
        if (path.toUri().getScheme() != null) {
            return path;
        }
        if (path.isAbsolute()) {
            return path.makeQualified(defaultUri, path);
        }
        return FileSystem.get(hadoopConf.value()).makeQualified(path);
    }

    @Override
    public RapidsInputFile newInputFile(Path path) throws IOException {
        return delegateFor(path).newInputFile(qualify(path));
    }

    @Override
    public RapidsInputFile newInputFile(Path path, long length) throws IOException {
        if (length < 0) {
            throw new IllegalArgumentException("File length must be non-negative: " + length);
        }
        Path qualified = qualify(path);
        RapidsFileIO delegate = delegateFor(path);
        try {
            return delegate.newInputFile(qualified, length);
        } catch (UnsupportedOperationException e) {
            return delegate.newInputFile(qualified);
        }
    }

    @Override
    public RapidsInputFile newInputFile(String path) throws IOException {
        return newInputFile(new Path(path));
    }

    @Override
    public RapidsInputFile newInputFile(String path, long length) throws IOException {
        return newInputFile(new Path(path), length);
    }

    @Override
    public RapidsOutputFile newOutputFile(Path path) throws IOException {
        return delegateFor(path).newOutputFile(qualify(path));
    }

    @Override
    public RapidsOutputFile newOutputFile(String path) throws IOException {
        return newOutputFile(new Path(path));
    }

    @Override
    public void close() throws Exception {
        closed = true;
        Exception firstError = null;
        Map<FileIOConfig, RapidsFileIO> map = delegates;
        if (map != null) {
            List<FileIOConfig> keys = new ArrayList<>(map.keySet());
            for (FileIOConfig key : keys) {
                firstError = closeCollectingErrors(map.remove(key), firstError);
            }
        }
        firstError = closeCollectingErrors(defaultFileIO, firstError);
        if (firstError != null) {
            throw firstError;
        }
    }

    private static Exception closeCollectingErrors(RapidsFileIO io, Exception firstError) {
        if (io instanceof AutoCloseable) {
            try {
                ((AutoCloseable) io).close();
            } catch (Exception e) {
                if (firstError == null) {
                    return e;
                }
                firstError.addSuppressed(e);
            }
        }
        return firstError;
    }
}
