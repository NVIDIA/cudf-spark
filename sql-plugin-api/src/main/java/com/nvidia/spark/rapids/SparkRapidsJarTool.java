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

package com.nvidia.spark.rapids;

import ai.rapids.cudf.NativeDepUtil;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.net.URISyntaxException;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Paths;
import java.security.CodeSource;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Enumeration;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Properties;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.jar.Attributes;
import java.util.jar.JarEntry;
import java.util.jar.JarFile;
import java.util.jar.Manifest;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Command-line utilities for an executable Spark plugin distribution JAR. */
public final class SparkRapidsJarTool {
  private static final String RAPIDS_BUILD_INFO = "rapids4spark-version-info.properties";
  private static final String PRIVATE_BUILD_INFO =
      "cudf-spark-private-version-info.properties";
  private static final String JNI_BUILD_INFO = "cudf-spark-jni-version-info.properties";
  private static final String LEGACY_JNI_BUILD_INFO = "spark-rapids-jni-version-info.properties";
  private static final String CUDF_BUILD_INFO = "cudf-java-version-info.properties";
  private static final String SHIM_SERVICES =
      "META-INF/services/com.nvidia.spark.rapids.SparkShimServiceProvider";
  private static final String SHIM_PACKAGE_MARKER = ".shims.";
  private static final String CHUNK_MANIFEST_SUFFIX = ".chunks.properties";
  private static final String NATIVE_DEP_UTIL = "ai.rapids.cudf.NativeDepUtil";
  private static final String NATIVE_DEP_UTIL_CLASS =
      "ai/rapids/cudf/NativeDepUtil.class";
  private static final Pattern SPARK_SHIM =
      Pattern.compile("spark(\\d)(\\d)(\\d{1,2})([a-z][a-z0-9]*)?");
  private static final int COPY_BUFFER_SIZE = 128 * 1024;
  static final String ZSTD_INPUT_STREAM = "com.github.luben.zstd.ZstdInputStreamNoFinalizer";
  private static final String EXTRACT_COMMAND =
      "java -cp \"<dist.jar>" + File.pathSeparator + "<zstd-jni.jar>\" " +
          "com.nvidia.spark.rapids.SparkRapidsJarTool extract <library-name> <destination>";
  private static final String OS_ARCH_PROPERTY = "os.arch";
  private static final String EXAMPLE_LIBRARY_NAME = "example";

  private SparkRapidsJarTool() {
  }

  /** Run the distribution JAR utility. */
  public static void main(String[] args) {
    int exitCode;
    try {
      exitCode = run(args, System.out, System.err);
    } catch (Exception e) {
      System.err.println("Error: " + e.getMessage());
      exitCode = 1;
    }
    if (exitCode != 0) {
      System.exit(exitCode);
    }
  }

  static int run(String[] args, PrintStream out, PrintStream err) throws IOException {
    if (args.length == 0 || (args.length == 1 && "info".equals(args[0]))) {
      printBuildInfo(out);
      return 0;
    }
    if (args.length == 1 && ("help".equals(args[0]) || "--help".equals(args[0]) ||
        "-h".equals(args[0]))) {
      printUsage(out, nativeExtractorAvailable());
      return 0;
    }
    if (args.length == 1 && "checksum".equals(args[0])) {
      try (JarFile jar = new JarFile(getJarPath())) {
        out.println(payloadSha256(jar));
      }
      return 0;
    }
    if (args.length == 3 && "extract".equals(args[0])) {
      return extractNativeDependency(args, err);
    }

    err.println("Invalid arguments");
    printUsage(err, nativeExtractorAvailable());
    return 2;
  }

  private static int extractNativeDependency(String[] args, PrintStream err) throws IOException {
    String os = System.getProperty("os.name");
    String hostArchitecture = System.getProperty(OS_ARCH_PROPERTY);
    String packagedArchitecture;
    try (JarFile jar = new JarFile(getJarPath())) {
      packagedArchitecture = selectNativeArchitecture(
          nativeLibrariesByArchitecture(jar, os), args[1], hostArchitecture);
      String manifest = packagedArchitecture + "/" + os + "/" +
          System.mapLibraryName(args[1]) + CHUNK_MANIFEST_SUFFIX;
      if (requiresZstd(jar, manifest)) {
        String problem = initializeZstd(SparkRapidsJarTool.class.getClassLoader());
        if (problem != null) {
          err.println(problem);
          return 1;
        }
      }
    }
    if (hostArchitecture.equals(packagedArchitecture)) {
      NativeDepUtil.main(args);
    } else {
      System.setProperty(OS_ARCH_PROPERTY, packagedArchitecture);
      try {
        NativeDepUtil.main(args);
      } finally {
        System.setProperty(OS_ARCH_PROPERTY, hostArchitecture);
      }
    }
    return 0;
  }

  static boolean requiresZstd(JarFile jar, String manifest) throws IOException {
    JarEntry entry = jar.getJarEntry(manifest);
    if (entry == null) {
      return false;
    }
    Properties properties = new Properties();
    try (InputStream in = jar.getInputStream(entry)) {
      properties.load(in);
    }
    return "zstd".equals(properties.getProperty("chunk.compression", "none").trim());
  }

  /**
   * Load zstd-jni's native library for the host before extraction may override os.arch,
   * which zstd-jni uses to select that library.
   *
   * @return null when zstd-jni is ready, otherwise a message explaining why it is not
   */
  static String initializeZstd(ClassLoader loader) {
    try {
      Class.forName(ZSTD_INPUT_STREAM, true, loader);
      return null;
    } catch (ClassNotFoundException e) {
      return "Zstd native extraction needs zstd-jni on the classpath. Run:" +
          System.lineSeparator() + "  " + EXTRACT_COMMAND;
    } catch (LinkageError e) {
      return "zstd-jni could not load its native library: " + e;
    }
  }

  static String selectNativeArchitecture(Map<String, Set<String>> librariesByArchitecture,
      String library, String hostArchitecture) throws IOException {
    Set<String> candidates = new TreeSet<>();
    for (Map.Entry<String, Set<String>> entry : librariesByArchitecture.entrySet()) {
      if (entry.getValue().contains(library)) {
        candidates.add(entry.getKey());
      }
    }
    if (candidates.contains(hostArchitecture)) {
      return hostArchitecture;
    }
    if (candidates.size() == 1) {
      return candidates.iterator().next();
    }
    if (candidates.isEmpty()) {
      throw new IOException("Native library not packaged: " + library);
    }
    throw new IOException("Native library " + library + " is packaged for multiple " +
        "architectures: " + candidates);
  }

  private static void printBuildInfo(PrintStream out) throws IOException {
    File jarPath = getJarPath();
    try (JarFile jar = new JarFile(jarPath)) {
      String distributionTitle = distributionTitle(jar);
      out.println(distributionTitle);
      out.println("JAR: " + jarPath.getAbsolutePath());
      out.println("Compute the payload SHA-256 with:");
      out.println("  java -jar <dist.jar> checksum");
      out.println();

      printProperties(jar, RAPIDS_BUILD_INFO, distributionTitle, out, true);
      printProperties(jar, CUDF_BUILD_INFO, "cuDF Java", out, true);
      if (!printProperties(jar, JNI_BUILD_INFO, "cuDF Spark JNI", out, false)) {
        printProperties(jar, LEGACY_JNI_BUILD_INFO, "cuDF Spark JNI", out, true);
      }

      Set<String> shims = findSparkShims(jar);
      out.println("Packaged Spark versions:");
      if (shims.isEmpty()) {
        out.println("  (none found)");
      } else {
        for (String shim : shims) {
          out.println("  " + formatSparkShim(shim));
        }
      }
      out.println();

      printProperties(jar, PRIVATE_BUILD_INFO, "cuDF Spark Private", out, true);

      printNativeLibraries(jar, out);
    }
  }

  static String distributionTitle(JarFile jar) throws IOException {
    Manifest manifest = jar.getManifest();
    String title = manifest == null ? null :
        manifest.getMainAttributes().getValue(Attributes.Name.IMPLEMENTATION_TITLE);
    if (title == null || title.trim().isEmpty()) {
      throw new IOException("Distribution JAR manifest is missing Implementation-Title");
    }
    return title.trim();
  }

  /**
   * Compute a reproducible checksum of the distribution payload.
   *
   * <p>ZIP ordering, compression, timestamps, signatures, manifests, Maven metadata, and
   * build-info properties are intentionally ignored. This allows artifacts published under old
   * and new product coordinates to compare equal when their actual packaged payload is equal.</p>
   */
  static String payloadSha256(JarFile jar) throws IOException {
    final MessageDigest digest;
    try {
      digest = MessageDigest.getInstance("SHA-256");
    } catch (NoSuchAlgorithmException e) {
      throw new IOException("SHA-256 is not available", e);
    }

    Set<String> names = new TreeSet<>();
    Enumeration<JarEntry> entries = jar.entries();
    while (entries.hasMoreElements()) {
      JarEntry entry = entries.nextElement();
      if (!entry.isDirectory() && includeInPayloadChecksum(entry.getName()) &&
          !names.add(entry.getName())) {
        throw new IOException("Duplicate payload entry: " + entry.getName());
      }
    }

    byte[] buffer = new byte[COPY_BUFFER_SIZE];
    for (String name : names) {
      byte[] nameBytes = name.getBytes(StandardCharsets.UTF_8);
      updateInt(digest, nameBytes.length);
      digest.update(nameBytes);

      JarEntry entry = jar.getJarEntry(name);
      updateLong(digest, entry.getSize());
      try (InputStream in = jar.getInputStream(entry)) {
        int count;
        while ((count = in.read(buffer)) != -1) {
          digest.update(buffer, 0, count);
        }
      }
    }
    return toHex(digest.digest());
  }

  private static boolean includeInPayloadChecksum(String name) {
    String lowerName = name.toLowerCase(Locale.ROOT);
    String upperName = name.toUpperCase(Locale.ROOT);
    int slash = name.lastIndexOf('/');
    String fileName = slash < 0 ? lowerName : lowerName.substring(slash + 1);
    return !lowerName.startsWith("meta-inf/maven/") &&
        !lowerName.contains("/meta-inf/maven/") &&
        !upperName.equals("META-INF/MANIFEST.MF") &&
        !upperName.endsWith("/META-INF/MANIFEST.MF") &&
        !isSignatureFile(upperName) &&
        !fileName.endsWith("version-info.properties");
  }

  private static boolean isSignatureFile(String upperName) {
    int slash = upperName.lastIndexOf('/');
    String directory = slash < 0 ? "" : upperName.substring(0, slash + 1);
    String fileName = slash < 0 ? upperName : upperName.substring(slash + 1);
    if (!("META-INF/".equals(directory) || directory.endsWith("/META-INF/"))) {
      return false;
    }
    if (fileName.endsWith(".SF") || fileName.endsWith(".RSA") ||
        fileName.endsWith(".DSA") || fileName.endsWith(".EC")) {
      return true;
    }
    if (!fileName.startsWith("SIG-")) {
      return false;
    }

    int extensionIndex = fileName.lastIndexOf('.');
    if (extensionIndex < 0) {
      return true;
    }
    int extensionLength = fileName.length() - extensionIndex - 1;
    if (extensionLength < 1 || extensionLength > 3) {
      return false;
    }
    for (int index = extensionIndex + 1; index < fileName.length(); index++) {
      char value = fileName.charAt(index);
      if (!(value >= 'A' && value <= 'Z') && !(value >= '0' && value <= '9')) {
        return false;
      }
    }
    return true;
  }

  private static void updateInt(MessageDigest digest, int value) {
    digest.update((byte) (value >>> 24));
    digest.update((byte) (value >>> 16));
    digest.update((byte) (value >>> 8));
    digest.update((byte) value);
  }

  private static void updateLong(MessageDigest digest, long value) {
    for (int shift = 56; shift >= 0; shift -= 8) {
      digest.update((byte) (value >>> shift));
    }
  }

  private static String toHex(byte[] bytes) {
    StringBuilder result = new StringBuilder(bytes.length * 2);
    for (byte value : bytes) {
      result.append(String.format(Locale.ROOT, "%02x", value & 0xff));
    }
    return result.toString();
  }

  private static File getJarPath() throws IOException {
    CodeSource codeSource = SparkRapidsJarTool.class.getProtectionDomain().getCodeSource();
    URL location = codeSource == null ? null : codeSource.getLocation();
    if (location == null || !"file".equals(location.getProtocol())) {
      throw new IOException("Could not locate the distribution JAR");
    }
    try {
      File path = Paths.get(location.toURI()).toFile();
      if (!path.isFile()) {
        throw new IOException("This command must be run from a packaged distribution JAR");
      }
      return path;
    } catch (URISyntaxException e) {
      throw new IOException("Invalid distribution JAR location: " + location, e);
    }
  }

  private static boolean printProperties(JarFile jar, String resource, String heading,
      PrintStream out, boolean required) throws IOException {
    JarEntry entry = jar.getJarEntry(resource);
    if (entry == null) {
      if (required) {
        throw new IOException("Required build information not found: " + resource);
      }
      return false;
    }

    Properties properties = new Properties();
    try (InputStream in = jar.getInputStream(entry)) {
      properties.load(in);
    }
    List<String> names = new ArrayList<>(properties.stringPropertyNames());
    Collections.sort(names);
    out.println(heading + ":");
    for (String name : names) {
      out.println("  " + name + ": " + properties.getProperty(name));
    }
    out.println();
    return true;
  }

  private static Set<String> findSparkShims(JarFile jar) throws IOException {
    Set<String> shims = new TreeSet<>(SparkRapidsJarTool::compareSparkShims);
    JarEntry services = jar.getJarEntry(SHIM_SERVICES);
    if (services != null) {
      try (BufferedReader reader = new BufferedReader(new InputStreamReader(
          jar.getInputStream(services), StandardCharsets.UTF_8))) {
        String line;
        while ((line = reader.readLine()) != null) {
          int marker = line.indexOf(SHIM_PACKAGE_MARKER);
          if (marker >= 0) {
            int start = marker + SHIM_PACKAGE_MARKER.length();
            int end = line.indexOf('.', start);
            if (end > start) {
              shims.add(line.substring(start, end));
            }
          }
        }
      }
    }
    return shims;
  }

  static int compareSparkShims(String left, String right) {
    Matcher leftMatcher = SPARK_SHIM.matcher(left);
    Matcher rightMatcher = SPARK_SHIM.matcher(right);
    boolean leftMatches = leftMatcher.matches();
    boolean rightMatches = rightMatcher.matches();
    if (leftMatches != rightMatches) {
      return leftMatches ? -1 : 1;
    }
    if (!leftMatches) {
      return left.compareTo(right);
    }
    for (int group = 1; group <= 3; group++) {
      int result = Integer.compare(
          Integer.parseInt(leftMatcher.group(group)),
          Integer.parseInt(rightMatcher.group(group)));
      if (result != 0) {
        return result;
      }
    }
    String leftSuffix = leftMatcher.group(4) == null ? "" : leftMatcher.group(4);
    String rightSuffix = rightMatcher.group(4) == null ? "" : rightMatcher.group(4);
    int suffixResult = leftSuffix.compareTo(rightSuffix);
    return suffixResult != 0 ? suffixResult : left.compareTo(right);
  }

  static String formatSparkShim(String shim) {
    Matcher matcher = SPARK_SHIM.matcher(shim);
    if (!matcher.matches()) {
      return shim;
    }
    String version = matcher.group(1) + "." + matcher.group(2) + "." + matcher.group(3);
    String suffix = matcher.group(4) == null ? "" : matcher.group(4);
    if (suffix.startsWith("db") && suffix.length() > 2) {
      version += "-databricks-" + suffix.substring(2);
    } else if (!suffix.isEmpty()) {
      version += "-" + suffix;
    }
    return version + " (" + shim + ")";
  }

  private static boolean nativeExtractorAvailable() throws IOException {
    try (JarFile jar = new JarFile(getJarPath())) {
      return nativeExtractorAvailable(jar);
    }
  }

  private static boolean nativeExtractorAvailable(JarFile jar) {
    return jar.getJarEntry(NATIVE_DEP_UTIL_CLASS) != null;
  }

  private static void printNativeLibraries(JarFile jar, PrintStream out) {
    String os = System.getProperty("os.name");
    Map<String, Set<String>> librariesByArchitecture = nativeLibrariesByArchitecture(jar, os);
    if (librariesByArchitecture.isEmpty()) {
      out.println((nativeExtractorAvailable(jar) ? "Extractable" : "Packaged") +
          " native libraries (" + os + "):");
      out.println("  (none found)");
      return;
    }
    boolean extractionAvailable = nativeExtractorAvailable(jar);
    for (Map.Entry<String, Set<String>> entry : librariesByArchitecture.entrySet()) {
      out.println((extractionAvailable ? "Extractable" : "Packaged") +
          " native libraries (" + entry.getKey() + "/" + os + "):");
      for (String library : entry.getValue()) {
        out.println("  " + library);
      }
      out.println();
    }
    if (extractionAvailable) {
      out.println("Extract one with:");
      out.println("  " + EXTRACT_COMMAND);
    } else {
      out.println("Native extraction unavailable: missing " + NATIVE_DEP_UTIL);
    }
  }

  static Map<String, Set<String>> nativeLibrariesByArchitecture(JarFile jar, String os) {
    String mappedExample = System.mapLibraryName(EXAMPLE_LIBRARY_NAME);
    int exampleIndex = mappedExample.indexOf(EXAMPLE_LIBRARY_NAME);
    String libraryPrefix = mappedExample.substring(0, exampleIndex);
    String librarySuffix = mappedExample.substring(exampleIndex + EXAMPLE_LIBRARY_NAME.length());
    Map<String, Set<String>> librariesByArchitecture = new TreeMap<>();

    Enumeration<JarEntry> entries = jar.entries();
    while (entries.hasMoreElements()) {
      String name = entries.nextElement().getName();
      int architectureEnd = name.indexOf('/');
      if (architectureEnd < 1 || !name.startsWith(os + "/", architectureEnd + 1)) {
        continue;
      }
      String fileName = name.substring(architectureEnd + os.length() + 2);
      if (fileName.endsWith(CHUNK_MANIFEST_SUFFIX)) {
        fileName = fileName.substring(0, fileName.length() - CHUNK_MANIFEST_SUFFIX.length());
      }
      if (!fileName.contains("/") && fileName.startsWith(libraryPrefix) &&
          fileName.endsWith(librarySuffix)) {
        String architecture = name.substring(0, architectureEnd);
        librariesByArchitecture.computeIfAbsent(architecture, ignored -> new TreeSet<>())
            .add(fileName.substring(libraryPrefix.length(),
                fileName.length() - librarySuffix.length()));
      }
    }
    return librariesByArchitecture;
  }

  private static void printUsage(PrintStream out, boolean extractionAvailable) {
    out.println("Usage:");
    out.println("  java -jar <dist.jar> [info]");
    out.println("  java -jar <dist.jar> checksum");
    if (extractionAvailable) {
      out.println("  " + EXTRACT_COMMAND);
    }
    out.println("  java -jar <dist.jar> help");
  }
}
