---
layout: page
title: Configurable RapidsFileIO
parent: Developer Overview
---

# RFC for configurable RapidsFileIO

**Status** Proposed for review. [Feature request #17025](https://github.com/NVIDIA/cudf-spark/issues/17025)

## Background

`RapidsFileIO` is the interface RAPIDS GPU readers and writers use to create input and output
files. Today `HadoopFileIO` backs every non-Iceberg data-file path through this interface.
These paths include Parquet and ORC file-source reads, writes through the shared GPU file-format
writer, and reads of on-disk deletion vectors in open-source Delta Lake with deletion-vector
pushdown enabled. `HadoopFileIO` uses the job's Hadoop configuration to access multiple
filesystems and can select built-in optimized readers.

Iceberg table reads and writes use `IcebergFileIO`, which wraps the table's own `FileIO`.

## Problem

An application may need to use its own storage backend for some files and the job's configured
Hadoop filesystems for others. Supplying a `RapidsFileIO` for that backend currently requires
changing the plugin.

## Proposed design

Let a Spark SQL session select a `RapidsFileIO` with `spark.cudf.sql.fileio.impl` (under the
plugin's canonical `spark.cudf.sql.` prefix; `spark.rapids.sql.fileio.*` remains accepted as the
legacy compatibility alias, with `spark.cudf.*` taking precedence when both are set). It can choose
one class for these reads and writes or select `ResolvingRapidsFileIO` to route each file by URI
scheme. Custom implementations receive their own options as a map of strings. `HadoopFileIO` is the
default and handles unconfigured schemes in the resolver.

## How it works

### Configuring one implementation

```properties
spark.cudf.sql.fileio.impl=com.example.StorageFileIO
spark.cudf.sql.fileio.key1=value1
spark.cudf.sql.fileio.key2=value2
```

Supply the implementation JAR to the driver and executors, for example with `spark-submit --jars`.
The class must be a public concrete implementation of
`com.nvidia.spark.rapids.jni.fileio.RapidsFileIO` and expose a public constructor with this
signature in Java or its JVM equivalent.

```java
public StorageFileIO(java.util.Map<String, String> options)
```

RAPIDS strips `spark.cudf.sql.fileio.` (or its legacy alias `spark.rapids.sql.fileio.`) and
consumes the exact key `impl` to select the class.
Here the read-only map contains exactly `key1=value1` and `key2=value2`. Key spelling, dots in
option names, empty strings, and original string values are preserved. The implementation owns
option parsing and can load additional settings itself. Both `HadoopFileIO` and
`ResolvingRapidsFileIO` are accepted by simple name or fully qualified class name.

Because these options live in Spark SQL configuration, they can appear in `SET` output, the Spark
SQL UI, and event logs unless redacted by `spark.redaction.regex`. Implementations should load
credentials from their own credential provider; if secrets must be passed in SQL configuration,
use key names matched by `spark.redaction.regex`.

### Configuring multiple stores

```properties
spark.cudf.sql.fileio.impl=ResolvingRapidsFileIO
spark.cudf.sql.fileio.s3.impl=com.example.S3FileIO
spark.cudf.sql.fileio.s3.key1=value1
spark.cudf.sql.fileio.s3.key2=value2
```

The resolver receives `s3.impl`, `s3.key1`, and `s3.key2`. A single scan can span stores, so
the resolver looks up `<scheme>.impl` on each `newInputFile` or `newOutputFile` call. It strips
the scheme prefix and consumes the selector before passing options to the selected class.

| File location | Selected implementation | Options or Hadoop settings |
| --- | --- | --- |
| `s3://analytics/result` | `com.example.S3FileIO` | `key1=value1`, `key2=value2` |
| `hdfs://nameservice/events` | `HadoopFileIO` | The job's Hadoop configuration |
| `/warehouse/result` with `fs.defaultFS=s3://analytics` | `com.example.S3FileIO` | `key1=value1`, `key2=value2` |

Paths without a scheme use `fs.defaultFS`. Scheme keys and URI schemes match case-insensitively
and exactly, so `s3` and `s3a` need separate entries; conflicting case variants for the same
scheme (such as `s3.*` and `S3.*`) are rejected. Dotted URI schemes (such as `custom.io.impl` for
`custom.io://`) are supported when no shorter dot-bounded prefix is itself declared as a route,
while dotted options (such as `s3.client.impl` alongside `s3.impl`) stay scoped under the shorter
scheme.

### From planning to file access, lifecycle, and thread safety

1. When the driver plans a scan or prepares a write, it captures the session settings in
   `FileIOConfig` and eagerly validates both the top-level custom class and any configured
   per-scheme custom classes, public/concrete modifiers, `Map` constructor signatures, and
   scheme-key casings. Later session changes apply to newly planned operations.
2. Parquet and ORC reader factories and write jobs broadcast `FileIOConfig` (registered in
   `GpuKryoRegistrator` for `spark.kryo.registrationRequired=true`), and construct their
   `RapidsFileIO` lazily once per task on executors rather than serializing a driver-side instance;
   each write task reuses one `RapidsFileIO` across its output files. `HadoopFileIO` uses the
   scan's broadcast Hadoop configuration or the writer's prepared job configuration. Hybrid Parquet
   scans keep both footer and column-chunk reads on the configured `RapidsFileIO` whenever a custom
   implementation serves the path. OSS Delta scans with deletion-vector pushdown open on-disk
   deletion vectors through the FileIO selected for the scan.
3. Each resolver creates its Hadoop fallback with the supplied job configuration. Configured
   scheme delegates are created on first use and shared across concurrent opens within the task. A
   bad class or a failed constructor for an explicit route raises an error naming the selecting key
   and class.
4. **Thread safety and closing.** Because multithreaded reader pools and async writers invoke
   `RapidsFileIO` concurrently within a task, custom implementations and the `RapidsInputFile`
   and `RapidsOutputFile` instances they return must be thread-safe. `RapidsFileIO` extends
   `java.lang.AutoCloseable` with a default no-op `close()`, so implementations that allocate
   closeable resources (such as SDK HTTP clients or thread pools) only need to override an
   idempotent `close()`. For reads, RAPIDS registers a Spark task completion listener to close
   the task's `RapidsFileIO` when the task finishes. For writes, `GpuFileFormatDataWriter`
   closes `RapidsFileIO` after releasing output writers and before committing the task output
   (with a task completion listener fallback if writer construction fails early), so a `close()`
   failure aborts the task instead of leaving committed output behind. `ResolvingRapidsFileIO`
   closes all of its instantiated delegates and its Hadoop fallback. Because `close()` can run
   while a cancelled background read is still in progress, it must be safe to call concurrently
   with other methods, and implementations may reject new calls that start after `close()`.

## Breaking changes, compatibility, and limitations

- **Existing jobs and files.** With `spark.cudf.sql.fileio.impl` (and its legacy alias
  `spark.rapids.sql.fileio.impl`) unset, jobs use
  `HadoopFileIO` with their existing Hadoop settings and credentials. They can upgrade without
  changing configuration or rewriting data. Jobs that already set this previously unused key
  will now load the named class.
- **Extension code.** Existing `RapidsFileIO` methods keep their signatures, while the interface
  now extends `java.lang.AutoCloseable` (with a default no-op `close()`) and no longer extends
  `java.io.Serializable`. Implementations that still need Java serialization must declare
  `implements Serializable` explicitly. Custom classes need the public `Map` constructor to opt
  into configuration-based loading, can override `close()` for per-task cleanup, should override
  `newOutputFile(String)` to support GPU writes (which `ColumnarOutputWriter` invokes directly),
  and must implement `RapidsInputFile.path()` when `FileCache` is enabled. Direct callers of
  plugin internals must pass `Broadcast[FileIOConfig]` to the `GpuWriteJobDescription`
  constructor or replace `RapidsDeletionVectorStore.createInstance(fileIO)` with
  `new RapidsDeletionVectorStore(fileIO)`, as applicable.
- **Non-FileIO formats (CSV, JSON, Avro, Hive delimited text) and Delta paths.** GPU CSV, JSON,
  and Hive delimited text scans delegate reading to Spark's `HadoopFileLinesReader`
  (`LineRecordReader`), and GPU Avro scans open Hadoop `FSDataInputStream` directly. Delta
  deletion-vector reads use the configured `RapidsFileIO` only on the OSS pushdown path; the legacy
  Delta deletion-vector reader and Databricks deletion-vector readers still use Hadoop.
- **Spark filesystem operations and output committers.** Spark handles path discovery, schema
  inference, and output commits through Hadoop `FileSystem` and its configured `FileCommitProtocol`.
  Custom FileIO write implementations must materialize output at the exact task-attempt path passed
  to `newOutputFile` so it is visible to the job's Hadoop `FileSystem` when the committer commits
  the task. Committers that intercept `FileSystem.create` to stage pending uploads (such as the S3A
  magic committer) are not supported with custom FileIOs. In static `SaveMode.Overwrite` writes,
  existing matching output is deleted before `FileIOConfig` validation runs on shims that do not
  delay overwrite deletion (all shims except Spark 4.0.5+, 4.1.4+, and 4.2.1+), and before
  executor tasks fail for a read-only custom `RapidsFileIO` on all shims.
- **Relation to `HadoopFileIO` providers (#17009, #17200).** `spark.cudf.sql.fileio.impl`
  selects the `RapidsFileIO` implementation at the session or URI-scheme boundary. When a scheme
  routes to a custom `RapidsFileIO`, that implementation handles the scheme directly and bypasses
  `HadoopFileIO` (and any `HadoopFileIO`-internal input-file providers such as #17009). Unconfigured
  schemes fall back to `HadoopFileIO`, where follow-up #17200 builds on this configuration
  framework.
- **Iceberg tables.** Iceberg table I/O is outside this proposal. GPU reads and writes wrap
  `Table.io()` in `IcebergFileIO` and use the table's storage settings, including any credentials
  supplied by the catalog. An Iceberg table and a direct Parquet scan can therefore use different
  clients for the same URI scheme in one session.
- **Filtered Parquet scans.** Whenever Parquet filter pushdown produces pushed filters, the
  existing dictionary and Bloom filter pruning path (`ParquetFileReader`) reuses the parsed
  footer and opens the file through Hadoop. The configured Hadoop filesystem must therefore
  support those reads even when a custom FileIO serves the data and footer reads.
