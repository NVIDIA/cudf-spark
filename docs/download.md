---
layout: page
title: Download
nav_order: 3
---

[NVIDIA cuDF plugin for Apache Spark](https://github.com/NVIDIA/cudf-spark) provides a set of
plugins for Apache Spark that leverage GPUs to accelerate Dataframe and SQL processing.

The accelerator is built upon the [cuDF project](https://github.com/rapidsai/cudf) and
[UCX](https://github.com/openucx/ucx/).

The cuDF plugin requires each worker node in the cluster to have an NVIDIA GPU and the [NVIDIA
driver](https://www.nvidia.com/en-us/drivers/) installed.

The cuDF plugin is distributed as a JAR.  The jar is either preinstalled in the Spark
classpath on all nodes or submitted with each job that uses the cuDF plugin. See the
[getting-started
guide](https://docs.nvidia.com/spark-rapids/user-guide/latest/getting-started/overview.html) for
more details.

Note: The NVIDIA cuDF plugin for Apache Spark was formerly known as the RAPIDS Accelerator for Apache Spark.  The RAPIDS name will be sunset over time.  Github links from
`spark-rapids` will redirect to `cudf-spark`.  Starting with v26.12.0, the Maven artifacts use `cudf-spark_2.12` and `cudf-spark_2.13`; legacy `rapids-4-spark_2.12` and `rapids-4-spark_2.13` artifacts continue to be published alongside them during the transition.

## Release v26.12.0
### Hardware Requirements:

The plugin is designed to work on NVIDIA Volta, Turing, Ampere, Ada Lovelace, Hopper and Blackwell generation GPUs.  The plugin jar is tested on the following GPUs:

	GPU Models: NVIDIA V100, T4, A10, A100, L4, H100, B100, RTX PRO 4500 and RTX PRO 6000 GPUs

### Software Requirements:

    OS: The cuDF plugin is compatible with any Linux distribution with glibc >= 2.28 (Please check ldd --version output).  glibc 2.28 was released August 1, 2018.
    Tested on Ubuntu 22.04, Ubuntu 24.04, Rocky Linux 8 and Rocky Linux 9

	NVIDIA Driver*:
		CUDA 12: R525+
		CUDA 13: R580+

	Runtime:
		Scala 2.12, 2.13
		Python, Java Virtual Machine (JVM) compatible with your spark-version.

		* Check the Spark documentation for Python and Java version compatibility with your specific
		Spark version. For instance, visit `https://spark.apache.org/docs/3.4.1` for Spark 3.4.1.

	Supported Spark versions:
		Apache Spark 3.3.0, 3.3.1, 3.3.2, 3.3.3, 3.3.4
		Apache Spark 3.4.0, 3.4.1, 3.4.2, 3.4.3, 3.4.4
		Apache Spark 3.5.0, 3.5.1, 3.5.2, 3.5.3, 3.5.4, 3.5.5, 3.5.6, 3.5.7, 3.5.8, 3.5.9
		Apache Spark 4.0.0, 4.0.1, 4.0.2, 4.0.3, 4.0.4, 4.0.5
		Apache Spark 4.1.1, 4.1.2, 4.1.3, 4.1.4
		Apache Spark 4.2.0, 4.2.1
		Scala 2.12: Spark 3.3.0 through 3.5.9
		Scala 2.13: Spark 3.5.0 through 3.5.9, and Spark 4.0.0 through 4.0.5, Spark 4.1.1 through 4.1.4, and Spark 4.2.0 through 4.2.1
	
	Supported Databricks runtime versions for Azure and AWS:
		Databricks 17.3 ML LTS (GPU, Scala 2.13, Spark 4.0.0)
		Databricks 18 ML LTS (GPU, Scala 2.13, Spark 4.1.0)

	Supported Dataproc versions (Debian/Ubuntu/Rocky):
		GCP Dataproc 2.1
		GCP Dataproc 2.2
		GCP Dataproc 2.3

	Supported Dataproc Serverless versions:
		Spark runtime 1.2 LTS
		Spark runtime 2.2 LTS
		Spark runtime 3.0

*These minimum driver versions follow the
[NVIDIA CUDA Compatibility documentation](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
Some hardware may require a newer driver; check the GPU spec sheet for your hardware's minimum
driver version.

*For EMR support, please refer to the
[Distributions](https://docs.nvidia.com/spark-rapids/user-guide/latest/faq.html#which-distributions-are-supported) section of the FAQ.

### Databricks Support

#### Runtime Compatibility

Use the JDK provided by the Databricks runtime.

| Databricks Runtime | Apache Spark | Scala | JDK runtime | CUDA jar variants | Minimum NVIDIA driver |
|---------------------|--------------|-------|-------------|-------------------|-----------------------|
| 17.3 ML LTS GPU | 4.0.0 | 2.13 | Databricks runtime default | CUDA 12, CUDA 13 | CUDA 12: R525+; CUDA 13: R580+ |
| 18 ML LTS GPU | 4.1.0 | 2.13 | Databricks runtime default | CUDA 12, CUDA 13 | CUDA 12: R525+; CUDA 13: R580+ |

Use the Scala artifact that matches the runtime's Spark/Scala line. The CUDA
classifier selects the bundled cuDF native libraries.

The 26.12 release retires support for Databricks 14.3 ML LTS. The 26.10 release supports this runtime.

#### Delta Lake GPU Support on Databricks

| Delta feature | DBR 17.3 |
|---------------|----------|
| Reads without deletion vectors | GPU |
| Deletion vector reads | GPU with metadata row index and cuDF plugin deletion-vector predicate pushdown |
| Delta writes | GPU for append, overwrite, CTAS, and RTAS |
| Delta writes with deletion vectors | GPU for persistent-DV DELETE, UPDATE, and MERGE when metadata row indexes and cuDF plugin deletion-vector predicate pushdown are enabled; CPU fallback otherwise |
| DELETE and UPDATE | GPU for copy-on-write, including liquid-clustered tables, and for supported persistent-DV writes |
| MERGE | GPU, including supported persistent-DV writes |
| OPTIMIZE | GPU for supported native non-clustered and ordinary liquid-clustering write paths; the outer command remains on CPU |
| Auto compaction | GPU for supported inline, deletion-vector-free paths |
| Liquid clustering | GPU for writes, DELETE, UPDATE, MERGE, and ordinary OPTIMIZE |

DBR 17.3 supports GPU data-file writes for qualified liquid-clustering,
CTAS, and RTAS paths while retaining Databricks-native planning and commit
semantics. See [#15278](https://github.com/NVIDIA/cudf-spark/pull/15278) and
[#15320](https://github.com/NVIDIA/cudf-spark/pull/15320) for details and
expected fallback cases. See the [DBR 18 LTS Delta shim notes](https://github.com/NVIDIA/cudf-spark/blob/main/delta-lake/delta-spark410db183/README.md) for the separate DBR 18 LTS implementation and fallback details.

Databricks may patch existing runtime versions without changing the public
runtime line. If a binary compatibility error such as `NoSuchMethodError`
occurs, verify the cuDF plugin and Databricks runtime combination against this
page and the release notes.

Support is operation-specific; use `spark.rapids.sql.explain=NOT_ON_GPU` to
identify CPU fallback in a query plan.

### cuDF Plugin Support Policy for Apache Spark
The cuDF plugin maintains support for Apache Spark versions available for download from [Apache Spark](https://spark.apache.org/downloads.html)

### Download the NVIDIA cuDF plugin for Apache Spark v26.12.0

#### CUDA 12

| Processor | Scala Version | Download Jar | Download Signature | Download From Maven |
|-----------|---------------|--------------|--------------------|---------------------|
| x86_64    | Scala 2.12    | [cuDF plugin v26.12.0](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.12/26.12.0/cudf-spark_2.12-26.12.0.jar) | [Signature](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.12/26.12.0/cudf-spark_2.12-26.12.0.jar.asc) | <pre>&lt;dependency&gt;<br/>    &lt;groupId&gt;com.nvidia&lt;/groupId&gt;<br/>    &lt;artifactId&gt;cudf-spark_2.12&lt;/artifactId&gt;<br/>    &lt;version&gt;26.12.0&lt;/version&gt;<br/>&lt;/dependency&gt;</pre> |
| x86_64    | Scala 2.13    | [cuDF plugin v26.12.0](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.13/26.12.0/cudf-spark_2.13-26.12.0.jar) | [Signature](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.13/26.12.0/cudf-spark_2.13-26.12.0.jar.asc) | <pre>&lt;dependency&gt;<br/>    &lt;groupId&gt;com.nvidia&lt;/groupId&gt;<br/>    &lt;artifactId&gt;cudf-spark_2.13&lt;/artifactId&gt;<br/>    &lt;version&gt;26.12.0&lt;/version&gt;<br/>&lt;/dependency&gt;</pre> |
| arm64     | Scala 2.12    | [cuDF plugin v26.12.0](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.12/26.12.0/cudf-spark_2.12-26.12.0-cuda12-arm64.jar) | [Signature](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.12/26.12.0/cudf-spark_2.12-26.12.0-cuda12-arm64.jar.asc) | <pre>&lt;dependency&gt;<br/>    &lt;groupId&gt;com.nvidia&lt;/groupId&gt;<br/>    &lt;artifactId&gt;cudf-spark_2.12&lt;/artifactId&gt;<br/>    &lt;version&gt;26.12.0&lt;/version&gt;<br/>    &lt;classifier&gt;cuda12-arm64&lt;/classifier&gt;<br/>&lt;/dependency&gt;</pre> |
| arm64     | Scala 2.13    | [cuDF plugin v26.12.0](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.13/26.12.0/cudf-spark_2.13-26.12.0-cuda12-arm64.jar) | [Signature](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.13/26.12.0/cudf-spark_2.13-26.12.0-cuda12-arm64.jar.asc) | <pre>&lt;dependency&gt;<br/>    &lt;groupId&gt;com.nvidia&lt;/groupId&gt;<br/>    &lt;artifactId&gt;cudf-spark_2.13&lt;/artifactId&gt;<br/>    &lt;version&gt;26.12.0&lt;/version&gt;<br/>    &lt;classifier&gt;cuda12-arm64&lt;/classifier&gt;<br/>&lt;/dependency&gt;</pre> |


#### CUDA 13

| Processor | Scala Version | Download Jar | Download Signature | Download From Maven |
|-----------|---------------|--------------|--------------------|---------------------|
| x86_64    | Scala 2.12    | [cuDF plugin v26.12.0](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.12/26.12.0/cudf-spark_2.12-26.12.0-cuda13.jar) | [Signature](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.12/26.12.0/cudf-spark_2.12-26.12.0-cuda13.jar.asc) | <pre>&lt;dependency&gt;<br/>    &lt;groupId&gt;com.nvidia&lt;/groupId&gt;<br/>    &lt;artifactId&gt;cudf-spark_2.12&lt;/artifactId&gt;<br/>    &lt;version&gt;26.12.0&lt;/version&gt;<br/>    &lt;classifier&gt;cuda13&lt;/classifier&gt;<br/>&lt;/dependency&gt;</pre> |
| x86_64    | Scala 2.13    | [cuDF plugin v26.12.0](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.13/26.12.0/cudf-spark_2.13-26.12.0-cuda13.jar) | [Signature](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.13/26.12.0/cudf-spark_2.13-26.12.0-cuda13.jar.asc) | <pre>&lt;dependency&gt;<br/>    &lt;groupId&gt;com.nvidia&lt;/groupId&gt;<br/>    &lt;artifactId&gt;cudf-spark_2.13&lt;/artifactId&gt;<br/>    &lt;version&gt;26.12.0&lt;/version&gt;<br/>    &lt;classifier&gt;cuda13&lt;/classifier&gt;<br/>&lt;/dependency&gt;</pre> |
| arm64     | Scala 2.12    | [cuDF plugin v26.12.0](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.12/26.12.0/cudf-spark_2.12-26.12.0-cuda13-arm64.jar) | [Signature](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.12/26.12.0/cudf-spark_2.12-26.12.0-cuda13-arm64.jar.asc) | <pre>&lt;dependency&gt;<br/>    &lt;groupId&gt;com.nvidia&lt;/groupId&gt;<br/>    &lt;artifactId&gt;cudf-spark_2.12&lt;/artifactId&gt;<br/>    &lt;version&gt;26.12.0&lt;/version&gt;<br/>    &lt;classifier&gt;cuda13-arm64&lt;/classifier&gt;<br/>&lt;/dependency&gt;</pre> |
| arm64     | Scala 2.13    | [cuDF plugin v26.12.0](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.13/26.12.0/cudf-spark_2.13-26.12.0-cuda13-arm64.jar) | [Signature](https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.13/26.12.0/cudf-spark_2.13-26.12.0-cuda13-arm64.jar.asc) | <pre>&lt;dependency&gt;<br/>    &lt;groupId&gt;com.nvidia&lt;/groupId&gt;<br/>    &lt;artifactId&gt;cudf-spark_2.13&lt;/artifactId&gt;<br/>    &lt;version&gt;26.12.0&lt;/version&gt;<br/>    &lt;classifier&gt;cuda13-arm64&lt;/classifier&gt;<br/>&lt;/dependency&gt;</pre> |


The above packages are built against CUDA 12.9 or CUDA 13.4. They are tested on V100, T4, A10, A100, L4, H100, GB100, RTX PRO 4500 and RTX PRO 6000 GPUs.

### Verify signature
* Download the [PUB_KEY](https://keys.openpgp.org/search?q=sw-spark@nvidia.com).
* Import the public key: `gpg --import PUB_KEY`
* Verify the signature for Scala 2.12 jar:
    `gpg --verify cudf-spark_2.12-26.12.0.jar.asc cudf-spark_2.12-26.12.0.jar`
* Verify the signature for Scala 2.13 jar:
    `gpg --verify cudf-spark_2.13-26.12.0.jar.asc cudf-spark_2.13-26.12.0.jar`

The output of signature verify:

	gpg: Good signature from "NVIDIA Spark (For the signature of spark-rapids release jars) <sw-spark@nvidia.com>"

### Release Notes
v26.12.0 includes the following updates:
* Renamed the primary Maven artifacts from `rapids-4-spark_2.12` and `rapids-4-spark_2.13` to `cudf-spark_2.12` and `cudf-spark_2.13` ([#16053](https://github.com/NVIDIA/cudf-spark/pull/16053)). Both the new (`cudf-spark_*`) and legacy (`rapids-4-spark_*`) artifact names will continue to be published on Maven Central during the transition period so existing deployments can migrate without disruption.
* Added support for Apache Spark 4.0.5, 4.1.4, and 4.2.1, added Databricks Runtime 18 ML LTS (18.3) core and Delta Lake support, and retired Databricks Runtime 14.3 ML LTS ([#16773](https://github.com/NVIDIA/cudf-spark/pull/16773), [#16837](https://github.com/NVIDIA/cudf-spark/pull/16837), [#16735](https://github.com/NVIDIA/cudf-spark/pull/16735), [#16291](https://github.com/NVIDIA/cudf-spark/pull/16291), [#16468](https://github.com/NVIDIA/cudf-spark/pull/16468), [#16525](https://github.com/NVIDIA/cudf-spark/pull/16525), [#16612](https://github.com/NVIDIA/cudf-spark/pull/16612), [#17122](https://github.com/NVIDIA/cudf-spark/pull/17122))
* Expanded Delta Lake GPU acceleration with persistent deletion-vector DML writes and concurrent per-task DV writes on Databricks 17.3/18.3, `OPTIMIZE ... ZORDER BY` on OSS Delta 3.3–4.3, Delta 4.3 `replaceOn`/`replaceUsing` selective replacement, DataSource V2 and server-side planned Parquet scans, and support for Delta 4.3.1 and 4.3.2.x on Spark 4.0.1 and 4.1.1. On Spark 4.0.5, Delta Lake GPU support is limited to Delta 4.0.x ([#16183](https://github.com/NVIDIA/cudf-spark/pull/16183), [#17050](https://github.com/NVIDIA/cudf-spark/pull/17050), [#17103](https://github.com/NVIDIA/cudf-spark/pull/17103), [#16727](https://github.com/NVIDIA/cudf-spark/pull/16727), [#16759](https://github.com/NVIDIA/cudf-spark/pull/16759), [#16619](https://github.com/NVIDIA/cudf-spark/pull/16619), [#16390](https://github.com/NVIDIA/cudf-spark/pull/16390), [#16350](https://github.com/NVIDIA/cudf-spark/pull/16350), [#16649](https://github.com/NVIDIA/cudf-spark/pull/16649), [#17030](https://github.com/NVIDIA/cudf-spark/pull/17030), [#17137](https://github.com/NVIDIA/cudf-spark/pull/17137), [#17166](https://github.com/NVIDIA/cudf-spark/pull/17166), [#17201](https://github.com/NVIDIA/cudf-spark/pull/17201))
* Restored GPU acceleration for Delta Lake 4.1.1.x on Apache Spark 4.1.1 ([#17564](https://github.com/NVIDIA/cudf-spark/pull/17564))
* Enabled GPU acceleration for Apache Iceberg v3 tables by default, added Iceberg v3 initial defaults on reads, write defaults, row-lineage writes, Iceberg Variant reads, post-scan small-batch coalescing, and Iceberg support on Spark 4.0.5 and 4.1.4 ([#17168](https://github.com/NVIDIA/cudf-spark/pull/17168), [#15624](https://github.com/NVIDIA/cudf-spark/pull/15624), [#17100](https://github.com/NVIDIA/cudf-spark/pull/17100), [#16036](https://github.com/NVIDIA/cudf-spark/pull/16036), [#16445](https://github.com/NVIDIA/cudf-spark/pull/16445), [#16943](https://github.com/NVIDIA/cudf-spark/pull/16943), [#16969](https://github.com/NVIDIA/cudf-spark/pull/16969))
* Integrated the cuDF hybrid Parquet reader with filter pushdown, multithreaded execution, and KvikIO/GDS native file reads, enabled GZIP Parquet writes and non-UTC ORC timestamp writes, and added adaptive scan split sizing ([#16534](https://github.com/NVIDIA/cudf-spark/pull/16534), [#16459](https://github.com/NVIDIA/cudf-spark/pull/16459), [#16826](https://github.com/NVIDIA/cudf-spark/pull/16826), [#17023](https://github.com/NVIDIA/cudf-spark/pull/17023), [#17024](https://github.com/NVIDIA/cudf-spark/pull/17024), [#16344](https://github.com/NVIDIA/cudf-spark/pull/16344), [#16039](https://github.com/NVIDIA/cudf-spark/pull/16039), [#16726](https://github.com/NVIDIA/cudf-spark/pull/16726))
* Expanded GPU SQL and expression support with GPU `from_protobuf` proto2 decoding, experimental Project AST JIT, GPU `unhex`, `DECIMAL` targets in `try_variant_get`, `binary` min/max aggregations, descending and nullable exact percentiles, scale-zero floating-point `ROUND`/`BROUND`, and `CORRECTED` CSV/timestamp parsing ([#16452](https://github.com/NVIDIA/cudf-spark/pull/16452), [#16532](https://github.com/NVIDIA/cudf-spark/pull/16532), [#16697](https://github.com/NVIDIA/cudf-spark/pull/16697), [#15312](https://github.com/NVIDIA/cudf-spark/pull/15312), [#16677](https://github.com/NVIDIA/cudf-spark/pull/16677), [#17113](https://github.com/NVIDIA/cudf-spark/pull/17113), [#16348](https://github.com/NVIDIA/cudf-spark/pull/16348), [#16831](https://github.com/NVIDIA/cudf-spark/pull/16831), [#16303](https://github.com/NVIDIA/cudf-spark/pull/16303), [#16297](https://github.com/NVIDIA/cudf-spark/pull/16297), [#16277](https://github.com/NVIDIA/cudf-spark/pull/16277), [#16670](https://github.com/NVIDIA/cudf-spark/pull/16670), [#16357](https://github.com/NVIDIA/cudf-spark/pull/16357), [#16669](https://github.com/NVIDIA/cudf-spark/pull/16669))
* Improved join, shuffle, and host-memory efficiency with opt-in driverless GPU broadcast joins, cached broadcast semi/anti join reuse, opt-in query-end UCX shuffle reclaim, opt-in pageable host memory pool fallback, fused Murmur3 shuffle partitioning, halved GPU Kudo read host memory, and improved R2C retry splits ([#16720](https://github.com/NVIDIA/cudf-spark/pull/16720), [#16071](https://github.com/NVIDIA/cudf-spark/pull/16071), [#16806](https://github.com/NVIDIA/cudf-spark/pull/16806), [#16740](https://github.com/NVIDIA/cudf-spark/pull/16740), [#16789](https://github.com/NVIDIA/cudf-spark/pull/16789), [#16135](https://github.com/NVIDIA/cudf-spark/pull/16135), [#14073](https://github.com/NVIDIA/cudf-spark/pull/14073), [#16719](https://github.com/NVIDIA/cudf-spark/pull/16719))
* Added history metrics store integration and a standalone distribution JAR inspection CLI, and fixed `COUNT(DISTINCT)` cross-batch overcounts, `GpuUnionExec` partitioning drift, multithreaded shuffle abort use-after-free, and disk-spill task interruption deadlocks ([#15769](https://github.com/NVIDIA/cudf-spark/pull/15769), [#16099](https://github.com/NVIDIA/cudf-spark/pull/16099), [#17170](https://github.com/NVIDIA/cudf-spark/pull/17170), [#17093](https://github.com/NVIDIA/cudf-spark/pull/17093), [#17160](https://github.com/NVIDIA/cudf-spark/pull/17160), [#16326](https://github.com/NVIDIA/cudf-spark/pull/16326))

For a detailed list of changes, please refer to the
[CHANGELOG](https://github.com/NVIDIA/cudf-spark/blob/main/CHANGELOG.md).

## Archived releases

As new releases come out, previous ones will still be available in [archived releases](./archive.md).
