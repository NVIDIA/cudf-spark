# Change log
Generated on 2026-12-18

## Release 26.12

### Features
|||
|:---|:---|
|[#17559](https://github.com/NVIDIA/cudf-spark/issues/17559)|The Delta 4.1 shim rejects patch releases newer than 4.1.0|
|[#11919](https://github.com/NVIDIA/cudf-spark/issues/11919)|[FEA][AUDIT][SPARK-50315][SQL] Support custom metrics for V1Fallback writes|
|[#17367](https://github.com/NVIDIA/cudf-spark/issues/17367)|[FEA] allow IPC handoff of a GPU buffer to an external process|
|[#16016](https://github.com/NVIDIA/cudf-spark/issues/16016)|[FEA] Alias spark.rapids.* configurations under spark.cudf.*|
|[#17044](https://github.com/NVIDIA/cudf-spark/issues/17044)|[FEA] Delta Lake: cover OPTIMIZE partition-value normalization (delta-io/delta#6624) with auto-compact tests|
|[#16282](https://github.com/NVIDIA/cudf-spark/issues/16282)|[FEA] Complete Delta Lake support for Databricks-18.3|
|[#17167](https://github.com/NVIDIA/cudf-spark/issues/17167)|[FEA] Enable iceberg v3 by default|
|[#16114](https://github.com/NVIDIA/cudf-spark/issues/16114)|[FEA] Add support for Spark 4.2.1|
|[#16977](https://github.com/NVIDIA/cudf-spark/issues/16977)|[FEA] from_protobuf: decode messages with empty nested message types on the GPU instead of falling back|
|[#15437](https://github.com/NVIDIA/cudf-spark/issues/15437)|[FEA] Iceberg v3: support initial-default and write-default semantics|
|[#16554](https://github.com/NVIDIA/cudf-spark/issues/16554)|[FEA] Improve iceberg's metadata only read path.|
|[#16684](https://github.com/NVIDIA/cudf-spark/issues/16684)|[FEA] Retire support for Databricks 14.3 ML LTS|
|[#16995](https://github.com/NVIDIA/cudf-spark/issues/16995)|[FEA] Support Delta Lake 4.3 `delta.parquet.format.version` table property|
|[#16973](https://github.com/NVIDIA/cudf-spark/issues/16973)|[FEA] [AutoSparkUT] Enable Spark 4.2 inherited unit tests in premerge|
|[#16865](https://github.com/NVIDIA/cudf-spark/issues/16865)|[FEA] Support GenerateIdentityValues so a MERGE into a Delta identity table stays on the GPU (Databricks 17.3)|
|[#16635](https://github.com/NVIDIA/cudf-spark/issues/16635)|[FEA] Validate Delta 4.3 DELETE zero metrics and MERGE analyzer errors on GPU|
|[#16621](https://github.com/NVIDIA/cudf-spark/issues/16621)|[FEA] Add Delta Lake support for Spark 4.2.1|
|[#16101](https://github.com/NVIDIA/cudf-spark/issues/16101)|[FEA] Add support for Spark 4.1.4|
|[#16115](https://github.com/NVIDIA/cudf-spark/issues/16115)|[FEA] Add support for Spark 4.0.5|
|[#16623](https://github.com/NVIDIA/cudf-spark/issues/16623)|[FEA] Add Delta Lake support for Spark 4.1.4|
|[#16625](https://github.com/NVIDIA/cudf-spark/issues/16625)|[FEA] Add Delta Lake support for Spark 4.0.5|
|[#16823](https://github.com/NVIDIA/cudf-spark/issues/16823)|[FEA] Size file scan splits from learned decode-expansion history|
|[#17005](https://github.com/NVIDIA/cudf-spark/issues/17005)|[FEA] Retire the internal Kudo shuffle debug dump|
|[#16624](https://github.com/NVIDIA/cudf-spark/issues/16624)|[FEA] Add Apache Iceberg support for Spark 4.1.4|
|[#16626](https://github.com/NVIDIA/cudf-spark/issues/16626)|[FEA] Add Apache Iceberg support for Spark 4.0.5|
|[#16985](https://github.com/NVIDIA/cudf-spark/issues/16985)|[FEA] Add GPU support for OPTIMIZE ... ZORDER BY on OSS Delta Lake 3.3 - 4.3|
|[#16280](https://github.com/NVIDIA/cudf-spark/issues/16280)|[FEA] GPU acceleration for Delta 4.3 selective replacement with replaceOn and replaceUsing|
|[#16610](https://github.com/NVIDIA/cudf-spark/issues/16610)|[FEA] Verify GPU dynamic partition overwrite normalizes partition values for Delta 4.3|
|[#16743](https://github.com/NVIDIA/cudf-spark/issues/16743)|[FEA] Stopgap for #13918: slice scan batches so input_file_name() cannot overflow the 2 GiB string limit|
|[#16766](https://github.com/NVIDIA/cudf-spark/issues/16766)|[AI-AUDIT] Track array set-operation normalization for Spark 4.0.5, 4.1.4, and 4.2.1 (SPARK-59602)|
|[#16833](https://github.com/NVIDIA/cudf-spark/issues/16833)|[FEA] Add foundational Spark 4.1.4 shim profile|
|[#16077](https://github.com/NVIDIA/cudf-spark/issues/16077)|Reclaim RAPIDS GPU shuffle state at the SQL-execution boundary|
|[#15385](https://github.com/NVIDIA/cudf-spark/issues/15385)|[FEA] ORC write supports non-UTC timezone|
|[#16561](https://github.com/NVIDIA/cudf-spark/issues/16561)|[Unified reader] F2: Implement the UnifiedReader execution and cleanup loop|
|[#16560](https://github.com/NVIDIA/cudf-spark/issues/16560)|[Unified reader] F5: Add Java interoperability and resource-ownership adapters|
|[#16489](https://github.com/NVIDIA/cudf-spark/issues/16489)|[FEA] Support Databricks Delta MERGE `ChecksumExpression` on the GPU|
|[#16559](https://github.com/NVIDIA/cudf-spark/issues/16559)|[Unified reader] F1: Define reader contracts and owned handoffs|
|[#15993](https://github.com/NVIDIA/cudf-spark/issues/15993)|[FEA] [DV] Accelerate DML writes to DV-enabled tables on Databricks 17.3|
|[#16505](https://github.com/NVIDIA/cudf-spark/issues/16505)|[FEA] Support (?i) inline flags whose scope crosses a choice ('\|') alternative in regex patterns|
|[#12579](https://github.com/NVIDIA/cudf-spark/issues/12579)|[FEA] Support `org.apache.spark.sql.catalyst.expressions.Unhex`|
|[#16349](https://github.com/NVIDIA/cudf-spark/issues/16349)|[FEA] Support GPU Parquet execution for Delta server-side planned scans|
|[#16389](https://github.com/NVIDIA/cudf-spark/issues/16389)|[FEA] Support Delta DataSource V2 batch scans|
|[#12820](https://github.com/NVIDIA/cudf-spark/issues/12820)|[FEA] Build against $SPARK_HOME jars instead of Maven|
|[#15443](https://github.com/NVIDIA/cudf-spark/issues/15443)|[FEA] Iceberg v3: fall back to CPU for encrypted tables|
|[#16308](https://github.com/NVIDIA/cudf-spark/issues/16308)|[TASK] A failed UCX shuffle transfer surfaces as a timeout|
|[#16233](https://github.com/NVIDIA/cudf-spark/issues/16233)|[FEA] Follow up CSV split retry with general BOM handling and JSON split recovery|
|[#16413](https://github.com/NVIDIA/cudf-spark/issues/16413)|[FEA] Cover nested list type promotion in Iceberg reads|
|[#9718](https://github.com/NVIDIA/cudf-spark/issues/9718)|[FEA] GZIP parquet writing support|
|[#8643](https://github.com/NVIDIA/cudf-spark/issues/8643)|[FEA] Support binary type in `min`/`max` aggregations|
|[#16311](https://github.com/NVIDIA/cudf-spark/issues/16311)|[FEA] Add support for Delta 4.2 forced statistics collection|
|[#16304](https://github.com/NVIDIA/cudf-spark/issues/16304)|[FEA] INSERT ... BY NAME schema evolution support|
|[#16007](https://github.com/NVIDIA/cudf-spark/issues/16007)|[FEA] Enable cached broadcast hash joins for semi/anti joins|
|[#15441](https://github.com/NVIDIA/cudf-spark/issues/15441)|[FEA] Iceberg v3: preserve row lineage in GPU writes|

### Performance
|||
|:---|:---|
|[#16095](https://github.com/NVIDIA/cudf-spark/issues/16095)|Fuse paired correlated existence checks into counted grouped state|
|[#16092](https://github.com/NVIDIA/cudf-spark/issues/16092)|Broadcast filtered dimensions only with safe size admission|
|[#16091](https://github.com/NVIDIA/cudf-spark/issues/16091)|Prefilter aggregate fact inputs with an existing selective dimension|
|[#16090](https://github.com/NVIDIA/cudf-spark/issues/16090)|Reorder selective dimension joins before large fact-chain shuffles|
|[#16086](https://github.com/NVIDIA/cudf-spark/issues/16086)|Add a fail-closed driver-free GPU-resident broadcast path|
|[#17186](https://github.com/NVIDIA/cudf-spark/issues/17186)|[BUG] Iceberg scans issue redundant S3 HEAD requests|
|[#17027](https://github.com/NVIDIA/cudf-spark/issues/17027)|Reduce executor metric timing overhead|
|[#16519](https://github.com/NVIDIA/cudf-spark/issues/16519)|[FEA] Improve file partitioning for Delta server side planned GPU scans|
|[#16787](https://github.com/NVIDIA/cudf-spark/issues/16787)|[FEA] Fuse Spark hash and pmod when generating shuffle partition IDs|
|[#16675](https://github.com/NVIDIA/cudf-spark/issues/16675)|[FEA] Enable compatible floating-point ROUND/BROUND at scale zero on GPU|
|[#16629](https://github.com/NVIDIA/cudf-spark/issues/16629)|[FEA] Copy Arrow batches into host columns in bulk in HostColumnarToGpu, including binary columns|
|[#15445](https://github.com/NVIDIA/cudf-spark/issues/15445)|Slow Delta write with liquid clustering|
|[#16134](https://github.com/NVIDIA/cudf-spark/issues/16134)|[FEA] gpu kudo deserialization uses 2x host memory when buffers have spilled|

### Bugs Fixed
|||
|:---|:---|
|[#17503](https://github.com/NVIDIA/cudf-spark/issues/17503)|[BUG] GPU Delta INSERT returns no result row on Databricks 17.3/18.3|
|[#17487](https://github.com/NVIDIA/cudf-spark/issues/17487)|[BUG] Validate the GPU Delta statistics layout with explicit statistics columns on DBR|
|[#17477](https://github.com/NVIDIA/cudf-spark/issues/17477)|[BUG] DBR 18.3 GPU writes fail for clustered Delta CTAS and OPTIMIZE with expression statistics|
|[#17415](https://github.com/NVIDIA/cudf-spark/issues/17415)|[BUG] Iceberg copy-on-write DELETE, UPDATE and MERGE leak GPU memory on Spark 4.x|
|[#17424](https://github.com/NVIDIA/cudf-spark/issues/17424)|[BUG] Threaded shuffle writer throws IllegalStateException during multi-batch abort and caused UT failure|
|[#16868](https://github.com/NVIDIA/cudf-spark/issues/16868)|[BUG] Delta 4.3 GPU saveAsTable(mode="overwrite") ignores partitionOverwriteMode=dynamic and replaces the whole table|
|[#16362](https://github.com/NVIDIA/cudf-spark/issues/16362)|[BUG] ParquetCacheBatchSerializer java OOM - improve memory management|
|[#17364](https://github.com/NVIDIA/cudf-spark/issues/17364)|[BUG] Delta deletion-vector test expects six files after append but finds three on Databricks 18.3|
|[#17284](https://github.com/NVIDIA/cudf-spark/issues/17284)|[BUG] test_delta_write_round_trip_managed compares file byte counts in operationMetrics|
|[#17393](https://github.com/NVIDIA/cudf-spark/issues/17393)|Delta V2 output partitioning fails with Delta 4.3|
|[#14076](https://github.com/NVIDIA/cudf-spark/issues/14076)|[BUG] NDS2.0 query16 validation failure due to unmatched results(intermittent)|
|[#16756](https://github.com/NVIDIA/cudf-spark/issues/16756)|[BUG] A GPU merge count with no GROUP BY returns null when its input is only empty batches|
|[#17047](https://github.com/NVIDIA/cudf-spark/issues/17047)|[BUG] Parquet hybrid-scan auto_local test expects a fallback after a successful read on Dataproc|
|[#16858](https://github.com/NVIDIA/cudf-spark/issues/16858)|[BUG] [AutoSparkUT] Binary map_zip_with repeats values and loses missing-side nulls|
|[#17281](https://github.com/NVIDIA/cudf-spark/issues/17281)|[BUG] map_zip_with returns values attached to the wrong keys|
|[#17351](https://github.com/NVIDIA/cudf-spark/issues/17351)|[BUG] Ordinary Delta OPTIMIZE fails instead of falling back on DV-enabled OSS Delta tables when persistent DV writes are disabled|
|[#17063](https://github.com/NVIDIA/cudf-spark/issues/17063)|[BUG] test_path_characters fails in nightly CI: InvalidPathException on non-ASCII path (non-UTF-8 JVM locale)|
|[#16872](https://github.com/NVIDIA/cudf-spark/issues/16872)|[BUG] Driverless broadcast metric assertion fails on Spark 3.4.0 and 3.5.0|
|[#17289](https://github.com/NVIDIA/cudf-spark/issues/17289)|[BUG] test_delta_dml_many_packed_dv_files counts zero DV files when Spark testing mode is on|
|[#17003](https://github.com/NVIDIA/cudf-spark/issues/17003)|[BUG] RDD actions over a single-partition GPU shuffle fail in UCX mode|
|[#17002](https://github.com/NVIDIA/cudf-spark/issues/17002)|[BUG] RDD actions over a single-partition GPU shuffle hang with GPU kudo writes|
|[#17266](https://github.com/NVIDIA/cudf-spark/issues/17266)|[BUG] Delta MERGE fails to plan on GPU when the source has an aliased sort order|
|[#16890](https://github.com/NVIDIA/cudf-spark/issues/16890)|[BUG] Cast float/double to decimal returns wrong values instead of null on overflow|
|[#17120](https://github.com/NVIDIA/cudf-spark/issues/17120)|[BUG] Iceberg Parquet writer throws ClassCastException while writing nested UUID test data|
|[#17288](https://github.com/NVIDIA/cudf-spark/issues/17288)|[BUG] Iceberg v3 read test fails during schema setup with a zero decimal default|
|[#16805](https://github.com/NVIDIA/cudf-spark/issues/16805)|[BUG] GpuMultiContains fails with "num_blocks must be > 0" on a zero-row batch (Delta deletion vector covering a whole row group)|
|[#16085](https://github.com/NVIDIA/cudf-spark/issues/16085)|Install late optimizer rules deterministically before the first query|
|[#17070](https://github.com/NVIDIA/cudf-spark/issues/17070)|[BUG] Running SUM raises overflow for valid BIGINT prefixes|
|[#17132](https://github.com/NVIDIA/cudf-spark/issues/17132)|[BUG] Delta INSERT into a liquid clustered table runs its query twice on Databricks 17.3, ClassCastException GpuColumnarToRowExec to AdaptiveSparkPlanExec|
|[#16914](https://github.com/NVIDIA/cudf-spark/issues/16914)|[BUG] slice throws on GPU for rows Spark never checks|
|[#16778](https://github.com/NVIDIA/cudf-spark/issues/16778)|[BUG] AST JIT tests fail on Dataproc Serverless 2.2: RTCX OccupancyMaxPotentialBlockSize invalid resource handle|
|[#16925](https://github.com/NVIDIA/cudf-spark/issues/16925)|[BUG] count(DISTINCT) with another aggregate over-counts when input spans multiple batches|
|[#17111](https://github.com/NVIDIA/cudf-spark/issues/17111)|[BUG] AST JIT leaf types accept unsupported types and GpuLiteral.convertToAst throws NPE on null StringType|
|[#17081](https://github.com/NVIDIA/cudf-spark/issues/17081)|[BUG] Shuffle merger thread segfaults in RapidsShuffleThreadedWriterSuite|
|[#16895](https://github.com/NVIDIA/cudf-spark/issues/16895)|[BUG] Decimal add/subtract returns wrong results on Blackwell for batches over 256 rows|
|[#17075](https://github.com/NVIDIA/cudf-spark/issues/17075)|[BUG] GPU LIKE misses wildcards after escaped escape characters|
|[#17126](https://github.com/NVIDIA/cudf-spark/issues/17126)|[BUG] Delta 4.2.0 test catalog missing on Spark 4.0.5 and 4.1.4; checkpoint read fails on 4.1.4|
|[#17135](https://github.com/NVIDIA/cudf-spark/issues/17135)|[BUG] Restore Delta stub for Spark 4.1.2 and 4.1.3 profiles|
|[#9387](https://github.com/NVIDIA/cudf-spark/issues/9387)|[BUG] String columns written with `fastparquet` are read differently with Spark RAPIDS|
|[#16542](https://github.com/NVIDIA/cudf-spark/issues/16542)|[BUG] GPU partitioned writes merge 0.0 and -0.0 partitions; Iceberg merge-on-read DELETE leaves deleted rows visible|
|[#16543](https://github.com/NVIDIA/cudf-spark/issues/16543)|[BUG] Iceberg equality deletes on FLOAT/DOUBLE columns delete both 0.0 and -0.0 on GPU|
|[#16870](https://github.com/NVIDIA/cudf-spark/issues/16870)|[BUG] Databricks test.sh skips Delta Lake integration tests when testing prebuilt plugin jars|
|[#14634](https://github.com/NVIDIA/cudf-spark/issues/14634)|[AutoSparkUT] percentile_approx with null values in group-by - GPU Execution Issue|
|[#17045](https://github.com/NVIDIA/cudf-spark/issues/17045)|[BUG] Unsupported Delta Lake version throws an exception instead of falling back|
|[#16876](https://github.com/NVIDIA/cudf-spark/issues/16876)|[BUG] Delta tables are read as plain Parquet on the GPU when no Delta provider claims them, returning nulls for column-mapping tables|
|[#17004](https://github.com/NVIDIA/cudf-spark/issues/17004)|[BUG] An unsupported Delta Lake runtime breaks non-Delta queries during GPU planning|
|[#17152](https://github.com/NVIDIA/cudf-spark/issues/17152)|[BUG] ARM64 Spark Connect smoke test fails to import gRPC with missing GLIBCXX_3.4.32|
|[#17046](https://github.com/NVIDIA/cudf-spark/issues/17046)|[BUG] GPU Delta DELETE fails with row tracking and deletion vectors on Databricks 17.3|
|[#17125](https://github.com/NVIDIA/cudf-spark/issues/17125)|[BUG] Spark 3.5.0 cache test incorrectly requires a GPU scan for row input with AQE|
|[#17092](https://github.com/NVIDIA/cudf-spark/issues/17092)|[BUG] GpuUnionExec misses AttributeMap semantics on Spark 4.1/4.2|
|[#16757](https://github.com/NVIDIA/cudf-spark/issues/16757)|[BUG] Crash with GPU execution and `DefaultCachedBatchSerializer`|
|[#16918](https://github.com/NVIDIA/cudf-spark/issues/16918)|[BUG] aggregate drops a narrowing cast on the accumulator and returns wrong results|
|[#16862](https://github.com/NVIDIA/cudf-spark/issues/16862)|[BUG] Spark 5.0 tests module does not compile: `TaskContext.addTaskPreCompletionListener` (SPARK-60113)|
|[#17080](https://github.com/NVIDIA/cudf-spark/issues/17080)|[BUG] Parquet decimal scale boundary test finds one input file on Spark 3.3.0|
|[#16714](https://github.com/NVIDIA/cudf-spark/issues/16714)|[BUG] RowToColumnarIterator over-reserves host memory from batchSizeBytes|
|[#16606](https://github.com/NVIDIA/cudf-spark/issues/16606)|[BUG] Broadcast join build-side projection evaluates unfinished scalar subquery|
|[#17013](https://github.com/NVIDIA/cudf-spark/issues/17013)|[BUG] BroadcastLocalPropertySuite cancellation test can reach cancel after the broadcast future has already failed|
|[#16807](https://github.com/NVIDIA/cudf-spark/issues/16807)|[BUG] ORC multi-file reads return corrupt strings when combined files have different compression block sizes|
|[#17029](https://github.com/NVIDIA/cudf-spark/issues/17029)|[BUG] assert_gpu_and_cpu_error allows CPU success when both sides should fail|
|[#16636](https://github.com/NVIDIA/cudf-spark/issues/16636)|[BUG] Parquet read of a column named a.b returns wrong values or fails when a struct a has a field b|
|[#16320](https://github.com/NVIDIA/cudf-spark/issues/16320)|[BUG] Iceberg S3Tables test_iceberg_read_metadata_columns_with_partition_evolution[MULTITHREADED] exceeds 3600s Spark job timeout, cascading to stopped SparkContext failures|
|[#16631](https://github.com/NVIDIA/cudf-spark/issues/16631)|[BUG] HostMemoryPool waiters sleep until the acquisition timeout after the last runner completes|
|[#17036](https://github.com/NVIDIA/cudf-spark/issues/17036)|[BUG] [AutoSparkUT] Parquet V2 fallback test can fail on an extra query listener callback|
|[#16373](https://github.com/NVIDIA/cudf-spark/issues/16373)|[BUG] PCBS cannot cache a UDT column after a shuffle on Spark 4.x|
|[#15186](https://github.com/NVIDIA/cudf-spark/issues/15186)|[BUG][AutoSparkUT]GPU ORC writer produces incorrect top-level struct column statistics, causing wrong COUNT(struct) with Spark ORC aggregate pushdown|
|[#16552](https://github.com/NVIDIA/cudf-spark/issues/16552)|[AI-AUDIT] Match Spark PARQUET_FIELD_REQUESTED_MORE_THAN_ONCE check in GPU Parquet schema clipping|
|[#16765](https://github.com/NVIDIA/cudf-spark/issues/16765)|[AI-AUDIT] Match ORC TIMESTAMP inference under TIMESTAMP_NTZ on Spark 4.0.5, 4.1.4, and 4.2.1 (SPARK-60400)|
|[#17011](https://github.com/NVIDIA/cudf-spark/issues/17011)|[BUG] nightly build fails extracting libcudf native chunks|
|[#16690](https://github.com/NVIDIA/cudf-spark/issues/16690)|[BUG] Legacy Project AST fails with "Cannot convert GpuContains to AST" for instr(s, x) > 0|
|[#16691](https://github.com/NVIDIA/cudf-spark/issues/16691)|[BUG] Legacy Project AST logs a WARN for most Projects under the default NOT_ON_GPU explain|
|[#16998](https://github.com/NVIDIA/cudf-spark/issues/16998)|[BUG] Validate Iceberg Matrix is failing on CI|
|[#16796](https://github.com/NVIDIA/cudf-spark/issues/16796)|[BUG] Delta optimized write fails with `None.get` on a partitioned table that uses column mapping|
|[#16634](https://github.com/NVIDIA/cudf-spark/issues/16634)|[BUG] Parquet read of a decimal at a lower precision returns values outside the read type's range|
|[#16300](https://github.com/NVIDIA/cudf-spark/issues/16300)|[BUG] UCX nightly (Spark 3.3.0 standalone): 14 integration tests fail - 'thread not a dedicated task thread', 'ColumnVectors can't be null or empty', kudo dump path missing|
|[#16984](https://github.com/NVIDIA/cudf-spark/issues/16984)|[BUG] test_delta_merge_input_file_name_sliced_large_batch fails on Spark < 3.5.3|
|[#16982](https://github.com/NVIDIA/cudf-spark/issues/16982)|[BUG] Retry task state left by GpuNullBatchIteratorSuite fails OOM-injection tests in later suites|
|[#16950](https://github.com/NVIDIA/cudf-spark/issues/16950)|[BUG] WithRetrySuite inherits stale retry state in persistent parallel test workers|
|[#16889](https://github.com/NVIDIA/cudf-spark/issues/16889)|[BUG]Table/SessionCatalog test suite is not selected for Spark 4.0 (shim404)|
|[#16834](https://github.com/NVIDIA/cudf-spark/issues/16834)|[AI-AUDIT] Fallback extreme decimal rescaling for SPARK-60119 on Spark 4.0.5, 4.1.4, and 4.2.1|
|[#16944](https://github.com/NVIDIA/cudf-spark/issues/16944)|[BUG] Local history provider fails to open: provider-runtime is packaged under spark-shared|
|[#16869](https://github.com/NVIDIA/cudf-spark/issues/16869)|[BUG] test_rtas_encryption_fallback fails on Spark 3.5.4 / Iceberg 1.10.1 with S3 Tables: `AppendDataExec` not in allow_non_gpu|
|[#16804](https://github.com/NVIDIA/cudf-spark/issues/16804)|[BUG] GPU ORC scan ignores filterPushdown=false and drops matching rows|
|[#16885](https://github.com/NVIDIA/cudf-spark/issues/16885)|[BUG] Spark 4.1.4 generated support CSVs are stale|
|[#16764](https://github.com/NVIDIA/cudf-spark/issues/16764)|[AI-AUDIT] Match sequence overflow handling on Spark 4.0.5, 4.1.4, and 4.2.1 (SPARK-58821)|
|[#16770](https://github.com/NVIDIA/cudf-spark/issues/16770)|[BUG] The LZ4 shuffle decompressor leaks a reference on its inputs when an output allocation fails|
|[#16734](https://github.com/NVIDIA/cudf-spark/issues/16734)|[BUG] Widespread native SIGSEGV during ORC and Parquet reads|
|[#16840](https://github.com/NVIDIA/cudf-spark/issues/16840)|[BUG] Nightly builds blocked by ExecutorBroadcastFaultSupportSuite Arm import|
|[#16784](https://github.com/NVIDIA/cudf-spark/issues/16784)|[BUG] Spark master test compilation fails on unsupported enableSortedMerge parameter|
|[#16800](https://github.com/NVIDIA/cudf-spark/issues/16800)|[BUG] shim-source-graph-tests fails on stale Databricks Parquet provider baseline|
|[#16180](https://github.com/NVIDIA/cudf-spark/issues/16180)|[BUG] ParquetCachedBatchSerializer CPU columnar read fails|
|[#16640](https://github.com/NVIDIA/cudf-spark/issues/16640)|[BUG] Parquet cache columnar read fails across classloaders|
|[#16028](https://github.com/NVIDIA/cudf-spark/issues/16028)|[BUG] Rows-only batches crash ConditionalNestedLoopJoinIterator|
|[#16522](https://github.com/NVIDIA/cudf-spark/issues/16522)|[BUG] Existence join building left returns wrong rows or fails on the GPU|
|[#16771](https://github.com/NVIDIA/cudf-spark/issues/16771)|[BUG] Hybrid-scan Parquet tests fail on Databricks 14.3 with "columns are matched by Parquet field ID"|
|[#16380](https://github.com/NVIDIA/cudf-spark/issues/16380)|[BUG] RapidsShuffleThreadedWriterSuite intermittently fails due to fixed exception-wrapper depth|
|[#16144](https://github.com/NVIDIA/cudf-spark/issues/16144)|[BUG] With a shuffle compression codec, UCX and CACHE_ONLY shuffle free cached buffers that ShuffleBufferCatalog still holds|
|[#16750](https://github.com/NVIDIA/cudf-spark/issues/16750)|[BUG] Combined-JAR smoke test fails loading OptimizerConf|
|[#16137](https://github.com/NVIDIA/cudf-spark/issues/16137)|[BUG] Missing caching-shuffle output surfaces as MatchError or a 120 s timeout, not a fetch failure|
|[#16486](https://github.com/NVIDIA/cudf-spark/issues/16486)|[BUG] Unanswered UCX metadata requests leak past task end|
|[#16747](https://github.com/NVIDIA/cudf-spark/issues/16747)|[BUG] Maven Central HTTP 429 blocks CI dependency resolution (observed across Databricks runtimes)|
|[#16689](https://github.com/NVIDIA/cudf-spark/issues/16689)|[BUG] Spark master (spark500) build fails: GpuJsonScan CreateJacksonParser.text overload not applicable|
|[#16657](https://github.com/NVIDIA/cudf-spark/issues/16657)|[BUG] Persistent test workers retain plan capture across suites|
|[#16722](https://github.com/NVIDIA/cudf-spark/issues/16722)|[BUG] Dataproc Serverless 2.2 test collection fails importing protobuf descriptor_pb2|
|[#16458](https://github.com/NVIDIA/cudf-spark/issues/16458)|[BUG] A GPU round-robin repartition can duplicate or drop rows when Spark reruns part of its map stage|
|[#16628](https://github.com/NVIDIA/cudf-spark/issues/16628)|[BUG] HostColumnarToGpu produces corrupt columns or fails for some Arrow inputs|
|[#16485](https://github.com/NVIDIA/cudf-spark/issues/16485)|[BUG] UCX server sends no reply to a metadata request it cannot serve|
|[#15671](https://github.com/NVIDIA/cudf-spark/issues/15671)|[BUG] DLRM dictionary generation repeatedly hits GPU OOM during CSV read and aggregation|
|[#16650](https://github.com/NVIDIA/cudf-spark/issues/16650)|[BUG] optime metric is wrong in AQE when nodes are wrapped in TableCacheQueryStageExec|
|[#16358](https://github.com/NVIDIA/cudf-spark/issues/16358)|[BUG] DBR 17.3 managed saveAsTable leaves the V1 append wrapper on CPU|
|[#13106](https://github.com/NVIDIA/cudf-spark/issues/13106)|[BUG] `delta_lake_write_test::test_delta_write_round_trip_managed` fails due to mismatched output on Databricks 14.3|
|[#16664](https://github.com/NVIDIA/cudf-spark/issues/16664)|[BUG] remove/update zstd link|
|[#16314](https://github.com/NVIDIA/cudf-spark/issues/16314)|[BUG][DBR 18.3] Delta MERGE schema evolution fails with a cuDF concatenate type mismatch|
|[#16652](https://github.com/NVIDIA/cudf-spark/issues/16652)|[BUG] to_binary/try_to_binary hex integration tests fail on Spark 3.4.0: codegen 'Unknown variable or type "BASE64"'|
|[#16484](https://github.com/NVIDIA/cudf-spark/issues/16484)|[BUG] Local read of removed caching-shuffle output raises no fetch failure|
|[#16157](https://github.com/NVIDIA/cudf-spark/issues/16157)|[BUG] Unsupported quantified \| in regexp_extract|
|[#16613](https://github.com/NVIDIA/cudf-spark/issues/16613)|[BUG] Key only range sampling falls back to full width scans for liquid clustering random keys|
|[#16616](https://github.com/NVIDIA/cudf-spark/issues/16616)|[BUG][DBR 18.3] CSV BOM-only first data record returns #x00 instead of null|
|[#16615](https://github.com/NVIDIA/cudf-spark/issues/16615)|[BUG][DBR 18.3] CSV corrected-date parsing returns different values from CPU|
|[#16312](https://github.com/NVIDIA/cudf-spark/issues/16312)|[BUG][DBR 18.3] Delta writes fail GPU overrides on non-columnar plan nodes|
|[#16333](https://github.com/NVIDIA/cudf-spark/issues/16333)|[BUG] Closing a handle during a failed spill can leak its resource and poison future spill plans|
|[#16464](https://github.com/NVIDIA/cudf-spark/issues/16464)|[BUG][DBR 18.3] ORC null-column large-data tests reject AQE EmptyRelationExec|
|[#10898](https://github.com/NVIDIA/cudf-spark/issues/10898)|[BUG] test_from_json_struct_decimal integration test failed with DATAGEN_SEED=1716745329|
|[#16547](https://github.com/NVIDIA/cudf-spark/issues/16547)|[BUG] Resolve duplicate RapidsErrorUtils shim selection for 400db173|
|[#16332](https://github.com/NVIDIA/cudf-spark/issues/16332)|[BUG] Match Spark CORRECTED CSV DateType parsing on GPU|
|[#16466](https://github.com/NVIDIA/cudf-spark/issues/16466)|[BUG][DBR 18.3] JSON reader returns null for extreme-exponent numbers where CPU returns a float|
|[#16286](https://github.com/NVIDIA/cudf-spark/issues/16286)|[BUG][DBR 18.3] Variant tests fail GPU plan overrides and fallback transitions|
|[#16462](https://github.com/NVIDIA/cudf-spark/issues/16462)|[BUG][DBR 18.3] Avro corrupt-file tests fail in the CPU baseline despite ignoreCorruptFiles|
|[#16480](https://github.com/NVIDIA/cudf-spark/issues/16480)|[BUG] timestamp_seconds overflows on unselected conditional rows|
|[#16120](https://github.com/NVIDIA/cudf-spark/issues/16120)|[BUG] Native Parquet footer reader fails on Float and Double columns that carry the IEEE 754 total column order|
|[#16465](https://github.com/NVIDIA/cudf-spark/issues/16465)|[BUG][DBR 18.3] Skewed BHJ rule is applied to executor-broadcast joins that should be skipped|
|[#16463](https://github.com/NVIDIA/cudf-spark/issues/16463)|[BUG][DBR 18.3] Protobuf descriptor compatibility returns empty syntax for proto2|
|[#16289](https://github.com/NVIDIA/cudf-spark/issues/16289)|[BUG][DBR 18.3] regexp_replace test mismatch with CPU at a Unicode word boundary|
|[#16428](https://github.com/NVIDIA/cudf-spark/issues/16428)|[BUG] [BUG] test_delta_write_gzip_compression fails with FileNotFoundException on URL-encoded parquet path (Spark 3.5.9)|
|[#16471](https://github.com/NVIDIA/cudf-spark/issues/16471)|[BUG] UCX shuffle reconstructs received compressed buffers as uncompressed batches|
|[#12323](https://github.com/NVIDIA/cudf-spark/issues/12323)|[BUG] 18 Scaladoc link warnings in building|
|[#16307](https://github.com/NVIDIA/cudf-spark/issues/16307)|[BUG] PCBS throws NPE on null elements in nested types|
|[#16442](https://github.com/NVIDIA/cudf-spark/issues/16442)|[BUG] OOM injection misclassifies async helper threads as dedicated task threads|
|[#16401](https://github.com/NVIDIA/cudf-spark/issues/16401)|[BUG] Spark master (5.0.0-SNAPSHOT) shim build fails: cannotChangeDecimalPrecisionError is not a member of QueryExecutionErrors|
|[#16198](https://github.com/NVIDIA/cudf-spark/issues/16198)|[BUG] Close during device spill can release handle references before CUDA synchronization|
|[#16201](https://github.com/NVIDIA/cudf-spark/issues/16201)|[BUG] Closing a compressed batch during spill can orphan its staged host or disk handle|
|[#16283](https://github.com/NVIDIA/cudf-spark/issues/16283)|[BUG][DBR 18.3] acosh/asinh return infinity for finite CPU results|
|[#16285](https://github.com/NVIDIA/cudf-spark/issues/16285)|[BUG][DBR 18.3] ORC negative-path tests observe different exception|
|[#16287](https://github.com/NVIDIA/cudf-spark/issues/16287)|[BUG][DBR 18.3] Pandas UDF integration failures|
|[#16284](https://github.com/NVIDIA/cudf-spark/issues/16284)|[BUG][DBR 18.3] Illegal-sequence tests expect different error wording|
|[#16398](https://github.com/NVIDIA/cudf-spark/issues/16398)|[BUG] LZ4 test dependency introduced by #16375 breaks Spark 4.2|
|[#16404](https://github.com/NVIDIA/cudf-spark/issues/16404)|[BUG] DBR 18.3 premerge blocked by missing ParquetMissingStructShims after #16037|
|[#8788](https://github.com/NVIDIA/cudf-spark/issues/8788)|[BUG] Error reading a Parquet file with missing fields using schema evolution|
|[#16185](https://github.com/NVIDIA/cudf-spark/issues/16185)|[BUG] PCBS cannot cache a nested UDT|
|[#16177](https://github.com/NVIDIA/cudf-spark/issues/16177)|[BUG] ParquetCachedBatchSerializer CPU path stores the next row's strings at each cached-batch boundary|
|[#16334](https://github.com/NVIDIA/cudf-spark/issues/16334)|[BUG] SpillFramework disk-spill tests ignore compression, encryption, and path parameters|
|[#16374](https://github.com/NVIDIA/cudf-spark/issues/16374)|[BUG] Databricks premerge build fails compiling SpillOutputChannelSuite due to missing LZ4 dependency|
|[#16189](https://github.com/NVIDIA/cudf-spark/issues/16189)|[BUG] Broadcast hash join can deadlock rebuilding a reused hash table|
|[#16027](https://github.com/NVIDIA/cudf-spark/issues/16027)|[BUG] Rows-only batches crash GpuHashPartitioningBase.hashPartitionAndClose and GpuTopN.concatAndClose|
|[#16240](https://github.com/NVIDIA/cudf-spark/issues/16240)|[FEA] Support descending exact percentile and nullable frequencies on GPU|
|[#16351](https://github.com/NVIDIA/cudf-spark/issues/16351)|[BUG] Iceberg v3 row lineage write tests fail on REST catalog: 'Part of the plan is not columnar' (gzip codec fallback)|
|[#16325](https://github.com/NVIDIA/cudf-spark/issues/16325)|[BUG] Task interruption can deadlock an executor during compressed disk spill|
|[#16329](https://github.com/NVIDIA/cudf-spark/issues/16329)|[BUG] CSV DateType falls back to CPU in non-UTC sessions under CORRECTED policy|
|[#16197](https://github.com/NVIDIA/cudf-spark/issues/16197)|[BUG] Shuffle channel writes produce zero partition lengths and lost records with RAPIDS ShuffleDataIO|
|[#16121](https://github.com/NVIDIA/cudf-spark/issues/16121)|[BUG] Spark master IT: three failures from #15973 still fail after it was closed|
|[#16147](https://github.com/NVIDIA/cudf-spark/issues/16147)|[BUG] With spark.shuffle.useOldFetchProtocol=true, UCX and CACHE_ONLY shuffle can read a map partition twice|
|[#16141](https://github.com/NVIDIA/cudf-spark/issues/16141)|[BUG] safeClose drops the thread interrupt status when it suppresses an InterruptedException|
|[#16172](https://github.com/NVIDIA/cudf-spark/issues/16172)|[BUG] Retrying a failed GPU Parquet writer can commit unreadable files|
|[#16156](https://github.com/NVIDIA/cudf-spark/issues/16156)|[BUG] OrcTimezoneSuite fails with the 2026-10-02 cudf-spark-jni snapshot: ORC timestamps near the epoch read one second off|
|[#15973](https://github.com/NVIDIA/cudf-spark/issues/15973)|[BUG] Spark master IT: 172 failures across fallback planning, array_sort, Variant Parquet, and percentile|
|[#15937](https://github.com/NVIDIA/cudf-spark/issues/15937)|[BUG] Detect mixed cudf-spark and rapids-4-spark JARs during artifact rename|
|[#15990](https://github.com/NVIDIA/cudf-spark/issues/15990)|[BUG] Range-partition sampling returns the complement of the requested sample|
|[#15063](https://github.com/NVIDIA/cudf-spark/issues/15063)|[BUG] SkipMerge: unregisterShuffle can close a handle during buffer hand-off|

### PRs
|||
|:---|:---|
|[#17564](https://github.com/NVIDIA/cudf-spark/pull/17564)|Restore GPU acceleration for Delta Lake 4.1.1.x on Spark 4.1.1|
|[#17389](https://github.com/NVIDIA/cudf-spark/pull/17389)|Update changelog for the v26.12 release [skip ci]|
|[#17500](https://github.com/NVIDIA/cudf-spark/pull/17500)|Report V1 write metrics and Databricks INSERT row counts from GPU V1 fallback writes|
|[#17497](https://github.com/NVIDIA/cudf-spark/pull/17497)|Fix DBR Delta writes with explicit statistics columns|
|[#17478](https://github.com/NVIDIA/cudf-spark/pull/17478)|Fall back for DBR Delta CTAS, RTAS, and OPTIMIZE with expression statistics|
|[#17355](https://github.com/NVIDIA/cudf-spark/pull/17355)|[DOC] update download page for 26.12 release [skip ci]|
|[#17431](https://github.com/NVIDIA/cudf-spark/pull/17431)|Update JNI, private, history-metrics to 26.12.0 [reduced-it]|
|[#17422](https://github.com/NVIDIA/cudf-spark/pull/17422)|Fix Iceberg GPU memory and resource leaks across CoW, MoR, and deletes|
|[#17442](https://github.com/NVIDIA/cudf-spark/pull/17442)|Temporarily skip affected acosh and asinh tests on Dataproc Serverless 2.2.93|
|[#17437](https://github.com/NVIDIA/cudf-spark/pull/17437)|Fix multi-batch threaded shuffle abort race before handle extraction|
|[#17427](https://github.com/NVIDIA/cudf-spark/pull/17427)|Resolve release/26.12 to main automerge conflicts (#17414) [reduced-it]|
|[#17375](https://github.com/NVIDIA/cudf-spark/pull/17375)|Test Delta saveAsTable dynamic partition overwrite via the writer option|
|[#17397](https://github.com/NVIDIA/cudf-spark/pull/17397)|Fall back to CPU for Delta auto compaction on tables with deletion vectors|
|[#15532](https://github.com/NVIDIA/cudf-spark/pull/15532)|Improve compatibility for `from_json` with map output|
|[#17407](https://github.com/NVIDIA/cudf-spark/pull/17407)|Add case-insensitive Delta optimized write regression test|
|[#16633](https://github.com/NVIDIA/cudf-spark/pull/16633)|Reduce Parquet cache heap pressure with smaller row-group records|
|[#17411](https://github.com/NVIDIA/cudf-spark/pull/17411)|Disable Databricks background compaction in Delta DV file count tests|
|[#17285](https://github.com/NVIDIA/cudf-spark/pull/17285)|Fix assert_equal never comparing map values|
|[#17394](https://github.com/NVIDIA/cudf-spark/pull/17394)|Fix Delta V2 partition reporting compatibility|
|[#17396](https://github.com/NVIDIA/cudf-spark/pull/17396)|Drop empty batches before the first pass of a keyless GPU aggregate|
|[#17371](https://github.com/NVIDIA/cudf-spark/pull/17371)|Fix hybrid scan auto_local fallback test on cloud default filesystems|
|[#17302](https://github.com/NVIDIA/cudf-spark/pull/17302)|Reuse single map_zip projection in map_zip_with and re-enable MapZipWith UT|
|[#17353](https://github.com/NVIDIA/cudf-spark/pull/17353)|Fall back ordinary Delta OPTIMIZE on DV-enabled tables regardless of persistent DV conf|
|[#17341](https://github.com/NVIDIA/cudf-spark/pull/17341)|Fix DV file name matching in Delta many-packed-DV test under Spark testing mode|
|[#17335](https://github.com/NVIDIA/cudf-spark/pull/17335)|Fix nested UUID test fixture for Iceberg < 1.8 [reduced-it]|
|[#17334](https://github.com/NVIDIA/cudf-spark/pull/17334)|Format decimal default scale in Iceberg v3 read test [reduced-it]|
|[#16939](https://github.com/NVIDIA/cudf-spark/pull/16939)|Support aggregate formatting in driverless broadcast metric assertion [reduced-it]|
|[#17337](https://github.com/NVIDIA/cudf-spark/pull/17337)|[BUG] Preserve logical plan tags through GPU conversion for AQE on Spark 4|
|[#17226](https://github.com/NVIDIA/cudf-spark/pull/17226)|Fix RDD actions over a single-partition GPU shuffle|
|[#17267](https://github.com/NVIDIA/cudf-spark/pull/17267)|Fix GPU planning failure for SortOrder with equivalent expressions|
|[#17195](https://github.com/NVIDIA/cudf-spark/pull/17195)|Fix decimal cast overflow handling|
|[#17306](https://github.com/NVIDIA/cudf-spark/pull/17306)|Use the schema read estimate by default for chunked readers|
|[#17310](https://github.com/NVIDIA/cudf-spark/pull/17310)|Close drained batches when CachedGpuBatchIterator fails mid-drain|
|[#17196](https://github.com/NVIDIA/cudf-spark/pull/17196)|Run DBR 17.3 eager clustered Delta writes once|
|[#17050](https://github.com/NVIDIA/cudf-spark/pull/17050)|Write Delta deletion vector files concurrently per task|
|[#17062](https://github.com/NVIDIA/cudf-spark/pull/17062)|Add auto-compact coverage for normalized timestamp partition grouping|
|[#17169](https://github.com/NVIDIA/cudf-spark/pull/17169)|Do not let slice throw on rows a conditional never selects|
|[#17201](https://github.com/NVIDIA/cudf-spark/pull/17201)|Allow Delta Lake 4.3.2.x patch releases in the Delta 4.3 runtime shim|
|[#17170](https://github.com/NVIDIA/cudf-spark/pull/17170)|Fix GPU COUNT(DISTINCT) overcounts across batches|
|[#17113](https://github.com/NVIDIA/cudf-spark/pull/17113)|Guard AST JIT leaf types, fix null string/decimal literals, and allow string outputs|
|[#17231](https://github.com/NVIDIA/cudf-spark/pull/17231)|Fix CachedBatchWriterSuite failures with cuDF (#17228)|
|[#17183](https://github.com/NVIDIA/cudf-spark/pull/17183)|[DOC] Record the first release of 11 configs that say Unreleased [reduced-it]|
|[#17160](https://github.com/NVIDIA/cudf-spark/pull/17160)|Prevent use-after-free when aborting multithreaded shuffle writes|
|[#17121](https://github.com/NVIDIA/cudf-spark/pull/17121)|Add large-scale-diff decimal arithmetic integration tests|
|[#17202](https://github.com/NVIDIA/cudf-spark/pull/17202)|Update release doc and changelog for 26.10.1 release [skip ci]|
|[#17168](https://github.com/NVIDIA/cudf-spark/pull/17168)|Enable GPU acceleration for Iceberg v3 tables by default|
|[#17182](https://github.com/NVIDIA/cudf-spark/pull/17182)|Fix Databricks cluster shutdown and require a cluster ID|
|[#17127](https://github.com/NVIDIA/cudf-spark/pull/17127)|[SkipRecovery] Remove remaining Databricks 14.3 test guards|
|[#17137](https://github.com/NVIDIA/cudf-spark/pull/17137)|[BUG] Correct Delta support on Spark 4.0.5 and 4.1.2-4.1.4  [reduced-it]|
|[#16839](https://github.com/NVIDIA/cudf-spark/pull/16839)|[SkipRecovery] Restore integration coverage across Spark runtimes|
|[#17175](https://github.com/NVIDIA/cudf-spark/pull/17175)|Select the Netty S3 backend for Iceberg S3 Tables CI [reduced-it]|
|[#16749](https://github.com/NVIDIA/cudf-spark/pull/16749)|Fix signed zero partition writes and Iceberg equality deletes [reduced-it]|
|[#17174](https://github.com/NVIDIA/cudf-spark/pull/17174)|Keep staged Maven dependency checks off public Central [skip ci]|
|[#17156](https://github.com/NVIDIA/cudf-spark/pull/17156)|Preserve known Iceberg data and delete file sizes|
|[#17138](https://github.com/NVIDIA/cudf-spark/pull/17138)|Decode empty protobuf message fields as hidden fields in GPU from_protobuf|
|[#17166](https://github.com/NVIDIA/cudf-spark/pull/17166)|Allow Delta Lake 4.3.1 and 4.3.2.2 in the Delta 4.3 runtime shim|
|[#17139](https://github.com/NVIDIA/cudf-spark/pull/17139)|Stop reusing broadcast exchanges from another plan|
|[#17100](https://github.com/NVIDIA/cudf-spark/pull/17100)|Support Iceberg v3 write defaults in GPU writes [reduced-it]|
|[#17106](https://github.com/NVIDIA/cudf-spark/pull/17106)|Run Delta integration tests with prebuilt Databricks jars|
|[#17161](https://github.com/NVIDIA/cudf-spark/pull/17161)|[AutoSparkUT] RapidsApproximatePercentileQuerySuite: recover 1 ignored test|
|[#17155](https://github.com/NVIDIA/cudf-spark/pull/17155)|Fall back to the CPU instead of failing or misreading Delta tables on unsupported Delta runtimes|
|[#17026](https://github.com/NVIDIA/cudf-spark/pull/17026)|Reduce metric timing overhead|
|[#17128](https://github.com/NVIDIA/cudf-spark/pull/17128)|[SkipRecovery] Re-enable approximate percentile integration tests|
|[#16943](https://github.com/NVIDIA/cudf-spark/pull/16943)|[FEA] Coalesce small GPU batches after Iceberg scans|
|[#17148](https://github.com/NVIDIA/cudf-spark/pull/17148)|Make spark.rapids.shuffle.ucx.cleanupOnQueryEnd.enabled an internal config [reduced-it]|
|[#17122](https://github.com/NVIDIA/cudf-spark/pull/17122)|Retire Databricks Runtime 14.3 support|
|[#17153](https://github.com/NVIDIA/cudf-spark/pull/17153)|Isolate the Spark Connect smoke-test client from the server Python path [skip ci]|
|[#16780](https://github.com/NVIDIA/cudf-spark/pull/16780)|Adopt Variant operation statuses and share extraction handling|
|[#16996](https://github.com/NVIDIA/cudf-spark/pull/16996)|Fall back to CPU for Delta 4.3 delta.parquet.format.version DataPageV2 writes|
|[#17051](https://github.com/NVIDIA/cudf-spark/pull/17051)|Fall back for row-tracked Delta DELETE with persistent deletion vectors|
|[#16697](https://github.com/NVIDIA/cudf-spark/pull/16697)|from_protobuf: Return fields the query does not read as nulls on the GPU|
|[#17143](https://github.com/NVIDIA/cudf-spark/pull/17143)|Use maven 3.8.2 in CI images as a workaround for snapshot resolution failures [skip ci]|
|[#17129](https://github.com/NVIDIA/cudf-spark/pull/17129)|Fix AQE cache scan expectations on Spark 3.5.0 and 3.5.1|
|[#17140](https://github.com/NVIDIA/cudf-spark/pull/17140)|Share build and scripts code ownership with the feature team [skip ci]|
|[#17093](https://github.com/NVIDIA/cudf-spark/pull/17093)|Fix GpuUnionExec partitioning decision drift  [reduced-it]|
|[#17082](https://github.com/NVIDIA/cudf-spark/pull/17082)|Fix default cache batch retention in HostColumnarToGpu [reduced-it]|
|[#17136](https://github.com/NVIDIA/cudf-spark/pull/17136)|Allow an hour for cold Spark archive downloads in CI [skip ci]|
|[#17097](https://github.com/NVIDIA/cudf-spark/pull/17097)|Skip binary and fixed initial defaults in REST catalog tests [reduced-it]|
|[#17110](https://github.com/NVIDIA/cudf-spark/pull/17110)|Warm Maven and Spark caches for CI and support selective image rebuilds [skip ci]|
|[#17116](https://github.com/NVIDIA/cudf-spark/pull/17116)|Retire Databricks 14.3 from build and CI defaults|
|[#17012](https://github.com/NVIDIA/cudf-spark/pull/17012)|Preserve accumulator cast semantics in array aggregate|
|[#16711](https://github.com/NVIDIA/cudf-spark/pull/16711)|Stop boundary sampling from rerunning Python functions|
|[#17118](https://github.com/NVIDIA/cudf-spark/pull/17118)|Use mirrored GHCR images in Blossom premerge|
|[#17084](https://github.com/NVIDIA/cudf-spark/pull/17084)|Skip external Parquet Iceberg tests for remote catalogs|
|[#16974](https://github.com/NVIDIA/cudf-spark/pull/16974)|[AutoSparkUT] Enable Spark 4.2 inherited suites in premerge [reduced-it]|
|[#17109](https://github.com/NVIDIA/cudf-spark/pull/17109)|Add integration tests for set operations after dropDuplicates(subset)|
|[#16938](https://github.com/NVIDIA/cudf-spark/pull/16938)|Implement TaskContext.addTaskPreCompletionListener in MockTaskContext [reduced-it]|
|[#17105](https://github.com/NVIDIA/cudf-spark/pull/17105)|Make the Parquet decimal scale boundary test write two files deterministically|
|[#17101](https://github.com/NVIDIA/cudf-spark/pull/17101)|Temporarily skip Unicode path tests in nightly runs|
|[#17071](https://github.com/NVIDIA/cudf-spark/pull/17071)|Add CPU CI for Dockerfiles and publish Spark CI toolchains to GHCR [skip ci]|
|[#17103](https://github.com/NVIDIA/cudf-spark/pull/17103)|Accelerate Delta GenerateIdentityValues on Databricks 17.3/18.3|
|[#17023](https://github.com/NVIDIA/cudf-spark/pull/17023)|Parquet hybrid scan kvikio native host reads|
|[#17007](https://github.com/NVIDIA/cudf-spark/pull/17007)|Fix GPU MERGE summary row counts after stage retries|
|[#16975](https://github.com/NVIDIA/cudf-spark/pull/16975)|[AutoSparkUT] Migrate Spark 3.3 suites with test adaptations and exclusions [reduced-it]|
|[#16677](https://github.com/NVIDIA/cudf-spark/pull/16677)|Support more non-ANSI integral arithmetic in Project AST JIT|
|[#16774](https://github.com/NVIDIA/cudf-spark/pull/16774)|Bound the R2C builders' initial host reservation|
|[#16855](https://github.com/NVIDIA/cudf-spark/pull/16855)|Fix scalar subquery preparation in broadcast build projections|
|[#17058](https://github.com/NVIDIA/cudf-spark/pull/17058)|Fail GPU ORC reads with available encryption keys [reduced-it]|
|[#17024](https://github.com/NVIDIA/cudf-spark/pull/17024)|Parquet hybrid scan: Add GDS mode config and device read path|
|[#16539](https://github.com/NVIDIA/cudf-spark/pull/16539)|Promote runtime control and shuffle protocol values to root-safe API|
|[#16637](https://github.com/NVIDIA/cudf-spark/pull/16637)|Add Delta 4.3 DELETE zero metrics and MERGE error equivalence tests|
|[#17043](https://github.com/NVIDIA/cudf-spark/pull/17043)|[FEA] Record scan listed bytes where the task opens the file, not from a per-partition table|
|[#16972](https://github.com/NVIDIA/cudf-spark/pull/16972)|[AutoSparkUT] Enable the Spark 3.3 XPath suite with CPU bridge coverage [reduced-it]|
|[#17039](https://github.com/NVIDIA/cudf-spark/pull/17039)|[SkipRecovery] Remove obsolete CDH and pre-3.2 test guards|
|[#17040](https://github.com/NVIDIA/cudf-spark/pull/17040)|Document intentional empty Scala methods across plugin modules [reduced-it]|
|[#17014](https://github.com/NVIDIA/cudf-spark/pull/17014)|Make broadcast cancellation tests independent of worker readiness|
|[#17037](https://github.com/NVIDIA/cudf-spark/pull/17037)|Fix ORC corruption when compression block sizes differ[reduced-it]|
|[#17031](https://github.com/NVIDIA/cudf-spark/pull/17031)|Fix CPU expectation in error parity helper|
|[#16997](https://github.com/NVIDIA/cudf-spark/pull/16997)|Fix Parquet and ORC reads with literal dotted column names|
|[#17030](https://github.com/NVIDIA/cudf-spark/pull/17030)|[FEA] Support Delta Lake on Spark 4.0.5 and 4.1.4|
|[#17008](https://github.com/NVIDIA/cudf-spark/pull/17008)|[SkipRecovery] Remove obsolete Databricks guards|
|[#15624](https://github.com/NVIDIA/cudf-spark/pull/15624)|Support Iceberg v3 initial defaults in GPU reads [reduced-it]|
|[#17017](https://github.com/NVIDIA/cudf-spark/pull/17017)|Verify every native chunk manifest in the distribution JAR|
|[#16836](https://github.com/NVIDIA/cudf-spark/pull/16836)|Wake HostMemoryPool waiters when the last runner completes|
|[#17016](https://github.com/NVIDIA/cudf-spark/pull/17016)|Drop cached driverless broadcast builds when the UCX query-end reclaim frees their shuffle|
|[#16726](https://github.com/NVIDIA/cudf-spark/pull/16726)|Size file scan splits from learned decode-expansion  history|
|[#16999](https://github.com/NVIDIA/cudf-spark/pull/16999)|Collect optional JaCoCo data in Databricks test runs|
|[#17006](https://github.com/NVIDIA/cudf-spark/pull/17006)|Remove the internal Kudo shuffle debug dump|
|[#16435](https://github.com/NVIDIA/cudf-spark/pull/16435)|Add deterministic file and table path-character coverage|
|[#16475](https://github.com/NVIDIA/cudf-spark/pull/16475)|Avoid unsupported row-to-columnar cache transitions|
|[#16645](https://github.com/NVIDIA/cudf-spark/pull/16645)|[AutoSparkUT] Restore ORC nested-column COUNT pushdown test  [reduced-it]|
|[#16968](https://github.com/NVIDIA/cudf-spark/pull/16968)|Add ORC and Parquet maintenance regression tests|
|[#16969](https://github.com/NVIDIA/cudf-spark/pull/16969)|[FEA] Support Iceberg on Spark 4.0.5 and 4.1.4|
|[#16759](https://github.com/NVIDIA/cudf-spark/pull/16759)|Accelerate Delta OPTIMIZE ... ZORDER BY on the GPU for OSS Delta 3.3–4.3|
|[#16882](https://github.com/NVIDIA/cudf-spark/pull/16882)|Plumbing for native file read (KvikIO/GDS) support|
|[#16831](https://github.com/NVIDIA/cudf-spark/pull/16831)|Support DECIMAL targets in try_variant_get|
|[#16619](https://github.com/NVIDIA/cudf-spark/pull/16619)|Accelerate Delta Lake 4.3 selective replacement with replaceOn and replaceUsing|
|[#16828](https://github.com/NVIDIA/cudf-spark/pull/16828)|Hybrid scan: Add metrics and harden fallback and error handling|
|[#16611](https://github.com/NVIDIA/cudf-spark/pull/16611)|Test Delta 4.3 dynamic partition overwrite partition value normalization on GPU|
|[#16687](https://github.com/NVIDIA/cudf-spark/pull/16687)|Preserve zstd native chunks in Spark distribution JAR|
|[#16694](https://github.com/NVIDIA/cudf-spark/pull/16694)|Fix legacy Project AST eligibility for rewritten expressions and quiet its explain output|
|[#17000](https://github.com/NVIDIA/cudf-spark/pull/17000)|Fix Iceberg matrix validation in CI [skip ci]|
|[#16884](https://github.com/NVIDIA/cudf-spark/pull/16884)|Fix low shuffle merge second source scan counting|
|[#17001](https://github.com/NVIDIA/cudf-spark/pull/17001)|Close NVTX ranges when metric cleanup throws|
|[#16649](https://github.com/NVIDIA/cudf-spark/pull/16649)|Pack and split Delta server side planned GPU scan files into partitions|
|[#16861](https://github.com/NVIDIA/cudf-spark/pull/16861)|Use the frozen sorted-merge ordering for GPU GroupPartitionsExec [reduced-it]|
|[#16827](https://github.com/NVIDIA/cudf-spark/pull/16827)|Fix Delta optimized write on a partitioned table with column mapping enabled|
|[#16867](https://github.com/NVIDIA/cudf-spark/pull/16867)|Batch async host -> device copies for parquet hybrid reader|
|[#16948](https://github.com/NVIDIA/cudf-spark/pull/16948)|Fix decimal precision narrowing in Parquet and ORC|
|[#16947](https://github.com/NVIDIA/cudf-spark/pull/16947)|Register the Spark 3.x Python writer thread with RmmSpark while it writes and skip kudo-tests|
|[#16987](https://github.com/NVIDIA/cudf-spark/pull/16987)|Skip Delta MERGE input_file_name slicing test before Spark 3.5.3|
|[#16983](https://github.com/NVIDIA/cudf-spark/pull/16983)|Reset retry task state between test suites [reduced-it]|
|[#16964](https://github.com/NVIDIA/cudf-spark/pull/16964)|Isolate WithRetrySuite retry state[reduced-it]|
|[#16940](https://github.com/NVIDIA/cudf-spark/pull/16940)|Enable Iceberg catalog wrapper tests for Spark 4|
|[#16887](https://github.com/NVIDIA/cudf-spark/pull/16887)|Base Spark master shim inheritance on Spark 4.2.1|
|[#16841](https://github.com/NVIDIA/cudf-spark/pull/16841)|Fallback extreme decimal scale casts to CPU|
|[#16942](https://github.com/NVIDIA/cudf-spark/pull/16942)|Document Iceberg Variant reader compatibility [skip ci]|
|[#16945](https://github.com/NVIDIA/cudf-spark/pull/16945)|Package the history provider runtime at the jar root|
|[#16826](https://github.com/NVIDIA/cudf-spark/pull/16826)|Support hybrid parquet reader in multithreaded mode|
|[#16878](https://github.com/NVIDIA/cudf-spark/pull/16878)|Open history metrics providers with a catalog [reduced-it]|
|[#16794](https://github.com/NVIDIA/cudf-spark/pull/16794)|Slice v1 scan batches for input_file_name()|
|[#16789](https://github.com/NVIDIA/cudf-spark/pull/16789)|Fuse Murmur3 hashing and pmod for shuffle partition IDs|
|[#16873](https://github.com/NVIDIA/cudf-spark/pull/16873)|Fix Iceberg RTAS encryption fallback and fast test coverage [reduced-it]|
|[#16850](https://github.com/NVIDIA/cudf-spark/pull/16850)|Honor ORC filter pushdown configuration in GPU scans|
|[#16886](https://github.com/NVIDIA/cudf-spark/pull/16886)|Fix Spark 4.1.4 generated support docs [skip ci]|
|[#16837](https://github.com/NVIDIA/cudf-spark/pull/16837)|Add Spark 4.1.4 shim support|
|[#16740](https://github.com/NVIDIA/cudf-spark/pull/16740)|Add opt-in pageable host memory pool fallback|
|[#16737](https://github.com/NVIDIA/cudf-spark/pull/16737)|Cap GPU Parquet metadata-only batches by batch size limits|
|[#16445](https://github.com/NVIDIA/cudf-spark/pull/16445)|[FEA] Support Iceberg Variant reads and collection access|
|[#16875](https://github.com/NVIDIA/cudf-spark/pull/16875)|Route Jenkins snapshot plugin dependencies through Artifactory [reduced-it]|
|[#16806](https://github.com/NVIDIA/cudf-spark/pull/16806)|Add an opt-in reclaim of UCX GPU shuffles at the end of their SQL execution  [reduced-it]|
|[#16871](https://github.com/NVIDIA/cudf-spark/pull/16871)|Release the nvcomp shuffle decompressors' buffers when a decompress fails [reduced-it]|
|[#16825](https://github.com/NVIDIA/cudf-spark/pull/16825)|Reduce GPU ChecksumExpression memory and tighten checksum tests|
|[#16799](https://github.com/NVIDIA/cudf-spark/pull/16799)|Reclaim a UCX shuffle's executor buffers up to a task-id watermark [reduced-it]|
|[#16735](https://github.com/NVIDIA/cudf-spark/pull/16735)|Add Spark 4.2.1 shim support|
|[#16792](https://github.com/NVIDIA/cudf-spark/pull/16792)|[FEA] Add Iceberg dictionary filter timing metric [reduced-it]|
|[#16733](https://github.com/NVIDIA/cudf-spark/pull/16733)|Add tests for unpadded CORRECTED yyyy/MM/dd dates|
|[#16053](https://github.com/NVIDIA/cudf-spark/pull/16053)|Rename Maven artifacts for the cuDF Spark project|
|[#16083](https://github.com/NVIDIA/cudf-spark/pull/16083)|[SKILLS] Update artifact references for cuDF Spark|
|[#16842](https://github.com/NVIDIA/cudf-spark/pull/16842)|Fix standalone integration-test compilation of cancellation probe [reduced-it]|
|[#16845](https://github.com/NVIDIA/cudf-spark/pull/16845)|Do not use broadcast producer locality to place driverless join tasks  [reduced-it]|
|[#16835](https://github.com/NVIDIA/cudf-spark/pull/16835)|Fix databricks state write context [reduced-it]|
|[#14073](https://github.com/NVIDIA/cudf-spark/pull/14073)|Split the R2C host-to-GPU transfer and conversion when a retry asks for a split|
|[#16719](https://github.com/NVIDIA/cudf-spark/pull/16719)|Optionally release the GPU semaphore while HostColumnarToGpu pulls host batches|
|[#16773](https://github.com/NVIDIA/cudf-spark/pull/16773)|Add Spark 4.0.5 shim support|
|[#16797](https://github.com/NVIDIA/cudf-spark/pull/16797)|Fix shuffle buffer catalog adds and commits that a shuffle removal overtakes [reduced-it]|
|[#16758](https://github.com/NVIDIA/cudf-spark/pull/16758)|Refactor hybrid reader parquet classes|
|[#15769](https://github.com/NVIDIA/cudf-spark/pull/15769)|Add history metrics store MVP|
|[#16669](https://github.com/NVIDIA/cudf-spark/pull/16669)|Support corrected timestamp fractions and offsets on GPU|
|[#16039](https://github.com/NVIDIA/cudf-spark/pull/16039)|Enable non-UTC ORC timestamp GPU writes|
|[#16720](https://github.com/NVIDIA/cudf-spark/pull/16720)|Add opt-in driverless GPU broadcast joins|
|[#16724](https://github.com/NVIDIA/cudf-spark/pull/16724)|[SkipRecovery] Restore CSV missing-field null tests|
|[#16681](https://github.com/NVIDIA/cudf-spark/pull/16681)|[DOC] Clarify agent testing and premerge requests [skip ci]|
|[#16786](https://github.com/NVIDIA/cudf-spark/pull/16786)|Fix Spark master GroupPartitionsExec test shim[reduced-it]|
|[#16801](https://github.com/NVIDIA/cudf-spark/pull/16801)|Fix stale Databricks Parquet provider baseline [skip ci]|
|[#16732](https://github.com/NVIDIA/cudf-spark/pull/16732)|Harden shim source generation and restore test coverage|
|[#16602](https://github.com/NVIDIA/cudf-spark/pull/16602)|Audit Spark package-private access and root-load Parquet cache readers|
|[#16518](https://github.com/NVIDIA/cudf-spark/pull/16518)|Handle rows-only sides and count-only joins in nested loop joins|
|[#16670](https://github.com/NVIDIA/cudf-spark/pull/16670)|Enable compatible floating-point ROUND/BROUND at scale zero|
|[#16745](https://github.com/NVIDIA/cudf-spark/pull/16745)|Shorten cast and array temporary lifetimes|
|[#16597](https://github.com/NVIDIA/cudf-spark/pull/16597)|Add unified reader loop and shared Java utilities [reduced-it]|
|[#16785](https://github.com/NVIDIA/cudf-spark/pull/16785)|Xfail AST JIT tests on Dataproc Serverless|
|[#16781](https://github.com/NVIDIA/cudf-spark/pull/16781)|Fix fixed-depth cause assertion in RapidsShuffleThreadedWriterSuite InterruptedException test|
|[#16772](https://github.com/NVIDIA/cudf-spark/pull/16772)|Stop the shuffle buffer catalog from closing batches it does not own|
|[#16777](https://github.com/NVIDIA/cudf-spark/pull/16777)|Turn off field ID reads in the hybrid Parquet tests  [reduced-it]|
|[#16608](https://github.com/NVIDIA/cudf-spark/pull/16608)|Shorten unbounded aggregate window resource lifetimes|
|[#16717](https://github.com/NVIDIA/cudf-spark/pull/16717)|Copy accelerated ColumnarToRow rows to the host inside the retry attempt|
|[#16727](https://github.com/NVIDIA/cudf-spark/pull/16727)|Add GPU support for Databricks Delta MERGE ChecksumExpression|
|[#16534](https://github.com/NVIDIA/cudf-spark/pull/16534)|Integrate cuDF hybrid parquet reader for PERFILE mode|
|[#16728](https://github.com/NVIDIA/cudf-spark/pull/16728)|Withdraw an unanswered UCX metadata request when its task ends [reduced-it]|
|[#16748](https://github.com/NVIDIA/cudf-spark/pull/16748)|Add Google mirror to mitigate 429 from Maven Central [skip ci]|
|[#16688](https://github.com/NVIDIA/cudf-spark/pull/16688)|Fix version checks in tests and CI for multi-digit patch releases [reduced-it]|
|[#16744](https://github.com/NVIDIA/cudf-spark/pull/16744)|Fix JSON parser creation for Spark 5|
|[#16679](https://github.com/NVIDIA/cudf-spark/pull/16679)|Simplify map resource scopes and avoid a regex list copy|
|[#16536](https://github.com/NVIDIA/cudf-spark/pull/16536)|Expose data transfer metric during GPU partitioning|
|[#16595](https://github.com/NVIDIA/cudf-spark/pull/16595)|Use shared shim source inheritance in public builds|
|[#16549](https://github.com/NVIDIA/cudf-spark/pull/16549)|Pin shared Spark installation dependency generator|
|[#16658](https://github.com/NVIDIA/cudf-spark/pull/16658)|Clear query-plan capture between test suites|
|[#16723](https://github.com/NVIDIA/cudf-spark/pull/16723)|Catch ImportError for the optional protobuf import in protobuf_test|
|[#16530](https://github.com/NVIDIA/cudf-spark/pull/16530)|Prevent unsafe GPU round-robin shuffle retries|
|[#16709](https://github.com/NVIDIA/cudf-spark/pull/16709)|[ci]: allow overriding the download command and spark distribution url [skip ci]|
|[#16632](https://github.com/NVIDIA/cudf-spark/pull/16632)|Copy each Arrow batch into host columns when HostColumnarToGpu receives it|
|[#16663](https://github.com/NVIDIA/cudf-spark/pull/16663)|Return an error when a UCX metadata request fails [reduced-it]|
|[#16596](https://github.com/NVIDIA/cudf-spark/pull/16596)|Add unified reader ownership contracts in Java [reduced-it]|
|[#16667](https://github.com/NVIDIA/cudf-spark/pull/16667)|Enable Delta integration tests in DBR 18.3 premerge CI|
|[#16682](https://github.com/NVIDIA/cudf-spark/pull/16682)|Exclude cached scan op time from consumers under TableCacheQueryStageExec|
|[#16183](https://github.com/NVIDIA/cudf-spark/pull/16183)|Accelerate DML writes to DV-enabled tables on Databricks 17.3/18.3|
|[#16444](https://github.com/NVIDIA/cudf-spark/pull/16444)|[FEA] Support Iceberg Variant post-processing [reduced-it]|
|[#16301](https://github.com/NVIDIA/cudf-spark/pull/16301)|[SkipRecovery] Fix managed Delta writes on Databricks|
|[#16665](https://github.com/NVIDIA/cudf-spark/pull/16665)|[DOC] Update Zstandard homepage link [skip ci]|
|[#16659](https://github.com/NVIDIA/cudf-spark/pull/16659)|Remove obsolete Databricks shim sources and references|
|[#16642](https://github.com/NVIDIA/cudf-spark/pull/16642)|Fix DBR 18.3 GPU MERGE type mismatch with schema evolution|
|[#16654](https://github.com/NVIDIA/cudf-spark/pull/16654)|Fix Unhex tests on Spark 3.4.0|
|[#15876](https://github.com/NVIDIA/cudf-spark/pull/15876)|[FEA] Add Iceberg fast test matrix|
|[#16546](https://github.com/NVIDIA/cudf-spark/pull/16546)|Promote shuffle and coalescing contracts to root-safe API|
|[#16620](https://github.com/NVIDIA/cudf-spark/pull/16620)|Fix incorrect GPU partitioning and ordering metadata|
|[#16516](https://github.com/NVIDIA/cudf-spark/pull/16516)|Turn a local read of removed caching-shuffle output into a fetch failure|
|[#16498](https://github.com/NVIDIA/cudf-spark/pull/16498)|Promote selector contracts to root-safe API module|
|[#16641](https://github.com/NVIDIA/cudf-spark/pull/16641)|[BUG] Allow quantifying escaped regex metacharacters|
|[#16639](https://github.com/NVIDIA/cudf-spark/pull/16639)|Enable non-Delta integration tests in DBR 18.3 premerge CI|
|[#15312](https://github.com/NVIDIA/cudf-spark/pull/15312)|Add experimental Project AST JIT for integral add and multiply|
|[#16507](https://github.com/NVIDIA/cudf-spark/pull/16507)|Support regex inline flags whose scope crosses a choice alternative|
|[#16348](https://github.com/NVIDIA/cudf-spark/pull/16348)|Accelerate Spark unhex with GPU decoding|
|[#16252](https://github.com/NVIDIA/cudf-spark/pull/16252)|Enable key-only range sampling for seeded random clustering keys|
|[#16443](https://github.com/NVIDIA/cudf-spark/pull/16443)|[FEA] Support Iceberg Variant schema conversion [reduced-it]|
|[#16618](https://github.com/NVIDIA/cudf-spark/pull/16618)|Fix CSV shim selection on DBR 18.3|
|[#16350](https://github.com/NVIDIA/cudf-spark/pull/16350)|Add GPU Parquet support for Delta server-side planned scans|
|[#16532](https://github.com/NVIDIA/cudf-spark/pull/16532)|from_protobuf: Decode nested and repeated proto2 message fields on the GPU|
|[#16612](https://github.com/NVIDIA/cudf-spark/pull/16612)|Enable Delta Lake builds for DBR 18.3|
|[#16476](https://github.com/NVIDIA/cudf-spark/pull/16476)|Complete a close deferred by a failed spill|
|[#16360](https://github.com/NVIDIA/cudf-spark/pull/16360)|Shorten final hash join resource lifetimes|
|[#16524](https://github.com/NVIDIA/cudf-spark/pull/16524)|Allow EmptyRelationExec in ORC null column rows test|
|[#16604](https://github.com/NVIDIA/cudf-spark/pull/16604)|[DOC] Fix wording for default-on float and incompat configs [skip ci]|
|[#16548](https://github.com/NVIDIA/cudf-spark/pull/16548)|Fix duplicate RapidsErrorUtils shim selection for DBR 17.3|
|[#16558](https://github.com/NVIDIA/cudf-spark/pull/16558)|Fix DBR 18.3 Delta dependency documentation [skip ci]|
|[#16357](https://github.com/NVIDIA/cudf-spark/pull/16357)|Match Spark CORRECTED CSV date parsing|
|[#16500](https://github.com/NVIDIA/cudf-spark/pull/16500)|Add JSON extreme exponent regression coverage [reduced-it]|
|[#16527](https://github.com/NVIDIA/cudf-spark/pull/16527)|Fix variant integration tests on DBR 18.3 by disabling shredded Variant reads|
|[#16529](https://github.com/NVIDIA/cudf-spark/pull/16529)|Fix Avro corrupt-file test for DBR 18.3|
|[#16496](https://github.com/NVIDIA/cudf-spark/pull/16496)|Respect conditional timestamp evaluation|
|[#16525](https://github.com/NVIDIA/cudf-spark/pull/16525)|Add DBR 18.3 Delta write and MERGE implementation|
|[#16425](https://github.com/NVIDIA/cudf-spark/pull/16425)|Add non-authoritative shim source inspector and shadow resolver|
|[#16390](https://github.com/NVIDIA/cudf-spark/pull/16390)|Support Delta DataSource V2 batch scans on GPU|
|[#16370](https://github.com/NVIDIA/cudf-spark/pull/16370)|Promote join decision contracts to root-safe columnar module|
|[#16459](https://github.com/NVIDIA/cudf-spark/pull/16459)|Add spark-filter to cudf-ast conversion for hybrid parquet reader|
|[#16420](https://github.com/NVIDIA/cudf-spark/pull/16420)|Build Databricks directly against /databricks/jars|
|[#16440](https://github.com/NVIDIA/cudf-spark/pull/16440)|Shorten interval and sequence resource lifetimes|
|[#16472](https://github.com/NVIDIA/cudf-spark/pull/16472)|Fall back to CPU for encrypted Iceberg tables|
|[#16452](https://github.com/NVIDIA/cudf-spark/pull/16452)|from_protobuf: Add GPU decode for top-level proto2 fields|
|[#16506](https://github.com/NVIDIA/cudf-spark/pull/16506)|Add premerge databricks aws2 fallback support|
|[#16441](https://github.com/NVIDIA/cudf-spark/pull/16441)|Add automated shim compatibility checks for PR review|
|[#16517](https://github.com/NVIDIA/cudf-spark/pull/16517)|Fix skewed BHJ executor broadcast skip test on DBR 18.3|
|[#16520](https://github.com/NVIDIA/cudf-spark/pull/16520)|Migrate Markdown link checks to Lychee [skip ci]|
|[#16504](https://github.com/NVIDIA/cudf-spark/pull/16504)|Fix DBR 18.3 protobuf descriptor compatibility shim|
|[#16099](https://github.com/NVIDIA/cudf-spark/pull/16099)|[FEA] Add standalone distribution JAR inspection CLI|
|[#16515](https://github.com/NVIDIA/cudf-spark/pull/16515)|Point Pandas UDF doc links at a tag-pinned Spark source [skip ci]|
|[#16488](https://github.com/NVIDIA/cudf-spark/pull/16488)|Regexp replace word boundary|
|[#16274](https://github.com/NVIDIA/cudf-spark/pull/16274)|Shorten aggregate resource lifetimes|
|[#16438](https://github.com/NVIDIA/cudf-spark/pull/16438)|Decode input_file_name URIs in Parquet codec test helpers|
|[#16479](https://github.com/NVIDIA/cudf-spark/pull/16479)|Fix compressed shuffle buffer reconstruction|
|[#16468](https://github.com/NVIDIA/cudf-spark/pull/16468)|Add DBR 18.3 Delta reader layer and share DBR 17.3 reader code|
|[#16293](https://github.com/NVIDIA/cudf-spark/pull/16293)|Remove unused cast, cache, and JSON-path helpers|
|[#16474](https://github.com/NVIDIA/cudf-spark/pull/16474)|Remove duplicated POM boilerplate|
|[#16422](https://github.com/NVIDIA/cudf-spark/pull/16422)|Answer a failed UCX shuffle transfer request with an error reply [reduced-it]|
|[#16482](https://github.com/NVIDIA/cudf-spark/pull/16482)|[DOC] merge release/26.10 into main|
|[#16407](https://github.com/NVIDIA/cudf-spark/pull/16407)|Promote aggregate buffer bridges to the JAR root|
|[#16449](https://github.com/NVIDIA/cudf-spark/pull/16449)|Fail the build on Scaladoc warnings|
|[#16354](https://github.com/NVIDIA/cudf-spark/pull/16354)|Fix PCBS null handling for nested array elements|
|[#16448](https://github.com/NVIDIA/cudf-spark/pull/16448)|Fix OOM injection thread classification for async helpers|
|[#16451](https://github.com/NVIDIA/cudf-spark/pull/16451)|Fix Spark 5 decimal precision error shim|
|[#16221](https://github.com/NVIDIA/cudf-spark/pull/16221)|Prevent device release before post-spill synchronization|
|[#16263](https://github.com/NVIDIA/cudf-spark/pull/16263)|Preserve CSV BOM data and add JSON split retry|
|[#16059](https://github.com/NVIDIA/cudf-spark/pull/16059)|Move regex and metric helpers to root-safe API|
|[#16391](https://github.com/NVIDIA/cudf-spark/pull/16391)|Refactor shared Delta sources for DBR 14.3, 17.3 and 18.3|
|[#16418](https://github.com/NVIDIA/cudf-spark/pull/16418)|Add shim source inheritance graph validation|
|[#16453](https://github.com/NVIDIA/cudf-spark/pull/16453)|Include GPU details in Databricks failure summaries  [reduced-it]|
|[#16403](https://github.com/NVIDIA/cudf-spark/pull/16403)|Fix acosh and asinh on DBR 18.3  [reduced-it]|
|[#16430](https://github.com/NVIDIA/cudf-spark/pull/16430)|Fix DBR 18.3 ORC error assertions|
|[#16338](https://github.com/NVIDIA/cudf-spark/pull/16338)|Promote configuration descriptors to root-safe API|
|[#16399](https://github.com/NVIDIA/cudf-spark/pull/16399)|Improve Databricks shutdown, diagnostics and startup recovery  [reduced-it]|
|[#16409](https://github.com/NVIDIA/cudf-spark/pull/16409)|Shorten GPU sampling resource lifetimes|
|[#16335](https://github.com/NVIDIA/cudf-spark/pull/16335)|from_protobuf: Add top-level proto2 schema extraction and validation  [reduced-it]|
|[#16415](https://github.com/NVIDIA/cudf-spark/pull/16415)|Accept DBR 18.3 sequence boundary error wording|
|[#16400](https://github.com/NVIDIA/cudf-spark/pull/16400)|Fix LZ4 test classpath conflict with Spark 4.2|
|[#16414](https://github.com/NVIDIA/cudf-spark/pull/16414)|Cover Iceberg nested list type promotion|
|[#16412](https://github.com/NVIDIA/cudf-spark/pull/16412)|Fix DBR 18.3 Parquet missing-struct shim selection|
|[#16405](https://github.com/NVIDIA/cudf-spark/pull/16405)|Fix auto merge conflict 16392 [skip ci]|
|[#16037](https://github.com/NVIDIA/cudf-spark/pull/16037)|[SkipRecovery] Fix Parquet schema evolution for missing nested fields|
|[#16327](https://github.com/NVIDIA/cudf-spark/pull/16327)|Shorten retry split resource lifetimes|
|[#16361](https://github.com/NVIDIA/cudf-spark/pull/16361)|Fix PCBS caching for nested UDTs|
|[#16344](https://github.com/NVIDIA/cudf-spark/pull/16344)|Enable GZIP compression for GPU Parquet writes|
|[#16309](https://github.com/NVIDIA/cudf-spark/pull/16309)|Copy the row the PCBS CPU writer carries into the next batch  [reduced-it]|
|[#16291](https://github.com/NVIDIA/cudf-spark/pull/16291)|Add Databricks Runtime 18.3 core support|
|[#16379](https://github.com/NVIDIA/cudf-spark/pull/16379)|Restore spill disk test configuration coverage|
|[#16377](https://github.com/NVIDIA/cudf-spark/pull/16377)|Improve Spark and pytest failure diagnostics|
|[#16382](https://github.com/NVIDIA/cudf-spark/pull/16382)|Merge release/26.10 into main|
|[#16275](https://github.com/NVIDIA/cudf-spark/pull/16275)|[SkipRecovery] Reject out-of-range time fields in GPU text timestamps|
|[#16356](https://github.com/NVIDIA/cudf-spark/pull/16356)|Test INSERT BY NAME schema rejection with auto-merge disabled|
|[#16303](https://github.com/NVIDIA/cudf-spark/pull/16303)|Support binary type in min/max aggregations|
|[#16330](https://github.com/NVIDIA/cudf-spark/pull/16330)|[shuffle test]: disable unsupported shuffle checksums for UCX and MULTITHREADED on Spark 4.2+ [skip ci]|
|[#16336](https://github.com/NVIDIA/cudf-spark/pull/16336)|Promote multi-format reader contracts to root-safe API|
|[#16375](https://github.com/NVIDIA/cudf-spark/pull/16375)|Fix missing LZ4 test dependency in Databricks builds|
|[#16190](https://github.com/NVIDIA/cudf-spark/pull/16190)|Acquire the GPU semaphore before claiming a shared hash build|
|[#16288](https://github.com/NVIDIA/cudf-spark/pull/16288)|Handle rows-only batches in hash partitioning and GpuTopN|
|[#16279](https://github.com/NVIDIA/cudf-spark/pull/16279)|Keep the UCX shuffle send loop alive when cached shuffle output is removed [reduced-it]|
|[#16297](https://github.com/NVIDIA/cudf-spark/pull/16297)|Support descending exact percentiles [reduced-it]|
|[#16353](https://github.com/NVIDIA/cudf-spark/pull/16353)|Fix REST catalog codecs in Iceberg row-lineage tests [skip ci]|
|[#16326](https://github.com/NVIDIA/cudf-spark/pull/16326)|Fix task interruption deadlock during disk spill|
|[#16160](https://github.com/NVIDIA/cudf-spark/pull/16160)|Promote expression, window, and metadata models to root-safe API|
|[#16328](https://github.com/NVIDIA/cudf-spark/pull/16328)|Enable corrected CSV dates in non-UTC time zones [reduced-it]|
|[#15988](https://github.com/NVIDIA/cudf-spark/pull/15988)|[SkipRecovery] Test Float/Double to_json semantic parity|
|[#16296](https://github.com/NVIDIA/cudf-spark/pull/16296)|Fix shuffle channel partition byte accounting|
|[#16342](https://github.com/NVIDIA/cudf-spark/pull/16342)|Test CDF enabled non data changing writes with Delta 4.2+|
|[#16316](https://github.com/NVIDIA/cudf-spark/pull/16316)|Test Delta 4.2 forced statistics collection with GPU scans|
|[#16337](https://github.com/NVIDIA/cudf-spark/pull/16337)|[DOC] Point rapidsai/cudf issue links at NVIDIA/cudf [skip ci]|
|[#16023](https://github.com/NVIDIA/cudf-spark/pull/16023)|from_protobuf: Add a Spark protobuf descriptor compatibility layer  [reduced-it]|
|[#16322](https://github.com/NVIDIA/cudf-spark/pull/16322)|Add Databricks readiness host diagnostics  [reduced-it]|
|[#15446](https://github.com/NVIDIA/cudf-spark/pull/15446)|[SkipRecovery] Recover repeated-key json_tuple test|
|[#16319](https://github.com/NVIDIA/cudf-spark/pull/16319)|Fix auto merge conflict 16302 [skip ci]|
|[#16306](https://github.com/NVIDIA/cudf-spark/pull/16306)|Test Delta INSERT BY NAME schema evolution on GPU|
|[#16056](https://github.com/NVIDIA/cudf-spark/pull/16056)|Promote tree and Hive helpers to root-safe API|
|[#16191](https://github.com/NVIDIA/cudf-spark/pull/16191)|Promote async producer contracts to root-safe API|
|[#16277](https://github.com/NVIDIA/cudf-spark/pull/16277)|Support nullable exact percentile frequencies[reduced-it]|
|[#16273](https://github.com/NVIDIA/cudf-spark/pull/16273)|Add infrastructure-only Databricks premerge fallback [reduced-it]|
|[#16264](https://github.com/NVIDIA/cudf-spark/pull/16264)|Remove dead decimal overflow scopes and shorten ANSI timestamp temporaries|
|[#16276](https://github.com/NVIDIA/cudf-spark/pull/16276)|Shorten fused CASE WHEN scalar lifetimes|
|[#16071](https://github.com/NVIDIA/cudf-spark/pull/16071)|Support cached broadcast semi/anti joins via reusable FilteredJoin|
|[#16036](https://github.com/NVIDIA/cudf-spark/pull/16036)|Support Iceberg v3 row lineage writes on GPU [reduced-it]|
|[#16192](https://github.com/NVIDIA/cudf-spark/pull/16192)|[ci]: Run ucx shuffle tests with two executors [reduced-it]|
|[#16265](https://github.com/NVIDIA/cudf-spark/pull/16265)|[SkipRecovery] Re-enable historical ORC reader cases|
|[#16261](https://github.com/NVIDIA/cudf-spark/pull/16261)|[SkipRecovery] Restore JSON date parity coverage by Spark version|
|[#16033](https://github.com/NVIDIA/cudf-spark/pull/16033)|[AutoSparkUT] Stabilize cached-table accumulator cleanup test [reduced-it]|
|[#16238](https://github.com/NVIDIA/cudf-spark/pull/16238)|Shorten acosh temporary lifetimes in Spark 3.5.9 shim|
|[#16245](https://github.com/NVIDIA/cudf-spark/pull/16245)|Extend pre-epoch ORC writer coverage|
|[#16262](https://github.com/NVIDIA/cudf-spark/pull/16262)|Fix Markdown link for libcudf partitioning documentation link [skip ci]|
|[#15972](https://github.com/NVIDIA/cudf-spark/pull/15972)|[SkipRecovery] Restore randomized regex and decimal window coverage [reduced-it]|
|[#16241](https://github.com/NVIDIA/cudf-spark/pull/16241)|Fix remaining Spark 5 collation and Parquet nanos tests [reduced-it]|
|[#16227](https://github.com/NVIDIA/cudf-spark/pull/16227)|Read one attempt per map under spark.shuffle.useOldFetchProtocol [reduced-it]|
|[#16231](https://github.com/NVIDIA/cudf-spark/pull/16231)|Restore the interrupt status in safeClose and close writer output after a failed write [reduced-it]|
|[#16217](https://github.com/NVIDIA/cudf-spark/pull/16217)|Support Spark 5 exact percentile interpolation [reduced-it]|
|[#16246](https://github.com/NVIDIA/cudf-spark/pull/16246)|Fix ORC negative-nanos borrow test input [reduced-it]|
|[#16239](https://github.com/NVIDIA/cudf-spark/pull/16239)|Update ORC timestamp borrow documentation [skip ci]|
|[#16211](https://github.com/NVIDIA/cudf-spark/pull/16211)|Fix stale GpuGroupPartitionsExec grouping on Spark 5[reduced-it]|
|[#16186](https://github.com/NVIDIA/cudf-spark/pull/16186)|Handle rows-only batches in GPU shuffle slicing and batch concatenation [reduced-it]|
|[#16212](https://github.com/NVIDIA/cudf-spark/pull/16212)|Fix Spark 5 Python output metrics protocol[reduced-it]|
|[#16209](https://github.com/NVIDIA/cudf-spark/pull/16209)|Stop the markdown link check failing and stalling on HTTP 429 [skip ci]|
|[#16187](https://github.com/NVIDIA/cudf-spark/pull/16187)|Remove the UCX 1.10 ucx.activeMessages.forceRndv config [reduced-it]|
|[#16155](https://github.com/NVIDIA/cudf-spark/pull/16155)|Reserve both UCX device bounce buffer pools under the ASYNC pool [reduced-it]|
|[#16181](https://github.com/NVIDIA/cudf-spark/pull/16181)|Fix dropDuplicates comparisons and Maven 3.10 builds [reduced-it]|
|[#16136](https://github.com/NVIDIA/cudf-spark/pull/16136)|Scope failed caching-writer cleanup to the writer's own shuffle buffers|
|[#16150](https://github.com/NVIDIA/cudf-spark/pull/16150)|Remove the unused UCX managementServerHost and managementConnectionTimeout configs [reduced-it]|
|[#16135](https://github.com/NVIDIA/cudf-spark/pull/16135)|Half gpu kudo read host mem|
|[#16127](https://github.com/NVIDIA/cudf-spark/pull/16127)|Bump up version to 26.12 [reduced-it]|

## Release 26.10

### Features
|||
|:---|:---|
|[#17032](https://github.com/NVIDIA/cudf-spark/issues/17032)|The Delta 4.3 shim rejects patch releases newer than 4.3.0|
|[#16047](https://github.com/NVIDIA/cudf-spark/issues/16047)|[FEA] Add a Unity Catalog Delta REST API safety boundary|
|[#15664](https://github.com/NVIDIA/cudf-spark/issues/15664)|[FEA] Delta 4.2 support|
|[#8415](https://github.com/NVIDIA/cudf-spark/issues/8415)|[FEA] Support GpuMergeIntoCommand notMatchedBySourceClauses on GPU for Databricks|
|[#14757](https://github.com/NVIDIA/cudf-spark/issues/14757)|[FEA] Support Delta Lake 4.2 release|
|[#15442](https://github.com/NVIDIA/cudf-spark/issues/15442)|[FEA] Iceberg v3: write and merge Puffin deletion vectors|
|[#12577](https://github.com/NVIDIA/cudf-spark/issues/12577)|[FEA][DV] Accelerate DML writes to DV-enabled tables|
|[#11169](https://github.com/NVIDIA/cudf-spark/issues/11169)|Delta Lake compaction writes can fallback due to WriteIntoDeltaCommand|
|[#15665](https://github.com/NVIDIA/cudf-spark/issues/15665)|Add Delta 4.2 provider and runtime|
|[#13930](https://github.com/NVIDIA/cudf-spark/issues/13930)|[FEA] Support AutoOptimizedShuffle for Databricks|
|[#15367](https://github.com/NVIDIA/cudf-spark/issues/15367)|[FEA] Support Delta CDF read|
|[#15438](https://github.com/NVIDIA/cudf-spark/issues/15438)|[FEA] Iceberg v3: support row-lineage reads on GPU|
|[#15440](https://github.com/NVIDIA/cudf-spark/issues/15440)|[FEA] Iceberg v3: read Puffin deletion vectors on GPU|
|[#13074](https://github.com/NVIDIA/cudf-spark/issues/13074)|[FEA] Support noop format|
|[#14521](https://github.com/NVIDIA/cudf-spark/issues/14521)|[FEA] Add support for Delta REORG TABLE command|
|[#14947](https://github.com/NVIDIA/cudf-spark/issues/14947)|[FEA] Support inline flag groups `(?i)` for case-insensitive matches in `regexp_like` / `regexp_extract` / `regexp_replace`|
|[#15305](https://github.com/NVIDIA/cudf-spark/issues/15305)|[FEA] Support InMemoryTableScanExec with nested NullType output|
|[#8626](https://github.com/NVIDIA/cudf-spark/issues/8626)|[FEA] Support ntile|
|[#15349](https://github.com/NVIDIA/cudf-spark/issues/15349)|[AI-AUDIT][SPARK-52689][SPARK-53891][SQL] Pass DSv2 write summaries from GPU row-level DML commits|
|[#15306](https://github.com/NVIDIA/cudf-spark/issues/15306)|[FEA] Support quantified \D in regexp_extract|

### Performance
|||
|:---|:---|
|[#10413](https://github.com/NVIDIA/cudf-spark/issues/10413)|Cache broadcast hash tables|
|[#12327](https://github.com/NVIDIA/cudf-spark/issues/12327)|[FEA] Reuse cuDF generated hash map for the build side keys when doing join|
|[#15444](https://github.com/NVIDIA/cudf-spark/issues/15444)|Slow Delta write with auto optimize|
|[#15798](https://github.com/NVIDIA/cudf-spark/issues/15798)|[FEA] Reuse sorted GroupPartitionsExec input in GPU external merge|
|[#15602](https://github.com/NVIDIA/cudf-spark/issues/15602)|[FEA] Support GroupPartitionsExec on GPU|
|[#15681](https://github.com/NVIDIA/cudf-spark/issues/15681)|[FEA] Consider defaulting spark.rapids.memory.pinnedPool.parallelInit.threads to "all"|
|[#14055](https://github.com/NVIDIA/cudf-spark/issues/14055)|[FEA] Upgrade to UCX 1.22|

### Bugs Fixed
|||
|:---|:---|
|[#17090](https://github.com/NVIDIA/cudf-spark/issues/17090)|[BUG] Backport Parquet cache classloader fix to release/26.10|
|[#16704](https://github.com/NVIDIA/cudf-spark/issues/16704)|[BUG] recordPerfioGCSBackendOnce() throws IllegalStateException on unregistered accumulator, causing lost task on ORC GCS reads|
|[#16644](https://github.com/NVIDIA/cudf-spark/issues/16644)|[BUG][26.10] Delta 4.1 MERGE release tests fail on CPU BroadcastHashJoinExec|
|[#16473](https://github.com/NVIDIA/cudf-spark/issues/16473)|[BUG] Iceberg metadata-only file combining can produce incorrect partition values|
|[#16396](https://github.com/NVIDIA/cudf-spark/issues/16396)|[BUG] Multithreaded reader leaks host buffers of deferred combine files when closed early|
|[#16395](https://github.com/NVIDIA/cudf-spark/issues/16395)|[BUG] Multithreaded Parquet reader in combine mode drops rows from files that contain none of the requested columns|
|[#11095](https://github.com/NVIDIA/cudf-spark/issues/11095)|[FEA] Force use PERFILE scan in low shuffle merge.|
|[#16423](https://github.com/NVIDIA/cudf-spark/issues/16423)|[BUG] Delta reads of shredded VARIANT fail on GPU instead of falling back to CPU|
|[#16419](https://github.com/NVIDIA/cudf-spark/issues/16419)|[BUG] Delta 4.3 GPU DELETE, UPDATE, and MERGE fail when writing deletion vectors|
|[#16397](https://github.com/NVIDIA/cudf-spark/issues/16397)|[BUG] delta_lake_test.py::test_delta_deletion_vector_count_empty_splits fails with FileNotFoundException on URL-encoded Delta add.path (Spark 3.5.9)|
|[#16367](https://github.com/NVIDIA/cudf-spark/issues/16367)|[BUG] GPU aggregation fails on an OPTIMIZE-only Delta CDF range|
|[#16372](https://github.com/NVIDIA/cudf-spark/issues/16372)|[BUG] Delta writes fall back to row-based execution with AQE on DBR 17.3|
|[#15805](https://github.com/NVIDIA/cudf-spark/issues/15805)|[BUG] Dataproc 2.2-ubuntu22 IT: 104 tests fail with py4j 'Target Object ID does not exist for this gateway' (driver/gateway lost)|
|[#16299](https://github.com/NVIDIA/cudf-spark/issues/16299)|[BUG] Iceberg GPU writes omit timestamp metrics with INT96 output|
|[#16294](https://github.com/NVIDIA/cudf-spark/issues/16294)|[BUG] HostColumnarToGpu retains CPU Arrow Python buffers past allocator close|
|[#16271](https://github.com/NVIDIA/cudf-spark/issues/16271)|[BUG] GPU perf test on Dataproc Serverless: ABTestMetricAgg fails with exit code 50 on Spark 4.0.2 / RAPIDS 26.10.0-SNAPSHOT|
|[#15897](https://github.com/NVIDIA/cudf-spark/issues/15897)|[BUG] test_get_json_object_spark_unit_tests[$] corrupts output on Blackwell|
|[#15928](https://github.com/NVIDIA/cudf-spark/issues/15928)|BUG] RapidsCachedTableSuite accumulator cleanup test is flaky|
|[#16251](https://github.com/NVIDIA/cudf-spark/issues/16251)|[BUG] Delta deletion-vector tests fail with ByteBuffer.position NoSuchMethodError on Java 8|
|[#16244](https://github.com/NVIDIA/cudf-spark/issues/16244)|[BUG] Iceberg REST catalog (Lakekeeper) integration tests fail: format version 3 (V3) not supported|
|[#16104](https://github.com/NVIDIA/cudf-spark/issues/16104)|[BUG] GPU CSV reader cannot split a buffered parse after GPU OOM|
|[#15895](https://github.com/NVIDIA/cudf-spark/issues/15895)|[BUG] orc_test.py::test_read_round_trip fails with DATAGEN_SEED=1788463960 — GPU/CPU timestamp mismatch at the 1883 LMT/EST transition|
|[#16166](https://github.com/NVIDIA/cudf-spark/issues/16166)|[BUG] Delta replaceWhere saveAsTable test fails on CPU with Spark 3.5.x|
|[#16208](https://github.com/NVIDIA/cudf-spark/issues/16208)|[BUG] try_to_timestamp throws on invalid input on GPU with ANSI mode enabled|
|[#16164](https://github.com/NVIDIA/cudf-spark/issues/16164)|[BUG] ParquetCachedBatchSerializer overflows Int sizes and segfaults when a cached partition exceeds 2 GiB|
|[#15430](https://github.com/NVIDIA/cudf-spark/issues/15430)|[BUG] DB14.3 IT: NoClassDefFoundError com.databricks.sql.SupportsLineage in GpuInsertIntoHiveTableMeta.convertToGpu|
|[#16142](https://github.com/NVIDIA/cudf-spark/issues/16142)|[BUG] UCX shuffle under the ASYNC pool reserves 8 MiB for 256 MiB of bounce buffers allocated outside RMM|
|[#16179](https://github.com/NVIDIA/cudf-spark/issues/16179)|[BUG] RapidsDatasetSuite dropDuplicates tests are flaky|
|[#16128](https://github.com/NVIDIA/cudf-spark/issues/16128)|[BUG] Native Parquet footer reader drops empty key-value metadata values|
|[#16158](https://github.com/NVIDIA/cudf-spark/issues/16158)|[BUG] CPU-to-GPU transitions fail for Spark VariantType columns|
|[#16116](https://github.com/NVIDIA/cudf-spark/issues/16116)|[BUG] Delta Lake MERGE/DELETE GPU plan failures across Spark versions|
|[#16074](https://github.com/NVIDIA/cudf-spark/issues/16074)|[P0][BUG] Scope failed caching-writer cleanup to the failed map output|
|[#16138](https://github.com/NVIDIA/cudf-spark/issues/16138)|[BUG] UCX shuffle configs managementServerHost and managementConnectionTimeout are never read|
|[#16026](https://github.com/NVIDIA/cudf-spark/issues/16026)|[BUG] Rows-only batches crash GpuAnd/GpuOr, GpuIf and GpuCaseWhen|
|[#16070](https://github.com/NVIDIA/cudf-spark/issues/16070)|[BUG] GpuColumnVector.filter depends on an undocumented invalid mask-sum payload|
|[#16018](https://github.com/NVIDIA/cudf-spark/issues/16018)|[BUG] Skip-merge batch fetch can return partial data during cleanup|
|[#16069](https://github.com/NVIDIA/cudf-spark/issues/16069)|[BUG] withResource nesting audit overwrites a source file|
|[#14734](https://github.com/NVIDIA/cudf-spark/issues/14734)|[BUG] containsNewline misses hex/octal newline escapes; line-anchor check is bypassed for `\\x0A$` and friends|
|[#16067](https://github.com/NVIDIA/cudf-spark/issues/16067)|[BUG] Conditional right outer join fails with non-boolean AST|
|[#16100](https://github.com/NVIDIA/cudf-spark/issues/16100)|[BUG] SparkRapidsBuildInfoEvent is not root-safe across runtime families|
|[#16058](https://github.com/NVIDIA/cudf-spark/issues/16058)|[BUG] Delta Lake IT test_delta_replace_where_save_as_table_preserves_partitioning fails: GpuAppendDataExecV1 was not executed (Spark 3.3.0)|
|[#16025](https://github.com/NVIDIA/cudf-spark/issues/16025)|[BUG] Rows-only batches crash RmmRapidsRetryIterator.splitSpillableInHalfByRows|
|[#16038](https://github.com/NVIDIA/cudf-spark/issues/16038)|[BUG] Non-UTC integration tests fail: GpuCpuBridge disallows VariantGet for try_variant_get (variant_test.py, TZ=Asia/Shanghai)|
|[#8403](https://github.com/NVIDIA/cudf-spark/issues/8403)|[BUG] distributed CI failed in `test_read_case_col_name`|
|[#15981](https://github.com/NVIDIA/cudf-spark/issues/15981)|[BUG] UCX shuffle sender can terminate after GPU OOM while materializing spilled buffers|
|[#14221](https://github.com/NVIDIA/cudf-spark/issues/14221)|Causes deadlock when executing nested subqueries with AQE|
|[#15926](https://github.com/NVIDIA/cudf-spark/issues/15926)|[BUG] GPU Delta replaceWhere via saveAsTable drops partition values for untouched rows|
|[#15808](https://github.com/NVIDIA/cudf-spark/issues/15808)|[BUG] Fail closed when positional aggregate result type mapping is incomplete|
|[#16002](https://github.com/NVIDIA/cudf-spark/issues/16002)|[BUG] Iceberg 1.10.1 row-lineage DELETE test fails on Spark 3.5.9 across all catalogs|
|[#15951](https://github.com/NVIDIA/cudf-spark/issues/15951)|[BUG] Non-UTC IT (Spark 3.4.0, Asia/Shanghai): ORC timestamp write tests fail - WriteFilesExec not replaced by GpuWriteFilesExec|
|[#15903](https://github.com/NVIDIA/cudf-spark/issues/15903)|[BUG] GPU range-boundary sampling scans full wide rows instead of only range keys|
|[#16013](https://github.com/NVIDIA/cudf-spark/issues/16013)|[BUG] Nightly distribution build fails: missing Databricks spark350db143 artifact rapids-4-spark-sql-plugin-columnar in Artifactory|
|[#16004](https://github.com/NVIDIA/cudf-spark/issues/16004)|[BUG] Premerge Delta compilation fails with 26.10 JNI snapshot missing batched deletion-vector API|
|[#15975](https://github.com/NVIDIA/cudf-spark/issues/15975)|[BUG] GPU range-partition boundary sampling crashes on rows-only (zero-column) batches|
|[#15953](https://github.com/NVIDIA/cudf-spark/issues/15953)|[BUG] zero-rows (rows-only) aggregates can cause an error or corruption|
|[#15970](https://github.com/NVIDIA/cudf-spark/issues/15970)|[BUG] Iceberg REST catalog IT: test_iceberg_v3_deletion_vector fails with S3 'Timeout waiting for connection from pool'|
|[#15680](https://github.com/NVIDIA/cudf-spark/issues/15680)|[BUG] Iceberg V3 copy-on-write DELETE fallback test fails on CPU baseline with PLAN_VALIDATION_FAILED_RULE_IN_BATCH (Spark 3.5.8 + Iceberg 1.10.1)|
|[#15950](https://github.com/NVIDIA/cudf-spark/issues/15950)|[BUG] Iceberg V3 row-lineage copy-on-write DELETE fails Spark plan validation (PLAN_VALIDATION_FAILED_RULE_IN_BATCH) on Spark 3.5.7 + Iceberg 1.10.1|
|[#10641](https://github.com/NVIDIA/cudf-spark/issues/10641)|[BUG] test_regexp_choice failed|
|[#15952](https://github.com/NVIDIA/cudf-spark/issues/15952)|[BUG] Spark 4 variant_test.py fallback tests fail: GPU Parquet reader cannot read VariantType columns|
|[#15839](https://github.com/NVIDIA/cudf-spark/issues/15839)|[BUG] SPJ: filteredPartitions rejects valid partitions [SPARK-58783]|
|[#8042](https://github.com/NVIDIA/cudf-spark/issues/8042)|[BUG] Filter not on GPU because of <IncrementMetric> true|
|[#14928](https://github.com/NVIDIA/cudf-spark/issues/14928)|[BUG] Mortgage test fails in proprietary Spark distribution PullUpUnion AQE rule|
|[#140](https://github.com/NVIDIA/cudf-spark/issues/140)|[BUG] Orc writer wrong for timestamps prior to 1970|
|[#15910](https://github.com/NVIDIA/cudf-spark/issues/15910)|[BUG] Spark master IT (spark500): spark-shell smoke test fails with NoClassDefFoundError org/apache/spark/shuffle/RapidsShuffleManagerBase|
|[#15919](https://github.com/NVIDIA/cudf-spark/issues/15919)|[BUG] Rare Iceberg S3 reads can stall for about 60 seconds without retrying|
|[#11453](https://github.com/NVIDIA/cudf-spark/issues/11453)|[FEA][AUDIT][SPARK-48949][SQL] SPJ: Runtime partition filtering|
|[#15747](https://github.com/NVIDIA/cudf-spark/issues/15747)|[BUG] Nightly dependency-check fails with HTTP 429 (Too Many Requests) downloading h2-2.1.210.pom from Maven Central|
|[#15909](https://github.com/NVIDIA/cudf-spark/issues/15909)|[BUG] Spark master build fails: value displayName is not a member of KeyReducer in GpuGroupPartitionsExec (spark500 shim)|
|[#15816](https://github.com/NVIDIA/cudf-spark/issues/15816)|[BUG] Spark 4 DataSourceRDD overwrites input bytes reported by GPU multithreaded scans|
|[#15611](https://github.com/NVIDIA/cudf-spark/issues/15611)|[BUG] Multithreaded shuffle writer can hang when compression failure strands bytes-in-flight quota|
|[#15812](https://github.com/NVIDIA/cudf-spark/issues/15812)|[BUG] Spark500 shim UT fails in BridgeHostColumnProjectionSuite as unmatched references|
|[#15687](https://github.com/NVIDIA/cudf-spark/issues/15687)|[BUG] Iceberg NDS2 weekly: query9 reports CompletedWithTaskFailures causing check_query_result.sh to fail the build|
|[#15804](https://github.com/NVIDIA/cudf-spark/issues/15804)|[BUG] ClassInitializationSuite 'SparkShimImpl and GpuOverrides can be initialized concurrently' times out on shim 344 and 351 (nightly UT)|
|[#15828](https://github.com/NVIDIA/cudf-spark/issues/15828)|[BUG] V2 write recognition fails with Iceberg on extraClassPath|
|[#12886](https://github.com/NVIDIA/cudf-spark/issues/12886)|[BUG] test_exact_percentile_groupby failed GPU and CPU float values are different intermittently|
|[#15550](https://github.com/NVIDIA/cudf-spark/issues/15550)|[AutoSparkUT] ParquetCodecSuite LZ4 read - GPU Execution Issue|
|[#10181](https://github.com/NVIDIA/cudf-spark/issues/10181)|[BUG] PartitionReaderWithBytesRead is probably over-incrementing task bytes read|
|[#15791](https://github.com/NVIDIA/cudf-spark/issues/15791)|[BUG] PERFILE reader repeatedly adds cumulative filesystem bytes to metrics|
|[#14829](https://github.com/NVIDIA/cudf-spark/issues/14829)|Check shade warnings for duplicate internal RAPIDS classes|
|[#15705](https://github.com/NVIDIA/cudf-spark/issues/15705)|[BUG][Iceberg] PerfIO S3 reads do not update Spark input byte metrics|
|[#14786](https://github.com/NVIDIA/cudf-spark/issues/14786)|[BUG] Reduce noisy unit-test output from println/debug messages|
|[#15782](https://github.com/NVIDIA/cudf-spark/issues/15782)|[BUG] Spark master build fails because VariantTypeShims is missing from the spark500 shim|
|[#15684](https://github.com/NVIDIA/cudf-spark/issues/15684)|[BUG] AQE can construct invalid PartitioningCollection for cached GPU symmetric hash join|
|[#15744](https://github.com/NVIDIA/cudf-spark/issues/15744)|[BUG] Iceberg GPU scan fails when planned from a background thread|
|[#10027](https://github.com/NVIDIA/cudf-spark/issues/10027)|[BUG] test_date[add/sub]_with_date_overflow fail on DATAGEN_SEED=1702342238 TZ=Asia/Shanghai|
|[#15549](https://github.com/NVIDIA/cudf-spark/issues/15549)|[AutoSparkUT] FileSource Char/Varchar CTAS metadata - GPU Execution Issue|
|[#15772](https://github.com/NVIDIA/cudf-spark/issues/15772)|[BUG] Case-insensitive \p{Lower} / \p{Upper} GPU results don't match JDK 8/11|
|[#15670](https://github.com/NVIDIA/cudf-spark/issues/15670)|[AUDIT] [BUG]  Retain input aggregate-buffer attributes in GPU partial/final aggregate references|
|[#15742](https://github.com/NVIDIA/cudf-spark/issues/15742)|[BUG] Typed imperative partial aggregate can expose the wrong shuffle buffer schema|
|[#15770](https://github.com/NVIDIA/cudf-spark/issues/15770)|[BUG] ClassInitializationSuite child-process output handling can fail with Stream closed|
|[#15669](https://github.com/NVIDIA/cudf-spark/issues/15669)|[AUDIT] [BUG]  Preserve per-write option precedence in Spark 4.2 GPU file writes|
|[#15768](https://github.com/NVIDIA/cudf-spark/issues/15768)|[BUG] Nightly build fails: create-parallel-world cannot resolve sql-plugin-format spark359 jar; flaky ClassInitializationSuite 'Stream closed'|
|[#15721](https://github.com/NVIDIA/cudf-spark/issues/15721)|[BUG] GpuBatchScanExec ignores spjParams.reducers, silently losing join rows when allowCompatibleTransforms is enabled|
|[#15702](https://github.com/NVIDIA/cudf-spark/issues/15702)|[BUG] CPU bridge leaves captured outer attributes unbound in bridged higher-order functions|
|[#15566](https://github.com/NVIDIA/cudf-spark/issues/15566)|[AutoSparkUT] [FilteredScanSuite PushDown Returns tests] - GPU Execution Issue|
|[#15567](https://github.com/NVIDIA/cudf-spark/issues/15567)|[AutoSparkUT] [PrunedScanSuite Columns output tests] - GPU Execution Issue|
|[#15596](https://github.com/NVIDIA/cudf-spark/issues/15596)|[BUG] EXCEPTION timeParserPolicy does not detect corrected/legacy disagreement in GPU datetime expressions|
|[#13272](https://github.com/NVIDIA/cudf-spark/issues/13272)|[BUG] GPU generates a wrong file when writing timestamp < 1970 year.|
|[#15572](https://github.com/NVIDIA/cudf-spark/issues/15572)|[BUG] cudf Java tests fail with UnsatisfiedLinkError on native methods (ColumnView.host*, Rmm, nvcomp) causing mass NoClassDefFoundError on cuda12/cuda13|
|[#15738](https://github.com/NVIDIA/cudf-spark/issues/15738)|[BUG] Executor-wide class-initialization deadlock between GpuOverrides and SparkShimImpl|
|[#15018](https://github.com/NVIDIA/cudf-spark/issues/15018)|[BUG] SkipMerge shuffle closes catalog buffers during active reads|
|[#15719](https://github.com/NVIDIA/cudf-spark/issues/15719)|[BUG] Delta Lake REORG TABLE tests fail on Spark 4.0.4 with NoSuchMethodError for ParquetToSparkSchemaConverter constructor |
|[#11305](https://github.com/NVIDIA/cudf-spark/issues/11305)|[BUG] row count only tests can fail with 'int' object is not iterable|
|[#15707](https://github.com/NVIDIA/cudf-spark/issues/15707)|[BUG] Default 8 MiB Hadoop vectored-read buffer regresses local Parquet scans|
|[#9767](https://github.com/NVIDIA/cudf-spark/issues/9767)|[BUG] `fastparquet` test fails with `DATAGEN_SEED=1700171382` on Databricks (Spark 3.4.1)|
|[#15469](https://github.com/NVIDIA/cudf-spark/issues/15469)|[AutoSparkUT] [Enforce direct encoding column-wise selectively] - GPU Execution Issue|
|[#15237](https://github.com/NVIDIA/cudf-spark/issues/15237)|[BUG] cache_test.py carries inert InMemoryTableScanExec allowances that assert nothing|
|[#15470](https://github.com/NVIDIA/cudf-spark/issues/15470)|[AutoSparkUT] [SPARK-31238: compatibility with Spark 2.4 in reading dates] - GPU Execution Issue|
|[#15701](https://github.com/NVIDIA/cudf-spark/issues/15701)|[BUG] Scala 2.13 tools build makes generated docs build-order dependent|
|[#15653](https://github.com/NVIDIA/cudf-spark/issues/15653)|[BUG] Integration test test_group_partitions_partial_clustering_distinct fails on Spark 3.5.9, Spark 4.0.4 and 4.1.3 (shuffle inserted through DISTINCT)|
|[#15675](https://github.com/NVIDIA/cudf-spark/issues/15675)|[BUG] Iceberg S3Tables IT (Spark 4.1.1) fails: Netty NoSuchMethodError SingleThreadEventLoop during SparkContext init|
|[#15677](https://github.com/NVIDIA/cudf-spark/issues/15677)|[BUG] DeltaLakeQuerySuiteSpark411 fails: delta provider resolves to NoDeltaProvider on Spark 412 unit test (scala2.13, cuda12)|
|[#10485](https://github.com/NVIDIA/cudf-spark/issues/10485)|[BUG] setting timestampFormat/dateFormat for JsonToStructs appears to fall back too often and also not often enough|
|[#15582](https://github.com/NVIDIA/cudf-spark/issues/15582)|[BUG] Databricks 14.3 (Spark 3.5.0) nightly IT: cascading 'Cannot call methods on a stopped SparkContext' causes 7520 failures after java.lang.NoClassDefFoundError: com/databricks/sql/SupportsLineage|
|[#15659](https://github.com/NVIDIA/cudf-spark/issues/15659)|[BUG] Classify shuffle-only issues as Features in generated changelogs|
|[#15656](https://github.com/NVIDIA/cudf-spark/issues/15656)|[BUG] Iceberg V3 fallback tests fail on REST catalog: BadRequestException 'Invalid format version specified in table_properties: 3'|
|[#15634](https://github.com/NVIDIA/cudf-spark/issues/15634)|[BUG] test_from_json_invalid_float_ansi fails on Spark 4.0.0 non-UTC: GpuCpuBridge disallows CPU expression JsonToStructs|
|[#14609](https://github.com/NVIDIA/cudf-spark/issues/14609)|[BUG] hash_aggregate_test.py::test_hash_grpby_sum failed by shuffle timeout 120s|
|[#15608](https://github.com/NVIDIA/cudf-spark/issues/15608)|[AUDIT] Fix collation-aware PIVOT in Spark|
|[#15647](https://github.com/NVIDIA/cudf-spark/issues/15647)|[BUG][DOC] Broken RAPIDS installation link in integration_tests/README.md|
|[#15545](https://github.com/NVIDIA/cudf-spark/issues/15545)|[BUG] Delta Lake integration tests fail on Spark 4.1.3 (scala2.13) due to Delta 4.1.0 binary incompatibility|
|[#15609](https://github.com/NVIDIA/cudf-spark/issues/15609)|[BUG] Databricks pre-merge test-selection logic misses version-suffixed shims and Delta Lake changes|
|[#14088](https://github.com/NVIDIA/cudf-spark/issues/14088)|[SparkUT] SPARK-33134: return partial results only for root JSON objects failed in JsonFunctionsSuite|
|[#15472](https://github.com/NVIDIA/cudf-spark/issues/15472)|[AutoSparkUT] [SPARK-36663: OrcUtils.toCatalystSchema should correctly handle a column name which consists of only numbers] - GPU Execution Issue|
|[#15495](https://github.com/NVIDIA/cudf-spark/issues/15495)|[AutoSparkUT] [regexp_replace oversized quantifier] - GPU Execution Issue|
|[#15468](https://github.com/NVIDIA/cudf-spark/issues/15468)|[AutoSparkUT] [Write Spark version into ORC file metadata] - GPU Execution Issue|
|[#15598](https://github.com/NVIDIA/cudf-spark/issues/15598)|[BUG] DVPredicatePushdown.mergeIdenticalProjects drops an alias-producing GpuProjectExec (DBR 17.3 and OSS Delta 3.3-4.1), causing "Couldn't find <attr>" bind failure at execution|
|[#15594](https://github.com/NVIDIA/cudf-spark/issues/15594)|[BUG] Preserve coalesced hash partition boundaries in GPU shuffle reader|
|[#15383](https://github.com/NVIDIA/cudf-spark/issues/15383)|[AI-AUDIT][SPARK-57507][SQL] Clamp truncated trailing UTF-8 in GPU reverse|
|[#15575](https://github.com/NVIDIA/cudf-spark/issues/15575)|[BUG] Iceberg 1.9.2 tests fail: IllegalAccessError GpuStructInternalRow cannot access superclass StructInternalRow (classloader mismatch)|
|[#15373](https://github.com/NVIDIA/cudf-spark/issues/15373)|[BUG] Dataproc 2.2 image 2.2.84 breaks skewed BHJ optimizer: NoSuchMethodError on ShufflePartitionsUtil.createSkewPartitionSpecs|
|[#15326](https://github.com/NVIDIA/cudf-spark/issues/15326)|[BUG] Delta CDF read of a table with deletion vector fails|
|[#15382](https://github.com/NVIDIA/cudf-spark/issues/15382)|[AI-AUDIT][SPARK-56663][SQL] Match date_trunc overflow semantics at Long.MinValue|
|[#15405](https://github.com/NVIDIA/cudf-spark/issues/15405)|[BUG] test_orc_gpu_write_cpu_read_timestamp_in_non_utc_timezone fails after PR 13437|
|[#13552](https://github.com/NVIDIA/cudf-spark/issues/13552)|[BUG] Low shuffle merge test failures with change data feed on databricks|

### PRs
|||
|:---|:---|
|[#17493](https://github.com/NVIDIA/cudf-spark/pull/17493)|Update CHANGELOG for the v26.10.2 release [skip ci]|
|[#17489](https://github.com/NVIDIA/cudf-spark/pull/17489)|[DOC] Update download links for v26.10.2 [skip ci]|
|[#17468](https://github.com/NVIDIA/cudf-spark/pull/17468)|Fall back to CPU for Delta auto compaction on tables with deletion vectors|
|[#17382](https://github.com/NVIDIA/cudf-spark/pull/17382)|Fix Delta optimized write on a partitioned table with column mapping enabled|
|[#17198](https://github.com/NVIDIA/cudf-spark/pull/17198)|Refresh the v26.10.1 release changelog for Delta Lake 4.3.2.x [skip ci]|
|[#17176](https://github.com/NVIDIA/cudf-spark/pull/17176)|Allow Delta Lake 4.3.2.x patch releases in the Delta 4.3 runtime shim|
|[#17165](https://github.com/NVIDIA/cudf-spark/pull/17165)|Update CHANGELOG for the v26.10.1 release [skip ci]|
|[#17164](https://github.com/NVIDIA/cudf-spark/pull/17164)|[DOC] Update download links for v26.10.1 [skip ci]|
|[#17033](https://github.com/NVIDIA/cudf-spark/pull/17033)|Allow Delta Lake 4.3.1 and 4.3.2.2 in the Delta 4.3 runtime shim|
|[#17094](https://github.com/NVIDIA/cudf-spark/pull/17094)|Fix GpuUnionExec partitioning attribute matching  [reduced-it]|
|[#16877](https://github.com/NVIDIA/cudf-spark/pull/16877)|Fall back to the CPU instead of failing or misreading Delta tables on unsupported Delta runtimes|
|[#17091](https://github.com/NVIDIA/cudf-spark/pull/17091)|Backport Spark package-private audit and Parquet cache root loading|
|[#16713](https://github.com/NVIDIA/cudf-spark/pull/16713)|Update CHANGELOG for the v26.10.0 release [skip ci]|
|[#16710](https://github.com/NVIDIA/cudf-spark/pull/16710)|[DOC] remove Dataproc Serverless 2.3 support [skip ci]|
|[#16705](https://github.com/NVIDIA/cudf-spark/pull/16705)|Ignore unregistered accumulator in recordPerfioGCSBackendOnce|
|[#16692](https://github.com/NVIDIA/cudf-spark/pull/16692)|Mark distributed Delta 4.2/4.3 REORG failures as expected [skip ci]|
|[#16671](https://github.com/NVIDIA/cudf-spark/pull/16671)|Update CHANGELOG for the v26.10.0 release [skip ci]|
|[#16647](https://github.com/NVIDIA/cudf-spark/pull/16647)|Preserve Delta 4.3 partitioning on saveAsTable overwrite|
|[#16646](https://github.com/NVIDIA/cudf-spark/pull/16646)|Fix Delta 4.x DV MERGE metadata assertions|
|[#16215](https://github.com/NVIDIA/cudf-spark/pull/16215)|Update changelog for the v26.10 release [skip ci]|
|[#16499](https://github.com/NVIDIA/cudf-spark/pull/16499)|Fix Iceberg metadata-only file combining|
|[#16483](https://github.com/NVIDIA/cudf-spark/pull/16483)|Update JNI to 26.10.1 and backport Spark 3.3 test fixes|
|[#16467](https://github.com/NVIDIA/cudf-spark/pull/16467)|Fix missing rows when combining batches with empty columns in multithreaded Parquet readers|
|[#16410](https://github.com/NVIDIA/cudf-spark/pull/16410)|[DOC] correct 26.10 config version metadata and source links|
|[#15934](https://github.com/NVIDIA/cudf-spark/pull/15934)|[FEA] Support multithreaded low shuffle merge on DBR 17.3|
|[#16424](https://github.com/NVIDIA/cudf-spark/pull/16424)|Fall back safely for shredded VARIANT reads in DBR and OSS Delta|
|[#16421](https://github.com/NVIDIA/cudf-spark/pull/16421)|Fix Delta 4.3 GPU deletion-vector DML and restore MERGE DV writes|
|[#16402](https://github.com/NVIDIA/cudf-spark/pull/16402)|Decode Delta add paths in empty-split test|
|[#16368](https://github.com/NVIDIA/cudf-spark/pull/16368)|[BUG] Preserve output attributes when planning Delta CDF reads|
|[#16364](https://github.com/NVIDIA/cudf-spark/pull/16364)|[BUG] Fix Delta COUNT(*) truncation after fully deleted batches|
|[#16371](https://github.com/NVIDIA/cudf-spark/pull/16371)|[BUG] Fix Delta DV counts on empty Parquet splits|
|[#16376](https://github.com/NVIDIA/cudf-spark/pull/16376)|Fix Delta write GPU planning with AQE on DBR 17.3|
|[#16366](https://github.com/NVIDIA/cudf-spark/pull/16366)|[BUG] Fix Delta 4.3 INSERT write constructor compatibility|
|[#16324](https://github.com/NVIDIA/cudf-spark/pull/16324)|[BUG] Fix DBR 17.3 low-shuffle MERGE schema evolution [reduced-it]|
|[#16298](https://github.com/NVIDIA/cudf-spark/pull/16298)|Force microsecond timestamps for Iceberg writes [reduced-it]|
|[#16295](https://github.com/NVIDIA/cudf-spark/pull/16295)|Avoid retaining CPU Arrow Python buffers past allocator close [reduced-it]|
|[#16214](https://github.com/NVIDIA/cudf-spark/pull/16214)|Update dependency version JNI, private to 26.10.0|
|[#16154](https://github.com/NVIDIA/cudf-spark/pull/16154)|Fallback for Delta 4.3 Unity Catalog REST operations|
|[#16258](https://github.com/NVIDIA/cudf-spark/pull/16258)|[BUG] Record empty MERGE commits in low-shuffle tests  [reduced-it]|
|[#16254](https://github.com/NVIDIA/cudf-spark/pull/16254)|Fix Spark 3.5 Delta test compatibility with Java 8|
|[#16242](https://github.com/NVIDIA/cudf-spark/pull/16242)|Allow opt-in GPU ORC DATE writes for safe ranges|
|[#16210](https://github.com/NVIDIA/cudf-spark/pull/16210)|[DOC] update download page for 26.10 release [skip ci]|
|[#16250](https://github.com/NVIDIA/cudf-spark/pull/16250)|[BUG] Preserve user deletion-marker columns in low-shuffle MERGE|
|[#15916](https://github.com/NVIDIA/cudf-spark/pull/15916)|[FEA] Add GPU low shuffle merge for Databricks 17.3|
|[#16175](https://github.com/NVIDIA/cudf-spark/pull/16175)|Prevent corrupt GPU Parquet output after native writer OOM|
|[#16105](https://github.com/NVIDIA/cudf-spark/pull/16105)|Split GPU CSV input on OOM|
|[#16062](https://github.com/NVIDIA/cudf-spark/pull/16062)|Fix historical ORC timestamp conversion|
|[#16159](https://github.com/NVIDIA/cudf-spark/pull/16159)|test_delta_dml_dv_internal_row_index_column_handling test fix|
|[#16200](https://github.com/NVIDIA/cudf-spark/pull/16200)|Fix Delta replaceWhere saveAsTable tests on Spark 3.5.6+|
|[#16207](https://github.com/NVIDIA/cudf-spark/pull/16207)|Fix try_to_timestamp null handling in ANSI mode|
|[#16213](https://github.com/NVIDIA/cudf-spark/pull/16213)|Split cached batches at a column's 2 GiB size limit  [reduced-it]|
|[#15935](https://github.com/NVIDIA/cudf-spark/pull/15935)|Fix legacy ORC timestamp rebasing|
|[#16194](https://github.com/NVIDIA/cudf-spark/pull/16194)|Fix Maven 3.10 distribution builds on release/26.10|
|[#16132](https://github.com/NVIDIA/cudf-spark/pull/16132)|Add S3-backed Parquet canary support to integration tests|
|[#16161](https://github.com/NVIDIA/cudf-spark/pull/16161)|Fix CPU-to-GPU transitions for Spark Variant columns|
|[#16129](https://github.com/NVIDIA/cudf-spark/pull/16129)|Fix OSS Delta 2.4 DML test expectations|
|[#16082](https://github.com/NVIDIA/cudf-spark/pull/16082)|[SkipRecovery] Fix Spark 4 Hive SimpleUDF evaluation|
|[#16125](https://github.com/NVIDIA/cudf-spark/pull/16125)|Remove Gluten from the NOTICE file [skip-ci]|
|[#16124](https://github.com/NVIDIA/cudf-spark/pull/16124)|Fix OSS Delta 4.0 DV MERGE test|
|[#16110](https://github.com/NVIDIA/cudf-spark/pull/16110)|Remove unused plugin and shim code|
|[#16078](https://github.com/NVIDIA/cudf-spark/pull/16078)|Filter rows-only batches without a cudf Table in conditional expressions [reduced-it]|
|[#16108](https://github.com/NVIDIA/cudf-spark/pull/16108)|Report missing data when cleanup races a skip-merge batch lookup [reduced-it]|
|[#16021](https://github.com/NVIDIA/cudf-spark/pull/16021)|Support Boolean, Float and Double Variant targets|
|[#16117](https://github.com/NVIDIA/cudf-spark/pull/16117)|Fix withResource nesting audit overwriting source files [skip ci]|
|[#15284](https://github.com/NVIDIA/cudf-spark/pull/15284)|[BUG] Detect escaped line terminators near regex anchors|
|[#16109](https://github.com/NVIDIA/cudf-spark/pull/16109)|Fix conditional outer join root predicates|
|[#16055](https://github.com/NVIDIA/cudf-spark/pull/16055)|Move stable scalar helpers to root-safe modules|
|[#15992](https://github.com/NVIDIA/cudf-spark/pull/15992)|Add Delta 4.3 provider and runtime with basic features|
|[#16103](https://github.com/NVIDIA/cudf-spark/pull/16103)|Make build info event root-safe across runtimes|
|[#15080](https://github.com/NVIDIA/cudf-spark/pull/15080)|Fix byte position accounting in cached batch output [reduced-it]|
|[#15717](https://github.com/NVIDIA/cudf-spark/pull/15717)|Support Iceberg v3 deletion vector writes on GPU [reduced-it]|
|[#16057](https://github.com/NVIDIA/cudf-spark/pull/16057)|Document RapidsConf entry placement for agents [skip ci]|
|[#16060](https://github.com/NVIDIA/cudf-spark/pull/16060)|Shorten Variant integer-cast resource lifetimes|
|[#16061](https://github.com/NVIDIA/cudf-spark/pull/16061)|Fix Delta RTAS V1 plan assertion for Spark 3.3/3.4|
|[#16080](https://github.com/NVIDIA/cudf-spark/pull/16080)|Fix premerge debug bundle credentials and exception handling  [reduced-it]|
|[#16076](https://github.com/NVIDIA/cudf-spark/pull/16076)|Resolve GitHub Actions deprecation warnings [skip ci]|
|[#16064](https://github.com/NVIDIA/cudf-spark/pull/16064)|Fix Spark master GroupPartitionsExec after expected key API change [reduced-it]|
|[#15869](https://github.com/NVIDIA/cudf-spark/pull/15869)|Adding support for DML writes to DV enabled tables|
|[#16020](https://github.com/NVIDIA/cudf-spark/pull/16020)|Support Variant array-index paths|
|[#16044](https://github.com/NVIDIA/cudf-spark/pull/16044)|[DOC] clarify Iceberg 1.11 Spark support [skip ci]|
|[#16017](https://github.com/NVIDIA/cudf-spark/pull/16017)|Move stable runtime bridges to root-safe modules|
|[#16054](https://github.com/NVIDIA/cudf-spark/pull/16054)|Split rows-only batches by row count in the retry split policy [reduced-it]|
|[#16040](https://github.com/NVIDIA/cudf-spark/pull/16040)|Make rows-only batch conversion fail legibly in GpuColumnVector.from [reduced-it]|
|[#16050](https://github.com/NVIDIA/cudf-spark/pull/16050)|Fall back floating-point exact percentile on Spark 5[reduced-it]|
|[#16045](https://github.com/NVIDIA/cudf-spark/pull/16045)|[BUG] Fix Variant extraction for non-UTC and EMR|
|[#16000](https://github.com/NVIDIA/cudf-spark/pull/16000)|[SkipRecovery] Re-enable JSON column-name tests|
|[#15245](https://github.com/NVIDIA/cudf-spark/pull/15245)|[DOC] add config since version metadata|
|[#16048](https://github.com/NVIDIA/cudf-spark/pull/16048)|Fix Spark 5 planning fallbacks for array_sort and stateful expressions[reduced-it]|
|[#16043](https://github.com/NVIDIA/cudf-spark/pull/16043)|Fix complement selection in range-partition sampling|
|[#15194](https://github.com/NVIDIA/cudf-spark/pull/15194)|Avoid busy spin in skip-merge FileRegion transfer|
|[#15982](https://github.com/NVIDIA/cudf-spark/pull/15982)|[BUG] Retry UCX shuffle sends after GPU OOM [reduced-it]|
|[#16022](https://github.com/NVIDIA/cudf-spark/pull/16022)|Support Delta 4.2 OSS Unity Catalog managed tables|
|[#15969](https://github.com/NVIDIA/cudf-spark/pull/15969)|[SkipRecovery] Re-enable CORRECTED Parquet timestamp checks|
|[#15645](https://github.com/NVIDIA/cudf-spark/pull/15645)|Enable Variant extraction for Databricks 17.3|
|[#16034](https://github.com/NVIDIA/cudf-spark/pull/16034)|Fix nested subquery GPU broadcast deadlock|
|[#15998](https://github.com/NVIDIA/cudf-spark/pull/15998)|[SkipRecovery] Re-enable Databricks ROW_NUMBER QA cases [reduced-it]|
|[#16012](https://github.com/NVIDIA/cudf-spark/pull/16012)|Add Spark 4.2.0 NAAJ BuildLeft fallback coverage[reduced-it]|
|[#15927](https://github.com/NVIDIA/cudf-spark/pull/15927)|Fix Delta v1 writer detection for spark 4.0+|
|[#15979](https://github.com/NVIDIA/cudf-spark/pull/15979)|[BUG] Fail closed on incomplete aggregate result mapping|
|[#15714](https://github.com/NVIDIA/cudf-spark/pull/15714)|[BUG] Pre-decode schema estimate is producing underfull batches|
|[#15943](https://github.com/NVIDIA/cudf-spark/pull/15943)|Document PerfIO S3 client configuration [reduced-it]|
|[#16009](https://github.com/NVIDIA/cudf-spark/pull/16009)|Fix broadcast-to-row output partitioning[reduced-it]|
|[#16005](https://github.com/NVIDIA/cudf-spark/pull/16005)|Consolidate Iceberg internal row shims|
|[#16003](https://github.com/NVIDIA/cudf-spark/pull/16003)|Exempt withResource baseline from CI/CD code ownership [skip ci]|
|[#16019](https://github.com/NVIDIA/cudf-spark/pull/16019)|Fix skip-merge buffer handoff during shuffle cleanup  [reduced-it]|
|[#15948](https://github.com/NVIDIA/cudf-spark/pull/15948)|from_protobuf: Add reusable protobuf test data helpers  [reduced-it]|
|[#16011](https://github.com/NVIDIA/cudf-spark/pull/16011)|Fix non-UTC ORC write test assertion|
|[#16015](https://github.com/NVIDIA/cudf-spark/pull/16015)|Move standalone utilities to root-safe modules|
|[#15925](https://github.com/NVIDIA/cudf-spark/pull/15925)|Liquid-clustering boundary sampling|
|[#15942](https://github.com/NVIDIA/cudf-spark/pull/15942)|Support native Delta OPTIMIZE writes on GPU for DBR 14.3 and 17.3|
|[#16010](https://github.com/NVIDIA/cudf-spark/pull/16010)|Limit Iceberg spark.testing override to Spark 3.5 [reduced-it]|
|[#16001](https://github.com/NVIDIA/cudf-spark/pull/16001)|Shorten resource scopes in Iceberg delete processing|
|[#15735](https://github.com/NVIDIA/cudf-spark/pull/15735)|Split RapidsConf declarations for faster incremental compilation|
|[#16014](https://github.com/NVIDIA/cudf-spark/pull/16014)|Publish Databricks helper JARs required by distribution builds [skip ci]|
|[#15984](https://github.com/NVIDIA/cudf-spark/pull/15984)|[DOC] update tested GPUs and driver requirements [skip ci]|
|[#15989](https://github.com/NVIDIA/cudf-spark/pull/15989)|[SkipRecovery] Re-enable special-case join tests|
|[#15994](https://github.com/NVIDIA/cudf-spark/pull/15994)|Guard GPU range-partition boundary sampling against rows-only batches [reduced-it]|
|[#14680](https://github.com/NVIDIA/cudf-spark/pull/14680)|Cache and reuse build-side hash tables during broadcast hash joins|
|[#14846](https://github.com/NVIDIA/cudf-spark/pull/14846)|Use merge and set validity in cast struct to struct|
|[#15986](https://github.com/NVIDIA/cudf-spark/pull/15986)|Fix Spark 5 multi-file reader type visibility [reduced-it]|
|[#15879](https://github.com/NVIDIA/cudf-spark/pull/15879)|Run and report withResource nesting lint with Jython [reduced-it]|
|[#15964](https://github.com/NVIDIA/cudf-spark/pull/15964)|[SkipRecovery] Re-enable mixed-delete tests on Iceberg 1.10.2+ [reduced-it]|
|[#15978](https://github.com/NVIDIA/cudf-spark/pull/15978)|Switch from deprecated inner-join call|
|[#15958](https://github.com/NVIDIA/cudf-spark/pull/15958)|Move runtime helpers to root-safe module|
|[#15954](https://github.com/NVIDIA/cudf-spark/pull/15954)|Fix 0-col case in concatenateBatchesWithRetry + canUsePartialSortAgg fix|
|[#15722](https://github.com/NVIDIA/cudf-spark/pull/15722)|Use cuDF to count the total deleted row count for cuDF based Delta reader for deletion vectors|
|[#15974](https://github.com/NVIDIA/cudf-spark/pull/15974)|Skip Iceberg 1.9.2 REST deletion vector tests [reduced-it]|
|[#15985](https://github.com/NVIDIA/cudf-spark/pull/15985)|Fix root-safe provider test runtime stub [reduced-it]|
|[#15966](https://github.com/NVIDIA/cudf-spark/pull/15966)|Disable Spark testing mode for Iceberg tests [reduced-it]|
|[#15983](https://github.com/NVIDIA/cudf-spark/pull/15983)|Disable protobuf tests by default without explicit jar enablement  [reduced-it]|
|[#15944](https://github.com/NVIDIA/cudf-spark/pull/15944)|Finalize Iceberg root and shim class placement [reduced-it]|
|[#15938](https://github.com/NVIDIA/cudf-spark/pull/15938)|[SkipRecovery][FEA] Support count on ANSI interval columns|
|[#15949](https://github.com/NVIDIA/cudf-spark/pull/15949)|[SkipRecovery] Restore empty partitioned Parquet write tests [reduced-it]|
|[#15899](https://github.com/NVIDIA/cudf-spark/pull/15899)|Refactor regex quantifiers into base and mode [reduced-it]|
|[#15965](https://github.com/NVIDIA/cudf-spark/pull/15965)|[SkipRecovery] Restore randomized regex choice coverage [reduced-it]|
|[#15850](https://github.com/NVIDIA/cudf-spark/pull/15850)|[SkipRecovery] Fix get_json_object runtime path semantics|
|[#15967](https://github.com/NVIDIA/cudf-spark/pull/15967)|Fix Variant Parquet scans on Spark 4.1+|
|[#15957](https://github.com/NVIDIA/cudf-spark/pull/15957)|Support explicit Iceberg audit runtime paths [reduced-it]|
|[#15941](https://github.com/NVIDIA/cudf-spark/pull/15941)|Avoid eager input materialization for GPU range shuffle|
|[#15924](https://github.com/NVIDIA/cudf-spark/pull/15924)|Fix SPJ runtime partition validation [reduced-it]|
|[#15929](https://github.com/NVIDIA/cudf-spark/pull/15929)|[FEA] Consume renamed cudf-spark-jni artifacts|
|[#15960](https://github.com/NVIDIA/cudf-spark/pull/15960)|Budget parallel unit tests from available GPU memory [reduced-it]|
|[#15932](https://github.com/NVIDIA/cudf-spark/pull/15932)|Fix Spark master GpuBatchScanExec compile after replanWithRuntimeFilters API change[reduced-it]|
|[#15936](https://github.com/NVIDIA/cudf-spark/pull/15936)|Fix PCBS binary column decoding [serial-ut]|
|[#15841](https://github.com/NVIDIA/cudf-spark/pull/15841)|Move independent Iceberg helpers to root-safe module [reduced-it]|
|[#15933](https://github.com/NVIDIA/cudf-spark/pull/15933)|Exercise the ORC empty-child STRUCT guard|
|[#15796](https://github.com/NVIDIA/cudf-spark/pull/15796)|Add Delta Lake 4.2 support with basic features|
|[#15644](https://github.com/NVIDIA/cudf-spark/pull/15644)|Enable Variant extraction for Apache Spark 4|
|[#15818](https://github.com/NVIDIA/cudf-spark/pull/15818)|Add AutoOptimizedShuffle regression coverage|
|[#15814](https://github.com/NVIDIA/cudf-spark/pull/15814)|from_protobuf: Re-enable protobuf integration tests on OSS Spark and Databricks  [reduced-it]|
|[#15931](https://github.com/NVIDIA/cudf-spark/pull/15931)|Move host helpers to root-safe columnar module [reduced-it]|
|[#15907](https://github.com/NVIDIA/cudf-spark/pull/15907)|Add row tracking preservation tests for MERGE, UPDATE and DELETE on OSS Delta|
|[#15884](https://github.com/NVIDIA/cudf-spark/pull/15884)|Support NOT MATCHED BY SOURCE in the GPU MERGE command on Databricks 17.3|
|[#15908](https://github.com/NVIDIA/cudf-spark/pull/15908)|Run the Databricks IncrementMetric expressions on the GPU for Databricks 17.3|
|[#15922](https://github.com/NVIDIA/cudf-spark/pull/15922)|Fix mortgage test on EMR with Spark testing enabled|
|[#15918](https://github.com/NVIDIA/cudf-spark/pull/15918)|[SkipRecovery] Narrow ORC negative timestamp xfail|
|[#15835](https://github.com/NVIDIA/cudf-spark/pull/15835)|[AutoSparkUT] Fix GPU missing-file recovery guidance [reduced-it]|
|[#15915](https://github.com/NVIDIA/cudf-spark/pull/15915)|Add Delta column-mapping predicate coverage with deletion vectors|
|[#15917](https://github.com/NVIDIA/cudf-spark/pull/15917)|[BUG] Unshim Spark 5 RapidsShuffleManagerBase for spark-shell[reduced-it]|
|[#15905](https://github.com/NVIDIA/cudf-spark/pull/15905)|Make Iceberg package-private access root-safe|
|[#15833](https://github.com/NVIDIA/cudf-spark/pull/15833)|[DOC] warn against explain ALL in production|
|[#15904](https://github.com/NVIDIA/cudf-spark/pull/15904)|Restore Blackwell integration tests after cuDF scan workaround|
|[#15842](https://github.com/NVIDIA/cudf-spark/pull/15842)|Port SPARK-48949 scan-side partition filter to GpuBatchScanExec [fast-ut][reduced-it]|
|[#15920](https://github.com/NVIDIA/cudf-spark/pull/15920)|Enable Iceberg V3 REST catalog tests [reduced-it]|
|[#15921](https://github.com/NVIDIA/cudf-spark/pull/15921)|[dependency-check]: isolate warmup dependencies to avoid maven central 429 [skip ci]|
|[#15880](https://github.com/NVIDIA/cudf-spark/pull/15880)|Work around Dataproc Py4J weak container references [reduced-it]|
|[#15914](https://github.com/NVIDIA/cudf-spark/pull/15914)|[AutoSparkUT] Spark 3.3 data sources: recover 52 ignored tests|
|[#15912](https://github.com/NVIDIA/cudf-spark/pull/15912)|Fix Spark master GpuGroupPartitionsExec compile after KeyReducer API change[reduced-it]|
|[#15584](https://github.com/NVIDIA/cudf-spark/pull/15584)|[FEA] Add decoded GPU batch bytes metric to GPU scans|
|[#15885](https://github.com/NVIDIA/cudf-spark/pull/15885)|Cover Spark 4.2 Arrow Python UDF columnar input [fast-ut] [reduced-it]|
|[#15852](https://github.com/NVIDIA/cudf-spark/pull/15852)|[SkipRecovery] Re-enable Parquet V2 encoding fixtures [fast-ut]|
|[#15898](https://github.com/NVIDIA/cudf-spark/pull/15898)|[AutoSparkUT] Recover ORC legacy date read coverage [fast-ut]|
|[#15877](https://github.com/NVIDIA/cudf-spark/pull/15877)|Use returned cuDF Parquet footer for Iceberg writes [fast-ut]|
|[#15881](https://github.com/NVIDIA/cudf-spark/pull/15881)|Update dependencies for renamed cudf-spark-private artifacts|
|[#15900](https://github.com/NVIDIA/cudf-spark/pull/15900)|[AutoSparkUT] Fix map_zip_with lambda result nullability [fast-ut]|
|[#15901](https://github.com/NVIDIA/cudf-spark/pull/15901)|Fix Delta CDF tests  on Spark 3.4|
|[#15824](https://github.com/NVIDIA/cudf-spark/pull/15824)|Extract Iceberg schema accessors to root-safe module [reduced-it]|
|[#15851](https://github.com/NVIDIA/cudf-spark/pull/15851)|Enable parallel unit tests by default in premerge [reduced-it] [serial-ut]|
|[#15849](https://github.com/NVIDIA/cudf-spark/pull/15849)|Remove hybrid execution support [fast-ut] [reduced-it]|
|[#15811](https://github.com/NVIDIA/cudf-spark/pull/15811)|[AUDIT][SPARK-54223] Track GPU Arrow Python output metrics[fast-ut][reduced-it]|
|[#15894](https://github.com/NVIDIA/cudf-spark/pull/15894)|[BUG] Mock ParquetTableWriter in CachedBatchWriterSuite [reduced-it]|
|[#15870](https://github.com/NVIDIA/cudf-spark/pull/15870)|Fix nested date scalar normalization|
|[#15883](https://github.com/NVIDIA/cudf-spark/pull/15883)|[DOC] apply rename follow-ups on main [skip ci]|
|[#15825](https://github.com/NVIDIA/cudf-spark/pull/15825)|Support column patterns in LIKE expressions|
|[#15819](https://github.com/NVIDIA/cudf-spark/pull/15819)|[BUG] Preserve input bytes in Spark 4 data source scans [fast-ut]|
|[#15854](https://github.com/NVIDIA/cudf-spark/pull/15854)|Remove dedicated Parquet test scheduling [fast-ut] [reduced-it]|
|[#15478](https://github.com/NVIDIA/cudf-spark/pull/15478)|[BUG] Fix bounded reluctant regex quantifiers [reduced-it]  [fast-ut]|
|[#15629](https://github.com/NVIDIA/cudf-spark/pull/15629)|[BUG] Release bytes-in-flight quota on compression task failure or cancellation|
|[#15790](https://github.com/NVIDIA/cudf-spark/pull/15790)|Support Delta CDF read|
|[#15844](https://github.com/NVIDIA/cudf-spark/pull/15844)|Fix bridge lambda reference test across Spark versions[fast-ut][reduced-it]|
|[#15767](https://github.com/NVIDIA/cudf-spark/pull/15767)|[DOC] Cherry-pick v26.08.1 download update to main [skip ci]|
|[#15845](https://github.com/NVIDIA/cudf-spark/pull/15845)|Fix ConsoleOutput visibility in standalone integration test builds [fast-ut] [reduced-it]|
|[#15848](https://github.com/NVIDIA/cudf-spark/pull/15848)|Replace deprecated cuDF retention mask calls and skip Blackwell row-conversion failures [fast-ut]|
|[#15729](https://github.com/NVIDIA/cudf-spark/pull/15729)|Install Git in the Rocky Linux integration test image|
|[#15836](https://github.com/NVIDIA/cudf-spark/pull/15836)|Speed up Parquet write UT for the sorted partitioned write case [fast-ut] [reduced-it]|
|[#15837](https://github.com/NVIDIA/cudf-spark/pull/15837)|Speed up Parquet write UT for cases write with max records per file [fast-ut]  [reduced-it]|
|[#15579](https://github.com/NVIDIA/cudf-spark/pull/15579)|Support Iceberg v3 row lineage metadata reads [fast-ut] [reduced-it]|
|[#15522](https://github.com/NVIDIA/cudf-spark/pull/15522)|Reduce redundant ORC premerge cases [fast-ut] [reduced-it]|
|[#15810](https://github.com/NVIDIA/cudf-spark/pull/15810)|Reuse sorted GroupPartitionsExec input in GPU external merge [fast-ut][reduced-it]|
|[#15822](https://github.com/NVIDIA/cudf-spark/pull/15822)|Move Iceberg helpers to root-safe module [fast-ut][reduced-it]|
|[#15799](https://github.com/NVIDIA/cudf-spark/pull/15799)|[DOC] Document pre-merge CI title tags [skip ci]|
|[#15834](https://github.com/NVIDIA/cudf-spark/pull/15834)|Fix ClassInitializationSuite JaCoCo deadlock [fast-ut] [reduced-it]|
|[#15829](https://github.com/NVIDIA/cudf-spark/pull/15829)|Move Iceberg write access bridge to root-safe module [fast-ut][reduced-it]|
|[#15479](https://github.com/NVIDIA/cudf-spark/pull/15479)|[fast-ut] [reduced-it] [SkipRecovery] Restore Delta liquid-clustering RTAS coverage|
|[#15781](https://github.com/NVIDIA/cudf-spark/pull/15781)|[fast-ut] [reduced-it] Add ANSI interval expression type coverage|
|[#15813](https://github.com/NVIDIA/cudf-spark/pull/15813)|Work around Spark signed-zero percentile bug in exact percentile tests|
|[#15785](https://github.com/NVIDIA/cudf-spark/pull/15785)|[fast-ut] [reduced-it] Add collection expression corner-case coverage|
|[#15802](https://github.com/NVIDIA/cudf-spark/pull/15802)|[AutoSparkUT] Fix legacy Hadoop LZ4 Parquet reads|
|[#15762](https://github.com/NVIDIA/cudf-spark/pull/15762)|Move Iceberg common helpers to root-safe module [fast-ut][reduced-it]|
|[#15780](https://github.com/NVIDIA/cudf-spark/pull/15780)|Add withResource nesting lint and shorten window resource lifetimes|
|[#15803](https://github.com/NVIDIA/cudf-spark/pull/15803)|[BUG] Fix input bytes accounting for GPU file scans [fast-ut]|
|[#15797](https://github.com/NVIDIA/cudf-spark/pull/15797)|Add unit tests for the dynamic GPU task concurrency estimator [fast-ut] [reduced-it]|
|[#15643](https://github.com/NVIDIA/cudf-spark/pull/15643)|Add GPU Variant extraction implementation|
|[#14320](https://github.com/NVIDIA/cudf-spark/pull/14320)|Add in support for array_compact with tests|
|[#15761](https://github.com/NVIDIA/cudf-spark/pull/15761)|Move columnar base helpers to columnar module [fast-ut]|
|[#15779](https://github.com/NVIDIA/cudf-spark/pull/15779)|Fail on conflicting duplicate aggregator classes|
|[#15800](https://github.com/NVIDIA/cudf-spark/pull/15800)|[DOC] Document GPU expression registration [skip ci]|
|[#15760](https://github.com/NVIDIA/cudf-spark/pull/15760)|Move Hadoop file I/O helpers to fileio module|
|[#15637](https://github.com/NVIDIA/cudf-spark/pull/15637)|fix: inconsistent indentation (11 spaces) on writer.option line|
|[#15713](https://github.com/NVIDIA/cudf-spark/pull/15713)|Include spjParams in GpuBatchScanExec.hashCode|
|[#15788](https://github.com/NVIDIA/cudf-spark/pull/15788)|Update Iceberg S3 input byte metrics|
|[#15638](https://github.com/NVIDIA/cudf-spark/pull/15638)|fix: stray string literal after statements is dead code, not a docstring|
|[#15639](https://github.com/NVIDIA/cudf-spark/pull/15639)|Remove unused data_type locals in test_and and test_or|
|[#15128](https://github.com/NVIDIA/cudf-spark/pull/15128)|Reduce noisy RAPIDS test output|
|[#15704](https://github.com/NVIDIA/cudf-spark/pull/15704)|Support sorted-merge GroupPartitionsExec on GPU [fast-ut][reduced-it]|
|[#15801](https://github.com/NVIDIA/cudf-spark/pull/15801)|Fix Spark master VariantType shim build[fast-ut][reduced-it]|
|[#15699](https://github.com/NVIDIA/cudf-spark/pull/15699)|[BUG] Preserve cached partition counts under AQE|
|[#15745](https://github.com/NVIDIA/cudf-spark/pull/15745)|Fix Iceberg scan planning from background threads|
|[#15726](https://github.com/NVIDIA/cudf-spark/pull/15726)|[SkipRecovery] Restore random-seed coverage for date add/sub overflow tests [fast-ut] [reduced-it]|
|[#15763](https://github.com/NVIDIA/cudf-spark/pull/15763)|[AutoSparkUT] Preserve CHAR/VARCHAR metadata for GPU CTAS|
|[#15727](https://github.com/NVIDIA/cudf-spark/pull/15727)|[DOC] Require AI agents to follow repository policies [skip ci]|
|[#15773](https://github.com/NVIDIA/cudf-spark/pull/15773)|[BUG] Fall back to CPU for case-insensitive \p{Lower} / \p{Upper} predefined classes [fast-ut][reduced-it]|
|[#15758](https://github.com/NVIDIA/cudf-spark/pull/15758)|Fix GPU aggregate produced attributes [reduced-it][fast-ut]|
|[#15743](https://github.com/NVIDIA/cudf-spark/pull/15743)|Fix typed aggregate partial result buffer types|
|[#15789](https://github.com/NVIDIA/cudf-spark/pull/15789)|Fix pre-1000 DateGen lead lag defaults|
|[#15734](https://github.com/NVIDIA/cudf-spark/pull/15734)|Split GpuOverrides registries for faster incremental compilation|
|[#15774](https://github.com/NVIDIA/cudf-spark/pull/15774)|Fix flaky ClassInitializationSuite|
|[#15751](https://github.com/NVIDIA/cudf-spark/pull/15751)|Preserve per-write Parquet option precedence [reduced-it][fast-ut]|
|[#15765](https://github.com/NVIDIA/cudf-spark/pull/15765)|[fast-ut] [reduced-it] Add missing numeric expression type coverage|
|[#15633](https://github.com/NVIDIA/cudf-spark/pull/15633)|Support Iceberg v3 deletion vectors on GPU|
|[#15771](https://github.com/NVIDIA/cudf-spark/pull/15771)|[BUG] Copy root-safe module artifacts into nightly Maven repo [skip ci]|
|[#15746](https://github.com/NVIDIA/cudf-spark/pull/15746)|Upgrade scala-maven-plugin to 4.9.10 without build regressions|
|[#15736](https://github.com/NVIDIA/cudf-spark/pull/15736)|Fix wrong results in SPJ with reduced partition transforms|
|[#15711](https://github.com/NVIDIA/cudf-spark/pull/15711)|Fix CPU bridge binding of captured lambda attributes|
|[#15750](https://github.com/NVIDIA/cudf-spark/pull/15750)|[AutoSparkUT] Recover filtered and pruned scan coverage [fast-ut] [reduced-it]|
|[#15739](https://github.com/NVIDIA/cudf-spark/pull/15739)|Move FlatBuffers format classes to helper module|
|[#15651](https://github.com/NVIDIA/cudf-spark/pull/15651)|Handle EXCEPTION time parser policy disagreement  [fast-ut] [reduced-it]|
|[#15710](https://github.com/NVIDIA/cudf-spark/pull/15710)|[FEA] Support dynamic expressions in IN [fast-ut]|
|[#15718](https://github.com/NVIDIA/cudf-spark/pull/15718)|Enable pre-epoch ORC timestamp tests [fast-ut] [reduced-it]|
|[#15740](https://github.com/NVIDIA/cudf-spark/pull/15740)|Fix class-initialization deadlock between GpuOverrides and SparkShimImpl|
|[#15064](https://github.com/NVIDIA/cudf-spark/pull/15064)|Fix skip-merge shuffle handle lifetime|
|[#15732](https://github.com/NVIDIA/cudf-spark/pull/15732)|Optimize dist packaging hot paths|
|[#15733](https://github.com/NVIDIA/cudf-spark/pull/15733)|Reuse unpacked native dependencies in dist builds|
|[#15731](https://github.com/NVIDIA/cudf-spark/pull/15731)|Avoid redundant Shimplify work in Maven builds|
|[#15748](https://github.com/NVIDIA/cudf-spark/pull/15748)|Warm up transitive dependencies for dependency checks [skip ci]|
|[#15737](https://github.com/NVIDIA/cudf-spark/pull/15737)|Xfail Delta REORG tests for Delta 4.0.1 and 4.1.0|
|[#15109](https://github.com/NVIDIA/cudf-spark/pull/15109)|Add regression test for assert_equal row-count mismatch|
|[#15519](https://github.com/NVIDIA/cudf-spark/pull/15519)|Add SQL plugin helper module wiring|
|[#13314](https://github.com/NVIDIA/cudf-spark/pull/13314)|Support write executors for noop format DataFrame writes|
|[#15696](https://github.com/NVIDIA/cudf-spark/pull/15696)|Avoid O(n^2) array copies in string translate|
|[#15642](https://github.com/NVIDIA/cudf-spark/pull/15642)|Add Spark Variant type infrastructure|
|[#15720](https://github.com/NVIDIA/cudf-spark/pull/15720)|Fix Delta Lake REORG test failures on Spark 3.5.9 and 4.0.4|
|[#15709](https://github.com/NVIDIA/cudf-spark/pull/15709)|Avoid oversized Hadoop vectored-read buffer allocations|
|[#15697](https://github.com/NVIDIA/cudf-spark/pull/15697)|fix: remove dead null branch in BasePad pad string construction|
|[#15698](https://github.com/NVIDIA/cudf-spark/pull/15698)|fix: remove redundant cast in ContainsAny AST fold|
|[#15712](https://github.com/NVIDIA/cudf-spark/pull/15712)|[DOC] Clarify PR submission and draft PR guidelines [skip ci]|
|[#15189](https://github.com/NVIDIA/cudf-spark/pull/15189)|[SkipRecovery] Preserve NaN in fastparquet reference reads [fast-ut]|
|[#15517](https://github.com/NVIDIA/cudf-spark/pull/15517)|Add Spark master shim support[reduced-it][fast-ut]|
|[#15703](https://github.com/NVIDIA/cudf-spark/pull/15703)|[fast-ut] [reduced-it] Remove dead regex line-anchor backref state|
|[#15506](https://github.com/NVIDIA/cudf-spark/pull/15506)|[AutoSparkUT] Fall back for unsupported GPU ORC encoding options|
|[#15708](https://github.com/NVIDIA/cudf-spark/pull/15708)|[fast-ut] [reduced-it] [SkipRecovery] Narrow JSON array overflow xfails|
|[#15500](https://github.com/NVIDIA/cudf-spark/pull/15500)|Delta Lake REORG TABLE APPLY (PURGE) Support|
|[#15706](https://github.com/NVIDIA/cudf-spark/pull/15706)|Update default pinned pool init threads to 'all'|
|[#15682](https://github.com/NVIDIA/cudf-spark/pull/15682)|Remove inert InMemoryTableScanExec allowances in cache_test.py|
|[#15693](https://github.com/NVIDIA/cudf-spark/pull/15693)|[fast-ut] [reduced-it] Xfail Iceberg V3 COW DELETE on Spark 3.5|
|[#15496](https://github.com/NVIDIA/cudf-spark/pull/15496)|Fix legacy ORC date rebasing|
|[#14806](https://github.com/NVIDIA/cudf-spark/pull/14806)|[BUILD] Avoid scala213 doc generation overwriting shared outputs[reduced-it][fast-ut]|
|[#15603](https://github.com/NVIDIA/cudf-spark/pull/15603)|Fix historical ORC integer timestamp conversion [fast-ut] [reduced-it]|
|[#15689](https://github.com/NVIDIA/cudf-spark/pull/15689)|[BUG] Correct partial-clustering DISTINCT plan assertion|
|[#15692](https://github.com/NVIDIA/cudf-spark/pull/15692)|[BUG] Restrict Delta provider test to Spark 4.1.1|
|[#15585](https://github.com/NVIDIA/cudf-spark/pull/15585)|Add performance test rule for AI review [skip ci]|
|[#15679](https://github.com/NVIDIA/cudf-spark/pull/15679)|Fix NVSkills workflow permissions [skip ci]|
|[#15484](https://github.com/NVIDIA/cudf-spark/pull/15484)|Support case-insensitive inline / scoped flags (?i) / (?i:…) in regex patterns [fast-ut][reduced-it]|
|[#15674](https://github.com/NVIDIA/cudf-spark/pull/15674)|Run Roadmap automation when pull requests merge [skip ci]|
|[#15571](https://github.com/NVIDIA/cudf-spark/pull/15571)|[fast-ut] [reduced-it] [SkipRecovery] Recover JSON datetime option tests|
|[#15615](https://github.com/NVIDIA/cudf-spark/pull/15615)|[AutoSparkUT] Migrate final four Spark 3.3 SQL suites|
|[#15617](https://github.com/NVIDIA/cudf-spark/pull/15617)|[fast-ut] [reduced-it] Add ArrayAggregate and ArraySort corner cases|
|[#15622](https://github.com/NVIDIA/cudf-spark/pull/15622)|[fast-ut] [reduced-it] Add AnsiCast corner cases|
|[#15626](https://github.com/NVIDIA/cudf-spark/pull/15626)|[fast-ut] [SkipRecovery] Re-enable JSON float and double recovery cases|
|[#15660](https://github.com/NVIDIA/cudf-spark/pull/15660)|Classify shuffle-only changelog issues as features [skip ci]|
|[#15569](https://github.com/NVIDIA/cudf-spark/pull/15569)|[AutoSparkUT] Migrate ten Spark 3.3 SQL suites [fast-ut] [reduced-it]|
|[#15658](https://github.com/NVIDIA/cudf-spark/pull/15658)|Skip Iceberg V3 tests for REST catalogs [fast-ut] [reduced-it]|
|[#15636](https://github.com/NVIDIA/cudf-spark/pull/15636)|Fix non-UTC from_json ANSI test allowlist [fast-ut] [reduced-it]|
|[#15649](https://github.com/NVIDIA/cudf-spark/pull/15649)|Update premerge log guardwords [skip ci]|
|[#15635](https://github.com/NVIDIA/cudf-spark/pull/15635)|Guard collated PivotFirst against GPU execution|
|[#15648](https://github.com/NVIDIA/cudf-spark/pull/15648)|[DOC] Fix RAPIDS installation link to pass premerge check [skip ci]|
|[#15554](https://github.com/NVIDIA/cudf-spark/pull/15554)|[AutoSparkUT] Migrate ten Spark 3.3 SQL suites [fast-ut] [reduced-it]|
|[#15590](https://github.com/NVIDIA/cudf-spark/pull/15590)|[BUG] Limit Delta Lake 4.1.0 support to compatible Spark versions|
|[#15619](https://github.com/NVIDIA/cudf-spark/pull/15619)|[fast-ut] [reduced-it] Add BloomFilterMightContain corner cases|
|[#15546](https://github.com/NVIDIA/cudf-spark/pull/15546)|Normalize float/double inside GpuCollectSet for Spark 4.2|
|[#15610](https://github.com/NVIDIA/cudf-spark/pull/15610)|Fix pre-merge auto test-selection for databricks tests [skip ci]|
|[#14773](https://github.com/NVIDIA/cudf-spark/pull/14773)|[AutoSparkUT] RapidsJsonFunctionsSuite: cover SPARK-33134 root structs|
|[#15604](https://github.com/NVIDIA/cudf-spark/pull/15604)|Support GroupPartitionsExec on GPU [fast-ut][reduced-it]|
|[#15628](https://github.com/NVIDIA/cudf-spark/pull/15628)|Upgrade UCX to 1.22.0|
|[#15356](https://github.com/NVIDIA/cudf-spark/pull/15356)|Chunk large native libraries for parallel extraction|
|[#15492](https://github.com/NVIDIA/cudf-spark/pull/15492)|Fix ORC numeric-only field name parsing|
|[#15498](https://github.com/NVIDIA/cudf-spark/pull/15498)|[fast-ut] [reduced-it] [BUG] Handle oversized regex quantifier integers|
|[#15505](https://github.com/NVIDIA/cudf-spark/pull/15505)|[AutoSparkUT] Add Spark version metadata to GPU ORC files [fast-ut][reduced-it]|
|[#15570](https://github.com/NVIDIA/cudf-spark/pull/15570)|[fast-ut] [reduced-it] [TEST] Add regex range-start regression coverage|
|[#15456](https://github.com/NVIDIA/cudf-spark/pull/15456)|[AutoSparkUT] Migrate ten Spark SQL suites [fast-ut] [reduced-it]|
|[#15565](https://github.com/NVIDIA/cudf-spark/pull/15565)|Fall back to CPU for Iceberg v3 tables by default|
|[#15520](https://github.com/NVIDIA/cudf-spark/pull/15520)|Reduce redundant JSON premerge cases [fast-ut] [reduced-it]|
|[#15407](https://github.com/NVIDIA/cudf-spark/pull/15407)|Pre-touch pages concurrently during pinned memory pool initialization|
|[#15374](https://github.com/NVIDIA/cudf-spark/pull/15374)|Support `NullType` in `InMemoryTableScanExec`|
|[#15324](https://github.com/NVIDIA/cudf-spark/pull/15324)|Perfio Orc Support|
|[#15607](https://github.com/NVIDIA/cudf-spark/pull/15607)|Fix auto merge conflict 15606 [skip ci]|
|[#15593](https://github.com/NVIDIA/cudf-spark/pull/15593)|Preserve AQE coalesced hash partition boundaries|
|[#15578](https://github.com/NVIDIA/cudf-spark/pull/15578)|[BUG] Fix reverse for truncated trailing UTF-8|
|[#15513](https://github.com/NVIDIA/cudf-spark/pull/15513)|Clarify expected parallel test failures [fast-ut] [reduced-it]|
|[#15515](https://github.com/NVIDIA/cudf-spark/pull/15515)|[AutoSparkUT] Migrate ten Spark SQL suites [fast-ut] [reduced-it]|
|[#15477](https://github.com/NVIDIA/cudf-spark/pull/15477)|[fast-ut] [reduced-it] [SkipRecovery] Restore Delta deletion vector write coverage|
|[#15490](https://github.com/NVIDIA/cudf-spark/pull/15490)|[fast-ut] [SkipRecovery] Narrow CSV timestamp inference exemptions|
|[#15417](https://github.com/NVIDIA/cudf-spark/pull/15417)|[FEA] Add GPU support for NTILE|
|[#15321](https://github.com/NVIDIA/cudf-spark/pull/15321)|[FEA] Support Delta Lake 4.1 MERGE NOT MATCHED BY SOURCE on GPU|
|[#15025](https://github.com/NVIDIA/cudf-spark/pull/15025)|Add common unshim packaging tooling|
|[#15493](https://github.com/NVIDIA/cudf-spark/pull/15493)|Separate JSON floating-point and boolean test patterns [fast-ut]|
|[#15494](https://github.com/NVIDIA/cudf-spark/pull/15494)|[fast-ut] [reduced-it] [SkipRecovery] Re-enable JSON partition-pruning tests|
|[#15466](https://github.com/NVIDIA/cudf-spark/pull/15466)|[AutoSparkUT] Migrate ten Spark SQL suites [fast-ut] [reduced-it]|
|[#15480](https://github.com/NVIDIA/cudf-spark/pull/15480)|[fast-ut] [reduced-it] [SkipRecovery] Restore Delta REORG coverage on Spark 4.1.1+|
|[#15377](https://github.com/NVIDIA/cudf-spark/pull/15377)|[FEA] Enable per-expression legacy AST projection  [fast-ut]|
|[#15425](https://github.com/NVIDIA/cudf-spark/pull/15425)|Migrate to ColumnVector mergeAndSetValidity API for substring|
|[#15488](https://github.com/NVIDIA/cudf-spark/pull/15488)|Isolate cached serializers between SQL test suites [fast-ut] [reduced-it]|
|[#15453](https://github.com/NVIDIA/cudf-spark/pull/15453)|[fast-ut] [reduced-it] [SkipRecovery] Restore randomized window aggregation coverage|
|[#15433](https://github.com/NVIDIA/cudf-spark/pull/15433)|[AutoSparkUT] Migrate five Spark SQL suites [fast-ut] [reduced-it]|
|[#15460](https://github.com/NVIDIA/cudf-spark/pull/15460)|[fast-ut] [reduced-it] [SkipRecovery] Preserve Delta DELETE file statistics|
|[#15458](https://github.com/NVIDIA/cudf-spark/pull/15458)|[fast-ut] [reduced-it] [SkipRecovery] Restore float struct join coverage|
|[#15459](https://github.com/NVIDIA/cudf-spark/pull/15459)|Record release/26.08 merge ancestry [skip ci]|
|[#15457](https://github.com/NVIDIA/cudf-spark/pull/15457)|[FEA] [fast-ut] [reduced-it] Remove unreachable cost branch from RapidsMeta.getIndicatorChar|
|[#15393](https://github.com/NVIDIA/cudf-spark/pull/15393)|[SKILLS] Upgrade plugin version in skills to 26.06 |
|[#15434](https://github.com/NVIDIA/cudf-spark/pull/15434)|Merge latest release/26.08 into main [skip ci]|
|[#15448](https://github.com/NVIDIA/cudf-spark/pull/15448)|[AutoSparkUT] Migrate four Spark SQL suites [fast-ut] [reduced-it]|
|[#15423](https://github.com/NVIDIA/cudf-spark/pull/15423)|Merge release/26.08 into main|
|[#15075](https://github.com/NVIDIA/cudf-spark/pull/15075)|Remove inaccessible and unused AccessibleArrowColumnVector|
|[#15130](https://github.com/NVIDIA/cudf-spark/pull/15130)|GCS PerfIO Auto-Enable|
|[#15273](https://github.com/NVIDIA/cudf-spark/pull/15273)|[SkipRecovery] Restore decimal cast data generation|
|[#15269](https://github.com/NVIDIA/cudf-spark/pull/15269)|[SkipRecovery] Re-enable CSV null parsing test|
|[#15294](https://github.com/NVIDIA/cudf-spark/pull/15294)|Add opt-in parallel unit test runner to speedup premerge [fast-ut] [reduced-it]|
|[#15399](https://github.com/NVIDIA/cudf-spark/pull/15399)|Update dependency version JNI, private, hybrid to 26.10.0-SNAPSHOT|
|[#15371](https://github.com/NVIDIA/cudf-spark/pull/15371)|Reduce premerge integration test combinations [reduced-it]|
|[#15387](https://github.com/NVIDIA/cudf-spark/pull/15387)|Bump up version to 26.10|

## Older Releases
Changelog of older releases can be found at [docs/archives](/docs/archives)
