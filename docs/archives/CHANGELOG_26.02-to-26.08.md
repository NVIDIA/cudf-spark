# Change log
Generated on 2026-12-09
## Release 26.08

### Features
|||
|:---|:---|
|[#15263](https://github.com/NVIDIA/cudf-spark/issues/15263)|[FEA] Delta Lake DB-17.3: Enable GPU data-file writes for managed CTAS/RTAS|
|[#10159](https://github.com/NVIDIA/cudf-spark/issues/10159)|[FEA] provide configuration to automatically set spark.shuffle.manager|
|[#15272](https://github.com/NVIDIA/cudf-spark/issues/15272)|[FEA] Add support for Apache Spark 3.5.9|
|[#15168](https://github.com/NVIDIA/cudf-spark/issues/15168)|[FEA] Remove shim for Databricks 13.3|
|[#15270](https://github.com/NVIDIA/cudf-spark/issues/15270)|[FEA] Add support for Apache Spark 4.0.4|
|[#15271](https://github.com/NVIDIA/cudf-spark/issues/15271)|[FEA] Add support for Apache Spark 4.1.3|
|[#14599](https://github.com/NVIDIA/cudf-spark/issues/14599)|[FEA] Delta Lake DB-17.3: Enable GPU OPTIMIZE + auto-compaction|
|[#14624](https://github.com/NVIDIA/cudf-spark/issues/14624)|[FEA] Add support for Apache Spark 4.2.0|
|[#14960](https://github.com/NVIDIA/cudf-spark/issues/14960)|[FEA] Support multiple order-by columns for RANGE window functions|
|[#14853](https://github.com/NVIDIA/cudf-spark/issues/14853)|[FEA] Add support for Apache Iceberg 1.11|
|[#13649](https://github.com/NVIDIA/cudf-spark/issues/13649)|[FEA] BinaryType support for HostColumnarToGpu|
|[#15065](https://github.com/NVIDIA/cudf-spark/issues/15065)|[FEA] Add support for Apache Spark 4.0.3|
|[#14832](https://github.com/NVIDIA/cudf-spark/issues/14832)|[FEA] Add support for Spark 4.1.2|

### Performance
|||
|:---|:---|
|[#14868](https://github.com/NVIDIA/cudf-spark/issues/14868)|[FEA][Follow-up] Emit multiple batches from GpuProjectExec split-retry instead of concatenating|

### Bugs Fixed
|||
|:---|:---|
|[#15449](https://github.com/NVIDIA/cudf-spark/issues/15449)|[BUG] ORC timestamp reads produce incorrect results in non-UTC DST timezones|
|[#15499](https://github.com/NVIDIA/cudf-spark/issues/15499)|[BUG] RapidsShuffleThreadedWriterSuite leaks host buffers in Spark 340 focused run|
|[#14731](https://github.com/NVIDIA/cudf-spark/issues/14731)|[AUDIT 4.2] [SPARK-54830][CORE] Enable checksum based indeterminate shuffle retry by default|
|[#15394](https://github.com/NVIDIA/cudf-spark/issues/15394)|[BUG] Spark 4 Delta RTAS fails on GPU because staged table lacks TRUNCATE support|
|[#14741](https://github.com/NVIDIA/cudf-spark/issues/14741)|[BUG] regexp_replace does not validate replacement backref ranges; out-of-range `$N` silently substitutes empty where Spark CPU throws|
|[#15390](https://github.com/NVIDIA/cudf-spark/issues/15390)|[BUG] Spark 3.5.9 package build cannot resolve CreateNamedStructShims|
|[#15234](https://github.com/NVIDIA/cudf-spark/issues/15234)|[BUG] Delta merge into write falls back from GPU due to unsupported CheckOverflowInTableWrite on Databricks 17.3|
|[#15317](https://github.com/NVIDIA/cudf-spark/issues/15317)|[AI-AUDIT] Harden GPU ORC Reader close under interrupt like SPARK-57958|
|[#15318](https://github.com/NVIDIA/cudf-spark/issues/15318)|[AI-AUDIT] Mirror SPARK-56045 Parquet UNKNOWN annotation config in GPU schema clipping|
|[#15293](https://github.com/NVIDIA/cudf-spark/issues/15293)|[BUG] string split anchor fuzz test fails with cuDF Glushkov fast path|
|[#14744](https://github.com/NVIDIA/cudf-spark/issues/14744)|[BUG] Transpiler truncates supplementary codepoints (`\\x{1F600}` becomes U+F600); silent wrong matches for non-BMP characters|
|[#15004](https://github.com/NVIDIA/cudf-spark/issues/15004)|[BUG] GPU Parquet writing has a different statistics of the row group when a column has NaN value|
|[#15316](https://github.com/NVIDIA/cudf-spark/issues/15316)|[AI-AUDIT] Mirror SPARK-57736 null-safe field names in GpuCreateNamedStruct.dataType|
|[#14484](https://github.com/NVIDIA/cudf-spark/issues/14484)|[AI-AUDIT] Update GPU Python runners for runnerConf protocol change (SPARK-54615)|
|[#15325](https://github.com/NVIDIA/cudf-spark/issues/15325)|[BUG] Multithreaded shuffle merge fails with IndexOutOfBounds for partial files >2g|
|[#15226](https://github.com/NVIDIA/cudf-spark/issues/15226)|[BUG] Spark 4 AQE planning can construct GPU scans with a null SparkSession|
|[#15256](https://github.com/NVIDIA/cudf-spark/issues/15256)|[BUG] test_parquet_interleaved_file_splits_partition_value_alignment fails with OSError: HDFS connection failed (CLASSPATH not set)|
|[#15274](https://github.com/NVIDIA/cudf-spark/issues/15274)|[BUG] Iceberg REST catalog IT (Spark 3.5.0): 38 write tests fail because Parquet codec 'gzip' is not supported by GPU writer|
|[#15287](https://github.com/NVIDIA/cudf-spark/issues/15287)|[BUG] test_regexp_replace_trailing_backslash_throws tests failing on premerge-CI on Databricks|
|[#15122](https://github.com/NVIDIA/cudf-spark/issues/15122)|[non-BMP regex patterns] - GPU Execution Issue|
|[#15275](https://github.com/NVIDIA/cudf-spark/issues/15275)|[BUG] CsvScanForIntervalSuite: castStringToDTInterval tests fail (sign inversion & null mismatch) across all Spark shims|
|[#13723](https://github.com/NVIDIA/cudf-spark/issues/13723)|[BUG] cuda illegal memory access error while reading parquet files|
|[#15266](https://github.com/NVIDIA/cudf-spark/issues/15266)|[Bug] `GpuRowToColumnarExec` omits terminal LIST offset, causing spill to corrupt batch|
|[#15244](https://github.com/NVIDIA/cudf-spark/issues/15244)|[BUG] Changelog generator excludes PRs when commit messages contain bot co-author trailers|
|[#14742](https://github.com/NVIDIA/cudf-spark/issues/14742)|[BUG] Replacement-string parser diverges from Java spec in five places: `\\N` as backref, trailing `\\`, bare `$X`, and malformed `${...}`|
|[#14747](https://github.com/NVIDIA/cudf-spark/issues/14747)|[BUG] GpuRegExpUtils.getChoicesFromRegex flattens mixed sequences; `foo(cat|dog)` is treated as the character set `{f,o,cat,dog}` and replaced character-wise|
|[#15203](https://github.com/NVIDIA/cudf-spark/issues/15203)|[BUG] test_delta_dv_cpu_bridge_filter_after_native_scan fails: 'Part of the plan is not columnar class FilterExec'|
|[#14737](https://github.com/NVIDIA/cudf-spark/issues/14737)|[BUG] updateGroupsForExtract misses arms for RegexChoice and non-capturing RegexGroup; regexp_extract on `(a)|(b)` returns the wrong group|
|[#15231](https://github.com/NVIDIA/cudf-spark/issues/15231)|[BUG] 3 test_from_json_allow_unquoted_control_chars* integration tests failed in pre merge|
|[#15144](https://github.com/NVIDIA/cudf-spark/issues/15144)|[regex] RegexParser.countCaptureGroups omits RegexChoice — capture-group undercount|
|[#14735](https://github.com/NVIDIA/cudf-spark/issues/14735)|[BUG] CudfRegexTranspiler.countCaptureGroups misses arms for `RegexChoice` and `RegexRepetition`; replacement-string semantics wrong for very common patterns|
|[#14745](https://github.com/NVIDIA/cudf-spark/issues/14745)|[BUG] CudfRegexTranspiler.rewrite does not recurse into RegexCharacterRange endpoints; non-BMP / non-ASCII range endpoints get the wrong match|
|[#15205](https://github.com/NVIDIA/cudf-spark/issues/15205)|[BUG] Nightly Scala 2.13 IT: test_collate_expr_fallback failed on Spark 4.x (ProjectExec not columnar)|
|[#14739](https://github.com/NVIDIA/cudf-spark/issues/14739)|[BUG] RegexParser.parseHexDigit greedily consumes more than 2 hex digits for non-braced `\\xNN`; valid patterns rejected|
|[#10350](https://github.com/NVIDIA/cudf-spark/issues/10350)|[BUG] Plugin shutdown should catch exceptions from subcomponent shutdown|
|[#14748](https://github.com/NVIDIA/cudf-spark/issues/14748)|[BUG] transpileToSplittableString treats top-level `\\b` as literal backspace U+0008 instead of word boundary; `regexp_replace(..., '\\b', ...)` and `split(..., '\\b')` produce wrong results|
|[#15006](https://github.com/NVIDIA/cudf-spark/issues/15006)|Drop the (\r\n)?$ regex line-anchor workaround in RegexParser once cuDF #22763 (CRLF EOL) lands|
|[#15118](https://github.com/NVIDIA/cudf-spark/issues/15118)|[BUG] to_json on GPU emits unquoted NaN for float/double values|
|[#15093](https://github.com/NVIDIA/cudf-spark/issues/15093)|[BUG] Delta Lake integration tests fail with NoClassDefFoundError: Could not initialize class DelegatingLogStore$ (Spark 3.3.0 / Ubuntu 24.04)|
|[#15098](https://github.com/NVIDIA/cudf-spark/issues/15098)|[BUG] Iceberg REST catalog integration tests fail: java.lang.IllegalArgumentException: 'Part of the plan is not columnar' for V2 write execs|
|[#15005](https://github.com/NVIDIA/cudf-spark/issues/15005)|[BUG] NDS hang: all task slots on some executors blocked until SparkContext timeout|
|[#14967](https://github.com/NVIDIA/cudf-spark/issues/14967)|[BUG] Int truncation: GpuPartitioning serialized buffer position/length .toInt (#14471)|
|[#14926](https://github.com/NVIDIA/cudf-spark/issues/14926)|[BUG] regexp_replace: user $N backrefs not remapped after the synthetic $ line-anchor group ((a$|b)(c), T$|(E) produce wrong output)|
|[#15020](https://github.com/NVIDIA/cudf-spark/issues/15020)|[BUG] The script build/make-scala-version-build-files.sh fails while regenerating scala2.13/*.pom.xml files|
|[#15062](https://github.com/NVIDIA/cudf-spark/issues/15062)|[BUG] Main branch build fails: GpuJsonToStructs.scala compile error - JSONUtils.FromJSONResult vs ColumnVector type mismatch|
|[#14996](https://github.com/NVIDIA/cudf-spark/issues/14996)|RTCX failure loading nvJitLink/nvrtc in AST CompiledExpression tests across multiple Spark shims|
|[#14574](https://github.com/NVIDIA/cudf-spark/issues/14574)|[BUG] PERFILE reader skips deletion vector filtering for zero-column scans|
|[#14972](https://github.com/NVIDIA/cudf-spark/issues/14972)|[BUG] Spark SQL UI / History Server shows pre-AQE CPU plan for GPU plans (AQE final plan not reflected); GPU V2 write child operators missing|
|[#14905](https://github.com/NVIDIA/cudf-spark/issues/14905)|[Iceberg][BUG] GPU Iceberg Parquet writer uses spark.sql.parquet.compression.codec; CPU Iceberg does not|
|[#14582](https://github.com/NVIDIA/cudf-spark/issues/14582)|[BUG] Databricks nightly CI: test_buckets OOM failure (CPU) on DB 17.3|
|[#14743](https://github.com/NVIDIA/cudf-spark/issues/14743)|[BUG] GpuRegExpUtils.backrefConversion consumes too many digits; `regexp_replace` mishandles `$N` followed by literal digits|

### PRs
|||
|:---|:---|
|[#15752](https://github.com/NVIDIA/cudf-spark/pull/15752)|Fix class-initialization deadlock between GpuOverrides and SparkShimImpl (26.08)|
|[#15754](https://github.com/NVIDIA/cudf-spark/pull/15754)|[DOC] Update download links for v26.08.1 [skip ci]|
|[#15678](https://github.com/NVIDIA/cudf-spark/pull/15678)|Exclude AWS Netty jars from Spark 4.1 S3Tables classpath|
|[#15673](https://github.com/NVIDIA/cudf-spark/pull/15673)|Update changelog for the v26.08 release [skip ci]|
|[#15672](https://github.com/NVIDIA/cudf-spark/pull/15672)|Update dependency version private to 26.08.1 [skip ci]|
|[#15667](https://github.com/NVIDIA/cudf-spark/pull/15667)|Clarify Databricks shuffle config and fix install link [skip ci]|
|[#15654](https://github.com/NVIDIA/cudf-spark/pull/15654)|Fix Iceberg support for Spark 4.1.2 and 4.1.3 [fast-ut]|
|[#15548](https://github.com/NVIDIA/cudf-spark/pull/15548)|Update changelog for the v26.08 release [skip ci]|
|[#15595](https://github.com/NVIDIA/cudf-spark/pull/15595)|Stabilize AQE SMJ-to-BHJ local-shuffle-reader unit test [fast-ut] [reduced-ci]|
|[#15547](https://github.com/NVIDIA/cudf-spark/pull/15547)|Update dependency version JNI, private, hybrid to 26.08.0|
|[#15599](https://github.com/NVIDIA/cudf-spark/pull/15599)|Fix mergeIdenticalProjects dropping alias-producing GpuProjects in DV predicate pushdown|
|[#15597](https://github.com/NVIDIA/cudf-spark/pull/15597)|Preserve AQE coalesced hash partition boundaries|
|[#15577](https://github.com/NVIDIA/cudf-spark/pull/15577)|[BUG] Fix Iceberg 1.9 constant conversion IllegalAccessError|
|[#15450](https://github.com/NVIDIA/cudf-spark/pull/15450)|Fix non-UTC ORC timestamp read correctness  [fast-ut] [reduced-it]|
|[#15555](https://github.com/NVIDIA/cudf-spark/pull/15555)|[BUG] Preserve GroupPartitionsExec CPU fallback partitioning|
|[#15544](https://github.com/NVIDIA/cudf-spark/pull/15544)|Fall back to CPU for to_json sortKeys|
|[#15509](https://github.com/NVIDIA/cudf-spark/pull/15509)|[DOC] update download page for 26.08 release [skip ci]|
|[#15435](https://github.com/NVIDIA/cudf-spark/pull/15435)|Fix Iceberg S3 PerfIO access with split classloaders|
|[#15518](https://github.com/NVIDIA/cudf-spark/pull/15518)|Avoid shell command injection in databricks CI scripts [fast-ut][reduced-it]|
|[#15501](https://github.com/NVIDIA/cudf-spark/pull/15501)|[BUG] Fix SpillablePartialFileHandle host memory leak seen in tests only|
|[#15397](https://github.com/NVIDIA/cudf-spark/pull/15397)|Preserve partial clustering across Spark versions|
|[#15429](https://github.com/NVIDIA/cudf-spark/pull/15429)|Pass DSv2 WriteSummary from GPU MERGE commits|
|[#15476](https://github.com/NVIDIA/cudf-spark/pull/15476)|Fix Scala 2.12 eta-expansion for verifyParquetMagic|
|[#15378](https://github.com/NVIDIA/cudf-spark/pull/15378)|Checksum enable fallback fixes for Spark 4.2|
|[#15462](https://github.com/NVIDIA/cudf-spark/pull/15462)|DV read tests with cdf should run with spark 353+|
|[#15384](https://github.com/NVIDIA/cudf-spark/pull/15384)|Enable optimized S3 tail reads for Iceberg Parquet footers|
|[#15428](https://github.com/NVIDIA/cudf-spark/pull/15428)|Fix Parquet UNKNOWN annotation IT writes on Dataproc|
|[#15455](https://github.com/NVIDIA/cudf-spark/pull/15455)|Fix Spark 4.2 collect_set float buffer conversion for mixed aggs|
|[#15420](https://github.com/NVIDIA/cudf-spark/pull/15420)|Skip Dataproc shuffle manager auto-configuration|
|[#15416](https://github.com/NVIDIA/cudf-spark/pull/15416)|Match Spark 4.2 date_trunc overflow at Long.MinValue|
|[#15411](https://github.com/NVIDIA/cudf-spark/pull/15411)|Fix OSS Delta RTAS on Spark 4.x+|
|[#15368](https://github.com/NVIDIA/cudf-spark/pull/15368)|Support IF_NOT_CONTAINED filter type and loading inline deletion vectors for OSS delta|
|[#15422](https://github.com/NVIDIA/cudf-spark/pull/15422)|  [skip ci] Fix Iceberg REST S3 path regression coverage|
|[#15413](https://github.com/NVIDIA/cudf-spark/pull/15413)|Preserve BroadcastHashJoin isSkewJoin in GPU plan display|
|[#15415](https://github.com/NVIDIA/cudf-spark/pull/15415)|Allow WriteFilesExec fallback for non-UTC ORC writes|
|[#15366](https://github.com/NVIDIA/cudf-spark/pull/15366)|CheckOverflowInTableWrite Support|
|[#15114](https://github.com/NVIDIA/cudf-spark/pull/15114)|Documentation updates for RAPIDS for Apache Spark -> NVIDIA cuDF plugin for Apache Spark rename|
|[#15396](https://github.com/NVIDIA/cudf-spark/pull/15396)|Harden GPU ORC reader close under interrupt|
|[#15408](https://github.com/NVIDIA/cudf-spark/pull/15408)|Add the missing DeletionVectorInfo constructor parameter|
|[#15376](https://github.com/NVIDIA/cudf-spark/pull/15376)|Mirror SPARK-56045 Parquet UNKNOWN annotation in GPU schema clipping|
|[#15360](https://github.com/NVIDIA/cudf-spark/pull/15360)|Fix double escaping of Iceberg S3 input-file URIs|
|[#15320](https://github.com/NVIDIA/cudf-spark/pull/15320)|Add DBR 17.3 Delta CTAS/RTAS support and fix optimized writes|
|[#15388](https://github.com/NVIDIA/cudf-spark/pull/15388)|Add Spark 3.5.9 support for CreateNamedStruct shims|
|[#14544](https://github.com/NVIDIA/cudf-spark/pull/14544)|Support DST timezones conversion for ORC|
|[#15372](https://github.com/NVIDIA/cudf-spark/pull/15372)|Support collect_set RESPECT NULLS|
|[#15285](https://github.com/NVIDIA/cudf-spark/pull/15285)|Auto-configure the RAPIDS shuffle manager|
|[#15286](https://github.com/NVIDIA/cudf-spark/pull/15286)|Add support for Apache Spark 3.5.9|
|[#15381](https://github.com/NVIDIA/cudf-spark/pull/15381)|Re-enable string split anchor fuzz test|
|[#14869](https://github.com/NVIDIA/cudf-spark/pull/14869)|[BUG] Fix regex parser truncating supplementary codepoints in \\x{...} escapes|
|[#15375](https://github.com/NVIDIA/cudf-spark/pull/15375)|Enable unwrap cast max literal test|
|[#15358](https://github.com/NVIDIA/cudf-spark/pull/15358)|Fix named struct dataType null field names|
|[#15276](https://github.com/NVIDIA/cudf-spark/pull/15276)|Remove Databricks 13.3 shim support|
|[#15331](https://github.com/NVIDIA/cudf-spark/pull/15331)|Refactor regex group parsing and explicitly reject unsupported group types|
|[#15355](https://github.com/NVIDIA/cudf-spark/pull/15355)|Support quantified \D and \W in regex patterns|
|[#15327](https://github.com/NVIDIA/cudf-spark/pull/15327)|Fix SpillablePartialFileHandle read overflow when written more than 2GB|
|[#15322](https://github.com/NVIDIA/cudf-spark/pull/15322)|Handle collect_set signed zeros by Scala version|
|[#15313](https://github.com/NVIDIA/cudf-spark/pull/15313)|Add Spark 4.0.4 shim support|
|[#15208](https://github.com/NVIDIA/cudf-spark/pull/15208)|Prevent multithreaded shuffle merger deadlock|
|[#15310](https://github.com/NVIDIA/cudf-spark/pull/15310)|Add Spark 4.1.3 shim support|
|[#15303](https://github.com/NVIDIA/cudf-spark/pull/15303)|[BUG] Parse Java lookahead groups as (?=) and (?!)|
|[#15252](https://github.com/NVIDIA/cudf-spark/pull/15252)|[BUG] Trigger liquid clustering in Delta Lake integration tests|
|[#15278](https://github.com/NVIDIA/cudf-spark/pull/15278)|Add DBR 17.3 Delta liquid clustering support|
|[#15302](https://github.com/NVIDIA/cudf-spark/pull/15302)|Align opportunistic PerfIO S3 enablement|
|[#15277](https://github.com/NVIDIA/cudf-spark/pull/15277)|[BUG] Run GPU AQE planning with registered SparkSession|
|[#15279](https://github.com/NVIDIA/cudf-spark/pull/15279)|Add Spark 4.2 shim support|
|[#15301](https://github.com/NVIDIA/cudf-spark/pull/15301)|Normalize blossom-ci allowlist [skip ci]|
|[#15289](https://github.com/NVIDIA/cudf-spark/pull/15289)|Fix test_parquet_interleaved_file_splits_partition_value_alignment on GCS again|
|[#15153](https://github.com/NVIDIA/cudf-spark/pull/15153)|Add skipped-path coverage for skewed BHJ private optimizer|
|[#15295](https://github.com/NVIDIA/cudf-spark/pull/15295)|Fix Iceberg REST compression defaults|
|[#15290](https://github.com/NVIDIA/cudf-spark/pull/15290)|Fix regexp_replace no-op when '+' is the only metacharacter|
|[#15296](https://github.com/NVIDIA/cudf-spark/pull/15296)|Append new authorized user to blossom-ci allowlist [skip ci]|
|[#15258](https://github.com/NVIDIA/cudf-spark/pull/15258)|[SkipRecovery] Re-enable Spark 3.5 Hive simple UDF test|
|[#15297](https://github.com/NVIDIA/cudf-spark/pull/15297)|[DOC] update download page for 26.06.1 release [skip ci]|
|[#15291](https://github.com/NVIDIA/cudf-spark/pull/15291)|Fix regexp_replace error assertions on Databricks|
|[#14961](https://github.com/NVIDIA/cudf-spark/pull/14961)|Support for multi orderby columns for RANGE window functions|
|[#15210](https://github.com/NVIDIA/cudf-spark/pull/15210)|[AutoSparkUT] Fix ORC reads with missing nested fields|
|[#15280](https://github.com/NVIDIA/cudf-spark/pull/15280)|[BUG] Handle null regex captures in interval and regexp_extract_all|
|[#15267](https://github.com/NVIDIA/cudf-spark/pull/15267)|Fix missing terminal list offset in `GpuRowToColumnarExec#fillBatch`|
|[#15260](https://github.com/NVIDIA/cudf-spark/pull/15260)|[AutoSparkUT] Re-enable Iceberg delete fallback test|
|[#15261](https://github.com/NVIDIA/cudf-spark/pull/15261)|Fix changelog filtering for bot co-author trailers [skip ci]|
|[#15259](https://github.com/NVIDIA/cudf-spark/pull/15259)|[AutoSparkUT] Re-enable escaped json_tuple test|
|[#14862](https://github.com/NVIDIA/cudf-spark/pull/14862)|[BUG] Fix regex replacement-string parser Java spec gaps|
|[#15262](https://github.com/NVIDIA/cudf-spark/pull/15262)|[cudf-udf]: fix conda dependency resolution and CUDA header discovery [skip test]|
|[#15236](https://github.com/NVIDIA/cudf-spark/pull/15236)|Fix allow_non_gpu_conditional to gate allowances on its condition|
|[#15196](https://github.com/NVIDIA/cudf-spark/pull/15196)|NVSkills Request CI Workflow [skip ci]|
|[#15134](https://github.com/NVIDIA/cudf-spark/pull/15134)|Add support for output `MapType[StringType, ArrayType[StringType]]` in `from_json` SQL function|
|[#15227](https://github.com/NVIDIA/cudf-spark/pull/15227)|Limit collate ProjectExec fallback to Spark 4.0.x|
|[#15242](https://github.com/NVIDIA/cudf-spark/pull/15242)|Use configured copy buffer for Hadoop vectored reads|
|[#15246](https://github.com/NVIDIA/cudf-spark/pull/15246)|[AutoSparkUT] Recover JSON timestamp fallback tests|
|[#15191](https://github.com/NVIDIA/cudf-spark/pull/15191)|[BUG] Validate repeated regex choices|
|[#15241](https://github.com/NVIDIA/cudf-spark/pull/15241)|Add Skills premerge pipeline|
|[#14939](https://github.com/NVIDIA/cudf-spark/pull/14939)|[AutoSparkUT] Un-skip approx_percentile tests (#13049 follow-up; isolate #14634)|
|[#15190](https://github.com/NVIDIA/cudf-spark/pull/15190)|[BUG] Preserve regex sequence semantics in multi-replace|
|[#15255](https://github.com/NVIDIA/cudf-spark/pull/15255)|Revert "[AutoSparkUT] Fix Parquet reads with empty nested schemas (#15209)"|
|[#15225](https://github.com/NVIDIA/cudf-spark/pull/15225)|Add FilterExec to the allow_non_gpu list for test_delta_dv_cpu_bridge_filter_after_native_scan|
|[#15250](https://github.com/NVIDIA/cudf-spark/pull/15250)|[BUG] Enable YearMonthInterval arithmetic on Databricks|
|[#15209](https://github.com/NVIDIA/cudf-spark/pull/15209)|[AutoSparkUT] Fix Parquet reads with empty nested schemas|
|[#15229](https://github.com/NVIDIA/cudf-spark/pull/15229)|[AutoSparkUT] Recover repeated JSON array cases|
|[#15192](https://github.com/NVIDIA/cudf-spark/pull/15192)|[BUG] Preserve regex extract capture-group indexing|
|[#15249](https://github.com/NVIDIA/cudf-spark/pull/15249)|Revert "[Coverage] Add YearMonthInterval multiply/divide IT parallel to DayTime" [skip ci]|
|[#15243](https://github.com/NVIDIA/cudf-spark/pull/15243)|Revert "Add protobuf integration-test dependency infrastructure (plugin-0)" [skip ci]|
|[#15215](https://github.com/NVIDIA/cudf-spark/pull/15215)|Fix test_bloom_filter_join_cpu_probe failures on Dataproc|
|[#15193](https://github.com/NVIDIA/cudf-spark/pull/15193)|[BUG] Treat anchors in regex character classes as literals|
|[#14938](https://github.com/NVIDIA/cudf-spark/pull/14938)|[Coverage] Add YearMonthInterval multiply/divide IT parallel to DayTime|
|[#14940](https://github.com/NVIDIA/cudf-spark/pull/14940)|[Coverage] Exercise uncovered CPU bridge paths|
|[#14877](https://github.com/NVIDIA/cudf-spark/pull/14877)|Emit multiple batches from GpuProjectExec split-retry instead of concatenating|
|[#14958](https://github.com/NVIDIA/cudf-spark/pull/14958)|[Coverage] Cover CudfUnsafeRowBase primitive-type getter arms|
|[#14885](https://github.com/NVIDIA/cudf-spark/pull/14885)|Add protobuf integration-test dependency infrastructure (plugin-0)|
|[#15158](https://github.com/NVIDIA/cudf-spark/pull/15158)|Remove obsolete is_before_spark_330 integration test guards|
|[#15214](https://github.com/NVIDIA/cudf-spark/pull/15214)|Allow collate bridge fallback in Spark 4.x tests|
|[#15207](https://github.com/NVIDIA/cudf-spark/pull/15207)|Fix Spark 4.x JSON ProjectExec test allowlist|
|[#15140](https://github.com/NVIDIA/cudf-spark/pull/15140)|Add pre-merge CI and Docker image for skill integration tests [skip ci]|
|[#15188](https://github.com/NVIDIA/cudf-spark/pull/15188)|[AutoSparkUT]Add RAPIDS SQL core migrated suites|
|[#14860](https://github.com/NVIDIA/cudf-spark/pull/14860)|[BUG] Fix RegexParser.parseHexDigit greedy consumption of non-braced \xNN|
|[#15198](https://github.com/NVIDIA/cudf-spark/pull/15198)|Fix structs_to_json fallback tests for Spark 4.x|
|[#15174](https://github.com/NVIDIA/cudf-spark/pull/15174)|Support Iceberg 1.11 on Spark 4.0.2 and 4.0.3|
|[#15200](https://github.com/NVIDIA/cudf-spark/pull/15200)|Suppress JSON map parsing deprecation warning [skip ci]|
|[#15061](https://github.com/NVIDIA/cudf-spark/pull/15061)|Fuse array higher-order functions in Project|
|[#15185](https://github.com/NVIDIA/cudf-spark/pull/15185)|Fix DBR 17.3 build after SessionCatalog partition API change|
|[#15131](https://github.com/NVIDIA/cudf-spark/pull/15131)|Add integration tests for skill templates [skip ci]|
|[#15162](https://github.com/NVIDIA/cudf-spark/pull/15162)|[AutoSparkUT] Fix V2 GPU scan sameResult equality|
|[#15159](https://github.com/NVIDIA/cudf-spark/pull/15159)|Harden plugin shutdown to run all steps on failure|
|[#15170](https://github.com/NVIDIA/cudf-spark/pull/15170)|Fix legacy timestamp fallback test with CPU bridge|
|[#15165](https://github.com/NVIDIA/cudf-spark/pull/15165)|[BUG] Fix regex transpiler corner case: split word boundaries (#14748)|
|[#15175](https://github.com/NVIDIA/cudf-spark/pull/15175)|Update license check for skill source files [skip ci]|
|[#14883](https://github.com/NVIDIA/cudf-spark/pull/14883)|Iceberg 1.11 support for Spark 411, part (3/3): accelerate SparkIncrementalAppendScan on GPU|
|[#14132](https://github.com/NVIDIA/cudf-spark/pull/14132)|Add Full GPU CPU Bridge Support|
|[#15143](https://github.com/NVIDIA/cudf-spark/pull/15143)|Support LEGACY millisecond timestamp formatting|
|[#15023](https://github.com/NVIDIA/cudf-spark/pull/15023)|Drop the regex line-anchor CRLF workaround now that cuDF #22763 landed|
|[#15003](https://github.com/NVIDIA/cudf-spark/pull/15003)|[Coverage] Scala UT for RapidsHostColumnBuilder nested-append, restoreState, and GpuExplode elementSchema|
|[#14993](https://github.com/NVIDIA/cudf-spark/pull/14993)|[Coverage] Scala UT for CoalescedBatchPartitioner, HostByteBufferIterator, GpuSerializableBatch|
|[#14992](https://github.com/NVIDIA/cudf-spark/pull/14992)|[Coverage] Cover copy shuffle-compression codec in GpuPartitioningSuite|
|[#15103](https://github.com/NVIDIA/cudf-spark/pull/15103)|[AutoSparkUT] Fix ORC coalescing ignoreMissingFiles|
|[#15157](https://github.com/NVIDIA/cudf-spark/pull/15157)|Balance Databricks CI test split|
|[#15151](https://github.com/NVIDIA/cudf-spark/pull/15151)|Add Spark 4.0.3 shim support|
|[#15160](https://github.com/NVIDIA/cudf-spark/pull/15160)|Fix Iceberg class packaging across shims|
|[#15149](https://github.com/NVIDIA/cudf-spark/pull/15149)|Support array and map argument in array_aggregate|
|[#15115](https://github.com/NVIDIA/cudf-spark/pull/15115)|Fix map type alignment and add deep comparison in assertDataFrameEquals [skip ci]|
|[#15071](https://github.com/NVIDIA/cudf-spark/pull/15071)|Add Spark 4.1.2 shim support|
|[#15138](https://github.com/NVIDIA/cudf-spark/pull/15138)|Fix PyArrow timestamp inference for Spark 3.3.4|
|[#15146](https://github.com/NVIDIA/cudf-spark/pull/15146)|Skip skewed BHJ marker test on all Databricks runtimes|
|[#15148](https://github.com/NVIDIA/cudf-spark/pull/15148)|Enable license header check for Skills [skip ci]|
|[#15124](https://github.com/NVIDIA/cudf-spark/pull/15124)|Quote non-finite floating point values in to_json|
|[#15116](https://github.com/NVIDIA/cudf-spark/pull/15116)|Misc cleanups for error handling, naming/signatures, and partitioning in skill templates [skip ci]|
|[#15121](https://github.com/NVIDIA/cudf-spark/pull/15121)|Allow foldable non-literal `Coalesce` to run on GPU|
|[#15113](https://github.com/NVIDIA/cudf-spark/pull/15113)|Use supported sort_array expr instead of array_sort in UDF example [skip ci]|
|[#14882](https://github.com/NVIDIA/cudf-spark/pull/14882)|Iceberg 1.11 support for Spark 411, part (2/3): add iceberg-1-11-x module|
|[#15126](https://github.com/NVIDIA/cudf-spark/pull/15126)|Fix GPU V2 write AQE metrics|
|[#15133](https://github.com/NVIDIA/cudf-spark/pull/15133)|Add explicit Delta storage dependency to tests|
|[#15139](https://github.com/NVIDIA/cudf-spark/pull/15139)|Set Iceberg REST write compression defaults|
|[#15137](https://github.com/NVIDIA/cudf-spark/pull/15137)|[BUG] Skip skewed BHJ marker test on DB 17.x|
|[#14907](https://github.com/NVIDIA/cudf-spark/pull/14907)|[Coverage] Widen shim json-lines on 15 existing test suites to cover Spark 3.5+|
|[#15132](https://github.com/NVIDIA/cudf-spark/pull/15132)|[DOC] update Iceberg scan options wording [skip ci]|
|[#15104](https://github.com/NVIDIA/cudf-spark/pull/15104)|Fix deadlock of RMM pool waits for task threads|
|[#15108](https://github.com/NVIDIA/cudf-spark/pull/15108)|Add GPU support for `array_sort` with the default comparator|
|[#14974](https://github.com/NVIDIA/cudf-spark/pull/14974)|[BUG] Fail fast on >2GB GPU-serialized shuffle batch instead of truncating slice offsets (#14967)|
|[#15074](https://github.com/NVIDIA/cudf-spark/pull/15074)|Make shared-scan optimizer test use a structural marker|
|[#15076](https://github.com/NVIDIA/cudf-spark/pull/15076)|Add Greptile rule to flag missing databricks CI tag on test changes|
|[#15106](https://github.com/NVIDIA/cudf-spark/pull/15106)|Add some RAPIDS migrated SQL core test suites|
|[#15111](https://github.com/NVIDIA/cudf-spark/pull/15111)|Deduplicate Java/Scala template projects in skills [skip ci]|
|[#15039](https://github.com/NVIDIA/cudf-spark/pull/15039)|GCS Range Copier|
|[#15102](https://github.com/NVIDIA/cudf-spark/pull/15102)|Update NVIDIA Pages links [skip ci]|
|[#15099](https://github.com/NVIDIA/cudf-spark/pull/15099)|Skip test_bit_count[Boolean] under Spark testing mode before Spark 4.0.0 (SPARK-48128)|
|[#15096](https://github.com/NVIDIA/cudf-spark/pull/15096)|Append my id to blossom-ci list [skip ci]|
|[#14878](https://github.com/NVIDIA/cudf-spark/pull/14878)|Expose cuDF Parquet writer dictionary configs|
|[#15058](https://github.com/NVIDIA/cudf-spark/pull/15058)|Publish UDF agent skills [skip ci]|
|[#15089](https://github.com/NVIDIA/cudf-spark/pull/15089)|Render GPU operator metrics for V2 table writes in the SQL UI|
|[#15087](https://github.com/NVIDIA/cudf-spark/pull/15087)|Update link check config for cudf-spark rename [skip ci]|
|[#15070](https://github.com/NVIDIA/cudf-spark/pull/15070)|Add more suites from Spark UT|
|[#15022](https://github.com/NVIDIA/cudf-spark/pull/15022)|Run nightly integration tests with Spark testing mode enabled|
|[#15085](https://github.com/NVIDIA/cudf-spark/pull/15085)|Fix auto merge conflict 15081 [skip ci]|
|[#15021](https://github.com/NVIDIA/cudf-spark/pull/15021)|Avoid Maven when generating Scala 2.13 POMs|
|[#15012](https://github.com/NVIDIA/cudf-spark/pull/15012)|Fix parquet partition verification on GCS paths|
|[#15019](https://github.com/NVIDIA/cudf-spark/pull/15019)|Fix flaky iceberg test_v2_write_sql_ui_shows_gpu_child_operators by scoping to its own write execution [skip ci]|
|[#15067](https://github.com/NVIDIA/cudf-spark/pull/15067)|Fix auto merge conflict 15009 [skip ci]|
|[#14781](https://github.com/NVIDIA/cudf-spark/pull/14781)|[AutoSparkUT] Add DynamicPartitionPruningSuite coverage|
|[#15057](https://github.com/NVIDIA/cudf-spark/pull/15057)|Add RapidsUnwrapCastInComparisonEndToEndSuite|
|[#15001](https://github.com/NVIDIA/cudf-spark/pull/15001)|Allow CPU CreateTableExec in iceberg SQL UI write test [skip ci]|
|[#15002](https://github.com/NVIDIA/cudf-spark/pull/15002)|Support configurable parent POM deployment [skip ci]|
|[#14838](https://github.com/NVIDIA/cudf-spark/pull/14838)|[AutoSparkUT] Recover SPARK-10136 nested-list parquet reads (#11589, #11592)|
|[#14902](https://github.com/NVIDIA/cudf-spark/pull/14902)|[Coverage] Add IT coverage for private optimizer rules|
|[#14975](https://github.com/NVIDIA/cudf-spark/pull/14975)|Show GPU plan for V2 table writes in the SQL UI / History Server|
|[#14923](https://github.com/NVIDIA/cudf-spark/pull/14923)|Honor Iceberg-resolved Parquet codec in GPU writer|
|[#14881](https://github.com/NVIDIA/cudf-spark/pull/14881)|Iceberg 1.11 support for Spark 411, part (1/3): extract version-divergent scan APIs behind a shim|
|[#14918](https://github.com/NVIDIA/cudf-spark/pull/14918)|Fix AQE transition cleanup for late ensure-requirements shuffles|
|[#14936](https://github.com/NVIDIA/cudf-spark/pull/14936)|Exclude shuffle-read op time from consumers across AQE query stages|
|[#14821](https://github.com/NVIDIA/cudf-spark/pull/14821)|[AutoSparkUT] Recover RapidsParquetProtobufCompatibilitySuite single-field repeated group cases|
|[#14863](https://github.com/NVIDIA/cudf-spark/pull/14863)|[BUG] Fix GpuRegExpUtils.backrefConversion greedy digit consumption (#14743)|
|[#14872](https://github.com/NVIDIA/cudf-spark/pull/14872)|[AutoSparkUT] Propagate SQL query context for decimal-overflow exceptions (SPARK-39190)|
|[#14901](https://github.com/NVIDIA/cudf-spark/pull/14901)|Fix op_time / op_time-excl-SemWait accounting on file writes and nested wraps|
|[#14913](https://github.com/NVIDIA/cudf-spark/pull/14913)|Fall back from /dev/tty to /dev/stdout in buildall single-shim builds|
|[#14802](https://github.com/NVIDIA/cudf-spark/pull/14802)|[AutoSparkUT] Recover 5 RapidsJsonSuite tests after spark-rapids-jni#4560|
|[#14888](https://github.com/NVIDIA/cudf-spark/pull/14888)|Remove the regex complexity estimator and GPU-memory gate|
|[#14932](https://github.com/NVIDIA/cudf-spark/pull/14932)|Use debug bundle upload in premerge CI [skip ci]|
|[#14837](https://github.com/NVIDIA/cudf-spark/pull/14837)|[BUG] Dedup GpuBroadcastExchange across DPP subqueries in non-AQE mode|
|[#14891](https://github.com/NVIDIA/cudf-spark/pull/14891)|[AutoSparkUT] regexp_test: raise maxStateMemoryBytes to 3 GiB (#14867)|
|[#14651](https://github.com/NVIDIA/cudf-spark/pull/14651)|Re-enable accelerated columnar-to-row path after fix in spark-rapids-jni|
|[#14884](https://github.com/NVIDIA/cudf-spark/pull/14884)|bump up iceberg scala 2.13 [skip ci]|
|[#14875](https://github.com/NVIDIA/cudf-spark/pull/14875)|Update dependency version JNI, private, hybrid to 26.08.0-SNAPSHOT|
|[#14871](https://github.com/NVIDIA/cudf-spark/pull/14871)|Bump up version to 26.08 [skip ci]|

## Release 26.06

### Features
|||
|:---|:---|
|[#13927](https://github.com/NVIDIA/cudf-spark/issues/13927)|[FEA] Support GpuMergeIntoCommand notMatchedBySourceClauses on GPU for OSS Delta|
|[#14601](https://github.com/NVIDIA/cudf-spark/issues/14601)|[FEA] Delta Lake DB-17.3: Enable Delta Lake tests in CI|
|[#14598](https://github.com/NVIDIA/cudf-spark/issues/14598)|[FEA] Delta Lake DB-17.3: Enable GPU MERGE INTO|
|[#14054](https://github.com/NVIDIA/cudf-spark/issues/14054)|[FEA] splitTargetSizeInHalfGpu should split the sequence by elements if splitting by byte size is not possible|
|[#14597](https://github.com/NVIDIA/cudf-spark/issues/14597)|[FEA] Delta Lake DB-17.3: Enable GPU DELETE + UPDATE|
|[#14600](https://github.com/NVIDIA/cudf-spark/issues/14600)|[FEA] Enable GPU-accelerated Deletion Vector (DV) reads for Delta Lake on Databricks 17.3.|
|[#14561](https://github.com/NVIDIA/cudf-spark/issues/14561)|[FEA] Support `replace( strCol, searchCol, replCol )`|
|[#14596](https://github.com/NVIDIA/cudf-spark/issues/14596)|[FEA] Delta Lake DB-17.3: Build system setup and write path|
|[#14461](https://github.com/NVIDIA/cudf-spark/issues/14461)|[FEA] Add support for Delta Lake 4.1.x|
|[#14539](https://github.com/NVIDIA/cudf-spark/issues/14539)|[FEA] Support `contains( strCol, expr )`|
|[#14613](https://github.com/NVIDIA/cudf-spark/issues/14613)|[FEA] Support binary type in higher-order functions|
|[#12550](https://github.com/NVIDIA/cudf-spark/issues/12550)|[FEA] Support `org.apache.spark.sql.catalyst.expressions.Hex`|

### Performance
|||
|:---|:---|
|[#15163](https://github.com/NVIDIA/cudf-spark/issues/15163)|Parquet Hadoop fallback readVectored uses 128 KiB copies and can regress remote scans|
|[#14283](https://github.com/NVIDIA/cudf-spark/issues/14283)|[FEA] Support join condition which has "cast to bigint"|
|[#14068](https://github.com/NVIDIA/cudf-spark/issues/14068)|[FEA] Iceberg planning overhead is larger than parquet planning.|
|[#14591](https://github.com/NVIDIA/cudf-spark/issues/14591)|[FEA] Support perf io in iceberg.|
|[#14064](https://github.com/NVIDIA/cudf-spark/issues/14064)|[FEA] Iceberg parquet reader should use file cache for parquet footers.|
|[#14063](https://github.com/NVIDIA/cudf-spark/issues/14063)|[FEA] Iceberg parquet reader should not blindly disable small combination.|

### Bugs Fixed
|||
|:---|:---|
|[#12495](https://github.com/NVIDIA/cudf-spark/issues/12495)|[BUG] java.lang.UnsupportedOperationException: Type NullType not supported|
|[#15120](https://github.com/NVIDIA/cudf-spark/issues/15120)|[BUG] Databricks 17.3 SNAPSHOT (Spark 4.0.0) integration tests fail with NoSuchMethodError CatalogTable.copy in GpuCreateDataSourceTableAsSelectCommand|
|[#14285](https://github.com/NVIDIA/cudf-spark/issues/14285)|[BUG] KudoGpuSerializer can hang during `assembleFromDeviceRawNative`|
|[#15235](https://github.com/NVIDIA/cudf-spark/issues/15235)|[BUG] cudaErrorIllegalAddress while writing into the Delta table|
|[#15183](https://github.com/NVIDIA/cudf-spark/issues/15183)|[BUG] DBR 17.3 build fails after SessionCatalog listPartitions APIs added resolvedCatalogTable|
|[#14864](https://github.com/NVIDIA/cudf-spark/issues/14864)|[BUG] test_parquet_interleaved_file_splits_partition_value_alignment fails on Dataproc Serverless: os.walk cannot see GCS-backed spark_tmp_path|
|[#14981](https://github.com/NVIDIA/cudf-spark/issues/14981)|[BUG] DBR 14.3 CPU fallback MERGE with NOT MATCHED BY SOURCE can fail with GpuUnionExec|
|[#14986](https://github.com/NVIDIA/cudf-spark/issues/14986)|[BUG] Delta DELETE on Databricks 14.3 returns num_affected_rows = -1 for metadata-only (partition/whole-table) deletes|
|[#14976](https://github.com/NVIDIA/cudf-spark/issues/14976)|[BUG] Delta DV predicate pushdown crashes when DV predicate filter remains CPU FilterExec|
|[#14949](https://github.com/NVIDIA/cudf-spark/issues/14949)|[BUG] Delta DV zero-column PERFILE scans ignore deleted rows and return incorrect counts|
|[#14944](https://github.com/NVIDIA/cudf-spark/issues/14944)|[BUG] [v26.06.0-SNAPSHOT][DB 17.3] Delta OPTIMIZE DV fallback fails with NPE in GpuOverrides.isDeltaLakeMetadataQuery|
|[#14807](https://github.com/NVIDIA/cudf-spark/issues/14807)|[BUG] Iceberg _pos is task-local on split data files, causing silent data corruption on MoR reads with positional deletes|
|[#14726](https://github.com/NVIDIA/cudf-spark/issues/14726)|[BUG] Iceberg 1.10.1 SparkWrite class loader issue when jars in $SPARK_HOME/jars|
|[#14895](https://github.com/NVIDIA/cudf-spark/issues/14895)|[BUG] DBR 17.3 Delta no-DV read fails with DELTA_SKIP_ROW_COLUMN_NOT_FILLED on GPU|
|[#14861](https://github.com/NVIDIA/cudf-spark/issues/14861)|[BUG] test_comprehensive_from_utc_timestamp fails on Databricks 14.3 for timezone SystemV/EST5EDT (1-hour GPU/CPU diff) intermittently|
|[#14813](https://github.com/NVIDIA/cudf-spark/issues/14813)|GpuJsonToStructs fails with token count assertion on multiple malformed open-brace rows|
|[#14689](https://github.com/NVIDIA/cudf-spark/issues/14689)|[BUG] Replace cuDF regex chain in GpuToTimestamp with a fused JNI kernel|
|[#14815](https://github.com/NVIDIA/cudf-spark/issues/14815)|[BUG] Dataproc Serverless 2.2 IT: string_test.py Spark job exceeded 3600s timeout, batch FAILED|
|[#14831](https://github.com/NVIDIA/cudf-spark/issues/14831)|[BUG] Parquet COALESCING reader can return invalid results from partitioned tables|
|[#11653](https://github.com/NVIDIA/cudf-spark/issues/11653)|[BUG] Spark UT framework: select explode of nested field of array of struct: Encountered an exception applying GPU overrides|
|[#14790](https://github.com/NVIDIA/cudf-spark/issues/14790)|[BUG] MetricsEventLogValidationSuite parquet write operator time ratio test fails near 10% threshold on Spark 4.1.1 / Scala 2.13|
|[#14696](https://github.com/NVIDIA/cudf-spark/issues/14696)|[BUG] Queries against Delta tables with deletion vectors may not reuse plan parts that should be reusable|
|[#14800](https://github.com/NVIDIA/cudf-spark/issues/14800)|[BUG] iceberg parquet shim class-name collision in dist jar: cache-aware 1.10.x shim silently dropped|
|[#14763](https://github.com/NVIDIA/cudf-spark/issues/14763)|[BUG] [CI] Spark Connect smoke test fails to start server on 127.0.0.1:15002 for multiple jobs|
|[#14767](https://github.com/NVIDIA/cudf-spark/issues/14767)|[BUG] GitHub mvn verify docgen check no longer validates Spark 330 generated docs|
|[#14681](https://github.com/NVIDIA/cudf-spark/issues/14681)|[BUG] test_std_variance fails with GPU nan vs CPU inf on Double data with small batchSizeBytes intermittently|
|[#14758](https://github.com/NVIDIA/cudf-spark/issues/14758)|[BUG] Unsafe close of HostColumnVectors in `GpuColumnVector::extractHostColumns()`|
|[#14765](https://github.com/NVIDIA/cudf-spark/issues/14765)|[BUG] Nightly IT matrix: delta-core 2.1.1 Ivy resolution fails on Spark 3.3.4 and Spark Connect server fails to start on Spark 3.5.8|
|[#14766](https://github.com/NVIDIA/cudf-spark/issues/14766)|[BUG] Iceberg S3Tables IT fails: ivy unresolved dependencies (iceberg/AWS SDK v2/netty) -> JAVA_GATEWAY_EXITED, no tests ran|
|[#14755](https://github.com/NVIDIA/cudf-spark/issues/14755)|[BUG] Nightly dependency-check fails: Non-resolvable parent POM for rapids-4-spark-parent SNAPSHOT|
|[#14712](https://github.com/NVIDIA/cudf-spark/issues/14712)|[BUG] spark.rapids.sql.optimizer.enabled=true throws NoClassDefFoundError: com/nvidia/spark/rapids/Optimizer|
|[#14630](https://github.com/NVIDIA/cudf-spark/issues/14630)|[BUG] Fatal cudaErrorIllegalAddress error occurred in CI test job|
|[#14701](https://github.com/NVIDIA/cudf-spark/issues/14701)|[BUG] Spark 411 unit test fails with NoSuchMethodError RowDeltaUtils.REINSERT_OPERATION in RapidsShuffleIntegrationSuite|
|[#14705](https://github.com/NVIDIA/cudf-spark/issues/14705)|[BUG] FileCache metrics is missing for iceberg.|
|[#14699](https://github.com/NVIDIA/cudf-spark/issues/14699)|[BUG] cudf_udf nightly fails: `No module named pip` in newly created conda env (python=3.12, cudf=26.06)|
|[#14567](https://github.com/NVIDIA/cudf-spark/issues/14567)|[BUG] hash_aggregate_test.py::test_hash_grpby_pivot failed java.lang.ArithmeticException: BigInteger out of long range in DB 17.3 runtime intermittently|
|[#14614](https://github.com/NVIDIA/cudf-spark/issues/14614)|[BUG] Build failure: `object sketch is not a member of package org.apache.spark.util` in GpuBloomFilterAggregate on Databricks runtimes|
|[#13816](https://github.com/NVIDIA/cudf-spark/issues/13816)|[AutoSparkUT]MakeDecimal test failed in DecimalExpressSuite from Spark UT|
|[#14532](https://github.com/NVIDIA/cudf-spark/issues/14532)|[BUG] GPU JSON reader incorrectly returns null/drops rows for non-timestamp values after isTimestamp validation change in incompatible date formats path|
|[#14581](https://github.com/NVIDIA/cudf-spark/issues/14581)|[BUG] JVM crash (SIGSEGV) in native cuDF code during RapidsDataFrameFunctionsSuite array_repeat (Spark 3.3.0, cuda12)|
|[#11416](https://github.com/NVIDIA/cudf-spark/issues/11416)|[BUG] Create parquet table with compression|
|[#14592](https://github.com/NVIDIA/cudf-spark/issues/14592)|arrays_zip crashes with 'Range is out of bounds' when input batch has 0 rows|
|[#13759](https://github.com/NVIDIA/cudf-spark/issues/13759)|[AutoSparkUT] GetTimestamp Parses Invalid Format Instead of Returning Null|
|[#14109](https://github.com/NVIDIA/cudf-spark/issues/14109)|[AutoSparkUT]"SPARK-17515: CollectLimit.execute() should perform per-partition limits" in SQLQuerySuite failed|
|[#12452](https://github.com/NVIDIA/cudf-spark/issues/12452)|[BUG] hyper_log_log_plus_plus_test.test_hllpp_precisions_groupby[0.3] failed in mismatch cpu and gpu result|
|[#14122](https://github.com/NVIDIA/cudf-spark/issues/14122)|[AutoSparkUT]"SPARK-33482: Fix FileScan canonicalization" in SQLQuerySuite failed|

### PRs
|||
|:---|:---|
|[#15300](https://github.com/NVIDIA/cudf-spark/pull/15300)|Update changelog for the v26.06.1 release [skip ci]|
|[#15299](https://github.com/NVIDIA/cudf-spark/pull/15299)|Update dependency version JNI to 26.06.1|
|[#15298](https://github.com/NVIDIA/cudf-spark/pull/15298)|[DOC] update download page for 26.06.1 release [skip ci]|
|[#15164](https://github.com/NVIDIA/cudf-spark/pull/15164)|Use configured copy buffer for Hadoop vectored reads|
|[#15228](https://github.com/NVIDIA/cudf-spark/pull/15228)|Update dependency version JNI to 26.06.1-SNAPSHOT|
|[#15211](https://github.com/NVIDIA/cudf-spark/pull/15211)|Fix DBR 17.3 build after SessionCatalog partition API change|
|[#15085](https://github.com/NVIDIA/cudf-spark/pull/15085)|Fix auto merge conflict 15081 [skip ci]|
|[#15084](https://github.com/NVIDIA/cudf-spark/pull/15084)|Update changelog for the v26.06.0 release [skip ci]|
|[#15079](https://github.com/NVIDIA/cudf-spark/pull/15079)|Update dependency version private to 26.06.1|
|[#15024](https://github.com/NVIDIA/cudf-spark/pull/15024)|Fall back when Iceberg S3 PerfIO is unsupported|
|[#15067](https://github.com/NVIDIA/cudf-spark/pull/15067)|Fix auto merge conflict 15009 [skip ci]|
|[#15066](https://github.com/NVIDIA/cudf-spark/pull/15066)|Use current repository name in GitHub workflows [skip ci]|
|[#14943](https://github.com/NVIDIA/cudf-spark/pull/14943)|Update changelog for the v26.06.0 release|
|[#14941](https://github.com/NVIDIA/cudf-spark/pull/14941)|Update dependency version JNI, private, hybrid to 26.06.0|
|[#14998](https://github.com/NVIDIA/cudf-spark/pull/14998)|Add the missing case for GpuShuffleCoalesceExec for the broadcast hash join on DBR 14.3 [Databricks]|
|[#14990](https://github.com/NVIDIA/cudf-spark/pull/14990)|[BUG] Keep DBR 14.3 local union source on CPU|
|[#14987](https://github.com/NVIDIA/cudf-spark/pull/14987)|Fix Delta DELETE num_affected_rows on DBR 13.3 and 14.3 for metadata-only deletes|
|[#14988](https://github.com/NVIDIA/cudf-spark/pull/14988)|Fix Delta DV predicate pushdown with CPU FilterExec|
|[#14952](https://github.com/NVIDIA/cudf-spark/pull/14952)|Fix Delta DV zero-column scan row counts|
|[#14945](https://github.com/NVIDIA/cudf-spark/pull/14945)|Fix Delta OPTIMIZE DV fallback NPE on DBR 17.3|
|[#14808](https://github.com/NVIDIA/cudf-spark/pull/14808)|Fix Iceberg _pos to be file-global instead of task-local on split files|
|[#14937](https://github.com/NVIDIA/cudf-spark/pull/14937)|Iceberg integration tests: trim redundant coverage matrices|
|[#14925](https://github.com/NVIDIA/cudf-spark/pull/14925)|Reduce bucketed parquet test scale|
|[#14922](https://github.com/NVIDIA/cudf-spark/pull/14922)|[DOC] update download page for 26.06 release [skip ci]|
|[#14920](https://github.com/NVIDIA/cudf-spark/pull/14920)|Add regression tests for to_timestamp bug fixes|
|[#14866](https://github.com/NVIDIA/cudf-spark/pull/14866)|Fix Iceberg package-private access after shim isolation|
|[#14903](https://github.com/NVIDIA/cudf-spark/pull/14903)|[CHERRYPICK] Shuffle bytes double count metric fix + tests to cover shuffle removal at unregister|
|[#14914](https://github.com/NVIDIA/cudf-spark/pull/14914)|Keep row transition for final AQE exchanges|
|[#14847](https://github.com/NVIDIA/cudf-spark/pull/14847)|Add DBR 17.3 Delta OPTIMIZE and auto compaction support|
|[#14904](https://github.com/NVIDIA/cudf-spark/pull/14904)|Fix for delta skip row  exception|
|[#14880](https://github.com/NVIDIA/cudf-spark/pull/14880)|[BUG FIX] Iceberg: fix Missing required field for newly-added nested MAP/LIST|
|[#14820](https://github.com/NVIDIA/cudf-spark/pull/14820)|[DeltaLake] Enable GPU Delta MERGE on DBR 17.3|
|[#14804](https://github.com/NVIDIA/cudf-spark/pull/14804)|ci: declare workflow-level `contents: read` on 4 workflows [skip ci]|
|[#14859](https://github.com/NVIDIA/cudf-spark/pull/14859)|Fall back to CPU for Iceberg partition transforms sourcing nested fields|
|[#14839](https://github.com/NVIDIA/cudf-spark/pull/14839)|[AutoSparkUT] CSV: support decimal grouping separator parsing (Locale.US)|
|[#14706](https://github.com/NVIDIA/cudf-spark/pull/14706)|Replace cuDF regex chain in GpuToTimestamp with fused JNI parser|
|[#14865](https://github.com/NVIDIA/cudf-spark/pull/14865)|Fix async output write with pipe-backed cloud streams|
|[#14850](https://github.com/NVIDIA/cudf-spark/pull/14850)|Revert "Skip GBK decode test on Dataproc Serverless (#14816)"|
|[#14851](https://github.com/NVIDIA/cudf-spark/pull/14851)|Fix concurrent writer fallback with empty caches|
|[#14845](https://github.com/NVIDIA/cudf-spark/pull/14845)|Optimize null-restore sequence in cast struct to json|
|[#14835](https://github.com/NVIDIA/cudf-spark/pull/14835)|[AutoSparkUT] Fix invalid numSplits 0 in single-column explode (#11653)|
|[#14849](https://github.com/NVIDIA/cudf-spark/pull/14849)|[AutoSparkUT] Fix regex complexity estimator overflow|
|[#14852](https://github.com/NVIDIA/cudf-spark/pull/14852)|Relax parquet write operator time lower bound|
|[#14841](https://github.com/NVIDIA/cudf-spark/pull/14841)|Fix parquet coalescing reader file grouping alignment|
|[#14843](https://github.com/NVIDIA/cudf-spark/pull/14843)|Use fused replaceNulls to compute per row repetition in explode|
|[#14842](https://github.com/NVIDIA/cudf-spark/pull/14842)|Use null-propagating stringConcatenate in cast complex-type-to-string|
|[#14684](https://github.com/NVIDIA/cudf-spark/pull/14684)|splitTargetSizeInHalfGpu by data size if not target size|
|[#14844](https://github.com/NVIDIA/cudf-spark/pull/14844)|Port Delta DV predicate pruning fix to DBR 17.3|
|[#14825](https://github.com/NVIDIA/cudf-spark/pull/14825)|TimeoutSparkListener: dump executor threads in addition to driver threads|
|[#14830](https://github.com/NVIDIA/cudf-spark/pull/14830)|Use fused mergeAndSetValidity kernel in hypot|
|[#14817](https://github.com/NVIDIA/cudf-spark/pull/14817)|Use fused replaceNulls for non-nested types in GpuNvl|
|[#14818](https://github.com/NVIDIA/cudf-spark/pull/14818)|Use fused mergeAndSetValidity kernel in mergeNulls|
|[#14819](https://github.com/NVIDIA/cudf-spark/pull/14819)|Use scalar extractListElement index instead of column in substring where length is fixed|
|[#14647](https://github.com/NVIDIA/cudf-spark/pull/14647)|Use scalar extractListElement index instead of column in regex extract|
|[#14826](https://github.com/NVIDIA/cudf-spark/pull/14826)|Move former shim sources to conventional source code roots|
|[#14810](https://github.com/NVIDIA/cudf-spark/pull/14810)|Enable Delta DELETE and UPDATE for DBR 17.3|
|[#14824](https://github.com/NVIDIA/cudf-spark/pull/14824)|[AutoSparkUT] Fix CSV maxCharsPerColumn fallback|
|[#14770](https://github.com/NVIDIA/cudf-spark/pull/14770)|[DOC] update download page for 26.04.2 hot release [skip ci]|
|[#14761](https://github.com/NVIDIA/cudf-spark/pull/14761)|Remove deletion vector predicate from dataFilters of scan|
|[#14787](https://github.com/NVIDIA/cudf-spark/pull/14787)|Enable native Delta DV reads for DBR 17.3|
|[#14793](https://github.com/NVIDIA/cudf-spark/pull/14793)|Support join condition which has cast|
|[#14809](https://github.com/NVIDIA/cudf-spark/pull/14809)|[Perf] [bugfix] Fix a Iceberg class collision between Iceberg versions to improve perf|
|[#14795](https://github.com/NVIDIA/cudf-spark/pull/14795)|Fix flaky parquet write operator time validation|
|[#14792](https://github.com/NVIDIA/cudf-spark/pull/14792)|[AutoSparkUT] Preserve non-deterministic expression values across coalesce/union (#14156)|
|[#14778](https://github.com/NVIDIA/cudf-spark/pull/14778)|[AutoSparkUT] URI-decode JSON/CSV file path in GpuTextBasedPartitionReader (#11158, #13898)|
|[#14754](https://github.com/NVIDIA/cudf-spark/pull/14754)|Add per-table session-level Iceberg scan-option overrides|
|[#14783](https://github.com/NVIDIA/cudf-spark/pull/14783)|Expose cuDF Parquet writer row group size configs|
|[#14816](https://github.com/NVIDIA/cudf-spark/pull/14816)|Skip GBK decode test on Dataproc Serverless|
|[#14814](https://github.com/NVIDIA/cudf-spark/pull/14814)|[integration tests]: extend spark connect startup wait [skip ci]|
|[#14545](https://github.com/NVIDIA/cudf-spark/pull/14545)|Support StringDecode for GBK encoding|
|[#14803](https://github.com/NVIDIA/cudf-spark/pull/14803)|Use Spark330 for generated docs [skip ci]|
|[#14652](https://github.com/NVIDIA/cudf-spark/pull/14652)|Add GPU ArrayAggregate for SUM/PRODUCT/MAX/MIN/ALL/ANY|
|[#14801](https://github.com/NVIDIA/cudf-spark/pull/14801)|[integration tests]: pass ivy settings to spark connect smoke test [skip ci]|
|[#14799](https://github.com/NVIDIA/cudf-spark/pull/14799)|[AutoSparkUT] Exclude flaky SPARK-33084 Add jar Ivy URI SQL test (#14777)|
|[#14772](https://github.com/NVIDIA/cudf-spark/pull/14772)|Avoid to_json fallback for JSON without timestamps on unsupported timezones|
|[#14796](https://github.com/NVIDIA/cudf-spark/pull/14796)|[AutoSparkUT] Re-enable parquet vectorized schema mismatch test|
|[#14660](https://github.com/NVIDIA/cudf-spark/pull/14660)|[AutoSparkUT] Add RapidsInjectRuntimeFilterSuite|
|[#14762](https://github.com/NVIDIA/cudf-spark/pull/14762)|[AutoSparkUT] Fix std variance floating overflow coverage|
|[#14789](https://github.com/NVIDIA/cudf-spark/pull/14789)|Update premerge CI m2 cache restore [skip ci]|
|[#14674](https://github.com/NVIDIA/cudf-spark/pull/14674)|optimize iceberg read|
|[#14798](https://github.com/NVIDIA/cudf-spark/pull/14798)|Fix docs [skip ci]|
|[#14791](https://github.com/NVIDIA/cudf-spark/pull/14791)|[DeltaLake] Address Delta 4.x follow-up nits and add type widening tests|
|[#14637](https://github.com/NVIDIA/cudf-spark/pull/14637)|[AutoSparkUT] Fix SPARK-39175 Cast ANSI error query context (#14123)|
|[#14779](https://github.com/NVIDIA/cudf-spark/pull/14779)|[AutoSparkUT] Reclassify #14106 (Common subexpression elimination) as WONT_FIX_ISSUE|
|[#14694](https://github.com/NVIDIA/cudf-spark/pull/14694)|[AutoSparkUT] Recover ParquetEncodingSuite v2 tests via ADJUST_UT testRapids (#13745, #13746)|
|[#14611](https://github.com/NVIDIA/cudf-spark/pull/14611)|Support Iceberg nested and binary GPU writes|
|[#14759](https://github.com/NVIDIA/cudf-spark/pull/14759)|Fix unsafe close of HostColumnVectors in `GpuColumnVector::extractHostColumns()`|
|[#14623](https://github.com/NVIDIA/cudf-spark/pull/14623)|Support `replace(col, targetExpr, replExpr)` for strings. (Include  for testing.)|
|[#14692](https://github.com/NVIDIA/cudf-spark/pull/14692)|[AutoSparkUT] Fix #14172: relax dynamicallySelectedPartitions visibility + recover SPARK-26893 subquery pushdown test|
|[#14610](https://github.com/NVIDIA/cudf-spark/pull/14610)|[AutoSparkUT] Re-enable Flatten test after cuDF fix (rapidsai/cudf#22147)|
|[#14724](https://github.com/NVIDIA/cudf-spark/pull/14724)|Add split-and-retry path to GpuProjectExec|
|[#14716](https://github.com/NVIDIA/cudf-spark/pull/14716)|Add initial Delta lake write support for Databricks-17.3|
|[#14586](https://github.com/NVIDIA/cudf-spark/pull/14586)|Optimize format number implementation|
|[#14646](https://github.com/NVIDIA/cudf-spark/pull/14646)|Support Delta Lake 4.1 on Spark 4.1|
|[#14774](https://github.com/NVIDIA/cudf-spark/pull/14774)|Use ivysettings for spark packages resolution [skip ci]|
|[#14612](https://github.com/NVIDIA/cudf-spark/pull/14612)|[AutoSparkUT] Fix null struct entry handling in GpuMapFromEntries (issue #14128)|
|[#14764](https://github.com/NVIDIA/cudf-spark/pull/14764)|Run dependency checks without Jenkins Maven settings [skip ci]|
|[#14693](https://github.com/NVIDIA/cudf-spark/pull/14693)|[AutoSparkUT] Fix GpuCast decimal-overflow error to match CPU's CheckOverflow message (#14143)|
|[#14691](https://github.com/NVIDIA/cudf-spark/pull/14691)|[AutoSparkUT] Reclassify #11434 as WONT_FIX_ISSUE: parquet non-vectorized error path is unreachable on GPU|
|[#14654](https://github.com/NVIDIA/cudf-spark/pull/14654)|[AutoSparkUT] Add RapidsDataFrameJoinSuite + RapidsBloomFilterAggregateQuerySuite|
|[#14632](https://github.com/NVIDIA/cudf-spark/pull/14632)|[AutoSparkUT] Fix SPARK-39177 map ANSI error query context (#14123)|
|[#14752](https://github.com/NVIDIA/cudf-spark/pull/14752)|Quick fix of the cannot find settings file issue [skip ci]|
|[#14702](https://github.com/NVIDIA/cudf-spark/pull/14702)|[AutoSparkUT] Fix binary host columnar copy for SPARK-33593|
|[#14688](https://github.com/NVIDIA/cudf-spark/pull/14688)|Remove non-Kudo test from integration test|
|[#14727](https://github.com/NVIDIA/cudf-spark/pull/14727)|Use mirror for internal usage to avoid 429 from maven central [skip ci]|
|[#14713](https://github.com/NVIDIA/cudf-spark/pull/14713)|Publish Optimizer trait at JAR root to fix NoClassDefFoundError|
|[#14690](https://github.com/NVIDIA/cudf-spark/pull/14690)|[AutoSparkUT] Fix GpuParquetScan schema-mismatch error message format (#11446)|
|[#14669](https://github.com/NVIDIA/cudf-spark/pull/14669)|[AutoSparkUT] Fix GpuCreateMap empty-map eval; RowToColumnar NullType (#14140, #14108)|
|[#14678](https://github.com/NVIDIA/cudf-spark/pull/14678)|Rename URM helpers and credentials to Artifactory naming in CI and build config|
|[#14538](https://github.com/NVIDIA/cudf-spark/pull/14538)|Support `contains(col, expr)` for strings|
|[#14723](https://github.com/NVIDIA/cudf-spark/pull/14723)|Fix async profiler output copy to s3 [skip ci]|
|[#14719](https://github.com/NVIDIA/cudf-spark/pull/14719)|[DOC] update download page for 26.04.1 hot release [skip ci]|
|[#14717](https://github.com/NVIDIA/cudf-spark/pull/14717)|Update POM files to include Iceberg artifact properties|
|[#14722](https://github.com/NVIDIA/cudf-spark/pull/14722)|Xfail quoted get_json_object test on Dataproc Serverless|
|[#14718](https://github.com/NVIDIA/cudf-spark/pull/14718)|Use GpuShuffleBlockResolverBase.wrapped in unregisterShuffle|
|[#14708](https://github.com/NVIDIA/cudf-spark/pull/14708)|Add file cache metrics for iceberg|
|[#14707](https://github.com/NVIDIA/cudf-spark/pull/14707)|Temporarily xfail std variance edge case|
|[#14687](https://github.com/NVIDIA/cudf-spark/pull/14687)|[CHERRY-PICK] Fix unregister/remove path for wrapped shuffle resolver|
|[#14700](https://github.com/NVIDIA/cudf-spark/pull/14700)|Explicitly install pip for cudf_udf cases [skip ci]|
|[#14645](https://github.com/NVIDIA/cudf-spark/pull/14645)|Add footer cache for iceberg|
|[#14520](https://github.com/NVIDIA/cudf-spark/pull/14520)|Reduce pom bloat for easier shim management|
|[#14639](https://github.com/NVIDIA/cudf-spark/pull/14639)|Add FLOAT/DECIMAL coverage for asinh/atanh/cbrt math functions (#14638)|
|[#14642](https://github.com/NVIDIA/cudf-spark/pull/14642)|Add DECIMAL value coverage for transform_values (#14641)|
|[#14672](https://github.com/NVIDIA/cudf-spark/pull/14672)|[AutoSparkUT] Add 7 all-pass Spark suites (batch: SelfJoin / WindowFrames / TimeWindow / SessionWindow / Stat / TypedImperativeAgg / DatasetAggregator)|
|[#14633](https://github.com/NVIDIA/cudf-spark/pull/14633)|Add FP corner-case coverage for stddev/variance aggregates (#14631)|
|[#14676](https://github.com/NVIDIA/cudf-spark/pull/14676)|Increase Databricks cluster create wait from 60 to 150 iterations [skip ci]|
|[#14640](https://github.com/NVIDIA/cudf-spark/pull/14640)|Fix buffer leak in KudoGpuTableOperator.concat under OOM|
|[#14593](https://github.com/NVIDIA/cudf-spark/pull/14593)|Allow combining of small files in iceberg parquet reader.|
|[#14636](https://github.com/NVIDIA/cudf-spark/pull/14636)|[AutoSparkUT] Add RapidsApproximatePercentileQuerySuite|
|[#14605](https://github.com/NVIDIA/cudf-spark/pull/14605)|Fix GpuArrayRemove to fallback for unsupported element types|
|[#14570](https://github.com/NVIDIA/cudf-spark/pull/14570)|Add aggregate reduction path coverage tests|
|[#14625](https://github.com/NVIDIA/cudf-spark/pull/14625)|Drop _V2 suffix from URM/Artifactory symbols [skip ci]|
|[#14580](https://github.com/NVIDIA/cudf-spark/pull/14580)|Add named accumulators to track PerfIO S3 backend usage per executor|
|[#14618](https://github.com/NVIDIA/cudf-spark/pull/14618)|Support binary type in higher-order functions|
|[#14617](https://github.com/NVIDIA/cudf-spark/pull/14617)|Fix BloomFilterAggregate buffer conversion on DB runtimes|
|[#14526](https://github.com/NVIDIA/cudf-spark/pull/14526)|[AutoSparkUT] Fix GpuMakeDecimal bitcast crash for low-precision decimals|
|[#14575](https://github.com/NVIDIA/cudf-spark/pull/14575)|Support Hex expression|
|[#14573](https://github.com/NVIDIA/cudf-spark/pull/14573)|Fix BloomFilterAggregate buffer conversion across CPU/GPU stages|
|[#14604](https://github.com/NVIDIA/cudf-spark/pull/14604)|Enable array_repeat test case|
|[#14528](https://github.com/NVIDIA/cudf-spark/pull/14528)|[AutoSparkUT] Fix legacy 2-level Parquet LIST schema evolution crash (issue #11454)|
|[#14527](https://github.com/NVIDIA/cudf-spark/pull/14527)|[AutoSparkUT] Add testRapids for parquet compression codec test (issue #11416)|
|[#14594](https://github.com/NVIDIA/cudf-spark/pull/14594)|Fix "Range is out of bounds" crash from GpuArraysZip when receiving a 0-row batch|
|[#14590](https://github.com/NVIDIA/cudf-spark/pull/14590)|Fix auto merge conflict 14589 [skip ci]|
|[#14587](https://github.com/NVIDIA/cudf-spark/pull/14587)|Append rishic3 to blossom-ci allowlist [skip ci]|
|[#14584](https://github.com/NVIDIA/cudf-spark/pull/14584)|Exclude array_repeat from auto unit tests while debugging|
|[#14458](https://github.com/NVIDIA/cudf-spark/pull/14458)|Add AI code review configuration and enhanced PR template [skip ci]|
|[#14524](https://github.com/NVIDIA/cudf-spark/pull/14524)|Add code review guidelines [skip ci]|
|[#14550](https://github.com/NVIDIA/cudf-spark/pull/14550)|Explicit check boxes for non-applicable PR checklist items [skip ci]|
|[#14552](https://github.com/NVIDIA/cudf-spark/pull/14552)|Map snapshots-repo through URM for mirror profile|
|[#14507](https://github.com/NVIDIA/cudf-spark/pull/14507)|Fix MT read memory limit defaulting to wrong size when off-heap limit is disabled|
|[#14531](https://github.com/NVIDIA/cudf-spark/pull/14531)|Append patilkishorv to authorized user to blossom-ci whitelist[skip ci]|
|[#14517](https://github.com/NVIDIA/cudf-spark/pull/14517)|[CI] Use Artifactory v2 for URM and expand Maven settings|
|[#14529](https://github.com/NVIDIA/cudf-spark/pull/14529)|Fix batched window passthrough for mixed ROWS windows|
|[#14502](https://github.com/NVIDIA/cudf-spark/pull/14502)|[AutoSparkUT] Add yyyy-MM-dd HH:mm:ss.SSS to CORRECTED_COMPATIBLE_FORMATS (issue #13759)|
|[#14392](https://github.com/NVIDIA/cudf-spark/pull/14392)|[AutoSparkUT] Fix GpuCollectLimitExec per-partition row-level limits (issue #14109)|
|[#14440](https://github.com/NVIDIA/cudf-spark/pull/14440)|[AutoSparkUT] Propagate SQL query context to GPU arithmetic overflow exceptions (issue #14123)|
|[#14500](https://github.com/NVIDIA/cudf-spark/pull/14500)|Remove deprecated GpuTimeZoneDB cache overload usage|
|[#14496](https://github.com/NVIDIA/cudf-spark/pull/14496)|Update dependency version JNI, private, hybrid to 26.06.0-SNAPSHOT|
|[#14430](https://github.com/NVIDIA/cudf-spark/pull/14430)|Enable precision 4 for HLLPP|
|[#14493](https://github.com/NVIDIA/cudf-spark/pull/14493)|Update shared actions to Node 24 for GitHub Actions Node 20 deprecation [skip ci]|
|[#14479](https://github.com/NVIDIA/cudf-spark/pull/14479)|[AutoSparkUT] Fix AM-PM timestamp parsing when hour field is missing (issue #13758)|
|[#14463](https://github.com/NVIDIA/cudf-spark/pull/14463)|Delay Parquet reader resource collection until close.|
|[#14453](https://github.com/NVIDIA/cudf-spark/pull/14453)|Add IcebergProvider$ to dist/unshimmed-from-each-spark3xx.txt to fix classloader issue.|
|[#14478](https://github.com/NVIDIA/cudf-spark/pull/14478)|Bump up version to 26.06|

## Release 26.04

### Features
|||
|:---|:---|
|[#14571](https://github.com/NVIDIA/spark-rapids/issues/14571)|[FEA] Drop support for the Databricks 12.2 runtime|
|[#12395](https://github.com/NVIDIA/spark-rapids/issues/12395)|[FEA] Update Delta Lake support to 3.3.0+|
|[#14429](https://github.com/NVIDIA/spark-rapids/issues/14429)|[FEA] Add iceberg 1.10.1 for spark 4.0|
|[#12071](https://github.com/NVIDIA/spark-rapids/issues/12071)|[FEA] Deletion vector read support with splits|
|[#13566](https://github.com/NVIDIA/spark-rapids/issues/13566)|[FEA] Enable Predicate Pushdown for MULTITHREADED reader in Delta Lake when dealing with Deletion Vectors|
|[#12576](https://github.com/NVIDIA/spark-rapids/issues/12576)|[FEA][DV] Implement Parquet+DV Scan using MULTIFILE* Parquet Reader|
|[#14238](https://github.com/NVIDIA/spark-rapids/issues/14238)|[FEA] Support read nested data type for iceberg.|
|[#13591](https://github.com/NVIDIA/spark-rapids/issues/13591)|[FEA] Support iceberg 1.10|
|[#14378](https://github.com/NVIDIA/spark-rapids/issues/14378)|[FEA] Support iceberg 1.9.2 in scala 2.12|
|[#14159](https://github.com/NVIDIA/spark-rapids/issues/14159)|[FEA] Add support for Apache Spark 3.5.8|
|[#14321](https://github.com/NVIDIA/spark-rapids/issues/14321)|[FEA] Support Spark 4.0.2|
|[#14276](https://github.com/NVIDIA/spark-rapids/issues/14276)|[FEA] Support BinaryType in GetArrayStructFields|

### Performance
|||
|:---|:---|
|[#14418](https://github.com/NVIDIA/spark-rapids/issues/14418)|Investigate performance of the DV-aware multi-threaded reader|
|[#14259](https://github.com/NVIDIA/spark-rapids/issues/14259)|Redundant filter handling for deletion vectors|

### Bugs Fixed
|||
|:---|:---|
|[#14704](https://github.com/NVIDIA/spark-rapids/issues/14704)|[BUG] `SpillablePartialHandle` should not increment the spilledToDisk counter if write is just shuffle write|
|[#14683](https://github.com/NVIDIA/spark-rapids/issues/14683)|[BUG] NDS-H SF1K single-node benchmark fails with java.io.IOException: No space left on device|
|[#14682](https://github.com/NVIDIA/spark-rapids/issues/14682)|[BUG] [DB-17.3 IT agaist v26.04.0] NoSuchMethodError on CatalogTable.copy in GpuCreateDataSourceTableAsSelectCommand|
|[#14607](https://github.com/NVIDIA/spark-rapids/issues/14607)|[BUG] Unity Catalog table scan fails with "Path must be absolute" on Databricks 17.3|
|[#14564](https://github.com/NVIDIA/spark-rapids/issues/14564)|[BUG] cuDF-based Delta DV reader returns incorrect results when NATIVE footer reader is used with split Parquet files|
|[#14168](https://github.com/NVIDIA/spark-rapids/issues/14168)|[BUG] `.agg(F.first()` brings inconsistency when using the CPU and GPU engines|
|[#14395](https://github.com/NVIDIA/spark-rapids/issues/14395)|[BUG] IllegalArgumentException: EmptyRelationExec not columnar in LeftAnti broadcast nested loop join with AQE|
|[#14511](https://github.com/NVIDIA/spark-rapids/issues/14511)|[BUG] test_delta_scan_split_with_DV_enabled_with_DVs failed assert 2 == 1|
|[#14368](https://github.com/NVIDIA/spark-rapids/issues/14368)|[BUG] Per-row retry in GpuRowToColumnarExec (#13842) may introduce noticeable overhead|
|[#14292](https://github.com/NVIDIA/spark-rapids/issues/14292)|[BUG] multithreaded read limit defaults to wrong size, ignores non-pinned off heap memory|
|[#14407](https://github.com/NVIDIA/spark-rapids/issues/14407)|[BUG] Iceberg integration tests fail with executor OOM (exit code 137) during GPU write operations|
|[#14512](https://github.com/NVIDIA/spark-rapids/issues/14512)|[BUG] UnsupportedClassVersionError for IcebergSparkSessionExtensions in spark-3.5.0 rocky9 cuda13 integration tests|
|[#14380](https://github.com/NVIDIA/spark-rapids/issues/14380)|[BUG] Intermittent failure on NDS trying to allocate host memory for shuffle|
|[#14536](https://github.com/NVIDIA/spark-rapids/issues/14536)|[BUG] CloseableTableSeqWithTargetSize.toString causes Java heap OOM during shuffle coalesce retry|
|[#14508](https://github.com/NVIDIA/spark-rapids/issues/14508)|[BUG] DB-17.3 Integration test pipeline hangs with grpc polling error|
|[#14487](https://github.com/NVIDIA/spark-rapids/issues/14487)|[BUG] Iceberg version detection may fail if a vendor build does not include properties behind IcebergBuild|
|[#13758](https://github.com/NVIDIA/spark-rapids/issues/13758)|[AutoSparkUT] AM-PM Timestamp Parsing Returns Wrong Hour When Hour Field is Missing|
|[#14452](https://github.com/NVIDIA/spark-rapids/issues/14452)|[BUG] spark 3.5.3 + iceberg 1.6.1 failed.|
|[#14472](https://github.com/NVIDIA/spark-rapids/issues/14472)|[BUG] Smoke test fails on Databricks-17.3|
|[#14474](https://github.com/NVIDIA/spark-rapids/issues/14474)|[BUG] Build failure: rapids-4-spark-iceberg-stub IcebergProviderImpl.scala references missing Spark classes in Databricks shim build|
|[#14462](https://github.com/NVIDIA/spark-rapids/issues/14462)|[BUG] Scala compilation fails: BloomFilter.create() deprecated method treated as fatal error in GpuBloomFilterAggregate|
|[#14110](https://github.com/NVIDIA/spark-rapids/issues/14110)|[AutoSparkUT]"SPARK-19650: An action on a Command should not trigger a Spark job" in SQLQuerySuite failed|
|[#14308](https://github.com/NVIDIA/spark-rapids/issues/14308)|[BUG][DBR 17.3] Integration test failures in join_test.py|
|[#14313](https://github.com/NVIDIA/spark-rapids/issues/14313)|[BUG][DBR 17.3] Integration test failures in parquet_test.py|
|[#14314](https://github.com/NVIDIA/spark-rapids/issues/14314)|[BUG][DBR 17.3] Integration test failures in parquet_write_test.py|
|[#14301](https://github.com/NVIDIA/spark-rapids/issues/14301)|[BUG] [DBR 17.3] Integration test failures in date_time_test.py|
|[#14309](https://github.com/NVIDIA/spark-rapids/issues/14309)|[BUG][DBR 17.3] Integration test failures in json_matrix_test.py|
|[#14310](https://github.com/NVIDIA/spark-rapids/issues/14310)|[BUG][DBR 17.3] Integration test failures in json_test.py|
|[#14312](https://github.com/NVIDIA/spark-rapids/issues/14312)|[BUG][DBR 17.3] Integration test failures in orc_write_test.py|
|[#14098](https://github.com/NVIDIA/spark-rapids/issues/14098)|[AutoSparkUT]"SPARK-6743: no columns from cache" in SQLQuerySuite failed|
|[#14116](https://github.com/NVIDIA/spark-rapids/issues/14116)|[AutoSparkUT]"normalize special floating numbers in subquery" in SQLQuerySuite failed|
|[#14286](https://github.com/NVIDIA/spark-rapids/issues/14286)|[BUG] Gap between C2R and R2C stream time|
|[#14442](https://github.com/NVIDIA/spark-rapids/issues/14442)|[BUG] java.lang.RuntimeException: Couldn't find _metadata thrown while running a delete command for Delta Lake tables|
|[#14449](https://github.com/NVIDIA/spark-rapids/issues/14449)|UCX shuffle mode broken on Spark 4.x: shuffle heartbeat manager not initialized due to SparkEnv.get returning null during DriverPlugin.init|
|[#14067](https://github.com/NVIDIA/spark-rapids/issues/14067)|[FEA] Agg push down not working for iceberg.|
|[#13757](https://github.com/NVIDIA/spark-rapids/issues/13757)|[AutoSparkUT] Trunc/Date_Trunc - Invalid Format String Handling|
|[#14425](https://github.com/NVIDIA/spark-rapids/issues/14425)|[BUG] Error: Shim 3xx listed in dyn.shim.excluded.releases in pom.xml not present in releases|
|[#14318](https://github.com/NVIDIA/spark-rapids/issues/14318)|[BUG][DBR 17.3] Integration test failures in udf_test.py|
|[#14304](https://github.com/NVIDIA/spark-rapids/issues/14304)|[BUG] [DBR 17.3] Integration test failures in explain_test.py|
|[#14307](https://github.com/NVIDIA/spark-rapids/issues/14307)|[BUG][DBR 17.3] Integration test failures in hive_delimited_text_test.py|
|[#14315](https://github.com/NVIDIA/spark-rapids/issues/14315)|[BUG][DBR 17.3] Integration test failures in prune_partition_column_test.py|
|[#14316](https://github.com/NVIDIA/spark-rapids/issues/14316)|[BUG][DBR 17.3] Integration test failures in schema_evolution_test.py|
|[#14300](https://github.com/NVIDIA/spark-rapids/issues/14300)|[BUG] [DBR 17.3] Integration test failures in csv_test.py|
|[#14117](https://github.com/NVIDIA/spark-rapids/issues/14117)|[AutoSparkUT]"SPARK-33677: LikeSimplification should be skipped if pattern contains any escapeChar" in SQLQuerySuite failed|
|[#14433](https://github.com/NVIDIA/spark-rapids/issues/14433)|[BUG] Multi-threaded reader for Delta Integration tests failing in premerge-CI|
|[#14317](https://github.com/NVIDIA/spark-rapids/issues/14317)|[BUG][DBR 17.3] Integration test failures in string_type_test.py|
|[#14302](https://github.com/NVIDIA/spark-rapids/issues/14302)|[BUG] [DBR 17.3] Integration test failures in dpp_test.py|
|[#14408](https://github.com/NVIDIA/spark-rapids/issues/14408)|[BUG] Iceberg integration tests fail with NoSuchMethodError: ContentFile.location() incompatible with Iceberg 1.6.1|
|[#14422](https://github.com/NVIDIA/spark-rapids/issues/14422)|[BUG] Fix FileScan canonicalization case FAILED: computeStats called before pushdown on DSv2 relation|
|[#14306](https://github.com/NVIDIA/spark-rapids/issues/14306)|[BUG][DBR 17.3] Integration test failures in hash_aggregate_test.py|
|[#14410](https://github.com/NVIDIA/spark-rapids/issues/14410)|[BUG] spark-rapids build is broken after iceberg 1.9.2 support change|
|[#14311](https://github.com/NVIDIA/spark-rapids/issues/14311)|[BUG][DBR 17.3] Integration test failures in map_test.py|
|[#14305](https://github.com/NVIDIA/spark-rapids/issues/14305)|[BUG][DBR 17.3] Integration test failures in generate_expr_test.py|
|[#14299](https://github.com/NVIDIA/spark-rapids/issues/14299)|[BUG][DBR 17.3] Integration test failures in array_test.py|
|[#14413](https://github.com/NVIDIA/spark-rapids/issues/14413)|[BUG] 17.3 runtime (scala2.13) deploy failed due to incorrect artifacts path|
|[#14365](https://github.com/NVIDIA/spark-rapids/issues/14365)|[BUG] Iceberg append test fails with IllegalArgumentException: Part of the plan is not columnar ShuffleExchangeExec on bucket-partitioned table|
|[#14361](https://github.com/NVIDIA/spark-rapids/issues/14361)|[BUG] many cases of sort_test and join_test fails unexpected GPU plans in spark 400+ w/ AQE enabled|
|[#14155](https://github.com/NVIDIA/spark-rapids/issues/14155)|[AutoSparkUT]"SPARK-34868: divide year-month interval by numeric" in ColumnExpressionSuite failed|
|[#14158](https://github.com/NVIDIA/spark-rapids/issues/14158)|[AutoSparkUT]"runtime error when the number of rows is greater than 1" in SubquerySuite failed|
|[#14154](https://github.com/NVIDIA/spark-rapids/issues/14154)|[AutoSparkUT]"assert_true" in ColumnExpressionSuite failed|
|[#14253](https://github.com/NVIDIA/spark-rapids/issues/14253)|[BUG] FileCache layer should also use RapidFileIO to access remote storage.|
|[#14355](https://github.com/NVIDIA/spark-rapids/issues/14355)|[BUG] cudf_udf tests test_group_agg/test_sql_group/test_window fail with IllegalArgumentException: Part of the plan is not columnar ShuffleExchangeExec (Spark 3.5.0)|
|[#14225](https://github.com/NVIDIA/spark-rapids/issues/14225)|[BUG] Some integration tests FAILED when AQE is on|
|[#14194](https://github.com/NVIDIA/spark-rapids/issues/14194)|[BUG] StackOverflowError MultiFileCloudPartitionReaderBase.readBuffersToBatch|

### PRs
|||
|:---|:---|
|[#14649](https://github.com/NVIDIA/spark-rapids/pull/14649)|[DOC] add missing release notes to 26.04 download page [skip ci]|
|[#14768](https://github.com/NVIDIA/spark-rapids/pull/14768)|Update changelog for the v26.04.2 release [skip ci]|
|[#14769](https://github.com/NVIDIA/spark-rapids/pull/14769)|[DOC] update download page for 26.04.2 [skip ci]|
|[#14714](https://github.com/NVIDIA/spark-rapids/pull/14714)|Shuffle bytes double count metric fix + tests to cover shuffle removal at unregister|
|[#14697](https://github.com/NVIDIA/spark-rapids/pull/14697)|Update changelog for the v26.04.1 release [skip ci]|
|[#14686](https://github.com/NVIDIA/spark-rapids/pull/14686)|[BUG] Fix unregister/remove path for wrapped shuffle resolver|
|[#14650](https://github.com/NVIDIA/spark-rapids/pull/14650)|[DOC] Fix configs.md example: drop -SNAPSHOT jar name and swap conGPUTask conf [skip ci]|
|[#14629](https://github.com/NVIDIA/spark-rapids/pull/14629)|[DOC] call out know issue 14574 in download page [skip ci]|
|[#14621](https://github.com/NVIDIA/spark-rapids/pull/14621)|Update changelog for the v26.04 release [skip ci]|
|[#14602](https://github.com/NVIDIA/spark-rapids/pull/14602)|Backport settings artifactory [skip ci]|
|[#14590](https://github.com/NVIDIA/spark-rapids/pull/14590)|Fix auto merge conflict 14589 [skip ci]|
|[#14569](https://github.com/NVIDIA/spark-rapids/pull/14569)|Update changelog for the v26.04 release [skip ci]|
|[#14585](https://github.com/NVIDIA/spark-rapids/pull/14585)|Update dependency version JNI, private, hybrid to 26.04.0|
|[#14565](https://github.com/NVIDIA/spark-rapids/pull/14565)|[DOC] Update download and archive pages for v26.04.0 release [skip ci]|
|[#14555](https://github.com/NVIDIA/spark-rapids/pull/14555)|Fix GPU first reduction state tracking|
|[#14562](https://github.com/NVIDIA/spark-rapids/pull/14562)|Disable AQE for Delta merge tests and delete test with Spark 4.0+|
|[#14549](https://github.com/NVIDIA/spark-rapids/pull/14549)|Fix splitability tests for the Delta scan with deletion vectors|
|[#14428](https://github.com/NVIDIA/spark-rapids/pull/14428)|Use per-batch retry block in R2C with lightweight OOM recovery|
|[#14476](https://github.com/NVIDIA/spark-rapids/pull/14476)|[DOC] update cuda13 related jars in download page [skip ci]|
|[#14537](https://github.com/NVIDIA/spark-rapids/pull/14537)|fix bounded retry logging for shuffle coalesce|
|[#14525](https://github.com/NVIDIA/spark-rapids/pull/14525)|Fix oom by correctly setting fanout|
|[#14518](https://github.com/NVIDIA/spark-rapids/pull/14518)|Enabled Databricks 17.3 tests and removed support for Databricks 12.2|
|[#14533](https://github.com/NVIDIA/spark-rapids/pull/14533)|Fix batched window passthrough for mixed ROWS windows|
|[#14509](https://github.com/NVIDIA/spark-rapids/pull/14509)|Fix integration test process hang on DB-17.3|
|[#14513](https://github.com/NVIDIA/spark-rapids/pull/14513)|Fix thread-safety issue in RapidsShuffleInternalManagerBase.unregisterShuffle|
|[#14488](https://github.com/NVIDIA/spark-rapids/pull/14488)|Enhance IcebergProbeImpl with jar source logging and version fallback|
|[#14515](https://github.com/NVIDIA/spark-rapids/pull/14515)|Fix ci problem caused by iceberg detect version.|
|[#14459](https://github.com/NVIDIA/spark-rapids/pull/14459)|Add support for iceberg 1.10.1 + spark 4.0.2|
|[#14406](https://github.com/NVIDIA/spark-rapids/pull/14406)|BloomFilter v2 support|
|[#14490](https://github.com/NVIDIA/spark-rapids/pull/14490)|Delay Parquet reader resource collection until close.|
|[#14495](https://github.com/NVIDIA/spark-rapids/pull/14495)|[AutoSparkUT] Fix AM-PM timestamp parsing when hour field is missing (issue #13758) [backport release/26.04]|
|[#14494](https://github.com/NVIDIA/spark-rapids/pull/14494)|Add IcebergProvider$ to dist/unshimmed-from-each-spark3xx.txt to fix classloader issue.|
|[#14489](https://github.com/NVIDIA/spark-rapids/pull/14489)|Skip delta lake tests for DB-17.3|
|[#14492](https://github.com/NVIDIA/spark-rapids/pull/14492)|Databricks run-tests: rsync test reports from scala2.13 for Spark 4.x|
|[#14464](https://github.com/NVIDIA/spark-rapids/pull/14464)|Fix oom of iceberg ci|
|[#14475](https://github.com/NVIDIA/spark-rapids/pull/14475)|Fix databricks build break caused by `NoIcebergProviderImpl`|
|[#14466](https://github.com/NVIDIA/spark-rapids/pull/14466)|Use long instead of int to track kudo buffer sizes and offsets in GpuShuffleCoalesce|
|[#14467](https://github.com/NVIDIA/spark-rapids/pull/14467)|Update doc for deletionVectors.predicatePushdown.enabled to note useMetadataRowIndex dependency [skip ci]|
|[#14468](https://github.com/NVIDIA/spark-rapids/pull/14468)|Fix compile break from BloomFilter.create deprecation|
|[#14460](https://github.com/NVIDIA/spark-rapids/pull/14460)|Enable the new DV-aware Delta reader by default|
|[#14398](https://github.com/NVIDIA/spark-rapids/pull/14398)|[AutoSparkUT] Fix CollectLimitExec GPU replacement for Command results (SPARK-19650)|
|[#14456](https://github.com/NVIDIA/spark-rapids/pull/14456)|Fix DB-17.3 integration tests in join_test.py|
|[#14435](https://github.com/NVIDIA/spark-rapids/pull/14435)|Add support for Coalesce reader for Delta Lake using cuDF deletion vector APIs|
|[#14270](https://github.com/NVIDIA/spark-rapids/pull/14270)|Add read support for nested data types in iceberg.|
|[#14400](https://github.com/NVIDIA/spark-rapids/pull/14400)|[AutoSparkUT] Re-enable 'normalize special floating numbers in subquery' test (issue #14116)|
|[#14450](https://github.com/NVIDIA/spark-rapids/pull/14450)|Fix `_metadata` column incorrectly pruned when nested fields are referenced|
|[#14448](https://github.com/NVIDIA/spark-rapids/pull/14448)|check rapids shuffle configured instead of available before heartbeat init|
|[#14436](https://github.com/NVIDIA/spark-rapids/pull/14436)|[AutoSparkUT] Fix trunc/date_trunc to return null for invalid format strings|
|[#14437](https://github.com/NVIDIA/spark-rapids/pull/14437)|Improve pytest-xdist load balancing by leveraging pytest-xdist worksteal mode|
|[#14426](https://github.com/NVIDIA/spark-rapids/pull/14426)|Fix dyn.shim.excluded.releases validation for scala2.13 POM|
|[#14427](https://github.com/NVIDIA/spark-rapids/pull/14427)|Fix DB-17.3 integration tests in udf_test.py|
|[#14421](https://github.com/NVIDIA/spark-rapids/pull/14421)|Fix integration tests caused due to file format detection and DataSource lookup for DB 17.3|
|[#14388](https://github.com/NVIDIA/spark-rapids/pull/14388)|[AutoSparkUT] Fix LIKE with invalid escape pattern to match CPU behavior|
|[#14434](https://github.com/NVIDIA/spark-rapids/pull/14434)|Skip test_delta_deletion_vector_multithreaded_combine_count_star on Databricks|
|[#14417](https://github.com/NVIDIA/spark-rapids/pull/14417)|Fix DB-17.3 integration test failure in string_type_test|
|[#14431](https://github.com/NVIDIA/spark-rapids/pull/14431)|Fix DPP test failures on DBR 17.3|
|[#14382](https://github.com/NVIDIA/spark-rapids/pull/14382)|Add support for multi-threaded reader for Delta using cuDF deletion vector APIs|
|[#14424](https://github.com/NVIDIA/spark-rapids/pull/14424)|[AutoSparkUT] Fix SPARK-33482 testRapids: use V1 source to avoid DSv2 computeStats guard|
|[#14401](https://github.com/NVIDIA/spark-rapids/pull/14401)|Support iceberg 1.10.1|
|[#14367](https://github.com/NVIDIA/spark-rapids/pull/14367)|[AutoSparkUT] Recover TIMESTAMP_MICROS test (issue #13760)|
|[#14376](https://github.com/NVIDIA/spark-rapids/pull/14376)|[AutoSparkUT] Add testRapids for SPARK-33482 FileScan canonicalization|
|[#14416](https://github.com/NVIDIA/spark-rapids/pull/14416)|Databricks shims for both Scala 2.12 and 2.13|
|[#14411](https://github.com/NVIDIA/spark-rapids/pull/14411)|Update pom and docs for jdk 17 switch|
|[#14399](https://github.com/NVIDIA/spark-rapids/pull/14399)|[AutoSparkUT] Reclassify ParquetEncodingSuite mixed encoding exclusion as ADJUST_UT|
|[#14414](https://github.com/NVIDIA/spark-rapids/pull/14414)|Deploy the Databricks 17.3 artifacts in the scala2.13/ directory [skip ci]|
|[#14360](https://github.com/NVIDIA/spark-rapids/pull/14360)|Add Databricks-17.3 support|
|[#14402](https://github.com/NVIDIA/spark-rapids/pull/14402)|[doc] Revert "Update index.md to change the name to Apache Spark Accelerated With cuDF"[skip ci]|
|[#14390](https://github.com/NVIDIA/spark-rapids/pull/14390)|Support iceberg 1.9.2 for scala 2.12|
|[#14396](https://github.com/NVIDIA/spark-rapids/pull/14396)|Add driver-compatible-relink-step for pre-merge CI|
|[#14393](https://github.com/NVIDIA/spark-rapids/pull/14393)|[doc]Update index.md to change the name to "Apache Spark Accelerated With cuDF"[skip ci]|
|[#14391](https://github.com/NVIDIA/spark-rapids/pull/14391)|Increase shallow clone depth of pre-merge CI|
|[#14379](https://github.com/NVIDIA/spark-rapids/pull/14379)|[AutoSparkUT] Forward GPU memory allocation properties to forked test JVM|
|[#14387](https://github.com/NVIDIA/spark-rapids/pull/14387)|Update docs for the v26.02.1 release [skip ci]|
|[#14349](https://github.com/NVIDIA/spark-rapids/pull/14349)|[AutoSparkUT] spark330: add SPARK-34212 Parquet decimal test and align ADJUST_UT test name keys|
|[#14366](https://github.com/NVIDIA/spark-rapids/pull/14366)|Disable AQE for more join and sort tests as they are failing with spark 400+|
|[#14369](https://github.com/NVIDIA/spark-rapids/pull/14369)|[AutoSparkUT] Make GPU memory allocation configurable for parallel UT execution|
|[#14374](https://github.com/NVIDIA/spark-rapids/pull/14374)|Add missing shim for Spark 358 for GpuParquetUtilsShims|
|[#14363](https://github.com/NVIDIA/spark-rapids/pull/14363)|[AutoSparkUT] Fix GpuDivideYMInterval to throw correct divide-by-zero exception|
|[#14347](https://github.com/NVIDIA/spark-rapids/pull/14347)|Add support for PERFILE reader using cuDF deletion vector APIs|
|[#14359](https://github.com/NVIDIA/spark-rapids/pull/14359)|Add support for Spark-3.5.8|
|[#14356](https://github.com/NVIDIA/spark-rapids/pull/14356)|[AutoSparkUT] Fix GpuScalarSubquery to throw IllegalStateException matching Spark|
|[#14364](https://github.com/NVIDIA/spark-rapids/pull/14364)|[AutoSparkUT] Fix GpuIf null predicate handling for side-effect expressions|
|[#14342](https://github.com/NVIDIA/spark-rapids/pull/14342)|Use `RapidsFileIO` for FileCache.|
|[#14357](https://github.com/NVIDIA/spark-rapids/pull/14357)|Temporarily disable AQE for some udf tests|
|[#14282](https://github.com/NVIDIA/spark-rapids/pull/14282)|Fix wrong config name in shuffle checksum fallback check|
|[#14345](https://github.com/NVIDIA/spark-rapids/pull/14345)|[DOC] Update shims.md to refer to Spark 3.3.0+ and 4.x[skip ci]|
|[#14344](https://github.com/NVIDIA/spark-rapids/pull/14344)|[Doc]Put design and shuffle-metrics docs under Developer Overview in nav in main branch[skip ci]|
|[#14323](https://github.com/NVIDIA/spark-rapids/pull/14323)|Enable AQE on majority of integration test cases|
|[#14332](https://github.com/NVIDIA/spark-rapids/pull/14332)|Support `Iterator[pandas.DataFrame]` in `GpuGroupedMapPandasUDF`|
|[#14334](https://github.com/NVIDIA/spark-rapids/pull/14334)|Add support for Spark-4.0.2|
|[#14329](https://github.com/NVIDIA/spark-rapids/pull/14329)|Refactor JSON path depth handling and update hash stack depth references|
|[#14330](https://github.com/NVIDIA/spark-rapids/pull/14330)|Remove sources for desupported shims 320, 321cdh, 322, 323, 324, 330cdh, 332cdh|
|[#14288](https://github.com/NVIDIA/spark-rapids/pull/14288)|Use dynamic shared buffer size in KudoSerializedBatchIterator to reduce memory waste|
|[#14298](https://github.com/NVIDIA/spark-rapids/pull/14298)|xfail test_get_json_object_quoted_question on Dataproc|
|[#14260](https://github.com/NVIDIA/spark-rapids/pull/14260)|Predicate pushdown for deletion vectors|
|[#14287](https://github.com/NVIDIA/spark-rapids/pull/14287)|Exclude PythonUDF cases in JoinSuite|
|[#14281](https://github.com/NVIDIA/spark-rapids/pull/14281)|Filter out blank lines when reading CSV|
|[#14284](https://github.com/NVIDIA/spark-rapids/pull/14284)|Remove the cycle between next() and readBuffersToBatch() in MultiFileCloudPartitionReaderBase|
|[#14280](https://github.com/NVIDIA/spark-rapids/pull/14280)|Exclude pythonUDF cases in SubquerySuite|
|[#14277](https://github.com/NVIDIA/spark-rapids/pull/14277)|Support BinaryType in GetArrayStructFields|
|[#14266](https://github.com/NVIDIA/spark-rapids/pull/14266)|Fetch the PRs for each commit in parallel to generate the CHANGELOG [skip ci]|
|[#14275](https://github.com/NVIDIA/spark-rapids/pull/14275)|Fix auto merge conflict 14274 [skip ci]|
|[#14237](https://github.com/NVIDIA/spark-rapids/pull/14237)|Shrink size of integration images and provide dedicated environment for cudf-udf cases [skip ci]|
|[#14173](https://github.com/NVIDIA/spark-rapids/pull/14173)|[AutoSparkUT] Add 3 Spark UT suites|
|[#14220](https://github.com/NVIDIA/spark-rapids/pull/14220)|resubmit shuffle manager v2 phase 2|
|[#14219](https://github.com/NVIDIA/spark-rapids/pull/14219)|Revert "Rapids shuffle manager V2 phase 2" [skip ci]|
|[#14090](https://github.com/NVIDIA/spark-rapids/pull/14090)|Rapids shuffle manager V2 phase 2 : skips the partial file merge if possible|
|[#14205](https://github.com/NVIDIA/spark-rapids/pull/14205)|[follow-up][test]add test for BroadcastExchangeExec should not reset metrics|
|[#14147](https://github.com/NVIDIA/spark-rapids/pull/14147)|Change calls to cuDF partitioning apis to account for the numRows offset|
|[#14162](https://github.com/NVIDIA/spark-rapids/pull/14162)|Avoid doing a redundant Final WindowGroupLimit|
|[#14200](https://github.com/NVIDIA/spark-rapids/pull/14200)|Update dependency version JNI, private, hybrid to 26.04.0-SNAPSHOT|
|[#14199](https://github.com/NVIDIA/spark-rapids/pull/14199)|Bump up version to 26.04 [skip ci]|


## Release 26.02

### Features
|||
|:---|:---|
|[#13381](https://github.com/NVIDIA/spark-rapids/issues/13381)|[FEA] Add support for iceberg partition calculation.|
|[#14137](https://github.com/NVIDIA/spark-rapids/issues/14137)|[FEA] Switch from Java 17 release to Java 8 target for Spark 411 shim.|
|[#14083](https://github.com/NVIDIA/spark-rapids/issues/14083)|[FEA][AUDIT][SPARK-52921][SQL] Specify outputPartitioning for UnionExec for same output partitoning as children operators|
|[#14056](https://github.com/NVIDIA/spark-rapids/issues/14056)|[FEA] Add support for Spark 4.1.1|
|[#13388](https://github.com/NVIDIA/spark-rapids/issues/13388)|[FEA] Add support for iceberg void transform.|
|[#13389](https://github.com/NVIDIA/spark-rapids/issues/13389)|[FEA] Add support for iceberg identity transform.|
|[#13382](https://github.com/NVIDIA/spark-rapids/issues/13382)|[FEA] Add support for iceberg bucket transform.|
|[#9080](https://github.com/NVIDIA/spark-rapids/issues/9080)|[FEA] Support sha2|
|[#13935](https://github.com/NVIDIA/spark-rapids/issues/13935)|[FEA] Add support for iceberg view.|
|[#14066](https://github.com/NVIDIA/spark-rapids/issues/14066)|[FEA] Set correct iceberg table property for spark rapids.|
|[#13750](https://github.com/NVIDIA/spark-rapids/issues/13750)|[FEA]Drop Spark 3.2.x support|
|[#13882](https://github.com/NVIDIA/spark-rapids/issues/13882)|[FEA] Support spark 3.5 + iceberg 1.9.2|

### Performance
|||
|:---|:---|
|[#14131](https://github.com/NVIDIA/spark-rapids/issues/14131)|[FEA] Enabled Kudo GPU reads by default|
|[#13715](https://github.com/NVIDIA/spark-rapids/issues/13715)|[FEA] Expand gpuSpillTime and gpuReadSpillTime metrics to include full spill operations|
|[#13812](https://github.com/NVIDIA/spark-rapids/issues/13812)|[PERF] Unnecessary data transformation steps in GPU aggregations|

### Bugs Fixed
|||
|:---|:---|
|[#14353](https://github.com/NVIDIA/spark-rapids/issues/14353)|[BUG] java.lang.NoSuchMethodError: org.apache.spark.sql.catalyst.catalog.CatalogTable of release artifacts in DB runtimes|
|[#14267](https://github.com/NVIDIA/spark-rapids/issues/14267)|[BUG] Spark 3.5.3 delta reads slower then 3.4.1|
|[#14262](https://github.com/NVIDIA/spark-rapids/issues/14262)|[BUG] NDS query66 unmatched results error in Spark 4.1.1 + ANSI run|
|[#14233](https://github.com/NVIDIA/spark-rapids/issues/14233)|[BUG] test_parquet_testing_valid_files for parquet-testing/data/null_list.parquet falls back|
|[#14197](https://github.com/NVIDIA/spark-rapids/issues/14197)|[BUG] LHA test fails with cudaErrorInvalidResourceHandle during CSV reading on L40S cluster|
|[#14215](https://github.com/NVIDIA/spark-rapids/issues/14215)|[BUG] Test Failure: SparkNumberFormatException - [CAST_INVALID_INPUT] The value '+1.2' of the type "STRING" cannot be cast to "INT" because it is malformed.|
|[#14218](https://github.com/NVIDIA/spark-rapids/issues/14218)|[BUG] Build errors on databricks with shuffle v2 phase 2|
|[#14134](https://github.com/NVIDIA/spark-rapids/issues/14134)|Change calls to cuDF partitioning apis to account for the numRows offset|
|[#14174](https://github.com/NVIDIA/spark-rapids/issues/14174)|OOM when a single shuffle partition exceeds 2GB in RapidsShuffleThreadedWriter|
|[#14201](https://github.com/NVIDIA/spark-rapids/issues/14201)|AB-BA deadlock between SpillableHostStore and SpillableHandle during shutdown|
|[#14196](https://github.com/NVIDIA/spark-rapids/issues/14196)|[BUG] Iceberg identity partition fallback tests failing after GPU support implementation|
|[#14099](https://github.com/NVIDIA/spark-rapids/issues/14099)|[BUG] IllegalStateException during Shuffle Write when Join result exceeds 2GB string limit.|
|[#14037](https://github.com/NVIDIA/spark-rapids/issues/14037)|[AUDIT] [SPARK-52962][SQL] BroadcastExchangeExec should not reset metrics|
|[#14188](https://github.com/NVIDIA/spark-rapids/issues/14188)|[BUG] JDK11 Nightly Build: DatasetSuite test failures for RelationalGroupedDataset toString format|
|[#7520](https://github.com/NVIDIA/spark-rapids/issues/7520)|[AUDIT][SPARK-42045][SQL] ANSI SQL mode: Round/Bround should return an error on tiny/small/big integer overflow|
|[#14179](https://github.com/NVIDIA/spark-rapids/issues/14179)|Merger thread can become zombie when task is killed, blocking subsequent tasks|
|[#14096](https://github.com/NVIDIA/spark-rapids/issues/14096)|[BUG] Window function tests fail with GPU/CPU string value mismatches in min aggregations in cuda13|
|[#13954](https://github.com/NVIDIA/spark-rapids/issues/13954)|[BUG] gpu kudo does not make its inputs spillable|
|[#14030](https://github.com/NVIDIA/spark-rapids/issues/14030)|[BUG] Iceberg GPU result is diff from CPU when doing merge|
|[#13365](https://github.com/NVIDIA/spark-rapids/issues/13365)|[BUG] NDS query57 completed with "IllegalArgumentException : Invalid kudo offset buffer content" error on dataproc|
|[#14092](https://github.com/NVIDIA/spark-rapids/issues/14092)|[BUG] Fix incorrect Iceberg-write row in supportedDataSource.csv‎|
|[#14075](https://github.com/NVIDIA/spark-rapids/issues/14075)|[BUG] Iceberg integration tests fail with pyspark.errors.exceptions.captured.UnsupportedOperationException: Creating a view is not supported by catalog: spark_catalog|
|[#14078](https://github.com/NVIDIA/spark-rapids/issues/14078)|[BUG] SizeInBytes metric display incorrect for data sizes exceeding TB|
|[#14025](https://github.com/NVIDIA/spark-rapids/issues/14025)|[BUG] Integration tests timeout on Dataproc 2.1-debian11: Job 0 exceeded 3600 second limit|
|[#13629](https://github.com/NVIDIA/spark-rapids/issues/13629)|[BUG] error using UCX shuffle with Spark 4.0|
|[#14057](https://github.com/NVIDIA/spark-rapids/issues/14057)|[BUG] Spark 4.0.0 master/worker startup failure: ClassNotFoundException and spark-class script error|
|[#14043](https://github.com/NVIDIA/spark-rapids/issues/14043)|[BUG] `test_avg_divide_by_zero` failed for OSS Spark 3.3.0  and across all Databricks runtime versions|
|[#13739](https://github.com/NVIDIA/spark-rapids/issues/13739)|[AutoSparkUT] Read row group containing both dictionary and plain encoded pages - Missing GPU verification test|
|[#13760](https://github.com/NVIDIA/spark-rapids/issues/13760)|[AutoSparkUT]DATE_FROM_UNIX_DATE test case in RapidsDateExpressionsSuite threw java.lang.ArithmeticException: integer overflow|
|[#13907](https://github.com/NVIDIA/spark-rapids/issues/13907)|[BUG] `join on` the condition `cast <row> to <boolean>` brings errors on the GPU engines|
|[#13953](https://github.com/NVIDIA/spark-rapids/issues/13953)|[BUG] Test Failure: SPARK-24788 RelationalGroupedDataset.toString missing 'type: GroupBy' in output spark330 JDK11|
|[#13914](https://github.com/NVIDIA/spark-rapids/issues/13914)|[BUG] An empty table  `crossJoin`  another table brings errors on the GPU engines|
|[#13765](https://github.com/NVIDIA/spark-rapids/issues/13765)|[AutoSparkUT] SPARK-38237 shuffle distribution test needs GPU-specific implementation|
|[#13892](https://github.com/NVIDIA/spark-rapids/issues/13892)|[BUG] CUDF UDF tests fail with kvikio symbol undefined error: _ZN6kvikio12RemoteHandle5preadEPvmmmPN2BS11thread_poolE 26.02 cudf-nightly|
|[#13899](https://github.com/NVIDIA/spark-rapids/issues/13899)|[BUG] Race condition in host-to-disk spill due to premature disk handle exposure|
|[#13820](https://github.com/NVIDIA/spark-rapids/issues/13820)|[BUG] NullPointerException - aggregate.TypedImperativeAggregate.merge when final agg on CPU|

### PRs
|||
|:---|:---|
|[#14554](https://github.com/NVIDIA/spark-rapids/pull/14554)|Fix coalesce tostring oom 26.02|
|[#14534](https://github.com/NVIDIA/spark-rapids/pull/14534)|[DOC] Add cuda13 jars release 2602 [skip ci]|
|[#14510](https://github.com/NVIDIA/spark-rapids/pull/14510)|Update changelog for the v26.02 release [skip ci]|
|[#14386](https://github.com/NVIDIA/spark-rapids/pull/14386)|Update changelog for the v26.02.1 release [skip ci]|
|[#14385](https://github.com/NVIDIA/spark-rapids/pull/14385)|hotfix release 2602.1 [skip ci]|
|[#14336](https://github.com/NVIDIA/spark-rapids/pull/14336)|Update changelog for the v26.02 release [skip ci]|
|[#14328](https://github.com/NVIDIA/spark-rapids/pull/14328)|Writing field id when writing iceberg's data file|
|[#14275](https://github.com/NVIDIA/spark-rapids/pull/14275)|Fix auto merge conflict 14274 [skip ci]|
|[#14255](https://github.com/NVIDIA/spark-rapids/pull/14255)|Update changelog for the v26.02 release [skip ci]|
|[#14254](https://github.com/NVIDIA/spark-rapids/pull/14254)|Update dependency version JNI, private, hybrid to 26.02.0|
|[#14271](https://github.com/NVIDIA/spark-rapids/pull/14271)|Fix combining small files when reading Delta tables using multi-threaded reader|
|[#14241](https://github.com/NVIDIA/spark-rapids/pull/14241)|[DOC] update for download page 2602 release [skip ci]|
|[#14264](https://github.com/NVIDIA/spark-rapids/pull/14264)|Fix GpuHashAggregateExec outputPartitioning for aliased grouping keys|
|[#14243](https://github.com/NVIDIA/spark-rapids/pull/14243)|[SPARK-54220] Xfail null_list.parquet for Spark 4.1.0+ due to array<void> inference|
|[#14226](https://github.com/NVIDIA/spark-rapids/pull/14226)|Disable RAPIDS Shuffle Manager when spark.shuffle.checksum.enabled is true|
|[#14230](https://github.com/NVIDIA/spark-rapids/pull/14230)|Fallback to CPU for hash joins with struct keys having different field names|
|[#14206](https://github.com/NVIDIA/spark-rapids/pull/14206)|Spark-4.1.1: Resolve integration tests in map_test.py and bloom_filter tests|
|[#14164](https://github.com/NVIDIA/spark-rapids/pull/14164)|Align GpuUnionExec with Spark 4.1's partitioner-aware union behavior|
|[#14120](https://github.com/NVIDIA/spark-rapids/pull/14120)|[FEA] Add support for Spark 4.1.1|
|[#14217](https://github.com/NVIDIA/spark-rapids/pull/14217)|Add tests for dml operations after schema evolution.|
|[#14175](https://github.com/NVIDIA/spark-rapids/pull/14175)|Fix OOM when shuffle partition exceeds 2GB in threaded writer|
|[#14202](https://github.com/NVIDIA/spark-rapids/pull/14202)|Fix AB-BA deadlock between SpillableHostStore and SpillableHandle during shutdown|
|[#14204](https://github.com/NVIDIA/spark-rapids/pull/14204)|Fix iceberg identity test failure.|
|[#14189](https://github.com/NVIDIA/spark-rapids/pull/14189)|BroadcastExchangeExec should not reset metrics|
|[#14192](https://github.com/NVIDIA/spark-rapids/pull/14192)|Fix JDK version diff in RelationalGroupedDataset|
|[#14183](https://github.com/NVIDIA/spark-rapids/pull/14183)|Support for Iceberg identity partitioning|
|[#14182](https://github.com/NVIDIA/spark-rapids/pull/14182)|Artifactory credentials for wget used in spark-premerge-build.sh|
|[#14180](https://github.com/NVIDIA/spark-rapids/pull/14180)|Fix merger thread deadlock when task is killed|
|[#14139](https://github.com/NVIDIA/spark-rapids/pull/14139)|Add withRetry to GpuBatchedBoundedWindowIterator|
|[#14166](https://github.com/NVIDIA/spark-rapids/pull/14166)|Fix failed cases due to Spark 41x changed the default mode from unsafe to safe|
|[#14170](https://github.com/NVIDIA/spark-rapids/pull/14170)|Update authorized users|
|[#14161](https://github.com/NVIDIA/spark-rapids/pull/14161)|Add in the proper output ordering and partitioning to GpuWindowLimitExec|
|[#13724](https://github.com/NVIDIA/spark-rapids/pull/13724)|rapids shuffle manager V2 phase 1: writer use as much memory as allowed and pipelined write|
|[#14157](https://github.com/NVIDIA/spark-rapids/pull/14157)|[AutoSparkUT]Add Dataset, DataFrameFunctions and ColumnExpression suites|
|[#14151](https://github.com/NVIDIA/spark-rapids/pull/14151)|[AutoSparkUT]Enable several Spark UT suites|
|[#14141](https://github.com/NVIDIA/spark-rapids/pull/14141)|[AutoSparkUT]Enable several UT Suites|
|[#14125](https://github.com/NVIDIA/spark-rapids/pull/14125)|enable GPU kudo reads by default|
|[#14003](https://github.com/NVIDIA/spark-rapids/pull/14003)|Add in basic GPU/CPU bridge operation|
|[#14130](https://github.com/NVIDIA/spark-rapids/pull/14130)|[AutoSparkUT]Add RapidsCollectionExpressionsSuite|
|[#13995](https://github.com/NVIDIA/spark-rapids/pull/13995)|Add a debug option to check if memory allocation is covered by retry framework|
|[#14031](https://github.com/NVIDIA/spark-rapids/pull/14031)|Fix Iceberg data corruption when meets null in the condition in merge process|
|[#14095](https://github.com/NVIDIA/spark-rapids/pull/14095)|Fix Scala 2.13 compilation warnings and enforce stricter checks|
|[#14035](https://github.com/NVIDIA/spark-rapids/pull/14035)|Allow for AST join build side selection and add some heuristics|
|[#14089](https://github.com/NVIDIA/spark-rapids/pull/14089)|Add length check for materializing to host memory buffer from DiskHandle.|
|[#14001](https://github.com/NVIDIA/spark-rapids/pull/14001)|Supports all types for Iceberg bucket transform|
|[#14093](https://github.com/NVIDIA/spark-rapids/pull/14093)|Fix incorrect Iceberg-write row in supportedDataSource.csv|
|[#14101](https://github.com/NVIDIA/spark-rapids/pull/14101)|Migrate pre-merge CI image usage to new artifactory instance|
|[#14100](https://github.com/NVIDIA/spark-rapids/pull/14100)|Add Spark version notice to generated documentation|
|[#14091](https://github.com/NVIDIA/spark-rapids/pull/14091)|[SparkUT]Fix a from-json case to expect a different exception|
|[#14094](https://github.com/NVIDIA/spark-rapids/pull/14094)|Fix compile error in `HashFunctions.scala`|
|[#14038](https://github.com/NVIDIA/spark-rapids/pull/14038)|[FEA] SHA-2 hash support.|
|[#14087](https://github.com/NVIDIA/spark-rapids/pull/14087)|Delete useless UT suites which run on CPU only|
|[#14086](https://github.com/NVIDIA/spark-rapids/pull/14086)|Remove the 3rd `DataType` parameter from all the calls to GpuColumnVector.from(GpuScalar, int, DataType)|
|[#14082](https://github.com/NVIDIA/spark-rapids/pull/14082)|Fix Iceberg view test failures in CICD|
|[#14070](https://github.com/NVIDIA/spark-rapids/pull/14070)|Kudo supports schema check when serializing batches|
|[#14080](https://github.com/NVIDIA/spark-rapids/pull/14080)|Set JDK 17 as the default for nightly builds across both scala2.12 and scala2.13|
|[#14079](https://github.com/NVIDIA/spark-rapids/pull/14079)|Fix metric display for data sizes exceeding TB (#14078)|
|[#14010](https://github.com/NVIDIA/spark-rapids/pull/14010)|support withRetry with split for GPU shuffle coalesce|
|[#14071](https://github.com/NVIDIA/spark-rapids/pull/14071)|[DOC] update supported spark versions [skip ci]|
|[#14033](https://github.com/NVIDIA/spark-rapids/pull/14033)|[BUG] Fix initialization order NPE for RapidsShuffleManager in UCX mode for Spark 4+|
|[#14042](https://github.com/NVIDIA/spark-rapids/pull/14042)|Add Iceberg view test|
|[#14058](https://github.com/NVIDIA/spark-rapids/pull/14058)|Update documentation to reflect the shims updates [skip ci]|
|[#14039](https://github.com/NVIDIA/spark-rapids/pull/14039)|Add support for docs generation in `buildall`|
|[#13975](https://github.com/NVIDIA/spark-rapids/pull/13975)|support withRetry with split for shuffle exchange exec base|
|[#14044](https://github.com/NVIDIA/spark-rapids/pull/14044)|Adds ignore_order for groupBy agg test that returns multiple rows|
|[#14026](https://github.com/NVIDIA/spark-rapids/pull/14026)|Add in the missing RmmSpark calls for the coalescing reader|
|[#14029](https://github.com/NVIDIA/spark-rapids/pull/14029)|Increase executor memory for iceberg tests to avoid OOM error [skip ci]|
|[#14022](https://github.com/NVIDIA/spark-rapids/pull/14022)|Add RapidsDateFunctionsSuite|
|[#13993](https://github.com/NVIDIA/spark-rapids/pull/13993)|Update plugin scala212 to build 330+ only|
|[#14024](https://github.com/NVIDIA/spark-rapids/pull/14024)|Update actions/setup-java@v5 [skip ci]|
|[#13986](https://github.com/NVIDIA/spark-rapids/pull/13986)|Add iceberg 1.9.2 support.|
|[#14008](https://github.com/NVIDIA/spark-rapids/pull/14008)|Fix auto merge conflict 14007 [skip ci]|
|[#13982](https://github.com/NVIDIA/spark-rapids/pull/13982)|Add parquet mixed-encodings test|
|[#13994](https://github.com/NVIDIA/spark-rapids/pull/13994)|[SparkUT]Add try-catch on dataframe.collect in UT framework|
|[#13997](https://github.com/NVIDIA/spark-rapids/pull/13997)|Add pmattione to blossom: Attempt 2  [skip ci]|
|[#13992](https://github.com/NVIDIA/spark-rapids/pull/13992)|Building scala213 plugin for spark350+|
|[#13987](https://github.com/NVIDIA/spark-rapids/pull/13987)|Add layer of indirection when converting expressions to the GPU|
|[#13981](https://github.com/NVIDIA/spark-rapids/pull/13981)|Add in support for getting SQL metrics from expressions|
|[#13983](https://github.com/NVIDIA/spark-rapids/pull/13983)|Support custom parallelism in non-default test modes [skip ci]|
|[#13964](https://github.com/NVIDIA/spark-rapids/pull/13964)|Fix a join where only a single column is used as a condition|
|[#13970](https://github.com/NVIDIA/spark-rapids/pull/13970)|Make the GPU UDF has different name than the CPU one|
|[#13933](https://github.com/NVIDIA/spark-rapids/pull/13933)|[DOC] fix dead link in testing page [skip ci]|
|[#13845](https://github.com/NVIDIA/spark-rapids/pull/13845)|Add a non strict mode for lore dump|
|[#13959](https://github.com/NVIDIA/spark-rapids/pull/13959)|[SparkUT]Check Java version to decide the expected string in one case of DataFrameAggregateSuite|
|[#13955](https://github.com/NVIDIA/spark-rapids/pull/13955)|[DOC] Update RapidsUDF output types with decimal 128 [skip ci]|
|[#13938](https://github.com/NVIDIA/spark-rapids/pull/13938)|Fix a special case in limit where it could return an empty batch with the wrong number of columns|
|[#13945](https://github.com/NVIDIA/spark-rapids/pull/13945)|Set WONT_FIX_ISSUE cases in RadpisDataFrameWindowFunctionsSuite|
|[#13947](https://github.com/NVIDIA/spark-rapids/pull/13947)|Fix auto merge conflict 13946 [skip ci]|
|[#13936](https://github.com/NVIDIA/spark-rapids/pull/13936)|Add testRapids case to match GPU execution in RapidsDataFrameWindowFunctionsSuite|
|[#13905](https://github.com/NVIDIA/spark-rapids/pull/13905)|Refine GpuTaskMetrics over SpillFrameWork|
|[#13931](https://github.com/NVIDIA/spark-rapids/pull/13931)|Use strict priority in conda process [skip ci]|
|[#13911](https://github.com/NVIDIA/spark-rapids/pull/13911)|[AutoSparkUT]Enable RapidsCsvExpressionsSuite & RapidsCSVInferSchemaSuite|
|[#13900](https://github.com/NVIDIA/spark-rapids/pull/13900)|fix race condition due to premature disk handle exposure|
|[#13902](https://github.com/NVIDIA/spark-rapids/pull/13902)|[AutoSparkUT]Add RapidsCsvSuite|
|[#13875](https://github.com/NVIDIA/spark-rapids/pull/13875)|Persist the bufConverter of TypedImperativeAggregate into LogicalPlan instead of PhysicalPlan|
|[#13883](https://github.com/NVIDIA/spark-rapids/pull/13883)|[AutoSparkUT]Enable several Spark UT suites|
|[#13887](https://github.com/NVIDIA/spark-rapids/pull/13887)|Fix auto merge conflict 13877 [skip ci]|
|[#13857](https://github.com/NVIDIA/spark-rapids/pull/13857)|Use shim to identify whether DataWriting is supported for LoRe|
|[#13819](https://github.com/NVIDIA/spark-rapids/pull/13819)|Add the missing spark 357 version to GpuWriteFilesUnsupportedVersions|
|[#13777](https://github.com/NVIDIA/spark-rapids/pull/13777)|[AutoSparkUT] Migrate DataFrameNaFunctionsSuite tests to RAPIDS|
|[#13796](https://github.com/NVIDIA/spark-rapids/pull/13796)|Update dependency version JNI, private, hybrid to 26.02.0-SNAPSHOT [skip ci]|
|[#13767](https://github.com/NVIDIA/spark-rapids/pull/13767)|[AutoSparkUT] Migrate DataFrameComplexTypeSuite tests to RAPIDS|
|[#13762](https://github.com/NVIDIA/spark-rapids/pull/13762)|[AutoSparkUT]Enable Spark UT DateExpressionsSuite|
|[#13795](https://github.com/NVIDIA/spark-rapids/pull/13795)|Bump up version to 26.02 [skip ci]|
|[#13790](https://github.com/NVIDIA/spark-rapids/pull/13790)|Use wildcard mark to import all Rapids test suites migrated from Apache Spark Suites|

