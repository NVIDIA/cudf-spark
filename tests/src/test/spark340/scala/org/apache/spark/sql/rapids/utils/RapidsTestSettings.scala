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

/*** spark-rapids-shim-json-lines
{"spark":["340"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.utils

// Import all Rapids test suites to avoid merge conflicts when multiple people add new suites
import org.apache.spark.sql.rapids.suites._

// Some settings' line length exceeds 100
// scalastyle:off line.size.limit

class RapidsTestSettings extends BackendTestSettings {

  enableSuite[RapidsApproximatePercentileQuerySuite]
    .exclude("SPARK-32908: maximum target error in percentile_approx", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/14635"))
  enableSuite[RapidsDataFrameReaderWriterSuite]
  enableSuite[RapidsBucketedReadWithoutHiveSupportSuite]
    .exclude("read partitioning bucketed tables with bucket pruning filters", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware bucket pruning assertions; P1"))
    .exclude("read non-partitioning bucketed tables with bucket pruning filters", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware bucket pruning assertions; P1"))
    .exclude("read partitioning bucketed tables having null in bucketing key", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware bucket pruning assertions; P1"))
    .exclude("bucket pruning support IsNaN", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware bucket pruning assertions; P1"))
    .exclude("read partitioning bucketed tables having composite filters", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware bucket pruning assertions; P1"))
    .exclude("read bucketed table without filters", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware bucketing assertions; P1"))
    .exclude("error if there exists any malformed bucket files", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: accept the equivalent GPU malformed-bucket exception family; P1"))
    .exclude("disable bucketing when the output doesn't contain all bucketing columns", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware bucketing assertions; P1"))
    .exclude("SPARK-29655 Read bucketed tables obeys spark.sql.shuffle.partitions", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: replace CPU SortMergeJoinExec assertion with a GPU join contract; P1"))
    .exclude("SPARK-32767 Bucket join should work if SHUFFLE_PARTITIONS larger than bucket number", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: replace CPU SortMergeJoinExec assertion with a GPU join contract; P1"))
    .exclude("bucket coalescing eliminates shuffle", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: replace CPU SortMergeJoinExec assertion with a GPU join contract; P1"))
    .exclude("bucket coalescing is applied when join expressions match with partitioning expressions", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15452; Recovery: add GPU scan-aware coalesced bucket assertions; P1"))
  enableSuite[RapidsDataFrameJoinSuite]
    .exclude("SPARK-24690 enables star schema detection even if CBO disabled", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/14653"))
  enableSuite[RapidsBroadcastJoinSuite]
    .exclude("unsafe broadcast hash join updates peak execution memory", WONT_FIX_ISSUE("CPU memory metric test; not applicable to GPU broadcast hash join execution."))
    .exclude("unsafe broadcast hash outer join updates peak execution memory", WONT_FIX_ISSUE("CPU memory metric test; not applicable to GPU broadcast hash join execution."))
    .exclude("unsafe broadcast left semi join updates peak execution memory", WONT_FIX_ISSUE("CPU memory metric test; not applicable to GPU broadcast hash join execution."))
    .exclude("SPARK-23192: broadcast hint should be retained after using the cached data", ADJUST_UT("Replaced by testRapids version that checks GpuBroadcastHashJoinExec."))
    .exclude("SPARK-23214: cached data should not carry extra hint info", ADJUST_UT("Replaced by testRapids version that checks GpuInMemoryTableScanExec and no GpuBroadcastHashJoinExec."))
    .exclude("Shouldn't change broadcast join buildSide if user clearly specified", ADJUST_UT("Replaced by testRapids version that checks GpuBroadcastHashJoinExec and supported GpuBroadcastNestedLoopJoinExec build-side choices."))
    .exclude("Shouldn't bias towards build right if user didn't specify", ADJUST_UT("Replaced by testRapids version that checks no-hint GpuBroadcastHashJoinExec and supported GpuBroadcastNestedLoopJoinExec build-side choices."))
    .exclude("broadcast join where streamed side's output partitioning is HashPartitioning", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15141"))
    .exclude("broadcast join where streamed side's output partitioning is PartitioningCollection", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15141"))
    .exclude("BroadcastHashJoinExec output partitioning scenarios for inner join", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15141"))
    .exclude("BroadcastHashJoinExec output partitioning size should be limited with a config", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15141"))
    .exclude("SPARK-37742: join planning shouldn't read invalid InMemoryRelation stats", ADJUST_UT("Replaced by testRapids version that checks GpuInMemoryTableScanExec and no GpuBroadcastHashJoinExec."))
  enableSuite[RapidsBroadcastJoinSuiteAE]
    .exclude("unsafe broadcast hash join updates peak execution memory", WONT_FIX_ISSUE("CPU memory metric test; not applicable to GPU broadcast hash join execution."))
    .exclude("unsafe broadcast hash outer join updates peak execution memory", WONT_FIX_ISSUE("CPU memory metric test; not applicable to GPU broadcast hash join execution."))
    .exclude("unsafe broadcast left semi join updates peak execution memory", WONT_FIX_ISSUE("CPU memory metric test; not applicable to GPU broadcast hash join execution."))
    .exclude("SPARK-23192: broadcast hint should be retained after using the cached data", ADJUST_UT("Replaced by testRapids version that checks GpuBroadcastHashJoinExec."))
    .exclude("SPARK-23214: cached data should not carry extra hint info", ADJUST_UT("Replaced by testRapids version that checks GpuInMemoryTableScanExec and no GpuBroadcastHashJoinExec."))
    .exclude("Shouldn't change broadcast join buildSide if user clearly specified", ADJUST_UT("Replaced by testRapids version that checks GpuBroadcastHashJoinExec and supported GpuBroadcastNestedLoopJoinExec build-side choices."))
    .exclude("Shouldn't bias towards build right if user didn't specify", ADJUST_UT("Replaced by testRapids version that checks no-hint GpuBroadcastHashJoinExec and supported GpuBroadcastNestedLoopJoinExec build-side choices."))
    .exclude("broadcast join where streamed side's output partitioning is HashPartitioning", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15141"))
    .exclude("broadcast join where streamed side's output partitioning is PartitioningCollection", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15141"))
    .exclude("BroadcastHashJoinExec output partitioning scenarios for inner join", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15141"))
    .exclude("BroadcastHashJoinExec output partitioning size should be limited with a config", KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/15141"))
    .exclude("SPARK-37742: join planning shouldn't read invalid InMemoryRelation stats", ADJUST_UT("Replaced by testRapids version that checks GpuInMemoryTableScanExec and no GpuBroadcastHashJoinExec."))
  enableSuite[RapidsDataFrameSelfJoinSuite]
  enableSuite[RapidsDataFrameWindowFramesSuite]
  enableSuite[RapidsDataFrameTimeWindowingSuite]
  enableSuite[RapidsDataFrameSessionWindowingSuite]
  enableSuite[RapidsDataFrameStatSuite]
  enableSuite[RapidsDatasetAggregatorSuite]
  enableSuite[RapidsArithmeticExpressionSuite]
  enableSuite[RapidsBitwiseExpressionsSuite]
  enableSuite[RapidsBloomFilterAggregateQuerySuite]
  enableSuite[RapidsComplexTypeSuite]
  enableSuite[RapidsConditionalExpressionSuite]
  enableSuite[RapidsCountMinSketchAggQuerySuite]
  enableSuite[RapidsCastSuite]
    .exclude("SPARK-35711: cast timestamp without time zone to timestamp with local time zone", WONT_FIX_ISSUE("https://issues.apache.org/jira/browse/SPARK-40851"))
    .exclude("SPARK-35719: cast timestamp with local time zone to timestamp without timezone", WONT_FIX_ISSUE("https://issues.apache.org/jira/browse/SPARK-40851"))
    .exclude("SPARK-35112: Cast string to day-time interval", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/10980"))
    .exclude("SPARK-35735: Take into account day-time interval fields in cast", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/10980"))
    .exclude("casting to fixed-precision decimals", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/11250"))
    .exclude("SPARK-32828: cast from a derived user-defined type to a base type", WONT_FIX_ISSUE("User-defined types are not supported"))
    .exclude("cast string to timestamp", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/blob/main/docs/compatibility.md#string-to-timestamp"))
    .exclude("cast string to date", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/10771"))
  enableSuite[RapidsColumnExpressionSuite]
    .exclude("input_file_name, input_file_block_start, input_file_block_length - HadoopRDD", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/14153"))
    .exclude("input_file_name, input_file_block_start, input_file_block_length - NewHadoopRDD", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/14153"))
  enableSuite[RapidsDataFrameAsOfJoinSuite]
  enableSuite[RapidsDataFrameComplexTypeSuite]
  enableSuite[RapidsDataFrameNaFunctionsSuite]
  enableSuite[RapidsDataFramePivotSuite]
  enableSuite[RapidsDataFrameSetOperationsSuite]
    .exclude("SPARK-37371: UnionExec should support columnar if all children support columnar", ADJUST_UT("CPU test uses CPU-specific node checks (InMemoryTableScanExec, UnionExec); GPU version implemented as testRapids() in RapidsDataFrameSetOperationsSuite"))
  enableSuite[RapidsDataFrameRangeSuite]
  enableSuite[RapidsCachedTableSuite]
    .exclude("Ensure accumulators to be cleared after GC when uncacheTable",
      ADJUST_UT("Replaced by testRapids version that checks both tables and retries GC after " +
        "draining query listeners. https://github.com/NVIDIA/cudf-spark/issues/15928. " +
        "The upstream source test is sensitive to GC and listener timing. Recovery trigger: " +
        "adopt a corrected source " +
        "test in a future Spark baseline; P2."))
    .exclude("InMemoryRelation statistics", ADJUST_UT("Replaced by testRapids version that checks cache statistics with RAPIDS cache serializer and GpuInMemoryTableScanExec."))
    .exclude("SPARK-19993 subquery with cached underlying relation", ADJUST_UT("Replaced by testRapids version that checks cached subquery reuse with recursive GpuInMemoryTableScanExec nodes."))
    .exclude("SPARK-36120: Support cache/uncache table with TimestampNTZ type", ADJUST_UT("Replaced by testRapids version that checks TimestampNTZ cache correctness with RAPIDS cache stats."))
  enableSuite[RapidsDatasetCacheSuite]
    .exclude("SPARK-24613 Cache with UDF could not be matched with subsequent dependent caches", ADJUST_UT("Replaced by testRapids version that checks dependent cache matching with RAPIDS cache scans."))
    .exclude("SPARK-24596 Non-cascading Cache Invalidation - verify cached data reuse", ADJUST_UT("Replaced by testRapids version that checks non-cascading cache invalidation reuses loaded cached data without re-evaluating the UDF."))
    .exclude("SPARK-26708 Cache data and cached plan should stay consistent", ADJUST_UT("Replaced by testRapids version that checks loaded and unloaded dependent caches keep consistent cached plans under RAPIDS."))
  enableSuite[RapidsDataFrameTungstenSuite]
  enableSuite[RapidsDataFrameImplicitsSuite]
  enableSuite[RapidsDataFrameWriterV2Suite]
  enableSuite[RapidsDataFrameCallbackSuite]
    .exclude("get numRows metrics by callback",
      ADJUST_UT("Replaced by a testRapids version that locates numOutputRows across the GPU " +
        "plan instead of assuming a CPU WholeStageCodegen root. Original contract: " +
        "https://github.com/apache/spark/blob/v3.3.0/sql/core/src/test/scala/org/apache/" +
        "spark/sql/util/DataFrameCallbackSuite.scala#L98-L130; P1."))
    .exclude("execute callback functions for DataFrameWriter",
      ADJUST_UT("Replaced by a testRapids version that identifies callback commands by type " +
        "instead of fixed positions. Original contract: https://github.com/apache/spark/blob/" +
        "v3.3.0/sql/core/src/test/scala/org/apache/spark/sql/util/" +
        "DataFrameCallbackSuite.scala#L181-L238; P1."))
    .exclude("get observable metrics by callback",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/14152. Recovery trigger: " +
        "CollectMetricsExec aggregation expressions no longer fail GPU override tagging; P0."))
    .exclude("SPARK-35296: observe should work even if a task contains multiple partitions",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/14152. Recovery trigger: " +
        "CollectMetricsExec supports multi-partition observation under RAPIDS; P0."))
    .exclude("SPARK-35695: get observable metrics with persist by callback",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/14152. Recovery trigger: " +
        "CollectMetricsExec supports persisted observations under RAPIDS; P0."))
    .exclude("SPARK-35695: get observable metrics with adaptive execution by callback",
      KNOWN_ISSUE("https://github.com/NVIDIA/cudf-spark/issues/14152. Recovery trigger: " +
        "CollectMetricsExec supports adaptive observations under RAPIDS; P0."))
  enableSuite[RapidsDataSourceV2DataFrameSuite]
  enableSuite[RapidsBucketedWriteWithoutHiveSupportSuite]
  enableSuite[RapidsCreateTableAsSelectSuite]
  enableSuite[RapidsFileSourceCharVarcharDDLTestSuite]
  enableSuite[RapidsDSV2CharVarcharDDLTestSuite]
  enableSuite[RapidsDataSourceV2DataFrameSessionCatalogSuite]
  enableSuite[RapidsBinaryFileFormatSuite]
    .exclude("BinaryFileFormat methods",
      ADJUST_UT("https://github.com/NVIDIA/cudf-spark/issues/15552. " +
        "Recovery trigger: add equivalent query-level RAPIDS coverage or a GPU-owned hook; P2."))
    .exclude("createFilterFunction",
      ADJUST_UT("https://github.com/NVIDIA/cudf-spark/issues/15552. " +
        "Recovery trigger: add equivalent query-level RAPIDS coverage or a GPU-owned hook; P2."))
    .exclude("buildReader",
      ADJUST_UT("https://github.com/NVIDIA/cudf-spark/issues/15552. " +
        "Recovery trigger: add equivalent query-level RAPIDS coverage or a GPU-owned hook; P2."))
    .exclude("column pruning",
      ADJUST_UT("https://github.com/NVIDIA/cudf-spark/issues/15552. " +
        "Recovery trigger: add equivalent query-level RAPIDS coverage or a GPU-owned hook; P2."))
    .exclude("column pruning - non-readable file",
      ADJUST_UT("https://github.com/NVIDIA/cudf-spark/issues/15552. " +
        "Recovery trigger: replace the chmod-based unreadability setup with filesystem-independent " +
        "fault injection while preserving query-level count coverage; P2."))
  enableSuite[RapidsDataFrameWindowFunctionsSuite]
    .exclude("Window spill with more than the inMemoryThreshold and spillThreshold", WONT_FIX_ISSUE("GPU implementation doesn't respect the inMemoryThreshold and spillThreshold"))
    .exclude("SPARK-21258: complex object in combination with spilling", WONT_FIX_ISSUE("GPU implementation doesn't respect the inMemoryThreshold and spillThreshold"))
    .exclude("SPARK-38237: require all cluster keys for child required distribution for window query", ADJUST_UT("Replaced by testRapids version for GPU execution"))
  enableSuite[RapidsComplexTypesSuite]
  enableSuite[RapidsCSVSuite]
    .exclude("nullable fields with user defined null value of \"null\"", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/13893"))
    .exclude("empty fields with user defined empty values", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/13894"))
    .exclude("save csv with empty fields with user defined empty values", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/13895"))
    .exclude("SPARK-24329: skip lines with comments, and one or multiple whitespaces", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/13896"))
    .exclude("SPARK-23786: warning should be printed if CSV header doesn't conform to schema", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/13897"))
    .exclude("SPARK-33566: configure UnescapedQuoteHandling to parse unescaped quotes and unescaped delimiter data correctly", KNOWN_ISSUE("https://github.com/NVIDIA/spark-rapids/issues/13901"))
  enableSuite[RapidsCsvExpressionsSuite]
    .exclude("unsupported mode", ADJUST_UT("Replaced by a testRapids case which changed the expectation of SparkException instead of TestFailedException"))
  enableSuite[RapidsCsvFunctionsSuite]
  enableSuite[RapidsCTEInlineSuiteAEOff]
  enableSuite[RapidsCTEInlineSuiteAEOn]
  enableSuite[RapidsRowDataSourceStrategySuite]
  enableSuite[RapidsHashAggregationQuerySuite]
  enableSuite[RapidsApproxCountDistinctForIntervalsQuerySuite]
    .exclude("SPARK-37138: Support Ansi Interval type in ApproxCountDistinctForIntervals",
      ADJUST_UT("Replaced by testRapids coverage of both interval types, nonempty buckets, and GPU-to-CPU aggregate fallback. See https://github.com/NVIDIA/cudf-spark/pull/16972#discussion_r4626137888."))
  enableSuite[RapidsHashUDAQuerySuite]
}
// scalastyle:on line.size.limit
