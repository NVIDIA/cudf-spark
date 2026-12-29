# Copyright (c) 2024-2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from uuid import UUID

import pyspark.sql.functions as f
import pytest

from conftest import is_databricks_runtime
from delta_lake_merge_common import *
from marks import *
from parquet_test_utils import parquet_row_group_midpoints
from pyspark.sql.types import *
from spark_session import is_databricks_version, is_databricks173_or_later, spark_version


def supports_databricks_delta_low_shuffle_merge():
    # Keep the runtime list explicit: later DBR versions need their own compatibility checks.
    # The strict GPU-plan and fallback assertions below validate the enabled runtime paths.
    return is_databricks_version(17, 3) or is_databricks_version(18, 3)


delta_merge_enabled_conf = copy_and_update(delta_writes_enabled_conf,
                                           {"spark.rapids.sql.command.MergeIntoCommand": "true",
                            "spark.rapids.sql.command.MergeIntoCommandEdge": "true",
                            "spark.rapids.sql.delta.lowShuffleMerge.enabled": "true",
                            "spark.rapids.sql.test.delta.lowShuffleMerge.failOnFallback": "true",
                            # Record no-op CPU MERGEs so history contains counters to compare.
                            "spark.databricks.delta.skipRecordingEmptyCommits": "false",
                            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
                            "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled":
                                "true"})


# AUTO routing is covered by the focused DV-settings and multiple-row-group tests below.
low_shuffle_merge_reader_types = [
    "PERFILE",
    pytest.param(
        "MULTITHREADED",
        marks=pytest.mark.skipif(
            not supports_databricks_delta_low_shuffle_merge(),
            reason="Multithreaded low shuffle merge requires DBR 17.3/18.3")),
    pytest.param(
        "COALESCING",
        marks=pytest.mark.skipif(
            not supports_databricks_delta_low_shuffle_merge(),
            reason="Coalescing low shuffle merge requires DBR 17.3/18.3"))]


def _delta_merge_conf(reader_type):
    return copy_and_update(
        delta_merge_enabled_conf,
        {"spark.rapids.sql.format.parquet.reader.type": reader_type})


def supports_delta_low_shuffle_merge():
    return supports_databricks_delta_low_shuffle_merge() or \
        (not is_databricks_runtime() and spark_version().startswith("3.4"))


_INSERT_KEY_OFFSET = 1 << 40

# When skipping leaves no target file, or the source matches no target row, AQE replaces the low
# shuffle MERGE's aggregation of the touched rows over the empty join with an EmptyRelationExec,
# which has no GPU version.
_EMPTY_JOIN_CPU_EXECS = ("EmptyRelationExec",)


def _latest_merge_metrics(spark, path):
    history = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
        .where("operation = 'MERGE'").orderBy("version", ascending=False).first()
    assert history is not None, f"No MERGE counters recorded for {path}"
    return history["operationMetrics"]


def _merge_counters(spark, path):
    metrics = _latest_merge_metrics(spark, path)
    # Compare only logical row counts; copied/output rows depend on which files are rewritten.
    row_counters = ["numSourceRows", "numTargetRowsInserted", "numTargetRowsUpdated",
                    "numTargetRowsDeleted"]
    if supports_databricks_delta_low_shuffle_merge():
        row_counters += ["numTargetRowsMatchedUpdated", "numTargetRowsMatchedDeleted",
                         "numTargetRowsNotMatchedBySourceUpdated",
                         "numTargetRowsNotMatchedBySourceDeleted"]

    return {key: int(metrics[key]) for key in row_counters}


def _merge_write_metrics(dvs_added=0, rows_copied=None):
    """Expected GPU MERGE write metrics; rows_copied is checked only when given."""
    expected = {"numTargetDeletionVectorsAdded": dvs_added,
                "numTargetDeletionVectorsRemoved": 0,
                "numTargetDeletionVectorsUpdated": 0}
    if rows_copied is not None:
        expected["numTargetRowsCopied"] = rows_copied
    return expected


def _assert_collect_with_counters(do_merge, data_path, conf, expect_write=True,
                                  expected_gpu_classes=None,
                                  expected_command="GpuLowShuffleMergeCommand",
                                  expected_write_metrics=None,
                                  expected_command_metrics=None,
                                  captured_plans_out=None, source_rows=None):
    """Compares the CPU and GPU results and logical counters of a MERGE that must run as
    `expected_command`. Without `expect_write` the GPU MERGE must plan no Delta write, and on
    Databricks its commit must add and remove no file. With `source_rows`, the GPU's
    numSourceRows must be that many, and the CPU's is not compared: the Databricks CPU MERGE
    reports 0 for some MERGEs."""
    cpu_result = with_cpu_session(lambda spark: do_merge(spark, data_path + "/CPU"), conf=conf)
    plans = captured_plans_out if captured_plans_out is not None else []
    # Without a write the GPU command still runs, and plans no write.
    gpu_result = assert_rapids_delta_write(
        lambda spark: do_merge(spark, data_path + "/GPU"), conf=conf,
        required_gpu_classes=delta_write if expect_write else [],
        expected_command=expected_command,
        expected_classes=expected_gpu_classes, require_non_empty=True,
        captured_plans_out=plans)
    if not expect_write:
        callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        assert not any(callback.contains(plan, cls) for plan in plans for cls in delta_write), \
            "The GPU MERGE planned a write"
    assert_equal(cpu_result, gpu_result)
    cpu_metrics, gpu_metrics = [
        with_cpu_session(lambda spark, run=run: _merge_counters(spark, data_path + "/" + run),
                         conf=conf)
        for run in ["CPU", "GPU"]]
    if source_rows is not None:
        cpu_source_rows = cpu_metrics.pop("numSourceRows")
        gpu_source_rows = gpu_metrics.pop("numSourceRows")
        assert gpu_source_rows == source_rows, \
            f"GPU numSourceRows {gpu_source_rows}, not {source_rows} (CPU {cpu_source_rows})"
    assert cpu_metrics == gpu_metrics, f"CPU {cpu_metrics} vs GPU {gpu_metrics}"
    if is_databricks173_or_later():
        if expect_write:
            expected = expected_write_metrics or _merge_write_metrics()
        else:
            expected = dict(_merge_write_metrics(), numTargetFilesAdded=0, numTargetFilesRemoved=0)
            merges = with_cpu_session(
                lambda spark: merge_commits(spark, data_path + "/GPU"), conf=conf)
            assert merges, "The GPU MERGE recorded no commit"
            files = [action for action in merges[-1] if "add" in action or "remove" in action]
            assert not files, f"The GPU MERGE changed files without a write: {files}"
        metrics = with_cpu_session(
            lambda spark: _latest_merge_metrics(spark, data_path + "/GPU"), conf=conf)
        actual = {key: int(metrics[key]) for key in expected}
        assert actual == expected, f"GPU MERGE write metrics {actual}, expected {expected}"
        if expected_command_metrics:
            command_nodes = [
                node for plan in plans for node in collect_plan_nodes(plan)
                if node.nodeName().startswith(f"GpuExecute {expected_command}")]
            assert command_nodes, f"{expected_command} was not captured"
            actual_cmd = {key: plan_metric(command_nodes[-1], key)
                          for key in expected_command_metrics}
            assert actual_cmd == expected_command_metrics, \
                f"GPU command metrics {actual_cmd}, expected {expected_command_metrics}"


@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_low_shuffle_merge(),
                    reason="Low Shuffle Merge requires Delta Lake 2.4 or DBR 17.3/18.3")
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("reader_type", ["PERFILE"], ids=idfn)
@pytest.mark.xfail(is_databricks_version(18, 3), run=False,
                   reason="https://github.com/NVIDIA/cudf-spark/issues/16685")
def test_delta_low_shuffle_merge_when_gpu_file_scan_override_failed(spark_tmp_path,
                                                                    spark_tmp_table_factory,
                                                                    use_cdf, num_slices, reader_type):
    # Need to eliminate duplicate keys in the source table otherwise update semantics are ambiguous
    src_table_func = lambda spark: two_col_df(spark, int_gen, string_gen, num_slices=num_slices).groupBy("a").agg(f.max("b").alias("b"))
    dest_table_func = lambda spark: two_col_df(spark, int_gen, string_gen, seed=1, num_slices=num_slices)
    merge_sql = "MERGE INTO {dest_table} USING {src_table} ON {dest_table}.a == {src_table}.a" \
                " WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"

    # This falls back before low-shuffle reader selection, so one reader mode is sufficient.
    conf = copy_and_update(_delta_merge_conf(reader_type),
                           {
                               "spark.rapids.sql.exec.FileSourceScanExec": "false",
                               "spark.rapids.sql.test.delta.lowShuffleMerge.failOnFallback": "false",
                               # Disable auto broadcast join due to this issue:
                               # https://github.com/NVIDIA/spark-rapids/issues/10973
                               "spark.sql.autoBroadcastJoinThreshold": "-1"
                            })
    assert_delta_sql_merge_collect(spark_tmp_path, spark_tmp_table_factory, use_cdf, False,
                                   src_table_func, dest_table_func, merge_sql, False, conf=conf,
                                   assert_func=_assert_collect_with_counters)



@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_low_shuffle_merge(),
                    reason="Low Shuffle Merge requires Delta Lake 2.4 or DBR 17.3/18.3")
@pytest.mark.parametrize("table_ranges", [(range(20), range(10)),  # partial insert of source
                                          (range(5), range(5)),  # no-op insert
                                          (range(10), range(20, 30))  # full insert of source
                                          ], ids=idfn)
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [None, ["a"], ["b"], ["a", "b"]], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("reader_type", ["PERFILE"], ids=idfn)
def test_delta_merge_not_match_insert_only(spark_tmp_path, spark_tmp_table_factory, table_ranges,
                                           use_cdf, partition_columns, num_slices, reader_type):
    # Insert-only MERGE bypasses low-shuffle discovery and rewrite.
    do_test_delta_merge_not_match_insert_only(spark_tmp_path, spark_tmp_table_factory,
                                              table_ranges, use_cdf, False, partition_columns,
                                              num_slices, False, _delta_merge_conf(reader_type),
                                              assert_func=_assert_collect_with_counters)

# AQE can replace a no-match join with its row-based EmptyRelationExec.
@allow_non_gpu("EmptyRelationExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_low_shuffle_merge(),
                    reason="Low Shuffle Merge requires Delta Lake 2.4 or DBR 17.3/18.3")
@pytest.mark.parametrize("table_ranges", [(range(10), range(20)),  # partial delete of target
                                          (range(5), range(5)),  # full delete of target
                                          (range(10), range(20, 30))  # no-op delete
                                          ], ids=idfn)
@pytest.mark.parametrize("use_cdf", [pytest.param(True, marks=pytest.mark.xfail(
    not supports_databricks_delta_low_shuffle_merge(),
    reason="https://github.com/NVIDIA/spark-rapids/issues/13552")), False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [None, ["a"], ["b"], ["a", "b"]], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
def test_delta_merge_match_delete_only(spark_tmp_path, spark_tmp_table_factory, table_ranges,
                                       use_cdf, partition_columns, num_slices, reader_type):
    src_range, dest_range = table_ranges
    # Without a matched row the Databricks low shuffle MERGE touches no file and skips its write.
    expect_write = bool(set(src_range) & set(dest_range)) or \
        not supports_databricks_delta_low_shuffle_merge()
    do_test_delta_merge_match_delete_only(spark_tmp_path, spark_tmp_table_factory, table_ranges,
                                          use_cdf, False, partition_columns, num_slices, False,
                                          _delta_merge_conf(reader_type),
                                          assert_func=_assert_collect_with_counters,
                                          expect_write=expect_write)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_low_shuffle_merge(),
                    reason="Low Shuffle Merge requires Delta Lake 2.4 or DBR 17.3/18.3")
@pytest.mark.parametrize("use_cdf", [pytest.param(True, marks=pytest.mark.xfail(
    not supports_databricks_delta_low_shuffle_merge(),
    reason="https://github.com/NVIDIA/spark-rapids/issues/13552")), False], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
def test_delta_merge_standard_upsert(spark_tmp_path, spark_tmp_table_factory, use_cdf, num_slices, reader_type):
    do_test_delta_merge_standard_upsert(spark_tmp_path, spark_tmp_table_factory, use_cdf, False,
                                        num_slices, False, _delta_merge_conf(reader_type),
                                        assert_func=_assert_collect_with_counters)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle second source scan regression")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
@pytest.mark.parametrize("reader_type", ["PERFILE", "MULTITHREADED", "COALESCING", "AUTO"], ids=idfn)
def test_delta_low_shuffle_merge_counts_second_source_scan(
        spark_tmp_path, spark_tmp_table_factory, use_cdf, reader_type):
    conf = copy_and_update(_delta_merge_conf(reader_type), {
        "spark.databricks.delta.merge.failIfSourceChanged": "true",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false"})
    source_path = spark_tmp_path + "/SOURCE"

    def setup_source(spark):
        gen_df(spark, [("id", RepeatSeqGen(list(range(128)), data_type=LongType()))],
               length=128, num_slices=2).withColumn("v", f.col("id").cast("string")) \
            .write.format("delta").save(source_path)

    with_cpu_session(setup_source, conf=conf)

    def src_table_func(spark):
        return read_delta_path(spark, source_path)

    def dest_table_func(spark):
        # Each matching source row updates two target rows. Other source rows are unmatched,
        # so counting after the left outer join would overcount source rows.
        return gen_df(spark, [("skey", RepeatSeqGen(list(range(128)), data_type=LongType()))],
                      length=128, num_slices=1) \
            .withColumn("id", (f.floor(f.col("skey") / 2) * 4).cast("long")) \
            .withColumn("v", f.lit("old"))

    merge_sql = ("MERGE INTO {dest_table} t USING {src_table} s ON t.id <=> s.id "
                 "WHEN MATCHED THEN UPDATE SET t.v = s.v "
                 "WHEN NOT MATCHED THEN INSERT (skey, id, v) VALUES (s.id, s.id, s.v)")

    # Without NOT MATCHED BY SOURCE, the non-nullable source marker can be pruned.
    # failIfSourceChanged makes a pruned or miscounted second scan fail the merge.
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False,
        conf=conf, assert_func=_assert_collect_with_counters)


@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 reader routing")
@pytest.mark.parametrize("reader_type", ["PERFILE", "MULTITHREADED", "COALESCING", "AUTO"], ids=idfn)
@pytest.mark.parametrize("dv_predicate_pushdown,use_metadata_row_index",
                         [(True, True), (False, True), (True, False), (False, False)], ids=idfn)
def test_delta_low_shuffle_merge_rewrite_with_dv_settings(
        spark_tmp_path, spark_tmp_table_factory, reader_type,
        dv_predicate_pushdown, use_metadata_row_index):
    conf = copy_and_update(_delta_merge_conf(reader_type), {
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled":
            str(dv_predicate_pushdown),
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex":
            str(use_metadata_row_index),
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false"})

    def dest_table_func(spark):
        return gen_df(spark, [("id", RepeatSeqGen(list(range(100)), data_type=LongType()))],
                      length=100, num_slices=1).withColumn("value", f.col("id"))

    def src_table_func(spark):
        return gen_df(spark, [("id", RepeatSeqGen(list(range(15)), data_type=LongType()))],
                      length=15, num_slices=1).withColumn("value", f.col("id") + 1000)

    def assert_merge(do_merge, data_path, merge_conf, expect_write=True):
        expected_gpu_classes = None
        if not (dv_predicate_pushdown and use_metadata_row_index):
            with pytest.raises(Exception, match="Low shuffle merge unexpectedly fell back"):
                with_gpu_session(lambda spark: do_merge(spark, data_path + "/GPU"),
                                 conf=merge_conf)
            merge_conf = copy_and_update(merge_conf, {
                "spark.rapids.sql.test.delta.lowShuffleMerge.failOnFallback": "false"})
            expected_gpu_classes = ["GpuRapidsProcessDeltaMergeJoinExec"]
        _assert_collect_with_counters(
            do_merge, data_path, merge_conf, expect_write=expect_write,
            expected_gpu_classes=expected_gpu_classes)

    # Disabled native DV processing must use classic GPU MERGE for every reader mode.
    # Updating 15 rows must leave the same 100-row final table on CPU and GPU.
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql="MERGE INTO {dest_table} t USING {src_table} s ON t.id = s.id "
                  "WHEN MATCHED THEN UPDATE SET t.value = s.value",
        compare_logs=False, conf=conf, assert_func=assert_merge)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 reader routing")
@pytest.mark.parametrize("reader_type", ["MULTITHREADED", "COALESCING", "AUTO"], ids=idfn)
@pytest.mark.parametrize("metadata_only", [False, True], ids=idfn)
@pytest.mark.parametrize("use_chunked_reader", [False, True], ids=idfn)
@pytest.mark.parametrize("footer_type", ["JAVA", "NATIVE"], ids=idfn)
def test_delta_low_shuffle_merge_multiple_row_groups(
        spark_tmp_path, spark_tmp_table_factory, reader_type, metadata_only, use_chunked_reader,
        footer_type):
    conf = copy_and_update(_delta_merge_conf(reader_type), {
        "spark.rapids.sql.reader.chunked": str(use_chunked_reader).lower(),
        "spark.rapids.sql.format.parquet.reader.footer.type": footer_type,
        "spark.rapids.sql.test.delta.lowShuffleMerge.failedOnNotMetadataOnly": str(metadata_only).lower(),
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.sql.files.minPartitionNum": "1",
        "spark.sql.files.maxPartitionBytes": "65536",
        "spark.sql.files.openCostInBytes": "1",
        "spark.sql.parquet.filterPushdown": "true",
        "parquet.block.size": "16384",
        "spark.rapids.sql.reader.batchSizeRows": "512",
        "spark.rapids.sql.reader.batchSizeBytes": "8192",
        "spark.rapids.sql.batchSizeBytes": "8192",
        "spark.rapids.sql.format.parquet.multiThreadedRead.maxNumFilesParallel": "16"})
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()

    def setup(spark):
        # Four input partitions each write two files per Delta partition, with several row groups.
        data = spark.range(49152, numPartitions=4).withColumn("p", f.pmod("id", f.lit(3))) \
            .withColumn("payload", f.sha2(f.col("id").cast("string"), 256)) \
            .sortWithinPartitions("p", "id")
        for run in ["CPU", "GPU"]:
            data.write.format("delta").partitionBy("p") \
                .option("delta.enableDeletionVectors", "false") \
                .option("maxRecordsPerFile", 2048).option("parquet.block.size", 16384) \
                .option("parquet.enable.dictionary", "false") \
                .option("compression", "uncompressed").save(data_path + "/" + run)
            partition_files = spark.read.format("delta").load(data_path + "/" + run) \
                .select("p", f.input_file_name().alias("file")) \
                .groupBy("p").agg(f.collect_set("file").alias("files")).collect()
            assert len(partition_files) == 3
            assert all(len(partition.files) > 1 for partition in partition_files)
            assert any(len(parquet_row_group_midpoints(spark, path)) > 1
                       for partition in partition_files for path in partition.files)
        # Read two Delta partitions during discovery and leave the third untouched.
        spark.range(2, numPartitions=1).withColumn("p", f.col("id")) \
            .createOrReplaceTempView(src_table)

    with_cpu_session(setup, conf=conf)
    # Referencing only p prunes all physical columns from touched-file discovery.
    condition = "t.p = s.p" if metadata_only else \
        "t.p = s.p AND t.id >= 32768 AND t.id < 40960 AND pmod(t.id, 2) = 0"

    def do_merge(spark, path):
        return spark.sql(
            f"MERGE INTO delta.`{path}` t USING {src_table} s ON {condition} "
            "WHEN MATCHED THEN DELETE").collect()

    _assert_collect_with_counters(do_merge, data_path, conf)
    results = [with_cpu_session(
        lambda spark, run=run: read_delta_path(spark, data_path + "/" + run).collect(),
        conf=conf) for run in ["CPU", "GPU"]]
    assert_equal_with_local_sort(*results)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle schema evolution regression")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
@pytest.mark.parametrize("multiple_columns", [False, True], ids=idfn)
def test_delta_low_shuffle_merge_schema_evolution(
        spark_tmp_path, spark_tmp_table_factory, use_cdf, multiple_columns):
    conf = copy_and_update(delta_merge_enabled_conf, {
        "spark.databricks.delta.schema.autoMerge.enabled": "true",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false"})
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()
    added_gens = [("extra_col", IntegerGen(
        min_val=-1000000, max_val=1000000, nullable=False, special_cases=[]))]
    if multiple_columns:
        added_gens.append(("extra_num", LongGen(
            min_val=-1000000, max_val=1000000, nullable=False, special_cases=[])))

    def generated_df(spark):
        return gen_df(
            spark,
            [("id", UniqueLongGen(nullable=False)),
             ("value", IntegerGen(
                 min_val=-1000000, max_val=1000000, nullable=False, special_cases=[]))] + added_gens,
            length=128, num_slices=1)

    def dest_table_func(spark):
        # Updated and untouched rows must share a file to exercise the unmodified-row branch.
        return generated_df(spark).select("id", "value")

    def src_table_func(spark):
        return generated_df(spark).where(f.pmod("id", f.lit(4)) == 0) \
            .withColumn("value", f.col("value") + f.lit(1))

    def setup(spark):
        setup_delta_dest_tables(spark, data_path, dest_table_func, use_cdf, False)
        src_table_func(spark).createOrReplaceTempView(src_table)

    with_cpu_session(setup, conf=conf)

    def do_merge(spark, path):
        return spark.sql(
            f"MERGE INTO delta.`{path}` t USING {src_table} s ON t.id = s.id "
            "WHEN MATCHED THEN UPDATE SET *").collect()

    assert_gpu_and_cpu_writes_are_equal_collect(do_merge, read_delta_path, data_path, conf=conf)
    if use_cdf:
        changes = [with_cpu_session(
            lambda spark, run=run: read_delta_path_with_cdf(
                spark, data_path + "/" + run).collect(), conf=conf)
            for run in ["CPU", "GPU"]]
        assert_equal_with_local_sort(*changes)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle NOT MATCHED BY SOURCE support")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
@pytest.mark.parametrize("use_chunked_reader", [False, True], ids=idfn)
def test_delta_low_shuffle_merge_not_matched_by_source(
        spark_tmp_path, spark_tmp_table_factory, use_cdf, reader_type, use_chunked_reader):
    conf = copy_and_update(_delta_merge_conf(reader_type), {
        "spark.rapids.sql.reader.chunked": str(use_chunked_reader).lower()})

    def dest_table_func(spark):
        return gen_df(
            spark,
            [("a", UniqueLongGen(nullable=False)),
             ("b", IntegerGen(
                 min_val=-1000000, max_val=1000000, nullable=False, special_cases=[]))])

    def src_table_func(spark):
        generated = dest_table_func(spark)
        matched = generated.where(f.pmod("a", f.lit(4)) == 2).selectExpr(
            "a", "-b AS b")
        inserted = generated.where(f.pmod("a", f.lit(4)) == 3).selectExpr(
            "a + {} AS a".format(_INSERT_KEY_OFFSET), "b")
        return matched.unionByName(inserted)

    merge_sql = ("MERGE INTO {dest_table} d USING {src_table} s ON d.a = s.a "
                 "WHEN MATCHED THEN UPDATE SET d.b = s.b "
                 "WHEN NOT MATCHED THEN INSERT (a, b) VALUES (s.a, s.b) "
                 "WHEN NOT MATCHED BY SOURCE AND pmod(d.a, 4) = 0 THEN DELETE "
                 "WHEN NOT MATCHED BY SOURCE AND pmod(d.a, 4) = 1 "
                 "THEN UPDATE SET d.b = d.b + 1")
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False,
        conf=conf, assert_func=_assert_collect_with_counters)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle NOT MATCHED BY SOURCE support")
@pytest.mark.parametrize("merge_kind", [
    pytest.param(kind, marks=allow_non_gpu_conditional(True, *_EMPTY_JOIN_CPU_EXECS))
    if not skipping_merges[kind]["kept"] else kind
    for kind in skipping_merges], ids=idfn)
def test_delta_low_shuffle_merge_not_matched_by_source_skips_files(
        spark_tmp_path, spark_tmp_table_factory, merge_kind):
    """File statistics skip the files whose rows can neither match a source row nor take a NOT
    MATCHED BY SOURCE action. Each group of grouped_merge_target is in a file of its own, so the
    files of the groups `kept` of skipping_merges remain. A MERGE that touches no file and has no
    insert clause writes nothing."""
    case = skipping_merges[merge_kind]

    def assert_func(do_merge, data_path, conf, expect_write=True):
        _assert_collect_with_counters(
            do_merge, data_path, conf, expect_write,
            expected_command_metrics={"numTargetFilesAfterSkipping": len(case["kept"])})

    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=False,
        src_table_func=lambda spark: grouped_merge_source(spark, case["source"]),
        dest_table_func=grouped_merge_target,
        merge_sql="MERGE INTO {dest_table} t USING {src_table} s ON " + case["condition"] + " " +
                  case["clauses"],
        compare_logs=False, partition_columns=case.get("partition_columns"),
        conf=copy_and_update(_delta_merge_conf("PERFILE"), case.get("conf", {})),
        assert_func=assert_func, expect_write=skipping_merge_writes(merge_kind))


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle second source scan regression")
def test_delta_low_shuffle_merge_insert_only_without_second_scan(spark_tmp_path,
                                                                 spark_tmp_table_factory):
    """An insert-only MERGE scans the source once, so failIfSourceChanged has no second scan to
    compare."""
    conf = copy_and_update(_delta_merge_conf("PERFILE"), {
        "spark.databricks.delta.merge.failIfSourceChanged": "true"})
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=False,
        src_table_func=lambda spark: grouped_merge_source(spark, [(3000, 5, 1), (9000, 5, 1)]),
        dest_table_func=grouped_merge_target,
        merge_sql="MERGE INTO {dest_table} t USING {src_table} s ON t.id = s.id " +
                  touched_files_insert,
        compare_logs=False, conf=conf, assert_func=_assert_collect_with_counters)


@allow_non_gpu(*_EMPTY_JOIN_CPU_EXECS, *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle second source scan regression")
@pytest.mark.parametrize("clauses", [
    "WHEN MATCHED THEN UPDATE SET t.v = s.v",
    "WHEN MATCHED THEN UPDATE SET t.v = s.v "
    "WHEN NOT MATCHED BY SOURCE AND t.note = 'none' THEN DELETE"],
    ids=["matched_only", "not_matched_by_source"])
def test_delta_low_shuffle_merge_without_changes_skips_write(
        spark_tmp_path, spark_tmp_table_factory, clauses):
    """The source matches no target row, and no target row takes the NOT MATCHED BY SOURCE action,
    so the MERGE touches no file. Without an insert clause it writes nothing, so it does not scan
    the source again, and failIfSourceChanged has nothing to compare."""
    conf = copy_and_update(_delta_merge_conf("PERFILE"), {
        "spark.databricks.delta.merge.failIfSourceChanged": "true"})
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=False,
        src_table_func=lambda spark: grouped_merge_source(spark, [(9000, 5, 1)]),
        dest_table_func=grouped_merge_target,
        merge_sql="MERGE INTO {dest_table} t USING {src_table} s ON t.id = s.id " + clauses,
        compare_logs=False, conf=conf, assert_func=_assert_collect_with_counters,
        expect_write=False)


# The CPU nodes with which Delta checks a DV-enabled target for DVs before a low shuffle MERGE
# (test_delta_low_shuffle_merge_persistent_deletion_vectors_use_classic_merge).
_DV_TABLE_PROBE_CPU_EXECS = ("LocalLimitExec", "GlobalLimitExec", "HashAggregateExec")


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle NOT MATCHED BY SOURCE support")
@pytest.mark.parametrize("merge_kind", list(ansi_cast_nmbs_merges) + ["matched_cast_duplicates",
    # The GPU CASE WHEN of the write evaluates the WHEN MATCHED condition for the target rows
    # without a match too, which fails under ANSI where the CPU MERGE succeeds.
    pytest.param("matched_cast_update_nmbs_delete", marks=pytest.mark.xfail(
        strict=True, reason="GPU CASE WHEN evaluates every WHEN condition for every row"))],
    ids=idfn)
# A MERGE that writes persistent DVs runs as GpuMergeIntoCommand, so with DVs the target has them
# enabled and the MERGE writes none.
@pytest.mark.parametrize("enable_deletion_vectors", [
    False,
    pytest.param(True, marks=allow_non_gpu_conditional(True, *_DV_TABLE_PROBE_CPU_EXECS))],
    ids=idfn)
def test_delta_low_shuffle_merge_not_matched_by_source_ansi_cast(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, enable_deletion_vectors):
    """Under ANSI, the CPU low shuffle MERGE does not evaluate a clause's condition, which casts
    `code`, for the rows that the clause does not apply to (a NOT MATCHED BY SOURCE clause for a
    matched row, a WHEN MATCHED clause for one without a match), whose `code` is not a number,
    and succeeds. The GPU MERGE must succeed with the same result and table
    (ansi_cast_merges)."""
    # With the PERFILE reader the low shuffle MERGE into a DV-enabled target falls back to the
    # classic MERGE.
    conf = copy_and_update(_delta_merge_conf("MULTITHREADED"), {
        "spark.databricks.delta.merge.deletionVectors.persistent": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.optimizeWrite.enabled": "false"})
    assert_ansi_cast_merge(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, conf,
        enable_deletion_vectors=enable_deletion_vectors,
        expected_command="GpuLowShuffleMergeCommand")


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle NOT MATCHED BY SOURCE support")
@pytest.mark.parametrize("merge_kind", ["nmbs_delete", "nmbs_update"], ids=idfn)
def test_delta_low_shuffle_merge_not_matched_by_source_ansi_cast_partitioned(
        spark_tmp_path, spark_tmp_table_factory, merge_kind):
    """As test_delta_low_shuffle_merge_not_matched_by_source_ansi_cast, on a target partitioned by
    `code`. Skipping files by the NOT MATCHED BY SOURCE condition evaluates it on the partition
    values of every file, including those of the matched rows, which are not numbers. The GPU MERGE
    must have the CPU MERGE's outcome."""
    conf = copy_and_update(_delta_merge_conf("MULTITHREADED"), {
        "spark.databricks.delta.merge.deletionVectors.persistent": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.optimizeWrite.enabled": "false"})
    assert_ansi_cast_merge(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, conf,
        enable_deletion_vectors=False, expected_command="GpuLowShuffleMergeCommand",
        partition_columns=["code"])


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle NOT MATCHED BY SOURCE support")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
@pytest.mark.parametrize("merge_kind", list(dup_match_delete_not_matched_by_source_merges),
                         ids=idfn)
def test_delta_low_shuffle_merge_delete_duplicates_not_matched_by_source(
        spark_tmp_path, spark_tmp_table_factory, use_cdf, merge_kind):
    """Target row 1 matches two source rows of an unconditional DELETE, and the other target rows
    take the NOT MATCHED BY SOURCE UPDATE. The change feed holds one delete row for target row 1
    and the pre and post images of the updated rows, as on the CPU. The Databricks CPU MERGE
    reports no source rows for the MERGE without an insert clause and CDF, so the GPU's
    numSourceRows is checked against the source instead."""
    src_rows, merge_sql = dup_match_delete_not_matched_by_source_merges[merge_kind]

    def assert_func(do_merge, data_path, conf, expect_write=True):
        _assert_collect_with_counters(do_merge, data_path, conf, expect_write,
                                      source_rows=len(src_rows))

    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=False,
        src_table_func=lambda spark: spark.createDataFrame(src_rows, dup_match_source_schema),
        dest_table_func=lambda spark: spark.createDataFrame(
            dup_match_target_rows, dup_match_target_schema),
        merge_sql=merge_sql, compare_logs=False, conf=_delta_merge_conf("PERFILE"),
        assert_func=assert_func)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 effective duplicate-match semantics")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
@pytest.mark.parametrize("has_effective_match", [True, False], ids=idfn)
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
def test_delta_low_shuffle_merge_accepts_non_effective_duplicate_matches(
        spark_tmp_path, spark_tmp_table_factory, use_cdf, has_effective_match, reader_type):
    def dest_table_func(spark):
        return gen_df(
            spark,
            [("k", UniqueLongGen(nullable=False)),
             ("v", StringGen(pattern="[a-z]{1,20}", nullable=False))])

    def src_table_func(spark):
        generated = dest_table_func(spark)
        matched = generated.where(f.pmod("k", f.lit(4)) == 0)
        first_match = matched.select(
            "k", f.concat(f.lit("first-"), "v").alias("v"),
            f.lit(has_effective_match).alias("apply"))
        second_match = matched.select(
            "k", f.concat(f.lit("second-"), "v").alias("v"),
            f.lit(False).alias("apply"))
        inserted = generated.where(f.pmod("k", f.lit(4)) == 1).select(
            (f.col("k") + _INSERT_KEY_OFFSET).alias("k"), "v",
            f.lit(True).alias("apply"))
        return first_match.unionByName(second_match).unionByName(inserted)

    merge_sql = ("MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
                 "WHEN MATCHED AND s.apply THEN UPDATE SET t.v = s.v "
                 "WHEN NOT MATCHED THEN INSERT (k, v) VALUES (s.k, s.v)")
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False,
        conf=_delta_merge_conf(reader_type), assert_func=_assert_collect_with_counters)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 effective duplicate-match semantics")
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
def test_delta_low_shuffle_merge_rejects_effective_duplicate_matches(
        spark_tmp_path, spark_tmp_table_factory, reader_type):
    src_table = spark_tmp_table_factory.get()

    def do_merge(spark):
        gpu_enabled = \
            str(spark.conf.get("spark.rapids.sql.enabled", "false")).lower() == "true"
        target_path = spark_tmp_path + ("/GPU" if gpu_enabled else "/CPU")
        target = gen_df(
            spark,
            [("k", UniqueLongGen(nullable=False)),
             ("v", StringGen(pattern="[a-z]{1,20}", nullable=False))])
        target.write.format("delta") \
            .option("delta.enableDeletionVectors", "false") \
            .mode("overwrite") \
            .save(target_path)
        matched = target.where(f.pmod("k", f.lit(4)) == 0)
        first_match = matched.select(
            "k", f.concat(f.lit("first-"), "v").alias("v"),
            f.lit(True).alias("apply"))
        second_match = matched.select(
            "k", f.concat(f.lit("second-"), "v").alias("v"),
            f.lit(True).alias("apply"))
        first_match.unionByName(second_match).createOrReplaceTempView(src_table)
        return spark.sql(
            "MERGE INTO delta.`{}` t USING {} s ON t.k = s.k "
            "WHEN MATCHED AND s.apply THEN UPDATE SET t.v = s.v".format(
                target_path, src_table)).collect()

    assert_gpu_and_cpu_error(
        do_merge,
        conf=_delta_merge_conf(reader_type),
        error_message="DELTA_MULTIPLE_SOURCE_ROW_MATCHING_TARGET_ROW_IN_MERGE")
    # A rejected merge must not publish a commit or misleading operation counters.
    for run in ["CPU", "GPU"]:
        path = spark_tmp_path + "/" + run
        assert with_cpu_session(lambda spark: spark.sql(f"DESCRIBE HISTORY delta.`{path}`")
                                .where("operation = 'MERGE'").count()) == 0


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle helper-column regression")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
def test_delta_low_shuffle_merge_internal_column_names(
        spark_tmp_path, spark_tmp_table_factory, use_cdf, reader_type):
    # Use low-shuffle-specific helper names so the CPU MERGE remains a valid oracle.
    # DBR's CPU command rejects _row_dropped_ and the row-presence flags as ambiguous.
    def dest_table_func(spark):
        return gen_df(
            spark,
            [("k", UniqueLongGen(nullable=False)),
             ("v", StringGen(pattern="[a-z]{1,20}", nullable=False)),
             ("_incr_metrics_", IntegerGen(
                 min_val=-1000000, max_val=1000000, nullable=False, special_cases=[])),
             ("_metadata_file_path", StringGen(
                 pattern="[a-z]{1,20}", nullable=False)),
             ("__metadata_row_index", LongGen(nullable=False)),
             ("__metadata_row_del", BooleanGen(nullable=False))])

    def src_table_func(spark):
        generated = dest_table_func(spark)
        matched = generated.where(f.pmod("k", f.lit(4)) == 0)
        effective = matched.select(
            "k", f.lit(True).alias("apply"),
            f.concat(f.lit("updated-"), "v").alias("v"),
            (f.col("_incr_metrics_") + 1).alias("_incr_metrics_"),
            "_metadata_file_path", "__metadata_row_index", "__metadata_row_del")
        ignored = matched.select(
            "k", f.lit(False).alias("apply"),
            f.concat(f.lit("ignored-"), "v").alias("v"),
            (f.col("_incr_metrics_") + 2).alias("_incr_metrics_"),
            "_metadata_file_path", "__metadata_row_index", "__metadata_row_del")
        inserted = generated.where(f.pmod("k", f.lit(4)) == 1).select(
            (f.col("k") + _INSERT_KEY_OFFSET).alias("k"),
            f.lit(True).alias("apply"),
            "v", "_incr_metrics_",
            "_metadata_file_path", "__metadata_row_index", "__metadata_row_del")
        return effective.unionByName(ignored).unionByName(inserted)

    merge_sql = ("MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
                 "AND t._metadata_file_path = s._metadata_file_path "
                 "AND t.__metadata_row_index = s.__metadata_row_index "
                 "AND t.__metadata_row_del = s.__metadata_row_del "
                 "WHEN MATCHED AND s.apply THEN UPDATE SET "
                 "t.v = s.v, t._incr_metrics_ = s._incr_metrics_, "
                 "t.__metadata_row_del = NOT s.__metadata_row_del "
                 "WHEN NOT MATCHED THEN INSERT (k, v, _incr_metrics_, "
                 "_metadata_file_path, __metadata_row_index, __metadata_row_del) "
                 "VALUES (s.k, s.v, s._incr_metrics_, "
                 "s._metadata_file_path, s.__metadata_row_index, s.__metadata_row_del)")
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False,
        conf=_delta_merge_conf(reader_type), assert_func=_assert_collect_with_counters)


@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 physical skip-row column regression")
@pytest.mark.parametrize("use_chunked_reader", [False, True], ids=idfn)
@pytest.mark.parametrize("skip_row_predicate", [None, True, False],
                         ids=["rewrite-only", "predicate-true", "predicate-false"])
# CPU MERGE treats an unmapped __delta_internal_is_row_deleted as generated metadata and
# fails with "useMetadataRowIndex is enabled but rowIndexColumn is not defined". Exercise
# DeltaParquetFileFormat.IS_ROW_DELETED_COLUMN_NAME through its retained physical name.
@pytest.mark.parametrize("skip_column,rename_with_mapping", [
    ("_databricks_internal_edge_computed_column_skip_row", False),
    ("_databricks_internal_edge_computed_column_skip_row", True),
    ("__delta_internal_is_row_deleted", True)], ids=idfn)
def test_delta_low_shuffle_merge_physical_internal_column(
        spark_tmp_path, spark_tmp_table_factory, use_chunked_reader,
        skip_row_predicate, rename_with_mapping, skip_column):
    # This is ordinary table data, not a generated deletion-vector marker (#16381).
    logical_column = "user_flag" if rename_with_mapping else skip_column
    conf = copy_and_update(_delta_merge_conf("MULTITHREADED"), {
        "spark.rapids.sql.reader.chunked": str(use_chunked_reader).lower(),
        "spark.databricks.delta.properties.defaults.columnMapping.mode": "none",
        # Temporary-DV rewrites also hit #16381, so this schema must use classic GPU MERGE.
        "spark.rapids.sql.test.delta.lowShuffleMerge.failOnFallback": "false",
        # DBR's CPU vectorized reader hits a ParquetReaderMetrics NPE for this name.
        "spark.sql.parquet.enableVectorizedReader": "false",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false"})
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()

    def setup(spark):
        target = gen_df(spark, [
            ("k", RepeatSeqGen(list(range(8)), data_type=LongType())),
            ("v", RepeatSeqGen([0], data_type=LongType())),
            (skip_column, RepeatSeqGen([True, False], data_type=BooleanType()))],
            length=8, num_slices=1)
        setup_delta_dest_tables(spark, data_path, lambda _: target, False, False)
        if rename_with_mapping:
            for run in ["CPU", "GPU"]:
                table = f"delta.`{data_path}/{run}`"
                spark.sql(f"ALTER TABLE {table} SET TBLPROPERTIES "
                          "('delta.columnMapping.mode' = 'name')")
                spark.sql(f"ALTER TABLE {table} RENAME COLUMN `{skip_column}` TO user_flag")
        # Leave both true and false values in the unmodified-row rewrite pass as well.
        # Datagen's RDD has no size statistics. Broadcast the tiny source so DBR's CPU
        # row reader does not send GenericInternalRows directly into an UnsafeRow shuffle.
        f.broadcast(target.where("k < 4").selectExpr("k", "k + 100 AS v")) \
            .createOrReplaceTempView(src_table)

    def do_merge(spark, path):
        condition = "t.k = s.k"
        if skip_row_predicate is not None:
            condition += f" AND t.`{logical_column}` = {str(skip_row_predicate).lower()}"
        return spark.sql(
            f"MERGE INTO delta.`{path}` t USING {src_table} s "
            f"ON {condition} "
            "WHEN MATCHED THEN UPDATE SET t.v = s.v").collect()

    with_cpu_session(setup, conf=conf)
    if use_chunked_reader and skip_row_predicate is None:
        strict_conf = copy_and_update(conf, {
            "spark.rapids.sql.test.delta.lowShuffleMerge.failOnFallback": "true"})
        with pytest.raises(Exception, match="Low shuffle merge unexpectedly fell back"):
            with_gpu_session(lambda spark: do_merge(spark, data_path + "/GPU"),
                             conf=strict_conf)
    _assert_collect_with_counters(
        do_merge, data_path, conf, expected_gpu_classes=["GpuRapidsProcessDeltaMergeJoinExec"])
    expected = [(k, k + 100 if k < 4 and (
                    skip_row_predicate is None or (k % 2 == 0) == skip_row_predicate) else 0,
                 1 if k % 2 == 0 else 0)
                for k in range(8)]
    for run in ["CPU", "GPU"]:
        # The cast also projects DBR's row-reader output into UnsafeRows before the sort.
        rows = with_cpu_session(
            lambda spark: spark.read.format("delta").load(data_path + "/" + run)
                .select("k", "v", f.col(logical_column).cast("int")).orderBy("k").collect(),
            conf=conf)
        assert rows == expected, f"{run} table contents: {rows}"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 physical metadata-column regression")
@pytest.mark.parametrize("mapping", ["none", "name", "id"], ids=idfn)
@pytest.mark.parametrize("reader_type", ["MULTITHREADED", "COALESCING"], ids=idfn)
@pytest.mark.parametrize("use_chunked_reader", [False, True], ids=idfn)
def test_delta_low_shuffle_merge_physical_metadata_columns(
        spark_tmp_path, spark_tmp_table_factory, mapping, reader_type, use_chunked_reader):
    # A physical _metadata column shadows file metadata. CDF names are ordinary data when CDF
    # is disabled. Preserve all fields, including the names used by row-tracking metadata.
    conf = copy_and_update(_delta_merge_conf(reader_type), {
        "spark.rapids.sql.reader.chunked": str(use_chunked_reader).lower(),
        "spark.databricks.delta.properties.defaults.columnMapping.mode": mapping})
    if mapping == "id":
        conf["spark.sql.parquet.fieldId.read.enabled"] = "true"
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()

    def target(spark):
        return gen_df(spark, [
            ("k", RepeatSeqGen(list(range(8)), data_type=LongType())),
            ("v", RepeatSeqGen([0], data_type=LongType())),
            ("_metadata", StructGen([
                ("file_path", StringGen(pattern="user-path-[a-z]{1,20}", nullable=False)),
                ("file_name", StringGen(pattern="user-name-[a-z]{1,20}", nullable=False)),
                ("file_size", LongGen(nullable=False, min_val=0)),
                ("file_modification_time", TimestampGen(
                    start=datetime(2000, 1, 1, tzinfo=timezone.utc),
                    end=timedelta(days=3650), nullable=False)),
                ("file_block_start", LongGen(nullable=False, min_val=0)),
                ("file_block_length", LongGen(nullable=False, min_val=0)),
                ("row_id", LongGen(nullable=False, min_val=0)),
                ("row_commit_version", LongGen(nullable=False, min_val=0))], nullable=False)),
            ("_change_type", StringGen(pattern="user-change-[a-z]{1,20}", nullable=False)),
            ("_commit_version", LongGen(nullable=False, min_val=0)),
            ("_commit_timestamp", TimestampGen(
                start=datetime(2000, 1, 1, tzinfo=timezone.utc),
                end=timedelta(days=3650), nullable=False))], length=8, num_slices=1)

    def setup(spark):
        setup_delta_dest_tables(spark, data_path, target, False, False)
        target(spark).where("k < 4").withColumn("v", f.col("k") + 1000) \
            .createOrReplaceTempView(src_table)

    def do_merge(spark, path):
        return spark.sql(
            f"MERGE INTO delta.`{path}` t USING {src_table} s ON t.k = s.k "
            "AND t._metadata.file_path = s._metadata.file_path "
            "AND t._metadata.row_id = s._metadata.row_id "
            "AND t._change_type = s._change_type "
            "AND t._commit_version = s._commit_version "
            "WHEN MATCHED THEN UPDATE SET t.v = s.v").collect()

    with_cpu_session(setup, conf=conf)
    _assert_collect_with_counters(do_merge, data_path, conf)
    expected = with_cpu_session(
        lambda spark: target(spark).withColumn(
            "v", f.when(f.col("k") < 4, f.col("k") + 1000).otherwise(f.lit(0)))
            .orderBy("k").collect(), conf=conf)
    for run in ["CPU", "GPU"]:
        rows = with_cpu_session(
            lambda spark: read_delta_path(spark, data_path + "/" + run)
                .orderBy("k").collect(), conf=conf)
        assert_equal(rows, expected)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle column-mapping regression")
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
@pytest.mark.parametrize("use_chunked_reader", [False, True], ids=idfn)
@pytest.mark.parametrize("mapping", ["name", "id"], ids=idfn)
@pytest.mark.parametrize("collision", ["none", "source", "target"], ids=idfn)
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_low_shuffle_merge_column_mapping(
        spark_tmp_path, spark_tmp_table_factory, mapping, collision, use_cdf, reader_type,
        use_chunked_reader):
    conf = copy_and_update(_delta_merge_conf(reader_type), {
        "spark.rapids.sql.reader.chunked": str(use_chunked_reader).lower(),
        "spark.databricks.delta.properties.defaults.columnMapping.mode": mapping})
    if mapping == "id":
        conf["spark.sql.parquet.fieldId.read.enabled"] = "true"
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()
    # Combine target-name collision coverage with metadata-only schema evolution. Keep CDF's
    # schema unchanged because reading CDF across a non-additive change is unsupported.
    evolve_schema = collision == "target" and not use_cdf

    def dest_table_func(spark):
        df = gen_df(spark, [
            ("id", RepeatSeqGen(list(range(4)), data_type=LongType())),
            ("value", RepeatSeqGen([-1], data_type=LongType()))], length=4, num_slices=1)
        if collision == "target":
            column = "user_index" if evolve_schema else "__metadata_row_index"
            df = df.withColumn(column, f.col("id") + 100)
        if evolve_schema:
            df = df.withColumn("payload", f.struct(
                (f.col("id") + 300).alias("field"),
                (f.col("id") + 900).alias("old_value")))
        return df

    def setup(spark):
        setup_delta_dest_tables(spark, data_path, dest_table_func, use_cdf, False)
        if evolve_schema:
            for run in ["CPU", "GPU"]:
                table = f"delta.`{data_path}/{run}`"
                # Old physical columns remain in Parquet; re-added fields have new identities.
                spark.sql(f"ALTER TABLE {table} RENAME COLUMN user_index TO __metadata_row_index")
                spark.sql(f"ALTER TABLE {table} ALTER COLUMN __metadata_row_index FIRST")
                spark.sql(f"ALTER TABLE {table} DROP COLUMN value")
                spark.sql(f"ALTER TABLE {table} ADD COLUMNS (value BIGINT)")
                spark.sql(f"ALTER TABLE {table} RENAME COLUMN payload.field TO _metadata")
                spark.sql(f"ALTER TABLE {table} DROP COLUMN payload.old_value")
                spark.sql(f"ALTER TABLE {table} ADD COLUMNS (payload.old_value BIGINT)")
        source = gen_df(spark, [
            ("id", RepeatSeqGen(list(range(1, 5)), data_type=LongType()))],
            length=4, num_slices=1).withColumn("value", f.col("id") + 10)
        if collision == "source":
            source = source.withColumn("__metadata_row_index", f.col("id") + 100)
        source.createOrReplaceTempView(src_table)

    with_cpu_session(setup, conf=conf)
    # Use the colliding columns in the merge so neither can be pruned before discovery.
    condition = "t.id = s.id"
    if collision == "source":
        condition += " AND t.id + 100 = s.__metadata_row_index"
    update = "t.value = s.value"
    columns, values = "id, value", "s.id, s.value"
    if collision == "target":
        condition += " AND t.__metadata_row_index = s.id + 100"
        update += ", t.__metadata_row_index = s.id + 200"
        columns += ", __metadata_row_index"
        values += ", s.id + 200"
    if evolve_schema:
        condition += " AND t.payload._metadata = s.id + 300"
        columns += ", payload"
        values += ", named_struct('_metadata', s.id + 300, 'old_value', CAST(NULL AS BIGINT))"

    def do_merge(spark, path):
        return spark.sql(
            f"MERGE INTO delta.`{path}` t USING {src_table} s ON {condition} "
            "WHEN MATCHED AND s.id = 1 THEN DELETE "
            f"WHEN MATCHED AND s.id = 2 THEN UPDATE SET {update} "
            f"WHEN NOT MATCHED THEN INSERT ({columns}) VALUES ({values})").collect()

    # This must execute low shuffle, not just enter the command and fall back to classic merge.
    _assert_collect_with_counters(do_merge, data_path, conf)

    def read_data(spark, path, read_func):
        df = read_func(spark, path)
        return df.sort(df.columns)

    readers = [read_delta_path, read_delta_path_with_cdf] if use_cdf else [read_delta_path]
    for reader in readers:
        cpu_result = with_cpu_session(
            lambda spark: read_data(spark, data_path + "/CPU", reader).collect(), conf=conf)
        gpu_result = with_cpu_session(
            lambda spark: read_data(spark, data_path + "/GPU", reader).collect(), conf=conf)
        assert_equal(cpu_result, gpu_result)
    if evolve_schema:
        # Untouched rows must not recover values from the dropped physical columns.
        expected = [(0, None, 100, 300, None), (2, 12, 202, 302, None),
                    (3, None, 103, 303, None), (4, 14, 204, 304, None)]
        for run in ["CPU", "GPU"]:
            rows = with_cpu_session(
                lambda spark: read_delta_path(spark, data_path + "/" + run)
                    .select("id", "value", "__metadata_row_index", "payload._metadata",
                            "payload.old_value").orderBy("id").collect(), conf=conf)
            assert rows == expected, f"{run} table contents: {rows}"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle physical column-mapping regression")
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
@pytest.mark.parametrize("use_chunked_reader", [False, True], ids=idfn)
@pytest.mark.parametrize("collision", [
    "retained-physical", "unused-physical", "dropped-physical"], ids=idfn)
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_low_shuffle_merge_column_mapping_physical_columns(
        spark_tmp_path, spark_tmp_table_factory, collision, use_cdf, reader_type, use_chunked_reader):
    conf = copy_and_update(_delta_merge_conf(reader_type), {
        "spark.rapids.sql.reader.chunked": str(use_chunked_reader).lower(),
        "spark.databricks.delta.properties.defaults.columnMapping.mode": "none"})
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()
    cdf_start_versions = {}

    def dest_table_func(spark):
        fields = [
            ("id", RepeatSeqGen(list(range(4)), data_type=LongType())),
            ("value", RepeatSeqGen([-1], data_type=LongType()))]
        if collision in ["unused-physical", "dropped-physical"]:
            # STRING cannot serve as the BIGINT row index; an omitted INSERT value can be NULL.
            fields.append(("__metadata_row_index", StringGen("user-[0-9]{3}", nullable=True)))
        df = gen_df(spark, fields, length=4, num_slices=1)
        if collision == "retained-physical":
            df = df.withColumn("__metadata_row_index", f.col("id") + 100)
        return df

    def setup(spark):
        setup_delta_dest_tables(spark, data_path, dest_table_func, False, False)
        for run in ["CPU", "GPU"]:
            table = f"delta.`{data_path}/{run}`"
            # Upgrade after writing so rename/drop leaves __metadata_row_index in Parquet.
            spark.sql(f"ALTER TABLE {table} SET TBLPROPERTIES "
                      "('delta.columnMapping.mode' = 'name')")
            if collision == "dropped-physical":
                spark.sql(f"ALTER TABLE {table} DROP COLUMN __metadata_row_index")
            else:
                spark.sql(f"ALTER TABLE {table} RENAME COLUMN __metadata_row_index TO user_index")
            if use_cdf:
                spark.sql(f"ALTER TABLE {table} SET TBLPROPERTIES "
                          "('delta.enableChangeDataFeed' = 'true')")
                cdf_start_versions[data_path + "/" + run] = spark.sql(
                    f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"]
        gen_df(spark, [
            ("id", RepeatSeqGen(list(range(1, 5)), data_type=LongType()))],
            length=4, num_slices=1).withColumn("value", f.col("id") + 10) \
            .createOrReplaceTempView(src_table)

    with_cpu_session(setup, conf=conf)
    # Exercise referenced collisions as well as old physical columns absent from discovery.
    condition = "t.id = s.id"
    update = "t.value = s.value"
    columns, values = "id, value", "s.id, s.value"
    if collision == "retained-physical":
        condition += " AND t.user_index = s.id + 100"
        update += ", t.user_index = s.id + 200"
        columns += ", user_index"
        values += ", s.id + 200"

    def do_merge(spark, path):
        return spark.sql(
            f"MERGE INTO delta.`{path}` t USING {src_table} s ON {condition} "
            "WHEN MATCHED AND s.id = 1 THEN DELETE "
            f"WHEN MATCHED AND s.id = 2 THEN UPDATE SET {update} "
            f"WHEN NOT MATCHED THEN INSERT ({columns}) VALUES ({values})").collect()

    _assert_collect_with_counters(do_merge, data_path, conf)

    def read_data(spark, path, read_cdf):
        # Start at CDF enablement, after the rename/drop; earlier versions have no change feed.
        df = read_delta_path_with_cdf(spark, path, starting_version=cdf_start_versions[path]) \
            if read_cdf else read_delta_path(spark, path)
        return df.sort(df.columns)

    for read_cdf in ([False, True] if use_cdf else [False]):
        cpu_result = with_cpu_session(
            lambda spark: read_data(spark, data_path + "/CPU", read_cdf).collect(), conf=conf)
        gpu_result = with_cpu_session(
            lambda spark: read_data(spark, data_path + "/GPU", read_cdf).collect(), conf=conf)
        assert_equal(cpu_result, gpu_result)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 low-shuffle nondeterministic-action regression")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
def test_delta_low_shuffle_merge_non_deterministic_action_values(
        spark_tmp_path, spark_tmp_table_factory, use_cdf, reader_type):
    def dest_table_func(spark):
        return gen_df(spark, [("k", UniqueLongGen(nullable=False))], length=128) \
            .withColumn("v", f.lit(0.5)).withColumn("u", f.lit(0.5)) \
            .withColumn("token", f.lit("unchanged"))

    def src_table_func(spark):
        generated = dest_table_func(spark)
        matched = generated.where(f.pmod("k", f.lit(4)) == 0)
        effective = matched.selectExpr("k", "4 AS x", "2 AS d")
        # Under ANSI mode, eagerly evaluating the unused update would divide by zero.
        ignored = matched.selectExpr("k", "4 AS x", "0 AS d")
        inserted = generated.where(f.pmod("k", f.lit(4)) == 1).selectExpr(
            "k + {} AS k".format(_INSERT_KEY_OFFSET), "4 AS x", "2 AS d")
        return effective.unionByName(ignored).unionByName(inserted)

    merge_sql = (
        "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
        "WHEN MATCHED AND s.d <> 0 THEN UPDATE SET "
        "t.v = s.x / s.d + rand(7), t.token = uuid() "
        "WHEN NOT MATCHED THEN INSERT (k, v, u, token) "
        "VALUES (s.k, rand(7), rand(11) + 40, uuid()) "
        "WHEN NOT MATCHED BY SOURCE AND pmod(t.k, 4) = 2 "
        "THEN UPDATE SET t.u = rand(13) + 10, t.token = uuid()")
    conf = copy_and_update(_delta_merge_conf(reader_type), {
        "spark.sql.ansi.enabled": "true",
        "spark.rapids.sql.expression.cpuBridge.enabled": "false"})
    original_keys = set(with_cpu_session(
        lambda spark: [r["k"] for r in dest_table_func(spark).select("k").collect()]))
    inserted_keys = {key + _INSERT_KEY_OFFSET for key in original_keys if key % 4 == 1}
    updated_keys = {key for key in original_keys if key % 4 in (0, 2)}

    def check_func(data_path, do_merge):
        _assert_collect_with_counters(do_merge, data_path, conf)
        # CPU/GPU random values need not agree. Check their ranges and clause routing instead,
        # then require exact equality between each engine's table and CDF values.
        for run in ["CPU", "GPU"]:
            path = data_path + "/" + run
            rows = with_cpu_session(
                lambda spark: read_delta_path(spark, path).collect(), conf=conf)
            table = {r["k"]: (r["v"], r["u"], r["token"]) for r in rows}
            assert len(rows) == len(table) == len(original_keys | inserted_keys)
            assert set(table) == original_keys | inserted_keys
            for key, (v, u, token) in table.items():
                if key in inserted_keys:
                    assert 0 <= v < 1 and 40 <= u < 41, (run, key, v, u)
                elif key % 4 == 0:
                    assert 2 <= v < 3 and u == 0.5, (run, key, v, u)
                elif key % 4 == 2:
                    assert v == 0.5 and 10 <= u < 11, (run, key, v, u)
                else:
                    assert (v, u, token) == (0.5, 0.5, "unchanged"), (run, key, v, u, token)
                if key in updated_keys | inserted_keys:
                    assert str(UUID(token)) == token, (run, key, token)
            if use_cdf:
                def merge_changes(spark):
                    version = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
                        .where("operation = 'MERGE'").orderBy("version", ascending=False) \
                        .first()["version"]
                    return read_delta_path_with_cdf(spark, path) \
                        .where(f"_commit_version = {version}").collect()

                changes = with_cpu_session(merge_changes, conf=conf)
                expected_changes = {(key, kind) for key in updated_keys
                                    for kind in ["update_preimage", "update_postimage"]} | \
                    {(key, "insert") for key in inserted_keys}
                assert len(changes) == len(expected_changes)
                assert {(r["k"], r["_change_type"]) for r in changes} == expected_changes
                for row in changes:
                    if row["_change_type"] == "update_preimage":
                        expected = (0.5, 0.5, "unchanged")
                    else:
                        expected = table[row["k"]]
                    actual = (row["v"], row["u"], row["token"])
                    assert actual == expected, (run, row["k"], actual, expected)

    delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory, use_cdf, False,
                         src_table_func, dest_table_func, merge_sql, check_func)


# Nullable row-tracking fields make low-shuffle planning fall back to the
# classic GPU merge, which consumes its GPU Parquet scan through ColumnarToRowExec.
@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 row-tracking fallback regression")
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
def test_delta_low_shuffle_merge_row_tracking_falls_back_to_classic_merge(
        spark_tmp_path, spark_tmp_table_factory, reader_type):
    # This verifies row tracking through classic GPU MERGE, not the low-shuffle path.
    # TODO: Add a strict failOnFallback=true regression once nullable row-tracking scans are
    # supported by low shuffle merge (https://github.com/NVIDIA/cudf-spark/issues/11079).
    conf = copy_and_update(_delta_merge_conf(reader_type), delta_row_tracking_dml_conf)
    conf["spark.rapids.sql.test.delta.lowShuffleMerge.failOnFallback"] = "false"
    data_path = spark_tmp_path + "/DELTA_DATA"

    def dest_table_func(spark):
        return gen_df(
            spark,
            [("a", UniqueLongGen(nullable=False)),
             ("b", StringGen(pattern="[a-z]{1,20}", nullable=False)),
             ("c", StringGen(pattern="[a-z]{1,20}", nullable=False))],
            num_slices=1)

    with_cpu_session(lambda spark: setup_delta_row_tracking_dest_tables(
        spark, data_path, dest_table_func), conf=conf)
    src_table = spark_tmp_table_factory.get()
    merge_sql = ("MERGE INTO delta.`{path}` t "
                 "USING {src_table} s ON t.a = s.a "
                 "WHEN MATCHED THEN UPDATE SET t.c = s.c "
                 "WHEN NOT MATCHED THEN INSERT *")

    def tracked_rows(spark, path):
        rows = spark.sql(
            "SELECT a, b, c, _metadata.row_id AS row_id, "
            "_metadata.row_commit_version AS row_commit_version "
            "FROM delta.`{}`".format(path)).collect()
        return {r["a"]: (r["b"], r["c"], r["row_id"], r["row_commit_version"])
                for r in rows}

    before = {
        run: with_cpu_session(
            lambda spark, path=data_path + "/" + run: tracked_rows(spark, path), conf=conf)
        for run in ["CPU", "GPU"]
    }

    def do_merge(spark, path):
        generated = dest_table_func(spark)
        matched = generated.where(f.pmod("a", f.lit(4)) == 0).select(
            "a", "b", f.concat(f.lit("updated-"), "c").alias("c"))
        inserted = generated.where(f.pmod("a", f.lit(4)) == 1).select(
            (f.col("a") + _INSERT_KEY_OFFSET).alias("a"), "b",
            f.concat(f.lit("inserted-"), "c").alias("c"))
        matched.unionByName(inserted).createOrReplaceTempView(src_table)
        return spark.sql(merge_sql.format(path=path, src_table=src_table)).collect()

    # Nullable row-tracking scan fields are unsupported by the GPU reader, so
    # low-shuffle planning intentionally falls back to the classic GPU merge executor.
    _assert_collect_with_counters(
        do_merge, data_path, conf, expected_gpu_classes=["GpuRapidsProcessDeltaMergeJoinExec"])

    for run in ["CPU", "GPU"]:
        after = with_cpu_session(
            lambda spark, path=data_path + "/" + run: tracked_rows(spark, path), conf=conf)
        original_keys = set(before[run])
        updated_keys = {key for key in original_keys if key % 4 == 0}
        inserted_keys = {key + _INSERT_KEY_OFFSET
                         for key in original_keys if key % 4 == 1}
        assert set(after) == original_keys | inserted_keys, "{}: {}".format(run, after)
        for key in original_keys:
            assert after[key][2] == before[run][key][2], \
                "{}: row id of a={} changed: {} -> {}".format(
                    run, key, before[run][key], after[key])
        for key in original_keys - updated_keys:
            assert after[key][3] == before[run][key][3], \
                "{}: copied row commit version changed: {} -> {}".format(
                    run, before[run][key], after[key])
        for key in updated_keys:
            assert after[key][3] > before[run][key][3], \
                "{}: updated row commit version did not advance for a={}".format(run, key)
        max_original_row_id = max(value[2] for value in before[run].values())
        for key in inserted_keys:
            assert after[key][2] > max_original_row_id, \
                "{}: inserted row id is not fresh for a={}".format(run, key)


# The existing-DV metadata probe limits and counts Delta's object-backed file list on CPU.
@allow_non_gpu("LocalLimitExec", "HashAggregateExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 existing-DV low-shuffle fallback")
@pytest.mark.parametrize("disable_dv_property", [False, True], ids=idfn)
@pytest.mark.parametrize("reader_type", ["MULTITHREADED"], ids=idfn)
def test_delta_low_shuffle_merge_existing_deletion_vectors_fall_back(
        spark_tmp_path, disable_dv_property, reader_type):
    conf = copy_and_update(_delta_merge_conf(reader_type), {
        "spark.rapids.sql.test.delta.lowShuffleMerge.failOnFallback": "false",
        "spark.databricks.delta.merge.deletionVectors.persistent": "false",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.delete.enableForceBackgroundAutoCompact": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.optimizeWrite.enabled": "false"})
    data_path = spark_tmp_path + "/DELTA_DATA"

    def setup(spark):
        for run in ["CPU", "GPU"]:
            path = data_path + "/" + run
            spark.range(100, numPartitions=1).withColumn("value", f.lit(0)) \
                .write.format("delta").option("delta.enableDeletionVectors", "true").save(path)
            spark.sql(f"DELETE FROM delta.`{path}` WHERE id < 10").collect()
            if disable_dv_property:
                spark.sql(f"ALTER TABLE delta.`{path}` SET TBLPROPERTIES "
                          "('delta.enableDeletionVectors' = 'false')").collect()
            assert spark.read.json(path + "/_delta_log/*.json") \
                .where("add.deletionVector IS NOT NULL").count() > 0, path

    with_cpu_session(setup, conf=conf)

    def do_merge(spark, path):
        return spark.sql(f"MERGE INTO delta.`{path}` t "
                         "USING (SELECT id, CAST(id + 100 AS INT) AS value FROM range(5, 20)) s "
                         "ON t.id = s.id WHEN MATCHED THEN UPDATE SET * "
                         "WHEN NOT MATCHED THEN INSERT *").collect()

    _assert_collect_with_counters(
        do_merge, data_path, conf, expected_gpu_classes=["GpuRapidsProcessDeltaMergeJoinExec"])
    expected = [(key, key + 100 if key < 20 else 0) for key in range(5, 100)]
    for run in ["CPU", "GPU"]:
        rows = with_cpu_session(lambda spark: read_delta_path(spark, data_path + "/" + run)
                                .orderBy("id").collect(), conf=conf)
        assert [tuple(row) for row in rows] == expected


# A MERGE that writes persistent DVs must use classic GPU MERGE, which leaves unmodified rows in
# place, instead of low shuffle MERGE, which rewrites every touched file. A fresh DV-enabled table
# has no DVs yet, so the existing-DV fallback above does not cover it.
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 persistent-DV MERGE command selection")
@pytest.mark.parametrize("persistent_dvs,expected_command,expected_write_metrics", [
    # One DV per target file, and no unmodified rows copied.
    pytest.param(True, "GpuMergeIntoCommand", _merge_write_metrics(dvs_added=4, rows_copied=0),
                 marks=allow_non_gpu(*delta_meta_allow), id="persistent_dvs"),
    # Low shuffle MERGE checks for existing DVs with Delta's isTableDVFree. On a DV-enabled table
    # that probe runs limit(1).count() over the snapshot's file list on CPU. It copies the 900
    # unmodified rows of the touched files.
    pytest.param(False, "GpuLowShuffleMergeCommand", _merge_write_metrics(rows_copied=900),
                 marks=allow_non_gpu("LocalLimitExec", "GlobalLimitExec", "HashAggregateExec",
                                     *delta_meta_allow),
                 id="no_persistent_dvs")])
def test_delta_low_shuffle_merge_persistent_deletion_vectors_use_classic_merge(
        spark_tmp_path, persistent_dvs, expected_command, expected_write_metrics):
    conf = copy_and_update(_delta_merge_conf("MULTITHREADED"), {
        "spark.databricks.delta.merge.deletionVectors.persistent": str(persistent_dvs).lower(),
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.optimizeWrite.enabled": "false"})
    data_path = spark_tmp_path + "/DELTA_DATA"

    def setup(spark):
        for run in ["CPU", "GPU"]:
            # 1000 rows in 4 files.
            spark.range(1000, numPartitions=4).withColumn("value", f.lit(0)) \
                .write.format("delta") \
                .option("delta.enableDeletionVectors", "true") \
                .option("delta.autoOptimize.autoCompact", "false") \
                .option("delta.autoOptimize.optimizeWrite", "false") \
                .save(data_path + "/" + run)

    with_cpu_session(setup, conf=conf)

    # Update every tenth row, touching every file, and insert ten new keys.
    merge_sql = ("MERGE INTO delta.`{path}` t "
                 "USING (SELECT id, CAST(id + 100 AS INT) AS value "
                 "FROM range(0, 1100, 10)) s "
                 "ON t.id = s.id WHEN MATCHED THEN UPDATE SET * "
                 "WHEN NOT MATCHED THEN INSERT *")

    def check_cpu_command(spark):
        plan = spark.sql("EXPLAIN " + merge_sql.format(path=data_path + "/CPU")).first()[0]
        assert "Execute MergeIntoCommandEdge" in plan, plan

    with_cpu_session(check_cpu_command, conf=conf)

    def do_merge(spark, path):
        return spark.sql(merge_sql.format(path=path)).collect()

    captured_plans = []
    expected_command_metrics = (
        None if persistent_dvs else {"numTargetRowsInRetentionScan": 100})
    _assert_collect_with_counters(
        do_merge, data_path, conf, expected_command=expected_command,
        expected_write_metrics=expected_write_metrics,
        expected_command_metrics=expected_command_metrics,
        captured_plans_out=captured_plans)
    if persistent_dvs:
        callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        assert not any(callback.contains(plan, "GpuLowShuffleMergeCommand")
                       for plan in captured_plans), "Low shuffle MERGE was selected"

    cpu_rows, gpu_rows = [
        with_cpu_session(lambda spark, run=run: read_delta_path(spark, data_path + "/" + run)
                         .orderBy("id").collect(), conf=conf)
        for run in ["CPU", "GPU"]]
    assert_equal(cpu_rows, gpu_rows)


# The changed-row pass must apply the touched-row bitmap as a retention vector before the join and
# shuffle, so untouched target rows in touched files are not shuffled.
@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 changed-row retention filtering")
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
@pytest.mark.parametrize("use_cdf,use_chunked_reader,with_nmbs", [
    pytest.param(False, False, False, id="upsert"),
    pytest.param(False, True, False, id="upsert_chunked"),
    pytest.param(True, False, False, id="cdf"),
    pytest.param(False, False, True, id="nmbs")])
def test_delta_low_shuffle_merge_changed_row_branch_filters_by_bitmap(
        spark_tmp_path, reader_type, use_cdf, use_chunked_reader, with_nmbs):
    conf = copy_and_update(_delta_merge_conf(reader_type), {
        "spark.rapids.sql.reader.chunked": str(use_chunked_reader).lower(),
        # Force a shuffled join and avoid DBR 18.3 AQE stage cancellation double-counting
        # numSourceRows (#16685).
        "spark.sql.adaptive.enabled": "false",
        "spark.sql.autoBroadcastJoinThreshold": "-1",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.sql.files.maxPartitionBytes": "65536",
        "parquet.block.size": "16384",
        "spark.rapids.sql.reader.batchSizeRows": "256",
        "spark.rapids.sql.reader.batchSizeBytes": "8192",
        "spark.rapids.sql.batchSizeBytes": "8192"})
    data_path = spark_tmp_path + "/DELTA_DATA"

    def setup(spark):
        # 8,000 rows across 4 files, each split into several row groups via an uncompressed payload.
        data = spark.range(8000, numPartitions=4) \
            .withColumn("value", f.lit(0)) \
            .withColumn("payload", f.sha2(f.col("id").cast("string"), 256))
        for run in ["CPU", "GPU"]:
            path = data_path + "/" + run
            data.write.format("delta") \
                .option("delta.enableDeletionVectors", "false") \
                .option("delta.enableChangeDataFeed", str(use_cdf).lower()) \
                .option("delta.autoOptimize.autoCompact", "false") \
                .option("delta.autoOptimize.optimizeWrite", "false") \
                .option("maxRecordsPerFile", 2000) \
                .option("parquet.block.size", 16384) \
                .option("parquet.enable.dictionary", "false") \
                .option("compression", "uncompressed") \
                .save(path)
            files = [r["file"] for r in spark.read.format("delta").load(path)
                     .select(f.input_file_name().alias("file")).distinct().collect()]
            assert len(files) == 4
            assert all(len(parquet_row_group_midpoints(spark, path)) > 1 for path in files)

    with_cpu_session(setup, conf=conf)

    # Touch 80 matched rows across all 4 files (40 updates + 40 deletes) and insert 10 new keys.
    # With NMBS, also update 32 disjoint target-only rows (id % 250 == 1).
    nmbs_clause = (" WHEN NOT MATCHED BY SOURCE AND t.id % 250 = 1 "
                   "THEN UPDATE SET t.value = -1" if with_nmbs else "")
    expected_changed = 80 + (32 if with_nmbs else 0)
    expected_unmodified = 8000 - expected_changed

    def do_merge(spark, path):
        src = (spark.range(0, 8000, 100).union(spark.range(8000, 8010))
               .selectExpr("id", "CAST(id + 100 AS INT) AS value", "'src' AS payload"))
        src.createOrReplaceTempView("lsm_retention_src")
        return spark.sql(
            f"MERGE INTO delta.`{path}` t USING lsm_retention_src s ON t.id = s.id "
            "WHEN MATCHED AND s.id % 200 = 0 THEN UPDATE SET t.value = s.value, t.payload = s.payload "
            "WHEN MATCHED THEN DELETE "
            "WHEN NOT MATCHED THEN INSERT *" + nmbs_clause).collect()

    _assert_collect_with_counters(
        do_merge, data_path, conf,
        expected_write_metrics=_merge_write_metrics(rows_copied=expected_unmodified),
        expected_command_metrics={"numTargetRowsInRetentionScan": expected_changed})

    def read_sorted(spark, path, read_fn):
        df = read_fn(spark, path)
        return df.sort(df.columns).collect()

    readers = [read_delta_path, read_delta_path_with_cdf] if use_cdf else [read_delta_path]
    for read_fn in readers:
        cpu_rows, gpu_rows = [
            with_cpu_session(
                lambda spark, run=run, fn=read_fn: read_sorted(spark, data_path + "/" + run, fn),
                conf=conf)
            for run in ["CPU", "GPU"]]
        assert_equal(cpu_rows, gpu_rows)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 changed-row retention edge cases")
@pytest.mark.parametrize("case_name", [
    "matched_noop",
    "full_file_touched",
    "default_aqe_broadcast",
])
def test_delta_low_shuffle_merge_retention_edge_cases(spark_tmp_path, case_name):
    conf = copy_and_update(_delta_merge_conf("COALESCING"), {
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "parquet.block.size": "16384"})
    if case_name != "default_aqe_broadcast":
        conf = copy_and_update(conf, {
            "spark.sql.adaptive.enabled": "false",
            "spark.sql.autoBroadcastJoinThreshold": "-1"})
    data_path = spark_tmp_path + "/DELTA_DATA"

    def setup(spark):
        data = spark.range(8000, numPartitions=4) \
            .withColumn("value", f.lit(0)) \
            .withColumn("payload", f.sha2(f.col("id").cast("string"), 256))
        for run in ["CPU", "GPU"]:
            data.write.format("delta") \
                .option("delta.enableDeletionVectors", "false") \
                .option("delta.autoOptimize.autoCompact", "false") \
                .option("delta.autoOptimize.optimizeWrite", "false") \
                .option("maxRecordsPerFile", 2000) \
                .option("parquet.block.size", 16384) \
                .option("parquet.enable.dictionary", "false") \
                .option("compression", "uncompressed") \
                .save(data_path + "/" + run)

    with_cpu_session(setup, conf=conf)

    if case_name == "matched_noop":
        # 80 matched rows; only 40 satisfy the WHEN MATCHED condition, so 40 are no-op copies.
        expected_retained = 80
        expected_copied = 8000 - 40

        def do_merge(spark, path):
            src = spark.range(0, 8000, 100).selectExpr(
                "id", "CAST(id + 100 AS INT) AS value")
            src.createOrReplaceTempView("lsm_retention_edge_src")
            return spark.sql(
                f"MERGE INTO delta.`{path}` t USING lsm_retention_edge_src s ON t.id = s.id "
                "WHEN MATCHED AND s.id % 200 = 0 THEN UPDATE SET t.value = s.value").collect()
    elif case_name == "full_file_touched":
        # Touch all 2,000 rows in file 0 plus 10 rows in file 1; files 2 and 3 are untouched.
        expected_retained = 2010
        expected_copied = 1990

        def do_merge(spark, path):
            src = (spark.range(0, 2000).union(spark.range(2000, 4000, 200))
                   .selectExpr("id", "CAST(id + 1 AS INT) AS value"))
            src.createOrReplaceTempView("lsm_retention_edge_src")
            return spark.sql(
                f"MERGE INTO delta.`{path}` t USING lsm_retention_edge_src s ON t.id = s.id "
                "WHEN MATCHED THEN UPDATE SET t.value = s.value").collect()
    else:
        # Leave AQE and broadcast joins at DBR defaults.
        expected_retained = 80
        expected_copied = 7920

        def do_merge(spark, path):
            src = (spark.range(0, 8000, 100).union(spark.range(8000, 8010))
                   .selectExpr("id", "CAST(id + 100 AS INT) AS value", "'src' AS payload"))
            src.createOrReplaceTempView("lsm_retention_edge_src")
            return spark.sql(
                f"MERGE INTO delta.`{path}` t USING lsm_retention_edge_src s ON t.id = s.id "
                "WHEN MATCHED AND s.id % 200 = 0 THEN UPDATE SET t.value = s.value, t.payload = s.payload "
                "WHEN MATCHED THEN DELETE "
                "WHEN NOT MATCHED THEN INSERT *").collect()

    _assert_collect_with_counters(
        do_merge, data_path, conf,
        expected_write_metrics=_merge_write_metrics(rows_copied=expected_copied),
        expected_command_metrics={"numTargetRowsInRetentionScan": expected_retained})

    cpu_rows, gpu_rows = [
        with_cpu_session(lambda spark, run=run: read_delta_path(spark, data_path + "/" + run)
                         .orderBy("id").collect(), conf=conf)
        for run in ["CPU", "GPU"]]
    assert_equal(cpu_rows, gpu_rows)


# On a partitioned multi-file table with small chunks, retention chunks from untouched row groups
# have 0 rows and must preserve subsequent partition values across coalesced files.
@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 partitioned chunked retention regression")
@pytest.mark.parametrize("reader_type", ["MULTITHREADED", "COALESCING"], ids=idfn)
def test_delta_low_shuffle_merge_partitioned_chunked_empty_chunks(spark_tmp_path, reader_type):
    conf = copy_and_update(_delta_merge_conf(reader_type), {
        "spark.rapids.sql.reader.chunked": "true",
        "spark.sql.adaptive.enabled": "false",
        "spark.sql.autoBroadcastJoinThreshold": "-1",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.sql.files.openCostInBytes": "1",
        "spark.sql.files.maxPartitionBytes": "134217728",
        "parquet.block.size": "16384",
        "spark.rapids.sql.reader.batchSizeRows": "256",
        "spark.rapids.sql.reader.batchSizeBytes": "8192",
        "spark.rapids.sql.batchSizeBytes": "8192"})
    data_path = spark_tmp_path + "/DELTA_DATA"

    def setup(spark):
        # 4 files across 2 partitions (2,000 rows each), each split into multiple row groups.
        data = spark.range(8000, numPartitions=4) \
            .withColumn("p", (f.col("id") / 4000).cast("int")) \
            .withColumn("value", f.lit(0)) \
            .withColumn("payload", f.sha2(f.col("id").cast("string"), 256))
        for run in ["CPU", "GPU"]:
            path = data_path + "/" + run
            data.write.format("delta") \
                .partitionBy("p") \
                .option("delta.enableDeletionVectors", "false") \
                .option("delta.autoOptimize.autoCompact", "false") \
                .option("delta.autoOptimize.optimizeWrite", "false") \
                .option("maxRecordsPerFile", 2000) \
                .option("parquet.block.size", 16384) \
                .option("parquet.enable.dictionary", "false") \
                .option("compression", "uncompressed") \
                .save(path)
            files = [r["file"] for r in spark.read.format("delta").load(path)
                     .select(f.input_file_name().alias("file")).distinct().collect()]
            assert len(files) == 4
            assert all(len(parquet_row_group_midpoints(spark, path)) > 1 for path in files)

    with_cpu_session(setup, conf=conf)

    # Touch only the last 50 rows of each 2,000-row file so earlier chunks have 0 retained rows.
    def do_merge(spark, path):
        src = (spark.range(0, 8000)
               .where((f.col("id") % 2000) >= 1950)
               .selectExpr("id", "CAST(id + 1 AS INT) AS value"))
        src.createOrReplaceTempView("lsm_part_chunk_src")
        return spark.sql(
            f"MERGE INTO delta.`{path}` t USING lsm_part_chunk_src s ON t.id = s.id "
            "WHEN MATCHED THEN UPDATE SET t.value = s.value").collect()

    _assert_collect_with_counters(
        do_merge, data_path, conf,
        expected_write_metrics=_merge_write_metrics(rows_copied=7800),
        expected_command_metrics={"numTargetRowsInRetentionScan": 200})

    cpu_rows, gpu_rows = [
        with_cpu_session(lambda spark, run=run: read_delta_path(spark, data_path + "/" + run)
                         .orderBy("id").collect(), conf=conf)
        for run in ["CPU", "GPU"]]
    assert_equal(cpu_rows, gpu_rows)


# Verify IF_NOT_CONTAINED row-index filters work identically on both DBR's CPU reader and the
# native GPU DV reader across CoW and DV-enabled tables (so even a CPU fallback of pass 2 keeps
# only the marked rows instead of dropping them).
@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 IF_NOT_CONTAINED row-index filter support")
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
@pytest.mark.parametrize("enable_dv", [False, True], ids=["cow", "dv_enabled"])
@pytest.mark.parametrize("marked_rows", [
    pytest.param([0, 10, 20, 30, 40], id="subset"),
    pytest.param([], id="empty"),
])
def test_delta_if_not_contained_row_index_filter_cpu_and_gpu(
        spark_tmp_path, reader_type, enable_dv, marked_rows):
    conf = copy_and_update(_delta_merge_conf(reader_type), {
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false"})
    path = spark_tmp_path + "/DELTA_IF_NOT_CONTAINED"

    with_cpu_session(
        lambda spark: spark.range(100, numPartitions=1)
            .withColumn("v", f.col("id") * 10)
            .write.format("delta")
            .option("delta.enableDeletionVectors", str(enable_dv).lower())
            .mode("overwrite").save(path),
        conf=conf)

    def read_retained(spark):
        jvm = spark._jvm
        delta_log = jvm.com.databricks.sql.transaction.tahoe.DeltaLog.forTable(
            spark._jsparkSession, path)
        snap = delta_log.unsafeVolatileSnapshot()
        files = snap.allFiles().collectAsList()
        add_file = files.get(0)

        rba = jvm.com.databricks.sql.transaction.tahoe.deletionvectors.RoaringBitmapArray()
        for idx in marked_rows:
            rba.add(idx)
        rba.runOptimize()
        fmt = jvm.com.databricks.sql.transaction.tahoe.deletionvectors \
            .RoaringBitmapArrayFormat.Portable()
        dv_desc = jvm.com.databricks.sql.transaction.tahoe.actions \
            .DeletionVectorDescriptor.inlineInLog(
                rba.serializeAsByteArray(fmt), rba.cardinality())
        stored = jvm.com.databricks.sql.transaction.tahoe.deletionvectors \
            .StoredBitmap.inline(dv_desc)
        provider = getattr(
            jvm.com.databricks.sql.transaction.tahoe.util,
            "BitmapFilter$IfNotContained$Provider")(stored)

        scala_seq = jvm.scala.jdk.CollectionConverters.ListHasAsScala(files).asScala().toList()
        empty_map = getattr(jvm.scala.collection.immutable, "Map$").__getattr__("MODULE$").empty()
        abs_path = jvm.com.databricks.sql.transaction.tahoe.util.DeltaFileOperations.absolutePath(
            delta_log.dataPath().toString(), add_file.path())
        fs = delta_log.dataPath().getFileSystem(delta_log.newDeltaHadoopConf())
        qualified = fs.makeQualified(abs_path)
        scala_map = empty_map.updated(abs_path.toString(), provider) \
            .updated(qualified.toString(), provider)

        base_df = delta_log.createDataFrame(
            snap, scala_seq, False, jvm.scala.Option.empty(), False)
        tbfi_cls = jvm.com.databricks.sql.transaction.tahoe.files.TahoeBatchFileIndex
        tbfi = tbfi_cls(
            spark._jsparkSession,
            "merge",
            scala_seq,
            delta_log,
            delta_log.dataPath(),
            snap,
            jvm.scala.Some(scala_map),
            getattr(tbfi_cls, "$lessinit$greater$default$8")(),
            getattr(tbfi_cls, "$lessinit$greater$default$9")(),
            getattr(tbfi_cls, "$lessinit$greater$default$10")(),
            getattr(tbfi_cls, "$lessinit$greater$default$11")(),
        )
        replaced = jvm.com.databricks.sql.transaction.tahoe.DeltaTableUtils.replaceFileIndex(
            base_df.queryExecution().logical(), tbfi)
        jdf = jvm.org.apache.spark.sql.classic.Dataset.ofRows(spark._jsparkSession, replaced)
        return sorted((r.getLong(0), r.getLong(1)) for r in jdf.collectAsList())

    expected = [(i, i * 10) for i in marked_rows]
    cpu_rows = with_cpu_session(read_retained, conf=conf)
    gpu_rows = with_gpu_session(read_retained, conf=conf)
    assert cpu_rows == expected
    assert gpu_rows == expected


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_databricks_delta_low_shuffle_merge(),
                    reason="DBR 17.3/18.3 temporary deletion-vector regression")
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
def test_delta_low_shuffle_merge_temporary_deletion_vector(
        spark_tmp_path, spark_tmp_table_factory, reader_type):
    # The shared configuration enables low shuffle and requires its scans to work without fallback.
    assert with_cpu_session(lambda spark: spark_jvm().com.nvidia.spark.rapids.RapidsConf(
        spark._jsparkSession.sessionState().conf()).isDeltaLowShuffleMergeEnabled(),
        conf=_delta_merge_conf(reader_type))

    def dest_table_func(spark):
        return gen_df(
            spark,
            [("id", UniqueLongGen(nullable=False)),
             ("value", IntegerGen(
                 min_val=-1000000, max_val=1000000, nullable=False, special_cases=[]))],
            num_slices=1)

    def src_table_func(spark):
        return dest_table_func(spark).where(
            f.pmod(f.xxhash64("id"), f.lit(10)) == 0).selectExpr(
                "id", "value + 1 AS value")

    merge_sql = ("MERGE INTO {dest_table} t USING {src_table} s ON t.id = s.id "
                 "WHEN MATCHED THEN UPDATE SET t.value = s.value")
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False,
        conf=_delta_merge_conf(reader_type), assert_func=_assert_collect_with_counters)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_low_shuffle_merge(),
                    reason="Low Shuffle Merge requires Delta Lake 2.4 or DBR 17.3/18.3")
@pytest.mark.parametrize("use_cdf", [pytest.param(True, marks=pytest.mark.xfail(
    not supports_databricks_delta_low_shuffle_merge(),
    reason="https://github.com/NVIDIA/spark-rapids/issues/13552")), False], ids=idfn)
@pytest.mark.parametrize("merge_sql", [
    "MERGE INTO {dest_table} d USING {src_table} s ON d.a == s.a" \
    " WHEN MATCHED AND s.b > 'q' THEN UPDATE SET d.a = s.a / 2, d.b = s.b" \
    " WHEN NOT MATCHED THEN INSERT *",
    "MERGE INTO {dest_table} d USING {src_table} s ON d.a == s.a" \
    " WHEN NOT MATCHED AND s.b > 'q' THEN INSERT *",
    "MERGE INTO {dest_table} d USING {src_table} s ON d.a == s.a" \
    " WHEN MATCHED AND s.b > 'a' AND s.b < 'g' THEN UPDATE SET d.a = s.a / 2, d.b = s.b" \
    " WHEN MATCHED AND s.b > 'g' AND s.b < 'z' THEN UPDATE SET d.a = s.a / 4, d.b = concat('extra', s.b)" \
    " WHEN NOT MATCHED AND s.b > 'b' AND s.b < 'f' THEN INSERT *" \
    " WHEN NOT MATCHED AND s.b > 'f' AND s.b < 'z' THEN INSERT (b) VALUES ('not here')" ], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
def test_delta_merge_upsert_with_condition(spark_tmp_path, spark_tmp_table_factory, use_cdf, merge_sql, num_slices, reader_type):
    do_test_delta_merge_upsert_with_condition(spark_tmp_path, spark_tmp_table_factory, use_cdf, False, 
                                              merge_sql, num_slices, False, 
                                              _delta_merge_conf(reader_type),
                                              assert_func=_assert_collect_with_counters)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_low_shuffle_merge(),
                    reason="Low Shuffle Merge requires Delta Lake 2.4 or DBR 17.3/18.3")
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
def test_delta_merge_upsert_with_unmatchable_match_condition(spark_tmp_path, spark_tmp_table_factory, use_cdf, num_slices, reader_type):
    do_test_delta_merge_upsert_with_unmatchable_match_condition(spark_tmp_path,
                                                                spark_tmp_table_factory,
                                                                use_cdf,
                                                                False,
                                                                num_slices,
                                                                False,
                                                                _delta_merge_conf(reader_type),
                                                                assert_func=_assert_collect_with_counters)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_low_shuffle_merge(),
                    reason="Low Shuffle Merge requires Delta Lake 2.4 or DBR 17.3/18.3")
@pytest.mark.parametrize("use_cdf", [pytest.param(True, marks=pytest.mark.xfail(
    not supports_databricks_delta_low_shuffle_merge(),
    reason="https://github.com/NVIDIA/spark-rapids/issues/13552")), False], ids=idfn)
@pytest.mark.parametrize("reader_type", low_shuffle_merge_reader_types, ids=idfn)
def test_delta_merge_update_with_aggregation(spark_tmp_path, spark_tmp_table_factory, use_cdf, reader_type):
    do_test_delta_merge_update_with_aggregation(spark_tmp_path, spark_tmp_table_factory, use_cdf, False,
                                                _delta_merge_conf(reader_type),
                                                assert_func=_assert_collect_with_counters)
