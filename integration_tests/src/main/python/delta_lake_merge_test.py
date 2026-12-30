# Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

import os
import re
from contextlib import contextmanager

import pyspark.sql.functions as f
import pytest

from delta_lake_merge_common import *
from marks import *
from parquet_test_utils import parquet_row_group_midpoints
from pyspark.sql.types import *
from spark_session import (is_before_spark_320, is_databricks_runtime, is_before_spark_332,
                           supports_delta_lake_deletion_vectors, is_before_spark_353,
                           is_spark_400_or_later,
                           is_databricks173_or_later, is_spark_41x,
                           supports_delta_lake_row_tracking, with_cpu_session, with_gpu_session)

delta_merge_enabled_conf = copy_and_update(delta_writes_enabled_conf,
                                           {"spark.rapids.sql.command.MergeIntoCommand": "true",
                                            "spark.rapids.sql.command.MergeIntoCommandEdge": "true",
                                            "spark.rapids.sql.delta.lowShuffleMerge.enabled": "false"})

if is_spark_400_or_later():
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    delta_merge_enabled_conf = copy_and_update(delta_merge_enabled_conf, {"spark.sql.adaptive.enabled": "false"})

delta_merge_no_cpu_bridge_conf = copy_and_update(
    delta_merge_enabled_conf, {"spark.rapids.sql.expression.cpuBridge.enabled": "false"})


def merge_deletion_vector_values():
    values = dml_deletion_vector_values
    if is_oss_delta_lake_40_to_43():
        # Delta's DV processing joins table-state metadata to touched file paths on the CPU.
        # Permit those nodes only for the DV-enabled case, while asserting the GPU MERGE ran.
        return [values[0], pytest.param(
            True, marks=allow_non_gpu_conditional(
                True, "BroadcastHashJoinExec", "BroadcastExchangeExec"))]
    return values

fallback_test_params = [{"spark.rapids.sql.format.delta.write.enabled": "false"},
                        {"spark.rapids.sql.format.parquet.enabled": "false"},
                        {"spark.rapids.sql.format.parquet.write.enabled": "false"},
                        {"spark.rapids.sql.command.MergeIntoCommand": "false"},
                        ]
if is_before_spark_353():
    # MergeCommand is disabled by default before Spark 3.5.3.
    # In Spark 3.5.3 and later, MergeCommand is enabled by default, but may not run on GPU yet
    # because of https://github.com/NVIDIA/spark-rapids/issues/8042.
    # See https://github.com/NVIDIA/spark-rapids/issues/13021#issuecomment-3166724473 for details.
    fallback_test_params.append(delta_writes_enabled_conf)


def _assert_gpu_merge_processor(do_merge, data_path, conf, expect_write=True,
                                captured_plans_out=None):
    assert expect_write
    cpu_result = with_cpu_session(lambda spark: do_merge(spark, data_path + "/CPU"), conf=conf)

    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        gpu_result = with_gpu_session(
            lambda spark: do_merge(spark, data_path + "/GPU"), conf=conf)
        captured_plans = callback.getResultsWithTimeout(10000)
    finally:
        callback.endCapture()
    if captured_plans_out is not None:
        captured_plans_out.extend(captured_plans)

    assert_equal(cpu_result, gpu_result)
    # The CPU expression bridge is disabled for this test, so finding the GPU merge processor
    # proves that CheckOverflowInTableWrite and the other merge expressions were replaced on GPU.
    class_name = "GpuRapidsProcessDeltaMergeJoinExec"
    assert any(callback.contains(plan, class_name) for plan in captured_plans), \
        f"{class_name} was not found in the captured MERGE plans"


def _assert_cdf_rows_equal(data_path, columns=("a", "b", "c")):
    # The change feed holds the update pre and post images, which the data comparison misses.
    cdf_rows = {}
    for run in ["CPU", "GPU"]:
        cdf_rows[run] = with_cpu_session(
            lambda spark: sorted((tuple(row) for row in
                                  read_delta_path_with_cdf(spark, data_path + "/" + run)
                                  .select(*columns, "_change_type", "_commit_version")
                                  .collect()), key=str),
            conf=delta_merge_enabled_conf)
    assert_equal(cdf_rows["CPU"], cdf_rows["GPU"])


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="CheckOverflowInTableWrite is required on DBR 17.3+")
def test_delta_merge_check_overflow_in_table_write(
        spark_tmp_path, spark_tmp_table_factory):
    def source_df(spark):
        return spark.sql("""
            SELECT timestamp '2024-01-01 00:00:00' AS timestampF,
                   CAST(2 AS INT) AS byteF
        """)

    def target_df(spark):
        return spark.sql("""
            SELECT timestamp '2024-01-01 00:00:00' AS timestampF,
                   CAST(1 AS TINYINT) AS byteF
            UNION ALL
            SELECT timestamp '2024-01-02 00:00:00' AS timestampF,
                   CAST(2 AS TINYINT) AS byteF
        """)

    merge_sql = "MERGE INTO {dest_table} AS target USING {src_table} AS source " \
                "ON target.timestampF = source.timestampF " \
                "WHEN MATCHED THEN UPDATE SET byteF = source.byteF"
    assert_delta_sql_merge_collect(
        spark_tmp_path,
        spark_tmp_table_factory,
        use_cdf=False,
        enable_deletion_vectors=False,
        src_table_func=source_df,
        dest_table_func=target_df,
        merge_sql=merge_sql,
        compare_logs=False,
        assert_func=_assert_gpu_merge_processor,
        conf=delta_merge_no_cpu_bridge_conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="CheckOverflowInTableWrite is required on DBR 17.3+")
def test_delta_merge_check_overflow_in_table_write_error(
        spark_tmp_path, spark_tmp_table_factory):
    updates_view = spark_tmp_table_factory.get()

    def do_merge(spark):
        gpu_enabled = str(spark.conf.get("spark.rapids.sql.enabled", "false")).lower() == "true"
        target_path = spark_tmp_path + ("/GPU" if gpu_enabled else "/CPU")
        spark.sql("""
            SELECT timestamp '2024-01-01 00:00:00' AS timestampF,
                   CAST(1 AS TINYINT) AS byteF
        """).write.format("delta") \
            .option("delta.enableDeletionVectors", "false") \
            .mode("overwrite") \
            .save(target_path)
        spark.sql("""
            SELECT timestamp '2024-01-01 00:00:00' AS timestampF,
                   CAST(128 AS INT) AS byteF
        """).createOrReplaceTempView(updates_view)
        return spark.sql(f"""
            MERGE INTO delta.`{target_path}` AS target
            USING {updates_view} AS source
            ON target.timestampF = source.timestampF
            WHEN MATCHED THEN UPDATE SET byteF = source.byteF
        """).collect()

    assert_gpu_and_cpu_error(
        do_merge,
        conf=delta_merge_no_cpu_bridge_conf,
        error_message=re.compile(
            r'\[DELTA_CAST_OVERFLOW_IN_TABLE_WRITE\].*"INT".*"TINYINT".*`byteF`',
            re.DOTALL))


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="MERGE record-count validation was added in OSS Delta 4.3")
def test_delta_merge_num_records_validation(spark_tmp_path, spark_tmp_table_factory):
    updates_view = spark_tmp_table_factory.get()

    def do_merge(spark):
        gpu_enabled = str(spark.conf.get("spark.rapids.sql.enabled", "false")).lower() == "true"
        target_path = spark_tmp_path + ("/GPU" if gpu_enabled else "/CPU")
        spark.createDataFrame([(1, "old")], "id INT, value STRING") \
            .coalesce(1) \
            .write.format("delta") \
            .option("delta.enableDeletionVectors", "false") \
            .mode("overwrite") \
            .save(target_path)
        set_delta_num_records(spark, target_path, 0)
        spark.createDataFrame([(1, "new")], "id INT, value STRING") \
            .createOrReplaceTempView(updates_view)
        return spark.sql(f"""
            MERGE INTO delta.`{target_path}` AS target
            USING {updates_view} AS source
            ON target.id = source.id
            WHEN MATCHED THEN UPDATE SET value = source.value
        """).collect()

    conf = copy_and_update(delta_merge_no_cpu_bridge_conf, {
        "spark.databricks.delta.numRecordsValidation.enabled": "true"
    })
    assert_gpu_and_cpu_error(
        do_merge,
        conf=conf,
        error_message="DELTA_NUM_RECORDS_MISMATCH")


def _normalize_table_path(spark, path):
    """Normalizes `path` the way Spark qualifies a table location (through a Hadoop Path).

    Delta rejects a table whose location doesn't end with the path in its identifier
    (DELTA_AMBIGUOUS_PATHS_IN_CREATE_TABLE), so the identifier must already be in this form."""
    return spark._jvm.org.apache.hadoop.fs.Path(path).toString()


def _target_path(spark, spark_tmp_path):
    """Separate target table per run so the CPU and GPU runs of one test don't share state."""
    gpu_enabled = str(spark.conf.get("spark.rapids.sql.enabled", "false")).lower() == "true"
    return _normalize_table_path(spark, spark_tmp_path + ("/GPU" if gpu_enabled else "/CPU"))


def _create_empty_schema_target(spark, path):
    from delta.tables import DeltaTable
    DeltaTable.create(spark).location(path).execute()


def _create_plain_target(spark, path):
    """Creates (id, value) with a single row, id = 0."""
    spark.createDataFrame([(0, "old")], "id BIGINT, value STRING") \
        .write.format("delta").save(path)


def _create_generated_column_target(spark, path, column_kind):
    """Creates (id, value, gen) where `gen` is a "generated" or an "identity" column."""
    from delta.tables import DeltaTable, IdentityGenerator
    generated_always_as = IdentityGenerator() if column_kind == "identity" else "id + 1"
    DeltaTable.create(spark).location(path) \
        .addColumn("id", LongType()) \
        .addColumn("value", StringType()) \
        .addColumn("gen", LongType(), generatedAlwaysAs=generated_always_as) \
        .execute()


def _generated_column_target_creator(column_kind):
    return lambda spark, path: _create_generated_column_target(spark, path, column_kind)


_GPU_MERGE_COMMANDS = ("GpuMergeIntoCommand43x", "GpuMergeIntoCommand")


def _merge_runner(spark_tmp_path, spark_tmp_table_factory, create_target, merge_sql):
    """Returns `run(spark)`: creates the target, runs the MERGE and returns the final table."""
    source_view = spark_tmp_table_factory.get()

    def run(spark):
        target_path = _target_path(spark, spark_tmp_path)
        create_target(spark, target_path)
        spark.createDataFrame([(1, "new")], "id INT, value STRING") \
            .createOrReplaceTempView(source_view)
        spark.sql(merge_sql.format(path=target_path, source=source_view)).collect()
        result = spark.read.format("delta").load(target_path)
        return result.schema.simpleString(), result.collect()

    return run


def _assert_merge_error_before_gpu_command(
        spark_tmp_path, spark_tmp_table_factory, create_target, merge_sql, error_message, conf):
    """Asserts CPU and GPU fail with the same error for a MERGE the Delta analyzer rejects, and
    that no MERGE command was planned for execution (the error is analyzer-owned)."""
    run = _merge_runner(spark_tmp_path, spark_tmp_table_factory, create_target, merge_sql)
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        assert_gpu_and_cpu_error(run, conf=conf, error_message=error_message)
        captured_plans = callback.getResultsWithTimeout(10000)
    finally:
        callback.endCapture()
    # The target's creation is planned before the failing MERGE, so an empty capture means the
    # listener never saw anything and the checks below would pass vacuously.
    assert len(captured_plans) > 0, "No plans were captured, so the MERGE check proves nothing"
    for plan in captured_plans:
        for command in _GPU_MERGE_COMMANDS + ("MergeIntoCommand",):
            assert not callback.contains(plan, command), \
                f"{command} was planned although the analyzer should have rejected the MERGE"


def _assert_merge_succeeds_on_gpu_like_cpu(
        spark_tmp_path, spark_tmp_table_factory, create_target, merge_sql, conf):
    """Asserts the GPU MERGE command ran and produced the same schema and rows as the CPU."""
    run = _merge_runner(spark_tmp_path, spark_tmp_table_factory, create_target, merge_sql)
    cpu_schema, cpu_rows = with_cpu_session(run, conf=conf)
    gpu_schema, gpu_rows = assert_rapids_gpu_merge_ran(
        run, conf, expected_command=_GPU_MERGE_COMMANDS[0])
    assert cpu_schema == gpu_schema
    assert_equal_with_local_sort(cpu_rows, gpu_rows)


@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 MERGE test helper coverage")
@pytest.mark.parametrize("path, expected", [
    ("/tmp//warehouse//GPU", "/tmp/warehouse/GPU"),
    ("file:///tmp//warehouse//GPU", "file:/tmp/warehouse/GPU"),
    ("hdfs:///warehouse//GPU", "hdfs:/warehouse/GPU"),
    ("hdfs://host:9000//warehouse//GPU", "hdfs://host:9000/warehouse/GPU"),
    ("s3a://bucket//warehouse//GPU", "s3a://bucket/warehouse/GPU"),
], ids=["local", "file_no_authority", "hdfs_no_authority", "hdfs_host_port", "s3a"])
def test_delta_merge_target_path_normalization(path, expected):
    """The target path helper keeps the scheme and authority and collapses repeated slashes, so
    the table identifier and the location Spark qualifies for it stay identical."""
    assert with_cpu_session(lambda spark: _normalize_table_path(spark, path)) == expected


empty_schema_error_merge_sqls = [
    "MERGE INTO delta.`{path}` AS target USING {source} AS source ON target.id = source.id "
    "WHEN NOT MATCHED THEN INSERT *",
    "MERGE INTO delta.`{path}` AS target USING {source} AS source ON target.id = source.id "
    "WHEN NOT MATCHED THEN INSERT (id, value) VALUES (source.id, source.value)",
    "MERGE INTO delta.`{path}` AS target USING {source} AS source ON target.id = source.id "
    "WHEN MATCHED THEN UPDATE SET *",
    "MERGE INTO delta.`{path}` AS target USING {source} AS source ON target.id = source.id "
    "WHEN MATCHED THEN DELETE",
]

duplicate_insert_columns_merge_sql = (
    "MERGE INTO delta.`{path}` AS target USING {source} AS source ON target.id = source.id "
    "WHEN NOT MATCHED THEN INSERT (id, ID, value) "
    "VALUES (source.id, source.id, source.value)")


@allow_non_gpu("CreateTableExec", *delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="MERGE into an empty-schema target error was added in OSS Delta 4.3")
@pytest.mark.parametrize("merge_sql", empty_schema_error_merge_sqls,
                         ids=["not_matched_insert_star", "not_matched_insert_columns",
                              "matched_update_star", "matched_delete"])
def test_delta_merge_empty_schema_target_error(
        spark_tmp_path, spark_tmp_table_factory, merge_sql):
    # Without schema evolution, MERGE into a target with no columns must fail with a user error.
    _assert_merge_error_before_gpu_command(
        spark_tmp_path, spark_tmp_table_factory, _create_empty_schema_target, merge_sql,
        "DELTA_MERGE_INTO_EMPTY_SCHEMA_TARGET",
        copy_and_update(delta_merge_no_cpu_bridge_conf, {
            "spark.databricks.delta.schema.autoMerge.enabled": "false"}))


@allow_non_gpu("CreateTableExec", *delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="Case-variant duplicate MERGE column check was added in OSS Delta 4.3")
@pytest.mark.parametrize("auto_merge", [False, True], ids=["no_schema_evolution", "schema_evolution"])
@pytest.mark.parametrize("column_kind", ["generated", "identity"])
def test_delta_merge_case_variant_duplicate_insert_columns_error(
        spark_tmp_path, spark_tmp_table_factory, column_kind, auto_merge):
    _assert_merge_error_before_gpu_command(
        spark_tmp_path, spark_tmp_table_factory, _generated_column_target_creator(column_kind),
        duplicate_insert_columns_merge_sql, "DELTA_DUPLICATE_COLUMNS_ON_INSERT",
        copy_and_update(delta_merge_no_cpu_bridge_conf, {
            "spark.databricks.delta.schema.autoMerge.enabled": str(auto_merge).lower()}))


@allow_non_gpu("CreateTableExec", *delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="MERGE into an empty-schema target was changed in OSS Delta 4.3")
def test_delta_merge_empty_schema_target_with_schema_evolution(
        spark_tmp_path, spark_tmp_table_factory):
    # With schema evolution enabled the source schema is adopted instead of raising an error.
    _assert_merge_succeeds_on_gpu_like_cpu(
        spark_tmp_path, spark_tmp_table_factory, _create_empty_schema_target,
        "MERGE INTO delta.`{path}` AS target USING {source} AS source ON 1 = 0 "
        "WHEN NOT MATCHED THEN INSERT *",
        copy_and_update(delta_merge_no_cpu_bridge_conf, {
            "spark.databricks.delta.schema.autoMerge.enabled": "true"}))


@allow_non_gpu("CreateTableExec", *delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="Case-variant duplicate MERGE column check was added in OSS Delta 4.3")
def test_delta_merge_case_variant_duplicate_insert_columns_plain_table(
        spark_tmp_path, spark_tmp_table_factory):
    # Tables without generated or identity columns keep tolerating case-variant duplicates.
    _assert_merge_succeeds_on_gpu_like_cpu(
        spark_tmp_path, spark_tmp_table_factory, _create_plain_target,
        duplicate_insert_columns_merge_sql, delta_merge_no_cpu_bridge_conf)


@allow_non_gpu(delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("disable_conf", fallback_test_params, ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", dml_deletion_vector_values, ids=idfn)
def test_delta_merge_disabled_fallback(spark_tmp_path, spark_tmp_table_factory, disable_conf, enable_deletion_vectors):
    def checker(data_path, do_merge):
        assert_gpu_fallback_write(do_merge, read_delta_path, data_path,
                                  delta_write_fallback_check, conf=disable_conf)
    merge_sql = "MERGE INTO {dest_table} USING {src_table} ON {dest_table}.a == {src_table}.a" \
                " WHEN NOT MATCHED THEN INSERT *"
    delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory,
                         use_cdf=False, enable_deletion_vectors=enable_deletion_vectors,
                         src_table_func=lambda spark: unary_op_df(spark, SetValuesGen(IntegerType(), range(100))),
                         dest_table_func=lambda spark: unary_op_df(spark, int_gen),
                         merge_sql=merge_sql,
                         check_func=checker)

@allow_non_gpu('ColumnarToRowExec', 'BroadcastExchangeExec','BroadcastHashJoinExec', delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.skipif(supports_delta_lake_deletion_vectors(), reason="Deletion Vectors aren't supported")
def test_delta_merge_fallback_with_deletion_vectors(spark_tmp_path, spark_tmp_table_factory):
    def checker(data_path, do_merge):
        assert_gpu_fallback_write(do_merge, read_delta_path, data_path,
                                  delta_write_fallback_check,
                                  conf=copy_and_update(delta_merge_enabled_conf, {"spark.rapids.sql.format.delta.write.enabled": "false"}))
    merge_sql = "MERGE INTO {dest_table} USING {src_table} ON {dest_table}.a == {src_table}.a" \
                " WHEN NOT MATCHED THEN INSERT *"
    delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory,
                         use_cdf=False, enable_deletion_vectors=True,
                         src_table_func=lambda spark: unary_op_df(spark, SetValuesGen(IntegerType(), range(100))),
                         dest_table_func=lambda spark: unary_op_df(spark, int_gen),
                         merge_sql=merge_sql,
                         check_func=checker)

@allow_non_gpu("ExecutedCommandExec,BroadcastHashJoinExec,ColumnarToRowExec,BroadcastExchangeExec,DataWritingCommandExec", delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_databricks_runtime() and is_before_spark_332(), reason="NOT MATCHED BY SOURCE added in DBR 12.2")
@pytest.mark.skipif((not is_databricks_runtime()) and is_before_spark_340(), reason="NOT MATCHED BY SOURCE added in Delta Lake 2.4")
@pytest.mark.skipif(is_oss_delta_lake_41_to_43(),
                    reason="NOT MATCHED BY SOURCE is supported on the GPU with OSS Delta 4.1+")
@pytest.mark.skipif(is_databricks173_or_later(),
                    reason="NOT MATCHED BY SOURCE is supported on the GPU with Databricks 17.3+")
@pytest.mark.parametrize("enable_deletion_vectors", dml_deletion_vector_values, ids=idfn)
def test_delta_merge_not_matched_by_source_fallback(spark_tmp_path, spark_tmp_table_factory, enable_deletion_vectors):
    def checker(data_path, do_merge):
        assert_gpu_fallback_write(do_merge, read_delta_path, data_path, "ExecutedCommandExec", conf = delta_merge_enabled_conf)
    merge_sql = "MERGE INTO {dest_table} " \
                "USING {src_table} " \
                "ON {src_table}.a == {dest_table}.a " \
                "WHEN MATCHED THEN " \
                "  UPDATE SET {dest_table}.b = {src_table}.b " \
                "WHEN NOT MATCHED THEN " \
                "  INSERT (a, b) VALUES ({src_table}.a, {src_table}.b) " \
                "WHEN NOT MATCHED BY SOURCE AND {dest_table}.b > 0 THEN " \
                "  UPDATE SET {dest_table}.b = 0"
    delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory,
                         use_cdf=False, enable_deletion_vectors=enable_deletion_vectors,
                         src_table_func=lambda spark: binary_op_df(spark, SetValuesGen(IntegerType(), range(10))),
                         dest_table_func=lambda spark: binary_op_df(spark, SetValuesGen(IntegerType(), range(20, 30))),
                         merge_sql=merge_sql,
                         check_func=checker)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not (is_oss_delta_lake_41_to_43() or is_databricks173_or_later()),
                    reason="NOT MATCHED BY SOURCE is supported on the GPU with OSS Delta 4.1+ "
                    "and Databricks 17.3+")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_not_matched_by_source(spark_tmp_path, spark_tmp_table_factory, use_cdf):
    def src_table_func(spark):
        return spark.createDataFrame([(1, 100), (5, 500)], "a INT, b INT")

    def dest_table_func(spark):
        return spark.createDataFrame(
            [(1, 10), (2, 20), (3, 30), (4, -1)], "a INT, b INT")

    merge_sql = "MERGE INTO {dest_table} AS dest " \
                "USING {src_table} AS src " \
                "ON src.a == dest.a " \
                "WHEN MATCHED THEN UPDATE SET dest.b = src.b " \
                "WHEN NOT MATCHED THEN INSERT (a, b) VALUES (src.a, src.b) " \
                "WHEN NOT MATCHED BY SOURCE AND dest.a = 3 THEN DELETE " \
                "WHEN NOT MATCHED BY SOURCE AND dest.b > 0 THEN UPDATE SET dest.b = 0"

    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False, conf=delta_merge_enabled_conf)

    expected = [(1, 100), (2, 0), (4, -1), (5, 500)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    for run in ["CPU", "GPU"]:
        actual = with_cpu_session(
            lambda spark: [tuple(row) for row in
                           read_delta_path(spark, data_path + "/" + run).orderBy("a").collect()],
            conf=delta_merge_enabled_conf)
        assert_equal(expected, actual)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not (is_spark_41x() or is_databricks173_or_later()),
                    reason="NOT MATCHED BY SOURCE is supported on the GPU with OSS Delta 4.1 "
                           "and Databricks 17.3+")
def test_delta_merge_not_matched_by_source_null_safe_keys(spark_tmp_path, spark_tmp_table_factory):
    # Composite null-safe merge key with an update-only NOT MATCHED BY SOURCE clause, the shape
    # used by SCD type 2 pipelines to expire current rows that disappeared from the source.
    def src_table_func(spark):
        return spark.createDataFrame(
            [(1, None, 100), (2, "x", 200), (5, None, 500)], "k1 INT, k2 STRING, v INT")

    def dest_table_func(spark):
        return spark.createDataFrame(
            [(1, None, 10, True), (2, "x", 20, True), (3, None, 30, True), (4, "y", 40, False)],
            "k1 INT, k2 STRING, v INT, current BOOLEAN")

    merge_sql = "MERGE INTO {dest_table} AS dest " \
                "USING {src_table} AS src " \
                "ON dest.k1 <=> src.k1 AND dest.k2 <=> src.k2 " \
                "WHEN MATCHED AND dest.v <> src.v THEN UPDATE SET dest.v = src.v " \
                "WHEN NOT MATCHED THEN " \
                "  INSERT (k1, k2, v, current) VALUES (src.k1, src.k2, src.v, true) " \
                "WHEN NOT MATCHED BY SOURCE AND dest.current THEN UPDATE SET dest.current = false"

    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False, conf=delta_merge_enabled_conf)

    expected = [(1, None, 100, True), (2, "x", 200, True), (3, None, 30, False),
                (4, "y", 40, False), (5, None, 500, True)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    for run in ["CPU", "GPU"]:
        actual = with_cpu_session(
            lambda spark: [tuple(row) for row in
                           read_delta_path(spark, data_path + "/" + run).orderBy("k1").collect()],
            conf=delta_merge_enabled_conf)
        assert_equal(expected, actual)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [None, ["a"], ["b"], ["a", "b"]], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("disable_conf", [
    "spark.rapids.sql.exec.RapidsProcessDeltaMergeJoinExec",
    "spark.rapids.sql.expression.Add"], ids=idfn)
@pytest.mark.parametrize("enable_deletion_vectors", merge_deletion_vector_values(), ids=idfn)
def test_delta_merge_partial_fallback_via_conf(spark_tmp_path, spark_tmp_table_factory,
                                               use_cdf, partition_columns, num_slices, disable_conf, enable_deletion_vectors):
    src_range, dest_range = range(20), range(10, 30)
    # Need to eliminate duplicate keys in the source table otherwise update semantics are ambiguous
    src_table_func = lambda spark: make_df(spark, SetValuesGen(IntegerType(), src_range), num_slices) \
        .groupBy("a").agg(f.max("b").alias("b"),f.min("c").alias("c"))
    dest_table_func = lambda spark: make_df(spark, SetValuesGen(IntegerType(), dest_range), num_slices)
    merge_sql = "MERGE INTO {dest_table} d USING {src_table} s ON d.a == s.a" \
                " WHEN MATCHED THEN UPDATE SET d.a = s.a + 4 WHEN NOT MATCHED THEN INSERT *"
    # Non-deterministic input for each task means we can only reliably compare record counts when using only one task
    compare_logs = num_slices == 1
    conf = copy_and_update(delta_merge_enabled_conf, { disable_conf: "false" })
    assert_delta_sql_merge_collect(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                                   src_table_func, dest_table_func, merge_sql, compare_logs,
                                   partition_columns=partition_columns, conf=conf)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("table_ranges", [(range(20), range(10)),  # partial insert of source
                                          (range(5), range(5)),  # no-op insert
                                          (range(10), range(20, 30))  # full insert of source
                                          ], ids=idfn)
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [None, ["a"], ["b"], ["a", "b"]], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("enable_deletion_vector", merge_deletion_vector_values(), ids=idfn)
def test_delta_merge_not_match_insert_only(spark_tmp_path, spark_tmp_table_factory, table_ranges,
                                           use_cdf, partition_columns, num_slices, enable_deletion_vector):
    do_test_delta_merge_not_match_insert_only(spark_tmp_path, spark_tmp_table_factory,
                                              table_ranges, use_cdf, enable_deletion_vector, partition_columns,
                                              num_slices, num_slices == 1, delta_merge_enabled_conf)

@allow_non_gpu(delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_353(), reason="The conf merge.materializeSource isn't available before Delta 3.3.x")
# As part of the merge command, Delta Lake will try to materialize tables in the process.
# This materialize will not show up as part of the original plan as it's done dynamically from GpuMergeIntoCommand
# therefore we will use the same technique OSS is using to assert it was materialized
# ref: https://github.com/delta-io/delta/blob/4b2beb096017d813475f692270bc20c113c0d974/spark/src/main/scala/org/apache/spark/sql/delta/commands/merge/MergeIntoMaterializeSource.scala#L364
# This test forces materialization by setting the delta property
def test_delta_materialize_merge(spark_tmp_path, spark_tmp_table_factory):
    materialize_conf = copy_and_update(delta_merge_enabled_conf, {"spark.databricks.delta.merge.materializeSource": "all"})
    src_table_func = lambda spark: make_df(spark, SetValuesGen(IntegerType(), range(20)), num_slices=10)
    dest_table_func = lambda spark: make_df(spark, SetValuesGen(IntegerType(), range(10)), num_slices=10)
    merge_sql = "MERGE INTO {dest_table} USING {src_table} ON {dest_table}.a == {src_table}.a" \
                " WHEN NOT MATCHED THEN INSERT *"

    def read_data(spark, path):
        df = read_delta_path(spark, path)
        return df.sort(df.columns)

    def checker(data_path, do_merge):
        cpu_path = data_path + "/CPU"
        gpu_path = data_path + "/GPU"
        # compare resulting dataframe from the merge operation (some older Spark versions return empty here)
        assert_collect(do_merge, data_path, materialize_conf)
        # compare merged table data results, read both via CPU to make sure GPU write can be read by CPU
        cpu_is_checkpointed = with_cpu_session(
            lambda spark: read_data(spark, cpu_path).rdd.isCheckpointed(), conf=materialize_conf)
        gpu_is_checkpointed = with_cpu_session(
            lambda spark: read_data(spark, gpu_path).rdd.isCheckpointed(), conf=materialize_conf)
        assert_equal(cpu_is_checkpointed, gpu_is_checkpointed)

    delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory,
                            use_cdf=False,
                            enable_deletion_vectors=False,
                            src_table_func=src_table_func,
                            dest_table_func=dest_table_func,
                            merge_sql=merge_sql,
                            check_func=checker,
                            partition_columns=None)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("table_ranges_expect_write", [
    ((range(10), range(20)), True),  # partial delete of target
    ((range(5), range(5)), True),  # full delete of target
    ((range(10), range(20, 30)), False)  # no-op delete. gpu write is not expected
], ids=idfn)
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [None, ["a"], ["b"], ["a", "b"]], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("enable_deletion_vector", merge_deletion_vector_values(), ids=idfn)
def test_delta_merge_match_delete_only(spark_tmp_path, spark_tmp_table_factory, table_ranges_expect_write,
                                       use_cdf, partition_columns, num_slices, enable_deletion_vector):
    table_ranges, expect_write = table_ranges_expect_write
    # A DV-only matched delete preserves the original Parquet file. CDF still writes
    # change-data files, so only CDF-off DV deletes are command-only operations.
    expect_parquet_write = expect_write and (not enable_deletion_vector or use_cdf)
    do_test_delta_merge_match_delete_only(
        spark_tmp_path, spark_tmp_table_factory, table_ranges,
        use_cdf, enable_deletion_vector, partition_columns, num_slices,
        num_slices == 1, delta_merge_enabled_conf, expect_write=expect_parquet_write)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("enable_deletion_vector", merge_deletion_vector_values(), ids=idfn)
def test_delta_merge_standard_upsert(spark_tmp_path, spark_tmp_table_factory, use_cdf, num_slices, enable_deletion_vector):
    do_test_delta_merge_standard_upsert(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vector,
                                        num_slices, num_slices == 1, delta_merge_enabled_conf)


@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_lake_row_tracking(),
                    reason="Row tracking needs Delta Lake 3.3 or Databricks 17.3")
@pytest.mark.skipif(is_databricks_runtime(),
                    reason="The Databricks 17.3 GPU merge regenerates row ids until #15884 lands; that PR carries the 17.3 test")
def test_delta_merge_preserves_row_tracking(spark_tmp_path):
    # A matched update and an insert touch a row-tracked target. (A NOT MATCHED BY SOURCE clause
    # runs on the GPU only with Delta 4.1 and Databricks 17.3; the Delta 4.1 case is covered by
    # test_delta_merge_preserves_row_tracking_not_matched_by_source below.) The row
    # ids of the rows that existed before the merge must survive on both engines, whether the row
    # is updated or copied, and the commit version moves only for the updated row. Both tables
    # start from the same single file, so those rows carry the same ids and versions on the CPU
    # and on the GPU and are compared engine to engine, row tracking columns included. The
    # inserted row gets a fresh id that the file layout decides, and the join-based GPU merge
    # lays out files differently from the CPU, so it is checked per engine for freshness only,
    # and the commit logs are not compared as the UPDATE and DELETE tests do.
    conf = copy_and_update(delta_merge_enabled_conf, delta_row_tracking_dml_conf)
    data_path = spark_tmp_path + "/DELTA_DATA"
    with_cpu_session(lambda spark: setup_delta_row_tracking_dest_tables(
        spark, data_path, row_tracking_dml_test_df), conf=conf)
    merge_sql = ("MERGE INTO delta.`{path}` t "
                 "USING (SELECT * FROM VALUES (2, 'B', 'y'), (9, 'I', 'y') AS s(a, b, c)) s "
                 "ON t.a = s.a "
                 "WHEN MATCHED THEN UPDATE SET t.c = s.c "
                 "WHEN NOT MATCHED THEN INSERT *")
    def tracked_rows(spark, path):
        rows = spark.sql(f"SELECT a, b, c, _metadata.row_id AS row_id, "
                         f"_metadata.row_commit_version AS row_commit_version FROM delta.`{path}`")
        return {r["a"]: (r["b"], r["c"], r["row_id"], r["row_commit_version"])
                for r in rows.collect()}

    before = {run: with_cpu_session(lambda spark, p=data_path + "/" + run: tracked_rows(spark, p),
                                    conf=conf) for run in ["CPU", "GPU"]}

    def do_merge(spark, path):
        return spark.sql(merge_sql.format(path=path)).collect()

    # The merge on both engines through the standard write helper. For a Delta test it runs the
    # GPU side under assert_rapids_delta_write, which asserts the GPU Delta write in the plans it
    # captures, and only the GPU merge command writes that way, so a fallback to the CPU command
    # fails here instead of passing on identical results. The helper then reads both tables back
    # on the CPU, tracked columns included, and compares them engine to engine; the inserted
    # row's id is masked because the file layout decides it and the join-based GPU merge lays
    # out files differently from the CPU. The merge's own result row (rows affected, updated,
    # deleted, inserted) is compared between the engines as well.
    results = {}

    def write_func(spark, path):
        results[path] = do_merge(spark, path)

    def read_tracked(spark, path):
        return spark.sql(f"SELECT a, b, c, CASE WHEN a = 9 THEN NULL ELSE _metadata.row_id END AS row_id, "
                         f"_metadata.row_commit_version AS row_commit_version FROM delta.`{path}`")

    assert_gpu_and_cpu_writes_are_equal_collect(write_func, read_tracked, data_path, conf=conf)
    assert_equal(results[data_path + "/CPU"], results[data_path + "/GPU"])

    for run in ["CPU", "GPU"]:
        path = data_path + "/" + run
        after = with_cpu_session(lambda spark: tracked_rows(spark, path), conf=conf)
        assert sorted(after.keys()) == [1, 2, 3, 4, 9], f"{run}: {after}"
        for a in [1, 2, 3, 4]:
            assert after[a][2] == before[run][a][2], \
                f"{run}: row id of a={a} changed: {before[run][a]} -> {after[a]}"
        for a in [1, 3, 4]:  # copied unchanged
            assert after[a][3] == before[run][a][3], \
                f"{run}: commit version of copied a={a} changed: {before[run][a]} -> {after[a]}"
        assert after[2][3] > before[run][2][3], \
            f"{run}: commit version of updated a=2 did not move: {before[run][2]} -> {after[2]}"
        # The inserted row is new to the table: its id and its commit version are both past
        # everything the table held before the merge.
        assert after[9][2] > max(v[2] for v in before[run].values()), \
            f"{run}: inserted row id is not fresh: {after[9]}"
        assert after[9][3] > max(v[3] for v in before[run].values()), \
            f"{run}: inserted row commit version did not advance: {after[9]}"


@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_spark_41x(),
                    reason="NOT MATCHED BY SOURCE runs on the GPU MERGE only with OSS Delta 4.1")
def test_delta_merge_preserves_row_tracking_not_matched_by_source(spark_tmp_path):
    # A matched update and a NOT MATCHED BY SOURCE update on a row-tracked target, the clause the
    # GPU merge accepts only on Delta 4.1. Every row here existed before the merge, so its row id
    # must survive on both engines whether the row was matched by the source or left to the NOT
    # MATCHED BY SOURCE update, and every updated row's commit version must advance. Both tables
    # start from the same single file, so the ids and versions line up engine to engine and the
    # read back is compared column for column, row tracking included, with no inserted row to mask.
    conf = copy_and_update(delta_merge_enabled_conf, delta_row_tracking_dml_conf)
    data_path = spark_tmp_path + "/DELTA_DATA"
    with_cpu_session(lambda spark: setup_delta_row_tracking_dest_tables(
        spark, data_path, row_tracking_dml_test_df), conf=conf)
    # a=2 is matched by the source; a=1, 3 and 4 are not matched by source and take the UPDATE.
    merge_sql = ("MERGE INTO delta.`{path}` t "
                 "USING (SELECT * FROM VALUES (2, 'B', 'y') AS s(a, b, c)) s "
                 "ON t.a = s.a "
                 "WHEN MATCHED THEN UPDATE SET t.c = s.c "
                 "WHEN NOT MATCHED BY SOURCE THEN UPDATE SET t.c = 'z'")

    def tracked_rows(spark, path):
        rows = spark.sql(f"SELECT a, b, c, _metadata.row_id AS row_id, "
                         f"_metadata.row_commit_version AS row_commit_version FROM delta.`{path}`")
        return {r["a"]: (r["b"], r["c"], r["row_id"], r["row_commit_version"])
                for r in rows.collect()}

    before = {run: with_cpu_session(lambda spark, p=data_path + "/" + run: tracked_rows(spark, p),
                                    conf=conf) for run in ["CPU", "GPU"]}

    def do_merge(spark, path):
        return spark.sql(merge_sql.format(path=path)).collect()

    results = {}

    def write_func(spark, path):
        results[path] = do_merge(spark, path)

    def read_tracked(spark, path):
        return spark.sql(f"SELECT a, b, c, _metadata.row_id AS row_id, "
                         f"_metadata.row_commit_version AS row_commit_version FROM delta.`{path}`")

    assert_gpu_and_cpu_writes_are_equal_collect(write_func, read_tracked, data_path, conf=conf)
    assert_equal(results[data_path + "/CPU"], results[data_path + "/GPU"])

    for run in ["CPU", "GPU"]:
        path = data_path + "/" + run
        after = with_cpu_session(lambda spark: tracked_rows(spark, path), conf=conf)
        assert sorted(after.keys()) == [1, 2, 3, 4], f"{run}: {after}"
        # Every row, the matched one and the three not matched by source, keeps its row id and
        # advances its commit version.
        for a in [1, 2, 3, 4]:
            assert after[a][2] == before[run][a][2], \
                f"{run}: row id of a={a} changed: {before[run][a]} -> {after[a]}"
            assert after[a][3] > before[run][a][3], \
                f"{run}: commit version of a={a} did not advance: {before[run][a]} -> {after[a]}"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Issue-specific MERGE smoke coverage for Databricks 17.3+")
def test_delta_merge_standard_upsert_db173_smoke(spark_tmp_path, spark_tmp_table_factory):
    # Keep the issue-specific DBR 17.3 coverage small and deterministic so a single cloud run can
    # quickly validate that the MERGE GPU path is wired up before the broader matrix is exercised.
    do_test_delta_merge_standard_upsert(
        spark_tmp_path,
        spark_tmp_table_factory,
        use_cdf=False,
        enable_deletion_vectors=False,
        num_slices=10,
        compare_logs=False,
        conf=delta_merge_enabled_conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Databricks 17.3+ materializes this MERGE source into an RDD scan")
def test_delta_merge_aliased_ordered_source_db173(spark_tmp_path, spark_tmp_table_factory):
    # Range is ordered by id, so aliasing id gives the source an output ordering whose SortOrder
    # also lists v as an equivalent expression. MERGE materializes the source into an RDD scan
    # that keeps that ordering, and GPU planning must accept it.
    src_table_func = lambda spark: spark.range(10, 30).selectExpr("id", "id AS v")
    dest_table_func = lambda spark: spark.range(20).selectExpr("id", "id * 10 AS v")
    merge_sql = "MERGE INTO {dest_table} t USING {src_table} s ON t.id = s.id" \
                " WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"
    assert_delta_sql_merge_collect(spark_tmp_path, spark_tmp_table_factory, use_cdf=False,
                                   enable_deletion_vectors=False, src_table_func=src_table_func,
                                   dest_table_func=dest_table_func, merge_sql=merge_sql,
                                   compare_logs=False, conf=delta_merge_enabled_conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="NOT MATCHED BY SOURCE is supported on the GPU with Databricks 17.3+")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_not_matched_by_source_db173(spark_tmp_path, spark_tmp_table_factory, use_cdf):
    # Every row path is exercised: matched rows are updated, source-only rows are inserted,
    # target-only rows with b > 0 are updated by the NOT MATCHED BY SOURCE clause and the
    # remaining target-only rows are copied unchanged. The GPU merge processor must be present
    # in the plan, which proves the command did not fall back to the CPU.
    def src_table_func(spark):
        return spark.createDataFrame([(a, a * 10) for a in range(0, 300, 3)], "a INT, b INT")

    def dest_table_func(spark):
        return spark.createDataFrame(
            [(a, -1 if a % 4 == 0 else a) for a in range(0, 200)], "a INT, b INT")

    merge_sql = "MERGE INTO {dest_table} " \
                "USING {src_table} " \
                "ON {src_table}.a == {dest_table}.a " \
                "WHEN MATCHED THEN " \
                "  UPDATE SET {dest_table}.b = {src_table}.b " \
                "WHEN NOT MATCHED THEN " \
                "  INSERT (a, b) VALUES ({src_table}.a, {src_table}.b) " \
                "WHEN NOT MATCHED BY SOURCE AND {dest_table}.b > 0 THEN " \
                "  UPDATE SET {dest_table}.b = 0"
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False,
        assert_func=_assert_gpu_merge_processor,
        conf=delta_merge_no_cpu_bridge_conf)

    def expected_row(a):
        if a % 3 == 0:
            return (a, a * 10)
        if a % 4 == 0:
            return (a, -1)
        return (a, 0)
    expected = [expected_row(a) for a in range(0, 200)] + \
               [(a, a * 10) for a in range(201, 300, 3)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    for run in ["CPU", "GPU"]:
        actual = with_cpu_session(
            lambda spark: [tuple(row) for row in
                           read_delta_path(spark, data_path + "/" + run).orderBy("a").collect()],
            conf=delta_merge_enabled_conf)
        assert_equal(expected, actual)


# MERGEs into grouped_merge_target ON t.id = s.id: the clauses, the source key ranges, the groups
# with a changed row, and, where it differs, the groups whose files the GPU MERGE touches. The
# clauses are in delta_lake_merge_common.py.
_TOUCHED_FILES_MERGES = {
    "nmbs_update_insert": (
        "WHEN MATCHED THEN UPDATE SET t.v = s.v " + touched_files_insert + touched_files_expire,
        [(100, 10, 1), (9000, 5, 1)], [0, 2], None),
    "nmbs_delete_only": (
        "WHEN NOT MATCHED BY SOURCE AND t.grp = 2 AND t.id < 2010 THEN DELETE",
        [(100, 10, 1), (9000, 5, 1)], [2], None),
    "matched_only_conditional": (
        touched_files_update_if_greater,
        [(100, 5, 1), (3000, 5, -1)], [0], None),
    "nmbs_matched_conditional_no_insert": (
        touched_files_update_if_greater + touched_files_expire,
        [(100, 5, 1), (3000, 5, -1)], [0, 2], None),
    # Source rows 3000..3004 match only rows that take no action. The write must see them as
    # matched, or it would insert them, so the GPU touches their file too.
    "nmbs_insert_non_effective": (
        touched_files_update_if_greater + touched_files_insert + touched_files_expire,
        [(100, 5, 1), (3000, 5, -1), (9000, 5, 1)], [0, 2], [0, 2, 3]),
    # The WHEN MATCHED condition is NULL for the matches in group 3, the NOT MATCHED BY SOURCE
    # condition for every row of group 4: neither takes an action.
    "null_conditions": (
        touched_files_update_if_greater +
        "WHEN NOT MATCHED BY SOURCE AND t.note = '2005' THEN DELETE",
        [(100, 5, 1), (3000, 5, None)], [0, 2], None),
    # Row 100 matches an effective and a non-effective source row, row 3000 two non-effective ones.
    "nmbs_duplicates": (
        touched_files_update_if_greater + touched_files_expire,
        [(100, 1, 1), (100, 1, -1), (3000, 1, -1), (3000, 1, -1)], [0, 2], None),
    "nmbs_duplicates_insert": (
        touched_files_update_if_greater + touched_files_insert + touched_files_expire,
        [(100, 1, 1), (100, 1, -1), (9000, 1, 1)], [0, 2], None),
    # Only an unconditional DELETE allows several effective matches of a target row.
    "delete_duplicates_nmbs": (
        "WHEN MATCHED THEN DELETE " + touched_files_expire,
        [(100, 2, 1), (100, 1, 1)], [0, 2], None),
    # Without a WHEN MATCHED clause the matched rows of group 0 take no action, but the write must
    # still see them as matched, or it would insert their source rows, so the GPU write reads
    # their file too, and without persistent DVs rewrites it.
    "nmbs_insert_without_matched": (
        touched_files_insert + touched_files_expire,
        [(100, 5, 1), (9000, 5, 1)], [2], [0, 2]),
    # Only NOT MATCHED BY SOURCE clauses, and every source row is a second match of its target
    # row, among them row 2005 in the file that the clause changes.
    "nmbs_only_duplicates": (
        touched_files_expire,
        [(100, 1, 1), (100, 1, 1), (2005, 1, 1), (2005, 1, 1), (3000, 1, 1), (3000, 1, 1)],
        [2], None),
}
_TOUCHED_FILES_CDF_MERGES = ["nmbs_update_insert", "nmbs_duplicates", "nmbs_duplicates_insert",
                             "nmbs_only_duplicates"]
# The kinds that also run on a table partitioned by grp, in copy-on-write and with persistent
# DVs: an update in one partition, and updates with inserts into a new partition, the second with
# duplicate matches. Each group is then a partition of one file, and every changed group is a
# touched one, so the partition counters equal the CPU's.
_TOUCHED_FILES_PARTITIONED_MERGES = ["matched_only_conditional", "nmbs_update_insert",
                                     "nmbs_duplicates_insert"]
# The partitioned kinds for which the Databricks CPU MERGE with persistent DVs may rewrite the
# changed file instead of adding a DV to it (seen on Databricks 17.3, for a MERGE with only a WHEN
# MATCHED clause). The GPU MERGE adds the DV, as it does to every changed file with a row left; the
# tables are the same.
_TOUCHED_FILES_CPU_REWRITES_PARTITIONED = ["matched_only_conditional"]
# The logical counters, which do not depend on the touched files. The CPU MERGE reports no source
# rows for some of the MERGEs, so the GPU's numSourceRows is checked against the source instead.
_TOUCHED_FILES_ROW_COUNTERS = [
    "numTargetRowsInserted", "numTargetRowsUpdated", "numTargetRowsDeleted",
    "numTargetRowsMatchedUpdated", "numTargetRowsMatchedDeleted",
    "numTargetRowsNotMatchedBySourceUpdated", "numTargetRowsNotMatchedBySourceDeleted"]
# The DVs that the CPU and the GPU MERGE add to the changed files.
_TOUCHED_FILES_DV_COUNTERS = [
    "numTargetDeletionVectorsAdded", "numTargetDeletionVectorsUpdated",
    "numTargetDeletionVectorsRemoved"]
# The helper column of the window with which the GPU write keeps one joined pair per target row
# (GpuMergeIntoCommand.DUPLICATE_MATCH_RANK_COL).
_DUPLICATE_MATCH_RANK_COL = "_duplicate_match_rank_"
# The MERGEs of _TOUCHED_FILES_MERGES whose copy-on-write write needs that window: a target row
# matches several source rows, of which at most one takes a WHEN MATCHED action, and the write
# must emit that row once. With persistent DVs the write emits only the rows that take an action,
# at most one pair per target row, so it never needs the window. The other MERGEs have no such
# target row, so a window there would only cost a shuffle.
_TOUCHED_FILES_DUPLICATE_WINDOW = {"nmbs_duplicates", "nmbs_duplicates_insert",
                                   "nmbs_only_duplicates"}


def _merge_command_metrics(plans, keys, require=True):
    """The metrics `keys` of the MERGE command in `plans`, CPU or GPU: the last node that reports
    numTargetFilesAfterSkipping. Without `require`, None if no node reports them."""
    nodes = [node for plan in plans for node in collect_plan_nodes(plan, include_wrapped=True)
             if plan_metric(node, "numTargetFilesAfterSkipping") is not None]
    assert nodes or not require, "No captured plan node reports the MERGE metrics"
    return {key: plan_metric(nodes[-1], key) for key in keys} if nodes else None


def _has_gpu_merge_write(plans):
    """Whether `plans` run the GPU MERGE processor or a Delta write."""
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    return any(callback.contains(plan, cls) for plan in plans
               for cls in ["GpuRapidsProcessDeltaMergeJoinExec"] + delta_write)


def _assert_touched_files_merge(spark_tmp_path, spark_tmp_table_factory, merge_condition,
                                clauses, source_ranges, changed, touched, persistent_dv,
                                use_cdf=False, kept=None, partition_columns=None,
                                extra_conf=None, duplicate_window=None,
                                cpu_rewrites_with_dvs=False, source="{src_table}",
                                source_rows=None, check_gpu_plans=None):
    """Runs a MERGE into grouped_merge_target on the CPU and the GPU and compares the results, the
    tables and the logical and DV counters. `changed` are the groups with a changed row and
    `touched` the groups whose files the GPU joins with the source to write the changes. Without
    persistent DVs the MERGE removes the touched files, with them the changed ones: a changed file
    with a row left gets a DV, one whose rows all change is removed without one. The DV counter of
    the GPU MERGE must equal the files that its commit adds with a DV. The CPU MERGE removes the
    changed files, so with persistent DVs, or when the changed files are the touched ones, the
    removed-file counter equals the CPU's too, and so do the partition counters of a partitioned
    table. A counter that a MERGE does not report reads as "0", so a GPU MERGE that stops
    reporting one passes where the CPU's is 0. A MERGE without touched files and insert clauses
    writes nothing. `kept`, if given, are the groups whose files remain after skipping by
    statistics, which the file, byte and partition counters of the GPU MERGE command must report.
    The Databricks CPU MERGE does not skip by every NOT MATCHED BY SOURCE condition, so its
    counters are only shown. `duplicate_window`, if given, is whether the GPU write keeps one
    joined pair per target row with a window. `cpu_rewrites_with_dvs` says that with persistent
    DVs the CPU MERGE may rewrite the changed files instead of adding DVs to them, while the GPU
    MERGE adds the DVs; then only the logical counters are compared. `source` is the MERGE's
    source, in which "{src_table}" names the table of `source_ranges`, and `source_rows` the
    numSourceRows the GPU MERGE must report, by default the rows of `source_ranges`.
    `check_gpu_plans(plans)`, if given, checks the plans that the GPU MERGE ran."""
    conf = copy_and_update(_persistent_dv_merge_conf, {
        "spark.databricks.delta.merge.deletionVectors.persistent": str(persistent_dv).lower(),
        # The expectations for the CPU MERGE below are those of the Databricks low shuffle MERGE,
        # the default, which removes only the files with a changed row.
        "spark.databricks.delta.merge.lowShuffle.enabled": "true",
        # The Databricks runtime filters of the joins stay on the CPU.
        "spark.cudf.sql.expression.cpuBridge.enabled": "false"}, extra_conf or {})
    expect_write = bool(touched) or touched_files_insert in clauses
    captured_plans = {"CPU": [], "GPU": []}
    file_groups = {}
    target_files = {}

    def groups_by_file(spark, path):
        rows = read_delta_path(spark, path) \
            .select(f.input_file_name().alias("file"), "grp").distinct().collect()
        groups = {os.path.basename(row.file): row.grp for row in rows}
        assert sorted(groups.values()) == list(range(grouped_merge_target_files)), groups
        return groups

    def live_files(spark, path):
        """The add actions of the files in the table: replayed in version order, a commit's
        removes before its adds, as a deletion vector update removes and adds the same path."""
        files = {}
        for _, actions in sorted(read_delta_logs(spark, path + "/_delta_log/*.json").items()):
            for action in actions:
                if "remove" in action:
                    files.pop(action["remove"]["path"], None)
            for action in actions:
                if "add" in action:
                    files[action["add"]["path"]] = action["add"]
        return list(files.values())

    def assert_func(do_merge, data_path, conf, expect_write=True):
        for run in ["CPU", "GPU"]:
            file_groups[run] = with_cpu_session(
                lambda spark, run=run: groups_by_file(spark, data_path + "/" + run), conf=conf)
            target_files[run] = with_cpu_session(
                lambda spark, run=run: live_files(spark, data_path + "/" + run), conf=conf)
        cpu_result = run_capturing_plans(
            lambda: with_cpu_session(lambda spark: do_merge(spark, data_path + "/CPU"), conf=conf),
            captured_plans["CPU"])

        def gpu_merge(spark):
            with _assert_discovery_dvs_unpersisted(spark):
                return do_merge(spark, data_path + "/GPU")

        gpu_result = assert_rapids_delta_write(
            gpu_merge, conf=conf,
            required_gpu_classes=delta_write if expect_write else [],
            expected_command="GpuMergeIntoCommand", captured_plans_out=captured_plans["GPU"])
        assert_equal(cpu_result, gpu_result)

    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=persistent_dv,
        src_table_func=lambda spark: grouped_merge_source(spark, source_ranges),
        dest_table_func=grouped_merge_target,
        merge_sql=f"MERGE INTO {{dest_table}} t USING {source} s ON {merge_condition} " +
                  clauses,
        compare_logs=False, partition_columns=partition_columns, conf=conf,
        assert_func=assert_func, expect_write=expect_write)

    data_path = spark_tmp_path + "/DELTA_DATA"

    def removed_and_dv_groups(spark, run):
        """The groups of the files that the MERGE commit removes, and of those it adds with a
        DV, which before the MERGE had none."""
        merges = merge_commits(spark, data_path + "/" + run)
        assert len(merges) == 1, f"{run}: {len(merges)} MERGE commits"
        added = [action["add"] for action in merges[0] if "add" in action]
        if run == "GPU" and not expect_write:
            assert not added, f"The GPU MERGE wrote without a change: {added}"
        removed = sorted(file_groups[run][os.path.basename(action["remove"]["path"])]
                         for action in merges[0] if "remove" in action)
        with_dv = sorted(file_groups[run][os.path.basename(add["path"])]
                         for add in added if add.get("deletionVector"))
        return removed, with_dv

    dv_groups = {}
    for run, expected in [("CPU", changed), ("GPU", changed if persistent_dv else touched)]:
        actual, dv_groups[run] = with_cpu_session(
            lambda spark, run=run: removed_and_dv_groups(spark, run), conf=conf)
        assert actual == expected, f"{run} removed the files of groups {actual}, not {expected}"
        # Only a changed file can get a DV, and only with persistent DVs.
        assert set(dv_groups[run]) <= (set(changed) if persistent_dv else set()), \
            f"{run} added DVs to the files of groups {dv_groups[run]}"

    # Every MERGE here has WHEN MATCHED or NOT MATCHED BY SOURCE clauses, so with persistent DVs
    # discovery builds them, unless the conf turns that off (and the GPU run above checked that
    # they were released).
    has_ids = _has_discovery_file_ids(captured_plans["GPU"])
    expect_ids = persistent_dv and conf.get(_DISCOVERY_DV_CONF, "true") == "true"
    assert has_ids == expect_ids, f"Discovery deletion vectors built: {has_ids}"
    if persistent_dv and not expect_ids and changed:
        # Then the GPU MERGE finds the rows that get a DV by joining the source with the touched
        # files again.
        assert _joins_again(captured_plans["GPU"]), "The GPU MERGE did not join again"
    if not expect_write:
        assert not _has_gpu_merge_write(captured_plans["GPU"]), \
            "The GPU MERGE planned its write without touched files"
    else:
        # The GPU MERGE joins the source with the files of the touched groups only, so without
        # touched files its write reads no target file.
        for scan in _merge_join_scans(captured_plans["GPU"], file_scans_only=True,
                                      require=bool(touched)):
            read = sorted(file_groups["GPU"][os.path.basename(path)]
                          for path in _scan_reads_by_file(scan))
            assert read == touched, f"The merge join read the files of groups {read}, not {touched}"

    counters = _TOUCHED_FILES_ROW_COUNTERS + _TOUCHED_FILES_DV_COUNTERS
    if cpu_rewrites_with_dvs:
        # Whether the CPU MERGE rewrites these files or adds DVs depends on the runtime, so only
        # the GPU MERGE's DVs are checked.
        assert persistent_dv and dv_groups["GPU"] == changed, \
            (f"Expected the GPU MERGE to add DVs to the changed files; DVs added to groups: "
             f"CPU {dv_groups['CPU']}, GPU {dv_groups['GPU']}")
        counters = _TOUCHED_FILES_ROW_COUNTERS
    elif persistent_dv or touched == changed:
        counters = counters + ["numTargetFilesRemoved"]
        if partition_columns:
            counters = counters + ["numTargetPartitionsRemovedFrom", "numTargetPartitionsAddedTo"]
    if not persistent_dv and touched == changed:
        counters = counters + ["numTargetRowsCopied", "numOutputRows"]
    cpu_metrics, gpu_metrics = [
        with_cpu_session(
            lambda spark, run=run: _merge_history_metrics(spark, data_path + "/" + run)[-1],
            conf=conf)
        for run in ["CPU", "GPU"]]
    for key in counters:
        cpu_value, gpu_value = cpu_metrics.get(key, "0"), gpu_metrics.get(key, "0")
        assert cpu_value == gpu_value, \
            (f"{key}: CPU {cpu_value}, GPU {gpu_value}. CPU history metrics {cpu_metrics}, "
             f"DVs added to groups {dv_groups['CPU']}; GPU history metrics {gpu_metrics}, "
             f"DVs added to groups {dv_groups['GPU']}")
    if source_rows is None:
        source_rows = sum(count for _, count, _ in source_ranges)
    assert int(gpu_metrics["numSourceRows"]) == source_rows, \
        (f"GPU numSourceRows {gpu_metrics['numSourceRows']}, not {source_rows} (CPU "
         f"{cpu_metrics.get('numSourceRows')}): {gpu_metrics}")
    # No file had a DV before the MERGE, so each file that its commit adds with one counts as a DV
    # added.
    assert int(gpu_metrics.get("numTargetDeletionVectorsAdded", "0")) == len(dv_groups["GPU"]), \
        f"GPU MERGE added DVs to the files of groups {dv_groups['GPU']}: {gpu_metrics}"
    if not persistent_dv:
        assert int(gpu_metrics["numTargetFilesRemoved"]) == len(touched), gpu_metrics

    if kept is not None:
        # The files, bytes and partitions before and after skipping, from the table the GPU MERGE
        # ran on. The GPU, unlike the Databricks CPU MERGE, also skips by the NOT MATCHED BY
        # SOURCE conditions, so only the GPU's must be the expected ones. As the CPU's, the
        # partition counter of an unpartitioned table is 0.
        before = target_files["GPU"]
        after = [add for add in before
                 if file_groups["GPU"][os.path.basename(add["path"])] in kept]
        partitions = {tuple(sorted(add.get("partitionValues", {}).items())) for add in after}
        expected = {
            "numTargetFilesBeforeSkipping": len(before),
            "numTargetBytesBeforeSkipping": sum(add["size"] for add in before),
            "numTargetFilesAfterSkipping": len(after),
            "numTargetBytesAfterSkipping": sum(add["size"] for add in after),
            "numTargetPartitionsAfterSkipping": 0 if partitions == {()} else len(partitions)}
        actual = _merge_command_metrics(captured_plans["GPU"], expected)
        cpu_actual = _merge_command_metrics(captured_plans["CPU"], expected, require=False)
        assert actual == expected, \
            f"GPU MERGE skipping counters {actual}, not {expected} (CPU MERGE: {cpu_actual})"

    if duplicate_window is not None:
        has_window = _has_output_column(captured_plans["GPU"], _DUPLICATE_MATCH_RANK_COL)
        assert has_window == duplicate_window, \
            f"The GPU write kept one pair per target row with a window: {has_window}"
    if check_gpu_plans is not None:
        check_gpu_plans(captured_plans["GPU"])


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Row-level touched files require Databricks 17.3+")
@pytest.mark.parametrize("merge_kind,use_cdf,partitioned",
                         [(kind, False, False) for kind in _TOUCHED_FILES_MERGES] +
                         [(kind, True, False) for kind in _TOUCHED_FILES_CDF_MERGES] +
                         [(kind, False, True) for kind in _TOUCHED_FILES_PARTITIONED_MERGES],
                         ids=idfn)
@pytest.mark.parametrize("persistent_dv", [False, True], ids=idfn)
def test_delta_merge_touched_files_db173(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, use_cdf, partitioned,
        persistent_dv):
    """A MERGE touches only the files with a row that a clause changes, and, with a WHEN NOT
    MATCHED clause, the files of the matched rows. The rows of the other files stay in place. The
    copy-on-write write keeps one joined pair per target row with a window only where it has to
    (_TOUCHED_FILES_DUPLICATE_WINDOW), the DV write never."""
    clauses, source_ranges, changed, touched = _TOUCHED_FILES_MERGES[merge_kind]
    _assert_touched_files_merge(
        spark_tmp_path, spark_tmp_table_factory, "t.id = s.id", clauses, source_ranges,
        changed, touched or changed, persistent_dv, use_cdf=use_cdf,
        partition_columns=["grp"] if partitioned else None,
        duplicate_window=not persistent_dv and merge_kind in _TOUCHED_FILES_DUPLICATE_WINDOW,
        cpu_rewrites_with_dvs=persistent_dv and partitioned and
        merge_kind in _TOUCHED_FILES_CPU_REWRITES_PARTITIONED)


def _assert_adaptive_plans(plans):
    """The GPU MERGE's discovery join, which records the touched files by the helper column
    _file_name_, and its write, which keeps one pair per target row by the window's helper
    column, ran as adaptive plans, and every node of them on the GPU but the adaptive wrappers
    and the CPU scan of the materialized source, an RDD."""
    wrappers = {"AdaptiveSparkPlanExec", "ShuffleQueryStageExec", "BroadcastQueryStageExec",
                "ResultQueryStageExec", "AQEShuffleReadExec", "ReusedExchangeExec",
                "RDDScanExec", "WholeStageCodegenExec"}
    for column in ["_file_name_", _DUPLICATE_MATCH_RANK_COL]:
        selected = [plan for plan in plans if _has_output_column([plan], column)]
        assert selected, f"No captured plan has the column {column}"
        for plan in selected:
            names = [node.getClass().getSimpleName()
                     for node in collect_plan_nodes(plan, include_wrapped=True)]
            assert "AdaptiveSparkPlanExec" in names, \
                f"The plan with {column} is not adaptive: {names}"
            cpu = [name for name in names if not name.startswith("Gpu") and name not in wrappers]
            assert not cpu, f"The plan with {column} has CPU nodes {cpu}: {names}"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Row-level touched files require Databricks 17.3+")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_touched_files_aqe_db173(spark_tmp_path, spark_tmp_table_factory, use_cdf):
    """With adaptive query execution, the copy-on-write MERGE touches the same files, and its
    write keeps one joined pair per target row with a window, for a MERGE where target rows match
    several source rows (nmbs_duplicates_insert). The other tests of the touched files run
    without it."""
    clauses, source_ranges, changed, touched = _TOUCHED_FILES_MERGES["nmbs_duplicates_insert"]
    _assert_touched_files_merge(
        spark_tmp_path, spark_tmp_table_factory, "t.id = s.id", clauses, source_ranges,
        changed, touched or changed, persistent_dv=False, use_cdf=use_cdf,
        extra_conf={"spark.sql.adaptive.enabled": "true"}, duplicate_window=True,
        check_gpu_plans=_assert_adaptive_plans)


_ALL_GROUPS = list(range(grouped_merge_target_files))
_NO_PAIR_SOURCE = [(100, 5, 1)]
# MERGEs whose discovery join has no matched pair, which the optimizer can prove for an ON
# condition of false or a source that it knows to be empty, and then removes the join's source
# scan. With NOT MATCHED BY SOURCE clauses the right outer join becomes the target with NULL
# source columns. Each entry has the merge condition, the clauses, the groups with a changed row,
# the touched groups, the groups that remain after skipping and the rows of the table after the
# MERGE, and optionally the source (see _assert_touched_files_merge; by default the source table),
# the numSourceRows of the MERGE (by default the source table's rows), more conf,
# "fail_if_source_changed" (and "fail_if_source_changed_with_dvs" for persistent DVs, by default
# the same) and "partitioned_kept", the groups that remain after skipping in a table
# partitioned by grp (by default the same). The source table has the rows of _NO_PAIR_SOURCE, and
# the target 8000 rows. The MERGEs run with failIfSourceChanged, which compares the source rows
# that discovery and the write count, unless "fail_if_source_changed" is False.
_NO_PAIR_MERGES = {
    # Deletes every row: the table must be empty.
    "on_false_delete": {
        "condition": "false", "clauses": "WHEN NOT MATCHED BY SOURCE THEN DELETE",
        "changed": _ALL_GROUPS, "touched": _ALL_GROUPS, "kept": _ALL_GROUPS, "rows": 0},
    "on_false_conditional_delete": {
        "condition": "false",
        "clauses": "WHEN NOT MATCHED BY SOURCE AND t.grp = 2 THEN DELETE",
        "changed": [2], "touched": [2], "kept": [2], "rows": 7000},
    # Changes 10 rows of a file, so copy-on-write copies the others and a DV marks the 10.
    # Partitioned by grp, the condition ANDs the partition column and a data column. Statistics
    # hold no partition column, so Delta skips by `t.id < 2010` only.
    "on_false_expire": {
        "condition": "false", "clauses": touched_files_expire,
        "changed": [2], "touched": [2], "kept": [2], "rows": 8000, "partitioned_kept": [0, 1, 2]},
    # With an unconditional WHEN MATCHED clause discovery records every joined row's file.
    "on_false_matched_delete": {
        "condition": "false",
        "clauses": "WHEN MATCHED THEN DELETE WHEN NOT MATCHED BY SOURCE AND t.grp = 2 THEN DELETE",
        "changed": [2], "touched": [2], "kept": [2], "rows": 7000},
    # With an insert clause the write's full outer join on false is a nested loop join on the
    # CPU. Spark reads the streamed side of a full outer nested loop join twice, once to join the
    # rows and once to emit the broadcast rows without a match. The GPU MERGE's write counts every
    # row of this source twice (seen on Databricks 17.3), as it would if the source were the
    # streamed side, so failIfSourceChanged would fail it where the CPU MERGE succeeds. It runs
    # without failIfSourceChanged, as on_false_matched_insert does.
    "on_false_expire_insert": {
        "condition": "false", "clauses": touched_files_insert + touched_files_expire,
        "changed": [2], "touched": [2], "kept": [2], "rows": 8005,
        "fail_if_source_changed": False},
    # Without NOT MATCHED BY SOURCE clauses discovery is an inner join, and every file is skipped.
    # Copy-on-write writes with the full outer join of on_false_expire_insert, so it runs without
    # failIfSourceChanged; with persistent DVs, with it.
    "on_false_matched_insert": {
        "condition": "false", "clauses": "WHEN MATCHED THEN DELETE " + touched_files_insert,
        "changed": [], "touched": [], "kept": [], "rows": 8005,
        "fail_if_source_changed": False, "fail_if_source_changed_with_dvs": True},
    # A false conjunct of the merge condition, next to the key and a condition on the target, with
    # a WHEN MATCHED clause, so that skipping must find the false among the target's conjuncts.
    "key_and_false_delete": {
        "condition": "t.id = s.id AND t.grp >= 0 AND false",
        "clauses": "WHEN MATCHED THEN DELETE WHEN NOT MATCHED BY SOURCE AND t.grp = 2 THEN DELETE",
        "changed": [2], "touched": [2], "kept": [2], "rows": 7000},
    # Two NOT MATCHED BY SOURCE clauses, which change two files. Partitioned by grp, Delta skips by
    # `t.id < 2010 OR t.id < 3010` only, as for on_false_expire.
    "on_false_two_clauses": {
        "condition": "false",
        "clauses": "WHEN NOT MATCHED BY SOURCE AND t.grp = 2 AND t.id < 2010 THEN DELETE "
                   "WHEN NOT MATCHED BY SOURCE AND t.grp = 3 AND t.id < 3010 "
                   "THEN UPDATE SET t.is_current = false",
        "changed": [2, 3], "touched": [2, 3], "kept": [2, 3], "rows": 7990,
        "partitioned_kept": [0, 1, 2, 3]},
    # The source is empty by its definition, and not materialized, so the optimizer knows it.
    "empty_source_delete": {
        "condition": "t.id = s.id", "source": "(SELECT * FROM {src_table} WHERE false)",
        "clauses": "WHEN NOT MATCHED BY SOURCE AND t.grp = 2 THEN DELETE",
        "changed": [2], "touched": [2], "kept": [2], "rows": 7000, "source_rows": 0,
        "conf": {"spark.databricks.delta.merge.materializeSource": "none"}},
}


# The MERGEs whose write is a nested loop join, which stays on the CPU: the outer joins on false
# that keep the source rows to insert, for on_false_expire_insert, and for
# on_false_matched_insert in copy-on-write (seen on Databricks 17.3; not with persistent DVs).
_NO_PAIR_CPU_JOINS = {("on_false_expire_insert", False), ("on_false_expire_insert", True),
                      ("on_false_matched_insert", False)}


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Row-level touched files require Databricks 17.3+")
@pytest.mark.parametrize("merge_kind,use_cdf,partitioned,persistent_dv,discovery_dvs", [
    pytest.param(kind, use_cdf, partitioned, persistent_dv, discovery_dvs, marks=[
        allow_non_gpu_conditional((kind, persistent_dv) in _NO_PAIR_CPU_JOINS,
                                  "BroadcastNestedLoopJoinExec", "BroadcastExchangeExec")])
    for kind, use_cdf, partitioned, persistent_dv, discovery_dvs in
    [(kind, use_cdf, partitioned, persistent_dv, True)
     for kind, use_cdf, partitioned in
     [(kind, False, False) for kind in _NO_PAIR_MERGES] +
     [("on_false_expire", True, False), ("on_false_delete", True, False),
      ("on_false_expire", False, True), ("on_false_two_clauses", False, True)]
     for persistent_dv in (False, True)] +
    # Persistent DVs built by joining the touched files with the source again after the write.
    [(kind, False, False, True, False) for kind in ["on_false_delete", "on_false_expire"]]],
    ids=idfn)
def test_delta_merge_touched_files_without_pairs_db173(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, use_cdf, partitioned, persistent_dv,
        discovery_dvs):
    """A MERGE whose discovery join the optimizer proves to have no matched pair changes the
    files of the rows that a clause changes as the CPU MERGE does, and reports every source row
    in numSourceRows although the optimizer removed the source scan of the join that counts
    them. Copy-on-write records the touched files in a projection below a filter, which must not
    fold to false and take the projection with it. Persistent DVs built in discovery need no such
    filter, but count the source rows in the same join. With discovery_dvs off, discovery records
    the touched files as copy-on-write does, and the DVs are built by joining those files with the
    source again; two kinds sample that mode."""
    merge = _NO_PAIR_MERGES[merge_kind]
    conf = copy_and_update(merge.get("conf", {}), {
        "spark.databricks.delta.merge.failIfSourceChanged":
            str(merge.get("fail_if_source_changed_with_dvs" if persistent_dv else "",
                          merge.get("fail_if_source_changed", True))).lower(),
        _DISCOVERY_DV_CONF: str(discovery_dvs).lower()})
    _assert_touched_files_merge(
        spark_tmp_path, spark_tmp_table_factory, merge["condition"], merge["clauses"],
        _NO_PAIR_SOURCE, merge["changed"], merge["touched"], persistent_dv, use_cdf=use_cdf,
        kept=merge.get("partitioned_kept", merge["kept"]) if partitioned else merge["kept"],
        partition_columns=["grp"] if partitioned else None,
        source=merge.get("source", "{src_table}"), source_rows=merge.get("source_rows"),
        extra_conf=conf)
    rows = merge["rows"]
    count = with_cpu_session(
        lambda spark: read_delta_path(spark, spark_tmp_path + "/DELTA_DATA/GPU").count())
    assert count == rows, f"The GPU MERGE left {count} rows, not {rows}"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Row-level touched files require Databricks 17.3+")
@pytest.mark.parametrize("clauses", [
    touched_files_update_if_greater,
    touched_files_update_if_greater +
    "WHEN NOT MATCHED BY SOURCE AND t.note = 'none' THEN DELETE"],
    ids=["matched_only", "not_matched_by_source"])
@pytest.mark.parametrize("persistent_dv", [False, True], ids=idfn)
def test_delta_merge_without_changes_db173(spark_tmp_path, spark_tmp_table_factory, clauses,
                                           persistent_dv):
    """A MERGE whose matched and target-only rows take no action touches no file and writes
    nothing, so it does not scan the source again, and failIfSourceChanged has nothing to
    compare."""
    conf = copy_and_update(_persistent_dv_merge_conf, {
        "spark.databricks.delta.merge.deletionVectors.persistent": str(persistent_dv).lower(),
        "spark.databricks.delta.merge.failIfSourceChanged": "true"})
    captured_plans = []

    def assert_func(do_merge, data_path, conf, expect_write=True):
        cpu_result = with_cpu_session(lambda spark: do_merge(spark, data_path + "/CPU"), conf=conf)

        def gpu_merge(spark):
            with _assert_discovery_dvs_unpersisted(spark):
                return do_merge(spark, data_path + "/GPU")

        gpu_result = assert_rapids_delta_write(
            gpu_merge, conf=conf, required_gpu_classes=[],
            expected_command="GpuMergeIntoCommand", captured_plans_out=captured_plans)
        assert_equal(cpu_result, gpu_result)

    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=persistent_dv,
        src_table_func=lambda spark: grouped_merge_source(spark, [(3000, 5, -1)]),
        dest_table_func=grouped_merge_target,
        merge_sql="MERGE INTO {dest_table} t USING {src_table} s ON t.id = s.id " + clauses,
        compare_logs=False, conf=conf, assert_func=assert_func)

    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    assert not any(callback.contains(plan, "GpuRapidsProcessDeltaMergeJoinExec")
                   for plan in captured_plans), "The GPU MERGE ran its write"
    # With persistent DVs discovery builds them, and gpu_merge checked that they were released.
    has_ids = _has_discovery_file_ids(captured_plans)
    assert has_ids == persistent_dv, f"Discovery deletion vectors built: {has_ids}"
    logs = with_cpu_session(
        lambda spark: read_delta_logs(spark, spark_tmp_path + "/DELTA_DATA/GPU/_delta_log/*.json"),
        conf=conf)
    actions = [action for _, log in sorted(logs.items()) for action in log]
    assert not [action for action in actions if "remove" in action], "The GPU MERGE removed files"
    assert len([action for action in actions if "add" in action]) == grouped_merge_target_files


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Row-level touched files require Databricks 17.3+")
def test_delta_merge_insert_only_without_second_scan_db173(spark_tmp_path,
                                                           spark_tmp_table_factory):
    """An insert-only MERGE scans the source once, so failIfSourceChanged has no second scan to
    compare."""
    conf = copy_and_update(_persistent_dv_merge_conf, {
        "spark.databricks.delta.merge.failIfSourceChanged": "true"})
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=False,
        src_table_func=lambda spark: grouped_merge_source(spark, [(3000, 5, 1), (9000, 5, 1)]),
        dest_table_func=grouped_merge_target,
        merge_sql="MERGE INTO {dest_table} t USING {src_table} s ON t.id = s.id " +
                  touched_files_insert,
        compare_logs=False, conf=conf, assert_func=_assert_merge_capturing_plans([]))


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Row-level touched files require Databricks 17.3+")
@pytest.mark.parametrize("merge_kind", list(skipping_merges), ids=idfn)
@pytest.mark.parametrize("persistent_dv", [False, True], ids=idfn)
def test_delta_merge_skips_files_by_not_matched_by_source_db173(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, persistent_dv):
    """With WHEN NOT MATCHED BY SOURCE clauses, file statistics skip the files whose rows can
    neither match a source row nor take a NOT MATCHED BY SOURCE action (skipping_merges). The GPU
    MERGE reports the files, bytes and partitions that remain; the Databricks CPU MERGE skips
    fewer files and reports other counts, which the test only shows."""
    case = skipping_merges[merge_kind]
    _assert_touched_files_merge(
        spark_tmp_path, spark_tmp_table_factory, case["condition"], case["clauses"],
        case["source"], case["changed"], case["changed"], persistent_dv, kept=case["kept"],
        partition_columns=case.get("partition_columns"), extra_conf=case.get("conf"))


# How the classic MERGE of the ANSI cast tests writes: without deletion vectors, with persistent
# deletion vectors that discovery builds, or with ones that a second join of the source with the
# touched files builds (discovery DVs disabled).
_ANSI_CAST_DV_MODES = ["no_dvs", "discovery_dvs", "second_join_dvs"]


def _assert_classic_ansi_cast_merge(spark_tmp_path, spark_tmp_table_factory, merge_kind, dv_mode):
    dvs = dv_mode != "no_dvs"
    assert_ansi_cast_merge(
        spark_tmp_path, spark_tmp_table_factory, merge_kind,
        copy_and_update(_persistent_dv_merge_conf, {
            "spark.databricks.delta.merge.deletionVectors.persistent": str(dvs).lower(),
            _DISCOVERY_DV_CONF: str(dv_mode != "second_join_dvs").lower()}),
        enable_deletion_vectors=dvs, expected_command="GpuMergeIntoCommand")


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Row-level touched files require Databricks 17.3+")
@pytest.mark.parametrize("merge_kind", list(ansi_cast_nmbs_merges), ids=idfn)
@pytest.mark.parametrize("dv_mode", _ANSI_CAST_DV_MODES, ids=idfn)
def test_delta_merge_not_matched_by_source_ansi_cast_db173(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, dv_mode):
    """Under ANSI, the CPU MERGE does not evaluate the NOT MATCHED BY SOURCE condition, which casts
    `code`, for the matched rows, whose `code` is not a number, and succeeds. The GPU MERGE must
    succeed with the same result and table (ansi_cast_nmbs_merges)."""
    _assert_classic_ansi_cast_merge(spark_tmp_path, spark_tmp_table_factory, merge_kind, dv_mode)


# The NOT MATCHED BY SOURCE kinds whose files are skipped by their condition alone.
_ANSI_CAST_NMBS_ONLY_MERGES = ["nmbs_delete", "nmbs_update"]


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Row-level touched files require Databricks 17.3+")
@pytest.mark.parametrize("merge_kind", _ANSI_CAST_NMBS_ONLY_MERGES, ids=idfn)
@pytest.mark.parametrize("dv_mode", ["no_dvs", "discovery_dvs"], ids=idfn)
def test_delta_merge_not_matched_by_source_ansi_cast_partitioned_db173(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, dv_mode):
    """As test_delta_merge_not_matched_by_source_ansi_cast_db173, on a target partitioned by
    `code`. Skipping files by the NOT MATCHED BY SOURCE condition evaluates it on the partition
    values of every file, including those of the matched rows, which are not numbers. The GPU MERGE
    must have the CPU MERGE's outcome."""
    dvs = dv_mode != "no_dvs"
    assert_ansi_cast_merge(
        spark_tmp_path, spark_tmp_table_factory, merge_kind,
        copy_and_update(_persistent_dv_merge_conf, {
            "spark.databricks.delta.merge.deletionVectors.persistent": str(dvs).lower(),
            _DISCOVERY_DV_CONF: "true"}),
        enable_deletion_vectors=dvs, expected_command="GpuMergeIntoCommand",
        partition_columns=["code"])


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Row-level touched files require Databricks 17.3+")
@pytest.mark.parametrize("merge_kind", list(ansi_cast_matched_merges), ids=idfn)
@pytest.mark.parametrize("dv_mode", _ANSI_CAST_DV_MODES, ids=idfn)
def test_delta_merge_matched_condition_ansi_cast_db173(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, dv_mode):
    """Under ANSI, the CPU MERGE does not evaluate the WHEN MATCHED condition, which casts `code`,
    for the target rows without a match, whose `code` is not a number, and succeeds. The GPU MERGE
    must succeed with the same result and table (ansi_cast_matched_merges)."""
    _assert_classic_ansi_cast_merge(spark_tmp_path, spark_tmp_table_factory, merge_kind, dv_mode)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Row-level touched files require Databricks 17.3+")
# With only insert clauses, writeDVs builds no DV, so the second-join mode takes the path of
# discovery_dvs.
@pytest.mark.parametrize("merge_kind", list(ansi_insert_condition_merges), ids=idfn)
@pytest.mark.parametrize("dv_mode", ["no_dvs", "discovery_dvs"], ids=idfn)
def test_delta_merge_not_matched_condition_ansi_db173(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, dv_mode):
    """Under ANSI, the CPU MERGE with only insert clauses does not evaluate the WHEN NOT MATCHED
    condition, which divides by zero for a matched source row, for the matched source rows, and
    succeeds. The GPU MERGE, which joins the target for several insert clauses, must succeed with
    the same result and table (ansi_insert_condition_merges)."""
    _assert_classic_ansi_cast_merge(spark_tmp_path, spark_tmp_table_factory, merge_kind, dv_mode)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Per-clause merge metrics are reported by the Databricks 17.3 GPU merge command")
def test_delta_merge_delete_only_duplicate_source_metrics_db173(spark_tmp_path, spark_tmp_table_factory):
    # An unconditional MATCHED DELETE is the only merge that allows several source rows to match
    # the same target row. The delete counters are incremented once per joined pair and then
    # compensated, so both numTargetRowsDeleted and numTargetRowsMatchedDeleted must equal the
    # number of target rows actually deleted, on the CPU and on the GPU.
    def src_table_func(spark):
        return spark.createDataFrame(
            [(a, b) for a in range(0, 50) for b in range(3)], "a INT, b INT")

    def dest_table_func(spark):
        return spark.createDataFrame([(a, -1) for a in range(0, 100)], "a INT, b INT")

    merge_sql = "MERGE INTO {dest_table} USING {src_table} ON {dest_table}.a == {src_table}.a " \
                "WHEN MATCHED THEN DELETE"
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False, conf=delta_merge_enabled_conf)

    def merge_metrics(spark, path):
        row = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
            .where("operation = 'MERGE'").orderBy("version", ascending=False).first()
        return {k: int(row["operationMetrics"][k])
                for k in ["numTargetRowsDeleted", "numTargetRowsMatchedDeleted"]}
    data_path = spark_tmp_path + "/DELTA_DATA"
    for run in ["CPU", "GPU"]:
        actual = with_cpu_session(lambda spark: merge_metrics(spark, data_path + "/" + run),
                                  conf=delta_merge_enabled_conf)
        assert actual == {"numTargetRowsDeleted": 50, "numTargetRowsMatchedDeleted": 50}, \
            f"{run}: {actual}"


# Databricks Runtime 16.0+ reports a target row as ambiguously matched only when more than one
# source row satisfies the ON condition AND a WHEN MATCHED clause condition. Source rows that match
# on ON alone take no action: they are not inserted, they do not flag the target row for the
# NOT MATCHED BY SOURCE clauses, and they do not make the row ambiguous. The GPU command has to
# accept the same merges as the CPU, write the same table, and reject the same ambiguous ones.
_dup_match_sql_full = (
    "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
    "WHEN MATCHED AND s.apply THEN UPDATE SET t.v = s.v "
    "WHEN NOT MATCHED THEN INSERT (k, v, cur) VALUES (s.k, s.v, true) "
    "WHEN NOT MATCHED BY SOURCE THEN UPDATE SET t.cur = false")
_dup_match_sql_plain = (
    "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
    "WHEN MATCHED AND s.apply THEN UPDATE SET t.v = s.v "
    "WHEN NOT MATCHED THEN INSERT (k, v, cur) VALUES (s.k, s.v, true)")
_dup_match_sql_no_matched_clause = (
    "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
    "WHEN NOT MATCHED THEN INSERT (k, v, cur) VALUES (s.k, s.v, true) "
    "WHEN NOT MATCHED BY SOURCE THEN UPDATE SET t.cur = false")
_dup_match_sql_two_clauses = (
    "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
    "WHEN MATCHED AND s.apply THEN UPDATE SET t.v = s.v "
    "WHEN MATCHED AND NOT s.apply THEN DELETE "
    "WHEN NOT MATCHED THEN INSERT (k, v, cur) VALUES (s.k, s.v, true)")
_dup_match_sql_target_condition = (
    "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
    "WHEN MATCHED AND t.cur THEN UPDATE SET t.v = s.v "
    "WHEN NOT MATCHED THEN INSERT (k, v, cur) VALUES (s.k, s.v, true)")
_dup_match_sql_conditional_delete = (
    "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
    "WHEN MATCHED AND s.apply THEN DELETE")
_dup_match_sql_conditional_update = (
    "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
    "WHEN MATCHED AND s.apply THEN UPDATE SET t.v = s.v")

_dup_match_accepted_cases = [
    pytest.param([(1, "x", True), (1, "y", False), (4, "d", True)], _dup_match_sql_full,
                 id="one_effective_with_not_matched_by_source"),
    pytest.param([(1, "x", False), (1, "y", False), (4, "d", True)], _dup_match_sql_full,
                 id="none_effective_with_not_matched_by_source"),
    pytest.param([(1, "x", True), (1, "y", True), (4, "d", True)], _dup_match_sql_no_matched_clause,
                 id="no_matched_clause"),
    pytest.param([(1, "x", True), (1, "y", False), (4, "d", True)], _dup_match_sql_plain,
                 id="one_effective_plain"),
    pytest.param([(1, "x", True), (1, "y", False)], _dup_match_sql_conditional_delete,
                 id="conditional_delete_one_effective"),
    pytest.param([(1, "x", False), (1, "y", True), (1, "z", False), (2, "q", False)],
                 _dup_match_sql_full, id="three_matches_one_effective"),
] + [pytest.param(src_rows, merge_sql, id=kind) for kind, (src_rows, merge_sql)
     in dup_match_delete_not_matched_by_source_merges.items()]
_dup_match_rejected_cases = [
    pytest.param([(1, "x", True), (1, "y", True), (4, "d", True)], _dup_match_sql_full,
                 id="both_effective"),
    pytest.param([(1, "x", True), (1, "y", False), (4, "d", True)], _dup_match_sql_two_clauses,
                 id="each_row_takes_a_different_clause"),
    pytest.param([(1, "x", True), (1, "y", True), (4, "d", True)], _dup_match_sql_target_condition,
                 id="target_only_condition"),
]


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Databricks 16.0+ applies WHEN MATCHED conditions when detecting multiple matches")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
@pytest.mark.parametrize("persistent_dv", [False, True], ids=idfn)
@pytest.mark.parametrize("src_rows,merge_sql", _dup_match_accepted_cases)
def test_delta_merge_duplicate_source_rows_matched_conditions_db173(
        spark_tmp_path, spark_tmp_table_factory, src_rows, merge_sql, use_cdf, persistent_dv):
    """With persistent DVs the GPU MERGE builds them in discovery, which must apply the same
    duplicate-match rules."""
    def src_table_func(spark):
        return spark.createDataFrame(src_rows, dup_match_source_schema)

    def dest_table_func(spark):
        return spark.createDataFrame(dup_match_target_rows, dup_match_target_schema)

    conf = delta_merge_no_cpu_bridge_conf
    if persistent_dv:
        conf = copy_and_update(conf, {
            "spark.databricks.delta.merge.deletionVectors.persistent": "true",
            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
            _DISCOVERY_DV_CONF: "true"})
    captured_plans = []
    # With CDF on, the change rows are compared too: one pre and post image per applied target
    # row and one insert row per source-only row, none for the pairs the window dropped.
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=persistent_dv,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False,
        assert_func=lambda *args, **kwargs: _assert_gpu_merge_processor(
            *args, captured_plans_out=captured_plans, **kwargs),
        conf=conf)
    assert _has_discovery_file_ids(captured_plans) == persistent_dv

    # The row counters per clause must agree too: one action per target row, none for the
    # source rows that matched on ON alone.
    metric_keys = ["numTargetRowsUpdated", "numTargetRowsInserted", "numTargetRowsDeleted",
                   "numTargetRowsMatchedUpdated", "numTargetRowsMatchedDeleted",
                   "numTargetRowsNotMatchedBySourceUpdated",
                   "numTargetRowsNotMatchedBySourceDeleted"]

    def merge_metrics(spark, path):
        row = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
            .where("operation = 'MERGE'").orderBy("version", ascending=False).first()
        return {k: int(row["operationMetrics"].get(k, 0)) for k in metric_keys}
    data_path = spark_tmp_path + "/DELTA_DATA"
    cpu_metrics, gpu_metrics = [
        with_cpu_session(lambda spark, run=run: merge_metrics(spark, data_path + "/" + run),
                         conf=delta_merge_enabled_conf) for run in ["CPU", "GPU"]]
    assert cpu_metrics == gpu_metrics, f"CPU {cpu_metrics} vs GPU {gpu_metrics}"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Databricks 16.0+ applies WHEN MATCHED conditions when detecting multiple matches")
@pytest.mark.parametrize("src_rows,merge_sql", _dup_match_rejected_cases)
def test_delta_merge_duplicate_source_rows_ambiguous_error_db173(
        spark_tmp_path, spark_tmp_table_factory, src_rows, merge_sql):
    _assert_merge_error(spark_tmp_path, spark_tmp_table_factory, src_rows, merge_sql,
                        enable_deletion_vectors=False, conf=delta_merge_no_cpu_bridge_conf)


_AMBIGUOUS_MERGE_ERROR = "DELTA_MULTIPLE_SOURCE_ROW_MATCHING_TARGET_ROW_IN_MERGE"


# The name of the RDD of the deletion vectors that MERGE discovery builds and persists:
# GpuMergeIntoCommand.DISCOVERY_DELETION_VECTORS_RDD_NAME.
_DISCOVERY_DV_RDD_NAME = "mergeDiscoveryDeletionVectors"


@contextmanager
def _assert_discovery_dvs_unpersisted(spark):
    """Asserts that the block, whether it fails or not, leaves no discovery deletion vectors
    persisted. Other persisted RDDs, such as Delta's cached table state, are ignored. When the
    block fails, its error is raised as is if nothing is left, and otherwise is the cause of the
    assertion error, whose message does not repeat it, so that a check of the expected error
    message cannot pass on it."""
    def persisted_ids():
        return {rdd_id for rdd_id, rdd in spark.sparkContext._jsc.getPersistentRDDs().items()
                if rdd.name() == _DISCOVERY_DV_RDD_NAME}
    before = persisted_ids()
    try:
        yield
    except Exception as error:
        left = persisted_ids() - before
        if left:
            raise AssertionError(
                "Discovery deletion vectors left persisted after the block failed (see the cause): "
                f"RDDs {sorted(left)}") from error
        raise
    left = persisted_ids() - before
    assert not left, f"Discovery deletion vectors left persisted: RDDs {sorted(left)}"


def _assert_merge_error(spark_tmp_path, spark_tmp_table_factory, src_rows, merge_sql,
                        enable_deletion_vectors, conf, discovery_dvs=None,
                        error_message=_AMBIGUOUS_MERGE_ERROR):
    """Asserts that a MERGE of `src_rows` into the `dup_match_target_rows` table fails with
    `error_message` on the CPU and the GPU. `discovery_dvs`, when set, is whether the GPU MERGE
    must build the deletion vectors in discovery before it fails."""
    src_table = spark_tmp_table_factory.get()

    def do_merge(spark):
        gpu_enabled = str(spark.conf.get("spark.rapids.sql.enabled", "false")).lower() == "true"
        target_path = spark_tmp_path + ("/GPU" if gpu_enabled else "/CPU")
        spark.createDataFrame(dup_match_target_rows, dup_match_target_schema) \
            .write.format("delta") \
            .option("delta.enableDeletionVectors", str(enable_deletion_vectors).lower()) \
            .mode("overwrite") \
            .save(target_path)
        spark.createDataFrame(src_rows, dup_match_source_schema) \
            .createOrReplaceTempView(src_table)
        sql = merge_sql.format(dest_table=f"delta.`{target_path}`", src_table=src_table)
        if not gpu_enabled:
            return spark.sql(sql).collect()
        plans, result, error = [], None, None
        try:
            # The MERGE fails after discovery may have persisted its deletion vectors.
            with _assert_discovery_dvs_unpersisted(spark):
                result = run_capturing_plans(lambda: spark.sql(sql).collect(), plans)
        except Exception as e:
            error = e
        if discovery_dvs is not None and _has_discovery_file_ids(plans) != discovery_dvs:
            # The MERGE error is the cause, not part of the message, so that the check of the
            # expected error message cannot pass on it.
            raise AssertionError(
                f"Discovery deletion vectors built: {not discovery_dvs}") from error
        if error is not None:
            raise error
        return result

    assert_gpu_and_cpu_error(do_merge, conf=conf, error_message=error_message)


# MERGEs without insert clauses whose WHEN MATCHED clauses all have a condition. The GPU MERGE
# records their touched files with GpuDeltaRecordTouchedFilesStringBoolUDF.
_STRING_BOOL_UDF_MERGES = {
    "update": _dup_match_sql_conditional_update,
    "delete": _dup_match_sql_conditional_delete,
    "update_not_matched_by_source":
        _dup_match_sql_conditional_update +
        " WHEN NOT MATCHED BY SOURCE THEN UPDATE SET t.cur = false",
}


def _cpu_nodes_calling_udf(plans, udf_class):
    """The CPU plan nodes in `plans` with an expression that calls the Scala UDF `udf_class`."""
    def calls_udf(expr):
        if (expr.getClass().getSimpleName() == "ScalaUDF" and
                expr.function().getClass().getSimpleName() == udf_class):
            return True
        children = expr.children().iterator()
        while children.hasNext():
            if calls_udf(children.next()):
                return True
        return False

    nodes = []
    for plan in plans:
        for node in collect_plan_nodes(plan, include_wrapped=True):
            if node.getClass().getSimpleName().startswith("Gpu"):
                continue
            exprs = node.expressions().iterator()
            while exprs.hasNext():
                if calls_udf(exprs.next()):
                    nodes.append(node)
                    break
    return nodes


@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Row-level touched files require Databricks 17.3+")
@pytest.mark.parametrize("merge_kind", list(_STRING_BOOL_UDF_MERGES), ids=idfn)
def test_delta_merge_touched_files_udf_row_path_db173(
        spark_tmp_path, spark_tmp_table_factory, merge_kind):
    """Target row 1 matches two source rows, of which only one satisfies the WHEN MATCHED
    condition. With the GPU ProjectExec disabled, the projection that records the touched files
    runs on the CPU and calls the UDF's row path. That must return 1 for both pairs, recorded or
    not, so that the MERGE finds the second match and its write keeps one pair of target row 1.
    Otherwise the write would emit target row 1 for both pairs, updated and copied."""
    conf = copy_and_update(delta_merge_no_cpu_bridge_conf,
                           {"spark.cudf.sql.exec.ProjectExec": "false"})
    captured_plans = []
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=False,
        src_table_func=lambda spark: spark.createDataFrame(
            [(1, "x", True), (1, "y", False)], dup_match_source_schema),
        dest_table_func=lambda spark: spark.createDataFrame(
            dup_match_target_rows, dup_match_target_schema),
        merge_sql=_STRING_BOOL_UDF_MERGES[merge_kind], compare_logs=False, conf=conf,
        assert_func=_assert_merge_capturing_plans(captured_plans))
    assert _cpu_nodes_calling_udf(captured_plans, "GpuDeltaRecordTouchedFilesStringBoolUDF"), \
        "The UDF that records the touched files did not run on the CPU"
    assert _has_output_column(captured_plans, _DUPLICATE_MATCH_RANK_COL), \
        "The GPU write did not keep one pair per target row"


# The errors with which a MERGE of duplicate matches of target row 1 fails, by kind: the ambiguity
# error, as every Delta version words it, and the record count check of OSS Delta, which fails
# where the write emits target row 1 twice, updated and copied.
_DUPLICATE_MATCH_ERRORS = {
    "ambiguous": "multiple source rows matched",
    "num_records_mismatch": "DELTA_NUM_RECORDS_MISMATCH",
}


def _assert_duplicate_match_outcomes(spark_tmp_path, spark_tmp_table_factory, src_rows,
                                     merge_sql, conf, gpu_plans=None):
    """Runs `merge_sql` with the source rows `src_rows` into dup_match_target_rows on the CPU and
    on the GPU, where it must run as the GPU MERGE command. Both MERGEs must fail with the same
    kind of _DUPLICATE_MATCH_ERRORS, or both succeed with the same result and table. Any other
    error is raised as it is. The GPU's plans also go to `gpu_plans`, if given."""
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()
    with_cpu_session(lambda spark: setup_delta_dest_tables(
        spark, data_path,
        lambda session: session.createDataFrame(dup_match_target_rows, dup_match_target_schema),
        use_cdf=False, enable_deletion_vectors=False))

    def do_merge(spark, path):
        spark.createDataFrame(src_rows, dup_match_source_schema) \
            .createOrReplaceTempView(src_table)
        result = spark.sql(merge_sql.format(dest_table=f"delta.`{path}`",
                                            src_table=src_table)).collect()
        table = read_delta_path(spark, path)
        return result + table.sort(*table.columns).collect()

    def outcome(run):
        try:
            return "succeeded", run()
        except Exception as error:
            text = make_exception_info(error).exconly()
            kind = next((kind for kind, message in _DUPLICATE_MATCH_ERRORS.items()
                         if message in text), None)
            if kind is None:
                raise
            return "failed", kind

    plans = []
    cpu = outcome(lambda: with_cpu_session(
        lambda spark: do_merge(spark, data_path + "/CPU"), conf=conf))
    gpu = outcome(lambda: run_capturing_plans(lambda: with_gpu_session(
        lambda spark: do_merge(spark, data_path + "/GPU"), conf=conf), plans))
    if gpu_plans is not None:
        gpu_plans.extend(plans)
    if cpu[0] == gpu[0] == "succeeded":
        assert_equal(cpu[1], gpu[1])
    else:
        assert cpu == gpu, f"CPU {cpu[0]} ({cpu[1]}), GPU {gpu[0]} ({gpu[1]})"
    # The plans of a failed command are captured too.
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    assert any(callback.contains(plan, "GpuMergeIntoCommand") for plan in plans), \
        f"The MERGE did not run on the GPU: GPU {gpu[0]} ({gpu[1]})"


# Source rows (k, v, apply) of which two match target row 1 with different WHEN MATCHED
# conditions. OSS Delta 3.0+ counts only the pairs whose condition is not NULL as matches;
# Databricks Runtime 16.0+ only the pairs whose condition is true.
_DUPLICATE_MATCH_CONDITIONS = [
    pytest.param([(1, "x", True), (1, "y", None)], id="true_and_null"),
    pytest.param([(1, "x", True), (1, "y", False)], id="true_and_false"),
    pytest.param([(1, "x", False), (1, "y", None)], id="false_and_null"),
]


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not (is_databricks173_or_later() or is_supported_oss_delta_lake_43()),
                    reason="Only the GPU MERGE of Databricks 17.3+ and of OSS Delta 4.3 counts "
                           "the matches with GpuDeltaRecordTouchedFilesStringBoolUDF")
@pytest.mark.parametrize("merge_sql", [_dup_match_sql_conditional_update,
                                       _dup_match_sql_conditional_delete],
                         ids=["update", "delete"])
@pytest.mark.parametrize("src_rows", _DUPLICATE_MATCH_CONDITIONS)
def test_delta_merge_duplicate_matches_with_null_or_false_conditions(
        spark_tmp_path, spark_tmp_table_factory, src_rows, merge_sql):
    """The CPU and the GPU MERGE either both fail with the same kind of error
    (_DUPLICATE_MATCH_ERRORS) or both succeed and write the same table. The GPU MERGE commands
    that count the matches with GpuDeltaRecordTouchedFilesStringBoolUDF (OSS Delta 4.3 and
    Databricks 17.3+) must count a pair whose condition is NULL as the CPU does. Where stock
    Delta 4.3 writes target row 1 twice and fails its record count check, the GPU must fail
    alike."""
    _assert_duplicate_match_outcomes(spark_tmp_path, spark_tmp_table_factory, src_rows,
                                     merge_sql, delta_merge_enabled_conf)


# With the GPU ScalaUDF disabled, the GPU MERGE of OSS Delta 4.3 records the touched files of a
# MERGE without insert clauses in a CPU projection, through the row path of
# GpuDeltaRecordTouchedFilesStringBoolUDF.
_UDF_ROW_PATH_CONF = copy_and_update(delta_merge_enabled_conf,
                                     {"spark.cudf.sql.expression.ScalaUDF": "false"})


@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="The GPU MERGE of OSS Delta 4.3 records the touched files with "
                           "GpuDeltaRecordTouchedFilesStringBoolUDF")
# The MERGEs of test_delta_merge_counts_all_on_matches_for_duplicate_detection, without and with
# DVs, and the true_and_false update and delete of
# test_delta_merge_duplicate_matches_with_null_or_false_conditions.
@pytest.mark.parametrize("merge_kind,variant", [
    ("counts_all_on_matches", False), ("counts_all_on_matches", True),
    ("true_and_false", "update"), ("true_and_false", "delete")], ids=idfn)
def test_delta_merge_touched_files_udf_row_path_oss43(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, variant):
    """Target row 1 matches two source rows, of which only one satisfies the WHEN MATCHED
    condition. With the GPU ScalaUDF disabled, the UDF's row path must return 1 for the pair whose
    condition is false too, so that the GPU MERGE finds the second match and rejects the MERGE
    as the CPU does, rather than failing its record count check or, for the DELETE, accepting
    it."""
    plans = []
    if merge_kind == "counts_all_on_matches":
        _assert_counts_all_on_matches(spark_tmp_path, spark_tmp_table_factory, variant,
                                      _UDF_ROW_PATH_CONF, gpu_plans=plans)
    else:
        merge_sql = {"update": _dup_match_sql_conditional_update,
                     "delete": _dup_match_sql_conditional_delete}[variant]
        _assert_duplicate_match_outcomes(
            spark_tmp_path, spark_tmp_table_factory, [(1, "x", True), (1, "y", False)],
            merge_sql, _UDF_ROW_PATH_CONF, gpu_plans=plans)
    assert _cpu_nodes_calling_udf(plans, "GpuDeltaRecordTouchedFilesStringBoolUDF"), \
        "The UDF that records the touched files did not run on the CPU"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Databricks 16.0+ applies WHEN MATCHED conditions when detecting multiple matches")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_duplicate_source_rows_helper_column_names_db173(
        spark_tmp_path, spark_tmp_table_factory, use_cdf):
    # De-duplicating the non-effective duplicate matches attaches helper columns to the joined
    # rows. User columns that carry the helper names must survive, because the clause expressions
    # still reference them: the helper names are generated to be absent from the join.
    def src_table_func(spark):
        return spark.createDataFrame(
            [(1, True, "chosen", 10), (1, False, "ignored", 11), (4, True, "inserted", 40)],
            "k INT, apply BOOLEAN, _duplicate_match_rank_ STRING, _source_row_id_ INT")

    def dest_table_func(spark):
        return spark.createDataFrame([(1, "a", 100), (2, "b", 200), (3, "c", 300)],
                                     "k INT, v STRING, _target_row_id_ INT")

    merge_sql = ("MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
                 "WHEN MATCHED AND s.apply THEN UPDATE SET t.v = s._duplicate_match_rank_, "
                 "t._target_row_id_ = s._source_row_id_ "
                 "WHEN NOT MATCHED THEN INSERT (k, v, _target_row_id_) "
                 "VALUES (s.k, s._duplicate_match_rank_, s._source_row_id_)")
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False,
        assert_func=_assert_gpu_merge_processor,
        conf=delta_merge_no_cpu_bridge_conf)
    expected = [(1, "chosen", 10), (2, "b", 200), (3, "c", 300), (4, "inserted", 40)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    for run in ["CPU", "GPU"]:
        actual = with_cpu_session(
            lambda spark: sorted(tuple(row) for row in
                                 read_delta_path(spark, data_path + "/" + run).collect()),
            conf=delta_merge_enabled_conf)
        assert expected == actual, f"{run}: expected {expected}, got {actual}"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="NOT MATCHED BY SOURCE is supported on the GPU with Databricks 17.3+")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_internal_column_names_db173(spark_tmp_path, spark_tmp_table_factory, use_cdf):
    # The command attaches a row id and a file name to the target in findTouchedFiles. User
    # columns carrying those names must survive untouched and stay readable by the clause
    # expressions and conditions. (The presence flags of the join and the two control columns
    # of the processors are generated the same way, but the Databricks CPU command rejects user
    # columns with those names, so a parity test cannot use them; see the GPU-only test below.)
    def src_table_func(spark):
        return spark.createDataFrame([(1, True, 100, "s1"), (4, True, 400, "s4")],
                                     "k INT, apply BOOLEAN, _row_id_ INT, _file_name_ STRING")

    def dest_table_func(spark):
        return spark.createDataFrame([(1, "a", 10, "t1"), (2, "b", 20, "t2"), (3, "c", 30, "t3")],
                                     "k INT, v STRING, _row_id_ INT, _file_name_ STRING")

    merge_sql = (
        "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
        "WHEN MATCHED AND s.apply THEN UPDATE SET t.v = s._file_name_, t._row_id_ = s._row_id_ "
        "WHEN NOT MATCHED THEN INSERT (k, v, _row_id_, _file_name_) "
        "VALUES (s.k, s._file_name_, s._row_id_, s._file_name_) "
        "WHEN NOT MATCHED BY SOURCE AND t._row_id_ > 25 THEN UPDATE SET t.v = concat(t.v, '-kept')")
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False,
        assert_func=_assert_gpu_merge_processor,
        conf=delta_merge_no_cpu_bridge_conf)
    expected = [(1, "s1", 100, "t1"), (2, "b", 20, "t2"), (3, "c-kept", 30, "t3"),
                (4, "s4", 400, "s4")]
    data_path = spark_tmp_path + "/DELTA_DATA"
    for run in ["CPU", "GPU"]:
        actual = with_cpu_session(
            lambda spark: sorted(tuple(row) for row in
                                 read_delta_path(spark, data_path + "/" + run).collect()),
            conf=delta_merge_enabled_conf)
        assert expected == actual, f"{run}: expected {expected}, got {actual}"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="NOT MATCHED BY SOURCE is supported on the GPU with Databricks 17.3+")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_control_column_names_gpu_db173(spark_tmp_path, spark_tmp_table_factory, use_cdf):
    # The processors append the control columns _row_dropped_ and _incr_row_count_ to every
    # output row and read the first one back by position. User columns with those names must
    # neither be mistaken for the control columns nor dropped with them. The Databricks CPU
    # command rejects such columns as ambiguous, so this runs on the GPU only, against
    # spelled-out rows; the GPU processor must be in the plan.
    def src_table_func(spark):
        return spark.createDataFrame([(1, True, False, False), (4, True, True, True)],
                                     "k INT, apply BOOLEAN, _row_dropped_ BOOLEAN, "
                                     "_incr_row_count_ BOOLEAN")

    def dest_table_func(spark):
        return spark.createDataFrame([(1, "a", True, True), (2, "b", True, False),
                                      (3, "c", False, True)],
                                     "k INT, v STRING, _row_dropped_ BOOLEAN, "
                                     "_incr_row_count_ BOOLEAN")

    merge_sql = (
        "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
        "WHEN MATCHED AND s.apply THEN UPDATE SET t.v = 'updated', "
        "t._row_dropped_ = s._row_dropped_ "
        "WHEN NOT MATCHED THEN INSERT (k, v, _row_dropped_, _incr_row_count_) "
        "VALUES (s.k, 'inserted', s._row_dropped_, s._incr_row_count_) "
        "WHEN NOT MATCHED BY SOURCE AND t._row_dropped_ THEN UPDATE SET t.v = concat(t.v, '-kept')")
    expected = [(1, "updated", False, True), (2, "b-kept", True, False), (3, "c", False, True),
                (4, "inserted", True, True)]
    expected_changes = {"update_preimage": 2, "update_postimage": 2, "insert": 1}

    def check_func(data_path, do_merge):
        gpu_path = data_path + "/GPU"
        callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        callback.startCapture()
        try:
            with_gpu_session(lambda spark: do_merge(spark, gpu_path),
                             conf=delta_merge_no_cpu_bridge_conf)
            captured_plans = callback.getResultsWithTimeout(10000)
        finally:
            callback.endCapture()
        class_name = "GpuRapidsProcessDeltaMergeJoinExec"
        assert any(callback.contains(plan, class_name) for plan in captured_plans), \
            f"{class_name} was not found in the captured MERGE plans"
        actual = with_cpu_session(
            lambda spark: sorted(tuple(row) for row in
                                 read_delta_path(spark, gpu_path).collect()),
            conf=delta_merge_enabled_conf)
        assert expected == actual, f"expected {expected}, got {actual}"
        if use_cdf:
            # The change feed is read from version 0, which includes the setup's own inserts,
            # so only the rows of the MERGE commit are counted.
            def merge_changes(spark):
                merge_version = spark.sql(f"DESCRIBE HISTORY delta.`{gpu_path}`") \
                    .where("operation = 'MERGE'").orderBy("version", ascending=False) \
                    .first()["version"]
                return [row["_change_type"] for row in
                        read_delta_path_with_cdf(spark, gpu_path)
                        .where(f"_commit_version = {merge_version}").collect()]
            changes = with_cpu_session(merge_changes, conf=delta_merge_enabled_conf)
            actual_changes = {t: changes.count(t) for t in set(changes)}
            assert expected_changes == actual_changes, \
                f"expected change rows {expected_changes}, got {actual_changes}"

    delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory, use_cdf, False,
                         src_table_func, dest_table_func, merge_sql, check_func)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="NOT MATCHED BY SOURCE is supported on the GPU with Databricks 17.3+")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_non_deterministic_action_values_db173(spark_tmp_path, spark_tmp_table_factory,
                                                           use_cdf):
    # Databricks 17.0 and later accept non-deterministic expressions in the values of update and
    # insert actions (not in conditions). Catalyst does not allow them in the GPU processor node,
    # so the GPU command evaluates each one once per joined row in a projection above the join,
    # guarded by the rows the clause acts on: the matched update divides by a source column that
    # is zero on the second, non-effective source row of key 1, which under ANSI mode must not be
    # evaluated (the CPU evaluates an action value only on the rows that take the clause), and
    # that duplicate match also sends the merge through the de-duplication window. rand() is
    # seeded so the CPU run is reproducible; its values still cannot equal the GPU's, so the
    # tables are compared with each value replaced by the range it must fall in, and with CDF on
    # the change rows of the MERGE commit must carry the same value as the table row.
    def src_table_func(spark):
        return spark.createDataFrame([(1, 10, 4, 2), (1, 10, 4, 0), (4, 40, 8, 4)],
                                     "k INT, s INT, x INT, d INT")

    def dest_table_func(spark):
        return spark.createDataFrame([(1, 0.5, 0.5), (2, 0.5, 0.5), (3, 0.5, 0.5)],
                                     "k INT, v DOUBLE, u DOUBLE")

    merge_sql = (
        "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
        "WHEN MATCHED AND s.d <> 0 THEN UPDATE SET t.v = s.x / s.d + rand(7) "
        "WHEN NOT MATCHED THEN INSERT (k, v, u) VALUES (s.k, rand(7), s.s + rand(7)) "
        "WHEN NOT MATCHED BY SOURCE AND t.k = 2 THEN UPDATE SET t.u = rand(7) + 10")
    # k=1 matched by its d=2 row (v = 2 + random), k=2 not matched by source (u random + 10),
    # k=3 copied, k=4 inserted (v random, u random + 40)
    expected = [(1, "random+2", "kept"), (2, "kept", "random+10"), (3, "kept", "kept"),
                (4, "random", "random+40")]
    ranges = ("CASE WHEN {c} = 0.5 THEN 'kept' WHEN {c} >= 0 AND {c} < 1 THEN 'random' "
              "WHEN {c} >= 2 AND {c} < 3 THEN 'random+2' "
              "WHEN {c} >= 10 AND {c} < 11 THEN 'random+10' "
              "WHEN {c} >= 40 AND {c} < 41 THEN 'random+40' ELSE 'bad' END AS {c}")
    conf = copy_and_update(delta_merge_no_cpu_bridge_conf, {"spark.sql.ansi.enabled": "true"})

    def read_ranges(spark, path):
        return read_delta_path(spark, path).selectExpr("k", ranges.format(c="v"),
                                                       ranges.format(c="u"))

    def check_func(data_path, do_merge):
        # The merge's result rows are compared between the engines and the GPU processor is
        # asserted in the plan; then the tables, with each value replaced by its range.
        _assert_gpu_merge_processor(do_merge, data_path, conf)
        for run in ["CPU", "GPU"]:
            actual = with_cpu_session(
                lambda spark: sorted(tuple(row) for row in
                                     read_ranges(spark, data_path + "/" + run).collect()),
                conf=delta_merge_enabled_conf)
            assert expected == actual, f"{run}: expected {expected}, got {actual}"
        if use_cdf:
            def changed_values(spark, path):
                merge_version = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
                    .where("operation = 'MERGE'").orderBy("version", ascending=False) \
                    .first()["version"]
                changes = read_delta_path_with_cdf(spark, path) \
                    .where(f"_commit_version = {merge_version} AND "
                           "_change_type IN ('insert', 'update_postimage')")
                table = {r["k"]: (r["v"], r["u"]) for r in read_delta_path(spark, path).collect()}
                return {r["k"]: (r["v"], r["u"]) for r in changes.collect()}, table
            for run in ["CPU", "GPU"]:
                changed, table = with_cpu_session(
                    lambda spark: changed_values(spark, data_path + "/" + run),
                    conf=delta_merge_enabled_conf)
                assert sorted(changed.keys()) == [1, 2, 4], f"{run}: {changed}"
                for k, values in changed.items():
                    assert table[k] == values, \
                        f"{run}: change row of k={k} carries {values}, the table row {table[k]}"

    delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory, use_cdf, False,
                         src_table_func, dest_table_func, merge_sql, check_func)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Per-clause merge metrics are reported by the Databricks 17.3 GPU merge command")
def test_delta_merge_delete_only_duplicate_cdc_internal_column_names_db173(
        spark_tmp_path, spark_tmp_table_factory):
    # An unconditional MATCHED DELETE with duplicate source matches and CDF on de-duplicates the
    # change rows by row ids attached to both sides. User columns carrying those names must
    # survive and stay readable by the insert action.
    def src_table_func(spark):
        return spark.createDataFrame([(1, 10), (1, 11), (4, 40), (4, 41)],
                                     "k INT, _source_row_id_ INT")

    def dest_table_func(spark):
        return spark.createDataFrame([(1, "a", 100), (2, "b", 200), (3, "c", 300)],
                                     "k INT, v STRING, _target_row_id_ INT")

    merge_sql = ("MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
                 "WHEN MATCHED THEN DELETE "
                 "WHEN NOT MATCHED THEN INSERT (k, v, _target_row_id_) "
                 "VALUES (s.k, 'inserted', s._source_row_id_)")
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=True, enable_deletion_vectors=False,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False,
        assert_func=_assert_gpu_merge_processor,
        conf=delta_merge_no_cpu_bridge_conf)
    expected = [(2, "b", 200), (3, "c", 300), (4, "inserted", 40), (4, "inserted", 41)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    for run in ["CPU", "GPU"]:
        actual = with_cpu_session(
            lambda spark: sorted(tuple(row) for row in
                                 read_delta_path(spark, data_path + "/" + run).collect()),
            conf=delta_merge_enabled_conf)
        assert expected == actual, f"{run}: expected {expected}, got {actual}"


# A clause condition that evaluates to NULL is false: the row moves on to the next clause or to
# the default action (copy a target row, skip a source row). The GPU merge processor splits each
# batch with the condition and its negation, and a NULL passes neither filter, so without
# nulls-as-false handling such rows silently disappeared. Target rows a = 0..19 have b NULL when
# a % 5 == 0; source rows are the even a = 0..28 with b = a * 10 and a flag that is NULL when
# a % 6 == 0, true when a % 4 == 0, false otherwise.
def _nullable_condition_src(spark):
    def flag(a):
        return None if a % 6 == 0 else a % 4 == 0
    return spark.createDataFrame([(a, a * 10, flag(a)) for a in range(0, 30, 2)],
                                 "a INT, b INT, flag BOOLEAN")


def _nullable_condition_dest(spark):
    return spark.createDataFrame([(a, None if a % 5 == 0 else a) for a in range(0, 20)],
                                 "a INT, b INT")


_nullable_condition_clauses = (
    "WHEN MATCHED AND {src_table}.flag THEN UPDATE SET {dest_table}.b = {src_table}.b "
    "WHEN MATCHED AND NOT {src_table}.flag THEN DELETE "
    "WHEN NOT MATCHED AND {src_table}.flag THEN INSERT (a, b) VALUES ({src_table}.a, {src_table}.b) ")


def _nullable_condition_expected(with_not_matched_by_source):
    rows = []
    for a in range(0, 20):
        b = None if a % 5 == 0 else a
        if a % 2 == 0:  # matched
            if a % 6 == 0:  # flag NULL: neither matched clause applies, copied unchanged
                rows.append((a, b))
            elif a % 4 == 0:  # flag true: updated
                rows.append((a, a * 10))
            # flag false: deleted
        elif with_not_matched_by_source:  # target only: condition b > 0 is NULL when b is NULL
            rows.append((a, None if b is None else 0))
        else:
            rows.append((a, b))
    # source only: a = 20..28, inserted only when the flag is true (NULL is not)
    rows += [(a, a * 10) for a in range(20, 30, 2) if a % 6 != 0 and a % 4 == 0]
    return rows


def _assert_nullable_condition_result(spark_tmp_path, with_not_matched_by_source):
    expected = sorted(_nullable_condition_expected(with_not_matched_by_source))
    data_path = spark_tmp_path + "/DELTA_DATA"
    for run in ["CPU", "GPU"]:
        actual = with_cpu_session(
            lambda spark: sorted(tuple(row) for row in
                                 read_delta_path(spark, data_path + "/" + run).collect()),
            conf=delta_merge_enabled_conf)
        assert expected == actual, f"{run}: expected {expected}, got {actual}"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_merge_nullable_matched_conditions(spark_tmp_path, spark_tmp_table_factory):
    merge_sql = "MERGE INTO {dest_table} USING {src_table} ON {dest_table}.a == {src_table}.a " + \
                _nullable_condition_clauses
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=False,
        src_table_func=_nullable_condition_src, dest_table_func=_nullable_condition_dest,
        merge_sql=merge_sql, compare_logs=False, conf=delta_merge_enabled_conf)
    _assert_nullable_condition_result(spark_tmp_path, with_not_matched_by_source=False)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not (is_oss_delta_lake_41_to_43() or is_databricks173_or_later()),
                    reason="NOT MATCHED BY SOURCE is supported on the GPU with OSS Delta 4.1+ "
                    "and Databricks 17.3+")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_nullable_not_matched_by_source_condition(
        spark_tmp_path, spark_tmp_table_factory, use_cdf):
    merge_sql = "MERGE INTO {dest_table} USING {src_table} ON {dest_table}.a == {src_table}.a " + \
                _nullable_condition_clauses + \
                "WHEN NOT MATCHED BY SOURCE AND {dest_table}.b > 0 THEN UPDATE SET {dest_table}.b = 0"
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=False,
        src_table_func=_nullable_condition_src, dest_table_func=_nullable_condition_dest,
        merge_sql=merge_sql, compare_logs=False,
        # The merge-join processor exec only exists in the Databricks shims. OSS Delta 4.x
        # implements NOT MATCHED BY SOURCE with the stock right-outer-join algorithm, so there
        # the default check (GPU RapidsDeltaWrite plus CPU/GPU result comparison) applies.
        assert_func=(_assert_gpu_merge_processor if is_databricks173_or_later()
                     else assert_collect),
        conf=delta_merge_no_cpu_bridge_conf)
    _assert_nullable_condition_result(spark_tmp_path, with_not_matched_by_source=True)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires Databricks 17.3+")
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
def test_delta_merge_deletion_vector_db173(spark_tmp_path, spark_tmp_table_factory):
    conf = copy_and_update(
        delta_merge_enabled_conf,
        {"spark.databricks.delta.merge.deletionVectors.persistent": "true",
         "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
         "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true"})

    merge_sql = "MERGE INTO {dest_table} " \
                "USING {src_table} " \
                "ON {src_table}.a == {dest_table}.a " \
                "WHEN MATCHED THEN DELETE"
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=True,
        src_table_func=lambda spark: unary_op_df(
            spark, SetValuesGen(IntegerType(), range(10))),
        dest_table_func=lambda spark: unary_op_df(
            spark, SetValuesGen(IntegerType(), range(20))),
        merge_sql=merge_sql, compare_logs=False, conf=conf)


# A MERGE that may write persistent DVs, with the DV read optimizations on and nothing that would
# add commits or reorganize the written files.
_persistent_dv_merge_conf = copy_and_update(delta_merge_enabled_conf, {
    "spark.databricks.delta.merge.deletionVectors.persistent": "true",
    "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
    "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
    "spark.databricks.delta.autoCompact.enabled": "false",
    "spark.databricks.delta.optimizeWrite.enabled": "false"})


def _assert_merge_capturing_plans(captured_plans, expected_command="GpuMergeIntoCommand"):
    """An assert_func for assert_delta_sql_merge_collect that compares the CPU and GPU results and
    appends the GPU plans to `captured_plans`. Without `expect_write` the GPU MERGE must plan
    neither its merge processor nor a Delta write."""
    def assert_func(do_merge, data_path, conf, expect_write=True):
        cpu_result = with_cpu_session(lambda spark: do_merge(spark, data_path + "/CPU"), conf=conf)
        plans = []
        try:
            gpu_result = assert_rapids_delta_write(
                lambda spark: do_merge(spark, data_path + "/GPU"), conf=conf,
                required_gpu_classes=delta_write if expect_write else [],
                expected_command=expected_command, captured_plans_out=plans)
        finally:
            # A caller that expects the GPU MERGE to fail still gets the plans captured before.
            captured_plans.extend(plans)
        assert_equal(cpu_result, gpu_result)
        if not expect_write:
            assert not _has_gpu_merge_write(plans), "The GPU MERGE planned a write"
    return assert_func


def _merge_join_scans(captured_plans, file_scans_only=False, require=True):
    """The scans in the captured plans that run the GPU merge processor. Delta may materialize an
    in-memory MERGE source and scan it with the target's column names, so `file_scans_only` keeps
    only file scans. With `require`, there must be such a scan."""
    kind = "FileSourceScanExec" if file_scans_only else "Scan"
    scans = []
    for plan in captured_plans:
        nodes = collect_plan_nodes(plan, include_wrapped=True)
        if any(node.getClass().getSimpleName() == "GpuRapidsProcessDeltaMergeJoinExec"
               for node in nodes):
            scans += [node for node in nodes if kind in node.getClass().getSimpleName()]
    assert scans or not require, "no scan under the GPU MERGE processor was captured"
    return scans


def _output_names(nodes):
    names = set()
    for node in nodes:
        output = node.output().iterator()
        while output.hasNext():
            names.add(output.next().name())
    return names


_PERSISTENT_DV_MERGES = {
    "update_insert":
        "WHEN MATCHED THEN UPDATE SET t.a = s.a, t.b = s.b "
        "WHEN NOT MATCHED THEN INSERT (id, a, b) VALUES (s.id, s.a, s.b)",
    "update_from_target": "WHEN MATCHED THEN UPDATE SET t.a = t.a + s.a",
    "conditional_delete":
        "WHEN MATCHED AND t.b % 2 = 0 THEN DELETE WHEN MATCHED THEN UPDATE SET t.b = s.b",
    "delete_only": "WHEN MATCHED THEN DELETE",
    "delete_insert":
        "WHEN MATCHED THEN DELETE "
        "WHEN NOT MATCHED THEN INSERT (id, a, b) VALUES (s.id, s.a, s.b)",
}
# These UPDATEs leave the target-only `payload` unassigned, so the target must provide it.
_PERSISTENT_DV_MERGES_READING_PAYLOAD = {"update_insert", "update_from_target",
                                         "conditional_delete"}


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires Databricks 17.3+")
@pytest.mark.parametrize("merge_kind", list(_PERSISTENT_DV_MERGES), ids=idfn)
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_persistent_dv_prunes_target(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, use_cdf):
    """A MERGE that writes persistent DVs leaves the unmodified rows in place. Without CDF or an
    UPDATE that needs it, its join does not scan the target-only `payload` column."""
    conf = _persistent_dv_merge_conf
    captured_plans = []
    compare_and_capture = _assert_merge_capturing_plans(captured_plans)

    def check_history(spark, path):
        row = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
            .where("operation = 'MERGE'").orderBy("version", ascending=False).first()
        metrics = row["operationMetrics"]
        assert int(metrics["numTargetDeletionVectorsAdded"]) > 0, metrics
        assert int(metrics["numTargetRowsCopied"]) == 0, metrics

    def assert_func(do_merge, data_path, conf, expect_write=True):
        compare_and_capture(do_merge, data_path, conf, expect_write)
        with_cpu_session(lambda spark: check_history(spark, data_path + "/GPU"), conf=conf)

    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=True,
        src_table_func=lambda spark: spark.range(0, 400, 7).selectExpr(
            "id", "CAST(id * 3 AS INT) AS a", "CAST(id + 1 AS INT) AS b"),
        # Nullable `payload`: the INSERT clauses leave it unset.
        dest_table_func=lambda spark: spark.range(0, 300, 1, 4).selectExpr(
            "id", "CAST(id AS INT) AS a", "CAST(id AS INT) AS b",
            "IF(id >= 0, concat('payload-', id), NULL) AS payload"),
        merge_sql="MERGE INTO {dest_table} t USING {src_table} s ON t.id = s.id " +
                  _PERSISTENT_DV_MERGES[merge_kind],
        compare_logs=False, conf=conf, assert_func=assert_func)

    # The source is not a file, so these are the target scans: they must join on `id`.
    scanned = _output_names(_merge_join_scans(captured_plans, file_scans_only=True))
    assert "id" in scanned, scanned
    # CDF writes the pre-image of updated and deleted rows.
    needs_payload = use_cdf or merge_kind in _PERSISTENT_DV_MERGES_READING_PAYLOAD
    assert ("payload" in scanned) == needs_payload, scanned


# MERGEs whose merge processor must read only the source and target columns its expressions use
# (https://github.com/NVIDIA/cudf-spark/issues/17380).
_PROCESSOR_PRUNING_MERGES = {
    # Every target column comes from the source.
    "update_star_insert_star": "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *",
    "delete_insert":
        "WHEN MATCHED AND s.a % 3 = 0 THEN DELETE "
        "WHEN NOT MATCHED THEN INSERT (id, a, b, t_extra1, t_extra2) "
        "VALUES (s.id, s.a, s.b, s.a, s.b)",
    # The update leaves b, t_extra1 and t_extra2 unassigned, so the target must provide them.
    "update_unassigned":
        "WHEN MATCHED THEN UPDATE SET t.a = s.a "
        "WHEN NOT MATCHED THEN INSERT (id, a, b, t_extra1, t_extra2) "
        "VALUES (s.id, s.a, s.b, s.a, s.b)",
}
_PROCESSOR_PRUNING_SOURCE_DIR = "MERGE_SRC_PARQUET"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires Databricks 17.3+")
@pytest.mark.parametrize("merge_kind", list(_PROCESSOR_PRUNING_MERGES), ids=idfn)
@pytest.mark.parametrize("persistent,low_shuffle,use_cdf", [
    pytest.param(True, False, False, id="persistent"),
    pytest.param(True, False, True, id="persistent_cdf"),
    pytest.param(False, False, False, id="rewrite"),
    pytest.param(False, False, True, id="rewrite_cdf"),
    # The low shuffle merge runs the processor only for change data. Its existing-DV metadata
    # probe limits and counts Delta's object-backed file list on CPU.
    pytest.param(False, True, True, id="low_shuffle_cdf", marks=allow_non_gpu_conditional(
        True, "LocalLimitExec", "GlobalLimitExec", "HashAggregateExec"))])
def test_delta_merge_processor_reads_only_used_columns(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, persistent, low_shuffle, use_cdf):
    """The join under the merge processor reads only the columns the processor uses: never the
    unused source column `s_extra`, and the target-only columns only when a written row needs
    them (copied rows, change data, or an UPDATE that leaves them unassigned). With the
    non-nullable source of `update_star_insert_star` the target columns are NOT NULL, so writing
    one of the typed nulls that stand in for dropped rows would fail."""
    conf = copy_and_update(_persistent_dv_merge_conf, {
        "spark.rapids.sql.delta.lowShuffleMerge.enabled": str(low_shuffle).lower(),
        # Fail instead of checking the classic merge's pruning if the low shuffle merge falls back.
        "spark.rapids.sql.test.delta.lowShuffleMerge.failOnFallback": str(low_shuffle).lower(),
        "spark.databricks.delta.merge.deletionVectors.persistent": str(persistent).lower(),
        # Keep the source scan in the join so its columns can be checked.
        "spark.databricks.delta.merge.materializeSource": "none"})
    expected_command = "GpuLowShuffleMergeCommand" if low_shuffle and not persistent \
        else "GpuMergeIntoCommand"
    source_path = spark_tmp_path + "/" + _PROCESSOR_PRUNING_SOURCE_DIR
    star = merge_kind == "update_star_insert_star"

    def src_table_func(spark):
        if star:
            # A source without a file scan, so every scanned column belongs to the target.
            return spark.range(0, 400, 7).selectExpr(
                "id", "CAST(id * 3 AS INT) AS a", "CAST(id + 1 AS INT) AS b",
                "CAST(-id AS INT) AS t_extra1", "CAST(id * 11 AS INT) AS t_extra2")
        spark.range(0, 400, 7).selectExpr(
            "id", "CAST(id * 3 AS INT) AS a", "CAST(id + 1 AS INT) AS b",
            "concat('unused-', id) AS s_extra").write.mode("overwrite").parquet(source_path)
        return spark.read.parquet(source_path)

    def dest_table_func(spark):
        values = [("id", "id"), ("CAST(id AS INT)", "a"), ("CAST(id AS INT)", "b"),
                  ("CAST(id * 2 AS INT)", "t_extra1"), ("CAST(id * 5 AS INT)", "t_extra2")]
        if not star:
            # Writing the nullable Parquet source into a NOT NULL column adds AssertNotNull, which
            # moves the whole processor to the CPU, so every column is nullable.
            values = [(f"IF(id >= 0, {v}, NULL)", name) for v, name in values]
        return spark.range(0, 300, 1, 4).selectExpr(*[f"{v} AS {name}" for v, name in values])

    captured_plans = []
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=True,
        src_table_func=src_table_func,
        dest_table_func=dest_table_func,
        merge_sql="MERGE INTO {dest_table} t USING {src_table} s ON t.id = s.id " +
                  _PROCESSOR_PRUNING_MERGES[merge_kind],
        compare_logs=False, conf=conf,
        assert_func=_assert_merge_capturing_plans(captured_plans, expected_command))

    join_scans = _merge_join_scans(captured_plans)
    user_columns = {"id", "a", "b", "t_extra1", "t_extra2", "s_extra"}
    scanned = _output_names(join_scans) & user_columns
    target_values_needed = use_cdf or not persistent or merge_kind == "update_unassigned"
    assert ({"t_extra1", "t_extra2"} <= scanned) == target_values_needed, scanned
    if star and not target_values_needed:
        assert scanned == {"id"}, scanned
    if not star:
        def root_paths(node):
            # The plan string abbreviates the location, so read the relation's paths.
            if "FileSourceScanExec" not in node.getClass().getSimpleName():
                return ""
            return node.relation().location().rootPaths().toString()
        source_scans = [node for node in join_scans
                        if _PROCESSOR_PRUNING_SOURCE_DIR in root_paths(node)]
        assert source_scans, "the source scan was not captured: " + str(
            [(node.getClass().getSimpleName(), root_paths(node)) for node in join_scans])
        assert "s_extra" not in _output_names(source_scans), _output_names(source_scans)
        # The target scans join on `id`, so the target-only column check above has a target scan
        # to check.
        target_scans = [node for node in join_scans if root_paths(node) and
                        _PROCESSOR_PRUNING_SOURCE_DIR not in root_paths(node)]
        assert "id" in _output_names(target_scans), _output_names(target_scans)


# More persistent-DV MERGE forms whose merge processor must read only the target columns that the
# written rows use, each with an in-memory source that has every target column.
_PROCESSOR_PRUNING_VARIANTS = {
    # Unmatched target rows are deleted on a target-column condition, so the target provides `a`.
    "not_matched_by_source":
        "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT * "
        "WHEN NOT MATCHED BY SOURCE AND t.a % 4 = 0 THEN DELETE",
    # Every 14th source key appears twice; the copy with a = -1 matches no clause, and Databricks
    # applies the WHEN MATCHED conditions when detecting multiple matches, so the merge is not
    # ambiguous and goes through the de-duplication window.
    "duplicate_matches":
        "WHEN MATCHED AND s.a >= 0 THEN UPDATE SET * WHEN NOT MATCHED AND s.a >= 0 THEN INSERT *",
    # The source adds `new_col`, which schema evolution adds to the target.
    "schema_evolution": "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *",
    # An UPDATE with a non-deterministic value still prunes the target. The value is always 0, so
    # the CPU and GPU tables can be compared.
    "nondeterministic_value":
        "WHEN MATCHED THEN UPDATE SET t.a = s.a + CAST(floor(rand()) AS INT), t.b = s.b, "
        "t.t_extra1 = s.t_extra1, t.t_extra2 = s.t_extra2 WHEN NOT MATCHED THEN INSERT *",
}


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires Databricks 17.3+")
@pytest.mark.parametrize("merge_kind", list(_PROCESSOR_PRUNING_VARIANTS), ids=idfn)
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_processor_pruning_variants(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, use_cdf):
    """A persistent-DV MERGE with low shuffle merge off reads from the target only the columns
    its written rows need. Without change data that is `id`, plus `a` for the NOT MATCHED BY
    SOURCE condition; change data needs every target column for its pre-images."""
    conf = copy_and_update(_persistent_dv_merge_conf, {
        "spark.databricks.delta.schema.autoMerge.enabled":
            str(merge_kind == "schema_evolution").lower()})

    def src_table_func(spark):
        columns = ["id", "CAST(id * 3 AS INT) AS a", "CAST(id + 1 AS INT) AS b",
                   "CAST(-id AS INT) AS t_extra1", "CAST(id * 11 AS INT) AS t_extra2"]
        if merge_kind == "schema_evolution":
            columns.append("CAST(id * 13 AS INT) AS new_col")
        source = spark.range(0, 400, 7).selectExpr(*columns)
        if merge_kind == "duplicate_matches":
            source = source.union(spark.range(0, 400, 14).selectExpr(
                "id", "CAST(-1 AS INT) AS a", "CAST(-2 AS INT) AS b",
                "CAST(-3 AS INT) AS t_extra1", "CAST(-4 AS INT) AS t_extra2"))
        return source

    def dest_table_func(spark):
        return spark.range(0, 300, 1, 4).selectExpr(
            "id", "CAST(id AS INT) AS a", "CAST(id AS INT) AS b",
            "CAST(id * 2 AS INT) AS t_extra1", "CAST(id * 5 AS INT) AS t_extra2")

    captured_plans = []
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=use_cdf, enable_deletion_vectors=True,
        src_table_func=src_table_func,
        dest_table_func=dest_table_func,
        merge_sql="MERGE INTO {dest_table} t USING {src_table} s ON t.id = s.id " +
                  _PROCESSOR_PRUNING_VARIANTS[merge_kind],
        compare_logs=False, conf=conf,
        assert_func=_assert_merge_capturing_plans(captured_plans))

    # The source is in memory, so the file scans under the join read the target.
    scanned = _output_names(_merge_join_scans(captured_plans, file_scans_only=True))
    scanned &= {"id", "a", "b", "t_extra1", "t_extra2", "new_col"}
    if use_cdf:
        assert {"t_extra1", "t_extra2"} <= scanned, scanned
    else:
        expected = {"id", "a"} if merge_kind == "not_matched_by_source" else {"id"}
        assert scanned == expected, scanned


# DBR can scan Delta table-state AddFiles through this CPU metadata operator.
@allow_non_gpu("ColumnarToRowExec", "ExternalRDDScanExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="DBR 17.3 native DV metadata processing")
@pytest.mark.parametrize("command", ["DELETE", "UPDATE", "MERGE"])
@pytest.mark.parametrize("column_mapping", ["none", "name"])
def test_delta_dml_dv_metadata_cpu_scope(spark_tmp_path, command, column_mapping):
    conf = copy_and_update(delta_merge_enabled_conf, {
        "spark.rapids.sql.command.DeleteCommand": "true",
        "spark.rapids.sql.command.DeleteCommandEdge": "true",
        "spark.rapids.sql.command.UpdateCommand": "true",
        "spark.rapids.sql.command.UpdateCommandEdge": "true",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.update.deletionVectors.persistent": "true",
        "spark.databricks.delta.merge.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
    })
    if column_mapping == "name":
        conf = copy_and_update(conf, {
            "spark.databricks.delta.properties.defaults.columnMapping.mode": "name",
            "spark.databricks.delta.properties.defaults.minReaderVersion": "2",
            "spark.databricks.delta.properties.defaults.minWriterVersion": "5",
            "spark.sql.parquet.fieldId.read.enabled": "true"})
    paths = {engine: spark_tmp_path + "/" + engine for engine in ("CPU", "GPU")}

    def setup(spark):
        for path in paths.values():
            spark.range(1024, numPartitions=2).withColumn("v", f.col("id") * 7) \
                .write.format("delta") \
                .option("delta.enableDeletionVectors", "true") \
                .option("delta.enableRowTracking", "false") \
                .option("delta.autoOptimize.autoCompact", "false") \
                .option("delta.autoOptimize.optimizeWrite", "false").save(path)
            if column_mapping == "name":
                properties = spark.sql(f"DESCRIBE DETAIL delta.`{path}`").first()["properties"]
                assert properties["delta.columnMapping.mode"] == "name"
            # Keep DV density below the runtime's 20% compaction threshold across all operations.
            spark.sql(f"DELETE FROM delta.`{path}` WHERE pmod(id, 64) = 63").collect()

    with_cpu_session(setup, conf=conf)
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    gpu_command = "Gpu" + ("MergeInto" if command == "MERGE" else command.title()) + "Command"

    def run(spark, path, remainder):
        # The CPU-scoped metadata pass toggles the canonical name; check both aliases.
        enabled_names = ("spark.rapids.sql.enabled", "spark.cudf.sql.enabled")
        enabled_before = {name: spark.conf.get(name, None) for name in enabled_names}
        predicate = f"pmod(id, 16) = {remainder}"
        if command == "DELETE":
            sql = f"DELETE FROM delta.`{path}` WHERE {predicate}"
        elif command == "UPDATE":
            sql = f"UPDATE delta.`{path}` SET v = v + 10 WHERE {predicate}"
        else:
            sql = (f"MERGE INTO delta.`{path}` AS t "
                   f"USING (SELECT id FROM range(1024) WHERE {predicate}) AS s "
                   "ON t.id = s.id WHEN MATCHED THEN UPDATE SET t.v = t.v + 10")
        result = spark.sql(sql).collect()
        assert {name: spark.conf.get(name, None) for name in enabled_names} == enabled_before
        return result

    # Two operations on existing DVs verify that the metadata scope does not disable later DML.
    for remainder in (0, 1):
        cpu_result = with_cpu_session(
            lambda spark: run(spark, paths["CPU"], remainder), conf=conf)
        callback.startCapture()
        try:
            gpu_result = with_gpu_session(
                lambda spark: run(spark, paths["GPU"], remainder), conf=conf)
            plans = list(callback.getResultsWithTimeout(10000))
        finally:
            callback.endCapture()
        assert_equal(cpu_result, gpu_result)
        assert any(callback.contains(plan, gpu_command) for plan in plans)
        assert any(callback.contains(plan, "GpuFileSourceScanExec") for plan in plans)
        if command != "DELETE":
            assert any(callback.contains(plan, "RapidsDeltaWrite") for plan in plans)

        metadata_joins = []
        for plan in plans:
            output = plan.output().iterator()
            names = set()
            while output.hasNext():
                names.add(output.next().name())
            # File-statistics results, not a user-table join or the file-to-DV lookup.
            if {"path", "stats"}.issubset(names) and (
                    callback.contains(plan, "BroadcastHashJoinExec") or
                    callback.contains(plan, "GpuBroadcastHashJoinExec")):
                metadata_joins.append(plan)
        assert metadata_joins, "No native DV statistics join captured"
        for plan in metadata_joins:
            assert not callback.contains(plan, "GpuBroadcastHashJoinExec"), str(plan)

    for path in paths.values():
        def check_dvs(spark):
            history = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
                .where(f.col("operation") == command).orderBy(f.desc("version")).first()
            assert history is not None, f"No {command} history entry for {path}"
            prefix = "numTargetDeletionVectors" if command == "MERGE" else "numDeletionVectors"
            metrics = history["operationMetrics"]
            assert int(metrics.get(prefix + "Updated", 0)) > 0, \
                f"{command} at {path} has no updated DVs: {metrics}"
        with_cpu_session(check_dvs, conf=conf)
    cpu_rows, gpu_rows = [with_cpu_session(
        lambda spark: spark.read.format("delta").load(path).orderBy("id").collect(), conf=conf)
        for path in paths.values()]
    assert_equal(cpu_rows, gpu_rows)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
@pytest.mark.parametrize(
    "target_rows, expected_removed_partitions",
    [pytest.param([(1, 10, 0), (2, 20, 0), (3, 30, 1)], 0, id="partial-file"),
     pytest.param([(1, 10, 0), (2, 20, 1), (3, 30, 2)], 1, id="full-file")])
def test_delta_merge_deletion_vector_removed_file_metrics(
        spark_tmp_path, spark_tmp_table_factory, target_rows, expected_removed_partitions):
    captured_plans = []

    def assert_with_capture(do_merge, data_path, conf, expect_write=True):
        cpu_result = with_cpu_session(lambda spark: do_merge(spark, data_path + "/CPU"), conf=conf)
        gpu_result = assert_rapids_delta_write(
            lambda spark: do_merge(spark, data_path + "/GPU"), conf=conf,
            expected_command="GpuMergeIntoCommand", captured_plans_out=captured_plans)
        assert_equal(cpu_result, gpu_result)

    conf = copy_and_update(
        delta_merge_enabled_conf,
        {"spark.databricks.delta.merge.deletionVectors.persistent": "true",
         "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
         "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
         "spark.databricks.delta.autoCompact.enabled": "false",
         "spark.databricks.delta.optimizeWrite.enabled": "false"})
    merge_sql = "MERGE INTO {dest_table} AS target USING {src_table} AS source " \
                "ON target.id = source.id " \
                "WHEN MATCHED THEN UPDATE SET target.v = source.v"
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=True,
        src_table_func=lambda spark: spark.createDataFrame([(1, 100)], "id INT, v INT"),
        dest_table_func=lambda spark: spark.createDataFrame(
            target_rows, "id INT, v INT, p INT").coalesce(1),
        merge_sql=merge_sql, compare_logs=False, partition_columns=["p"], conf=conf,
        assert_func=assert_with_capture)

    command_plans = [node for plan in captured_plans for node in collect_plan_nodes(plan)
                     if node.nodeName().startswith("GpuExecute GpuMergeIntoCommand")]
    assert command_plans, "GPU MERGE command was not captured"
    gpu_metrics = {key: plan_metric(command_plans[-1], key)
                   for key in ["numTargetBytesRemoved", "numTargetPartitionsRemovedFrom"]}
    assert all(value is not None for value in gpu_metrics.values()), gpu_metrics
    # CPU may rewrite a file where GPU uses a DV; check both full and partial target files.
    if expected_removed_partitions:
        assert gpu_metrics["numTargetBytesRemoved"] > 0
    else:
        assert gpu_metrics["numTargetBytesRemoved"] == 0
    assert gpu_metrics["numTargetPartitionsRemovedFrom"] == expected_removed_partitions


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires DBR 17.3+")
def test_delta_merge_insert_only_after_unmodified_match_metrics(
        spark_tmp_path, spark_tmp_table_factory):
    conf = copy_and_update(delta_merge_enabled_conf, {
        "spark.databricks.delta.merge.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.databricks.delta.autoCompact.enabled": "false"})
    captured_plans = []

    def assert_with_capture(do_merge, data_path, conf, expect_write=True):
        cpu_result = with_cpu_session(lambda spark: do_merge(spark, data_path + "/CPU"), conf=conf)
        gpu_result = assert_rapids_delta_write(
            lambda spark: do_merge(spark, data_path + "/GPU"), conf=conf,
            expected_command="GpuMergeIntoCommand", captured_plans_out=captured_plans)
        assert_equal(cpu_result, gpu_result)

    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=True,
        src_table_func=lambda spark: spark.createDataFrame(
            [(1, 100), (4, 400)], "id INT, v INT"),
        dest_table_func=lambda spark: spark.createDataFrame(
            [(1, 10), (2, 20), (3, 30)], "id INT, v INT").coalesce(1),
        merge_sql="MERGE INTO {dest_table} AS target USING {src_table} AS source "
                  "ON target.id = source.id "
                  "WHEN MATCHED AND source.v < 0 THEN UPDATE SET target.v = source.v "
                  "WHEN NOT MATCHED THEN INSERT (id, v) VALUES (source.id, source.v)",
        compare_logs=False, conf=conf, assert_func=assert_with_capture)

    command_plans = [node for plan in captured_plans for node in collect_plan_nodes(plan)
                     if node.nodeName().startswith("GpuExecute GpuMergeIntoCommand")]
    assert command_plans, "GPU MERGE command was not captured"
    for key in ("numTargetFilesRemoved", "numTargetBytesRemoved",
                "numTargetPartitionsRemovedFrom"):
        assert plan_metric(command_plans[-1], key) == 0, key


@allow_non_gpu("ExternalRDDScanExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Adaptive persistent-DV DELETE scans require DBR 17.3+")
def test_delta_delete_dv_gpu_bitmap_scan_with_aqe(spark_tmp_path):
    path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(delta_writes_enabled_conf, {
        "spark.rapids.sql.command.DeleteCommand": "true",
        "spark.rapids.sql.command.DeleteCommandEdge": "true",
        "spark.sql.adaptive.enabled": "true",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true"})

    def setup(spark):
        for engine in ("CPU", "GPU"):
            spark.createDataFrame([(1, 10), (2, 20), (3, 30)], "id INT, v INT") \
                .coalesce(1).write.format("delta") \
                .option("delta.enableDeletionVectors", "true") \
                .save(path + "/" + engine)

    def delete(spark, engine):
        result = spark.sql(f"DELETE FROM delta.`{path}/{engine}` WHERE id = 2").collect()
        assert spark.conf.get("spark.sql.adaptive.enabled") == "true"
        return result

    with_cpu_session(setup, conf=conf)
    cpu_result = with_cpu_session(lambda spark: delete(spark, "CPU"), conf=conf)
    gpu_result = assert_rapids_delta_write(
        lambda spark: delete(spark, "GPU"), conf=conf, required_gpu_classes=[],
        expected_command="GpuDeleteCommand",
        expected_classes=["GpuFileSourceScanExec", "GpuBroadcastHashJoinExec"],
        require_non_empty=True)
    assert_equal(cpu_result, gpu_result)
    cpu_rows, gpu_rows = [with_cpu_session(
        lambda spark, engine=engine: spark.read.format("delta").load(path + "/" + engine)
            .orderBy("id").collect(), conf=conf) for engine in ("CPU", "GPU")]
    assert_equal(cpu_rows, gpu_rows)
    assert [(row.id, row.v) for row in gpu_rows] == [(1, 10), (3, 30)]


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Index-only persistent-DV scans require DBR 17.3+")
@pytest.mark.parametrize("reader_type", ["MULTITHREADED", "PERFILE"])
def test_delta_merge_dv_index_only_target_scan(spark_tmp_path, reader_type):
    path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(delta_merge_enabled_conf, {
        "spark.databricks.delta.merge.deletionVectors.persistent": "true",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.rapids.sql.format.parquet.reader.type": reader_type,
        "spark.rapids.sql.reader.batchSizeRows": "1"})

    def setup(spark):
        setup_delta_dest_tables(
            spark, path,
            lambda session: session.createDataFrame(
                [(1, 10, 0), (2, 20, 0), (3, 30, 0), (4, 40, 1)],
                "id INT, v INT, p INT").coalesce(1),
            use_cdf=False, enable_deletion_vectors=True, partition_columns=["p"])
        for run in ("CPU", "GPU"):
            spark.sql(f"DELETE FROM delta.`{path}/{run}` WHERE id = 2").collect()

    def merge(spark, run):
        spark.createDataFrame([(0,)], "p INT").createOrReplaceTempView("dv_index_source")
        return spark.sql(
            f"MERGE INTO delta.`{path}/{run}` AS target USING dv_index_source AS source "
            "ON target.p = source.p WHEN MATCHED THEN UPDATE SET target.v = 100").collect()

    with_cpu_session(setup, conf=conf)
    cpu_result = with_cpu_session(lambda spark: merge(spark, "CPU"), conf=conf)
    captured_plans = []
    gpu_result = assert_rapids_delta_write(
        lambda spark: merge(spark, "GPU"), conf=conf,
        expected_command="GpuMergeIntoCommand", captured_plans_out=captured_plans)
    assert_equal(cpu_result, gpu_result)
    index_only_scans = [node for plan in captured_plans for node in collect_plan_nodes(plan)
                        if node.getClass().getSimpleName() == "GpuFileSourceScanExec"
                        and len(node.requiredSchema().fields()) == 1
                        and node.requiredSchema().fields()[0].metadata().contains(
                            "rapids.delta.internalRowIndex")
                        and node.requiredSchema().fields()[0].metadata().getBoolean(
                            "rapids.delta.internalRowIndex")]
    assert index_only_scans, "No index-only GPU target scan was captured"
    cpu_rows, gpu_rows = [with_cpu_session(
        lambda spark, run=run: spark.read.format("delta").load(path + "/" + run)
            .orderBy("id").collect(), conf=conf) for run in ("CPU", "GPU")]
    assert [(row.id, row.v, row.p) for row in cpu_rows] == [
        (1, 100, 0), (3, 100, 0), (4, 40, 1)]
    assert_equal(cpu_rows, gpu_rows)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Index-only persistent-DV scans require DBR 17.3+")
@pytest.mark.parametrize("reader_type", ["MULTITHREADED", "PERFILE"])
def test_delta_merge_dv_index_only_target_scan_fragmented(spark_tmp_path, reader_type):
    """Alternating deleted rows make every surviving row its own range, across several batches."""
    path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(delta_merge_enabled_conf, {
        "spark.databricks.delta.merge.deletionVectors.persistent": "true",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.rapids.sql.format.parquet.reader.type": reader_type,
        "spark.rapids.sql.reader.batchSizeRows": "1000"})
    num_rows = 20000

    def setup(spark):
        setup_delta_dest_tables(
            spark, path,
            lambda session: session.range(num_rows).selectExpr("id", "id * 10 AS v", "0 AS p")
                .coalesce(1),
            use_cdf=False, enable_deletion_vectors=True, partition_columns=["p"])
        for run in ("CPU", "GPU"):
            spark.sql(f"DELETE FROM delta.`{path}/{run}` WHERE id % 2 = 0").collect()

    def merge(spark, run):
        spark.createDataFrame([(0,)], "p INT").createOrReplaceTempView("dv_fragmented_source")
        return spark.sql(
            f"MERGE INTO delta.`{path}/{run}` AS target USING dv_fragmented_source AS source "
            "ON target.p = source.p WHEN MATCHED THEN UPDATE SET target.v = 100").collect()

    with_cpu_session(setup, conf=conf)
    cpu_result = with_cpu_session(lambda spark: merge(spark, "CPU"), conf=conf)
    captured_plans = []
    gpu_result = assert_rapids_delta_write(
        lambda spark: merge(spark, "GPU"), conf=conf, expected_command="GpuMergeIntoCommand",
        captured_plans_out=captured_plans)
    assert_equal(cpu_result, gpu_result)
    index_only_scans = [node for plan in captured_plans for node in collect_plan_nodes(plan)
                        if node.getClass().getSimpleName() == "GpuFileSourceScanExec"
                        and len(node.requiredSchema().fields()) == 1
                        and node.requiredSchema().fields()[0].metadata().contains(
                            "rapids.delta.internalRowIndex")]
    assert index_only_scans, "No index-only GPU target scan was captured"
    cpu_rows, gpu_rows = [with_cpu_session(
        lambda spark, run=run: spark.read.format("delta").load(path + "/" + run)
            .orderBy("id").collect(), conf=conf) for run in ("CPU", "GPU")]
    assert [row.id for row in cpu_rows] == list(range(1, num_rows, 2))
    assert all(row.v == 100 for row in cpu_rows)
    assert_equal(cpu_rows, gpu_rows)


@allow_non_gpu("ExecutedCommandExec,BroadcastHashJoinExec,ColumnarToRowExec,"
               "BroadcastExchangeExec,DataWritingCommandExec",
               delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@allow_non_gpu_delta_write_if(
    True, reason="the command runs on the CPU by design; its jobs are planned by the plugin")
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Databricks persistent-DV eligibility fallback coverage")
@pytest.mark.parametrize("command", ["DELETE", "UPDATE", "MERGE"])
@pytest.mark.parametrize(
    "unsupported_conf",
    [
        pytest.param(
            {"spark.databricks.delta.deletionVectors.useMetadataRowIndex": "false"},
            id="no_metadata_row_index"),
        pytest.param(
            {"spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "false"},
            id="no_native_dv_pushdown"),
        # The target scan must run on the GPU to produce physical row indexes.
        pytest.param({"spark.rapids.sql.format.parquet.enabled": "false"},
                     id="parquet_disabled"),
        pytest.param({"spark.rapids.sql.format.parquet.read.enabled": "false"},
                     id="parquet_read_disabled"),
        pytest.param({"spark.rapids.sql.exec.FileSourceScanExec": "false"},
                     id="file_scan_disabled"),
        pytest.param({"spark.sql.legacy.parquet.nanosAsLong": "true"},
                     id="legacy_nanos_as_long")])
def test_delta_dml_deletion_vector_databricks_fallback(
        spark_tmp_path, spark_tmp_table_factory, command, unsupported_conf):
    data_path = spark_tmp_path + "/DELTA_DATA"
    source_table = spark_tmp_table_factory.get()
    persistent_dv_confs = {
        "DELETE": "spark.databricks.delta.delete.deletionVectors.persistent",
        "UPDATE": "spark.databricks.delta.update.deletionVectors.persistent",
        "MERGE": "spark.databricks.delta.merge.deletionVectors.persistent"
    }
    conf = copy_and_update(delta_writes_enabled_conf, {
        "spark.rapids.sql.command.DeleteCommand": "true",
        "spark.rapids.sql.command.DeleteCommandEdge": "true",
        "spark.rapids.sql.command.UpdateCommand": "true",
        "spark.rapids.sql.command.UpdateCommandEdge": "true",
        "spark.rapids.sql.command.MergeIntoCommand": "true",
        "spark.rapids.sql.command.MergeIntoCommandEdge": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        persistent_dv_confs[command]: "true",
        **unsupported_conf})

    def setup_tables(spark):
        setup_delta_dest_tables(
            spark, data_path,
            lambda session: unary_op_df(
                session, SetValuesGen(IntegerType(), range(20))),
            use_cdf=False, enable_deletion_vectors=True)

    def write_func(spark, path):
        if command == "DELETE":
            return spark.sql("DELETE FROM delta.`{}` WHERE a < 10".format(path)).collect()
        if command == "UPDATE":
            return spark.sql(
                "UPDATE delta.`{}` SET a = a + 100 WHERE a < 10".format(path)).collect()
        spark.createDataFrame([(value,) for value in range(10)], "a INT") \
            .createOrReplaceTempView(source_table)
        return spark.sql(
            "MERGE INTO delta.`{}` AS t USING {} AS s ON t.a = s.a "
            "WHEN MATCHED THEN DELETE".format(path, source_table)).collect()

    with_cpu_session(setup_tables)
    assert_gpu_fallback_write(
        write_func, read_delta_path, data_path, "ExecutedCommandExec", conf=conf)


@allow_non_gpu("ExecutedCommandExec,BroadcastHashJoinExec,ColumnarToRowExec,BroadcastExchangeExec,DataWritingCommandExec", delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@inject_oom
@allow_non_gpu_delta_write_if(True, reason="the command runs on the CPU by design; its jobs are planned by the plugin")
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="GPU IncrementMetric coverage for Databricks 17.3+")
def test_delta_merge_cpu_command_increment_metric_db173(spark_tmp_path, spark_tmp_table_factory):
    # The Databricks merge command counts rows with IncrementMetric inside the filters and
    # projections of the jobs it runs, and the plugin plans those jobs whenever the command itself
    # stays on the CPU (disabled by conf here, the way any vetoed merge runs). The merge result and
    # the DESCRIBE HISTORY row counts come from those metrics, so they must match the CPU run.
    conf = copy_and_update(delta_merge_enabled_conf,
                           {"spark.rapids.sql.command.MergeIntoCommand": "false",
                            "spark.rapids.sql.command.MergeIntoCommandEdge": "false"})
    merge_sql = "MERGE INTO {dest_table} " \
                "USING {src_table} " \
                "ON {src_table}.a == {dest_table}.a " \
                "WHEN MATCHED AND {src_table}.b > 50 THEN " \
                "  UPDATE SET {dest_table}.b = {src_table}.b " \
                "WHEN MATCHED THEN DELETE " \
                "WHEN NOT MATCHED THEN " \
                "  INSERT (a, b) VALUES ({src_table}.a, {src_table}.b)"

    def src_table_func(spark):
        # a = 0..7: 0..3 are inserted, 4 and 5 are deleted, 6 and 7 (b = 60, 70) are updated
        return spark.createDataFrame([(i, i * 10) for i in range(8)], "a INT, b INT")

    def dest_table_func(spark):
        # a = 4..11: 8..11 are the untouched rows of the rewritten file
        return spark.createDataFrame([(i, -i) for i in range(4, 12)], "a INT, b INT").coalesce(1)

    def row_count_metrics(spark, path):
        row = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
            .where("operation = 'MERGE'").orderBy("version", ascending=False).first()
        return {k: int(v) for k, v in row["operationMetrics"].items() if "Rows" in k}

    def checker(data_path, do_merge):
        cpu_path = data_path + "/CPU"
        gpu_path = data_path + "/GPU"
        results = {}
        def write_func(spark, path):
            results[path] = do_merge(spark, path)
        # The standard helper runs the merge on the CPU and on the GPU and compares the tables;
        # the plans are captured across both runs and the GPU expression is looked for below.
        callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        callback.startCapture()
        try:
            assert_gpu_and_cpu_writes_are_equal_collect(write_func, read_delta_path, data_path, conf=conf)
            captured_plans = callback.getResultsWithTimeout(10000)
        finally:
            callback.endCapture()
        assert_equal(results[cpu_path], results[gpu_path])
        cpu_metrics = with_cpu_session(lambda spark: row_count_metrics(spark, cpu_path))
        gpu_metrics = with_cpu_session(lambda spark: row_count_metrics(spark, gpu_path))
        assert cpu_metrics == gpu_metrics, f"CPU {cpu_metrics} vs GPU {gpu_metrics}"
        expected = {"numSourceRows": 8, "numTargetRowsInserted": 4,
                    "numTargetRowsUpdated": 2, "numTargetRowsDeleted": 2}
        assert {k: gpu_metrics.get(k) for k in expected} == expected, gpu_metrics
        plan_strings = [plan.toString() for plan in captured_plans]
        assert any("gpu_increment_metric" in s for s in plan_strings), \
            "no GPU IncrementMetric in the captured MERGE plans:\n" + "\n".join(plan_strings)

    delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory,
                         use_cdf=False, enable_deletion_vectors=False,
                         src_table_func=src_table_func, dest_table_func=dest_table_func,
                         merge_sql=merge_sql, check_func=checker)


@allow_non_gpu("ExecutedCommandExec,BroadcastHashJoinExec,ColumnarToRowExec,BroadcastExchangeExec,DataWritingCommandExec", delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@inject_oom
@allow_non_gpu_delta_write_if(True, reason="the command runs on the CPU by design; its jobs are planned by the plugin")
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="GPU ChecksumExpression coverage for Databricks 17.3+")
def test_delta_merge_cpu_command_checksum_expression_db173(spark_tmp_path, spark_tmp_table_factory):
    # A Parquet source is materialized by the Databricks merge command, which filters it with
    # ChecksumExpression. The expression is always true and adds a checksum of the source rows to
    # a metric, so the plugin must keep that Filter on the GPU and leave the merge result alone.
    # ASSERT mode makes the merge fail if the checksums of the source computed by its jobs differ.
    # Every checksum Filter is on the GPU here, so this compares GPU jobs with each other; the
    # comparison with the CPU expression is in test_checksum_expression_metric_matches_cpu_db173.
    # The workspace enables the feature on DBR, but the defaults are OFF and Photon only.
    conf = copy_and_update(delta_merge_enabled_conf, _checksum_source_conf)
    merge_sql = "MERGE INTO {dest_table} " \
                "USING {src_table} " \
                "ON {src_table}.a == {dest_table}.a " \
                "WHEN MATCHED THEN " \
                "  UPDATE SET {dest_table}.b = {src_table}.b"
    src_path = spark_tmp_path + "/PARQUET_SRC"

    def src_table_func(spark):
        spark.createDataFrame([(i, i * 10) for i in range(2000)], "a INT, b INT") \
            .write.mode("overwrite").parquet(src_path)
        return spark.read.parquet(src_path)

    def dest_table_func(spark):
        return spark.createDataFrame([(i, -i) for i in range(1000, 3000)], "a INT, b INT").coalesce(1)

    def checker(data_path, do_merge):
        callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        callback.startCapture()
        try:
            assert_gpu_and_cpu_writes_are_equal_collect(
                lambda spark, path: do_merge(spark, path), read_delta_path, data_path, conf=conf)
            captured_plans = callback.getResultsWithTimeout(10000)
        finally:
            callback.endCapture()
        _assert_checksum_filters_on_gpu([plan.toString() for plan in captured_plans])

    delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory,
                         use_cdf=False, enable_deletion_vectors=False,
                         src_table_func=src_table_func, dest_table_func=dest_table_func,
                         merge_sql=merge_sql, check_func=checker)


_checksum_source_conf = {"spark.rapids.sql.command.MergeIntoCommand": "false",
                         "spark.rapids.sql.command.MergeIntoCommandEdge": "false",
                         "spark.databricks.delta.merge.checksumSource": "ASSERT",
                         "spark.databricks.delta.merge.checksumSource.photonOnly": "false"}

_checksum_source_gens = [
    ('b', IntegerGen()), ('c', LongGen()), ('d', StringGen()), ('e', DecimalGen(12, 2)),
    ('f', DoubleGen()), ('g', DateGen()), ('h', TimestampGen()), ('i', BooleanGen()),
    ('j', ShortGen()), ('k', ByteGen()), ('l', FloatGen())]


# A CPU Filter (not a GpuFilter) whose condition holds the CPU ChecksumExpression. Depending on the
# Databricks version it renders as checksum( or checksum_expression(, and a GPU one is prefixed gpu_.
_CPU_CHECKSUM_FILTER = re.compile(r"(?<![A-Za-z])Filter\b.*(?<![A-Za-z_])checksum(_expression)?\(")


def _cpu_checksum_filter_lines(plan_strings):
    # The captured plans also include the CPU run of the comparison, which has no GPU operator, so
    # only the plans of the GPU run are searched.
    return [line for s in plan_strings if "Gpu" in s for line in s.split("\n")
            if _CPU_CHECKSUM_FILTER.search(line)]


def _assert_checksum_filters_on_gpu(plan_strings):
    # The merge filters its source with ChecksumExpression in more than one step, and every one
    # of those filters must be on the GPU, or the row/columnar transitions around it come back.
    gpu_plans = [s for s in plan_strings if "Gpu" in s]
    all_plans = "\n".join(gpu_plans)
    assert any("GpuFilter" in line and "gpu_checksum_expression" in line
               for s in gpu_plans for line in s.split("\n")), \
        "no GpuFilter with a GPU ChecksumExpression in the captured MERGE plans:\n" + all_plans
    assert not _cpu_checksum_filter_lines(plan_strings), \
        "a CPU Filter with ChecksumExpression is left in a GPU MERGE plan:\n" + all_plans


@allow_non_gpu("ExecutedCommandExec,BroadcastHashJoinExec,ColumnarToRowExec,BroadcastExchangeExec,DataWritingCommandExec", delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@inject_oom
@allow_non_gpu_delta_write_if(True, reason="the command runs on the CPU by design; its jobs are planned by the plugin")
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="GPU ChecksumExpression coverage for Databricks 17.3+")
@pytest.mark.parametrize("batch_size_bytes", ["1g", "20000"], ids=["one_batch", "many_batches"])
def test_delta_merge_cpu_command_checksum_expression_types_db173(
        spark_tmp_path, spark_tmp_table_factory, batch_size_bytes):
    # Nullable columns of many types are hashed by the checksum, and with tiny batches the metric
    # is accumulated over many batches and restored after injected OOM retries. ASSERT mode makes
    # the merge fail if the checksum of the source differs between the jobs that compute it.
    conf = copy_and_update(delta_merge_enabled_conf, _checksum_source_conf,
                           {"spark.rapids.sql.batchSizeBytes": batch_size_bytes})
    merge_sql = "MERGE INTO {dest_table} " \
                "USING {src_table} " \
                "ON {src_table}.a == {dest_table}.a " \
                "WHEN MATCHED THEN UPDATE SET * " \
                "WHEN NOT MATCHED THEN INSERT *"
    src_path = spark_tmp_path + "/PARQUET_SRC"

    def with_key(spark, seed, first_key):
        return gen_df(spark, _checksum_source_gens, length=3000, seed=seed, num_slices=1) \
            .withColumn("a", f.monotonically_increasing_id().cast("int") + first_key) \
            .select("a", *[name for name, _ in _checksum_source_gens])

    def src_table_func(spark):
        with_key(spark, 1, 0).write.mode("overwrite").parquet(src_path)
        return spark.read.parquet(src_path)

    def dest_table_func(spark):
        return with_key(spark, 2, 1500).coalesce(1)

    def checker(data_path, do_merge):
        callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        callback.startCapture()
        try:
            assert_gpu_and_cpu_writes_are_equal_collect(
                lambda spark, path: do_merge(spark, path), read_delta_path, data_path, conf=conf)
            captured_plans = callback.getResultsWithTimeout(10000)
        finally:
            callback.endCapture()
        _assert_checksum_filters_on_gpu([plan.toString() for plan in captured_plans])

    delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory,
                         use_cdf=False, enable_deletion_vectors=False,
                         src_table_func=src_table_func, dest_table_func=dest_table_func,
                         merge_sql=merge_sql, check_func=checker)


@delta_lake
@inject_oom
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="GPU ChecksumExpression coverage for Databricks 17.3+")
@pytest.mark.parametrize("batch_size_bytes", ["1g", "20000"], ids=["one_batch", "many_batches"])
@pytest.mark.parametrize("num_children", [1, 2, None],
                         ids=["one_child", "two_children", "all_children"])
def test_checksum_expression_metric_matches_cpu_db173(spark_tmp_path, batch_size_bytes,
                                                      num_children):
    # Evaluates one ChecksumExpression (same seed, same input) on the CPU and on the GPU and
    # compares the value of the multiplication metric it accumulates, without going through a
    # MERGE. With tiny batches the GPU multiplies the checksums of many batches into the metric.
    # A single child has nothing to fold, so it is covered separately from several children.
    data_path = spark_tmp_path + "/PARQUET_DATA"
    with_cpu_session(lambda spark: gen_df(spark, _checksum_source_gens, length=3000, seed=3,
                                          num_slices=1).write.parquet(data_path))

    def checksum_metric(spark):
        jvm = spark._jvm
        df = spark.read.parquet(data_path)
        attrs = df._jdf.queryExecution().analyzed().output()
        children = jvm.scala.jdk.javaapi.CollectionConverters.asScala(
            jvm.java.util.ArrayList([attrs.apply(i) for i in range(num_children or attrs.size())])).toSeq()
        metric = jvm.org.apache.spark.sql.execution.metric.SQLLastAttemptMetrics \
            .createMultiplicationMetric(spark.sparkContext._jsc.sc(), "checksum", False)
        initial = metric.value()
        expr = jvm.com.databricks.sql.transaction.tahoe.commands.merge.checksum \
            .ChecksumExpression(children, metric, 20260101, False)
        filtered = df._jdf.filter(jvm.org.apache.spark.sql.classic.ExpressionUtils.column(expr))
        plan = filtered.queryExecution().executedPlan().toString()
        # The expression is always true, so every row passes the filter.
        assert filtered.count() == 3000
        assert metric.value() != initial, "the checksum metric was not updated"
        return metric.value(), plan

    conf = {"spark.rapids.sql.batchSizeBytes": batch_size_bytes}
    cpu_value, cpu_plan = with_cpu_session(checksum_metric, conf=conf)
    gpu_value, gpu_plan = with_gpu_session(checksum_metric, conf=conf)
    assert "gpu_checksum_expression" not in cpu_plan
    assert "GpuFilter" in gpu_plan and "gpu_checksum_expression" in gpu_plan, gpu_plan
    assert gpu_value == cpu_value


@allow_non_gpu("ExecutedCommandExec,BroadcastHashJoinExec,ColumnarToRowExec,BroadcastExchangeExec,DataWritingCommandExec,RowToColumnarExec,ChecksumExpression", delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@allow_non_gpu_delta_write_if(True, reason="the command runs on the CPU by design; its jobs are planned by the plugin")
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="GPU ChecksumExpression coverage for Databricks 17.3+")
def test_delta_merge_cpu_command_checksum_expression_disabled_db173(
        spark_tmp_path, spark_tmp_table_factory):
    # With the expression rule disabled the checksum filter stays on the CPU, and the merge, which
    # verifies the checksums in ASSERT mode, must still succeed and match the CPU result.
    conf = copy_and_update(delta_merge_enabled_conf, _checksum_source_conf,
                           {"spark.rapids.sql.expression.ChecksumExpression": "false"})
    merge_sql = "MERGE INTO {dest_table} " \
                "USING {src_table} " \
                "ON {src_table}.a == {dest_table}.a " \
                "WHEN MATCHED THEN UPDATE SET {dest_table}.b = {src_table}.b"
    src_path = spark_tmp_path + "/PARQUET_SRC"

    def src_table_func(spark):
        spark.createDataFrame([(i, i * 10) for i in range(2000)], "a INT, b INT") \
            .write.mode("overwrite").parquet(src_path)
        return spark.read.parquet(src_path)

    def dest_table_func(spark):
        return spark.createDataFrame([(i, -i) for i in range(1000, 3000)], "a INT, b INT").coalesce(1)

    def checker(data_path, do_merge):
        callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        callback.startCapture()
        try:
            assert_gpu_and_cpu_writes_are_equal_collect(
                lambda spark, path: do_merge(spark, path), read_delta_path, data_path, conf=conf)
            captured_plans = callback.getResultsWithTimeout(10000)
        finally:
            callback.endCapture()
        plan_strings = [plan.toString() for plan in captured_plans]
        assert not any("gpu_checksum_expression" in s for s in plan_strings), \
            "the GPU ChecksumExpression ran although its rule is disabled"
        # The negative check of the GPU tests looks for this CPU Filter, so it must be found
        # here, or that check would pass on any plan.
        assert _cpu_checksum_filter_lines(plan_strings), \
            "no CPU Filter with ChecksumExpression in the GPU plans:\n" + "\n".join(plan_strings)

    delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory,
                         use_cdf=False, enable_deletion_vectors=False,
                         src_table_func=src_table_func, dest_table_func=dest_table_func,
                         merge_sql=merge_sql, check_func=checker)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Issue-specific schema evolution coverage for Databricks 17.3+")
def test_delta_merge_schema_evolution_db173_smoke(spark_tmp_path, spark_tmp_table_factory):
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()

    def src_table_func(spark):
        return spark.createDataFrame([
            (1, "updated", "new-col"),
            (3, "inserted", "brand-new")
        ], ["a", "b", "c"])

    def dest_table_func(spark):
        return spark.createDataFrame([
            (1, "old"),
            (2, "keep")
        ], ["a", "b"])

    def setup_tables(spark):
        setup_delta_dest_tables(
            spark,
            data_path,
            dest_table_func,
            use_cdf=False,
            enable_deletion_vectors=False)
        src_table_func(spark).createOrReplaceTempView(src_table)

    def do_merge(spark, path):
        src_table_func(spark).createOrReplaceTempView(src_table)
        return spark.sql(
            "MERGE WITH SCHEMA EVOLUTION INTO delta.`{path}` AS dest USING {src_table} AS src "
            "ON dest.a == src.a "
            "WHEN MATCHED THEN UPDATE SET * "
            "WHEN NOT MATCHED THEN INSERT *".format(
                path=path,
                src_table=src_table)).collect()

    def read_func(spark, path):
        return read_delta_path(spark, path).select("a", "b", "c").sort("a")

    with_cpu_session(setup_tables)
    assert_gpu_and_cpu_writes_are_equal_collect(do_merge, read_func, data_path,
                                                conf=delta_merge_enabled_conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="NOT MATCHED BY SOURCE is supported on the GPU with Databricks 17.3+")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_not_matched_by_source_schema_evolution_db173(spark_tmp_path, spark_tmp_table_factory, use_cdf):
    # Schema evolution adds a source column to the target. Target-only rows go through the
    # NOT MATCHED BY SOURCE clause and get NULL in the new column, like the copied rows do.
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()

    def src_table_func(spark):
        return spark.createDataFrame([(1, "updated", "new-col"), (3, "inserted", "brand-new")],
                                     "a INT, b STRING, c STRING")

    def dest_table_func(spark):
        return spark.createDataFrame([(1, "old"), (2, "keep"), (4, "stale")], "a INT, b STRING")

    def setup_tables(spark):
        setup_delta_dest_tables(spark, data_path, dest_table_func,
                                use_cdf=use_cdf, enable_deletion_vectors=False)
        src_table_func(spark).createOrReplaceTempView(src_table)

    def do_merge(spark, path):
        src_table_func(spark).createOrReplaceTempView(src_table)
        return spark.sql(
            "MERGE WITH SCHEMA EVOLUTION INTO delta.`{path}` AS dest USING {src_table} AS src "
            "ON dest.a = src.a "
            "WHEN MATCHED THEN UPDATE SET * "
            "WHEN NOT MATCHED THEN INSERT * "
            "WHEN NOT MATCHED BY SOURCE AND dest.a > 2 THEN UPDATE SET dest.b = concat(dest.b, '-gone')"
            .format(path=path, src_table=src_table)).collect()

    with_cpu_session(setup_tables)
    _assert_gpu_merge_processor(do_merge, data_path, delta_merge_no_cpu_bridge_conf)
    expected = [(1, "updated", "new-col"), (2, "keep", None), (3, "inserted", "brand-new"),
                (4, "stale-gone", None)]
    for run in ["CPU", "GPU"]:
        actual = with_cpu_session(
            lambda spark: sorted(tuple(row) for row in
                                 read_delta_path(spark, data_path + "/" + run)
                                 .select("a", "b", "c").collect()),
            conf=delta_merge_enabled_conf)
        assert expected == actual, f"{run}: expected {expected}, got {actual}"
    if use_cdf:
        _assert_cdf_rows_equal(data_path)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Schema evolution MERGE processor typing is checked on Databricks 17.3+")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_partial_update_schema_evolution_db173(spark_tmp_path, spark_tmp_table_factory,
                                                           use_cdf):
    # The INSERT clause adds a source column to the target. The UPDATE clauses set only an
    # existing column, so the new column in their output has to be typed like the one in the
    # insert output for the GPU processor to concatenate them.
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()

    def src_table_func(spark):
        return spark.createDataFrame([(1, "updated", "new-col"), (3, "inserted", "brand-new")],
                                     "a INT, b STRING, c STRING")

    def dest_table_func(spark):
        return spark.createDataFrame([(1, "old"), (2, "keep"), (4, "stale")], "a INT, b STRING")

    def setup_tables(spark):
        setup_delta_dest_tables(spark, data_path, dest_table_func,
                                use_cdf=use_cdf, enable_deletion_vectors=False)
        src_table_func(spark).createOrReplaceTempView(src_table)

    def do_merge(spark, path):
        src_table_func(spark).createOrReplaceTempView(src_table)
        return spark.sql(
            "MERGE WITH SCHEMA EVOLUTION INTO delta.`{path}` AS dest USING {src_table} AS src "
            "ON dest.a = src.a "
            "WHEN MATCHED THEN UPDATE SET dest.b = concat(src.b, '-matched') "
            "WHEN NOT MATCHED THEN INSERT * "
            .format(path=path, src_table=src_table)).collect()

    with_cpu_session(setup_tables)
    _assert_gpu_merge_processor(do_merge, data_path, delta_merge_no_cpu_bridge_conf)
    expected = [(1, "updated-matched", None), (2, "keep", None), (3, "inserted", "brand-new"),
                (4, "stale", None)]
    for run in ["CPU", "GPU"]:
        actual = with_cpu_session(
            lambda spark: sorted(tuple(row) for row in
                                 read_delta_path(spark, data_path + "/" + run)
                                 .select("a", "b", "c").collect()),
            conf=delta_merge_enabled_conf)
        assert expected == actual, f"{run}: expected {expected}, got {actual}"
    if use_cdf:
        _assert_cdf_rows_equal(data_path)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Schema evolution MERGE processor typing is checked on Databricks 17.3+")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_partial_struct_update_schema_evolution_db173(spark_tmp_path,
                                                                  spark_tmp_table_factory,
                                                                  use_cdf):
    # The INSERT clause adds the nested field s.y to the target. The UPDATE clause sets only
    # s.x, so the new nested field in its output has to be typed like the one in the insert
    # output for the GPU processor to concatenate them.
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()

    def src_table_func(spark):
        return spark.createDataFrame([(1, (10, "y1")), (3, (30, "y3"))],
                                     "a INT, s STRUCT<x: INT, y: STRING>")

    def dest_table_func(spark):
        return spark.createDataFrame([(1, (1,)), (2, (2,)), (4, (4,))], "a INT, s STRUCT<x: INT>")

    def setup_tables(spark):
        setup_delta_dest_tables(spark, data_path, dest_table_func,
                                use_cdf=use_cdf, enable_deletion_vectors=False)
        src_table_func(spark).createOrReplaceTempView(src_table)

    def do_merge(spark, path):
        src_table_func(spark).createOrReplaceTempView(src_table)
        return spark.sql(
            "MERGE WITH SCHEMA EVOLUTION INTO delta.`{path}` AS dest USING {src_table} AS src "
            "ON dest.a = src.a "
            "WHEN MATCHED THEN UPDATE SET dest.s.x = src.s.x "
            "WHEN NOT MATCHED THEN INSERT * "
            .format(path=path, src_table=src_table)).collect()

    with_cpu_session(setup_tables)
    _assert_gpu_merge_processor(do_merge, data_path, delta_merge_no_cpu_bridge_conf)
    expected = [(1, 10, None), (2, 2, None), (3, 30, "y3"), (4, 4, None)]
    for run in ["CPU", "GPU"]:
        actual = with_cpu_session(
            lambda spark: sorted(tuple(row) for row in
                                 read_delta_path(spark, data_path + "/" + run)
                                 .select("a", "s.x", "s.y").collect()),
            conf=delta_merge_enabled_conf)
        assert expected == actual, f"{run}: expected {expected}, got {actual}"
    if use_cdf:
        _assert_cdf_rows_equal(data_path, columns=("a", "s.x", "s.y"))


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Schema evolution MERGE processor typing is checked on Databricks 17.3+")
@pytest.mark.parametrize("use_cdf", [False, True], ids=idfn)
def test_delta_merge_nondeterministic_struct_update_schema_evolution_db173(spark_tmp_path,
                                                                           spark_tmp_table_factory,
                                                                           use_cdf):
    # Same shape as the partial struct update, but the updated nested value is non-deterministic.
    # That value is evaluated in a projection ahead of the clause output, so the new nested
    # field s.y has to be typed before that evaluation. rand(7) < 2 is always true, which keeps
    # the expected values deterministic.
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()

    def src_table_func(spark):
        return spark.createDataFrame([(1, (10, "y1")), (3, (30, "y3"))],
                                     "a INT, s STRUCT<x: INT, y: STRING>")

    def dest_table_func(spark):
        return spark.createDataFrame([(1, (1,)), (2, (2,)), (4, (4,))], "a INT, s STRUCT<x: INT>")

    def setup_tables(spark):
        setup_delta_dest_tables(spark, data_path, dest_table_func,
                                use_cdf=use_cdf, enable_deletion_vectors=False)
        src_table_func(spark).createOrReplaceTempView(src_table)

    def do_merge(spark, path):
        src_table_func(spark).createOrReplaceTempView(src_table)
        return spark.sql(
            "MERGE WITH SCHEMA EVOLUTION INTO delta.`{path}` AS dest USING {src_table} AS src "
            "ON dest.a = src.a "
            "WHEN MATCHED THEN UPDATE SET dest.s.x = src.s.x + CAST(rand(7) < 2 AS INT) "
            "WHEN NOT MATCHED THEN INSERT * "
            .format(path=path, src_table=src_table)).collect()

    with_cpu_session(setup_tables)
    _assert_gpu_merge_processor(do_merge, data_path, delta_merge_no_cpu_bridge_conf)
    expected = [(1, 11, None), (2, 2, None), (3, 30, "y3"), (4, 4, None)]
    for run in ["CPU", "GPU"]:
        actual = with_cpu_session(
            lambda spark: sorted(tuple(row) for row in
                                 read_delta_path(spark, data_path + "/" + run)
                                 .select("a", "s.x", "s.y").collect()),
            conf=delta_merge_enabled_conf)
        assert expected == actual, f"{run}: expected {expected}, got {actual}"
    if use_cdf:
        _assert_cdf_rows_equal(data_path, columns=("a", "s.x", "s.y"))


@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="DBR 17.3 row tracking regression coverage")
def test_delta_merge_preserves_row_tracking_db173(spark_tmp_path):
    # Every clause type touches a row-tracked target. The row ids of the rows that existed before
    # the merge must survive on both engines, whether the row is updated by a matched clause, by
    # a not-matched-by-source clause, or copied, and the commit version moves only for the
    # updated rows. The inserted row gets a fresh id that the file layout decides, and the
    # join-based GPU merge lays out files differently from the CPU, so the ids are checked per
    # row rather than by comparing the commit logs as the UPDATE and DELETE tests do.
    conf = copy_and_update(delta_merge_enabled_conf, delta_row_tracking_dml_conf)
    data_path = spark_tmp_path + "/DELTA_DATA"
    with_cpu_session(lambda spark: setup_delta_row_tracking_dest_tables(
        spark, data_path, row_tracking_dml_test_df), conf=conf)
    merge_sql = ("MERGE INTO delta.`{path}` t "
                 "USING (SELECT * FROM VALUES (2, 'B', 'y'), (9, 'I', 'y') AS s(a, b, c)) s "
                 "ON t.a = s.a "
                 "WHEN MATCHED THEN UPDATE SET t.c = s.c "
                 "WHEN NOT MATCHED THEN INSERT * "
                 "WHEN NOT MATCHED BY SOURCE AND t.a = 4 THEN UPDATE SET t.c = 'z'")

    def tracked_rows(spark, path):
        rows = spark.sql("SELECT a, b, c, _metadata.row_id AS row_id, "
                         "_metadata.row_commit_version AS row_commit_version "
                         "FROM delta.`{}`".format(path)).collect()
        return {r["a"]: (r["b"], r["c"], r["row_id"], r["row_commit_version"]) for r in rows}

    data = {}
    for run in ["CPU", "GPU"]:
        path = data_path + "/" + run
        before = with_cpu_session(lambda spark: tracked_rows(spark, path), conf=conf)
        do_merge = lambda spark: spark.sql(merge_sql.format(path=path)).collect()
        if run == "GPU":
            assert_rapids_delta_write(do_merge, conf=conf)
        else:
            with_cpu_session(do_merge, conf=conf)
        after = with_cpu_session(lambda spark: tracked_rows(spark, path), conf=conf)
        assert sorted(after.keys()) == [1, 2, 3, 4, 9], "{}: {}".format(run, after)
        for a in [1, 2, 3, 4]:
            assert after[a][2] == before[a][2], \
                "{}: row id of a={} changed: {} -> {}".format(run, a, before[a], after[a])
        for a in [1, 3]:  # copied unchanged
            assert after[a][3] == before[a][3], \
                "{}: commit version of copied a={} changed: {} -> {}".format(run, a, before[a], after[a])
        for a in [2, 4]:  # updated by the matched and the not-matched-by-source clause
            assert after[a][3] > before[a][3], \
                "{}: commit version of updated a={} did not move: {} -> {}".format(run, a, before[a], after[a])
        assert after[9][2] > max(v[2] for v in before.values()), \
            "{}: inserted row id is not fresh: {}".format(run, after[9])
        data[run] = sorted((a,) + v[:2] for a, v in after.items())
    assert data["CPU"] == data["GPU"], "CPU {} vs GPU {}".format(data["CPU"], data["GPU"])


@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Row-level touched files require Databricks 17.3+")
@pytest.mark.parametrize("schema_evolution", [False, True], ids=idfn)
def test_delta_merge_row_tracking_touches_some_files_db173(spark_tmp_path, schema_evolution):
    """A row-tracked target of four files, a = 1, 2 | 3, 4 | 5, 6 | 7, 8. The MERGE updates a = 2
    and, by its NOT MATCHED BY SOURCE clause, a = 7, and inserts a = 9, so the GPU MERGE rewrites
    only the first and the last file. Every row keeps its row ID, the commit version moves only
    for the updated rows, and the rows of the other files stay in their files. With schema
    evolution the MERGE also adds a column, which the untouched files do not have."""
    conf = copy_and_update(delta_merge_enabled_conf, delta_row_tracking_dml_conf)
    data_path = spark_tmp_path + "/DELTA_DATA"

    def dest_table_func(spark):
        rows = [(a, chr(ord("a") + a - 1), "x") for a in range(1, 9)]
        return spark.createDataFrame(spark.sparkContext.parallelize(rows, 4),
                                     "a INT, b STRING, c STRING")

    with_cpu_session(lambda spark: setup_delta_row_tracking_dest_tables(
        spark, data_path, dest_table_func), conf=conf)
    if schema_evolution:
        merge_sql = ("MERGE WITH SCHEMA EVOLUTION INTO delta.`{path}` t USING (SELECT * FROM "
                     "VALUES (2, 'B', 'y', 'n2'), (9, 'I', 'y', 'n9') AS s(a, b, c, d)) s "
                     "ON t.a = s.a WHEN MATCHED THEN UPDATE SET * ")
        columns = "a, b, c, d"
    else:
        merge_sql = ("MERGE INTO delta.`{path}` t USING (SELECT * FROM "
                     "VALUES (2, 'B', 'y'), (9, 'I', 'y') AS s(a, b, c)) s "
                     "ON t.a = s.a WHEN MATCHED THEN UPDATE SET t.c = s.c ")
        columns = "a, b, c"
    merge_sql += ("WHEN NOT MATCHED THEN INSERT * "
                  "WHEN NOT MATCHED BY SOURCE AND t.a = 7 THEN UPDATE SET t.c = 'z'")

    def tracked_rows(spark, path, columns):
        rows = spark.sql(f"SELECT {columns}, _metadata.row_id AS row_id, "
                         "_metadata.row_commit_version AS row_commit_version, "
                         f"_metadata.file_path AS file_path FROM delta.`{path}`").collect()
        return {row["a"]: row for row in rows}

    data = {}
    for run in ["CPU", "GPU"]:
        path = data_path + "/" + run
        # Before the MERGE, the table has no column `d` yet.
        before = with_cpu_session(
            lambda spark, path=path: tracked_rows(spark, path, "a, b, c"), conf=conf)
        assert len({row["file_path"] for row in before.values()}) == 4, before
        do_merge = lambda spark, path=path: spark.sql(merge_sql.format(path=path)).collect()
        if run == "GPU":
            assert_rapids_delta_write(do_merge, conf=conf, expected_command="GpuMergeIntoCommand")
        else:
            with_cpu_session(do_merge, conf=conf)
        after = with_cpu_session(
            lambda spark, path=path: tracked_rows(spark, path, columns), conf=conf)
        assert sorted(after) == list(range(1, 10)), f"{run}: {after}"
        for a in range(1, 9):
            assert after[a]["row_id"] == before[a]["row_id"], \
                f"{run}: row id of a={a} changed: {before[a]} -> {after[a]}"
            if a in (2, 7):
                assert after[a]["row_commit_version"] > before[a]["row_commit_version"], \
                    f"{run}: commit version of updated a={a} did not move: {after[a]}"
            else:
                assert after[a]["row_commit_version"] == before[a]["row_commit_version"], \
                    f"{run}: commit version of a={a} changed: {before[a]} -> {after[a]}"
        assert after[9]["row_id"] > max(row["row_id"] for row in before.values()), \
            f"{run}: inserted row id is not fresh: {after[9]}"
        if run == "GPU":
            # The GPU MERGE leaves the files without a changed row in place.
            for a in range(3, 7):
                assert after[a]["file_path"] == before[a]["file_path"], \
                    f"a={a} moved from {before[a]['file_path']} to {after[a]['file_path']}"
        data[run] = sorted(tuple(row)[:len(columns.split(", "))] for row in after.values())
    assert data["CPU"] == data["GPU"], f"CPU {data['CPU']} vs GPU {data['GPU']}"


@allow_non_gpu("ColumnarToRowExec", delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
def test_delta_merge_persistent_dv_row_tracking_fallback(spark_tmp_path):
    """MERGE with persistent DVs on a row-tracked table is not accelerated, like UPDATE."""
    conf = copy_and_update(delta_merge_enabled_conf, delta_row_tracking_dml_conf, {
        "spark.databricks.delta.merge.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true"})
    data_path = spark_tmp_path + "/DELTA_DATA"
    with_cpu_session(lambda spark: setup_delta_row_tracking_dest_tables(
        spark, data_path, row_tracking_dml_test_df, enable_deletion_vectors=True), conf=conf)

    def merge(spark, path):
        spark.sql(
            f"MERGE INTO delta.`{path}` t "
            "USING (SELECT * FROM VALUES (2, 'B', 'y'), (9, 'I', 'y') AS s(a, b, c)) s "
            "ON t.a = s.a "
            "WHEN MATCHED THEN UPDATE SET t.c = s.c "
            "WHEN NOT MATCHED THEN INSERT *").collect()

    assert_gpu_fallback_write(
        merge, read_delta_path, data_path, delta_write_fallback_check, conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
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
    " WHEN NOT MATCHED AND s.b > 'f' AND s.b < 'z' THEN INSERT (b) VALUES ('not here')",
    # Conditions that fold to a FALSE or a NULL literal send every row on to the next clause.
    "MERGE INTO {dest_table} d USING {src_table} s ON d.a == s.a" \
    " WHEN MATCHED AND 1 = 0 THEN DELETE" \
    " WHEN MATCHED AND CAST(NULL AS BOOLEAN) THEN DELETE" \
    " WHEN MATCHED AND s.b > 'q' THEN UPDATE SET d.b = s.b" \
    " WHEN NOT MATCHED AND 1 = 0 THEN INSERT (b) VALUES ('not here')" \
    " WHEN NOT MATCHED THEN INSERT *"], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("enable_deletion_vector", merge_deletion_vector_values(), ids=idfn)
def test_delta_merge_upsert_with_condition(spark_tmp_path, spark_tmp_table_factory, use_cdf, merge_sql, num_slices,
                                           enable_deletion_vector):
    do_test_delta_merge_upsert_with_condition(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vector,
                                              merge_sql, num_slices, num_slices == 1, delta_merge_enabled_conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("enable_deletion_vector", merge_deletion_vector_values(), ids=idfn)
def test_delta_merge_upsert_with_unmatchable_match_condition(spark_tmp_path, spark_tmp_table_factory, use_cdf,
                                                             num_slices, enable_deletion_vector):
    do_test_delta_merge_upsert_with_unmatchable_match_condition(spark_tmp_path,
                                                                spark_tmp_table_factory, use_cdf, enable_deletion_vector,
                                                                num_slices, num_slices == 1,
                                                                delta_merge_enabled_conf,
                                                                expect_write=False)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("enable_deletion_vector", merge_deletion_vector_values(), ids=idfn)
def test_delta_merge_update_with_aggregation(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vector):
    do_test_delta_merge_update_with_aggregation(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vector,
                                                delta_merge_enabled_conf)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.xfail(not is_databricks_runtime() and is_before_spark_353(), reason="https://github.com/NVIDIA/spark-rapids/issues/7573")
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("num_slices", num_slices_to_test, ids=idfn)
@pytest.mark.parametrize("enable_deletion_vector", merge_deletion_vector_values(), ids=idfn)
def test_delta_merge_dataframe_api(spark_tmp_path, use_cdf, num_slices, enable_deletion_vector):
    from delta.tables import DeltaTable
    data_path = spark_tmp_path + "/DELTA_DATA"
    dest_table_func = lambda spark: two_col_df(spark, SetValuesGen(IntegerType(), [None] + list(range(100))), string_gen, seed=1, num_slices=num_slices)
    with_cpu_session(lambda spark: setup_delta_dest_tables(spark, data_path, dest_table_func, use_cdf, enable_deletion_vector))
    def do_merge(spark, path):
        # Need to eliminate duplicate keys in the source table otherwise update semantics are ambiguous
        src_df = two_col_df(spark, int_gen, string_gen, num_slices=num_slices).groupBy("a").agg(f.max("b").alias("b"))
        dest_table = DeltaTable.forPath(spark, path)
        dest_table.alias("dest").merge(src_df.alias("src"), "dest.a == src.a") \
            .whenMatchedUpdateAll() \
            .whenNotMatchedInsertAll() \
            .execute()
    read_func = read_delta_path_with_cdf if use_cdf else read_delta_path
    expected_command = ("GpuMergeIntoCommand"
                        if is_oss_delta_lake_40_to_43() and enable_deletion_vector else None)
    assert_gpu_and_cpu_writes_are_equal_collect(
        do_merge, read_func, data_path, conf=delta_merge_enabled_conf,
        expected_command=expected_command)
    # Non-deterministic input for each task means we can only reliably compare record counts when using only one task
    if num_slices == 1:
        with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


# MERGE adds input_file_name() itself. The internal conf lowers the string cap so the scan has to
# slice the one big file batch, which would otherwise need over 2 GiB of string data.
@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_353(),
                    reason="MERGE does not run on the GPU for OSS Delta before Spark 3.5.3, "
                           "https://github.com/NVIDIA/spark-rapids/issues/7573")
def test_delta_merge_input_file_name_sliced_large_batch(spark_tmp_path):
    from delta.tables import DeltaTable
    num_rows = 200000
    data_path = spark_tmp_path + "/DELTA_DATA"
    dest_table_func = lambda spark: spark.range(num_rows).selectExpr(
        "cast(id as int) as a", "cast(id as string) as b").coalesce(1)
    with_cpu_session(lambda spark: setup_delta_dest_tables(spark, data_path, dest_table_func, False, False))
    def do_merge(spark, path):
        src_df = spark.range(0, num_rows + 100, 1000).selectExpr(
            "cast(id as int) as a", "'merged' as b")
        DeltaTable.forPath(spark, path).alias("dest").merge(src_df.alias("src"), "dest.a == src.a") \
            .whenMatchedUpdateAll() \
            .whenNotMatchedInsertAll() \
            .execute()
    conf = copy_and_update(delta_merge_enabled_conf, {
        "spark.rapids.sql.test.inputFileName.maxStringBytes": str((1 << 20) + 6000000)})
    assert_gpu_and_cpu_writes_are_equal_collect(do_merge, read_delta_path, data_path, conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(is_databricks_runtime() or is_before_spark_353(),
                    reason="OSS persistent-DV MERGE requires Delta 3.3+")
@pytest.mark.parametrize("enable_deletion_vectors", [False, True], ids=idfn)
def test_delta_merge_counts_all_on_matches_for_duplicate_detection(
        spark_tmp_path, spark_tmp_table_factory, enable_deletion_vectors):
    _assert_counts_all_on_matches(spark_tmp_path, spark_tmp_table_factory,
                                  enable_deletion_vectors, delta_merge_enabled_conf)


def _assert_counts_all_on_matches(spark_tmp_path, spark_tmp_table_factory,
                                  enable_deletion_vectors, conf, gpu_plans=None):
    """Target row 1 matches two source rows, of which only the first satisfies the WHEN MATCHED
    condition. The CPU and the GPU MERGE both count both pairs and reject the MERGE. The GPU's
    plans also go to `gpu_plans`, if given."""
    src_table = spark_tmp_table_factory.get()

    def do_merge(spark):
        gpu_enabled = str(spark.conf.get("spark.rapids.sql.enabled", "false")).lower() == "true"
        target_path = spark_tmp_path + ("/GPU" if gpu_enabled else "/CPU")
        spark.createDataFrame([(1, 10)], "k INT, v INT").write.format("delta") \
            .option("delta.enableDeletionVectors", str(enable_deletion_vectors).lower()) \
            .mode("overwrite").save(target_path)
        spark.createDataFrame([(1, 20, True), (1, 30, False)],
                              "k INT, v INT, apply BOOLEAN") \
            .createOrReplaceTempView(src_table)
        sql = (f"MERGE INTO delta.`{target_path}` AS target USING {src_table} AS source "
               "ON target.k = source.k "
               "WHEN MATCHED AND source.apply THEN UPDATE SET target.v = source.v")
        if gpu_enabled and gpu_plans is not None:
            return run_capturing_plans(lambda: spark.sql(sql).collect(), gpu_plans)
        return spark.sql(sql).collect()

    assert_gpu_and_cpu_error(
        do_merge,
        conf=conf,
        error_message="DELTA_MULTIPLE_SOURCE_ROW_MATCHING_TARGET_ROW_IN_MERGE")


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_databricks_runtime() or is_before_spark_353(),
                    reason="OSS persistent-DV MERGE requires Delta 3.3+")
def test_delta_merge_dv_internal_file_path_name_collisions(
        spark_tmp_path, spark_tmp_table_factory):
    helper_name = "__delta_internal_gpu_file_path"

    def src_table_func(spark):
        return spark.createDataFrame([(1, "source", 20)],
                                     f"k INT, `{helper_name}` STRING, v INT")

    def dest_table_func(spark):
        return spark.createDataFrame([(1, "target", 10)],
                                     f"k INT, `{helper_name}` STRING, v INT")

    merge_sql = f"MERGE INTO {{dest_table}} AS target USING {{src_table}} AS source " \
                "ON target.k = source.k WHEN MATCHED THEN UPDATE SET " \
                f"target.v = source.v, target.`{helper_name}` = source.`{helper_name}`"
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=True,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=True, conf=delta_merge_enabled_conf)


@allow_non_gpu("ExecutedCommandExec,BroadcastHashJoinExec,ColumnarToRowExec,"
               "BroadcastExchangeExec,DataWritingCommandExec",
               delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@allow_non_gpu_delta_write_if(
    True, reason="the persistent-DV name collision falls back by design")
@pytest.mark.skipif(
    not (is_databricks173_or_later() or
         (not is_databricks_runtime() and not is_before_spark_353())),
    reason="Persistent-DV DML requires DBR 17.3+ or OSS Delta 3.3+")
@pytest.mark.parametrize("command", ["DELETE", "UPDATE", "MERGE"])
@pytest.mark.parametrize("use_persistent_dv", [True, False], ids=idfn)
def test_delta_dml_dv_internal_row_index_column_handling(
        spark_tmp_path, spark_tmp_table_factory, command, use_persistent_dv):
    data_path = spark_tmp_path + "/DELTA_DATA"
    source_table = spark_tmp_table_factory.get()
    persistent_dv_confs = {
        "DELETE": "spark.databricks.delta.delete.deletionVectors.persistent",
        "UPDATE": "spark.databricks.delta.update.deletionVectors.persistent",
        "MERGE": "spark.databricks.delta.merge.deletionVectors.persistent"
    }
    conf = copy_and_update(delta_writes_enabled_conf, {
        "spark.rapids.sql.command.DeleteCommand": "true",
        "spark.rapids.sql.command.DeleteCommandEdge": "true",
        "spark.rapids.sql.command.UpdateCommand": "true",
        "spark.rapids.sql.command.UpdateCommandEdge": "true",
        "spark.rapids.sql.command.MergeIntoCommand": "true",
        "spark.rapids.sql.command.MergeIntoCommandEdge": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        persistent_dv_confs[command]: str(use_persistent_dv).lower()})

    def dest_table_func(spark):
        return spark.createDataFrame(
            [(101, 1, 10), (202, 2, 20)],
            "`__DELTA_INTERNAL_ROW_INDEX` LONG, k INT, v INT")

    def setup_tables(spark):
        setup_delta_dest_tables(
            spark, data_path, dest_table_func, use_cdf=False,
            enable_deletion_vectors=True)

    def write_func(spark, path):
        if command == "DELETE":
            return spark.sql(f"DELETE FROM delta.`{path}` WHERE k = 1").collect()
        elif command == "UPDATE":
            return spark.sql(f"UPDATE delta.`{path}` SET v = 100 WHERE k = 1").collect()
        else:
            spark.createDataFrame([(1, 100)], "k INT, v INT") \
                .createOrReplaceTempView(source_table)
            return spark.sql(
                f"MERGE INTO delta.`{path}` AS t USING {source_table} AS s ON t.k = s.k "
                "WHEN MATCHED THEN UPDATE SET t.v = s.v").collect()

    with_cpu_session(setup_tables)
    if use_persistent_dv:
        assert_gpu_fallback_write(
            write_func, read_delta_path, data_path, "ExecutedCommandExec", conf=conf)
    else:
        cpu_result = with_cpu_session(
            lambda spark: write_func(spark, data_path + "/CPU"), conf=conf)
        expected_commands = {
            "DELETE": "GpuDeleteCommand",
            "UPDATE": "GpuUpdateCommand",
            "MERGE": "GpuMergeIntoCommand"
        }
        gpu_result = assert_rapids_delta_write(
            lambda spark: write_func(spark, data_path + "/GPU"), conf=conf,
            expected_command=expected_commands[command])
        assert_equal(cpu_result, gpu_result)
        cpu_data = with_cpu_session(
            lambda spark: read_delta_path(spark, data_path + "/CPU").collect(), conf=conf)
        gpu_data = with_cpu_session(
            lambda spark: read_delta_path(spark, data_path + "/GPU").collect(), conf=conf)
        assert_equal_with_local_sort(cpu_data, gpu_data)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_databricks_runtime() or is_before_spark_353(),
                    reason="OSS persistent-DV reads require Delta 3.3+")
@pytest.mark.parametrize("dv_predicate_pushdown,use_chunked_reader", [
    (True, False),
    (True, True),
    pytest.param(False, False, marks=inject_oom)
], ids=idfn)
def test_delta_dv_read_user_internal_row_index_column(
        spark_tmp_path, dv_predicate_pushdown, use_chunked_reader):
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(delta_writes_enabled_conf, {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled":
            str(dv_predicate_pushdown).lower(),
        "spark.rapids.sql.reader.chunked": str(use_chunked_reader).lower()})

    def setup_table(spark):
        spark.createDataFrame(
            [(101, 1), (202, 2), (303, 3)],
            "`__delta_internal_row_index` LONG, k INT").coalesce(1) \
            .write.format("delta") \
            .option("delta.enableDeletionVectors", "true") \
            .mode("overwrite").save(data_path)
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE k = 2").collect()
        dv_count = spark.read.json(data_path + "/_delta_log/*.json") \
            .where("add.deletionVector IS NOT NULL").count()
        assert dv_count > 0, "Expected DELETE to create a deletion vector"

    with_cpu_session(setup_table, conf=conf)

    def read_table(spark):
        return spark.read.format("delta").load(data_path) \
            .select("__delta_internal_row_index", "k")

    cpu_rows = with_cpu_session(
        lambda spark: read_table(spark).orderBy("k").collect(), conf=conf)
    assert [(row[0], row[1]) for row in cpu_rows] == [(101, 1), (303, 3)]
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        read_table,
        exist_classes="GpuFileSourceScanExec",
        conf=conf,
        require_non_empty=True)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="The native row-index name is specific to DBR 17.3+")
def test_delta_dv_read_user_native_row_index_name(spark_tmp_path):
    path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(delta_writes_enabled_conf, {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true"})

    def setup(spark):
        spark.createDataFrame(
            [(101, 1), (202, 2), (303, 3)],
            "`_tmp_metadata_row_index` LONG, k INT").coalesce(1) \
            .write.format("delta").option("delta.enableDeletionVectors", "true").save(path)
        spark.sql(f"DELETE FROM delta.`{path}` WHERE k = 2").collect()
        assert spark.read.json(path + "/_delta_log/*.json") \
            .where("add.deletionVector IS NOT NULL").count() > 0

    with_cpu_session(setup, conf=conf)

    def read_table(spark):
        return spark.read.format("delta").load(path).select("_tmp_metadata_row_index", "k")

    # DBR's CPU Delta scan uses this name for its synthetic row index, so compare the
    # GPU scan with the known surviving rows from the fixture instead.
    expected = [(101, 1), (303, 3)]

    def read_gpu(spark):
        df = read_table(spark).orderBy("k")
        rows = df.collect()
        spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback.assertContains(
            df._jdf, "GpuFileSourceScanExec")
        return rows

    actual = with_gpu_session(read_gpu, conf=conf)
    assert [(row[0], row[1]) for row in actual] == expected


@allow_non_gpu_conditional(
    is_oss_delta_lake_40_to_43(),
    "BroadcastHashJoinExec", "BroadcastExchangeExec")
@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(
    not (is_databricks173_or_later() or
         (not is_databricks_runtime() and not is_before_spark_353())),
    reason="Persistent-DV MERGE requires DBR 17.3+ or OSS Delta 3.3+")
def test_delta_merge_dv_many_touched_files(spark_tmp_path, spark_tmp_table_factory):
    def src_table_func(spark):
        return spark.range(0, 640, 10).selectExpr("CAST(id AS INT) AS k", "CAST(-1 AS INT) AS v")

    def dest_table_func(spark):
        return spark.range(640).selectExpr("CAST(id AS INT) AS k", "CAST(id AS INT) AS v") \
            .repartition(64, "k")

    merge_sql = "MERGE INTO {dest_table} AS target USING {src_table} AS source " \
                "ON target.k = source.k WHEN MATCHED THEN UPDATE SET target.v = source.v"
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=True,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=False,
        conf=copy_and_update(delta_merge_enabled_conf, {
            "spark.databricks.delta.merge.deletionVectors.persistent": "true",
            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
            "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true"}))


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(
    not (is_databricks173_or_later() or
         (not is_databricks_runtime() and is_oss_delta_lake_41_to_43())),
    reason="NOT MATCHED BY SOURCE with persistent DVs requires DBR 17.3+ or OSS Delta 4.1+")
def test_delta_merge_not_matched_by_source_with_dv(spark_tmp_path, spark_tmp_table_factory):
    def src_table_func(spark):
        return spark.createDataFrame([(1, 100)], "k INT, v INT")

    def dest_table_func(spark):
        return spark.createDataFrame([(1, 10), (2, 20)], "k INT, v INT")

    merge_sql = "MERGE INTO {dest_table} AS target USING {src_table} AS source " \
                "ON target.k = source.k " \
                "WHEN MATCHED THEN UPDATE SET target.v = source.v " \
                "WHEN NOT MATCHED BY SOURCE THEN DELETE"
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=True,
        src_table_func=src_table_func, dest_table_func=dest_table_func,
        merge_sql=merge_sql, compare_logs=not is_databricks_runtime(),
        conf=copy_and_update(delta_merge_enabled_conf, {
            "spark.databricks.delta.merge.deletionVectors.persistent": "true",
            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
            "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true"}))


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires DBR 17.3+")
@pytest.mark.parametrize("source_rows,expected_rows", [
    # The NULL-key target rows have no match. The NOT MATCHED BY SOURCE condition is NULL for the
    # first, which keeps it, and true for the second, which it deletes.
    pytest.param([(1, 100)], [(1, 100), (3, 50), (None, 10)], id="key_source_row"),
    # A source row whose columns are all NULL matches both NULL-key target rows under <=>, which
    # it updates, so only target rows 2 and 3 are left without a match, and the clause deletes
    # row 2. Discovery must tell these pairs from the target-only rows by its marker column, not
    # by the source columns.
    pytest.param([(1, 100), (None, None)], [(1, 100), (3, 50), (None, None), (None, None)],
                 id="all_null_source_row"),
])
def test_delta_merge_dv_null_safe_unmatched_target(spark_tmp_path, spark_tmp_table_factory,
                                                   source_rows, expected_rows):
    merge_sql = "MERGE INTO {dest_table} AS target USING {src_table} AS source " \
                "ON target.k <=> source.k " \
                "WHEN MATCHED THEN UPDATE SET target.v = source.v " \
                "WHEN NOT MATCHED BY SOURCE AND (target.k = 2 OR target.v = 40) THEN DELETE"
    conf = copy_and_update(delta_merge_enabled_conf, {
        "spark.databricks.delta.merge.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        _DISCOVERY_DV_CONF: "true"})
    captured_plans = []
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory,
        use_cdf=False, enable_deletion_vectors=True,
        src_table_func=lambda spark: spark.createDataFrame(source_rows, "k INT, v INT"),
        # Row 3 takes no action in either case, so the one target file keeps a row and the MERGE
        # gives it a DV rather than removing it.
        dest_table_func=lambda spark: spark.createDataFrame(
            [(None, 10), (1, 20), (2, 30), (None, 40), (3, 50)], "k INT, v INT").coalesce(1),
        merge_sql=merge_sql, compare_logs=False, conf=conf,
        assert_func=_assert_merge_capturing_plans(captured_plans))
    # Discovery's right outer join built the DV.
    assert _has_discovery_file_ids(captured_plans)
    assert not _joins_again(captured_plans)
    rows = with_cpu_session(lambda spark: sorted(
        (tuple(row) for row in read_delta_path(spark, spark_tmp_path + "/DELTA_DATA/GPU")
         .collect()), key=str), conf=conf)
    assert rows == expected_rows, rows

    def gpu_dv_count(spark):
        path = spark_tmp_path + "/DELTA_DATA/GPU"
        row = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
            .where("operation = 'MERGE'").orderBy("version", ascending=False).first()
        return int(row["operationMetrics"].get("numTargetDeletionVectorsAdded", 0))

    assert with_cpu_session(gpu_dv_count, conf=delta_merge_enabled_conf) > 0


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires DBR 17.3+")
def test_delta_merge_dv_null_safe_unmatched_source_ansi(
        spark_tmp_path, spark_tmp_table_factory):
    # The source-only NULL key must take the INSERT branch. Rechecking the null-safe ON condition
    # against its null-filled target would otherwise evaluate the matched clause's 1 / 0.
    merge_sql = "MERGE INTO {dest_table} AS target USING {src_table} AS source " \
                "ON target.k <=> source.k " \
                "WHEN MATCHED AND 1 / source.v > 0 THEN UPDATE SET target.v = source.v " \
                "WHEN NOT MATCHED THEN INSERT (k, v) VALUES (source.k, source.v) " \
                "WHEN NOT MATCHED BY SOURCE AND target.k = 99 THEN DELETE"
    conf = copy_and_update(delta_merge_enabled_conf, {
        "spark.sql.ansi.enabled": "true",
        "spark.databricks.delta.merge.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true"})
    path = spark_tmp_path + "/DELTA_DATA/GPU"
    with_cpu_session(lambda spark: setup_delta_dest_table(
        spark, path,
        lambda session: session.createDataFrame(
            [(1, 10), (2, 20)], "k INT, v INT").coalesce(1),
        use_cdf=False, enable_deletion_vectors=True), conf=conf)

    def merge(spark):
        source_table = spark_tmp_table_factory.get()
        spark.createDataFrame([(1, 1), (None, 0)], "k INT, v INT") \
            .createOrReplaceTempView(source_table)
        return spark.sql(merge_sql.format(
            dest_table=f"delta.`{path}`", src_table=source_table)).collect()

    assert_rapids_delta_write(merge, conf=conf, expected_command="GpuMergeIntoCommand")

    def gpu_result(spark):
        rows = [(row["k"], row["v"]) for row in read_delta_path(spark, path).collect()]
        history = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
            .where("operation = 'MERGE'").orderBy("version", ascending=False).first()
        return rows, int(history["operationMetrics"].get(
            "numTargetDeletionVectorsAdded", 0))

    rows, dv_count = with_cpu_session(gpu_result, conf=conf)
    assert sorted(rows, key=lambda row: (row[0] is None, row[0] or 0)) == [
        (1, 1), (2, 20), (None, 0)]
    assert dv_count > 0


@allow_non_gpu("EmptyRelationExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires Databricks 17.3+")
@pytest.mark.parametrize("persistent_dv", [False, True], ids=idfn)
def test_delta_merge_no_touched_files_skips_write_db173(
        spark_tmp_path, spark_tmp_table_factory, persistent_dv):
    """A MERGE without insert clauses whose source matches no target row has nothing to write.
    It must skip the write, whose second source scan can count fewer rows than the first once
    AQE drops the join with no touched files, and the check that compares the two scans, which
    failIfSourceChanged turns into an error."""
    conf = copy_and_update(_persistent_dv_merge_conf, {
        "spark.databricks.delta.merge.deletionVectors.persistent": str(persistent_dv).lower(),
        "spark.databricks.delta.merge.failIfSourceChanged": "true",
        "spark.sql.adaptive.enabled": "true",
        # With persistent DVs, discovery does not build them, so the MERGE would otherwise join
        # again; without touched files writeDVs returns before any join.
        _DISCOVERY_DV_CONF: "false"})
    captured_plans = []

    def assert_func(do_merge, data_path, conf, expect_write=True):
        cpu_result = with_cpu_session(lambda spark: do_merge(spark, data_path + "/CPU"), conf=conf)
        # Only the join that finds the touched files runs: there is no Delta write to require.
        gpu_result = assert_rapids_delta_write(
            lambda spark: do_merge(spark, data_path + "/GPU"), conf=conf,
            required_gpu_classes=[], expected_command="GpuMergeIntoCommand",
            captured_plans_out=captured_plans)
        assert_equal(cpu_result, gpu_result)

    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory, use_cdf=False,
        enable_deletion_vectors=persistent_dv,
        src_table_func=lambda spark: spark.range(1000, 1100).selectExpr(
            "CAST(id AS INT) AS k", "CAST(id AS INT) AS v"),
        dest_table_func=lambda spark: spark.range(0, 100, 1, 4).selectExpr(
            "CAST(id AS INT) AS k", "CAST(id AS INT) AS v"),
        merge_sql="MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
                  "WHEN MATCHED THEN UPDATE SET t.v = s.v",
        compare_logs=False, conf=conf, assert_func=assert_func)
    assert not any(node.getClass().getSimpleName() == "GpuRapidsProcessDeltaMergeJoinExec"
                   for plan in captured_plans
                   for node in collect_plan_nodes(plan, include_wrapped=True)), \
        "The MERGE planned its write without touched files"


@allow_non_gpu("BroadcastHashJoinExec", "BroadcastExchangeExec",
               *delta_meta_allow)
@delta_lake
@pytest.mark.skipif(is_databricks_runtime() or not is_oss_delta_lake_42_or_43(),
                    reason="Exercise the shared DV implementation with Delta 4.2 and 4.3")
@pytest.mark.parametrize("command", ["DELETE", "UPDATE", "MERGE"])
@pytest.mark.parametrize("use_metadata_row_index", [True, False], ids=idfn)
@pytest.mark.parametrize("existing_dv", [True, False], ids=idfn)
def test_delta_dv_dml_operation_logging(
        spark_tmp_path, command, use_metadata_row_index, existing_dv):
    """Check DML logging and physical row positions with fresh or existing DVs.

    command selects DELETE, UPDATE, or MERGE. use_metadata_row_index exercises both
    Delta row-index settings; the GPU helper supplies explicit physical indexes in either
    case. existing_dv seeds a CPU DELETE so subsequent DML must preserve an existing DV.
    """
    conf = copy_and_update(delta_merge_enabled_conf, {
        "spark.rapids.sql.command.DeleteCommand": "true",
        "spark.rapids.sql.command.UpdateCommand": "true",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.update.deletionVectors.persistent": "true",
        "spark.databricks.delta.merge.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex":
            str(use_metadata_row_index).lower()})

    def setup_tables(spark):
        for mode in ["CPU", "GPU"]:
            path = spark_tmp_path + "/" + mode
            spark.range(1000).selectExpr("id", "CAST(id AS STRING) AS payload") \
                .repartition(2).write.format("delta") \
                .option("delta.enableDeletionVectors", "true").save(path)
            if existing_dv:
                spark.sql(f"DELETE FROM delta.`{path}` WHERE id % 10 = 1").collect()
                metrics = spark.sql(f"DESCRIBE HISTORY delta.`{path}` LIMIT 1").first() \
                    .operationMetrics
                assert int(metrics["numDeletionVectorsAdded"]) > 0

    with_cpu_session(setup_tables, conf=conf)

    def run_command(spark, path):
        statements = {
            "DELETE": f"DELETE FROM delta.`{path}` WHERE id % 10 = 0",
            "UPDATE": f"UPDATE delta.`{path}` SET payload = 'updated' WHERE id % 10 = 0",
            "MERGE": f"MERGE INTO delta.`{path}` AS t "
                "USING (SELECT id FROM range(1000) WHERE id % 10 = 0) AS s "
                "ON t.id = s.id WHEN MATCHED THEN UPDATE SET t.payload = 'updated'"}
        return spark.sql(statements[command]).collect()

    expected_command = {"DELETE": "GpuDeleteCommand", "UPDATE": "GpuUpdateCommand",
                        "MERGE": "GpuMergeIntoCommand43x" if is_supported_oss_delta_lake_43()
                            else "GpuMergeIntoCommand42x"}[command]
    assert_gpu_and_cpu_writes_are_equal_collect(
        run_command, lambda spark, path: read_delta_path(spark, path).orderBy("id"),
        spark_tmp_path, conf=conf, expected_command=expected_command,
        required_gpu_classes=["GpuFileSourceScanExec"])

    expected = [(i, "updated" if command != "DELETE" and i % 10 == 0 else str(i))
                for i in range(1000)
                if not (existing_dv and i % 10 == 1) and not (command == "DELETE" and i % 10 == 0)]

    def check_tables(spark):
        for mode in ["CPU", "GPU"]:
            path = spark_tmp_path + "/" + mode
            actual = spark.read.format("delta").load(path).orderBy("id").collect()
            assert [(row.id, row.payload) for row in actual] == expected
            metrics = spark.sql(f"DESCRIBE HISTORY delta.`{path}` LIMIT 1").first() \
                .operationMetrics
            prefix = "numTargetDeletionVectors" if command == "MERGE" else "numDeletionVectors"
            assert sum(int(metrics.get(prefix + suffix, 0)) for suffix in ["Added", "Updated"]) > 0

    with_cpu_session(check_tables, conf=conf)


@allow_non_gpu("BroadcastHashJoinExec", "BroadcastExchangeExec",
               *delta_meta_allow)
@delta_lake
@pytest.mark.skipif(
    not (is_databricks173_or_later() or (not is_databricks_runtime() and is_oss_delta_lake_42_or_43())),
    reason="Exercise Delta 4.2 and 4.3 and DBR 17.3 DV MERGE compatibility")
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("persistent_dv", [True, False], ids=idfn)
@pytest.mark.parametrize("merge_case", [
    "mixed", "not_matched_by_source", "duplicate_delete", "no_match", "full_delete"])
def test_delta_merge_dv_clauses(spark_tmp_path, use_cdf, persistent_dv, merge_case):
    """Compare MERGE clause behavior on a target that already contains DVs.

    use_cdf enables change data feed and checks the emitted change rows. persistent_dv
    selects DV writes versus rewriting files while still reading the target's existing DVs.
    merge_case covers mixed DELETE/UPDATE/INSERT clauses, NOT MATCHED BY SOURCE deletes,
    duplicate source rows for an unconditional DELETE, a no-op, or removal of every row.
    """
    conf = copy_and_update(delta_merge_enabled_conf, {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.merge.deletionVectors.persistent": str(persistent_dv).lower(),
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true"})

    def setup_tables(spark):
        for mode in ["CPU", "GPU"]:
            path = spark_tmp_path + "/" + mode
            spark.range(20).selectExpr("id", "CAST(id AS STRING) AS payload") \
                .repartition(2).write.format("delta") \
                .option("delta.enableDeletionVectors", "true") \
                .option("delta.enableChangeDataFeed", str(use_cdf).lower()).save(path)
            spark.sql(f"DELETE FROM delta.`{path}` WHERE id = 19").collect()
            metrics = spark.sql(f"DESCRIBE HISTORY delta.`{path}` LIMIT 1").first().operationMetrics
            assert int(metrics["numDeletionVectorsAdded"]) > 0

    with_cpu_session(setup_tables, conf=conf)
    source_and_clauses = {
        "mixed": ("SELECT * FROM VALUES (0L), (1L), (20L) AS source(id)",
            "WHEN MATCHED AND t.id = 0 THEN DELETE "
            "WHEN MATCHED THEN UPDATE SET t.payload = 'updated' "
            "WHEN NOT MATCHED THEN INSERT (id, payload) VALUES (s.id, 'inserted')"),
        "not_matched_by_source": ("SELECT * FROM VALUES (0L), (1L) AS source(id)",
            "WHEN MATCHED THEN UPDATE SET t.payload = 'updated' "
            "WHEN NOT MATCHED BY SOURCE AND t.id >= 10 THEN DELETE"),
        "duplicate_delete": ("SELECT * FROM VALUES (0L), (0L) AS source(id)",
            "WHEN MATCHED THEN DELETE"),
        "no_match": ("SELECT 30L AS id", "WHEN MATCHED THEN UPDATE SET t.payload = 'updated'"),
        "full_delete": ("SELECT id FROM range(20)", "WHEN MATCHED THEN DELETE")}
    source_sql, clauses = source_and_clauses[merge_case]

    affected = {"mixed": 3, "not_matched_by_source": 11, "duplicate_delete": 1,
                "no_match": 0, "full_delete": 19}

    def do_merge(spark, path):
        result = spark.sql(f"MERGE INTO delta.`{path}` AS t USING ({source_sql}) AS s "
                           f"ON t.id = s.id {clauses}").collect()
        assert result[0][0] == affected[merge_case]
        return result

    if is_databricks_runtime():
        expected_command = "GpuMergeIntoCommand"
    else:
        expected_command = "GpuMergeIntoCommand43x" if is_supported_oss_delta_lake_43() \
            else "GpuMergeIntoCommand42x"
    # Mixed clauses always write data, so also exercise the helper's default write check.
    # Other cases include no-ops and full-file deletion without replacement Parquet data.
    assert_gpu_and_cpu_writes_are_equal_collect(
        do_merge, lambda spark, path: read_delta_path(spark, path).orderBy("id"),
        spark_tmp_path, conf=conf, expected_command=expected_command,
        required_gpu_classes=None if merge_case == "mixed" else [])

    expected = {i: str(i) for i in range(19)}
    if merge_case == "mixed":
        del expected[0]
        expected.update({1: "updated", 20: "inserted"})
    elif merge_case == "not_matched_by_source":
        expected = {i: "updated" if i < 2 else str(i) for i in range(10)}
    elif merge_case == "duplicate_delete":
        del expected[0]
    elif merge_case == "full_delete":
        expected.clear()
    def check_tables(spark):
        cdf_results = []
        dv_counts = {}
        for mode in ["CPU", "GPU"]:
            path = spark_tmp_path + "/" + mode
            actual = spark.read.format("delta").load(path).orderBy("id").collect()
            assert [(row.id, row.payload) for row in actual] == sorted(expected.items())
            if merge_case != "no_match":
                metrics = spark.sql(f"DESCRIBE HISTORY delta.`{path}` LIMIT 1").first() \
                    .operationMetrics
                dv_counts[mode] = sum(int(metrics.get(key, 0)) for key in
                                      ["numTargetDeletionVectorsAdded",
                                       "numTargetDeletionVectorsUpdated"])
                # DBR picks DVs versus file rewrites on its own, so its metrics only bound the GPU.
                if not is_databricks_runtime() or mode == "GPU":
                    assert (dv_counts[mode] > 0) == (persistent_dv and merge_case != "full_delete")
                if merge_case == "full_delete":
                    assert int(metrics["numTargetFilesRemoved"]) > 0
            if use_cdf:
                changes = read_delta_path_with_cdf(spark, path)
                cdf_results.append(changes.sort(changes.columns).collect())
        if use_cdf:
            assert_equal(cdf_results[0], cdf_results[1])

    with_cpu_session(check_tables, conf=conf)


@allow_non_gpu(delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="GPU MERGE into an identity column table needs DBR 17.3+")
@pytest.mark.parametrize("start,step,column_mapping",
                         [(1, 1, False), (10, 5, False), (100, -3, False),
                          (1, 1, True), (100, -3, True)], ids=idfn)
@pytest.mark.parametrize("num_slices", [1, 7], ids=idfn)
@pytest.mark.parametrize("low_shuffle_merge", [False, True], ids=idfn)
def test_delta_merge_identity_column(spark_tmp_path, spark_tmp_table_factory, start, step,
                                     column_mapping, num_slices, low_shuffle_merge):
    """
    The identity value is planned inside the MERGE output projection. It must be generated on
    the GPU, with the CPU's values, so the projection stays columnar. The second MERGE runs
    with the high water mark written by the first. With column mapping the data is written
    under physical column names, which the high water mark tracking must use.
    """
    conf = copy_and_update(delta_merge_enabled_conf, {
        "spark.rapids.sql.delta.lowShuffleMerge.enabled": str(low_shuffle_merge).lower()})
    mapping_mode = "name" if column_mapping else "none"

    def create_table(spark, table, path):
        spark.sql(
            f"CREATE TABLE {table} (skey BIGINT GENERATED BY DEFAULT AS IDENTITY "
            f"(START WITH {start} INCREMENT BY {step}), id BIGINT, v STRING) USING DELTA "
            f"LOCATION '{path}' TBLPROPERTIES ('delta.enableDeletionVectors' = 'false', "
            f"'delta.columnMapping.mode' = '{mapping_mode}')")
        spark.range(0, 30, 1, num_slices).selectExpr("id", "'t' || id as v") \
            .createOrReplaceTempView("identity_seed")
        spark.sql(f"INSERT INTO {table} (id, v) SELECT id, v FROM identity_seed")

    def do_merge(spark, table, path):
        for lo, hi in [(10, 50), (40, 90)]:
            spark.range(lo, hi, 1, num_slices).selectExpr("id", "'s' || id as v") \
                .createOrReplaceTempView("identity_src")
            # The identity column is left out of the insert list so it is generated.
            spark.sql(
                f"MERGE INTO {table} t USING identity_src s ON t.id = s.id "
                "WHEN MATCHED AND s.id % 5 = 0 THEN DELETE "
                "WHEN MATCHED THEN UPDATE SET v = s.v "
                "WHEN NOT MATCHED AND s.id % 2 = 0 THEN INSERT (id, v) VALUES (s.id, s.v) "
                "WHEN NOT MATCHED THEN INSERT (id, v) VALUES (s.id, s.v)").collect()
        return spark.read.format("delta").load(path).collect()

    cpu_table, gpu_table = spark_tmp_table_factory.get(), spark_tmp_table_factory.get()
    cpu_path, gpu_path = spark_tmp_path + "/CPU", spark_tmp_path + "/GPU"
    with_cpu_session(lambda spark: create_table(spark, cpu_table, cpu_path), conf=conf)
    with_cpu_session(lambda spark: create_table(spark, gpu_table, gpu_path), conf=conf)
    cpu_result = with_cpu_session(lambda spark: do_merge(spark, cpu_table, cpu_path), conf=conf)
    gpu_result = assert_rapids_delta_write(lambda spark: do_merge(spark, gpu_table, gpu_path),
                                           conf=conf,
                                           expected_command=(
                                               "GpuLowShuffleMergeCommand" if low_shuffle_merge
                                               else "GpuMergeIntoCommand"),
                                           forbidden_cpu_fallback_classes=[
                                               "GenerateIdentityValues"])
    # Which partition a new row lands in after the MERGE join is not deterministic, so the
    # generated values need not match the CPU's row for row. Compare everything else, and
    # check the values are valid: unique, on the START/STEP progression and past the old
    # high water mark.
    seed_rows = 30
    def old_rows(rows):
        return sorted((r.skey, r.id, r.v) for r in rows if r.id < seed_rows)
    assert_equal([(r.id, r.v) for r in sorted(cpu_result, key=lambda r: r.id)],
                 [(r.id, r.v) for r in sorted(gpu_result, key=lambda r: r.id)])
    assert_equal(old_rows(cpu_result), old_rows(gpu_result))
    new_skeys = [r.skey for r in gpu_result if r.id >= seed_rows]
    assert len(new_skeys) > 0
    assert all((k - start) % step == 0 for k in new_skeys)
    assert len({r.skey for r in gpu_result}) == len(gpu_result)
    assert len({r.skey for r in cpu_result}) == len(cpu_result)
    # New keys come after the high water mark of the seeded rows (before for a negative step).
    old_skeys = [k for k, _, _ in old_rows(gpu_result)]
    if step > 0:
        assert min(new_skeys) > max(old_skeys)
    else:
        assert max(new_skeys) < min(old_skeys)


@allow_non_gpu(delta_write_fallback_allow, *delta_meta_allow, "ProjectExec",
               "GenerateIdentityValues")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="GPU MERGE into an identity column table needs DBR 17.3+")
@pytest.mark.parametrize("start,step,on_gpu", [
    (2**63 - 1 - 3000, 1, False),        # near the Long maximum
    # The guard looks at the high water mark left by the 1500 seeded rows: start + 1499 * step.
    (2**62 - 1 - 1499, 1, True),         # high water mark exactly Long.MaxValue / 2
    (2**62 - 1498, 1, False),            # one past Long.MaxValue / 2
    (-2**63 + 3000, -1, False),          # near the Long minimum
    (-2**62 + 1499, -1, True),           # high water mark exactly Long.MinValue / 2
    (-2**62 + 1498, -1, False),          # one past Long.MinValue / 2
    (1, 10**12, False),                  # step too large to evaluate every row safely
    (1, -10**12, False),
    (1, 2**20, True),                    # the largest step accelerated
], ids=idfn)
def test_delta_merge_identity_column_overflow_guard(
        spark_tmp_path, spark_tmp_table_factory, start, step, on_gpu):
    """
    The GPU generates an identity value for every row of a batch, so for sequences that start
    near the Long limits, or have a large step, it could overflow where the CPU does not. Those
    stay on the CPU: the MERGE must succeed and match the CPU, with the matched rows not
    consuming values. The accepted cases must stay on the GPU.
    """
    conf = delta_merge_enabled_conf
    seed_rows = 1500

    def create_table(spark, table, path):
        spark.sql(
            f"CREATE TABLE {table} (skey BIGINT GENERATED BY DEFAULT AS IDENTITY "
            f"(START WITH {start} INCREMENT BY {step}), id BIGINT, v STRING) USING DELTA "
            f"LOCATION '{path}' TBLPROPERTIES ('delta.enableDeletionVectors' = 'false')")
        spark.range(0, seed_rows, 1, 1).selectExpr("id", "'t' || id as v") \
            .createOrReplaceTempView("identity_seed")
        spark.sql(f"INSERT INTO {table} (id, v) SELECT id, v FROM identity_seed")

    def do_merge(spark, table, path):
        spark.range(0, seed_rows + 3, 1, 1).selectExpr("id", "'s' || id as v") \
            .createOrReplaceTempView("identity_src")
        spark.sql(
            f"MERGE INTO {table} t USING identity_src s ON t.id = s.id "
            "WHEN MATCHED THEN UPDATE SET v = s.v "
            "WHEN NOT MATCHED THEN INSERT (id, v) VALUES (s.id, s.v)").collect()
        return spark.read.format("delta").load(path).collect()

    cpu_table, gpu_table = spark_tmp_table_factory.get(), spark_tmp_table_factory.get()
    cpu_path, gpu_path = spark_tmp_path + "/CPU", spark_tmp_path + "/GPU"
    with_cpu_session(lambda spark: create_table(spark, cpu_table, cpu_path), conf=conf)
    with_cpu_session(lambda spark: create_table(spark, gpu_table, gpu_path), conf=conf)
    cpu_result = with_cpu_session(lambda spark: do_merge(spark, cpu_table, cpu_path), conf=conf)
    plans = []
    gpu_result = assert_rapids_delta_write(
        lambda spark: do_merge(spark, gpu_table, gpu_path), conf=conf,
        expected_command="GpuMergeIntoCommand",
        forbidden_cpu_fallback_classes=["GenerateIdentityValues"] if on_gpu else None,
        captured_plans_out=plans)
    # The GPU expression prints as gpu_generateidentityvalues.
    gpu_expr_used = any("gpu_generateidentityvalues" in str(p).lower() for p in plans)
    assert gpu_expr_used == on_gpu, \
        f"expected identity values on {'GPU' if on_gpu else 'CPU'}, plans: {plans}"
    assert len(gpu_result) == seed_rows + 3
    # Which partition a new row lands in after the join is not deterministic, so the new
    # values need not equal the CPU's. Compare everything else and check the new values are
    # valid: unique, past the old high water mark and still within the Long range.
    assert_equal(sorted((r.id, r.v) for r in cpu_result),
                 sorted((r.id, r.v) for r in gpu_result))
    def old_rows(rows):
        return sorted(tuple(r) for r in rows if r.id < seed_rows)
    assert_equal(old_rows(cpu_result), old_rows(gpu_result))
    new_skeys = [r.skey for r in gpu_result if r.id >= seed_rows]
    assert len(set(new_skeys)) == 3
    assert all(-2**63 <= k <= 2**63 - 1 for k in new_skeys)
    old_skeys = [r.skey for r in gpu_result if r.id < seed_rows]
    if step > 0:
        assert min(new_skeys) > max(old_skeys)
    else:
        assert max(new_skeys) < min(old_skeys)


# A MERGE that writes persistent DVs can build them in the discovery join instead of joining the
# source with the touched files again; this conf chooses between the two.
_DISCOVERY_DV_CONF = "spark.cudf.sql.delta.merge.discoveryDeletionVectors.enabled"

# The MERGE clauses for the deletion vectors that discovery builds. A `dup` source row is a second
# match for a target row; most clauses give it no WHEN MATCHED action, so it must not make the
# merge ambiguous, and an unconditional DELETE must count its target row once.
_DISCOVERY_DV_MERGES = {
    "update_insert":
        "WHEN MATCHED AND NOT s.dup THEN UPDATE SET t.v = s.v "
        "WHEN NOT MATCHED THEN INSERT (k, v, p) VALUES (s.k, s.v, s.p)",
    "conditional_update": "WHEN MATCHED AND NOT s.dup AND s.k % 2 = 0 THEN UPDATE SET t.v = s.v",
    "delete_update":
        "WHEN MATCHED AND NOT s.dup AND t.v % 2 = 0 THEN DELETE "
        "WHEN MATCHED AND NOT s.dup THEN UPDATE SET t.v = s.v",
    "delete_with_duplicates": "WHEN MATCHED THEN DELETE",
    # The first condition is NULL for odd keys, which then take the second clause or, when it is
    # false too (k % 4 = 3), no action.
    "matched_null_condition":
        "WHEN MATCHED AND NOT s.dup AND IF(t.k % 2 = 1, NULL, t.k % 4 = 2) "
        "THEN UPDATE SET t.v = s.v "
        "WHEN MATCHED AND NOT s.dup AND t.k % 4 = 1 THEN DELETE",
    "no_effective_match":
        "WHEN MATCHED AND s.v < 0 THEN UPDATE SET t.v = s.v "
        "WHEN NOT MATCHED THEN INSERT (k, v, p) VALUES (s.k, s.v, s.p)",
    "empty_source":
        "WHEN MATCHED THEN UPDATE SET t.v = s.v "
        "WHEN NOT MATCHED THEN INSERT (k, v, p) VALUES (s.k, s.v, s.p)",
    # With NOT MATCHED BY SOURCE clauses discovery is a right outer join, and a target row without
    # a match gets a DV only when a clause condition is true.
    "nmbs_update_insert":
        "WHEN MATCHED AND NOT s.dup THEN UPDATE SET t.v = s.v "
        "WHEN NOT MATCHED THEN INSERT (k, v, p) VALUES (s.k, s.v, s.p) "
        "WHEN NOT MATCHED BY SOURCE AND t.k % 4 = 1 THEN UPDATE SET t.v = -t.v",
    # The first condition is NULL for odd keys, which then take the second clause or, when it is
    # false too (k % 4 = 3), no action.
    "nmbs_null_condition_no_insert":
        "WHEN MATCHED AND NOT s.dup THEN UPDATE SET t.v = s.v "
        "WHEN NOT MATCHED BY SOURCE AND IF(t.k % 2 = 1, NULL, t.k % 4 = 2) "
        "THEN UPDATE SET t.v = 0 "
        "WHEN NOT MATCHED BY SOURCE AND t.k % 4 = 1 THEN DELETE",
    # No pair takes an action, and only the target rows of the first quarter of the keys do. The
    # write must still join the source with every file that has a pair, or the INSERT clause
    # would insert the source rows matched there.
    "nmbs_insert_without_matched":
        "WHEN NOT MATCHED THEN INSERT (k, v, p) VALUES (s.k, s.v, s.p) "
        "WHEN NOT MATCHED BY SOURCE AND t.k < 30 THEN DELETE",
    # Duplicate matches of an unconditional DELETE are allowed next to NOT MATCHED BY SOURCE.
    "nmbs_delete_with_duplicates":
        "WHEN MATCHED THEN DELETE "
        "WHEN NOT MATCHED BY SOURCE AND t.k % 4 = 1 THEN UPDATE SET t.v = -t.v",
    # Only NOT MATCHED BY SOURCE clauses, so discovery keeps no pair, while the dup source rows
    # match some target rows a second time.
    "nmbs_only_with_duplicates":
        "WHEN NOT MATCHED BY SOURCE AND t.k % 4 = 1 THEN UPDATE SET t.v = -t.v "
        "WHEN NOT MATCHED BY SOURCE AND t.k % 4 = 2 THEN DELETE",
    # Every target row is without a match. The clause updates rather than deletes, so that the
    # second MERGE has rows to change too.
    "nmbs_empty_source":
        "WHEN MATCHED THEN UPDATE SET t.v = s.v "
        "WHEN NOT MATCHED BY SOURCE AND t.k % 4 = 1 THEN UPDATE SET t.v = t.v + 1",
    # As above, but the clause deletes, so the second MERGE finds no row to change
    # (_DISCOVERY_DV_SKIPPED_WRITES).
    "nmbs_delete_empty_source":
        "WHEN MATCHED THEN UPDATE SET t.v = s.v "
        "WHEN NOT MATCHED BY SOURCE AND t.k % 4 = 1 THEN DELETE",
    # No row takes an action and nothing is inserted, so discovery finds no file for the write
    # to read (_DISCOVERY_DV_SKIPPED_WRITES).
    "no_action_no_insert":
        "WHEN MATCHED AND s.v < 0 THEN UPDATE SET t.v = s.v "
        "WHEN NOT MATCHED BY SOURCE AND t.k < 0 THEN DELETE",
}

# MERGEs for which both GPU runs find no file to change in some rounds, and so skip the write and
# the second source scan there: those rounds, and the conf of the MERGEs. failIfSourceChanged
# fails the MERGE if its sanity check compares that scan's row count anyway.
_DISCOVERY_DV_SKIPPED_WRITES = {
    "no_action_no_insert": ((0, 1), {"spark.databricks.delta.merge.failIfSourceChanged": "true"}),
    "nmbs_delete_empty_source": (
        (1,), {"spark.databricks.delta.merge.failIfSourceChanged": "true"}),
}

# Kinds that test_delta_merge_discovery_deletion_vectors runs with only two of the four
# combinations of AQE and of partitions with CDF.
_DISCOVERY_DV_PAIRWISE_KINDS = ("matched_null_condition", "nmbs_null_condition_no_insert",
                                "nmbs_insert_without_matched",
                                "nmbs_only_with_duplicates", "nmbs_empty_source",
                                "nmbs_delete_empty_source", "no_action_no_insert")

# CPU operators that some discovery-DV MERGEs plan around the GPU MERGE.
_DISCOVERY_DV_CPU_EXECS = {
    # Without source rows, AQE can replace the joins with EmptyRelationExec.
    "empty_source": ("EmptyRelationExec",),
    "nmbs_empty_source": ("EmptyRelationExec",),
    "nmbs_delete_empty_source": ("EmptyRelationExec",),
    # With AQE, the join-again path replaces Delta's empty bitmap aggregation with
    # EmptyRelationExec.
    "no_effective_match": ("EmptyRelationExec",),
}

# Merge metrics that depend on timing or on how the written files were laid out.
_DISCOVERY_DV_UNCOMPARED_METRICS = ("numTargetBytesAdded", "numOutputBytes")
# The bytes that a second MERGE removes include files that the first one wrote, whose sizes differ
# by a few bytes between discovery and the join-again path, so only whether it removed any is
# compared. Both hand the write the same files, so the other metrics must be equal.
_DISCOVERY_DV_SIZE_METRICS = ("numTargetBytesRemoved",)


def _discovery_dv_partition(id_expr):
    # Values whose partition directory names need path escaping.
    return (f"CASE CAST(({id_expr}) % 3 AS INT) "
            "WHEN 0 THEN 'a b' WHEN 1 THEN 'c%d' ELSE 'e' END AS p")


def _discovery_dv_source(spark, merge_kind, merge_round, scale=1):
    # The target has keys below 120 * scale. `dup` rows share a key with a base row when it is a
    # multiple of 21, and are the only match of their target row otherwise.
    base = spark.range(0, 160 * scale, 3).selectExpr(
        f"CAST(id + {merge_round} AS INT) AS k", f"CAST(id * 4 + {merge_round} AS INT) AS v",
        _discovery_dv_partition(f"id + {merge_round}"), "false AS dup")
    dups = spark.range(0, 120 * scale, 7).selectExpr(
        f"CAST(id + {merge_round} AS INT) AS k", "CAST(id * 5 + 1 AS INT) AS v",
        _discovery_dv_partition(f"id + {merge_round}"), "true AS dup")
    source = base.union(dups)
    return source.limit(0) if merge_kind.endswith("empty_source") else source


def _has_output_column(plans, prefix):
    for plan in plans:
        for node in collect_plan_nodes(plan, include_wrapped=True):
            output = node.output().iterator()
            while output.hasNext():
                if output.next().name().startswith(prefix):
                    return True
    return False


def _has_discovery_file_ids(plans):
    return _has_output_column(plans, "_file_id_")


def _joins_again(plans):
    """Whether the plans join the source with the touched files again to find the rows that get
    a DV. Its target scan carries the file path, as discovery's does, but looks up no file IDs.
    The write's target scan never carries the file path, so it does not count."""
    return any(_has_output_column([plan], "__delta_internal_gpu_file_path") and
               not _has_discovery_file_ids([plan]) for plan in plans)


def _merge_history_metrics(spark, path):
    """The metrics of each MERGE commit of the table at `path`, in version order, without the
    times and _DISCOVERY_DV_UNCOMPARED_METRICS, and with _DISCOVERY_DV_SIZE_METRICS as whether
    they are positive."""
    rows = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
        .where("operation = 'MERGE'").orderBy("version").collect()
    return [{key: (int(value) > 0 if key in _DISCOVERY_DV_SIZE_METRICS else value)
             for key, value in row["operationMetrics"].items()
             if not key.endswith("TimeMs") and key not in _DISCOVERY_DV_UNCOMPARED_METRICS}
            for row in rows]


def _assert_discovery_dv_merges(spark_tmp_path, spark_tmp_table_factory, merge_kind, aqe,
                                partitioned_cdf, extra_conf=None, scale=1,
                                merge_condition="t.k = s.k", check_target=None,
                                check_discovery_plans=None):
    """Runs two MERGEs on a table whose files already have DVs, on the CPU and on the GPU with
    discovery building the DVs and with a second join building them, and compares the results,
    the tables and, between the GPU runs, the MERGE metrics. `partitioned_cdf` partitions the
    target by values that need path escaping and turns change data feed on. `scale` multiplies
    the target and source rows. `check_target(spark, path)` checks the GPU discovery run's target
    table after setup, and `check_discovery_plans(plans)` checks the plans of each of its
    MERGEs."""
    path = spark_tmp_path + "/DELTA_DATA"
    use_cdf = partitioned_cdf
    skipped_rounds, skip_conf = _DISCOVERY_DV_SKIPPED_WRITES.get(merge_kind, ((), {}))
    conf = copy_and_update(delta_merge_enabled_conf, {
        "spark.databricks.delta.merge.deletionVectors.persistent": "true",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.sql.adaptive.enabled": str(aqe).lower()},
        skip_conf, extra_conf or {})
    runs = {"CPU": None, "GPU_DISCOVERY": "true", "GPU_JOIN": "false"}

    def setup(spark):
        for run in runs:
            setup_delta_dest_table(
                spark, path + "/" + run,
                lambda session: session.range(0, 120 * scale, 1, 4).selectExpr(
                    "CAST(id AS INT) AS k", "CAST(id AS INT) AS v", _discovery_dv_partition("id"),
                    "IF(id >= 0, concat('payload-', id), NULL) AS payload"),
                use_cdf, partition_columns=["p"] if partitioned_cdf else None,
                enable_deletion_vectors=True)
            # Give every file an existing DV for the MERGEs to extend.
            spark.sql(f"DELETE FROM delta.`{path}/{run}` WHERE k % 10 = 5").collect()
        if check_target is not None:
            check_target(spark, path + "/GPU_DISCOVERY")

    def merge(spark, run, merge_round):
        source = spark_tmp_table_factory.get()
        _discovery_dv_source(spark, merge_kind, merge_round, scale) \
            .createOrReplaceTempView(source)
        merge_sql = (f"MERGE INTO delta.`{path}/{run}` AS t USING {source} AS s "
                     f"ON {merge_condition} " + _DISCOVERY_DV_MERGES[merge_kind])
        if run == "CPU":
            return spark.sql(merge_sql).collect()
        with _assert_discovery_dvs_unpersisted(spark):
            return spark.sql(merge_sql).collect()

    with_cpu_session(setup, conf=conf)
    for merge_round in range(2):
        skips_write = merge_round in skipped_rounds
        cpu_result = with_cpu_session(
            lambda spark, merge_round=merge_round: merge(spark, "CPU", merge_round), conf=conf)
        for run in ("GPU_DISCOVERY", "GPU_JOIN"):
            plans = []
            gpu_result = assert_rapids_delta_write(
                lambda spark, run=run, merge_round=merge_round: merge(spark, run, merge_round),
                conf=copy_and_update(conf, {_DISCOVERY_DV_CONF: runs[run]}),
                required_gpu_classes=[] if skips_write else delta_write,
                expected_command="GpuMergeIntoCommand", captured_plans_out=plans)
            assert_equal(cpu_result, gpu_result)
            if skips_write:
                processes = any(
                    node.getClass().getSimpleName() == "GpuRapidsProcessDeltaMergeJoinExec"
                    for plan in plans for node in collect_plan_nodes(plan, include_wrapped=True))
                assert not processes, f"{run}: MERGE {merge_round} planned its write"
            if merge_kind != "empty_source":
                has_ids = _has_discovery_file_ids(plans)
                assert has_ids == (run == "GPU_DISCOVERY"), \
                    f"{run}: discovery file IDs present = {has_ids}"
                # Without files to change there is nothing to join again, and without rows to
                # mark AQE replaces the join-again plan with an EmptyRelationExec.
                if not (run == "GPU_JOIN" and
                        (skips_write or (aqe and merge_kind == "no_effective_match"))):
                    joins_again = _joins_again(plans)
                    assert joins_again == (run == "GPU_JOIN"), \
                        f"{run}: source joined with the touched files again = {joins_again}"
            if run == "GPU_DISCOVERY" and check_discovery_plans is not None:
                check_discovery_plans(plans)

    def read_table(spark, run):
        df = (read_delta_path_with_cdf if use_cdf else read_delta_path)(spark, path + "/" + run)
        return df.sort(df.columns).collect()

    tables = {run: with_cpu_session(lambda spark, run=run: read_table(spark, run), conf=conf)
              for run in runs}
    # The CPU MERGE can be followed by an automatic OPTIMIZE commit, so the change feed's commit
    # versions are compared only between the GPU runs.
    def without_commit_version(rows):
        return sorted((tuple(value for key, value in row.asDict().items()
                             if key != "_commit_version") for row in rows), key=str)
    for run in ("GPU_DISCOVERY", "GPU_JOIN"):
        assert_equal(without_commit_version(tables["CPU"]), without_commit_version(tables[run]))
    assert_equal(tables["GPU_DISCOVERY"], tables["GPU_JOIN"])
    discovery_metrics, join_metrics = [
        with_cpu_session(lambda spark, run=run: _merge_history_metrics(spark, path + "/" + run),
                         conf=conf)
        for run in ("GPU_DISCOVERY", "GPU_JOIN")]
    assert discovery_metrics == join_metrics, \
        f"discovery {discovery_metrics} vs join {join_metrics}"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires Databricks 17.3+")
# This file turns AQE off on Spark 4 because plan checks could see a non-final plan
# (https://github.com/NVIDIA/spark-rapids/issues/14319). These tests check only the final plans
# they capture, and DBR runs MERGE with AQE on by default, so they cover both.
@pytest.mark.parametrize("partitioned_cdf,aqe,merge_kind", [
    pytest.param(partitioned_cdf, aqe, kind, marks=[
        allow_non_gpu_conditional(aqe, *_DISCOVERY_DV_CPU_EXECS[kind])]
        if kind in _DISCOVERY_DV_CPU_EXECS else [])
    for partitioned_cdf in (False, True) for aqe in (False, True)
    for kind in _DISCOVERY_DV_MERGES
    # These kinds run with AQE on and off, and with and without partitions and CDF, but not in
    # every combination.
    if kind not in _DISCOVERY_DV_PAIRWISE_KINDS or aqe != partitioned_cdf], ids=idfn)
def test_delta_merge_discovery_deletion_vectors(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, aqe, partitioned_cdf):
    _assert_discovery_dv_merges(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, aqe, partitioned_cdf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires DBR 17.3+")
@pytest.mark.parametrize("reader_type", ["PERFILE", "MULTITHREADED", "COALESCING"])
def test_delta_merge_discovery_deletion_vectors_readers(
        spark_tmp_path, spark_tmp_table_factory, reader_type):
    """Small batches split each file over several batches, and a coalescing reader may combine
    files, while every pair must keep its own file's ID and row index."""
    _assert_discovery_dv_merges(
        spark_tmp_path, spark_tmp_table_factory, "delete_update", aqe=False,
        partitioned_cdf=False, extra_conf={
            "spark.rapids.sql.format.parquet.reader.type": reader_type,
            "spark.rapids.sql.reader.batchSizeRows": "7"})


# The discovery joins of test_delta_merge_discovery_deletion_vectors_partials: the MERGE
# condition, a name part of the source-target join it must plan, and its confs.
_DISCOVERY_DV_PARTIAL_JOINS = {
    # The streamed side's scan tasks build the partials. With the smaller source broadcast, a
    # file has several only when it is split.
    "broadcast": ("t.k = s.k", "BroadcastHashJoin", {}),
    # The join tasks build the partials, each from the pairs of its keys.
    "shuffled": ("t.k = s.k", "Shuffled", {"spark.sql.autoBroadcastJoinThreshold": "-1"}),
    # Every source partition meets every target split, so the pairs of one target row with a
    # base and a `dup` source row can come from different tasks.
    "cartesian": ("t.k >= s.k AND t.k <= s.k", "CartesianProduct",
                  {"spark.sql.autoBroadcastJoinThreshold": "-1"}),
    # A right outer join cannot be a cartesian product: with NOT MATCHED BY SOURCE clauses the
    # same condition broadcasts the source to the target scan's tasks. (With an insert clause
    # too, the write's full outer join of that condition does not run on the GPU.)
    "nested_loop": ("t.k >= s.k AND t.k <= s.k", "BroadcastNestedLoopJoin",
                    {"spark.sql.autoBroadcastJoinThreshold": "-1"}),
}


def _assert_target_files_have_several_row_groups(spark, path):
    jvm = spark.sparkContext._jvm
    files = [row.f for row in spark.read.format("delta").load(path)
             .selectExpr("input_file_name() AS f").distinct().collect()]
    row_groups = [len(parquet_row_group_midpoints(
        spark, jvm.org.apache.hadoop.fs.Path(jvm.java.net.URI(file)).toString()))
        for file in files]
    assert files and all(count > 1 for count in row_groups), row_groups


def _scan_reads_by_file(scan):
    """The (task, start, end) byte ranges that a GPU file scan's tasks read, by file path."""
    reads = {}
    for task, partition in enumerate(scan.inputRDD().partitions()):
        if partition.getClass().getSimpleName() == "FilePartition":
            file_partitions = [partition]
        else:
            # The multi-file readers' RDD wraps each task's file partition.
            file_partitions = []
            inputs = partition.inputPartitions().iterator()
            while inputs.hasNext():
                file_partitions.append(inputs.next())
        for file_partition in file_partitions:
            for split in file_partition.filesWithAbsolutePaths():
                reads.setdefault(split.toPath().toString(), []).append(
                    (task, split.start(), split.start() + split.length()))
    return reads


def _file_rows_read_by_several_tasks(path, reads):
    # A split reads the row groups whose midpoints it contains.
    midpoints = with_cpu_session(lambda spark: parquet_row_group_midpoints(spark, path))
    return len({task for task, start, end in reads
                if any(start <= midpoint < end for midpoint in midpoints)}) > 1


def _discovery_join_and_split_check(expected_join):
    """Checks that the discovery plans join the source and the target with `expected_join` and
    that their target scan reads the rows of at least one file in several tasks."""
    def check(plans):
        joins, scans = [], []
        for plan in plans:
            if not _has_discovery_file_ids([plan]):
                continue
            for node in collect_plan_nodes(plan, include_wrapped=True):
                name = node.getClass().getSimpleName()
                # The file ID lookup is a left outer join; the source-target join is inner, or
                # right outer with NOT MATCHED BY SOURCE clauses.
                if "Cartesian" in name or ("Join" in name and
                                           node.joinType().toString() in ("Inner", "RightOuter")):
                    joins.append(name)
                elif "FileSourceScanExec" in name:
                    scans.append(node)
        assert joins and all(expected_join in name for name in joins), joins
        assert scans, "no target scan was captured in the discovery plans"
        for scan in scans:
            reads = _scan_reads_by_file(scan)
            assert any(_file_rows_read_by_several_tasks(path, file_reads)
                       for path, file_reads in reads.items() if len(file_reads) > 1), reads
    return check


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires DBR 17.3+")
@pytest.mark.parametrize("join,merge_kind", [
    (join, kind) for kind in ("delete_update", "delete_with_duplicates")
    for join in ("broadcast", "shuffled", "cartesian")] + [
    # The target rows without a match that take an action have partial bitmaps of their own.
    (join, "nmbs_update_insert") for join in ("broadcast", "shuffled")] + [
    ("nested_loop", "nmbs_null_condition_no_insert")], ids=idfn)
def test_delta_merge_discovery_deletion_vectors_partials(
        spark_tmp_path, spark_tmp_table_factory, join, merge_kind):
    """Discovery combines each file's partial bitmaps and pair counts from the tasks that saw its
    pairs. The target files have several row groups, and the scan splits them over several
    tasks, so the row indexes must stay relative to the file."""
    merge_condition, expected_join, join_conf = _DISCOVERY_DV_PARTIAL_JOINS[join]
    _assert_discovery_dv_merges(
        spark_tmp_path, spark_tmp_table_factory, merge_kind, aqe=False, partitioned_cdf=False,
        extra_conf=copy_and_update(join_conf, {
            # Several row groups in each target file that the CPU writes...
            "parquet.block.size": "2048",
            # ...and a split size that puts them in different scan tasks.
            "spark.sql.files.maxPartitionBytes": "2048"}),
        scale=16, merge_condition=merge_condition,
        check_target=_assert_target_files_have_several_row_groups,
        check_discovery_plans=_discovery_join_and_split_check(expected_join))


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires Databricks 17.3+")
@pytest.mark.parametrize("src_rows,merge_sql", [
    pytest.param([(1, "x", True), (1, "y", True), (4, "d", True)], _dup_match_sql_plain,
                 id="both_effective_plain")] + _dup_match_rejected_cases)
@pytest.mark.parametrize("discovery_dvs", [True, False], ids=idfn)
def test_delta_merge_discovery_deletion_vectors_ambiguous_error(
        spark_tmp_path, spark_tmp_table_factory, src_rows, merge_sql, discovery_dvs):
    _assert_merge_error(
        spark_tmp_path, spark_tmp_table_factory, src_rows, merge_sql,
        enable_deletion_vectors=True,
        conf=copy_and_update(delta_merge_no_cpu_bridge_conf, {
            "spark.databricks.delta.merge.deletionVectors.persistent": "true",
            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
            _DISCOVERY_DV_CONF: str(discovery_dvs).lower()}),
        discovery_dvs=discovery_dvs)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires Databricks 17.3+")
def test_delta_merge_discovery_deletion_vectors_write_error(
        spark_tmp_path, spark_tmp_table_factory):
    """A MERGE that fails while it writes the changed rows, after discovery built and persisted
    the deletion vectors, must release them: the NOT MATCHED BY SOURCE UPDATE divides by zero."""
    _assert_merge_error(
        spark_tmp_path, spark_tmp_table_factory, [(1, "x", True)],
        "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
        "WHEN MATCHED THEN UPDATE SET t.v = s.v "
        "WHEN NOT MATCHED BY SOURCE THEN UPDATE SET t.k = CAST(1 / (t.k - t.k) AS INT)",
        enable_deletion_vectors=True,
        conf=copy_and_update(delta_merge_no_cpu_bridge_conf, {
            "spark.sql.ansi.enabled": "true",
            "spark.databricks.delta.merge.deletionVectors.persistent": "true",
            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
            _DISCOVERY_DV_CONF: "true"}),
        discovery_dvs=True, error_message="DIVIDE_BY_ZERO")


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires Databricks 17.3+")
@pytest.mark.parametrize("clauses", [
    "WHEN MATCHED AND 10 / (t.k - 1) > 0 THEN UPDATE SET t.v = s.v",
    "WHEN MATCHED THEN UPDATE SET t.v = s.v "
    "WHEN NOT MATCHED BY SOURCE AND 10 / (t.k - 2) > 0 THEN DELETE"],
    ids=["matched_condition", "not_matched_by_source_condition"])
def test_delta_merge_discovery_deletion_vectors_discovery_error(
        spark_tmp_path, spark_tmp_table_factory, clauses):
    """A MERGE that fails in the discovery join, after it persisted the deletion vectors it builds
    there, must release them: a clause condition divides by zero for a row it applies to (target
    row 1 is matched, target row 2 is not). The query fails, so its plan, which would show the
    discovery file IDs, may not be captured; the release is checked either way."""
    _assert_merge_error(
        spark_tmp_path, spark_tmp_table_factory, [(1, "x", True)],
        "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k " + clauses,
        enable_deletion_vectors=True,
        conf=copy_and_update(delta_merge_no_cpu_bridge_conf, {
            "spark.sql.ansi.enabled": "true",
            "spark.databricks.delta.merge.deletionVectors.persistent": "true",
            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
            _DISCOVERY_DV_CONF: "true"}),
        error_message="DIVIDE_BY_ZERO")


# MERGEs into four files with the keys 0-29, 30-59, 60-89 and 90-119, from a source that matches
# keys in every file and has new keys: the MERGE clauses, the number of files the write must read
# and the number of files that get a DV. Only pairs in the first file take a WHEN MATCHED action
# and only target rows in the last file take a WHEN NOT MATCHED BY SOURCE action.
_DISCOVERY_DV_TOUCHED_FILE_MERGES = {
    # Without an INSERT clause the write reads only the files that get a DV.
    "matched_only": ("WHEN MATCHED AND s.k < 30 THEN UPDATE SET t.v = s.v", 1, 1),
    "not_matched_by_source_only": (
        "WHEN NOT MATCHED BY SOURCE AND t.k >= 90 AND t.k % 4 = 1 THEN DELETE", 1, 1),
    "not_matched_by_source": (
        "WHEN MATCHED AND s.k < 30 THEN UPDATE SET t.v = s.v "
        "WHEN NOT MATCHED BY SOURCE AND t.k >= 90 AND t.k % 4 = 1 THEN DELETE", 2, 2),
    # With one, it reads every file with a pair, or the source rows matched there would be
    # inserted.
    "not_matched_by_source_insert": (
        "WHEN MATCHED AND s.k < 30 THEN UPDATE SET t.v = s.v "
        "WHEN NOT MATCHED THEN INSERT (k, v) VALUES (s.k, s.v) "
        "WHEN NOT MATCHED BY SOURCE AND t.k >= 90 AND t.k % 4 = 1 THEN DELETE", 4, 2),
    # Only insert clauses: no row gets a DV, so discovery builds none, and the MERGE must not join
    # the source with the files again.
    "inserts_only": (
        "WHEN NOT MATCHED AND s.k % 2 = 0 THEN INSERT (k, v) VALUES (s.k, s.v) "
        "WHEN NOT MATCHED THEN INSERT (k, v) VALUES (s.k, -s.v)", 4, 0),
    # As inserts_only, with one insert clause and the insert-only write disabled.
    "insert_only_write_disabled": (
        "WHEN NOT MATCHED THEN INSERT (k, v) VALUES (s.k, s.v)", 4, 0,
        {"spark.databricks.delta.merge.optimizeInsertOnlyMerge.enabled": "false"}),
}


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV MERGE acceleration requires Databricks 17.3+")
@pytest.mark.parametrize("merge_kind", list(_DISCOVERY_DV_TOUCHED_FILE_MERGES), ids=idfn)
def test_delta_merge_discovery_deletion_vectors_touched_files(
        spark_tmp_path, spark_tmp_table_factory, merge_kind):
    """Discovery tells the write which target files it has to read, and builds the DVs of a MERGE
    that changes target rows."""
    clauses, files_read, files_with_dvs, *extra_conf = _DISCOVERY_DV_TOUCHED_FILE_MERGES[merge_kind]
    captured_plans = []
    conf = copy_and_update(_persistent_dv_merge_conf, {_DISCOVERY_DV_CONF: "true"}, *extra_conf)
    compare_and_capture = _assert_merge_capturing_plans(captured_plans)

    def assert_func(do_merge, data_path, conf, expect_write=True):
        # The expected counts assume one target file per 30 keys.
        files = with_cpu_session(
            lambda spark: spark.read.format("delta").load(data_path + "/GPU").inputFiles(),
            conf=conf)
        assert len(files) == 4, files
        compare_and_capture(do_merge, data_path, conf, expect_write)
    assert_delta_sql_merge_collect(
        spark_tmp_path, spark_tmp_table_factory, use_cdf=False, enable_deletion_vectors=True,
        src_table_func=lambda spark: spark.range(0, 150, 3).selectExpr(
            "CAST(id AS INT) AS k", "CAST(id * 10 AS INT) AS v"),
        dest_table_func=lambda spark: spark.range(0, 120, 1, 4).selectExpr(
            "CAST(id AS INT) AS k", "CAST(id AS INT) AS v"),
        merge_sql="MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k " + clauses,
        compare_logs=False, conf=conf, assert_func=assert_func)
    assert _has_discovery_file_ids(captured_plans) == (files_with_dvs > 0)
    assert not _joins_again(captured_plans)
    read = set()
    for scan in _merge_join_scans(captured_plans, file_scans_only=True):
        read.update(_scan_reads_by_file(scan))
    assert len(read) == files_read, sorted(read)

    metric_keys = ["numTargetDeletionVectorsAdded", "numTargetFilesRemoved",
                   "numTargetRowsUpdated", "numTargetRowsDeleted", "numTargetRowsInserted"]
    data_path = spark_tmp_path + "/DELTA_DATA"
    cpu_metrics, gpu_metrics = [with_cpu_session(
        lambda spark, run=run: {key: int(value) for key, value in
                                _merge_history_metrics(spark, data_path + "/" + run)[-1].items()
                                if key in metric_keys}, conf=conf) for run in ["CPU", "GPU"]]
    assert cpu_metrics == gpu_metrics, f"CPU {cpu_metrics} vs GPU {gpu_metrics}"
    assert gpu_metrics.get("numTargetDeletionVectorsAdded", 0) == files_with_dvs, gpu_metrics
