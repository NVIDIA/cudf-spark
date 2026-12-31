# Copyright (c) 2022-2026, NVIDIA CORPORATION.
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

import json
import os
from contextlib import contextmanager
from datetime import datetime as _datetime  # data_gen star-import rebinds datetime
from uuid import uuid4
import pytz
import pyspark.sql.functions as f
import pytest
import re

from asserts import *
from data_gen import *
from conftest import is_databricks_runtime
from delta_lake_utils import *
from marks import *
from parquet_test_utils import assert_parquet_files_use_codec
from parquet_write_test import parquet_write_gens_list, writer_confs
from pyspark.sql.types import *
from pyspark.sql.utils import AnalysisException
from spark_session import *

delta_write_gens = [x for sublist in parquet_write_gens_list for x in sublist]


@delta_lake
@allow_non_gpu(*delta_meta_allow)
@pytest.mark.parametrize('float_type', ['FLOAT', 'DOUBLE'])
@pytest.mark.parametrize('max_writers', [0, 8])
def test_delta_partition_write_signed_zero(spark_tmp_path, float_type, max_writers):
    path = spark_tmp_path + '/delta-signed-zero'
    schema = StructType([StructField('id', LongType()),
                         StructField('f', FloatType() if float_type == 'FLOAT' else DoubleType())])

    def write(spark, output_path):
        (spark.createDataFrame([(i, 0.0 if i % 2 == 0 else -0.0) for i in range(400)], schema)
         .coalesce(1).write.format('delta').mode('overwrite').partitionBy('f').save(output_path))

    try:
        assert_gpu_and_cpu_writes_are_equal_collect(
            write,
            lambda spark, output_path: spark.read.format('delta').load(output_path)
                .selectExpr('id', 'CAST(f AS STRING) AS partition_value').orderBy('id'),
            path,
            conf=copy_and_update(_delta_confs, {
                'spark.sql.maxConcurrentOutputFileWriters': max_writers,
                'spark.rapids.sql.batchSizeBytes': 1024}))
    finally:
        reset_spark_session_conf()

    def check(spark):
        files = spark.sparkContext.wholeTextFiles(path + '/GPU/_delta_log/*.json').collect()
        actions = [json.loads(line) for _, content in files for line in content.splitlines()]
        adds = [a['add'] for a in actions if 'add' in a]
        counts = {}
        for add in adds:
            value = add['partitionValues']['f']
            counts[value] = counts.get(value, 0) + json.loads(add['stats'])['numRecords']
        assert counts == {'0.0': 200, '-0.0': 200}

    with_cpu_session(check)


delta_part_write_gens = [
    byte_gen,
    short_gen,
    int_gen,
    long_gen,
    # Some file systems have issues with UTF8 strings so to help the test pass even there
    StringGen('(\\w| ){0,50}'),
    boolean_gen,
    date_gen,
    timestamp_gen
]

_delta_confs = copy_and_update(writer_confs, delta_writes_enabled_conf,
                               {"spark.sql.legacy.parquet.datetimeRebaseModeInRead": "CORRECTED",
                                "spark.sql.legacy.parquet.int96RebaseModeInRead": "CORRECTED"})


_DELTA_EMPTY_STRUCT_EXPRS = [
    ("top_level", "if(id > 0, struct(), null)"),
    ("array_of_empty_struct", "if(id > 0, array(struct(), struct()), array())"),
    ("map_value", "map(id, if(id > 0, struct(), null))"),
]

_DELTA_EMPTY_SCHEMA_ERROR = "DELTA_CANNOT_WRITE_EMPTY_SCHEMA"
_PARQUET_EMPTY_GROUP_ERROR = "Cannot write a schema with an empty group"


def _assert_delta_empty_struct_write_error(write_func, base_target, fallback_classes, setup_func=None):
    gpu_target = base_target + "_gpu"
    if setup_func is not None:
        try:
            with_cpu_session(
                lambda spark: setup_func(spark, base_target + "_cpu"), conf=_delta_confs)
        except Exception as ex:
            cpu_err = make_exception_info(ex).exconly()
            check_exception(cpu_err, _DELTA_EMPTY_SCHEMA_ERROR)
            collect_data_or_exception(
                lambda: with_gpu_session(
                    lambda spark: setup_func(spark, gpu_target), conf=_delta_confs),
                _DELTA_EMPTY_SCHEMA_ERROR,
                expect_exception=True)
            return

    def cpu_write_error(spark):
        callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        callback.startCapture()
        try:
            with pytest.raises(Exception) as cpu_error:
                write_func(spark, base_target + "_cpu")
            return cpu_error.exconly(), len(callback.getResultsWithTimeout(10000)) > 0
        finally:
            callback.endCapture()

    cpu_err, cpu_had_plan = with_cpu_session(cpu_write_error, conf=_delta_confs)
    if setup_func is not None:
        with_cpu_session(lambda spark: setup_func(spark, gpu_target), conf=_delta_confs)

    # Delta can also wrap a Parquet writer failure in DELTA_CANNOT_WRITE_EMPTY_SCHEMA.
    # Only skip the fallback assertion if the CPU failed before executing a plan.
    if _DELTA_EMPTY_SCHEMA_ERROR in cpu_err:
        error_message = _DELTA_EMPTY_SCHEMA_ERROR
        if not cpu_had_plan:
            collect_data_or_exception(
                lambda: with_gpu_session(
                    lambda spark: write_func(spark, gpu_target), conf=_delta_confs),
                error_message,
                expect_exception=True)
            return
    else:
        error_message = _PARQUET_EMPTY_GROUP_ERROR
        check_exception(cpu_err, error_message)

    assert_gpu_write_error_with_capture(
        write_func, gpu_target, fallback_classes, error_message, conf=_delta_confs)


@delta_lake
@allow_non_gpu(*delta_meta_allow, delta_write_fallback_allow, delta_optimized_write_fallback_allow,
               "DataWritingCommandExec", "WriteFilesExec")
def test_delta_write_empty_struct(spark_tmp_path):
    for name, expr in _DELTA_EMPTY_STRUCT_EXPRS:
        def write(spark, path, e=expr):
            # A failed Delta write may leave a log directory. Give each attempt a fresh path.
            spark.range(3).selectExpr("id", f"{e} AS c").write.format("delta").save(f"{path}/{uuid4()}")
        _assert_delta_empty_struct_write_error(
            write, f"{spark_tmp_path}/empty_struct_{name}", [delta_write_fallback_check])


@delta_lake
@allow_non_gpu(*delta_meta_allow, delta_write_fallback_allow, delta_optimized_write_fallback_allow,
               "CreateTableExec", "DataWritingCommandExec", "WriteFilesExec",
               "AtomicCreateTableAsSelectExec", "AppendDataExecV1", "AppendDataExec")
def test_delta_sql_write_empty_struct(spark_tmp_table_factory):
    for _, expr in _DELTA_EMPTY_STRUCT_EXPRS:
        _assert_delta_empty_struct_write_error(
            lambda spark, tbl, e=expr: spark.sql(
                f"CREATE TABLE {tbl} USING delta AS SELECT id, {e} AS c FROM range(3)"),
            spark_tmp_table_factory.get(),
            ["AtomicCreateTableAsSelectExec"])

        def setup_insert(spark, tbl, e=expr):
            schema = spark.range(1).selectExpr("id", f"{e} AS c").schema
            ddl = ", ".join(f"{field.name} {field.dataType.simpleString()}" for field in schema)
            spark.sql(f"CREATE TABLE {tbl} ({ddl}) USING delta")
        _assert_delta_empty_struct_write_error(
            lambda spark, tbl, e=expr: spark.sql(
                f"INSERT INTO {tbl} SELECT id, {e} AS c FROM range(3)"),
            spark_tmp_table_factory.get(),
            ["AppendDataExecV1", "AppendDataExec"],
            setup_func=setup_insert)


@delta_lake
@allow_non_gpu(*delta_meta_allow, "ExecutedCommandExec", "DataWritingCommandExec", "WriteFilesExec")
@pytest.mark.skipif(not is_oss_delta_lake_33_to_43(), reason="Requires OSS Delta dynamic overwrite")
def test_delta_dynamic_overwrite_empty_struct_schema_evolution(spark_tmp_path):
    base = spark_tmp_path + "/dynamic_overwrite"

    def setup(spark, path):
        (spark.range(4).selectExpr("id", "id % 2 AS p").write.format("delta")
         .option("delta.enableDeletionVectors", "false").partitionBy("p").save(path))

    def overwrite(spark, path, expr="if(id > 4, array(struct(), struct()), array())"):
        (spark.range(4, 8).selectExpr("id", "id % 2 AS p", f"{expr} AS extra")
         .writeTo(f"delta.`{path}`").option("mergeSchema", "true").overwritePartitions())

    _assert_delta_empty_struct_write_error(overwrite, base, ["ExecutedCommandExec"], setup)

    def check_unchanged(spark):
        for path in [base + "_cpu", base + "_gpu"]:
            assert spark.sql(f"DESCRIBE HISTORY delta.`{path}`").select("version").collect() == [(0,)]
            rows = read_delta_path(spark, path).orderBy("id").collect()
            assert rows == [(i, i % 2) for i in range(4)]

    with_cpu_session(check_unchanged, conf=_delta_confs)

    # A supported new column must still use the GPU dynamic overwrite command.
    valid = "array(named_struct('value', id))"
    with_cpu_session(lambda spark: overwrite(spark, base + "_cpu", valid), conf=_delta_confs)
    assert_rapids_delta_write(
        lambda spark: overwrite(spark, base + "_gpu", valid), conf=_delta_confs,
        expected_command="GpuDeltaDynamicPartitionOverwriteCommand")

    def check_evolved(spark):
        for path in [base + "_cpu", base + "_gpu"]:
            rows = read_delta_path(spark, path).orderBy("id").collect()
            assert rows == [(i, i % 2, [(i,)]) for i in range(4, 8)]

    with_cpu_session(check_evolved, conf=_delta_confs)


@delta_lake
@allow_non_gpu(*delta_meta_allow, "ExecutedCommandExec", "DataWritingCommandExec", "WriteFilesExec")
@pytest.mark.skipif(not is_oss_delta_lake_33_to_43(), reason="Requires OSS Delta dynamic overwrite")
def test_delta_dynamic_overwrite_legacy_timestamp_schema_evolution(spark_tmp_path):
    # The existing table has no timestamps. Only the new column requires non-UTC LEGACY fallback.
    conf = copy_and_update(_delta_confs, {
        "spark.sql.session.timeZone": "America/Los_Angeles",
        "spark.sql.parquet.datetimeRebaseModeInWrite": "LEGACY",
        "spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS",
    })

    cpu_path = spark_tmp_path + "/CPU"
    gpu_path = spark_tmp_path + "/GPU"

    def setup(spark):
        for path in (cpu_path, gpu_path):
            (spark.range(4).selectExpr("id", "id % 2 AS p").write.format("delta")
             .option("delta.enableDeletionVectors", "false").partitionBy("p").save(path))

    def overwrite(spark, path):
        (spark.range(4, 8).selectExpr("id", "id % 2 AS p", "TIMESTAMP '1500-01-01 00:01:02' AS ts")
         .writeTo(f"delta.`{path}`").option("mergeSchema", "true").overwritePartitions())

    with_cpu_session(setup, conf=conf)
    with_cpu_session(lambda spark: overwrite(spark, cpu_path), conf=conf)
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        with_gpu_session(lambda spark: overwrite(spark, gpu_path), conf=conf)
        plans = callback.getResultsWithTimeout(10000)
        assert any(plan.getClass().getSimpleName() == "ExecutedCommandExec" and
                   plan.cmd().getClass().getSimpleName() == "DeltaDynamicPartitionOverwriteCommand"
                   for plan in plans), "Expected dynamic partition overwrite to fall back to CPU"
    finally:
        callback.endCapture()

    def read(spark, path):
        return (read_delta_path(spark, path).selectExpr("id", "p", "unix_micros(ts)")
                .orderBy("id").collect())

    cpu_rows = with_cpu_session(lambda spark: read(spark, cpu_path), conf=conf)
    gpu_rows = with_cpu_session(lambda spark: read(spark, gpu_path), conf=conf)
    assert gpu_rows == cpu_rows


def _physical_parquet_schema(spark, table):
    file_path = spark.table(table).selectExpr("input_file_name() AS file").first().file
    jvm = spark.sparkContext._jvm
    reader = jvm.org.apache.parquet.hadoop.ParquetFileReader.open(
        spark.sparkContext._jsc.hadoopConfiguration(),
        jvm.org.apache.hadoop.fs.Path(jvm.java.net.URI(file_path)))
    try:
        return reader.getFooter().getFileMetaData().getSchema().toString()
    finally:
        reader.close()


def get_writer_with_deletion_vector_property_set(writer, enable_deletion_vectors):
    if supports_delta_lake_deletion_vectors():
        return writer.option("delta.enableDeletionVectors", str(enable_deletion_vectors).lower())
    return writer

def get_last_operation_metrics(path):
    from delta.tables import DeltaTable
    return with_cpu_session(lambda spark: DeltaTable.forPath(spark, path)\
                            .history(1)\
                            .selectExpr("operationMetrics")\
                            .head()[0])

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
def test_delta_write_statistics_quoted_column_names(spark_tmp_path):
    data_path = spark_tmp_path + "/QUOTED_COLUMN_STATISTICS"

    def write(spark, path):
        (spark.range(4).selectExpr(
            "id AS `key.id`", "named_struct('child.name', id + 1) AS `struct.value`",
            "id + 2 AS `tick``name`").coalesce(1).write.format("delta").save(path))

    assert_gpu_and_cpu_writes_are_equal_collect(write, read_delta_path, data_path,
                                               conf=_delta_confs)
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu("CreateTableExec", "ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(
    not (is_oss_delta_lake_33_to_43() or is_databricks173_or_later()),
    reason="Explicit statistics columns require OSS Delta 3.3+ or DBR 17.3+")
@pytest.mark.parametrize("column_mapping", [None, "name"], ids=["no_mapping", "name_mapping"])
@pytest.mark.parametrize("stats_columns,whole_struct", [
    pytest.param("NeStEd.HiGh,SeLeCtEd,nEsTeD.LoW", False, id="nested_paths"),
    pytest.param("NeStEd,SeLeCtEd", True, id="whole_struct"),
])
def test_delta_write_explicit_stats_columns(
        spark_tmp_path, column_mapping, stats_columns, whole_struct):
    data_path = spark_tmp_path + "/EXPLICIT_COLUMN_STATISTICS"
    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
    })
    properties = [
        f"'delta.dataSkippingStatsColumns' = '{stats_columns}'",
        "'delta.dataSkippingNumIndexedCols' = '1'",
    ]
    if column_mapping is not None:
        properties.append(f"'delta.columnMapping.mode' = '{column_mapping}'")
    property_sql = ", ".join(properties)

    def write(spark, path):
        spark.sql(
            f"CREATE TABLE delta.`{path}` ("
            "first BIGINT, selected BIGINT, "
            "nested STRUCT<low: BIGINT, high: BIGINT, ignored: BIGINT, flag: BOOLEAN>) "
            f"USING DELTA TBLPROPERTIES ({property_sql})").collect()
        spark.sql(
            f"INSERT INTO delta.`{path}` "
            "SELECT /*+ COALESCE(1) */ id AS first, id + 1000L AS selected, "
            "named_struct("
            "'low', IF(id = 0, CAST(NULL AS BIGINT), id + 2000L), "
            "'high', id + 3000L, 'ignored', id + 4000L, 'flag', id % 2 = 0) AS nested "
            "FROM range(60)").collect()

    def check_plan(callback, plans):
        assert len(plans) > 0, "No execution plans captured for explicit stats write"
        assert any(callback.contains(plan, "GpuRapidsDeltaWriteExec") for plan in plans), \
            "Explicit stats write did not execute GpuRapidsDeltaWriteExec"
        assert not any(callback.didFallBack(plan, "RapidsDeltaWriteExec") for plan in plans), \
            "Explicit stats write fell back to CPU RapidsDeltaWriteExec"

    assert_gpu_and_cpu_writes_are_equal_collect(
        write, read_delta_path, data_path, conf=conf,
        expected_command="GpuAppendDataExecV1",
        required_gpu_classes=["GpuRapidsDeltaWriteExec"],
        plan_assertion=check_plan)

    def check(spark):
        def normalize_values(values, schema):
            fields_by_physical_name = {
                field.metadata.get("delta.columnMapping.physicalName", field.name): field
                for field in schema.fields
            }
            normalized = {}
            for physical_name, value in values.items():
                field = fields_by_physical_name.get(physical_name)
                if field is None:
                    normalized[physical_name] = value
                else:
                    if isinstance(value, dict) and isinstance(field.dataType, StructType):
                        value = normalize_values(value, field.dataType)
                    normalized[field.name] = value
            return normalized

        def read_stats(path):
            logs = read_delta_logs(spark, path + "/_delta_log/*.json")
            metadata_actions = [
                action["metaData"]
                for _, actions in sorted(logs.items())
                for action in actions
                if "metaData" in action
            ]
            assert metadata_actions
            schema = StructType.fromJson(json.loads(metadata_actions[-1]["schemaString"]))
            stats = []
            for actions in logs.values():
                for action in actions:
                    if "add" not in action:
                        continue
                    file_stats = json.loads(action["add"]["stats"])
                    for key in ("minValues", "maxValues", "nullCount"):
                        file_stats[key] = normalize_values(file_stats[key], schema)
                    stats.append(file_stats)
            return sorted(stats, key=lambda value: json.dumps(value, sort_keys=True))

        cpu_stats = read_stats(data_path + "/CPU")
        gpu_stats = read_stats(data_path + "/GPU")
        assert cpu_stats == gpu_stats
        assert len(gpu_stats) == 1
        file_stats = gpu_stats[0]
        expected_min_values = {
            "selected": 1000,
            "nested": {"low": 2001, "high": 3000},
        }
        expected_max_values = {
            "selected": 1059,
            "nested": {"low": 2059, "high": 3059},
        }
        expected_null_count = {
            "selected": 0,
            "nested": {"low": 1, "high": 0},
        }
        if whole_struct:
            expected_min_values["nested"]["ignored"] = 4000
            expected_max_values["nested"]["ignored"] = 4059
            expected_null_count["nested"].update({"ignored": 0, "flag": 0})
        assert file_stats["minValues"] == expected_min_values
        assert file_stats["maxValues"] == expected_max_values
        assert file_stats["nullCount"] == expected_null_count

    with_cpu_session(check, conf=conf)


@allow_non_gpu("CreateTableExec", "ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(
    not (is_oss_delta_lake_33_to_43() or is_databricks173_or_later()),
    reason="Missing struct statistics coverage requires OSS Delta 3.3+ or DBR 17.3+")
@pytest.mark.parametrize("stats_property,include_first", [
    pytest.param(
        "'delta.dataSkippingNumIndexedCols' = '4'",
        True,
        id="indexed_columns"),
    pytest.param(
        "'delta.dataSkippingStatsColumns' = 'a,nested', "
        "'delta.dataSkippingNumIndexedCols' = '1'",
        False,
        id="explicit_columns"),
])
def test_delta_write_missing_struct_stats_column(spark_tmp_path, stats_property, include_first):
    data_path = spark_tmp_path + "/MISSING_STRUCT_COLUMN_STATISTICS"
    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.stats.collect.using.tableSchema": "true",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
    })

    def write(spark, path):
        spark.sql(
            f"CREATE TABLE delta.`{path}` ("
            "first BIGINT, a BIGINT, nested STRUCT<low: BIGINT, high: BIGINT>) "
            f"USING DELTA TBLPROPERTIES ({stats_property})").collect()
        (spark.range(5).selectExpr("id + 100L AS first", "id AS a").coalesce(1)
         .write.format("delta").mode("append").save(path))

    def check_missing_struct_plan(callback, plans):
        assert len(plans) > 0, "No execution plans captured for missing struct stats write"
        assert any(callback.contains(plan, "GpuRapidsDeltaWriteExec") for plan in plans), \
            "Missing struct stats write did not execute GpuRapidsDeltaWriteExec"
        assert not any(callback.didFallBack(plan, "RapidsDeltaWriteExec") for plan in plans), \
            "Missing struct stats write fell back to CPU RapidsDeltaWriteExec"

    assert_gpu_and_cpu_writes_are_equal_collect(
        write, read_delta_path, data_path, conf=conf,
        required_gpu_classes=["GpuRapidsDeltaWriteExec"],
        plan_assertion=check_missing_struct_plan)

    def check(spark):
        assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path)
        logs = read_delta_logs(spark, data_path + "/GPU/_delta_log/*.json")
        stats = [
            json.loads(action["add"]["stats"])
            for actions in logs.values()
            for action in actions
            if "add" in action
        ]
        assert len(stats) == 1
        assert stats[0]["numRecords"] == 5
        expected_min_values = {"a": 0}
        expected_max_values = {"a": 4}
        expected_null_count = {
            "a": 0,
            "nested": {"low": 5, "high": 5},
        }
        if include_first:
            expected_min_values["first"] = 100
            expected_max_values["first"] = 104
            expected_null_count["first"] = 0
        assert stats[0]["minValues"] == expected_min_values
        assert stats[0]["maxValues"] == expected_max_values
        assert stats[0]["nullCount"] == expected_null_count

    with_cpu_session(check, conf=conf)


@allow_non_gpu("CreateTableExec", "ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(
    not (is_oss_delta_lake_33_to_43() or is_databricks173_or_later()),
    reason="Explicit statistics columns require OSS Delta 3.3+ or DBR 17.3+")
@pytest.mark.parametrize("edge_case", ["empty_list", "parent_child_overlap"])
def test_delta_write_explicit_stats_columns_edge_cases(spark_tmp_path, edge_case):
    data_path = spark_tmp_path + f"/EXPLICIT_STATS_EDGE_{edge_case}"
    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
    })
    if edge_case == "empty_list":
        stats_props = (
            "'delta.dataSkippingStatsColumns' = '', "
            "'delta.dataSkippingNumIndexedCols' = '2'"
        )
    else:
        stats_props = (
            "'delta.dataSkippingStatsColumns' = 'NeStEd.LoW,nEsTeD', "
            "'delta.dataSkippingNumIndexedCols' = '1'"
        )

    def write(spark, path):
        spark.sql(
            f"CREATE TABLE delta.`{path}` ("
            "first BIGINT, nested STRUCT<low: BIGINT, high: BIGINT, flag: BOOLEAN>) "
            f"USING DELTA TBLPROPERTIES ({stats_props})").collect()
        (spark.range(4)
         .selectExpr(
             "id + 100L AS first",
             "named_struct('low', id, 'high', id + 10L, 'flag', id % 2 = 0) AS nested")
         .coalesce(1).write.format("delta").mode("append").save(path))

    def check_edge_case_plan(callback, plans):
        assert len(plans) > 0, f"No execution plans captured for {edge_case}"
        assert any(callback.contains(plan, "GpuRapidsDeltaWriteExec") for plan in plans), \
            f"{edge_case} did not execute GpuRapidsDeltaWriteExec"
        assert not any(callback.didFallBack(plan, "RapidsDeltaWriteExec") for plan in plans), \
            f"{edge_case} fell back to CPU RapidsDeltaWriteExec"

    assert_gpu_and_cpu_writes_are_equal_collect(
        write, read_delta_path, data_path, conf=conf,
        required_gpu_classes=["GpuRapidsDeltaWriteExec"],
        plan_assertion=check_edge_case_plan)

    def check(spark):
        assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path)
        logs = read_delta_logs(spark, data_path + "/GPU/_delta_log/*.json")
        stats = [
            json.loads(action["add"]["stats"])
            for actions in logs.values()
            for action in actions
            if "add" in action
        ]
        assert len(stats) == 1
        file_stats = stats[0]
        assert file_stats["numRecords"] == 4
        if edge_case == "empty_list":
            for key in ("minValues", "maxValues", "nullCount"):
                assert key not in file_stats
        else:
            assert file_stats["minValues"] == {"nested": {"low": 0}}
            assert file_stats["maxValues"] == {"nested": {"low": 3}}
            assert file_stats["nullCount"] == {"nested": {"low": 0}}

    with_cpu_session(check, conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(
    not is_databricks173_or_later(),
    reason="DBR CPU/GPU parity for physical-name collision requires DBR 17.3+")
def test_delta_write_explicit_stats_columns_physical_name_collision(spark_tmp_path):
    data_path = spark_tmp_path + "/EXPLICIT_STATS_PHYSICAL_COLLISION"
    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
    })

    def init_table(spark, path):
        spark.sql(
            f"CREATE TABLE delta.`{path}` (a BIGINT, b BIGINT) USING DELTA "
            "TBLPROPERTIES ('delta.columnMapping.mode' = 'name')").collect()
        logs = read_delta_logs(spark, path + "/_delta_log/*.json")
        metadata = [
            action["metaData"]
            for _, actions in sorted(logs.items())
            for action in actions
            if "metaData" in action
        ][-1]
        schema = json.loads(metadata["schemaString"])
        phys_a = schema["fields"][0]["metadata"]["delta.columnMapping.physicalName"]
        spark.sql(f"ALTER TABLE delta.`{path}` RENAME COLUMN a TO old_a").collect()
        spark.sql(f"ALTER TABLE delta.`{path}` ADD COLUMNS (`{phys_a}` BIGINT)").collect()
        spark.sql(
            f"ALTER TABLE delta.`{path}` SET TBLPROPERTIES ("
            f"'delta.dataSkippingStatsColumns' = '`{phys_a}`', "
            "'delta.dataSkippingNumIndexedCols' = '1')").collect()
        return phys_a

    def setup(spark):
        return (
            init_table(spark, data_path + "/CPU"),
            init_table(spark, data_path + "/GPU"),
        )

    cpu_phys_a, gpu_phys_a = with_cpu_session(setup, conf=conf)

    def append(spark, path, colliding_name):
        (spark.range(3)
         .selectExpr(f"id AS old_a", "id + 10L AS b", f"id + 100L AS `{colliding_name}`")
         .coalesce(1).write.format("delta").mode("append").save(path))

    with_cpu_session(lambda spark: append(spark, data_path + "/CPU", cpu_phys_a), conf=conf)
    assert_rapids_delta_write(
        lambda spark: append(spark, data_path + "/GPU", gpu_phys_a),
        conf=conf,
        require_non_empty=True,
        required_gpu_classes=["GpuRapidsDeltaWriteExec"],
        forbidden_cpu_fallback_classes=["RapidsDeltaWriteExec"])

    def check(spark):
        def read_logical_stats(path):
            logs = read_delta_logs(spark, path + "/_delta_log/*.json")
            metadata = [
                action["metaData"]
                for _, actions in sorted(logs.items())
                for action in actions
                if "metaData" in action
            ][-1]
            schema = json.loads(metadata["schemaString"])
            phys_to_logical = {
                f["metadata"]["delta.columnMapping.physicalName"]: f["name"]
                for f in schema["fields"]
            }
            adds = [
                json.loads(action["add"]["stats"])
                for actions in logs.values()
                for action in actions
                if "add" in action
            ]
            assert len(adds) == 1
            st = adds[0]
            return {
                key: {phys_to_logical[k]: v for k, v in st[key].items()}
                for key in ("minValues", "maxValues", "nullCount")
            }

        cpu_stats = read_logical_stats(data_path + "/CPU")
        gpu_stats = read_logical_stats(data_path + "/GPU")
        assert cpu_stats == {
            "minValues": {cpu_phys_a: 100},
            "maxValues": {cpu_phys_a: 102},
            "nullCount": {cpu_phys_a: 0},
        }
        assert gpu_stats == {
            "minValues": {gpu_phys_a: 100},
            "maxValues": {gpu_phys_a: 102},
            "nullCount": {gpu_phys_a: 0},
        }
        cpu_rows = sorted(
            (r["old_a"], r["b"], r[cpu_phys_a])
            for r in read_delta_path(spark, data_path + "/CPU").collect())
        gpu_rows = sorted(
            (r["old_a"], r["b"], r[gpu_phys_a])
            for r in read_delta_path(spark, data_path + "/GPU").collect())
        assert cpu_rows == gpu_rows

    with_cpu_session(check, conf=conf)


@allow_non_gpu("CreateTableExec", "ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(
    not (is_oss_delta_lake_33_to_43() or is_databricks173_or_later()),
    reason="Explicit statistics columns require OSS Delta 3.3+ or DBR 17.3+")
def test_delta_write_explicit_stats_columns_type_widening(spark_tmp_path):
    data_path = spark_tmp_path + "/EXPLICIT_STATS_TYPE_WIDENING"
    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
    })

    def write(spark, path):
        spark.sql(
            f"CREATE TABLE delta.`{path}` (first BIGINT, a INT) USING DELTA TBLPROPERTIES ("
            "'delta.enableDeletionVectors' = 'false', "
            "'delta.dataSkippingStatsColumns' = 'a', "
            "'delta.dataSkippingNumIndexedCols' = '1')").collect()
        (spark.range(5)
         .selectExpr("id AS first", "CAST(id AS SMALLINT) AS a")
         .coalesce(1).write.format("delta").mode("append").save(path))

    def check_plan(callback, plans):
        assert len(plans) > 0, "No execution plans captured for widening explicit stats write"
        assert any(callback.contains(plan, "GpuRapidsDeltaWriteExec") for plan in plans), \
            "Widening explicit stats write did not execute GpuRapidsDeltaWriteExec"
        assert not any(callback.didFallBack(plan, "RapidsDeltaWriteExec") for plan in plans), \
            "Widening explicit stats write fell back to CPU RapidsDeltaWriteExec"

    assert_gpu_and_cpu_writes_are_equal_collect(
        write, read_delta_path, data_path, conf=conf,
        required_gpu_classes=["GpuRapidsDeltaWriteExec"],
        plan_assertion=check_plan)

    def check(spark):
        assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path)
        logs = read_delta_logs(spark, data_path + "/GPU/_delta_log/*.json")
        stats = [
            json.loads(action["add"]["stats"])
            for actions in logs.values()
            for action in actions
            if "add" in action
        ]
        assert len(stats) == 1
        assert stats[0]["numRecords"] == 5
        assert stats[0]["minValues"] == {"a": 0}
        assert stats[0]["maxValues"] == {"a": 4}
        assert stats[0]["nullCount"] == {"a": 0}

    with_cpu_session(check, conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(
    not (is_oss_delta_lake_33_to_43() or is_databricks173_or_later()),
    reason="Explicit statistics columns require OSS Delta 3.3+ or DBR 17.3+")
def test_delta_write_explicit_stats_columns_leftover_physical_name(spark_tmp_path):
    data_path = spark_tmp_path + "/EXPLICIT_STATS_LEFTOVER_PHYSICAL_NAME"
    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
    })

    def init_table(spark, path):
        spark.sql(
            f"CREATE TABLE delta.`{path}` (first BIGINT, a BIGINT) USING DELTA TBLPROPERTIES ("
            "'delta.dataSkippingStatsColumns' = 'a', "
            "'delta.dataSkippingNumIndexedCols' = '1')").collect()
        log_uri = path + "/_delta_log/00000000000000000000.json"
        logs = read_delta_logs(spark, log_uri)
        assert len(logs) == 1
        actions = next(iter(logs.values()))
        patched = False
        for action in actions:
            if "metaData" in action:
                schema = json.loads(action["metaData"]["schemaString"])
                for field in schema["fields"]:
                    if field["name"] == "a":
                        field.setdefault("metadata", {})[
                            "delta.columnMapping.physicalName"] = "col-leftover"
                        patched = True
                action["metaData"]["schemaString"] = json.dumps(schema, separators=(",", ":"))
        assert patched
        rewritten = "\n".join(
            json.dumps(action, separators=(",", ":")) for action in actions) + "\n"
        jvm = spark.sparkContext._jvm
        hadoop_path = jvm.org.apache.hadoop.fs.Path(log_uri)
        fs = hadoop_path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
        output = fs.create(hadoop_path, True)
        try:
            output.write(bytearray(rewritten, "utf-8"))
        finally:
            output.close()
        if is_databricks_runtime():
            jvm.com.databricks.sql.transaction.tahoe.DeltaLog.clearCache()
        else:
            jvm.org.apache.spark.sql.delta.DeltaLog.clearCache()

    def setup(spark):
        init_table(spark, data_path + "/CPU")
        init_table(spark, data_path + "/GPU")

    with_cpu_session(setup, conf=conf)

    def append(spark, path):
        (spark.range(5)
         .selectExpr("id + 100L AS first", "id AS a")
         .coalesce(1).write.format("delta").mode("append").save(path))

    with_cpu_session(lambda spark: append(spark, data_path + "/CPU"), conf=conf)
    assert_rapids_delta_write(
        lambda spark: append(spark, data_path + "/GPU"),
        conf=conf,
        require_non_empty=True,
        required_gpu_classes=["GpuRapidsDeltaWriteExec"],
        forbidden_cpu_fallback_classes=["RapidsDeltaWriteExec"])

    def check(spark):
        assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path)
        logs = read_delta_logs(spark, data_path + "/GPU/_delta_log/*.json")
        stats = [
            json.loads(action["add"]["stats"])
            for actions in logs.values()
            for action in actions
            if "add" in action
        ]
        assert len(stats) == 1
        file_stats = stats[0]
        assert file_stats["numRecords"] == 5
        assert list(file_stats["minValues"].values()) == [0]
        assert list(file_stats["maxValues"].values()) == [4]
        assert list(file_stats["nullCount"].values()) == [0]
        cpu_filtered = spark.sql(
            f"SELECT COUNT(*) FROM delta.`{data_path}/CPU` WHERE a = 3").collect()
        gpu_filtered = spark.sql(
            f"SELECT COUNT(*) FROM delta.`{data_path}/GPU` WHERE a = 3").collect()
        assert cpu_filtered == [(1,)]
        assert gpu_filtered == [(1,)]

    with_cpu_session(check, conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(
    not (is_oss_delta_lake_33_to_43() or is_databricks173_or_later()),
    reason="Explicit statistics columns require OSS Delta 3.3+ or DBR 17.3+")
@pytest.mark.parametrize("dml_op", ["update", "delete", "merge", "optimize"])
def test_delta_dml_explicit_stats_columns(spark_tmp_path, dml_op):
    data_path = spark_tmp_path + f"/EXPLICIT_STATS_DML_{dml_op}"
    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.properties.defaults.autoOptimize.autoCompact": "false",
        "spark.databricks.delta.update.enableForceBackgroundAutoCompact": "false",
        "spark.databricks.delta.delete.enableForceBackgroundAutoCompact": "false",
        "spark.rapids.sql.command.UpdateCommand": "true",
        "spark.rapids.sql.command.UpdateCommandEdge": "true",
        "spark.rapids.sql.command.DeleteCommand": "true",
        "spark.rapids.sql.command.DeleteCommandEdge": "true",
        "spark.rapids.sql.command.MergeIntoCommand": "true",
        "spark.rapids.sql.command.MergeIntoCommandEdge": "true",
        "spark.rapids.sql.delta.lowShuffleMerge.enabled": "false",
        "spark.rapids.sql.command.OptimizeTableCommand": "true",
        "spark.rapids.sql.command.OptimizeTableCommandEdge": "true",
    })
    if dml_op == "merge" and is_spark_400_or_later():
        # Match delta_lake_merge_test.py until AQE MERGE support is resolved.
        conf["spark.sql.adaptive.enabled"] = "false"
    dv_prop = ", 'delta.enableDeletionVectors' = 'false'" \
        if supports_delta_lake_deletion_vectors() else ""

    def setup_table(spark, path):
        spark.sql(
            f"CREATE TABLE delta.`{path}` ("
            "first BIGINT, a BIGINT, nested STRUCT<low: BIGINT, high: BIGINT>) "
            "USING DELTA TBLPROPERTIES ("
            "'delta.dataSkippingStatsColumns' = 'a,nested', "
            f"'delta.dataSkippingNumIndexedCols' = '1'{dv_prop})").collect()
        batches = [(0, 3), (3, 5)] if dml_op == "optimize" else [(0, 5)]
        for start, end in batches:
            (spark.range(start, end)
             .selectExpr(
                 "id + 100L AS first",
                 "id AS a",
                 "named_struct('low', id + 10L, 'high', id + 20L) AS nested")
             .coalesce(1).write.format("delta").mode("append").save(path))

    with_cpu_session(lambda spark: (
        setup_table(spark, data_path + "/CPU"),
        setup_table(spark, data_path + "/GPU"),
    ), conf=conf)

    def run_dml(spark, path):
        if dml_op == "update":
            spark.sql(f"UPDATE delta.`{path}` SET a = a + 50 WHERE first >= 100").collect()
        elif dml_op == "delete":
            spark.sql(f"DELETE FROM delta.`{path}` WHERE first = 100").collect()
        elif dml_op == "merge":
            spark.sql(
                f"MERGE INTO delta.`{path}` t "
                "USING (SELECT 101L AS first, 99L AS a) s "
                "ON t.first = s.first "
                "WHEN MATCHED THEN UPDATE SET t.a = s.a").collect()
        else:
            spark.sql(f"OPTIMIZE delta.`{path}`").collect()

    if dml_op == "update":
        expected_command = "GpuUpdateCommand"
    elif dml_op == "delete":
        expected_command = "GpuDeleteCommand"
    elif dml_op == "merge":
        if is_supported_oss_delta_lake_43():
            expected_command = "GpuMergeIntoCommand43x"
        elif is_oss_delta_lake_42():
            expected_command = "GpuMergeIntoCommand42x"
        else:
            expected_command = "GpuMergeIntoCommand"
    else:
        expected_command = "GpuOptimizeTableCommandEdge" \
            if is_databricks173_or_later() else "GpuOptimizeTableCommand"

    def check_dml_plan(callback, plans):
        assert len(plans) > 0, f"No execution plans captured for {dml_op}"
        assert any(callback.contains(plan, "GpuRapidsDeltaWriteExec") for plan in plans), \
            f"{dml_op} did not execute GpuRapidsDeltaWriteExec"
        assert not any(callback.didFallBack(plan, "RapidsDeltaWriteExec") for plan in plans), \
            f"{dml_op} fell back to CPU RapidsDeltaWriteExec"
        if dml_op == "optimize":
            assert not any(
                callback.contains(plan, "GpuDataWritingCommandExec") or
                callback.didFallBack(plan, "DataWritingCommandExec")
                for plan in plans), \
                "OPTIMIZE used native DataWritingCommandExec instead of GPU transaction writer"

    assert_gpu_and_cpu_writes_are_equal_collect(
        run_dml, read_delta_path, data_path, conf=conf,
        expected_command=expected_command,
        required_gpu_classes=["GpuRapidsDeltaWriteExec"],
        plan_assertion=check_dml_plan)

    def check(spark):
        def summarize_latest_adds(path):
            logs = read_delta_logs(spark, path + "/_delta_log/*.json")
            latest_version = max(logs.keys())
            adds = [
                json.loads(action["add"]["stats"])
                for action in logs[latest_version]
                if "add" in action
            ]
            assert adds
            for st in adds:
                for key in ("minValues", "maxValues", "nullCount"):
                    assert set(st[key].keys()) == {"a", "nested"}
                    assert set(st[key]["nested"].keys()) == {"low", "high"}
            return {
                "numRecords": sum(st["numRecords"] for st in adds),
                "min_a": min(st["minValues"]["a"] for st in adds),
                "max_a": max(st["maxValues"]["a"] for st in adds),
                "min_low": min(st["minValues"]["nested"]["low"] for st in adds),
                "max_low": max(st["maxValues"]["nested"]["low"] for st in adds),
                "min_high": min(st["minValues"]["nested"]["high"] for st in adds),
                "max_high": max(st["maxValues"]["nested"]["high"] for st in adds),
                "null_a": sum(st["nullCount"]["a"] for st in adds),
                "null_low": sum(st["nullCount"]["nested"]["low"] for st in adds),
                "null_high": sum(st["nullCount"]["nested"]["high"] for st in adds),
            }

        assert summarize_latest_adds(data_path + "/GPU") == \
            summarize_latest_adds(data_path + "/CPU")

    with_cpu_session(check, conf=conf)


def _create_table(spark, path, schema, partitioned_by=None, enable_deletion_vectors=False):
    q = f"CREATE TABLE delta.`{path}` ({schema}) USING DELTA"
    if partitioned_by:
        q += f" PARTITIONED BY ({partitioned_by})"

    if supports_delta_lake_deletion_vectors():
        q += " TBLPROPERTIES ('delta.enableDeletionVectors' = {})".format(str(enable_deletion_vectors).lower())
    spark.sql(q)

def _create_cpu_gpu_tables(spark, path, schema, partitioned_by=None, enable_deletion_vectors=False):
    _create_table(spark, path + "/CPU", schema, partitioned_by, enable_deletion_vectors)
    _create_table(spark, path + "/GPU", schema, partitioned_by, enable_deletion_vectors)

def _assert_sql(data_path, confs, query):
    def do_sql(spark, q): spark.sql(q)
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: do_sql(spark, query.format(path=path)),
        read_delta_path,
        data_path,
        confs)


TYPE_WIDENING_CASES = [
    pytest.param(
        "INT",
        "BIGINT",
        "(1L, CAST(NULL AS INT)), (2L, -2147483648), (3L, -1), (4L, 2147483647)",
        "(5L, CAST(NULL AS BIGINT)), (6L, CAST(-2147483649 AS BIGINT)), "
        "(7L, CAST(2147483648 AS BIGINT)), (8L, CAST(2147483649 AS BIGINT))",
        id="int_to_bigint"),
    pytest.param(
        "FLOAT",
        "DOUBLE",
        "(1L, CAST(NULL AS FLOAT)), (2L, CAST(-1.25 AS FLOAT)), "
        "(3L, CAST('NaN' AS FLOAT)), (4L, CAST(3.4028235E38 AS FLOAT))",
        "(5L, CAST(NULL AS DOUBLE)), (6L, CAST(-16777217.25 AS DOUBLE)), "
        "(7L, CAST('NaN' AS DOUBLE)), (8L, CAST(-3.4028236E38 AS DOUBLE)), "
        "(9L, CAST(3.4028236E38 AS DOUBLE))",
        id="float_to_double"),
]


def _setup_type_widened_table(spark, path, source_type, target_type, initial_rows):
    _create_table(spark, path, f"id BIGINT, value {source_type}")
    spark.sql(f"INSERT INTO delta.`{path}` VALUES {initial_rows}")
    spark.sql(
        f"ALTER TABLE delta.`{path}` SET TBLPROPERTIES ('delta.enableTypeWidening' = 'true')")
    spark.sql(f"ALTER TABLE delta.`{path}` ALTER COLUMN value TYPE {target_type}")


def _insert_type_widened_rows(spark, path, appended_rows):
    spark.sql(f"INSERT INTO delta.`{path}` VALUES {appended_rows}")


# Collecting rows still goes through ColumnarToRowExec after the Delta scan.
@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_spark_400_or_later(),
                    reason="Delta type widening ALTER COLUMN requires Delta 4.0+")
@pytest.mark.parametrize(
    "source_type,target_type,initial_rows,appended_rows",
    TYPE_WIDENING_CASES)
def test_delta_type_widening_read_round_trip(
        spark_tmp_path, source_type, target_type, initial_rows, appended_rows):
    data_path = spark_tmp_path + "/DELTA_DATA"

    def setup_table(spark):
        _setup_type_widened_table(spark, data_path, source_type, target_type, initial_rows)
        _insert_type_widened_rows(spark, data_path, appended_rows)

    with_cpu_session(setup_table, conf=writer_confs)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql(
            f"SELECT id, value, typeof(value) AS value_type "
            f"FROM delta.`{data_path}` ORDER BY id"),
        conf=_delta_confs)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_spark_400_or_later(),
                    reason="Delta type widening ALTER COLUMN requires Delta 4.0+")
@pytest.mark.parametrize(
    "source_type,target_type,initial_rows,appended_rows",
    TYPE_WIDENING_CASES)
def test_delta_write_round_trip_after_type_widening(
        spark_tmp_path, source_type, target_type, initial_rows, appended_rows):
    data_path = spark_tmp_path + "/DELTA_DATA"

    def setup_tables(spark):
        for path in [data_path + "/CPU", data_path + "/GPU"]:
            _setup_type_widened_table(spark, path, source_type, target_type, initial_rows)

    def do_insert(spark, path):
        _insert_type_widened_rows(spark, path, appended_rows)

    with_cpu_session(setup_tables, conf=writer_confs)
    assert_gpu_and_cpu_writes_are_equal_collect(
        do_insert,
        lambda spark, path: spark.sql(
            f"SELECT id, value, typeof(value) AS value_type "
            f"FROM delta.`{path}` ORDER BY id"),
        data_path,
        conf=_delta_confs)
    # DBR 17.3 may produce different add-file action counts for CPU and GPU writes.
    # The row-level assertion above is the stable behavior check for this type-widening case.
    if not is_databricks173_or_later():
        with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(), reason="DBR 17.3 Delta write AQE planning")
@pytest.mark.parametrize("aqe_enabled", [False, True], ids=idfn)
@pytest.mark.parametrize("empty_input", [False, True], ids=idfn)
def test_delta_db173_path_write_aqe_gpu_stub(spark_tmp_path, aqe_enabled, empty_input):
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf, {
        "spark.sql.adaptive.enabled": str(aqe_enabled).lower(),
        "spark.sql.classic.shuffleDependency.fileCleanup.enabled": "true",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
    })
    cpu_path = spark_tmp_path + "/CPU"
    gpu_path = spark_tmp_path + "/GPU"
    source_path = spark_tmp_path + "/SOURCE"
    row_count = 0 if empty_input else 4096
    # Parquet reads provide nullable columns, matching GPU output nullability even when
    # Spark's test-mode query-planning validation is enabled.
    with_cpu_session(
        lambda spark: spark.range(row_count).selectExpr(
            "id", "CAST(id % 4 AS INT) AS part", "concat('value-', id) AS value")
            .write.parquet(source_path), conf=conf)

    def write_delta(spark, path):
        spark.read.parquet(source_path).repartition(4, "part").write.format("delta") \
            .option("delta.enableDeletionVectors", "false").save(path)

    with_cpu_session(lambda spark: write_delta(spark, cpu_path), conf=conf)
    # Inspect the write's own AQE context so metadata queries cannot satisfy these checks.
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        with_gpu_session(lambda spark: write_delta(spark, gpu_path), conf=conf)
        plans = callback.getResultsWithTimeout(10000)
        assert len(plans) > 0, "No execution plans captured for Delta write"
        writes = [node for plan in plans for node in collect_plan_nodes(plan)
                  if node.getClass().getSimpleName() == "GpuRapidsDeltaWriteExec"]
        assert writes, "GpuRapidsDeltaWriteExec was not executed"
        # Default capture must still count one write once; final writer plans are opt-in.
        assert len(writes) == 1, "Default capture recorded the same Delta write twice"
        assert not any(callback.didFallBack(plan, "RapidsDeltaWriteExec") for plan in plans), \
            "Delta write used CPU RapidsDeltaWriteExec"
        if aqe_enabled:
            adaptive_plans = [node for write in writes for node in collect_plan_nodes(write)
                              if node.getClass().getSimpleName() == "AdaptiveSparkPlanExec"]
            if not empty_input:
                assert adaptive_plans, "Delta write did not execute an adaptive child"
            for adaptive in adaptive_plans:
                assert adaptive.context().qe().shuffleCleanupMode().toString() == \
                    "RemoveShuffleFiles", "Delta write did not preserve shuffle cleanup mode"
    finally:
        callback.endCapture()

    def read_rows(spark, path):
        return [tuple(row) for row in spark.read.format("delta").load(path)
                .orderBy("id").collect()]

    cpu_rows = with_cpu_session(lambda spark: read_rows(spark, cpu_path), conf=conf)
    gpu_rows = with_cpu_session(lambda spark: read_rows(spark, gpu_path), conf=conf)
    assert_equal(cpu_rows, gpu_rows)
    assert_equal(gpu_rows, [(i, i % 4, f"value-{i}") for i in range(row_count)])
    for path in (cpu_path, gpu_path):
        assert int(get_last_operation_metrics(path)["numOutputRows"]) == row_count


@allow_non_gpu("RapidsDeltaWriteExec", *delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(), reason="DBR 17.3 Delta write AQE planning")
@pytest.mark.parametrize("aqe_enabled", [False, True], ids=idfn)
def test_delta_db173_path_write_metadata_query_fallback(spark_tmp_path, aqe_enabled):
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf, {
        "spark.sql.adaptive.enabled": str(aqe_enabled).lower(),
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
    })
    source_path = spark_tmp_path + "/SOURCE"
    cpu_path = spark_tmp_path + "/CPU"
    gpu_path = spark_tmp_path + "/GPU"
    with_cpu_session(
        lambda spark: spark.range(1).coalesce(1).write.format("delta")
            .option("delta.enableDeletionVectors", "false").save(source_path), conf=conf)

    def write_metadata(spark, path):
        # Reading Delta log JSON deliberately triggers whole-plan metadata fallback.
        spark.read.schema("add STRUCT<path: STRING>") \
            .json(source_path + "/_delta_log/*.json").select("add.path") \
            .where(f.col("path").isNotNull()).repartition(2).write.format("delta") \
            .option("delta.enableDeletionVectors", "false").save(path)

    with_cpu_session(lambda spark: write_metadata(spark, cpu_path), conf=conf)
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        with_gpu_session(lambda spark: write_metadata(spark, gpu_path), conf=conf)
        plans = callback.getResultsWithTimeout(10000)
        assert len(plans) > 0, "No execution plans captured for metadata write"
        assert any(callback.didFallBack(plan, "RapidsDeltaWriteExec") for plan in plans), \
            "Metadata write did not retain CPU RapidsDeltaWriteExec"
        assert not any(callback.contains(plan, "GpuRapidsDeltaWriteExec") for plan in plans), \
            "Metadata write incorrectly converted its Delta write placeholder to GPU"
    finally:
        callback.endCapture()

    def read_rows(spark, path):
        return spark.read.format("delta").load(path).collect()

    cpu_rows = with_cpu_session(lambda spark: read_rows(spark, cpu_path), conf=conf)
    gpu_rows = with_cpu_session(lambda spark: read_rows(spark, gpu_path), conf=conf)
    assert_equal(cpu_rows, gpu_rows)
    assert len(gpu_rows) == 1 and gpu_rows[0].path, "Expected one nonempty add-file path"


@allow_non_gpu(delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("disable_conf",
                         [{"spark.rapids.sql.format.delta.write.enabled": "false"},
                          {"spark.rapids.sql.format.parquet.enabled": "false"},
                          {"spark.rapids.sql.format.parquet.write.enabled": "false"}], ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_delta_write_disabled_fallback(spark_tmp_path, disable_conf, enable_deletion_vectors):
    data_path = spark_tmp_path + "/DELTA_DATA"
    assert_gpu_fallback_write(
        lambda spark, path: get_writer_with_deletion_vector_property_set(
            unary_op_df(spark, int_gen).coalesce(1).write.format("delta"), enable_deletion_vectors).save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        delta_write_fallback_check,
        conf=copy_and_update(writer_confs, disable_conf))


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec",
               "AtomicReplaceTableAsSelectExec", "OverwriteByExpressionExecV1", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="Materialized partition columns were added in OSS Delta 4.3")
@pytest.mark.parametrize("write_mode,source", [
    ("append", "properties"), ("ctas", "properties"), ("rtas", "properties"),
    ("ctas", "options"), ("rtas", "options"),
    ("ctas", "mixed_case_options"), ("rtas", "mixed_case_options")])
def test_delta_43_materialized_partition_columns_fallback(
        spark_tmp_table_factory, write_mode, source):
    """The feature is requested through TBLPROPERTIES, or through a `delta.*` write option, which
    Delta persists as a table property when the write creates the table."""
    base_table = spark_tmp_table_factory.get()
    property_sql = "'delta.enableMaterializePartitionColumnsFeature' = 'true'"
    # Delta accepts `delta.*` option keys in any case.
    option_key = "DELTA.ENABLEMATERIALIZEPARTITIONCOLUMNSFEATURE" \
        if source == "mixed_case_options" else "delta.enableMaterializePartitionColumnsFeature"
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    if write_mode == "append":
        def create_tables(spark):
            for suffix in ("cpu", "gpu"):
                spark.sql(
                    f"CREATE TABLE {base_table}_{suffix} (id BIGINT, part INT) USING DELTA "
                    f"PARTITIONED BY (part) TBLPROPERTIES ({property_sql})")
        with_cpu_session(create_tables, conf=conf)

    def write_table(spark, table):
        if write_mode == "append":
            spark.sql(
                f"INSERT INTO {table} SELECT id, CAST(id % 2 AS INT) FROM range(4)")
        elif source.endswith("options"):
            writer = spark.sql("SELECT id, CAST(id % 2 AS INT) AS part FROM range(4)") \
                .writeTo(table).using("delta").partitionedBy(f.col("part")) \
                .option(option_key, "true")
            writer.create() if write_mode == "ctas" else writer.createOrReplace()
        else:
            command = "CREATE TABLE" if write_mode == "ctas" else "CREATE OR REPLACE TABLE"
            spark.sql(
                f"{command} {table} USING DELTA PARTITIONED BY (part) "
                f"TBLPROPERTIES ({property_sql}) "
                "AS SELECT id, CAST(id % 2 AS INT) AS part FROM range(4)")

    fallback = {
        "append": "AppendDataExecV1",
        "ctas": "AtomicCreateTableAsSelectExec",
        "rtas": "AtomicReplaceTableAsSelectExec"
    }[write_mode]
    assert_gpu_fallback_write_sql(
        write_table, lambda spark, table: spark.table(table), base_table, [fallback], conf=conf)
    physical_schema = with_cpu_session(
        lambda spark: _physical_parquet_schema(spark, f"{base_table}_gpu"), conf=conf)
    assert "part" in physical_schema


@allow_non_gpu("AtomicReplaceTableAsSelectExec", "OverwriteByExpressionExecV1",
               *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="Materialized partition columns were added in OSS Delta 4.3")
def test_delta_43_rtas_retains_materialized_partition_columns_fallback(
        spark_tmp_table_factory):
    base_table = spark_tmp_table_factory.get()
    property_sql = "'delta.enableMaterializePartitionColumnsFeature' = 'true'"
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)

    def create_tables(spark):
        for suffix in ("cpu", "gpu"):
            spark.sql(
                f"CREATE TABLE {base_table}_{suffix} (id BIGINT, part INT) USING DELTA "
                f"PARTITIONED BY (part) TBLPROPERTIES ({property_sql})")

    with_cpu_session(create_tables, conf=conf)

    def replace_table(spark, table):
        spark.sql(
            f"CREATE OR REPLACE TABLE {table} USING DELTA PARTITIONED BY (part) "
            "AS SELECT id, CAST(id % 2 AS INT) AS part FROM range(4)")

    assert_gpu_fallback_write_sql(
        replace_table, lambda spark, table: spark.table(table), base_table,
        ["AtomicReplaceTableAsSelectExec"], conf=conf)
    physical_schema = with_cpu_session(
        lambda spark: _physical_parquet_schema(spark, f"{base_table}_gpu"), conf=conf)
    assert "part" in physical_schema


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec",
               "AtomicReplaceTableAsSelectExec", "OverwriteByExpressionExecV1", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_supported_oss_delta_lake_43() or not is_spark_41x(),
                    reason="Variant shredding requires OSS Delta 4.3 with Spark 4.1")
@pytest.mark.parametrize("write_mode,source", [
    ("append", "properties"), ("ctas", "properties"), ("rtas", "properties"),
    ("ctas", "options"), ("rtas", "options"),
    ("ctas", "mixed_case_options"), ("rtas", "mixed_case_options")])
def test_delta_43_variant_shredding_fallback(spark_tmp_table_factory, write_mode, source):
    """Variant shredding is requested through TBLPROPERTIES, or through a `delta.*` write option,
    which Delta persists as a table property when the write creates the table."""
    base_table = spark_tmp_table_factory.get()
    property_sql = "'delta.enableVariantShredding' = 'true'"
    # Delta accepts `delta.*` option keys in any case.
    option_key = "DELTA.ENABLEVARIANTSHREDDING" if source == "mixed_case_options" \
        else "delta.enableVariantShredding"
    query = "SELECT id, parse_json('{\"a\": 1}') AS v FROM range(4)"
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    if write_mode == "append":
        def create_tables(spark):
            for suffix in ("cpu", "gpu"):
                spark.sql(
                    f"CREATE TABLE {base_table}_{suffix} (id BIGINT, v VARIANT) USING DELTA "
                    f"TBLPROPERTIES ({property_sql})")
        with_cpu_session(create_tables, conf=conf)

    def write_table(spark, table):
        if write_mode == "append":
            spark.sql(f"INSERT INTO {table} {query}")
        elif source.endswith("options"):
            writer = spark.sql(query).writeTo(table).using("delta") \
                .option(option_key, "true")
            writer.create() if write_mode == "ctas" else writer.createOrReplace()
        else:
            command = "CREATE TABLE" if write_mode == "ctas" else "CREATE OR REPLACE TABLE"
            spark.sql(
                f"{command} {table} USING DELTA TBLPROPERTIES ({property_sql}) AS {query}")

    fallback = {
        "append": "AppendDataExecV1",
        "ctas": "AtomicCreateTableAsSelectExec",
        "rtas": "AtomicReplaceTableAsSelectExec"
    }[write_mode]
    assert_gpu_fallback_write_sql(
        write_table, lambda spark, table: spark.table(table).select("id"),
        base_table, [fallback], conf=conf)
    physical_schema = with_cpu_session(
        lambda spark: _physical_parquet_schema(spark, f"{base_table}_gpu"), conf=conf)
    assert "typed_value" in physical_schema


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_delta_write_round_trip_managed(spark_tmp_table_factory, enable_deletion_vectors):
    gen_list = [("c" + str(i), gen) for i, gen in enumerate(delta_write_gens)]
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    native_staged_write = is_databricks173_or_later()
    (cpu_table, gpu_table) = assert_gpu_and_cpu_save_as_table_are_equal_collect(
        spark_tmp_table_factory,
        lambda spark, table: get_writer_with_deletion_vector_property_set(
            gen_df(spark, gen_list, length=delta_db173_wide_schema_gen_length)
                .coalesce(1).write.format("delta"), enable_deletion_vectors)
            .saveAsTable(table),
        conf=conf,
        expected_command=("GpuAppendDataExecV1" if native_staged_write else None),
        # DBR 17.3's staged write retains its native V1 commit writer, so validate the GPU
        # query wrapper and nested data writer instead of requiring the standard
        # RapidsDeltaWrite implementation.
        required_gpu_classes=(
            ["GpuDataWritingCommandExec", "GpuWriteFilesExec"]
            if native_staged_write else None)
    )
    assert_delta_history_equal(conf, cpu_table, gpu_table)


@allow_non_gpu('AppendDataExecV1', 'AtomicCreateTableAsSelectExec',
               'AtomicReplaceTableAsSelectExec',
               *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_databricks173_or_later(), reason="DBR 17.3 native write path")
@pytest.mark.parametrize("enable_deletion_vectors,column_mapping", [
    pytest.param(None, None, id="dv_default-no_mapping"),
    pytest.param(False, None, id="dv_false-no_mapping"),
    pytest.param(True, None, id="dv_true-no_mapping"),
    pytest.param(None, "name", id="dv_default-name_mapping"),
    pytest.param(None, "id", id="dv_default-id_mapping"),
])
@pytest.mark.parametrize("optimized_write", [False, True], ids=idfn)
def test_delta_db173_native_managed_ctas_rtas(
        spark_tmp_table_factory, enable_deletion_vectors, column_mapping, optimized_write):
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf, {
        "spark.databricks.delta.optimizeWrite.enabled": str(optimized_write).lower(),
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.execution.sortBeforeRepartition": "true",
    })
    if column_mapping is not None:
        conf = copy_and_update(conf, {
            "spark.databricks.delta.properties.defaults.columnMapping.mode": column_mapping,
            "spark.databricks.delta.properties.defaults.minReaderVersion": "2",
            "spark.databricks.delta.properties.defaults.minWriterVersion": "5",
            "spark.sql.parquet.fieldId.read.enabled": "true",
            "spark.sql.parquet.fieldId.write.enabled": "true",
        })
    cpu_table = spark_tmp_table_factory.get() + '_cpu'
    gpu_table = spark_tmp_table_factory.get() + '_gpu'
    source_table = spark_tmp_table_factory.get() + '_source'

    source_conf = copy_and_update(conf, {
        "spark.databricks.delta.properties.defaults.columnMapping.mode": "none"
    })
    with_cpu_session(
        lambda spark: spark.range(4096).selectExpr(
            "id AS carrier_id",
            "concat('CARRIER-', id) AS carrier_code",
            "CAST(id % 7 AS INT) AS carrier_type") \
            .write.format("delta").mode("overwrite").saveAsTable(source_table),
        conf=source_conf)

    def write_table(spark, table, replace):
        effective_optimize_write = spark.conf.get(
            "spark.databricks.delta.optimizeWrite.enabled")
        assert effective_optimize_write.lower() == str(optimized_write).lower()
        # A managed Delta scan preserves pass-through ExprIds like the customer projections do.
        source = spark.table(source_table).coalesce(1)
        if replace:
            source = source.selectExpr(
                "carrier_code", "carrier_id", "carrier_type", "carrier_id + 1 AS version")
        # DBR's staged Delta output may retain fresh target ExprIds while Catalyst removes
        # no-op aliases and exposes the underlying query ExprIds. Exercise the safe ordinal
        # mapping used when the names and types still match exactly.
        source = source.selectExpr(*[f"`{column}` AS `{column}`" for column in source.columns])
        writer = source.write.format("delta").mode("overwrite") \
            .option("overwriteSchema", "true")
        if enable_deletion_vectors is not None:
            writer = writer.option(
                "delta.enableDeletionVectors", str(enable_deletion_vectors).lower())
        writer.saveAsTable(table)

    with_cpu_session(lambda spark: write_table(spark, cpu_table, False), conf=conf)
    assert_db173_gpu_data_writing_command(
        lambda spark: write_table(spark, gpu_table, False), conf=conf,
        optimized_write=optimized_write,
        expected_atomic_gpu_class="GpuAtomicReplaceTableAsSelectExec",
        aqe_enabled=True)

    with_cpu_session(lambda spark: write_table(spark, cpu_table, True), conf=conf)
    assert_db173_gpu_data_writing_command(
        lambda spark: write_table(spark, gpu_table, True), conf=conf,
        optimized_write=optimized_write,
        expected_atomic_gpu_class="GpuAtomicReplaceTableAsSelectExec",
        aqe_enabled=True)

    def table_state(spark, table):
        rows = spark.table(table).orderBy("carrier_id").collect()
        schema = [
            (field.name, field.dataType.json(), field.nullable)
            for field in spark.table(table).schema.fields
        ]
        version_zero = spark.sql(
            f"SELECT * FROM {table} VERSION AS OF 0 ORDER BY carrier_id").collect()
        detail = spark.sql(f"DESCRIBE DETAIL {table}").select(
            "format", "partitionColumns", "properties",
            "minReaderVersion", "minWriterVersion").first().asDict(recursive=True)
        return rows, schema, version_zero, detail

    def normalized_add_actions(spark, table):
        schema = spark.table(table).schema
        physical_to_logical = {
            field.metadata.get("delta.columnMapping.physicalName", field.name): field.name
            for field in schema.fields
        }
        location = spark.sql(f"DESCRIBE DETAIL {table}").select("location").first()[0]
        logs = read_delta_logs(spark, location + "/_delta_log/*.json")
        # An overwriteSchema commit assigns new physical column names, so the final schema does
        # not map the names used by earlier versions. Extend the mapping from each commit's own
        # metaData, which also covers versions written before the schema changed.
        for _, actions in sorted(logs.items()):
            for action in actions:
                if "metaData" in action:
                    for field in json.loads(action["metaData"]["schemaString"])["fields"]:
                        physical_to_logical[field.get("metadata", {}).get(
                            "delta.columnMapping.physicalName", field["name"])] = field["name"]
        ignored_tags = {
            "INSERTION_TIME", "MAX_INSERTION_TIME", "MIN_INSERTION_TIME", "ZCUBE_ID",
            "compactedInto", "optimizeCommandId"
        }
        normalized = {}
        for version, actions in logs.items():
            add_actions = []
            for action in actions:
                if "add" not in action:
                    continue
                add = action["add"]
                stats = json.loads(add["stats"])
                for key in ("minValues", "maxValues", "nullCount"):
                    stats[key] = {
                        physical_to_logical.get(name, name): value
                        for name, value in stats[key].items()
                    }
                tags = {
                    key: value for key, value in add.get("tags", {}).items()
                    if key not in ignored_tags
                }
                add_actions.append({
                    "partitionValues": add["partitionValues"],
                    "stats": stats,
                    "tags": tags,
                })
            normalized[version] = sorted(
                add_actions, key=lambda value: json.dumps(value, sort_keys=True))
        return normalized

    def check_delta_logs(spark):
        def location(table):
            return spark.sql(f"DESCRIBE DETAIL {table}").select("location").first()[0]

        cpu_path = location(cpu_table)
        gpu_path = location(gpu_table)
        assert_delta_add_file_stats_present(spark, cpu_path)
        assert_delta_add_file_stats_present(spark, gpu_path)
        if column_mapping is None:
            assert_delta_logs_at_paths_equivalent(spark, cpu_path, gpu_path)
        else:
            assert_equal(
                normalized_add_actions(spark, cpu_table),
                normalized_add_actions(spark, gpu_table))

    cpu_state = with_cpu_session(lambda spark: table_state(spark, cpu_table), conf=conf)
    gpu_state = with_cpu_session(lambda spark: table_state(spark, gpu_table), conf=conf)
    assert_equal(cpu_state, gpu_state)
    assert_delta_history_equal(conf, cpu_table, gpu_table)
    with_cpu_session(check_delta_logs, conf=conf)


@allow_non_gpu('AppendDataExecV1', 'OverwriteByExpressionExecV1',
               'AtomicCreateTableAsSelectExec', 'AtomicReplaceTableAsSelectExec',
               'DataWritingCommandExec', 'WriteFilesExec', *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_databricks173_or_later(), reason="DBR 17.3 native write path")
@pytest.mark.parametrize("write_api", ["sql_ctas", "sql_rtas", "save_as_table_overwrite"])
def test_delta_db173_native_staged_write_cpu_atomic_fallback(
        spark_tmp_table_factory, write_api):
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf, {
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.sql.adaptive.enabled": "true",
        "spark.rapids.sql.exec.AtomicCreateTableAsSelectExec": "false",
        "spark.rapids.sql.exec.AtomicReplaceTableAsSelectExec": "false",
    })
    cpu_table = spark_tmp_table_factory.get() + '_cpu'
    gpu_table = spark_tmp_table_factory.get() + '_gpu'
    if write_api != "sql_ctas":
        def setup_tables(spark):
            for table in (cpu_table, gpu_table):
                spark.sql(f"CREATE TABLE {table} USING DELTA AS SELECT -1L AS id").collect()

        with_cpu_session(setup_tables, conf=conf)

    def write_table(spark, table):
        query = "SELECT id, IF(id % 3 = 0, NULL, id + 1) AS value FROM range(64)"
        if write_api == "save_as_table_overwrite":
            spark.sql(query).write.format("delta").mode("overwrite") \
                .option("overwriteSchema", "true").saveAsTable(table)
        else:
            command = "CREATE TABLE" if write_api == "sql_ctas" else "CREATE OR REPLACE TABLE"
            spark.sql(f"{command} {table} USING DELTA AS {query}").collect()

    with_cpu_session(lambda spark: write_table(spark, cpu_table), conf=conf)
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        with_gpu_session(lambda spark: write_table(spark, gpu_table), conf=conf)
        plans = callback.getResultsWithTimeout(10000)
        expected_atomic = ("AtomicCreateTableAsSelectExec" if write_api == "sql_ctas"
                           else "AtomicReplaceTableAsSelectExec")
        for cls in (expected_atomic, "DataWritingCommandExec"):
            assert any(callback.didFallBack(plan, cls) for plan in plans), \
                f"CPU {cls} is missing from captured fallback plans"
        expected_v1 = (
            "OverwriteByExpressionExecV1"
            if is_databricks_version_or_later(18, 3) and write_api != "sql_ctas"
            else "AppendDataExecV1")
        assert any(callback.didFallBack(plan, expected_v1) for plan in plans), \
            f"CPU {expected_v1} is missing from captured fallback plans"
        for cls in ("GpuAppendDataExecV1", "GpuOverwriteByExpressionExecV1",
                    "GpuDataWritingCommandExec", "GpuWriteFilesExec"):
            assert not any(callback.contains(plan, cls) for plan in plans), \
                f"CPU atomic write unexpectedly contains {cls}"
    finally:
        callback.endCapture()

    def table_state(spark, table):
        df = spark.table(table)
        return df.orderBy("id").collect(), df.schema.json()

    cpu_state = with_cpu_session(lambda spark: table_state(spark, cpu_table), conf=conf)
    gpu_state = with_cpu_session(lambda spark: table_state(spark, gpu_table), conf=conf)
    assert_equal(cpu_state, gpu_state)
    assert_delta_history_equal(conf, cpu_table, gpu_table)


@allow_non_gpu('AppendDataExecV1', 'AtomicCreateTableAsSelectExec',
               'AtomicReplaceTableAsSelectExec',
               *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_databricks173_or_later(), reason="DBR 17.3 native write path")
@pytest.mark.parametrize("optimized_write,aqe_enabled", [
    pytest.param(False, False, id="optimize_off-aqe_off"),
    pytest.param(False, True, id="optimize_off-aqe_on"),
    pytest.param(True, True, id="optimize_on-aqe_on"),
])
def test_delta_db173_native_sql_ctas_rtas(
        spark_tmp_table_factory, optimized_write, aqe_enabled):
    _run_delta_db173_native_sql_ctas_rtas(
        spark_tmp_table_factory, optimized_write, aqe_enabled, False)


@allow_non_gpu('AppendDataExecV1', 'AtomicCreateTableAsSelectExec',
               'AtomicReplaceTableAsSelectExec', 'DeltaOptimizedWriterExec',
               *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_databricks173_or_later(), reason="DBR 17.3 native write path")
def test_delta_db173_native_sql_ctas_rtas_legacy_optimized_write(
        spark_tmp_table_factory):
    # DBR 17.3 uses its row-only DeltaOptimizedWriterExec when AQE is disabled. This is a
    # correctness test for that expected mixed fallback; GPU optimized write requires AQE.
    _run_delta_db173_native_sql_ctas_rtas(
        spark_tmp_table_factory, True, False, True)


@allow_non_gpu('AppendDataExecV1', 'AtomicCreateTableAsSelectExec',
               'AtomicReplaceTableAsSelectExec', 'EmptyRelationExec',
               *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_databricks173_or_later(), reason="DBR 17.3 native write path")
def test_delta_db173_native_sql_ctas_rtas_empty_input(
        spark_tmp_table_factory):
    _run_delta_db173_native_sql_ctas_rtas(
        spark_tmp_table_factory, False, True, False, empty_input=True)


@allow_non_gpu('AppendDataExecV1', 'AtomicCreateTableAsSelectExec',
               'AtomicReplaceTableAsSelectExec', 'ExecutedCommandExec', 'HashAggregateExec',
               *delta_meta_allow)
@delta_lake
@pytest.mark.skipif(
    not is_databricks173_or_later(),
    reason="Explicit statistics-column layouts require DBR 17.3 or later")
@pytest.mark.parametrize("stats_case,indexed_cols", [
    pytest.param("flat", None, id="flat-default-indexed"),
    pytest.param("flat", 1, id="flat-equal-width-indexed"),
    pytest.param("flat", 0, id="flat-zero-indexed"),
    pytest.param("nested", None, id="nested-default-indexed"),
    pytest.param("nested", 3, id="nested-equal-width-indexed"),
    pytest.param("mixed", None, id="nested-mixed-types"),
    pytest.param("none", 0, id="no-indexed-columns"),
])
@pytest.mark.parametrize("operation", ["ctas", "rtas", "optimize"])
def test_delta_db_native_write_explicit_stats_columns(
        spark_tmp_table_factory, operation, stats_case, indexed_cols):
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf, {
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.rapids.sql.command.OptimizeTableCommand": "false",
        "spark.rapids.sql.command.OptimizeTableCommandEdge": "false",
        "spark.sql.adaptive.enabled": "false",
    })
    table = spark_tmp_table_factory.get()
    stats_columns = {
        "flat": "selected",
        "nested": "nested.high,selected,nested.low",
        "mixed": "nested,selected",
        "none": None,
    }[stats_case]
    properties = [
        "'delta.enableDeletionVectors' = 'false'",
    ]
    if stats_columns is not None:
        properties.append(f"'delta.dataSkippingStatsColumns' = '{stats_columns}'")
    column_mapping = stats_case in ("nested", "mixed")
    if column_mapping:
        properties.append("'delta.columnMapping.mode' = 'name'")
    if indexed_cols is not None:
        properties.append(f"'delta.dataSkippingNumIndexedCols' = '{indexed_cols}'")
    property_sql = ", ".join(properties)
    table_schema = (
        "first BIGINT, selected BIGINT, "
        "nested STRUCT<low: BIGINT, high: BIGINT, flag: BOOLEAN>")
    nested_value = (
        "named_struct("
        "'low', IF(id % 4 = 0, CAST(NULL AS BIGINT), id + 2000L), "
        "'high', id + 3000L, "
        "'flag', IF(id % 5 = 0, CAST(NULL AS BOOLEAN), id % 2 = 0))")

    def setup(spark):
        if operation == "rtas":
            mapping_sql = (
                " TBLPROPERTIES ('delta.columnMapping.mode' = 'name')"
                if column_mapping else "")
            spark.sql(f"CREATE TABLE {table} ({table_schema}) USING DELTA{mapping_sql}").collect()
        elif operation == "optimize":
            spark.sql(
                f"CREATE TABLE {table} ({table_schema}) USING DELTA "
                f"TBLPROPERTIES ({property_sql})").collect()
            for start in range(0, 60, 10):
                spark.sql(
                    f"INSERT INTO {table} "
                    "SELECT id AS first, id + 1000L AS selected, "
                    f"{nested_value} AS nested "
                    f"FROM range({start}, {start + 10})").collect()

    if operation != "ctas":
        with_cpu_session(setup, conf=conf)

    def write(spark):
        if operation == "optimize":
            return spark.sql(f"OPTIMIZE {table}").collect()
        command = "CREATE TABLE" if operation == "ctas" else "REPLACE TABLE"
        return spark.sql(
            f"{command} {table} USING DELTA TBLPROPERTIES ({property_sql}) AS "
            "SELECT /*+ COALESCE(1) */ id AS first, id + 1000L AS selected, "
            f"{nested_value} AS nested "
            "FROM range(60)").collect()

    if operation == "optimize":
        assert_rapids_delta_write(
            write, conf=conf,
            required_gpu_classes=["GpuDataWritingCommandExec", "GpuWriteFilesExec"],
            require_same_plan=True,
            forbidden_cpu_fallback_classes=["DataWritingCommandExec", "WriteFilesExec"])
    else:
        assert_db173_gpu_data_writing_command(
            write, conf=conf, optimized_write=False,
            expected_atomic_gpu_class=(
                "GpuAtomicCreateTableAsSelectExec"
                if operation == "ctas" else "GpuAtomicReplaceTableAsSelectExec"),
            aqe_enabled=False)

    def check(spark):
        expected_stats = {}
        if stats_case != "none":
            expected_stats[("selected",)] = {
                "bounds": (1000, 1059),
                "null_count": 0,
                "predicate": "selected >= 1000",
                "count": 60,
            }
        if stats_case in ("nested", "mixed"):
            expected_stats.update({
                ("nested", "low"): {
                    "bounds": (2001, 2059),
                    "null_count": 15,
                    "predicate": "nested.low >= 2001",
                    "count": 45,
                },
                ("nested", "high"): {
                    "bounds": (3000, 3059),
                    "null_count": 0,
                    "predicate": "nested.high >= 3000",
                    "count": 60,
                },
            })
        if stats_case == "mixed":
            expected_stats[("nested", "flag")] = {
                "bounds": None,
                "null_count": 12,
                "predicate": "nested.flag IS NULL",
                "count": 12,
            }
        for expected in expected_stats.values():
            assert spark.table(table).where(expected["predicate"]).count() == expected["count"]

        commit = spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()
        if operation == "optimize":
            assert commit.operation == "OPTIMIZE"
            assert int(commit.operationMetrics["numRemovedFiles"]) > 0
        location = spark.sql(f"DESCRIBE DETAIL {table}").select("location").first()[0]
        stats_rows = spark.read.json(
            f"{location}/_delta_log/{commit.version:020d}.json") \
            .where("add IS NOT NULL").select("add.stats").collect()
        assert stats_rows, f"{operation} did not commit AddFile statistics"
        stats = [json.loads(row.stats) for row in stats_rows]

        metadata_rows = spark.read.json(f"{location}/_delta_log/*.json") \
            .withColumn("log_file", f.input_file_name()) \
            .where("metaData IS NOT NULL") \
            .select("log_file", "metaData.schemaString").collect()
        assert metadata_rows, f"{operation} did not commit Delta metadata"
        metadata_schema = json.loads(max(metadata_rows, key=lambda row: row.log_file).schemaString)

        def physical_path(logical_path):
            fields = metadata_schema["fields"]
            result = []
            for name in logical_path:
                field = next(field for field in fields if field["name"] == name)
                result.append(
                    field.get("metadata", {}).get("delta.columnMapping.physicalName", name))
                field_type = field["type"]
                fields = field_type["fields"] if isinstance(field_type, dict) else []
            return tuple(result)

        stats_paths = {
            logical_path: physical_path(logical_path)
            for logical_path in expected_stats
        }
        selected_name = physical_path(("selected",))[0]
        nested_names = {
            name: physical_path(("nested", name))[1]
            for name in ("low", "high", "flag")
        }
        nested_name = physical_path(("nested",))[0]
        expected_min_max_layout = {}
        expected_null_count_layout = {}
        if stats_case != "none":
            expected_min_max_layout[selected_name] = None
            expected_null_count_layout[selected_name] = None
        if stats_case in ("nested", "mixed"):
            expected_min_max_layout[nested_name] = {
                nested_names["low"]: None,
                nested_names["high"]: None,
            }
            expected_null_count_layout[nested_name] = dict(
                expected_min_max_layout[nested_name])
        if stats_case == "mixed":
            expected_null_count_layout[nested_name][nested_names["flag"]] = None

        def assert_layout(actual, expected):
            assert list(actual) == list(expected), (
                f"{operation} wrote an unexpected statistics layout: {actual}")
            for name, children in expected.items():
                if children is not None:
                    assert_layout(actual[name], children)

        def stat_value(file_stats, field, column_path):
            value = file_stats[field]
            for name in column_path:
                value = value[name]
            return value

        for file_stats in stats:
            assert file_stats["numRecords"] > 0
            if stats_case == "none":
                for field in ("minValues", "maxValues", "nullCount"):
                    assert file_stats.get(field) is None
            else:
                assert_layout(file_stats["minValues"], expected_min_max_layout)
                assert_layout(file_stats["maxValues"], expected_min_max_layout)
                assert_layout(file_stats["nullCount"], expected_null_count_layout)
        assert sum(file_stats["numRecords"] for file_stats in stats) == 60
        for logical_path, expected in expected_stats.items():
            stats_path = stats_paths[logical_path]
            assert sum(
                stat_value(file_stats, "nullCount", stats_path)
                for file_stats in stats) == expected["null_count"]
            if expected["bounds"] is not None:
                expected_min, expected_max = expected["bounds"]
                assert min(
                    stat_value(file_stats, "minValues", stats_path)
                    for file_stats in stats) == expected_min
                assert max(
                    stat_value(file_stats, "maxValues", stats_path)
                    for file_stats in stats) == expected_max

    with_cpu_session(check, conf=conf)


def _assert_db173_gpu_atomic_control_command(
        do_test, conf, expected_atomic_gpu_class, expected_error=None):
    """Assert an atomic wrapper for a no-op or expected-error command with no nested write."""
    jvm = spark_jvm()
    callback = jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        if expected_error is None:
            result = with_gpu_session(do_test, conf=conf)
        else:
            assert_spark_exception(
                lambda: with_gpu_session(do_test, conf=conf), expected_error)
            result = None
        captured_plans = callback.getResultsWithTimeout(10000)
        assert any(
            callback.contains(plan, expected_atomic_gpu_class)
            for plan in captured_plans
        ), f"{expected_atomic_gpu_class} is not found in the captured atomic command plans"
        expected_cpu_class = expected_atomic_gpu_class[3:]
        assert not any(
            callback.didFallBack(plan, expected_cpu_class)
            for plan in captured_plans
        ), f"Captured atomic command contains CPU {expected_cpu_class}"
        return result
    finally:
        callback.endCapture()


@allow_non_gpu('AppendDataExecV1', 'AtomicCreateTableAsSelectExec',
               'AtomicReplaceTableAsSelectExec',
               *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_databricks173_or_later(), reason="DBR 17.3 native write path")
def test_delta_db173_native_sql_ctas_rtas_existing_table_branches(
        spark_tmp_table_factory):
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf, {
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.sql.adaptive.enabled": "true",
    })
    cpu_table = spark_tmp_table_factory.get() + '_existing_cpu'
    gpu_table = spark_tmp_table_factory.get() + '_existing_gpu'

    def setup_tables(spark):
        for table in (cpu_table, gpu_table):
            spark.sql(
                f"CREATE TABLE {table} USING DELTA AS "
                "SELECT 1L AS id, 'original' AS value").collect()

    with_cpu_session(setup_tables, conf=conf)

    def create_if_not_exists(spark, table):
        spark.sql(
            f"CREATE TABLE IF NOT EXISTS {table} USING DELTA AS "
            "SELECT 2L AS id, 'ignored' AS value").collect()

    with_cpu_session(
        lambda spark: create_if_not_exists(spark, cpu_table), conf=conf)
    _assert_db173_gpu_atomic_control_command(
        lambda spark: create_if_not_exists(spark, gpu_table), conf,
        "GpuAtomicCreateTableAsSelectExec")

    def table_rows(spark, table):
        return spark.table(table).orderBy("id").collect()

    cpu_rows = with_cpu_session(lambda spark: table_rows(spark, cpu_table), conf=conf)
    gpu_rows = with_cpu_session(lambda spark: table_rows(spark, gpu_table), conf=conf)
    assert_equal(cpu_rows, gpu_rows)
    assert_equal([(row.id, row.value) for row in gpu_rows], [(1, "original")])

    def create_existing(spark, table):
        spark.sql(
            f"CREATE TABLE {table} USING DELTA AS "
            "SELECT 2L AS id, 'duplicate' AS value").collect()

    assert_spark_exception(
        lambda: with_cpu_session(
            lambda spark: create_existing(spark, cpu_table), conf=conf),
        "already exists")
    _assert_db173_gpu_atomic_control_command(
        lambda spark: create_existing(spark, gpu_table), conf,
        "GpuAtomicCreateTableAsSelectExec", expected_error="already exists")

    def replace_existing(spark, table):
        spark.sql(
            f"REPLACE TABLE {table} USING DELTA AS "
            "SELECT 3L AS id, 'replaced' AS value").collect()

    with_cpu_session(lambda spark: replace_existing(spark, cpu_table), conf=conf)
    assert_db173_gpu_data_writing_command(
        lambda spark: replace_existing(spark, gpu_table), conf=conf,
        optimized_write=False,
        expected_atomic_gpu_class="GpuAtomicReplaceTableAsSelectExec",
        aqe_enabled=True)

    cpu_rows = with_cpu_session(lambda spark: table_rows(spark, cpu_table), conf=conf)
    gpu_rows = with_cpu_session(lambda spark: table_rows(spark, gpu_table), conf=conf)
    assert_equal(cpu_rows, gpu_rows)
    assert_equal([(row.id, row.value) for row in gpu_rows], [(3, "replaced")])
    assert_delta_history_equal(conf, cpu_table, gpu_table)


def _run_delta_db173_native_sql_ctas_rtas(
        spark_tmp_table_factory, optimized_write, aqe_enabled,
        expect_legacy_optimized_write, empty_input=False):
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf, {
        "spark.databricks.delta.optimizeWrite.enabled": str(optimized_write).lower(),
        "spark.sql.adaptive.enabled": str(aqe_enabled).lower(),
        "spark.sql.adaptive.coalescePartitions.enabled": "true",
        "spark.sql.shuffle.partitions": "32",
        "spark.sql.execution.sortBeforeRepartition": "true",
    })
    cpu_ctas_table = spark_tmp_table_factory.get() + '_sql_ctas_cpu'
    gpu_ctas_table = spark_tmp_table_factory.get() + '_sql_ctas_gpu'
    cpu_rtas_table = spark_tmp_table_factory.get() + '_sql_rtas_cpu'
    gpu_rtas_table = spark_tmp_table_factory.get() + '_sql_rtas_gpu'
    source_table = spark_tmp_table_factory.get() + '_sql_source'

    with_cpu_session(
        lambda spark: spark.range(81920).selectExpr(
            "id AS carrier_id",
            "concat('CARRIER-', id) AS carrier_code",
            "CAST(id % 7 AS INT) AS carrier_type")
            .write.format("delta").mode("overwrite").saveAsTable(source_table),
        conf=conf)

    def execute_atomic_sql(spark, table, replace):
        effective_optimize_write = spark.conf.get(
            "spark.databricks.delta.optimizeWrite.enabled")
        assert effective_optimize_write.lower() == str(optimized_write).lower()
        effective_aqe = spark.conf.get("spark.sql.adaptive.enabled")
        assert effective_aqe.lower() == str(aqe_enabled).lower()
        command = "CREATE OR REPLACE TABLE" if replace else "CREATE TABLE"
        projection = (
            "carrier_id, carrier_code, carrier_type, carrier_id + 1 AS version"
            if replace else "carrier_id, carrier_code, carrier_type"
        )
        predicate = " WHERE carrier_id < 0" if empty_input else ""
        spark.sql(
            f"{command} {table} USING DELTA AS "
            f"SELECT /*+ REPARTITION(32, carrier_id) */ {projection} "
            f"FROM {source_table}{predicate}").collect()

    with_cpu_session(
        lambda spark: execute_atomic_sql(spark, cpu_ctas_table, False), conf=conf)
    assert_db173_gpu_data_writing_command(
        lambda spark: execute_atomic_sql(spark, gpu_ctas_table, False), conf=conf,
        optimized_write=optimized_write,
        expected_atomic_gpu_class="GpuAtomicCreateTableAsSelectExec",
        aqe_enabled=aqe_enabled,
        expect_legacy_optimized_write=expect_legacy_optimized_write)

    with_cpu_session(
        lambda spark: execute_atomic_sql(spark, cpu_rtas_table, True), conf=conf)
    assert_db173_gpu_data_writing_command(
        lambda spark: execute_atomic_sql(spark, gpu_rtas_table, True), conf=conf,
        optimized_write=optimized_write,
        expected_atomic_gpu_class="GpuAtomicReplaceTableAsSelectExec",
        aqe_enabled=aqe_enabled,
        expect_legacy_optimized_write=expect_legacy_optimized_write)

    def table_state(spark, table):
        df = spark.table(table)
        rows = df.orderBy("carrier_id").collect()
        schema = [
            (field.name, field.dataType.json(), field.nullable)
            for field in df.schema.fields
        ]
        version_zero = spark.sql(
            f"SELECT * FROM {table} VERSION AS OF 0 ORDER BY carrier_id").collect()
        detail = spark.sql(f"DESCRIBE DETAIL {table}").select(
            "format", "partitionColumns", "properties",
            "minReaderVersion", "minWriterVersion").first().asDict(recursive=True)
        return rows, schema, version_zero, detail

    table_pairs = [
        (cpu_ctas_table, gpu_ctas_table),
        (cpu_rtas_table, gpu_rtas_table),
    ]
    for cpu_table, gpu_table in table_pairs:
        cpu_state = with_cpu_session(lambda spark: table_state(spark, cpu_table), conf=conf)
        gpu_state = with_cpu_session(lambda spark: table_state(spark, gpu_table), conf=conf)
        assert_equal(cpu_state, gpu_state)
        if empty_input:
            assert_equal(cpu_state[0], [])
            assert_equal(cpu_state[2], [])
        # An empty GPU write may emit a valid zero-row Parquet file while DBR's CPU writer emits
        # no data file, so the file count is only comparable when the input contains rows.
        assert_delta_history_equal(conf, cpu_table, gpu_table,
                                   ignore_metrics=("numFiles",) if empty_input else ())

    def check_delta_logs(spark):
        def location(table):
            return spark.sql(f"DESCRIBE DETAIL {table}").select("location").first()[0]
        for cpu_table, gpu_table in table_pairs:
            assert_delta_logs_at_paths_equivalent(
                spark, location(cpu_table), location(gpu_table))

    # An empty GPU write may produce a valid zero-row Parquet file while DBR's CPU writer
    # produces no data file. The table-state checks above validate the observable Delta
    # semantics; require identical physical actions only when the input contains rows.
    if not empty_input:
        with_cpu_session(check_delta_logs, conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_delta_write_round_trip_unmanaged(spark_tmp_path, enable_deletion_vectors):
    gen_list = [("c" + str(i), gen) for i, gen in enumerate(delta_write_gens)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: get_writer_with_deletion_vector_property_set(
            gen_df(spark, gen_list, length=delta_db173_wide_schema_gen_length)
                .coalesce(1).write.format("delta"), enable_deletion_vectors).save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=copy_and_update(writer_confs, delta_writes_enabled_conf))
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("gens", delta_part_write_gens, ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_delta_part_write_round_trip_unmanaged(spark_tmp_path, gens, enable_deletion_vectors):
    gen_list = [("a", RepeatSeqGen(gens, 10)), ("b", gens)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: get_writer_with_deletion_vector_property_set(
            gen_df(spark, gen_list).coalesce(1).write.format("delta"), enable_deletion_vectors)
            .partitionBy("a")
            .save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=copy_and_update(writer_confs, delta_writes_enabled_conf))
    # Avoid checking delta log equivalence here. Using partition columns involves sorting, and
    # there's no guarantees on the task partitioning due to random sampling.

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("gens", delta_part_write_gens, ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_delta_multi_part_write_round_trip_unmanaged(spark_tmp_path, gens, enable_deletion_vectors):
    gen_list = [("a", RepeatSeqGen(gens, 10)), ("b", gens), ("c", SetValuesGen(StringType(), ["x", "y", "z"]))]
    data_path = spark_tmp_path + "/DELTA_DATA"
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: get_writer_with_deletion_vector_property_set(
            gen_df(spark, gen_list).coalesce(1).write.format("delta"), enable_deletion_vectors)
            .partitionBy("a", "c")
            .save(path),
        lambda spark, path: spark.read.format("delta").load(path).filter("c='x'"),
        data_path,
        conf=copy_and_update(writer_confs, delta_writes_enabled_conf))
    # Avoid checking delta log equivalence here. Using partition columns involves sorting, and
    # there's no guarantees on the task partitioning due to random sampling.

def do_update_round_trip_managed(spark_tmp_path, mode, enable_deletion_vectors):
    gen_list = [("x", int_gen), ("y", binary_gen), ("z", string_gen)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs = copy_and_update(writer_confs, delta_writes_enabled_conf)
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: get_writer_with_deletion_vector_property_set(
        gen_df(spark, gen_list).coalesce(1).write.format("delta"), enable_deletion_vectors).save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=confs)
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: get_writer_with_deletion_vector_property_set(
        gen_df(spark, gen_list).coalesce(1).write.mode(mode).format("delta"), enable_deletion_vectors).save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=confs)

    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))
    # Verify time travel still works
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.format("delta").option("versionAsOf", "0").load(data_path + "/GPU"),
        conf=confs)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_delta_overwrite_round_trip_unmanaged(spark_tmp_path, enable_deletion_vectors):
    do_update_round_trip_managed(spark_tmp_path, "overwrite", enable_deletion_vectors)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_delta_append_round_trip_unmanaged(spark_tmp_path, enable_deletion_vectors):
    do_update_round_trip_managed(spark_tmp_path, "append", enable_deletion_vectors)

def _atomic_write_table_as_select(gens, spark_tmp_table_factory, spark_tmp_path, overwrite, enable_deletion_vectors):
    gen_list = [("c" + str(i), gen) for i, gen in enumerate(gens)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs = copy_and_update(writer_confs, delta_writes_enabled_conf)
    path_to_table = {}
    def do_write(spark, path):
        table = spark_tmp_table_factory.get()
        path_to_table[path] = table
        writer = get_writer_with_deletion_vector_property_set(
            gen_df(spark, gen_list, length=delta_db173_wide_schema_gen_length)
                .coalesce(1).write.format("delta"), enable_deletion_vectors)
        if overwrite:
            writer = writer.mode("overwrite")
        writer.saveAsTable(table)
    assert_gpu_and_cpu_writes_are_equal_collect(
        do_write,
        lambda spark, path: spark.read.format("delta").table(path_to_table[path]),
        data_path,
        conf=confs)

@allow_non_gpu('DataWritingCommandExec', 'WriteFilesExec', *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values_with_xfail_reasons(
                            enabled_xfail_reason="https://github.com/NVIDIA/spark-rapids/issues/12041"), ids=idfn)
@pytest.mark.xfail(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/11169")
def test_delta_atomic_create_table_as_select(spark_tmp_table_factory, spark_tmp_path, enable_deletion_vectors):
    _atomic_write_table_as_select(delta_write_gens, spark_tmp_table_factory, spark_tmp_path,
                                  overwrite=False,
                                  enable_deletion_vectors=enable_deletion_vectors)

@allow_non_gpu('DataWritingCommandExec', 'WriteFilesExec', *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values_with_xfail_reasons(
                            enabled_xfail_reason="https://github.com/NVIDIA/spark-rapids/issues/12041"), ids=idfn)
@delta_rtas_truncate_skip
@pytest.mark.xfail(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/11169")
def test_delta_atomic_replace_table_as_select(spark_tmp_table_factory, spark_tmp_path, enable_deletion_vectors):
    _atomic_write_table_as_select(delta_write_gens, spark_tmp_table_factory, spark_tmp_path,
                                  overwrite=True, enable_deletion_vectors=enable_deletion_vectors)

def _atomic_write_table_as_select_sql(gens, spark_tmp_table_factory, replace,
                                      enable_deletion_vectors, use_cdf):
    gen_list = ([("p1", SetValuesGen(IntegerType(), [1, 2, 3]))] +
                [("c" + str(i), gen) for (i, gen) in enumerate(gens)])
    confs = copy_and_update(writer_confs, delta_writes_enabled_conf)

    def do_write(spark, table):
        view = spark_tmp_table_factory.get()
        df = gen_df(spark, gen_list, length=delta_db173_wide_schema_gen_length)
        df.createOrReplaceTempView(view)

        table_props = {
            'delta.enableChangeDataFeed': f'{str(use_cdf).lower()}'
        }

        if supports_delta_lake_deletion_vectors():
            table_props['delta.enableDeletionVectors'] = f'{str(enable_deletion_vectors).lower()}'

        table_props_str = ",\n".join([f"'{k}' = '{v}'" for k, v in table_props.items()])

        if replace:
            (df.coalesce(1)
             .write
             .format("delta")
             .partitionBy("p1")
             .saveAsTable(table))
            ddl = (f"CREATE OR REPLACE TABLE {table} "
                   f"USING DELTA "
                   f"PARTITIONED BY (p1) "
                   f"TBLPROPERTIES ( {table_props_str} )"
                   f"AS SELECT * FROM {view}")
        else:
            ddl = (f"CREATE TABLE {table} "
                   f"USING DELTA "
                   f"PARTITIONED BY (p1) "
                   f"TBLPROPERTIES ( {table_props_str} )"
                   f"AS SELECT * FROM {view}")

        spark.sql(ddl)

    assert_gpu_and_cpu_save_as_table_are_equal_collect(
        spark_tmp_table_factory,
        do_write,
        conf=confs)


@allow_non_gpu('DataWritingCommandExec', 'WriteFilesExec', *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values_with_xfail_reasons(
    enabled_xfail_reason="https://github.com/NVIDIA/spark-rapids/issues/12041"), ids=idfn)
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.xfail(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/11169")
def test_delta_ctas_sql(spark_tmp_table_factory, enable_deletion_vectors, use_cdf):
    _atomic_write_table_as_select_sql(delta_write_gens, spark_tmp_table_factory,
                                      False, enable_deletion_vectors, use_cdf)

@allow_non_gpu('DataWritingCommandExec', 'WriteFilesExec', *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values_with_xfail_reasons(
    enabled_xfail_reason="https://github.com/NVIDIA/spark-rapids/issues/12041"), ids=idfn)
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@delta_rtas_truncate_skip
@pytest.mark.xfail(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/11169")
def test_delta_rtas_sql(spark_tmp_table_factory, enable_deletion_vectors, use_cdf):
    _atomic_write_table_as_select_sql(delta_write_gens, spark_tmp_table_factory,
                                      True, enable_deletion_vectors, use_cdf)


@allow_non_gpu_conditional(
    is_databricks_runtime(),
    'AppendDataExecV1, AtomicCreateTableAsSelectExec, AtomicReplaceTableAsSelectExec')
@allow_non_gpu('DataWritingCommandExec', 'WriteFilesExec', *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_spark_400_or_later(),
                    reason="Delta Lake 4.0 contains the native truncate capability")
def test_delta_rtas_truncate_capability(spark_tmp_table_factory):
    cpu_table = spark_tmp_table_factory.get()
    gpu_table = spark_tmp_table_factory.get()
    confs = copy_and_update(writer_confs, delta_writes_enabled_conf)

    def create_initial_tables(spark):
        for table in [cpu_table, gpu_table]:
            spark.sql(f"CREATE TABLE {table} USING DELTA AS SELECT id FROM range(10)")

    def replace_table(spark, table):
        spark.sql(
            f"CREATE OR REPLACE TABLE {table} USING DELTA "
            f"AS SELECT id FROM range(20) WHERE id >= 10")

    with_cpu_session(create_initial_tables, conf=confs)
    with_cpu_session(lambda spark: replace_table(spark, cpu_table), conf=confs)

    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        with_gpu_session(lambda spark: replace_table(spark, gpu_table), conf=confs)
        plans = callback.getResultsWithTimeout(10000)
        assert any(callback.contains(plan, "GpuAtomicReplaceTableAsSelectExec")
                   for plan in plans), "GpuAtomicReplaceTableAsSelectExec was not executed"
        if not is_databricks_runtime():
            assert any(callback.contains(plan, "GpuOverwriteByExpressionExecV1")
                       for plan in plans), "GpuOverwriteByExpressionExecV1 was not executed"
    finally:
        callback.endCapture()

    def read_ids(spark, table):
        return spark.sql(f"SELECT id FROM {table} ORDER BY id").collect()

    cpu_rows = with_cpu_session(lambda spark: read_ids(spark, cpu_table), conf=confs)
    gpu_rows = with_cpu_session(lambda spark: read_ids(spark, gpu_table), conf=confs)
    assert_equal(cpu_rows, gpu_rows)
    assert [row.id for row in gpu_rows] == list(range(10, 20))


@allow_non_gpu('DataWritingCommandExec', 'WriteFilesExec', *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_databricks_runtime() or not is_spark_400_or_later(),
                    reason="Requires OSS Delta Lake V1 fallback writers on Spark 4.x")
@pytest.mark.parametrize("overwrite", [False, True], ids=["append", "overwrite"])
@pytest.mark.parametrize("use_path, cache_table, partitioned", [
    (False, False, False),
    (True, False, False),
    (False, True, False),
    (False, False, True),
    (True, False, True),
], ids=["catalog", "path", "cached-catalog", "partitioned-catalog", "partitioned-path"])
def test_delta_sql_insert_v1_write(spark_tmp_table_factory, spark_tmp_path, overwrite,
                                   use_path, cache_table, partitioned):
    cpu_table = spark_tmp_table_factory.get()
    gpu_table = spark_tmp_table_factory.get()
    confs = copy_and_update(writer_confs, delta_writes_enabled_conf,
                           {"spark.sql.sources.partitionOverwriteMode": "STATIC"})

    def target(table, suffix):
        return f"delta.`{spark_tmp_path}/{suffix}`" if use_path else table

    cpu_target = target(cpu_table, "CPU")
    gpu_target = target(gpu_table, "GPU")
    initial_rows = [(-1, "initial", 0), (-2, "untouched", 1)] if partitioned else [(-1, "initial")]

    def create_initial_tables(spark):
        schema = "id BIGINT, payload STRING, part INT" if partitioned else "id BIGINT, payload STRING"
        partition_clause = "PARTITIONED BY (part)" if partitioned else ""
        values = "(-1L, 'initial', 0), (-2L, 'untouched', 1)" if partitioned else "(-1L, 'initial')"
        for table in [cpu_target, gpu_target]:
            spark.sql(f"CREATE TABLE {table} ({schema}) USING DELTA {partition_clause}")
            spark.sql(f"INSERT INTO {table} VALUES {values}")

    def insert_rows(spark, table):
        mode = "OVERWRITE" if overwrite else "INTO"
        partition_clause = "PARTITION (part = 0)" if partitioned else ""
        spark.sql(
            f"INSERT {mode} {table} {partition_clause} "
            "SELECT id, CAST(id AS STRING) FROM range(1000)")

    def read_rows(spark, table):
        return spark.table(table).orderBy("id").collect()

    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback

    def assert_cached_scan(df):
        plan = df._jdf.queryExecution().executedPlan()
        assert any(callback.contains(plan, node) for node in
                   ["InMemoryTableScanExec", "GpuInMemoryTableScanExec"])

    def write_and_read(spark, table, capture_gpu):
        try:
            if cache_table:
                # Keep materialization, write, and reads in one session: with_*_session clears caches.
                spark.catalog.cacheTable(table)
                cached_df = spark.table(table)
                assert [tuple(row) for row in cached_df.orderBy("id").collect()] == initial_rows
                assert spark.catalog.isCached(table)
                assert_cached_scan(cached_df)

            if capture_gpu:
                callback.startCapture()
                try:
                    insert_rows(spark, table)
                    plans = callback.getResultsWithTimeout(10000)
                    expected_exec = ("GpuOverwriteByExpressionExecV1" if overwrite
                                     else "GpuAppendDataExecV1")
                    assert any(callback.contains(plan, expected_exec) for plan in plans), \
                        f"{expected_exec} was not executed"
                finally:
                    callback.endCapture()
            else:
                insert_rows(spark, table)

            rows = read_rows(spark, table)
            if cache_table:
                assert spark.catalog.isCached(table)
                fresh_df = spark.table(table)
                assert_cached_scan(fresh_df)
                # Both a pre-write DataFrame and a fresh catalog lookup must see the new rows.
                assert_equal(cached_df.orderBy("id").collect(), rows)
            return rows
        finally:
            if cache_table:
                spark.catalog.uncacheTable(table)

    with_cpu_session(create_initial_tables, conf=confs)
    cpu_rows = with_cpu_session(lambda spark: write_and_read(spark, cpu_target, False), conf=confs)
    gpu_rows = with_gpu_session(lambda spark: write_and_read(spark, gpu_target, True), conf=confs)
    assert_equal(cpu_rows, gpu_rows)
    expected = [(i, str(i), 0) if partitioned else (i, str(i)) for i in range(1000)]
    if not overwrite:
        expected.extend(initial_rows)
    elif partitioned:
        expected.append((-2, "untouched", 1))
    assert [tuple(row) for row in gpu_rows] == sorted(expected)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="DBR 17.3+ V1 fallback writes return INSERT row counts")
@pytest.mark.parametrize("overwrite", [False, True], ids=["insert_into", "insert_overwrite"])
@pytest.mark.parametrize("use_path", [False, True], ids=["catalog", "path"])
@pytest.mark.parametrize("num_rows", [0, 3], ids=["empty", "three_rows"])
def test_delta_db_sql_insert_result_row(spark_tmp_table_factory, spark_tmp_path, overwrite,
                                        use_path, num_rows):
    def target(suffix):
        return f"delta.`{spark_tmp_path}/{suffix}`" if use_path else spark_tmp_table_factory.get()

    cpu_table = target("CPU")
    gpu_table = target("GPU")

    def create_tables(spark):
        for table in [cpu_table, gpu_table]:
            spark.sql(f"CREATE TABLE {table} (id BIGINT, data STRING) USING DELTA")
            spark.sql(f"INSERT INTO {table} VALUES (-1L, 'initial')")

    def insert_rows(spark, table):
        mode = "OVERWRITE" if overwrite else "INTO"
        values = "VALUES (1L, 'a'), (2L, 'b'), (3L, 'c')"
        if num_rows == 0:
            values = f"SELECT * FROM {values} AS v(id, data) WHERE id < 0"
        return spark.sql(f"INSERT {mode} {table} {values}").collect()

    with_cpu_session(create_tables, conf=_delta_confs)
    cpu_result = with_cpu_session(lambda spark: insert_rows(spark, cpu_table), conf=_delta_confs)
    gpu_result = assert_rapids_delta_write(
        lambda spark: insert_rows(spark, gpu_table), conf=_delta_confs, require_non_empty=True,
        expected_command="GpuOverwriteByExpressionExecV1" if overwrite else "GpuAppendDataExecV1")
    # DBR returns (num_affected_rows, num_inserted_rows) for V1 fallback Delta inserts.
    if num_rows > 0:
        assert [tuple(row) for row in cpu_result] == [(num_rows, num_rows)]
    assert_equal(cpu_result, gpu_result)

    def read_rows(spark, table):
        return spark.sql(f"SELECT * FROM {table} ORDER BY id").collect()

    cpu_rows = with_cpu_session(lambda spark: read_rows(spark, cpu_table), conf=_delta_confs)
    gpu_rows = with_cpu_session(lambda spark: read_rows(spark, gpu_table), conf=_delta_confs)
    assert_equal(cpu_rows, gpu_rows)


@allow_non_gpu("OverwriteByExpressionExecV1", "DataWritingCommandExec", "WriteFilesExec",
               *delta_meta_allow, delta_write_fallback_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 V2 writer option validation")
@pytest.mark.parametrize("option_name, error", [
    ("replaceUsing", "replaceUsing requires targetAlias"),
    ("replaceOn", "Expected a Project node"),
], ids=["replace-using", "replace-on"])
def test_delta_v2_writer_replace_options_fallback(spark_tmp_table_factory, option_name, error):
    cpu_table = spark_tmp_table_factory.get()
    gpu_table = spark_tmp_table_factory.get()
    confs = copy_and_update(writer_confs, delta_writes_enabled_conf)

    def setup(spark):
        for table in [cpu_table, gpu_table]:
            spark.sql(f"CREATE TABLE {table} (id BIGINT, payload STRING) USING DELTA")
            spark.sql(f"INSERT INTO {table} SELECT id, 'old' FROM range(4)")

    def overwrite(spark, table):
        replacement = spark.range(2, 6).selectExpr("id", "'new' AS payload")
        if option_name == "replaceOn":
            writer = (replacement.alias("source").writeTo(table)
                      .option("targetAlias", "target")
                      .option("replaceOn", "target.id = source.id"))
        else:
            writer = replacement.writeTo(table).option("replaceUsing", "id")
        writer.overwrite(f.lit(True))

    def attempt_overwrite(spark, table):
        # Native Delta rejects these raw V2 options before modifying the table.
        try:
            overwrite(spark, table)
        except Exception as exc:
            return exc
        return None

    with_cpu_session(setup, conf=confs)
    cpu_error = with_cpu_session(lambda spark: attempt_overwrite(spark, cpu_table), conf=confs)
    assert error in str(cpu_error)
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        gpu_error = with_gpu_session(lambda spark: attempt_overwrite(spark, gpu_table), conf=confs)
        plans = callback.getResultsWithTimeout(10000)
    finally:
        callback.endCapture()

    def read(spark, table):
        return spark.table(table).orderBy("id").collect()

    cpu_rows = with_cpu_session(lambda spark: read(spark, cpu_table), conf=confs)
    gpu_rows = with_cpu_session(lambda spark: read(spark, gpu_table), conf=confs)
    assert_equal(cpu_rows, gpu_rows)
    assert [tuple(row) for row in gpu_rows] == [(i, "old") for i in range(4)]
    assert type(gpu_error) == type(cpu_error)
    assert error in str(gpu_error)
    assert any(callback.contains(plan, "OverwriteByExpressionExecV1") for plan in plans)
    assert not any(callback.contains(plan, "GpuOverwriteByExpressionExecV1") for plan in plans)


@allow_non_gpu("DataWritingCommandExec", "WriteFilesExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_oss_delta_lake_42_or_43(), reason="Delta 4.2+ V2 by-name insert")
@pytest.mark.parametrize("overwrite", [False, True], ids=["append", "overwrite"])
def test_delta_v2_by_name_insert_null_partition(spark_tmp_table_factory, overwrite):
    cpu_table = spark_tmp_table_factory.get()
    gpu_table = spark_tmp_table_factory.get()
    null_defaults_key = (spark_jvm().org.apache.spark.sql.internal.SQLConf
                         .USE_NULLS_FOR_MISSING_DEFAULT_COLUMN_VALUES().key())
    confs = copy_and_update(writer_confs, delta_writes_enabled_conf, {null_defaults_key: "true"})

    def setup(spark):
        for table in [cpu_table, gpu_table]:
            spark.sql(f"CREATE TABLE {table} (id BIGINT, payload STRING, part STRING) "
                      "USING DELTA PARTITIONED BY (part)")
            spark.sql(f"INSERT INTO {table} VALUES (0L, 'old', 'keep')")

    def insert(spark, table):
        # DataFrameWriterV2 matches by name; the nullable partition column is omitted.
        writer = spark.range(2, 4).selectExpr("id", "CAST(id AS STRING) AS payload").writeTo(table)
        if overwrite:
            writer.overwrite(f.lit(True))
        else:
            writer.append()

    with_cpu_session(setup, conf=confs)
    with_cpu_session(lambda spark: insert(spark, cpu_table), conf=confs)
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        with_gpu_session(lambda spark: insert(spark, gpu_table), conf=confs)
        plans = callback.getResultsWithTimeout(10000)
        expected_exec = "GpuOverwriteByExpressionExecV1" if overwrite else "GpuAppendDataExecV1"
        assert any(callback.contains(plan, expected_exec) for plan in plans)
    finally:
        callback.endCapture()

    def read(spark, table):
        return spark.table(table).orderBy("id").collect()

    cpu_rows = with_cpu_session(lambda spark: read(spark, cpu_table), conf=confs)
    gpu_rows = with_cpu_session(lambda spark: read(spark, gpu_table), conf=confs)
    assert_equal(cpu_rows, gpu_rows)
    expected = [(2, "2", None), (3, "3", None)]
    if not overwrite:
        expected.insert(0, (0, "old", "keep"))
    assert [tuple(row) for row in gpu_rows] == expected


@pytest.mark.parametrize("version, expected", [
    ("3.4.10", False),
    ("3.5.5", False),
    ("3.5.6", True),
    ("3.5.9", True),
    ("3.5.10", True),
    ("3.5.5-SNAPSHOT", False),
    ("3.5.6-SNAPSHOT", True),
    ("3.5.10-amzn-0", True),
    ("4.0.0", True),
])
def test_is_spark_356_or_later(version, expected, monkeypatch):
    monkeypatch.setattr("spark_session.spark_version", lambda: version)
    assert is_spark_356_or_later() == expected


@pytest.mark.parametrize("version, expected", [
    ("4.0.10", False),
    ("4.1.1", False),
    ("4.1.2", True),
    ("4.1.9", True),
    ("4.1.10", True),
    ("4.1.1-SNAPSHOT", False),
    ("4.1.2-SNAPSHOT", True),
    ("4.1.10-amzn-0", True),
    ("4.2.0", True),
])
def test_is_spark_412_or_later(version, expected, monkeypatch):
    monkeypatch.setattr("spark_session.spark_version", lambda: version)
    assert is_spark_412_or_later() == expected


@allow_non_gpu('DataWritingCommandExec', 'WriteFilesExec', *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.xfail(is_databricks_runtime(),
                   reason="https://github.com/NVIDIA/spark-rapids/issues/11169")
@delta_rtas_truncate_skip
def test_delta_replace_where_save_as_table_preserves_partitioning(spark_tmp_table_factory):
    cpu_table = spark_tmp_table_factory.get()
    gpu_table = spark_tmp_table_factory.get()
    confs = copy_and_update(writer_confs, delta_writes_enabled_conf)

    def create_initial_tables(spark):
        initial_values = ", ".join(
            f"({record_id}L, '{region}', {record_id}.0D)"
            for record_id, region in enumerate(
                ["NA", "EMEA", "APAC", "LATAM", "NA", "EMEA", "APAC", "LATAM"]))
        for table in [cpu_table, gpu_table]:
            spark.sql(
                f"CREATE TABLE {table} (record_id BIGINT, region STRING, amount DOUBLE) "
                f"USING DELTA PARTITIONED BY (region)")
            spark.sql(f"INSERT INTO {table} VALUES {initial_values}")

    def replace_na_partition(spark, table):
        replacement = spark.sql(
            "SELECT 100L AS record_id, 'NA' AS region, 100.0D AS amount")
        (replacement.write.format("delta").mode("overwrite")
         .option("replaceWhere", "region = 'NA'")
         .saveAsTable(table))

    with_cpu_session(create_initial_tables, conf=confs)
    with_cpu_session(lambda spark: replace_na_partition(spark, cpu_table), conf=confs)

    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        with_gpu_session(lambda spark: replace_na_partition(spark, gpu_table), conf=confs)
        plans = callback.getResultsWithTimeout(10000)
        assert any(callback.contains(plan, "GpuAtomicReplaceTableAsSelectExec")
                   for plan in plans), "GpuAtomicReplaceTableAsSelectExec was not executed"
        # Spark 3.5+ runs the RTAS data write as a nested query execution. OSS Spark
        # 3.5.6+ and Spark 4.0+ issue it as OverwriteByExpression; earlier Spark 3.5
        # releases use AppendData. Before Spark 3.5, the V1 write is not captured
        # as a separate plan.
        if not is_before_spark_350():
            uses_overwrite = (is_spark_400_or_later() or
                              (not is_databricks_runtime() and is_spark_356_or_later()))
            v1_write_node = ("GpuOverwriteByExpressionExecV1" if uses_overwrite
                             else "GpuAppendDataExecV1")
            assert any(callback.contains(plan, v1_write_node)
                       for plan in plans), f"{v1_write_node} was not executed"
    finally:
        callback.endCapture()

    def partition_counts(spark, table):
        return spark.sql(
            f"SELECT region, COUNT(*) AS count FROM {table} "
            f"GROUP BY region ORDER BY region").collect()

    cpu_counts = with_cpu_session(lambda spark: partition_counts(spark, cpu_table), conf=confs)
    gpu_counts = with_cpu_session(lambda spark: partition_counts(spark, gpu_table), conf=confs)
    assert_equal(cpu_counts, gpu_counts)
    assert [(row.region, row["count"]) for row in gpu_counts] == [
        ("APAC", 2), ("EMEA", 2), ("LATAM", 2), ("NA", 1)]

    def partition_columns(spark, table):
        return spark.sql(f"DESCRIBE DETAIL {table}").select("partitionColumns").head()[0]

    cpu_partition_columns = with_cpu_session(
        lambda spark: partition_columns(spark, cpu_table), conf=confs)
    gpu_partition_columns = with_cpu_session(
        lambda spark: partition_columns(spark, gpu_table), conf=confs)
    assert cpu_partition_columns == ["region"]
    assert gpu_partition_columns == cpu_partition_columns


@allow_non_gpu('DataWritingCommandExec', 'WriteFilesExec', *delta_meta_allow)
@allow_non_gpu_conditional(is_databricks173_or_later(), 'AppendDataExecV1')
@allow_non_gpu_conditional(is_databricks_runtime(), 'DeltaInvariantCheckerExec')
@delta_lake
@ignore_order(local=True)
@delta_rtas_truncate_skip
def test_delta_replace_where_save_as_table_preserves_unmatched_rows(spark_tmp_table_factory):
    cpu_table = spark_tmp_table_factory.get()
    gpu_table = spark_tmp_table_factory.get()
    confs = copy_and_update(writer_confs, delta_writes_enabled_conf)

    def create_initial_tables(spark):
        for table in [cpu_table, gpu_table]:
            spark.sql(
                f"CREATE TABLE {table} (record_id BIGINT, region STRING, amount DOUBLE) "
                "USING DELTA PARTITIONED BY (region)")
            spark.sql(
                f"INSERT INTO {table} VALUES (0L, 'NA', 10.0D), (1L, 'EMEA', 20.0D), "
                "(2L, 'NA', 30.0D), (3L, 'APAC', 40.0D)")

    def replace_na_partition(spark, table):
        replacement = spark.sql(
            "SELECT 100L AS record_id, 'NA' AS region, 100.0D AS amount")
        # Leave partitionBy unspecified, as in the original overwrite regression.
        (replacement.write.format("delta").mode("overwrite")
         .option("replaceWhere", "region = 'NA'")
         .saveAsTable(table))

    with_cpu_session(create_initial_tables, conf=confs)
    with_cpu_session(lambda spark: replace_na_partition(spark, cpu_table), conf=confs)
    # DBR may use its native CPU writer for partitioned tables. Require the GPU
    # atomic replacement on every runtime, and the GPU data writer on OSS Delta.
    gpu_write_classes = ["GpuAtomicReplaceTableAsSelectExec"]
    if not is_databricks_runtime():
        gpu_write_classes += delta_write
    assert_rapids_delta_write(
        lambda spark: replace_na_partition(spark, gpu_table), conf=confs,
        required_gpu_classes=gpu_write_classes, require_non_empty=True)

    cpu_rows = with_cpu_session(
        lambda spark: spark.table(cpu_table).orderBy("record_id").collect(), conf=confs)
    gpu_rows = with_cpu_session(
        lambda spark: spark.table(gpu_table).orderBy("record_id").collect(), conf=confs)
    assert_equal(cpu_rows, gpu_rows)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_delta_append_data_exec_v1(spark_tmp_path, use_cdf, enable_deletion_vectors):
    gen_list = [("c" + str(i), gen) for i, gen in enumerate(delta_write_gens)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    def setup_tables(spark):
        setup_delta_dest_tables(
            spark, data_path,
            lambda spark: gen_df(spark, gen_list, length=delta_db173_wide_schema_gen_length).coalesce(1),
            use_cdf, enable_deletion_vectors)
    with_cpu_session(setup_tables, writer_confs)
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: get_writer_with_deletion_vector_property_set(
            gen_df(spark, gen_list, length=delta_db173_wide_schema_gen_length).coalesce(1)\
            .write.format("delta").mode("append"), enable_deletion_vectors).saveAsTable(f"delta.`{path}`"),
        read_delta_path,
        data_path,
        conf=copy_and_update(writer_confs, delta_writes_enabled_conf))
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_delta_overwrite_by_expression_exec_v1(spark_tmp_table_factory, spark_tmp_path, use_cdf, enable_deletion_vectors):
    gen_list = [("c" + str(i), gen) for i, gen in enumerate(delta_write_gens)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_path = spark_tmp_path + "/PARQUET_DATA"
    src_table = spark_tmp_table_factory.get()
    def setup_src_table(spark):
        df = gen_df(spark, gen_list, length=delta_db173_wide_schema_gen_length).coalesce(1)
        df.write.parquet(src_path)
        spark.read.parquet(src_path).createOrReplaceTempView(src_table)
    with_cpu_session(setup_src_table, conf=writer_confs)
    def setup_tables(spark):
        setup_delta_dest_tables(spark, data_path,
                                lambda spark: spark.read.parquet(src_path).limit(1), use_cdf, enable_deletion_vectors)
    with_cpu_session(setup_tables, writer_confs)
    def overwrite_table(spark, path):
        spark.sql(f"INSERT OVERWRITE delta.`{path}` SELECT * FROM {src_table}")
    assert_gpu_and_cpu_writes_are_equal_collect(
        overwrite_table,
        read_delta_path,
        data_path,
        conf=_delta_confs)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_overwrite_dynamic_by_name(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    schema = "id bigint, data string, data2 string"
    with_cpu_session(lambda spark: _create_cpu_gpu_tables(spark, data_path, schema), conf=writer_confs)
    confs = _delta_confs
    _assert_sql(data_path, confs, "INSERT OVERWRITE delta.`{path}`(id, data, data2) VALUES(1L, 'a', 'b')")
    _assert_sql(data_path, confs, "INSERT OVERWRITE delta.`{path}`(data, data2, id) VALUES('b', 'd', 2L)")
    _assert_sql(data_path, confs, "INSERT OVERWRITE delta.`{path}`(data, data2, id) VALUES('c', 'e', 1)")
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_oss_delta_lake_42_or_43(),
                    reason="INSERT BY NAME schema evolution requires Delta 4.2+")
@pytest.mark.parametrize("columns", ["data, id, new_col", "new_col, data, id"])
def test_delta_insert_by_name_schema_evolution(spark_tmp_path, columns):
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_path = spark_tmp_path + "/PARQUET_DATA"
    confs = copy_and_update(_delta_confs,
                           {"spark.databricks.delta.schema.autoMerge.enabled": "true"})
    expected_schema = StructType([
        StructField("id", LongType()),
        StructField("data", StringType()),
        StructField("new_col", IntegerType())])

    def setup(spark):
        gen_df(spark, [("id", LongGen(nullable=False, min_val=0)),
                       ("data", string_gen), ("new_col", int_gen)], length=32) \
            .coalesce(1).write.parquet(src_path)
        _create_cpu_gpu_tables(spark, data_path, "id BIGINT, data STRING")
        for path in [data_path + "/CPU", data_path + "/GPU"]:
            spark.sql(f"INSERT INTO delta.`{path}` VALUES (-1L, 'existing')")

    with_cpu_session(setup, conf=_delta_confs)

    def insert(spark, path):
        # DeltaAnalysis resolves BY NAME to AppendData; the existing V1 append writer handles it.
        query = spark.sql(f"INSERT INTO delta.`{path}` BY NAME "
                          f"SELECT {columns} FROM parquet.`{src_path}`")
        assert query._jdf.queryExecution().analyzed().nodeName() == "AppendData"
        query.collect()

    def read_and_check(spark, path):
        df = read_delta_path(spark, path)
        assert df.schema == expected_schema
        expected = spark.read.parquet(src_path).select("id", "data", "new_col").union(
            spark.sql("SELECT -1L AS id, 'existing' AS data, CAST(NULL AS INT) AS new_col"))
        assert_equal(df.orderBy("id", "data", "new_col").collect(),
                     expected.orderBy("id", "data", "new_col").collect())
        logs = read_delta_logs(spark, path + "/_delta_log/*.json")
        metadata = [action["metaData"] for action in logs[max(logs)] if "metaData" in action]
        assert len(metadata) == 1, "Schema evolution must commit a metadata action"
        assert json.loads(metadata[0]["schemaString"]) == expected_schema.jsonValue()
        return df

    assert_gpu_and_cpu_writes_are_equal_collect(
        insert, read_and_check, data_path, conf=confs,
        expected_command="GpuAppendDataExecV1")
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path),
                     conf=confs)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_oss_delta_lake_42_or_43(),
                    reason="INSERT BY NAME schema evolution requires Delta 4.2+")
def test_delta_insert_by_name_schema_evolution_disabled(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs = copy_and_update(_delta_confs,
                           {"spark.databricks.delta.schema.autoMerge.enabled": "false"})
    with_cpu_session(
        lambda spark: _create_cpu_gpu_tables(spark, data_path, "id BIGINT, data STRING"),
        conf=confs)

    def insert(spark, path):
        with pytest.raises(AnalysisException) as error:
            spark.sql(f"INSERT INTO delta.`{path}` BY NAME "
                      "SELECT 'value' AS data, 42 AS new_col, 1L AS id").collect()
        return error.value.getErrorClass()

    cpu_error = with_cpu_session(lambda spark: insert(spark, data_path + "/CPU"), conf=confs)
    gpu_error = with_gpu_session(lambda spark: insert(spark, data_path + "/GPU"), conf=confs)
    assert cpu_error == gpu_error == "DELTA_METADATA_MISMATCH"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_340() and not is_databricks_runtime(), reason="Schema evolution fixed in later releases")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values_with_xfail_reasons(
                            enabled_xfail_reason=None if is_databricks173_or_later() else
                            'https://github.com/NVIDIA/spark-rapids/issues/12042'), ids=idfn)
def test_delta_overwrite_schema_evolution_arrays(spark_tmp_path, enable_deletion_vectors):
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_path = data_path + "/SRC"
    def setup_tables(spark):
        src_schema = "id INT, col2 STRING, " +\
                     "col ARRAY<STRUCT<f1: INT, f2: STRUCT<f21: STRING, f22: DATE>, f3: STRUCT<f31: STRING>>>"
        dst_schema = "id INT, col2 DATE, col ARRAY<STRUCT<f1: INT, f2: STRUCT<f21: STRING>>>"
        _create_table(spark, src_path, src_schema, enable_deletion_vectors=enable_deletion_vectors)
        spark.sql(f"INSERT INTO delta.`{src_path}` VALUES (1, '2022-11-01', " +
                  "array(struct(1, struct('s1', DATE'2022-11-01'), struct('s1'))))")
        _create_cpu_gpu_tables(spark, data_path, dst_schema, enable_deletion_vectors=enable_deletion_vectors)
    with_cpu_session(setup_tables, conf=writer_confs)
    confs = copy_and_update(_delta_confs, {"spark.databricks.delta.schema.autoMerge.enabled": "true"})
    _assert_sql(data_path, confs,
                "INSERT INTO delta.`{path}` VALUES(2, DATE'2022-11-02', array(struct(2, struct('s2'))))")
    _assert_sql(data_path, confs, "INSERT OVERWRITE delta.`{path}` " +
                f"SELECT * FROM delta.`{src_path}`")
    _assert_sql(data_path, confs, "INSERT INTO delta.`{path}` VALUES(2, DATE'2022-11-02'," +
               "array(struct(2, struct('s2', DATE'2022-11-02'), struct('s2'))))")
    _assert_sql(data_path, confs, "INSERT INTO delta.`{path}` VALUES (3, DATE'2022-11-03', " +
               "array(struct(3, struct('s3', NULL), struct(NULL))))")
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@allow_non_gpu_delta_write_if(is_before_spark_353(), reason="Dynamic partition overwrites are not supported before Spark 3.5.3")
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("mode", [
    "STATIC",
    pytest.param("DYNAMIC", marks=pytest.mark.xfail(condition=is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/9543"))
], ids=idfn)
@pytest.mark.parametrize("clause", ["", "PARTITION (id)"], ids=idfn)
def test_delta_overwrite_dynamic_missing_clauses(spark_tmp_table_factory, spark_tmp_path, mode, clause):
    data_path = spark_tmp_path + "/DELTA_DATA"
    view = spark_tmp_table_factory.get()
    confs = copy_and_update(_delta_confs,
                            {"spark.sql.sources.partitionOverwriteMode" : mode})
    def setup(spark):
        _create_cpu_gpu_tables(spark, data_path, "id bigint, data string", "id")
        spark.createDataFrame([(1, "a"), (2, "b"), (3, "c")], ("id", "data")).createOrReplaceTempView(view)
    with_cpu_session(setup, conf=writer_confs)
    _assert_sql(data_path, confs, "INSERT INTO delta.`{path}` VALUES (2L, 'dummy'), (4L, 'value')")
    _assert_sql(data_path, confs, "INSERT OVERWRITE TABLE delta.`{path}` " +
                f"{clause} SELECT * FROM {view}")


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@allow_non_gpu_delta_write_if(is_before_spark_353(), reason="Dynamic partition overwrites are not supported before Spark 3.5.3")
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
# DB-17.3 plans this INSERT OVERWRITE through V1 WriteIntoDeltaCommand, which is still
# tracked by issue #11169. Older shims resolve the same SQL through V2
# OverwriteByExpressionExecV1 and can be intercepted by GpuOverwriteByExpressionExecV1.
@pytest.mark.xfail(is_databricks173_or_later(), reason="https://github.com/NVIDIA/spark-rapids/issues/11169")
@pytest.mark.parametrize("mode", ["STATIC", "DYNAMIC"], ids=idfn)
@pytest.mark.parametrize("clause", ["PARTITION (id, p = 2)", "PARTITION (p = 2, id)", "PARTITION (p = 2)"])
def test_delta_overwrite_mixed_clause(spark_tmp_table_factory, spark_tmp_path, mode, clause):
    data_path = spark_tmp_path + "/DELTA_DATA"
    view = spark_tmp_table_factory.get()
    confs = copy_and_update(_delta_confs,
                            {"spark.sql.sources.partitionOverwriteMode" : mode})
    def setup(spark):
        _create_cpu_gpu_tables(spark, data_path, "id bigint, data string, p int", "id, p")
        spark.createDataFrame([(1, "a"), (2, "b"), (3, "c")], ("id", "data")).createOrReplaceTempView(view)
    with_cpu_session(setup, conf=writer_confs)
    _assert_sql(data_path, confs, "INSERT INTO delta.`{path}` VALUES (2L, 'dummy', 23), (4L, 'value', 2)")
    _assert_sql(data_path, confs, "INSERT OVERWRITE TABLE delta.`{path}` " +
                f"{clause} SELECT * FROM {view}")
    # Avoid checking delta log equivalence here. Using partition columns involves sorting, and
    # there's no guarantees on the task partitioning due to random sampling.

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_delta_write_round_trip_cdf_write_opt(spark_tmp_path, enable_deletion_vectors):
    gen_list = [("ints", int_gen)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs = copy_and_update(writer_confs, delta_writes_enabled_conf)
    # drop the _commit_timestamp column when comparing since it will always be different
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: get_writer_with_deletion_vector_property_set(
            gen_df(spark, gen_list).coalesce(1).write.format("delta"), enable_deletion_vectors)
            .option("delta.enableChangeDataFeed", "true")
            .save(path),
        read_delta_path_with_cdf,
        data_path,
        conf=confs)
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: get_writer_with_deletion_vector_property_set(
            gen_df(spark, gen_list).coalesce(1).write.format("delta"), enable_deletion_vectors)
            .mode("overwrite")
            .save(path),
        read_delta_path_with_cdf,
        data_path,
        conf=confs)

    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_round_trip_cdf_table_prop(spark_tmp_path):
    gen_list = [("ints", int_gen)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs = copy_and_update(writer_confs, delta_writes_enabled_conf)
    def setup_tables(spark):
        for name in ["CPU", "GPU"]:
            spark.sql("CREATE TABLE delta.`{}/{}` (ints INT) ".format(data_path, name) +
                      "USING DELTA TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    with_cpu_session(setup_tables)
    # drop the _commit_timestamp column when comparing since it will always be different
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: gen_df(spark, gen_list).coalesce(1).write.format("delta")
            .mode("append")
            .option("delta.enableChangeDataFeed", "true")
            .save(path),
        read_delta_path_with_cdf,
        data_path,
        conf=confs)
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: gen_df(spark, gen_list).coalesce(1).write.format("delta")
            .mode("overwrite")
            .save(path),
        read_delta_path_with_cdf,
        data_path,
        conf=confs)
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("ts_write", ["INT96", "TIMESTAMP_MICROS", "TIMESTAMP_MILLIS"], ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_legacy_timestamp(spark_tmp_path, ts_write):
    gen = TimestampGen(start=datetime(1, 1, 1, tzinfo=timezone.utc),
                       end=datetime(2000, 1, 1, tzinfo=timezone.utc)).with_special_case(
        datetime(1000, 1, 1, tzinfo=timezone.utc), weight=10.0)
    data_path = spark_tmp_path + "/DELTA_DATA"
    # Spark 4.0 renamed the parquet write rebase configs. Use version-appropriate keys.
    rebase_write_confs = ({
        "spark.sql.parquet.datetimeRebaseModeInWrite": "LEGACY",
        "spark.sql.parquet.int96RebaseModeInWrite": "LEGACY",
        "spark.sql.parquet.outputTimestampType": ts_write
    } if not is_before_spark_400() else {
        "spark.sql.legacy.parquet.datetimeRebaseModeInWrite": "LEGACY",
        "spark.sql.legacy.parquet.int96RebaseModeInWrite": "LEGACY",
        "spark.sql.legacy.parquet.outputTimestampType": ts_write
    })
    all_confs = copy_and_update(delta_writes_enabled_conf, rebase_write_confs)
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: unary_op_df(spark, gen).coalesce(1).write.format("delta").save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=all_confs)

@allow_non_gpu(*delta_meta_allow, "RDDScanExec", "BroadcastHashJoinExec", "BroadcastExchangeExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not (is_oss_delta_lake_40() or is_oss_delta_lake_41_to_43()),
                    reason="OSS Delta 4.x atomic overwrite")
@pytest.mark.parametrize("enable_deletion_vectors", [False, True])
@pytest.mark.parametrize("use_cdf", [False, True])
def test_delta_write_partial_overwrite_data_predicate(spark_tmp_path, enable_deletion_vectors,
                                                     use_cdf):
    data_path = spark_tmp_path + "/REPLACE_WHERE_DATA_PREDICATE"

    def setup_tables(spark):
        for suffix in ["CPU", "GPU"]:
            (spark.range(8).selectExpr("id", "id % 2 AS p", "id * 10 AS value")
             .coalesce(1).write.format("delta").partitionBy("p")
             .option("delta.enableChangeDataFeed", str(use_cdf).lower())
             .option("delta.enableDeletionVectors", str(enable_deletion_vectors).lower())
             .save(data_path + "/" + suffix))

    with_cpu_session(setup_tables, conf=_delta_confs)

    def overwrite(spark, path):
        (spark.range(4, 10).selectExpr("id", "id % 2 AS p", "id * 100 AS value")
         .write.format("delta").mode("overwrite").option("replaceWhere", "id >= 4").save(path))

    def read_result(spark, path):
        current = read_delta_path(spark, path)
        if use_cdf:
            current = (current.withColumn("_change_type", f.lit("current"))
                       .withColumn("_commit_version", f.lit(-1).cast("long")))
            return current.unionByName(read_delta_path_with_cdf(spark, path))
        return current

    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.replaceWhere.dataColumns.enabled": "true",
        "spark.databricks.delta.replaceWhere.dataColumnsWithCDF.enabled": "true",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true"})
    assert_gpu_and_cpu_writes_are_equal_collect(overwrite, read_result, data_path, conf=conf)
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu(*delta_meta_allow, delta_write_fallback_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("write_options", [{"parquet.encryption.footer.key": "k1"},
                                           {"parquet.encryption.column.keys": "k2:a"},
                                           {"parquet.encryption.footer.key": "k1", "parquet.encryption.column.keys": "k2:a"}])
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_encryption_option_fallback(spark_tmp_path, write_options):
    def write_func(spark, path):
        writer = unary_op_df(spark, int_gen).coalesce(1).write.format("delta")
        for key, value in write_options.items():
            writer.option(key , value)
        writer.save(path)
    data_path = spark_tmp_path + "/DELTA_DATA"
    assert_gpu_fallback_write(
        write_func,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        delta_write_fallback_check,
        conf=delta_writes_enabled_conf)

@allow_non_gpu(*delta_meta_allow, delta_write_fallback_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("write_options", [{"parquet.encryption.footer.key": "k1"},
                                           {"parquet.encryption.column.keys": "k2:a"},
                                           {"parquet.encryption.footer.key": "k1", "parquet.encryption.column.keys": "k2:a"}])
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_encryption_runtimeconfig_fallback(spark_tmp_path, write_options):
    data_path = spark_tmp_path + "/DELTA_DATA"
    assert_gpu_fallback_write(
        lambda spark, path: unary_op_df(spark, int_gen).coalesce(1).write.format("delta").save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        delta_write_fallback_check,
        conf=copy_and_update(write_options, delta_writes_enabled_conf))

@allow_non_gpu(*delta_meta_allow, delta_write_fallback_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("write_options", [{"parquet.encryption.footer.key": "k1"},
                                           {"parquet.encryption.column.keys": "k2:a"},
                                           {"parquet.encryption.footer.key": "k1", "parquet.encryption.column.keys": "k2:a"}])
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_encryption_hadoopconfig_fallback(spark_tmp_path, write_options):
    data_path = spark_tmp_path + "/DELTA_DATA"
    def setup_hadoop_confs(spark):
        for k, v in write_options.items():
            spark.sparkContext._jsc.hadoopConfiguration().set(k, v)
    def reset_hadoop_confs(spark):
        for k in write_options.keys():
            spark.sparkContext._jsc.hadoopConfiguration().unset(k)
    try:
        with_cpu_session(setup_hadoop_confs)
        assert_gpu_fallback_write(
            lambda spark, path: unary_op_df(spark, int_gen).coalesce(1).write.format("delta").save(path),
            lambda spark, path: spark.read.format("delta").load(path),
            data_path,
            delta_write_fallback_check,
            conf=delta_writes_enabled_conf)
    finally:
        with_cpu_session(reset_hadoop_confs)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_gzip_compression(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs=copy_and_update(delta_writes_enabled_conf, {"spark.sql.parquet.compression.codec": "gzip"})
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: spark.range(20000).selectExpr("id % 100 AS value").coalesce(1)
            .write.format("delta").save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=confs,
        expected_command="RapidsDeltaWrite")
    with_cpu_session(lambda spark: assert_parquet_files_use_codec(
        spark, spark.read.format("delta").load(data_path + '/GPU'), 'GZIP'), conf=confs)

@allow_non_gpu(*delta_meta_allow, delta_write_fallback_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_legacy_format_fallback(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs=copy_and_update(delta_writes_enabled_conf, {"spark.sql.parquet.writeLegacyFormat": "true"})
    assert_gpu_fallback_write(
        lambda spark, path: unary_op_df(spark, int_gen).coalesce(1).write.format("delta").save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        delta_write_fallback_check,
        conf=confs)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_append_only(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    gen = int_gen
    # setup initial table
    with_gpu_session(lambda spark: unary_op_df(spark, gen).coalesce(1).write.format("delta")
                     .option("delta.appendOnly", "true")
                     .save(data_path),
                     conf=delta_writes_enabled_conf)
    # verify overwrite fails
    assert_spark_exception(
        lambda: with_gpu_session(
            lambda spark: unary_op_df(spark, gen).write.format("delta").mode("overwrite").save(data_path),
            conf=delta_writes_enabled_conf),
        "This table is configured to only allow appends")

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_constraint_not_null(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    not_null_gen = StringGen(nullable=False)
    null_gen = SetValuesGen(StringType(), [None])

    # create table with not null constraint
    def setup_table(spark):
        spark.sql("CREATE TABLE delta.`{}` (a string NOT NULL) USING DELTA".format(data_path))

    with_cpu_session(setup_table)

    # verify write of non-null values does not throw
    assert_rapids_delta_write(lambda spark: unary_op_df(spark, not_null_gen).write.format("delta").mode("append").save(data_path),
                     conf=delta_writes_enabled_conf)

    # verify write of null value throws
    assert_spark_exception(
        lambda: with_gpu_session(
            lambda spark: unary_op_df(spark, null_gen).write.format("delta").mode("append").save(data_path),
            conf=delta_writes_enabled_conf),
        "NOT NULL constraint violated for column: a")

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_constraint_check(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"

    # create table with check constraint
    def setup_table(spark):
        spark.sql("CREATE TABLE delta.`{}` (id long, x long) USING DELTA".format(data_path))
        spark.sql("ALTER TABLE delta.`{}` ADD CONSTRAINT customcheck CHECK (id < x)".format(data_path))

    with_cpu_session(setup_table)

    # verify write of dataframe that passes constraint check does not fail
    def gen_good_data(spark):
        return spark.range(1024).withColumn("x", f.col("id") + 1)

    assert_rapids_delta_write(lambda spark: gen_good_data(spark).write.format("delta").mode("append").save(data_path),
                     conf=delta_writes_enabled_conf)

    # verify write of values that violate the constraint throws
    def gen_bad_data(spark):
        return gen_good_data(spark).union(spark.range(1).withColumn("x", f.col("id")))

    assert_spark_exception(
        lambda: with_gpu_session(
            lambda spark: gen_bad_data(spark).write.format("delta").mode("append").save(data_path),
            conf=delta_writes_enabled_conf),
        "CHECK constraint customcheck (id < x) violated")

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_constraint_check_fallback(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    # create table with check constraint
    def setup_table(spark):
        spark.sql("CREATE TABLE delta.`{}` (id long, x long) USING DELTA".format(data_path))
        spark.sql("ALTER TABLE delta.`{}` ADD CONSTRAINT mycheck CHECK (id + x < 1000)".format(data_path))
    with_cpu_session(setup_table)
    # create a conf that will force constraint check to fallback to CPU
    add_disable_conf = copy_and_update(delta_writes_enabled_conf, {"spark.rapids.sql.expression.Add": "false"})
    # verify write of dataframe that passes constraint check does not fail
    def gen_good_data(spark):
        return spark.range(100).withColumn("x", f.col("id") + 1)
    # TODO: Find a way to capture plan with DeltaInvariantCheckerExec
    assert_rapids_delta_write(lambda spark: gen_good_data(spark).write.format("delta").mode("append").save(data_path),
                     conf=add_disable_conf)
    # verify write of values that violate the constraint throws
    def gen_bad_data(spark):
        return spark.range(1000).withColumn("x", f.col("id") + 1)
    assert_spark_exception(
        lambda: with_gpu_session(
            lambda spark: gen_bad_data(spark).write.format("delta").mode("append").save(data_path),
            conf=add_disable_conf),
        "CHECK constraint mycheck ((id + x) < 1000) violated",)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_stat_column_limits(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs = copy_and_update(delta_writes_enabled_conf, {"spark.databricks.io.skipping.stringPrefixLength": 8})
    # maximum unicode codepoint and maximum ascii character
    umax, amax = chr(1114111), chr(0x7f)
    expected_min = {"a": "abcdefgh", "b": "abcdefg�", "c": "abcdefgh",
                    "d": "abcdefgh", "e": umax * 4, "f": umax * 4}
    # no max expected for column f since it cannot be truncated to 8 characters and remain
    # larger than the original value
    expected_max = {"a": "bcdefghi", "b": "bcdefgh�", "c": "bcdefghi" + amax,
                    "d": "bcdefghi" + umax, "e": umax * 8}
    def write_table(spark, path):
        df = spark.createDataFrame([
            ("bcdefghi", "abcdefg�", "bcdefghijk", "abcdefgh�", umax * 4, umax * 9),
            ("abcdefgh", "bcdefgh�", "abcdefghij", "bcdefghi�", umax * 8, umax * 9)],
            "a string, b string, c string, d string, e string, f string")
        df.repartition(1).write.format("delta").save(path)
    def verify_stat_limits(spark):
        log_data = read_delta_logs(spark, data_path + "/GPU/_delta_log/*.json")
        assert len(log_data) == 1, "GPU should generate exactly one Delta log"
        json_objs = list(log_data.values())[0]
        json_adds = [x["add"] for x in json_objs if "add" in x]
        assert len(json_adds) == 1, "GPU should only generate a single add in Delta log"
        stats = json.loads(json_adds[0]["stats"])
        actual_min = stats["minValues"]
        assert expected_min == actual_min, \
            f"minValues mismatch, expected: {expected_min} actual: {actual_min}"
        actual_max = stats["maxValues"]
        assert expected_max == actual_max, \
                f"maxValues stats mismatch, expected: {expected_max} actual: {actual_max}"
    assert_gpu_and_cpu_writes_are_equal_collect(
        write_table,
        read_delta_path,
        data_path,
        conf=confs)
    # Many Delta Lake versions are missing the fix from https://github.com/delta-io/delta/pull/3430
    # so instead of a full delta log compare with the CPU, focus on the reported statistics on GPU.
    with_cpu_session(verify_stat_limits)

@allow_non_gpu("CreateTableExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_generated_columns(spark_tmp_table_factory, spark_tmp_path):
    from delta.tables import DeltaTable
    def write_data(spark, path):
        DeltaTable.create(spark) \
            .tableName(spark_tmp_table_factory.get()) \
            .location(path) \
            .addColumn("id", "LONG", comment="IDs") \
            .addColumn("x", "LONG", comment="some other column") \
            .addColumn("z", "STRING", comment="a generated column",
                       generatedAlwaysAs="CONCAT('sum(id,x)=', CAST((id + x) AS STRING))") \
            .execute()
        df = spark.range(2048).withColumn("x", f.col("id") * 2)
        df.write.format("delta").mode("append").save(path)

    data_path = spark_tmp_path + "/DELTA_DATA"
    assert_gpu_and_cpu_writes_are_equal_collect(
        write_data,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=delta_writes_enabled_conf)

    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


def do_test_delta_write_identity_columns(data_path, create_data):
    assert_gpu_and_cpu_writes_are_equal_collect(
        create_data,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=delta_writes_enabled_conf)
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))
    def append_data(spark, path):
        spark.range(2048).selectExpr("id + 10 as x").write.format("delta").mode("append").save(path)
    assert_gpu_and_cpu_writes_are_equal_collect(
        append_data,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=delta_writes_enabled_conf)
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu("CreateTableExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_databricks_runtime(), reason="IdentityGenerator is missing in Databricks python API")
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_350(),
                    reason="Delta Lake identity columns for Dataframe are currently only supported on Apache Spark 3.5+")
def test_delta_write_identity_columns_df(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    # clean up redundant slashes in the path
    data_path = data_path.replace("//", "/")
    def create_data(spark, path):
        from delta.tables import DeltaTable, IdentityGenerator
        from pyspark.sql.types import LongType
        DeltaTable.create() \
            .location("file:{}".format(path)) \
            .addColumn("x", dataType=LongType()) \
            .addColumn("id", dataType=LongType(), generatedAlwaysAs=IdentityGenerator()) \
            .execute()
        spark.range(2048).selectExpr("id * id AS x").write.format("delta").mode("append").save(path)
    do_test_delta_write_identity_columns(data_path, create_data)


@allow_non_gpu("CreateTableExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks_runtime(),
                    reason="Delta Lake identity columns for SQL are currently only supported on Databricks")
def test_delta_write_identity_columns_sql(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    def create_data(spark, path):
        spark.sql("CREATE TABLE delta.`{}` (x BIGINT, id BIGINT GENERATED ALWAYS AS IDENTITY) USING DELTA".format(path))
        spark.range(2048).selectExpr("id * id AS x").write.format("delta").mode("append").save(path)
    do_test_delta_write_identity_columns(data_path, create_data)


@allow_non_gpu("CreateTableExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks_runtime(),
                    reason="Delta Lake identity columns for SQL are currently only supported on Databricks")
def test_delta_write_identity_columns_column_mapping_sql(spark_tmp_path):
    """
    With column mapping the high water mark of an identity column is tracked by physical column
    name; the second append starts from the high water mark of the first.
    """
    data_path = spark_tmp_path + "/DELTA_DATA"
    def create_data(spark, path):
        spark.sql("CREATE TABLE delta.`{}` (x BIGINT, id BIGINT GENERATED ALWAYS AS IDENTITY "
                  "(START WITH 10 INCREMENT BY 3)) USING DELTA "
                  "TBLPROPERTIES ('delta.columnMapping.mode' = 'name')".format(path))
        spark.range(2048).selectExpr("id * id AS x").write.format("delta").mode("append").save(path)
    # Column mapping assigns random physical names, so the Delta logs differ between runs by
    # design; compare only the table contents, including the second append.
    assert_gpu_and_cpu_writes_are_equal_collect(
        create_data, lambda spark, path: spark.read.format("delta").load(path), data_path,
        conf=delta_writes_enabled_conf)
    def append_data(spark, path):
        spark.range(2048).selectExpr("id + 10 as x").write.format("delta").mode("append").save(path)
    assert_gpu_and_cpu_writes_are_equal_collect(
        append_data, lambda spark, path: spark.read.format("delta").load(path), data_path,
        conf=delta_writes_enabled_conf)


@allow_non_gpu("CreateTableExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_databricks_runtime(), reason="IdentityGenerator is missing in Databricks python API")
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_350(),
                    reason="Delta Lake identity columns for Dataframe are currently only supported on Apache Spark 3.5+")
def test_delta_write_multiple_identity_columns_df(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    # clean up redundant slashes in the path
    data_path = data_path.replace("//", "/")
    def create_data(spark, path):
        from delta.tables import DeltaTable, IdentityGenerator
        from pyspark.sql.types import LongType
        DeltaTable.create() \
            .location("file:{}".format(path)) \
            .addColumn("id1", dataType=LongType(), generatedAlwaysAs=IdentityGenerator()) \
            .addColumn("x", dataType=LongType()) \
            .addColumn("id2", dataType=LongType(), generatedAlwaysAs=IdentityGenerator(start=100)) \
            .addColumn("id3", dataType=LongType(), generatedAlwaysAs=IdentityGenerator(step=11)) \
            .addColumn("id4", dataType=LongType(), generatedAlwaysAs=IdentityGenerator(start=-200,step=3)) \
            .addColumn("id5", dataType=LongType(), generatedAlwaysAs=IdentityGenerator(start=12,step=-3)) \
            .execute()
        spark.range(2048).selectExpr("id * id AS x").write.format("delta").mode("append").save(path)
    do_test_delta_write_identity_columns(data_path, create_data)


@allow_non_gpu("CreateTableExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks_runtime(),
                    reason="Delta Lake identity columns for SQL are currently only supported on Databricks")
def test_delta_write_multiple_identity_columns_sql(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    def create_data(spark, path):
        spark.sql("CREATE TABLE delta.`{}` (".format(path) +
                  "id1 BIGINT GENERATED ALWAYS AS IDENTITY, "
                  "x BIGINT, "
                  "id2 BIGINT GENERATED ALWAYS AS IDENTITY ( START WITH 100 ), "
                  "id3 BIGINT GENERATED ALWAYS AS IDENTITY ( INCREMENT BY 11 ), "
                  "id4 BIGINT GENERATED ALWAYS AS IDENTITY ( START WITH -200 INCREMENT BY 3 ), "
                  "id5 BIGINT GENERATED ALWAYS AS IDENTITY ( START WITH 12 INCREMENT BY -3 )"
                  ") USING DELTA")
        spark.range(2048).selectExpr("id * id AS x").write.format("delta").mode("append").save(path)
    do_test_delta_write_identity_columns(data_path, create_data)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_delta_write_aqe_join(spark_tmp_path, enable_deletion_vectors):
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs=copy_and_update(delta_writes_enabled_conf, {"spark.sql.adaptive.enabled": "true"})
    def do_join(spark, path):
        df = unary_op_df(spark, int_gen)
        get_writer_with_deletion_vector_property_set(
        df.join(df, ["a"], "inner").write.format("delta"), enable_deletion_vectors).save(path)
    assert_gpu_and_cpu_writes_are_equal_collect(
        do_join,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=confs)

    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))

def do_test_optimize_write(spark_tmp_path, aqe_enabled, do_write, num_chunks):
    confs=copy_and_update(delta_writes_enabled_conf, {
        "spark.sql.adaptive.enabled" : str(aqe_enabled)
    })
    data_path = os.path.join(spark_tmp_path, "DELTA_DATA1")
    do_write(confs, data_path, is_optimize_write=False)
    opmetrics = get_last_operation_metrics(os.path.join(data_path, "GPU"))
    assert int(opmetrics["numFiles"]) == num_chunks
    data_path = os.path.join(spark_tmp_path, "DELTA_DATA2")
    do_write(confs, data_path, is_optimize_write=True)
    opmetrics = get_last_operation_metrics(os.path.join(data_path, "GPU"))
    assert int(opmetrics["numFiles"]) == 1

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_353(), reason="Delta Lake optimized writes are not supported before Spark 3.5.3 on Apache Spark")
@pytest.mark.parametrize("enable_conf_key", [
    "spark.databricks.delta.optimizeWrite.enabled",
    "spark.databricks.delta.properties.defaults.autoOptimize.optimizeWrite"], ids=idfn)
@pytest.mark.parametrize("aqe_enabled", [True, False], ids=idfn)
def test_delta_write_optimized_sql_conf_aqe(spark_tmp_path, enable_conf_key, aqe_enabled):
    num_chunks = 20

    def do_write(conf, data_path, is_optimize_write):
        confs=copy_and_update(conf, {
            enable_conf_key : str(is_optimize_write)
        })
        assert_gpu_and_cpu_writes_are_equal_collect(
            lambda spark, path: unary_op_df(spark, int_gen)
                .repartition(num_chunks).write.format("delta").save(path),
            lambda spark, path: spark.read.format("delta").load(path),
            data_path,
            conf=confs)
    do_test_optimize_write(spark_tmp_path, aqe_enabled, do_write, num_chunks)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("confkey", ["optimizeWrite"], ids=idfn)
@pytest.mark.parametrize("aqe_enabled", [True, False], ids=idfn)
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_353(), reason="Delta Lake optimized writes are not supported before Spark 3.5.3 on Apache Spark")
def test_delta_write_optimized_write_opts_aqe(spark_tmp_path, confkey, aqe_enabled):
    num_chunks = 20

    def do_write(conf, data_path, is_optimize_write):
        assert_gpu_and_cpu_writes_are_equal_collect(
            lambda spark, path: unary_op_df(spark, int_gen)
                .repartition(num_chunks).write.format("delta")
                .option(confkey, str(is_optimize_write)).save(path),
            lambda spark, path: spark.read.format("delta").load(path),
            data_path,
            conf=conf)
    do_test_optimize_write(spark_tmp_path, aqe_enabled, do_write, num_chunks)

@allow_non_gpu(*delta_meta_allow, )
@delta_lake
@ignore_order
@pytest.mark.parametrize("confkey", ["delta.autoOptimize.optimizeWrite"], ids=idfn)
@pytest.mark.parametrize("aqe_enabled", [True, False], ids=idfn)
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_353(), reason="Delta Lake optimized writes are not supported before Spark 3.5.3 on Apache Spark")
def test_delta_write_optimized_table_props_aqe(spark_tmp_path, confkey, aqe_enabled):
    num_chunks = 20

    def do_write(conf, data_path, is_optimize_write):
        def setup_tables(spark):
            spark.sql("CREATE TABLE delta.`{}/CPU` (a INT) USING DELTA TBLPROPERTIES ({} = {})".format(data_path, confkey, is_optimize_write))
            spark.sql("CREATE TABLE delta.`{}/GPU` (a INT) USING DELTA TBLPROPERTIES ({} = {})".format(data_path, confkey, is_optimize_write))
        with_cpu_session(setup_tables)
        assert_gpu_and_cpu_writes_are_equal_collect(
            lambda spark, path: unary_op_df(spark, int_gen).repartition(num_chunks)
                .write.format("delta").mode("append").save(path),
            lambda spark, path: spark.read.format("delta").load(path),
            data_path,
            conf=conf)
    do_test_optimize_write(spark_tmp_path, aqe_enabled, do_write, num_chunks)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_353(), reason="Delta Lake optimized writes are not supported before Spark 3.5.3 on Apache Spark")
def test_delta_write_optimized_empty_output(spark_tmp_path):
    num_chunks = 20
    data_path = spark_tmp_path + "/DELTA_DATA"
    gen = IntegerGen(nullable=False)
    confs=copy_and_update(delta_writes_enabled_conf, {
        "spark.databricks.delta.optimizeWrite.enabled" : "true"
    })

    assert_gpu_and_cpu_writes_are_equal_collect(
        # filter everything out in the generated data
        lambda spark, path: unary_op_df(spark, gen) \
            .filter("a is null") \
            .repartition(num_chunks).write.format("delta").save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=confs)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_353(), reason="Delta Lake optimized writes are not supported before Spark 3.5.3 on Apache Spark")
def test_delta_write_optimized_supported_types(spark_tmp_path):
    num_chunks = 20
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs=copy_and_update(writer_confs, delta_writes_enabled_conf, {
        "spark.sql.execution.sortBeforeRepartition": "true",
        "spark.databricks.delta.properties.defaults.autoOptimize.optimizeWrite": "true"
    })
    simple_gens = [ byte_gen, short_gen, int_gen, long_gen, float_gen, double_gen,
                    string_gen, boolean_gen, date_gen, TimestampGen() ]
    genlist = simple_gens + \
        [ StructGen([("child" + str(i), gen) for i, gen in enumerate(simple_gens)]) ] + \
        [ StructGen([("x", StructGen([("y", int_gen)]))]) ]
    gens = [("c" + str(i), gen) for i, gen in enumerate(genlist)]
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: gen_df(spark, gens) \
            .repartition(num_chunks).write.format("delta").save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=confs)
    opmetrics = get_last_operation_metrics(data_path + "/GPU")
    assert int(opmetrics["numFiles"]) < 20

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_353(), reason="Delta Lake optimized writes are not supported before Spark 3.5.3 on Apache Spark")
def test_delta_write_optimized_supported_types_partitioned(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs=copy_and_update(writer_confs, delta_writes_enabled_conf, {
        "spark.sql.execution.sortBeforeRepartition": "true",
        "spark.databricks.delta.properties.defaults.autoOptimize.optimizeWrite": "true"
    })
    genlist = [ SetValuesGen(StringType(), ["a", "b", "c"]) ] + delta_write_gens
    gens = [("c" + str(i), gen) for i, gen in enumerate(genlist)]
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: gen_df(spark, gens, length=delta_db173_wide_schema_gen_length) \
            .write.format("delta").partitionBy("c0").save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=confs)

@allow_non_gpu(delta_optimized_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.skipif(not is_databricks_runtime(), reason="Delta Lake optimized writes are only supported on Databricks")
@pytest.mark.parametrize("gen", [
    simple_string_to_string_map_gen,
    StructGen([("x", ArrayGen(int_gen))]),
    ArrayGen(StructGen([("x", long_gen)]))], ids=idfn)
def test_delta_write_optimized_unsupported_sort_fallback(spark_tmp_path, gen):
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs=copy_and_update(delta_writes_enabled_conf, {
        "spark.sql.execution.sortBeforeRepartition": "true",
        "spark.databricks.delta.properties.defaults.autoOptimize.optimizeWrite": "true"
    })
    assert_gpu_fallback_write(
        lambda spark, path: unary_op_df(spark, gen).coalesce(1).write.format("delta").save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        delta_write_fallback_check,
        conf=confs)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_353(), reason="Delta Lake optimized writes are not supported before Spark 3.5.3 on Apache Spark")
def test_delta_write_optimized_table_confs(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    gpu_data_path = data_path + "/GPU"
    num_chunks = 20
    def do_write(confs):
        assert_gpu_and_cpu_writes_are_equal_collect(
            lambda spark, path: unary_op_df(spark, int_gen)\
                .repartition(num_chunks).write.format("delta").mode("overwrite").save(path),
            lambda spark, path: spark.read.format("delta").load(path),
            data_path,
            conf=confs)
    confs=copy_and_update(delta_writes_enabled_conf, {
        "spark.databricks.delta.optimizeWrite.enabled" : "true"
    })
    do_write(confs)
    opmetrics = get_last_operation_metrics(gpu_data_path)
    assert int(opmetrics["numFiles"]) == 1
    # Verify SQL conf takes precedence over table setting
    confs=copy_and_update(delta_writes_enabled_conf, {
        "spark.databricks.delta.optimizeWrite.enabled" : "false"
    })
    do_write(confs)
    opmetrics = get_last_operation_metrics(gpu_data_path)
    assert int(opmetrics["numFiles"]) == num_chunks
    # Verify default conf is not honored after table setting
    def do_prop_update(spark):
        spark.sql("ALTER TABLE delta.`{}`".format(gpu_data_path) +
                  " SET TBLPROPERTIES (delta.autoOptimize.optimizeWrite = true)")
    with_cpu_session(do_prop_update)
    confs=copy_and_update(delta_writes_enabled_conf, {
        "spark.databricks.delta.properties.defaults.autoOptimize.optimizeWrite" : "false"
    })
    do_write(confs)
    opmetrics = get_last_operation_metrics(gpu_data_path)
    assert int(opmetrics["numFiles"]) == 1

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_353(), reason="Delta Lake optimized writes are not supported before Spark 3.5.3 on Apache Spark")
def test_delta_write_optimized_partitioned(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    gpu_data_path = data_path + "/GPU"
    num_chunks = 20
    def do_write(confs):
        assert_gpu_and_cpu_writes_are_equal_collect(
            lambda spark, path: two_col_df(spark, int_gen, SetValuesGen(StringType(), ["x", "y"]))\
                .repartition(num_chunks).write.format("delta")\
                .mode("overwrite").partitionBy("b").save(path),
            lambda spark, path: spark.read.format("delta").load(path),
            data_path,
            conf=confs)
    confs=copy_and_update(delta_writes_enabled_conf, {
        "spark.databricks.delta.optimizeWrite.enabled" : "false"
    })
    do_write(confs)
    opmetrics = get_last_operation_metrics(gpu_data_path)
    assert int(opmetrics["numFiles"]) == 2 * num_chunks
    # Verify SQL conf takes precedence over table setting
    confs=copy_and_update(delta_writes_enabled_conf, {
        "spark.databricks.delta.optimizeWrite.enabled" : "true"
    })
    do_write(confs)
    opmetrics = get_last_operation_metrics(gpu_data_path)
    assert int(opmetrics["numFiles"]) == 2

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
# In DB-17.3, replaceWhere adds V1 WriteFilesExec plus DeltaInvariantChecker for the
# predicate, so this follows the unsupported WriteIntoDeltaCommand path tracked by #11169.
# Older shims reach V2 OverwriteByExpressionExecV1 and are intercepted on GPU.
@pytest.mark.xfail(is_databricks173_or_later(), reason="https://github.com/NVIDIA/spark-rapids/issues/11169")
def test_delta_write_partial_overwrite_replace_where(spark_tmp_path):
    gen_list = [("a", int_gen),
                ("b", SetValuesGen(StringType(), ["x", "y", "z"])),
                ("c", string_gen),
                ("d", SetValuesGen(IntegerType(), [1, 2, 3])),
                ("e", long_gen)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: gen_df(spark, gen_list).coalesce(1).write.format("delta")\
            .partitionBy("b", "d")\
            .save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=copy_and_update(writer_confs, delta_writes_enabled_conf))
    # Avoid checking delta log equivalence here. Using partition columns involves sorting, and
    # there's no guarantees on the task partitioning due to random sampling.
    #
    # overwrite with a subset of the original schema
    gen_list = [("b", SetValuesGen(StringType(), ["y"])),
                ("e", long_gen),
                ("c", string_gen),
                ("d", SetValuesGen(IntegerType(), [1, 2, 3]))]
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: gen_df(spark, gen_list).coalesce(1).write.format("delta")\
            .mode("overwrite")\
            .partitionBy("b", "d")\
            .option("replaceWhere", "b = 'y'")\
            .save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=copy_and_update(writer_confs, delta_writes_enabled_conf))
    # Avoid checking delta log equivalence here. Using partition columns involves sorting, and
    # there's no guarantees on the task partitioning due to random sampling.


@allow_non_gpu(*delta_meta_allow)
@delta_lake
def test_delta_replace_where_rejects_out_of_partition_rows(spark_tmp_path):
    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.replaceWhere.dataColumns.enabled": "false"})

    def create_tables(spark):
        for suffix in ["CPU", "GPU"]:
            (spark.range(2).selectExpr("id", "id % 2 AS p").write.format("delta")
             .partitionBy("p").save(f"{spark_tmp_path}/{suffix}"))

    with_cpu_session(create_tables, conf=conf)

    def overwrite(spark, path):
        with pytest.raises(AnalysisException, match="p=1") as error:
            (spark.range(2, 4).selectExpr("id", "id % 2 AS p").write.format("delta")
             .mode("overwrite").option("replaceWhere", "p = 0").save(path))
        assert "p = 0" in str(error.value)
        # Older PySpark versions expose the Delta error through the message only.
        get_condition = (getattr(error.value, "getCondition", None) or
                         getattr(error.value, "getErrorClass", None))
        if get_condition:
            assert get_condition() == "DELTA_REPLACE_WHERE_MISMATCH"

    with_cpu_session(lambda spark: overwrite(spark, f"{spark_tmp_path}/CPU"), conf=conf)
    assert_rapids_delta_write(lambda spark: overwrite(spark, f"{spark_tmp_path}/GPU"),
                              conf=conf, required_gpu_classes=["GpuRapidsDeltaWriteExec"],
                              require_non_empty=True)

    def check_snapshots(spark):
        for suffix in ["CPU", "GPU"]:
            path = f"{spark_tmp_path}/{suffix}"
            assert read_delta_path(spark, path).orderBy("id").collect() == [(0, 0), (1, 1)]
            history = spark.sql(f"DESCRIBE HISTORY delta.`{path}`").select("version").collect()
            assert history == [(0,)]

    with_cpu_session(check_snapshots, conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_oss_delta_lake_42_or_43(), reason="Requires Delta 4.2+ CDF writes")
@pytest.mark.parametrize("operation", ["add_only", "remove_only"])
def test_delta_cdf_non_data_changing_write(spark_tmp_path, operation):
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.optimizeWrite.enabled": "false"
    })

    def data(spark):
        return gen_df(spark, [("id", long_gen)], length=16).coalesce(1)

    def setup_tables(spark):
        for path in [data_path + "/CPU", data_path + "/GPU"]:
            data(spark).write.format("delta").option("delta.enableChangeDataFeed", "true") \
                .option("delta.enableDeletionVectors", "false").save(path)

    def write(spark, path):
        # dataChange=false is a caller assertion; these deliberately isolated commits
        # exercise add-only/remove-only action handling, not logical rearrangement.
        df = data(spark) if operation == "add_only" else data(spark).limit(0)
        mode = "append" if operation == "add_only" else "overwrite"
        df.write.format("delta").mode(mode).option("dataChange", "false").save(path)

    with_cpu_session(setup_tables, conf=conf)
    assert_gpu_and_cpu_writes_are_equal_collect(write, read_delta_path, data_path, conf=conf)

    def check(spark):
        cdf_results = []
        for path in [data_path + "/CPU", data_path + "/GPU"]:
            cdf_results.append(assert_delta_non_data_changing_commit(
                spark, path, {"add"} if operation == "add_only" else {"remove"}))
            assert spark.read.format("delta").load(path).count() == \
                (32 if operation == "add_only" else 0)
        assert_equal(*cdf_results)
        assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path)

    with_cpu_session(check, conf=conf)


@allow_non_gpu(*delta_meta_allow, delta_write_fallback_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_oss_delta_lake_42(), reason="Delta 4.2 write option fallback")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
def test_delta_replace_on_or_using_fallback(spark_tmp_path, option_name):
    data_path = spark_tmp_path + "/DELTA_DATA"

    def setup_tables(spark):
        for path in [data_path + "/CPU", data_path + "/GPU"]:
            spark.range(4).write.format("delta").save(path)

    def overwrite(spark, path):
        replacement = spark.range(2, 6)
        if option_name == "replaceOn":
            (replacement.alias("source").write.format("delta").mode("overwrite")
             .option("targetAlias", "target")
             .option("replaceOn", "target.id = source.id")
             .save(path))
        else:
            (replacement.write.format("delta").mode("overwrite")
             .option("replaceUsing", "id").save(path))

    with_cpu_session(setup_tables, conf=_delta_confs)
    assert_gpu_fallback_write(
        overwrite, read_delta_path, data_path, delta_write_fallback_check, conf=_delta_confs)


@allow_non_gpu(*delta_meta_allow, delta_write_fallback_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_oss_delta_lake_42(), reason="Delta 4.2 target alias fallback")
def test_delta_target_alias_fallback(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"

    def setup_tables(spark):
        source = spark.createDataFrame([(1, "x"), (2, "y")], "id LONG, p STRING")
        for path in [data_path + "/CPU", data_path + "/GPU"]:
            source.write.format("delta").save(path)

    def overwrite(spark, path):
        replacement = spark.createDataFrame([(3, "y")], "id LONG, p STRING")
        (replacement.write.format("delta").mode("overwrite")
         .option("replaceWhere", "target.p = 'y'")
         .option("targetAlias", "target")
         .save(path))

    with_cpu_session(setup_tables, conf=_delta_confs)
    assert_gpu_fallback_write(
        overwrite, read_delta_path, data_path, delta_write_fallback_check, conf=_delta_confs)


@allow_non_gpu(*delta_meta_allow)
# Databricks keeps the partitioned data write on the CPU. As in
# test_delta_replace_where_save_as_table_preserves_unmatched_rows, only the GPU atomic replace is
# required there.
@allow_non_gpu_conditional(is_databricks_runtime(), 'DataWritingCommandExec', 'WriteFilesExec')
@delta_lake
@ignore_order
@delta_rtas_truncate_skip
@pytest.mark.parametrize("mode", ["dynamic", "static"])
@pytest.mark.parametrize("by_path", [True, False], ids=["path", "table_name"])
@pytest.mark.parametrize("create_with_sql", [True, False], ids=["sql_create", "df_create"])
def test_delta_save_as_table_partition_overwrite_mode_option(
        spark_tmp_path, spark_tmp_table_factory, by_path, create_with_sql, mode):
    # The writer option decides what a V1 saveAsTable overwrite replaces: only the partitions in the
    # new data ("dynamic") or the whole table ("static"). The session conf is set to the opposite
    # value, so ignoring the option in either mode changes the result.
    # Without the #16647 override (#16868) the GPU replaces the whole table in dynamic mode, so the
    # CPU/GPU comparison fails first. The row-set assertion catches a different case: CPU and GPU
    # both wrong in the same way. The command is GpuAtomicReplaceTableAsSelectExec with or without
    # the override, so that check only confirms the GPU route.
    data_path = spark_tmp_path + "/DELTA_DATA"
    table_names = {"CPU": spark_tmp_table_factory.get(), "GPU": spark_tmp_table_factory.get()}

    def setup_tables(spark):
        source = spark.createDataFrame([(1, 1), (2, 2), (3, 3), (4, None)], "id LONG, p INT")
        for name, table in table_names.items():
            ident = "delta.`{}/{}`".format(data_path, name) if by_path else table
            if create_with_sql:
                spark.sql("CREATE TABLE {} (id LONG, p INT) USING delta PARTITIONED BY (p)"
                          .format(ident))
                source.write.format("delta").mode("append").saveAsTable(ident)
            else:
                source.write.format("delta").partitionBy("p").saveAsTable(ident)

    def table_ident(path):
        return "delta.`{}`".format(path) if by_path else table_names[path.rsplit("/", 1)[1]]

    def overwrite(spark, path):
        replacement = spark.createDataFrame([(10, 1), (11, 4), (12, None)], "id LONG, p INT")
        (replacement.write.format("delta").mode("overwrite").partitionBy("p")
         .option("partitionOverwriteMode", mode).saveAsTable(table_ident(path)))

    def read_table(spark, path):
        return spark.read.table(table_ident(path))

    write_confs = copy_and_update(
        _delta_confs,
        {"spark.sql.sources.partitionOverwriteMode": "static" if mode == "dynamic" else "dynamic"})
    with_cpu_session(setup_tables, conf=_delta_confs)
    assert_gpu_and_cpu_writes_are_equal_collect(
        overwrite, read_table, data_path, conf=write_confs,
        expected_command="GpuAtomicReplaceTableAsSelectExec",
        required_gpu_classes=[] if is_databricks_runtime() else None)
    # CPU/GPU parity is asserted above; also pin the rows. Dynamic keeps the untouched partitions
    # 2 and 3, static replaces the whole table.
    replaced = {(10, 1), (11, 4), (12, None)}
    expected = replaced | {(2, 2), (3, 3)} if mode == "dynamic" else replaced
    rows = with_cpu_session(
        lambda spark: {tuple(r) for r in read_table(spark, data_path + "/GPU").collect()},
        conf=_delta_confs)
    assert rows == expected


@allow_non_gpu(*delta_meta_allow)
# Databricks keeps the partitioned data write on the CPU. As in
# test_delta_replace_where_save_as_table_preserves_unmatched_rows, only the GPU atomic replace is
# required there.
@allow_non_gpu_conditional(is_databricks_runtime(), 'DataWritingCommandExec', 'WriteFilesExec')
@delta_lake
@ignore_order
@delta_rtas_truncate_skip
@pytest.mark.parametrize("replace_kind", [
    "write_to_create_or_replace", "write_to_replace", "replace_table_as_select",
    "create_or_replace_table_as_select"])
def test_delta_table_replace_ignores_dynamic_partition_overwrite(
        spark_tmp_path, spark_tmp_table_factory, replace_kind):
    # On Delta 4.3 a table replace must replace the whole table even when the session conf is
    # DYNAMIC; only an overwrite of the data may be dynamic (#16868).
    data_path = spark_tmp_path + "/DELTA_DATA"
    table_names = {"CPU": spark_tmp_table_factory.get(), "GPU": spark_tmp_table_factory.get()}
    confs = copy_and_update(_delta_confs, {"spark.sql.sources.partitionOverwriteMode": "DYNAMIC"})

    def setup_tables(spark):
        source = spark.createDataFrame([(1, 1), (2, 2), (3, 3), (4, None)], "id LONG, p INT")
        for table in table_names.values():
            spark.sql("CREATE TABLE {} (id LONG, p INT) USING delta PARTITIONED BY (p)".format(table))
            source.write.format("delta").mode("append").saveAsTable(table)

    def replace(spark, path):
        table = table_names[path.rsplit("/", 1)[1]]
        replacement = spark.createDataFrame([(10, 1), (11, 4), (12, None)], "id LONG, p INT")
        if replace_kind.startswith("write_to"):
            writer = replacement.writeTo(table).using("delta").partitionedBy("p")
            writer.createOrReplace() if replace_kind == "write_to_create_or_replace" \
                else writer.replace()
        else:
            view = spark_tmp_table_factory.get()
            replacement.createOrReplaceTempView(view)
            statement = "CREATE OR REPLACE" if replace_kind.startswith("create") else "REPLACE"
            spark.sql("{} TABLE {} USING delta PARTITIONED BY (p) AS SELECT * FROM {}"
                      .format(statement, table, view))

    def read_table(spark, path):
        return spark.read.table(table_names[path.rsplit("/", 1)[1]])

    with_cpu_session(setup_tables, conf=_delta_confs)
    assert_gpu_and_cpu_writes_are_equal_collect(
        replace, read_table, data_path, conf=confs,
        expected_command="GpuAtomicReplaceTableAsSelectExec",
        required_gpu_classes=[] if is_databricks_runtime() else None)
    rows = with_cpu_session(
        lambda spark: {tuple(r) for r in read_table(spark, data_path + "/GPU").collect()},
        conf=_delta_confs)
    if is_supported_oss_delta_lake_43():
        # Older Delta (seen on 2.3.0) also lets the session conf make a replace dynamic on the CPU,
        # so only CPU/GPU parity above is asserted there.
        assert rows == {(10, 1), (11, 4), (12, None)}


@allow_non_gpu(*delta_meta_allow, delta_write_fallback_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_oss_delta_lake_42_or_43(), reason="Delta 4.2+ write option")
def test_delta_42_or_43_null_intolerant_dpo_fallback(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"

    def setup_tables(spark):
        source = spark.createDataFrame([(1, None), (2, 1)], "id LONG, p INT")
        for path in [data_path + "/CPU", data_path + "/GPU"]:
            source.write.format("delta").partitionBy("p").save(path)

    def overwrite(spark, path):
        replacement = spark.createDataFrame([(3, None)], "id LONG, p INT")
        (replacement.write.format("delta").mode("overwrite").partitionBy("p")
         .option("partitionOverwriteMode", "dynamic")
         .option("useNullIntolerantEqualityWithDPO", "true")
         .save(path))

    with_cpu_session(setup_tables, conf=_delta_confs)
    assert_gpu_fallback_write(
        overwrite, read_delta_path, data_path, delta_write_fallback_check, conf=_delta_confs)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_oss_delta_lake_41_to_43(),
                    reason="Delta only evaluates DPO in the write commit metadata since 4.1")
def test_delta_invalid_partition_overwrite_mode_non_partitioned(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"

    def setup_tables(spark):
        for path in [data_path + "/CPU", data_path + "/GPU"]:
            spark.range(4).write.format("delta").save(path)

    # Delta skips dynamic partition overwrite for non-partitioned targets without ever validating
    # partitionOverwriteMode, but building the commit metadata evaluates it eagerly. The GPU write
    # must therefore tolerate an invalid value here exactly as the CPU write does.
    with_cpu_session(setup_tables, conf=_delta_confs)
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: spark.range(2, 6).coalesce(1).write.format("delta")
            .mode("overwrite").option("partitionOverwriteMode", "invalid_mode").save(path),
        read_delta_path,
        data_path,
        conf=_delta_confs)
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


# Delta stores a timestamp partition as a UTC instant, e.g. 2020-01-01T00:00:00.000000Z
_dpo_timestamp_re = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z$")
_dpo_date_re = re.compile(r"^(\d{4})-(\d\d)-(\d\d)$")
_dpo_decimal_re = re.compile(r"^-?\d+\.\d+$")
_dpo_integer_re = re.compile(r"^(-?)(\d+)$")

def _dpo_value_kind(value):
    for kind, pattern in (("timestamp", _dpo_timestamp_re), ("date", _dpo_date_re),
                          ("decimal", _dpo_decimal_re), ("integer", _dpo_integer_re)):
        if pattern.match(value):
            return kind
    return "string"

def _dpo_parse_instant(value):
    """Parse a UTC instant with a fraction of any length. datetime.fromisoformat accepts only 3 or
    6 fraction digits before Python 3.11."""
    match = re.match(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?Z$", value)
    micros = int((match.group(2) or "0").ljust(6, "0")[:6])
    return _datetime.strptime(match.group(1), "%Y-%m-%dT%H:%M:%S").replace(
        microsecond=micros, tzinfo=pytz.utc)

def _dpo_timestamp_session_local(instant, session_time_zone):
    """Wall clock time of `instant` in the session time zone, with an explicit offset only when
    the zone-less string would be ambiguous (the repeated hour at the end of DST)."""
    tz = pytz.timezone(session_time_zone)
    local = instant.astimezone(tz)
    text = local.strftime("%Y-%m-%d %H:%M:%S") + (
        ".%06d" % local.microsecond if local.microsecond else "")
    try:
        round_trips = tz.localize(local.replace(tzinfo=None), is_dst=None) == local
    except (pytz.AmbiguousTimeError, pytz.NonExistentTimeError):
        round_trips = False
    if round_trips:
        return text
    offset = local.strftime("%z")
    return "{}{}:{}".format(text, offset[:3], offset[3:])

# Equivalent spellings of one partition value for each kind of partition column. "unchanged" keeps
# the string Delta wrote; "mixed" (see _respell_dpo_partition_value) rotates through all of them.
_dpo_spellings = {
    "timestamp": {
        # UTC with the zero fraction dropped
        "utc_trimmed": lambda instant, tz: instant.strftime("%Y-%m-%dT%H:%M:%S") + (
            "." + ("%06d" % instant.microsecond).rstrip("0") if instant.microsecond else "") + "Z",
        # space separator and an explicit offset
        "utc_offset": lambda instant, tz: instant.strftime("%Y-%m-%d %H:%M:%S.%f") + "+00:00",
        # no zone: wall clock time in the session time zone
        "session_local": lambda instant, tz: _dpo_timestamp_session_local(instant, tz),
        "unchanged": lambda instant, tz: instant.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
    },
    "date": {
        "unpadded": lambda m: "{}-{}-{}".format(m.group(1), int(m.group(2)), int(m.group(3))),
        "unchanged": lambda m: m.group(0),
    },
    "decimal": {
        "trimmed": lambda v: v.rstrip("0").rstrip("."),  # 1.50 -> 1.5, 2.00 -> 2
        "extra_scale": lambda v: v + "00",  # 1.50 -> 1.5000
        "unchanged": lambda v: v,
    },
    "integer": {
        "zero_padded": lambda m: m.group(1) + m.group(2).zfill(5),
        "unchanged": lambda m: m.group(0),
    },
}

def _respell_dpo_partition_value(value, rank, spellings, session_time_zone):
    """
    Return an equivalent but differently spelled Delta partition string. `spellings` maps a kind
    of partition value to a spelling name; kinds it does not name are left unchanged. `rank` is the
    index of `value` among the table's distinct values of its kind, so the result depends only on
    the value and never on the order of the log.
    """
    kind = _dpo_value_kind(value)
    names = _dpo_spellings.get(kind)
    if names is None:
        return value
    name = spellings.get(kind, "unchanged")
    if name == "mixed":
        name = sorted(names)[rank % len(names)]
    if kind == "timestamp":
        instant = _dpo_parse_instant(value)
        return names[name](instant, session_time_zone)
    if kind == "decimal":
        return names[name](value)
    return names[name](re.match(_dpo_date_re if kind == "date" else _dpo_integer_re, value))

def _rewrite_dpo_partition_values(spark, data_path, new_value, must_change=True):
    """
    Rewrite every non-null AddFile partition string in the CPU and GPU table logs with
    `new_value(old_value, rank)`, where `rank` is the index of the value among the distinct values
    of its kind in that table, so both tables get identical rewrites. Asserts that each table's
    log really changed unless `must_change` is False. Returns the {old: new} map of the rewritten
    strings, which is the same for both tables.
    """
    # Use the Hadoop FileSystem API so the rewrite also works when --tmp_path is HDFS or S3.
    jvm = spark.sparkContext._jvm
    hadoop_conf = spark.sparkContext._jsc.hadoopConfiguration()
    changed_per_table = []
    renames_per_table = []
    for side in ("CPU", "GPU"):
        log_dir = jvm.org.apache.hadoop.fs.Path("{}/{}/_delta_log".format(data_path, side))
        fs = log_dir.getFileSystem(hadoop_conf)
        logs = {}
        for status in sorted(fs.listStatus(log_dir), key=lambda st: st.getPath().getName()):
            log_file = status.getPath()
            name = log_file.getName()
            # A checkpoint could serve the snapshot without the edited commit files.
            assert "checkpoint" not in name, "table has a checkpoint: " + name
            if name.endswith(".crc"):  # version checksums no longer match the edited log
                fs.delete(log_file, False)
            elif name.endswith(".json"):
                logs[log_file] = [json.loads(line) for line in
                                  spark.sparkContext.textFile(log_file.toString()).collect()
                                  if line.strip()]
        distinct = sorted({value for actions in logs.values() for action in actions
                           for value in action.get("add", {}).get("partitionValues", {}).values()
                           if value is not None})
        rank = {}
        for kind in {_dpo_value_kind(value) for value in distinct}:
            for index, value in enumerate([v for v in distinct if _dpo_value_kind(v) == kind]):
                rank[value] = index
        renames = {value: new_value(value, rank[value]) for value in distinct}
        renames_per_table.append(renames)
        changed = 0
        for log_file, actions in logs.items():
            for action in actions:
                partition_values = action.get("add", {}).get("partitionValues", {})
                for key, value in partition_values.items():
                    if value is not None:
                        partition_values[key] = renames[value]
                        changed += renames[value] != value
            out = fs.create(log_file, True)
            out.write(bytearray(("\n".join(json.dumps(a) for a in actions) + "\n").encode()))
            out.close()
        changed_per_table.append(changed)
    if must_change:
        assert all(count > 0 for count in changed_per_table), "log rewrite changed nothing"
    assert renames_per_table[0] == renames_per_table[1]
    # DeltaLog caches the snapshot built before the log was edited.
    spark.sparkContext._jvm.org.apache.spark.sql.delta.DeltaLog.clearCache()
    return renames_per_table[0]

def _respell_dpo_partition_values(spark, data_path, session_time_zone, spellings):
    return _rewrite_dpo_partition_values(
        spark, data_path,
        lambda value, rank: _respell_dpo_partition_value(value, rank, spellings, session_time_zone),
        must_change=any(name != "unchanged" for name in spellings.values()))

def _dpo_stored_string(literal):
    """The string Delta writes into the log for a partition given as `literal`."""
    return _respell_dpo_partition_value(literal, 0, {}, "UTC")

def _latest_delta_version(data_path, side):
    return with_cpu_session(lambda spark: spark.sql(
        "DESCRIBE HISTORY delta.`{}/{}`".format(data_path, side)).agg({"version": "max"}
        ).collect()[0][0])

def _removed_partition_values(data_path, side):
    """Sorted partition values of every RemoveFile in the table log."""
    def collect(spark):
        logs = read_delta_logs(spark, "{}/{}/_delta_log/*.json".format(data_path, side))
        return sorted(
            [str(sorted(a["remove"]["partitionValues"].values(), key=str))
             for acts in logs.values() for a in acts if "remove" in a])
    return with_cpu_session(collect)

_dpo_ts_a = "2020-01-01T00:00:00Z"
_dpo_ts_b = "2020-01-02T12:30:00.5Z"
_dpo_ts_micros = "2020-03-04T05:06:07.123456Z"
# Instants around DST changes in America/Los_Angeles: the last second before the spring change,
# the first second after it, and the first of the two 01:30 on the fall change (the ambiguous
# hour). The second 01:30 is left out: Delta logs a partition through its zone-less path string,
# so it would be logged with the first one's string and not as its own partition.
_dpo_ts_dst = ["2020-03-08T09:59:59Z", "2020-03-08T10:00:00Z", "2020-11-01T08:30:00Z"]

# Each case: partition column type, the value kind it respells, the partitions already in the
# table, the partitions the overwrite writes and how many existing partitions it must remove.
# Every case keeps one existing partition outside the overwrite and one new partition inside it.
# The "mixed" spelling rotates by the rank of a value among the table's distinct values, so the
# partition that is not replaced sorts last to let every spelling land on a replaced partition.
_dpo_cases = {
    "timestamp": ("timestamp", "timestamp",
                  [_dpo_ts_a, _dpo_ts_b, _dpo_ts_micros, "2020-06-01T00:00:00Z",
                   "2020-12-01T00:00:00Z", None],
                  [_dpo_ts_a, _dpo_ts_b, _dpo_ts_micros, "2020-06-01T00:00:00Z",
                   "2021-01-01T00:00:00Z", None], 5),
    "timestamp_dst": ("timestamp", "timestamp",
                      _dpo_ts_dst + ["2020-06-01T00:00:00Z", None],
                      _dpo_ts_dst + ["2021-01-01T00:00:00Z", None], 4),
    "date": ("date", "date", ["2020-01-01", "2020-02-11", "2020-12-31", "2019-06-30", None],
             ["2020-01-01", "2020-02-11", "2020-12-31", "2021-01-01", None], 4),
    "decimal": ("decimal(10,2)", "decimal", ["1.50", "-2.00", "3.25", "-0.10", None],
                ["1.50", "-2.00", "3.25", "9.99", None], 4),
    "integer": ("int", "integer", ["1", "-2", "30", "7", None],
                ["1", "-2", "30", "99", None], 4),
    # Strings are not normalized: "007" and "7" are different partitions, so "007" survives.
    "string": ("string", "string", ["007", "a", "b", "z", None],
               ["7", "a", "b", "y", None], 3),
}

def _dpo_normalization_params():
    params = []
    # The UTC spellings involve no zone conversion, so one zone is enough for them.
    for spelling, tz in (("utc_trimmed", "America/Los_Angeles"), ("utc_offset", "America/Los_Angeles"),
                         ("session_local", "UTC"), ("session_local", "America/Los_Angeles"),
                         ("mixed", "UTC"), ("mixed", "America/Los_Angeles")):
        params.append(pytest.param("timestamp", spelling, tz,
                                   id="timestamp-{}-{}".format(spelling, tz)))
    params.append(pytest.param("timestamp_dst", "session_local", "America/Los_Angeles",
                               id="timestamp_dst-session_local"))
    for case, spellings in (("date", ("unpadded",)),
                            ("decimal", ("trimmed", "extra_scale", "mixed")),
                            ("integer", ("zero_padded",)), ("string", ("unchanged",))):
        for spelling in spellings:
            params.append(pytest.param(case, spelling, "America/Los_Angeles",
                                       id="{}-{}".format(case, spelling)))
    return params

def _dpo_df(spark, rows, col_type, part_col):
    return (spark.createDataFrame([(i, v) for i, v in enumerate(rows)], "id LONG, s STRING")
            .selectExpr("id", "CAST(s AS {}) AS {}".format(col_type, part_col)))

def _dpo_overwrite(spark, path, df, part_col, entry_point):
    """Overwrite the table at `path` with `df` through one of the dynamic overwrite entry points."""
    writer = df.write.mode("overwrite")
    table = "delta.`{}`".format(path)
    if entry_point == "writer_option":
        writer.format("delta").partitionBy(part_col) \
            .option("partitionOverwriteMode", "dynamic").save(path)
    elif entry_point == "session_conf":  # spark.sql.sources.partitionOverwriteMode only
        writer.format("delta").partitionBy(part_col).save(path)
    elif entry_point == "insert_into":
        writer.insertInto(table)
    elif entry_point == "save_as_table":
        writer.format("delta").partitionBy(part_col) \
            .option("partitionOverwriteMode", "dynamic").saveAsTable(table)
    else:
        raise ValueError(entry_point)

def _setup_dpo_tables(data_path, col_type, existing, confs, column_mapping=False):
    props = "TBLPROPERTIES ('delta.columnMapping.mode' = 'name')" if column_mapping else ""
    def setup(spark):
        for path in [data_path + "/CPU", data_path + "/GPU"]:
            spark.sql("CREATE TABLE delta.`{}` (id LONG, p {}) USING delta PARTITIONED BY (p) {}"
                      .format(path, col_type, props))
            _dpo_df(spark, existing, col_type, "p").coalesce(1).write.format("delta") \
                .mode("append").save(path)
    with_cpu_session(setup, conf=confs)

def _dpo_normalization_test(spark_tmp_path, case_name, spellings, confs, expected_removes,
                            entry_point="writer_option", rename_partition_column=False,
                            matches_non_null=True):
    """
    Respell the stored partitions, overwrite the ones in `replacement` and check that exactly the
    respelled strings of the replaced partitions are removed. `matches_non_null` is False when the
    overwrite is expected to find only the null partition (raw string comparison).
    """
    col_type, _, existing, replacement, _ = _dpo_cases[case_name]
    data_path = spark_tmp_path + "/DELTA_DATA"
    _setup_dpo_tables(data_path, col_type, existing, confs, rename_partition_column)
    renames = with_cpu_session(lambda spark: _respell_dpo_partition_values(
        spark, data_path, confs["spark.sql.session.timeZone"], spellings), conf=confs)
    # Removed AddFiles carry the partition strings of the edited log, so a snapshot that ignored
    # the edit would report different strings. A null partition is logged without a value.
    expected = sorted(
        str([renames[_dpo_stored_string(v)]]) if v is not None else str([])
        for v in existing if v in replacement and (v is None or matches_non_null))
    assert len(expected) == expected_removes
    part_col = "p"
    if rename_partition_column:
        part_col = "p2"
        def do_rename(spark):
            for path in [data_path + "/CPU", data_path + "/GPU"]:
                spark.sql("ALTER TABLE delta.`{}` RENAME COLUMN p TO p2".format(path))
        with_cpu_session(do_rename, conf=confs)

    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: _dpo_overwrite(
            spark, path, _dpo_df(spark, replacement, col_type, part_col).coalesce(1),
            part_col, entry_point),
        read_delta_path,
        data_path,
        conf=confs)
    # Compare the removed AddFiles' partition values, not only the final rows. Without column
    # mapping the whole logs (including removed paths) must also be equivalent; with it the CPU
    # and GPU tables get different random physical column names, so they cannot be.
    if not rename_partition_column:
        with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))
    assert _removed_partition_values(data_path, "CPU") == expected
    assert _removed_partition_values(data_path, "GPU") == expected


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="DPO partition value normalization is available in Delta 4.3")
@pytest.mark.parametrize("case_name, spelling, tz", _dpo_normalization_params())
def test_delta_dpo_partition_value_normalization(spark_tmp_path, case_name, spelling, tz):
    confs = copy_and_update(_delta_confs, {"spark.sql.session.timeZone": tz})
    kind, expected_removes = _dpo_cases[case_name][1], _dpo_cases[case_name][4]
    # Every partition the overwrite names must be found, whatever the spelling of its stored value.
    _dpo_normalization_test(spark_tmp_path, case_name, {kind: spelling}, confs, expected_removes)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="DPO partition value normalization is available in Delta 4.3")
@pytest.mark.parametrize("entry_point", ["session_conf", "insert_into", "save_as_table"])
def test_delta_dpo_partition_value_normalization_entry_points(spark_tmp_path, entry_point):
    confs = copy_and_update(_delta_confs, {
        "spark.sql.session.timeZone": "America/Los_Angeles",
        "spark.sql.sources.partitionOverwriteMode": "DYNAMIC"})
    _dpo_normalization_test(spark_tmp_path, "timestamp", {"timestamp": "mixed"}, confs,
                            _dpo_cases["timestamp"][4], entry_point=entry_point)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="DPO partition value normalization is available in Delta 4.3")
def test_delta_dpo_partition_value_normalization_renamed_column(spark_tmp_path):
    confs = copy_and_update(_delta_confs, {"spark.sql.session.timeZone": "America/Los_Angeles"})
    _dpo_normalization_test(spark_tmp_path, "timestamp", {"timestamp": "mixed"}, confs,
                            _dpo_cases["timestamp"][4], rename_partition_column=True)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="DPO partition value normalization is available in Delta 4.3")
def test_delta_dpo_partition_value_normalization_disabled(spark_tmp_path):
    # With parsing disabled Delta compares raw strings. Every stored non-null string is respelled,
    # so none of them equals the string the overwrite writes and only the null partition matches.
    confs = copy_and_update(_delta_confs, {
        "spark.sql.session.timeZone": "UTC",
        "spark.databricks.delta.dynamicPartitionOverwrite.parsePartitionValues": "false"})
    _dpo_normalization_test(spark_tmp_path, "timestamp", {"timestamp": "utc_offset"}, confs,
                            expected_removes=1, matches_non_null=False)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="DPO partition value normalization is available in Delta 4.3")
def test_delta_dpo_empty_replacement(spark_tmp_path):
    confs = copy_and_update(_delta_confs, {"spark.sql.session.timeZone": "UTC"})
    data_path = spark_tmp_path + "/DELTA_DATA"
    existing = _dpo_cases["timestamp"][2]
    _setup_dpo_tables(data_path, "timestamp", existing, confs)
    # No new files means no partition is overwritten.
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: _dpo_overwrite(
            spark, path, _dpo_df(spark, [], "timestamp", "p"), "p", "writer_option"),
        read_delta_path,
        data_path,
        conf=confs)
    assert _removed_partition_values(data_path, "CPU") == []
    assert _removed_partition_values(data_path, "GPU") == []


def _unparseable_dpo_test(spark_tmp_path, confs):
    """
    Create the CPU and GPU tables for the unparseable partition tests: partition A is stored as an
    unparseable string and every other partition is respelled with an explicit UTC offset, so it
    matches the overwrite only when parsed. Returns the data path and the rows to overwrite with.
    """
    data_path = spark_tmp_path + "/DELTA_DATA"
    existing = [_dpo_ts_a, _dpo_ts_b, _dpo_ts_micros, None]
    replacement = [_dpo_ts_a, _dpo_ts_b, "2021-01-01T00:00:00Z", None]
    _setup_dpo_tables(data_path, "timestamp", existing, confs)
    poisoned = _dpo_stored_string(_dpo_ts_a)
    with_cpu_session(lambda spark: _rewrite_dpo_partition_values(
        spark, data_path, lambda value, rank: "not-a-timestamp" if value == poisoned else
        _respell_dpo_partition_value(value, rank, {"timestamp": "utc_offset"}, "UTC")), conf=confs)
    return data_path, replacement

def _dpo_error_identity(error):
    """What must match between CPU and GPU: the Python type and the error condition of a
    SparkThrowable (PySpark converts those, so they have no java_exception), or the Java class
    of a raw Py4JJavaError."""
    get_condition = getattr(error, "getCondition", None)
    java_exception = getattr(error, "java_exception", None)
    return (type(error), get_condition() if get_condition else None,
            java_exception.getClass().getName() if java_exception else None)

def _unparseable_overwrite(spark, path, replacement):
    _dpo_overwrite(spark, path, _dpo_df(spark, replacement, "timestamp", "p").coalesce(1),
                   "p", "writer_option")


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="DPO partition value normalization is available in Delta 4.3")
def test_delta_dpo_unparseable_partition_value_falls_back_to_strings(spark_tmp_path):
    confs = copy_and_update(_delta_confs, {
        "spark.sql.session.timeZone": "UTC",
        "spark.databricks.delta.failOnPartitionValueParsingError": "false"})
    data_path, replacement = _unparseable_dpo_test(spark_tmp_path, confs)
    # A partition value that cannot be parsed does not fail the write: Delta records telemetry
    # (not observable from Python) and compares the raw strings of every partition instead.
    with_cpu_session(lambda spark: _unparseable_overwrite(spark, data_path + "/CPU", replacement),
                     conf=confs)
    # assert_rapids_delta_write fails if the Delta write falls back to the CPU.
    assert_rapids_delta_write(
        lambda spark: _unparseable_overwrite(spark, data_path + "/GPU", replacement), conf=confs)
    def read_rows(side):
        return with_cpu_session(
            lambda spark: read_delta_path(spark, data_path + "/" + side).sort("id", "p").collect(),
            conf=confs)
    assert_equal(read_rows("CPU"), read_rows("GPU"))
    # The fallback is for the whole table, not per value: partition B is the same instant as its
    # replacement but is stored with an offset, so it survives and only the null partition (logged
    # without a value) is removed. A per-value fallback would also remove B.
    expected = [str([])]
    assert _removed_partition_values(data_path, "CPU") == expected
    assert _removed_partition_values(data_path, "GPU") == expected


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="DPO partition value normalization is available in Delta 4.3")
def test_delta_dpo_unparseable_partition_value_fails_when_configured(spark_tmp_path):
    confs = copy_and_update(_delta_confs, {
        "spark.sql.session.timeZone": "UTC",
        "spark.databricks.delta.failOnPartitionValueParsingError": "true"})
    data_path, replacement = _unparseable_dpo_test(spark_tmp_path, confs)
    versions = {side: _latest_delta_version(data_path, side) for side in ("CPU", "GPU")}
    def failed_overwrite(side, run):
        with pytest.raises(Exception) as error:
            run(lambda spark: _unparseable_overwrite(spark, "{}/{}".format(data_path, side),
                                                    replacement), conf=confs)
        assert "not-a-timestamp" in str(error.value)
        return _dpo_error_identity(error.value)

    errors = {"CPU": failed_overwrite("CPU", with_cpu_session)}
    # Capture the plans around the expected exception: assert_rapids_delta_write would skip its GPU
    # checks when the write raises.
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        errors["GPU"] = failed_overwrite("GPU", with_gpu_session)
        plans = callback.getResultsWithTimeout(10000)
        assert any(callback.contains(plan, "RapidsDeltaWrite") for plan in plans), \
            "the failing Delta write did not run on the GPU"
    finally:
        callback.endCapture()
    assert errors["CPU"] == errors["GPU"]
    # The failed overwrite commits nothing.
    for side in ("CPU", "GPU"):
        assert _latest_delta_version(data_path, side) == versions[side]
        assert _removed_partition_values(data_path, side) == []


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="DPO partition value normalization is available in Delta 4.3")
@pytest.mark.parametrize("timestamp_spelling", ["session_local", "utc_trimmed"])
def test_delta_dpo_sql_insert_overwrite_multiple_partition_columns(spark_tmp_path,
                                                                    timestamp_spelling):
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs = copy_and_update(_delta_confs, {
        "spark.sql.session.timeZone": "America/Los_Angeles",
        "spark.sql.sources.partitionOverwriteMode": "DYNAMIC"})
    ts, micros = _dpo_ts_a, _dpo_ts_micros
    rows = ("(1L, '2020-01-01', '{ts}'), (2L, '2020-01-01', '{b}'), (3L, '2020-02-11', '{ts}'),"
            " (4L, NULL, '{ts}'), (5L, '2020-02-11', NULL), (6L, '2020-12-31', '{micros}')"
            ).format(ts=ts, b=_dpo_ts_b, micros=micros)
    select = ("SELECT id, CAST(d AS DATE) AS d, CAST(ts AS TIMESTAMP) AS ts FROM VALUES {} "
              "AS t(id, d, ts)")

    def setup(spark):
        for path in [data_path + "/CPU", data_path + "/GPU"]:
            spark.sql("CREATE TABLE delta.`{}` (id LONG, d DATE, ts TIMESTAMP) USING delta "
                      "PARTITIONED BY (d, ts)".format(path))
            spark.sql("INSERT INTO delta.`{}` ".format(path) + select.format(rows))
    with_cpu_session(setup, conf=confs)
    with_cpu_session(lambda spark: _respell_dpo_partition_values(
        spark, data_path, confs["spark.sql.session.timeZone"],
        {"timestamp": timestamp_spelling, "date": "unpadded"}), conf=confs)

    # Five replacement partitions match existing ones (including both null-bearing partitions and
    # the microsecond one) and one is new. The (2020-01-01, ts_b) partition is not replaced.
    replacement = ("(10L, '2020-01-01', '{ts}'), (11L, '2020-02-11', '{ts}'),"
                   " (12L, NULL, '{ts}'), (13L, '2020-02-11', NULL),"
                   " (14L, '2021-01-01', '{ts}'), (15L, '2020-12-31', '{micros}')"
                   ).format(ts=ts, micros=micros)
    _assert_sql(data_path, confs, "INSERT OVERWRITE TABLE delta.`{path}` " + select.format(replacement))
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))
    assert len(_removed_partition_values(data_path, "CPU")) == 5

# ID mapping is supported starting in Delta Lake 2.2, but currently cannot distinguish
# Delta Lake 2.1 from 2.2 in tests. https://github.com/NVIDIA/spark-rapids/issues/9276
column_mappings = ["name"]
if is_spark_340_or_later() or is_databricks_runtime():
    column_mappings.append("id")


@delta_lake
def test_delta_optimized_write_partition_key_case_insensitive():
    def assert_partitioning(spark):
        jvm = spark.sparkContext._jvm
        output = spark.range(1).selectExpr("id AS lower_partition_key") \
            ._jdf.queryExecution().executedPlan().output()
        requested = jvm.org.apache.spark.api.python.PythonUtils \
            .toSeq(["LOWER_PARTITION_KEY"])
        partitioning = jvm.org.apache.spark.sql.rapids.delta.DeltaShufflePartitionsUtil \
            .partitioningForRebalance(output, requested, 4)

        assert partitioning.getClass().getSimpleName() == "HashPartitioning"
        assert partitioning.numPartitions() == 4
        keys = partitioning.expressions()
        assert keys.size() == 1
        assert keys.apply(0).exprId() == output.apply(0).exprId(), \
            "Case-insensitive lookup did not select the output partition attribute"

    with_gpu_session(assert_partitioning)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("mapping", column_mappings)
@pytest.mark.parametrize("optimized_write", [False, True], ids=idfn)
@pytest.mark.parametrize("aqe_enabled", [False, True], ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_write_column_name_mapping(spark_tmp_path, mapping, optimized_write, aqe_enabled):
    if optimized_write and not is_databricks_runtime() and is_before_spark_353():
        pytest.skip("Delta Lake optimized writes require Spark 3.5.3 or later on Apache Spark")
    gen_list = [("a", int_gen),
                ("b", SetValuesGen(StringType(), ["x", "y", "z"])),
                ("c", string_gen),
                ("d", SetValuesGen(IntegerType(), [1, 2, 3])),
                ("e", long_gen)]
    data_path = spark_tmp_path + "/DELTA_DATA"
    confs = copy_and_update(writer_confs, delta_writes_enabled_conf, {
        "spark.databricks.delta.properties.defaults.columnMapping.mode": mapping,
        "spark.databricks.delta.properties.defaults.minReaderVersion": "2",
        "spark.databricks.delta.properties.defaults.minWriterVersion": "5",
        "spark.sql.parquet.fieldId.read.enabled": "true",
        "spark.databricks.delta.optimizeWrite.enabled": str(optimized_write).lower(),
        "spark.sql.adaptive.enabled": str(aqe_enabled).lower(),
        "spark.sql.shuffle.partitions": "4"
    })
    # Multiple input partitions exercise the optimized-write shuffle with physical column names.
    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: gen_df(spark, gen_list, num_slices=4).write.format("delta") \
            .partitionBy("b", "d") \
            .save(path),
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=confs,
        plan_assertion=lambda callback, plans:
            assert_delta_optimized_write(callback, plans, enabled=optimized_write))

# Hash aggregate can be used in a metadata query for compaction which completely falls back
compaction_allow = "HashAggregateExec"
if is_databricks_runtime():
    # Native OPTIMIZE stays on CPU; capture also includes the preceding append.
    compaction_allow += ",ExecutedCommandExec"
@allow_non_gpu(compaction_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values_with_xfail_reasons(
                            enabled_xfail_reason=None if is_databricks173_or_later() else
                            'https://github.com/NVIDIA/spark-rapids/issues/12042'), ids=idfn)
def test_delta_compaction(spark_tmp_path, enable_deletion_vectors):
    from delta.tables import DeltaTable
    def do_write(spark,  path):
        get_writer_with_deletion_vector_property_set(spark.range(1000).write.mode("append").format("delta"), enable_deletion_vectors).save(path)
        DeltaTable.forPath(spark, path).optimize().executeCompaction()
    data_path = spark_tmp_path + "/DELTA_DATA"
    with_cpu_session(
        lambda spark: _create_cpu_gpu_tables(
            spark, data_path, "id bigint", enable_deletion_vectors=enable_deletion_vectors),
        conf=_delta_confs)
    assert_gpu_and_cpu_writes_are_equal_collect(
        do_write,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=_delta_confs)


# Local checkpoint scans and optimized zero-row plans remain on CPU; writes are accelerated.
@allow_non_gpu(*delta_meta_allow, "RDDScanExec", "EmptyRelationExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 selective replacement")
@pytest.mark.parametrize("option_name,matching_condition", [
    ("replaceOn", "target.id = source.id"),
    ("replaceOn", "target.id <=> source.id"),
    ("replaceUsing", None)])
@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.parametrize("use_cdf", [False, True])
@pytest.mark.parametrize("enable_deletion_vectors", [False, True])
@pytest.mark.parametrize("empty_source", [False, True])
def test_delta_selective_replace_save(spark_tmp_path, option_name, matching_condition, partitioned, use_cdf,
                                     enable_deletion_vectors, empty_source):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE"

    def rows(spark, start, end, multiplier):
        return spark.range(start, end).selectExpr(
            "CASE WHEN id = 4 THEN CAST(NULL AS BIGINT) ELSE id END AS id",
            "CAST(id % 2 AS INT) AS p", f"id * {multiplier} AS value")

    def setup_tables(spark):
        for suffix in ["CPU", "GPU"]:
            writer = (rows(spark, 0, 6, 10).coalesce(1).write.format("delta")
                      .option("delta.enableChangeDataFeed", str(use_cdf).lower())
                      .option("delta.enableDeletionVectors", str(enable_deletion_vectors).lower()))
            if partitioned:
                writer = writer.partitionBy("p")
            writer.save(data_path + "/" + suffix)

    with_cpu_session(setup_tables, conf=_delta_confs)

    def overwrite(spark, path):
        source = rows(spark, 2, 2 if empty_source else 7, 100)
        # save resolves by name, including the replacement keys, despite reordered columns.
        writer = (source.select("p", "value", "id").alias("source").write.format("delta")
                  .mode("overwrite"))
        if option_name == "replaceOn":
            writer = writer.option("targetAlias", "target").option(
                "replaceOn", matching_condition)
        else:
            writer = writer.option("replaceUsing", " id, id ")
        writer.save(path)

    def read_result(spark, path):
        current = read_delta_path(spark, path)
        if use_cdf:
            current = (current.withColumn("_change_type", f.lit("current"))
                       .withColumn("_commit_version", f.lit(-1).cast("long")))
            return current.unionByName(read_delta_path_with_cdf(spark, path))
        return current

    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.insertReplaceOnOrUsing.materializeSource": "all",
        # CDF for ON/USING must work independently of the replaceWhere CDF flag.
        "spark.databricks.delta.replaceWhere.dataColumnsWithCDF.enabled": "false"})
    assert_gpu_and_cpu_writes_are_equal_collect(overwrite, read_result, data_path, conf=conf)
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu(*delta_meta_allow, "RDDScanExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 atomic replacement classification")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
def test_delta_selective_replace_overrides_session_dynamic_overwrite(spark_tmp_path, option_name):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_SESSION_DPO"

    def setup_tables(spark):
        for suffix in ["CPU", "GPU"]:
            (spark.range(4).selectExpr("id", "id % 2 AS p").coalesce(1)
             .write.format("delta").partitionBy("p").save(data_path + "/" + suffix))

    with_cpu_session(setup_tables, conf=_delta_confs)

    def overwrite(spark, path):
        # The matched row moves partitions. DPO would retain its old copy, while
        # selective replacement must delete it and preserve unrelated target rows.
        writer = (spark.range(2, 3).selectExpr("id", "99L AS p").alias("source")
                  .write.format("delta").mode("overwrite"))
        if option_name == "replaceOn":
            writer = writer.option("targetAlias", "target").option(
                "replaceOn", "target.id = source.id")
        else:
            writer = writer.option("replaceUsing", "id")
        writer.save(path)

    conf = copy_and_update(_delta_confs, {"spark.sql.sources.partitionOverwriteMode": "dynamic"})
    assert_gpu_and_cpu_writes_are_equal_collect(overwrite, read_delta_path, data_path, conf=conf)

    def verify(spark):
        for suffix in ["CPU", "GPU"]:
            rows = read_delta_path(spark, data_path + "/" + suffix).orderBy("id").collect()
            assert [(row.id, row.p) for row in rows] == [(0, 0), (1, 1), (2, 99), (3, 1)]
        assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path)

    with_cpu_session(verify, conf=_delta_confs)


# CPU broadcasts are restricted to table-state metadata by assert_rapids_delta_write.
@allow_non_gpu(*delta_meta_allow, "RDDScanExec", "BroadcastHashJoinExec", "BroadcastExchangeExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 selective replacement DVs")
@pytest.mark.parametrize("option_name,matching_condition", [
    ("replaceOn", "target.id = source.id"),
    ("replaceOn", "target.id <=> source.id"),
    ("replaceOn", "target.id >= source.id AND target.id < source.id + 2"),
    ("replaceUsing", None)])
@pytest.mark.parametrize("use_cdf", [False, True])
@pytest.mark.parametrize("use_metadata_row_index", [False, True])
@pytest.mark.parametrize("aqe_enabled", [False, True])
# Disabling broadcast also shuffles Delta's CPU table-state/touched-file metadata join.
@pytest.mark.parametrize("broadcast_enabled", [
    pytest.param(False, marks=pytest.mark.allow_non_gpu_conditional(True, "SortMergeJoinExec")),
    True])
def test_delta_selective_replace_existing_dvs(spark_tmp_path, option_name, matching_condition,
                                              use_cdf, use_metadata_row_index, aqe_enabled,
                                              broadcast_enabled):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_EXISTING_DVS"

    def rows(spark, start, end, multiplier):
        return spark.range(start, end).selectExpr(
            "CASE WHEN id = 48 THEN CAST(NULL AS BIGINT) ELSE id END AS id",
            "CAST(id % 2 AS INT) AS p", f"id * {multiplier} AS value")

    def setup_tables(spark):
        for suffix in ["CPU", "GPU"]:
            path = data_path + "/" + suffix
            (rows(spark, 0, 128, 10).coalesce(1).write.format("delta").partitionBy("p")
             .option("delta.enableChangeDataFeed", str(use_cdf).lower())
             .option("delta.enableDeletionVectors", "true").save(path))
            # Give both partitions an existing DV before the GPU replacement scan.
            spark.sql(f"DELETE FROM delta.`{path}` WHERE id IN (0, 1)").collect()

    with_cpu_session(setup_tables, conf=_delta_confs)

    def overwrite(spark, path):
        # The second replacement must merge existing DVs on the original files, and
        # delete matching rows in the files inserted by the first replacement.
        for start, end, multiplier in [(32, 64, 100), (48, 80, 1000)]:
            writer = (rows(spark, start, end, multiplier).alias("source")
                      .write.format("delta").mode("overwrite"))
            if option_name == "replaceOn":
                writer = writer.option("targetAlias", "target").option(
                    "replaceOn", matching_condition)
            else:
                writer = writer.option("replaceUsing", "id")
            writer.save(path)

    def read_result(spark, path):
        current = read_delta_path(spark, path)
        if use_cdf:
            current = (current.withColumn("_change_type", f.lit("current"))
                       .withColumn("_commit_version", f.lit(-1).cast("long")))
            return current.unionByName(read_delta_path_with_cdf(spark, path))
        return current

    conf = copy_and_update(_delta_confs, {
        "spark.sql.adaptive.enabled": str(aqe_enabled).lower(),
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex":
            str(use_metadata_row_index).lower(),
        "spark.databricks.delta.insertReplaceOnOrUsing.materializeSource": "all"})
    if not broadcast_enabled:
        conf.update({"spark.sql.autoBroadcastJoinThreshold": "-1",
                     "spark.sql.adaptive.autoBroadcastJoinThreshold": "-1"})
    with_cpu_session(lambda spark: overwrite(spark, data_path + "/CPU"), conf=conf)
    # The insertion source is a checkpointed Range, so a GPU file scan proves that the
    # target scan used for DV matching ran on GPU rather than upstream metadata DELETE.
    matching_join = ("GpuBroadcastNestedLoopJoinExec" if matching_condition is not None and
                     "source.id + 2" in matching_condition else
                     "GpuBroadcastHashJoinExec" if broadcast_enabled else "GpuShuffledHashJoinExec")
    assert_rapids_delta_write(lambda spark: overwrite(spark, data_path + "/GPU"), conf=conf,
                             expected_classes=["GpuFileSourceScanExec", matching_join],
                             check_metadata_broadcasts=True)
    cpu_result = with_cpu_session(lambda spark: read_result(spark, data_path + "/CPU").collect())
    gpu_result = with_cpu_session(lambda spark: read_result(spark, data_path + "/GPU").collect())
    assert_equal(sorted(cpu_result, key=lambda row: repr(row)),
                 sorted(gpu_result, key=lambda row: repr(row)))
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu(*delta_meta_allow, "RDDScanExec", "BroadcastHashJoinExec", "BroadcastExchangeExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 selective replacement")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
@pytest.mark.parametrize("source_format", ["delta", "parquet"])
@pytest.mark.parametrize("materialize", ["auto", "all"])
@pytest.mark.parametrize("aqe_enabled", [False, True])
def test_delta_selective_replace_file_source_composite_keys(
        spark_tmp_path, option_name, source_format, materialize, aqe_enabled):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_FILE_SOURCE"
    source_path = data_path + "/SOURCE"
    # Upstream's replaceUsing helper cannot match a quoted dotted key to its source
    # attribute. Use its supported plain identifiers, and exercise quoted keys with ON.
    key_name = "key.id" if option_name == "replaceOn" else "key_id"

    def rows(spark, start, end, multiplier):
        # Each key occurs in both partitions. Matching only one key column would delete
        # unrelated rows; the dotted name also requires upstream identifier parsing.
        return spark.range(start, end).selectExpr(
            f"id % 8 AS `{key_name}`", "CAST((id DIV 8) % 2 AS INT) AS Bucket",
            f"id * {multiplier} AS value")

    def setup_tables(spark):
        (rows(spark, 6, 12, 100).selectExpr("value", "Bucket", f"`{key_name}`")
         .coalesce(1).write.format(source_format).save(source_path))
        for suffix in ["CPU", "GPU"]:
            path = data_path + "/" + suffix
            (rows(spark, 0, 64, 10).coalesce(1).write.format("delta").partitionBy("Bucket")
             .option("delta.enableChangeDataFeed", "true")
             .option("delta.enableDeletionVectors", "true").save(path))
            spark.sql(f"DELETE FROM delta.`{path}` WHERE value IN (0, 10)").collect()

    with_cpu_session(setup_tables, conf=_delta_confs)

    def materialized_source_ids(spark):
        return {info.id() for info in spark.sparkContext._jsc.sc().getRDDStorageInfo()
                if (info.name() or "").startswith("mergeMaterializedSource")}

    def overwrite(spark, path):
        before = materialized_source_ids(spark)
        source = spark.read.format(source_format).load(source_path).alias("source")
        writer = source.write.format("delta").mode("overwrite")
        if option_name == "replaceOn":
            writer = writer.option("targetAlias", "target").option(
                "replaceOn", "target.`key.id` = source.`key.id` AND target.Bucket = source.BUCKET")
        else:
            writer = writer.option("replaceUsing", " key_id, Bucket ")
        writer.save(path)
        assert materialized_source_ids(spark) == before, "Replacement leaked its checkpoint RDD"

    def read_result(spark, path):
        current = (read_delta_path(spark, path).withColumn("_change_type", f.lit("current"))
                   .withColumn("_commit_version", f.lit(-1).cast("long")))
        return current.unionByName(read_delta_path_with_cdf(spark, path))

    conf = copy_and_update(_delta_confs, {
        "spark.sql.caseSensitive": "false",
        "spark.sql.adaptive.enabled": str(aqe_enabled).lower(),
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.insertReplaceOnOrUsing.materializeSource": materialize})
    with_cpu_session(lambda spark: overwrite(spark, data_path + "/CPU"), conf=conf)
    assert_rapids_delta_write(lambda spark: overwrite(spark, data_path + "/GPU"), conf=conf,
                             expected_classes=["GpuFileSourceScanExec", "GpuBroadcastHashJoinExec"],
                             check_metadata_broadcasts=True)
    cpu_result = with_cpu_session(lambda spark: read_result(spark, data_path + "/CPU").collect())
    gpu_result = with_cpu_session(lambda spark: read_result(spark, data_path + "/GPU").collect())
    assert_equal(sorted(cpu_result, key=lambda row: repr(row)),
                 sorted(gpu_result, key=lambda row: repr(row)))
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu(*delta_meta_allow, "RDDScanExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 scoped DELETE validation")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
def test_delta_selective_replace_preserves_subquery_validation(spark_tmp_path, option_name):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_SUBQUERY_SCOPE"

    def setup_tables(spark):
        for suffix in ["CPU", "GPU"]:
            path = data_path + "/" + suffix
            spark.range(4).selectExpr("id", "id AS value").write.format("delta").save(path)
            spark.sql(f"ALTER TABLE delta.`{path}` ADD CONSTRAINT positive CHECK (value >= 0)")

    with_cpu_session(setup_tables, conf=_delta_confs)

    def overwrite(spark, path):
        key = spark.sparkContext._jvm.org.apache.spark.sql.delta.sources.DeltaSQLConf \
            .ALLOW_EXISTS_SUBQUERY_IN_DELETE().key()
        original = spark.conf.get(key, None)

        def write(multiplier):
            writer = (spark.range(2, 6).selectExpr("id", f"id * {multiplier} AS value")
                      .alias("source").write.format("delta").mode("overwrite"))
            if option_name == "replaceOn":
                writer = writer.option("targetAlias", "target").option(
                    "replaceOn", "target.id = source.id")
            else:
                writer = writer.option("replaceUsing", "id")
            writer.save(path)

        write(10)
        assert spark.conf.get(key, None) == original
        with pytest.raises(Exception, match="DELTA_REPLACE_ON_OR_USING_TABLE_CONSTRAINT_VIOLATION"):
            write(-10)
        assert spark.conf.get(key, None) == original
        # Both checks run in the same session after success and failure. The internal
        # EXISTS allowance must not enable user DELETE or replaceWhere subqueries.
        with pytest.raises(Exception, match="Subqueries are not supported"):
            spark.sql(f"DELETE FROM delta.`{path}` AS target WHERE EXISTS "
                      "(SELECT 1 FROM range(2) source WHERE source.id = target.id)").collect()
        with pytest.raises(Exception, match="Subqueries are not supported"):
            (spark.range(2, 6).selectExpr("id", "id AS value").write.format("delta")
             .mode("overwrite").option("replaceWhere", "id IN (SELECT 1)").save(path))
        assert spark.conf.get(key, None) == original

    assert_gpu_and_cpu_writes_are_equal_collect(overwrite, read_delta_path, data_path,
                                               conf=_delta_confs)
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu(*delta_meta_allow, "RDDScanExec")
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 materialized replacement")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
@pytest.mark.parametrize("aqe_enabled", [False, True])
def test_delta_selective_replace_materialized_shuffle_error_is_atomic(
        spark_tmp_path, option_name, aqe_enabled):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_SHUFFLE_FAILURE"
    source_path = spark_tmp_path + "/SHUFFLE_FAILURE_SOURCE"

    def setup_table(spark):
        (spark.range(16).coalesce(1).write.format("delta")
         .option("delta.enableDeletionVectors", "false")
         .option("delta.enableChangeDataFeed", "true").save(data_path))
        spark.range(8, 20).coalesce(1).write.parquet(source_path)

    with_cpu_session(setup_table, conf=_delta_confs)

    def overwrite(spark):
        def materialized_source_ids():
            return {info.id() for info in spark.sparkContext._jsc.sc().getRDDStorageInfo()
                    if (info.name() or "").startswith("mergeMaterializedSource")}

        before = materialized_source_ids()
        source = spark.read.parquet(source_path).alias("source")
        writer = source.write.format("delta").mode("overwrite")
        if option_name == "replaceOn":
            writer = writer.option("targetAlias", "target").option(
                "replaceOn", "target.id = source.id")
        else:
            writer = writer.option("replaceUsing", "id")
        try:
            writer.save(data_path)
        finally:
            assert materialized_source_ids() == before

    # Upstream 4.3 loses input_file_name() across the matching shuffle, including on CPU.
    # Preserve its error, checkpoint cleanup, and atomicity rather than accepting a
    # partially committed replacement. Disable broadcasts to reproduce it on small data.
    conf = copy_and_update(_delta_confs, {
        "spark.sql.adaptive.enabled": str(aqe_enabled).lower(),
        "spark.sql.autoBroadcastJoinThreshold": "-1",
        "spark.sql.adaptive.autoBroadcastJoinThreshold": "-1",
        "spark.databricks.delta.insertReplaceOnOrUsing.materializeSource": "all"})
    assert_gpu_and_cpu_error(overwrite, conf, "DELTA_FILE_TO_OVERWRITE_NOT_FOUND")

    def verify_unchanged(spark):
        assert [row.id for row in read_delta_path(spark, data_path).orderBy("id").collect()] \
            == list(range(16))
        assert spark.sql(f"DESCRIBE HISTORY delta.`{data_path}`").count() == 1
        assert read_delta_path_with_cdf(spark, data_path).count() == 16

    with_cpu_session(verify_unchanged, conf=_delta_confs)


@allow_non_gpu(*delta_meta_allow, delta_write_fallback_allow, "RDDScanExec",
               "BroadcastHashJoinExec", "BroadcastExchangeExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 command fallback")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
def test_delta_selective_replace_command_fallback(spark_tmp_path, spark_tmp_table_factory, option_name):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_COMMAND_FALLBACK"

    tables = {suffix: spark_tmp_table_factory.get() for suffix in ["CPU", "GPU"]}

    def setup(spark):
        for suffix, table in tables.items():
            (spark.range(8).write.format("delta").option("path", data_path + "/" + suffix)
             .saveAsTable(table))
    with_cpu_session(setup, conf=_delta_confs)

    def overwrite(spark, path):
        condition = "target.id = source.id" if option_name == "replaceOn" else "id"
        (spark.range(2, 4).alias("source").write.format("delta").mode("overwrite")
         .option("targetAlias", "target").option(option_name, condition)
         .insertInto(tables[path.rsplit("/", 1)[1]]))

    conf = copy_and_update(_delta_confs, {"spark.rapids.sql.format.delta.write.enabled": "false"})
    with_cpu_session(lambda spark: overwrite(spark, data_path + "/CPU"), conf=conf)
    plans = []
    assert_rapids_delta_write(lambda spark: overwrite(spark, data_path + "/GPU"), conf=conf,
                             required_gpu_classes=[], require_non_empty=True,
                             captured_plans_out=plans)
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    assert any(callback.didFallBack(plan, "ExecutedCommandExec") and
               callback.contains(plan, "DeltaInsertReplaceOnOrUsingCommand") for plan in plans)
    assert not any(callback.contains(plan, "GpuInsertReplaceOnOrUsingCommand") for plan in plans)
    assert not any(callback.contains(plan, "GpuRapidsDeltaWriteExec") for plan in plans)
    cpu_rows = with_cpu_session(lambda spark: read_delta_path(spark, data_path + "/CPU").collect())
    gpu_rows = with_cpu_session(lambda spark: read_delta_path(spark, data_path + "/GPU").collect())
    assert_equal(sorted(cpu_rows), sorted(gpu_rows))
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


# Only the matching join is disabled; the prepared command and replacement writes stay on GPU.
@allow_non_gpu(*delta_meta_allow, "RDDScanExec", "BroadcastHashJoinExec", "BroadcastExchangeExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 internal DELETE fallback")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
@pytest.mark.parametrize("enable_deletion_vectors", [False, True])
def test_delta_selective_replace_matching_fallback(spark_tmp_path, spark_tmp_table_factory,
                                                   option_name, enable_deletion_vectors):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_MATCHING_FALLBACK"

    tables = {suffix: spark_tmp_table_factory.get() for suffix in ["CPU", "GPU"]}

    def setup(spark):
        for suffix, table in tables.items():
            (spark.range(8).write.format("delta")
             .option("delta.enableDeletionVectors", str(enable_deletion_vectors).lower())
             .option("delta.enableChangeDataFeed", "true")
             .option("path", data_path + "/" + suffix).saveAsTable(table))
    with_cpu_session(setup, conf=_delta_confs)

    def overwrite(spark, path):
        condition = "target.id = source.id" if option_name == "replaceOn" else "id"
        (spark.range(2, 4).alias("source").write.format("delta").mode("overwrite")
         .option("targetAlias", "target").option(option_name, condition)
         .insertInto(tables[path.rsplit("/", 1)[1]]))

    conf = copy_and_update(_delta_confs, {
        "spark.sql.adaptive.enabled": "false",
        "spark.rapids.sql.exec.BroadcastHashJoinExec": "false"})
    with_cpu_session(lambda spark: overwrite(spark, data_path + "/CPU"), conf=conf)
    plans = []
    assert_rapids_delta_write(lambda spark: overwrite(spark, data_path + "/GPU"), conf=conf,
                             expected_command="GpuInsertReplaceOnOrUsingCommand",
                             expected_classes=["GpuFileSourceScanExec", "GpuRapidsDeltaWriteExec"],
                             forbidden_cpu_fallback_classes=["RapidsDeltaWriteExec"],
                             require_non_empty=True,
                             captured_plans_out=plans)
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    # Check LeftSemi/LeftAnti: the metadata broadcast is an inner join and cannot satisfy this.
    assert any(callback.didFallBack(plan, "BroadcastHashJoinExec") and
               ("LeftSemi" in str(plan) or "LeftAnti" in str(plan)) for plan in plans), \
        "No CPU matching join was captured inside the replacement DELETE"
    cpu_rows = with_cpu_session(lambda spark: read_delta_path_with_cdf(
        spark, data_path + "/CPU").collect())
    gpu_rows = with_cpu_session(lambda spark: read_delta_path_with_cdf(
        spark, data_path + "/GPU").collect())
    assert_equal(sorted(cpu_rows, key=repr), sorted(gpu_rows, key=repr))
    cpu_current = with_cpu_session(lambda spark: read_delta_path(spark, data_path + "/CPU").collect())
    gpu_current = with_cpu_session(lambda spark: read_delta_path(spark, data_path + "/GPU").collect())
    assert_equal(sorted(cpu_current), sorted(gpu_current))
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


def _selective_replace_matching_classes(option_name, condition, empty_source=False,
                                       enable_deletion_vectors=False, aqe_enabled=False):
    # Empty sources and false/null constants can eliminate target matching altogether.
    if empty_source or condition in ("false", "CAST(NULL AS BOOLEAN)"):
        return []
    if option_name == "replaceOn" and "target." not in condition:
        # Uncorrelated predicates become a scalar test. Non-DV DELETE is metadata-only;
        # persistent DVs still read target rows, and AQE folds the existence join to a filter.
        return (["GpuFileSourceScanExec"] + (["GpuFilterExec"] if aqe_enabled else [])
                if enable_deletion_vectors else [])
    classes = ["GpuFileSourceScanExec"]
    if option_name == "replaceUsing" or "target.id = source.id" in condition:
        return classes + ["GpuBroadcastHashJoinExec"]
    if enable_deletion_vectors and aqe_enabled:
        # AQE folds the existence side into a target filter; DV row matching uses a hash join.
        return classes + ["GpuFilterExec", "GpuBroadcastHashJoinExec"]
    classes.append("GpuBroadcastNestedLoopJoinExec")
    if " IN (SELECT" in condition:
        classes.append("GpuBroadcastHashJoinExec")
    return classes


# CPU hash broadcasts are allowed only for Delta's table-state metadata join, checked below.
@allow_non_gpu(*delta_meta_allow, "RDDScanExec", "CollectLimitExec",
               "BroadcastHashJoinExec", "BroadcastExchangeExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 selective replacement")
@pytest.mark.parametrize("option_name,matching_condition", [
    ("replaceOn", "target.id = source.id"), ("replaceOn", "target.id = 1"),
    ("replaceOn", "true"), ("replaceOn", "target.id IN (SELECT 1)"),
    ("replaceUsing", None)])
@pytest.mark.parametrize("api", ["saveAsTable", "insertInto"])
@pytest.mark.parametrize("materialize", ["all", "none"])
def test_delta_selective_replace_table_apis(spark_tmp_path, spark_tmp_table_factory,
                                          option_name, matching_condition, api, materialize):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_TABLE"
    tables = {suffix: spark_tmp_table_factory.get() for suffix in ["CPU", "GPU"]}

    def setup_tables(spark):
        for suffix, table in tables.items():
            (spark.range(6).selectExpr("id", "id * 10 AS value").write.format("delta")
             .option("path", data_path + "/" + suffix).saveAsTable(table))

    with_cpu_session(setup_tables, conf=_delta_confs)

    def overwrite(spark, path):
        source = spark.createDataFrame(
            spark.sparkContext.parallelize([(i, i * 100) for i in range(2, 7)], 2),
            "id long, value long")
        if api == "saveAsTable":
            source = source.select("value", "id")  # by-name key resolution
        else:
            source = source.selectExpr("id", "value AS renamed_value")  # by-position values
        writer = f.broadcast(source).alias("source").write.format("delta").mode("overwrite")
        if option_name == "replaceOn":
            writer = writer.option("targetAlias", "target").option(
                "replaceOn", matching_condition)
        else:
            writer = writer.option("replaceUsing", "id")
        table = tables[path.rsplit("/", 1)[1]]
        if api == "saveAsTable":
            writer.option("path", path).saveAsTable(table)
        else:
            writer.insertInto(table)

    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.insertReplaceOnOrUsing.materializeSource": materialize})
    with_cpu_session(lambda spark: overwrite(spark, data_path + "/CPU"), conf=conf)
    assert_rapids_delta_write(
        lambda spark: overwrite(spark, data_path + "/GPU"), conf=conf,
        expected_command="GpuInsertReplaceOnOrUsingCommand" if api == "insertInto" else None,
        expected_classes=_selective_replace_matching_classes(option_name, matching_condition),
        require_non_empty=True, check_metadata_broadcasts=True)
    cpu_rows = with_cpu_session(lambda spark: read_delta_path(spark, data_path + "/CPU").collect())
    gpu_rows = with_cpu_session(lambda spark: read_delta_path(spark, data_path + "/GPU").collect())
    assert_equal(sorted(cpu_rows, key=lambda row: repr(row)),
                 sorted(gpu_rows, key=lambda row: repr(row)))
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu(*delta_meta_allow, "RDDScanExec")
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 selective replacement")
@pytest.mark.parametrize("options,error", [
    ({"replaceUsing": ""}, "must not contain empty column names"),
    ({"replaceUsing": "id,"}, "must not contain empty column names"),
    ({"replaceUsing": "missing"}, "UNRESOLVED_INSERT_REPLACE_USING_COLUMN"),
    ({"replaceUsing": "id, (SELECT id)"}, "PARSE_SYNTAX_ERROR"),
    ({"replaceOn": "id = source.id"}, "DELTA_INSERT_REPLACE_ON_AMBIGUOUS_COLUMNS_IN_CONDITION"),
    ({"replaceOn": "target.missing = source.id"},
     "DELTA_INSERT_REPLACE_ON_UNRESOLVED_COLUMNS_IN_CONDITION"),
    ({"replaceWhere": "id IN (SELECT 1)"}, "Subqueries are not supported"),
    ({"replaceUsing": "id", "overwriteSchema": "true"}, "DELTA_INCOMPATIBLE_DATAFRAME_OPTIONS"),
    ({"replaceUsing": "id", "dataChange": "false"}, "DELTA_INCOMPATIBLE_DATAFRAME_OPTIONS"),
    ({"replaceUsing": "id", "partitionOverwriteMode": "static"},
     "DELTA_DYNAMIC_PARTITION_OVERWRITE_INCOMPATIBLE_REPLACE_ON_OR_USING"),
    ({"replaceUsing": "id", "replaceWhere": "id = 1"},
     "DELTA_OVERWRITE_BY_FILTER_INCOMPATIBLE_REPLACE_ON_OR_USING"),
    ({"replaceUsing": "id", "replaceOn": "target.id = source.id"},
     "DELTA_INCOMPATIBLE_DATAFRAME_OPTIONS")])
def test_delta_selective_replace_errors(spark_tmp_path, options, error):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_ERROR"
    with_cpu_session(lambda spark: spark.range(4).write.format("delta").save(data_path),
                     conf=_delta_confs)

    def overwrite(spark):
        (spark.range(2, 6).alias("source").write.format("delta").mode("overwrite")
         .option("targetAlias", "target").options(**options).save(data_path))

    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.insertReplaceOnOrUsing.materializeSource": "none"})
    assert_gpu_and_cpu_error(overwrite, conf, error)


@allow_non_gpu(*delta_meta_allow, "RDDScanExec")
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 selective replacement")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
def test_delta_selective_replace_constraint_violation(spark_tmp_path, option_name):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_CONSTRAINT"

    def setup_table(spark):
        (spark.range(4).selectExpr("id", "id AS value").write.format("delta").save(data_path))
        spark.sql(f"ALTER TABLE delta.`{data_path}` ADD CONSTRAINT positive CHECK (value >= 0)")

    with_cpu_session(setup_table, conf=_delta_confs)

    def overwrite(spark):
        writer = (spark.range(2, 6).selectExpr("id", "-id AS value").alias("source")
                  .write.format("delta").mode("overwrite"))
        if option_name == "replaceOn":
            writer = writer.option("targetAlias", "target").option(
                "replaceOn", "target.id = source.id")
        else:
            writer = writer.option("replaceUsing", "id")
        writer.save(data_path)

    assert_gpu_and_cpu_error(overwrite, _delta_confs,
                             "DELTA_REPLACE_ON_OR_USING_TABLE_CONSTRAINT_VIOLATION")
    assert with_cpu_session(lambda spark: spark.read.format("delta").load(data_path).count()) == 4


@allow_non_gpu(*delta_meta_allow, "RDDScanExec")
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 selective replacement")
def test_delta_selective_replace_using_misaligned_insert(spark_tmp_path, spark_tmp_table_factory):
    table = spark_tmp_table_factory.get()
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_MISALIGNED"

    def setup_table(spark):
        (spark.range(4).selectExpr("id", "id * 10 AS value").write.format("delta")
         .option("path", data_path).saveAsTable(table))

    with_cpu_session(setup_table, conf=_delta_confs)

    def overwrite(spark):
        (spark.range(2, 6).selectExpr("id * 100 AS value", "id").write.format("delta")
         .mode("overwrite").option("replaceUsing", "id").insertInto(table))

    assert_gpu_and_cpu_error(overwrite, _delta_confs,
                             "INSERT_REPLACE_USING_DISALLOW_MISALIGNED_COLUMNS")
    assert with_cpu_session(lambda spark: spark.table(table).count()) == 4


@allow_non_gpu(*delta_meta_allow, "RDDScanExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 selective replacement")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
def test_delta_selective_replace_preserves_clustering(spark_tmp_path, option_name):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_CLUSTERING"

    def setup_tables(spark):
        for suffix in ["CPU", "GPU"]:
            path = data_path + "/" + suffix
            spark.sql(f"CREATE TABLE delta.`{path}` (id LONG, value LONG) "
                      "USING DELTA CLUSTER BY (id)")
            (spark.range(6).selectExpr("id", "id * 10 AS value").write.format("delta")
             .mode("append").save(path))

    with_cpu_session(setup_tables, conf=_delta_confs)

    def overwrite(spark, path):
        writer = (spark.range(2, 7).selectExpr("id", "id * 100 AS value").alias("source")
                  .write.format("delta").mode("overwrite"))
        if option_name == "replaceOn":
            writer = writer.option("targetAlias", "target").option(
                "replaceOn", "target.id = source.id")
        else:
            writer = writer.option("replaceUsing", "id")
        writer.save(path)

    assert_gpu_and_cpu_writes_are_equal_collect(
        overwrite, read_delta_path, data_path, conf=_delta_confs)

    def check_metadata(spark):
        for suffix in ["CPU", "GPU"]:
            path = data_path + "/" + suffix
            clustering = spark.sql(f"DESCRIBE DETAIL delta.`{path}`").select("clusteringColumns")
            assert clustering.first()[0] == ["id"]
        assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path)

    with_cpu_session(check_metadata)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 target alias resolution")
@pytest.mark.parametrize("data_columns_enabled", [False, True])
def test_delta_selective_replace_where_alias(spark_tmp_path, data_columns_enabled):
    data_path = spark_tmp_path + "/REPLACE_WHERE_ALIAS"

    def setup_tables(spark):
        for suffix in ["CPU", "GPU"]:
            (spark.range(4).selectExpr("id", "id % 2 AS p").write.format("delta")
             .partitionBy("p").save(data_path + "/" + suffix))

    with_cpu_session(setup_tables, conf=_delta_confs)

    def overwrite(spark, path):
        (spark.range(7, 8).selectExpr("id", "id % 2 AS p").write.format("delta")
         .mode("overwrite").option("replaceWhere", "target.p = 1")
         .option("targetAlias", "target").save(path))

    conf = copy_and_update(_delta_confs, {
        "spark.databricks.delta.replaceWhere.dataColumns.enabled": str(data_columns_enabled).lower()})
    assert_gpu_and_cpu_writes_are_equal_collect(overwrite, read_delta_path, data_path, conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 writer feature gates")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
@pytest.mark.parametrize("api", ["save", "v2_overwrite", "v2_append", "v2_dpo"])
def test_delta_selective_replace_disabled_option(spark_tmp_path, option_name, api):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_DISABLED"
    with_cpu_session(lambda spark: spark.range(4).selectExpr("id", "id % 2 AS p")
                     .write.format("delta").partitionBy("p").save(data_path), conf=_delta_confs)

    def overwrite(spark):
        condition = "target.id = source.id" if option_name == "replaceOn" else "id"
        source = spark.range(2, 6).selectExpr("id", "id % 2 AS p").alias("source")
        if api == "save":
            (source.write.format("delta").mode("overwrite").option("targetAlias", "target")
             .option(option_name, condition).save(data_path))
        else:
            writer = source.writeTo(f"delta.`{data_path}`").option(option_name, condition)
            if api == "v2_overwrite":
                writer.overwrite(f.lit(True))
            elif api == "v2_append":
                writer.append()
            else:
                writer.overwritePartitions()

    conf = copy_and_update(_delta_confs, {
        f"spark.databricks.delta.{option_name}.dataframe.writer.enabled": "false"})
    assert_gpu_and_cpu_error(overwrite, conf, "DELTA_OPERATION_NOT_ALLOWED")

    def unchanged(spark):
        assert [row.id for row in read_delta_path(spark, data_path).orderBy("id").collect()] \
            == list(range(4))
        assert spark.sql(f"DESCRIBE HISTORY delta.`{data_path}`").count() == 1
    with_cpu_session(unchanged, conf=_delta_confs)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 write origin parity")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
@pytest.mark.parametrize("api", ["v2_overwrite", "sql_overwrite"])
def test_delta_selective_replace_plain_writer_rejected(
        spark_tmp_path, spark_tmp_table_factory, option_name, api):
    table = spark_tmp_table_factory.get()
    path = spark_tmp_path + "/PLAIN_REPLACEMENT"
    with_cpu_session(lambda spark: spark.range(4).write.format("delta")
                     .option("path", path).saveAsTable(table), conf=_delta_confs)

    def overwrite(spark):
        condition = "target.id = source.id" if option_name == "replaceOn" else "id"
        if api == "v2_overwrite":
            (spark.range(2, 6).selectExpr("id AS id").writeTo(table).option(option_name, condition)
             .overwrite(f.lit(True)))
        else:
            spark.sql(f"INSERT OVERWRITE {table} WITH ('{option_name}'='{condition}') "
                      "SELECT id FROM range(2, 6)").collect()

    error = ("DELTA_INSERT_REPLACE_ON_UNRESOLVED_COLUMNS_IN_CONDITION"
             if option_name == "replaceOn" else "replaceUsing requires targetAlias")
    assert_gpu_and_cpu_error(overwrite, _delta_confs, error)

    def unchanged(spark):
        assert [row.id for row in spark.table(table).orderBy("id").collect()] == list(range(4))
        assert spark.sql(f"DESCRIBE HISTORY {table}").count() == 1
    with_cpu_session(unchanged, conf=_delta_confs)


# The plain writer accepts a constant replaceOn on a projected source. Its uncorrelated
# EXISTS is a scalar query whose driver-side CollectLimit remains on CPU.
@allow_non_gpu(*delta_meta_allow, "CollectLimitExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 V2 replaceOn parity")
def test_delta_selective_replace_v2_constant_on(spark_tmp_path):
    data_path = spark_tmp_path + "/V2_CONSTANT_ON"
    def setup_tables(spark):
        for suffix in ["CPU", "GPU"]:
            spark.range(4).write.format("delta").save(data_path + "/" + suffix)
    with_cpu_session(setup_tables, conf=_delta_confs)

    def overwrite(spark, path):
        (spark.range(2, 6).selectExpr("id AS id").writeTo(f"delta.`{path}`")
         .option("replaceOn", "true").overwrite(f.lit(True)))
    assert_gpu_and_cpu_writes_are_equal_collect(overwrite, read_delta_path, data_path, conf=_delta_confs)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 append ignores replacement")
@pytest.mark.parametrize("api", ["v2_append", "insert_into"])
def test_delta_selective_replace_plain_append(spark_tmp_path, api):
    data_path = spark_tmp_path + "/PLAIN_APPEND"
    with_cpu_session(lambda spark: _create_cpu_gpu_tables(spark, data_path, "id bigint"),
                     conf=_delta_confs)

    def append(spark, path):
        # Plain append does not resolve this malformed condition or materialize its source.
        writer = spark.range(3).writeTo(f"delta.`{path}`") if api == "v2_append" else None
        if writer is not None:
            writer.option("replaceOn", "invalid predicate (").append()
        else:
            (spark.range(3).write.option("replaceOn", "invalid predicate (")
             .insertInto(f"delta.`{path}`"))
    assert_gpu_and_cpu_writes_are_equal_collect(append, read_delta_path, data_path, conf=_delta_confs)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 validation order")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
def test_delta_selective_replace_ignore_invalid_options(spark_tmp_path, option_name):
    path = spark_tmp_path + "/IGNORE_REPLACEMENT"
    with_cpu_session(lambda spark: spark.range(4).write.format("delta").save(path), conf=_delta_confs)

    def ignore(spark):
        (spark.range(2).write.format("delta").mode("ignore")
         .option(option_name, "target.id = source.id" if option_name == "replaceOn" else "id")
         .option("dataChange", "false").save(path))
    with_cpu_session(ignore, conf=_delta_confs)
    with_gpu_session(ignore, conf=_delta_confs)
    assert with_cpu_session(lambda spark: read_delta_path(spark, path).count()) == 4
    assert with_cpu_session(lambda spark: spark.sql(f"DESCRIBE HISTORY delta.`{path}`").count()) == 1


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 validation precedence")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
@pytest.mark.parametrize("mode,error", [("errorifexists", "DELTA_PATH_EXISTS"),
                                       ("overwrite", "schema mismatch")])
def test_delta_selective_replace_validation_precedence(spark_tmp_path, option_name, mode, error):
    path = spark_tmp_path + "/VALIDATION_PRECEDENCE"
    with_cpu_session(lambda spark: spark.range(4).write.format("delta").save(path), conf=_delta_confs)

    def overwrite(spark):
        (spark.range(2).selectExpr("id", "id AS extra").write.format("delta").mode(mode)
         .option(option_name, "target.id = source.id" if option_name == "replaceOn" else "id")
         .option("dataChange", "false").save(path))
    assert_gpu_and_cpu_error(overwrite, _delta_confs, error)
    assert with_cpu_session(lambda spark: spark.sql(f"DESCRIBE HISTORY delta.`{path}`").count()) == 1


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 V2 option validation")
@pytest.mark.parametrize("option_name", ["replaceOn", "replaceUsing"])
def test_delta_selective_replace_v2_rejected(spark_tmp_path, spark_tmp_table_factory, option_name):
    table = spark_tmp_table_factory.get()
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_V2"
    with_cpu_session(lambda spark: spark.range(4).write.format("delta")
                     .option("path", data_path).saveAsTable(table), conf=_delta_confs)

    def overwrite(spark):
        condition = "target.id = source.id" if option_name == "replaceOn" else "id"
        (spark.range(2, 6).alias("source").writeTo(table).using("delta")
         .option("targetAlias", "target").option(option_name, condition).replace())

    assert_gpu_and_cpu_error(overwrite, _delta_confs,
                             "DELTA_DFV2_CREATE_REPLACE_INCOMPATIBLE_REPLACE_ON_OR_USING")
    assert with_cpu_session(lambda spark: spark.table(table).count()) == 4


# Only metadata hash broadcasts and the scalar-subquery CollectLimit stay on CPU.
@allow_non_gpu(*delta_meta_allow, "RDDScanExec", "EmptyRelationExec", "CollectLimitExec",
               "BroadcastExchangeExec", "BroadcastHashJoinExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(), reason="Delta 4.3 replaceOn expression resolution")
@pytest.mark.parametrize("condition", [
    "target.id IN (SELECT 1)", "target.id = 1", "true", "false",
    "CAST(NULL AS BOOLEAN)", "source.id = 3",
    "target.id = source.id AND source.id IN (SELECT 3)",
    pytest.param("target.id = (SELECT 1)", id="scalar_subquery"),
    pytest.param("EXISTS (SELECT 1)", id="exists_subquery"),
    pytest.param("target.id IN (SELECT id FROM range(1, 3))", id="range_subquery")])
@pytest.mark.parametrize("aqe_enabled", [False, True])
@pytest.mark.parametrize("enable_deletion_vectors", [False, True])
@pytest.mark.parametrize("empty_source", [False, True])
@pytest.mark.parametrize("materialize", ["none", "auto", "all"])
def test_delta_selective_replace_on_expressions(spark_tmp_path, condition, aqe_enabled,
                                               enable_deletion_vectors, empty_source, materialize):
    data_path = spark_tmp_path + "/SELECTIVE_REPLACE_ON_EXPRESSIONS"

    def setup_tables(spark):
        for suffix in ["CPU", "GPU"]:
            (spark.range(4).write.format("delta")
             .option("delta.enableDeletionVectors", str(enable_deletion_vectors).lower())
             .option("delta.enableChangeDataFeed", "true").save(data_path + "/" + suffix))

    with_cpu_session(setup_tables, conf=_delta_confs)

    def overwrite(spark, path):
        # Keep source cardinality opaque; broadcast its existence/key input to avoid
        # upstream's non-DV file-identity failure when the target side is exchanged.
        source = spark.createDataFrame(
            spark.sparkContext.parallelize([(i,) for i in range(2, 2 if empty_source else 6)], 2),
            "id long")
        (f.broadcast(source).alias("source").write.format("delta")
         .mode("overwrite").option("targetAlias", "target").option("replaceOn", condition)
         .save(path))

    def read_result(spark, path):
        current = (read_delta_path(spark, path).withColumn("_change_type", f.lit("current"))
                   .withColumn("_commit_version", f.lit(-1).cast("long")))
        return current.unionByName(read_delta_path_with_cdf(spark, path))

    conf = copy_and_update(_delta_confs, {
        "spark.sql.adaptive.enabled": str(aqe_enabled).lower(),
        "spark.databricks.delta.insertReplaceOnOrUsing.materializeSource": materialize})
    with_cpu_session(lambda spark: overwrite(spark, data_path + "/CPU"), conf=conf)
    assert_rapids_delta_write(
        lambda spark: overwrite(spark, data_path + "/GPU"), conf=conf,
        expected_classes=_selective_replace_matching_classes(
            "replaceOn", condition, empty_source, enable_deletion_vectors, aqe_enabled),
        require_non_empty=True, check_metadata_broadcasts=True)
    cpu_rows = with_cpu_session(lambda spark: read_result(spark, data_path + "/CPU").collect())
    gpu_rows = with_cpu_session(lambda spark: read_result(spark, data_path + "/GPU").collect())
    assert_equal(sorted(cpu_rows, key=lambda row: repr(row)),
                 sorted(gpu_rows, key=lambda row: repr(row)))
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(), reason="DBR 17.3 Delta write AQE planning")
@pytest.mark.parametrize("operation,aqe_enabled,optimize_write", [
    pytest.param("update_literal", True, False, id="update-literal"),
    pytest.param("update_subquery", True, False, id="update-subquery"),
    pytest.param("merge", True, True, id="merge-optimized"),
    pytest.param("merge", True, False, id="merge-unoptimized"),
    pytest.param("merge", False, True, id="merge-no-aqe"),
])
def test_delta_db173_dml_aqe_gpu_stub(
        spark_tmp_path, operation, aqe_enabled, optimize_write):
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf, {
        "spark.sql.adaptive.enabled": str(aqe_enabled).lower(),
        "spark.sql.shuffle.partitions": "4",
        "spark.databricks.delta.optimizeWrite.enabled": str(optimize_write).lower(),
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.rapids.sql.command.UpdateCommand": "true",
        "spark.rapids.sql.command.UpdateCommandEdge": "true",
        "spark.rapids.sql.command.MergeIntoCommand": "true",
        "spark.rapids.sql.command.MergeIntoCommandEdge": "true",
        "spark.rapids.sql.delta.lowShuffleMerge.enabled": "false",
    })
    row_count = 4096
    source_rows = 1024
    source_path = spark_tmp_path + "/SOURCE"
    cpu_path = spark_tmp_path + "/CPU"
    gpu_path = spark_tmp_path + "/GPU"

    def setup(spark):
        spark.range(row_count).selectExpr(
            "CAST(id AS INT) AS intF", "CAST(id % 32 AS BYTE) AS byteF") \
            .write.parquet(source_path)
        for path in (cpu_path, gpu_path):
            spark.read.parquet(source_path).write.format("delta") \
                .option("delta.enableDeletionVectors", "false").save(path)

    # CPU setup is outside plan capture, so it cannot satisfy GPU command/write assertions.
    with_cpu_session(setup, conf=conf)

    def run_dml(spark, path):
        source = f"(SELECT intF FROM parquet.`{source_path}` WHERE intF < {source_rows})"
        if operation == "update_literal":
            statement = f"UPDATE delta.`{path}` SET byteF = byteF + 1 WHERE intF % 7 = 0"
        elif operation == "update_subquery":
            statement = (f"UPDATE delta.`{path}` SET byteF = byteF + 1 "
                         f"WHERE intF IN (SELECT intF FROM {source})")
        else:
            statement = (f"MERGE INTO delta.`{path}` t USING {source} s ON t.intF = s.intF "
                         "WHEN MATCHED THEN UPDATE SET byteF = t.byteF + 1")
        return spark.sql(statement).collect()

    cpu_result = with_cpu_session(lambda spark: run_dml(spark, cpu_path), conf=conf)
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCaptureWithWritePlans()
    try:
        gpu_result = with_gpu_session(lambda spark: run_dml(spark, gpu_path), conf=conf)
        plans = callback.getResultsWithTimeout(10000)
        command = "GpuMergeIntoCommand" if operation == "merge" else "GpuUpdateCommand"
        assert any(callback.contains(plan, command) for plan in plans), \
            f"{command} was not executed"
        writes = [node for plan in plans for node in collect_plan_nodes(plan)
                  if node.getClass().getSimpleName() == "GpuRapidsDeltaWriteExec"]
        assert writes, "DML did not execute GpuRapidsDeltaWriteExec"
        if operation == "merge":
            assert any(callback.contains(plan, "GpuRapidsProcessDeltaMergeJoinExec")
                       for plan in plans), "MERGE did not execute its GPU join processor"
        assert not any(callback.didFallBack(plan, "RapidsDeltaWriteExec") for plan in plans), \
            "DML write used CPU RapidsDeltaWriteExec"
        # The writer adds optimized exchanges after QueryExecution prepares its stub.
        # Inspect the captured final writer tree, then require a task-updated metric so
        # merely constructing an unused exchange cannot satisfy this assertion.
        writer_plans = [plan for plan in plans
                        if callback.contains(plan, "GpuRapidsDeltaWriteExec")]
        optimized_exchanges = [node for plan in writer_plans
                               for node in collect_plan_nodes(plan)
                               if node.getClass().getSimpleName() ==
                               "GpuOptimizeWriteExchangeExec"]
        assert bool(optimized_exchanges) == optimize_write, \
            "DML did not use the requested GPU optimized-write plan"
        assert not any(callback.didFallBack(plan, "OptimizeWriteExchangeExec")
                       for plan in writer_plans), "DML used CPU optimized-write exchange"
        for exchange in optimized_exchanges:
            assert exchange.metrics().apply("numPartitions").value() > 0, \
                "GPU optimized-write exchange did not execute any read partitions"
        if aqe_enabled and operation != "update_literal":
            assert any(node.getClass().getSimpleName() == "AdaptiveSparkPlanExec"
                       for write in writes for node in collect_plan_nodes(write)), \
                "Shuffled DML write did not execute an adaptive child"
    finally:
        callback.endCapture()

    assert_equal(cpu_result, gpu_result)
    changed_rows = (row_count + 6) // 7 if operation == "update_literal" else source_rows
    assert gpu_result[0][0] == changed_rows

    def read_rows(spark, path):
        return [tuple(row) for row in spark.read.format("delta").load(path)
                .orderBy("intF").collect()]

    cpu_rows = with_cpu_session(lambda spark: read_rows(spark, cpu_path), conf=conf)
    gpu_rows = with_cpu_session(lambda spark: read_rows(spark, gpu_path), conf=conf)
    assert_equal(cpu_rows, gpu_rows)
    assert_equal(gpu_rows, [(i, i % 32 + int(
        i % 7 == 0 if operation == "update_literal" else i < source_rows))
        for i in range(row_count)])
    metric = "numTargetRowsUpdated" if operation == "merge" else "numUpdatedRows"
    for path in (cpu_path, gpu_path):
        assert int(get_last_operation_metrics(path)[metric]) == changed_rows


def _data_page_types(spark, table):
    """Names of the Parquet data page classes (DataPageV1/DataPageV2) read from the page headers
    of every data file in the table."""
    jvm = spark.sparkContext._jvm
    conf = spark.sparkContext._jsc.hadoopConfiguration()
    files = spark.table(table).inputFiles()
    assert files
    page_types = set()
    for file in files:
        reader = jvm.org.apache.parquet.hadoop.ParquetFileReader.open(
            conf, jvm.org.apache.hadoop.fs.Path(jvm.java.net.URI(file)))
        try:
            columns = reader.getFooter().getFileMetaData().getSchema().getColumns()
            row_group = reader.readNextRowGroup()
            while row_group is not None:
                for column in columns:
                    page_reader = row_group.getPageReader(column)
                    page = page_reader.readPage()
                    while page is not None:
                        page_types.add(page.getClass().getSimpleName())
                        page = page_reader.readPage()
                row_group = reader.readNextRowGroup()
        finally:
            reader.close()
    return page_types


@contextmanager
def _hadoop_writer_version(spark, enabled):
    """Requests Parquet v2 through the live Hadoop configuration while `enabled`. Spark before 4.2
    drops Delta's own write option, so this is what makes a CPU write really produce DataPageV2
    there, whichever of the Delta settings asked for it."""
    hadoop_conf = spark.sparkContext._jsc.hadoopConfiguration()
    previous = hadoop_conf.get("parquet.writer.version")
    if enabled:
        hadoop_conf.set("parquet.writer.version", "v2")
    try:
        yield
    finally:
        if previous is None:
            hadoop_conf.unset("parquet.writer.version")
        else:
            hadoop_conf.set("parquet.writer.version", previous)


def _wrote_on_gpu(func, conf):
    """Runs `func` in a GPU session and returns whether a GPU Delta write was executed."""
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        with_gpu_session(func, conf=conf)
        plans = callback.getResultsWithTimeout(10000)
        # The CPU RapidsDeltaWriteExec matches a looser name, so a fallback would look like a
        # GPU write.
        return any(callback.contains(plan, "GpuRapidsDeltaWriteExec") for plan in plans)
    finally:
        callback.endCapture()


_parquet_format_version_fallback = {
    "append": "AppendDataExecV1",
    "ctas": "AtomicCreateTableAsSelectExec",
    "rtas": "AtomicReplaceTableAsSelectExec"
}

# CREATE OR REPLACE TABLE ... AS SELECT on an existing table also stages an overwrite.
_parquet_format_version_allow = ["AppendDataExecV1", "AtomicCreateTableAsSelectExec",
                                 "AtomicReplaceTableAsSelectExec", "OverwriteByExpressionExecV1",
                                 "ExecutedCommandExec", *delta_meta_allow]

_parquet_format_version_query = "SELECT id, CAST(id AS STRING) AS s FROM range(64)"


def _parquet_format_version_writer(base_table, write_mode, version, v2_pages=False):
    """Returns a function writing the test data into a table. `version` is the value of
    delta.parquet.format.version, or None to leave the property unset. With `v2_pages` the CPU
    is also asked for DataPageV2 through the Hadoop configuration."""
    property_sql = (f"TBLPROPERTIES ('delta.parquet.format.version' = '{version}')"
                    if version is not None else "")
    if write_mode == "append":
        def create_tables(spark):
            for suffix in ("cpu", "gpu"):
                spark.sql(f"CREATE TABLE {base_table}_{suffix} (id BIGINT, s STRING) "
                          f"USING DELTA {property_sql}")
        with_cpu_session(create_tables, conf=delta_writes_enabled_conf)

    def write_table(spark, table):
        with _hadoop_writer_version(spark, v2_pages):
            if write_mode == "append":
                spark.sql(f"INSERT INTO {table} {_parquet_format_version_query}")
            else:
                command = "CREATE TABLE" if write_mode == "ctas" else "CREATE OR REPLACE TABLE"
                spark.sql(f"{command} {table} USING DELTA {property_sql} "
                          f"AS {_parquet_format_version_query}")
    return write_table


def _page_types_and_rows(base_table, conf):
    """Page types of the CPU and GPU written tables, after checking they hold the same rows."""
    def read(spark, table):
        return spark.table(table).orderBy("id").collect()
    assert_equal(
        with_cpu_session(lambda spark: read(spark, f"{base_table}_cpu"), conf=conf),
        with_cpu_session(lambda spark: read(spark, f"{base_table}_gpu"), conf=conf))
    return tuple(
        with_cpu_session(lambda spark: _data_page_types(spark, f"{base_table}_{suffix}"),
                         conf=conf) for suffix in ("cpu", "gpu"))


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("write_mode", ["append", "ctas", "rtas"])
@pytest.mark.parametrize("version", ["2.12.0", "2.99.1"])
def test_delta_43_parquet_format_version_v2_fallback(spark_tmp_table_factory, write_mode, version):
    """The GPU writer only emits DataPageV1, so a DataPageV2 request must run on the CPU and
    produce DataPageV2 pages."""
    base_table = spark_tmp_table_factory.get()
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    assert_gpu_fallback_write_sql(
        _parquet_format_version_writer(base_table, write_mode, version, v2_pages=True),
        lambda spark, table: spark.table(table).orderBy("id"), base_table,
        [_parquet_format_version_fallback[write_mode]], conf=conf)
    cpu_pages, gpu_pages = _page_types_and_rows(base_table, conf)
    assert cpu_pages == gpu_pages == {"DataPageV2"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("write_mode", ["append", "ctas", "rtas"])
@pytest.mark.parametrize("version", ["1.0.0", None, "2.5.0"], ids=["v1", "absent", "resolves_to_v1"])
def test_delta_43_parquet_format_version_v1_on_gpu(spark_tmp_table_factory, write_mode, version):
    """Default and explicit v1 tables, and versions Delta 4.3 resolves down to v1, are still
    written by the GPU, as DataPageV1."""
    base_table = spark_tmp_table_factory.get()
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    write_table = _parquet_format_version_writer(base_table, write_mode, version)
    assert_rapids_delta_write(
        lambda spark: write_table(spark, f"{base_table}_gpu"), conf,
        require_non_empty=True, forbidden_cpu_fallback_classes=[
            _parquet_format_version_fallback[write_mode]])
    with_cpu_session(lambda spark: write_table(spark, f"{base_table}_cpu"), conf=conf)
    cpu_pages, gpu_pages = _page_types_and_rows(base_table, conf)
    assert gpu_pages == {"DataPageV1"}
    assert cpu_pages == {"DataPageV1"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
def test_delta_43_parquet_writer_version_conf_fallback(spark_tmp_table_factory):
    """Without a table property Delta falls back to the parquet.writer.version session conf."""
    base_table = spark_tmp_table_factory.get()
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf,
                           {"parquet.writer.version": "v2"})
    write_table = _parquet_format_version_writer(base_table, "append", None, v2_pages=True)
    assert_gpu_fallback_write_sql(
        write_table, lambda spark, table: spark.table(table).orderBy("id"), base_table,
        ["AppendDataExecV1"], conf=conf)
    cpu_pages, gpu_pages = _page_types_and_rows(base_table, conf)
    assert cpu_pages == gpu_pages == {"DataPageV2"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("spelling", [
    ("TBLPROPERTIES ('delta.parquet.format.version' = '{v}')", {}),
    ("TBLPROPERTIES ('Delta.Parquet.Format.Version' = '{v}')", {}),
    ("", {"spark.databricks.delta.properties.defaults.parquet.format.version": "{v}"}),
], ids=["canonical_key", "mixed_case_key", "session_default"])
@pytest.mark.parametrize("write_mode", ["ctas", "rtas"])
@pytest.mark.parametrize("version", ["1.0.0", "2.12.0"], ids=["v1_gpu", "v2_cpu"])
def test_delta_43_parquet_format_version_new_table_spellings(
        spark_tmp_table_factory, spelling, write_mode, version):
    """A version set with a differently cased key, or only through Delta's table property
    default, still applies to the table a CTAS or RTAS creates."""
    properties, extra_conf = spelling
    table = spark_tmp_table_factory.get()
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf,
                           {k: v.format(v=version) for k, v in extra_conf.items()})
    command = "CREATE TABLE" if write_mode == "ctas" else "CREATE OR REPLACE TABLE"

    def write(spark):
        with _hadoop_writer_version(spark, version == "2.12.0"):
            spark.sql(f"{command} {table} USING DELTA {properties.format(v=version)} "
                      f"AS {_parquet_format_version_query}").collect()
    assert _wrote_on_gpu(write, conf) == (version == "1.0.0")
    assert with_cpu_session(lambda spark: _data_page_types(spark, table), conf=conf) == \
        {"DataPageV1" if version == "1.0.0" else "DataPageV2"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("mode", ["append", "overwrite"])
@pytest.mark.parametrize("version", ["1.0.0", "2.12.0"], ids=["v1_gpu", "v2_cpu"])
def test_delta_43_parquet_format_version_new_path_default(spark_tmp_path, mode, version):
    """Saving to a path with no table creates it with Delta's table property defaults, which may
    be the only place the version is requested."""
    path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf,
                           {"spark.databricks.delta.properties.defaults.parquet.format.version":
                            version})
    # Delta caches the log of a path with no table, and its empty snapshot keeps the defaults
    # of the session that first looked, which here had none.
    with_cpu_session(lambda spark: spark._jvm.org.apache.spark.sql.delta.DeltaLog.forTable(
        spark._jsparkSession, path) and None, conf=delta_writes_enabled_conf)

    def write(spark):
        with _hadoop_writer_version(spark, version == "2.12.0"):
            spark.sql(_parquet_format_version_query).write.format("delta").mode(mode).save(path)
    assert _wrote_on_gpu(write, conf) == (version == "1.0.0")
    assert with_cpu_session(lambda spark: _data_page_types(spark, f"delta.`{path}`"), conf=conf) \
        == {"DataPageV1" if version == "1.0.0" else "DataPageV2"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("mode", ["append", "overwrite"])
@pytest.mark.parametrize("case", [
    # (option key, option value, session default, expected to write on the GPU)
    ("delta.parquet.format.version", "2.12.0", None, False),
    ("DELTA.PARQUET.FORMAT.VERSION", "2.12.0", "1.0.0", False),
    ("delta.parquet.format.version", "1.0.0", "2.12.0", True),
    ("DELTA.PARQUET.FORMAT.VERSION", "1.0.0", None, True),
], ids=["v2_option", "v2_upper_key_over_v1_default", "v1_option_over_v2_default",
        "v1_upper_key"])
def test_delta_43_parquet_format_version_new_path_option(spark_tmp_path, mode, case):
    """A save to a new path persists its `delta.*` write options as table properties, so a
    version requested that way applies even though the path has no snapshot to read it from."""
    key, version, default, expect_gpu = case
    path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf,
                           {"spark.databricks.delta.properties.defaults.parquet.format.version":
                            default} if default else {})

    def write(spark):
        with _hadoop_writer_version(spark, version == "2.12.0"):
            spark.sql(_parquet_format_version_query).write.format("delta").mode(mode) \
                .option(key, version).save(path)
    assert _wrote_on_gpu(write, conf) == expect_gpu
    assert with_cpu_session(lambda spark: _data_page_types(spark, f"delta.`{path}`"), conf=conf) \
        == {"DataPageV1" if expect_gpu else "DataPageV2"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("write_mode", ["ctas", "rtas"])
@pytest.mark.parametrize("case", [
    # (explicit property key, explicit value, session default, expected to write on the GPU)
    ("DELTA.PARQUET.FORMAT.VERSION", "2.12.0", "1.0.0", False),
    ("Delta.Parquet.Format.Version", "1.0.0", "2.12.0", True),
], ids=["v2_explicit_over_v1_default", "v1_explicit_over_v2_default"])
def test_delta_43_parquet_format_version_explicit_property_beats_default(
        spark_tmp_table_factory, write_mode, case):
    """An explicit property replaces the session default whatever the case of its key."""
    key, version, default, expect_gpu = case
    table = spark_tmp_table_factory.get()
    conf = copy_and_update(
        writer_confs, delta_writes_enabled_conf,
        {"spark.databricks.delta.properties.defaults.parquet.format.version": default})
    command = "CREATE TABLE" if write_mode == "ctas" else "CREATE OR REPLACE TABLE"

    def write(spark):
        with _hadoop_writer_version(spark, version == "2.12.0"):
            spark.sql(f"{command} {table} USING DELTA TBLPROPERTIES ('{key}' = '{version}') "
                      f"AS {_parquet_format_version_query}").collect()
    assert _wrote_on_gpu(write, conf) == expect_gpu
    assert with_cpu_session(lambda spark: _data_page_types(spark, table), conf=conf) == \
        {"DataPageV1" if expect_gpu else "DataPageV2"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("write_mode", ["ctas", "rtas"])
@pytest.mark.parametrize("api", ["sql_options", "dataframe_writer_v2"])
@pytest.mark.parametrize("version", ["v1", "v2"], ids=["v1_gpu", "v2_cpu"])
@pytest.mark.parametrize("option_key", ["parquet.writer.version", "PARQUET.WRITER.VERSION"])
def test_delta_43_parquet_writer_version_option_ctas_rtas(
        spark_tmp_table_factory, write_mode, api, version, option_key):
    """A `parquet.writer.version` write option given to a CTAS or RTAS is part of the plan's
    write options, and decides whether the write runs on the GPU. Delta matches the option
    whatever its case, so a v2 option in any case must not be planned on the GPU, which would
    fail at write time."""
    table = spark_tmp_table_factory.get()
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    if write_mode == "rtas":
        with_cpu_session(lambda spark: spark.sql(
            f"CREATE TABLE {table} (id BIGINT, s STRING) USING DELTA").collect(), conf=conf)

    def write(spark):
        with _hadoop_writer_version(spark, version == "v2"):
            if api == "sql_options":
                command = "CREATE TABLE" if write_mode == "ctas" else "CREATE OR REPLACE TABLE"
                spark.sql(f"{command} {table} USING DELTA "
                          f"OPTIONS ('{option_key}' = '{version}') "
                          f"AS {_parquet_format_version_query}").collect()
            else:
                writer = spark.sql(_parquet_format_version_query).writeTo(table) \
                    .using("delta").option(option_key, version)
                writer.create() if write_mode == "ctas" else writer.createOrReplace()
    assert _wrote_on_gpu(write, conf) == (version == "v1")
    assert with_cpu_session(lambda spark: _data_page_types(spark, table), conf=conf) == \
        {"DataPageV1" if version == "v1" else "DataPageV2"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("write_mode", ["ctas", "rtas"])
@pytest.mark.parametrize("version", ["v1", "v2"], ids=["v1", "v2"])
@pytest.mark.parametrize("key", ["parquet.writer.version", "PARQUET.WRITER.VERSION"],
                         ids=["exact_key", "mixed_case_key"])
def test_delta_43_parquet_writer_version_property(
        spark_tmp_table_factory, write_mode, version, key):
    """Delta reads `parquet.writer.version` from the table properties by its exact key, and
    ignores any other spelling, so the CPU writes DataPageV1 for it. The GPU must fall back for
    a v2 value Delta honors and may write the rest, with exactly the pages the CPU writes."""
    base_table = spark_tmp_table_factory.get()
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    command = "CREATE TABLE" if write_mode == "ctas" else "CREATE OR REPLACE TABLE"
    if write_mode == "rtas":
        def create_tables(spark):
            for suffix in ("cpu", "gpu"):
                spark.sql(f"CREATE TABLE {base_table}_{suffix} (id BIGINT, s STRING) "
                          "USING DELTA")
        with_cpu_session(create_tables, conf=conf)

    def write(spark, table):
        spark.sql(f"{command} {table} USING DELTA TBLPROPERTIES ('{key}' = '{version}') "
                  f"AS {_parquet_format_version_query}").collect()
    cpu_table, gpu_table = f"{base_table}_cpu", f"{base_table}_gpu"
    with_cpu_session(lambda spark: write(spark, cpu_table), conf=conf)
    honored = key == "parquet.writer.version" and version == "v2"
    assert _wrote_on_gpu(lambda spark: write(spark, gpu_table), conf) == (not honored)
    cpu_pages, gpu_pages = _page_types_and_rows(base_table, conf)
    assert cpu_pages == gpu_pages == {"DataPageV2" if honored else "DataPageV1"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
def test_delta_43_parquet_format_version_stored_writer_version_property_beats_format_version(
        spark_tmp_table_factory):
    """A `parquet.writer.version=v1` table property takes precedence over
    `delta.parquet.format.version=2.12.0` on an existing table. Both the planner and the write
    must resolve v1, so the append stays on the GPU, succeeds and writes DataPageV1, like the CPU."""
    base_table = spark_tmp_table_factory.get()
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)

    def create_tables(spark):
        for suffix in ("cpu", "gpu"):
            spark.sql(f"CREATE TABLE {base_table}_{suffix} (id BIGINT, s STRING) USING DELTA "
                      "TBLPROPERTIES ('parquet.writer.version' = 'v1', "
                      "'delta.parquet.format.version' = '2.12.0')")
    with_cpu_session(create_tables, conf=conf)

    def append(spark, table):
        spark.sql(_parquet_format_version_query).write.format("delta").mode("append") \
            .saveAsTable(table)
    cpu_table, gpu_table = f"{base_table}_cpu", f"{base_table}_gpu"
    with_cpu_session(lambda spark: append(spark, cpu_table), conf=conf)
    assert _wrote_on_gpu(lambda spark: append(spark, gpu_table), conf)
    cpu_pages, gpu_pages = _page_types_and_rows(base_table, conf)
    assert cpu_pages == gpu_pages == {"DataPageV1"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("write_mode", ["ctas", "rtas"])
@pytest.mark.parametrize("version", ["1.0.0", "2.12.0"], ids=["v1_gpu", "v2_cpu"])
def test_delta_43_parquet_format_version_property_option_dataframe_writer_v2(
        spark_tmp_table_factory, write_mode, version):
    """DataFrameWriterV2 keeps `delta.parquet.format.version` in the write options, and Delta
    persists it as a table property when the write creates the table."""
    table = spark_tmp_table_factory.get()
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    if write_mode == "rtas":
        with_cpu_session(lambda spark: spark.sql(
            f"CREATE TABLE {table} (id BIGINT, s STRING) USING DELTA").collect(), conf=conf)

    def write(spark):
        with _hadoop_writer_version(spark, version == "2.12.0"):
            writer = spark.sql(_parquet_format_version_query).writeTo(table) \
                .using("delta").option("delta.parquet.format.version", version)
            writer.create() if write_mode == "ctas" else writer.createOrReplace()
    assert _wrote_on_gpu(write, conf) == (version == "1.0.0")
    assert with_cpu_session(lambda spark: _data_page_types(spark, table), conf=conf) == \
        {"DataPageV1" if version == "1.0.0" else "DataPageV2"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("api", ["sql_insert", "dataframe_append"])
def test_delta_43_parquet_format_version_existing_table_ignores_creation_default(
        spark_tmp_path, api):
    """Table property defaults apply when a table is created, not to a table that exists. A
    propertyless table at version 0 is written on the GPU with DataPageV1 under a v2 default."""
    path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    with_cpu_session(lambda spark: spark.sql(
        f"CREATE TABLE delta.`{path}` (id BIGINT, s STRING) USING DELTA").collect(), conf=conf)
    v2_default_conf = copy_and_update(
        conf, {"spark.databricks.delta.properties.defaults.parquet.format.version": "2.12.0"})

    def write(spark):
        if api == "sql_insert":
            spark.sql(f"INSERT INTO delta.`{path}` {_parquet_format_version_query}").collect()
        else:
            spark.sql(_parquet_format_version_query).write.format("delta").mode("append") \
                .save(path)
    assert _wrote_on_gpu(write, v2_default_conf)
    assert with_cpu_session(lambda spark: _data_page_types(spark, f"delta.`{path}`"),
                            conf=conf) == {"DataPageV1"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("mode", ["append", "overwrite"])
@pytest.mark.parametrize("primed_default,default", [("1.0.0", "2.12.0"), ("2.12.0", "1.0.0")],
                         ids=["v1_cached_v2_session", "v2_cached_v1_session"])
def test_delta_43_parquet_format_version_new_path_default_cached_by_other_session(
        spark_tmp_path, mode, primed_default, default):
    """Delta caches the empty snapshot of a path with the defaults of the session that first
    looked at it. A save creates the table with its own session's defaults, which are the ones
    that decide, so a v1 cache must not hide a v2 default and a v2 cache must not force a
    fallback."""
    path = spark_tmp_path + "/DELTA_DATA"
    key = "spark.databricks.delta.properties.defaults.parquet.format.version"
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf, {key: default})
    with_cpu_session(lambda spark: spark._jvm.org.apache.spark.sql.delta.DeltaLog.forTable(
        spark._jsparkSession, path) and None,
        conf=copy_and_update(delta_writes_enabled_conf, {key: primed_default}))
    expect_gpu = default == "1.0.0"

    def write(spark):
        with _hadoop_writer_version(spark, not expect_gpu):
            spark.sql(_parquet_format_version_query).write.format("delta").mode(mode).save(path)
    assert _wrote_on_gpu(write, conf) == expect_gpu
    assert with_cpu_session(lambda spark: _data_page_types(spark, f"delta.`{path}`"), conf=conf) \
        == {"DataPageV1" if expect_gpu else "DataPageV2"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("write_mode", ["ctas", "rtas"])
@pytest.mark.parametrize("table_property,option", [("1.0.0", "2.12.0"), ("2.12.0", "1.0.0")],
                         ids=["option_v2_over_property_v1", "option_v1_over_property_v2"])
def test_delta_43_parquet_format_version_dataframe_writer_v2_option_beats_property(
        spark_tmp_table_factory, write_mode, table_property, option):
    """DataFrameWriterV2 given the version as both a table property and a write option creates
    the table with the write option's value, and that is the value that decides where it runs."""
    table = spark_tmp_table_factory.get()
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    if write_mode == "rtas":
        with_cpu_session(lambda spark: spark.sql(
            f"CREATE TABLE {table} (id BIGINT, s STRING) USING DELTA").collect(), conf=conf)

    def write(spark):
        with _hadoop_writer_version(spark, option == "2.12.0"):
            writer = spark.sql(_parquet_format_version_query).writeTo(table).using("delta") \
                .tableProperty("delta.parquet.format.version", table_property) \
                .option("delta.parquet.format.version", option)
            writer.create() if write_mode == "ctas" else writer.createOrReplace()
    assert _wrote_on_gpu(write, conf) == (option == "1.0.0")
    # The persisted property shows which of the two Delta kept, whatever Spark version runs.
    persisted = with_cpu_session(lambda spark: spark.sql(
        f"SHOW TBLPROPERTIES {table} ('delta.parquet.format.version')").collect()[0][-1],
        conf=conf)
    assert persisted == option
    assert with_cpu_session(lambda spark: _data_page_types(spark, table), conf=conf) == \
        {"DataPageV1" if option == "1.0.0" else "DataPageV2"}


_parquet_format_version_options = [
    # (table property, write option, session conf, expected to write on the GPU)
    ("1.0.0", None, "v2", True),    # the table property beats the session conf
    ("1.0.0", "v2", None, False),   # a write option beats the table property
    ("2.12.0", "v1", None, True),
    ("2.12.0", None, None, False),
    (None, "v2", None, False),
]


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("case", _parquet_format_version_options, ids=[
    "property_beats_conf", "option_beats_property", "option_v1_beats_property_v2",
    "property_v2", "option_only"])
@pytest.mark.parametrize("option_key", ["parquet.writer.version", "PARQUET.WRITER.VERSION"])
def test_delta_43_parquet_format_version_precedence(spark_tmp_path, case, option_key):
    """A write option beats the table property, which beats the session conf."""
    version, option, session_conf, expect_gpu = case
    path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf,
                           {"parquet.writer.version": session_conf} if session_conf else {})
    property_sql = (f"TBLPROPERTIES ('delta.parquet.format.version' = '{version}')"
                    if version else "")
    with_cpu_session(lambda spark: spark.sql(
        f"CREATE TABLE delta.`{path}` (id BIGINT, s STRING) USING DELTA {property_sql}"
    ).collect(), conf=conf)

    def write(spark):
        writer = spark.sql(_parquet_format_version_query).write.format("delta").mode("append")
        if option:
            writer = writer.option(option_key, option)
        writer.save(path)
    assert _wrote_on_gpu(write, conf) == expect_gpu


def _gpu_plans(func, conf, fails):
    """Runs `func` in a GPU session, which must fail when `fails`. Returns the error text, or None
    if it succeeded, and the captured plans."""
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        if fails:
            with pytest.raises(Exception) as error:
                with_gpu_session(func, conf=conf)
            error_text = str(error.value)
        else:
            with_gpu_session(func, conf=conf)
            error_text = None
        return error_text, callback.getResultsWithTimeout(10000)
    finally:
        callback.endCapture()


def _assert_cpu_write_plan(plans, cpu_exec):
    """The captured plans hold the CPU write `cpu_exec` and no GPU Delta write."""
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    assert plans, "no plan was captured"
    assert any(callback.contains(plan, cpu_exec) for plan in plans), \
        f"the write did not fall back to {cpu_exec}: {[p.treeString() for p in plans]}"
    assert not any(callback.contains(plan, "GpuRapidsDeltaWriteExec") for plan in plans)


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("source", ["property", "option"])
@pytest.mark.parametrize("version", ["invalid", "v3", "0.9.0"])
def test_delta_43_parquet_format_version_invalid(spark_tmp_path, source, version):
    """An invalid version is never written by the GPU: it falls back to the CPU write, which
    decides. Where the CPU rejects the value the GPU run fails with the CPU's own error."""
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    path = spark_tmp_path + "/DELTA_DATA"
    if source == "property":
        cpu_exec = "AtomicCreateTableAsSelectExec"

        def write(spark):
            spark.sql(f"CREATE TABLE delta.`{path}` USING DELTA "
                      f"TBLPROPERTIES ('delta.parquet.format.version' = '{version}') "
                      f"AS {_parquet_format_version_query}").collect()
    else:
        # A DataFrameWriter save to a path runs as a SaveIntoDataSourceCommand.
        cpu_exec = "ExecutedCommandExec"
        with_cpu_session(lambda spark: spark.sql(
            f"CREATE TABLE delta.`{path}` (id BIGINT, s STRING) USING DELTA").collect(),
            conf=conf)

        def write(spark):
            spark.sql(_parquet_format_version_query).write.format("delta").mode("append") \
                .option("parquet.writer.version", version).save(path)
    try:
        with_cpu_session(write, conf=conf)
        cpu_error = None
    except Exception as e:
        cpu_error = str(e)
    if source == "property":
        assert cpu_error is not None, "Delta must reject an invalid table property"
    # Spark before 4.2 drops the Delta write option, so there the CPU accepts the value.
    gpu_error, plans = _gpu_plans(write, conf, fails=cpu_error is not None)
    _assert_cpu_write_plan(plans, cpu_exec)
    if cpu_error is not None:
        assert version in gpu_error and version in cpu_error


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
def test_delta_43_parquet_format_version_mixed_table_and_checkpoint(spark_tmp_path):
    """A table may mix page versions. The GPU reads both, and checkpoints written by Delta."""
    path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    insert = f"INSERT INTO delta.`{path}` {_parquet_format_version_query}"

    def create_and_insert_v2(spark):
        with _hadoop_writer_version(spark, True):
            spark.sql(f"CREATE TABLE delta.`{path}` (id BIGINT, s STRING) USING DELTA "
                      "TBLPROPERTIES ('delta.parquet.format.version' = '2.12.0', "
                      "'delta.checkpointInterval' = '2')")
            spark.sql(insert)
            spark.sql(insert)

    def switch_to_v1_and_insert(spark):
        spark.sql(f"ALTER TABLE delta.`{path}` "
                  "SET TBLPROPERTIES ('delta.parquet.format.version' = '1.0.0')")
        spark.sql(insert)

    with_cpu_session(create_and_insert_v2, conf=conf)
    with_cpu_session(switch_to_v1_and_insert, conf=conf)

    def list_log(spark):
        # The test path may be on a Hadoop filesystem rather than the driver's local disk.
        log = spark._jvm.org.apache.hadoop.fs.Path(path + "/_delta_log")
        fs = log.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
        return [status.getPath().getName() for status in fs.listStatus(log)]
    log_files = with_cpu_session(list_log, conf=conf)
    assert any(name.endswith(".checkpoint.parquet") for name in log_files), log_files
    assert with_cpu_session(
        lambda spark: _data_page_types(spark, f"delta.`{path}`"),
        conf=conf) == {"DataPageV1", "DataPageV2"}
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.format("delta").load(path).orderBy("id", "s"), conf=conf)


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
def test_delta_43_parquet_format_version_metadata_changed_after_planning(spark_tmp_path):
    """A write planned on the GPU from a v1 snapshot fails, instead of committing DataPageV1 files
    to the table, when its transaction refreshes to metadata that asks for DataPageV2."""
    path = spark_tmp_path + "/DELTA_DATA"
    # A long staleness limit keeps the cached snapshot used for planning, however the table
    # changes underneath it.
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf,
                           {"spark.databricks.delta.stalenessLimit": "1h"})

    def create(spark):
        spark.sql(f"CREATE TABLE delta.`{path}` (id BIGINT, s STRING) USING DELTA").collect()
        spark.sql(f"INSERT INTO delta.`{path}` {_parquet_format_version_query}").collect()
    with_cpu_session(create, conf=conf)

    def commit_v2_metadata(spark):
        # A commit by another writer, which this JVM's cached DeltaLog does not know about.
        hadoop_path = spark._jvm.org.apache.hadoop.fs.Path
        log = hadoop_path(path + "/_delta_log")
        fs = log.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
        first = spark.read.text(path + "/_delta_log/00000000000000000000.json").collect()
        metadata = next(json.loads(row.value) for row in first if '"metaData"' in row.value)
        metadata["metaData"].setdefault("configuration", {})[
            "delta.parquet.format.version"] = "2.12.0"
        versions = [int(status.getPath().getName()[:20]) for status in fs.listStatus(log)
                    if status.getPath().getName().endswith(".json")]
        out = fs.create(hadoop_path(f"{path}/_delta_log/{max(versions) + 1:020d}.json"))
        try:
            out.write(bytearray(json.dumps(metadata).encode("utf-8") + b"\n"))
        finally:
            out.close()
    with_cpu_session(commit_v2_metadata, conf=conf)

    def append(spark):
        spark.sql(_parquet_format_version_query).write.format("delta").mode("append").save(path)
    error, _ = _gpu_plans(append, conf, fails=True)
    assert "DataPageV2" in error and "Retry the write" in error, error
    assert with_cpu_session(lambda spark: _data_page_types(spark, f"delta.`{path}`"),
                            conf=conf) == {"DataPageV1"}


# Operations on an existing table partitioned by `p`. Each one is (statement, expect_gpu_for_v1,
# prepare): a v1 table must run it on the GPU, except where the operation has no GPU write to begin
# with, and `prepare` statements run first on the table so that the operation has files to rewrite.
_parquet_format_version_dml = {
    "update": ("UPDATE {table} SET s = 'u' WHERE id % 2 = 0", True, []),
    "delete": ("DELETE FROM {table} WHERE id % 2 = 0", True, []),
    "merge": ("MERGE INTO {table} t USING (SELECT id, 'm' AS s, CAST(id % 4 AS INT) AS p "
              "FROM range(0, 64, 2)) src ON t.id = src.id "
              "WHEN MATCHED THEN UPDATE SET s = src.s", True, []),
    "optimize": ("OPTIMIZE {table}", True, []),
    "optimize_zorder": ("OPTIMIZE {table} ZORDER BY (id)", None, []),
    # Soft-deleted rows leave deletion vectors, which is what a purge rewrites the files for.
    "reorg_purge": ("REORG TABLE {table} APPLY (PURGE)", None, [
        "ALTER TABLE {table} SET TBLPROPERTIES ('delta.enableDeletionVectors' = 'true')",
        "DELETE FROM {table} WHERE id % 8 = 0"]),
    "insert_overwrite": ("INSERT OVERWRITE TABLE {table} "
                         "SELECT id, 'o' AS s, CAST(id % 4 AS INT) AS p FROM range(64)", True, []),
    "insert_replace_where": ("INSERT INTO {table} REPLACE WHERE p = 0 "
                             "SELECT id, 'r' AS s, 0 AS p FROM range(0, 64, 4)", True, []),
}

# DataFrameWriter variants, applied to the table at `path` (or `table` by name).
_parquet_format_version_writers = {
    "save_append": lambda df, path, table: df.write.format("delta").mode("append").save(path),
    "save_partitioned_append": lambda df, path, table: df.write.format("delta").mode("append")
        .partitionBy("p").save(path),
    "save_replace_where": lambda df, path, table: df.filter("p = 0").write.format("delta")
        .mode("overwrite").option("replaceWhere", "p = 0").save(path),
    "save_dynamic_partition_overwrite": lambda df, path, table: df.filter("p IN (0, 1)")
        .write.format("delta").mode("overwrite").option("partitionOverwriteMode", "dynamic")
        .partitionBy("p").save(path),
    "save_as_table_append": lambda df, path, table: df.write.format("delta").mode("append")
        .saveAsTable(table),
}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="Materialized partition columns were added in OSS Delta 4.3")
@pytest.mark.parametrize("mode", ["append", "overwrite"])
def test_delta_43_new_path_materialized_partition_option_fallback(spark_tmp_path, mode):
    """A save to a path with no table persists its `delta.*` options, so a materialized partition
    column request there must fall back even though no table has the property yet."""
    path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)

    def write(spark):
        spark.sql("SELECT id, CAST(id % 2 AS INT) AS part FROM range(8)").write \
            .format("delta").mode(mode).partitionBy("part") \
            .option("delta.enableMaterializePartitionColumnsFeature", "true").save(path)
    assert not _wrote_on_gpu(write, conf)


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43() or not is_spark_41x(),
                    reason="Variant shredding requires OSS Delta 4.3 with Spark 4.1")
@pytest.mark.parametrize("mode", ["append", "overwrite"])
def test_delta_43_new_path_variant_shredding_option_fallback(spark_tmp_path, mode):
    """A save to a path with no table persists its `delta.*` options, so a variant shredding
    request there must fall back even though no table has the property yet."""
    path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)

    def write(spark):
        spark.sql("SELECT id, parse_json('{\"a\": 1}') AS v FROM range(4)").write \
            .format("delta").mode(mode) \
            .option("delta.enableVariantShredding", "true").save(path)
    assert not _wrote_on_gpu(write, conf)


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
def test_delta_43_parquet_format_version_save_as_table_overwrite_keeps_properties(
        spark_tmp_table_factory):
    """DataFrameWriter V1 saveAsTable in overwrite mode keeps the existing table's metadata, so a
    table asking for DataPageV2 must not be rewritten on the GPU, which cannot write it and
    would fail at write time on every retry."""
    table = spark_tmp_table_factory.get()
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    with_cpu_session(lambda spark: spark.sql(
        f"CREATE TABLE {table} (id BIGINT, s STRING) USING DELTA "
        "TBLPROPERTIES ('delta.parquet.format.version' = '2.12.0')").collect(), conf=conf)

    def write(spark):
        with _hadoop_writer_version(spark, True):
            spark.sql(_parquet_format_version_query).write.format("delta").mode("overwrite") \
                .saveAsTable(table)
    assert not _wrote_on_gpu(write, conf)
    assert with_cpu_session(lambda spark: _data_page_types(spark, table), conf=conf) == \
        {"DataPageV2"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
def test_delta_43_parquet_format_version_save_as_table_overwrite_ignores_explicit_version(
        spark_tmp_table_factory):
    """DataFrameWriter V1 saveAsTable in overwrite mode keeps the existing table's metadata and
    ignores a `delta.parquet.format.version` given with the write, so an explicit 1.0.0 must not
    let a DataPageV2 table be planned on the GPU, which would then fail at write time."""
    table = spark_tmp_table_factory.get()
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    with_cpu_session(lambda spark: spark.sql(
        f"CREATE TABLE {table} (id BIGINT, s STRING) USING DELTA "
        "TBLPROPERTIES ('delta.parquet.format.version' = '2.12.0')").collect(), conf=conf)

    def write(spark):
        with _hadoop_writer_version(spark, True):
            spark.sql(_parquet_format_version_query).write.format("delta").mode("overwrite") \
                .option("delta.parquet.format.version", "1.0.0").saveAsTable(table)
    assert not _wrote_on_gpu(write, conf)
    assert with_cpu_session(lambda spark: _data_page_types(spark, table), conf=conf) == \
        {"DataPageV2"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
def test_delta_43_parquet_format_version_invalid_creation_default_stale_snapshot(spark_tmp_path):
    """Delta can hold a snapshot saying a table does not exist after the table was created
    elsewhere. Planning then builds the creation properties from the session's defaults, which
    may be invalid. Planning must not fail on that: the write falls back to the CPU write, which
    decides the outcome, so the GPU does exactly what the CPU does."""
    source = spark_tmp_path + "/SOURCE"
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    with_cpu_session(lambda spark: spark.sql(_parquet_format_version_query).write
                     .format("delta").save(source), conf=conf)

    def stale_table(suffix):
        """A table at a new path whose cached log still holds the empty snapshot."""
        path = f"{spark_tmp_path}/DELTA_DATA_{suffix}"

        def setup(spark):
            jvm = spark._jvm
            jvm.org.apache.spark.sql.delta.DeltaLog.forTable(spark._jsparkSession, path)
            hadoop_conf = spark.sparkContext._jsc.hadoopConfiguration()
            source_path = jvm.org.apache.hadoop.fs.Path(source)
            fs = source_path.getFileSystem(hadoop_conf)
            # Caching the log already created the target directory, so copy the contents.
            for child in fs.listStatus(source_path):
                assert jvm.org.apache.hadoop.fs.FileUtil.copy(
                    fs, child.getPath(), fs, jvm.org.apache.hadoop.fs.Path(path), False,
                    hadoop_conf)
        with_cpu_session(setup, conf=conf)
        return path

    invalid_default = copy_and_update(
        conf, {"spark.databricks.delta.properties.defaults.parquet.format.version": "invalid"})

    def appender(path):
        return lambda spark: spark.sql(_parquet_format_version_query).write.format("delta") \
            .mode("append").save(path)
    try:
        with_cpu_session(appender(stale_table("cpu")), conf=invalid_default)
        cpu_error = None
    except Exception as e:
        cpu_error = str(e)
    gpu_error, plans = _gpu_plans(appender(stale_table("gpu")), invalid_default,
                                  fails=cpu_error is not None)
    _assert_cpu_write_plan(plans, "ExecutedCommandExec")
    if cpu_error is not None:
        assert "invalid" in gpu_error and "invalid" in cpu_error


def _parquet_format_version_dml_tables(base_table, path_prefix, suffix, targets):
    """The tables of the `suffix` side that a case uses: by `name`, by `path`, or both."""
    return [table for kind, table in (("name", f"{base_table}_{suffix}"),
                                      ("path", f"delta.`{path_prefix}_{suffix}`"))
            if kind in targets]


def _create_parquet_format_version_dml_tables(spark, base_table, path_prefix, version, v2_pages,
                                              targets):
    """Creates identical partitioned CPU and GPU tables, with several small files in each, only
    in the forms (`name`, `path`) the case operates on."""
    with _hadoop_writer_version(spark, v2_pages):
        for suffix in ("cpu", "gpu"):
            for table in _parquet_format_version_dml_tables(
                    base_table, path_prefix, suffix, targets):
                spark.sql(f"CREATE TABLE {table} (id BIGINT, s STRING, p INT) USING DELTA "
                          f"PARTITIONED BY (p) "
                          f"TBLPROPERTIES ('delta.parquet.format.version' = '{version}')")
                for start in range(0, 64, 16):
                    # One task per insert keeps several rows in each file, so a DELETE of some
                    # rows leaves deletion vectors instead of dropping whole files.
                    spark.sql(f"INSERT INTO {table} SELECT id, CAST(id AS STRING), "
                              f"CAST(id % 4 AS INT) FROM range({start}, {start + 16}, 1, 1)")


def _check_parquet_format_version_dml(base_table, path_prefix, version, conf, operation,
                                      expect_gpu_for_v1, prepare=(), targets=("path",)):
    """Runs `operation(spark, suffix)` on the CPU and GPU tables. A v1 table writes on the GPU,
    a v2 table on the CPU, and both tables end with the same rows and page versions. The
    operation must have written files to the table, or the checks above would say nothing."""
    v2_pages = version != "1.0.0"
    def create_and_prepare(spark):
        _create_parquet_format_version_dml_tables(
            spark, base_table, path_prefix, version, v2_pages, targets)
        for suffix in ("cpu", "gpu"):
            for statement in prepare:
                spark.sql(statement.format(table=f"delta.`{path_prefix}_{suffix}`")).collect()
    with_cpu_session(create_and_prepare, conf=copy_and_update(
        conf, {"spark.databricks.delta.delete.deletionVectors.persistent": "true"}
        if prepare else {}))

    def data_files(suffix):
        return with_cpu_session(lambda spark: frozenset(
            file for table in _parquet_format_version_dml_tables(
                base_table, path_prefix, suffix, targets)
            for file in spark.table(table).inputFiles()), conf=conf)
    files_before = {suffix: data_files(suffix) for suffix in ("cpu", "gpu")}

    def run(suffix):
        def func(spark):
            with _hadoop_writer_version(spark, v2_pages):
                operation(spark, suffix)
        return func
    with_cpu_session(run("cpu"), conf=conf)
    wrote_on_gpu = _wrote_on_gpu(run("gpu"), conf)
    if v2_pages:
        assert not wrote_on_gpu, "a DataPageV2 table must not be written by the GPU"
    elif expect_gpu_for_v1:
        assert wrote_on_gpu, "a DataPageV1 table is expected to be written by the GPU"
    for suffix in ("cpu", "gpu"):
        assert data_files(suffix) != files_before[suffix], \
            f"the operation wrote no data files to the {suffix} table"

    def snapshot(spark, table):
        return spark.table(table).orderBy("id", "s").collect()
    for table_of in [lambda suffix, kind=kind: _parquet_format_version_dml_tables(
            base_table, path_prefix, suffix, (kind,))[0] for kind in targets]:
        assert_equal(
            with_cpu_session(lambda spark: snapshot(spark, table_of("cpu")), conf=conf),
            with_cpu_session(lambda spark: snapshot(spark, table_of("gpu")), conf=conf))
        pages = [with_cpu_session(lambda spark: _data_page_types(spark, table_of(suffix)),
                                  conf=conf) for suffix in ("cpu", "gpu")]
        assert pages[0] == pages[1] == {"DataPageV1" if version == "1.0.0" else "DataPageV2"}


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("name", [
    pytest.param(name, marks=delta_reorg_xfail) if name == "reorg_purge" else name
    for name in _parquet_format_version_dml])
@pytest.mark.parametrize("version", ["1.0.0", "2.12.0"], ids=["v1_gpu", "v2_cpu"])
def test_delta_43_parquet_format_version_dml(
        spark_tmp_table_factory, spark_tmp_path, name, version):
    """UPDATE, DELETE, MERGE, OPTIMIZE, REORG and overwrites write files too: they run on the GPU
    for a v1 table and on the CPU for a table asking for DataPageV2."""
    statement, expect_gpu_for_v1, prepare = _parquet_format_version_dml[name]
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf, {
        "spark.rapids.sql.command.OptimizeTableCommand": "true",
        "spark.databricks.delta.autoCompact.enabled": "false"})

    def operation(spark, suffix):
        table = f"delta.`{spark_tmp_path}/DELTA_{suffix}`"
        spark.sql(statement.format(table=table)).collect()
    _check_parquet_format_version_dml(
        spark_tmp_table_factory.get(), spark_tmp_path + "/DELTA", version, conf, operation,
        expect_gpu_for_v1, prepare)


@allow_non_gpu(*_parquet_format_version_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="delta.parquet.format.version is supported by OSS Delta 4.3")
@pytest.mark.parametrize("name", list(_parquet_format_version_writers))
@pytest.mark.parametrize("version", ["1.0.0", "2.12.0"], ids=["v1_gpu", "v2_cpu"])
def test_delta_43_parquet_format_version_dataframe_writer(
        spark_tmp_table_factory, spark_tmp_path, name, version):
    """DataFrameWriter saves, partitioned writes, replaceWhere, dynamic partition overwrite and
    saveAsTable follow the table's page version too."""
    base_table = spark_tmp_table_factory.get()
    conf = copy_and_update(writer_confs, delta_writes_enabled_conf)
    write = _parquet_format_version_writers[name]

    def operation(spark, suffix):
        df = spark.range(64).selectExpr("id", "CAST(id AS STRING) AS s", "CAST(id % 4 AS INT) AS p")
        write(df, f"{spark_tmp_path}/DELTA_{suffix}", f"{base_table}_{suffix}")
    _check_parquet_format_version_dml(
        base_table, spark_tmp_path + "/DELTA", version, conf, operation, True,
        targets=("name",) if name == "save_as_table_append" else ("path",))
