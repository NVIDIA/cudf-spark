# Copyright (c) 2025-2026, NVIDIA CORPORATION.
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
import math
from typing import Callable, Any

import pytest
from pyspark.sql.types import DoubleType, FloatType, LongType, StructField, StructType

from asserts import assert_equal_with_local_sort, assert_gpu_and_cpu_are_equal_collect, \
    collect_data_or_exception, \
    assert_gpu_fallback_collect, assert_gpu_fallback_write_error, assert_gpu_fallback_write_sql, \
    collect_plan_nodes, plan_metric
from conftest import is_iceberg_remote_catalog, is_not_utc, spark_jvm
from data_gen import DEFAULT_DATA_GEN_LENGTH, gen_df, copy_and_update
from iceberg import (
    assert_gpu_and_cpu_lineage_writes_are_equal, iceberg_format_versions, create_iceberg_table,
    iceberg_base_table_cols, iceberg_gens_list, get_full_table_name, iceberg_full_gens_list,
    iceberg_write_enabled_conf, iceberg_unsupported_mark, _build_tblprops, _BASE_TBLPROPS_SQL,
    full_coverage_partition_transforms, assert_iceberg_files_use_codec, supports_iceberg_v3,
    ICEBERG_V3_UNSUPPORTED_REASON, supports_iceberg_row_lineage_inheritance,
    ICEBERG_ROW_LINEAGE_INHERITANCE_UNSUPPORTED_REASON, iceberg_table_properties_sql,
    row_lineage_df, iceberg_variant_read_conf, setup_iceberg_variant_table,
    setup_iceberg_write_default_tables,
    assert_iceberg_write_only_default_fallback, setup_iceberg_fixed_default_table)
from iceberg.defaults import (
    assert_iceberg_default_file_parity, assert_iceberg_gpu_writer,
    iceberg_default_file_snapshot, iceberg_file_hashes)
from marks import iceberg, ignore_order, allow_non_gpu, allow_non_gpu_conditional, datagen_overrides, iceberg_fast_test, incompat
from spark_session import (with_gpu_session, with_cpu_session, reset_spark_session_conf,
                           is_spark_411_or_later)

pytestmark = iceberg_unsupported_mark


@iceberg
@allow_non_gpu('BatchScanExec', 'ColumnarToRowExec')
@pytest.mark.parametrize('float_type', ['FLOAT', 'DOUBLE'])
@pytest.mark.parametrize('fanout_enabled, row_count, batch_size', [
    ('true', 400, '100m'),
    ('false', 400, '100m'),
    ('false', 8192, '16k')], ids=['fanout', 'clustered-single-batch', 'clustered-multi-batch'])
def test_iceberg_append_signed_zero_partitions(
        spark_tmp_table_factory, float_type, fanout_enabled, row_count, batch_size):
    table_name = get_full_table_name(spark_tmp_table_factory)
    cpu_table_name = get_full_table_name(spark_tmp_table_factory)
    # Use fanout for the independent CPU reference: Spark's numeric sort does not
    # distinguish signed zeros, so it cannot establish Iceberg's clustered ordering.
    for name, fanout in ((cpu_table_name, 'true'), (table_name, fanout_enabled)):
        with_cpu_session(lambda spark: spark.sql(
            f'CREATE TABLE {name} (id BIGINT, f {float_type}) USING ICEBERG '
            "PARTITIONED BY (f) TBLPROPERTIES ('format-version'='2', "
            f"'write.spark.fanout.enabled'='{fanout}')").collect())

    def input_rows(spark):
        schema = StructType([StructField('id', LongType()), StructField(
            'f', FloatType() if float_type == 'FLOAT' else DoubleType())])
        return spark.createDataFrame([(i, 0.0 if i % 2 == 0 else -0.0)
                                      for i in range(row_count)], schema).coalesce(1)

    rows = with_gpu_session(lambda spark: input_rows(spark).collect())
    assert {math.copysign(1.0, r.f) for r in rows} == {-1.0, 1.0}

    def write(spark):
        input_rows(spark).writeTo(table_name).append()

    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        with_gpu_session(write, conf=copy_and_update(iceberg_write_enabled_conf, {
            'spark.sql.adaptive.enabled': 'false',
            'spark.rapids.sql.stableSort.enabled': 'false',
            'spark.rapids.sql.metrics.level': 'DEBUG',
            'spark.rapids.sql.batchSizeBytes': batch_size}))
        plans = callback.getResultsWithTimeout(10000)
        assert any(callback.contains(plan, 'GpuAppendDataExec') for plan in plans), \
            'Expected GPU Iceberg append'
        if row_count > 400:
            writes = [node for plan in plans for node in collect_plan_nodes(plan)
                      if node.getClass().getSimpleName() == 'GpuAppendDataExec']
            batch_counts = []
            for write in writes:
                query = write.query()
                # V2 writes execute the columnar child directly, bypassing the row wrapper.
                if query.getClass().getSimpleName() == 'GpuColumnarToRowExec':
                    query = query.child()
                batch_counts.append(plan_metric(query, 'numOutputBatches') or 0)
            assert any(count > 1 for count in batch_counts), \
                f'Expected multiple batches in the single write task, got {batch_counts}'
    finally:
        callback.endCapture()
        reset_spark_session_conf()

    def check(spark):
        files = spark.sql(f'SELECT partition, record_count FROM {table_name}.files').collect()
        counts = {}
        for r in files:
            sign = math.copysign(1.0, r.partition.f)
            counts[sign] = counts.get(sign, 0) + r.record_count
        assert counts == {-1.0: row_count // 2, 1.0: row_count // 2}
        assert sorted(r.id for r in spark.table(table_name).select('id').collect()) == \
            list(range(row_count))

    with_cpu_session(check)
    with_cpu_session(lambda spark: input_rows(spark).writeTo(cpu_table_name).append(),
                     conf=iceberg_write_enabled_conf)

    def read_rows(spark):
        name = table_name if spark.conf.get('spark.rapids.sql.enabled') == 'true' else cpu_table_name
        return spark.table(name).select('id', 'f', '_partition')

    def canonicalize(cpu_rows, gpu_rows):
        def signed_rows(rows):
            return sorted((r.id, math.copysign(1.0, r.f),
                           math.copysign(1.0, r._partition.f)) for r in rows)
        return signed_rows(cpu_rows), signed_rows(gpu_rows)

    # Read both tables on CPU so this comparison isolates the partition write behavior.
    assert_gpu_and_cpu_are_equal_collect(
        read_rows, conf={'spark.rapids.sql.format.iceberg.read.enabled': 'false'},
        result_canonicalize_func_before_compare=canonicalize)


def do_test_insert_into_table_sql(spark_tmp_table_factory,
                                  create_table_func: Callable[[str], Any]):
    base_table_name = get_full_table_name(spark_tmp_table_factory)
    cpu_table_name = f"{base_table_name}_cpu"
    gpu_table_name = f"{base_table_name}_gpu"

    create_table_func(cpu_table_name)
    create_table_func(gpu_table_name)

    def insert_data(spark, table_name: str):
        df = gen_df(spark, list(zip(iceberg_base_table_cols, iceberg_gens_list)))
        view_name = spark_tmp_table_factory.get()
        df.createOrReplaceTempView(view_name)
        spark.sql(f"INSERT INTO {table_name} SELECT * FROM {view_name}")

    with_gpu_session(lambda spark: insert_data(spark, gpu_table_name),
                     conf = iceberg_write_enabled_conf)
    with_cpu_session(lambda spark: insert_data(spark, cpu_table_name),
                     conf = iceberg_write_enabled_conf)

    cpu_data = with_cpu_session(lambda spark: spark.table(cpu_table_name).collect())
    gpu_data = with_cpu_session(lambda spark: spark.table(gpu_table_name).collect())
    assert_equal_with_local_sort(cpu_data, gpu_data)


@iceberg_fast_test
@iceberg
@ignore_order(local=True)
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_unpartitioned_table(format_version, spark_tmp_table_factory):
    table_prop = {"format-version": format_version}

    do_test_insert_into_table_sql(
        spark_tmp_table_factory,
        lambda table_name: create_iceberg_table(table_name, table_prop=table_prop))


@iceberg_fast_test
@iceberg
@ignore_order(local=True)
@pytest.mark.skipif(
    not supports_iceberg_row_lineage_inheritance,
    reason=ICEBERG_ROW_LINEAGE_INHERITANCE_UNSUPPORTED_REASON)
def test_iceberg_v3_row_lineage_append(spark_tmp_table_factory):
    def setup_iceberg_table(spark, table):
        spark.sql(f"CREATE TABLE {table} (id BIGINT) USING ICEBERG "
                  f"{iceberg_table_properties_sql('2')}")
        row_lineage_df(spark, start=1).writeTo(table).append()
        spark.sql(
            f"ALTER TABLE {table} SET TBLPROPERTIES ("
            "'format-version' = '3', "
            "'write.parquet.row-group-size-bytes' = '4096', "
            "'read.split.target-size' = '4096', "
            "'read.split.open-file-cost' = '0')")

    def append_data(spark, table):
        row_lineage_df(
            spark, start=DEFAULT_DATA_GEN_LENGTH + 1).writeTo(table).append()

    assert_gpu_and_cpu_lineage_writes_are_equal(
        spark_tmp_table_factory,
        setup_iceberg_table,
        append_data,
        lambda spark, table: spark.sql(
            f"SELECT id, _pos, _row_id, _last_updated_sequence_number FROM {table}"))


@iceberg_fast_test
@iceberg
@pytest.mark.skipif(not supports_iceberg_v3, reason=ICEBERG_V3_UNSUPPORTED_REASON)
@ignore_order(local=True)
@allow_non_gpu('AppendDataExec')
def test_insert_into_encryption_fallback(spark_tmp_table_factory):
    base_table_name = get_full_table_name(spark_tmp_table_factory)
    df_gen = lambda spark: row_lineage_df(spark, length=128)
    for suffix in ("_cpu", "_gpu"):
        create_iceberg_table(
            base_table_name + suffix,
            table_prop={"format-version": "3", "encryption.key-id": "test-key"},
            df_gen=df_gen)

    assert_gpu_fallback_write_sql(
        lambda spark, table: df_gen(spark).writeTo(table).append(),
        lambda spark, table: spark.table(table),
        base_table_name, ["AppendDataExec"], conf=iceberg_write_enabled_conf)


@iceberg_fast_test
@iceberg
@pytest.mark.skipif(not supports_iceberg_v3, reason=ICEBERG_V3_UNSUPPORTED_REASON)
@ignore_order(local=True)
@allow_non_gpu("AppendDataExec")
def test_insert_into_v3_table_fallback(spark_tmp_table_factory):
    base_table_name = get_full_table_name(spark_tmp_table_factory)
    props = _build_tblprops({"format-version": "3"})
    props_sql = ", ".join(f"'{key}' = '{value}'" for key, value in props.items())

    def create_table(spark, table_name):
        spark.sql(
            f"CREATE TABLE {table_name} (id BIGINT, data STRING) USING ICEBERG "
            f"TBLPROPERTIES ({props_sql})")

    with_cpu_session(lambda spark: create_table(spark, f"{base_table_name}_cpu"))
    with_cpu_session(lambda spark: create_table(spark, f"{base_table_name}_gpu"))

    def insert_data(spark, table_name):
        spark.sql(f"INSERT INTO {table_name} VALUES (1, 'a'), (2, 'b'), (3, 'c')")

    assert_gpu_fallback_write_sql(
        insert_data,
        lambda spark, table_name: spark.sql(f"SELECT * FROM {table_name}"),
        base_table_name,
        ["AppendDataExec"],
        conf=copy_and_update(iceberg_write_enabled_conf, {"spark.rapids.sql.format.iceberg.v3.enabled": "false"}))


def _insert_omitting_default(spark, table, row_id):
    before = iceberg_file_hashes(spark, table)
    failed, _ = collect_data_or_exception(
        lambda: spark.sql(f"INSERT INTO {table} (id, p) VALUES ({row_id}, 0)").collect(),
        "INCOMPATIBLE_DATA_FOR_TABLE.CANNOT_FIND_DATA")
    if failed:
        assert iceberg_file_hashes(spark, table) == before
    return not failed


@iceberg
@pytest.mark.skipif(not supports_iceberg_v3, reason=ICEBERG_V3_UNSUPPORTED_REASON)
@allow_non_gpu("LocalTableScanExec")
def test_iceberg_v3_write_default_evolution(spark_tmp_table_factory):
    cpu_table, gpu_table, _ = setup_iceberg_write_default_tables(spark_tmp_table_factory)
    conf = copy_and_update(iceberg_write_enabled_conf, {"spark.sql.adaptive.enabled": "false"})
    old_rows = [(1, 0, "legacy"), (2, 1, "legacy")]

    def write(spark):
        table = gpu_table if spark.conf.get("spark.rapids.sql.enabled") == "true" else cpu_table
        expected = list(old_rows)
        old = iceberg_default_file_snapshot(spark, table)
        assert all("optional_added" not in dict(row) for row, _ in old["records"])
        assert spark.table(table).orderBy("id").collect() == old_rows
        assert iceberg_file_hashes(spark, table) == old["files"]

        spark.sql(f"INSERT INTO {table} VALUES (3, 0, 'explicit'), (4, 1, NULL)")
        first_insert = _insert_omitting_default(spark, table, 5)
        expected.extend([(3, 0, "explicit"), (4, 1, None)])
        if first_insert:
            expected.append((5, 0, "current"))
        assert spark.table(table).orderBy("id").collect() == expected, "current generation"
        before_update = iceberg_file_hashes(spark, table)
        iceberg = spark._jvm.org.apache.iceberg
        target = iceberg.spark.Spark3Util.loadIcebergTable(spark._jsparkSession, table)
        target.updateSchema().updateColumnDefault(
            "optional_added", iceberg.expressions.Literal.of("next")).commit()
        spark.catalog.refreshTable(table)
        field = target.schema().findField("optional_added")
        assert (field.initialDefault(), field.writeDefault()) == ("legacy", "next")
        assert iceberg_file_hashes(spark, table) == before_update

        second_insert = _insert_omitting_default(spark, table, 6)
        if not second_insert:
            # Exercise the new file generation even where CPU rejects omitted columns.
            spark.sql(f"INSERT INTO {table} VALUES (6, 0, 'explicit-after-update')")
        assert before_update.items() <= iceberg_file_hashes(spark, table).items()
        expected.append((6, 0, "next" if second_insert else "explicit-after-update"))
        assert spark.table(table).orderBy("id").collect() == expected, "next generation"
        return spark.createDataFrame(
            [(1, first_insert), (2, second_insert)], "generation INT, inserted BOOLEAN")

    assert_gpu_and_cpu_are_equal_collect(write, conf=conf)
    with_cpu_session(lambda spark: assert_iceberg_default_file_parity(
        spark, cpu_table, gpu_table), conf=conf)


@iceberg
@pytest.mark.skipif(not supports_iceberg_v3, reason=ICEBERG_V3_UNSUPPORTED_REASON)
@pytest.mark.parametrize("default_type", [
    "int", "long", "decimal", "boolean",
    pytest.param("float", marks=pytest.mark.approximate_float),
    pytest.param("double", marks=pytest.mark.approximate_float),
    pytest.param("date", marks=allow_non_gpu_conditional(
        is_not_utc(), "ProjectExec", "Cast", "AnsiCast")),
    pytest.param("timestamptz", marks=allow_non_gpu_conditional(
        is_not_utc(), "ProjectExec", "Cast", "AnsiCast")),
    pytest.param("binary", marks=pytest.mark.skipif(
        is_iceberg_remote_catalog(),
        reason="Remote catalogs can fail on binary initial defaults. "
               "See https://github.com/NVIDIA/cudf-spark/issues/17078.")),
    "struct"])
@allow_non_gpu("LocalTableScanExec")
def test_iceberg_write_default_types(spark_tmp_table_factory, default_type):
    base = get_full_table_name(spark_tmp_table_factory)
    cpu_table, gpu_table = f"{base}_cpu", f"{base}_gpu"
    nested = default_type == "struct"
    conf = copy_and_update(iceberg_write_enabled_conf, {"spark.sql.adaptive.enabled": "false"})

    if default_type == "decimal":
        # Iceberg's vectorized reader tries to cast the decimal default to its physical INT32.
        conf["spark.sql.iceberg.vectorization.enabled"] = "false"

    def setup(spark):
        jvm = spark._jvm
        iceberg = jvm.org.apache.iceberg
        types = iceberg.types.Types
        cases = {
            "int": (types.IntegerType.get(), 7, 19, "INT", "37"),
            "long": (types.LongType.get(), 5000000000, 6000000000, "BIGINT", "7000000000L"),
            "decimal": (types.DecimalType.of(9, 2), jvm.java.math.BigDecimal("-12.34"),
                        jvm.java.math.BigDecimal("23.45"), "DECIMAL(9,2)",
                        "CAST(34.56 AS DECIMAL(9,2))"),
            "boolean": (types.BooleanType.get(), True, False, "BOOLEAN", "TRUE"),
            "float": (types.FloatType.get(), 1.25, 2.5, "FLOAT", "CAST(3.75 AS FLOAT)"),
            "double": (types.DoubleType.get(), -2.5, 5.25, "DOUBLE", "CAST(7.5 AS DOUBLE)"),
            "date": (types.DateType.get(), "2024-01-02", "2024-02-03", "DATE",
                     "DATE '2024-03-04'"),
            "timestamptz": (types.TimestampType.withZone(),
                            "2024-11-03T01:30:00.123456-04:00",
                            "2024-11-03T01:30:00.123456-05:00", "TIMESTAMP",
                            "TIMESTAMP '2024-11-04T06:30:00.123456Z'"),
            "binary": (types.BinaryType.get(),
                       jvm.java.nio.ByteBuffer.wrap(bytearray([1, 2])),
                       jvm.java.nio.ByteBuffer.wrap(bytearray([3, 4])), "BINARY", "X'0506'")}
        iceberg_type, initial, current, sql_type, explicit = cases["int" if nested else default_type]
        for table in (cpu_table, gpu_table):
            columns = "id BIGINT, s STRUCT<kept: BIGINT>" if nested else "id BIGINT"
            spark.sql(f"CREATE TABLE {table} ({columns}) USING ICEBERG "
                      f"{iceberg_table_properties_sql('3')}")
            old_rows = "(1L, named_struct('kept', 10L)), (5L, NULL)" if nested else "(1L)"
            spark.sql(f"INSERT INTO {table} VALUES {old_rows}")
            target = iceberg.spark.Spark3Util.loadIcebergTable(spark._jsparkSession, table)
            initial_literal = iceberg.expressions.Literal.of(initial).to(iceberg_type)
            update = target.updateSchema()
            if nested:
                update.addColumn("s", "value", iceberg_type, initial_literal).commit()
            else:
                update.addColumn("value", iceberg_type, initial_literal).commit()
            target.updateSchema().updateColumnDefault(
                "s.value" if nested else "value",
                iceberg.expressions.Literal.of(current).to(iceberg_type)).commit()
            spark.catalog.refreshTable(table)
        return sql_type, explicit

    sql_type, explicit = with_cpu_session(setup)

    def append_and_read(spark):
        table = gpu_table if spark.conf.get("spark.rapids.sql.enabled") == "true" else cpu_table
        null = f"CAST(NULL AS {sql_type})"
        values = (f"(2L, named_struct('kept', 20L, 'value', {explicit})), "
                  f"(3L, named_struct('kept', 30L, 'value', {null}))" if nested else
                  f"(2L, {explicit}), (3L, {null})")
        assert_iceberg_gpu_writer(
            spark, lambda: spark.sql(f"INSERT INTO {table} VALUES {values}").collect(),
            "GpuAppendDataExec")
        failed, _ = collect_data_or_exception(
            lambda: spark.sql(f"INSERT INTO {table} (id) VALUES (4L)").collect(),
            "INCOMPATIBLE_DATA_FOR_TABLE.CANNOT_FIND_DATA")
        return spark.table(table).selectExpr(
            "*", f"{str(not failed).lower()} AS omitted_insert_succeeded").orderBy("id")

    assert_gpu_and_cpu_are_equal_collect(append_and_read, conf=conf)
    with_cpu_session(lambda spark: assert_iceberg_default_file_parity(
        spark, cpu_table, gpu_table), conf=conf)


@iceberg
@pytest.mark.skipif(not supports_iceberg_v3, reason=ICEBERG_V3_UNSUPPORTED_REASON)
@pytest.mark.skipif(is_iceberg_remote_catalog(),
                    reason="Remote catalogs can fail on binary/fixed initial defaults. "
                           "See https://github.com/NVIDIA/cudf-spark/issues/17078.")
@allow_non_gpu("LocalTableScanExec", "BatchScanExec", "ColumnarToRowExec")
def test_iceberg_append_initial_only_default(spark_tmp_table_factory):
    base = get_full_table_name(spark_tmp_table_factory)
    cpu_table, gpu_table = f"{base}_cpu", f"{base}_gpu"
    conf = copy_and_update(iceberg_write_enabled_conf, {
        "spark.sql.adaptive.enabled": "false",
        # Iceberg's vectorized reader expects a variable-width Arrow vector for this file.
        "spark.sql.iceberg.vectorization.enabled": "false"})

    def setup(spark):
        for table in (cpu_table, gpu_table):
            setup_iceberg_fixed_default_table(spark, table, initial_only=True)
            field = spark._jvm.org.apache.iceberg.spark.Spark3Util.loadIcebergTable(
                spark._jsparkSession, table).schema().findField("payload")
            assert field.initialDefaultLiteral() is not None
            assert field.writeDefaultLiteral() is None

    with_cpu_session(setup)

    def append_and_read(spark):
        table = gpu_table if spark.conf.get("spark.rapids.sql.enabled") == "true" else cpu_table
        assert_iceberg_gpu_writer(
            spark,
            lambda: spark.sql(
                f"INSERT INTO {table} VALUES (2L, CAST(NULL AS BINARY)), (3L, X'0304')").collect(),
            "GpuAppendDataExec")
        # Reading the old row's unsupported fixed initial default must fall back independently
        # of the GPU append above. The scan allowances cannot hide a CPU writer.
        return spark.table(table).orderBy("id")

    assert_gpu_and_cpu_are_equal_collect(append_and_read, conf=conf)


@iceberg
@ignore_order(local=True)
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Remote catalogs can fail on fixed defaults (#17078)")
@pytest.mark.skipif(not supports_iceberg_v3, reason=ICEBERG_V3_UNSUPPORTED_REASON)
@allow_non_gpu("AppendDataExec")
def test_iceberg_append_write_only_default_fallback(spark_tmp_table_factory):
    assert_iceberg_write_only_default_fallback(
        spark_tmp_table_factory, "INSERT INTO {table} VALUES (2L, CAST(NULL AS BINARY))", "AppendDataExec")


@iceberg
@ignore_order(local=True)
@allow_non_gpu('AppendDataExec')
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Skip for remote catalog to reduce test time")
@pytest.mark.parametrize("partition_table", [True, False], ids=lambda x: f"partition_table={x}")
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_unpartitioned_table_values(format_version, spark_tmp_table_factory,
                                                partition_table):
    base_table_name = get_full_table_name(spark_tmp_table_factory)
    cpu_table_name = f"{base_table_name}_cpu"
    gpu_table_name = f"{base_table_name}_gpu"

    def create_table(spark, table_name: str):
        props = _build_tblprops({"format-version": format_version})
        props_sql = ", ".join(f"'{k}' = '{v}'" for k, v in props.items())
        sql = f"CREATE TABLE {table_name} (id int, name string) USING ICEBERG "
        if partition_table:
            sql += "PARTITIONED BY (bucket(8, id)) "
        sql += f"TBLPROPERTIES ({props_sql})"
        spark.sql(sql)

    with_cpu_session(lambda spark: create_table(spark, cpu_table_name))
    with_cpu_session(lambda spark: create_table(spark, gpu_table_name))

    def insert_data(spark, table_name: str):
        spark.sql(f"INSERT INTO {table_name} VALUES (1, 'a'), (2, 'b'), (3, 'c')")

    # TODO(#14319): re-enable AQE for this test once the AQE+Iceberg write plan mismatch
    # is fixed. Tracking: https://github.com/NVIDIA/spark-rapids/issues/14319
    conf = copy_and_update(iceberg_write_enabled_conf, {'spark.sql.adaptive.enabled': 'false'})

    with_gpu_session(lambda spark: insert_data(spark, gpu_table_name),
                     conf=conf)
    with_cpu_session(lambda spark: insert_data(spark, cpu_table_name),
                     conf=conf)

    cpu_data = with_cpu_session(lambda spark: spark.table(cpu_table_name).collect())
    gpu_data = with_cpu_session(lambda spark: spark.table(gpu_table_name).collect())
    assert_equal_with_local_sort(cpu_data, gpu_data)


@iceberg
@ignore_order(local=True)
@allow_non_gpu('LocalTableScanExec', 'ShuffleExchangeExec')
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Skip for remote catalog to reduce test time")
@pytest.mark.parametrize("partition_table", [True, False], ids=lambda x: f"partition_table={x}")
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_table_values_aqe(format_version, spark_tmp_table_factory, partition_table):
    """Regression test for GPU V2 writes with AQE and a CPU VALUES input plan."""
    base_table_name = get_full_table_name(spark_tmp_table_factory)
    cpu_table_name = f"{base_table_name}_cpu"
    gpu_table_name = f"{base_table_name}_gpu"

    def create_table(spark, table_name: str):
        props = _build_tblprops({"format-version": format_version})
        props_sql = ", ".join(f"'{k}' = '{v}'" for k, v in props.items())
        sql = f"CREATE TABLE {table_name} (id int, name string) USING ICEBERG "
        if partition_table:
            sql += "PARTITIONED BY (bucket(8, id)) "
        sql += f"TBLPROPERTIES ({props_sql})"
        spark.sql(sql)

    with_cpu_session(lambda spark: create_table(spark, cpu_table_name))
    with_cpu_session(lambda spark: create_table(spark, gpu_table_name))

    def insert_data(spark, table_name: str):
        spark.sql(f"INSERT INTO {table_name} VALUES (1, 'a'), (2, 'b'), (3, 'c')")

    conf = copy_and_update(iceberg_write_enabled_conf, {
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.adaptive.coalescePartitions.enabled": "true"
    })

    with_gpu_session(lambda spark: insert_data(spark, gpu_table_name), conf=conf)
    with_cpu_session(lambda spark: insert_data(spark, cpu_table_name), conf=conf)

    cpu_data = with_cpu_session(lambda spark: spark.table(cpu_table_name).collect())
    gpu_data = with_cpu_session(lambda spark: spark.table(gpu_table_name).collect())
    assert_equal_with_local_sort(cpu_data, gpu_data)


@iceberg
@ignore_order(local=True)
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Skip for remote catalog to reduce test time")
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_unpartitioned_table_all_cols(format_version, spark_tmp_table_factory):
    table_prop = {"format-version": format_version}
    cols = [f"_c{idx}" for idx, _ in enumerate(iceberg_full_gens_list)]
    gen_list = list(zip(cols, iceberg_full_gens_list))

    def this_gen_df(spark):
        return gen_df(spark, gen_list)

    def insert_data(spark, table_name: str):
        df = this_gen_df(spark)
        view_name = spark_tmp_table_factory.get()
        df.createOrReplaceTempView(view_name)
        return spark.sql(f"INSERT INTO {table_name} SELECT * FROM {view_name}")

    base_table_name = get_full_table_name(spark_tmp_table_factory)
    cpu_table_name = f"{base_table_name}_cpu"
    gpu_table_name = f"{base_table_name}_gpu"

    create_iceberg_table(cpu_table_name, table_prop=table_prop, df_gen=this_gen_df)
    create_iceberg_table(gpu_table_name, table_prop=table_prop, df_gen=this_gen_df)

    with_gpu_session(lambda spark: insert_data(spark, gpu_table_name).collect(),
                     conf=iceberg_write_enabled_conf)
    with_cpu_session(lambda spark: insert_data(spark, cpu_table_name).collect(),
                     conf=iceberg_write_enabled_conf)

    cpu_data = with_cpu_session(lambda spark: spark.table(cpu_table_name).collect())
    gpu_data = with_cpu_session(lambda spark: spark.table(gpu_table_name).collect())
    assert_equal_with_local_sort(cpu_data, gpu_data)


def _do_test_insert_into_partitioned_table(spark_tmp_table_factory, partition_col_sql,
                                           table_prop=None, format_version="2"):
    """Helper function for partitioned table insert tests."""
    if table_prop is None:
        table_prop = {"format-version": format_version}

    def create_table_and_set_write_order(table_name: str):
        create_iceberg_table(
            table_name,
            partition_col_sql=partition_col_sql,
            table_prop=table_prop)

        sql = f"ALTER TABLE {table_name} WRITE ORDERED BY _c2, _c3, _c4"
        with_cpu_session(lambda spark: spark.sql(sql).collect())

    do_test_insert_into_table_sql(
        spark_tmp_table_factory,
        create_table_and_set_write_order)


@iceberg_fast_test
@iceberg
@datagen_overrides(seed=0, reason='https://github.com/NVIDIA/spark-rapids-jni/issues/4016')
@ignore_order(local=True)
@pytest.mark.parametrize("partition_col_sql", [
    pytest.param("year(_c9)", id="year(timestamp_col)"),
])
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_partitioned_table(format_version, spark_tmp_table_factory, partition_col_sql):
    """Basic partition test - runs for all catalogs including remote."""
    _do_test_insert_into_partitioned_table(
        spark_tmp_table_factory,
        partition_col_sql,
        format_version=format_version)


@iceberg
@datagen_overrides(seed=0, reason='https://github.com/NVIDIA/spark-rapids-jni/issues/4016')
@ignore_order(local=True)
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Skip for remote catalog to reduce test time")
@pytest.mark.parametrize("partition_col_sql", full_coverage_partition_transforms)
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_partitioned_table_full_coverage(format_version, spark_tmp_table_factory, partition_col_sql):
    """Partition-transform coverage anchor: this is the single test that exercises
    the partition writer against every transform in full_coverage_partition_transforms.
    Every other DML op's _full_coverage test picks only a few distinct transforms
    from this list (via ctas_/rtas_/overwrite_*_/delete_/update_/merge_-prefixed
    constants in iceberg/__init__.py), so the partition writer's coverage of all
    26 transforms lives here. Skipped for remote catalogs."""
    _do_test_insert_into_partitioned_table(
        spark_tmp_table_factory,
        partition_col_sql,
        format_version=format_version)

@iceberg
@ignore_order(local=True)
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Skip for remote catalog to reduce test time")
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_partitioned_table_all_cols(format_version, spark_tmp_table_factory):
    table_prop = {"format-version": format_version}
    cols = [f"_c{idx}" for idx, _ in enumerate(iceberg_full_gens_list)]
    gen_list = list(zip(cols, iceberg_full_gens_list))

    def this_gen_df(spark):
        return gen_df(spark, gen_list)

    def insert_data(spark, table_name: str):
        df = this_gen_df(spark)
        view_name = spark_tmp_table_factory.get()
        df.createOrReplaceTempView(view_name)
        return spark.sql(f"INSERT INTO {table_name} SELECT * FROM {view_name}")

    base_table_name = get_full_table_name(spark_tmp_table_factory)
    cpu_table_name = f"{base_table_name}_cpu"
    gpu_table_name = f"{base_table_name}_gpu"

    create_iceberg_table(cpu_table_name,
                          partition_col_sql="bucket(16, _c2), bucket(16, _c3)",
                          table_prop=table_prop,
                          df_gen=this_gen_df)
    create_iceberg_table(gpu_table_name,
                          partition_col_sql="bucket(16, _c2), bucket(16, _c3)",
                          table_prop=table_prop,
                          df_gen=this_gen_df)

    # TODO(#14319): re-enable AQE for this test once the AQE+Iceberg write plan mismatch
    # is fixed. Tracking: https://github.com/NVIDIA/spark-rapids/issues/14319
    conf = copy_and_update(iceberg_write_enabled_conf, {'spark.sql.adaptive.enabled': 'false'})

    with_gpu_session(lambda spark: insert_data(spark, gpu_table_name).collect(),
                     conf=conf)
    with_cpu_session(lambda spark: insert_data(spark, cpu_table_name).collect(),
                     conf=conf)

    cpu_data = with_cpu_session(lambda spark: spark.table(cpu_table_name).collect())
    gpu_data = with_cpu_session(lambda spark: spark.table(gpu_table_name).collect())
    assert_equal_with_local_sort(cpu_data, gpu_data)


@iceberg
@ignore_order(local=True)
@allow_non_gpu('AppendDataExec', 'ShuffleExchangeExec', 'ProjectExec')
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Skip for remote catalog to reduce test time")
@pytest.mark.parametrize("file_format", ["orc", "avro"], ids=lambda x: f"file_format={x}")
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_table_unsupported_file_format_fallback(format_version,
        spark_tmp_table_factory, file_format):
    table_prop = {"format-version": format_version,
                  "write.format.default": file_format}

    def insert_data(spark, table_name: str):
        df = gen_df(spark, list(zip(iceberg_base_table_cols, iceberg_gens_list)))
        view_name = spark_tmp_table_factory.get()
        df.createOrReplaceTempView(view_name)
        return spark.sql(f"INSERT INTO {table_name} SELECT * FROM {view_name}")

    table_name = get_full_table_name(spark_tmp_table_factory)
    create_iceberg_table(table_name, table_prop=table_prop)

    assert_gpu_fallback_collect(lambda spark: insert_data(spark, table_name),
                                "AppendDataExec",
                                conf = iceberg_write_enabled_conf)

@iceberg
@ignore_order(local=True)
@allow_non_gpu('AppendDataExec', 'ShuffleExchangeExec', 'ProjectExec')
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Skip for remote catalog to reduce test time")
@pytest.mark.parametrize("partition_col_sql", [
    pytest.param("bucket(4, contact.email)", id="bucket_nested_struct_field"),
    pytest.param("truncate(3, contact.email)", id="truncate_nested_struct_field"),
    pytest.param("contact.email", id="identity_nested_struct_field"),
], )
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_table_nested_partition_source_fallback(format_version,
        spark_tmp_table_factory, partition_col_sql):
    table_name = get_full_table_name(spark_tmp_table_factory)
    table_prop = _build_tblprops({"format-version": format_version})
    props_sql = ", ".join(f"'{k}' = '{v}'" for k, v in table_prop.items())

    def create_table(spark):
        spark.sql(
            f"CREATE TABLE {table_name} "
            f"(id BIGINT, contact STRUCT<email: STRING, phone: STRING>) "
            f"USING ICEBERG "
            f"PARTITIONED BY ({partition_col_sql}) "
            f"TBLPROPERTIES ({props_sql})")

    with_cpu_session(create_table)

    def insert_data(spark):
        return spark.sql(
            f"INSERT INTO {table_name} VALUES "
            f"(1, named_struct('email', 'a@x.test', 'phone', '111')), "
            f"(2, named_struct('email', 'b@y.test', 'phone', '222'))")

    assert_gpu_fallback_collect(lambda spark: insert_data(spark),
                                "AppendDataExec",
                                conf=iceberg_write_enabled_conf)


@iceberg
@ignore_order(local=True)
@allow_non_gpu('AppendDataExec', 'ShuffleExchangeExec', 'ProjectExec')
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Skip for remote catalog to reduce test time")
@pytest.mark.parametrize("conf_key", ["spark.rapids.sql.format.iceberg.enabled",
                                      "spark.rapids.sql.format.iceberg.write.enabled"],
                         ids=lambda x: f"{x}=False")
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_iceberg_table_fallback_when_conf_disabled(format_version,
        spark_tmp_table_factory, conf_key):
    table_prop = {"format-version": format_version}

    def insert_data(spark, table_name: str):
        df = gen_df(spark, list(zip(iceberg_base_table_cols, iceberg_gens_list)))
        view_name = spark_tmp_table_factory.get()
        df.createOrReplaceTempView(view_name)
        return spark.sql(f"INSERT INTO {table_name} SELECT * FROM {view_name}")

    table_name = get_full_table_name(spark_tmp_table_factory)
    create_iceberg_table(table_name, table_prop=table_prop)

    updated_conf = copy_and_update(iceberg_write_enabled_conf, {conf_key: "false"})
    assert_gpu_fallback_collect(lambda spark: insert_data(spark, table_name),
                                "AppendDataExec",
                                conf = updated_conf)


@iceberg_fast_test
@iceberg
@ignore_order(local=True)
@pytest.mark.parametrize("partition_col_sql", [
    pytest.param(None, id="unpartitioned"),
    pytest.param("year(_c9)", id="year_partition"),
])
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_aqe(format_version, spark_tmp_table_factory, partition_col_sql):
    """
    Test INSERT INTO with AQE enabled.
    """
    table_prop = {"format-version": format_version}

    # Configuration with AQE enabled
    conf = copy_and_update(iceberg_write_enabled_conf, {
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.adaptive.coalescePartitions.enabled": "true"
    })

    base_table_name = get_full_table_name(spark_tmp_table_factory)
    cpu_table_name = f"{base_table_name}_cpu"
    gpu_table_name = f"{base_table_name}_gpu"

    # Create tables
    with_cpu_session(lambda spark: create_iceberg_table(
        cpu_table_name, partition_col_sql, table_prop,
        lambda sp: gen_df(sp, list(zip(iceberg_base_table_cols, iceberg_gens_list)))))
    with_cpu_session(lambda spark: create_iceberg_table(
        gpu_table_name, partition_col_sql, table_prop,
        lambda sp: gen_df(sp, list(zip(iceberg_base_table_cols, iceberg_gens_list)))))

    # Insert data
    def insert_data(spark, table_name: str):
        df = gen_df(spark, list(zip(iceberg_base_table_cols, iceberg_gens_list)))
        view_name = spark_tmp_table_factory.get()
        df.createOrReplaceTempView(view_name)
        spark.sql(f"INSERT INTO {table_name} SELECT * FROM {view_name}")

    with_gpu_session(lambda spark: insert_data(spark, gpu_table_name), conf=conf)
    with_cpu_session(lambda spark: insert_data(spark, cpu_table_name), conf=conf)

    cpu_data = with_cpu_session(lambda spark: spark.table(cpu_table_name).collect())
    gpu_data = with_cpu_session(lambda spark: spark.table(gpu_table_name).collect())
    assert_equal_with_local_sort(cpu_data, gpu_data)


@iceberg
@ignore_order(local=True)
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Skip for remote catalog to reduce test time")
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_after_drop_partition_field(format_version, spark_tmp_table_factory):
    """Test INSERT on table after dropping a partition field (void transform).
    
    When a partition field is dropped, Iceberg creates a 'void transform' - 
    the field remains in the partition spec but no longer affects partitioning.
    This test verifies INSERT still runs correctly on GPU after partition evolution.
    """
    base_table_name = get_full_table_name(spark_tmp_table_factory)
    cpu_table_name = f"{base_table_name}_cpu"
    gpu_table_name = f"{base_table_name}_gpu"
    
    table_prop = {"format-version": format_version}
    # Use two partition columns so after dropping one, we still have at least one
    partition_col_sql = "bucket(8, _c2), bucket(8, _c3)"
    
    # Create partitioned tables
    create_iceberg_table(cpu_table_name, partition_col_sql=partition_col_sql, table_prop=table_prop)
    create_iceberg_table(gpu_table_name, partition_col_sql=partition_col_sql, table_prop=table_prop)
    
    # Insert initial data before partition evolution using same seed for both tables
    def insert_initial_data(spark, table_name):
        df = gen_df(spark, list(zip(iceberg_base_table_cols, iceberg_gens_list)), seed=42)
        df.writeTo(table_name).append()
    
    with_cpu_session(lambda spark: insert_initial_data(spark, cpu_table_name))
    with_cpu_session(lambda spark: insert_initial_data(spark, gpu_table_name))
    
    # Drop one partition field on both tables (creates void transform)
    def drop_partition_field(spark, table_name):
        spark.sql(f"ALTER TABLE {table_name} DROP PARTITION FIELD bucket(8, _c2)")
    
    with_cpu_session(lambda spark: drop_partition_field(spark, cpu_table_name))
    with_cpu_session(lambda spark: drop_partition_field(spark, gpu_table_name))
    
    # Insert data after partition evolution - this is the operation we're testing on GPU
    # Use same seed for both sessions to ensure identical data
    def insert_data(spark, table_name):
        df = gen_df(spark, list(zip(iceberg_base_table_cols, iceberg_gens_list)), seed=43)
        view_name = spark_tmp_table_factory.get()
        df.createOrReplaceTempView(view_name)
        spark.sql(f"INSERT INTO {table_name} SELECT * FROM {view_name}")
    
    with_gpu_session(lambda spark: insert_data(spark, gpu_table_name),
                     conf=iceberg_write_enabled_conf)
    with_cpu_session(lambda spark: insert_data(spark, cpu_table_name),
                     conf=iceberg_write_enabled_conf)
    
    # Compare results
    cpu_data = with_cpu_session(lambda spark: spark.table(cpu_table_name).collect())
    gpu_data = with_cpu_session(lambda spark: spark.table(gpu_table_name).collect())
    assert_equal_with_local_sort(cpu_data, gpu_data)


@iceberg
@datagen_overrides(seed=0, reason='https://github.com/NVIDIA/spark-rapids-jni/issues/4016')
@ignore_order(local=True)
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Skip for remote catalog to reduce test time")
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_partitioned_table_fanout_enabled(format_version, spark_tmp_table_factory):
    # Use bucket(2, ...) to keep partition count low and avoid OOM from Iceberg's FanoutDataWriter.
    _do_test_insert_into_partitioned_table(
        spark_tmp_table_factory, "bucket(2, _c9)",
        table_prop={"format-version": format_version, "write.spark.fanout.enabled": "true"}, format_version=format_version)


# Regression for https://github.com/NVIDIA/spark-rapids/issues/14905 — the GPU writer
# must honor Iceberg's resolved codec (`write.parquet.compression-codec`, default zstd)
# and ignore `spark.sql.parquet.compression.codec`, matching CPU Iceberg behavior.
# The default branch (table property unset) is the key regression case: pre-fix the
# GPU would silently use Spark's session codec instead of Iceberg's zstd default.
@iceberg
@ignore_order(local=True)
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Skip for remote catalog to reduce test time")
# Restricted to codecs whose footer metadata is reliable on small inputs. cuDF skips
# compression for tiny row groups (rapidsai/cudf#14017), so codecs like snappy can leave
# `UNCOMPRESSED` in the footer of small per-task files and make the assertion flaky;
# zstd is the codec the issue is really about (Iceberg's default), so cover that and
# the uncompressed identity case.
@pytest.mark.parametrize("table_codec,expected_codec", [
    (None, "zstd"),     # No override: Iceberg's default (zstd) must win on GPU too.
    ("zstd", "zstd"),
    ("gzip", "gzip"),
    ("uncompressed", "uncompressed")])
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_table_honors_iceberg_compression_codec(format_version,
        spark_tmp_table_factory, table_codec, expected_codec):
    table_name = get_full_table_name(spark_tmp_table_factory)

    extra_props = {"format-version": format_version}
    if table_codec is not None:
        extra_props["write.parquet.compression-codec"] = table_codec

    def create_table(spark):
        props = _build_tblprops(extra_props)
        props_sql = ", ".join(f"'{k}' = '{v}'" for k, v in props.items())
        spark.sql(f"CREATE TABLE {table_name} (id int, name string) USING ICEBERG "
                  f"TBLPROPERTIES ({props_sql})")

    with_cpu_session(create_table)

    # Set the Spark-level codec to something different from what Iceberg should resolve to;
    # the pre-fix bug was that Spark's value leaked through and overrode Iceberg's choice.
    leaky_codec = "snappy" if expected_codec != "snappy" else "uncompressed"
    conf = copy_and_update(iceberg_write_enabled_conf,
                           {"spark.sql.parquet.compression.codec": leaky_codec})

    # cuDF skips compression for tiny row groups (see rapidsai/cudf#14017), so use
    # enough rows that the codec actually appears in the footer column metadata.
    with_gpu_session(
        lambda spark: spark.sql(
            f"INSERT INTO {table_name} SELECT id, CAST(id AS STRING) FROM range(20000)").collect(),
        conf=conf)

    def verify_output(spark):
        assert_iceberg_files_use_codec(spark, table_name, expected_codec)
        if table_codec == "gzip":
            expected = spark.range(20000).selectExpr(
                "CAST(id AS INT) AS id", "CAST(id AS STRING) AS name").collect()
            actual = spark.table(table_name).collect()
            assert_equal_with_local_sort(expected, actual)

    with_cpu_session(verify_output)


# A table whose Iceberg-resolved codec is unsupported (e.g. lz4) must fall back to the CPU at plan
# time rather than reaching prepareWrite and failing at execution. Regression for #14905.
@iceberg
@ignore_order(local=True)
@allow_non_gpu('AppendDataExec', 'ShuffleExchangeExec', 'ProjectExec')
@pytest.mark.skipif(is_iceberg_remote_catalog(), reason="Skip for remote catalog to reduce test time")
@pytest.mark.parametrize("codec", ["lz4"])
@pytest.mark.parametrize("format_version", iceberg_format_versions)
def test_insert_into_table_falls_back_on_unsupported_codec(format_version, spark_tmp_table_factory, codec):
    table_name = get_full_table_name(spark_tmp_table_factory)
    create_iceberg_table(
        table_name,
        table_prop={"format-version": format_version, "write.parquet.compression-codec": codec})

    def insert_data(spark):
        df = gen_df(spark, list(zip(iceberg_base_table_cols, iceberg_gens_list)))
        view_name = spark_tmp_table_factory.get()
        df.createOrReplaceTempView(view_name)
        return spark.sql(f"INSERT INTO {table_name} SELECT * FROM {view_name}")

    assert_gpu_fallback_collect(insert_data, "AppendDataExec", conf=iceberg_write_enabled_conf)


@iceberg
@incompat
@ignore_order(local=True)
@allow_non_gpu('AppendDataExec')
@pytest.mark.skipif(not supports_iceberg_v3 or not is_spark_411_or_later(),
                    reason="Iceberg Variant requires Iceberg v3 and Spark 4.1.1+")
def test_iceberg_variant_write_fallback(spark_tmp_table_factory):
    base_table = get_full_table_name(spark_tmp_table_factory)
    conf = {**iceberg_write_enabled_conf, **iceberg_variant_read_conf,
            'spark.rapids.sql.format.iceberg.read.enabled': 'true',
            'spark.sql.parquet.fieldId.write.enabled': 'true'}

    def setup_tables(spark):
        setup_iceberg_variant_table(spark, base_table + '_source')
        for suffix in ('_cpu', '_gpu'):
            # An unpartitioned table isolates the unsupported write type from shuffle/join
            # fallback. Keep v3, GPU reads and GPU writes enabled in this test.
            spark.sql(f"CREATE TABLE {base_table + suffix} (id INT, v VARIANT) USING ICEBERG "
                      "TBLPROPERTIES ('format-version'='3', 'write.parquet.shred-variants'='false')")

    with_cpu_session(setup_tables, conf=conf)

    def append_data(spark, table):
        spark.sql(f"INSERT INTO {table} SELECT * FROM {base_table}_source").collect()

    def read_data(spark, table):
        assert sorted(row.id for row in spark.table(table).select('id').collect()) == list(range(9))
        return spark.sql(f"SELECT id, v IS NULL AS sql_null, is_variant_null(v) AS json_null, "
                         f"CAST(v AS STRING) AS value FROM {table}")

    assert_gpu_fallback_write_sql(
        append_data, read_data, base_table, ['AppendDataExec'], conf=conf)


@iceberg_fast_test
@iceberg
@allow_non_gpu("AppendDataExec", "ExecutedCommandExec", "DataWritingCommandExec", "WriteFilesExec")
def test_iceberg_insert_into_empty_struct(spark_tmp_table_factory):
    exprs = [
        "if(id > 0, struct(), null)",
        "if(id > 0, array(struct(), struct()), array())",
        "map(id, if(id > 0, struct(), null))",
    ]
    for expr in exprs:
        def setup_table(spark, tbl, e=expr):
            schema = spark.range(1).selectExpr("id", f"{e} AS c").schema
            ddl = ", ".join(f"{field.name} {field.dataType.simpleString()}" for field in schema)
            spark.sql(f"CREATE TABLE {tbl} ({ddl}) USING iceberg {_BASE_TBLPROPS_SQL}")
        assert_gpu_fallback_write_error(
            lambda spark, tbl, e=expr: spark.sql(
                f"INSERT INTO {tbl} SELECT id, {e} AS c FROM range(3)"),
            get_full_table_name(spark_tmp_table_factory),
            ["AppendDataExec", "ExecutedCommandExec", "DataWritingCommandExec", "WriteFilesExec"],
            "Cannot write a schema with an empty group",
            conf=iceberg_write_enabled_conf,
            setup_func=setup_table)
