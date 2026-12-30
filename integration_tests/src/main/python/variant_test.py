# Copyright (c) 2026, NVIDIA CORPORATION.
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

import pytest

from asserts import (assert_cpu_and_gpu_are_equal_collect_with_capture,
                     assert_equal_with_signed_zero,
                     assert_metric_unset_or_zero,
                     assert_gpu_and_cpu_are_equal_collect,
                     assert_spark_exception,
                     assert_gpu_fallback_write,
                     assert_gpu_fallback_collect,
                     collect_plan_nodes,
                     plan_metric,
                     run_with_cpu_and_gpu)
from conftest import is_databricks_runtime, is_not_utc, spark_jvm
from data_gen import idfn
from marks import (allow_non_gpu, allow_non_gpu_conditional, ignore_order, incompat,
                   validate_execs_in_gpu_plan)
from spark_session import (is_before_spark_400, is_spark_40x,
                           is_spark_410_or_later, is_spark_411_or_later, with_cpu_session,
                           with_gpu_session)

_variant_parquet_conf = {
    'spark.rapids.sql.format.parquet.enabled': 'true',
    'spark.rapids.sql.format.parquet.read.enabled': 'true',
    'spark.rapids.sql.format.parquet.write.enabled': 'true',
    'spark.sql.sources.useV1SourceList': 'parquet'
}

_variant_write_conf = {}

if not is_before_spark_400():
    # Keep extraction above the scan in tests intended to exercise GpuVariantGet.
    _variant_parquet_conf['spark.sql.variant.pushVariantIntoScan'] = 'false'

if is_spark_410_or_later():
    # Spark 4.1+ (including Databricks 18.3, which reports Spark 4.1.0) may write shredded
    # Variant columns. The GPU implementation currently operates on unshredded Variant columns,
    # so require unshredded reads when exercising GpuVariantGet.
    _variant_parquet_conf['spark.sql.variant.allowReadingShredded'] = 'false'
    _variant_write_conf['spark.sql.variant.writeShredding.enabled'] = 'false'


_variant_pushdown_scan_params = [
    pytest.param('parquet', 'FileSourceScanExec', False, id='v1'),
    pytest.param('', 'BatchScanExec', True, id='v2')
]


def _with_cpu_variant_session(func):
    return with_cpu_session(func, conf=_variant_write_conf)


def _write_variant_parquet(spark, path):
    spark.sql("""
      SELECT parse_json('{"x":7,"s":300,"i":40000,"l":3000000000,"m":7,"y":"hi","n":{"inner":"deep","num":9},"arr":[10,20],"flag":true}') AS v
      UNION ALL
      SELECT parse_json('{"x":42,"s":32000,"i":50000,"l":4000000000,"m":300,"z":"skip","n":{"inner":"value","num":11},"arr":[30],"flag":false}') AS v
      UNION ALL
      SELECT parse_json('{"y":"zzz","m":40000}') AS v
      UNION ALL
      SELECT parse_json('{"m":3000000000}') AS v
    """).write.mode('overwrite').parquet(path)


def _write_array_variant_parquet(spark, path):
    spark.sql("""
      SELECT id, parse_json(json) AS v
      FROM VALUES
        (0, '{"items":[{"sku":"a","qty":1},{"sku":"b","qty":2}],"matrix":[[10,11],[20]]}'),
        (1, '{"items":[],"matrix":[]}'),
        (2, '{"items":[null],"matrix":[[30]]}'),
        (3, '{"items":"wrong container","matrix":40}'),
        (4, '[{"sku":"root"}]'),
        (5, 'null'),
        (6, NULL)
      AS source(id, json)
    """).write.mode('overwrite').parquet(path)


def _write_common_scalar_variant_parquet(spark, path):
    spark.sql("""
      SELECT id, to_variant_object(named_struct(
        'bool_value', bool_value,
        'float_value', float_value,
        'double_value', double_value)) AS v
      FROM VALUES
        (0, true, CAST(1.25 AS FLOAT), CAST(2.5 AS DOUBLE)),
        (1, false,
          CAST(-1.0 AS FLOAT) * CAST(0.0 AS FLOAT),
          CAST(-1.0 AS DOUBLE) * CAST(0.0 AS DOUBLE)),
        (2, true, CAST('NaN' AS FLOAT), CAST('Infinity' AS DOUBLE))
      AS source(id, bool_value, float_value, double_value)
      UNION ALL
      SELECT 3 AS id, CAST(NULL AS VARIANT) AS v
    """).write.mode('overwrite').parquet(path)


def _write_heterogeneous_variant_parquet(spark, path):
    spark.sql("""
      SELECT id, parse_json(json) AS v
      FROM VALUES
        (0, '{"x":42}'),
        (1, '{"x":"42"}'),
        (2, '{"x":7}'),
        (3, '{"x":true}'),
        (4, '{"x":false}'),
        (5, '{"x":"bad"}'),
        (6, '{"x":null}'),
        (7, '{"y":"missing"}'),
        (8, '{"x":128}'),
        (9, '{"x":32768}'),
        (10, '{"x":2147483648}')
      AS source(id, json)
    """).write.mode('overwrite').parquet(path)


def _write_variant_with_path_parquet(spark, path):
    spark.sql("""
      SELECT parse_json(json) AS v, path
      FROM VALUES
        ('{"x":7}', '$.x'),
        ('{"x":42}', '$.x'),
        ('{}', '$.x')
      AS source(json, path)
    """).write.mode('overwrite').parquet(path)


def _write_variant_if_parquet(spark, path):
    spark.sql("""
      SELECT id, parse_json(left_json) AS left_v, parse_json(right_json) AS right_v
      FROM VALUES
        (0, '{"x":1}', '{"x":10}'),
        (1, '{"x":2}', '{"x":20}'),
        (2, NULL, '{"x":30}'),
        (3, '{"x":4}', NULL)
      AS source(id, left_json, right_json)
    """).write.mode('overwrite').parquet(path)


@incompat
@allow_non_gpu('RDDScanExec')
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_cpu_rows_convert_to_gpu():
    def make_rows(spark):
        df = spark.sql("""
          SELECT id, parse_json(json) AS v
          FROM VALUES
            (0, '{"x":7,"s":"a"}'),
            (1, '{"x":42,"s":"longer-value"}'),
            (2, NULL)
          AS source(id, json)
        """)
        return df.collect(), df.schema

    rows, schema = with_cpu_session(make_rows)

    def do_it(spark):
        # A DataFrame backed by local VariantVal rows produces a row-based RDDScanExec.
        return spark.createDataFrame(rows, schema).selectExpr(
            'id',
            "try_variant_get(v, '$.x', 'bigint') AS x",
            "try_variant_get(v, '$.s', 'string') AS s")

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it,
        exist_classes='RDDScanExec,GpuRowToColumnarExec,GpuProjectExec,GpuVariantGet',
        non_exist_classes='HostColumnarToGpu',
        conf={'spark.sql.adaptive.enabled': 'false'},
        require_non_empty=True)


@incompat
@allow_non_gpu('RDDScanExec')
@validate_execs_in_gpu_plan('GpuProjectExec')
@pytest.mark.parametrize('value,metadata,error', [
    pytest.param(b'', b'\x01\x00\x00', 'MALFORMED_VARIANT', id='empty-value'),
    # cuDF checks the metadata only for object keys. Spark rejects version 2 for any path.
    pytest.param(b'\x03\x01\x00\x02\x0c\x01', b'\x02\x00\x00', 'MALFORMED_VARIANT',
                 id='bad-metadata-version'),
    # cuDF reports MISSING_PATH when a path step meets a type ID that Spark does not recognize.
    # The GPU checks the root and path prefixes of missing rows for such headers and falls back.
    pytest.param(b'\xfc', b'\x01\x00\x00', 'UNKNOWN_PRIMITIVE_TYPE_IN_VARIANT',
                 id='unknown-primitive'),
    pytest.param(b'\x44' + b'\x00' * 8, b'\x01\x00\x00', 'UNKNOWN_PRIMITIVE_TYPE_IN_VARIANT',
                 id='unknown-primitive-17'),
])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_malformed_input_preserves_error(value, metadata, error):
    from pyspark.sql.types import VariantVal

    def do_it(spark, require_gpu=False):
        # Local rows preserve the encoded bytes without a Parquet writer validating them.
        # Spark throws for malformed bytes even in try_variant_get.
        df = spark.createDataFrame(
            [(VariantVal(value, metadata),)], 'v variant').selectExpr(
                "try_variant_get(v, '$[0]', 'bigint') AS x")
        if require_gpu:
            # The validate_execs marker checks plan nodes only; this helper also checks
            # expressions. Assert before collection, which is expected to fail.
            spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback.assertContains(
                df._jdf, 'GpuVariantGet')
        return df.collect()

    conf = {'spark.sql.adaptive.enabled': 'false',
            'spark.rapids.sql.incompatibleOps.enabled': 'true'}
    assert_spark_exception(lambda: with_cpu_session(do_it, conf=conf), error)
    assert_spark_exception(
        lambda: with_gpu_session(lambda spark: do_it(spark, require_gpu=True), conf=conf), error)


@incompat
@allow_non_gpu('RDDScanExec')
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_array_statuses_and_coercions():
    from pyspark.sql.types import VariantVal

    rows = [(i, VariantVal.parseJson(json) if json is not None else None)
            for i, json in enumerate(['[7]', '[]', '[null]', None, '["42"]', '["bad"]'])]

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.createDataFrame(rows, 'id int, v variant').selectExpr(
            'id', "try_variant_get(v, '$[0]', 'bigint') AS x"),
        exist_classes='GpuRowToColumnarExec,GpuVariantGet',
        conf={'spark.sql.adaptive.enabled': 'false'},
        require_non_empty=True)


@incompat
@allow_non_gpu('FileSourceScanExec', 'ColumnarToRowExec')
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_cpu_vectorized_parquet_variant_converts_via_rows(spark_tmp_path):
    data_path = spark_tmp_path + '/CPU_VECTORIZED_VARIANT_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$.x', 'int') AS x",
            "try_variant_get(v, '$.y', 'string') AS y")

    conf = dict(_variant_parquet_conf)
    conf.update({
        'spark.sql.adaptive.enabled': 'false',
        'spark.sql.parquet.enableVectorizedReader': 'true',
        # Force a CPU columnar scan while leaving its Variant consumer GPU-eligible.
        'spark.rapids.sql.format.parquet.read.enabled': 'false',
        'spark.sql.variant.pushVariantIntoScan': 'false',
        'spark.sql.variant.allowReadingShredded': 'false',
    })
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it,
        exist_classes=('FileSourceScanExec,ColumnarToRowExec,'
                       'GpuRowToColumnarExec,GpuProjectExec,GpuVariantGet'),
        non_exist_classes='HostColumnarToGpu',
        conf=conf,
        require_non_empty=True)


@incompat
@allow_non_gpu('DataWritingCommandExec', 'WriteFilesExec',
               'ColumnarToRowExec', 'FileSourceScanExec')
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_write_falls_back(spark_tmp_path):
    source_path = spark_tmp_path + '/VARIANT_WRITE_SOURCE'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, source_path))

    def write_data(spark, path):
        spark.read.parquet(source_path).write.mode('overwrite').parquet(path)

    def read_data(spark, path):
        return spark.read.parquet(path).selectExpr(
            "try_variant_get(v, '$.x', 'int') AS x",
            "try_variant_get(v, '$.y', 'string') AS y",
            "try_variant_get(v, '$.n.inner', 'string') AS inner",
            "try_variant_get(v, '$.n.num', 'int') AS num")

    write_conf = dict(_variant_parquet_conf)
    write_conf.update(_variant_write_conf)
    write_conf['spark.rapids.sql.format.parquet.read.enabled'] = 'false'
    assert_gpu_fallback_write(
        write_data, read_data, spark_tmp_path, ['DataWritingCommandExec', 'WriteFilesExec'],
        conf=write_conf)


@allow_non_gpu('FileSourceScanExec', 'BatchScanExec', 'ColumnarToRowExec')
@incompat
@pytest.mark.parametrize(
    'v1_enabled_list,fallback_class,requires_v2_pushdown', _variant_pushdown_scan_params)
@pytest.mark.skipif(not is_spark_40x(),
                    reason='This test covers Variant scan pushdown on Spark 4.0.x')
def test_parquet_variant_scan_pushdown_falls_back(
        spark_tmp_path, v1_enabled_list, fallback_class, requires_v2_pushdown):
    if requires_v2_pushdown:
        supports_v2_pushdown = spark_jvm().com.nvidia.spark.rapids.shims \
            .ParquetVariantShims.supportsV2VariantPushdown()
        if not supports_v2_pushdown:
            pytest.skip('The selected shim does not support V2 Variant scan pushdown')

    data_path = spark_tmp_path + '/VARIANT_SCAN_PUSHDOWN_FALLBACK_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$.x', 'int') AS x",
            "try_variant_get(v, '$.y', 'string') AS y")

    read_conf = dict(_variant_parquet_conf)
    read_conf['spark.sql.sources.useV1SourceList'] = v1_enabled_list
    read_conf['spark.sql.variant.pushVariantIntoScan'] = 'true'
    # TODO(#14251): Replace this fallback assertion when pushed Variant scans run on GPU.
    assert_gpu_fallback_collect(
        do_it, fallback_class, conf=read_conf)


@allow_non_gpu('FileSourceScanExec', 'ColumnarToRowExec')
@incompat
@pytest.mark.skipif(not is_spark_411_or_later(),
                    reason='Variant scan pushdown is available in Spark 4.1.1+')
def test_parquet_variant_shredding_and_scan_pushdown_fall_back(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_SCAN_PUSHDOWN_FALLBACK_PARQUET'
    write_conf = {'spark.sql.variant.writeShredding.enabled': 'true'}
    with_cpu_session(
        lambda spark: _write_variant_parquet(spark, data_path), conf=write_conf)

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$.x', 'int') AS x",
            "try_variant_get(v, '$.y', 'string') AS y")

    read_conf = dict(_variant_parquet_conf)
    read_conf['spark.sql.variant.pushVariantIntoScan'] = 'true'
    read_conf['spark.sql.variant.allowReadingShredded'] = 'true'
    # TODO(#14251): Replace this fallback assertion when pushed Variant scans run on GPU.
    assert_gpu_fallback_collect(
        do_it, 'FileSourceScanExec', conf=read_conf)


@allow_non_gpu('FileSourceScanExec', 'BatchScanExec', 'ColumnarToRowExec',
               'ProjectExec', 'VariantGet', 'ShuffleExchangeExec')
@incompat
@pytest.mark.parametrize('pushdown_enabled,nested_pass_through,repartition_before_extract', [
    ('true', True, False),
    ('false', False, False),
    ('false', False, True),
], ids=['nested-pass-through', 'pushdown-disabled', 'aqe-query-stage'])
@pytest.mark.parametrize('v1_enabled_list,fallback_class', [
    ('parquet', 'FileSourceScanExec'),
    ('', 'BatchScanExec'),
], ids=['v1', 'v2'])
@pytest.mark.skipif(not is_spark_411_or_later(),
                    reason='Variant shredding is enabled by default in Spark 4.1.1+')
def test_parquet_shredded_raw_variant_scan_falls_back(
        spark_tmp_path, pushdown_enabled, nested_pass_through, repartition_before_extract,
        v1_enabled_list, fallback_class):
    data_path = spark_tmp_path + '/RAW_SHREDDED_VARIANT_SCAN_FALLBACK_PARQUET'

    def write_data(spark):
        spark.sql("""
          SELECT
            parse_json('{"x":7}') AS v,
            named_struct('payload', parse_json('{"x":42}')) AS nested
        """).write.mode('overwrite').parquet(data_path)

    write_conf = {'spark.sql.variant.writeShredding.enabled': 'true'}
    with_cpu_session(write_data, conf=write_conf)

    def do_it(spark):
        df = spark.read.parquet(data_path)
        if nested_pass_through:
            return df.selectExpr('to_json(nested) AS nested')
        if repartition_before_extract:
            df = df.repartition(2)
        return df.selectExpr("try_variant_get(v, '$.x', 'int') AS x")

    read_conf = dict(_variant_parquet_conf)
    read_conf['spark.sql.sources.useV1SourceList'] = v1_enabled_list
    read_conf['spark.sql.adaptive.enabled'] = 'true'
    read_conf['spark.sql.variant.pushVariantIntoScan'] = pushdown_enabled
    read_conf['spark.sql.variant.allowReadingShredded'] = 'true'
    assert_gpu_fallback_collect(
        do_it, fallback_class, conf=read_conf)


@allow_non_gpu('FileSourceScanExec', 'BatchScanExec', 'ColumnarToRowExec',
               'ProjectExec', 'VariantGet')
@incompat
@pytest.mark.parametrize('v1_enabled_list,fallback_class', [
    ('parquet', 'FileSourceScanExec'),
    ('', 'BatchScanExec'),
], ids=['v1', 'v2'])
@pytest.mark.skipif(not is_spark_411_or_later(),
                    reason='Variant shredding is enabled by default in Spark 4.1.1+')
def test_parquet_shredded_variant_aggregate_returns_to_gpu(
        spark_tmp_path, v1_enabled_list, fallback_class):
    data_path = spark_tmp_path + '/SHREDDED_VARIANT_AGGREGATE_PARQUET'
    write_conf = {'spark.sql.variant.writeShredding.enabled': 'true'}
    with_cpu_session(
        lambda spark: _write_variant_parquet(spark, data_path), conf=write_conf)

    def do_it(spark):
        return spark.read.parquet(data_path) \
            .selectExpr("try_variant_get(v, '$.x', 'int') AS x") \
            .selectExpr('sum(x) AS total')

    read_conf = dict(_variant_parquet_conf)
    read_conf['spark.sql.sources.useV1SourceList'] = v1_enabled_list
    read_conf['spark.sql.adaptive.enabled'] = 'true'
    read_conf['spark.sql.variant.pushVariantIntoScan'] = 'false'
    read_conf['spark.sql.variant.allowReadingShredded'] = 'true'
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it,
        exist_classes=f'{fallback_class},ProjectExec,GpuHashAggregateExec',
        non_exist_classes='GpuVariantGet',
        conf=read_conf)


@incompat
@pytest.mark.parametrize('v1_enabled_list', ['parquet', ''], ids=['v1', 'v2'])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_string(spark_tmp_path, v1_enabled_list):
    data_path = spark_tmp_path + '/VARIANT_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    read_conf = dict(_variant_parquet_conf)
    read_conf['spark.sql.sources.useV1SourceList'] = v1_enabled_list
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$.y', 'string') AS y"),
        exist_classes='GpuVariantGet',
        conf=read_conf)


@pytest.mark.parametrize('field_name,target_type', [
    ('x', 'tinyint'),
    ('x', 'smallint'),
    ('x', 'int'),
    ('x', 'bigint'),
    ('s', 'tinyint'),
    ('s', 'smallint'),
    ('s', 'int'),
    ('s', 'bigint'),
    ('i', 'int'),
    ('i', 'bigint'),
    ('l', 'bigint'),
    ('m', 'tinyint'),
    ('m', 'smallint'),
    ('m', 'int'),
    ('m', 'bigint')
], ids=idfn)
@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_integral_targets(spark_tmp_path, field_name, target_type):
    data_path = spark_tmp_path + '/VARIANT_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            f"try_variant_get(v, '$.{field_name}', '{target_type}') AS x"),
        conf=_variant_parquet_conf)


@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_nested_object_path(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$.n.inner', 'string') AS inner",
            "try_variant_get(v, '$.n.num', 'int') AS num"),
        conf=_variant_parquet_conf)


@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_nested_struct_variant_try_get(spark_tmp_path):
    data_path = spark_tmp_path + '/NESTED_STRUCT_VARIANT_PARQUET'

    def write_data(spark):
        spark.sql("""
          SELECT id, named_struct('payload', parse_json(json)) AS nested
          FROM VALUES
            (0, '{"x":7}'),
            (1, '{"x":42}'),
            (2, '{}')
          AS source(id, json)
        """).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write_data)

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            "id",
            "try_variant_get(nested.payload, '$.x', 'int') AS x").orderBy("id"),
        conf=_variant_parquet_conf)


@incompat
@allow_non_gpu_conditional(is_not_utc(), 'ProjectExec', 'VariantGet')
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_nested_array_map_variant_try_get(spark_tmp_path):
    data_path = spark_tmp_path + '/NESTED_ARRAY_MAP_VARIANT_PARQUET'

    def write_data(spark):
        spark.sql("""
          SELECT id,
            array(parse_json(object_json), parse_json(array_json)) AS items,
            map('object', parse_json(object_json), 'array', parse_json(array_json)) AS attributes
          FROM VALUES
            (0, '{"x":7}', '[11]'),
            (1, '{}', '[]'),
            (2, NULL, 'null')
          AS source(id, object_json, array_json)
        """).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write_data)

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            "id",
            "try_variant_get(items[0], '$.x', 'int') AS array_object_x",
            "try_variant_get(items[1], '$[0]', 'int') AS array_value",
            "try_variant_get(attributes['object'], '$.x', 'int') AS map_object_x",
            "try_variant_get(attributes['array'], '$[0]', 'int') AS map_array_value"),
        conf=_variant_parquet_conf)


@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_null_variant_rows(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_NULL_PARQUET'

    def write_data(spark):
        spark.sql("""
          SELECT parse_json('{"x":7,"y":"hi"}') AS v
          UNION ALL
          SELECT parse_json(NULL) AS v
          UNION ALL
          SELECT parse_json('{"x":42}') AS v
        """).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write_data)

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$.x', 'int') AS x",
            "try_variant_get(v, '$.y', 'string') AS y"),
        conf=_variant_parquet_conf)


@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_null_and_missing_fields(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_NULL_FIELDS_PARQUET'

    def write_data(spark):
        spark.sql("""
          SELECT parse_json('{"x":null,"n":null,"scalar":5}') AS v
          UNION ALL
          SELECT parse_json('{"n":{"inner":"deep"},"scalar":{"inner":9}}') AS v
          UNION ALL
          SELECT parse_json('{"x":7}') AS v
        """).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write_data)

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$.x', 'int') AS x",
            "try_variant_get(v, '$.missing', 'string') AS missing",
            "try_variant_get(v, '$.n.inner', 'string') AS nested",
            "try_variant_get(v, '$.scalar.inner', 'int') AS scalar_nested"),
        conf=_variant_parquet_conf)


@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_with_non_ascii_keys(spark_tmp_path):
    # Spark sorts object keys in UTF-16 order and cuDF searches them in UTF-8 byte order. The two
    # orders differ only among non-ASCII keys, and every ASCII key sorts before them in both, so a
    # lookup by a supported (ASCII) path finds the same field as Spark.
    data_path = spark_tmp_path + '/VARIANT_NON_ASCII_KEYS_PARQUET'

    def write_data(spark):
        spark.sql("""
          SELECT parse_json(json) AS v
          FROM VALUES
            ('{"\\uFF21":2,"\\uD83D\\uDE00":1,"id":3,"z":{"\\uFFFD":0,"\\uD800\\uDC00":1,"id":4}}'),
            ('{"\\uD83D\\uDE00":1,"\\uFF21":2}'),
            ('{"id":5,"\\uFF49\\uFF44":6,"z":{"\\uD83D\\uDE00":7}}')
          AS source(json)
        """).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write_data)

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$.id', 'bigint') AS id",
            "try_variant_get(v, '$.z.id', 'int') AS nested_id",
            "try_variant_get(v, '$.missing', 'string') AS missing"),
        conf=_variant_parquet_conf)


@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_integral_boundaries(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_INTEGRAL_BOUNDARIES_PARQUET'

    def write_data(spark):
        spark.sql("""
          SELECT parse_json(
            '{"bmin":-128,"bmax":127,"smin":-32768,"smax":32767,' ||
            '"imin":-2147483648,"imax":2147483647,' ||
            '"lmin":-9223372036854775808,"lmax":9223372036854775807,' ||
            '"byte_overflow":128,"short_overflow":32768,' ||
            '"int_overflow":2147483648,' ||
            '"byte_underflow":-129,"short_underflow":-32769,' ||
            '"int_underflow":-2147483649}') AS v
        """).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write_data)

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$.bmin', 'tinyint') AS bmin",
            "try_variant_get(v, '$.bmin', 'int') AS bmin_as_int",
            "try_variant_get(v, '$.bmin', 'bigint') AS bmin_as_bigint",
            "try_variant_get(v, '$.bmax', 'tinyint') AS bmax",
            "try_variant_get(v, '$.smin', 'smallint') AS smin",
            "try_variant_get(v, '$.smin', 'int') AS smin_as_int",
            "try_variant_get(v, '$.smin', 'bigint') AS smin_as_bigint",
            "try_variant_get(v, '$.smax', 'smallint') AS smax",
            "try_variant_get(v, '$.imin', 'int') AS imin",
            "try_variant_get(v, '$.imin', 'bigint') AS imin_as_bigint",
            "try_variant_get(v, '$.imax', 'int') AS imax",
            "try_variant_get(v, '$.lmin', 'bigint') AS lmin",
            "try_variant_get(v, '$.lmax', 'bigint') AS lmax",
            "try_variant_get(v, '$.byte_overflow', 'tinyint') AS byte_overflow",
            "try_variant_get(v, '$.short_overflow', 'smallint') AS short_overflow",
            "try_variant_get(v, '$.int_overflow', 'int') AS int_overflow",
            "try_variant_get(v, '$.byte_underflow', 'tinyint') AS byte_underflow",
            "try_variant_get(v, '$.short_underflow', 'smallint') AS short_underflow",
            "try_variant_get(v, '$.int_underflow', 'int') AS int_underflow"),
        exist_classes='GpuVariantGet',
        conf=_variant_parquet_conf)


@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_pass_through_filter_project(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_PASS_THROUGH_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path)
            .selectExpr("v", "try_variant_get(v, '$.x', 'int') AS x")
            .filter("x IS NULL OR x >= 7")
            .selectExpr(
                "try_variant_get(v, '$.n.inner', 'string') AS inner",
                "try_variant_get(v, '$.m', 'bigint') AS m")
            .orderBy("inner", "m"),
        conf=_variant_parquet_conf)


@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_direct_filter(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_FILTER_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path)
            .filter("try_variant_get(v, '$.x', 'int') > 10")
            .selectExpr("try_variant_get(v, '$.x', 'int') AS x")
            .orderBy("x"),
        conf=_variant_parquet_conf)


@incompat
@allow_non_gpu('HashAggregateExec', 'ShuffleExchangeExec')
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_aggregate(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_AGGREGATE_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            "sum(try_variant_get(v, '$.x', 'int')) AS total"),
        conf=_variant_parquet_conf)


@incompat
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_heterogeneous_values(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_HETEROGENEOUS_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_heterogeneous_variant_parquet(spark, data_path))

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            "id",
            "try_variant_get(v, '$.x', 'tinyint') AS byte_value",
            "try_variant_get(v, '$.x', 'smallint') AS short_value",
            "try_variant_get(v, '$.x', 'int') AS int_value",
            "try_variant_get(v, '$.x', 'bigint') AS long_value",
            "try_variant_get(v, '$.x', 'boolean') AS boolean_value",
            "try_variant_get(v, '$.x', 'float') AS float_value",
            "try_variant_get(v, '$.x', 'double') AS double_value",
            "try_variant_get(v, '$.x', 'string') AS string_value"),
        exist_classes='GpuVariantGet',
        conf=_variant_parquet_conf)


@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_before_shuffle(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_SHUFFLE_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$.x', 'int') AS x",
            "try_variant_get(v, '$.n.inner', 'string') AS inner").repartition(2)
            .orderBy("x", "inner"),
        conf=_variant_parquet_conf)


@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_if(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_IF_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_if_parquet(spark, data_path))

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.read.parquet(data_path)
            .selectExpr("id", "IF(id % 2 = 0, left_v, right_v) AS selected_v")
            .selectExpr(
                "id",
                "try_variant_get(selected_v, '$.x', 'int') AS x")
            .orderBy("id"),
        exist_classes='GpuIf',
        conf=_variant_parquet_conf)


@incompat
@pytest.mark.parametrize('v1_enabled_list', ['parquet', ''], ids=['v1', 'v2'])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_array_paths(spark_tmp_path, v1_enabled_list):
    data_path = spark_tmp_path + '/VARIANT_ARRAY_PATH_PARQUET'
    read_conf = dict(_variant_parquet_conf)
    read_conf['spark.sql.sources.useV1SourceList'] = v1_enabled_list
    _with_cpu_variant_session(lambda spark: _write_array_variant_parquet(spark, data_path))

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            'id',
            "try_variant_get(v, '$.items[0].sku', 'string') AS first_sku",
            "try_variant_get(v, '$.items[1].qty', 'bigint') AS second_qty",
            "try_variant_get(v, '$.matrix[0][1]', 'int') AS matrix_value",
            "try_variant_get(v, '$[0].sku', 'string') AS root_sku",
            "try_variant_get(v, '$.items[99].sku', 'string') AS out_of_bounds",
            "try_variant_get(v, '$.items[0][0]', 'int') AS wrong_container")
            .orderBy('id'),
        exist_classes='GpuVariantGet',
        conf=read_conf)


@incompat
@pytest.mark.parametrize('v1_enabled_list', ['parquet', ''], ids=['v1', 'v2'])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_common_scalar_targets(spark_tmp_path, v1_enabled_list):
    data_path = spark_tmp_path + '/VARIANT_COMMON_SCALAR_PARQUET'
    read_conf = dict(_variant_parquet_conf)
    read_conf['spark.sql.sources.useV1SourceList'] = v1_enabled_list
    _with_cpu_variant_session(
        lambda spark: _write_common_scalar_variant_parquet(spark, data_path))

    def do_it(spark):
        return (spark.read.parquet(data_path).selectExpr(
            'id',
            "try_variant_get(v, '$.bool_value', 'boolean') AS bool_value",
            "try_variant_get(v, '$.float_value', 'float') AS float_value",
            "try_variant_get(v, '$.double_value', 'double') AS double_value",
            "try_variant_get(v, '$.float_value', 'double') AS float_as_double",
            "try_variant_get(v, '$.double_value', 'float') AS double_as_float")
            .orderBy('id'))

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it,
        exist_classes='GpuVariantGet',
        conf=read_conf)

    (from_cpu, _), (from_gpu, _) = run_with_cpu_and_gpu(
        do_it, 'COLLECT_WITH_DATAFRAME', conf=read_conf)
    assert_equal_with_signed_zero(from_cpu, from_gpu)


@allow_non_gpu('ProjectExec', 'VariantGet')
@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_non_literal_path_falls_back(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_NON_LITERAL_PATH_FALLBACK_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_with_path_parquet(spark, data_path))

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, path, 'int') AS x")

    assert_gpu_fallback_collect(do_it, 'VariantGet', conf=_variant_parquet_conf)


@allow_non_gpu('ProjectExec', 'VariantGet')
@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_quoted_path_falls_back(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_QUOTED_PATH_FALLBACK_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$[\"x\"]', 'int') AS x")

    assert_gpu_fallback_collect(do_it, 'VariantGet', conf=_variant_parquet_conf)


@allow_non_gpu('ProjectExec', 'VariantGet')
@incompat
@pytest.mark.parametrize('target_type', ['int', 'decimal(9,2)', 'timestamp'])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_get_strict_mode_falls_back(spark_tmp_path, target_type):
    data_path = spark_tmp_path + '/VARIANT_STRICT_MODE_FALLBACK_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            f"variant_get(v, '$.x', '{target_type}') AS x")

    assert_gpu_fallback_collect(do_it, 'VariantGet', conf=_variant_parquet_conf)


@allow_non_gpu('ProjectExec', 'VariantGet')
@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_unsupported_target_type_falls_back(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_TARGET_TYPE_FALLBACK_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$.x', 'date') AS date_value")

    assert_gpu_fallback_collect(do_it, 'VariantGet', conf=_variant_parquet_conf)


@allow_non_gpu('ProjectExec', 'VariantGet')
@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_cpu_bridge_disabled_falls_back(spark_tmp_path):
    data_path = spark_tmp_path + '/VARIANT_CPU_BRIDGE_DISABLED_FALLBACK_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_variant_parquet(spark, data_path))

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            "try_variant_get(v, '$.x', 'int') AS x")

    conf = dict(_variant_parquet_conf)
    conf['spark.rapids.sql.expression.cpuBridge.enabled'] = 'false'
    assert_gpu_fallback_collect(do_it, 'VariantGet', conf=conf)


# Deliberately cover both physical output-width boundaries and the guard-scale boundary.
# The source decimals include enough significant digits to exercise decimal4/8/16 encodings;
# raw-width and internal no-bridge assertions live in GpuVariantDecimalSuite.
_decimal_target_cases = [
    pytest.param(1, 0, 9, 2, ['0.49', '0.50', '-0.50', '9.50'], id='p1-s0'),
    pytest.param(9, 2, 9, 3, ['123456.789', '9.995', '-9.995', '999999.999'], id='p9-s2'),
    pytest.param(9, 6, 9, 2, ['1.25', '-1.25', '123.45', '0.01'], id='upscale-s2-to-s6'),
    pytest.param(10, 1, 18, 2,
                 ['1234567890123456.78', '9.95', '-9.95', '999999999.95'], id='p10-s1'),
    pytest.param(18, 0, 18, 2,
                 ['1234567890123456.78', '0.50', '-0.50', '9999999999999999.99'], id='p18-s0'),
    pytest.param(38, 0, 38, 1,
                 ['9' * 37 + '.4', '9' * 37 + '.5', '-' + '9' * 37 + '.5', '2.5', '-2.5'],
                 id='p38-s0-native-rounding'),
    pytest.param(19, 18, 38, 20,
                 ['0.12345678901234567895', '-0.12345678901234567895',
                  '9.99999999999999999995'], id='p19-s18'),
    pytest.param(38, 37, 38, 38,
                 ['0.' + '9' * 38, '-0.' + '9' * 38, '0.' + '0' * 37 + '5'], id='p38-s37'),
    pytest.param(38, 38, 38, 38,
                 ['0.' + '9' * 38, '-0.' + '9' * 38, '0.' + '0' * 37 + '1'], id='p38-s38'),
]


def _assert_variant_bridge(gpu_plan, expected_fallback):
    projects = [node for node in collect_plan_nodes(gpu_plan, include_wrapped=True,
                                                   deduplicate=True)
                if node.getClass().getSimpleName() == 'GpuProjectExec']
    assert projects, 'Expected a GPU project evaluating the Variant extraction'
    processing = [plan_metric(node, 'cpuBridgeProcessingTime') for node in projects]
    assert all(value is not None for value in processing), 'Missing DEBUG CPU bridge metrics'
    if expected_fallback:
        assert any(value > 0 for value in processing), 'Expected CPU bridge execution'
    else:
        for node in projects:
            assert_metric_unset_or_zero(node, 'cpuBridgeProcessingTime')
            assert_metric_unset_or_zero(node, 'cpuBridgeWaitTime')


@incompat
@pytest.mark.parametrize('v1_enabled_list', ['parquet', ''], ids=['v1', 'v2'])
@pytest.mark.parametrize('precision,scale,source_precision,source_scale,values', _decimal_target_cases)
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_decimal_targets(
        spark_tmp_path, v1_enabled_list, precision, scale, source_precision, source_scale, values):
    from pyspark.sql.types import DecimalType

    data_path = spark_tmp_path + '/VARIANT_DECIMAL_TARGET_PARQUET'
    literals = ','.join(f"({i}, '{value}')" for i, value in enumerate(values))

    def write(spark):
        spark.sql(f"""
          SELECT id, to_variant_object(named_struct(
            'x', CAST(value AS DECIMAL({source_precision},{source_scale})))) AS v
          FROM VALUES {literals} AS source(id, value)
          UNION ALL SELECT {len(values)}, CAST(NULL AS VARIANT)
        """).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write)

    def do_it(spark):
        df = spark.read.parquet(data_path).selectExpr(
            'id', f"try_variant_get(v, '$.x', 'decimal({precision},{scale})') AS x")
        assert df.schema['x'].dataType == DecimalType(precision, scale)
        return df.orderBy('id')

    conf = dict(_variant_parquet_conf)
    conf['spark.sql.sources.useV1SourceList'] = v1_enabled_list
    conf['spark.rapids.sql.metrics.level'] = 'DEBUG'
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes='GpuProjectExec,GpuVariantGet', conf=conf, require_non_empty=True,
        gpu_plan_assertion=lambda cpu, gpu: _assert_variant_bridge(gpu, False))


@incompat
@pytest.mark.parametrize('v1_enabled_list', ['parquet', ''], ids=['v1', 'v2'])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_decimal_nested_gpu_decode(spark_tmp_path, v1_enabled_list):
    data_path = spark_tmp_path + '/VARIANT_DECIMAL_NESTED_GPU_PARQUET'

    def write(spark):
        spark.sql("""
          SELECT id, parse_json(json) AS v FROM VALUES
            (0, '{"items":[{"x":9.995}],"a":{"b":1.25}}'),
            (1, '{"items":[{"x":-9.995}],"a":{"b":-1.25}}'),
            (2, '{"items":[{"x":12.345}],"a":{"b":123.45}}'),
            (3, NULL)
          AS source(id, json)
        """).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write)

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            'id', "try_variant_get(v, '$.items[0].x', 'decimal(9,2)') AS rounded",
            "try_variant_get(v, '$.a.b', 'decimal(9,6)') AS upscaled").orderBy('id')

    conf = dict(_variant_parquet_conf)
    conf['spark.sql.sources.useV1SourceList'] = v1_enabled_list
    conf['spark.rapids.sql.metrics.level'] = 'DEBUG'
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes='GpuProjectExec,GpuVariantGet', conf=conf, require_non_empty=True,
        gpu_plan_assertion=lambda cpu, gpu: _assert_variant_bridge(gpu, False))


@incompat
@pytest.mark.parametrize('v1_enabled_list', ['parquet', ''], ids=['v1', 'v2'])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_decimal_guard_overflow(spark_tmp_path, v1_enabled_list):
    data_path = spark_tmp_path + '/VARIANT_DECIMAL_GUARD_OVERFLOW_PARQUET'

    def write(spark):
        # Decimal payloads, not JSON exponent literals (which parse_json encodes as doubles).
        # Both signs fit the final decimal(38,0), but not its scale1 rounding intermediate.
        spark.sql("""
          SELECT id, to_variant_object(named_struct(
            'x', CAST(value AS DECIMAL(38,0)))) AS v
          FROM VALUES
            (0, '50000000000000000000000000000000000000'),
            (1, '-50000000000000000000000000000000000000')
          AS source(id, value)
          UNION ALL SELECT 2, CAST(NULL AS VARIANT)
        """).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write)

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            'id', "try_variant_get(v, '$.x', 'decimal(38,0)') AS x").orderBy('id')

    conf = dict(_variant_parquet_conf)
    conf['spark.sql.sources.useV1SourceList'] = v1_enabled_list
    conf['spark.rapids.sql.metrics.level'] = 'DEBUG'
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes='GpuProjectExec,GpuVariantGet', conf=conf, require_non_empty=True,
        gpu_plan_assertion=lambda cpu, gpu: _assert_variant_bridge(gpu, True))


@incompat
@pytest.mark.parametrize('v1_enabled_list', ['parquet', ''], ids=['v1', 'v2'])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_try_get_decimal_mixed_nested_coercions(spark_tmp_path, v1_enabled_list):
    from pyspark.sql.types import DecimalType

    data_path = spark_tmp_path + '/VARIANT_DECIMAL_MIXED_PARQUET'

    def write(spark):
        spark.sql("""
          SELECT id, parse_json(json) AS v FROM VALUES
            (0, '{"items":[{"x":9.995}]}'),
            (1, '{"items":[{"x":-9.995}]}'),
            (2, '{"items":[{"x":"12.345"}]}'),
            (3, '{"items":[{"x":12}]}'),
            (4, '{"items":[{"x":true}]}'),
            (5, '{"items":[{"x":"bad"}]}'),
            (6, '{"items":[{"x":null}]}'),
            (7, '{"items":[{}]}'),
            (8, '{"items":[]}'),
            (9, '{"items":[{"x":1e100}]}'),
            (10, 'null'), (11, NULL)
          AS source(id, json)
        """).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write)

    def do_it(spark):
        df = spark.read.parquet(data_path).selectExpr(
            'id', "try_variant_get(v, '$.items[0].x', 'decimal(3,2)') AS narrow",
            "try_variant_get(v, '$.items[0].x', 'decimal(19,2)') AS wide")
        assert df.schema['narrow'].dataType == DecimalType(3, 2)
        assert df.schema['wide'].dataType == DecimalType(19, 2)
        return df.orderBy('id')

    conf = dict(_variant_parquet_conf)
    conf['spark.sql.sources.useV1SourceList'] = v1_enabled_list
    conf['spark.rapids.sql.metrics.level'] = 'DEBUG'
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes='GpuProjectExec,GpuVariantGet', conf=conf, require_non_empty=True,
        gpu_plan_assertion=lambda cpu, gpu: _assert_variant_bridge(gpu, True))


def _decimal_array_bytes(width, scale, coefficient):
    # Primitive decimal4/8/16 headers, followed by unsigned scale and little-endian coefficient.
    payload = bytes([{4: 32, 8: 36, 16: 40}[width], scale]) + coefficient.to_bytes(
        width, byteorder='little', signed=True)
    return bytes([3, 1, 0, len(payload)]) + payload


@incompat
@allow_non_gpu('RDDScanExec')
@pytest.mark.parametrize('scale', [2, 38])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_decimal_encoded_widths(scale):
    from pyspark.sql.types import DecimalType, VariantVal

    # Explicit bytes guarantee each source width independently of Spark builder minimization.
    values = [(4, 9, 123456789), (8, 18, 123456789012345678),
              (16, 38, 10 ** 38 - 1), (16, 38, -(10 ** 38 - 1)), (16, 37, 10 ** 36)]
    rows = [(i, VariantVal(_decimal_array_bytes(*value), b'\x01\x00\x00'))
            for i, value in enumerate(values)] + [(len(values), None)]

    def do_it(spark):
        df = spark.createDataFrame(rows, 'id int, v variant').selectExpr(
            'id', f"try_variant_get(v, '$[0]', 'decimal(38,{scale})') AS x")
        assert df.schema['x'].dataType == DecimalType(38, scale)
        return df.orderBy('id')

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes='GpuRowToColumnarExec,GpuProjectExec,GpuVariantGet',
        conf={'spark.sql.adaptive.enabled': 'false',
              'spark.rapids.sql.metrics.level': 'DEBUG'}, require_non_empty=True,
        gpu_plan_assertion=lambda cpu, gpu: _assert_variant_bridge(gpu, False))


@incompat
@allow_non_gpu('RDDScanExec')
@validate_execs_in_gpu_plan('GpuProjectExec')
@pytest.mark.parametrize('value', [
    pytest.param(_decimal_array_bytes(4, 9, 10 ** 9), id='decimal4-invalid-precision'),
    pytest.param(_decimal_array_bytes(4, 9, -(10 ** 9)), id='decimal4-negative-invalid-precision'),
    pytest.param(_decimal_array_bytes(8, 18, 10 ** 18), id='decimal8-invalid-precision'),
    pytest.param(_decimal_array_bytes(16, 38, 10 ** 38), id='decimal16-invalid-precision'),
    pytest.param(_decimal_array_bytes(4, 10, 0), id='decimal4-invalid-scale-zero'),
    pytest.param(_decimal_array_bytes(8, 19, 0), id='decimal8-invalid-scale-zero'),
    pytest.param(_decimal_array_bytes(16, 255, 0), id='unsigned-invalid-scale'),
    pytest.param(bytes([3, 1, 0, 2, 32, 0]), id='truncated-decimal-body'),
])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_malformed_decimal_preserves_error(value):
    from pyspark.sql.types import VariantVal

    def do_it(spark, require_gpu_variant=False):
        # RDDScanExec is required only to inject bytes that a Parquet writer may validate.
        df = spark.createDataFrame(
            [(VariantVal(value, b'\x01\x00\x00'),)], 'v variant').selectExpr(
                "try_variant_get(v, '$[0]', 'decimal(9,0)') AS x")
        if require_gpu_variant:
            # Check expression selection before execution raises the expected malformed error.
            spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback.assertContains(
                df._jdf, 'GpuVariantGet')
        return df.collect()

    conf = {'spark.sql.adaptive.enabled': 'false',
            'spark.rapids.sql.incompatibleOps.enabled': 'true'}
    assert_spark_exception(lambda: with_cpu_session(do_it, conf=conf), 'MALFORMED_VARIANT')
    assert_spark_exception(
        lambda: with_gpu_session(lambda spark: do_it(spark, True), conf=conf), 'MALFORMED_VARIANT')


@incompat
@pytest.mark.parametrize('v1_enabled_list', ['parquet', ''], ids=['v1', 'v2'])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_parquet_variant_decimal_and_legacy_scalar_projection(spark_tmp_path, v1_enabled_list):
    # This is mixed-projection parity coverage, not proof that every expression avoids the
    # CPU bridge. The decimal-only cases above assert runtime GPU decoding separately.
    data_path = spark_tmp_path + '/VARIANT_DECIMAL_AND_SCALARS_PARQUET'

    def write(spark):
        spark.sql("""
          SELECT id, to_variant_object(named_struct(
            'd', CAST(value AS DECIMAL(9,3)), 'i', id, 'b', id = 0,
            'f', CAST(id + 0.25 AS FLOAT), 'g', CAST(id - 0.5 AS DOUBLE),
            's', CAST(id AS STRING))) AS v
          FROM VALUES (0, '1.255'), (1, '-9.995') AS source(id, value)
          UNION ALL SELECT 2, parse_json(
            '{"d":"12.345","i":"42","b":true,"f":1.25,"g":-2.5,"s":"mixed"}')
          UNION ALL SELECT 3, parse_json('{"d":null}')
          UNION ALL SELECT 4, parse_json('{}')
          UNION ALL SELECT 5, CAST(NULL AS VARIANT)
        """).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write)

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            'id', "try_variant_get(v, '$.d', 'decimal(9,2)') AS d",
            "try_variant_get(v, '$.i', 'tinyint') AS byte_value",
            "try_variant_get(v, '$.i', 'smallint') AS short_value",
            "try_variant_get(v, '$.i', 'int') AS int_value",
            "try_variant_get(v, '$.i', 'bigint') AS long_value",
            "try_variant_get(v, '$.b', 'boolean') AS b",
            "try_variant_get(v, '$.f', 'float') AS f",
            "try_variant_get(v, '$.g', 'double') AS g",
            "try_variant_get(v, '$.s', 'string') AS s").orderBy('id')

    conf = dict(_variant_parquet_conf)
    conf['spark.sql.sources.useV1SourceList'] = v1_enabled_list
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes='GpuProjectExec,GpuVariantGet', conf=conf, require_non_empty=True)


# try_variant_get to TIMESTAMP. A value stored as TIMESTAMP is decoded by cuDF, and a string is
# Spark's TRY cast of a string to a timestamp in the session time zone, which the plugin's GPU
# cast gives. Booleans, objects and arrays are null. The other stored types keep the CPU bridge:
# TIMESTAMP_NTZ and DATE, which Spark shifts by the session time zone, numbers, which Spark reads
# as seconds, and binaries. Strings whose year Python cannot hold, in any process time zone the
# tests run in, are left to the unit tests.
_timestamp_strings = [
    # ISO 8601 with Z, offsets and zone names.
    '2026-11-29T10:00:00Z', '2026-11-29T10:00:00.123Z', '2026-11-29T10:00:00.000Z',
    '2026-11-29t10:00:00z', '2026-11-29T10:00Z', '2026-11-29T10:00:00 Z', '2026-11-29T10:00:00ZZ',
    '2026-11-29T10:00:00+00:00', '2026-11-29T10:00:00-00:00', '2026-11-29T10:00:00+05:30',
    '2026-11-29T10:00:00-08:00', '2026-11-29T10:00:00+0530', '2026-11-29T10:00:00+05',
    '2026-11-29T10:00:00+14:00', '2026-11-29T10:00:00-18:00', '2026-11-29T10:00:00+19:00',
    '2026-11-29T10:00:00UTC', '2026-11-29T10:00:00 UTC', '2026-11-29T10:00:00GMT+01:00',
    '2026-11-29T10:00:00 America/New_York', '2026-11-29T10:00:00 Asia/Kolkata',
    '2026-11-29T10:00:00 Nowhere/City', '2026-11-29T10:00:00.5+01:00',
    # 0 to 9 fractional digits, and more.
    *['2026-11-29T10:00:00.' + '123456789'[:n] for n in range(10)],
    '2026-11-29T10:00:00.999999999Z', '2026-11-29T10:00:00.1234567890',
    # A space for T, and no zone.
    '2026-11-29 10:00:00', '2026-11-29 10:00:00.5', '2026-11-29 10:00', '2026-11-29 10',
    '2026-1-2 3:4:5', '2026-11-29  10:00:00', '2026-11-29T10:00:00',
    # Dates alone, and partial dates.
    '2026-11-29', '2026-11-29T', '2026-11-29 ', '2026-11', '2026', '2026-1-2', '+2026-11-29',
    '1582-10-10', '1900-01-01T00:00:00', '9999-12-30T23:59:59.999999Z', '02026-11-29',
    # Surrounding whitespace and control characters.
    ' 2026-11-29T10:00:00Z', '2026-11-29T10:00:00Z ', '  2026-11-29T10:00:00Z  ',
    '\t2026-11-29T10:00:00Z\n', '\r\n2026-11-29 10:00:00\r\n', '\u00a02026-11-29T10:00:00Z',
    '2026-11-29T10:00:00Z\u3000', '\x0b2026-11-29\x0c', '2026-11-29\x01', ' 2026-11-29 ',
    '2026-11-29 T10:00:00', '\x1f2026-11-29T10:00:00Z',
    # Invalid text.
    '', ' ', 'abc', 'null', '2026-13-01', '2026-02-30T00:00:00', '2026-02-29', '2024-02-29',
    '2026-11-29T25:00:00', '2026-11-29T24:00:00', '2026-11-29T10:60:00', '2026-12-31T23:59:60Z',
    '2026/11/29', '29-11-2026', '2026-11-29T10:00:00+25:00', '1e10', '2026-11-29X10:00:00',
    '2026-11-29T10:00:00.abc', '\uff12\uff10\uff12\uff16-11-29', '2026-11-29T10:00:00-',
    '--2026', '2026-11-29T10:00:00Z[UTC]',
    # DST gaps and overlaps in Los Angeles and, for the unit tests, Europe.
    '2026-03-08T02:30:00', '2026-11-01T01:30:00', '2026-03-29T02:30:00', '2026-10-25T02:30:00',
    # As JSON event producers commonly write them.
    '2026-11-29T10:00:00.000000Z', '2026-11-29T10:00:00.123456+00:00', '2025-01-01T00:00:00.000Z']

_timestamp_zones = [pytest.param('UTC', id='UTC'),
                    pytest.param('America/Los_Angeles', id='LA'),
                    pytest.param('Asia/Kolkata', id='Kolkata')]


def _timestamp_conf(tz, extra=None):
    conf = dict(_variant_parquet_conf)
    conf['spark.rapids.sql.metrics.level'] = 'DEBUG'
    conf['spark.sql.session.timeZone'] = tz
    conf.update(extra or {})
    return conf


def _sql_string(s):
    # A SQL expression for a Python string, with control characters through char().
    parts = []
    for c in s:
        if ord(c) < 32 or c in "'\\":
            parts.append(f'char({ord(c)})')
        elif parts and parts[-1].startswith("'"):
            parts[-1] = parts[-1][:-1] + c + "'"
        else:
            parts.append(f"'{c}'")
    if not parts:
        return "''"
    return parts[0] if len(parts) == 1 else 'concat(' + ', '.join(parts) + ')'


def _write_timestamp_variant_parquet(spark, path, sources, partitions=1):
    # One row {"x": expr} per (src, expr) pair, then a Variant null, a missing path and a SQL null.
    selects = [f"SELECT {i} AS id, '{src}' AS src, to_variant_object(named_struct('x', {expr})) "
               f"AS v" for i, (src, expr) in enumerate(sources)]
    n = len(sources)
    selects += [f"SELECT {n} AS id, 'variant_null' AS src, parse_json('{{\"x\":null}}') AS v",
                f"SELECT {n + 1} AS id, 'missing' AS src, parse_json('{{\"y\":1}}') AS v",
                f"SELECT {n + 2} AS id, 'sql_null' AS src, CAST(NULL AS VARIANT) AS v"]
    spark.sql(' UNION ALL '.join(selects)).repartition(partitions) \
        .write.mode('overwrite').parquet(path)


def _timestamp_null_sources():
    return [('boolean', 'true'), ('boolean', 'false'), ('object', "named_struct('a', 1)"),
            ('array', 'array(1, 2)')]


@incompat
@pytest.mark.parametrize('tz', _timestamp_zones)
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_timestamp_strings_on_gpu(spark_tmp_path, tz):
    # Every format, with nulls, a Variant null, a missing path and a SQL-null row, on the GPU.
    data_path = spark_tmp_path + '/VARIANT_TIMESTAMP_STRINGS_PARQUET'
    sources = [('string', _sql_string(s)) for s in _timestamp_strings] + _timestamp_null_sources()
    _with_cpu_variant_session(
        lambda spark: _write_timestamp_variant_parquet(spark, data_path, sources, partitions=2))

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            'id', 'src', "try_variant_get(v, '$.x', 'timestamp') AS x_ts").orderBy('id')

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes='GpuProjectExec,GpuVariantGet', conf=_timestamp_conf(tz),
        require_non_empty=True,
        gpu_plan_assertion=lambda cpu, gpu: _assert_variant_bridge(gpu, False))


@incompat
@pytest.mark.parametrize('tz', _timestamp_zones)
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_timestamp_mixed_stored_types_on_gpu(spark_tmp_path, tz):
    # One path holds stored timestamps, strings, booleans, objects, arrays and Variant nulls,
    # mixed in every batch, read with other targets of the same and other paths.
    data_path = spark_tmp_path + '/VARIANT_TIMESTAMP_MIXED_PARQUET'

    def write(spark):
        spark.sql("""
          SELECT id, to_variant_object(named_struct(
            't', CASE id % 9
                   WHEN 0 THEN CAST(TIMESTAMP'2026-11-29 10:00:00' + make_interval(0, 0, 0, 0, 0,
                                    0, id * 37.123457) AS VARIANT)
                   WHEN 1 THEN CAST(TIMESTAMP'1969-12-31 23:59:59.999999' AS VARIANT)
                   WHEN 2 THEN CAST(date_format(TIMESTAMP'2026-01-01 00:00:00' +
                                    make_interval(0, 0, 0, CAST(id AS INT), 0, 0, id * 1.5),
                                    "yyyy-MM-dd'T'HH:mm:ss.SSSSSS'Z'") AS VARIANT)
                   WHEN 3 THEN CAST(CAST(DATE'2026-01-01' + CAST(id AS INT) AS STRING) AS VARIANT)
                   WHEN 4 THEN CAST(concat(' 2026-03-08 0', id % 10, ':30:00 ') AS VARIANT)
                   WHEN 5 THEN CAST(IF(id % 2 = 0, 'not a time', '') AS VARIANT)
                   WHEN 6 THEN CAST(id % 4 = 0 AS VARIANT)
                   WHEN 7 THEN IF(id % 2 = 0, to_variant_object(named_struct('z', id)),
                                  CAST(array(id) AS VARIANT))
                   ELSE parse_json('null') END,
            'n', id,
            's', CAST(id + 1000 AS STRING)))
            AS v
          FROM range(3000)
          UNION ALL SELECT 3000, CAST(NULL AS VARIANT)
          UNION ALL SELECT 3001, parse_json('{}')
        """).repartition(3).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write)

    def do_it(spark):
        exprs = ['id',
                 "try_variant_get(v, '$.t', 'timestamp') AS t_ts",
                 "try_variant_get(v, '$.n', 'bigint') AS n_bigint",
                 "try_variant_get(v, '$.s', 'string') AS s_string",
                 "try_variant_get(v, '$.s', 'timestamp') AS s_ts",
                 "try_variant_get(v, '$.missing', 'timestamp') AS m_ts"]
        if tz == 'UTC':
            exprs.append("date_trunc('HOUR', try_variant_get(v, '$.t', 'timestamp')) AS t_hour")
        return spark.read.parquet(data_path).selectExpr(*exprs).orderBy('id')

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes='GpuProjectExec,GpuVariantGet', conf=_timestamp_conf(tz),
        require_non_empty=True,
        gpu_plan_assertion=lambda cpu, gpu: _assert_variant_bridge(gpu, False))


# Stored types read as TIMESTAMP that keep the CPU bridge: (SQL expression, session time zone,
# extra conf).
_timestamp_bridge_params = [
    # cuDF decodes a TIMESTAMP_NTZ value as a timestamp, but Spark shifts it by the session time
    # zone, so it needs the CPU in every zone.
    pytest.param("TIMESTAMP_NTZ'2024-01-02 03:04:05'", 'UTC', {}, id='timestamp_ntz-UTC'),
    pytest.param("TIMESTAMP_NTZ'2024-01-02 03:04:05'", 'America/Los_Angeles', {},
                 id='timestamp_ntz-LA'),
    pytest.param("DATE'2024-01-02'", 'Asia/Kolkata', {}, id='date'),
    # Spark reads numbers as seconds since the epoch.
    pytest.param('CAST(1700000000 AS BIGINT)', 'UTC', {}, id='bigint'),
    pytest.param('CAST(1.7E9 AS DOUBLE)', 'UTC', {}, id='double'),
    pytest.param("CAST('1700000000.5' AS DECIMAL(12, 1))", 'UTC', {}, id='decimal'),
    pytest.param("CAST('ab' AS BINARY)", 'UTC', {}, id='binary'),
    # The GPU parser rejects a session time zone that is a fixed offset of a part of an hour.
    pytest.param("'2026-11-29T10:00:00'", '+05:30', {}, id='string-fixed-offset-zone'),
    # The plugin's string to timestamp cast is disabled.
    pytest.param("'2026-11-29T10:00:00'", 'UTC',
                 {'spark.rapids.sql.castStringToTimestamp.enabled': 'false'},
                 id='string-cast-disabled'),
]


@incompat
@pytest.mark.parametrize('expr,tz,extra_conf', _timestamp_bridge_params)
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_timestamp_uses_cpu_bridge(spark_tmp_path, expr, tz, extra_conf):
    data_path = spark_tmp_path + '/VARIANT_TIMESTAMP_BRIDGE_PARQUET'
    sources = [('timestamp', "TIMESTAMP'2024-01-02 03:04:05'"), ('pair', expr),
               ('string', "'2026-11-29T10:00:00Z'"), ('boolean', 'true')]
    _with_cpu_variant_session(
        lambda spark: _write_timestamp_variant_parquet(spark, data_path, sources))

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            'id', "try_variant_get(v, '$.x', 'timestamp') AS x").orderBy('id')

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes='GpuProjectExec,GpuVariantGet', conf=_timestamp_conf(tz, extra_conf),
        require_non_empty=True,
        gpu_plan_assertion=lambda cpu, gpu: _assert_variant_bridge(gpu, True))


@incompat
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_timestamp_stored_only_in_fixed_offset_zone(spark_tmp_path):
    # Values stored as TIMESTAMP need no string parse, so they stay on the GPU in a session time
    # zone the GPU parser rejects.
    data_path = spark_tmp_path + '/VARIANT_TIMESTAMP_STORED_PARQUET'
    sources = [('timestamp', "TIMESTAMP'2024-01-02 03:04:05'"),
               ('timestamp', "TIMESTAMP'1900-01-01 00:00:00.000001'"), ('boolean', 'false'),
               ('object', "named_struct('a', 1)")]
    _with_cpu_variant_session(
        lambda spark: _write_timestamp_variant_parquet(spark, data_path, sources))

    def do_it(spark):
        return spark.read.parquet(data_path).selectExpr(
            'id', "try_variant_get(v, '$.x', 'timestamp') AS x").orderBy('id')

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes='GpuProjectExec,GpuVariantGet', conf=_timestamp_conf('+05:30'),
        require_non_empty=True,
        gpu_plan_assertion=lambda cpu, gpu: _assert_variant_bridge(gpu, False))


@incompat
@allow_non_gpu('RDDScanExec')
@validate_execs_in_gpu_plan('GpuProjectExec')
@pytest.mark.parametrize('value', [
    # [timestamp in nanoseconds] and [TIME], which Spark 4.0 to 4.2 do not recognize.
    pytest.param(b'\x03\x01\x00\x09\x48' + b'\x00' * 8, id='timestamp-nanos'),
    pytest.param(b'\x03\x01\x00\x09\x44' + b'\x00' * 8, id='time'),
    # [timestamp] and [timestamp_ntz] with part of the payload cut off.
    pytest.param(b'\x03\x01\x00\x04\x30\x00\x00\x00', id='truncated-timestamp'),
    pytest.param(b'\x03\x01\x00\x04\x34\x00\x00\x00', id='truncated-timestamp_ntz'),
])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_timestamp_errors_preserved(value):
    from pyspark.sql.types import VariantVal

    def do_it(spark, require_gpu_variant=False):
        # A string first, so that the batch also has a row the GPU converts.
        rows = [(VariantVal(b'\x03\x01\x00\x0b\x29' + b'2026-11-29', b'\x01\x00\x00'),),
                (VariantVal(value, b'\x01\x00\x00'),)]
        df = spark.createDataFrame(rows, 'v variant').selectExpr(
            "try_variant_get(v, '$[0]', 'timestamp') AS x")
        if require_gpu_variant:
            # Check expression selection before execution raises the expected error.
            spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback.assertContains(
                df._jdf, 'GpuVariantGet')
        return df.collect()

    conf = {'spark.sql.adaptive.enabled': 'false',
            'spark.rapids.sql.incompatibleOps.enabled': 'true'}
    error = 'UNKNOWN_PRIMITIVE_TYPE_IN_VARIANT' if value[4] in (0x48, 0x44) \
        else 'MALFORMED_VARIANT'
    assert_spark_exception(lambda: with_cpu_session(do_it, conf=conf), error)
    assert_spark_exception(
        lambda: with_gpu_session(lambda spark: do_it(spark, True), conf=conf), error)


# A CloudEvents-style JSON event: BIGINT, BOOLEAN, STRING and five timestamp fields under $.data,
# a string array, and top-level strings with a timestamp string.
def _json_event(i):
    def ts(day, second):
        return '2026-%02d-%02dT%02d:%02d:%02d.%03dZ' % (
            1 + day % 12, 1 + day % 28, second % 24, second % 60, (second * 7) % 60, second % 1000)
    data = {
        'itemId': 'item-%06d' % i, 'tags': ['tag-%d' % (i % 7), 'tag-%d' % (i % 5)],
        'count1': 100 + i, 'createdAt': ts(i, i * 13), 'flag': i % 3 == 0,
        'kind': 'kind-%d' % (i % 4), 'count2': i * 3, 'count3': i % 17,
        'state': ['A', 'B', 'C'][i % 3],
        'orderId': 'order-%08d' % i, 'time1': ts(i + 30, i),
        'time2': ts(i + 31, i + 1), 'time3': ts(i + 1, i + 2),
        'time4': ts(i, i + 3), 'group': 'group-%d' % (i % 3)}
    if i % 11 == 0:
        data['createdAt'] = '2026-11-29 10:00:00'
    if i % 13 == 0:
        data['time1'] = None
    if i % 17 == 0:
        del data['time2']
    return json.dumps({
        'data': data, 'datacontenttype': 'application/json', 'id': 'evt-%08d' % i,
        'source': 'urn:example', 'specversion': '1.0', 'subject': 'order-%08d' % i,
        'time': ts(i, i * 29), 'type': 'example.updated'})


@incompat
@pytest.mark.parametrize('tz', [pytest.param('UTC', id='UTC'),
                                pytest.param('America/Los_Angeles', id='LA')])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_try_get_json_event_on_gpu(spark_tmp_path, tz):
    data_path = spark_tmp_path + '/VARIANT_JSON_EVENT_PARQUET'

    def write(spark):
        rows = [(i, _json_event(i)) for i in range(500)]
        spark.createDataFrame(rows, 'id long, json string') \
            .selectExpr('id', 'parse_json(json) AS v').repartition(2) \
            .write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write)
    typed = {'count1': 'bigint', 'count2': 'bigint', 'count3': 'bigint', 'flag': 'boolean',
             'createdAt': 'timestamp', 'time1': 'timestamp', 'time2': 'timestamp',
             'time3': 'timestamp', 'time4': 'timestamp', 'itemId': 'string', 'kind': 'string',
             'state': 'string', 'orderId': 'string', 'group': 'string'}

    def do_it(spark):
        exprs = ['id'] + [f"try_variant_get(v, '$.data.{k}', '{t}') AS {k}"
                          for k, t in typed.items()]
        exprs += [f"try_variant_get(v, '$.{k}', 'string') AS top_{k}"
                  for k in ['datacontenttype', 'id', 'source', 'specversion', 'subject', 'type']]
        exprs.append("try_variant_get(v, '$.time', 'timestamp') AS time")
        if tz == 'UTC':
            exprs.append("date_trunc('HOUR', try_variant_get(v, '$.time', 'timestamp')) AS hour")
        return spark.read.parquet(data_path).selectExpr(*exprs).orderBy('id')

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes='GpuProjectExec,GpuVariantGet', conf=_timestamp_conf(tz),
        require_non_empty=True,
        gpu_plan_assertion=lambda cpu, gpu: _assert_variant_bridge(gpu, False))


@ignore_order(local=True)
# Only the queries that call try_variant_get need incompatible operations.
@pytest.mark.parametrize('query', [pytest.param('predicate', marks=incompat),
                                   pytest.param('is_not_null', marks=incompat),
                                   'is_null', 'project', 'nested'])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_null_checks_run_on_gpu(spark_tmp_path, query):
    # A comparison on a Variant field makes Spark add isnotnull(v) to the filter. IS NULL and
    # IS NOT NULL check only the row's own validity, so they run on the GPU rather than through
    # the CPU bridge, which this test does not allow. An encoded Variant null is not a SQL null.
    data_path = spark_tmp_path + '/VARIANT_NULL_CHECK_PARQUET'

    def write(spark):
        spark.sql("""
          SELECT id, v,
                 IF(id % 5 = 0, NULL, named_struct('v', v)) AS s,
                 CASE WHEN id % 7 = 0 THEN NULL
                      WHEN id % 7 = 1 THEN CAST(array() AS ARRAY<VARIANT>)
                      ELSE array(v, parse_json('null')) END AS a,
                 CASE WHEN id % 11 = 0 THEN NULL
                      WHEN id % 11 = 1 THEN CAST(map() AS MAP<STRING, VARIANT>)
                      ELSE map('k', v, 'j', parse_json('null')) END AS m
          FROM (SELECT id, CASE WHEN id % 4 = 0 THEN CAST(NULL AS VARIANT)
                                WHEN id % 4 = 1 THEN parse_json('null')
                                WHEN id % 3 = 0 THEN parse_json('{"b": 1}')
                                ELSE parse_json(format_string('{"a": %d}', id)) END AS v
                FROM range(200))
        """).repartition(2).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write)

    def do_it(spark):
        df = spark.read.parquet(data_path)
        if query == 'predicate':
            return df.filter("try_variant_get(v, '$.a', 'int') > 50").selectExpr(
                'id', "try_variant_get(v, '$.a', 'int') AS a")
        if query == 'is_not_null':
            return df.filter('v IS NOT NULL').selectExpr(
                'id', "try_variant_get(v, '$.a', 'int') AS a")
        if query == 'is_null':
            return df.filter('v IS NULL').selectExpr('id')
        if query == 'project':
            return df.selectExpr('id', 'v IS NULL AS n', 'v IS NOT NULL AS nn')
        # An empty array or map is not null, but reading from it gives null, as reading from a null
        # container does. s.v, get(a, 0) and m['k'] are also null where v is. get(a, 1) and m['j']
        # hold an encoded Variant null. get() is a[i] without the ANSI error for a missing index.
        values = ['s', 's.v', 'a', 'get(a, 0)', 'get(a, 1)', 'm', "m['k']", "m['j']",
                  "m['missing']"]
        return df.selectExpr('id', *[f'{v} IS NULL' for v in values],
                             *[f'{v} IS NOT NULL' for v in values])

    exist = {'predicate': 'GpuFilterExec,GpuIsNotNull',
             'is_not_null': 'GpuFilterExec,GpuIsNotNull',
             'is_null': 'GpuFilterExec,GpuIsNull'}.get(
                 query, 'GpuProjectExec,GpuIsNull,GpuIsNotNull')
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes=exist, conf=_variant_parquet_conf, require_non_empty=True)


@ignore_order(local=True)
@pytest.mark.parametrize('query', ['is_null', 'is_not_null', 'project'])
@pytest.mark.parametrize('data', ['no_rows', 'all_null', 'no_nulls'])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_null_checks_on_boundary_inputs(spark_tmp_path, data, query):
    # The scan of a file without rows gives no batch, so GpuVariantGetSuite checks 0-row columns.
    data_path = spark_tmp_path + '/VARIANT_NULL_CHECK_BOUNDARY_PARQUET'
    rows, value = {
        'no_rows': (0, "parse_json('1')"),
        'all_null': (50, 'CAST(NULL AS VARIANT)'),
        # An encoded Variant null is not a SQL null.
        'no_nulls': (50, "IF(id % 2 = 0, parse_json('null'), parse_json('1'))")}[data]
    _with_cpu_variant_session(lambda spark: spark.range(rows).selectExpr(
        'id', f'{value} AS v').write.mode('overwrite').parquet(data_path))

    def do_it(spark):
        df = spark.read.parquet(data_path)
        if query == 'is_null':
            return df.filter('v IS NULL').selectExpr('id')
        if query == 'is_not_null':
            return df.filter('v IS NOT NULL').selectExpr('id')
        return df.selectExpr('id', 'v IS NULL AS n', 'v IS NOT NULL AS nn')

    exist, returns_rows = {
        'is_null': ('GpuFilterExec,GpuIsNull', data == 'all_null'),
        'is_not_null': ('GpuFilterExec,GpuIsNotNull', data == 'no_nulls'),
        'project': ('GpuProjectExec,GpuIsNull,GpuIsNotNull', data != 'no_rows')}[query]
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes=exist, conf=_variant_parquet_conf, require_non_empty=returns_rows)


@ignore_order(local=True)
@allow_non_gpu('BroadcastHashJoinExec', 'BroadcastExchangeExec', 'ColumnarToRowExec')
# Databricks broadcasts from the executors, with a shuffle exchange instead of a broadcast exchange.
@allow_non_gpu_conditional(is_databricks_runtime(), 'ShuffleExchangeExec')
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_null_checks_on_outer_join_nulls(spark_tmp_path):
    # Joins do not support Variant on the GPU, so the join runs on the CPU. The null checks above
    # it run on the GPU and see both stored nulls and nulls that the join adds. An encoded Variant
    # null must still not be a SQL null after the join's rows are converted to columns.
    data_path = spark_tmp_path + '/VARIANT_NULL_CHECK_JOIN_PARQUET'

    def write(spark):
        spark.sql("""
          SELECT id, CASE WHEN id % 4 = 0 THEN CAST(NULL AS VARIANT)
                          WHEN id % 4 = 1 THEN parse_json('null')
                          ELSE parse_json(format_string('{"a": %d}', id)) END AS v
          FROM range(100)
        """).write.mode('overwrite').parquet(data_path)

    _with_cpu_variant_session(write)

    def do_it(spark):
        df = spark.read.parquet(data_path)
        left = df.selectExpr('id AS lid')
        right = df.filter('id % 3 = 0').selectExpr('id AS rid', 'v')
        return left.join(right, left.lid == right.rid, 'left').selectExpr(
            'lid', 'rid', 'v IS NULL AS n', 'v IS NOT NULL AS nn')

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, exist_classes='GpuRowToColumnarExec,GpuProjectExec,GpuIsNull,GpuIsNotNull',
        conf=_variant_parquet_conf, require_non_empty=True)


# try_variant_get expressions over the same Variant column are combined into one extraction when a
# projection is bound. That happens after the plan is captured, so these tests compare the results
# with combining on and off with the CPU; the unit tests check what is combined.
_combined_params = [pytest.param('true', id='combined'), pytest.param('false', id='separate')]


def _combined_conf(combined, extra=None):
    conf = dict(_variant_parquet_conf)
    conf['spark.cudf.sql.expression.combined.GpuVariantGet'] = combined
    conf.update(extra or {})
    return conf


def _write_multi_field_variant_parquet(spark, path):
    spark.sql("""
      SELECT id, parse_json(json) AS v
      FROM VALUES
        (0, '{"a":{"b":1,"c":"x","d":{"e":2.5}},"k1":1,"k2":"two","k3":3.5,"k4":true,' ||
            '"k5":12.345,"arr":[1,{"q":"r"}],"h":7}'),
        (1, '{"a":{"b":-7,"c":"été","d":{"e":null}},"k1":300,"k2":"","k3":-2.25,"k4":false,' ||
            '"k5":-1.5,"arr":[],"h":"oops"}'),
        (2, '{"a":null,"k1":null,"k2":null,"h":null}'),
        (3, '{}'),
        (4, 'null'),
        (5, NULL),
        (6, '{"a":{"b":"9","c":7},"k1":"42","k2":2,"k3":"1.5","k4":"true",' ||
            '"k5":"3.14159","arr":"no","h":12}'),
        (7, '{"a":[1,2],"k1":2147483648,"k5":1e40,"arr":[[1]]}')
      AS source(id, json)
    """).write.mode('overwrite').parquet(path)


# Without this, Spark adds isnotnull(v) to filters. These tests are not about that check.
_no_inferred_null_checks = {'spark.sql.constraintPropagation.enabled': 'false'}


# Paths that share a prefix, one path read as several types, an array path and a missing path.
_multi_fields = [
    "try_variant_get(v, '$.a.b', 'int') AS ab",
    "try_variant_get(v, '$.a.c', 'string') AS ac",
    "try_variant_get(v, '$.a.d.e', 'double') AS ade",
    "try_variant_get(v, '$.k1', 'bigint') AS k1",
    "try_variant_get(v, '$.k1', 'tinyint') AS k1_byte",
    "try_variant_get(v, '$.k1', 'string') AS k1_string",
    "try_variant_get(v, '$.k1', 'int') + 1 AS k1_plus_one",
    "try_variant_get(v, '$.k2', 'string') AS k2",
    "try_variant_get(v, '$.k3', 'double') AS k3",
    "try_variant_get(v, '$.k4', 'boolean') AS k4",
    "try_variant_get(v, '$.k5', 'decimal(10,2)') AS k5",
    "try_variant_get(v, '$.h', 'int') AS h",
    "try_variant_get(v, '$.arr[1].q', 'string') AS arr_q",
    "try_variant_get(v, '$.missing', 'int') AS missing"]


@incompat
@pytest.mark.parametrize('combined,extra_bytes', [
    pytest.param('true', None, id='one-call'), pytest.param('true', '0', id='call-per-path'),
    pytest.param('false', None, id='separate')])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_combined_fields(spark_tmp_path, combined, extra_bytes):
    data_path = spark_tmp_path + '/VARIANT_COMBINED_FIELDS_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_multi_field_variant_parquet(spark, data_path))

    extra = {'spark.cudf.sql.variant.multiField.maxExtraBytesPerCall': extra_bytes} \
        if extra_bytes else {}
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.read.parquet(data_path).selectExpr('id', *_multi_fields).orderBy('id'),
        exist_classes='GpuProjectExec,GpuVariantGet', conf=_combined_conf(combined, extra),
        require_non_empty=True)


@incompat
@pytest.mark.parametrize('combined', _combined_params)
@pytest.mark.parametrize('decimal_path,uses_bridge', [
    pytest.param('$.p.x', False, id='all-on-gpu'), pytest.param('$.q', True, id='one-on-cpu')])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_combined_fields_use_cpu_bridge_only_when_needed(
        spark_tmp_path, combined, decimal_path, uses_bridge):
    # Every row decodes for $.p.x and $.p.y. $.q is a string, which needs the bridge as a decimal.
    data_path = spark_tmp_path + '/VARIANT_COMBINED_BRIDGE_PARQUET'
    _with_cpu_variant_session(lambda spark: spark.sql("""
      SELECT id, parse_json(json) AS v FROM VALUES
        (0, '{"p":{"x":9.995,"y":1.25},"q":"1.5"}'),
        (1, '{"p":{"x":-9.995,"y":-1.25},"q":"b"}'),
        (2, NULL)
      AS source(id, json)""").write.mode('overwrite').parquet(data_path))

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            'id', f"try_variant_get(v, '{decimal_path}', 'decimal(9,2)') AS d",
            "try_variant_get(v, '$.p.y', 'decimal(9,6)') AS y",
            "try_variant_get(v, '$.q', 'string') AS q").orderBy('id'),
        exist_classes='GpuProjectExec,GpuVariantGet',
        conf=_combined_conf(combined, {'spark.rapids.sql.metrics.level': 'DEBUG'}),
        require_non_empty=True,
        gpu_plan_assertion=lambda cpu, gpu: _assert_variant_bridge(gpu, uses_bridge))


@incompat
@pytest.mark.parametrize('combined', _combined_params)
@pytest.mark.parametrize('tz,cast_strings,uses_bridge', [
    pytest.param('America/Los_Angeles', 'true', False, id='LA'),
    pytest.param('America/Los_Angeles', 'false', True, id='LA-cast-disabled'),
    # The GPU does not parse strings in a zone whose offset is not a whole hour.
    pytest.param('+05:30', 'true', True, id='unsupported-zone')])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_combined_timestamp_fields(
        spark_tmp_path, combined, tz, cast_strings, uses_bridge):
    data_path = spark_tmp_path + '/VARIANT_COMBINED_TIMESTAMP_PARQUET'
    _with_cpu_variant_session(lambda spark: spark.sql("""
      SELECT id, to_variant_object(named_struct('s', s, 'z', z, 't', t)) AS v FROM VALUES
        (0, '2026-11-29 10:00:00', '2026-11-29T10:00:00Z', TIMESTAMP'2024-01-02 03:04:05'),
        (1, '2026-03-08T02:30:00', '2026-11-29T10:00:00+05:30', TIMESTAMP'1969-12-31 23:59:59'),
        (2, 'abc', '2026', NULL)
      AS source(id, s, z, t) UNION ALL SELECT 3, CAST(NULL AS VARIANT)
      """).write.mode('overwrite').parquet(data_path))

    conf = _combined_conf(combined, {
        'spark.rapids.sql.metrics.level': 'DEBUG',
        'spark.sql.session.timeZone': tz,
        'spark.rapids.sql.castStringToTimestamp.enabled': cast_strings})
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            'id', "try_variant_get(v, '$.s', 'timestamp') AS s",
            "try_variant_get(v, '$.z', 'timestamp') AS z",
            "try_variant_get(v, '$.t', 'timestamp') AS t",
            "try_variant_get(v, '$.s', 'string') AS s_string").orderBy('id'),
        exist_classes='GpuProjectExec,GpuVariantGet', conf=conf, require_non_empty=True,
        gpu_plan_assertion=lambda cpu, gpu: _assert_variant_bridge(gpu, uses_bridge))


@incompat
@pytest.mark.parametrize('combined', _combined_params)
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_combined_conditionals(spark_tmp_path, combined):
    data_path = spark_tmp_path + '/VARIANT_COMBINED_CONDITIONALS_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_multi_field_variant_parquet(spark, data_path))

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            'id',
            "CASE WHEN try_variant_get(v, '$.k4', 'boolean') "
            "THEN try_variant_get(v, '$.k1', 'int') "
            "ELSE try_variant_get(v, '$.a.b', 'int') END AS case_value",
            "IF(try_variant_get(v, '$.k1', 'int') > 10, try_variant_get(v, '$.k2', 'string'), "
            "try_variant_get(v, '$.a.c', 'string')) AS if_value",
            "COALESCE(try_variant_get(v, '$.a.b', 'int'), try_variant_get(v, '$.k1', 'int'), "
            "try_variant_get(v, '$.h', 'int')) AS coalesce_value",
            "try_variant_get(v, '$.k3', 'double') AS k3").orderBy('id'),
        exist_classes='GpuProjectExec,GpuVariantGet', conf=_combined_conf(combined),
        require_non_empty=True)


@incompat
@pytest.mark.parametrize('combined', _combined_params)
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_combined_filter(spark_tmp_path, combined):
    data_path = spark_tmp_path + '/VARIANT_COMBINED_FILTER_PARQUET'
    _with_cpu_variant_session(lambda spark: _write_multi_field_variant_parquet(spark, data_path))

    # The filter itself reads two fields.
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.read.parquet(data_path)
            .filter("try_variant_get(v, '$.k1', 'bigint') + "
                    "try_variant_get(v, '$.h', 'bigint') > 5")
            .selectExpr('id', "try_variant_get(v, '$.k1', 'int') AS k1",
                        "try_variant_get(v, '$.a.c', 'string') AS ac").orderBy('id'),
        exist_classes='GpuFilterExec,GpuProjectExec,GpuVariantGet',
        conf=_combined_conf(combined, _no_inferred_null_checks), require_non_empty=True)


@incompat
@allow_non_gpu('RDDScanExec')
@pytest.mark.parametrize('combined', _combined_params)
@pytest.mark.parametrize('value,metadata,error', [
    pytest.param(b'', b'\x01\x00\x00', 'MALFORMED_VARIANT', id='empty-value'),
    pytest.param(b'\x03\x01\x00\x02\x0c\x01', b'\x02\x00\x00', 'MALFORMED_VARIANT',
                 id='bad-metadata-version'),
    pytest.param(b'\x44' + b'\x00' * 8, b'\x01\x00\x00', 'UNKNOWN_PRIMITIVE_TYPE_IN_VARIANT',
                 id='unknown-primitive-17')])
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_combined_malformed_input_preserves_error(combined, value, metadata, error):
    from pyspark.sql.types import VariantVal

    def do_it(spark, require_gpu=False):
        # A valid row first, in the same partition and so in the same batch.
        rows = [(VariantVal(b'\x03\x01\x00\x02\x0c\x01', b'\x01\x00\x00'),),
                (VariantVal(value, metadata),)]
        df = spark.createDataFrame(
            spark.sparkContext.parallelize(rows, 1), 'v variant').selectExpr(
                "try_variant_get(v, '$[0]', 'bigint') AS x",
                "try_variant_get(v, '$[0].a', 'string') AS y",
                "try_variant_get(v, '$[1]', 'int') AS z")
        if require_gpu:
            spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback.assertContains(
                df._jdf, 'GpuVariantGet')
        return df.collect()

    conf = _combined_conf(combined, {'spark.sql.adaptive.enabled': 'false',
                                     'spark.rapids.sql.incompatibleOps.enabled': 'true'})
    assert_spark_exception(lambda: with_cpu_session(do_it, conf=conf), error)
    assert_spark_exception(
        lambda: with_gpu_session(lambda spark: do_it(spark, require_gpu=True), conf=conf), error)


_guarded_malformed_conditions = [
    pytest.param("{a} > 0 AND {x} IS NULL", id='and'),
    pytest.param("{a} <= 0 OR {x} IS NULL", id='or'),
    pytest.param("{a} > 0 AND {x} IS NULL AND {y} IS NULL", id='and-chain'),
    pytest.param("{a} <= 0 OR {x} IS NOT NULL OR {y} IS NULL", id='or-chain'),
    pytest.param("{a} > 0 AND ({x} IS NOT NULL OR {y} IS NULL)", id='or-in-and'),
    pytest.param("{a} <= 0 OR ({x} IS NULL AND {y} IS NULL)", id='and-in-or')]


@incompat
@allow_non_gpu('RDDScanExec')
@ignore_order(local=True)
@pytest.mark.parametrize('combined', _combined_params)
@pytest.mark.parametrize('condition', _guarded_malformed_conditions)
@pytest.mark.skipif(is_before_spark_400(), reason='VariantType is available in Spark 4.0+')
def test_variant_combined_keeps_and_or_operands_lazy(combined, condition):
    from pyspark.sql.types import VariantVal

    # Keys "a" and "b". $.b is an empty object, or a primitive with type ID 17, which Spark rejects
    # when a path steps into it.
    metadata = b'\x01\x02\x00\x01\x02ab'

    def row(a, b):
        offsets = bytes([0, 2, 2 + len(b)])
        return VariantVal(b'\x02\x02\x00\x01' + offsets + bytes([12, a & 0xff]) + b, metadata)

    unknown_primitive = b'\x44' + b'\x00' * 8
    rows = [(0, row(5, b'\x02\x00\x00')), (1, row(-1, unknown_primitive)),
            (2, row(0, unknown_primitive))]
    # Spark evaluates the later operands only for row 0. Each expression in them appears once,
    # because Spark evaluates one that is repeated for every row.
    a = "try_variant_get(v, '$.a', 'int')"
    condition = condition.format(a=a, x="try_variant_get(v, '$.b.x', 'int')",
                                 y="try_variant_get(v, '$.b.y', 'string')")

    def table(spark):
        return spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), 'id int, v variant')

    conf = _combined_conf(combined, {'spark.sql.adaptive.enabled': 'false'})
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: table(spark).selectExpr(
            'id', f'{condition} AS c', f'{a} AS a', "try_variant_get(v, '$.a', 'string') AS s"),
        exist_classes='GpuProjectExec,GpuVariantGet', conf=conf, require_non_empty=True)
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: table(spark).filter(condition).selectExpr('id'),
        exist_classes='GpuFilterExec,GpuVariantGet',
        conf={**conf, **_no_inferred_null_checks}, require_non_empty=True)
