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

import pytest
import pyspark.sql.functions as f

from asserts import (assert_gpu_and_cpu_are_equal_collect, assert_gpu_and_cpu_error,
                     assert_gpu_fallback_collect)
from marks import allow_non_gpu, incompat
from spark_session import is_spark_430_or_later, with_cpu_session, with_gpu_session


pytestmark = pytest.mark.skipif(
    not is_spark_430_or_later(), reason="Spark 4.3 upstream semantic regressions")


@incompat
@pytest.mark.parametrize('matching,replacement', [('ab', '\x00'), ('ab', '\x00Z'), ('aab', '\x00XY')])
def test_translate_preserves_nul_replacement(matching, replacement):
    # SPARK-57747: deletion and a literal U+0000 replacement are distinct.
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(
            [('abcaba',), ('',), (None,)], 's string').select(
                f.translate('s', matching, replacement)))


@pytest.mark.parametrize('start', [2, -2, -(2**31), 2**31 - 1])
def test_slice_large_length(start):
    # SPARK-57665: adding a large length to the start must not overflow to an empty slice.
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(
            [([1, 2, 3, 4],), ([],), (None,)], 'a array<int>').select(
                f.slice('a', start, 2**31 - 1)))


@pytest.mark.parametrize('delimiter', ['.', 'xx', '', None])
@pytest.mark.parametrize('input_expression', ['s', 'concat(s, s)'])
def test_substring_index_minimum_count(delimiter, input_expression):
    # SPARK-58443: negating Integer.MIN_VALUE must not wrap around.
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(
            [('a.b.c',), ('axxbxxc',), ('',), (None,)], 's string').select(
                f.substring_index(f.expr(input_expression), delimiter, -(2**31))))


@pytest.mark.parametrize('index_expression', ['-2147483648', 'i'])
def test_element_at_minimum_index_ansi_error(index_expression):
    # SPARK-57335 / cudf-spark#16965: abs(INT_MIN) must not hide an invalid index.
    assert_gpu_and_cpu_error(
        lambda spark: spark.createDataFrame(
            [([1, 2], -(2**31))], 'a array<int>, i int').selectExpr(
                f'element_at(a, {index_expression})').collect(),
        conf={'spark.sql.ansi.enabled': 'true'},
        error_message='INVALID_ARRAY_INDEX_IN_ELEMENT_AT')


@pytest.mark.parametrize('index_expression', ['-2147483648', 'i'])
def test_element_at_minimum_index_non_ansi(index_expression):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(
            [([1, 2], -(2**31)), ([], -(2**31)), (None, -(2**31))],
            'a array<int>, i int').selectExpr(f'element_at(a, {index_expression})'),
        conf={'spark.sql.ansi.enabled': 'false'})


def test_element_at_minimum_index_preserves_nulls():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(
            [(None, -(2**31)), ([1, 2], None)], 'a array<int>, i int').selectExpr(
                'element_at(a, i)'),
        conf={'spark.sql.ansi.enabled': 'true'})


@pytest.mark.parametrize('aqe_enabled', ['true', 'false'])
@pytest.mark.parametrize('child_expr,ansi,legacy_null_in_empty', [
    ('1L DIV l.id', 'true', None),
    ('(1L DIV l.id) + (1L DIV l.id)', 'true', None),
    ('1L DIV l.id', 'false', 'false'),
    ('(1L DIV l.id) + (1L DIV l.id)', 'false', 'false'),
    ('CASE WHEN l.id = 0 THEN CAST(NULL AS BIGINT) ELSE 1L END', 'true', None),
    ('CASE WHEN l.id = 0 THEN CAST(NULL AS BIGINT) ELSE 1L END', 'false', 'false'),
    ('CASE WHEN l.id = 0 THEN CAST(NULL AS BIGINT) ELSE 1L END', 'true', 'true'),
])
def test_in_subquery_empty_skips_child(child_expr, ansi, legacy_null_in_empty, aqe_enabled):
    # Spark 4.3 InSubqueryExec skips child evaluation on empty subquery results when
    # legacyNullInEmptyBehavior is false (including ANSI on with the legacy conf unset).
    sql = (
        f'SELECT l.id AS lid, r.id AS rid '
        f'FROM range(1) l LEFT JOIN range(2) r '
        f'ON (({child_expr}) IN (SELECT id FROM range(1) WHERE id < 0))'
    )
    conf = {
        'spark.sql.adaptive.enabled': aqe_enabled,
        'spark.sql.ansi.enabled': ansi,
        'spark.sql.optimizer.optimizeUncorrelatedInSubqueriesInJoinCondition.enabled': 'false',
    }
    if legacy_null_in_empty is not None:
        conf['spark.sql.legacy.nullInEmptyListBehavior'] = legacy_null_in_empty

    assert_gpu_and_cpu_are_equal_collect(lambda spark: spark.sql(sql), conf=conf)

    def check_plan(spark):
        df = spark.sql(sql)
        df.collect()
        plan = df._jdf.queryExecution().executedPlan()
        if plan.getClass().getSimpleName() == 'AdaptiveSparkPlanExec':
            plan = plan.finalPhysicalPlan()
        return plan.toJSON()

    gpu_plan_json = with_gpu_session(check_plan, conf=conf)
    assert 'com.nvidia.spark.rapids.GpuInSubqueryExec' in gpu_plan_json, (
        f'Expected GpuInSubqueryExec in GPU plan:\n{gpu_plan_json}')


@allow_non_gpu('FileSourceScanExec')
def test_single_task_execution_file_scan_fallback(spark_tmp_path):
    # Spark 4.3 single-task execution marks eligible single-file scans as SinglePartition and
    # omits the shuffle before final aggregation; fall back FileSourceScanExec so GPU file
    # splitting cannot emit multiple aggregate rows.
    data_path = spark_tmp_path + '/SINGLE_TASK_PARQUET'
    with_cpu_session(
        lambda spark: spark.range(0, 200000).selectExpr(
            'id', 'repeat("x", 32) as payload').coalesce(1).write
        .option('parquet.block.size', 32768).parquet(data_path))

    conf = {
        'spark.sql.optimizer.singleTaskExecution.enabled': 'true',
        'spark.sql.files.openCostInBytes': '1024',
    }
    assert_gpu_fallback_collect(
        lambda spark: spark.read.parquet(data_path).selectExpr('count(*)'),
        'FileSourceScanExec',
        conf=conf)
