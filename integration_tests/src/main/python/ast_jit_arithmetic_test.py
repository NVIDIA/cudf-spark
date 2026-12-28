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

from asserts import (assert_equal_with_signed_zero, assert_gpu_and_cpu_error,
                     assert_metric_unset_or_zero, collect_plan_nodes, plan_metric)
from data_gen import ansi_enabled_conf
from spark_session import with_cpu_session, with_gpu_session


_widths = [('tinyint', 8), ('smallint', 16), ('int', 32), ('bigint', 64)]
_conf = {**ansi_enabled_conf, 'spark.rapids.sql.projectAstJitEnabled': 'true',
         'spark.rapids.sql.metrics.level': 'DEBUG'}


def _project(spark, schema, rows, expressions):
    # Keep the overflowing values out of constant folding and in the same batch as valid rows.
    return spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema).selectExpr(
        *[f'{expr} AS r{i}' for i, expr in enumerate(expressions)])


def _compare(schema, rows, expressions, expected_jit_outputs, conf=_conf):
    def collect(spark):
        df = _project(spark, schema, rows, expressions)
        return df.collect(), df._jdf.queryExecution().executedPlan()

    expected, _ = with_cpu_session(collect, conf)
    for jit in ('false', 'true'):
        results, plan = with_gpu_session(collect, {**conf, 'spark.rapids.sql.projectAstJitEnabled': jit})
        assert_equal_with_signed_zero(expected, results)
        projects = [n for n in collect_plan_nodes(plan, include_wrapped=True)
                    if n.getClass().getSimpleName() == 'GpuProjectExec']
        assert len(projects) == 1, plan
        node = projects[0]
        outputs = expected_jit_outputs if jit == 'true' else 0
        assert node.projectList().toString().count('AST_JIT') == outputs, plan
        if outputs:
            assert plan_metric(node, 'astJitEvalRows') >= len(rows), plan
        else:
            assert_metric_unset_or_zero(node, 'astJitEvalRows')
        assert_metric_unset_or_zero(node, 'astJitFallbackAttempts')


@pytest.mark.parametrize('dtype,bits', _widths)
def test_checked_integer_arithmetic(dtype, bits):
    high = (1 << (bits - 1)) - 1
    rows = [(None, high), (high, None), (high, 0), (-high, 0), (-2, 4), (3, -5)]
    _compare(f'a {dtype}, b {dtype}', rows,
             ['a + b', 'a - b', 'a * b', '-a', 'abs(a)', 'abs(a + b)'], 6)


@pytest.mark.parametrize('dtype,bits', _widths)
@pytest.mark.parametrize('expr', ['a + b', 'a - b', 'a * b', '-a', 'abs(a)', '(a + b) - b'])
def test_checked_overflow(dtype, bits, expr):
    low = -(1 << (bits - 1))
    bad = (low, 1) if expr in ('a - b', '-a', 'abs(a)') else (-low - 1, 2)
    rows = [(None, 1), (1, 2), bad]
    # The first checked output is valid. The last case overflows only at the inner add.
    # Spark reports narrow integer overflow differently from the regular GPU path.
    assert_gpu_and_cpu_error(
        lambda spark: _project(spark, f'a {dtype}, b {dtype}', rows, ['b + b', expr]).collect(),
        _conf, 'ArithmeticException')


@pytest.mark.parametrize('src,dst', [
    ('tinyint', 'smallint'), ('tinyint', 'int'), ('tinyint', 'bigint'),
    ('smallint', 'int'), ('smallint', 'bigint'), ('int', 'bigint')])
def test_checked_widening_cast(src, dst):
    _compare(f'a {src}, b {dst}', [(127, 2), (-128, 2), (None, 1), (3, None)],
             ['a + b', 'b - a', 'a * b', f'CAST(a AS {dst})'], 3)


def test_checked_arithmetic_stays_inside_skipped_branches():
    _compare('a int, b int', [(2147483647, 1), (2, 0)],
             ['IF(b = 0, a + a, 0)', 'CASE WHEN b = 0 THEN a * a ELSE b END',
              'b = 0 AND a + a > 0', 'b = 1 OR a * a > 0'], 0)


def test_checked_overflow_before_null_operand():
    # Spark evaluates the left operand before checking if the right operand is null.
    rows = [(48000, None), (2, 1)]
    assert_gpu_and_cpu_error(
        lambda spark: _project(spark, 'x int, y int', rows, ['x * x + y']).collect(),
        _conf, 'ArithmeticException')


@pytest.mark.parametrize('dtype,exp', [('float', 13), ('double', 27)])
@pytest.mark.parametrize('ansi', ['true', 'false'])
def test_float_rounding_and_signed_zero(dtype, exp, ansi):
    # (1 + d) * (1 - d) must round to 1 before adding -1, not contract to an FMA.
    d = 2.0 ** -exp
    rows = [(1.0 + d, 1.0 - d, -1.0), (1.0 + d, 1.0 - d, 1.0),
            (0.0, -1.0, -0.0), (-0.0, 1.0, 0.0), (None, 2.0, 1.0),
            (float('inf'), 0.0, -1.0), (float('nan'), 1.0, 2.0)]
    _compare(f'a {dtype}, b {dtype}, c {dtype}', rows,
             ['a * b + c', 'a * b - c', 'a + b', 'a - b', '-a', 'abs(a)'], 6,
             {**_conf, 'spark.sql.ansi.enabled': ansi})
