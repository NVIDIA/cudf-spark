# Copyright (c) 2021-2026, NVIDIA CORPORATION.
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
import pytest

from asserts import (assert_cpu_and_gpu_are_equal_collect_with_capture, assert_equal_with_signed_zero,
                     assert_gpu_and_cpu_are_equal_collect, assert_gpu_and_cpu_error, collect_plan_nodes)
from data_gen import *
from marks import approximate_float, datagen_overrides, ignore_order, disable_ansi_mode
from spark_session import with_cpu_session, with_gpu_session, is_databricks_version, is_spark_35x, \
    is_spark_403_through_405, is_spark_412_or_later, is_spark_420_or_later, spark_version_tuple
import pyspark.sql.functions as f

# Each descriptor contains a list of data generators and a corresponding boolean
# indicating whether that data type is supported by the AST
ast_integral_descrs = [
    (byte_gen, False),  # AST implicitly upcasts to INT32, need AST cast to support
    (short_gen, False), # AST implicitly upcasts to INT32, need AST cast to support
    (int_gen, True),
    (long_gen, True)
]

ast_arithmetic_descrs = ast_integral_descrs + [(float_gen, True), (double_gen, True)]

# cudf AST cannot support comparing floating point until it is expressive enough to handle NaNs
ast_comparable_descrs = [
    (boolean_gen, True),
    (byte_gen, True),
    (short_gen, True),
    (int_gen, True),
    (long_gen, True),
    (float_gen, False),
    (double_gen, False),
    (timestamp_gen, True),
    (date_gen, True),
    (string_gen, True)
]

ast_descrs = [
    (boolean_gen, True),
    (byte_gen, True),
    (short_gen, True),
    (int_gen, True),
    (long_gen, True),
    (float_gen, True),
    (double_gen, True),
    (timestamp_gen, True),
    (date_gen, True),
    (string_gen, True)
]

ast_boolean_descr = [(boolean_gen, True)]
ast_double_descr = [(double_gen, True)]
# AST is not expressive enough to support the ACOSH Spark emulation expression in Spark 3.5.9
# and later 3.5.x releases, Spark 4.0.3 through Spark 4.0.5, DBR 18.3, and Spark 4.1.2+.
ast_acosh_descr = [(
    double_gen,
    not ((is_spark_35x() and spark_version_tuple() >= (3, 5, 9)) or
         is_spark_403_through_405() or is_databricks_version(18, 3) or
         is_spark_412_or_later()))]

_project_ast_enabled_conf = {"spark.rapids.sql.projectAstEnabled": "true"}
_project_ast_jit_enabled_conf = {"spark.rapids.sql.projectAstJitEnabled": "true"}
_project_ast_jit_and_legacy_enabled_conf = {
    "spark.rapids.sql.projectAstEnabled": "true",
    "spark.rapids.sql.projectAstJitEnabled": "true"
}


def assert_gpu_ast(is_supported, func, conf={}):
    ast_expression = "GpuProjectAstExpression"
    exist = ast_expression
    non_exist = ''
    if not is_supported:
        exist = "GpuProjectExec"
        non_exist = ast_expression
    ast_conf = copy_and_update(conf, _project_ast_enabled_conf)
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        func,
        exist_classes=exist,
        non_exist_classes=non_exist,
        conf=ast_conf)

def assert_gpu_project_without_ast(func, conf={}):
    assert_gpu_ast(False, func, conf)

def assert_unary_ast(data_descr, func, conf={}):
    (data_gen, is_supported) = data_descr
    assert_gpu_ast(is_supported, lambda spark: func(unary_op_df(spark, data_gen)), conf=conf)

def assert_binary_ast(data_descr, func, conf={}):
    (data_gen, is_supported) = data_descr
    assert_gpu_ast(is_supported, lambda spark: func(binary_op_df(spark, data_gen)), conf=conf)

@pytest.mark.parametrize('data_gen', [boolean_gen, byte_gen, short_gen, int_gen, long_gen, float_gen, double_gen, timestamp_gen, date_gen], ids=idfn)
def test_literal(spark_tmp_path, data_gen):
    # Write data to Parquet so Spark generates a plan using just the count of the data.
    data_path = spark_tmp_path + '/AST_TEST_DATA'
    with_cpu_session(lambda spark: gen_df(spark, [("a", IntegerGen())]).write.parquet(data_path))
    scalar = with_cpu_session(lambda spark: gen_scalar(data_gen, force_no_nulls=True))
    assert_gpu_ast(is_supported=True,
                   func=lambda spark: spark.read.parquet(data_path).select(scalar))

@pytest.mark.parametrize('data_gen', [boolean_gen, byte_gen, short_gen, int_gen, long_gen, float_gen, double_gen, timestamp_gen, date_gen], ids=idfn)
def test_null_literal(spark_tmp_path, data_gen):
    # Write data to Parquet so Spark generates a plan using just the count of the data.
    data_path = spark_tmp_path + '/AST_TEST_DATA'
    with_cpu_session(lambda spark: gen_df(spark, [("a", IntegerGen())]).write.parquet(data_path))
    data_type = data_gen.data_type
    assert_gpu_project_without_ast(
        func=lambda spark: spark.read.parquet(data_path).select(f.lit(None).cast(data_type)))

@pytest.mark.parametrize('data_descr', ast_descrs, ids=idfn)
def test_isnull(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('isnull(a)'))

@pytest.mark.parametrize('data_descr', ast_descrs, ids=idfn)
def test_isnotnull(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('isnotnull(a)'))

@pytest.mark.parametrize('data_descr', ast_integral_descrs, ids=idfn)
def test_bitwise_not(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('~a'))

# Unary positive is optimized to a pass-through, so per-expression AST has nothing to compile.
@pytest.mark.parametrize(
    'data_gen', [byte_gen, short_gen, int_gen, long_gen, float_gen, double_gen], ids=idfn)
def test_unary_positive(data_gen):
    assert_gpu_project_without_ast(
        lambda spark: unary_op_df(spark, data_gen).selectExpr('+a'))

def test_unary_positive_for_daytime_interval():
    assert_gpu_project_without_ast(
        lambda spark: unary_op_df(spark, DayTimeIntervalGen()).selectExpr('+a'))

@pytest.mark.parametrize('data_descr', ast_arithmetic_descrs, ids=idfn)
@disable_ansi_mode
def test_unary_minus(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('-a'))

@pytest.mark.parametrize('data_descr', ast_arithmetic_descrs, ids=idfn)
@disable_ansi_mode
def test_abs(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('abs(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_cbrt(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('cbrt(a)'))

@pytest.mark.parametrize('data_descr', ast_boolean_descr, ids=idfn)
def test_not(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('!a'))

@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_rint(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('rint(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_sqrt(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('sqrt(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_sin(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('sin(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_cos(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('cos(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_tan(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('tan(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_cot(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('cot(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_sinh(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('sinh(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_cosh(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('cosh(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_tanh(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('tanh(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_asin(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('asin(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_acos(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('acos(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_atan(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('atan(a)'))

# AST is not expressive enough to support the ASINH Spark emulation expression.
# Spark 3.5.3 builds with the Dataproc backport also use the AST-compatible native operation.
_asinh_supports_ast = (
    is_databricks_version(18, 3) or is_spark_420_or_later() or
    (spark_version_tuple() == (3, 5, 3) and math.isfinite(f.asinh(f.lit(-1e12))._jc.expr().eval(None))))
@approximate_float
@pytest.mark.parametrize('data_descr', [(double_gen, _asinh_supports_ast)], ids=idfn)
def test_asinh(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('asinh(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_acosh_descr, ids=idfn)
def test_acosh(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('acosh(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_atanh(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('atanh(a)'))

# The default approximate is 1e-6 or 1 in a million
# in some cases we need to adjust this because the algorithm is different
@approximate_float(rel=1e-4, abs=1e-12)
# Because Spark will overflow on large exponents drop to something well below
# what it fails at, note this is binary exponent, not base 10
@pytest.mark.parametrize('data_descr', [(DoubleGen(min_exp=-20, max_exp=20), True)], ids=idfn)
def test_asinh_improved(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('asinh(a)'),
        conf={'spark.rapids.sql.improvedFloatOps.enabled': 'true'})

# The default approximate is 1e-6 or 1 in a million
# in some cases we need to adjust this because the algorithm is different
@approximate_float(rel=1e-4, abs=1e-12)
# Because Spark will overflow on large exponents drop to something well below
# what it fails at, note this is binary exponent, not base 10
@pytest.mark.parametrize('data_descr', [(DoubleGen(min_exp=-20, max_exp=20), True)], ids=idfn)
def test_acosh_improved(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('acosh(a)'),
        conf={'spark.rapids.sql.improvedFloatOps.enabled': 'true'})

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_exp(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('exp(a)'))

@approximate_float
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_expm1(data_descr):
    assert_unary_ast(data_descr, lambda df: df.selectExpr('expm1(a)'))

@pytest.mark.parametrize('data_gen', [float_gen, double_gen], ids=idfn)
def test_folded_null_literal_stays_on_regular_project(data_gen):
    assert_gpu_project_without_ast(
        lambda spark: binary_op_df(spark, data_gen).select(
            f.col('a') == f.lit(None).cast(data_gen.data_type),
            f.col('a') == f.col('b')))

# Use non-null scalars here because NullPropagation otherwise folds the comparisons into null
# literals, bypassing the comparison AST compatibility these tests are intended to verify.
@pytest.mark.parametrize('data_descr', ast_comparable_descrs, ids=idfn)
def test_eq(data_descr):
    (s1, s2) = with_cpu_session(
        lambda spark: gen_scalars(data_descr[0], 2, force_no_nulls=True))
    assert_binary_ast(data_descr,
        lambda df: df.select(
            f.col('a') == s1,
            s2 == f.col('b'),
            f.col('a') == f.col('b')))

@pytest.mark.parametrize('data_descr', ast_comparable_descrs, ids=idfn)
def test_ne(data_descr):
    (s1, s2) = with_cpu_session(
        lambda spark: gen_scalars(data_descr[0], 2, force_no_nulls=True))
    assert_binary_ast(data_descr,
        lambda df: df.select(
            f.col('a') != s1,
            s2 != f.col('b'),
            f.col('a') != f.col('b')))

@pytest.mark.parametrize('data_descr', ast_comparable_descrs, ids=idfn)
def test_lt(data_descr):
    (s1, s2) = with_cpu_session(
        lambda spark: gen_scalars(data_descr[0], 2, force_no_nulls=True))
    assert_binary_ast(data_descr,
        lambda df: df.select(
            f.col('a') < s1,
            s2 < f.col('b'),
            f.col('a') < f.col('b')))

@pytest.mark.parametrize('data_descr', ast_comparable_descrs, ids=idfn)
def test_lte(data_descr):
    (s1, s2) = with_cpu_session(
        lambda spark: gen_scalars(data_descr[0], 2, force_no_nulls=True))
    assert_binary_ast(data_descr,
        lambda df: df.select(
            f.col('a') <= s1,
            s2 <= f.col('b'),
            f.col('a') <= f.col('b')))

@pytest.mark.parametrize('data_descr', ast_comparable_descrs, ids=idfn)
def test_gt(data_descr):
    (s1, s2) = with_cpu_session(
        lambda spark: gen_scalars(data_descr[0], 2, force_no_nulls=True))
    assert_binary_ast(data_descr,
        lambda df: df.select(
            f.col('a') > s1,
            s2 > f.col('b'),
            f.col('a') > f.col('b')))

@pytest.mark.parametrize('data_descr', ast_comparable_descrs, ids=idfn)
def test_gte(data_descr):
    (s1, s2) = with_cpu_session(
        lambda spark: gen_scalars(data_descr[0], 2, force_no_nulls=True))
    assert_binary_ast(data_descr,
        lambda df: df.select(
            f.col('a') >= s1,
            s2 >= f.col('b'),
            f.col('a') >= f.col('b')))

@pytest.mark.parametrize('data_descr', ast_integral_descrs, ids=idfn)
def test_bitwise_and(data_descr):
    data_type = data_descr[0].data_type
    assert_binary_ast(data_descr,
        lambda df: df.select(
            f.col('a').bitwiseAND(f.lit(100).cast(data_type)),
            f.lit(-12).cast(data_type).bitwiseAND(f.col('b')),
            f.col('a').bitwiseAND(f.col('b'))))

@pytest.mark.parametrize('data_descr', ast_integral_descrs, ids=idfn)
def test_bitwise_or(data_descr):
    data_type = data_descr[0].data_type
    assert_binary_ast(data_descr,
        lambda df: df.select(
            f.col('a').bitwiseOR(f.lit(100).cast(data_type)),
            f.lit(-12).cast(data_type).bitwiseOR(f.col('b')),
            f.col('a').bitwiseOR(f.col('b'))))

@pytest.mark.parametrize('data_descr', ast_integral_descrs, ids=idfn)
def test_bitwise_xor(data_descr):
    data_type = data_descr[0].data_type
    assert_binary_ast(data_descr,
        lambda df: df.select(
            f.col('a').bitwiseXOR(f.lit(100).cast(data_type)),
            f.lit(-12).cast(data_type).bitwiseXOR(f.col('b')),
            f.col('a').bitwiseXOR(f.col('b'))))

@pytest.mark.parametrize('data_descr', ast_arithmetic_descrs, ids=idfn)
@disable_ansi_mode
def test_addition(data_descr):
    data_type = data_descr[0].data_type
    assert_binary_ast((data_descr[0], False),
        lambda df: df.select(
            f.col('a') + f.lit(100).cast(data_type),
            f.lit(-12).cast(data_type) + f.col('b'),
            f.col('a') + f.col('b')))

@pytest.mark.parametrize('data_descr', ast_arithmetic_descrs, ids=idfn)
@disable_ansi_mode
def test_subtraction(data_descr):
    data_type = data_descr[0].data_type
    assert_binary_ast((data_descr[0], False),
        lambda df: df.select(
            f.col('a') - f.lit(100).cast(data_type),
            f.lit(-12).cast(data_type) - f.col('b'),
            f.col('a') - f.col('b')))

@pytest.mark.parametrize('data_descr', ast_arithmetic_descrs, ids=idfn)
@disable_ansi_mode
def test_multiplication(data_descr):
    data_type = data_descr[0].data_type
    assert_binary_ast((data_descr[0], False),
        lambda df: df.select(
            f.col('a') * f.lit(100).cast(data_type),
            f.lit(-12).cast(data_type) * f.col('b'),
            f.col('a') * f.col('b')))

@pytest.mark.parametrize('data_gen', [int_gen, long_gen], ids=idfn)
@disable_ansi_mode
def test_jit_add_multiply(data_gen):
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: binary_op_df(spark, data_gen).select(
            f.col('a') + f.col('b'),
            f.col('a') * f.col('b')),
        exist_classes=r"GpuProject.*AST_JIT",
        non_exist_classes="GpuProjectAst",
        conf=_project_ast_jit_enabled_conf)

@pytest.mark.parametrize('data_gen', [int_gen, long_gen], ids=idfn)
@disable_ansi_mode
def test_jit_partial_project_with_unique_unsupported_expression(data_gen):
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: binary_op_df(spark, data_gen).select(
            f.greatest(f.col('a') + f.col('b'), f.col('a') * f.col('b'))),
        exist_classes="GpuProject",
        non_exist_classes="GpuProjectAst",
        conf=_project_ast_jit_enabled_conf)

@pytest.mark.parametrize('data_gen', [int_gen, long_gen], ids=idfn)
@pytest.mark.parametrize('backend', ['legacy', 'jit', 'both'])
@disable_ansi_mode
def test_ast_shared_subtree(data_gen, backend):
    def project_shared_expression(spark):
        df = binary_op_df(spark, data_gen)
        shared = f.col('a') + f.col('b')
        return df.select(
            (shared * f.col('a')).alias('left'),
            (shared * f.col('b')).alias('right'))

    conf = {
        'spark.rapids.sql.projectAstEnabled': str(backend != 'jit').lower(),
        'spark.rapids.sql.projectAstJitEnabled': str(backend != 'legacy').lower(),
    }
    if backend == 'legacy':
        # Plugin CSE extracts a + b and leaves simple arithmetic on the regular GPU.
        exist_classes = 'GpuProject'
        non_exist_classes = 'GpuProjectAst,AST_JIT'
    else:
        exist_classes = r"GpuProject.*AST_JIT.*AS left.*AST_JIT.*AS right"
        non_exist_classes = 'GpuProjectAst'
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        project_shared_expression,
        exist_classes=exist_classes,
        non_exist_classes=non_exist_classes,
        conf=conf)

@pytest.mark.parametrize('data_gen', [int_gen, long_gen], ids=idfn)
@disable_ansi_mode
def test_jit_regular_jit_waves(data_gen):
    def project_waves(spark):
        df = binary_op_df(spark, data_gen)
        shared = f.col('a') + f.col('b')
        regular = f.greatest(shared, f.col('a'))
        return df.select(
            (shared * f.col('a')).alias('early'),
            regular.alias('regular'),
            (regular * f.col('b')).alias('late'))

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        project_waves,
        exist_classes=r"GpuProject.*AST_JIT.*AS early.*AS regular.*AS late",
        non_exist_classes="GpuProjectAst",
        conf=_project_ast_jit_enabled_conf)

@pytest.mark.parametrize('data_gen', [int_gen, long_gen], ids=idfn)
@disable_ansi_mode
def test_jit_cse_shared_subexpression(data_gen):
    def project_shared_expression(spark):
        df = binary_op_df(spark, data_gen)
        shared = f.col('a') + f.col('b')
        return df.select(
            shared.alias('shared'),
            (shared - f.col('a')).alias('left'),
            (shared - f.col('b')).alias('right'))

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        project_shared_expression,
        exist_classes=r"GpuProject.*AST_JIT.*AS shared.*AS left.*AS right",
        non_exist_classes="GpuProjectAst",
        conf=_project_ast_jit_enabled_conf)

@pytest.mark.parametrize('data_gen', [int_gen, long_gen], ids=idfn)
@pytest.mark.parametrize(
    'tiered_project_enabled', ['true', 'false'], ids=['tiered', 'single_tier'])
@disable_ansi_mode
def test_jit_mixed_project_expressions(data_gen, tiered_project_enabled):
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: binary_op_df(spark, data_gen).select(
            (f.col('a') + f.col('b')).alias('jit'),
            f.greatest(f.col('a'), f.col('b')).alias('gpu'),
            f.greatest(f.col('a') * f.col('b'), f.col('a')).alias('mixed')),
        exist_classes=r"GpuProject.*AST_JIT.*AS jit.*AS gpu.*AS mixed",
        non_exist_classes=r"GpuProjectAst,AS gpu.*AST_JIT",
        conf=copy_and_update(_project_ast_jit_enabled_conf, {
            'spark.rapids.sql.tiered.project.enabled': tiered_project_enabled
        }))

@pytest.mark.parametrize('data_gen', [int_gen, long_gen], ids=idfn)
@disable_ansi_mode
def test_jit_and_legacy_ast_mixed_project_expressions(data_gen):
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: binary_op_df(spark, data_gen).select(
            (f.col('a') + f.col('b')).alias('jit'),
            (f.col('a') * f.col('a')).bitwiseXOR(f.col('b')).alias('legacy'),
            (f.col('a') + f.col('b')).bitwiseXOR(
                f.col('a') * f.col('b')).alias('mixed')),
        exist_classes=(
            r"GpuProject.*AST_JIT.*AS jit.*AST\(.*AS legacy.*"
            r"AST\(.*AS mixed,GpuProjectAstExpression"),
        non_exist_classes=r"AS legacy.*AST_JIT",
        conf=_project_ast_jit_and_legacy_enabled_conf)


@pytest.mark.parametrize('backend', ['legacy', 'jit', 'both'])
@pytest.mark.parametrize('expr', [
    '(a < 0) AND ((b + 1L) > 0)',
    '(a >= 0) OR ((b + 1L) > 0)',
    'IF(a < 0, b + 1L, 0L)',
    'IF(a < 0, b * b, 0L)',
    'CASE WHEN a < 0 THEN b + 1L ELSE 0L END'], ids=idfn)
def test_project_ast_keeps_skipped_side_effects(expr, backend):
    # The checked operation overflows only on the first row, where the conditional skips it.
    data = [(9, LONG_MAX), (-1, 1), (None, None)]
    def project(spark):
        df = spark.createDataFrame(spark.sparkContext.parallelize(data), 'a long, b long')
        return df.selectExpr(f'{expr} AS result')

    conf = copy_and_update(ansi_enabled_conf, {
        'spark.rapids.sql.projectAstEnabled': str(backend != 'jit').lower(),
        'spark.rapids.sql.projectAstJitEnabled': str(backend != 'legacy').lower(),
    })
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        project, exist_classes='GpuProjectExec', conf=conf)

@pytest.mark.parametrize('data_gen', [int_gen, long_gen], ids=idfn)
# Both legacy roots share a + b with the JIT output; the second also has a JIT-capable sibling.
@pytest.mark.parametrize('legacy_expr', ['(a + b) ^ a', '(a + b) ^ (a * b)'], ids=idfn)
@disable_ansi_mode
def test_cross_backend_shared_subtree(data_gen, legacy_expr):
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: binary_op_df(spark, data_gen).selectExpr(
            f'{legacy_expr} as legacy', '(a + b) * b as jit'),
        exist_classes=r'GpuProject.*AST\(.*AS legacy.*AST_JIT.*AS jit',
        conf=_project_ast_jit_and_legacy_enabled_conf)


@pytest.mark.parametrize('data_gen', [byte_gen, short_gen, int_gen, long_gen], ids=idfn)
@disable_ansi_mode
def test_jit_wrapping_integral_arithmetic(data_gen):
    # The special cases include the minimum value, which negation and abs wrap. abs(a + b) checks
    # that a narrow intermediate wraps before abs.
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: binary_op_df(spark, data_gen).selectExpr(
            '(a - b) * a AS sub_mul', '-a AS neg', 'abs(b) AS abs', 'abs(a + b) AS abs_sum'),
        exist_classes=(r'GpuProject.*AST_JIT.*AS sub_mul.*AST_JIT.*AS neg.*AST_JIT.*AS abs.*'
                       r'AST_JIT.*AS abs_sum'),
        non_exist_classes='GpuProjectAst',
        conf=_project_ast_jit_enabled_conf)

@pytest.mark.parametrize('narrow_gen, wide_gen', [
    (byte_gen, short_gen), (byte_gen, int_gen), (short_gen, int_gen),
    (byte_gen, long_gen), (short_gen, long_gen), (int_gen, long_gen)], ids=idfn)
@disable_ansi_mode
def test_jit_integral_widening_cast(narrow_gen, wide_gen):
    # Spark widens the narrower operand, so the cast runs inside the JIT program.
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: two_col_df(spark, narrow_gen, wide_gen).selectExpr(
            'a + b AS widened_sum', 'b - a AS widened_difference', 'a * b AS widened_product'),
        exist_classes=(r'GpuProject.*AST_JIT.*AS widened_sum.*AST_JIT.*AS widened_difference.*'
                       r'AST_JIT.*AS widened_product'),
        non_exist_classes='GpuProjectAst',
        conf=_project_ast_jit_enabled_conf)


_jit_ansi_conf = {**_project_ast_jit_enabled_conf, **ansi_enabled_conf}
_jit_integer_widths = [('tinyint', 8), ('smallint', 16), ('int', 32), ('bigint', 64)]


def _jit_input(spark, schema, rows):
    # Keep boundary values out of constant folding and in the same batch as valid rows.
    return spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)


@pytest.mark.parametrize('dtype,bits', _jit_integer_widths)
def test_jit_checked_arithmetic(dtype, bits):
    high = (1 << (bits - 1)) - 1
    rows = [(None, high), (high, None), (high, 0), (-high, 0), (-2, 4), (3, -5)]
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: _jit_input(spark, f'a {dtype}, b {dtype}', rows).selectExpr(
            'a + b', 'a - b', 'a * b', '-a', 'abs(a)', 'abs(a + b)'),
        exist_classes=r'GpuProject.*' + r'AST_JIT.*' * 6, conf=_jit_ansi_conf)


@pytest.mark.parametrize('dtype,bits', _jit_integer_widths)
@pytest.mark.parametrize('expr', ['a + b', 'a - b', 'a * b', '-a', 'abs(a)', '(a + b) - b'])
def test_jit_checked_overflow(dtype, bits, expr):
    low = -(1 << (bits - 1))
    bad = (low, 1) if expr in ('a - b', '-a', 'abs(a)') else (-low - 1, 2)
    rows = [(None, 1), (1, 2), bad]
    # The first output is valid. The last case overflows only at the inner add.
    assert_gpu_and_cpu_error(
        lambda spark: _jit_input(spark, f'a {dtype}, b {dtype}', rows).selectExpr(
            'b + b', expr).collect(), _jit_ansi_conf, 'ArithmeticException')


@pytest.mark.parametrize('src,dst', [
    ('tinyint', 'smallint'), ('tinyint', 'int'), ('tinyint', 'bigint'),
    ('smallint', 'int'), ('smallint', 'bigint'), ('int', 'bigint')])
def test_jit_checked_widening_cast(src, dst):
    rows = [(127, 2), (-128, 2), (None, 1), (3, None)]
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: _jit_input(spark, f'a {src}, b {dst}', rows).selectExpr(
            'a + b', 'b - a', 'a * b', f'CAST(a AS {dst})'),
        exist_classes=r'GpuProject.*AST_JIT.*AST_JIT.*AST_JIT', conf=_jit_ansi_conf)


@pytest.mark.parametrize('exprs,rows,error', [
    (['x * x + y'], [(48000, None, 0), (2, 1, 1)], 'integer overflow'),
    (['x + z', 'x DIV z', 'x * x'], [(48000, None, 0), (2, 1, 1)], 'Division by zero'),
    (['x * x', 'x DIV z'], [(48000, 1, 0)], 'integer overflow'),
    (['x DIV z', 'x * x'], [(48000, 1, 1), (2, 1, 0)], 'integer overflow'),
    (['x * x', 'x DIV z'], [(2, 1, 0), (48000, 1, 1)], 'Division by zero'),
    (['x DIV z', 'x * x', '1 + (x DIV z)'], [(48000, 1, 1), (2, 1, 0)], 'integer overflow')])
def test_jit_checked_error_order(exprs, rows, error):
    # Within a batch Spark evaluates rows first, then outputs within each row.
    assert_gpu_and_cpu_error(
        lambda spark: _jit_input(spark, 'x int, y int, z int', rows).selectExpr(*exprs).collect(),
        _jit_ansi_conf, error)


@pytest.mark.parametrize('multi', ['true', 'false'])
@pytest.mark.skipif(spark_version_tuple() < (3, 5, 0), reason='Requires try_add error hint')
def test_jit_checked_first_row_across_outputs(multi):
    rows = [(3, 2147483647), (48000, 4)]
    conf = {**_jit_ansi_conf, 'spark.cudf.sql.projectAstJitMultiOutputEnabled': multi}
    assert_gpu_and_cpu_error(
        lambda spark: _jit_input(spark, 'a int, b int', rows).selectExpr('a * a', 'b + 1').collect(),
        conf, 'try_add')


@pytest.mark.parametrize('cse,hint', [('true', 'try_add'), ('false', 'try_multiply')])
@pytest.mark.skipif(spark_version_tuple() < (3, 5, 0), reason='Requires overflow hints')
def test_jit_checked_shared_expression_order(cse, hint):
    # With CSE Spark evaluates the shared b + 1 before the first output.
    conf = {**_jit_ansi_conf, 'spark.sql.subexpressionElimination.enabled': cse}
    assert_gpu_and_cpu_error(
        lambda spark: _jit_input(spark, 'a int, b int', [(48000, 2147483647)]).selectExpr(
            'a * a', 'b + 1', '(b + 1) - a').collect(),
        conf, hint)


def test_jit_checked_before_shared_cast_failure():
    rows = [(48000, '1'), (3, 'bad')]
    assert_gpu_and_cpu_error(
        lambda spark: _jit_input(spark, 'a int, b string', rows).selectExpr(
            'cast(b AS int)', 'a * a', 'cast(b AS int) + 1').collect(),
        _jit_ansi_conf, 'integer overflow')


def test_jit_checked_null_left_skips_right():
    rows = [(48000, None), (2, 3)]
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: _jit_input(spark, 'a int, b int', rows).selectExpr('b + a * a'),
        exist_classes=r'GpuProject.*AST_JIT', conf=_jit_ansi_conf)


@pytest.mark.parametrize('dtype,exp', [('float', 13), ('double', 27)])
@pytest.mark.parametrize('ansi', ['true', 'false'])
def test_jit_float_rounding_and_signed_zero(dtype, exp, ansi):
    # (1 + d) * (1 - d) must round to 1 before adding -1, even inside a fused kernel.
    d = 2.0 ** -exp
    rows = [(1.0 + d, 1.0 - d, -1.0), (1.0 + d, 1.0 - d, 1.0),
            (0.0, -1.0, -0.0), (-0.0, 1.0, 0.0), (None, 2.0, 1.0),
            (float('inf'), 0.0, -1.0), (float('nan'), 1.0, 2.0)]

    def collect(spark):
        df = _jit_input(spark, f'a {dtype}, b {dtype}, c {dtype}', rows).selectExpr(
            'a * b + c', 'a * b - c', 'a + b', 'a - b', '-a', 'abs(a)', '(-a) * b')
        return df.collect(), df._jdf.queryExecution().executedPlan()

    conf = {'spark.sql.ansi.enabled': ansi}
    expected, _ = with_cpu_session(collect, conf)
    for backend in ({}, _project_ast_enabled_conf, _project_ast_jit_enabled_conf):
        results, plan = with_gpu_session(collect, {**conf, **backend})
        assert_equal_with_signed_zero(expected, results)
        projects = [n.projectList().toString() for n in collect_plan_nodes(plan, include_wrapped=True)
                    if n.getClass().getSimpleName() == 'GpuProjectExec']
        if backend == _project_ast_jit_enabled_conf:
            assert any(p.count('AST_JIT') == 7 for p in projects), plan
        elif backend == _project_ast_enabled_conf:
            assert any('AST(' in p for p in projects), plan


# Each descriptor contains a list of data generators and a corresponding boolean
# indicating whether that data type is supported by the AST
# all the below desc are not supported by the AST because ANSI mode is on
_ast_integral_desc_list_for_ansi_on = [
    (ByteGen(min_val=-11, max_val=11, special_cases=[]), False),  # 11 * 11 < 127 (Byte.MaxValue)
    (ShortGen(min_val=-181, max_val=181, special_cases=[]), False), # 181 * 181 < 32767 (Short.MaxValue)
    (IntegerGen(min_val=-46340, max_val=46340, special_cases=[]), False) , # 46340 * 46340 < 2147483647 (Int.MaxValue)
    (LongGen(min_val=-3037000499, max_val=3037000499, special_cases=[]), False)] # 3037000499 * 3037000499 < 9223372036854775807(Long.MaxValue)
@pytest.mark.parametrize('data_desc', _ast_integral_desc_list_for_ansi_on, ids=idfn)
def test_multiplication_for_integer_ansi_on(data_desc):
    data_type = data_desc[0].data_type
    assert_binary_ast(data_desc,
                      lambda df: df.select(f.col('a') * f.col('b')),
                      conf=ansi_enabled_conf)

@approximate_float
def test_scalar_pow():
    # For the 'b' field include a lot more values that we would expect customers to use as a part of a pow
    data_gen = [('a', DoubleGen()),('b', DoubleGen().with_special_case(lambda rand: float(rand.randint(-16, 16)), weight=100.0))]
    assert_gpu_ast(is_supported=True,
        func=lambda spark: gen_df(spark, data_gen).selectExpr(
            'pow(a, 7.0)',
            'pow(-12.0, b)'))

@approximate_float
@pytest.mark.xfail(reason='https://github.com/NVIDIA/spark-rapids/issues/89')
@pytest.mark.parametrize('data_descr', ast_double_descr, ids=idfn)
def test_columnar_pow(data_descr):
    assert_binary_ast(data_descr, lambda df: df.selectExpr('pow(a, b)'))

@pytest.mark.parametrize('data_gen', boolean_gens, ids=idfn)
def test_and(data_gen):
    assert_gpu_ast(is_supported=True,
        func=lambda spark: binary_op_df(spark, data_gen).select(
            f.col('a') & f.lit(True),
            f.lit(False) & f.col('b'),
            f.col('a') & f.col('b')))

@pytest.mark.parametrize('data_gen', boolean_gens, ids=idfn)
def test_or(data_gen):
    assert_gpu_ast(is_supported=True,
                   func=lambda spark: binary_op_df(spark, data_gen).select(
                       f.col('a') | f.lit(True),
                       f.lit(False) | f.col('b'),
                       f.col('a') | f.col('b')))

@ignore_order
@disable_ansi_mode
def test_multi_tier_ast():
    assert_gpu_ast(
        is_supported=True,
        # repartition is here to avoid Spark simplifying the expression
        func=lambda spark: spark.range(10).withColumn("x", f.col("id")).repartition(1)\
            .selectExpr("x", "(id < x) == (id < (id + x))"))

# ANSI mode is disabled here due to an overflow issue with integer multiplication on Spark 4.0.0.
@disable_ansi_mode
@pytest.mark.parametrize(
    'tiered_project_enabled', ['true', 'false'], ids=['tiered', 'single_tier'])
def test_project_ast_mixed_expressions(tiered_project_enabled):
    def project(spark):
        df = gen_df(spark, [
            ('a', int_gen),
            ('b', int_gen),
            ('c', int_gen),
            ('d', int_gen),
            ('col_string', string_gen)
        ])
        shared = f.col('a') + f.col('b')
        # Compound outputs keep AST after tiered CSE extracts the shared addition.
        return df.select(
            ((shared * f.col('c')) - f.col('d')).alias('ast_first'),
            ((shared * f.col('d')) - f.col('c')).alias('ast_second'),
            f.greatest(shared, f.col('c')).alias('gpu_shared'),
            f.length(f.col('col_string')).alias('gpu_string'),
            f.col('col_string').alias('raw_string'))

    assert_gpu_ast(
        is_supported=True,
        func=project,
        conf={
            'spark.rapids.sql.tiered.project.enabled': tiered_project_enabled
        })

def test_instr_rewritten_to_contains_stays_regular():
    # The plugin plans instr(s, x) > 0 as contains, which has no AST form.
    assert_gpu_project_without_ast(
        lambda spark: unary_op_df(spark, string_gen).select(
            (f.instr(f.col('a'), 'a') > 0).alias('contains_a')))

def test_ast_region_with_rewritten_contains_operand():
    def project(spark):
        df = gen_df(spark, [('s', string_gen), ('i', int_gen)])
        return df.select(((f.instr(f.col('s'), 'a') > 0) & (f.col('i') > 0)).alias('result'))

    # Only bind-time tiering makes AND an AST region over an earlier contains tier, and the plan
    # string shows only complete AST outputs, so compare results.
    assert_gpu_and_cpu_are_equal_collect(project, conf=_project_ast_enabled_conf)
