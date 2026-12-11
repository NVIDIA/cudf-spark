# Copyright (c) 2020-2026, NVIDIA CORPORATION.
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

from asserts import assert_gpu_and_cpu_are_equal_collect, assert_gpu_and_cpu_error
from data_gen import *
from spark_session import is_before_spark_400, is_spark_500_or_later
from marks import incompat, approximate_float
from pyspark.sql.types import *
import pyspark.sql.functions as f

@pytest.mark.parametrize('ansi_enabled', ['true', 'false'])
@pytest.mark.parametrize('data_gen', boolean_gens, ids=idfn)
def test_and(data_gen, ansi_enabled):
    ansi_conf = {'spark.sql.ansi.enabled': ansi_enabled}
    data_type = data_gen.data_type
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : binary_op_df(spark, data_gen).select(
                f.col('a') & f.lit(True),
                f.lit(False) & f.col('b'),
                f.lit(None).cast(data_type) & f.col('a'),
                f.col('b') & f.lit(None).cast(data_type),
                f.col('a') & f.col('b')),
                conf=ansi_conf)

@pytest.mark.parametrize('ansi_enabled', ['true', 'false'])
@pytest.mark.parametrize('data_gen', boolean_gens, ids=idfn)
def test_or(data_gen, ansi_enabled):
    data_type = data_gen.data_type
    ansi_conf = {'spark.sql.ansi.enabled': ansi_enabled}
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : binary_op_df(spark, data_gen).select(
                f.col('a') | f.lit(True),
                f.lit(False) | f.col('b'),
                f.lit(None).cast(data_type) | f.col('a'),
                f.col('b') | f.lit(None).cast(data_type),
                f.col('a') | f.col('b')),
                conf=ansi_conf)

@pytest.mark.parametrize('data_gen', boolean_gens, ids=idfn)
def test_not(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
                lambda spark : unary_op_df(spark, data_gen).selectExpr('!a'))

# AND/OR on the CPU in Spark will process the LHS unconditionally. But they will only
# process the RHS if they cannot figure out the result from just the LHS.
# Tests the GPU short-circuits the predicates without throwing Exception in ANSI mode.
@pytest.mark.parametrize('logic_op', ['AND', 'OR'])
@pytest.mark.parametrize('ansi_enabled', ['true', 'false'])
@pytest.mark.parametrize('int_arg', [INT_MAX, 0])
@pytest.mark.parametrize('lhs_arg', ['NULL', 'a', 'b'])
def test_logical_with_side_effect(ansi_enabled, lhs_arg, int_arg, logic_op):
    def do_it(spark, lhs_bool_arg, arith_arg, op):
        schema = StructType([
            StructField("a", BooleanType()),
            StructField("b", BooleanType()),
            StructField("c", IntegerType())])
        return spark.createDataFrame(
            [(False, True, arith_arg), (False, True, 1), (False, True, -5)],
            schema=schema
        ).selectExpr('{} {} (c + 2) > 0'.format(lhs_bool_arg, op))
    ansi_conf = {'spark.sql.ansi.enabled': ansi_enabled}
    bypass_map = {'AND': 'a', 'OR': 'b'}
    expect_error = int_arg == INT_MAX and (lhs_arg == 'NULL' or bypass_map[logic_op] != lhs_arg)
    exception = \
        "SparkArithmeticException" if is_before_spark_400() else \
        "pyspark.errors.exceptions.captured.ArithmeticException"
    
    if ansi_enabled == 'true' and expect_error:
        assert_gpu_and_cpu_error(
            df_fun=lambda spark: do_it(spark, lhs_arg, int_arg, logic_op).collect(),
            conf=ansi_conf,
            error_message=exception)
    else:
        assert_gpu_and_cpu_are_equal_collect(
            func=lambda spark: do_it(spark, lhs_arg, int_arg, logic_op),
            conf=ansi_conf)

@pytest.mark.parametrize('condition', [
    pytest.param('d <> 0 AND n / d > 1 AND n / d < 20', id='and'),
    pytest.param('d = 0 OR (n / d > 1 AND n / d < 20)', id='or')])
def test_logical_repeated_side_effect_in_conditional_rhs(condition):
    def do_it(spark):
        schema = StructType([
            StructField("n", LongType()),
            StructField("d", LongType())])
        data = spark.sparkContext.parallelize(
            [(1, 0), (20, 2), (1, 2), (2, None)], 1)
        return spark.createDataFrame(data, schema=schema).filter(condition)

    conf = {
        'spark.sql.ansi.enabled': 'true',
        'spark.rapids.sql.tiered.project.enabled': 'true'
    }
    assert_gpu_and_cpu_are_equal_collect(do_it, conf=conf)

@pytest.mark.parametrize('condition, rows', [
    pytest.param(
        'guard AND n / d > 1 AND n / d < 20',
        [(None, 10, 2), (None, 1, 2), (False, 1, 0), (False, 1, 2),
         (True, 10, 2), (True, 1, 2)],
        id='and_nullable'),
    pytest.param(
        'guard OR n / d > 10 OR n / d < 0',
        [(None, 10, 2), (None, 30, 2), (True, 1, 0), (True, 1, 2),
         (False, 30, 2), (False, 10, 2)],
        id='or_nullable')])
def test_logical_repeated_side_effect_nullable_projection(condition, rows):
    def do_it(spark):
        schema = StructType([
            StructField("guard", BooleanType()),
            StructField("n", LongType()),
            StructField("d", LongType())])
        data = spark.sparkContext.parallelize(rows, 1)
        return spark.createDataFrame(data, schema=schema).selectExpr(condition)

    conf = {
        'spark.sql.ansi.enabled': 'true',
        # Prevent CPU ProjectExec CSE from hoisting division out of short-circuiting AND/OR.
        'spark.sql.subexpressionElimination.enabled': 'false',
        'spark.rapids.sql.tiered.project.enabled': 'true'
    }
    assert_gpu_and_cpu_are_equal_collect(do_it, conf=conf)

@pytest.mark.parametrize('condition, rows', [
    pytest.param(
        'b <> 0 AND a / b > 1 AND a / b < 20 '
        'AND d <> 0 AND n / d > 1 AND n / d < 20',
        [(1, 0, 1, 0), (20, 2, 20, 2), (1, 2, 1, 2), (2, None, 2, None)],
        id='and'),
    pytest.param(
        'b = 0 OR a / b > 1 OR a / b < -20 '
        'OR d = 0 OR n / d > 1 OR n / d < -20',
        [(1, 0, 1, 0), (0, 2, 1, 0), (0, 2, 0, 2), (2, None, 2, None)],
        id='or')])
def test_logical_multiple_scoped_regions_and_duplicate_outputs(condition, rows):
    def do_it(spark):
        schema = StructType([
            StructField("a", LongType()),
            StructField("b", LongType()),
            StructField("n", LongType()),
            StructField("d", LongType())])
        data = spark.sparkContext.parallelize(rows, 1)
        df = spark.createDataFrame(data, schema=schema)
        return df.selectExpr(
            '{} AS first_result'.format(condition),
            '{} AS second_result'.format(condition))

    conf = {
        'spark.sql.ansi.enabled': 'true',
        # Prevent CPU ProjectExec CSE from hoisting division out of short-circuiting AND/OR.
        'spark.sql.subexpressionElimination.enabled': 'false',
        'spark.rapids.sql.tiered.project.enabled': 'true'
    }
    assert_gpu_and_cpu_are_equal_collect(do_it, conf=conf)

@pytest.mark.parametrize('condition', [
    pytest.param(
        'd <> 0 AND n / d > 1 AND x > 0 AND n / d < 20',
        id='and_non_adjacent'),
    pytest.param(
        'd = 0 OR n / d > 1 OR x < 0 OR n / d < -20',
        id='or_non_adjacent'),
    pytest.param(
        'd <> 0 AND n / d > 1 AND (n / d < 20 OR n / d = 0)',
        id='trailing_compound'),
    pytest.param(
        'd <> 0 AND (n / d > 1 OR n / d < -1 '
        'OR (b <> 0 AND a / b > 1 AND a / b < 20))',
        id='nested_guarded_region')])
def test_logical_nested_and_non_adjacent_scoped_regions(condition):
    def do_it(spark):
        schema = StructType([
            StructField("a", LongType()),
            StructField("b", LongType()),
            StructField("n", LongType()),
            StructField("d", LongType()),
            StructField("x", LongType())])
        rows = [
            (1, 0, 1, 0, 1),
            (20, 2, 20, 2, 1),
            (1, 0, 1, 2, -1),
            (1, 2, -20, 2, 1)]
        return spark.createDataFrame(rows, schema=schema).selectExpr(condition)

    conf = {
        'spark.sql.ansi.enabled': 'true',
        # Prevent CPU ProjectExec CSE from hoisting division out of short-circuiting AND/OR.
        'spark.sql.subexpressionElimination.enabled': 'false',
        'spark.rapids.sql.tiered.project.enabled': 'true'
    }
    assert_gpu_and_cpu_are_equal_collect(do_it, conf=conf)

@pytest.mark.skipif(
    not is_spark_500_or_later(),
    reason='Requires Spark 5 ConstantPropagation behavior')
@pytest.mark.parametrize('columns, rows, condition', [
    pytest.param(
        ('x', 'y'),
        [(1, 0), (10, 5)],
        'y = 5 AND x / y > 1 AND x / y < 10',
        id='equality_guard'),
    pytest.param(
        ('y', 'x'),
        [(1, 0), (5, 0), (5, 20)],
        '(y > 3 OR (10 / x > 1 AND 10 / x < 5)) AND y = 5',
        id='equality_guard_over_or')])
def test_logical_constant_propagation_with_repeated_side_effect_spark500(
        columns, rows, condition):
    def do_it(spark):
        schema = StructType([StructField(column, LongType()) for column in columns])
        data = spark.sparkContext.parallelize(rows, 1)
        return spark.createDataFrame(data, schema=schema).filter(condition)

    conf = {
        'spark.sql.ansi.enabled': 'true',
        'spark.rapids.sql.tiered.project.enabled': 'true'
    }
    assert_gpu_and_cpu_are_equal_collect(do_it, conf=conf)
