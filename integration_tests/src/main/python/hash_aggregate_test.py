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

import math
import re
from decimal import Decimal
from functools import reduce

import pytest

from asserts import *
from conftest import is_databricks_runtime, spark_jvm
from conftest import is_not_utc
from data_gen import *
from pyspark.sql import Row
from pyspark.sql.dataframe import DataFrame
from pyspark.sql.types import *
from marks import *
import pyspark.sql.functions as f
from spark_session import is_databricks104_or_later, with_cpu_session, is_spark_340_or_later, \
    is_spark_420_or_later, is_spark_430_or_later, is_before_spark_352

pytestmark = pytest.mark.nightly_resource_consuming_test

_float_conf = {'spark.rapids.sql.variableFloatAgg.enabled': 'true',
               'spark.rapids.sql.castStringToFloat.enabled': 'true'}

_float_smallbatch_conf = copy_and_update(_float_conf,
        {'spark.rapids.sql.batchSizeBytes' : '250'})

_float_conf_skipagg = copy_and_update(_float_smallbatch_conf,
        {'spark.rapids.sql.agg.skipAggPassReductionRatio': '0'})

_float_conf_partial = copy_and_update(_float_conf,
        {'spark.rapids.sql.hashAgg.replaceMode': 'partial'})

_float_conf_final = copy_and_update(_float_conf,
        {'spark.rapids.sql.hashAgg.replaceMode': 'final'})

# The input lists or schemas that are used by StructGen.

# grouping longs with nulls
_longs_with_nulls = [('a', LongGen()), ('b', IntegerGen()), ('c', LongGen())]
# grouping longs with no nulls
_longs_with_no_nulls = [
    ('a', LongGen(nullable=False)),
    ('b', IntegerGen(nullable=False)),
    ('c', LongGen(nullable=False))]
# grouping longs with nulls present
_grpkey_longs_with_nulls = [
    ('a', RepeatSeqGen(LongGen(nullable=(True, 10.0)), length= 20)),
    ('b', IntegerGen()),
    ('c', LongGen())]
# grouping doubles with nulls present
_grpkey_dbls_with_nulls = [
    ('a', RepeatSeqGen(DoubleGen(nullable=(True, 10.0), special_cases=[]), length= 20)),
    ('b', IntegerGen()),
    ('c', LongGen())]
# grouping floats with nulls present
_grpkey_floats_with_nulls = [
    ('a', RepeatSeqGen(FloatGen(nullable=(True, 10.0), special_cases=[]), length= 20)),
    ('b', IntegerGen()),
    ('c', LongGen())]
# grouping strings with nulls present
_grpkey_strings_with_nulls = [
    ('a', RepeatSeqGen(StringGen(pattern='[0-9]{0,30}'), length= 20)),
    ('b', IntegerGen()),
    ('c', LongGen())]
# grouping strings with nulls present, and null value
_grpkey_strings_with_extra_nulls = [
    ('a', RepeatSeqGen(StringGen(pattern='[0-9]{0,30}'), length= 20)),
    ('b', IntegerGen()),
    ('c', NullGen())]
# grouping single-level structs
_grpkey_structs_with_non_nested_children = [
    ('a', RepeatSeqGen(StructGen([
        ['aa', IntegerGen()],
        ['ab', StringGen(pattern='[0-9]{0,30}')],
        ['ac', DecimalGen()]]), length=20)),
    ('b', IntegerGen()),
    ('c', NullGen())]
# grouping multiple-level structs
_grpkey_nested_structs = [
    ('a', RepeatSeqGen(StructGen([
        ['aa', IntegerGen()],
        ['ab', StringGen(pattern='[0-9]{0,30}')],
        ['ac', StructGen([['aca', LongGen()],
                          ['acb', BooleanGen()],
                          ['acc', StructGen([['acca', StringGen()]])]])]]),
        length=20)),
    ('b', IntegerGen()),
    ('c', NullGen())]
# grouping multiple-level structs with arrays in children
_grpkey_nested_structs_with_array_child = [
    ('a', RepeatSeqGen(StructGen([
        ['aa', IntegerGen()],
        ['ab', ArrayGen(IntegerGen())],
        ['ac', ArrayGen(StructGen([['aca', LongGen()]]))]]),
        length=20)),
    ('b', IntegerGen()),
    ('c', NullGen())]

# grouping NullType
_grpkey_nulls = [
    ('a', NullGen()),
    ('b', IntegerGen()),
    ('c', LongGen())]

# grouping floats with other columns containing nans and nulls
_grpkey_floats_with_nulls_and_nans = [
    ('a', RepeatSeqGen(FloatGen(nullable=(True, 10.0)), length= 20)),
    ('b', FloatGen(nullable=(True, 10.0), special_cases=[(float('nan'), 10.0)])),
    ('c', LongGen())]

# grouping single-level lists
# StringGen for the value being aggregated will force CUDF to do a sort based aggregation internally.
_grpkey_list_with_non_nested_children = [[('a', RepeatSeqGen(ArrayGen(data_gen), length=3)),
                                          ('b', IntegerGen())] for data_gen in all_basic_gens + decimal_gens] + \
                                        [[('a', RepeatSeqGen(ArrayGen(data_gen), length=3)),
                                          ('b', StringGen())] for data_gen in all_basic_gens + decimal_gens]

#grouping mutliple-level structs with arrays
_grpkey_nested_structs_with_array_basic_child = [[
    ('a', RepeatSeqGen(StructGen([
        ['aa', IntegerGen()],
        ['ab', ArrayGen(IntegerGen())]]),
        length=20)),
    ('b', IntegerGen()),
    ('c', NullGen())]]

_nan_zero_float_special_cases = [
    (float('nan'),  5.0),
    (NEG_FLOAT_NAN_MIN_VALUE, 5.0),
    (NEG_FLOAT_NAN_MAX_VALUE, 5.0),
    (POS_FLOAT_NAN_MIN_VALUE, 5.0),
    (POS_FLOAT_NAN_MAX_VALUE, 5.0),
    (float('0.0'),  5.0),
    (float('-0.0'), 5.0),
]

_grpkey_floats_with_nan_zero_grouping_keys = [
    ('a', RepeatSeqGen(FloatGen(nullable=(True, 10.0), special_cases=_nan_zero_float_special_cases), length=50)),
    ('b', IntegerGen(nullable=(True, 10.0))),
    ('c', LongGen())]

_nan_zero_double_special_cases = [
    (float('nan'),  5.0),
    (NEG_DOUBLE_NAN_MIN_VALUE, 5.0),
    (NEG_DOUBLE_NAN_MAX_VALUE, 5.0),
    (POS_DOUBLE_NAN_MIN_VALUE, 5.0),
    (POS_DOUBLE_NAN_MAX_VALUE, 5.0),
    (float('0.0'),  5.0),
    (float('-0.0'), 5.0),
]

_grpkey_doubles_with_nan_zero_grouping_keys = [
    ('a', RepeatSeqGen(DoubleGen(nullable=(True, 10.0), special_cases=_nan_zero_double_special_cases), length=50)),
    ('b', IntegerGen(nullable=(True, 10.0))),
    ('c', LongGen())]

# Schema for xfail cases
struct_gens_xfail = [
    _grpkey_floats_with_nulls_and_nans
]

# List of schemas with NaNs included
_init_list = [
    _longs_with_nulls,
    _longs_with_no_nulls,
    _grpkey_longs_with_nulls,
    _grpkey_dbls_with_nulls,
    _grpkey_floats_with_nulls,
    _grpkey_strings_with_nulls,
    _grpkey_strings_with_extra_nulls,
    _grpkey_nulls,
    _grpkey_floats_with_nulls_and_nans]

# grouping decimals with nulls
_decimals_with_nulls = [('a', DecimalGen()), ('b', DecimalGen()), ('c', DecimalGen())]

# grouping decimals with no nulls
_decimals_with_no_nulls = [
    ('a', DecimalGen(nullable=False)),
    ('b', DecimalGen(nullable=False)),
    ('c', DecimalGen(nullable=False))]

_init_list_with_decimals = _init_list + [
    _decimals_with_nulls, _decimals_with_no_nulls]

_std_variance_common_fp_gens = [
    [('a', RepeatSeqGen(IntegerGen(), length=20)),
        ('b', DoubleGen(min_exp=-200, max_exp=200, no_nans=True)),
        ('c', DoubleGen(min_exp=-200, max_exp=200, no_nans=True))],
    [('a', RepeatSeqGen(IntegerGen(), length=20)),
        ('b', FloatGen(no_nans=True)),
        ('c', FloatGen(no_nans=True))]]

_init_list_with_decimals_and_common_floats = (
    _init_list_with_decimals + _std_variance_common_fp_gens)

_std_variance_extreme_fp_gens = [
    [('a', RepeatSeqGen(IntegerGen(), length=20)),
        ('b', DoubleGen(no_nans=True)),
        ('c', DoubleGen(no_nans=True))],
    [('a', RepeatSeqGen(IntegerGen(), length=20)),
        ('b', FloatGen(no_nans=True)),
        ('c', FloatGen(no_nans=True))]]

# Used to test ANSI-mode fallback
_no_overflow_ansi_gens = [
    ByteGen(min_val = 1, max_val = 10, special_cases=[]),
    ShortGen(min_val = 1, max_val = 100, special_cases=[]),
    IntegerGen(min_val = 1, max_val = 1000, special_cases=[]),
    LongGen(min_val = 1, max_val = 3000, special_cases=[])]

_decimal_gen_36_5 = DecimalGen(precision=36, scale=5)
_decimal_gen_36_neg5 = DecimalGen(precision=36, scale=-5)
_decimal_gen_38_10 = DecimalGen(precision=38, scale=10)


def get_params(init_list, marked_params=[]):
    """
    A method to build the test inputs along with their passed in markers to allow testing
    specific params with their relevant markers. Right now it is used to parametrize _confs with
    allow_non_gpu which allows some operators to be enabled.
    However, this can be used with any list of params to the test.
    :arg init_list list of param values to be tested
    :arg marked_params A list of tuples of (params, list of pytest markers)
    Look at params_markers_for_confs as an example.
    """
    list = init_list.copy()
    for index in range(0, len(list)):
        for test_case, marks in marked_params:
            if list[index] == test_case:
                list[index] = pytest.param(list[index], marks=marks)
    return list


# Run these tests with in 5 modes, all on the GPU
_confs = [_float_conf, _float_smallbatch_conf, _float_conf_skipagg, _float_conf_final, _float_conf_partial]

# Pytest marker for list of operators allowed to run on the CPU,
# esp. useful in partial and final only modes.
# but this ends up allowing close to everything being off the GPU so I am not sure how
# useful this really is
_excluded_operators_marker = pytest.mark.allow_non_gpu(
    'HashAggregateExec', 'AggregateExpression', 'UnscaledValue', 'MakeDecimal',
    'AttributeReference', 'Alias', 'Sum', 'Count', 'Max', 'Min', 'Average', 'Cast',
    'StddevPop', 'StddevSamp', 'VariancePop', 'VarianceSamp',
    'NormalizeNaNAndZero', 'GreaterThan', 'Literal', 'If',
    'EqualTo', 'First', 'SortAggregateExec', 'Coalesce', 'IsNull', 'EqualNullSafe',
    'PivotFirst', 'GetArrayItem', 'ShuffleExchangeExec', 'HashPartitioning')

params_markers_for_confs = [
    (_float_conf_partial, [_excluded_operators_marker]),
    (_float_conf_final, [_excluded_operators_marker]),
    (_float_conf, [_excluded_operators_marker])
]

_grpkey_small_decimals = [
    ('a', RepeatSeqGen(DecimalGen(precision=7, scale=3, nullable=(True, 10.0)), length=50)),
    ('b', DecimalGen(precision=5, scale=2)),
    ('c', DecimalGen(precision=8, scale=3))]

_grpkey_big_decimals = [
    ('a', RepeatSeqGen(DecimalGen(precision=32, scale=10, nullable=(True, 10.0)), length=50)),
    ('b', DecimalGen(precision=20, scale=2)),
    ('c', DecimalGen(precision=36, scale=5))]

_grpkey_short_mid_decimals = [
    ('a', RepeatSeqGen(short_gen, length=50)),
    ('b', decimal_gen_64bit),
    ('c', decimal_gen_64bit)]

_grpkey_short_big_decimals = [
    ('a', RepeatSeqGen(short_gen, length=50)),
    ('b', decimal_gen_128bit),
    ('c', decimal_gen_128bit)]

# NOTE on older versions of Spark decimal 38 causes the CPU to crash
#  instead of detect overflows, we have versions of this for both
#  36 and 38 so we can get some coverage for old versions and full
# coverage for newer versions
_grpkey_short_very_big_decimals = [
    ('a', RepeatSeqGen(short_gen, length=50)),
    ('b', _decimal_gen_36_5),
    ('c', _decimal_gen_36_5)]

_grpkey_short_very_big_neg_scale_decimals = [
    ('a', RepeatSeqGen(short_gen, length=50)),
    ('b', _decimal_gen_36_neg5),
    ('c', _decimal_gen_36_neg5)]

# Only use negative values to avoid the potential to hover around an overflow
# as values are added and subtracted during the sum. Non-deterministic ordering
# of values from shuffle cannot guarantee overflow calculation is predictable
# when the sum can move in both directions as new partitions are aggregated.
_decimal_gen_sum_38_0 = DecimalGen(precision=38, scale=0, avoid_positive_values=True)
_decimal_gen_sum_38_neg10 = DecimalGen(precision=38, scale=-10, avoid_positive_values=True)

_grpkey_short_sum_full_decimals = [
    ('a', RepeatSeqGen(short_gen, length=50)),
    ('b', _decimal_gen_sum_38_0),
    ('c', _decimal_gen_sum_38_0)]

_grpkey_short_sum_full_neg_scale_decimals = [
    ('a', RepeatSeqGen(short_gen, length=50)),
    ('b', _decimal_gen_sum_38_neg10),
    ('c', _decimal_gen_sum_38_neg10)]


_init_list_with_decimalbig = _init_list + [
    _grpkey_small_decimals, _grpkey_big_decimals, _grpkey_short_mid_decimals,
    _grpkey_short_big_decimals, _grpkey_short_very_big_decimals,
    _grpkey_short_very_big_neg_scale_decimals]


#Any smaller precision takes way too long to process on the CPU
# or results in using too much memory on the GPU
@nightly_gpu_mem_consuming_case
@pytest.mark.parametrize('precision', [38, 37, 36, 35, 34, 33, 32, 31], ids=idfn)
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NOT_ANSI"])
def test_hash_reduction_decimal_near_overflow_sum(precision, ansi):
    constant = '9' * precision
    count = pow(10, 38 - precision)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.range(count)\
                .selectExpr("CAST('{}' as Decimal({}, 0)) as a".format(constant, precision))\
                .selectExpr("SUM(a)"),
        # This is set to 128m because of a number of other bugs that compound to having us
        # run out of memory in some setups. These should not happen in production, because
        # we really are just doing a really bad job at multiplying to get this result so
        # some optimizations are conspiring against us.
        conf = {'spark.rapids.sql.batchSizeBytes': '128m',
                'spark.sql.ansi.enabled': ansi})

#Any smaller precision takes way too long to process on the CPU
# or results in using too much memory on the GPU
@nightly_gpu_mem_consuming_case
@approximate_float
@pytest.mark.parametrize('precision', [
    # https://issues.apache.org/jira/browse/SPARK-39316 changed how divide works in 3.4.0
    # which made it so divide can work on larger ranges. For older Spark versions this test
    # just does not work for precision 38 and 37, even though the SUM does not overflow.
    pytest.param(38, marks=pytest.mark.skipif(not is_spark_340_or_later(), reason='overflow on older spark versions')),
    pytest.param(37, marks=pytest.mark.skipif(not is_spark_340_or_later(), reason='overflow on older spark versions')),
    36, 35], ids=idfn)
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NOT_ANSI"])
def test_hash_reduction_decimal_near_overflow_avg(precision, ansi):
    # This is not exactly the same as SUM because of the divide afterwards
    # The result will have a scale of 4, so we have to drop the precision accordingly
    constant = '9' * (precision - 4)
    count = pow(10, 38 - (precision - 4))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.range(count)\
                .selectExpr("CAST('{}' as Decimal({}, 0)) as a".format(constant, precision))\
                .selectExpr("AVG(a)"),
        # This is set to 128m because of a number of other bugs that compound to having us
        # run out of memory in some setups. These should not happen in production, because
        # we really are just doing a really bad job at multiplying to get this result so
        # some optimizations are conspiring against us.
        conf = {'spark.rapids.sql.batchSizeBytes': '128m',
                'spark.sql.ansi.enabled': ansi})

#Any smaller precision takes way too long to process on the CPU
# or results in using too much memory on the GPU
@nightly_gpu_mem_consuming_case
@pytest.mark.parametrize('precision', [38, 37, 36, 35, 34, 33, 32, 31], ids=idfn)
def test_hash_reduction_decimal_overflow_sum_no_ansi(precision):
    constant = '9' * precision
    count = pow(10, 38 - precision) + 1
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.range(count)\
                .selectExpr("CAST('{}' as Decimal({}, 0)) as a".format(constant, precision))\
                .selectExpr("SUM(a)"),
        # This is set to 128m because of a number of other bugs that compound to having us
        # run out of memory in some setups. These should not happen in production, because
        # we really are just doing a really bad job at multiplying to get this result so
        # some optimizations are conspiring against us.
        conf = {'spark.rapids.sql.batchSizeBytes': '128m',
                'spark.sql.ansi.enabled': False})

#Any smaller precision takes way too long to process on the CPU
# or results in using too much memory on the GPU
@nightly_gpu_mem_consuming_case
@pytest.mark.parametrize('precision', [38, 37, 36, 35], ids=idfn)
def test_hash_reduction_decimal_overflow_avg_no_ansi(precision):
    # This is not exactly the same as SUM because of the divide afterwards
    # The result will have a scale of 4, so we have to drop the precision accordingly 
    constant = '9' * (precision - 4)
    # Also spark is inconsistent on what it considers to be an overflow with avergae,
    # which is very different from SUM. A single partial map aggregation has to overflow for
    # it to count. If the overflow happens in the final aggregation, then it will just
    # do the divide. We are not 100% the same with this and may count the overflow
    # in cases that Spark does not, but technically should, because an overflow did happen
    # so we make sure we have 2 tasks and enough values to overflow both of them
    count = 2 * (pow(10, 38 - (precision - 4)) + 1)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.range(0, count, 1, 2)\
                .selectExpr("CAST('{}' as Decimal({}, 0)) as a".format(constant, precision))\
                .selectExpr("AVG(a)"),
        # This is set to 128m because of a number of other bugs that compound to having us
        # run out of memory in some setups. These should not happen in production, because
        # we really are just doing a really bad job at multiplying to get this result so
        # some optimizations are conspiring against us.
        conf = {'spark.rapids.sql.batchSizeBytes': '128m',
                'spark.sql.ansi.enabled': False})

#Any smaller precision takes way too long to process on the CPU
# or results in using too much memory on the GPU
@nightly_gpu_mem_consuming_case
@pytest.mark.parametrize('precision', [38, 37, 36, 35, 34, 33, 32, 31], ids=idfn)
def test_hash_reduction_decimal_overflow_sum_ansi(precision):
    constant = '9' * precision
    count = pow(10, 38 - precision) + 1
    assert_gpu_and_cpu_error(
        lambda spark: print(spark.range(count)
                .selectExpr("CAST('{}' as Decimal({}, 0)) as a".format(constant, precision))\
                .selectExpr("SUM(a)").collect()),
        # This is set to 128m because of a number of other bugs that compound to having us
        # run out of memory in some setups. These should not happen in production, because
        # we really are just doing a really bad job at multiplying to get this result so
        # some optimizations are conspiring against us.
        conf = {'spark.rapids.sql.batchSizeBytes': '128m',
                'spark.sql.ansi.enabled': True},
        error_message=re.compile(r'(overflow)|(NUMERIC_VALUE_OUT_OF_RANGE)|(ArithmeticException)', re.IGNORECASE))

#Any smaller precision takes way too long to process on the CPU
# or results in using too much memory on the GPU
@nightly_gpu_mem_consuming_case
@pytest.mark.parametrize('precision', [38, 37, 36, 35], ids=idfn)
def test_hash_reduction_decimal_overflow_avg_ansi(precision):
    # This is not exactly the same as SUM because of the divide afterwards
    # The result will have a scale of 4, so we have to drop the precision accordingly 
    constant = '9' * (precision - 4)
    # Also spark is inconsistent on what it considers to be an overflow with avergae,
    # which is very different from SUM. A single partial map aggregation has to overflow for
    # it to count. If the overflow happens in the final aggregation, then it will just
    # do the divide. We are not 100% the same with this and may count the overflow
    # in cases that Spark does not, but technically should, because an overflow did happen
    # so we make sure we have 2 tasks and enough values to overflow both of them
    count = 2 * (pow(10, 38 - (precision - 4)) + 1)
    assert_gpu_and_cpu_error(
        lambda spark: print(spark.range(0, count, 1, 2)
                .selectExpr("CAST('{}' as Decimal({}, 0)) as a".format(constant, precision))\
                .selectExpr("AVG(a)").collect()),
        # This is set to 128m because of a number of other bugs that compound to having us
        # run out of memory in some setups. These should not happen in production, because
        # we really are just doing a really bad job at multiplying to get this result so
        # some optimizations are conspiring against us.
        conf = {'spark.rapids.sql.batchSizeBytes': '128m',
                'spark.sql.ansi.enabled': True},
        error_message=re.compile(r'(overflow)|(NUMERIC_VALUE_OUT_OF_RANGE)|(ArithmeticException)', re.IGNORECASE))

#This only fails for the top 4 precisions. It could fail for more, but that might take a while
@nightly_gpu_mem_consuming_case
@pytest.mark.parametrize('precision', [38, 37, 36, 35], ids=idfn)
def test_hash_reduction_decimal_avg_too_large_ansi(precision):
    # This is not exactly the same as SUM because of the divide afterwards
    # The result will have a scale of 4, we want to validate that we both throw exceptions in this case
    constant = '9' * precision
    count = 1
    assert_gpu_and_cpu_error(
        lambda spark: print(spark.range(0, count, 1, 2)
                .selectExpr("CAST('{}' as Decimal({}, 0)) as a".format(constant, precision))\
                .selectExpr("AVG(a)").collect()),
        # This is set to 128m because of a number of other bugs that compound to having us
        # run out of memory in some setups. These should not happen in production, because
        # we really are just doing a really bad job at multiplying to get this result so
        # some optimizations are conspiring against us.
        conf = {'spark.rapids.sql.batchSizeBytes': '128m',
                'spark.sql.ansi.enabled': True},
        error_message=re.compile(r'(overflow)|(NUMERIC_VALUE_OUT_OF_RANGE)|(ArithmeticException)', re.IGNORECASE))

#This only fails for the top 4 precisions. It could fail for more, but that might take a while
@nightly_gpu_mem_consuming_case
@pytest.mark.parametrize('precision', [38, 37, 36, 35], ids=idfn)
def test_hash_reduction_decimal_avg_too_large(precision):
    # This is not exactly the same as SUM because of the divide afterwards
    # The result will have a scale of 4, we want to validate that we both throw exceptions in this case
    constant = '9' * precision
    count = 1
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.range(0, count, 1, 2)
                .selectExpr("CAST('{}' as Decimal({}, 0)) as a".format(constant, precision))\
                .selectExpr("AVG(a)"),
        # This is set to 128m because of a number of other bugs that compound to having us
        # run out of memory in some setups. These should not happen in production, because
        # we really are just doing a really bad job at multiplying to get this result so
        # some optimizations are conspiring against us.
        conf = {'spark.rapids.sql.batchSizeBytes': '128m',
                'spark.sql.ansi.enabled': False})

@pytest.mark.parametrize('data_gen', [_longs_with_nulls], ids=idfn)
@pytest.mark.parametrize('override_split_until_size', [None, 1], ids=idfn)
@pytest.mark.parametrize('override_batch_size_bytes', [None, 1], ids=idfn)
def test_hash_grpby_sum_count_action(data_gen, override_split_until_size,
                                     override_batch_size_bytes):
    # disable ANSI mode to avoid overflow errors on longs_with_nulls
    conf = {
        'spark.rapids.sql.test.overrides.splitUntilSize': override_split_until_size,
        'spark.sql.ansi.enabled': False
    }
    if override_batch_size_bytes is not None:
        conf["spark.rapids.sql.batchSizeBytes"] = override_batch_size_bytes

    assert_gpu_and_cpu_row_counts_equal(
        lambda spark: gen_df(spark, data_gen, length=100).groupby('a').agg(f.sum('b')),
        conf = conf
    )

@allow_non_gpu("SortAggregateExec", "SortExec", "ShuffleExchangeExec")
@ignore_order
@pytest.mark.parametrize('data_gen', _grpkey_nested_structs_with_array_basic_child + _grpkey_list_with_non_nested_children, ids=idfn)
def test_hash_grpby_list_min_max(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100).coalesce(1).groupby('a').agg(f.min(
            'b'), f.max('b')))

@pytest.mark.parametrize('data_gen', [_longs_with_nulls], ids=idfn)
def test_hash_reduction_sum_count_action(data_gen):
    # disable ANSI mode to avoid overflow errors on longs_with_nulls
    assert_gpu_and_cpu_row_counts_equal(
        lambda spark: gen_df(spark, data_gen, length=100).agg(f.sum('b')),
        conf = {'spark.sql.ansi.enabled': False}
    )

def _zero_column_reduction_aggs(plan):
    """GpuHashAggregate(keys=[], functions=[], output=[]) nodes -- the shape that produces
    zero-column batches."""
    return [node for node in collect_plan_nodes(plan)
            if node.getClass().getSimpleName() == "GpuHashAggregateExec"
            and node.groupingExpressions().isEmpty()
            and node.output().isEmpty()]

def _child_batch_counts(plan):
    """For each zero-column reduction aggregate, how many batches its child handed it."""
    counts = []
    for agg in _zero_column_reduction_aggs(plan):
        child = agg.children().apply(0)
        batches = plan_metric(child, "numOutputBatches")
        assert batches is not None, \
            "Expected a numOutputBatches metric on {}; is the metrics level high enough?:\n{}".format(
                child.getClass().getSimpleName(), plan)
        counts.append((child.getClass().getSimpleName(), batches))
    return counts

def _aggs_with_no_agg_functions(plan):
    """GpuHashAggregate nodes that have grouping keys but an empty aggregateExpressions.

    A GROUP BY with no aggregate functions is a distinct on the keys. aggModes is derived
    from aggregateExpressions, so it is empty here. GpuBaseAggregateMeta
    .allowNonFullyAggregatedOutput requires a Partial function, so this shape is never allowed
    to emit a key more than once: the modes alone cannot tell a pre-shuffle dedup from the
    terminal one, and the terminal dedup has no later aggregate to merge duplicates.
    """
    return [node for node in collect_plan_nodes(plan)
            if node.getClass().getSimpleName() == "GpuHashAggregateExec"
            and not node.groupingExpressions().isEmpty()
            and node.aggregateExpressions().isEmpty()]

def _assert_no_agg_functions_not_single_pass(expect_forced=False):
    """Plan assertion: the query still builds an aggregate with no aggregate functions, and
    that aggregate was kept off the single pass partial sort path.

    allowSinglePassAgg is the plan-level output of canUsePartialSortAgg, so this pins the
    eligibility decision directly. If the empty-modes case were allowed, allowSinglePassAgg
    would flip to True and the query would return duplicate rows.
    """
    def do_assert(cpu_plan, plan):
        aggs = _aggs_with_no_agg_functions(plan)
        assert aggs, \
            "Expected an aggregate with grouping keys and no aggregate functions in:\n{}".format(plan)
        for agg in aggs:
            assert not agg.allowSinglePassAgg(), \
                "Expected allowSinglePassAgg=False on the aggregate with no aggregate " \
                "functions:\n{}".format(plan)
            if expect_forced:
                # the force conf is set, so this also pins that the guard beats the conf
                assert agg.forceSinglePassAgg(), \
                    "Expected forceSinglePassAgg=True from the test conf:\n{}".format(plan)
    return do_assert

def _assert_zero_column_agg_batches(run_it, expect_multiple):
    """Run `run_it` under plan capture, then check that a zero-column reduction aggregate ran
    and, when `expect_multiple`, that it consumed 2+ batches.

    A single-batch query takes the `size == 1` early return in concatenateBatchesWithRetry.
    """
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        run_it()
        plans = callback.getResultsWithTimeout(10000)
    finally:
        callback.endCapture()
    counts = []
    for plan in plans:
        counts.extend(_child_batch_counts(callback.extractExecutedPlan(plan)))
    assert counts, "Expected a zero-column reduction aggregate in the captured plans:\n{}".format(
        "\n".join([str(plan) for plan in plans]))
    if expect_multiple:
        assert any(n >= 2 for (_, n) in counts), \
            "Expected a zero-column aggregate to consume 2+ batches, got {}".format(counts)

# numOutputBatches on a non-aggregate exec is a DEBUG-level metric (GpuExec's
# outputBatchesLevel), and collect_plan_nodes does not descend into AdaptiveSparkPlanExec,
# so both settings are needed for the plan assertions above to see the whole tree.
_plan_metric_conf = {'spark.rapids.sql.metrics.level': 'DEBUG',
                     'spark.sql.adaptive.enabled': False}

@pytest.mark.skipif(is_databricks_runtime(),
                    reason="Databricks plans this query without the aggregate under test")
@pytest.mark.parametrize('data_gen', [_longs_with_nulls], ids=idfn)
@pytest.mark.parametrize('override_batch_size_bytes', [None, 1], ids=idfn)
def test_hash_reduction_sum_count_action_batch_size(data_gen, override_batch_size_bytes):
    # Regression test: count() prunes sum('b') away, leaving a keyless aggregate with zero
    # columns. Its cross-batch merge must not crash on 2+ zero-column batches. See
    # GpuAggregateIterator.concatenateBatchesWithRetry / GpuColumnVector.from.
    #
    # override_batch_size_bytes=1 puts roughly one row in each batch, so these 100 rows reach
    # the partial aggregate as ~100 batches. At the default 1 GiB it is a single batch.
    #
    # Skipped on Databricks. A keyless aggregate always produces exactly one row, and
    # Databricks uses that to answer count() without running it: both the CPU and GPU plans
    # come back as
    #   HashAggregate(keys=[], functions=[count(1)]) +- Scan OneRowRelation
    # so the aggregate under test is not in the plan at all. Apache Spark 3.3, 3.5 and 4.0
    # keep the aggregate. Adding an always-true filter above it does not help: Databricks
    # simplifies the predicate away and then applies the same rewrite.
    # disable ANSI mode to avoid overflow errors on longs_with_nulls
    conf = {'spark.sql.ansi.enabled': False}
    conf.update(_plan_metric_conf)
    if override_batch_size_bytes is not None:
        conf["spark.rapids.sql.batchSizeBytes"] = override_batch_size_bytes
    _assert_zero_column_agg_batches(
        lambda: assert_gpu_and_cpu_row_counts_equal(
            lambda spark: gen_df(spark, data_gen, length=100).agg(f.sum('b')),
            conf = conf),
        override_batch_size_bytes is not None)

@pytest.mark.skipif(is_databricks_runtime(),
                    reason="Databricks plans this query without the aggregate under test")
@pytest.mark.parametrize('override_batch_size_bytes', [None, 1024], ids=idfn)
def test_hash_reduction_count_action_after_join(override_batch_size_bytes):
    # Regression test for the TPC-DS q97 shape: count() prunes the sums away, leaving
    # GpuHashAggregate(keys=[], functions=[], output=[]) directly above a join, with no
    # shuffle in between to coalesce its zero-column batches.
    #
    # batchSizeBytes is 1024 rather than 1: a 1-byte target also puts one row in every batch
    # of the join, which makes the test take minutes.
    #
    # AQE is off because collect_plan_nodes does not descend into QueryStageExec.
    # numOutputBatches is DEBUG-level on non-aggregate execs (GpuExec's outputBatchesLevel).
    #
    # Skipped on Databricks. A keyless aggregate always produces exactly one row, and
    # Databricks uses that to answer count() without running it: both the CPU and GPU plans
    # come back as
    #   HashAggregate(keys=[], functions=[count(1)]) +- Scan OneRowRelation
    # so the aggregate under test is not in the plan at all. Apache Spark 3.3, 3.5 and 4.0
    # keep the aggregate. Adding an always-true filter above it does not help: Databricks
    # simplifies the predicate away and then applies the same rewrite.
    conf = {'spark.sql.ansi.enabled': False,
            'spark.sql.autoBroadcastJoinThreshold': '-1',
            'spark.sql.adaptive.enabled': False,
            'spark.rapids.sql.metrics.level': 'DEBUG'}
    if override_batch_size_bytes is not None:
        conf["spark.rapids.sql.batchSizeBytes"] = override_batch_size_bytes

    def do_it(spark):
        a = spark.range(0, 2000, 1, 4).selectExpr("id as k", "id as v1")
        b = spark.range(0, 2000, 2, 4).selectExpr("id as k", "id as v2")
        return a.join(b, "k", "fullouter").agg(f.sum("v1"), f.sum("v2"))

    _assert_zero_column_agg_batches(
        lambda: assert_gpu_and_cpu_row_counts_equal(do_it, conf = conf),
        override_batch_size_bytes is not None)

@pytest.mark.parametrize('ansi', [False, True], ids=['NOT_ANSI', 'ANSI'])
def test_hash_reduction_after_filter_empties_files(spark_tmp_path, ansi):
    # input_file_name() keeps the plugin from coalescing the filter's output, so a file whose
    # rows all fail the filter reaches the aggregate as an empty batch. The modulo keeps Spark
    # from pushing the filter down to the Parquet reader, which would skip such a file by its
    # statistics. A count of the file name would become count(1) and drop it from the plan,
    # so this takes its max.
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(lambda spark: spark.range(0, 100, 1, 4)
                     .selectExpr('id', 'CAST(id AS DECIMAL(12, 2)) AS d')
                     .write.parquet(data_path))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path)
            .where('id % 100 >= 50')
            .selectExpr('d', 'input_file_name() AS f')
            .selectExpr('count(1)', 'sum(d)', 'avg(d)', 'max(f) IS NOT NULL'),
        conf={'spark.sql.ansi.enabled': ansi})

@pytest.mark.parametrize('override_batch_size_bytes', [None, 1], ids=idfn)
def test_distinct_zero_columns(override_batch_size_bytes):
    # Regression test for excluding empty aggregate modes from canUsePartialSortAgg
    # (GpuBaseAggregateMeta.allowNonFullyAggregatedOutput in GpuAggregateExec.scala).
    # Catalyst plans this as
    #   HashAggregate(keys=[0#x], functions=[], output=[])
    # -- a zero-column distinct() gets a literal 0 as its grouping key, so
    # groupingExpressions is non-empty while aggregateExpressions is empty, making aggModes
    # empty. Single pass partial sort agg deliberately emits non-fully-aggregated output and
    # relies on a downstream aggregate to merge it, which this terminal dedup does not have.
    # If the empty-modes case were allowed, the aggregate would take that path and the GPU
    # would return 1000 rows where the CPU returns 1.
    #
    # This checks wrong results, not the zero-column crash.
    conf = dict(_plan_metric_conf)
    if override_batch_size_bytes is not None:
        conf["spark.rapids.sql.batchSizeBytes"] = override_batch_size_bytes
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.range(0, 1000, 1, 1).select().distinct(),
        conf = conf,
        gpu_plan_assertion = _assert_no_agg_functions_not_single_pass()
    )

@pytest.mark.parametrize('data_gen', [_longs_with_nulls], ids=idfn)
@pytest.mark.parametrize('override_batch_size_bytes', [None, 1], ids=idfn)
def test_hash_grpby_literal_sum_count_action(data_gen, override_batch_size_bytes):
    # Coverage for a groupBy on a literal key. Catalyst does not fold the key away: the plan
    # keeps groupingExpressions=[1] and, once count() prunes sum('b'), aggregateExpressions=[]
    # -- the same shape as test_distinct_zero_columns, not a keyless reduction.
    #
    # This reproduces neither aggregate bug on its own: it does not set the force conf, and at
    # this size firstBatchHeuristic does not pick the single pass path.
    # disable ANSI mode to avoid overflow errors on longs_with_nulls
    conf = {'spark.sql.ansi.enabled': False}
    conf.update(_plan_metric_conf)
    if override_batch_size_bytes is not None:
        conf["spark.rapids.sql.batchSizeBytes"] = override_batch_size_bytes
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: gen_df(spark, data_gen, length=100).groupby(f.lit(1)).agg(
            f.sum('b')).groupBy().count(),
        conf = conf,
        gpu_plan_assertion = _assert_no_agg_functions_not_single_pass()
    )


@pytest.mark.parametrize('override_batch_size_bytes', [None, 1024], ids=idfn)
def test_hash_grpby_skewed_single_key_batch_size(override_batch_size_bytes):
    # Regression test for excluding empty aggregate modes from canUsePartialSortAgg, reached
    # through a grouped aggregate rather than a distinct(). count() prunes sum('id') away and
    # leaves
    #   HashAggregate(keys=[key], functions=[], output=[key])
    # so aggModes is empty. If the empty-modes case were allowed, the GPU would return 5 rows
    # where the CPU returns 1.
    #
    # DynamicGpuPartialAggregateIterator.singlePassSortedAgg sorts on the grouping key and
    # aggregates per batch with no cross-batch merge, assuming a group never spans two output
    # batches. GpuOutOfCoreSortIterator.mergeSortEnoughToOutput (GpuSortExec.scala) finalizes
    # rows into separate output batches as soon as global ordering is safe, regardless of
    # whether more rows with the same key are pending, so once one key's rows exceed the
    # target batch size each fragment is aggregated separately.
    #
    # firstBatchHeuristic normally avoids that path for real skewed data, so the test-only
    # spark.rapids.sql.agg.forceSinglePassPartialSort conf forces it directly.
    conf = {'spark.rapids.sql.agg.forceSinglePassPartialSort': True}
    conf.update(_plan_metric_conf)
    if override_batch_size_bytes is not None:
        conf["spark.rapids.sql.batchSizeBytes"] = override_batch_size_bytes
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.range(0, 200000).withColumn('key', f.lit(1)).groupby('key').agg(
            f.sum('id')).groupBy().count(),
        conf = conf,
        gpu_plan_assertion = _assert_no_agg_functions_not_single_pass(expect_forced=True)
    )

@ignore_order(local=True)
@validate_execs_in_gpu_plan('GpuHashAggregateExec')
@pytest.mark.parametrize('grouping', [[], ['g']], ids=['global', 'grouped'])
@pytest.mark.parametrize('shortcut_conf', [
    {'spark.rapids.sql.agg.skipAggPassReductionRatio': '0',
     'spark.rapids.sql.agg.singlePassPartialSortEnabled': 'false',
     'spark.rapids.sql.agg.forceSinglePassPartialSort': 'false'},
    {'spark.rapids.sql.agg.skipAggPassReductionRatio': '1',
     'spark.rapids.sql.agg.forceSinglePassPartialSort': 'true'}
], ids=['skip-pass', 'single-pass-sort'])
def test_count_distinct_with_sum_across_batches(grouping, shortcut_conf):
    # Regression test for #16925. On Apache Spark, a single COUNT(DISTINCT v) with a
    # non-distinct SUM is planned in four stages (AggUtils.planAggregateWithOneDistinct):
    #   1. keys=[g, v]  partial_sum                      {Partial}
    #   -- shuffle on (g, v) --
    #   2. keys=[g, v]  merge_sum                        {PartialMerge}
    #   3. keys=[g]     merge_sum, partial_count(v)      {PartialMerge, Partial}
    #   -- shuffle on g --
    #   4. keys=[g]     sum, count(distinct v)           {Final}
    # Stage 2 deduplicates (g, v) and stage 3 counts every row it receives, so stage 2 must
    # emit each (g, v) once. Skip-pass and single-pass partial sort both return per-batch
    # results without merging batches together, so if stage 2 used either one, a value seen in
    # two batches would be counted twice (cnt=6 instead of 3 here). Both cases set
    # batchSizeBytes=1 so stage 2 receives several batches; each case enables one shortcut and
    # disables the other, so either shortcut alone would fail the test.
    # Stages 1 and 3 may still use the shortcuts: stage 2 and stage 4 merge their output on
    # the same keys.
    def query(spark):
        # Both input partitions contain v = 0, 1, 2, so with one shuffle partition each
        # (g, v) key reaches stage 2 from two map outputs.
        df = spark.range(0, 6, 1, 2).selectExpr('id', 'id % 3 AS v')
        return df.withColumn('g', f.col('v') % 2).groupBy(*grouping).agg(
            f.countDistinct('v'), f.sum('id'))

    conf = {'spark.sql.shuffle.partitions': '1', 'spark.rapids.sql.batchSizeBytes': '1',
            'spark.sql.adaptive.enabled': 'false'}
    assert_gpu_and_cpu_are_equal_collect(query, conf=copy_and_update(conf, shortcut_conf))

# Make sure that we can do computation in the group by columns
@ignore_order
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NO_ANSI"])
def test_computation_in_grpby_columns(ansi):
    #We do not generate enough rows for the sum of a short to ever overflow
    conf = {'spark.rapids.sql.batchSizeBytes' : '250',
            'spark.sql.ansi.enabled': ansi}
    data_gen = [
            ('a', RepeatSeqGen(StringGen('a{1,20}'), length=50)),
            ('b', short_gen)]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen).groupby(f.substring(f.col('a'), 2, 10)).agg(f.sum('b')),
        conf = conf)

@shuffle_test
@approximate_float
@ignore_order
@incompat
@pytest.mark.parametrize('data_gen', _init_list_with_decimalbig, ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_grpby_sum(data_gen, conf):
    # disable ANSI mode to avoid possible overflow issues in some of the data gens
    new_conf = copy_and_update(conf, {'spark.sql.ansi.enabled': False})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100).groupby('a').agg(f.sum('b')),
        conf = new_conf)

@shuffle_test
@approximate_float
@ignore_order
@incompat
@pytest.mark.parametrize('data_gen', [_grpkey_short_sum_full_decimals, _grpkey_short_sum_full_neg_scale_decimals], ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_grpby_sum_full_decimal(data_gen, conf):
    # disable ANSI mode to avoid possible overflow issues in some of the data gens
    new_conf = copy_and_update(conf, {'spark.sql.ansi.enabled': False})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100).groupby('a').agg(f.sum('b')),
        conf = new_conf)

@approximate_float
@datagen_overrides(seed=0, reason="https://github.com/NVIDIA/spark-rapids/issues/9822")
@ignore_order
@incompat
@pytest.mark.parametrize('data_gen', numeric_gens + decimal_gens + [DecimalGen(precision=36, scale=5)], ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_reduction_sum(data_gen, conf):
    # disable ANSI mode to avoid possible overflow issues in some of the data gens
    new_conf = copy_and_update(conf, {'spark.sql.ansi.enabled': False})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, data_gen, length=100).selectExpr("SUM(a)"),
        conf = new_conf)

@approximate_float
@ignore_order
@incompat
@pytest.mark.parametrize('data_gen', numeric_gens + decimal_gens + [
    DecimalGen(precision=38, scale=0), DecimalGen(precision=38, scale=-10)], ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
@datagen_overrides(seed=0, permanent=True, reason='https://github.com/NVIDIA/spark-rapids/issues/9779')
def test_hash_reduction_sum_full_decimal(data_gen, conf):
    # disable ANSI mode to avoid possible overflow issues in some of the data gens
    new_conf = copy_and_update(conf, {'spark.sql.ansi.enabled': False})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, data_gen, length=100).selectExpr("SUM(a)"),
        conf = new_conf)

@approximate_float
@ignore_order
@incompat
@pytest.mark.parametrize('data_gen', _init_list + [_grpkey_short_mid_decimals,
    _grpkey_short_big_decimals, _grpkey_short_very_big_decimals, _grpkey_short_sum_full_decimals], ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_grpby_avg(data_gen, conf):
    new_conf = copy_and_update(conf, {# Many of these tests can overflow
        'spark.sql.ansi.enabled': False})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=200).groupby('a').agg(f.avg('b')),
        conf=new_conf
    )

@approximate_float
@ignore_order
@incompat
@pytest.mark.allow_non_gpu(
    'HashAggregateExec', 'AggregateExpression',
    'AttributeReference', 'Alias', 'Sum', 'Count', 'Max', 'Min', 'Average', 'Cast',
    'NormalizeNaNAndZero', 'GreaterThan', 'Literal', 'If',
    'EqualTo', 'First', 'SortAggregateExec')
@pytest.mark.parametrize('data_gen', [
    StructGen(children=[('a', int_gen), ('b', int_gen)],nullable=False,
        special_cases=[((None, None), 400.0), ((None, -1542301795), 100.0)])], ids=idfn)
@pytest.mark.xfail(condition=is_databricks104_or_later(), reason='https://github.com/NVIDIA/spark-rapids/issues/4963')
def test_hash_avg_nulls_partial_only(data_gen):
    conf = copy_and_update(_float_conf_partial, {})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=2).agg(f.avg('b')),
        conf=conf)

@approximate_float
@ignore_order
@incompat
@pytest.mark.parametrize('data_gen', _init_list_with_decimalbig, ids=idfn)
def test_intersect_all(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : gen_df(spark, data_gen, length=100).intersectAll(gen_df(spark, data_gen,
                                                                               length=100)))

@approximate_float
@ignore_order
@incompat
@pytest.mark.parametrize('data_gen', _init_list_with_decimalbig, ids=idfn)
def test_exceptAll(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : (gen_df(spark, data_gen, length=100)
                        .exceptAll(gen_df(spark, data_gen, length=100)
                        .filter('a != b'))),
        conf = {# disable ansi because a != b can insert a cast that can fail in ANSI mode
            'spark.sql.ansi.enabled': False,
                # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
                'spark.sql.adaptive.enabled': False})

@approximate_float
@ignore_order
@incompat
@pytest.mark.skipif(not is_spark_420_or_later(),
                    reason='SPARK-51262: fails in the Spark optimizer before 4.2.0')
# AQE may fold an empty set-operation result (e.g., _grpkey_nulls) to EmptyRelationExec.
@allow_non_gpu('EmptyRelationExec')
@pytest.mark.parametrize('op', ['exceptAll', 'intersectAll', 'subtract', 'intersect'])
@pytest.mark.parametrize('data_gen', _init_list_with_decimalbig, ids=idfn)
def test_set_op_after_drop_duplicates_subset(data_gen, op):
    def do_it(spark):
        # dropDuplicates(subset) rewrites to Aggregate(First(...)); use num_slices=1 for
        # deterministic first-row selection between CPU and GPU.
        left = gen_df(spark, data_gen, length=100, num_slices=1).dropDuplicates(['a'])
        zero = f.lit(0).cast(left.schema['b'].dataType)
        right = gen_df(spark, data_gen, length=100, num_slices=1).filter(f.col('b') > zero)
        return getattr(left, op)(right)
    assert_gpu_and_cpu_are_equal_collect(
        do_it,
        # Disable radix sort so CPU SortAggregate uses a stable sort before First.
        conf={'spark.sql.sort.enableRadixSort': False})

@ignore_order
@pytest.mark.skipif(not is_spark_420_or_later(),
                    reason='SPARK-51262: fails in the Spark optimizer before 4.2.0')
@pytest.mark.parametrize('case', [
    'same_relation_subtract',
    'rhs_drop_duplicates_exceptAll',
    'rhs_drop_duplicates_intersectAll',
    'both_sides_multi_col_exceptAll',
    'both_sides_multi_col_intersectAll',
])
def test_set_op_after_drop_duplicates_subset_variants(case):
    data_gen = _grpkey_longs_with_nulls
    def do_it(spark):
        base = gen_df(spark, data_gen, length=100, num_slices=1)
        if case == 'same_relation_subtract':
            # Same deduped relation on both sides exercises ReplaceExceptWithFilter.
            dedup = base.dropDuplicates(['a'])
            return dedup.subtract(dedup.filter('b > 0'))
        elif case == 'rhs_drop_duplicates_exceptAll':
            return base.unionAll(base).exceptAll(base.filter('b > 0').dropDuplicates(['a']))
        elif case == 'rhs_drop_duplicates_intersectAll':
            return base.unionAll(base).intersectAll(base.filter('b > 0').dropDuplicates(['a']))
        elif case == 'both_sides_multi_col_exceptAll':
            return base.dropDuplicates(['a', 'b']).exceptAll(
                base.filter('b > 0').dropDuplicates(['a', 'b']))
        else:
            return base.dropDuplicates(['a', 'b']).intersectAll(
                base.filter('b > 0').dropDuplicates(['a', 'b']))
    assert_gpu_and_cpu_are_equal_collect(
        do_it,
        conf={'spark.sql.sort.enableRadixSort': False})

# Spark fails to sort some decimal values due to overflow when calculating the sorting prefix.
# See https://issues.apache.org/jira/browse/SPARK-40129
# Since pivot orders by value, avoid generating these extreme values for this test.
_pivot_gen_128bit = DecimalGen(precision=20, scale=2, special_cases=[])
_pivot_big_decimals = [
    ('a', RepeatSeqGen(DecimalGen(precision=32, scale=10, nullable=(True, 10.0)), length=50)),
    ('b', _pivot_gen_128bit),
    ('c', DecimalGen(precision=36, scale=5))]
_pivot_short_big_decimals = [
    ('a', RepeatSeqGen(short_gen, length=50)),
    ('b', _pivot_gen_128bit),
    ('c', decimal_gen_128bit)]

_pivot_gens_with_decimals = _init_list + [
    _grpkey_small_decimals, _pivot_big_decimals, _grpkey_short_mid_decimals,
    _pivot_short_big_decimals, _grpkey_short_very_big_decimals,
    _grpkey_short_very_big_neg_scale_decimals]


@approximate_float
@ignore_order(local=True)
@incompat
@pytest.mark.parametrize('data_gen', _pivot_gens_with_decimals, ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_grpby_pivot(data_gen, conf):
    # disable ANSI mode to avoid overflow in some cases of SUM
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
            .groupby('a')
            .pivot('b')
            .agg(f.sum('c')),
        conf = copy_and_update(conf, {'spark.sql.ansi.enabled': False}))


@pytest.mark.skipif(not is_spark_420_or_later(),
                    reason='collation-aware PivotFirst is fixed in Spark 4.2')
@pytest.mark.parametrize('collation', ['UNICODE', 'UTF8_LCASE', 'UNICODE_CI'])
@allow_non_gpu('ProjectExec', 'Collate', 'ResolvedCollation', 'HashAggregateExec',
               'SortAggregateExec', 'SortExec', 'PivotFirst', 'AggregateExpression',
               'Alias', 'GetArrayItem', 'Literal', 'ShuffleExchangeExec', 'HashPartitioning')
def test_hash_grpby_pivot_collation_fallback(collation):
    def do_pivot(spark):
        spark.createDataFrame(
            [(1, 'SALES', 100), (1, 'sales', 50), (1, None, 20)],
            ['emp_id', 'dept', 'amount']).createOrReplaceTempView('collation_pivot_input')
        df = spark.sql(
            f"""
            SELECT * FROM (
              SELECT emp_id, COLLATE(dept, '{collation}') AS dept, amount
              FROM collation_pivot_input
            )
            PIVOT (SUM(amount) FOR dept IN ('sales' AS sales))
            """)
        explain = spark.sparkContext._jvm.com.nvidia.spark.rapids.ExplainPlan \
            .explainPotentialGpuPlan(df._jdf, 'ALL')
        assert ('PivotFirst does not support non-UTF8_BINARY string collations on the GPU'
                in explain)
        return df

    assert_gpu_fallback_collect(
        do_pivot,
        'PivotFirst',
        conf={'spark.sql.adaptive.enabled': False})


@approximate_float
@ignore_order(local=True)
@incompat
@pytest.mark.parametrize('data_gen', _init_list, ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_multiple_grpby_pivot(data_gen, conf):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
            .groupby('a','b')
            .pivot('b')
            .agg(f.min('c'), f.max('c')),
        conf=copy_and_update(conf, {}))

@approximate_float
@ignore_order(local=True)
@incompat
@pytest.mark.parametrize('data_gen', _init_list, ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_reduction_pivot(data_gen, conf):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
            .groupby()
            .pivot('b')
            .agg(f.max('c')),
        conf = copy_and_update(conf, {}))

@approximate_float
@ignore_order(local=True)
@allow_non_gpu('HashAggregateExec', 'PivotFirst', 'AggregateExpression', 'Alias', 'GetArrayItem',
        'Literal', 'ShuffleExchangeExec', 'HashPartitioning', 'NormalizeNaNAndZero')
@incompat
@pytest.mark.parametrize('data_gen', [_grpkey_floats_with_nulls_and_nans], ids=idfn)
def test_hash_pivot_groupby_duplicates_fallback(data_gen):
    # PivotFirst will not work on the GPU when pivot_values has duplicates
    assert_gpu_fallback_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
            .groupby('a')
            .pivot('b', ['10.0', '10.0'])
            .agg(f.min('c')),
        "PivotFirst",
        conf=copy_and_update(
            _float_conf,
            {# The CPU fails in ANSI mode for this test with an array index access
             'spark.sql.ansi.enabled': False,
             # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
             'spark.sql.adaptive.enabled': False}) )

_repeat_agg_column_for_collect_op = [
    RepeatSeqGen(BooleanGen(), length=15),
    RepeatSeqGen(IntegerGen(), length=15),
    RepeatSeqGen(LongGen(), length=15),
    RepeatSeqGen(ShortGen(), length=15),
    RepeatSeqGen(DateGen(), length=15),
    RepeatSeqGen(TimestampGen(), length=15),
    RepeatSeqGen(ByteGen(), length=15),
    RepeatSeqGen(StringGen(), length=15),
    RepeatSeqGen(FloatGen(), length=15),
    RepeatSeqGen(DoubleGen(), length=15),
    RepeatSeqGen(DecimalGen(precision=8, scale=3), length=15),
    # case to verify the NAN_UNEQUAL strategy
    RepeatSeqGen(FloatGen().with_special_case(math.nan, 200.0), length=5),
]

_full_repeat_agg_column_for_collect_op = [
    RepeatSeqGen(_decimal_gen_38_10, length=15)
]

_gen_data_for_collect_op = [[
    ('a', RepeatSeqGen(LongGen(), length=20)),
    ('b', value_gen),
    ('c', UniqueLongGen())] for value_gen in _repeat_agg_column_for_collect_op]

_full_gen_data_for_collect_op = _gen_data_for_collect_op + [[
    ('a', RepeatSeqGen(LongGen(), length=20)),
    ('b', value_gen),
    ('c', UniqueLongGen())] for value_gen in _full_repeat_agg_column_for_collect_op]

_repeat_agg_column_for_collect_list_op = [
        RepeatSeqGen(ArrayGen(int_gen), length=15),
        RepeatSeqGen(all_basic_struct_gen, length=15),
        RepeatSeqGen(StructGen([['c0', all_basic_struct_gen]]), length=15)]

_gen_data_for_collect_list_op = _full_gen_data_for_collect_op + [[
    ('a', RepeatSeqGen(LongGen(), length=20)),
    ('b', value_gen)] for value_gen in _repeat_agg_column_for_collect_list_op]

_repeat_agg_column_for_collect_set_op = [
    RepeatSeqGen(all_basic_struct_gen, length=15),
    RepeatSeqGen(StructGen([
        ['c0', all_basic_struct_gen], ['c1', int_gen]]), length=15)]

# data generating for collect_set based-nested Struct[Array] types
_repeat_agg_column_for_collect_set_op_nested = [
    RepeatSeqGen(struct_array_gen, length=15),
    RepeatSeqGen(StructGen([
        ['c0', struct_array_gen], ['c1', int_gen]]), length=15),
    RepeatSeqGen(ArrayGen(all_basic_struct_gen), length=15)]

_array_of_array_gen = [RepeatSeqGen(ArrayGen(sub_gen), length=15) for sub_gen in single_level_array_gens]

_gen_data_for_collect_set_op = [[
    ('a', RepeatSeqGen(LongGen(), length=20)),
    ('b', value_gen)] for value_gen in _repeat_agg_column_for_collect_set_op]

_gen_data_for_collect_set_op_nested = [[
    ('a', RepeatSeqGen(LongGen(), length=20)),
    ('b', value_gen)] for value_gen in _repeat_agg_column_for_collect_set_op_nested + _array_of_array_gen]

_all_basic_gens_with_all_nans_cases = all_basic_gens + [SetValuesGen(t, [math.nan, None]) for t in [FloatType(), DoubleType()]]

@ignore_order(local=True)
# COUNT does not care about ANSI mode or not, but include a few tests
# to future proof them
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NO_ANSI"])
@pytest.mark.parametrize('data_gen', [decimal_gen_128bit], ids=idfn)
def test_decimal128_count_reduction(data_gen, ansi):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, data_gen).selectExpr('count(a)'),
        conf = {'spark.sql.ansi.enabled': ansi})

@ignore_order(local=True)
# COUNT does not care about ANSI more or not, but include a few tests
# to future proof them
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NO_ANSI"])
@pytest.mark.parametrize('data_gen', [decimal_gen_128bit], ids=idfn)
def test_decimal128_count_group_by(data_gen, ansi):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: two_col_df(spark, byte_gen, data_gen)
            .groupby('a')
            .agg(f.count('b')),
        conf = {'spark.sql.ansi.enabled': ansi})

# very simple test for just a min/max on decimals 128 values until we can support more with them
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', [decimal_gen_128bit], ids=idfn)
def test_decimal128_min_max_reduction(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, data_gen).selectExpr('min(a)', 'max(a)'))

# very simple test for just a min/max on decimals 128 values until we can support more with them
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', [decimal_gen_128bit], ids=idfn)
def test_decimal128_min_max_group_by(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: two_col_df(spark, byte_gen, data_gen)
            .groupby('a')
            .agg(f.min('b'), f.max('b')))

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', _all_basic_gens_with_all_nans_cases, ids=idfn)
def test_min_max_group_by(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: two_col_df(spark, byte_gen, data_gen)
            .groupby('a')
            .agg(f.min('b'), f.max('b')))

# To avoid ordering issues with collect_list, sorting the arrays that are returned.
# NOTE: sorting the arrays locally, because sort_array() does not yet
# support sorting certain nested/arbitrary types on the GPU
# See https://github.com/NVIDIA/spark-rapids/issues/3715
# and https://github.com/rapidsai/cudf/issues/11222
@allow_non_gpu("ProjectExec", *non_utc_allow)
@ignore_order(local=True, arrays=["blist"])
@pytest.mark.parametrize('data_gen', _gen_data_for_collect_list_op, ids=idfn)
@pytest.mark.parametrize('use_obj_hash_agg', [True, False], ids=idfn)
def test_hash_groupby_collect_list(data_gen, use_obj_hash_agg):
    def doit(spark):
        return gen_df(spark, data_gen, length=100)\
            .groupby('a')\
            .agg(f.collect_list('b').alias("blist"))
    assert_gpu_and_cpu_are_equal_collect(
        doit,
        conf={'spark.sql.execution.useObjectHashAggregateExec': str(use_obj_hash_agg).lower()})


@pytest.mark.skipif(not is_spark_420_or_later(),
                    reason='collect_list/array_agg RESPECT NULLS is introduced in Spark 4.2')
@allow_non_gpu("ProjectExec")
@ignore_order(local=True)
@pytest.mark.parametrize('use_obj_hash_agg', [True, False], ids=idfn)
def test_hash_groupby_collect_list_respect_nulls(use_obj_hash_agg):
    def doit(spark):
        return spark.sql("""
            SELECT a,
                   sort_array(collect_list(b) RESPECT NULLS) AS respect_list,
                   sort_array(array_agg(b) RESPECT NULLS) AS respect_array
            FROM VALUES
                (1, 1),
                (1, NULL),
                (1, 3),
                (2, NULL),
                (2, 5)
            AS tab(a, b)
            GROUP BY a
        """)

    assert_gpu_and_cpu_are_equal_collect(
        doit,
        conf={'spark.sql.execution.useObjectHashAggregateExec': str(use_obj_hash_agg).lower()})


@pytest.mark.skipif(not is_spark_420_or_later(),
                    reason='collect_set RESPECT NULLS is introduced in Spark 4.2')
@allow_non_gpu("ProjectExec")
@ignore_order(local=True)
@pytest.mark.parametrize('use_obj_hash_agg', [True, False], ids=idfn)
def test_hash_groupby_collect_set_respect_nulls(use_obj_hash_agg):
    def doit(spark):
        return spark.sql("""
            SELECT a,
                   sort_array(collect_set(b) IGNORE NULLS) AS ignore_set,
                   sort_array(collect_set(b) RESPECT NULLS) AS respect_set
            FROM VALUES
                (1, 1),
                (1, NULL),
                (1, 1),
                (1, NULL),
                (2, NULL),
                (2, 5)
            AS tab(a, b)
            GROUP BY a
        """)

    assert_gpu_and_cpu_are_equal_collect(
        doit,
        conf={'spark.sql.execution.useObjectHashAggregateExec': str(use_obj_hash_agg).lower()})


@ignore_order(local=True)
@pytest.mark.parametrize('use_obj_hash_agg', [True, False], ids=idfn)
def test_hash_groupby_collect_list_of_maps(use_obj_hash_agg):
    gens = [("a", RepeatSeqGen(LongGen(), length=20)), ("b", simple_string_to_string_map_gen)]
    def doit(spark):
        df = gen_df(spark, gens, length=100) \
            .groupby('a') \
            .agg(f.collect_list('b').alias("blist"))
        # Spark cannot sort maps, so explode the list back into rows. Yes, this is essentially
        # testing whether after a collect_list we can get back to the original dataframe with
        # an explode.
        return spark.createDataFrame(df.rdd, schema=df.schema).select("a", f.explode("blist"))
    assert_gpu_and_cpu_are_equal_collect(
        doit,
        conf={'spark.sql.execution.useObjectHashAggregateExec': str(use_obj_hash_agg).lower()})


@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', _full_gen_data_for_collect_op, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_groupby_collect_set(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
            .groupby('a')
            .agg(f.sort_array(f.collect_set('b')), f.count('b')))


@ignore_order(local=True)
def test_object_hash_groupby_collect_set_and_max_long_many_groups():
    """Regression for a list aggregation buffer adjacent to a long scalar buffer."""
    def do_it(spark):
        aggregated = spark.range(2_000_000, numPartitions=64) \
            .selectExpr("id AS key", "IF((id & 1) = 0, 1L, 3L) AS season") \
            .groupby("key") \
            .agg(f.collect_set("season").alias("seasons"),
                 f.max("season").alias("max_season"))

        return aggregated.selectExpr(
            "sum(max_season) AS max_sum", "sum(size(seasons)) AS size_sum")

    assert_gpu_and_cpu_are_equal_collect(
        do_it,
        conf={
            'spark.sql.adaptive.enabled': 'true',
            'spark.sql.execution.useObjectHashAggregateExec': 'true'
        })

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', _gen_data_for_collect_set_op, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_groupby_collect_set_on_nested_type(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
            .groupby('a')
            .agg(f.sort_array(f.collect_set('b'))))


# NOTE: sorting the arrays locally, because sort_array() does not yet
# support sorting certain nested/arbitrary types on the GPU
# See https://github.com/NVIDIA/spark-rapids/issues/3715
# and https://github.com/rapidsai/cudf/issues/11222
@ignore_order(local=True, arrays=["collect_set"])
@allow_non_gpu("ProjectExec", *non_utc_allow)
@pytest.mark.parametrize('data_gen', _gen_data_for_collect_set_op_nested, ids=idfn)
def test_hash_groupby_collect_set_on_nested_array_type(data_gen):
    conf = copy_and_update(_float_conf, {
        "spark.rapids.sql.castFloatToString.enabled": "true",
    })

    def do_it(spark):
        return gen_df(spark, data_gen, length=100)\
            .groupby('a')\
            .agg(f.collect_set('b').alias("collect_set"))

    assert_gpu_and_cpu_are_equal_collect(do_it, conf=conf)


@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', _full_gen_data_for_collect_op, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_reduction_collect_set(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
            .agg(f.sort_array(f.collect_set('b')), f.count('b')))


@pytest.mark.skipif(not is_spark_420_or_later(),
                    reason='collect_set RESPECT NULLS is introduced in Spark 4.2')
@allow_non_gpu("ProjectExec")
@ignore_order(local=True)
def test_hash_reduction_collect_set_respect_nulls():
    def doit(spark):
        return spark.sql("""
            SELECT
                sort_array(collect_set(i) IGNORE NULLS) AS ignore_int,
                sort_array(collect_set(i) RESPECT NULLS) AS respect_int,
                sort_array(collect_set(d) IGNORE NULLS) AS ignore_double,
                sort_array(collect_set(d) RESPECT NULLS) AS respect_double,
                sort_array(collect_set(CAST(NULL AS INT)) IGNORE NULLS) AS ignore_all_null,
                sort_array(collect_set(CAST(NULL AS INT)) RESPECT NULLS) AS respect_all_null
            FROM VALUES
                (CAST(1 AS INT), CAST(1.0 AS DOUBLE)),
                (CAST(NULL AS INT), CAST(NULL AS DOUBLE)),
                (CAST(1 AS INT), CAST('NaN' AS DOUBLE)),
                (CAST(NULL AS INT), CAST('NaN' AS DOUBLE)),
                (CAST(2 AS INT), CAST(2.0 AS DOUBLE))
            AS tab(i, d)
        """)

    assert_gpu_and_cpu_are_equal_collect(doit)


@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', _gen_data_for_collect_set_op, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_reduction_collect_set_on_nested_type(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
            .agg(f.sort_array(f.collect_set('b'))))


# NOTE: sorting the arrays locally, because sort_array() does not yet
# support sorting certain nested/arbitrary types on the GPU
# See https://github.com/NVIDIA/spark-rapids/issues/3715
# and https://github.com/rapidsai/cudf/issues/11222
@ignore_order(local=True, arrays=["collect_set"])
@allow_non_gpu("ProjectExec", *non_utc_allow)
@pytest.mark.parametrize('data_gen', _gen_data_for_collect_set_op_nested, ids=idfn)
def test_hash_reduction_collect_set_on_nested_array_type(data_gen):
    conf = copy_and_update(_float_conf, {
        "spark.rapids.sql.castFloatToString.enabled": "true",
    })

    def do_it(spark):
        return gen_df(spark, data_gen, length=100)\
            .agg(f.collect_set('b').alias("collect_set"))

    assert_gpu_and_cpu_are_equal_collect(do_it, conf=conf)


@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', _full_gen_data_for_collect_op, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_groupby_collect_with_single_distinct(data_gen):
    # test collect_ops with other distinct aggregations
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
            .groupby('a')
            .agg(f.sort_array(f.collect_list('b')),
                 f.sort_array(f.collect_set('b')),
                 f.countDistinct('c'),
                 f.count('c')))


def hash_groupby_single_distinct_collect_impl(data_gen, conf):
    sql = """select a,
                    sort_array(collect_list(distinct b)),
                    sort_array(collect_set(distinct b))
            from tbl group by a"""
    assert_gpu_and_cpu_are_equal_sql(
        df_fun=lambda spark: gen_df(spark, data_gen, length=100),
        table_name="tbl", sql=sql, conf=conf)

    # test distinct collect with nonDistinct aggregations
    sql = """select a,
                    sort_array(collect_list(distinct b)),
                    sort_array(collect_set(b)),
                    count(distinct b),
                    count(c)
            from tbl group by a"""
    assert_gpu_and_cpu_are_equal_sql(
        df_fun=lambda spark: gen_df(spark, data_gen, length=100),
        table_name="tbl", sql=sql, conf=conf)

# TODO LOOK AT collect_list and collect_set for ANSI, because these tests should not
# work if they do need ANSI
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', _gen_data_for_collect_op, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_groupby_single_distinct_collect(data_gen):
    """
    Tests distinct collect, with ANSI disabled.
    The corresponding ANSI-enabled condition is tested in
    test_hash_groupby_single_distinct_collect_ansi_enabled
    """
    ansi_disabled_conf = {'spark.sql.ansi.enabled': False}
    hash_groupby_single_distinct_collect_impl(data_gen=data_gen, conf=ansi_disabled_conf)


@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', [_gen_data_for_collect_op[0]], ids=idfn)
@allow_non_gpu(*non_utc_allow)
@allow_non_gpu('ObjectHashAggregateExec', 'ShuffleExchangeExec')
def test_hash_groupby_single_distinct_collect_ansi_enabled(data_gen):
    """
    Tests distinct collect, with ANSI enabled.
    Enabling ANSI mode causes the plan to include ObjectHashAggregateExec, which runs on CPU.
    """
    hash_groupby_single_distinct_collect_impl(data_gen=data_gen,
                                              conf=copy_and_update(ansi_enabled_conf, {}))


@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', _gen_data_for_collect_op, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_groupby_collect_with_multi_distinct(data_gen):
    def spark_fn(spark_session):
        return gen_df(spark_session, data_gen, length=100).groupby('a').agg(
            f.sort_array(f.collect_list('b')),
            f.sort_array(f.collect_set('b')),
            f.countDistinct('b'),
            f.countDistinct('c'))
    assert_gpu_and_cpu_are_equal_collect(spark_fn)

_replace_modes_non_distinct = [
    # Spark: GPU(Final) -> CPU(Partial)
    # Databricks runtime: GPU(Complete)
    'final|complete',
    # Spark: CPU(Final) -> GPU(Partial)
    # Databricks runtime: CPU(Complete)
    'partial',
]
@ignore_order(local=True)
@allow_non_gpu('ObjectHashAggregateExec', 'SortAggregateExec',
               'ShuffleExchangeExec', 'HashPartitioning', 'SortExec',
               'SortArray', 'Alias', 'Literal', 'Count', 'CollectList', 'CollectSet',
               'AggregateExpression', 'ProjectExec', *non_utc_allow)
@pytest.mark.parametrize('data_gen', _full_gen_data_for_collect_op, ids=idfn)
@pytest.mark.parametrize('replace_mode', _replace_modes_non_distinct, ids=idfn)
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
@pytest.mark.parametrize('use_obj_hash_agg', ['false', 'true'], ids=idfn)
def test_hash_groupby_collect_partial_replace_fallback(data_gen,
                                                       replace_mode,
                                                       aqe_enabled,
                                                       use_obj_hash_agg):
    conf = {'spark.rapids.sql.hashAgg.replaceMode': replace_mode,
            'spark.sql.adaptive.enabled': aqe_enabled,
            'spark.sql.execution.useObjectHashAggregateExec': use_obj_hash_agg}

    cpu_clz, gpu_clz = ['CollectList', 'CollectSet'], ['GpuCollectList', 'GpuCollectSet']
    exist_clz, non_exist_clz = [], []
    # For aggregations without distinct, Databricks runtime removes the partial Aggregate stage (
    # map-side combine). There only exists an AggregateExec in Databricks runtimes. So, we need to
    # set the expected exist_classes according to runtime.
    if is_databricks_runtime():
        if replace_mode == 'partial':
            exist_clz, non_exist_clz = cpu_clz, gpu_clz
        else:
            exist_clz, non_exist_clz = gpu_clz, cpu_clz
    else:
        exist_clz = cpu_clz + gpu_clz

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: gen_df(spark, data_gen, length=100)
            .groupby('a')
            .agg(f.sort_array(f.collect_list('b')), f.sort_array(f.collect_set('b'))),
        exist_classes=','.join(exist_clz),
        non_exist_classes=','.join(non_exist_clz),
        conf=conf)


@pytest.mark.skipif(not is_spark_420_or_later(),
                    reason='collect_set float/double bit-key buffers and RESPECT NULLS need Spark 4.2+')
@ignore_order(local=True)
@allow_non_gpu('ObjectHashAggregateExec', 'SortAggregateExec',
               'ShuffleExchangeExec', 'HashPartitioning', 'SortExec',
               'SortArray', 'Alias', 'Literal', 'CollectSet',
               'AggregateExpression', 'ProjectExec', 'Cast', *non_utc_allow)
@pytest.mark.parametrize('replace_mode', _replace_modes_non_distinct, ids=idfn)
@pytest.mark.parametrize('fp_type', ['FLOAT', 'DOUBLE'], ids=idfn)
def test_hash_groupby_collect_partial_replace_respect_nulls_float_double(replace_mode, fp_type):
    """Mixed CPU/GPU CollectSet for Float/Double with IGNORE/RESPECT NULLS on Spark 4.2+."""
    conf = {'spark.rapids.sql.hashAgg.replaceMode': replace_mode,
            'spark.sql.adaptive.enabled': 'false',
            'spark.sql.execution.useObjectHashAggregateExec': 'false'}

    cpu_clz, gpu_clz = ['CollectSet'], ['GpuCollectSet']
    if is_databricks_runtime():
        if replace_mode == 'partial':
            exist_clz, non_exist_clz = cpu_clz, gpu_clz
        else:
            exist_clz, non_exist_clz = gpu_clz, cpu_clz
    else:
        exist_clz = cpu_clz + gpu_clz
        non_exist_clz = []

    # Mixed-null and all-null groups exercise containsNull on the Spark 4.2 bit-key buffer.
    sql = f"""
        SELECT a,
               sort_array(collect_set(b) IGNORE NULLS) AS ignore_set,
               sort_array(collect_set(b) RESPECT NULLS) AS respect_set
        FROM VALUES
            (1, CAST(1.0 AS {fp_type})),
            (1, CAST(NULL AS {fp_type})),
            (1, CAST(1.0 AS {fp_type})),
            (1, CAST(NULL AS {fp_type})),
            (2, CAST(NULL AS {fp_type})),
            (2, CAST(NULL AS {fp_type})),
            (3, CAST(5.0 AS {fp_type})),
            (3, CAST(NULL AS {fp_type}))
        AS tab(a, b)
        GROUP BY a
    """

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.sql(sql),
        exist_classes=','.join(exist_clz),
        non_exist_classes=','.join(non_exist_clz),
        conf=conf)


@pytest.mark.skipif(not is_spark_420_or_later(),
                    reason='collect_set float/double normalized bit-key buffers need Spark 4.2+')
@ignore_order(local=True)
@allow_non_gpu('ObjectHashAggregateExec', 'SortAggregateExec',
               'ShuffleExchangeExec', 'HashPartitioning', 'SortExec',
               'SortArray', 'Alias', 'Literal', 'CollectSet',
               'AggregateExpression', 'ProjectExec', 'Cast', *non_utc_allow)
@pytest.mark.parametrize('replace_mode', _replace_modes_non_distinct, ids=idfn)
@pytest.mark.parametrize('fp_type', ['FLOAT', 'DOUBLE'], ids=idfn)
def test_hash_groupby_collect_partial_replace_float_double_edge_cases(replace_mode, fp_type):
    """Deterministic +0/-0/NaN/inf/null CollectSet round-trip across mixed CPU/GPU stages."""
    conf = {'spark.rapids.sql.hashAgg.replaceMode': replace_mode,
            'spark.sql.adaptive.enabled': 'false',
            'spark.sql.execution.useObjectHashAggregateExec': 'false'}

    cpu_clz, gpu_clz = ['CollectSet'], ['GpuCollectSet']
    if is_databricks_runtime():
        if replace_mode == 'partial':
            exist_clz, non_exist_clz = cpu_clz, gpu_clz
        else:
            exist_clz, non_exist_clz = gpu_clz, cpu_clz
    else:
        exist_clz = cpu_clz + gpu_clz
        non_exist_clz = []

    # Put +0, -0, multiple NaN payloads, +/-inf and null in the same group so
    # normalization/dedup is forced rather than relying on RepeatSeqGen sampling.
    sql = f"""
        SELECT a, sort_array(collect_set(b)) AS s
        FROM VALUES
            (1, CAST(0.0 AS {fp_type})),
            (1, CAST(-0.0 AS {fp_type})),
            (1, CAST('NaN' AS {fp_type})),
            (1, CAST('NaN' AS {fp_type})),
            (1, CAST('Infinity' AS {fp_type})),
            (1, CAST('-Infinity' AS {fp_type})),
            (1, CAST(NULL AS {fp_type})),
            (1, CAST(1.5 AS {fp_type})),
            (2, CAST(NULL AS {fp_type})),
            (2, CAST(NULL AS {fp_type}))
        AS tab(a, b)
        GROUP BY a
    """

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.sql(sql),
        exist_classes=','.join(exist_clz),
        non_exist_classes=','.join(non_exist_clz),
        conf=conf)


@pytest.mark.skipif(not is_spark_420_or_later(),
                    reason='collect_set float/double normalized bit-key buffers need Spark 4.2+')
@ignore_order(local=True)
@allow_non_gpu('ProjectExec', 'Cast', *non_utc_allow)
@pytest.mark.parametrize('fp_type', ['FLOAT', 'DOUBLE'], ids=idfn)
def test_hash_reduction_collect_set_float_double_empty(fp_type):
    """Empty typed Float/Double collect_set must return an empty array, not null."""
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql(f"""
            SELECT sort_array(collect_set(b)) AS s
            FROM VALUES (CAST(1.0 AS {fp_type})) AS tab(b)
            WHERE 1 = 0
        """))


# The special case is to test when the physical plan is being re-written due to the re-optimize
# of AQE taking effect, which is rare in real world scenarios. So far, this kind of problem only
# has encountered when there exists a local aggregate ahead of the TypedImperativeAggregate. Then,
# the local aggregate will be folded by the original rule `FoldLocalAggregate`, which triggers the
# re-write of the physical plan.
#
# In order to simulate this kind of scenario, we create a bucketed table and read it back to
# enforce a local shuffle exchange and local aggregate before the TypedImperativeAggregate.
# And wrap the columns of TypedImperativeAggregate with the expressions leading to fallbackToCpu(
# `forall`), to create the AggregateExec half on CPU and half on GPU. Under this situation, when AQE
# is enabled, the gpuToCpuBufferConverter being inserted into physical plan will be lost due to
# the plan re-write, which requires us to store the gpuToCpuBufferConverter into related LogicalPlan
# instead of PhysicalPlan only.
@ignore_order(local=True)
@allow_non_gpu('ObjectHashAggregateExec', 'SortAggregateExec',
               'ShuffleExchangeExec', 'HashPartitioning', 'SortExec',
               'SortArray', 'Alias', 'Literal', 'Count', 'CollectList', 'CollectSet',
               'AggregateExpression', 'ProjectExec', *non_utc_allow)
@pytest.mark.parametrize('data_gen', [[
    ('k1', RepeatSeqGen(LongGen(), length=100)),
    ('k2', RepeatSeqGen(LongGen(), length=20)),
    ('v', StringGen(nullable=False))]], ids=idfn)
@pytest.mark.parametrize('use_obj_hash_agg', ['false', 'true'], ids=idfn)
def test_hash_groupby_collect_partial_fallback_aqe_plan_changed(spark_tmp_table_factory,
                                                                data_gen,
                                                                use_obj_hash_agg):
    # --- Create bucketed table ---
    bucketed_table = spark_tmp_table_factory.get()
    def write_bucket_table(spark):
        df = gen_df(spark, data_gen, length=4096)
        return df.write.bucketBy(8, "k1").format('parquet').mode("overwrite") \
            .saveAsTable(bucketed_table)
    with_cpu_session(write_bucket_table)

    # --- Run test case ---
    conf = {
        'spark.sql.adaptive.enabled': True,
        'spark.sql.execution.useObjectHashAggregateExec': use_obj_hash_agg,
        # we disable the bridge so that the test can cover what it was intended to cover
        'spark.rapids.sql.expression.cpuBridge.enabled': False
    }
    # Assume forall is not supported on GPU yet, so the AggregateExec including it
    # will be half on CPU and half on GPU.
    query = """
        select a,
            forall(collect_list(b), x -> length(x) > 0),
            forall(collect_set(b), x -> length(x) > 1)
        from (
            select k1, max(k2) as a, max(v) as b
            from table
            group by k1
        ) t
        group by a"""

    # Under Databricks runtimes, there is no partial Aggregate stage for the one including collect_ops, since
    # the map-side combine is removed. So only CPU CollectList/Set will appear in the plan.
    if is_databricks_runtime():
        exist_clz = ['CollectList', 'CollectSet']
    else:
        exist_clz = ['CollectList', 'CollectSet', 'GpuCollectList', 'GpuCollectSet']

    assert_cpu_and_gpu_are_equal_sql_with_capture(
        lambda spark: spark.table(bucketed_table),
        table_name='table',
        exist_classes=','.join(exist_clz),
        sql=query,
        conf=conf)

_replace_modes_single_distinct = [
    # Spark: CPU -> CPU -> GPU(PartialMerge) -> GPU(Partial)
    # Databricks runtime: CPU(Final and Complete) -> GPU(PartialMerge)
    'partial|partialMerge',
    # Spark: GPU(Final) -> GPU(PartialMerge&Partial) -> CPU(PartialMerge) -> CPU(Partial)
    # Databricks runtime: GPU(Final&Complete) -> CPU(PartialMerge)
    'final|partialMerge&partial|final&complete',
]


@ignore_order(local=True)
@allow_non_gpu('ObjectHashAggregateExec', 'SortAggregateExec',
               'ShuffleExchangeExec', 'HashPartitioning', 'SortExec',
               'SortArray', 'Alias', 'Literal', 'Count', 'CollectList', 'CollectSet',
               'AggregateExpression', 'ProjectExec', *non_utc_allow)
@pytest.mark.parametrize('data_gen', _full_gen_data_for_collect_op, ids=idfn)
@pytest.mark.parametrize('replace_mode', _replace_modes_single_distinct, ids=idfn)
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
@pytest.mark.parametrize('use_obj_hash_agg', ['false', 'true'], ids=idfn)
@pytest.mark.xfail(condition=is_databricks104_or_later(), reason='https://github.com/NVIDIA/spark-rapids/issues/4963')
def test_hash_groupby_collect_partial_replace_with_distinct_fallback(data_gen,
                                                                     replace_mode,
                                                                     aqe_enabled,
                                                                     use_obj_hash_agg):
    conf = {'spark.rapids.sql.hashAgg.replaceMode': replace_mode,
            'spark.sql.adaptive.enabled': aqe_enabled,
            'spark.sql.execution.useObjectHashAggregateExec': use_obj_hash_agg}
    # test with single Distinct
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: gen_df(spark, data_gen, length=100)
            .groupby('a')
            .agg(f.sort_array(f.collect_list('b')),
                 f.sort_array(f.collect_set('b')),
                 f.countDistinct('c')),
        exist_classes='CollectList,CollectSet,GpuCollectList,GpuCollectSet',
        conf=conf)

    # test with Distinct Collect
    assert_cpu_and_gpu_are_equal_sql_with_capture(
        lambda spark: gen_df(spark, data_gen, length=100),
        table_name='table',
        exist_classes='CollectSet,GpuCollectSet,Count,GpuCount',
        sql="""
    select a,
        sort_array(collect_list(distinct c)),
        sort_array(collect_set(b)),
        count(c)
    from table
    group by a""",
        conf=conf)


# Spark before 3.5.2 can lose percentile counts when +0.0 and -0.0 are mixed.
# See https://issues.apache.org/jira/browse/SPARK-45599 and issue #12886.
def _normalize_negative_zero(value):
    return 0.0 if value == 0.0 else value


def _exact_percentile_fp_gen(gen_class):
    if is_before_spark_352():
        return ConvertGen(gen_class(nullable=False), _normalize_negative_zero)
    return gen_class()

exact_percentile_data_gen = [
    ByteGen(), ShortGen(), IntegerGen(), LongGen(),
    _exact_percentile_fp_gen(FloatGen),
    _exact_percentile_fp_gen(DoubleGen),
    RepeatSeqGen(ByteGen(), length=100),
    RepeatSeqGen(ShortGen(), length=100),
    RepeatSeqGen(IntegerGen(), length=100),
    RepeatSeqGen(LongGen(), length=100),
    RepeatSeqGen(_exact_percentile_fp_gen(FloatGen), length=100),
    RepeatSeqGen(_exact_percentile_fp_gen(DoubleGen), length=100),
    _exact_percentile_fp_gen(FloatGen).with_special_case(math.nan, 500.0)
    .with_special_case(math.inf, 500.0),
    _exact_percentile_fp_gen(DoubleGen).with_special_case(math.nan, 500.0)
    .with_special_case(math.inf, 500.0)]

exact_percentile_reduction_data_gen = [
    [('val', data_gen),
     ('freq', LongGen(min_val=0, max_val=1000000, nullable=False)
                     .with_special_case(0, weight=100))]
    for data_gen in exact_percentile_data_gen]

def exact_percentile_reduction(df):
    return df.selectExpr(
        'percentile(val, 0.1)',
        'percentile(val, 0)',
        'percentile(val, 1)',
        'percentile(val, array(0.1))',
        'percentile(val, array())',
        'percentile(val, array(0.1, 0.5, 0.9))',
        'percentile(val, array(0, 0.0001, 0.5, 0.9999, 1))',
        # There is issue with python data generation that still produces negative values for freq.
        # See https://github.com/NVIDIA/spark-rapids/issues/9452.
        # Thus, freq needs to be wrapped in abs.
        'percentile(val, 0.1, abs(freq))',
        'percentile(val, 0, abs(freq))',
        'percentile(val, 1, abs(freq))',
        'percentile(val, array(0.1), abs(freq))',
        'percentile(val, array(), abs(freq))',
        'percentile(val, array(0.1, 0.5, 0.9), abs(freq))',
        'percentile(val, array(0, 0.0001, 0.5, 0.9999, 1), abs(freq))'
    )

_exact_percentile_issue = 'https://github.com/NVIDIA/cudf-spark/issues/15516'
_exact_percentile_strict_skip_reason = \
    f'{_exact_percentile_issue}: Spark 4.3+ exact percentile coverage uses the endpoint-delta variant'
_exact_percentile_tolerance_reason = \
    f'{_exact_percentile_issue}: Spark 4.3+ exact percentile result tolerance'

@pytest.mark.skipif(is_spark_430_or_later(),
                    reason=_exact_percentile_strict_skip_reason)
@pytest.mark.parametrize('data_gen', exact_percentile_reduction_data_gen, ids=idfn)
def test_exact_percentile_reduction(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: exact_percentile_reduction(gen_df(spark, data_gen)))

@pytest.mark.skipif(not is_spark_430_or_later(),
                    reason=_exact_percentile_tolerance_reason)
@approximate_float
@pytest.mark.parametrize('data_gen', exact_percentile_reduction_data_gen, ids=idfn)
def test_exact_percentile_reduction_spark500(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: exact_percentile_reduction(gen_df(spark, data_gen)))

@pytest.mark.skipif(not is_spark_430_or_later(),
                    reason=_exact_percentile_tolerance_reason)
def test_exact_percentile_endpoint_delta_reduction_spark500():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(
            [(-math.inf,), (10.0,)], 'val double')
        .selectExpr('percentile(val, 0.2)'))

def test_exact_percentile_descending():
    data = [(0.0,), (100.0,), (None,)]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, 'val double')
        .selectExpr(
            'percentile_cont(0.0) WITHIN GROUP (ORDER BY val DESC)',
            'percentile_cont(0.1) WITHIN GROUP (ORDER BY val DESC)',
            'percentile_cont(1.0) WITHIN GROUP (ORDER BY val DESC)'))

@ignore_order(local=True)
def test_exact_percentile_descending_groupby():
    data = [
        (0, -math.inf), (0, 10.0), (0, None),
        (1, 10.0), (1, math.inf), (1, None),
        (2, 1.0), (2, math.nan), (2, None),
        (3, 0.0), (3, 100.0), (3, 100.0)]
    schema = StructType([
        StructField('key', IntegerType(), nullable=False),
        StructField('val', DoubleType(), nullable=True)])
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, schema)
        .groupby('key')
        .agg(
            f.expr('percentile_cont(0.0) WITHIN GROUP (ORDER BY val DESC)'),
            f.expr('percentile_cont(0.2) WITHIN GROUP (ORDER BY val DESC)'),
            f.expr('percentile_cont(1.0) WITHIN GROUP (ORDER BY val DESC)')))

def test_exact_percentile_null_frequency():
    data = [(10.0, 1), (20.0, None), (None, -1), (30.0, 0)]
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, 'val double, freq long')
        .selectExpr(
            'percentile(val, 0.5, freq)',
            'percentile(val, array(0.0, 0.5, 1.0), freq)'))

@ignore_order(local=True)
def test_exact_percentile_null_frequency_groupby():
    data = [
        (0, 10.0, 1), (0, 20.0, None), (0, None, -1), (0, 30.0, 0),
        (1, 40.0, None), (1, None, -1),
        (2, 50.0, 2), (2, 70.0, 1), (2, None, 1)]
    schema = StructType([
        StructField('key', IntegerType(), nullable=False),
        StructField('val', DoubleType(), nullable=True),
        StructField('freq', LongType(), nullable=True)])
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, schema)
        .groupby('key')
        .agg(
            f.expr('percentile(val, 0.5, freq)'),
            f.expr('percentile(val, array(0.0, 0.5, 1.0), freq)')))

def test_exact_percentile_negative_nullable_frequency():
    schema = StructType([
        StructField('val', DoubleType(), nullable=False),
        StructField('freq', LongType(), nullable=True)])
    assert_gpu_and_cpu_error(
        lambda spark: spark.createDataFrame([(10.0, -1), (20.0, None)], schema)
        .selectExpr('percentile(val, 0.5, freq)')
        .collect(),
        conf={},
        error_message=re.compile('negative', re.IGNORECASE))

def test_exact_percentile_negative_nullable_frequency_groupby():
    schema = StructType([
        StructField('key', IntegerType(), nullable=False),
        StructField('val', DoubleType(), nullable=False),
        StructField('freq', LongType(), nullable=True)])
    assert_gpu_and_cpu_error(
        lambda spark: spark.createDataFrame([(0, 10.0, -1), (0, 20.0, None)], schema)
        .groupby('key')
        .agg(f.expr('percentile(val, 0.5, freq)'))
        .collect(),
        conf={},
        error_message=re.compile('negative', re.IGNORECASE))

exact_percentile_reduction_cpu_fallback_data_gen = [
    [('val', data_gen),
     ('freq', LongGen(min_val=0, max_val=1000000, nullable=False)
      .with_special_case(0, weight=100))]
    for data_gen in [IntegerGen(), _exact_percentile_fp_gen(DoubleGen)]]

def _assert_exact_percentile_reduction_partial_fallback_to_cpu(
        data_gen, replace_mode, use_obj_hash_agg):
    cpu_clz, gpu_clz = ['Percentile'], ['GpuPercentileDefault']
    exist_clz, non_exist_clz = [], []
    # For aggregations without distinct, Databricks runtime removes the partial Aggregate stage (
    # map-side combine). There only exists an AggregateExec in Databricks runtimes. So, we need to
    # set the expected exist_classes according to runtime.
    if is_databricks_runtime():
        if replace_mode == 'partial':
            exist_clz, non_exist_clz = cpu_clz, gpu_clz
        else:
            exist_clz, non_exist_clz = gpu_clz, cpu_clz
    else:
        exist_clz = cpu_clz + gpu_clz

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: gen_df(spark, data_gen).selectExpr(
            'percentile(val, 0.1)',
            'percentile(val, array(0, 0.0001, 0.5, 0.9999, 1))',
            'percentile(val, 0.1, abs(freq))',
            'percentile(val, array(0, 0.0001, 0.5, 0.9999, 1), abs(freq))'),
        exist_classes=','.join(exist_clz),
        non_exist_classes=','.join(non_exist_clz),
        conf={'spark.rapids.sql.hashAgg.replaceMode': replace_mode,
              'spark.sql.execution.useObjectHashAggregateExec': use_obj_hash_agg}
    )

@pytest.mark.skipif(is_spark_430_or_later(),
                    reason=_exact_percentile_strict_skip_reason)
@allow_non_gpu('ObjectHashAggregateExec', 'SortAggregateExec', 'ShuffleExchangeExec', 'HashPartitioning',
               'AggregateExpression', 'Alias', 'Cast', 'Literal', 'ProjectExec',
               'Percentile')
@pytest.mark.parametrize('data_gen', exact_percentile_reduction_cpu_fallback_data_gen, ids=idfn)
@pytest.mark.parametrize('replace_mode', ['partial', 'final|complete'], ids=idfn)
@pytest.mark.parametrize('use_obj_hash_agg', ['false', 'true'], ids=idfn)
@pytest.mark.xfail(condition=is_databricks104_or_later(), reason='https://github.com/NVIDIA/spark-rapids/issues/9494')
def test_exact_percentile_reduction_partial_fallback_to_cpu(data_gen,  replace_mode,
                                                            use_obj_hash_agg):
    _assert_exact_percentile_reduction_partial_fallback_to_cpu(
        data_gen, replace_mode, use_obj_hash_agg)

@pytest.mark.skipif(not is_spark_430_or_later(),
                    reason=_exact_percentile_tolerance_reason)
@approximate_float
@allow_non_gpu('ObjectHashAggregateExec', 'SortAggregateExec', 'ShuffleExchangeExec', 'HashPartitioning',
               'AggregateExpression', 'Alias', 'Cast', 'Literal', 'ProjectExec',
               'Percentile')
@pytest.mark.parametrize('data_gen', exact_percentile_reduction_cpu_fallback_data_gen, ids=idfn)
@pytest.mark.parametrize('replace_mode', ['partial', 'final|complete'], ids=idfn)
@pytest.mark.parametrize('use_obj_hash_agg', ['false', 'true'], ids=idfn)
@pytest.mark.xfail(condition=is_databricks104_or_later(), reason='https://github.com/NVIDIA/spark-rapids/issues/9494')
def test_exact_percentile_reduction_partial_fallback_to_cpu_spark500(
        data_gen, replace_mode, use_obj_hash_agg):
    _assert_exact_percentile_reduction_partial_fallback_to_cpu(
        data_gen, replace_mode, use_obj_hash_agg)


def _exact_percentile_groupby_gen(data_gen):
    return [('key', RepeatSeqGen(IntegerGen(), length=100)),
            ('val', data_gen),
            ('freq', LongGen(min_val=0, max_val=1000000, nullable=False)
                     .with_special_case(0, weight=100))]

exact_percentile_groupby_data_gen = [
    _exact_percentile_groupby_gen(data_gen)
    for data_gen in exact_percentile_data_gen]

def exact_percentile_groupby(df):
    return df.groupby('key').agg(
        f.expr('percentile(val, 0.1)'),
        f.expr('percentile(val, 0)'),
        f.expr('percentile(val, 1)'),
        f.expr('percentile(val, array(0.1))'),
        f.expr('percentile(val, array())'),
        f.expr('percentile(val, array(0.1, 0.5, 0.9))'),
        f.expr('percentile(val, array(0, 0.0001, 0.5, 0.9999, 1))'),
        # There is issue with python data generation that still produces negative values for freq.
        # See https://github.com/NVIDIA/spark-rapids/issues/9452.
        # Thus, freq needs to be wrapped in abs.
        f.expr('percentile(val, 0.1, abs(freq))'),
        f.expr('percentile(val, 0, abs(freq))'),
        f.expr('percentile(val, 1, abs(freq))'),
        f.expr('percentile(val, array(0.1), abs(freq))'),
        f.expr('percentile(val, array(), abs(freq))'),
        f.expr('percentile(val, array(0.1, 0.5, 0.9), abs(freq))'),
        f.expr('percentile(val, array(0, 0.0001, 0.5, 0.9999, 1), abs(freq))')
    )

@ignore_order
@pytest.mark.skipif(is_spark_430_or_later(),
                    reason=_exact_percentile_strict_skip_reason)
@pytest.mark.parametrize('data_gen', exact_percentile_groupby_data_gen, ids=idfn)
def test_exact_percentile_groupby(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: exact_percentile_groupby(gen_df(spark, data_gen)))

@ignore_order
@pytest.mark.skipif(not is_spark_430_or_later(),
                    reason=_exact_percentile_tolerance_reason)
@approximate_float
@pytest.mark.parametrize('data_gen', exact_percentile_groupby_data_gen, ids=idfn)
def test_exact_percentile_groupby_spark500(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: exact_percentile_groupby(gen_df(spark, data_gen)))

@ignore_order(local=True)
@pytest.mark.skipif(not is_spark_430_or_later(),
                    reason=_exact_percentile_tolerance_reason)
def test_exact_percentile_endpoint_delta_groupby_frequency_spark500():
    # The first group distinguishes endpoint-delta from weighted-endpoints across -Inf. The second
    # pins Spark's non-FMA rounding, while the frequency column and nulls exercise the grouped
    # frequency path and null value handling.
    data = [
        (0, -math.inf, 1), (0, 10.0, 1), (0, None, 1),
        (1, -100.0, 1), (1, -99.3, 1), (1, None, 1)]
    schema = StructType([
        StructField('key', IntegerType(), nullable=False),
        StructField('val', DoubleType(), nullable=True),
        StructField('freq', LongType(), nullable=False)])
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.createDataFrame(data, schema)
        .groupby('key')
        .agg(f.expr('percentile(val, 0.1, freq)')))

def _exact_percentile_groupby_cpu_fallback_gen(data_gen):
    return [('key', RepeatSeqGen(IntegerGen(), length=100)),
            ('val', data_gen),
            ('freq', LongGen(min_val=0, max_val=1000000, nullable=False)
             .with_special_case(0, weight=100))]

exact_percentile_groupby_cpu_fallback_data_gen = [
    _exact_percentile_groupby_cpu_fallback_gen(data_gen)
    for data_gen in [IntegerGen(), _exact_percentile_fp_gen(DoubleGen)]]

@ignore_order
@pytest.mark.skipif(is_spark_430_or_later(),
                    reason=_exact_percentile_strict_skip_reason)
@allow_non_gpu('ObjectHashAggregateExec', 'SortAggregateExec', 'ShuffleExchangeExec', 'HashPartitioning',
               'AggregateExpression', 'Alias', 'Cast', 'Literal', 'ProjectExec',
               'Percentile')
@pytest.mark.parametrize('data_gen', exact_percentile_groupby_cpu_fallback_data_gen, ids=idfn)
@pytest.mark.parametrize('replace_mode', ['partial', 'final|complete'], ids=idfn)
@pytest.mark.parametrize('use_obj_hash_agg', ['false', 'true'], ids=idfn)
@pytest.mark.xfail(condition=is_databricks104_or_later(), reason='https://github.com/NVIDIA/spark-rapids/issues/9494')
def test_exact_percentile_groupby_partial_fallback_to_cpu(data_gen, replace_mode,
                                                          use_obj_hash_agg):
    cpu_clz, gpu_clz = ['Percentile'], ['GpuPercentileDefault']
    exist_clz, non_exist_clz = [], []
    # For aggregations without distinct, Databricks runtime removes the partial Aggregate stage (
    # map-side combine). There only exists an AggregateExec in Databricks runtimes. So, we need to
    # set the expected exist_classes according to runtime.
    if is_databricks_runtime():
        if replace_mode == 'partial':
            exist_clz, non_exist_clz = cpu_clz, gpu_clz
        else:
            exist_clz, non_exist_clz = gpu_clz, cpu_clz
    else:
        exist_clz = cpu_clz + gpu_clz

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: gen_df(spark, data_gen).groupby('key').agg(
            f.expr('percentile(val, 0.1)'),
            f.expr('percentile(val, array(0, 0.0001, 0.5, 0.9999, 1))'),
            f.expr('percentile(val, 0.1, abs(freq))'),
            f.expr('percentile(val, array(0, 0.0001, 0.5, 0.9999, 1), abs(freq))')),
        exist_classes=','.join(exist_clz),
        non_exist_classes=','.join(non_exist_clz),
        conf={'spark.rapids.sql.hashAgg.replaceMode': replace_mode,
              'spark.sql.execution.useObjectHashAggregateExec': use_obj_hash_agg})

@ignore_order
@pytest.mark.skipif(not is_spark_430_or_later(),
                    reason=_exact_percentile_tolerance_reason)
@approximate_float
@allow_non_gpu('ObjectHashAggregateExec', 'SortAggregateExec', 'ShuffleExchangeExec', 'HashPartitioning',
               'AggregateExpression', 'Alias', 'Cast', 'Literal', 'ProjectExec',
               'Percentile')
@pytest.mark.parametrize('data_gen', exact_percentile_groupby_cpu_fallback_data_gen, ids=idfn)
@pytest.mark.parametrize('replace_mode', ['partial', 'final|complete'], ids=idfn)
@pytest.mark.parametrize('use_obj_hash_agg', ['false', 'true'], ids=idfn)
@pytest.mark.xfail(condition=is_databricks104_or_later(),
                   reason='https://github.com/NVIDIA/spark-rapids/issues/9494')
def test_exact_percentile_groupby_partial_fallback_to_cpu_spark500(
        data_gen, replace_mode, use_obj_hash_agg):
    cpu_clz, gpu_clz = ['Percentile'], ['GpuPercentileDefault']
    exist_clz, non_exist_clz = [], []
    if is_databricks_runtime():
        if replace_mode == 'partial':
            exist_clz, non_exist_clz = cpu_clz, gpu_clz
        else:
            exist_clz, non_exist_clz = gpu_clz, cpu_clz
    else:
        exist_clz = cpu_clz + gpu_clz

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: gen_df(spark, data_gen).groupby('key').agg(
            f.expr('percentile(val, 0.1)'),
            f.expr('percentile(val, array(0, 0.0001, 0.5, 0.9999, 1))'),
            f.expr('percentile(val, 0.1, abs(freq))'),
            f.expr('percentile(val, array(0, 0.0001, 0.5, 0.9999, 1), abs(freq))')),
        exist_classes=','.join(exist_clz),
        non_exist_classes=','.join(non_exist_clz),
        conf={'spark.rapids.sql.hashAgg.replaceMode': replace_mode,
              'spark.sql.execution.useObjectHashAggregateExec': use_obj_hash_agg})


@ignore_order(local=True)
@allow_non_gpu('ObjectHashAggregateExec', 'ShuffleExchangeExec',
               'HashAggregateExec', 'HashPartitioning',
               'ApproximatePercentile', 'Alias', 'Literal', 'AggregateExpression')
def test_hash_groupby_typed_imperative_agg_without_gpu_implementation_fallback():
    assert_cpu_and_gpu_are_equal_sql_with_capture(
        lambda spark: gen_df(spark, [('k', RepeatSeqGen(LongGen(), length=20)),
                                     ('v', UniqueLongGen())], length=100),
        exist_classes='ApproximatePercentile,ObjectHashAggregateExec',
        non_exist_classes='GpuApproximatePercentile,GpuObjectHashAggregateExec',
        table_name='table',
        sql="""select k,
        approx_percentile(v, array(0.25, 0.5, 0.75)) from table group by k""")

@approximate_float
@ignore_order
@incompat
@pytest.mark.parametrize('data_gen', _init_list, ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_multiple_mode_query(data_gen, conf):
    print_params(data_gen)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
            .groupby('a')
            .agg(f.count('a'),
                 f.avg('b'),
                 f.avg('a'),
                 f.countDistinct('b'),
                 f.sum('a'),
                 f.min('a'),
                 f.max('a'),
                 f.sumDistinct('b'),
                 f.countDistinct('c')
                ), conf=copy_and_update(conf, {# The SUM can overflow in some cases in ANSI mode
                    'spark.sql.ansi.enabled': False}))


@approximate_float
@ignore_order
@incompat
@datagen_overrides(seed=0, reason="https://github.com/NVIDIA/spark-rapids/issues/10234")
@pytest.mark.parametrize('data_gen', _init_list, ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs),
    ids=idfn)
def test_hash_multiple_mode_query_avg_distincts(data_gen, conf):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
            .selectExpr('avg(distinct a)', 'avg(distinct b)','avg(distinct c)'),
        conf=copy_and_update(conf, {}))


@approximate_float
@ignore_order
@incompat
@datagen_overrides(seed=0, reason="https://github.com/NVIDIA/spark-rapids/issues/10388")
@pytest.mark.parametrize('data_gen', _init_list, ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_query_multiple_distincts_with_non_distinct(data_gen, conf):
    local_conf = copy_and_update(conf,
                                 {'spark.sql.legacy.allowParameterlessCount': 'true',
                                 # The SUM can overflow in some cases in ANSI mode
                                 'spark.sql.ansi.enabled': False})
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, data_gen, length=100),
        "hash_agg_table",
        'select avg(a),' +
        'avg(distinct b),' +
        'avg(distinct c),' +
        'sum(distinct a),' +
        'count(distinct b),' +
        'count(a),' +
        'count(),' +
        'sum(a),' +
        'min(a),'+
        'max(a) from hash_agg_table group by a',
        conf=local_conf)


@approximate_float
@ignore_order
@incompat
@pytest.mark.parametrize('data_gen', _init_list, ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_query_max_with_multiple_distincts(data_gen, conf):
    local_conf = copy_and_update(conf, {'spark.sql.legacy.allowParameterlessCount': 'true',
                                        'spark.sql.ansi.enabled': False})
    # Disable ANSI mode to avoid overflow on SUM. We test SUM elsewhere and none of the
    # others care about ANSI or not.
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, data_gen, length=100),
        "hash_agg_table",
        'select max(c),' +
        'sum(distinct a),' +
        'count(),' +
        'count(distinct b) from hash_agg_table group by a',
        conf=local_conf)

@ignore_order
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NO_ANSI"])
@pytest.mark.parametrize('data_gen', _init_list, ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_count_with_filter(data_gen, conf, ansi):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
            .selectExpr('count(a) filter (where c > 50)'),
        conf=copy_and_update(conf, {'spark.sql.ansi.enabled': ansi}))


@approximate_float
@ignore_order
@incompat
@pytest.mark.parametrize('data_gen', _init_list + [_grpkey_short_mid_decimals, _grpkey_short_big_decimals], ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_multiple_filters(data_gen, conf):
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, data_gen, length=100),
        "hash_agg_table",
        'select count(a) filter (where c > 50),' +
        'count(b) filter (where c > 100),' +
        'avg(b) filter (where b > 20),' +
        'min(a), max(b) filter (where c > 250) from hash_agg_table group by a',
        conf = copy_and_update(conf, {# ANSI on can result in a divide by 0 error
            'spark.sql.ansi.enabled': False}))

@approximate_float
@ignore_order
@pytest.mark.parametrize('data_gen', [_grpkey_floats_with_nan_zero_grouping_keys,
                                      _grpkey_doubles_with_nan_zero_grouping_keys], ids=idfn)
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NO_ANSI"])
def test_hash_agg_with_nan_keys(data_gen, ansi):
    local_conf = copy_and_update(_float_conf, {'spark.sql.legacy.allowParameterlessCount': 'true',
                                               'spark.sql.ansi.enabled': ansi})
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, data_gen, length=1024),
        "hash_agg_table",
        'select a, '
        'count(*) as count_stars, '
        'count() as count_parameterless, '
        'count(b) as count_bees, '
        'sum(b) as sum_of_bees, '
        'max(c) as max_seas, '
        'min(c) as min_seas, '
        'count(distinct c) as count_distinct_cees, '
        'avg(c) as average_seas '
        'from hash_agg_table group by a',
        local_conf)

@ignore_order
@pytest.mark.parametrize('data_gen',  [_grpkey_structs_with_non_nested_children,
                                       _grpkey_nested_structs], ids=idfn)
def test_hash_agg_with_struct_keys(data_gen):
    local_conf = copy_and_update(_float_conf, {'spark.sql.legacy.allowParameterlessCount': 'true',
                                               # SUM can overflow
                                               'spark.sql.ansi.enabled': False})
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, data_gen, length=1024),
        "hash_agg_table",
        'select a, '
        'count(*) as count_stars, '
        'count() as count_parameterless, '
        'count(b) as count_bees, '
        'sum(b) as sum_of_bees, '
        'max(c) as max_seas, '
        'min(c) as min_seas, '
        'count(distinct c) as count_distinct_cees, '
        'avg(c) as average_seas '
        'from hash_agg_table group by a',
        conf=local_conf)

@ignore_order(local=True)
@allow_non_gpu('HashAggregateExec', 'Avg', 'Count', 'Max', 'Min', 'Sum', 'Average',
               'Cast', 'Literal', 'Alias', 'AggregateExpression',
               'ShuffleExchangeExec', 'HashPartitioning')
@pytest.mark.parametrize('data_gen',  [_grpkey_nested_structs_with_array_child], ids=idfn)
def test_hash_agg_with_struct_of_array_fallback(data_gen):
    local_conf = copy_and_update(_float_conf, {'spark.sql.legacy.allowParameterlessCount': 'true'})
    assert_cpu_and_gpu_are_equal_sql_with_capture(
        lambda spark : gen_df(spark, data_gen, length=100),
        'select a, '
        'count(*) as count_stars, '
        'count() as count_parameterless, '
        'count(b) as count_bees, '
        'sum(b) as sum_of_bees, '
        'max(c) as max_seas, '
        'min(c) as min_seas, '
        'avg(c) as average_seas '
        'from hash_agg_table group by a',
        "hash_agg_table",
        exist_classes='HashAggregateExec',
        non_exist_classes='GpuHashAggregateExec',
        conf=local_conf)


@approximate_float
@ignore_order
@pytest.mark.parametrize('data_gen', [ _grpkey_floats_with_nulls_and_nans ], ids=idfn)
def test_count_distinct_with_nan_floats(data_gen):
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, data_gen, length=1024),
        "hash_agg_table",
        'select a, count(distinct b) as count_distinct_bees from hash_agg_table group by a',
        copy_and_update(_float_conf, {}))

# TODO: Literal tests

# REDUCTIONS

_nested_gens = array_gens_sample + struct_gens_sample + map_gens_sample + [binary_gen]

@pytest.mark.parametrize('data_gen', decimal_gens, ids=idfn)
def test_first_last_reductions_decimal_types(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        # Coalesce and sort are to make sure that first and last, which are non-deterministic
        # become deterministic
        lambda spark: unary_op_df(spark, data_gen).coalesce(1).selectExpr(
            'first(a)', 'last(a)', 'first(a, true)', 'last(a, true)'))

@pytest.mark.parametrize('data_gen', _nested_gens, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_first_last_reductions_nested_types(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        # Coalesce and sort are to make sure that first and last, which are non-deterministic
        # become deterministic
        lambda spark: unary_op_df(spark, data_gen).coalesce(1).selectExpr(
            'first(a)', 'last(a)', 'first(a, true)', 'last(a, true)'))

@pytest.mark.parametrize('data_gen', _all_basic_gens_with_all_nans_cases, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_generic_reductions(data_gen):
    local_conf = copy_and_update(_float_conf, {'spark.sql.legacy.allowParameterlessCount': 'true'})
    assert_gpu_and_cpu_are_equal_collect(
        # Coalesce and sort are to make sure that first and last, which are non-deterministic
        # become deterministic
        lambda spark : unary_op_df(spark, data_gen) \
            .coalesce(1).selectExpr(
            'min(a)',
            'max(a)',
            'first(a)',
            'last(a)',
            'count(a)',
            'count()',
            'count(1)'),
        conf=local_conf)

# min_by and max_by are supported for pyspark since 3.3.0 so tested with sql
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', all_basic_gens + nested_gens_sample, ids=idfn)
def test_hash_groupby_min_max_by_unique(data_gen):
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark: three_col_df(spark, byte_gen, data_gen, UniqueLongGen()),
        "tbl",
        "SELECT a, min_by(b, c), max_by(b, c) FROM tbl GROUP BY a")

# When the ordering column is not unique this gpu will always return the minimal/maximal value
# while spark's result is non-deterministic. So we need to set the column b and c to be
# the same to make the result comparable.
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', basic_gen_no_floats + struct_gens_sample_with_decimal128 + array_gens_sample, ids=idfn)
def test_hash_groupby_min_max_by_same(data_gen):
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark: two_col_df(spark, byte_gen, data_gen),
        "tbl",
        "SELECT a, min_by(b, b), max_by(b, b) FROM tbl GROUP BY a")

def test_reduction_with_min_max_by_unique():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: two_col_df(spark, int_gen, UniqueLongGen()).selectExpr(
            "min_by(a, b)", "max_by(a, b)"))


# When the ordering column is not unique this gpu will always return the minimal/maximal value
# while spark's result is non-deterministic. So we need to set the column b and c to be
# the same to make the result comparable.
@pytest.mark.parametrize('data_gen', basic_gen_no_floats + struct_gens_sample_with_decimal128 + array_gens_sample, ids=idfn)
def test_reduction_with_max_by_same(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, data_gen).selectExpr(
            "min_by(a, a)", "max_by(a, a)"))

@pytest.mark.parametrize(
    'data_gen', all_gen + [
        DayTimeIntervalGen()
    ] + _nested_gens, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_count(data_gen):
    conf = {'spark.sql.legacy.allowParameterlessCount': 'true'}

    def do_count(spark):
        return unary_op_df(spark, data_gen).selectExpr(
            'count(a)',
            'count()',
            'count()',
            'count(1)')

    if isinstance(data_gen, DayTimeIntervalGen):
        assert_cpu_and_gpu_are_equal_collect_with_capture(
            do_count,
            exist_classes='GpuHashAggregateExec',
            conf=conf)
    else:
        assert_gpu_and_cpu_are_equal_collect(do_count, conf=conf)

@allow_non_gpu('CaseWhen', 'EqualTo', 'Remainder')
def test_count_year_month_interval():
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.range(4).selectExpr(
            "INTERVAL '0-1' YEAR TO MONTH * "
            "CASE WHEN id % 2 = 0 THEN 1 END AS a")
        .selectExpr("count(a)"),
        exist_classes='GpuHashAggregateExec')

@allow_non_gpu('HashAggregateExec', 'ShuffleExchangeExec', 'HashPartitioning')
def test_distinct_count_day_time_interval_fallback():
    assert_gpu_fallback_collect(
        lambda spark: unary_op_df(spark, DayTimeIntervalGen())
            .selectExpr("count(DISTINCT a)"),
        'HashAggregateExec')

@allow_non_gpu(
    'HashAggregateExec', 'ShuffleExchangeExec', 'HashPartitioning',
    'CaseWhen', 'EqualTo', 'Remainder')
def test_distinct_count_year_month_interval_fallback():
    assert_gpu_fallback_collect(
        lambda spark: spark.range(4).selectExpr(
            "INTERVAL '0-1' YEAR TO MONTH * "
            "CASE WHEN id % 2 = 0 THEN 1 END AS a")
        .selectExpr("count(DISTINCT a)"),
        'HashAggregateExec')

@pytest.mark.parametrize('data_gen', all_basic_gens, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_distinct_count_reductions(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : binary_op_df(spark, data_gen).selectExpr(
                'count(DISTINCT a)'))

@pytest.mark.parametrize('data_gen', [float_gen, double_gen], ids=idfn)
def test_distinct_float_count_reductions(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : binary_op_df(spark, data_gen).selectExpr(
                'count(DISTINCT a)'))

@approximate_float
@pytest.mark.parametrize('data_gen', numeric_gens + [decimal_gen_64bit, decimal_gen_128bit], ids=idfn)
def test_arithmetic_reductions(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : unary_op_df(spark, data_gen).selectExpr(
                'sum(a)',
                'avg(a)'),
            conf = copy_and_update(_float_conf, {#SUM cna overflow
                'spark.sql.ansi.enabled': False}))

@pytest.mark.parametrize('data_gen',
                         all_basic_gens + decimal_gens + _nested_gens,
                         ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_collect_list_reductions(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        # coalescing because collect_list is not deterministic
        lambda spark: unary_op_df(spark, data_gen).coalesce(1).selectExpr('collect_list(a)'),
        conf= copy_and_update(_float_conf, {}) )

_no_neg_zero_all_basic_gens = [byte_gen, short_gen, int_gen, long_gen,
        # -0.0 cannot work because of -0.0 == 0.0 in cudf for distinct and
        # Spark fixed ordering of 0.0 and -0.0 in Spark 3.1 in the ordering
        FloatGen(special_cases=[FLOAT_MIN, FLOAT_MAX, 0.0, 1.0, -1.0]), DoubleGen(special_cases=[]),
        string_gen, boolean_gen, date_gen, timestamp_gen]

_struct_only_nested_gens = [all_basic_struct_gen,
                            StructGen([['child0', byte_gen], ['child1', all_basic_struct_gen]]),
                            StructGen([])]
@pytest.mark.parametrize('data_gen',
                         _no_neg_zero_all_basic_gens + decimal_gens + _struct_only_nested_gens,
                         ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_collect_set_reductions(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, data_gen).selectExpr('sort_array(collect_set(a))'),
        conf=copy_and_update(_float_conf, {}))

def test_collect_empty():
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql("select collect_list(null)"))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql("select collect_set(null)"))

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', all_gen + _nested_gens, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_groupby_first_last(data_gen):
    gen_fn = [('a', RepeatSeqGen(LongGen(), length=20)), ('b', data_gen)]
    agg_fn = lambda df: df.groupBy('a').agg(
        f.first('b'), f.last('b'), f.first('b', True), f.last('b', True))
    assert_gpu_and_cpu_are_equal_collect(
        # First and last are not deterministic when they are run in a real distributed setup.
        # We set parallelism 1 to prevent nondeterministic results because of distributed setup.
        lambda spark: agg_fn(gen_df(spark, gen_fn, num_slices=1)),
        # Disable RADIX sort as the CPU sort is not stable if it is
        conf={'spark.sql.sort.enableRadixSort': False})

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', all_gen + _struct_only_nested_gens, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_sorted_groupby_first_last(data_gen):
    gen_fn = [('a', RepeatSeqGen(LongGen(), length=20)), ('b', data_gen)]
    # sort by more than the group by columns to be sure that first/last don't remove the ordering
    agg_fn = lambda df: df.orderBy('a', 'b').groupBy('a').agg(
        f.first('b'), f.last('b'), f.first('b', True), f.last('b', True))
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    assert_gpu_and_cpu_are_equal_collect(
        # First and last are not deterministic when they are run in a real distributed setup.
        # We set parallelism and partitions to 1 to prevent nondeterministic results because
        # of distributed setups.
        lambda spark: agg_fn(gen_df(spark, gen_fn, num_slices=1)),
        conf = {'spark.sql.shuffle.partitions': '1',
                'spark.sql.adaptive.enabled': 'false'})

# Spark has a sorting bug with decimals, see https://issues.apache.org/jira/browse/SPARK-40129.
# Have pytest do the sorting rather than Spark as a workaround.
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
@pytest.mark.parametrize('count_func', [f.count, f.countDistinct], ids=["COUNT", "COUNT_DISTINCT"])
@allow_non_gpu(*non_utc_allow)
def test_agg_count(data_gen, count_func):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : gen_df(spark, [('a', data_gen), ('b', data_gen)],
                              length=1024).groupBy('a').agg(count_func("b")))

# Spark has a sorting bug with decimals, see https://issues.apache.org/jira/browse/SPARK-40129.
# Have pytest do the sorting rather than Spark as a workaround.
@ignore_order(local=True)
@allow_non_gpu('HashAggregateExec', 'Alias', 'AggregateExpression', 'Cast',
               'HashPartitioning', 'ShuffleExchangeExec', 'Count')
@pytest.mark.parametrize('data_gen',
                         [ArrayGen(StructGen([['child0', byte_gen], ['child1', string_gen], ['child2', float_gen]]))],
                         ids=idfn)
@pytest.mark.parametrize('count_func', [f.count, f.countDistinct])
def test_groupby_list_types_fallback(data_gen, count_func):
    assert_gpu_fallback_collect(
        lambda spark : gen_df(spark, [('a', data_gen), ('b', data_gen)],
                              length=1024).groupBy('a').agg(count_func("b")),
        "HashAggregateExec",
    conf = {# Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
            'spark.sql.adaptive.enabled': 'false'})

def subquery_create_temp_views(spark, expr):
    t1 = "select * from values (1,2) as t1(a,b)"
    t2 = "select * from values (3,4) as t2(c,d)"
    spark.sql(t1).createOrReplaceTempView("t1")
    spark.sql(t2).createOrReplaceTempView("t2")
    return spark.sql(expr)


# Adding these tests as they were added in SPARK-31620, and were shown to break in
# SPARK-32031, but our GPU hash aggregate does not seem to exhibit the same failure.
# The tests are being added more as a sanity check.
# Adaptive is being turned on and off so we invoke re-optimization at the logical plan level.
@pytest.mark.parametrize('adaptive', ["true", "false"])
@pytest.mark.parametrize('expr', [
  "select sum(if(c > (select a from t1), d, 0)) as csum from t2",
  "select c, sum(if(c > (select a from t1), d, 0)) as csum from t2 group by c",
  "select avg(distinct(d)), sum(distinct(if(c > (select a from t1), d, 0))) as csum " +
    "from t2 group by c",
  "select sum(distinct(if(c > (select sum(distinct(a)) from t1), d, 0))) as csum " +
    "from t2 group by c"
])
def test_subquery_in_agg(adaptive, expr):
    assert_gpu_and_cpu_are_equal_collect(
      lambda spark: subquery_create_temp_views(spark, expr),
        conf = {"spark.sql.adaptive.enabled" : adaptive})


# TODO support multi-level structs https://github.com/NVIDIA/spark-rapids/issues/2438
def assert_single_level_struct(df):
    first_level_dt = df.schema['a'].dataType
    second_level_dt = first_level_dt['aa'].dataType
    assert isinstance(first_level_dt, StructType)
    assert isinstance(second_level_dt, IntegerType)

# Prevent value deduplication bug across rows and struct columns
# https://github.com/apache/spark/pull/31778 by injecting
# extra literal columns
#
def workaround_dedupe_by_value(df, num_cols):
    col_id_rng = range(0, num_cols)
    return reduce(lambda df, i: df.withColumn(f"fake_col_{i}", f.lit(i)), col_id_rng, df)


@allow_non_gpu(any = True)
@pytest.mark.parametrize('key_data_gen', [
    StructGen([
        ('aa', IntegerGen(min_val=0, max_val=9)),
    ], nullable=False),
    StructGen([
        ('aa', IntegerGen(min_val=0, max_val=4)),
        ('ab', IntegerGen(min_val=5, max_val=9)),
    ], nullable=False),
], ids=idfn)
@ignore_order(local=True)
def test_struct_groupby_count(key_data_gen):
    def group_by_count(spark):
        df = two_col_df(spark, key_data_gen, IntegerGen())
        assert_single_level_struct(df)
        return workaround_dedupe_by_value(df.groupBy(df.a).count(), 3)
    assert_gpu_and_cpu_are_equal_collect(group_by_count)


@pytest.mark.parametrize('cast_struct_tostring', ['LEGACY', 'SPARK311+'])
@pytest.mark.parametrize('key_data_gen', [
    StructGen([
        ('aa', IntegerGen(min_val=0, max_val=9)),
    ], nullable=False),
    StructGen([
        ('aa', IntegerGen(min_val=0, max_val=4)),
        ('ab', IntegerGen(min_val=5, max_val=9)),
    ], nullable=False)
], ids=idfn)
@ignore_order(local=True)
def test_struct_cast_groupby_count(cast_struct_tostring, key_data_gen):
    def _group_by_struct_or_cast(spark):
        df = two_col_df(spark, key_data_gen, IntegerGen())
        assert_single_level_struct(df)
        return df.groupBy(df.a.cast(StringType())).count()
    assert_gpu_and_cpu_are_equal_collect(_group_by_struct_or_cast, {
        'spark.sql.legacy.castComplexTypesToString.enabled': cast_struct_tostring == 'LEGACY',
    })


@allow_non_gpu(any = True)
@pytest.mark.parametrize('key_data_gen', [
    StructGen([
        ('a', StructGen([
            ('aa', IntegerGen(min_val=0, max_val=9))
        ]))], nullable=False),
    StructGen([
        ('a', StructGen([
            ('aa', IntegerGen(min_val=0, max_val=4)),
            ('ab', IntegerGen(min_val=5, max_val=9)),
        ]))], nullable=False),
], ids=idfn)
@ignore_order(local=True)
def test_struct_count_distinct(key_data_gen):
    def _count_distinct_by_struct(spark):
        df = gen_df(spark, key_data_gen)
        assert_single_level_struct(df)
        return df.agg(f.countDistinct(df.a))
    assert_gpu_and_cpu_are_equal_collect(_count_distinct_by_struct)


@pytest.mark.parametrize('cast_struct_tostring', ['LEGACY', 'SPARK311+'])
@pytest.mark.parametrize('key_data_gen', [
    StructGen([
        ('a', StructGen([
            ('aa', IntegerGen(min_val=0, max_val=9))
        ]))], nullable=False),
    StructGen([
        ('a', StructGen([
            ('aa', IntegerGen(min_val=0, max_val=4)),
            ('ab', IntegerGen(min_val=5, max_val=9)),
        ]))], nullable=False),
], ids=idfn)
@ignore_order(local=True)
def test_struct_count_distinct_cast(cast_struct_tostring, key_data_gen):
    def _count_distinct_by_struct(spark):
        df = gen_df(spark, key_data_gen)
        assert_single_level_struct(df)
        return df.agg(f.countDistinct(df.a.cast(StringType())))
    assert_gpu_and_cpu_are_equal_collect(_count_distinct_by_struct, {
        'spark.sql.legacy.castComplexTypesToString.enabled': cast_struct_tostring == 'LEGACY',
    })


@ignore_order(local=True)
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NO_ANSI"])
def test_reduction_nested_struct(ansi):
    # we do not generate enough rows for the values 0 to 4 to overflow in a sum
    def do_it(spark):
        df = unary_op_df(spark, StructGen([('aa', StructGen([('aaa', IntegerGen(min_val=0, max_val=4))]))]))
        return df.agg(f.sum(df.a.aa.aaa))
    assert_gpu_and_cpu_are_equal_collect(do_it,
            conf = {'spark.sql.ansi.enabled': ansi})

@ignore_order(local=True)
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NO_ANSI"])
def test_reduction_nested_array(ansi):
    # we do not generate enough rows for the values 0 to 4 to overflow in a sum
    def do_it(spark):
        # Set the min array length to 2 to avoid array index out of bounds errors in ANSI mode
        df = unary_op_df(spark, ArrayGen(StructGen([('aa', IntegerGen(min_val=0, max_val=4))]), min_length=2))
        return df.agg(f.sum(df.a[1].aa))
    assert_gpu_and_cpu_are_equal_collect(do_it,
            conf = {'spark.sql.ansi.enabled': ansi})

# The map here is a child not a top level, because we only support GetMapValue on String to String maps.
@ignore_order(local=True)
def test_reduction_nested_map():
    def do_it(spark):
        df = unary_op_df(spark, ArrayGen(MapGen(StringGen('a{1,5}', nullable=False), StringGen('[ab]{1,5}'))))
        return df.agg(f.min(df.a[1]["a"]))
    assert_gpu_and_cpu_are_equal_collect(do_it, conf = {# Disable ANSI to avoid array index out of bounds errors
        'spark.sql.ansi.enabled': False})

@ignore_order(local=True)
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NO_ANSI"])
def test_agg_nested_struct(ansi):
    # we do not generate enough rows for the values 0 to 4 to overflow in a sum
    def do_it(spark):
        df = two_col_df(spark, StringGen('k{1,5}'), StructGen([('aa', StructGen([('aaa', IntegerGen(min_val=0, max_val=4))]))]))
        return df.groupBy('a').agg(f.sum(df.b.aa.aaa))
    assert_gpu_and_cpu_are_equal_collect(do_it, 
            conf = {'spark.sql.ansi.enabled': ansi})

@ignore_order(local=True)
def test_agg_nested_array():
    # Ths SUM in ANSI mode is okay because we cannot overflow with values 0 to 4 with a small number of rows
    def do_it(spark):
        # have a min length of 2 to avoid ANSI issues when getting a value from an array
        df = two_col_df(spark, StringGen('k{1,5}'), ArrayGen(StructGen([('aa', IntegerGen(min_val=0, max_val=4))]), min_length=2))
        return df.groupBy('a').agg(f.sum(df.b[1].aa))
    assert_gpu_and_cpu_are_equal_collect(do_it)

# The map here is a child not a top level, because we only support GetMapValue on String to String maps.
@ignore_order(local=True)
def test_agg_nested_map():
    def do_it(spark):
        df = two_col_df(spark, StringGen('k{1,5}'), ArrayGen(MapGen(StringGen('a{1,5}', nullable=False), StringGen('[ab]{1,5}'))))
        return df.groupBy('a').agg(f.min(df.b[1]["a"]))
    assert_gpu_and_cpu_are_equal_collect(do_it, conf = {# Disable ANSI mode to avoid issues with array indexes and map keys not being present
        'spark.sql.ansi.enabled': False})

@allow_non_gpu('HashAggregateExec', 'ShuffleExchangeExec')
@pytest.mark.parametrize('data_gen', integral_gens, ids=idfn)
def test_try_sum_fallback_to_cpu(data_gen):
    assert_gpu_fallback_collect(
        # Use single partition (num_slices=1) to avoid non-deterministic
        # results from order-dependent overflow detection.
        lambda spark: gen_df(spark, [('a', data_gen), ('b', data_gen)], length=100, num_slices=1)
                     .selectExpr("try_sum(b) as result"),'HashAggregateExec',
        # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
        conf={'spark.sql.adaptive.enabled': 'false'})

@ignore_order(local=True)
@allow_non_gpu('HashAggregateExec', 'ShuffleExchangeExec')
@pytest.mark.parametrize('data_gen', integral_gens, ids=idfn)
def test_try_sum_groupby_fallback_to_cpu(data_gen):
    assert_gpu_fallback_collect(
        # Use single partition (num_slices=1) to avoid non-deterministic
        # results from order-dependent overflow detection.
        lambda spark: gen_df(spark, [('a', data_gen), ('b', data_gen)], length=100, num_slices=1)
                     .groupBy('a').agg(f.expr("try_sum(b)").alias("result")),
        'HashAggregateExec',
        # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
        conf={'spark.sql.adaptive.enabled': 'false'})

@approximate_float
@ignore_order(local=True)
@allow_non_gpu('HashAggregateExec', 'ShuffleExchangeExec')
@pytest.mark.parametrize('data_gen', numeric_gens, ids=idfn)
def test_try_avg_fallback_to_cpu(data_gen):
    assert_gpu_fallback_collect(
        # Use single partition (num_slices=1) to avoid non-deterministic
        # results from order-dependent overflow detection.
        lambda spark: gen_df(spark, [('a', data_gen), ('b', data_gen)], length=100, num_slices=1)
                     .groupBy('a').agg(f.expr("try_avg(b)").alias("result")),
        'HashAggregateExec',
        # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
        conf={'spark.sql.adaptive.enabled': 'false'})

@incompat
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
def test_hash_groupby_approx_percentile_reduction(aqe_enabled):
    conf = {'spark.sql.adaptive.enabled': aqe_enabled}
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('v', DoubleGen())], length=100),
        [0.05, 0.25, 0.5, 0.75, 0.95], conf, reduction = True)

@incompat
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
def test_hash_groupby_approx_percentile_reduction_single_row(aqe_enabled):
    conf = {'spark.sql.adaptive.enabled': aqe_enabled}
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('v', DoubleGen())], length=1),
        [0.05, 0.25, 0.5, 0.75, 0.95], conf, reduction = True)

@incompat
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
def test_hash_groupby_approx_percentile_reduction_no_rows(aqe_enabled):
    conf = {'spark.sql.adaptive.enabled': aqe_enabled}
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('v', DoubleGen())], length=0),
        [0.05, 0.25, 0.5, 0.75, 0.95], conf, reduction = True)

@incompat
@pytest.mark.parametrize(
    'data_gen', [ByteGen(), ShortGen(), FloatGen()], ids=idfn)
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
def test_hash_groupby_approx_percentile_small_numeric(data_gen, aqe_enabled):
    conf = {'spark.sql.adaptive.enabled': aqe_enabled}
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', StringGen(nullable=False)),
                                     ('v', data_gen)], length=100),
        [0.05, 0.25, 0.5, 0.75, 0.95], conf)

@incompat
@disable_ansi_mode  # https://github.com/NVIDIA/spark-rapids/issues/11198
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
def test_hash_groupby_approx_percentile_byte_scalar(aqe_enabled):
    conf = {'spark.sql.adaptive.enabled': aqe_enabled}
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', StringGen(nullable=False)),
                                     ('v', ByteGen())], length=100),
        0.5, conf)

@incompat
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
def test_hash_groupby_approx_percentile_long_repeated_keys(aqe_enabled):
    conf = {'spark.sql.adaptive.enabled': aqe_enabled}
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', RepeatSeqGen(LongGen(), length=20)),
                                     ('v', UniqueLongGen())], length=100),
        [0.05, 0.25, 0.5, 0.75, 0.95], conf)

@incompat
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
def test_hash_groupby_approx_percentile_long(aqe_enabled):
    conf = {'spark.sql.adaptive.enabled': aqe_enabled}
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', StringGen(nullable=False)),
                                     ('v', UniqueLongGen())], length=100),
        [0.05, 0.25, 0.5, 0.75, 0.95], conf)

@incompat
@disable_ansi_mode  # ANSI mode is tested in test_hash_groupby_approx_percentile_long_single_ansi
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
def test_hash_groupby_approx_percentile_long_single(aqe_enabled):
    conf = {'spark.sql.adaptive.enabled': aqe_enabled}
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', StringGen(nullable=False)),
                                     ('v', UniqueLongGen())], length=100),
        0.5, conf)


@incompat
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
@allow_non_gpu('ObjectHashAggregateExec', 'ShuffleExchangeExec')
def test_hash_groupby_approx_percentile_long_single_ansi(aqe_enabled):
    """
    Tests approx_percentile with ANSI mode enabled.
    Note: In ANSI mode, the test query exercises ObjectHashAggregateExec and ShuffleExchangeExec,
          which fall back to CPU.
    """
    conf = {'spark.sql.adaptive.enabled': aqe_enabled}
    conf.update(ansi_enabled_conf)
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', StringGen(nullable=False)),
                                     ('v', UniqueLongGen())], length=100),
        0.5, conf)


@incompat
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
def test_hash_groupby_approx_percentile_double(aqe_enabled):
    conf = {'spark.sql.adaptive.enabled': aqe_enabled}
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', StringGen(nullable=False)),
                                     ('v', DoubleGen())], length=100),
        [0.05, 0.25, 0.5, 0.75, 0.95], conf)

@incompat
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
def test_hash_groupby_approx_percentile_double_single(aqe_enabled):
    conf = {'spark.sql.adaptive.enabled': aqe_enabled}
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', StringGen(nullable=False)),
                                     ('v', DoubleGen())], length=100),
        0.05, conf)

@incompat
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
@ignore_order(local=True)
@allow_non_gpu('TakeOrderedAndProjectExec', 'Alias', 'Cast', 'ObjectHashAggregateExec', 'AggregateExpression',
    'ApproximatePercentile', 'Literal', 'ShuffleExchangeExec', 'HashPartitioning', 'CollectLimitExec')
def test_hash_groupby_approx_percentile_partial_fallback_to_cpu(aqe_enabled):
    conf = {
        'spark.rapids.sql.hashAgg.replaceMode': 'partial',
        'spark.sql.adaptive.enabled': aqe_enabled,
    }

    def approx_percentile_query(spark):
        df = gen_df(spark, [('k', StringGen(nullable=False)),
                            ('v', DoubleGen())], length=100)
        df.createOrReplaceTempView("t")
        return spark.sql("select k, approx_percentile(v, array(0.1, 0.2)) from t group by k")

    assert_gpu_fallback_collect(lambda spark: approx_percentile_query(spark), 'ApproximatePercentile', conf)

@incompat
@allow_non_gpu('Alias', 'ObjectHashAggregateExec', 'AggregateExpression',
    'ApproximatePercentile', 'Literal', 'ShuffleExchangeExec')
@pytest.mark.parametrize('percentile', ['0.5', 'array(0.25, 0.75)'], ids=['scalar', 'array'])
@pytest.mark.parametrize('decimal_type, values', [
    (DecimalType(9, -50), [(Decimal('1e50'),), (Decimal('2e50'),), (Decimal('3e50'),)]),
    (DecimalType(0, 0), [(None,)]),
], ids=['extreme_scale', 'zero_precision'])
def test_approx_percentile_unsupported_decimal_type_fallback(percentile, decimal_type, values):
    schema = StructType([StructField('v', decimal_type)])
    assert_gpu_fallback_collect(
        lambda spark: spark.createDataFrame(values, schema).selectExpr(
            f'percentile_approx(v, {percentile})'),
        'ApproximatePercentile',
        {'spark.sql.legacy.allowNegativeScaleOfDecimal': 'true',
         'spark.sql.ansi.enabled': 'false',
         'spark.sql.adaptive.enabled': 'false'})


@incompat
@ignore_order(local=True)
def test_hash_groupby_approx_percentile_decimal32():
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', RepeatSeqGen(ByteGen(nullable=False), length=2)),
                                     ('v', DecimalGen(6, 2))]),
        [0.05, 0.25, 0.5, 0.75, 0.95])


@incompat
@ignore_order(local=True)
@disable_ansi_mode  # ANSI mode is tested with test_hash_groupby_approx_percentile_decimal_single_ansi.
def test_hash_groupby_approx_percentile_decimal32_single():
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', RepeatSeqGen(ByteGen(nullable=False), length=2)),
                                     ('v', DecimalGen(6, 2))]),
        0.05)


@incompat
@ignore_order(local=True)
@allow_non_gpu('ObjectHashAggregateExec', 'ShuffleExchangeExec')
def test_hash_groupby_approx_percentile_decimal_single_ansi():
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', RepeatSeqGen(ByteGen(nullable=False), length=2)),
                                     ('v', DecimalGen(6, 2))]),
        0.05,
        conf=copy_and_update(ansi_enabled_conf, {}))


@incompat
@ignore_order(local=True)
def test_hash_groupby_approx_percentile_decimal64():
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', RepeatSeqGen(ByteGen(nullable=False), length=2)),
                                     ('v', DecimalGen(10, 9))]),
        [0.05, 0.25, 0.5, 0.75, 0.95])

@incompat
@disable_ansi_mode  # ANSI mode is tested with test_hash_groupby_approx_percentile_decimal_single_ansi.
@ignore_order(local=True)
def test_hash_groupby_approx_percentile_decimal64_single():
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', RepeatSeqGen(ByteGen(nullable=False), length=2)),
                                     ('v', DecimalGen(10, 9))]),
        0.05)

@incompat
@ignore_order(local=True)
def test_hash_groupby_approx_percentile_decimal128():
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', RepeatSeqGen(ByteGen(nullable=False), length=2)),
                                     ('v', DecimalGen(19, 18))]),
        [0.05, 0.25, 0.5, 0.75, 0.95])

@incompat
@disable_ansi_mode  # ANSI mode is tested with test_hash_groupby_approx_percentile_decimal_single_ansi.
@ignore_order(local=True)
def test_hash_groupby_approx_percentile_decimal128_single():
    compare_percentile_approx(
        lambda spark: gen_df(spark, [('k', RepeatSeqGen(ByteGen(nullable=False), length=2)),
                                     ('v', DecimalGen(19, 18))]),
        0.05)

# The percentile approx tests differ from other tests because we do not expect the CPU and GPU to produce the same
# results due to the different algorithms being used. Instead we compute an exact percentile on the CPU and then
# compute approximate percentiles on CPU and GPU and assert that the GPU numbers are accurate within some percentage
# of the CPU numbers
def compare_percentile_approx(df_fun, percentiles, conf = {}, reduction = False):

    # create SQL statements for exact and approx percentiles
    p_exact_sql = create_percentile_sql("percentile", percentiles, reduction)
    p_approx_sql = create_percentile_sql("approx_percentile", percentiles, reduction)

    def run_exact(spark):
        df = df_fun(spark)
        df.createOrReplaceTempView("t")
        return spark.sql(p_exact_sql)

    def run_approx(spark):
        df = df_fun(spark)
        df.createOrReplaceTempView("t")
        return spark.sql(p_approx_sql)

    # run exact percentile on CPU
    exact = run_with_cpu(run_exact, 'COLLECT', conf)

    # run approx_percentile on CPU and GPU
    approx_cpu, approx_gpu = run_with_cpu_and_gpu(run_approx, 'COLLECT', conf)

    assert len(exact) == len(approx_cpu)
    assert len(exact) == len(approx_gpu)

    for i in range(len(exact)):
        cpu_exact_result = exact[i]
        cpu_approx_result = approx_cpu[i]
        gpu_approx_result = approx_gpu[i]

        # assert that keys match
        if not reduction:
            assert cpu_exact_result['k'] == cpu_approx_result['k']
            assert cpu_exact_result['k'] == gpu_approx_result['k']

        # extract the percentile result column
        exact_percentile = cpu_exact_result['the_percentile']
        cpu_approx_percentile = cpu_approx_result['the_percentile']
        gpu_approx_percentile = gpu_approx_result['the_percentile']

        if exact_percentile is None:
            assert cpu_approx_percentile is None
            assert gpu_approx_percentile is None
        else:
            assert cpu_approx_percentile is not None
            assert gpu_approx_percentile is not None
            if isinstance(exact_percentile, list):
                for j in range(len(exact_percentile)):
                    assert cpu_approx_percentile[j] is not None
                    assert gpu_approx_percentile[j] is not None
                    gpu_delta = abs(float(gpu_approx_percentile[j]) - float(exact_percentile[j]))
                    cpu_delta = abs(float(cpu_approx_percentile[j]) - float(exact_percentile[j]))
                    if gpu_delta > cpu_delta:
                        # GPU is less accurate so make sure we are within some tolerance
                        if gpu_delta == 0:
                            assert abs(gpu_delta / cpu_delta) - 1 < 0.001
                        else:
                            assert abs(cpu_delta / gpu_delta) - 1 < 0.001
            else:
                gpu_delta = abs(float(gpu_approx_percentile) - float(exact_percentile))
                cpu_delta = abs(float(cpu_approx_percentile) - float(exact_percentile))
                if gpu_delta > cpu_delta:
                    # GPU is less accurate so make sure we are within some tolerance
                    if gpu_delta == 0:
                        assert abs(gpu_delta / cpu_delta) - 1 < 0.001
                    else:
                        assert abs(cpu_delta / gpu_delta) - 1 < 0.001

def create_percentile_sql(func_name, percentiles, reduction):
    if reduction:
        if isinstance(percentiles, list):
            return """select {}(v, array({})) as the_percentile from t""".format(
                func_name, ",".join(str(i) for i in percentiles))
        else:
            return """select {}(v, {}) as the_percentile from t""".format(
                func_name, percentiles)
    else:
        if isinstance(percentiles, list):
            return """select k, {}(v, array({})) as the_percentile from t group by k order by k""".format(
                func_name, ",".join(str(i) for i in percentiles))
        else:
            return """select k, {}(v, {}) as the_percentile from t group by k order by k""".format(
                func_name, percentiles)


@ignore_order
@pytest.mark.parametrize('data_gen', [_grpkey_strings_with_extra_nulls], ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_grpby_avg_nulls(data_gen, conf):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100).groupby('a')
          .agg(f.avg('c')),
        conf=copy_and_update(conf, {'spark.sql.ansi.enabled': 'false'}))

@ignore_order
@pytest.mark.parametrize('data_gen', [_grpkey_strings_with_extra_nulls], ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_grpby_avg_nulls_ansi(data_gen, conf):
    local_conf = copy_and_update(conf, {'spark.sql.ansi.enabled': 'true'})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100).groupby('a')
          .agg(f.avg('c')),
        conf=local_conf)

@ignore_order
@pytest.mark.parametrize('data_gen', [_grpkey_strings_with_extra_nulls], ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_reduction_avg_nulls(data_gen, conf):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
          .agg(f.avg('c')),
        conf=copy_and_update(conf, {'spark.sql.ansi.enabled': 'false'}))

@ignore_order
@pytest.mark.parametrize('data_gen', [_grpkey_strings_with_extra_nulls], ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_hash_reduction_avg_nulls_ansi(data_gen, conf):
    local_conf = copy_and_update(conf, {'spark.sql.ansi.enabled': 'true'})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=100)
          .agg(f.avg('c')),
        conf=local_conf)

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', _no_overflow_ansi_gens, ids=idfn)
def test_sum_ansi_enabled(data_gen):
    def do_it(spark):
        df = gen_df(spark, [('a', data_gen), ('b', data_gen)], length=100)
        return df.groupBy('a').agg(f.sum("b"))

    assert_gpu_and_cpu_are_equal_collect(do_it,
        conf={'spark.sql.ansi.enabled': 'true'})

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', _no_overflow_ansi_gens, ids=idfn)
def test_count_when_ansi_enabled(data_gen):
    def do_it(spark):
        df = gen_df(spark, [('a', data_gen), ('b', data_gen)], length=100)
        return df.groupBy('a').agg(f.count("b"), f.count("*"))

    assert_gpu_and_cpu_are_equal_collect(do_it,
        conf={'spark.sql.ansi.enabled': 'true'})

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', _no_overflow_ansi_gens, ids=idfn)
def test_no_fallback_when_ansi_enabled(data_gen):
    def do_it(spark):
        df = gen_df(spark, [('a', data_gen), ('b', data_gen)], length=100)
        # coalescing because first/last are not deterministic
        df = df.coalesce(1).orderBy("a", "b")
        return df.groupBy('a').agg(f.first("b"), f.last("b"), f.min("b"), f.max("b"))

    assert_gpu_and_cpu_are_equal_collect(do_it,
        conf={'spark.sql.ansi.enabled': 'true'})

_STD_VARIANCE_OVERFLOW_SENTINEL = '__STD_VARIANCE_OVERFLOW__'
_STD_VARIANCE_FIELDS = {
    'stddev(b)', 'stddev_pop(b)', 'stddev_samp(b)',
    'variance(b)', 'var_pop(b)', 'var_samp(b)'
}

def _canonicalize_std_variance_overflow_value(value):
    # Only NaN and +Infinity are accepted overflow sentinels for std/variance
    # over finite inputs: they can be explained by overflow plus partial merge
    # order. -Infinity would indicate a different issue (e.g. negative M2 /
    # sign bug) and must not be canonicalized away.
    if isinstance(value, float) and (math.isnan(value) or value == math.inf):
        return _STD_VARIANCE_OVERFLOW_SENTINEL
    return value

def _canonicalize_std_variance_overflow_rows(rows):
    return [
        Row(**{
            field: _canonicalize_std_variance_overflow_value(row[field])
            if field in _STD_VARIANCE_FIELDS else row[field]
            for field in row.__fields__
        }) if isinstance(row, Row) and hasattr(row, "__fields__") else row
        for row in rows
    ]

def _canonicalize_std_variance_overflow_results(cpu, gpu):
    return (
        _canonicalize_std_variance_overflow_rows(cpu),
        _canonicalize_std_variance_overflow_rows(gpu))

def _assert_std_variance(data_gen, conf, result_canonicalize_func_before_compare=None):
    local_conf = copy_and_update(conf, {
        'spark.rapids.sql.castDecimalToFloat.enabled': 'true'})
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, data_gen, length=1000),
        "data_table",
        'select ' +
        'stddev(b),' +
        'stddev_pop(b),' +
        'stddev_samp(b),' +
        'variance(b),' +
        'var_pop(b),' +
        'var_samp(b)' +
        ' from data_table group by a',
        conf=local_conf,
        result_canonicalize_func_before_compare=result_canonicalize_func_before_compare)
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, data_gen, length=1000),
        "data_table",
        'select ' +
        'stddev(b),' +
        'stddev_samp(b)'
        ' from data_table',
        conf=local_conf,
        result_canonicalize_func_before_compare=result_canonicalize_func_before_compare)


# Tests for standard deviation and variance aggregations on common finite values.
@ignore_order(local=True)
@approximate_float
@incompat
@pytest.mark.parametrize('data_gen', _init_list_with_decimals_and_common_floats, ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_std_variance(data_gen, conf):
    _assert_std_variance(data_gen, conf)


# Extremely large FP inputs can make the true variance overflow double precision.
# Spark CPU and GPU may surface that overflow as NaN or +Infinity depending only on
# accumulation order. Keep this corner coverage, but compare those overflow
# sentinels loosely. -Infinity is not an accepted overflow sentinel because
# stddev/variance over finite inputs cannot reach it via overflow alone.
# See https://github.com/NVIDIA/spark-rapids/issues/14681.
@ignore_order(local=True)
@approximate_float
@incompat
@pytest.mark.parametrize('data_gen', _std_variance_extreme_fp_gens, ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
def test_std_variance_extreme_floating_point(data_gen, conf):
    _assert_std_variance(
        data_gen,
        conf,
        result_canonicalize_func_before_compare=_canonicalize_std_variance_overflow_results)


@ignore_order(local=True)
@approximate_float
@incompat
@pytest.mark.parametrize('data_gen', [_grpkey_strings_with_extra_nulls], ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
@pytest.mark.parametrize('ansi_enabled', ['true', 'false'])
def test_std_variance_nulls(data_gen, conf, ansi_enabled):
    local_conf = copy_and_update(conf, {'spark.sql.ansi.enabled': ansi_enabled})
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, data_gen, length=1000),
        "data_table",
        'select ' +
        'stddev(c),' +
        'stddev_pop(c),' +
        'stddev_samp(c),' +
        'variance(c),' +
        'var_pop(c),' +
        'var_samp(c)' +
        ' from data_table group by a',
        conf=local_conf)
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, data_gen, length=1000),
        "data_table",
        'select ' +
        'stddev(c),' +
        'stddev_samp(c)'
        ' from data_table',
        conf=local_conf)


@ignore_order(local=True)
@approximate_float
@allow_non_gpu('NormalizeNaNAndZero',
               'HashAggregateExec', 'SortAggregateExec',
               'Cast',
               'ShuffleExchangeExec', 'HashPartitioning', 'SortExec',
               'StddevPop', 'StddevSamp', 'VariancePop', 'VarianceSamp',
               'SortArray', 'Alias', 'Literal', 'Count',
               'AggregateExpression', 'ProjectExec')
@pytest.mark.parametrize('data_gen', _init_list, ids=idfn)
@pytest.mark.parametrize('conf', get_params(_confs, params_markers_for_confs), ids=idfn)
@pytest.mark.parametrize('replace_mode', _replace_modes_non_distinct, ids=idfn)
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=idfn)
@pytest.mark.xfail(condition=is_databricks104_or_later(), reason='https://github.com/NVIDIA/spark-rapids/issues/4963')
def test_std_variance_partial_replace_fallback(data_gen,
                                               conf,
                                               replace_mode,
                                               aqe_enabled):
    local_conf = copy_and_update(conf, {'spark.rapids.sql.hashAgg.replaceMode': replace_mode,
                                        'spark.sql.adaptive.enabled': aqe_enabled})

    exist_clz = ['StddevPop', 'StddevSamp', 'VariancePop', 'VarianceSamp',
                 'GpuStddevPop', 'GpuStddevSamp', 'GpuVariancePop', 'GpuVarianceSamp']
    non_exist_clz = []

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: gen_df(spark, data_gen, length=1000)
            .groupby('a')
            .agg(
                f.stddev('b'),
                f.stddev_pop('b'),
                f.stddev_samp('b'),
                f.variance('b'),
                f.var_pop('b'),
                f.var_samp('b')
            ),
        exist_classes=','.join(exist_clz),
        non_exist_classes=','.join(non_exist_clz),
        conf=local_conf)

    exist_clz = ['StddevSamp',
                 'GpuStddevSamp']
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: gen_df(spark, data_gen, length=1000)
            .agg(
                f.stddev('b'),
                f.stddev_samp('b')
            ),
        exist_classes=','.join(exist_clz),
        non_exist_classes=','.join(non_exist_clz),
        conf=local_conf)

#
# Test min/max aggregations on simple type (integer) keys and nested type values.
#
gens_for_max_min = [byte_gen, short_gen, int_gen, long_gen,
    float_gen, double_gen,
    string_gen, boolean_gen,
    date_gen, timestamp_gen,
    DecimalGen(precision=12, scale=2),
    DecimalGen(precision=36, scale=5),
    null_gen, binary_gen,
    StructGen([('b', binary_gen)]),
    ArrayGen(binary_gen),
    StructGen([('a', ArrayGen(binary_gen))])] + array_gens_sample + struct_gens_sample
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen',  gens_for_max_min, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_min_max_in_groupby_and_reduction(data_gen):
    df_gen = [('a', data_gen), ('b', RepeatSeqGen(IntegerGen(), length=20))]

    # test max
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, df_gen),
        "hash_agg_table",
        'select b, max(a) from hash_agg_table group by b',
        copy_and_update(_float_conf, {}))
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, df_gen),
        "hash_agg_table",
        'select max(a) from hash_agg_table',
        copy_and_update(_float_conf, {}))

    # test min
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, df_gen, length=1024),
        "hash_agg_table",
        'select b, min(a) from hash_agg_table group by b',
        copy_and_update(_float_conf, {}))
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : gen_df(spark, df_gen, length=1024),
        "hash_agg_table",
        'select min(a) from hash_agg_table',
        copy_and_update(_float_conf, {}))

@ignore_order(local=True)
@pytest.mark.parametrize('values', [
    [b'\x00', b'\x7f', b'\x80', b'\xff', None],
    [b'\x80', b'\x80\x00', b'\x80\x00\xff', b'\x80\x01', None],
    [b'', b'\x00', b'\xff', None],
    [None],
    # AQE may replace an empty grouped result with Spark's EmptyRelationExec.
    pytest.param([], marks=allow_non_gpu('EmptyRelationExec'))],
    ids=['unsigned', 'prefix', 'empty_binary', 'all_null', 'empty_input'])
@pytest.mark.parametrize('grouped', [False, True], ids=['reduction', 'groupby'])
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=['no_aqe', 'aqe'])
@pytest.mark.parametrize('batch_size', ['250', '1g'], ids=['small_batches', 'single_batch'])
def test_min_max_binary(values, grouped, aqe_enabled, batch_size):
    def do_it(spark):
        # Exercise both single-buffer and multi-buffer partial aggregation across partitions.
        rows = [(key, value) for _ in range(128) for key in range(3) for value in values]
        schema = StructType([StructField('key', IntegerType(), False),
                             StructField('value', BinaryType(), True)])
        df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 4), schema)
        agg = df.groupBy('key') if grouped else df
        return agg.agg(f.min('value'), f.max('value'))

    assert_gpu_and_cpu_are_equal_collect(do_it, conf={
        'spark.rapids.sql.batchSizeBytes': batch_size,
        'spark.sql.adaptive.enabled': aqe_enabled})

# Some Spark implementations will optimize this aggregation as a
# complete aggregation (i.e.: only one aggregation node in the plan)
@ignore_order(local=True)
def test_hash_aggregate_complete_with_grouping_expressions():
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark : spark.range(10).withColumn("id2", f.col("id")),
        "hash_agg_complete_table",
        "select id, avg(id) from hash_agg_complete_table group by id, id2 + 1")

@ignore_order(local=True)
@pytest.mark.parametrize('cast_key_to', ["byte", "short", "int",
    "long", "string", "DECIMAL(38,5)"], ids=idfn)
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NO_ANSI"])
def test_hash_agg_force_pre_sort(cast_key_to, ansi):
    def do_it(spark):
        # limit long value to avoid overflow in ANSI mode
        # limit key value range to avoid ANSI cast overflow to BYTE
        gen = StructGen([("key", UniqueLongGen()), ("value", LongGen(min_val=-100, max_val=100))], nullable=False)
        df = gen_df(spark, gen)
        return df.selectExpr("CAST((key % 127) as " + cast_key_to + ") as key", "value").groupBy("key").sum("value")
    assert_gpu_and_cpu_are_equal_collect(do_it,
        conf={'spark.rapids.sql.agg.forceSinglePassPartialSort': True,
            'spark.rapids.sql.agg.singlePassPartialSortEnabled': True,
            'spark.sql.ansi.enabled': ansi})

@ignore_order(local=True)
@pytest.mark.parametrize("gen", [
    binary_gen,
    ArrayGen(binary_gen),
    ArrayGen(ArrayGen(binary_gen)),
    StructGen([('s1', int_gen), ('b2', binary_gen)]),
    StructGen([('s1', int_gen), ('b2', ArrayGen(ArrayGen(binary_gen)))])], ids=idfn)
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NO_ANSI"])
@allow_non_gpu('ShuffleExchangeExec')
def test_group_by_binary(gen, ansi):
    # we do not generate enough rows for an int_gen to overflow in ansi mode
    gen_list = [('c_binary', gen), ('c_int', int_gen)]
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark: gen_df(spark, gen_list),
        "tab",
        "select c_binary, sum(c_int) from tab group by c_binary",
        conf={'spark.sql.ansi.enabled': ansi})

def local_aggregate_gen(spark, bucketed_table, group_key):
    df = spark.table(bucketed_table).filter(f.length('str_val') > 1).groupBy(group_key)
    return df.agg(
        f.sum(f.col('int_val') * 2),
        f.max(f.col('int_val') * f.col('int_val')),
        f.min(f.col('int_val') + f.col('normal_key')))

def local_aggregate_gen_with_filter(spark, bucketed_table, group_key):
    return spark.sql(f"""SELECT
            {group_key},
            SUM(int_val * 2) FILTER (WHERE int_val > 1) AS sum_filtered,
            MAX(int_val * int_val) AS max_square,
            MIN(int_val + normal_key) FILTER (WHERE normal_key > 0) AS min_sum
        FROM {bucketed_table}
        WHERE LENGTH(str_val) > 1
        GROUP BY {group_key}
        """)

# collect_list is a ImperativeAggregate, Spark will create ObjectHashAggregateExec because of it
def local_object_hash_aggregate_gen(spark, bucketed_table, group_key):
    return spark.sql(f"""
        SELECT {group_key}, EXPLODE(collect_lst)
        FROM (
            SELECT {group_key},
                COLLECT_LIST(str_val) FILTER (WHERE LENGTH(str_val) <= 5) AS collect_lst
            FROM {bucketed_table}
            WHERE int_val > 1
            GROUP BY {group_key}
        )""")

hash_agg_conf = {"spark.rapids.sql.foldLocalAggregate.enabled": 'true',
                 "spark.sql.test.forceApplySortAggregate": 'false'}
sort_agg_conf = {"spark.rapids.sql.foldLocalAggregate.enabled": 'true',
                 "spark.sql.test.forceApplySortAggregate": 'true'}


@ignore_order(local=True)
@disable_ansi_mode #https://github.com/NVIDIA/spark-rapids/issues/5120 Multiply does not work in ANSI mode yet, but the rest should be fine
@pytest.mark.skipif(is_databricks_runtime(), reason="This rule is not applied onto Databricks shims")
@pytest.mark.parametrize("aqe_enabled", ["true", "false"], ids=idfn)
@pytest.mark.parametrize("agg_conf", [hash_agg_conf, sort_agg_conf], ids=idfn)
@pytest.mark.parametrize("agg_transform_fn",
                         [local_aggregate_gen,
                          local_aggregate_gen_with_filter,
                          local_object_hash_aggregate_gen],
                         ids=['local_agg_gen', 'local_agg_gen_filter', 'local_object_hash_agg_gen'])
def test_fold_local_aggregate(spark_tmp_table_factory, aqe_enabled, agg_conf, agg_transform_fn):
    # The SUM aggregations should not overflow in ANSI mode because they are all integer values
    # and the number of rows is relatively small
    # --- Create bucketed table ---
    bucketed_table = spark_tmp_table_factory.get()

    def write_bucket_table(spark):
        df = gen_df(spark, [('bucket_key', LongGen(nullable=False)),
                            ('normal_key', LongGen(nullable=False)),
                            ('str_val', StringGen(pattern="(.|\n){1,10}")),
                            ('int_val', int_gen),
                            ('long_val', long_gen)])
        return df.write.bucketBy(8, "bucket_key").format('parquet').mode("overwrite") \
            .saveAsTable(bucketed_table)

    with_cpu_session(write_bucket_table)

    run_conf = agg_conf.copy()
    run_conf.update({"spark.sql.adaptive.enabled": aqe_enabled})

    def run_and_capture_plan(spark, get_df_function):
        df = get_df_function(spark)
        # execute the plan so that the final adaptive plan is available when AQE is on
        df.collect()
        return str(df._jdf.queryExecution().executedPlan())

    # case 1: can apply because the group key matches the bucket key
    run_spark_fn = lambda spark: agg_transform_fn(spark, bucketed_table, 'bucket_key')
    plan_str = with_gpu_session(
        lambda spark: run_and_capture_plan(spark, run_spark_fn), conf=run_conf)
    aggregate_nodes = plan_str.count("GpuHashAggregate (")
    # two-stage aggregate should be folded into one
    assert aggregate_nodes == 1, "Unexpected SparkPlan: " + plan_str
    assert_gpu_and_cpu_are_equal_collect(run_spark_fn, conf=run_conf)

    # case 2: cannot apply because shuffle is being injected
    run_spark_fn = lambda spark: agg_transform_fn(spark, bucketed_table, 'normal_key')
    plan_str = with_gpu_session(
        lambda spark: run_and_capture_plan(spark, run_spark_fn), conf=run_conf)
    aggregate_nodes = plan_str.count("GpuHashAggregate (")
    # two-stage aggregate should be 2x the number of logical aggregates
    assert aggregate_nodes == 2, "Unexpected SparkPlan: " + plan_str
    assert_gpu_and_cpu_are_equal_collect(run_spark_fn, conf=run_conf)


@pytest.mark.parametrize('data_gen', integral_gens, ids=idfn)
def test_hash_reduction_bitwise(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: unary_op_df(spark, data_gen, length=5).selectExpr(
            "bit_and(a)",
            "bit_or(a)",
            "bit_xor(a)"))


@ignore_order(local=True)
@pytest.mark.parametrize('int_gen', integral_gens, ids=idfn)
def test_hash_groupby_bitwise(int_gen):
    data_gen = [('a', ByteGen()), ('b', int_gen)]
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark: gen_df(spark, data_gen, length=1024),
        "hash_agg_table",
        "select a, bit_and(b), bit_or(b), bit_xor(b) from hash_agg_table group by a")


_jvm_long_max = 9223372036854775807
_jvm_long_min = -9223372036854775808

def test_sum_long_ansi_reduction_overflow():
    conf = {'spark.sql.ansi.enabled': 'true'}
    overflow_data = [(1, _jvm_long_max - 100), (1, 101), (2, _jvm_long_max // 2 + 10), (2, _jvm_long_max // 2 + 20), (3, 100), (3, 200)]
    schema = StructType([StructField("group_key", IntegerType()), StructField("long_val", LongType())])
    assert_gpu_and_cpu_error(lambda s: s.createDataFrame(overflow_data, schema).select(f.sum('long_val')).show(), conf=conf, error_message='overflow')

def test_sum_long_ansi_reduction_negative_overflow():
    conf = {'spark.sql.ansi.enabled': 'true'}
    negative_overflow_data = [(1, _jvm_long_min + 100), (1, -101), (2, -100), (2, -200)]
    schema = StructType([StructField("group_key", IntegerType()), StructField("long_val", LongType())])
    assert_gpu_and_cpu_error(lambda s: s.createDataFrame(negative_overflow_data, schema).select(f.sum('long_val')).show(), conf=conf, error_message='overflow')

def test_sum_long_ansi_groupby_overflow():
    conf = {'spark.sql.ansi.enabled': 'true'}
    overflow_data = [(1, _jvm_long_max - 100), (1, 101), (2, _jvm_long_max // 2 + 10), (2, _jvm_long_max // 2 + 20), (3, 100), (3, 200)]
    schema = StructType([StructField("group_key", IntegerType()), StructField("long_val", LongType())])
    assert_gpu_and_cpu_error(lambda s: s.createDataFrame(overflow_data, schema).groupBy('group_key').agg(f.sum('long_val')).collect(), conf=conf, error_message='overflow')

def test_sum_long_ansi_groupby_negative_overflow():
    conf = {'spark.sql.ansi.enabled': 'true'}
    overflow_data = [(1, _jvm_long_max - 100), (1, 101), (2, _jvm_long_max // 2 + 10), (2, _jvm_long_max // 2 + 20), (3, 100), (3, 200)]
    negative_overflow_data = [(1, _jvm_long_min + 100), (1, -101), (2, -100), (2, -200)]
    schema = StructType([StructField("group_key", IntegerType()), StructField("long_val", LongType())])
    assert_gpu_and_cpu_error(lambda s: s.createDataFrame(negative_overflow_data, schema).groupBy('group_key').agg(f.sum('long_val')).collect(), conf=conf, error_message='overflow')

# Average does the SUM as a Double so there should be no overflow happening
@approximate_float
def test_avg_long_ansi_reduction_overflow():
    conf = {'spark.sql.ansi.enabled': 'true'}
    overflow_data = [(1, _jvm_long_max - 100), (1, 101), (2, _jvm_long_max // 2 + 10), (2, _jvm_long_max // 2 + 20), (3, 100), (3, 200)]
    schema = StructType([StructField("group_key", IntegerType()), StructField("long_val", LongType())])
    assert_gpu_and_cpu_are_equal_collect(lambda s: s.createDataFrame(overflow_data, schema).select(f.avg('long_val')), conf=conf)

# Average does the SUM as a Double so there should be no overflow happening
@approximate_float
@ignore_order
def test_avg_long_ansi_groupby_overflow():
    conf = {'spark.sql.ansi.enabled': 'true'}
    overflow_data = [(1, _jvm_long_max - 100), (1, 101), (2, _jvm_long_max // 2 + 10), (2, _jvm_long_max // 2 + 20), (3, 100), (3, 200)]
    schema = StructType([StructField("group_key", IntegerType()), StructField("long_val", LongType())])
    assert_gpu_and_cpu_are_equal_collect(lambda s: s.createDataFrame(overflow_data, schema).groupBy('group_key').agg(f.avg('long_val')), conf=conf)


@approximate_float
@ignore_order
@pytest.mark.parametrize("ansi", [True, False], ids=["ANSI", "NO_ANSI"])
@pytest.mark.parametrize('data_type', [byte_gen, short_gen, int_gen, long_gen, DecimalGen(4,0), DecimalGen(10,0), DecimalGen(12,0), DecimalGen(38,0)], ids=idfn)
def test_avg_divide_by_zero(data_type, ansi):
    conf = {'spark.sql.ansi.enabled': ansi,
            'spark.rapids.sql.castFloatToDecimal.enabled': True}
    dt = data_type.data_type
    assert_gpu_and_cpu_are_equal_collect(lambda s: s.range(127).select((f.col("id") % f.lit(2)).alias("k"), 
        f.col("id").cast(dt).alias("v")).groupBy("k").agg(f.avg(f.when(f.col("k") > 0, f.col("v")).otherwise(None))),
            conf=conf)

@ignore_order
def test_hash_agg_with_aliased_grouping_key_in_result_expr():
    """
    Test that GpuHashAggregateExec correctly handles GpuAlias in resultExpressions.
    """
    def do_it(spark):
        spark.conf.set("spark.sql.shuffle.partitions", "4")

        # Create two datasets
        df1 = spark.range(100).selectExpr(
            "id % 5 as warehouse_id",
            "id % 3 as year_col",
            "cast(id * 10 as long) as sales"
        )

        df2 = spark.range(100).selectExpr(
            "id % 5 as warehouse_id",
            "id % 3 as year_col",
            "cast(id * 20 as long) as sales"
        )

        # Use year_col in groupBy but alias it in the aggregate result
        agg1 = df1.groupBy("warehouse_id", "year_col") \
            .agg(f.sum("sales").alias("total")) \
            .select(
                f.col("warehouse_id"),
                f.col("year_col").alias("year"),
                f.col("total").alias("sales_1")
            )

        agg2 = df2.groupBy("warehouse_id", "year_col") \
            .agg(f.sum("sales").alias("total")) \
            .select(
                f.col("warehouse_id"),
                f.col("year_col").alias("year"),
                f.col("total").alias("sales_2")
            )

        union_result = agg1.union(agg2)

        # Aggregate over union - groups by different keys than union children
        final = union_result.groupBy("warehouse_id", "year") \
            .agg(f.sum("sales_1").alias("combined_sales"))

        return final

    assert_gpu_and_cpu_are_equal_collect(
        do_it,
        conf={
            "spark.sql.adaptive.enabled": "true"
        }
    )


@pytest.mark.parametrize('conf', [
    {},
    {'spark.sql.execution.replaceHashWithSortAgg': 'true'},
], ids=idfn)
def test_sort_aggregate_distinct_preserves_order(conf):
    # SPARK-58210 enables replaceHashWithSortAgg by default in Spark 4.3, causing Spark to
    # plan SortAggregateExec and remove the outer SortExec. Converting SortAggregateExec to
    # GpuHashAggregateExec must preserve row order.
    def do_it(spark):
        spark.range(0, 10000).selectExpr(
            "CAST((id * 37) % 1000 AS INT) AS k"
        ).createOrReplaceTempView("sort_agg_distinct_a")
        return spark.sql(
            "SELECT DISTINCT k FROM (SELECT k FROM sort_agg_distinct_a ORDER BY k LIMIT 5000) "
            "ORDER BY k"
        )

    assert_gpu_and_cpu_are_equal_collect(do_it, conf=conf)


@pytest.mark.skipif(not is_spark_340_or_later(), reason="OFFSET requires Spark 3.4+")
@allow_non_gpu('CollectLimitExec')
@pytest.mark.parametrize('conf', [
    {},
    {'spark.sql.execution.replaceHashWithSortAgg': 'true'},
], ids=idfn)
def test_sort_aggregate_distinct_offset_preserves_order(conf):
    # With OFFSET, Spark drops the SortExec below GlobalLimitExec when SortAggregateExec
    # advertises outputOrdering; losing that order returns the wrong rows after OFFSET.
    def do_it(spark):
        spark.range(0, 10000).selectExpr(
            "CAST((id * 37) % 1000 AS INT) AS k"
        ).createOrReplaceTempView("sort_agg_offset_a")
        return spark.sql(
            "SELECT DISTINCT k FROM (SELECT k FROM sort_agg_offset_a ORDER BY k LIMIT 5000) "
            "ORDER BY k OFFSET 10"
        )

    assert_gpu_and_cpu_are_equal_collect(do_it, conf=conf)


@pytest.mark.skipif(
    is_databricks_runtime(),
    reason="Databricks EliminateSorts treats collect_list as order-irrelevant and removes "
           "sortWithinPartitions below Aggregate")
def test_sort_aggregate_collect_list_preserves_order():
    # When replaceHashWithSortAgg plans SortAggregateExec over sortWithinPartitions("k", "v"),
    # RAPIDS must retain the child sort for collect_list and preserve output row order.
    def do_it(spark):
        return spark.range(0, 2000, 1, 1).selectExpr(
            "CAST((id * 37) % 53 AS INT) AS k",
            "CAST((id * 97) % 1000 AS INT) AS v"
        ).sortWithinPartitions("k", "v").groupBy("k").agg(f.collect_list("v").alias("vs"))

    def assert_sort_agg_plan(cpu_plan, gpu_plan):
        cpu_names = [n.getClass().getSimpleName()
                     for n in collect_plan_nodes(cpu_plan, include_wrapped=True)]
        assert "SortAggregateExec" in cpu_names, \
            "Expected CPU SortAggregateExec in:\n{}".format(cpu_plan)
        sort_agg_idx = cpu_names.index("SortAggregateExec")
        assert "SortExec" in cpu_names[sort_agg_idx + 1:], \
            "Expected CPU SortExec below SortAggregateExec in:\n{}".format(cpu_plan)

        gpu_names = [n.getClass().getSimpleName()
                     for n in collect_plan_nodes(gpu_plan, include_wrapped=True)]
        assert "SortAggregateExec" not in gpu_names, \
            "Expected SortAggregateExec to be replaced on GPU in:\n{}".format(gpu_plan)
        assert "GpuHashAggregateExec" in gpu_names, \
            "Expected GpuHashAggregateExec in:\n{}".format(gpu_plan)
        gpu_agg_idx = gpu_names.index("GpuHashAggregateExec")
        assert "GpuSortExec" in gpu_names[:gpu_agg_idx], \
            "Expected post-agg GpuSortExec preserving output ordering in:\n{}".format(gpu_plan)
        assert "GpuSortExec" in gpu_names[gpu_agg_idx + 1:], \
            "Expected retained child GpuSortExec below GpuHashAggregateExec in:\n{}".format(gpu_plan)

    # On Spark 4.3+ replaceHashWithSortAgg is enabled by default so test with default settings;
    # on earlier Spark versions enable it explicitly to exercise the SortAggregateExec path.
    conf = {} if is_spark_430_or_later() else {'spark.sql.execution.replaceHashWithSortAgg': 'true'}
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it, conf=conf, gpu_plan_assertion=assert_sort_agg_plan)
    # Also verify intra-group collect_list element order with default settings on all versions.
    assert_gpu_and_cpu_are_equal_collect(lambda spark: do_it(spark).orderBy("k"))


@allow_non_gpu('BroadcastHashJoinExec', 'BroadcastExchangeExec', 'HashedRelationBroadcastMode',
               'AttributeReference', 'KnownFloatingPointNormalized', 'NormalizeNaNAndZero')
def test_sort_aggregate_streamed_broadcast_join_preserves_order():
    # Hash joins propagate streamedPlan.outputOrdering, so RemoveRedundantSorts can eliminate an
    # outer ORDER BY above a CPU BroadcastHashJoinExec whose streamed child is SortAggregateExec.
    # GpuSortAggregateExecMeta must still preserve output ordering across the hash join.
    def do_it(spark):
        a = spark.range(0, 200, 1, 1).select(
            ((f.col("id") * 37) % 50).alias("k"),
            f.col("id").cast("string").alias("v"),
        )
        b = spark.range(0, 50, 1, 1).select(
            f.col("id").alias("k"),
            (f.col("id") * 10).alias("w"),
        )
        return a.groupBy("k").agg(f.max("v").alias("mv")) \
            .join(f.broadcast(b), "k").orderBy("k")

    assert_gpu_and_cpu_are_equal_collect(
        do_it,
        conf={
            'spark.sql.adaptive.enabled': 'false',
            'spark.sql.shuffle.partitions': '1',
            'spark.cudf.sql.exec.BroadcastHashJoinExec': 'false',
        })


@ignore_order
def test_sort_aggregate_grouping_key_not_selected():
    # String max() plans SortAggregateExec on all Spark versions.
    # Verify:
    # 1) Spark 3.5-4.1 LazyList in sameOrderExpressions is materialized so GpuSortExec serializes.
    # 2) Spark 3.3 unprojected grouping keys in outputOrdering do not fail binding or sort on
    #    non-leading keys when an earlier grouping key is omitted from the output.
    def make_df(spark):
        return spark.range(0, 200, 1, 2).select(
            ((f.col("id") * 37) % 23).alias("k1"),
            ((f.col("id") * 17) % 7).alias("k2"),
            f.col("id").cast("string").alias("s"),
        )

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: make_df(spark).groupBy("k1").agg(f.max("s").alias("ms")))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: make_df(spark).groupBy("k1").agg(f.max("s").alias("ms")).select("ms"))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: make_df(spark).groupBy("k1", "k2")
        .agg(f.max("s").alias("ms")).select("k1", "ms"))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: make_df(spark).groupBy("k1", "k2")
        .agg(f.max("s").alias("ms")).select("k2", "ms"))

