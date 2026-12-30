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

from decimal import Decimal
import pytest
from asserts import (assert_cpu_and_gpu_are_equal_collect_with_capture,
                     assert_equal_with_signed_zero, assert_gpu_and_cpu_error,
                     run_with_cpu_and_gpu)
from data_gen import *
from marks import approximate_float, datagen_overrides, disable_ansi_mode, incompat
from spark_session import is_before_spark_340
import pyspark.sql.functions as f

_native_conf = {'spark.cudf.sql.expression.native.enabled': 'true'}
_split_conf = {'spark.rapids.sql.batchSizeBytes': '256',
               'spark.cudf.sql.tiered.project.enabled': 'true'}
_native_num_gens = [byte_gen, short_gen, int_gen, long_gen, float_gen, double_gen, DecimalGen(7, 3),
    DecimalGen(7, -2), DecimalGen(8, 7), DecimalGen(18, 0), DecimalGen(18, 6),
    DecimalGen(36, 5), DecimalGen(30, -5), DecimalGen(38, 10)]
def _assert_native_equal(func, conf=None):
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        func, exist_classes='GpuNativeExpression', non_exist_classes='GpuCpuBridgeExpression',
        conf=copy_and_update(_native_conf, conf or {}))
@pytest.mark.parametrize('data_gen', _native_num_gens, ids=idfn)
@disable_ansi_mode
def test_native_multiply(data_gen):
    dt = data_gen.data_type
    _assert_native_equal(lambda spark: binary_op_df(spark, data_gen).select(
        f.col('a') * f.col('b'), f.col('a') * f.lit(2).cast(dt),
        f.lit(-3).cast(dt) * f.col('b'), f.col('a') * f.lit(None).cast(dt)), _split_conf)
@pytest.mark.parametrize('data_gen', [ByteGen(min_val=-10, max_val=10, special_cases=[]),
    ShortGen(min_val=-180, max_val=180, special_cases=[]),
    IntegerGen(min_val=-46000, max_val=46000, special_cases=[]),
    LongGen(min_val=-3 * 10**9, max_val=3 * 10**9, special_cases=[]),
    DecimalGen(7, 2), DecimalGen(18, 4), DecimalGen(19, 6)], ids=idfn)
def test_native_multiply_ansi(data_gen):
    _assert_native_equal(
        lambda spark: binary_op_df(spark, data_gen).select(f.col('a') * f.col('b')),
        ansi_enabled_conf)
@pytest.mark.parametrize('data_gen,factor', [
    (ByteGen(False, 64, 127, []), 4), (ShortGen(False, 20000, 32767, []), 2),
    (IntegerGen(False, 1500000000, INT_MAX, []), 2), (LongGen(False, 5 * 10**18, LONG_MAX, []), 2),
    (DecimalGen(38, 0, nullable=False, full_precision=True, special_cases=[]), 10)], ids=idfn)
def test_native_multiply_ansi_overflow(data_gen, factor):
    assert_gpu_and_cpu_error(lambda spark: unary_op_df(spark, data_gen, length=16).select(
        f.col('a') * f.lit(factor).cast(data_gen.data_type)).collect(),
        copy_and_update(_native_conf, ansi_enabled_conf), 'ArithmeticException')
@incompat
@approximate_float
@datagen_overrides(seed=0, reason='https://github.com/NVIDIA/spark-rapids/issues/9847')
@pytest.mark.parametrize('data_gen', _native_num_gens + [DecimalGen(38, 38)], ids=idfn)
@disable_ansi_mode
def test_native_round_bround(data_gen):
    _assert_native_equal(lambda spark: unary_op_df(spark, data_gen).selectExpr(
        'round(a)', 'round(a, -1)', 'round(a, 2)', 'round(a, 10)',
        'bround(a)', 'bround(a, -1)', 'bround(a, 2)', 'bround(a, 10)'), _split_conf)
@incompat
@disable_ansi_mode
def test_native_float_special_values_round_bround():
    cases = [-0.0, 0.0, -0.001, -0.5, -1.0, -1.5, -2.5, float('nan'), float('inf'), float('-inf')]
    rows = [(i, c, c) for i, c in enumerate(cases)]
    def query(spark):
        return spark.createDataFrame(
            spark.sparkContext.parallelize(rows, 1), 'id int, f float, d double').selectExpr(
            'id', 'round(f, 0)', 'bround(f, 0)', 'round(f, 2)', 'round(f, -1)',
            'round(d, 0)', 'bround(d, 0)', 'round(d, 310)', 'round(d, -310)',
            'bround(d, 310)', 'bround(d, -310)')
    _assert_native_equal(query)
    (from_cpu, _), (from_gpu, _) = run_with_cpu_and_gpu(
        query, 'COLLECT_WITH_DATAFRAME', conf=_native_conf)
    assert_equal_with_signed_zero(from_cpu, from_gpu)
@pytest.mark.skipif(is_before_spark_340(), reason='ANSI round overflow requires Spark 3.4.0+')
@pytest.mark.parametrize('fn,gen,scale', [
    ('round', ByteGen(False, 125, 127, []), -1), ('bround', ShortGen(False, 32766, 32767, []), -1),
    ('round', IntegerGen(False, INT_MAX - 2, INT_MAX, []), -1),
    ('round', LongGen(False, 5 * 10**18, LONG_MAX, []), -19)], ids=idfn)
def test_native_round_bround_ansi_overflow(fn, gen, scale):
    assert_gpu_and_cpu_error(lambda spark: unary_op_df(spark, gen, length=16).selectExpr(
        f'{fn}(a, {scale})').collect(),
        copy_and_update(_native_conf, ansi_enabled_conf), 'ArithmeticException')
@disable_ansi_mode
def test_native_filter_and_tiered_project_cse():
    cols = [('l', LongGen(min_val=-10000, max_val=10000)), ('d', DecimalGen(15, 4))]
    def query(spark):
        sub = f.round(f.col('d'), 2) * f.col('d')
        return gen_df(spark, cols, length=256).filter(
            (f.round(f.col('l'), -1) * f.lit(2) > 0) | f.col('l').isNull()).select(
            sub.alias('s1'), f.round(sub, 3).alias('s2'), f.bround(sub, 1).alias('s3'),
            (f.col('l') * f.round(f.col('l'), -2)).alias('lp'))
    _assert_native_equal(query, _split_conf)
_spark_45786_schema = (
    'id int, a1 decimal(30,13), b1 decimal(31,27), a2 decimal(38,6), b2 decimal(4,4), '
    'a3 decimal(15,0), b3 decimal(29,25), a4 decimal(16,15), b4 decimal(32,25)')
_spark_45786_rows = [
    (0, Decimal('-54308893161297999.6671621913551'), Decimal('-5888.641282905120139488560275690'),
     Decimal('-14120025096157587712113961295153.858047'), Decimal('-0.4652'),
     Decimal('-240810500742726'), Decimal('-5677.6988688550027099967697071'),
     Decimal('7.373869966938343'), Decimal('-4499746.1621629778670096972323632')),
    (1, None, Decimal('1.0'), None, Decimal('0.2500'), Decimal('0'), None, None, None)]
@pytest.mark.parametrize('allow_prec_loss', ['true', 'false'])
@disable_ansi_mode
def test_native_decimal_multiply_spark_45786(allow_prec_loss):
    _assert_native_equal(lambda spark: spark.createDataFrame(
        spark.sparkContext.parallelize(_spark_45786_rows, 1), _spark_45786_schema).select(
        'id', f.col('a1') * f.col('b1'), f.col('a2') * f.col('b2'),
        f.col('a3') * f.col('b3'), f.col('a4') * f.col('b4')),
        {'spark.sql.decimalOperations.allowPrecisionLoss': allow_prec_loss})
def test_native_decimal_multiply_spark_45786_ansi_overflow():
    conf = copy_and_update(_native_conf, ansi_enabled_conf,
                           {'spark.sql.decimalOperations.allowPrecisionLoss': 'false'})
    assert_gpu_and_cpu_error(lambda spark: spark.createDataFrame(
        spark.sparkContext.parallelize(_spark_45786_rows, 1), _spark_45786_schema).select(
        f.col('a1') * f.col('b1')).collect(), conf, 'ArithmeticException')
@pytest.mark.skipif(is_before_spark_340(), reason='GpuDecimalRemainder requires Spark 3.4.0+')
def test_native_ansi_decimal_long_remainder_narrow_output():
    cols = [('a', DecimalGen(30, 0)), ('b', DecimalGen(17, 11, special_cases=[Decimal('1.25')])),
            ('c', DecimalGen(8, 5, special_cases=[Decimal('2.5')]))]
    def query(spark):
        df = gen_df(spark, cols, length=64).filter((f.col('b') != 0) & (f.col('c') != 0))
        return df.select((f.col('a') % f.col('b')) * f.lit(1), f.col('a') % f.col('c'))
    _assert_native_equal(query, ansi_enabled_conf)
