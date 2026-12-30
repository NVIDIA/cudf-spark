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

from decimal import Decimal
import os

import pytest

from asserts import (assert_gpu_and_cpu_are_equal_collect, assert_gpu_fallback_collect,
    assert_cpu_and_gpu_are_equal_collect_with_capture, assert_equal)
from conftest import is_not_utc
from data_gen import *
from pyspark import StorageLevel
import pyspark.sql.functions as f
from spark_session import (with_cpu_session, with_gpu_session, with_spark_session, is_spark_35x,
    is_spark_local_mode, is_before_spark_340, is_spark_350_or_351, is_databricks173_or_later,
    _get_plugin_conf)
from join_test import create_df
from marks import (incompat, allow_non_gpu, ignore_order, disable_ansi_mode, inject_oom,
    large_data_test)
import pyspark.mllib.linalg as mllib
import pyspark.ml.linalg as ml

enable_vectorized_confs = [{"spark.sql.inMemoryColumnarStorage.enableVectorizedReader": "true"},
                           {"spark.sql.inMemoryColumnarStorage.enableVectorizedReader": "false"}]

# Many tests sort the results, so use a sortable decimal generator as many Spark versions
# fail to sort some large decimals properly.
_cache_decimal_gens = [decimal_gen_32bit, decimal_gen_64bit, orderable_decimal_gen_128bit]
_cache_single_array_gens_no_null = [ArrayGen(gen) for gen in all_basic_gens_no_null + _cache_decimal_gens]

decimal_struct_gen= StructGen([['child0', sub_gen] for ind, sub_gen in enumerate(_cache_decimal_gens)])

@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
@allow_non_gpu('CollectLimitExec')
def test_passing_gpuExpr_as_Expr(enable_vectorized_conf):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : unary_op_df(spark, string_gen)
            .select(f.col("a")).na.drop()
            .groupBy(f.col("a"))
            .agg(f.count(f.col("a")).alias("count_a"))
            .orderBy(f.col("count_a").desc(), f.col("a"))
            .cache()
            .limit(50), enable_vectorized_conf)

# creating special cases to just remove -0.0 because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min Spark version we can drop this
double_special_cases = [
    DoubleGen.make_from(1, DOUBLE_MAX_EXP, DOUBLE_MAX_FRACTION),
    DoubleGen.make_from(0, DOUBLE_MAX_EXP, DOUBLE_MAX_FRACTION),
    DoubleGen.make_from(1, DOUBLE_MIN_EXP, DOUBLE_MAX_FRACTION),
    DoubleGen.make_from(0, DOUBLE_MIN_EXP, DOUBLE_MAX_FRACTION),
    0.0, 1.0, -1.0, float('inf'), float('-inf'), float('nan'),
    NEG_DOUBLE_NAN_MAX_VALUE
]

all_gen = [StringGen(), ByteGen(), ShortGen(), IntegerGen(), LongGen(),
           pytest.param(FloatGen(special_cases=[FLOAT_MIN, FLOAT_MAX, 0.0, 1.0, -1.0]), marks=[incompat]),
           pytest.param(DoubleGen(special_cases=double_special_cases), marks=[incompat]),
           BooleanGen(), DateGen(), TimestampGen()] + _cache_decimal_gens

@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
@ignore_order
def test_cache_join(data_gen, enable_vectorized_conf):
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    conf=copy_and_update(enable_vectorized_conf, {"spark.sql.adaptive.enabled": "false"})
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 500)
        cached = left.join(right, left.a == right.r_a, 'Inner').cache()
        cached.count() # populates cache
        return cached
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=conf)

@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
# We are OK running everything on CPU until we complete 'https://github.com/NVIDIA/spark-rapids/issues/360'
# because we have an explicit check in our code that disallows InMemoryTableScan to have anything other than
# AttributeReference
@allow_non_gpu(any=True)
@ignore_order
def test_cached_join_filter(data_gen, enable_vectorized_conf):
    data = data_gen
    def do_join(spark):
        left, right = create_df(spark, data, 500, 500)
        cached = left.join(right, left.a == right.r_a, 'Inner').cache()
        cached.count() #populates the cache
        return cached.filter("a is not null")
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=enable_vectorized_conf)

@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
@ignore_order
def test_cache_expand_exec(data_gen, enable_vectorized_conf):
    def op_df(spark, length=2048):
        cached = gen_df(spark, StructGen([
            ('a', data_gen),
            ('b', IntegerGen())], nullable=False), length=length).cache()
        cached.count() # populate the cache
        return cached.rollup(f.col("a"), f.col("b")).agg(f.col("b"))

    assert_gpu_and_cpu_are_equal_collect(op_df, conf=enable_vectorized_conf)

@pytest.mark.parametrize('data_gen', [all_basic_struct_gen, StructGen([['child0', StructGen([['child1', byte_gen]])]]),
                                      ArrayGen(
                                          StructGen([['child0', StringGen()],
                                                     ['child1',
                                                      StructGen([['child0', IntegerGen()]])]])),
                                      decimal_struct_gen] + _cache_single_array_gens_no_null + all_gen, ids=idfn)
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
@allow_non_gpu('CollectLimitExec')
def test_cache_partial_load(data_gen, enable_vectorized_conf):
    def partial_return(col):
        def partial_return_cache(spark):
            return two_col_df(spark, data_gen, string_gen).select(f.col("a"), f.col("b")).cache().limit(50).select(col)
        return partial_return_cache
    assert_gpu_and_cpu_are_equal_collect(partial_return(f.col("a")), conf=enable_vectorized_conf)
    assert_gpu_and_cpu_are_equal_collect(partial_return(f.col("b")), conf=enable_vectorized_conf)

@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
@allow_non_gpu('CollectLimitExec')
@ignore_order
def test_cache_reverse_order(enable_vectorized_conf):
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    conf=copy_and_update(enable_vectorized_conf, {"spark.sql.adaptive.enabled": "false"})
    col0 = StructGen([['child0', StructGen([['child1', byte_gen]])]])
    col1 = StructGen([['child0', byte_gen]])
    def partial_return():
        def partial_return_cache(spark):
            return two_col_df(spark, col0, col1).select(f.col("a"), f.col("b")).cache().select(f.col("b"), f.col("a"))
        return partial_return_cache
    assert_gpu_and_cpu_are_equal_collect(partial_return(), conf=conf)

@allow_non_gpu('CollectLimitExec')
def test_cache_diff_req_order(spark_tmp_path):
    def n_fold(spark):
        data_path_cpu = spark_tmp_path + '/PARQUET_DATA/{}/{}'
        data = spark.range(100).selectExpr(
            "cast(id as double) as col0",
            "cast(id - 100 as double) as col1",
            "cast(id * 2 as double) as col2",
            "rand(100) as col3",
            "rand(200) as col4")

        num_buckets = 10
        with_random = data.selectExpr("*", "cast(rand(0) * {} as int) as BUCKET".format(num_buckets)).cache()
        for test_bucket in range(0, num_buckets):
            with_random.filter(with_random.BUCKET == test_bucket).drop("BUCKET") \
                .write.parquet(data_path_cpu.format("test_data", test_bucket))
            with_random.filter(with_random.BUCKET != test_bucket).drop("BUCKET") \
                .write.parquet(data_path_cpu.format("train_data", test_bucket))

    with_cpu_session(n_fold)

# allow non gpu when time zone is non-UTC because of https://github.com/NVIDIA/spark-rapids/issues/9653'
non_utc_orc_save_table_allow = ['DataWritingCommandExec', 'WriteFilesExec'] if is_not_utc() else []

# This test doesn't allow negative scale for Decimals as ` df.write.mode('overwrite').parquet(data_path)`
# writes parquet which doesn't allow negative decimals
@pytest.mark.parametrize('data_gen', [StringGen(), ByteGen(), ShortGen(), IntegerGen(), LongGen(),
                                      ArrayGen(
                                          StructGen([['child0', StringGen()],
                                                     ['child1',
                                                      StructGen([['child0', IntegerGen()]])]])),
                                     pytest.param(FloatGen(special_cases=[FLOAT_MIN, FLOAT_MAX, 0.0, 1.0, -1.0]), marks=[incompat]),
                                     pytest.param(DoubleGen(special_cases=double_special_cases), marks=[incompat]),
                                     BooleanGen(), DateGen(), TimestampGen(), decimal_gen_32bit, decimal_gen_64bit,
                                     orderable_decimal_gen_128bit] + _cache_single_array_gens_no_null, ids=idfn)
@pytest.mark.parametrize('ts_write', ['TIMESTAMP_MICROS', 'TIMESTAMP_MILLIS'])
@pytest.mark.parametrize('enable_vectorized', ['true', 'false'], ids=idfn)
@ignore_order
@allow_non_gpu("SortExec", "ShuffleExchangeExec", "RangePartitioning", *non_utc_orc_save_table_allow)
def test_cache_columnar(spark_tmp_path, data_gen, enable_vectorized, ts_write):
    data_path_gpu = spark_tmp_path + '/PARQUET_DATA'
    def read_parquet_cached(data_path):
        def write_read_parquet_cached(spark):
            df = unary_op_df(spark, data_gen)
            df.write.mode('overwrite').parquet(data_path)
            cached = spark.read.parquet(data_path).cache()
            cached.count()
            return cached.select(f.col("a"))
        return write_read_parquet_cached
    # rapids-spark doesn't support LEGACY read for parquet
    conf={'spark.sql.legacy.parquet.datetimeRebaseModeInWrite': 'CORRECTED',
          'spark.sql.legacy.parquet.datetimeRebaseModeInRead' : 'CORRECTED',
          # set the int96 rebase mode values because its LEGACY in databricks which will preclude this op from running on GPU
          'spark.sql.legacy.parquet.int96RebaseModeInWrite' : 'CORRECTED',
          'spark.sql.legacy.parquet.int96RebaseModeInRead' : 'CORRECTED',
          'spark.sql.inMemoryColumnarStorage.enableVectorizedReader' : enable_vectorized,
          'spark.sql.parquet.outputTimestampType': ts_write}

    assert_gpu_and_cpu_are_equal_collect(read_parquet_cached(data_path_gpu), conf)

@pytest.mark.parametrize('data_gen', [all_basic_struct_gen, StructGen([['child0', StructGen([['child1', byte_gen]])]]),
                                      decimal_struct_gen,
                                      ArrayGen(
                                          StructGen([['child0', StringGen()],
                                                     ['child1',
                                                      StructGen([['child0', IntegerGen()]])]]))] + _cache_single_array_gens_no_null + all_gen, ids=idfn)
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
def test_cache_cpu_gpu_mixed(data_gen, enable_vectorized_conf):
    def func(spark):
        df = unary_op_df(spark, data_gen)
        df.cache().count()
        enabled = spark.conf.get("spark.rapids.sql.enabled")
        spark.conf.set("spark.rapids.sql.enabled", not enabled)

        return df.selectExpr("a")

    assert_gpu_and_cpu_are_equal_collect(func, conf=enable_vectorized_conf)

@pytest.mark.parametrize('enable_vectorized', ['false', 'true'], ids=idfn)
@pytest.mark.parametrize('with_x_session', [with_gpu_session, with_cpu_session])
# make_interval materializes CalendarIntervalType before this test extracts its fields.
# ProjectExec does not support CalendarIntervalType outputs, and this test intentionally
# allows that operator fallback rather than adding CalendarIntervalType output support.
@allow_non_gpu("ProjectExec", "Alias", "DateAddInterval", "MakeInterval", "Cast",
               "ExtractIntervalYears", "Year", "Month", "Second", "ExtractIntervalMonths",
               "ExtractIntervalSeconds", "SecondWithFraction", "ColumnarToRowExec")
@pytest.mark.parametrize('select_expr', [("NULL as d", "d"),
                                        # In order to compare the results, since pyspark doesn't
                                        # know how to parse interval types, we need to "extract"
                                        # values from the interval. NOTE, "extract" is a misnomer
                                        # because we are actually coverting the value to the
                                        # requested time precision, which is not actually extraction
                                        # i.e. 'extract(years from d) will actually convert the
                                        # entire interval to year
                                        ("make_interval(y,m,w,d,h,min,s) as d", ["cast(extract(years from d) as long)", "extract(months from d)", "extract(seconds from d)"])])
# https://github.com/NVIDIA/spark-rapids/issues/12700
@disable_ansi_mode
def test_cache_additional_types(enable_vectorized, with_x_session, select_expr):
    def with_cache(cache):
        select_expr_df, select_expr_project = select_expr

        def helper(spark):
            # the goal is to just get a DF of CalendarIntervalType, therefore limiting the values
            # so when we do get the individual parts of the interval, it doesn't overflow
            df = gen_df(spark, StructGen([('m', IntegerGen(min_val=-1000, max_val=1000, nullable=False)),
                                          ('y', IntegerGen(min_val=-10000, max_val=10000, nullable=False)),
                                          ('w', IntegerGen(min_val=-10000, max_val=10000, nullable=False)),
                                          ('h', IntegerGen(min_val=-10000, max_val=10000, nullable=False)),
                                          ('min', IntegerGen(min_val=-10000, max_val=10000, nullable=False)),
                                          ('d', IntegerGen(min_val=-10000, max_val=10000, nullable=False)),
                                          ('s', IntegerGen(min_val=-10000, max_val=10000, nullable=False))],
                                         nullable=False), seed=1)
            duration_df = df.selectExpr(select_expr_df)
            if (cache):
                duration_df.cache()
            duration_df.count
            df_1 = duration_df.selectExpr(select_expr_project)
            return df_1.collect()

        return helper

    cached_result = with_x_session(with_cache(True),
                                   conf={'spark.sql.legacy.parquet.datetimeRebaseModeInWrite': 'CORRECTED',
                                         'spark.sql.legacy.parquet.datetimeRebaseModeInRead': 'CORRECTED',
                                         'spark.sql.inMemoryColumnarStorage.enableVectorizedReader': enable_vectorized})
    reg_result = with_x_session(with_cache(False),
                                conf={'spark.sql.legacy.parquet.datetimeRebaseModeInWrite': 'CORRECTED',
                                      'spark.sql.legacy.parquet.datetimeRebaseModeInRead': 'CORRECTED',
                                      'spark.sql.inMemoryColumnarStorage.enableVectorizedReader': enable_vectorized})

    # NOTE: we aren't comparing cpu and gpu results, we are comparing the cached and non-cached results.
    assert_equal(reg_result, cached_result)

def generate_data_and_test_func_on_cached_df(with_x_session, func, data_gen, test_conf):
    df = lambda spark: unary_op_df(spark, data_gen)
    function_to_test_on_df(with_x_session, df, func, test_conf)

def function_to_test_on_df(with_x_session, df_gen, func_on_df, test_conf):
    def with_cache(cached):
        def helper(spark):
            _df = df_gen(spark)
            if cached:
                _df.cache().count()
            return func_on_df(_df)
        return helper

    reg_result = with_x_session(with_cache(False), test_conf)
    cached_result = with_x_session(with_cache(True), test_conf)

    assert_equal(reg_result, cached_result)

@pytest.mark.parametrize('aqe_enabled', ['true', 'false'])
@allow_non_gpu('InMemoryTableScanExec', 'ColumnarToRowExec')
def test_cache_project_partitioning(aqe_enabled):
    cached_frames = []

    def query(spark):
        cached = (spark.range(0, 100, 1, 16).selectExpr('id % 10 AS k', 'id AS v')
            .persist(StorageLevel.MEMORY_AND_DISK))
        cached_frames.append(cached)
        return cached.groupBy('k').agg(f.max('v').alias('max_v')).orderBy('k')

    conf = {
        'spark.sql.adaptive.enabled': aqe_enabled,
        'spark.sql.shuffle.partitions': '4'}
    try:
        assert_gpu_and_cpu_are_equal_collect(query, conf=conf)
    finally:
        for cached in cached_frames:
            cached.unpersist(blocking=True)


def _assert_cached_project_aggregate_equal(projected_input, aqe_enabled, conf=None,
        group_by='k', value='v'):
    # The cached aggregate must shuffle again when equal grouping keys occur in
    # different input partitions.
    cached_frames = []

    def query(spark):
        cached = projected_input(spark).persist(StorageLevel.MEMORY_AND_DISK)
        cached_frames.append(cached)
        return cached.groupBy(group_by).agg(f.max(value).alias('max_v')).orderBy(group_by)

    test_conf = copy_and_update({
        'spark.sql.adaptive.enabled': aqe_enabled,
        # Keep multiple partitions under AQE so coalescing cannot hide a missing shuffle.
        'spark.sql.adaptive.coalescePartitions.enabled': 'false',
        'spark.sql.shuffle.partitions': '4'}, conf or {})
    try:
        assert_gpu_and_cpu_are_equal_collect(query, conf=test_conf)
    finally:
        for cached in cached_frames:
            cached.unpersist(blocking=True)


@pytest.mark.parametrize('aqe_enabled', ['true', 'false'])
@allow_non_gpu('InMemoryTableScanExec', 'ColumnarToRowExec')
def test_cache_project_hash_partitioning(aqe_enabled):
    def projected_input(spark):
        source = gen_df(spark, [('id', LongGen(min_val=0, max_val=99, nullable=False))],
            length=256, seed=0)
        # Compute id on the GPU to keep the hash shuffle on the GPU.
        partitioned = source.selectExpr('id + 1 AS id').repartition(4, 'id')
        projected = partitioned.selectExpr('id % 10 AS k', 'id AS v')
        if spark.conf.get('spark.rapids.sql.enabled') == 'true':
            # AQE converts query stages to GPU during execution; inspect the completed plan.
            assert projected.collect(), 'Expected non-empty projected input'
            capture = spark._jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
            capture.assertContains(projected._jdf, 'GpuProjectExec')
            capture.assertContains(projected._jdf, 'GpuShuffleExchangeExec')
        return projected

    _assert_cached_project_aggregate_equal(projected_input, aqe_enabled)


@pytest.mark.parametrize('aqe_enabled', ['true', 'false'])
@allow_non_gpu('InMemoryTableScanExec', 'ColumnarToRowExec')
def test_cache_project_after_broadcast_join(aqe_enabled):
    def projected_input(spark):
        left = gen_df(spark, [('id', LongGen(min_val=0, max_val=99, nullable=False))],
            length=256, seed=0).selectExpr('id + 1 AS id').repartition(4, 'id')
        right = gen_df(spark, [('rid', LongGen(min_val=1, max_val=100, nullable=False))],
            length=100, seed=1)
        joined = left.join(f.broadcast(right), left.id == right.rid)
        projected = joined.selectExpr('id % 10 AS k', 'id AS v')
        if spark.conf.get('spark.rapids.sql.enabled') == 'true':
            # AQE converts query stages to GPU during execution; inspect the completed plan.
            assert projected.collect(), 'Expected non-empty projected input'
            capture = spark._jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
            capture.assertContains(projected._jdf, 'GpuProjectExec')
            capture.assertContains(projected._jdf, 'GpuShuffleExchangeExec')
            capture.assertContains(projected._jdf, 'GpuBroadcastHashJoinExec')
        return projected

    _assert_cached_project_aggregate_equal(projected_input, aqe_enabled)


@pytest.mark.parametrize('aqe_enabled', ['true', 'false'])
@pytest.mark.parametrize('join_strategy,non_ast_side', [
    ('broadcast', 'right'), ('shuffle', 'left')], ids=['broadcast_right', 'shuffle_left'])
@allow_non_gpu('InMemoryTableScanExec', 'ColumnarToRowExec')
def test_cache_project_after_split_condition_join(aqe_enabled, join_strategy, non_ast_side):
    def projected_input(spark):
        left = gen_df(spark, [
            ('id', LongGen(min_val=0, max_val=99, nullable=False)),
            ('probe', LongGen(min_val=0, max_val=99, nullable=False))],
            length=256, seed=0).selectExpr('id', 'probe + 1 AS probe').repartition(4, 'id')
        right = gen_df(spark, [
            ('rid', LongGen(min_val=0, max_val=99, nullable=False)),
            ('offset', LongGen(min_val=-1, max_val=1, nullable=False))],
            length=100, seed=1).selectExpr('rid + 1 AS rid', 'offset')
        # Force Add out of AST so the condition requires a pre-projection on this input.
        residual = (left.probe + 1 < right.rid) if non_ast_side == 'left' else (
            left.probe < right.rid + right['offset'])
        condition = (left.id == right.rid) & residual
        right = f.broadcast(right) if join_strategy == 'broadcast' else right.hint('merge')
        joined = left.join(right, condition)
        if spark.conf.get('spark.rapids.sql.enabled') == 'true':
            # AQE converts query stages to GPU during execution; inspect the completed plan.
            assert joined.collect(), 'Expected non-empty join output'
            capture = spark._jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
            capture.assertContains(joined._jdf, 'GpuProjectExec')
            capture.assertContains(joined._jdf, 'GpuShuffleExchangeExec')
            join_exec = ('GpuBroadcastHashJoinExec' if join_strategy == 'broadcast' else
                'GpuShuffledHashJoinExec')
            capture.assertContains(joined._jdf, join_exec)
            plan = joined._jdf.queryExecution().executedPlan().toString()
            assert f'_agpu_non_ast_{non_ast_side[0]}_' in plan, (
                'Expected join-condition pre-projection:\n' + plan)
        return joined

    _assert_cached_project_aggregate_equal(projected_input, aqe_enabled,
        conf={'spark.rapids.sql.test.forceNonAst': 'Add',
              'spark.rapids.sql.join.useShuffledSymmetricHashJoin': 'false',
              'spark.sql.autoBroadcastJoinThreshold': '-1',
              'spark.sql.adaptive.autoBroadcastJoinThreshold': '-1'},
        group_by='offset', value='id')


@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
@pytest.mark.parametrize('with_x_session', [with_gpu_session, with_cpu_session])
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
@pytest.mark.parametrize('batch_size', [{"spark.rapids.sql.batchSizeBytes": "100"}, {}], ids=idfn)
@ignore_order
def test_cache_count(data_gen, with_x_session, enable_vectorized_conf, batch_size):
    test_conf = copy_and_update(enable_vectorized_conf, batch_size)
    generate_data_and_test_func_on_cached_df(with_x_session, lambda df: df.count(), data_gen, test_conf)

@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
@pytest.mark.parametrize('with_x_session', [with_cpu_session, with_gpu_session])
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
@pytest.mark.parametrize('batch_size', [{"spark.rapids.sql.batchSizeBytes": "100"}, {}], ids=idfn)
@ignore_order
# This tests the cached and uncached values returned by collect on the CPU and GPU.
# When running on the GPU with the DefaultCachedBatchSerializer, to project the results Spark adds a ColumnarToRowExec
# to be able to show the results which will cause this test to throw an exception as it's not on the GPU so we have to
# add that case to the `allowed` list. As of now there is no way for us to limit the scope of allow_non_gpu based on a
# condition therefore we must allow it in all cases
@allow_non_gpu('ColumnarToRowExec')
def test_cache_multi_batch(data_gen, with_x_session, enable_vectorized_conf, batch_size):
    test_conf = copy_and_update(enable_vectorized_conf, batch_size)
    generate_data_and_test_func_on_cached_df(with_x_session, lambda df: df.collect(), data_gen, test_conf)

@pytest.mark.parametrize('data_gen', all_basic_map_gens + _cache_single_array_gens_no_null, ids=idfn)
@pytest.mark.parametrize('enable_vectorized', enable_vectorized_confs, ids=idfn)
def test_cache_map_and_array(data_gen, enable_vectorized):
    def helper(spark):
        df = gen_df(spark, StructGen([['a', data_gen]], nullable=False))
        df.persist()
        return df.selectExpr("a")

    assert_gpu_and_cpu_are_equal_collect(helper)

# UDT-bearing input operators and cached scans intentionally stay on the CPU.
@allow_non_gpu('InMemoryTableScanExec', 'ShuffleExchangeExec', 'ProjectExec',
    'SortAggregateExec', 'SortExec')
@pytest.mark.parametrize('aqe_enabled', ['true', 'false'])
@pytest.mark.parametrize('cache_input', ['rows', 'repartition', 'aggregate'])
@pytest.mark.parametrize('udt_column', ['all', 'mllib_v', 'ml_v', 'ml_array', 'ml_struct', 'ml_map'])
def test_cache_udt(aqe_enabled, cache_input, udt_column):
    schema = StructType([
        StructField('mllib_v', mllib.VectorUDT(), nullable=True),
        StructField('ml_v', ml.VectorUDT(), nullable=True),
        StructField('ml_array', ArrayType(ml.VectorUDT(), containsNull=True), nullable=False),
        StructField('ml_struct', StructType([
            StructField('v', ml.VectorUDT(), nullable=True)]), nullable=False),
        StructField('ml_map', MapType(StringType(), ml.VectorUDT(), valueContainsNull=True),
            nullable=False),
        StructField('decimal32', DecimalType(5, 2), nullable=False),
        StructField('decimal64', DecimalType(12, 2), nullable=False)])
    values = [
        (mllib.DenseVector([1, ]), ml.DenseVector([1, ]),
            [ml.DenseVector([1, ]), None], (ml.DenseVector([1, ]),),
            {'dense': ml.DenseVector([1, ]), 'null': None},
            Decimal('123.45'), Decimal('9876543210.12')),
        (mllib.SparseVector(1, [0, ], [1, ]), ml.SparseVector(1, [0, ], [1, ]),
            [ml.SparseVector(1, [0, ], [1, ])], (ml.SparseVector(1, [0, ], [1, ]),),
            {'sparse': ml.SparseVector(1, [0, ], [1, ])},
            Decimal('-12.34'), Decimal('-9876543210.12')),
        (None, None, [None], (None,), {'null': None}, Decimal('0.00'), Decimal('0.00'))]

    def fun(spark):
        df = spark.createDataFrame(spark.sparkContext.parallelize(values), schema)
        if udt_column != 'all':
            # Check each nested shape independently so a top-level UDT cannot mask a missing
            # recursive schema check. Keep decimal columns alongside each UDT.
            df = df.select(udt_column, 'decimal32', 'decimal64')
        if cache_input == 'repartition':
            df = df.repartition(2)
        elif cache_input == 'aggregate':
            columns = df.columns
            df = df.withColumn('key', f.monotonically_increasing_id()).groupBy('key').agg(
                *[f.first(c).alias(c) for c in columns]).select(*columns)
        df.cache().count()
        return df

    def canonicalize(cpu_result, gpu_result):
        # The generic result comparator does not handle vector UDT values. Check each round trip
        # against the source first, then give it stable strings for its final CPU/GPU comparison.
        expected = values if udt_column == 'all' else [
            (row[schema.fieldNames().index(udt_column)], row[-2], row[-1]) for row in values]
        # Shuffle output order is unspecified; compare the complete values in a stable order.
        expected = sorted(expected, key=lambda row: row[-2])
        cpu_result = sorted(cpu_result, key=lambda row: row[-2])
        gpu_result = sorted(gpu_result, key=lambda row: row[-2])
        assert cpu_result == expected, "CPU result not equal to source values"
        assert gpu_result == expected, "GPU result not equal to source values"
        return [repr(row) for row in cpu_result], [repr(row) for row in gpu_result]

    assert_gpu_fallback_collect(
        fun, 'InMemoryTableScanExec',
        conf={'spark.sql.adaptive.enabled': aqe_enabled, 'spark.sql.shuffle.partitions': '2'},
        result_canonicalize_func_before_compare=canonicalize)

# Generate these types in SQL and project strings because PySpark cannot collect calendar
# intervals. NullType supports GPU columnar caching but not Spark's CPU row-to-columnar
# conversion. Materialize the complete cache before projecting to exercise the AQE transition.
@allow_non_gpu('InMemoryTableScanExec', 'ShuffleExchangeExec', 'ProjectExec', 'ColumnarToRowExec')
@ignore_order(local=True)
@pytest.mark.parametrize('aqe_enabled', ['true', 'false'])
@pytest.mark.parametrize('cache_input', ['rows', 'repartition'])
@pytest.mark.parametrize('value_expr, gpu_cache', [
    ('null', True),
    ('array(null)', True),
    ("named_struct('code', null)", True),
    ('map(1, null)', True),
    ("named_struct('same', 7, 'same', 'second', '_pcbs_0', null)", True),
    ('make_interval(1, 2, 0, cast(id as int), 4, 5, 6.123456)', False),
    pytest.param("cast('2024-01-02 03:04:05.123456' as timestamp_ntz)", False,
        marks=pytest.mark.skipif(is_before_spark_340(),
            reason='SQL TIMESTAMP_NTZ syntax requires Spark 3.4 or newer'))],
    ids=['null', 'array_null', 'struct_null', 'map_null', 'duplicate_struct_null',
        'calendar_interval', 'timestamp_ntz'])
def test_cache_unsupported_row_to_columnar_types(aqe_enabled, cache_input, value_expr, gpu_cache):
    def fun(spark):
        df = spark.range(4).selectExpr('id',
            'case when id = 0 then null else {} end as value'.format(value_expr))
        if cache_input == 'repartition':
            df = df.repartition(2)
        df.cache().count()
        return df.selectExpr('id', 'cast(value as string) as value')

    conf = {'spark.sql.adaptive.enabled': aqe_enabled, 'spark.sql.shuffle.partitions': '2'}
    # Spark's default serializer keeps cache scans on the CPU, including GPU-supported types.
    gpu_cache_supported = gpu_cache and _pcbs_enabled
    if gpu_cache_supported:
        conf['spark.rapids.sql.exec.InMemoryTableScanExec'] = 'true'
    # Spark 3.5.0/3.5.1 cannot wrap a GPU cache scan in a table-cache stage (#10603).
    # AQE can create that stage for row input too, without an explicit repartition.
    # Databricks 17.3+ has no GPU replacement for that stage and also keeps its cache scan on CPU.
    aqe_cache_fallback = (aqe_enabled == 'true' and
                          (is_spark_350_or_351() or
                           (is_databricks173_or_later() and cache_input == 'repartition')))
    if gpu_cache_supported and not aqe_cache_fallback:
        assert_cpu_and_gpu_are_equal_collect_with_capture(
            fun, exist_classes='GpuInMemoryTableScanExec', conf=conf)
    else:
        assert_gpu_fallback_collect(fun, 'InMemoryTableScanExec', conf=conf)

@pytest.mark.parametrize('value_expr', ['null', 'array(null)',
    "named_struct('code', null)", 'map(1, null)'],
    ids=['null', 'array_null', 'struct_null', 'map_null'])
@pytest.mark.parametrize('materialization_mode', ['disabled', 'explainOnly', 'enabled'])
def test_cache_nulltype_mode_change_before_materialization(value_expr, materialization_mode):
    def oracle(spark):
        expected = spark.range(4).selectExpr('id',
            'cast({} as string) as value'.format(value_expr)).orderBy('id')
        return expected.schema, expected.collect()

    expected_schema, expected_rows = with_cpu_session(oracle)

    def check(spark):
        cached = spark.range(4).selectExpr('id', value_expr + ' as value').repartition(2).cache()
        try:
            # The cached AQE plan can capture a different execution mode at registration.
            if materialization_mode == 'explainOnly':
                spark.conf.set('spark.rapids.sql.mode', 'explainOnly')
            else:
                spark.conf.set('spark.rapids.sql.enabled',
                    str(materialization_mode == 'enabled').lower())
            assert cached.count() == 4
            actual = cached.selectExpr('id', 'cast(value as string) as value').orderBy('id')
            assert actual.schema == expected_schema
            assert actual.collect() == expected_rows
            if materialization_mode == 'enabled' and _pcbs_enabled:
                plan = actual._jdf.queryExecution().executedPlan().toString()
                if is_spark_350_or_351() or is_databricks173_or_later():
                    # AQE table-cache query stages require a CPU cache scan on these versions.
                    spark._jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback.assertDidFallBack(
                        actual._jdf, 'InMemoryTableScanExec')
                    assert 'GpuInMemoryTableScan' not in plan
                    assert 'GpuSort' in plan
                else:
                    assert 'GpuInMemoryTableScan' in plan
        finally:
            cached.unpersist(blocking=True)

    with_spark_session(check, conf={
        'spark.rapids.sql.enabled': str(materialization_mode != 'enabled').lower(),
        'spark.rapids.sql.mode': 'executeOnGPU',
        'spark.rapids.sql.exec.InMemoryTableScanExec': 'true',
        'spark.sql.adaptive.enabled': 'true',
        'spark.sql.shuffle.partitions': '2',
        # Keep the original session so execution observes the later mode change.
        'spark.sql.sources.bucketing.autoBucketedScan.enabled': 'false',
        'spark.sql.adaptive.applyFinalStageShuffleOptimizations': 'false'})

@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
@ignore_order(local=True)
def test_cache_daytimeinterval(enable_vectorized_conf):
    def test_func(spark):
        df = two_col_df(spark, DayTimeIntervalGen(), int_gen)
        df.cache().count()
        return df.selectExpr("b", "a")
    assert_gpu_and_cpu_are_equal_collect(test_func, enable_vectorized_conf)

# For AQE, test the computeStats(...) implementation in GpuInMemoryTableScanExec
# NOTE: this test is here because the necessary cache configuration is only 
# available when this test file is used
@ignore_order(local=True)
@allow_non_gpu("ShuffleExchangeExec", "ColumnarToRowExec")
@pytest.mark.parametrize("data_gen", integral_gens, ids=idfn)
def test_aqe_cache_join(data_gen):
    conf = {'spark.sql.adaptive.enabled': 'true'}
    def do_it(spark):
        df1 = unary_op_df(spark, data_gen).orderBy('a').cache()
        df2 = df1.alias('df2')
        return df1.join(df2, df1.a == df2.a, 'Outer')
    assert_gpu_and_cpu_are_equal_collect(do_it, conf=conf)

# TODO: remove this test after timezone support is added.
# This test is testing cache when InMemoryTableScanExec fallsback to the CPU which causes the HostColumnarToGPU
# to be pushed to the query plan which can cause ArrayIndexOutOfBoundsException
@ignore_order
@allow_non_gpu("InMemoryTableScanExec", "ProjectExec", "ColumnarToRowExec")
def test_inmem_cache_count():
    conf={"spark.sql.session.timeZone": "America/Los_Angeles"}
    function_to_test_on_df(with_gpu_session, lambda spark: unary_op_df(spark, int_gen).selectExpr("cast(a as timestamp)"), lambda df: df.count(), test_conf=conf)

@pytest.mark.parametrize('with_x_session', [with_gpu_session, with_cpu_session])
def test_batch_no_cols(with_x_session):
    function_to_test_on_df(with_x_session, lambda spark: unary_op_df(spark, int_gen).drop("a"), lambda df: df.count(), test_conf={})

@ignore_order(local=True)
@allow_non_gpu("ShuffleExchangeExec", "ColumnarToRowExec")
@pytest.mark.parametrize("data_gen", integral_gens, ids=idfn)
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
def test_aqe_cache_version_specific_behavior(data_gen, enable_vectorized_conf):
    """
    Test InMemoryTableScan + AQE behavior across Spark versions.
    - Spark 3.2.0-3.4.x: InMemoryTableScan works on GPU
    - Spark 3.5.0-3.5.1: InMemoryTableScan disabled by default due to missing InMemoryTableScanLike trait
    - Spark 3.5.2+: InMemoryTableScan works on GPU with proper trait support
    """

    def do_it(spark):
        df1 = unary_op_df(spark, data_gen).orderBy('a').cache()
        df2 = unary_op_df(spark, data_gen).withColumnRenamed("a", "r_a").cache()
        df1.count()
        df2.count()
        return df1.join(df2, df1.a == df2.r_a, 'Outer')

    assert_gpu_and_cpu_are_equal_collect(do_it, conf=enable_vectorized_conf)

@ignore_order(local=True)
@allow_non_gpu("CollectLimitExec", "ShuffleExchangeExec", "ColumnarToRowExec")
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
def test_persist_with_groupby_join_version_specific(enable_vectorized_conf):
    """
    Expected behavior:
    - Spark 3.2.0-3.4.x: InMemoryTableScan works on GPU
    - Spark 3.5.0-3.5.1: InMemoryTableScan falls back to CPU due to missing InMemoryTableScanLike trait
    - Spark 3.5.2+: InMemoryTableScan works on GPU with proper trait support
    """

    def do_it(spark):
        df = spark.range(0, 1000, 1, 2).select(
            f.col("id").alias("_1"),
            f.col("id").alias("_2")
        )

        ee = df.select(
            f.col("_1").alias("src"),
            f.col("_2").alias("dst")
        ).persist(StorageLevel.MEMORY_AND_DISK)
        ee.count()

        minNbrs1 = ee.groupBy("src").agg(
            f.min(f.col("dst")).alias("min_number")
        ).persist(StorageLevel.MEMORY_AND_DISK)
        minNbrs1.count()

        ee.join(minNbrs1, "src")

        return ee.join(minNbrs1, "src")

    assert_gpu_and_cpu_are_equal_collect(do_it, conf=enable_vectorized_conf)

@ignore_order(local=True)
# Ensure base allow list is a tuple to satisfy pytest hook concatenation
@allow_non_gpu("")
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
def test_cached_groupby_sum_version_specific(enable_vectorized_conf):
    """
    Validate aggregation on a cached query works without errors across Spark versions.
    Expected behavior:
    - Spark 3.5.0-3.5.1: InMemoryTableScan falls back to CPU by default
    - Spark 3.5.2+: InMemoryTableScan works on GPU
    """

    def do_it(spark):
        spark.sql(
            """
            SELECT id, value FROM VALUES (1, 10.0), (2, 20.0) AS t(id, value)
            """).createOrReplaceTempView("t_simple")

        df = spark.sql("""SELECT SUM(value) AS s FROM t_simple GROUP BY id""").cache()

        # Populate the cache
        df.count()
        return df

    assert_gpu_and_cpu_are_equal_collect(do_it, conf=enable_vectorized_conf)

_pcbs_serializer = 'com.nvidia.spark.ParquetCachedBatchSerializer'
_pcbs_enabled = os.environ.get('PYSP_TEST_spark_sql_cache_serializer', '') == _pcbs_serializer

# Each builder makes a single-partition frame (stable order) whose cached output carries NullType.
_nulltype_cache_builders = {
    'top_level': lambda spark: spark.range(0, 20, 1, 1).selectExpr('id', 'null as code'),
    'struct_child': lambda spark: spark.range(0, 20, 1, 1).selectExpr(
        'id', "named_struct('a', id, 'code', null) as properties"),
    'array_child': lambda spark: spark.range(0, 20, 1, 1).selectExpr('id', 'array(null) as arr'),
    'map_value': lambda spark: spark.range(0, 20, 1, 1).selectExpr('id', 'map(1, null) as m'),
    # Doubly-nested cases: .nested() propagates NULL to every level, so these stay on GPU too.
    'array_of_struct': lambda spark: spark.range(0, 20, 1, 1).selectExpr(
        'id', "array(named_struct('a', id, 'code', null)) as arr_of_struct"),
    'struct_of_array': lambda spark: spark.range(0, 20, 1, 1).selectExpr(
        'id', "named_struct('a', id, 'arr', array(null)) as s"),
    'struct_of_map': lambda spark: spark.range(0, 20, 1, 1).selectExpr(
        'id', "named_struct('a', id, 'm', map(1, null)) as s"),
    'map_of_struct': lambda spark: spark.range(0, 20, 1, 1).selectExpr(
        'id', "map(1, named_struct('a', id, 'code', null)) as m"),
    'array_of_array': lambda spark: spark.range(0, 20, 1, 1).selectExpr(
        'id', 'array(array(null)) as arr_of_arr'),
}

@pytest.mark.skipif(not _pcbs_enabled,
    reason="requires PCBS lane: "
           "PYSP_TEST_spark_sql_cache_serializer=com.nvidia.spark.ParquetCachedBatchSerializer")
# No @ignore_order: single-partition data already collects in a stable order, and its server-side
# sort would push a CPU ShuffleExchangeExec and cannot order the MAP<INT, VOID> value. The trailing
# collect transfers GPU columns to rows, so only that may be off the GPU.
@allow_non_gpu('ColumnarToRowExec')
@pytest.mark.parametrize('data_desc', list(_nulltype_cache_builders))
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
def test_cache_nulltype_on_gpu(data_desc, enable_vectorized_conf):
    build_df = _nulltype_cache_builders[data_desc]
    def func(spark):
        cached = build_df(spark).cache()
        cached.count()  # populate the cache so the read hits InMemoryTableScanExec
        return cached
    # InMemoryTableScanExec is disabled by default on Spark 3.5.0/3.5.1 (AQE, #10603). Force it on
    # and disable AQE so the scan stays on the GPU across all shims.
    dyn_conf = copy_and_update(enable_vectorized_conf,
        {'spark.rapids.sql.exec.InMemoryTableScanExec': 'true',
         'spark.sql.adaptive.enabled': 'false'})
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        func, exist_classes='GpuInMemoryTableScanExec', conf=dyn_conf)


@pytest.mark.skipif(not _pcbs_enabled,
    reason="requires PCBS lane: "
           "PYSP_TEST_spark_sql_cache_serializer=com.nvidia.spark.ParquetCachedBatchSerializer")
@allow_non_gpu('ColumnarToRowExec')
@inject_oom
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
def test_cache_binary_on_gpu(enable_vectorized_conf):
    schema = StructType([
        StructField('id', IntegerType(), nullable=False),
        StructField('payload', BinaryType(), nullable=True),
        StructField('nested', StructType([
            StructField('nested_payload', BinaryType(), nullable=True)]), nullable=False),
        StructField('array_payload', ArrayType(BinaryType(), containsNull=True), nullable=True),
        StructField('map_payload', MapType(IntegerType(), BinaryType(), valueContainsNull=True),
            nullable=True)])
    values = [
        (0, bytes([1]), (bytes([0, 255]),),
            [bytes([0, 255]), bytes(), None], {1: bytes([0, 255]), 2: bytes(), 3: None}),
        (1, bytes(), (bytes(),), [], {}),
        (2, None, (None,), None, None)]

    def func(spark):
        cached = spark.createDataFrame(
            spark.sparkContext.parallelize(values, numSlices=1), schema).cache()
        cached.count()  # populate the cache so the read hits InMemoryTableScanExec
        return cached

    dyn_conf = copy_and_update(enable_vectorized_conf,
        {'spark.rapids.sql.exec.InMemoryTableScanExec': 'true',
         'spark.sql.adaptive.enabled': 'false'})
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        func, exist_classes='GpuInMemoryTableScanExec', conf=dyn_conf)


_requires_pcbs_enabled = pytest.mark.skipif(not _pcbs_enabled,
    reason="requires PCBS: "
           "PYSP_TEST_spark_sql_cache_serializer=com.nvidia.spark.ParquetCachedBatchSerializer")

# Keeps the cached scan on the GPU across shims, as in the tests above.
_pcbs_gpu_scan_conf = {'spark.rapids.sql.exec.InMemoryTableScanExec': 'true',
                       'spark.sql.adaptive.enabled': 'false'}


@_requires_pcbs_enabled
@pytest.mark.parametrize('enable_vectorized_conf', enable_vectorized_confs, ids=idfn)
def test_cache_project_nested_binary_and_map(enable_vectorized_conf):
    def query(spark):
        cached = gen_df(spark, [
            ('discarded', StringGen('.{256,512}')),
            ('selected_map', MapGen(IntegerGen(nullable=False), binary_gen)),
            ('selected_binary', binary_gen)], length=4096).cache()
        cached.count()
        return cached.select('selected_binary', 'selected_map')

    conf = copy_and_update(_pcbs_gpu_scan_conf, enable_vectorized_conf)
    conf.update({'spark.rapids.sql.batchSizeBytes': '64k',
                 'spark.rapids.sql.cache.serializer.rowGroupSizeBytes': '8k'})
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        query, exist_classes='GpuInMemoryTableScanExec', conf=conf)


@_requires_pcbs_enabled
def test_cache_cpu_columnar_read():
    def find_cache_scan(plan):
        if 'InMemoryTableScan' in plan.nodeName():
            return plan
        children = plan.children().iterator()
        while children.hasNext():
            scan = find_cache_scan(children.next())
            if scan is not None:
                return scan
        return None

    def check(spark):
        source = spark.range(2000).selectExpr('id', 'cast(id as string) as value').cache()
        assert source.count() == 2000
        # Reading one cached relation while building another catches lost Hadoop settings.
        derived = source.select('value').cache()
        assert derived.count() == 2000
        scan = find_cache_scan(source._jdf.queryExecution().executedPlan())
        assert scan is not None and scan.supportsColumnar()
        # executeColumnar reaches the Spark package-private ParquetColumnVector path.
        assert scan.executeColumnar().count() > 0

    with_cpu_session(check, conf={'spark.sql.adaptive.enabled': 'false',
                                  'spark.rapids.sql.batchSizeBytes': '1k'})


@_requires_pcbs_enabled
@allow_non_gpu(any=True)
@pytest.mark.skipif(not is_spark_35x(), reason='reproduces the Spark 3.5 CPU cache scan')
def test_cache_cpu_scan_feeds_gpu_aggregate():
    def check(spark):
        cached = spark.range(10).selectExpr(
            'cast(id as string) as s',
            "cast('2026-01-01 00:00:00' as timestamp_ntz) as ts").cache()
        assert cached.count() == 10
        result = cached.groupBy('s').count()
        assert len(result.collect()) == 10
        spark._jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback.assertContains(
            result._jdf, 'HostColumnarToGpu')

    with_gpu_session(check, conf={'spark.sql.adaptive.enabled': 'false'})


def _cached_relation(spark, df):
    """Return the InMemoryRelation caching df. The serializer is handed rows, not columnar
    batches, unless the relation's cachedPlan supports columnar output."""
    cached = spark._jsparkSession.sharedState().cacheManager().lookupCachedData(df._jdf)
    assert cached.isDefined(), 'the DataFrame is not cached'
    return cached.get().cachedRepresentation()


def _assert_read_on_gpu_scan(spark, df):
    spark._jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback.assertContains(
        df._jdf, 'GpuInMemoryTableScanExec')


def _padded_value_col(value_bytes):
    """The id column zero-padded to 10 characters, then 'x' up to value_bytes."""
    return f.rpad(f.lpad(f.col('id').cast('string'), 10, '0'), value_bytes, 'x')


@_requires_pcbs_enabled
@allow_non_gpu(any=True)
@pytest.mark.parametrize('num_rows', [0, 5000], ids=idfn)
def test_cache_zero_columns_from_rows(num_rows):
    def check(spark):
        # Built from an RDD, so the cached plan's root runs on the CPU and every shim hands
        # the serializer rows.
        df = spark.createDataFrame(spark.sparkContext.parallelize([()] * num_rows, 1),
                                   StructType([])).cache()
        relation = _cached_relation(spark, df)
        assert not relation.cachedPlan().supportsColumnar()
        assert df.count() == num_rows
        spark.conf.set('spark.rapids.sql.enabled', 'false')
        assert df.count() == num_rows

    with_gpu_session(check, conf=_pcbs_gpu_scan_conf)


@_requires_pcbs_enabled
def test_cache_converted_rows_across_batches():
    rows = 200

    def check(spark):
        # Built from an RDD, so the project that adds the interval runs in whole-stage codegen,
        # and the interval makes the serializer convert each row before writing it.
        df = spark.createDataFrame(spark.sparkContext.parallelize(range(rows), 1).map(
            lambda i: (i,)), 'id long') \
            .withColumn('s', _padded_value_col(100)) \
            .withColumn('iv', f.expr('make_interval(0, 0, 0, 0, 0, 0, id)')).cache()
        assert df.count() == rows
        relation = _cached_relation(spark, df)
        assert not relation.cachedPlan().supportsColumnar(), 'expected the CPU row writer'
        assert relation.cacheBuilder().cachedColumnBuffers().count() > 1
        mismatched = f.substring('s', 1, 10) != f.lpad(f.col('id').cast('string'), 10, '0')
        return [r.id for r in df.where(mismatched).select('id').collect()]

    # The CPU writer must honor the cache record target independently of the GPU batch target.
    assert with_cpu_session(check, conf={
        'spark.rapids.sql.batchSizeBytes': '1g',
        'spark.rapids.sql.cache.serializer.rowGroupSizeBytes': '1k'}) == []


@_requires_pcbs_enabled
@pytest.mark.parametrize('target_bytes,batch_bytes,value_bytes,rows', [
    (16 * 1024, 1024 * 1024, 512, 256),
    (32 * 1024, 16 * 1024, 512, 256),
    (1024, 1024 * 1024, 2048, 3)],
    ids=['cache-target', 'existing-budget', 'oversized-row'])
def test_cache_cpu_record_budget(target_bytes, batch_bytes, value_bytes, rows, record_property):
    def check(spark):
        # A CPU SQL project supplies rows; input value bytes counted during writing drive the cap.
        cached = spark.range(0, rows, 1, 1).selectExpr(
            'id', "lpad(cast(id as string), {}, '0') as value".format(value_bytes)).cache()
        try:
            relation = _cached_relation(spark, cached)
            assert not relation.cachedPlan().supportsColumnar(), 'expected the CPU row writer'
            assert cached.count() == rows
            records = relation.cacheBuilder().cachedColumnBuffers().collect()
            record_property('cached_record_count', len(records))
            record_property('max_cached_record_bytes',
                            max(record.sizeInBytes() for record in records))
            assert len(records) > 1
            assert sum(record.numRows() for record in records) == rows
            assert all(record.numRows() > 0 and record.sizeInBytes() > 0 for record in records)
            if value_bytes > target_bytes:
                # An oversized first row must make progress in its own record.
                assert [record.numRows() for record in records] == [1] * rows
            else:
                # The existing batch budget reserves 0.5% for metadata. This two-column
                # schema needs less than 4 KiB for Parquet page headers and its footer.
                budget = min(target_bytes, int(batch_bytes - batch_bytes * 0.5 / 100))
                assert all(record.sizeInBytes() <= budget + 4096 for record in records)
            assert [tuple(row) for row in cached.collect()] == [
                (i, str(i).zfill(value_bytes)) for i in range(rows)]
        finally:
            cached.unpersist(blocking=True)

    with_cpu_session(check, conf={
        'spark.sql.adaptive.enabled': 'false',
        'spark.sql.inMemoryColumnarStorage.compressed': 'false',
        'spark.rapids.sql.batchSizeBytes': str(batch_bytes),
        'spark.rapids.sql.cache.serializer.rowGroupSizeBytes': str(target_bytes)})


# One partition of 2300 values of 1 MiB: 2411724800 bytes, more than a cuDF column can hold.
_over_2gib_rows = 2300
_over_2gib_value_bytes = 1024 * 1024
# The default serializer's results for this data, recorded in a separate process because the
# cache serializer is a static conf: count(); over both columns sum(length(c)),
# sum(xxhash64(c)), sum(id) and the number of values not starting with their own id; then the
# same sums over each column alone.
_over_2gib_expected = [2300,
                       (2411724800, 6297173105888965833, 2643850, 0),
                       (2411724800, 6297173105888965833),
                       (2643850,)]


def _assert_host_buffer_checks_enabled(spark):
    # Host buffer bounds are checked only under -ea, so without it a build that overflows a
    # column corrupts memory instead of failing.
    loader = spark._jvm.java.lang.Thread.currentThread().getContextClassLoader()
    for name in ['com.nvidia.spark.rapids.RapidsHostColumnBuilder',
                 'ai.rapids.cudf.MemoryBuffer']:
        assert loader.loadClass(name).desiredAssertionStatus(), \
            '{} needs JVM assertions enabled (-ea)'.format(name)


def _over_2gib_from_rdd(spark, data_type):
    rows = _over_2gib_rows
    value_bytes = _over_2gib_value_bytes
    as_binary = isinstance(data_type, BinaryType)

    # Refers only to locals: a module-level helper would be pickled by reference, and the
    # Python worker would have to import this module.
    def gen(_):
        for i in range(rows):
            value = '%010d' % i + 'x' * (value_bytes - 10)
            yield (i, bytearray(value.encode('ascii')) if as_binary else value)

    schema = StructType([StructField('id', LongType(), False),
                         StructField('c', data_type, False)])
    return spark.createDataFrame(spark.sparkContext.parallelize([0], 1).flatMap(gen), schema)


def _over_2gib_from_gpu_aggregate(spark, data_type):
    # Range is ordered by id, so without the repartition the aggregate keeps Range's four
    # partitions instead of shuffling into one.
    df = spark.range(0, _over_2gib_rows, 1, 4) \
        .withColumn('c', _padded_value_col(_over_2gib_value_bytes)) \
        .repartition(4).groupBy('id').agg(f.max('c').alias('c'))
    if isinstance(data_type, BinaryType):
        # max does not take binary on the GPU, so the cast follows the aggregate.
        df = df.select('id', f.col('c').cast('binary').alias('c'))
    return df


def _over_2gib_reads(spark, df, data_type, on_gpu):
    """The reads _over_2gib_expected describes; with on_gpu, also check they use the GPU scan."""
    prefix = f.substring('c', 1, 10)
    if isinstance(data_type, BinaryType):
        prefix = prefix.cast('string')
    mismatched = prefix != f.lpad(f.col('id').cast('string'), 10, '0')
    reads = [df.agg(f.sum(f.length('c')), f.sum(f.xxhash64('c')), f.sum('id'),
                    f.count(f.when(mismatched, 1))),
             df.agg(f.sum(f.length('c')), f.sum(f.xxhash64('c'))),
             df.agg(f.sum('id'))]
    results = [df.count()] + [tuple(read.collect()[0]) for read in reads]
    if on_gpu:
        for read in reads:
            _assert_read_on_gpu_scan(spark, read)
    return results


@large_data_test
@_requires_pcbs_enabled
@disable_ansi_mode  # sum(xxhash64(c)) wraps around
# Only the cache build and its scan matter here, and the scan is checked explicitly.
@allow_non_gpu(any=True)
@pytest.mark.parametrize('route', [
    'rdd',
    pytest.param('aqe_gpu', marks=pytest.mark.skipif(not is_spark_35x(),
        reason='only Spark 3.5.x hands an AQE-wrapped cached plan to the serializer as rows'))])
@pytest.mark.parametrize('data_type', [StringType(), BinaryType()], ids=idfn)
def test_cache_partition_with_column_over_2gib(data_type, route):
    if not is_spark_local_mode():
        pytest.skip('needs Spark local mode, where the driver is the JVM that builds the cache')
    if os.environ.get('PYTEST_XDIST_WORKER') is not None:
        pytest.skip('needs a single pytest worker (TEST_PARALLEL=1); see tests/README.md')
    # The cached plan's root names the route: an RDD scan on the CPU, or an aggregate whose
    # shuffle makes AQE wrap the plan. Only the root is checked, not where the aggregate runs.
    build_df, root = {
        'rdd': (_over_2gib_from_rdd, 'Scan ExistingRDD'),
        'aqe_gpu': (_over_2gib_from_gpu_aggregate, 'AdaptiveSparkPlan')}[route]

    def check(spark):
        pool = _get_plugin_conf(spark.conf, 'spark.cudf.memory.gpu.allocSize')
        # The cached batch alone is about 2 GiB on the GPU, and slicing it copies it.
        if pool is not None and \
                spark._jvm.org.apache.spark.network.util.JavaUtils.byteStringAsBytes(pool) < 4 << 30:
            pytest.skip('needs a GPU pool of more than {}; see tests/README.md'.format(pool))
        _assert_host_buffer_checks_enabled(spark)
        df = build_df(spark, data_type).cache()
        plan = _cached_relation(spark, df).cachedPlan()
        assert not plan.supportsColumnar(), \
            'the cache takes the columnar entry: ' + plan.nodeName()
        if plan.nodeName().startswith('WholeStageCodegen'):
            plan = plan.child()
        assert plan.nodeName().startswith(root), plan.nodeName()
        assert df.count() == _over_2gib_rows
        # Read as the tests above do; the cache is already built under the route's settings.
        spark.conf.set('spark.rapids.sql.exec.InMemoryTableScanExec', 'true')
        spark.conf.set('spark.sql.adaptive.enabled', 'false')
        assert _over_2gib_reads(spark, df, data_type, True) == _over_2gib_expected
        spark.conf.set('spark.rapids.sql.enabled', 'false')
        assert _over_2gib_reads(spark, df, data_type, False) == _over_2gib_expected

    with_gpu_session(check, conf={'spark.sql.adaptive.enabled': 'true',
                                  'spark.sql.shuffle.partitions': '1'})


# Keep the GPU producer target large so this tests splitting within a writer invocation.
_pcbs_row_group_target = 1024 * 1024
_pcbs_row_group_rows = 20001
_pcbs_row_group_conf = copy_and_update(_pcbs_gpu_scan_conf, {
    'spark.sql.inMemoryColumnarStorage.compressed': 'false',
    'spark.rapids.sql.batchSizeBytes': '1g',
    'spark.rapids.sql.cache.serializer.rowGroupSizeBytes': str(_pcbs_row_group_target)})


def _row_group_cache_input(spark):
    source = spark.range(0, _pcbs_row_group_rows, 1, 1)
    text = f.rpad(f.col('id').cast('string'), 512, 'y')
    payload = f.rpad(f.concat(f.lit('binary-'), f.col('id').cast('string')), 512, 'x')
    return source.select(
        'id',
        f.when(f.col('id') % 11 != 0, text).alias('text'),
        f.when(f.col('id') % 13 != 0, payload.cast('binary')).alias('payload'),
        (f.col('id') - 65536).cast('decimal(12, 2)').alias('amount'),
        f.col('id').cast('timestamp').alias('ts'),
        f.when(f.col('id') % 5 != 0, f.struct(
            f.when(f.col('id') % 3 != 0, f.col('id')).alias('child'),
            f.array(f.col('id') % 17, f.lit(None).cast('long')).alias('values')))
            .alias('nested'))


def _row_group_cache_reads(spark, cached, on_gpu):
    # Compare every reordered value, including binary and nested nulls, rather than
    # hashing types that the GPU hash expression does not support.
    projected = cached.select('nested', 'payload', 'ts', 'amount', 'text', 'id')
    payload_only = cached.select('payload')
    result = [sorted(projected.collect(), key=lambda row: row.id),
              sorted(payload_only.collect(),
                     key=lambda row: (row.payload is not None, row.payload or b'')),
              cached.select().count()]
    if on_gpu:
        _assert_read_on_gpu_scan(spark, projected)
        _assert_read_on_gpu_scan(spark, payload_only)
    return result


@_requires_pcbs_enabled
@allow_non_gpu('ColumnarToRowExec')
def test_cache_gpu_row_groups(record_property):
    expected = with_cpu_session(
        lambda spark: _row_group_cache_reads(spark, _row_group_cache_input(spark), False),
        conf=_pcbs_row_group_conf)

    def check(spark):
        cached = _row_group_cache_input(spark).persist(StorageLevel.DISK_ONLY)
        try:
            relation = _cached_relation(spark, cached)
            assert relation.cachedPlan().supportsColumnar(), 'expected the GPU columnar writer'
            assert cached.count() == _pcbs_row_group_rows
            records = relation.cacheBuilder().cachedColumnBuffers().collect()
            record_property('cached_record_count', len(records))
            record_property('max_cached_record_bytes',
                            max(record.sizeInBytes() for record in records))
            assert len(records) > 1
            assert sum(record.numRows() for record in records) == _pcbs_row_group_rows
            # cuDF cuts on page-fragment boundaries using average uncompressed row widths.
            # These uniformly bounded 512-byte values allow one target-sized fragment of
            # overshoot, plus 64 KiB for page headers and the standalone Parquet footer.
            max_record_bytes = 2 * _pcbs_row_group_target + 64 * 1024
            assert all(0 < record.sizeInBytes() <= max_record_bytes for record in records)
            assert_equal(expected, _row_group_cache_reads(spark, cached, True))
            spark.conf.set('spark.rapids.sql.enabled', 'false')
            assert_equal(expected, _row_group_cache_reads(spark, cached, False))
        finally:
            cached.unpersist(blocking=True)

    with_gpu_session(check, conf=_pcbs_row_group_conf)
