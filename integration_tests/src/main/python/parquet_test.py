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
import builtins
import os
import re
import shutil
import tempfile

import pytest

from asserts import *
from conftest import is_not_utc
from data_gen import *
from parquet_write_test import parquet_datetime_gen_simple, parquet_nested_datetime_gen, parquet_ts_write_options
from marks import *
import pyarrow as pa
import pyarrow.parquet as pq
from parquet_test_utils import copy_from_local, parquet_row_group_midpoints
from pyspark.sql.types import *
from pyspark.sql.functions import *
from spark_init_internal import spark_version
from spark_session import *
from conftest import is_databricks_runtime, is_dataproc_runtime
from multithread_file_reader_utils import resource_bounded_multithreaded_reader_conf

# mark this test as ci_1 for mvn verify sanity check in pre-merge CI
pytestmark = [pytest.mark.premerge_ci_1]

def read_parquet_df(data_path):
    return lambda spark : spark.read.parquet(data_path)

def read_parquet_sql(data_path):
    return lambda spark : spark.sql('select * from parquet.`{}`'.format(data_path))

datetimeRebaseModeInWriteKey = 'spark.sql.parquet.datetimeRebaseModeInWrite'
int96RebaseModeInWriteKey = 'spark.sql.parquet.int96RebaseModeInWrite'
datetimeRebaseModeInReadKey = 'spark.sql.parquet.datetimeRebaseModeInRead'
int96RebaseModeInReadKey = 'spark.sql.parquet.int96RebaseModeInRead'

rebase_write_corrected_conf = {
    datetimeRebaseModeInWriteKey : 'CORRECTED',
    int96RebaseModeInWriteKey : 'CORRECTED'
}

rebase_write_legacy_conf = {
    datetimeRebaseModeInWriteKey : 'LEGACY',
    int96RebaseModeInWriteKey : 'LEGACY'
}

# Like the standard map_gens_sample but with timestamps limited
parquet_map_gens = [MapGen(f(nullable=False), f()) for f in [
        BooleanGen, ByteGen, ShortGen, IntegerGen, LongGen, FloatGen, DoubleGen, DateGen,
        lambda nullable=True: TimestampGen(start=datetime(1900, 1, 1, tzinfo=timezone.utc), nullable=nullable)]] +\
    [simple_string_to_string_map_gen,
     MapGen(StringGen(pattern='key_[0-9]', nullable=False), ArrayGen(string_gen), max_length=10),
     MapGen(RepeatSeqGen(IntegerGen(nullable=False), 10), long_gen, max_length=10),
     MapGen(StringGen(pattern='key_[0-9]', nullable=False), simple_string_to_string_map_gen)]

parquet_gens_list = [[byte_gen, short_gen, int_gen, long_gen, float_gen, double_gen,
    string_gen, boolean_gen, date_gen,
    TimestampGen(start=datetime(1900, 1, 1, tzinfo=timezone.utc)), ArrayGen(byte_gen),
    ArrayGen(long_gen), ArrayGen(string_gen), ArrayGen(date_gen),
    ArrayGen(TimestampGen(start=datetime(1900, 1, 1, tzinfo=timezone.utc))),
    ArrayGen(decimal_gen_64bit),
    ArrayGen(ArrayGen(byte_gen)),
    StructGen([['child0', ArrayGen(byte_gen)], ['child1', byte_gen], ['child2', float_gen], ['child3', decimal_gen_64bit]]),
    ArrayGen(StructGen([['child0', string_gen], ['child1', double_gen], ['child2', int_gen]]))] +
                     parquet_map_gens + decimal_gens,
                     [timestamp_gen]]

# test with original parquet file reader, the multi-file parallel reader for cloud, and coalesce file reader for
# non-cloud
original_parquet_file_reader_conf = {'spark.rapids.sql.format.parquet.reader.type': 'PERFILE'}
multithreaded_parquet_file_reader_conf = {'spark.rapids.sql.format.parquet.reader.type': 'MULTITHREADED',
        'spark.rapids.sql.reader.multithreaded.combine.sizeBytes': '0',
        'spark.rapids.sql.reader.multithreaded.read.keepOrder': True}
coalesce_parquet_file_reader_conf = {'spark.rapids.sql.format.parquet.reader.type': 'COALESCING'}
coalesce_parquet_file_reader_multithread_filter_chunked_conf = {'spark.rapids.sql.format.parquet.reader.type': 'COALESCING',
        'spark.rapids.sql.coalescing.reader.numFilterParallel': '2',
        'spark.rapids.sql.reader.chunked': True,
        'spark.rapids.sql.reader.chunked.subPage': True}
coalesce_parquet_file_reader_multithread_filter_sub_not_chunked_conf = {'spark.rapids.sql.format.parquet.reader.type': 'COALESCING',
        'spark.rapids.sql.coalescing.reader.numFilterParallel': '2',
        'spark.rapids.sql.reader.chunked': True,
        'spark.rapids.sql.reader.chunked.subPage': False}
coalesce_parquet_file_reader_multithread_filter_conf = {'spark.rapids.sql.format.parquet.reader.type': 'COALESCING',
        'spark.rapids.sql.coalescing.reader.numFilterParallel': '2',
        'spark.rapids.sql.reader.chunked': False}
native_parquet_file_reader_conf = {'spark.rapids.sql.format.parquet.reader.type': 'PERFILE',
        'spark.rapids.sql.format.parquet.reader.footer.type': 'NATIVE'}
native_multithreaded_parquet_file_reader_conf = {'spark.rapids.sql.format.parquet.reader.type': 'MULTITHREADED',
        'spark.rapids.sql.format.parquet.reader.footer.type': 'NATIVE',
        'spark.rapids.sql.reader.multithreaded.combine.sizeBytes': '0',
        'spark.rapids.sql.reader.multithreaded.read.keepOrder': True}
native_coalesce_parquet_file_reader_conf = {'spark.rapids.sql.format.parquet.reader.type': 'COALESCING',
        'spark.rapids.sql.format.parquet.reader.footer.type': 'NATIVE'}
native_coalesce_parquet_file_reader_chunked_conf = {'spark.rapids.sql.format.parquet.reader.type': 'COALESCING',
        'spark.rapids.sql.format.parquet.reader.footer.type': 'NATIVE',
        'spark.rapids.sql.reader.chunked': True,
        'spark.rapids.sql.reader.chunked.subPage': True}
native_coalesce_parquet_file_reader_sub_not_chunked_conf = {'spark.rapids.sql.format.parquet.reader.type': 'COALESCING',
        'spark.rapids.sql.format.parquet.reader.footer.type': 'NATIVE',
        'spark.rapids.sql.reader.chunked': True,
        'spark.rapids.sql.reader.chunked.subPage': False}
combining_multithreaded_parquet_file_reader_conf_ordered = {'spark.rapids.sql.format.parquet.reader.type': 'MULTITHREADED',
        'spark.rapids.sql.reader.multithreaded.combine.sizeBytes': '64m',
        'spark.rapids.sql.reader.multithreaded.read.keepOrder': True}
combining_multithreaded_parquet_file_reader_conf_unordered = pytest.param({'spark.rapids.sql.format.parquet.reader.type': 'MULTITHREADED',
        'spark.rapids.sql.reader.multithreaded.combine.sizeBytes': '64m',
        'spark.rapids.sql.reader.multithreaded.read.keepOrder': False}, marks=pytest.mark.ignore_order(local=True))
combining_multithreaded_parquet_file_reader_deprecated_conf_ordered = {
        'spark.rapids.sql.format.parquet.reader.type': 'MULTITHREADED',
        'spark.rapids.sql.format.parquet.multithreaded.combine.sizeBytes': '64m',
        'spark.rapids.sql.format.parquet.multithreaded.read.keepOrder': True}


# For now the native configs are not compatible with spark.sql.parquet.writeLegacyFormat written files
# for nested types
reader_opt_confs_native = [native_parquet_file_reader_conf, native_multithreaded_parquet_file_reader_conf,
                    native_coalesce_parquet_file_reader_conf,
                    coalesce_parquet_file_reader_multithread_filter_chunked_conf,
                    coalesce_parquet_file_reader_multithread_filter_sub_not_chunked_conf,
                    native_coalesce_parquet_file_reader_chunked_conf,
                    native_coalesce_parquet_file_reader_sub_not_chunked_conf]

reader_opt_confs_no_native = [original_parquet_file_reader_conf, multithreaded_parquet_file_reader_conf,
                    coalesce_parquet_file_reader_conf, coalesce_parquet_file_reader_multithread_filter_conf,
                    combining_multithreaded_parquet_file_reader_conf_ordered,
                    combining_multithreaded_parquet_file_reader_deprecated_conf_ordered]

reader_opt_confs = reader_opt_confs_native + reader_opt_confs_no_native

hybrid_fail_on_fallback_key = 'spark.rapids.sql.test.format.parquet.hybridScan.failOnFallback'
# The hybrid scan reader, for reads it does not take yet: they must fall back unchanged.
hybrid_fallback_parquet_file_reader_conf = {'spark.rapids.sql.format.parquet.reader.type': 'PERFILE',
        'spark.rapids.sql.reader.chunked': False,
        'spark.rapids.sql.format.parquet.hybridScan.enabled': True,
        hybrid_fail_on_fallback_key: False}
# The hybrid scan reader, for reads it takes: one that falls back fails instead. It only takes a
# datetime column in EXCEPTION rebase mode, which Spark 4 does not default to.
hybrid_parquet_file_reader_conf = copy_and_update(hybrid_fallback_parquet_file_reader_conf, {
        hybrid_fail_on_fallback_key: True,
        datetimeRebaseModeInReadKey: 'EXCEPTION',
        int96RebaseModeInReadKey: 'EXCEPTION'})
reader_opt_confs_with_hybrid = reader_opt_confs + [
        pytest.param(hybrid_parquet_file_reader_conf, id='hybrid')]
reader_opt_confs_with_hybrid_fallback = reader_opt_confs + [
        pytest.param(hybrid_fallback_parquet_file_reader_conf, id='hybrid_fallback')]

@pytest.mark.parametrize('parquet_gens', [[byte_gen, short_gen, int_gen, long_gen]], ids=idfn)
@pytest.mark.parametrize('read_func', [read_parquet_df])
@pytest.mark.parametrize('reader_confs', [coalesce_parquet_file_reader_multithread_filter_conf,
    coalesce_parquet_file_reader_multithread_filter_chunked_conf,
    coalesce_parquet_file_reader_multithread_filter_sub_not_chunked_conf])
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_read_coalescing_multiple_files(spark_tmp_path, parquet_gens, read_func, reader_confs, v1_enabled_list):
    gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(
            # high number of slices so that a single task reads more than 1 file
            lambda spark : gen_df(spark, gen_list, num_slices=30).write.parquet(data_path),
            conf=rebase_write_corrected_conf)
    all_confs = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        # set the int96 rebase mode values because its LEGACY in databricks which will preclude this op from running on GPU
        int96RebaseModeInReadKey : 'CORRECTED',
        datetimeRebaseModeInReadKey : 'CORRECTED'})
    # once https://github.com/NVIDIA/spark-rapids/issues/1126 is in we can remove spark.sql.legacy.parquet.datetimeRebaseModeInRead config which is a workaround
    # for nested timestamp/date support
    assert_gpu_and_cpu_are_equal_collect(read_func(data_path),
            conf=all_confs)


@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_read_avoid_coalesce_incompatible_files(spark_tmp_path, v1_enabled_list):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    def setup_table(spark):
        df1 = spark.createDataFrame([(("a", "b"),)], "x: struct<y: string, z: string>")
        df1.write.parquet(data_path + "/data1")
        df2 = spark.createDataFrame([(("a",),)], "x: struct<z: string>")
        df2.write.parquet(data_path + "/data2")
    with_cpu_session(setup_table, conf=rebase_write_corrected_conf)
    # Configure confs to read as a single task
    all_confs = copy_and_update(coalesce_parquet_file_reader_multithread_filter_conf, {
        "spark.sql.sources.useV1SourceList": v1_enabled_list,
        "spark.sql.files.minPartitionNum": "1"})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read\
            .schema("x STRUCT<y: string, z: string>")\
            .option("recursiveFileLookup", "true").parquet(data_path),
        conf=all_confs)

@pytest.mark.parametrize('parquet_gens', parquet_gens_list, ids=idfn)
@pytest.mark.parametrize('read_func', [read_parquet_df, read_parquet_sql])
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@tz_sensitive_test
@allow_non_gpu(*non_utc_allow)
def test_parquet_read_round_trip(spark_tmp_path, parquet_gens, read_func, reader_confs, v1_enabled_list):
    gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(
            lambda spark : gen_df(spark, gen_list).write.parquet(data_path),
            conf=rebase_write_corrected_conf)
    all_confs = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        # set the int96 rebase mode values because its LEGACY in databricks which will preclude this op from running on GPU
        int96RebaseModeInReadKey : 'CORRECTED',
        datetimeRebaseModeInReadKey : 'CORRECTED'})
    # once https://github.com/NVIDIA/spark-rapids/issues/1126 is in we can remove spark.sql.legacy.parquet.datetimeRebaseModeInRead config which is a workaround
    # for nested timestamp/date support
    assert_gpu_and_cpu_are_equal_collect(read_func(data_path),
            conf=all_confs)


_resource_bounded_pool_conf_matrix = resource_bounded_multithreaded_reader_conf(
    file_type='parquet',
    specialized_conf={
        # set the int96 rebase mode values because its LEGACY in databricks which will preclude this op from running on GPU
        int96RebaseModeInReadKey: 'CORRECTED',
        datetimeRebaseModeInReadKey: 'CORRECTED'
    })
@pytest.mark.parametrize('parquet_gens', parquet_gens_list, ids=idfn)
@pytest.mark.parametrize('reader_confs', _resource_bounded_pool_conf_matrix, ids=idfn)
@tz_sensitive_test
@allow_non_gpu(*non_utc_allow)
def test_parquet_read_multithread_flow_ctrl_round_trip(spark_tmp_path, parquet_gens, reader_confs):
    gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(
            lambda spark : gen_df(spark, gen_list).write.parquet(data_path),
            conf=rebase_write_corrected_conf)
    assert_gpu_and_cpu_are_equal_collect(read_parquet_sql(data_path), conf=reader_confs)

# Ensure that the multithreaded reader with resource bounded pool can handle an excessive host
# memory request that cannot be satisfied by the pool.
@pytest.mark.parametrize('keep_order', [False, True], ids=idfn)
@pytest.mark.parametrize('timeout', [0, 10, 1000, 10000], ids=idfn)
def test_parquet_read_multithread_flow_ctrl_excessive_req(spark_tmp_path, keep_order, timeout):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(
            lambda spark: gen_df(spark, [('a', long_gen)]).write.parquet(data_path),
            conf=rebase_write_corrected_conf)
    tiny_pool_conf = {
        'spark.rapids.sql.multiThreadedRead.memoryLimit.tests.perStagePool': 'true',
        'spark.rapids.sql.format.parquet.reader.type': 'MULTITHREADED',
        'spark.rapids.sql.multiThreadedRead.memoryLimit.enabled': 'true',
        'spark.rapids.sql.multiThreadedRead.numThreads': 64,
        'spark.rapids.sql.multiThreadedRead.memoryLimit.size': 1 << 10,  # 1KB
        'spark.rapids.sql.multiThreadedRead.memoryLimit.acquisitionTimeout': timeout,
        'spark.rapids.sql.format.parquet.multithreaded.read.keepOrder': keep_order,
    }
    assert_gpu_and_cpu_are_equal_collect(read_parquet_sql(data_path), conf=tiny_pool_conf)


def _scan_output_batches(plan):
    """Batches the scan produced. Raises if no GPU scan is present, so CPU fallback fails."""
    nodes = [plan]
    while nodes:
        node = nodes.pop()
        metric = node.metrics().get('numOutputBatches')
        if 'Scan' in node.nodeName() and metric.isDefined():
            return metric.get().value()
        children = node.children()
        for i in range(children.size()):
            nodes.append(children.apply(i))
    raise AssertionError('no scan with numOutputBatches in plan')


def test_parquet_read_estimate_limits_output_batches(spark_tmp_path):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    # Small row groups so one file holds many blocks for the reader to coalesce.
    with_cpu_session(
        lambda spark: gen_df(spark, [('a', long_gen)], length=8192).coalesce(1).write
            .option('parquet.block.size', 4096).parquet(data_path),
        conf=rebase_write_corrected_conf)

    def batches_for(chunked, use_estimate):
        """Batches the scan produced. use_estimate of None leaves the config unset."""
        conf = {
            'spark.sql.adaptive.enabled': 'false',
            'spark.rapids.sql.metrics.level': 'DEBUG',
            'spark.rapids.sql.reader.chunked': chunked,
            'spark.rapids.sql.reader.batchSizeBytes': 4096}
        if use_estimate is not None:
            conf['spark.rapids.sql.reader.useReadEstimateFromSchema'] = use_estimate
        captured = {}
        assert_cpu_and_gpu_are_equal_collect_with_capture(
            lambda spark: spark.read.parquet(data_path),
            conf=conf,
            gpu_plan_assertion=lambda cpu_plan, gpu_plan: captured.update(
                {'batches': _scan_output_batches(gpu_plan)}))
        return captured['batches']

    # Without a chunked reader the estimate caps a batch before the byte limit is reached.
    assert batches_for('false', 'true') > batches_for('false', 'false')
    # Unset uses the estimate, with or without a chunked reader.
    assert batches_for('false', None) == batches_for('false', 'true')
    assert batches_for('true', None) == batches_for('true', 'true')


"""
This test case addresses the potential deadlock issue that occurs when multiple Parquet scan operators
are in the same stage and depend on each other for downstream operations. The test creates a bucketed 
join query where both sides of the join read from the same bucketed Parquet table to reproduce this 
issue. Without deadlock prevention mechanisms, the deadlock scenario will occur reliably when 
spark.rapids.sql.multiThreadedRead.memoryLimit.size <= 32KB.
"""
_resource_bounded_pool_conf_join = resource_bounded_multithreaded_reader_conf(
    file_type='parquet',
    combine_size_conf=[1 << 10, 128 << 20],
    keep_order_conf=[False, True],
    reader_type_conf='MULTITHREADED',
    pool_size_conf=[2, 128],
    memory_limit_conf=[8 << 10, 32 << 10, 64 << 10],
    timeout_conf=[50, 1000]
)
@pytest.mark.parametrize('reader_confs', _resource_bounded_pool_conf_join, ids=idfn)
@ignore_order(local=True)
def test_parquet_read_multithread_flow_ctrl_local_join(spark_tmp_path, reader_confs):
    num_buckets = 8
    source_table_name = "source_bucketed_parquet"

    # --- Phase 1: Data Generation ---
    # Only one bucketed table is created. We add a 'filter_key' column that
    # will be used to split the source table into two inputs for the join.
    gen_list = [('key_col', LongGen(min_val=0, max_val=127, nullable=False)),
                ('val_col', long_gen)]
    with_cpu_session(
        lambda spark :
        gen_df(spark, gen_list, length=2048)
        .withColumn("filter_key", (rand() * 3).cast("int")) # Values will be 0, 1, or 2
        .write
        .format("parquet")
        .bucketBy(num_buckets, "key_col")
        .sortBy("key_col")
        .mode('overwrite')
        .option("path", spark_tmp_path)
        .saveAsTable(source_table_name),
        conf=rebase_write_corrected_conf)

    # --- Phase 2: Read, Filter, and Bucket Join ---
    # This function reads the source table once, applies two different filters to create
    # the left and right sides of the join, and then performs the local bucket join.
    def read_filter_and_join(spark):
        source_df = spark.table(source_table_name)
        left_df = source_df.filter(col("filter_key") == 0)
        right_df = source_df.filter(col("filter_key") == 1)
        return left_df.join(right_df, "key_col")

    assert_gpu_and_cpu_are_equal_collect(read_filter_and_join, conf=reader_confs)

@allow_non_gpu('FileSourceScanExec')
@pytest.mark.parametrize('read_func', [read_parquet_df, read_parquet_sql])
@pytest.mark.parametrize('disable_conf', ['spark.rapids.sql.format.parquet.enabled', 'spark.rapids.sql.format.parquet.read.enabled'])
@disable_ansi_mode
def test_parquet_fallback(spark_tmp_path, read_func, disable_conf):
    data_gens = [string_gen,
        byte_gen, short_gen, int_gen, long_gen, boolean_gen] + decimal_gens

    gen_list = [('_c' + str(i), gen) for i, gen in enumerate(data_gens)]
    gen = StructGen(gen_list, nullable=False)
    data_path = spark_tmp_path + '/PARQUET_DATA'
    reader = read_func(data_path)
    with_cpu_session(
            lambda spark : gen_df(spark, gen).write.parquet(data_path))
    assert_gpu_fallback_collect(
            lambda spark : reader(spark).select(f.col('*'), f.col('_c2') + f.col('_c3')),
            'FileSourceScanExec',
            conf={disable_conf: 'false',
                "spark.sql.sources.useV1SourceList": "parquet"})

@pytest.mark.parametrize('read_func', [read_parquet_df, read_parquet_sql])
@pytest.mark.parametrize('binary_as_string', [True, False])
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback)
@tz_sensitive_test
def test_parquet_read_round_trip_binary(std_input_path, read_func, binary_as_string, reader_confs):
    data_path = std_input_path + '/binary_as_string.parquet'

    all_confs = copy_and_update(reader_confs, {
        'spark.sql.parquet.binaryAsString': binary_as_string,
        # set the int96 rebase mode values because its LEGACY in databricks which will preclude this op from running on GPU
        int96RebaseModeInReadKey : 'CORRECTED',
        datetimeRebaseModeInReadKey : 'CORRECTED'})
    # once https://github.com/NVIDIA/spark-rapids/issues/1126 is in we can remove spark.sql.legacy.parquet.datetimeRebaseModeInRead config which is a workaround
    # for nested timestamp/date support
    assert_gpu_and_cpu_are_equal_collect(read_func(data_path),
                                         conf=all_confs)

@pytest.mark.parametrize('read_func', [read_parquet_df, read_parquet_sql])
@pytest.mark.parametrize('binary_as_string', [True, False])
@pytest.mark.parametrize('data_gen', [binary_gen,
    ArrayGen(binary_gen),
    StructGen([('a_1', binary_gen), ('a_2', string_gen)]),
    StructGen([('a_1', ArrayGen(binary_gen))]),
    MapGen(ByteGen(nullable=False), binary_gen)], ids=idfn)
def test_binary_df_read(spark_tmp_path, binary_as_string, read_func, data_gen):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(lambda spark: unary_op_df(spark, data_gen).write.parquet(data_path))
    all_confs = {
        'spark.sql.parquet.binaryAsString': binary_as_string,
        # set the int96 rebase mode values because its LEGACY in databricks which will preclude this op from running on GPU
        int96RebaseModeInReadKey : 'CORRECTED',
        datetimeRebaseModeInReadKey : 'CORRECTED'}
    assert_gpu_and_cpu_are_equal_collect(read_func(data_path), conf=all_confs)

@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_read_forced_binary_schema(std_input_path, v1_enabled_list):
    data_path = std_input_path + '/binary_as_string.parquet'

    all_confs = copy_and_update(reader_opt_confs[0], {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        # set the int96 rebase mode values because its LEGACY in databricks which will preclude this op from running on GPU
        int96RebaseModeInReadKey : 'CORRECTED',
        datetimeRebaseModeInReadKey : 'CORRECTED'})
    # once https://github.com/NVIDIA/spark-rapids/issues/1126 is in we can remove spark.sql.legacy.parquet.datetimeRebaseModeInRead config which is a workaround
    # for nested timestamp/date support

    # This forces a Binary Column to a String Column and a String Column to a Binary Column.
    schema = StructType([StructField("a", LongType()), StructField("b", StringType()), StructField("c", BinaryType())])
    assert_gpu_and_cpu_are_equal_collect(lambda spark : spark.read.schema(schema).parquet(data_path),
            conf=all_confs)

@pytest.mark.parametrize('read_func', [read_parquet_df, read_parquet_sql])
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@tz_sensitive_test
def test_parquet_read_round_trip_binary_as_string(std_input_path, read_func, reader_confs, v1_enabled_list):
    data_path = std_input_path + '/binary_as_string.parquet'

    all_confs = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        'spark.sql.parquet.binaryAsString': 'true',
        # set the int96 rebase mode values because its LEGACY in databricks which will preclude this op from running on GPU
        int96RebaseModeInReadKey : 'CORRECTED',
        datetimeRebaseModeInReadKey : 'CORRECTED'})
    # once https://github.com/NVIDIA/spark-rapids/issues/1126 is in we can remove spark.sql.legacy.parquet.datetimeRebaseModeInRead config which is a workaround
    # for nested timestamp/date support
    assert_gpu_and_cpu_are_equal_collect(read_func(data_path),
            conf=all_confs)

def write_mixed_encoding_parquet(spark, path):
    """
    Write a Parquet file with mixed dictionary and plain encoded string columns.
    
    Creates data with two different patterns:
    - Repeated strings -> should result in dictionary encoding
    - Unique long strings -> should result in plain encoding (dictionary too large)
    
    The actual encoding used depends on the writer (GPU vs CPU) and row group size.
    """
    # Create two DataFrames with different characteristics
    # DataFrame 1: Repeated strings (should be dictionary encoded)
    dict_data = [('val' + str(i % 10),) for i in range(20000)]
    df_dict = spark.createDataFrame(dict_data, ['value'])
    
    # DataFrame 2: Unique long strings (should be plain encoded)
    plain_data = [(f'unique_string_number_{i}_with_lots_of_padding_' + ('x' * 100),) 
                  for i in range(20000)]
    df_plain = spark.createDataFrame(plain_data, ['value'])
    
    # Union both DataFrames and write to a single file
    # Set a small row group size to ensure they end up in separate row groups
    df_combined = df_dict.union(df_plain)
    df_combined.coalesce(1).write \
        .option('parquet.block.size', 1024 * 1024) \
        .parquet(path)

@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid, ids=idfn)
def test_parquet_read_mixed_dictionary_plain_encoding_gpu_writer(spark_tmp_path, reader_confs):
    """
    Test reading a Parquet file with mixed dictionary and plain encoded string columns.
    
    This test generates files with mixed encodings using the GPU parquet writer.
    The writer makes encoding decisions at the row group level based on data characteristics.
    
    We write data with two different patterns:
    - Repeated strings -> should result in dictionary encoding
    - Unique long strings -> should result in plain encoding (dictionary too large)
    
    The gpu writer will put the different encodings in different row groups.
    """
    
    all_confs = copy_and_update(reader_confs, rebase_write_corrected_conf)
    
    # Test with GPU-written file (cuDF writer)
    gpu_data_path = spark_tmp_path + '/MIXED_ENCODING_DATA_GPU'
    with_gpu_session(lambda spark: write_mixed_encoding_parquet(spark, gpu_data_path), 
                     conf=rebase_write_corrected_conf)
    
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(gpu_data_path),
        conf=all_confs
    )

@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid, ids=idfn)
def test_parquet_read_mixed_dictionary_plain_encoding_cpu_writer(spark_tmp_path, reader_confs):
    """
    Test reading a Parquet file with mixed dictionary and plain encoded string columns.
    
    This test generates files with mixed encodings using the CPU parquet writer.
    The writer makes encoding decisions at the row group level based on data characteristics.
    
    We write data with two different patterns:
    - Repeated strings -> should result in dictionary encoding
    - Unique long strings -> should result in plain encoding (dictionary too large)
    
    The cpu writer will put the different encodings in the same row group (but different pages).
    """
    
    all_confs = copy_and_update(reader_confs, rebase_write_corrected_conf)
    
    # Test with CPU-written file (Spark's built-in parquet writer)
    cpu_data_path = spark_tmp_path + '/MIXED_ENCODING_DATA_CPU'
    with_cpu_session(lambda spark: write_mixed_encoding_parquet(spark, cpu_data_path),
                     conf=rebase_write_corrected_conf)
    
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(cpu_data_path),
        conf=all_confs
    )

parquet_compress_options = ['none', 'uncompressed', 'snappy', 'gzip']
# zstd is available in spark 3.2.0 and later.
if not is_before_spark_320():
    parquet_compress_options.append('zstd')
# The following need extra jars 'lzo', 'lz4', 'brotli', 'zstd'
# https://github.com/NVIDIA/spark-rapids/issues/143

@pytest.mark.parametrize('compress', parquet_compress_options)
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.parametrize('cpu_decompress', [True, False])
def test_parquet_compress_read_round_trip(spark_tmp_path, compress, v1_enabled_list, reader_confs, cpu_decompress):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(
            lambda spark : binary_op_df(spark, long_gen).write.parquet(data_path),
            conf={'spark.sql.parquet.compression.codec': compress})
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    if cpu_decompress:
        all_confs = copy_and_update(all_confs, {
            'spark.rapids.sql.format.parquet.decompressCpu' : 'true',
            'spark.rapids.sql.format.parquet.decompressCpu.snappy' : 'true',
            'spark.rapids.sql.format.parquet.decompressCpu.zstd' : 'true',
            # The hybrid reader does not decompress on the CPU.
            hybrid_fail_on_fallback_key : False
        })
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : spark.read.parquet(data_path),
            conf=all_confs)

parquet_pred_push_gens = [
        byte_gen, short_gen, int_gen, long_gen, float_gen, double_gen, boolean_gen,
        string_gen, date_gen,
        # Once https://github.com/NVIDIA/spark-rapids/issues/132 is fixed replace this with
        # timestamp_gen
        TimestampGen(start=datetime(1900, 1, 1, tzinfo=timezone.utc))] + decimal_gens

@pytest.mark.parametrize('parquet_gen', parquet_pred_push_gens, ids=idfn)
@pytest.mark.parametrize('read_func', [read_parquet_df, read_parquet_sql])
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@allow_non_gpu(*non_utc_allow)
def test_parquet_pred_push_round_trip(spark_tmp_path, parquet_gen, read_func, v1_enabled_list, reader_confs):
    if reader_confs is hybrid_parquet_file_reader_conf and parquet_gen is date_gen:
        # The hybrid reader cannot read the file metadata that says an earlier date needs no rebase.
        parquet_gen = DateGen(start=date(1582, 10, 15))
    data_path = spark_tmp_path + '/PARQUET_DATA'
    gen_list = [('a', RepeatSeqGen(parquet_gen, 100)), ('b', parquet_gen)]
    s0 = with_cpu_session(lambda spark: gen_scalar(parquet_gen, force_no_nulls=True))
    with_cpu_session(
            lambda spark : gen_df(spark, gen_list).orderBy('a').write.parquet(data_path),
            conf=rebase_write_corrected_conf)
    rf = read_func(data_path)
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark: rf(spark).filter(f.col('a') >= s0),
            conf=all_confs)

@pytest.mark.skipif(is_not_utc(), reason="LEGACY datetime rebase mode is only supported for UTC timezone")
@pytest.mark.parametrize('parquet_gens', [parquet_nested_datetime_gen], ids=idfn)
@pytest.mark.parametrize('ts_type', parquet_ts_write_options)
@pytest.mark.parametrize('ts_rebase_write', [('CORRECTED', 'LEGACY'), ('LEGACY', 'CORRECTED')])
@pytest.mark.parametrize('ts_rebase_read', [('CORRECTED', 'LEGACY'), ('LEGACY', 'CORRECTED')])
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_read_roundtrip_datetime_with_legacy_rebase(spark_tmp_path, parquet_gens, ts_type,
                                                            ts_rebase_write, ts_rebase_read,
                                                            reader_confs, v1_enabled_list):
    gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    data_path = spark_tmp_path + '/PARQUET_DATA'
    write_confs = {'spark.sql.parquet.outputTimestampType': ts_type,
                   datetimeRebaseModeInWriteKey : ts_rebase_write[0],
                   int96RebaseModeInWriteKey : ts_rebase_write[1]}
    with_cpu_session(
        lambda spark: gen_df(spark, gen_list).write.parquet(data_path),
        conf=write_confs)
    # The rebase modes in read configs should be ignored and overridden by the same modes in write
    # configs, which are retrieved from the written files.
    read_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list,
                                                datetimeRebaseModeInReadKey : ts_rebase_read[0],
                                                int96RebaseModeInReadKey : ts_rebase_read[1]})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path),
        conf=read_confs)


@pytest.mark.skipif(is_not_utc(), reason="LEGACY datetime rebase mode is only supported for UTC timezone")
@pytest.mark.parametrize('parquet_gens', [parquet_datetime_gen_simple], ids=idfn)
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_read_roundtrip_datetime_with_legacy_rebase_mismatch_files(spark_tmp_path, parquet_gens,
                                                            reader_confs, v1_enabled_list):
    gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    data_path = spark_tmp_path + '/PARQUET_DATA'
    data_path2 = spark_tmp_path + '/PARQUET_DATA2'
    write_confs = {'spark.sql.parquet.datetimeRebaseModeInWrite': 'LEGACY',
                   'spark.sql.parquet.int96RebaseModeInWrite': 'LEGACY'}
    with_cpu_session(
        lambda spark: gen_df(spark, gen_list).write.parquet(data_path),
        conf=write_confs)
    # we want to test having multiple files that have the same column with different
    # types - INT96 and INT64 (TIMESTAMP_MICROS)
    write_confs2 = {'spark.sql.parquet.datetimeRebaseModeInWrite': 'CORRECTED',
                   'spark.sql.parquet.int96RebaseModeInWrite': 'CORRECTED',
                   'spark.sql.parquet.outputTimestampType': 'TIMESTAMP_MICROS'}
    with_cpu_session(
        lambda spark: gen_df(spark, gen_list).write.parquet(data_path2),
        conf=write_confs2)

    read_confs = copy_and_update(reader_confs,
                                {'spark.sql.sources.useV1SourceList': v1_enabled_list,
                                 'spark.sql.parquet.datetimeRebaseModeInRead': 'LEGACY',
                                 'spark.sql.parquet.int96RebaseModeInRead': 'LEGACY'})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path, data_path2).filter("_c0 is not null and _c1 is not null"),
        conf=read_confs)

# This is legacy format, which is totally different from datatime legacy rebase mode.
@pytest.mark.parametrize('parquet_gens', [[byte_gen, short_gen, decimal_gen_32bit], decimal_gens,
                                          [ArrayGen(decimal_gen_32bit, max_length=10)],
                                          [StructGen([['child0', decimal_gen_32bit]])]], ids=idfn)
@pytest.mark.parametrize('read_func', [read_parquet_df, read_parquet_sql])
@pytest.mark.parametrize('reader_confs', reader_opt_confs)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_decimal_read_legacy(spark_tmp_path, parquet_gens, read_func, reader_confs, v1_enabled_list):
    gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(
        lambda spark : gen_df(spark, gen_list).write.parquet(data_path),
        conf={'spark.sql.parquet.writeLegacyFormat': 'true'})
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    assert_gpu_and_cpu_are_equal_collect(read_func(data_path), conf=all_confs)

@pytest.mark.skipif(is_not_utc(), reason="LEGACY datetime rebase mode is only supported for UTC timezone")
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.parametrize('batch_size', [100, INT_MAX])
def test_parquet_simple_partitioned_read(spark_tmp_path, v1_enabled_list, reader_confs, batch_size):
    # Once https://github.com/NVIDIA/spark-rapids/issues/133 and https://github.com/NVIDIA/spark-rapids/issues/132 are fixed
    # we should go with a more standard set of generators
    parquet_gens = [byte_gen, short_gen, int_gen, long_gen, float_gen, double_gen,
    string_gen, boolean_gen, DateGen(start=date(1590, 1, 1)),
    TimestampGen(start=datetime(1900, 1, 1, tzinfo=timezone.utc))] + decimal_gens
    gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    first_data_path = spark_tmp_path + '/PARQUET_DATA/key=0/key2=20'
    with_cpu_session(
            lambda spark : gen_df(spark, gen_list).write.parquet(first_data_path),
            conf=rebase_write_legacy_conf)
    second_data_path = spark_tmp_path + '/PARQUET_DATA/key=1/key2=21'
    with_cpu_session(
            lambda spark : gen_df(spark, gen_list).write.parquet(second_data_path),
            conf=rebase_write_corrected_conf)
    third_data_path = spark_tmp_path + '/PARQUET_DATA/key=2/key2=22'
    with_cpu_session(
            lambda spark : gen_df(spark, gen_list).write.parquet(third_data_path),
            conf=rebase_write_corrected_conf)
    data_path = spark_tmp_path + '/PARQUET_DATA'
    all_confs = copy_and_update(reader_confs,
            {'spark.sql.sources.useV1SourceList': v1_enabled_list,
             'spark.rapids.sql.batchSizeBytes': batch_size})
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : spark.read.parquet(data_path),
            conf=all_confs)


# In this we are reading the data, but only reading the key the data was partitioned by
@pytest.mark.skipif(is_not_utc(), reason="LEGACY datetime rebase mode is only supported for UTC timezone")
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_partitioned_read_just_partitions(spark_tmp_path, v1_enabled_list, reader_confs):
    parquet_gens = [byte_gen]
    gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    first_data_path = spark_tmp_path + '/PARQUET_DATA/key=0'
    with_cpu_session(
            lambda spark : gen_df(spark, gen_list).write.parquet(first_data_path),
            conf=rebase_write_legacy_conf)
    second_data_path = spark_tmp_path + '/PARQUET_DATA/key=1'
    with_cpu_session(
            lambda spark : gen_df(spark, gen_list).write.parquet(second_data_path),
            conf=rebase_write_corrected_conf)
    data_path = spark_tmp_path + '/PARQUET_DATA'
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : spark.read.parquet(data_path).select("key"),
            conf=all_confs)

reader_opt_confs_with_unordered = reader_opt_confs + [combining_multithreaded_parquet_file_reader_conf_unordered]
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_unordered)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_read_schema_missing_cols(spark_tmp_path, v1_enabled_list, reader_confs):
    # Once https://github.com/NVIDIA/spark-rapids/issues/133 and https://github.com/NVIDIA/spark-rapids/issues/132 are fixed
    # we should go with a more standard set of generators
    parquet_gens = [byte_gen, short_gen, int_gen, long_gen]
    first_gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    first_data_path = spark_tmp_path + '/PARQUET_DATA/key=0'
    with_cpu_session(
            lambda spark : gen_df(spark, first_gen_list, 10).write.parquet(first_data_path))
    # generate with 1 column less
    second_parquet_gens = [byte_gen, short_gen, int_gen]
    second_gen_list = [('_c' + str(i), gen) for i, gen in enumerate(second_parquet_gens)]
    second_data_path = spark_tmp_path + '/PARQUET_DATA/key=1'
    with_cpu_session(
            lambda spark : gen_df(spark, second_gen_list, 10).write.parquet(second_data_path))
    # third with same as first
    third_gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    third_data_path = spark_tmp_path + '/PARQUET_DATA/key=2'
    with_cpu_session(
            lambda spark : gen_df(spark, third_gen_list, 10).write.parquet(third_data_path))
    # fourth with same as second
    fourth_gen_list = [('_c' + str(i), gen) for i, gen in enumerate(second_parquet_gens)]
    fourth_data_path = spark_tmp_path + '/PARQUET_DATA/key=3'
    with_cpu_session(
            lambda spark : gen_df(spark, fourth_gen_list, 10).write.parquet(fourth_data_path))
    data_path = spark_tmp_path + '/PARQUET_DATA'
    all_confs = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        'spark.sql.files.maxPartitionBytes': '1g',
        'spark.sql.files.minPartitionNum': '1'})
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : spark.read.parquet(data_path),
            conf=all_confs)

@ignore_order(local=True)
@pytest.mark.parametrize('reader_confs', [combining_multithreaded_parquet_file_reader_conf_ordered,
                                        combining_multithreaded_parquet_file_reader_conf_unordered])
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.parametrize('with_partitions', [True, False])
@pytest.mark.parametrize('has_b', [(False, False, True, True, False),
                                  (True, False, False, True)])
def test_parquet_read_combine_files_missing_all_requested_cols(
        spark_tmp_path, reader_confs, v1_enabled_list, with_partitions, has_b):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    for key, includes_b in enumerate(has_b):
        gen_list = [('a', int_gen)] + ([('b', int_gen)] if includes_b else [])
        with_cpu_session(
            lambda spark: gen_df(spark, gen_list, 10 * (key + 1), num_slices=1)
                .write.parquet(data_path + '/key=' + str(key)))

    all_confs = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        'spark.sql.files.maxPartitionBytes': '1g',
        'spark.sql.files.minPartitionNum': '1',
        'spark.sql.files.openCostInBytes': '1',
        'spark.rapids.sql.reader.multithreaded.combine.waitTime': '10000'})
    projected = ['b', 'key'] if with_partitions else ['b']
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.option('mergeSchema', 'true').parquet(data_path)
            .select(*projected),
        conf=all_confs)


# To test https://github.com/NVIDIA/spark-rapids/pull/7405. Without the fix in that issue this test
# throws an exception about can't allocate negative amount. To make this problem happen, we
# read a bunch of empty parquet blocks by filtering on only things in the first and last of 1000 files.
@pytest.mark.parametrize('reader_confs', [combining_multithreaded_parquet_file_reader_conf_ordered])
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_read_buffer_allocation_empty_blocks(spark_tmp_path, v1_enabled_list, reader_confs):
    data_path = spark_tmp_path + '/PARQUET_DATA/'
    with_cpu_session(
            lambda spark : spark.range(0, 1000, 1, 1000).write.parquet(data_path))
    # we want all the files to be read by a single Spark task
    all_confs = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        'spark.sql.files.maxPartitionBytes': '2g',
        'spark.sql.files.minPartitionNum': '1',
        'spark.sql.openCostInBytes': '1'})
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : spark.read.parquet(data_path).filter("id < 2 or id > 990"),
            conf=all_confs)


# The file-name queries read no data columns, which the hybrid reader does not take.
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.skipif(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/7733")
def test_parquet_read_ignore_missing(spark_tmp_path, v1_enabled_list, reader_confs):
    data_path = spark_tmp_path + '/PARQUET_DATA/'
    data_path_tmp = spark_tmp_path + '/PARQUET_DATA_TMP/'

    # we need to create the files, get the dataframe but remove the file before we
    # actually read the file contents. Here we save the data into a second directory
    # so that when CPU runs, it can remove the file and then put the data back to run
    # on the GPU.
    def setup_data(spark):
        df = spark.range(0, 1000, 1, 2).write.parquet(data_path)
        sc = spark.sparkContext
        config = sc._jsc.hadoopConfiguration()
        src_path = sc._jvm.org.apache.hadoop.fs.Path(data_path)
        dst_path = sc._jvm.org.apache.hadoop.fs.Path(data_path_tmp)
        fs = sc._jvm.org.apache.hadoop.fs.FileSystem.get(config)
        sc._jvm.org.apache.hadoop.fs.FileUtil.copy(fs, src_path, fs, dst_path, False, config)
        df

    with_cpu_session(lambda spark : setup_data(spark))
    file_deleted = ""

    def read_and_remove(spark):
        sc = spark.sparkContext
        config = sc._jsc.hadoopConfiguration()
        path = sc._jvm.org.apache.hadoop.fs.Path(data_path_tmp)
        src_path = sc._jvm.org.apache.hadoop.fs.Path(data_path)
        dst_path = sc._jvm.org.apache.hadoop.fs.Path(data_path_tmp)
        fs = sc._jvm.org.apache.hadoop.fs.FileSystem.get(config)
        fs.delete(src_path)
        sc._jvm.org.apache.hadoop.fs.FileUtil.copy(fs, dst_path, fs, src_path, False, config)
        # input_file_name doesn't use combine so get the input file names in a different dataframe
        # that we ultimately don't return
        df = spark.read.parquet(data_path)
        df_with_file_names = df.withColumn("input_file", input_file_name())
        distinct_file_names = df_with_file_names.select("input_file").distinct().sort("input_file")
        num_files = distinct_file_names.count()
        assert(num_files == 2)
        files_to_read=[]
        for i in range(0, 2):
            files_to_read.insert(i, distinct_file_names.collect()[i][0])

        df_to_test = spark.read.parquet(files_to_read[0], files_to_read[1])
        # we do our best to try to remove the one Spark will read first but its not
        # guaranteed
        file_to_delete = files_to_read[1]
        path_to_delete = sc._jvm.org.apache.hadoop.fs.Path(file_to_delete)
        fs.delete(path_to_delete)
        df_with_file_names_after = df.withColumn("input_file", input_file_name())
        distinct_file_names_after = df_with_file_names_after.select("input_file").distinct()
        num_files_after_delete = distinct_file_names_after.count()
        assert(num_files_after_delete == 1)
        return df_to_test


    # we want all the files to be read by a single Spark task
    all_confs = copy_and_update(reader_confs, {
        'spark.sql.files.ignoreMissingFiles': 'true',
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        'spark.sql.files.maxPartitionBytes': '2g',
        'spark.sql.files.minPartitionNum': '1',
        'spark.sql.openCostInBytes': '1'})
    assert_gpu_and_cpu_row_counts_equal(
            lambda spark : read_and_remove(spark),
            conf=all_confs)

@pytest.mark.parametrize('reader_confs', reader_opt_confs)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.skipif(is_not_utc(), reason="LEGACY datetime rebase mode is only supported for UTC timezone")
def test_parquet_read_merge_schema(spark_tmp_path, v1_enabled_list, reader_confs):
    # Once https://github.com/NVIDIA/spark-rapids/issues/133 and https://github.com/NVIDIA/spark-rapids/issues/132 are fixed
    # we should go with a more standard set of generators
    parquet_gens = [byte_gen, short_gen, int_gen, long_gen, float_gen, double_gen,
    string_gen, boolean_gen, DateGen(start=date(1590, 1, 1)),
    TimestampGen(start=datetime(1900, 1, 1, tzinfo=timezone.utc))] + decimal_gens
    first_gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    first_data_path = spark_tmp_path + '/PARQUET_DATA/key=0'
    with_cpu_session(
            lambda spark : gen_df(spark, first_gen_list).write.parquet(first_data_path),
            conf=rebase_write_legacy_conf)
    second_gen_list = [(('_c' if i % 2 == 0 else '_b') + str(i), gen) for i, gen in enumerate(parquet_gens)]
    second_data_path = spark_tmp_path + '/PARQUET_DATA/key=1'
    with_cpu_session(
            lambda spark : gen_df(spark, second_gen_list).write.parquet(second_data_path),
            conf=rebase_write_corrected_conf)
    data_path = spark_tmp_path + '/PARQUET_DATA'
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : spark.read.option('mergeSchema', 'true').parquet(data_path),
            conf=all_confs)

@pytest.mark.parametrize('reader_confs', reader_opt_confs)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.skipif(is_not_utc(), reason="LEGACY datetime rebase mode is only supported for UTC timezone")
def test_parquet_read_merge_schema_from_conf(spark_tmp_path, v1_enabled_list, reader_confs):
    # Once https://github.com/NVIDIA/spark-rapids/issues/133 and https://github.com/NVIDIA/spark-rapids/issues/132 are fixed
    # we should go with a more standard set of generators
    parquet_gens = [byte_gen, short_gen, int_gen, long_gen, float_gen, double_gen,
    string_gen, boolean_gen, DateGen(start=date(1590, 1, 1)),
    TimestampGen(start=datetime(1900, 1, 1, tzinfo=timezone.utc))] + decimal_gens
    first_gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    first_data_path = spark_tmp_path + '/PARQUET_DATA/key=0'
    with_cpu_session(
            lambda spark : gen_df(spark, first_gen_list).write.parquet(first_data_path),
            conf=rebase_write_legacy_conf)
    second_gen_list = [(('_c' if i % 2 == 0 else '_b') + str(i), gen) for i, gen in enumerate(parquet_gens)]
    second_data_path = spark_tmp_path + '/PARQUET_DATA/key=1'
    with_cpu_session(
            lambda spark : gen_df(spark, second_gen_list).write.parquet(second_data_path),
            conf=rebase_write_corrected_conf)
    all_confs = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        'spark.sql.parquet.mergeSchema': 'true'})
    data_path = spark_tmp_path + '/PARQUET_DATA'
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : spark.read.parquet(data_path),
            conf=all_confs)

@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.parametrize('reader_confs', reader_opt_confs, ids=idfn)
def test_read_parquet_with_empty_clipped_schema(spark_tmp_path, v1_enabled_list, reader_confs):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(
        lambda spark: gen_df(spark, [('a', int_gen)], length=100).write.parquet(data_path))
    schema = StructType([StructField('b', IntegerType()), StructField('c', StringType())])
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(schema).parquet(data_path), conf=all_confs)

@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.parametrize('reader_confs', reader_opt_confs, ids=idfn)
def test_read_parquet_with_empty_clipped_schema_small_batches(
        spark_tmp_path, v1_enabled_list, reader_confs):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(
        lambda spark: spark.range(0, 5000, numPartitions=2)
            .selectExpr('CAST(id % 3 AS INT) AS key', 'CAST(id AS INT) AS a')
            .write.partitionBy('key').parquet(data_path))
    schema = StructType([StructField('b', LongType()), StructField('c', StringType()),
                         StructField('key', IntegerType())])
    # The requested data columns are missing, so the null batches must still be capped by the
    # batch size, and the partition values must follow the batch boundaries.
    all_confs = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        'spark.rapids.sql.batchSizeBytes': '2048'})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(schema).parquet(data_path), conf=all_confs)

@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_input_meta(spark_tmp_path, v1_enabled_list, reader_confs):
    first_data_path = spark_tmp_path + '/PARQUET_DATA/key=0'
    with_cpu_session(
            lambda spark : unary_op_df(spark, long_gen).write.parquet(first_data_path))
    second_data_path = spark_tmp_path + '/PARQUET_DATA/key=1'
    with_cpu_session(
            lambda spark : unary_op_df(spark, long_gen).write.parquet(second_data_path))
    data_path = spark_tmp_path + '/PARQUET_DATA'
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list,
        'spark.rapids.sql.format.parquet.multithreaded.read.keepOrder': 'true'})
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : spark.read.parquet(data_path)\
                    .filter(f.col('a') > 0)\
                    .selectExpr('a',
                        'input_file_name()',
                        'input_file_block_start()',
                        'input_file_block_length()'),
            conf=all_confs)

# More than 4 output columns convert to rows with RowConversion instead of per row, which
# decodes the dictionary column input_file_name() returns.
@ignore_order
@pytest.mark.parametrize('reader_confs', reader_opt_confs)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_input_file_name_many_columns(spark_tmp_path, v1_enabled_list, reader_confs):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    gens = [('a', long_gen), ('b', int_gen), ('c', string_gen), ('d', double_gen)]
    with_cpu_session(
            lambda spark : gen_df(spark, gens).repartition(3).write.parquet(data_path))
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : spark.read.parquet(data_path)\
                    .selectExpr('a', 'b', 'c', 'd', 'input_file_name()'),
            conf=all_confs)

# Shuffles, partial aggregates and broadcast joins carry input_file_name() as a dictionary
# column; the exchange decodes it before serialization.
_input_file_name_queries = {
    'hash_repartition': lambda df: df.repartition(4, 'a'),
    'hash_repartition_on_file': lambda df: df.repartition(4, 'f'),
    'round_robin': lambda df: df.repartition(3),
    'distinct': lambda df: df.select('f').distinct(),
    'group_by_file': lambda df: df.groupBy('f').count(),
    'grouped_values': lambda df: df.groupBy('a').agg(f.count('f'), f.min('f'), f.max('f')),
    'broadcast_join': lambda df: df.join(
        f.broadcast(df.sparkSession.range(0, 100).selectExpr('CAST(id AS INT) AS a')), 'a'),
}

@ignore_order(local=True)
@pytest.mark.parametrize('query', list(_input_file_name_queries), ids=idfn)
@pytest.mark.parametrize('kudo_mode', ['off', 'CPU', 'GPU'], ids=idfn)
def test_parquet_input_file_name_through_shuffle(spark_tmp_path, query, kudo_mode):
    if kudo_mode == 'GPU' and query == 'round_robin':
        # Fails without input_file_name() too: a round-robin repartition of a STRING column
        # with GPU kudo writes trips SlicedSerializedColumnVector's `end > start` assertion.
        pytest.skip('GPU kudo round-robin repartition fails independently of input_file_name()')
    data_path = spark_tmp_path + '/PARQUET_DATA'
    gens = [('a', IntegerGen(min_val=0, max_val=200, special_cases=[])), ('b', string_gen)]
    with_cpu_session(
            lambda spark : gen_df(spark, gens).repartition(3).write.parquet(data_path))
    conf = {'spark.rapids.shuffle.kudo.serializer.enabled': str(kudo_mode != 'off').lower()}
    if kudo_mode != 'off':
        conf['spark.rapids.shuffle.kudo.serializer.write.mode'] = kudo_mode
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : _input_file_name_queries[query](
                spark.read.parquet(data_path).select('a', 'b', f.input_file_name().alias('f'))),
            conf=conf)

# input_file_name() needs rows * path bytes of string data in one batch, which cudf caps at 2 GiB.
# The internal conf lowers that cap (to ~6 MiB of string data, ~40K rows for these paths) so a
# single large row group has to be sliced without needing gigabytes of GPU memory.
# The scan settings put both files in one task, so the reader moves from a sliced file to another
# file with a different path inside the same task. Whether slicing actually happens is checked by
# the batch counts in InputFileNameLongPathSuite; this test checks results end to end.
@ignore_order(local=True)
@pytest.mark.parametrize('reader_confs', reader_opt_confs)
def test_parquet_input_file_name_sliced_large_batch(spark_tmp_path, reader_confs):
    paths = [spark_tmp_path + '/PARQUET_DATA/' + 'a' * 150 + '/f1',
             spark_tmp_path + '/PARQUET_DATA/b/f2']
    num_rows = 200000
    for path in paths:
        with_cpu_session(lambda spark: spark.range(num_rows).coalesce(1).write.parquet(path))
    conf = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': 'parquet',
        'spark.sql.files.maxPartitionBytes': '1g',
        'spark.sql.files.openCostInBytes': str(4 << 20),
        'spark.sql.files.minPartitionNum': '1',
        'spark.rapids.sql.test.inputFileName.maxStringBytes': str((1 << 20) + 6000000)})
    # Both files must be in the one task, otherwise the move from a sliced file to a file with a
    # different path is not exercised. This checks the file partitioning of the CPU session, not
    # the plugin. Apache Spark puts both files in one partition with the settings above, but
    # Databricks gives every file its own partition: on DBR 18.3 the two files stayed in two
    # partitions (and 8 tiny files in 8) with these settings and with openCostInBytes 0 or 1g,
    # maxPartitionBytes 8g, maxPartitionNum 1, leafNodeDefaultParallelism 1, the disk cache on or
    # off, partitionReorder off and prorateMaxPartitionBytes.ubound changed. So the check is
    # skipped there. On Databricks the test still compares GPU and CPU results, and the
    # same-task case is covered by InputFileNameLongPathSuite.
    if not is_databricks_runtime():
        assert with_cpu_session(
            lambda spark: spark.read.parquet(*paths).rdd.getNumPartitions(), conf=conf) == 1
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark: spark.read.parquet(*paths)
                .select('id', input_file_name().alias('f'))
                .groupBy('f').agg(count('*').alias('c'), sum('id').alias('s'),
                                  min('id').alias('lo'), max('id').alias('hi')),
            conf=conf)

@allow_non_gpu('ProjectExec', 'Alias', 'InputFileName', 'InputFileBlockStart', 'InputFileBlockLength',
               'FilterExec', 'And', 'IsNotNull', 'GreaterThan', 'Literal',
               'FileSourceScanExec', 'ColumnarToRowExec',
               'BatchScanExec', 'ParquetScan')
@pytest.mark.parametrize('reader_confs', reader_opt_confs)
@pytest.mark.parametrize('disable_conf', ['spark.rapids.sql.format.parquet.enabled', 'spark.rapids.sql.format.parquet.read.enabled'])
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_input_meta_fallback(spark_tmp_path, v1_enabled_list, reader_confs, disable_conf):
    first_data_path = spark_tmp_path + '/PARQUET_DATA/key=0'
    with_cpu_session(
            lambda spark : unary_op_df(spark, long_gen).write.parquet(first_data_path))
    second_data_path = spark_tmp_path + '/PARQUET_DATA/key=1'
    with_cpu_session(
            lambda spark : unary_op_df(spark, long_gen).write.parquet(second_data_path))
    data_path = spark_tmp_path + '/PARQUET_DATA'
    all_confs = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        disable_conf: 'false'})
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : spark.read.parquet(data_path)\
                    .filter(f.col('a') > 0)\
                    .selectExpr('a',
                        'input_file_name()',
                        'input_file_block_start()',
                        'input_file_block_length()'),
            conf=all_confs)

# More buckets reduce per-task CPU sort pressure. Both sides must use the same
# bucket count so Spark can still use the bucketed join path.
_BUCKET_TEST_NUM_BUCKETS = 8
_BUCKET_TEST_LEFT_ROWS = 100_000
_BUCKET_TEST_RIGHT_ROWS = 1_000_000

def createBucketedTableAndJoin(spark, tbl_1, tbl_2):
    # Keep this large enough to exercise bucketed joins, while reducing CPU-side sort pressure.
    (spark.range(_BUCKET_TEST_LEFT_ROWS).write.bucketBy(_BUCKET_TEST_NUM_BUCKETS, "id")
        .sortBy("id").mode('overwrite').saveAsTable(tbl_1))
    (spark.range(_BUCKET_TEST_RIGHT_ROWS).write.bucketBy(_BUCKET_TEST_NUM_BUCKETS, "id")
        .sortBy("id").mode('overwrite').saveAsTable(tbl_2))
    bucketed_left = spark.table(tbl_1)
    bucketed_right = spark.table(tbl_2)
    return bucketed_left.join(bucketed_right, "id")

@ignore_order
@allow_non_gpu('DataWritingCommandExec,ExecutedCommandExec,WriteFilesExec')
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
# this test would be better if we could ensure exchanges didn't exist - ie used buckets
def test_buckets(spark_tmp_path, v1_enabled_list, reader_confs, spark_tmp_table_factory):
    all_confs = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        'spark.sql.autoBroadcastJoinThreshold': '-1'})
    def do_it(spark):
        return createBucketedTableAndJoin(spark, spark_tmp_table_factory.get(),
                spark_tmp_table_factory.get())
    assert_gpu_and_cpu_are_equal_collect(do_it, conf=all_confs)

@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_small_file_memory(spark_tmp_path, v1_enabled_list):
    # stress the memory usage by creating a lot of small files.
    # The more files we combine the more the offsets will be different which will cause
    # footer size to change.
    # Without the addition of extraMemory in GpuParquetScan this would cause reallocations
    # of the host memory buffers.
    cols = [string_gen] * 4
    gen_list = [('_c' + str(i), gen ) for i, gen in enumerate(cols)]
    first_data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(
            lambda spark : gen_df(spark, gen_list).repartition(2000).write.parquet(first_data_path),
            conf=rebase_write_corrected_conf)
    data_path = spark_tmp_path + '/PARQUET_DATA'
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : spark.read.parquet(data_path),
            conf={'spark.rapids.sql.format.parquet.reader.type': 'COALESCING',
                  'spark.sql.sources.useV1SourceList': v1_enabled_list,
                  'spark.sql.files.maxPartitionBytes': "1g"})


@allow_non_gpu("FileSourceScanExec", "ColumnarToRowExec")
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_350(),
                    reason="spark.sql.files.maxPartitionNum requires Spark 3.5.0+")
@pytest.mark.parametrize("parquet_reader_type", ["PERFILE", "MULTITHREADED", "COALESCING"],
                         ids=idfn)
def test_parquet_interleaved_file_splits_partition_value_alignment(
        spark_tmp_path, parquet_reader_type):
    """
    Verifies partition values remain aligned when reading split Parquet files from different
    partition directories.

    The setup creates file A under p=1 and file B under p=2 such that Spark's
    length-desc split sort produces [A..., B, A-tail] in a single FilePartition.
    The row-group midpoint precondition below proves A-tail contributes at least
    one Parquet block to the coalescing reader; otherwise the split interleaving
    would not reach populateCurrentBlockChunk.
    """
    data_path = spark_tmp_path + "/PARQUET_DATA"
    max_split = 128 * 1024
    a_rows = 3000
    b_rows = 800
    b_split = a_rows

    write_conf = {
        "spark.sql.files.maxRecordsPerFile": "0",
        "parquet.block.size": "16384",
        "spark.sql.parquet.compression.codec": "uncompressed",
    }
    read_conf = {
        "spark.rapids.sql.format.parquet.reader.type": parquet_reader_type,
        "spark.sql.files.maxPartitionBytes": str(max_split),
        "spark.sql.files.openCostInBytes": "1",
        # Pin actual maxSplitBytes == maxPartitionBytes. Without this,
        # FilePartition.maxSplitBytes computes
        # min(maxPartitionBytes, max(openCost, totalBytes / minPartitionNum)),
        # which on high-parallelism CI runners collapses to a much smaller
        # value and breaks the size-engineering below.
        "spark.sql.files.minPartitionNum": "1",
        # Repack initial split-per-partition layout into ONE FilePartition.
        "spark.sql.files.maxPartitionNum": "1"
    }

    def setup_table(spark):
        payload_expr = (
            "concat(sha2(CAST(id AS STRING), 256), "
            "sha2(CAST(id + 17 AS STRING), 256)) AS payload")
        spark.range(0, a_rows) \
             .selectExpr("CAST(id AS INT) AS a", payload_expr) \
             .repartition(1).write \
             .option("parquet.enable.dictionary", "false") \
             .parquet(f"{data_path}/p=1")
        spark.range(b_split, b_split + b_rows) \
             .selectExpr("CAST(id AS INT) AS a", payload_expr) \
             .repartition(1).write \
             .option("parquet.enable.dictionary", "false") \
             .parquet(f"{data_path}/p=2")

    with_cpu_session(setup_table, conf=write_conf)

    def parquet_file_info_by_part(spark):
        rows = spark.read.parquet(data_path).selectExpr(
            "p",
            "named_struct('file_path', _metadata.file_path, "
            "'file_size', _metadata.file_size) AS file_info") \
            .groupBy("p") \
            .agg(collect_set("file_info").alias("files")) \
            .collect()
        return {
            f"p={row['p']}": [(file["file_path"], file["file_size"]) for file in row["files"]]
            for row in rows
        }

    parquet_files_by_part = with_cpu_session(parquet_file_info_by_part)

    assert sorted(parquet_files_by_part.keys()) == ["p=1", "p=2"], \
        f"Expected parquet files under p=1 and p=2, got {parquet_files_by_part}"
    assert len(parquet_files_by_part["p=1"]) == 1, parquet_files_by_part["p=1"]
    assert len(parquet_files_by_part["p=2"]) == 1, parquet_files_by_part["p=2"]

    a_path, a_size = parquet_files_by_part["p=1"][0]
    b_path, b_size = parquet_files_by_part["p=2"][0]
    a_tail = a_size % max_split
    assert a_size > max_split, \
        f"File A ({a_size}) must exceed max_split ({max_split}) to split"
    assert 0 < a_tail < b_size < max_split, (
        f"Sort order will not interleave: a_tail={a_tail}, "
        f"b={b_size}, max_split={max_split}")

    a_tail_start = a_size - a_tail
    a_midpoints, b_midpoints = with_cpu_session(
        lambda spark: (
            parquet_row_group_midpoints(spark, a_path),
            parquet_row_group_midpoints(spark, b_path),
        ))
    assert any(a_tail_start <= midpoint < a_size for midpoint in a_midpoints), (
        f"A tail split [{a_tail_start}, {a_size}) has no row-group midpoint; "
        f"midpoints={a_midpoints}")
    assert b_midpoints, f"File B has no row groups: {b_path}"

    num_partitions = with_gpu_session(
        lambda spark: spark.read.parquet(data_path).select("a").rdd.getNumPartitions(),
        conf=read_conf)
    assert num_partitions == 1, \
        f"Expected 1 FilePartition after rescale, got {num_partitions}"

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path).selectExpr(
            f"SUM(CASE WHEN a < {b_split} AND p != 1 THEN 1 "
            f"WHEN a >= {b_split} AND p != 2 THEN 1 "
            "ELSE 0 END) AS bad_partition_rows"),
        conf=read_conf)


_nested_pruning_schemas = [
        ([["a", StructGen([["c_1", StringGen()], ["c_2", LongGen()], ["c_3", ShortGen()]])]],
            [["a", StructGen([["c_1", StringGen()]])]]),
        ([["a", StructGen([["c_1", StringGen()], ["c_2", LongGen()], ["c_3", ShortGen()]])]],
            [["a", StructGen([["c_2", LongGen()]])]]),
        ([["a", StructGen([["c_1", StringGen()], ["c_2", LongGen()], ["c_3", ShortGen()]])]],
            [["a", StructGen([["c_3", ShortGen()]])]]),
        ([["a", StructGen([["c_1", StringGen()], ["c_2", LongGen()], ["c_3", ShortGen()]])]],
            [["a", StructGen([["c_1", StringGen()], ["c_3", ShortGen()]])]]),
        ([["a", StructGen([["c_1", StringGen()], ["c_2", LongGen()], ["c_3", ShortGen()]])]],
            [["a", StructGen([["c_3", ShortGen()], ["c_2", LongGen()], ["c_1", StringGen()]])]]),
        ([["ar", ArrayGen(StructGen([["str_1", StringGen()],["str_2", StringGen()]]))]],
            [["ar", ArrayGen(StructGen([["str_2", StringGen()]]))]]),
        ([["struct", StructGen([["c_1", StringGen()], ["case_insensitive", LongGen()], ["c_3", ShortGen()]])]],
            [["STRUCT", StructGen([["case_INSENsitive", LongGen()]])]]),
        ([["struct", StructGen([["c_1", StringGen()], ["case_insensitive", LongGen()], ["c_3", ShortGen()]])]],
            [["struct", StructGen([["CASE_INSENSITIVE", LongGen()]])]]),
        ([["struct", StructGen([["c_1", StringGen()], ["case_insensitive", LongGen()], ["c_3", ShortGen()]])]],
            [["stRUct", StructGen([["CASE_INSENSITIVE", LongGen()]])]]),
        ]
# TODO CHECK FOR DECIMAL??
@pytest.mark.parametrize('data_gen,read_schema', _nested_pruning_schemas, ids=idfn)
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.parametrize('nested_enabled', ["true", "false"])
def test_nested_pruning_and_case_insensitive(spark_tmp_path, data_gen, read_schema, reader_confs, v1_enabled_list, nested_enabled):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(
            lambda spark : gen_df(spark, data_gen).write.parquet(data_path),
            conf=rebase_write_corrected_conf)
    all_confs = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        'spark.sql.optimizer.nestedSchemaPruning.enabled': nested_enabled,
        datetimeRebaseModeInReadKey : 'CORRECTED'})
    # This is a hack to get the type in a slightly less verbose way
    rs = StructGen(read_schema, nullable=False).data_type
    assert_gpu_and_cpu_are_equal_collect(lambda spark : spark.read.schema(rs).parquet(data_path),
            conf=all_confs)

def test_spark_32639(std_input_path):
    data_path = "%s/SPARK-32639/000.snappy.parquet" % (std_input_path)
    schema_str = 'value MAP<STRUCT<first:STRING, middle:STRING, last:STRING>, STRING>'
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(schema_str).parquet(data_path),
        conf=original_parquet_file_reader_conf)

def _completed_stages(spark):
    sc = spark.sparkContext._jsc.sc()
    sc.listenerBus().waitUntilEmpty()
    store = sc.statusStore()
    completed = spark._jvm.java.util.Collections.singletonList(
        spark._jvm.org.apache.spark.status.api.v1.StageStatus.COMPLETE)
    stages = store.stageList(completed, False, False,
        getattr(store, 'stageList$default$4')(),
        getattr(store, 'stageList$default$5')()).iterator()
    while stages.hasNext():
        yield stages.next()

@pytest.mark.parametrize('reader_type', ['COALESCING', 'MULTITHREADED', 'PERFILE'])
def test_parquet_read_empty_arrow(std_input_path, reader_type):
    conf = {'spark.rapids.sql.format.parquet.reader.type': reader_type}
    data_path = "%s/empty_arrow.parquet" % (std_input_path)
    read_parquet = lambda spark: spark.read.parquet(data_path)

    if (data_path.startswith(('s3://', 's3a://')) and
            os.environ.get('ASSERT_PERFIO_S3_BACKEND') == '1'):
        spark = get_spark_i_know_what_i_am_doing()
        last_stage_id = builtins.max(
            (stage.stageId() for stage in _completed_stages(spark)), default=-1)
        assert_cpu_and_gpu_are_equal_collect_with_capture(
            read_parquet,
            exist_classes=r'GpuFile(GpuScan|SourceScanExec)',
            conf=conf)
        backend_metrics = {
            'perfio.s3.netty.executors': 0,
            'perfio.s3.crt.executors': 0,
            'perfio.s3.s3a.executors': 0,
        }
        for stage in _completed_stages(spark):
            if stage.stageId() > last_stage_id:
                updates = stage.accumulatorUpdates().iterator()
                while updates.hasNext():
                    metric = updates.next()
                    if metric.name() in backend_metrics:
                        backend_metrics[metric.name()] += int(metric.value())
        assert backend_metrics['perfio.s3.s3a.executors'] == 0, backend_metrics
        assert (backend_metrics['perfio.s3.netty.executors'] +
            backend_metrics['perfio.s3.crt.executors']) > 0, backend_metrics
    else:
        assert_gpu_and_cpu_are_equal_collect(read_parquet, conf=conf)

@pytest.mark.skipif(not is_before_spark_320(), reason='Spark 3.1.x does not need special handling')
@pytest.mark.skipif(is_dataproc_runtime(), reason='https://github.com/NVIDIA/spark-rapids/issues/8074')
def test_parquet_read_nano_as_longs_31x(std_input_path):
    data_path = "%s/timestamp-nanos.parquet" % (std_input_path)
    # we correctly return timestamp_micros when running against Spark 3.1.x
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path))

# Spark 5 enables nanosecond timestamp types by default when spark.testing is set. These tests
# verify the legacy rejection behavior, so keep the preview feature disabled there.
legacy_parquet_nanos_error_conf = copy_and_update(
    original_parquet_file_reader_conf,
    {'spark.sql.timestampNanosTypes.enabled': False} if is_spark_500_or_later() else {})

@pytest.mark.skipif(is_before_spark_320(), reason='Spark 3.1.x supports reading timestamps in nanos')
def test_parquet_read_nano_as_longs_false(std_input_path):
    data_path = "%s/timestamp-nanos.parquet" % (std_input_path)
    conf = copy_and_update(legacy_parquet_nanos_error_conf, {
            'spark.sql.legacy.parquet.nanosAsLong': False })
    def read_timestamp_nano_parquet(spark):
        spark.read.parquet(data_path).collect()
    assert_gpu_and_cpu_error(
        read_timestamp_nano_parquet,
        conf,
        error_message="Illegal Parquet type: INT64 (TIMESTAMP(NANOS,true))")

@pytest.mark.skipif(is_before_spark_320(), reason='Spark 3.1.x supports reading timestamps in nanos')
def test_parquet_read_nano_as_longs_not_configured(std_input_path):
    data_path = "%s/timestamp-nanos.parquet" % (std_input_path)
    def read_timestamp_nano_parquet(spark):
        spark.read.parquet(data_path).collect()
    assert_gpu_and_cpu_error(
        read_timestamp_nano_parquet,
        conf=legacy_parquet_nanos_error_conf,
        error_message="Illegal Parquet type: INT64 (TIMESTAMP(NANOS,true))")

@pytest.mark.skipif(is_before_spark_320(), reason='Spark 3.1.x supports reading timestamps in nanos')
@pytest.mark.skipif(spark_version() >= '3.2.0' and spark_version() < '3.2.4', reason='New config added in 3.2.4')
@pytest.mark.skipif(spark_version() >= '3.3.0' and spark_version() < '3.3.2', reason='New config added in 3.3.2')
@pytest.mark.skipif(is_databricks_runtime() and spark_version() == '3.3.2', reason='Config not in DB 12.2')
@allow_non_gpu('FileSourceScanExec, ColumnarToRowExec')
def test_parquet_read_nano_as_longs_true(std_input_path):
    data_path = "%s/timestamp-nanos.parquet" % (std_input_path)
    conf = copy_and_update(original_parquet_file_reader_conf, {
            'spark.sql.legacy.parquet.nanosAsLong': True })
    assert_gpu_fallback_collect(
        lambda spark: spark.read.parquet(data_path),
        'FileSourceScanExec',
        conf=conf)


# ProjectExec will fallback to CPU since Multiply expr is not supported with ANSI mode.
# https://github.com/NVIDIA/spark-rapids/issues/13054
@allow_non_gpu('ProjectExec')
def test_many_column_project():
    def _create_wide_data_frame(spark, num_cols):
        schema_dict = {}
        for i in range(num_cols):
            schema_dict[f"c{i}"] = i
        return spark.createDataFrame([Row(**r) for r in [schema_dict]])\
            .withColumn('out', f.col('c1') * 100)

    assert_gpu_and_cpu_are_equal_collect(
        func=lambda spark: _create_wide_data_frame(spark, 1000),
        is_cpu_first=False)

def setup_parquet_file_with_column_names(spark, table_name):
    drop_query = "DROP TABLE IF EXISTS {}".format(table_name)
    create_query = "CREATE TABLE `{}` (`a` INT, `b` ARRAY<INT>, `c` STRUCT<`c_1`: INT, `c_2`: STRING>) USING parquet"\
        .format(table_name)
    insert_query = "INSERT INTO {} VALUES(13, array(2020), named_struct('c_1', 1, 'c_2', 'hello'))".format(table_name)
    spark.sql(drop_query).collect
    spark.sql(create_query).collect
    spark.sql(insert_query).collect

@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback, ids=idfn)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_disorder_read_schema(spark_tmp_table_factory, reader_confs, v1_enabled_list):
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    table_name = spark_tmp_table_factory.get()
    with_cpu_session(lambda spark : setup_parquet_file_with_column_names(spark, table_name))
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : spark.sql("SELECT a,b FROM {}".format(table_name)),
        all_confs)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : spark.sql("SELECT c,a FROM {}".format(table_name)),
        all_confs)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : spark.sql("SELECT c,b FROM {}".format(table_name)),
        all_confs)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : spark.sql("SELECT a,c,b FROM {}".format(table_name)),
        all_confs)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : spark.sql("SELECT a,b,c FROM {}".format(table_name)),
        all_confs)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : spark.sql("SELECT b,c,a FROM {}".format(table_name)),
        all_confs)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : spark.sql("SELECT b,c,a FROM {}".format(table_name)),
        all_confs)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : spark.sql("SELECT c,a,b FROM {}".format(table_name)),
        all_confs)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : spark.sql("SELECT c,b,a FROM {}".format(table_name)),
        all_confs)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : spark.sql("SELECT c.c_2,c.c_1,b,a FROM {}".format(table_name)),
        all_confs)


# SPARK-34859 put in a fix for handling column indexes with vectorized parquet
# This is a version of those same tests to verify that we are parsing
# the data correctly.
# These tests really only matter for Spark 3.2.0 and above, but they should run
# on any version, but might not test the exact same thing.
# Based off of ParquetColumnIndexSuite.
# Timestamp generation was modified because the original tests were written
# that to cast a long to a a timestamp the long was stored in ms, but it is
# stored in seconds, which resulted in dates/timetamps past what python can handle
# We also modified decimal generation to be at most DECIMAL64 until we can support
# DECIMAL128

filters = ["_1 = 500",
        "_1 = 500 or _1 = 1500",
        "_1 = 500 or _1 = 501 or _1 = 1500",
        "_1 = 500 or _1 = 501 or _1 = 1000 or _1 = 1500",
        "_1 >= 500 and _1 < 1000",
        "(_1 >= 500 and _1 < 1000) or (_1 >= 1500 and _1 < 1600)"]

@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid, ids=idfn)
@pytest.mark.parametrize('enable_dictionary', ["true", "false"], ids=idfn)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_reading_from_unaligned_pages_basic_filters(spark_tmp_path, reader_confs, enable_dictionary, v1_enabled_list):
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    data_path = spark_tmp_path + '/PARQUET_UNALIGNED_DATA'
    with_cpu_session(lambda spark : spark.range(0, 2000)\
            .selectExpr("id as _1", "concat(id, ':', repeat('o', id DIV 100)) as _2")\
            .coalesce(1)\
            .write\
            .option("parquet.page.size", "4096")
            .option("parquet.enable.dictionary", enable_dictionary)
            .parquet(data_path))
    for filter_str in filters:
        assert_gpu_and_cpu_are_equal_collect(
                lambda spark : spark.read.parquet(data_path).filter(filter_str),
                all_confs)

@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid, ids=idfn)
@pytest.mark.parametrize('enable_dictionary', ["true", "false"], ids=idfn)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@allow_non_gpu(*non_utc_allow)
def test_parquet_reading_from_unaligned_pages_all_types(spark_tmp_path, reader_confs, enable_dictionary, v1_enabled_list):
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    data_path = spark_tmp_path + '/PARQUET_UNALIGNED_DATA'
    with_cpu_session(lambda spark : spark.range(0, 2000)\
            .selectExpr("id as _1",
                "cast(id as short) as _3",
                "cast(id as int) as _4",
                "cast(id as float) as _5",
                "cast(id as double) as _6",
                # DECIMAL128 IS NOT SUPPORTED YET "cast(id as decimal(20,0)) as _7",
                "cast(id as decimal(10,0)) as _7",
                "cast(id as decimal(30,0)) as _8",
                "cast(cast(1618161925 + (id * 60 * 60 * 24) as timestamp) as date) as _9",
                "cast(1618161925 + id as timestamp) as _10")\
            .coalesce(1)\
            .write\
            .option("parquet.page.size", "4096")
            .option("parquet.enable.dictionary", enable_dictionary)
            .parquet(data_path))
    for filter_str in filters:
        assert_gpu_and_cpu_are_equal_collect(
                lambda spark : spark.read.parquet(data_path).filter(filter_str),
                all_confs)

@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid, ids=idfn)
@pytest.mark.parametrize('enable_dictionary', ["true", "false"], ids=idfn)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@allow_non_gpu(*non_utc_allow)
def test_parquet_reading_from_unaligned_pages_all_types_dict_optimized(spark_tmp_path, reader_confs, enable_dictionary, v1_enabled_list):
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    data_path = spark_tmp_path + '/PARQUET_UNALIGNED_DATA'
    with_cpu_session(lambda spark : spark.range(0, 2000)\
            .selectExpr("id as _1",
                "cast(id % 10 as byte) as _2",
                "cast(id % 10 as short) as _3",
                "cast(id % 10 as int) as _4",
                "cast(id % 10 as float) as _5",
                "cast(id % 10 as double) as _6",
                # DECIMAL128 IS NOT SUPPORTED YET "cast(id % 10 as decimal(20,0)) as _7",
                "cast(id % 10 as decimal(10,0)) as _7",
                "cast(id % 10 as decimal(20,0)) as _8",
                "cast(id % 2 as boolean) as _9",
                "cast(cast(1618161925 + ((id % 10) * 60 * 60 * 24) as timestamp) as date) as _10",
                "cast(1618161925 + (id % 10) as timestamp) as _11")\
            .coalesce(1)\
            .write\
            .option("parquet.page.size", "4096")
            .option("parquet.enable.dictionary", enable_dictionary)
            .parquet(data_path))
    for filter_str in filters:
        assert_gpu_and_cpu_are_equal_collect(
                lambda spark : spark.read.parquet(data_path).filter(filter_str),
                all_confs)

@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid, ids=idfn)
@pytest.mark.parametrize('enable_dictionary', ["true", "false"], ids=idfn)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_reading_from_unaligned_pages_basic_filters_with_nulls(spark_tmp_path, reader_confs, enable_dictionary, v1_enabled_list):
    # insert 50 null values in [400, 450) to verify that they are skipped during processing row
    # range [500, 1000) against the second page of col_2 [400, 800)
    all_confs = copy_and_update(reader_confs, {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    data_path = spark_tmp_path + '/PARQUET_UNALIGNED_DATA'
    with_cpu_session(lambda spark : spark.range(0, 2000)\
            .selectExpr("id as _1", "IF(id >= 400 AND id < 450, null, concat(id, ':', repeat('o', id DIV 100))) as _2")\
            .coalesce(1)\
            .write\
            .option("parquet.page.size", "4096")
            .option("parquet.enable.dictionary", enable_dictionary)
            .parquet(data_path))
    for filter_str in filters:
        assert_gpu_and_cpu_are_equal_collect(
                lambda spark : spark.read.parquet(data_path).filter(filter_str),
                all_confs)


conf_for_parquet_aggregate_pushdown = {
    "spark.sql.parquet.aggregatePushdown": "true",
    "spark.sql.sources.useV1SourceList": ""
}

def test_parquet_scan_without_aggregation_pushdown_not_fallback(spark_tmp_path):
    """
    No aggregation will be pushed down in this test, so we should not fallback to CPU
    """
    data_path = spark_tmp_path + "/pushdown.parquet"

    def do_parquet_scan(spark):
        spark.range(10).selectExpr("id", "id % 3 as p").write.partitionBy("p").mode("overwrite").parquet(data_path)
        df = spark.read.parquet(data_path).selectExpr("Max(p)")
        return df

    assert_gpu_and_cpu_are_equal_collect(
        do_parquet_scan,
        conf_for_parquet_aggregate_pushdown
    )


@allow_non_gpu(any = True)
def test_parquet_scan_with_aggregation_pushdown_fallback(spark_tmp_path):
    """
    The aggregation will be pushed down in this test, so we should fallback to CPU
    """
    data_path = spark_tmp_path + "/pushdown.parquet"

    def do_parquet_scan(spark):
        spark.range(10).selectExpr("id", "id % 3 as p").write.partitionBy("p").mode("overwrite").parquet(data_path)
        df = spark.read.parquet(data_path).selectExpr("count(p)")
        return df

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_parquet_scan,
        exist_classes= "BatchScanExec",
        non_exist_classes= "GpuBatchScanExec",
        conf = conf_for_parquet_aggregate_pushdown)

@allow_non_gpu(any = True)
@pytest.mark.parametrize('metadata_column', ["file_path", "file_name", "file_size", "file_modification_time"])
def test_parquet_scan_with_hidden_metadata_fallback(spark_tmp_path, metadata_column):
    data_path = spark_tmp_path + "/hidden_metadata.parquet"
    with_cpu_session(lambda spark : spark.range(10) \
                     .selectExpr("id", "id % 3 as p") \
                     .write \
                     .partitionBy("p") \
                     .mode("overwrite") \
                     .parquet(data_path))

    def do_parquet_scan(spark):
        df = spark.read.parquet(data_path).selectExpr("id", "_metadata.{}".format(metadata_column))
        return df

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_parquet_scan,
        exist_classes= "FileSourceScanExec",
        non_exist_classes= "GpuBatchScanExec")


@ignore_order
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback, ids=idfn)
@pytest.mark.skipif(is_databricks_runtime(), reason="Databricks does not support ignoreCorruptFiles")
def test_parquet_read_with_corrupt_files(spark_tmp_path, reader_confs, v1_enabled_list):
    first_data_path = spark_tmp_path + '/PARQUET_DATA/first'
    with_cpu_session(lambda spark : spark.range(1).toDF("a").write.parquet(first_data_path))
    second_data_path = spark_tmp_path + '/PARQUET_DATA/second'
    with_cpu_session(lambda spark : spark.range(1, 2).toDF("a").write.parquet(second_data_path))
    third_data_path = spark_tmp_path + '/PARQUET_DATA/third'
    with_cpu_session(lambda spark : spark.range(2, 3).toDF("a").write.json(third_data_path))

    all_confs = copy_and_update(reader_confs,
                                {'spark.sql.files.ignoreCorruptFiles': "true",
                                 'spark.sql.sources.useV1SourceList': v1_enabled_list})

    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : spark.read.parquet(first_data_path, second_data_path, third_data_path),
            conf=all_confs)

def with_id(i):
    return {'parquet.field.id': i}


def _spark_has_parquet_field_requested_more_than_once_check():
    version = spark_version_tuple()
    return ((is_spark_40x() and version >= (4, 0, 5))
            or (is_spark_41x() and version >= (4, 1, 4))
            or version >= (4, 2, 1))


# Field ID test cases were re-written from:
# https://github.com/apache/spark/blob/v3.3.0-rc3/sql/core/src/test/scala/org/apache/spark/sql/execution/datasources/parquet/ParquetFieldIdIOSuite.scala
@pytest.mark.parametrize('footer_read', ["JAVA", "NATIVE", "AUTO"], ids=idfn)
def test_parquet_read_field_id_using_correctly(spark_tmp_path, footer_read):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    write_schema = StructType([StructField("random", IntegerType(), metadata=with_id(1)),
                               StructField("name", StringType(), metadata=with_id(0))])
    write_data = [(100, 'text'), (200, 'more')]
    # write parquet with field IDs
    with_cpu_session(lambda spark: spark.createDataFrame(write_data, write_schema).repartition(1)
                     .write.mode("overwrite").parquet(data_path),
                     conf=enable_parquet_field_id_write)

    # use field IDs to specify the reading columns, then mapping the column names
    # map column `name` to `a`, map column `random` to `b`
    read_schema = StructType([
        StructField("a", StringType(), True, metadata=with_id(0)),
        StructField("b", IntegerType(), True, metadata=with_id(1)),
    ])
    conf = copy_and_update(enable_parquet_field_id_read,
                           {"spark.rapids.sql.format.parquet.reader.footer.type": footer_read})

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(read_schema).parquet(data_path),
        conf=conf)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(read_schema).parquet(data_path).where("b < 50"),
        conf=conf)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(read_schema).parquet(data_path).where("a >= 'oh'"),
        conf=conf)

    read_schema_mixed = StructType([
        StructField("name", StringType(), True),
        StructField("b", IntegerType(), True, metadata=with_id(1)),
    ])
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(read_schema_mixed).parquet(data_path),
        conf=conf)

    read_schema_mixed_half_matched = StructType([
        StructField("unmatched", StringType(), True),
        StructField("b", IntegerType(), True, metadata=with_id(1)),
    ])
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(read_schema_mixed_half_matched).parquet(data_path),
        conf=conf)

    # not specify schema
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path).where("name >= 'oh'"),
        conf=conf)

@pytest.mark.parametrize('footer_read', ["JAVA", "NATIVE", "AUTO"], ids=idfn)
def test_parquet_read_field_id_absence(spark_tmp_path, footer_read):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    write_schema = StructType([StructField("a", IntegerType(), metadata=with_id(3)),
                               StructField("randomName", StringType())])
    write_data = [(100, 'text'), (200, 'more')]
    # write parquet with field IDs
    with_cpu_session(lambda spark: spark.createDataFrame(write_data, write_schema).repartition(1)
                     .write.mode("overwrite").parquet(data_path),
                     conf=enable_parquet_field_id_write)

    conf = copy_and_update(enable_parquet_field_id_read,
                           {"spark.rapids.sql.format.parquet.reader.footer.type": footer_read})

    # 3 different cases for the 3 columns to read:
    #   - a: ID 1 is not found, but there is column with name `a`, still return null
    #   - b: ID 2 is not found, return null
    #   - c: ID 3 is found, read it
    read_schema = StructType([
        StructField("a", IntegerType(), True, metadata=with_id(1)),
        StructField("b", StringType(), True, metadata=with_id(2)),
        StructField("c", IntegerType(), True, metadata=with_id(3)),
    ])
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(read_schema).parquet(data_path),
        conf=conf)

@pytest.mark.parametrize('footer_read', ["JAVA", "NATIVE", "AUTO"], ids=idfn)
def test_parquet_read_multiple_field_id_matches(spark_tmp_path, footer_read):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    write_schema = StructType([
        StructField("a", IntegerType(), True, metadata=with_id(1)),  # duplicated field ID
        StructField("rand1", StringType(), True, metadata=with_id(2)),
        StructField("rand2", StringType(), True, metadata=with_id(1)),  # duplicated field ID
    ])
    write_data = [(100, 'text', 'txt'), (200, 'more', 'mr')]
    # write parquet with field IDs
    with_cpu_session(lambda spark: spark.createDataFrame(write_data, write_schema).repartition(1)
                     .write.mode("overwrite").parquet(data_path),
                     conf=enable_parquet_field_id_write)

    conf = copy_and_update(enable_parquet_field_id_read,
                           {"spark.rapids.sql.format.parquet.reader.footer.type": footer_read})

    read_schema = StructType([StructField("a", IntegerType(), True, metadata=with_id(1))])
    # Both CPU and GPU invokes `ParquetReadSupport.clipParquetSchema` which throws an exception
    assert_gpu_and_cpu_error(
        lambda spark: spark.read.schema(read_schema).parquet(data_path).collect(),
        conf=conf,
        error_message="Found duplicate field(s)")


@pytest.mark.skipif(
    not _spark_has_parquet_field_requested_more_than_once_check(),
    reason='SPARK-60262 requires Spark 4.0.5, 4.1.4, 4.2.1, or later')
@pytest.mark.parametrize('footer_read', ["JAVA", "NATIVE", "AUTO"], ids=idfn)
@validate_execs_in_gpu_plan('GpuFileSourceScanExec')
def test_parquet_read_field_requested_more_than_once(spark_tmp_path, footer_read):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    write_schema = StructType([
        StructField('A', IntegerType(), metadata=with_id(1)),
        StructField('B', IntegerType(), metadata=with_id(2)),
    ])
    with_cpu_session(
        lambda spark: spark.createDataFrame(
            [(1, 10), (2, 20), (3, 30)], write_schema)
            .coalesce(1).write.mode('overwrite').parquet(data_path),
        conf=enable_parquet_field_id_write)

    # The first requested field selects physical field A by ID, while the second
    # independently selects the same field by its case-insensitive name.
    read_schema = StructType([
        StructField('x', IntegerType(), metadata=with_id(1)),
        StructField('a', IntegerType()),
    ])
    conf = copy_and_update(
        original_parquet_file_reader_conf,
        enable_parquet_field_id_read,
        {
            'spark.sql.caseSensitive': False,
            'spark.sql.sources.useV1SourceList': 'parquet',
            'spark.rapids.sql.format.parquet.reader.footer.type': footer_read,
        })

    def read(spark):
        return spark.read.schema(read_schema).parquet(data_path).collect()

    error = 'PARQUET_FIELD_REQUESTED_MORE_THAN_ONCE'
    assert_spark_exception(lambda: with_cpu_session(read, conf), error)
    assert_spark_exception(lambda: with_gpu_session(read, conf), error)


@pytest.mark.parametrize('footer_read', ["JAVA", "NATIVE", "AUTO"], ids=idfn)
def test_parquet_read_without_field_id(spark_tmp_path, footer_read):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    # Parquet without field ID
    write_schema = StructType([
        StructField("a", IntegerType(), True),
        StructField("rand1", StringType(), True),
        StructField("rand2", StringType(), True),
    ])
    write_data = [(100, 'text', 'txt'), (200, 'more', 'mr')]
    # write parquet with field IDs
    with_cpu_session(lambda spark: spark.createDataFrame(write_data, write_schema).repartition(1)
                     .write.mode("overwrite").parquet(data_path),
                     conf=enable_parquet_field_id_write)

    conf = copy_and_update(enable_parquet_field_id_read,
                           {"spark.rapids.sql.format.parquet.reader.footer.type": footer_read})

    read_schema = StructType([StructField("a", IntegerType(), True, metadata=with_id(1))])

    # Spark read schema expects field Ids, but Parquet file schema doesn't contain any field Ids.
    # If `spark.sql.parquet.fieldId.read.ignoreMissing` is false(default value), throws exception
    assert_gpu_and_cpu_error(
        lambda spark: spark.read.schema(read_schema).parquet(data_path).collect(),
        conf=conf,
        error_message="Parquet file schema doesn't contain any field Ids")

    # Spark read schema expects field Ids, but Parquet file schema doesn't contain any field Ids.
    # If `spark.sql.parquet.fieldId.read.ignoreMissing` is true,
    # return a column with all values are null for the unmatched field IDs
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(read_schema).parquet(data_path),
        conf=copy_and_update(conf,
                             {"spark.sql.parquet.fieldId.read.ignoreMissing": "true"}))

#  test global config: field_id_write_enable=false, field_id_read_enable=true
#  test global config: field_id_write_enable=true,  field_id_read_enable=true
@pytest.mark.parametrize('footer_read', ["JAVA", "NATIVE", "AUTO"], ids=idfn)
def test_parquet_read_field_id_global_flags(spark_tmp_path, footer_read):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    write_schema = StructType([
        StructField("a", IntegerType(), True, metadata=with_id(1)),
        StructField("rand1", StringType(), True, metadata=with_id(2)),
        StructField("rand2", StringType(), True, metadata=with_id(3)),
    ])
    read_schema = StructType([
        StructField("some", IntegerType(), True, metadata=with_id(1)),
        StructField("other", StringType(), True, metadata=with_id(2)),
        StructField("name", StringType(), True, metadata=with_id(3)),
    ])
    write_data = [(100, "text", "txt"), (200, "more", "mr")]

    # not write field IDs into Parquet file although `write_schema` contains field IDs
    # try to read by field IDs
    with_cpu_session(lambda spark: spark.createDataFrame(write_data, write_schema).repartition(1)
                     .write.mode("overwrite").parquet(data_path),
                     conf=disable_parquet_field_id_write)

    conf = copy_and_update(enable_parquet_field_id_read,
                           {"spark.rapids.sql.format.parquet.reader.footer.type": footer_read})

    assert_gpu_and_cpu_error(
        lambda spark: spark.read.schema(read_schema).parquet(data_path).collect(),
        conf=conf,
        error_message="Parquet file schema doesn't contain any field Ids")

    # write field IDs into Parquet
    # read by field IDs
    with_cpu_session(lambda spark: spark.createDataFrame(write_data, write_schema).repartition(1)
                     .write.mode("overwrite").parquet(data_path),
                     conf=enable_parquet_field_id_write)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(read_schema).parquet(data_path),
        conf=conf)

def test_parquet_read_daytime_interval_cpu_file(spark_tmp_path):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    gen_list = [('_c1', DayTimeIntervalGen())]
    # write DayTimeInterval with CPU
    with_cpu_session(lambda spark :gen_df(spark, gen_list).coalesce(1).write.mode("overwrite").parquet(data_path))
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark: spark.read.parquet(data_path))

def test_parquet_read_daytime_interval_gpu_file(spark_tmp_path):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    gen_list = [('_c1', DayTimeIntervalGen())]
    # write DayTimeInterval with GPU
    with_gpu_session(lambda spark :gen_df(spark, gen_list).coalesce(1).write.mode("overwrite").parquet(data_path))
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark: spark.read.parquet(data_path))


def test_parquet_push_down_on_interval_type(spark_tmp_path):
    gen_list = [('_c1', DayTimeIntervalGen())]
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(lambda spark: gen_df(spark, gen_list).coalesce(1).write.parquet(data_path))
    assert_gpu_and_cpu_are_equal_sql(
        lambda spark: spark.read.parquet(data_path),
        "testData",
        "select * from testData where _c1 > interval '10 0:0:0' day to second")


def test_parquet_read_case_insensitivity(spark_tmp_path):
    gen_list = [('one', int_gen), ('tWo', byte_gen), ('THREE', boolean_gen)]
    data_path = spark_tmp_path + '/PARQUET_DATA'

    with_cpu_session(lambda spark: gen_df(spark, gen_list).write.parquet(data_path))

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path).select('one', 'two', 'three'),
        {'spark.sql.caseSensitive': 'false'}
    )


def run_test_parquet_int32_downcast(spark_tmp_path,
                                    reader_confs,
                                    v1_enabled_list,
                                    ansi_conf):
    """
    This tests whether Parquet files with columns written as INT32 can be
    read as having INT8, INT16 and DATE columns, with ANSI mode enabled/disabled.
    """
    data_path = spark_tmp_path + '/PARQUET_DATA'
    write_schema = [("d", date_gen), ('s', short_gen), ('b', byte_gen)]

    # For test setup, write with ANSI disabled.
    # Otherwise, CAST(d AS INT) will fail on Spark CPU.
    with_cpu_session(
        lambda spark: gen_df(spark, write_schema).selectExpr(
            "cast(d as Int) as d",
            "cast(s as Int) as s",
            "cast(b as Int) as b").write.parquet(data_path), conf=ansi_disabled_conf)

    read_schema = StructType([StructField("d", DateType()),
                              StructField("s", ShortType()),
                              StructField("b", ByteType())])
    conf = copy_and_update(reader_confs,
                           {'spark.sql.sources.useV1SourceList': v1_enabled_list},
                           ansi_conf)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(read_schema).parquet(data_path),
        conf=conf)


@pytest.mark.parametrize('reader_confs', reader_opt_confs)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_int32_downcast_ansi_disabled(spark_tmp_path, reader_confs, v1_enabled_list):
    """
    This tests whether Parquet files with columns written as INT32 can be
    read as having INT8, INT16 and DATE columns, with ANSI mode disabled.
    """
    run_test_parquet_int32_downcast(spark_tmp_path,
                                    reader_confs,
                                    v1_enabled_list,
                                    ansi_disabled_conf)


def test_parquet_int32_downcast_ansi_enabled(spark_tmp_path):
    """
    This is the flipside of test_parquet_int32_downcast_ansi_disabled.
    This tests whether Parquet files with columns written as INT32 can be
    read as having INT8, INT16 and DATE columns, now tested with ANSI
    enabled.
    A limited combination of test parameters is used to test ANSI enabled,
    in the interest of brevity.
    """
    run_test_parquet_int32_downcast(spark_tmp_path,
                                    reader_confs=native_parquet_file_reader_conf,
                                    v1_enabled_list="",
                                    ansi_conf=ansi_disabled_conf)


@pytest.mark.parametrize('reader_confs', reader_opt_confs)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.parametrize("types", [("byte", "short"), ("byte", "int"), ("short", "int")], ids=idfn)
def test_parquet_read_int_upcast(spark_tmp_path, reader_confs, v1_enabled_list, types):
    data_path = spark_tmp_path + "/PARQUET_DATA"
    store_type, load_type = types
    with_cpu_session(lambda spark: spark.range(10) \
                     .selectExpr(f"cast(id as {store_type})") \
                     .write.parquet(data_path))
    conf = copy_and_update(reader_confs,
                           {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(f"id {load_type}").parquet(data_path),
        conf=conf)

@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback)
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
def test_parquet_nested_column_missing(spark_tmp_path, reader_confs, v1_enabled_list):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    write_schema = [("a", string_gen), ("b", int_gen), ("c", StructGen([("ca", long_gen)]))]
    with_cpu_session(
        lambda spark: gen_df(spark, write_schema).write.parquet(data_path))

    read_schema = StructType([StructField("a", StringType()),
                              StructField("b", IntegerType()),
                              StructField("c", StructType([
                                  StructField("ca", LongType()),
                                  StructField("cb", StringType())]))])
    conf = copy_and_update(reader_confs,
                           {'spark.sql.sources.useV1SourceList': v1_enabled_list})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(read_schema).parquet(data_path),
        conf=conf)

@pytest.mark.parametrize('from_decimal_gen, to_decimal_gen', [
    # Widening precision and scale by the same amount
    (DecimalGen(5, 2), DecimalGen(7, 4)),
    (DecimalGen(5, 2), DecimalGen(10, 7)),
    (DecimalGen(5, 2), DecimalGen(20, 17)),
    (DecimalGen(10, 2), DecimalGen(12, 4)),
    (DecimalGen(10, 2), DecimalGen(20, 12)),
    (DecimalGen(20, 2), DecimalGen(22, 4)),
    # Increasing precision by larger amount than scale
    (DecimalGen(5, 2), DecimalGen(6, 3)),
    (DecimalGen(5, 2), DecimalGen(12, 5)),
    (DecimalGen(5, 2), DecimalGen(22, 10)),
    # Narrowing precision and scale
    (DecimalGen(7, 4), DecimalGen(5, 2)),
    (DecimalGen(10, 7), DecimalGen(5, 2)),
    (DecimalGen(20, 17), DecimalGen(5, 2)),
    # Narrowing precision
    (DecimalGen(20, 0), DecimalGen(10, 0)),
    # Increasing precision and decreasing scale
    (DecimalGen(5, 4), DecimalGen(7, 2)),
    (DecimalGen(10, 6), DecimalGen(12, 4)),
    (DecimalGen(20, 7), DecimalGen(22, 5)),
    # Increasing the precision and keeping the scale same (increasing the whole number part)
    (DecimalGen(10, 2), DecimalGen(22, 2)),
    # Decreasing the scale and keeping the precision same (decreasing the whole number part)
    (DecimalGen(10, 5), DecimalGen(10, 2)),
    (DecimalGen(20, 10), DecimalGen(20, 5)),
    # Increasing precision by a smaller amount than scale
    (DecimalGen(5, 2), DecimalGen(6, 4)),
    (DecimalGen(10, 4), DecimalGen(12, 7))
], ids=idfn)
def test_parquet_decimal_precision_scale_change(spark_tmp_path, from_decimal_gen, to_decimal_gen):
    """Test decimal precision and scale changes when reading Parquet files with RAPIDS acceleration."""
    data_path = f"{spark_tmp_path}/PARQUET_DECIMAL_DATA"

    # Write test data with CPU
    with_cpu_session(
        lambda spark: unary_op_df(spark, from_decimal_gen)
        .coalesce(1)
        .write.parquet(data_path)
    )

    # Create target schema for reading
    read_schema = StructType([
        StructField("a", to_decimal_gen.data_type)
    ])

    spark_conf = {}
    # The vectorized Parquet reader throws an exception in some cases where the
    # read scale differs from the write scale. We disable the vectorized reader,
    # forcing Spark to use the non-vectorized path for CPU case. This configuration
    # is ignored by the plugin.
    spark_conf['spark.sql.parquet.enableVectorizedReader'] = 'false'

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(read_schema).parquet(data_path), conf=spark_conf)

@ignore_order(local=True)
# Pair reader and API settings to cover V1/V2 without multiplying every boundary case.
@pytest.mark.parametrize('reader_confs, v1_enabled_list', [
    (original_parquet_file_reader_conf, 'parquet'),
    (multithreaded_parquet_file_reader_conf, ''),
    (coalesce_parquet_file_reader_conf, 'parquet'),
    (coalesce_parquet_file_reader_conf, '')])
@pytest.mark.parametrize('legacy_format', ['false', 'true'])
@pytest.mark.parametrize('ansi_enabled', ['false', 'true'])
@pytest.mark.parametrize('file_precision, read_precision', [(9, 7), (18, 10), (34, 20)])
def test_parquet_decimal_precision_narrowing(spark_tmp_path, reader_confs, v1_enabled_list,
        legacy_format, ansi_enabled, file_precision, read_precision):
    data_path = spark_tmp_path + '/PARQUET_DECIMAL_NARROWING'
    decimal_type = DecimalType(file_precision, 2)
    # Include both signs of the exact read bound and the first value beyond it.
    max_value = '9' * (read_precision - 2) + '.99'
    overflow = '1' + '0' * (read_precision - 2) + '.00'
    values = [Decimal(v) for v in [max_value, '-' + max_value, overflow, '-' + overflow,
        '0.00', '0.01']] + [None]
    with_cpu_session(lambda spark: gen_df(spark,
        [('id', RepeatSeqGen(list(range(len(values))), data_type=IntegerType())),
         ('d', RepeatSeqGen(values, data_type=decimal_type))], length=len(values))
        .selectExpr('id', 'd', 'named_struct("d", d) as s', 'array(d) as a', 'map(1, d) as m',
            f'cast(null as decimal({file_precision},2)) as n',
            f'map(cast(id + 1 as decimal({file_precision},2)), id) as k')
        .repartition(2).write.parquet(data_path),
        conf={'spark.sql.parquet.writeLegacyFormat': legacy_format})

    target = f'decimal({read_precision},2)'
    schema = (f'id int, d {target}, s struct<d:{target}>, a array<{target}>, '
        f'm map<int,{target}>, n {target}, k map<{target},int>')
    conf = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        'spark.sql.parquet.enableVectorizedReader': 'false',
        'spark.sql.ansi.enabled': ansi_enabled})

    # Decimal128 row conversion can hide overflow by turning it into null on the host.
    # Evaluate null checks on the GPU too, including every nested decimal leaf.
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(schema).parquet(data_path).selectExpr('*',
            'd is null as d_is_null', 's.d is null as struct_is_null',
            'a[0] is null as array_is_null', 'm[1] is null as map_is_null',
            'n is null as all_null', 'map_keys(k)[0] + 1 as key_added', 'd + 1 as added'),
        conf=conf)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(schema).parquet(data_path)
            .filter(f'd > {max_value} OR d < -{max_value}').select('id'), conf=conf)

@ignore_order(local=True)
@pytest.mark.parametrize('ansi_enabled', ['false', 'true'])
@pytest.mark.parametrize('file_scale, read_precision, read_scale', [(2, 10, 4), (3, 8, 2)])
def test_parquet_decimal_scale_change_boundaries(spark_tmp_path, ansi_enabled,
        file_scale, read_precision, read_scale):
    data_path = spark_tmp_path + '/PARQUET_DECIMAL_SCALE_BOUNDARIES'
    inputs = ['999999.99', '-999999.99', '0.00']
    if file_scale == 2:
        # Increasing scale leaves fewer digits for the whole-number part.
        inputs += ['1000000.00', '-1000000.00']
    else:
        # HALF_UP rounding carries beyond the target precision only for the .995 values.
        inputs += ['999999.994', '-999999.994', '999999.995', '-999999.995']
    values = [Decimal(value) for value in inputs] + [None]
    # Create two nonempty input partitions so the writer produces two same-schema files.
    with_cpu_session(lambda spark: gen_df(spark,
        [('d', RepeatSeqGen(values, data_type=DecimalType(9, file_scale)))],
        length=len(values), num_slices=2).write.parquet(data_path))
    conf = copy_and_update(coalesce_parquet_file_reader_conf, {
        'spark.sql.sources.useV1SourceList': '',
        'spark.sql.parquet.enableVectorizedReader': 'false',
        'spark.sql.ansi.enabled': ansi_enabled,
        'spark.sql.adaptive.enabled': 'false',
        'spark.sql.files.minPartitionNum': '1',
        'spark.sql.files.openCostInBytes': '0',
        'spark.rapids.sql.metrics.level': 'DEBUG'})

    def read(spark):
        df = spark.read.schema(f'd decimal({read_precision},{read_scale})').parquet(data_path)
        assert len(df.inputFiles()) == 2
        return df.selectExpr('d', 'd is null as is_null', 'd + 1 as added')

    def check_batches(cpu_plan, gpu_plan):
        # DBR can keep files in separate partitions despite these file settings.
        # Keep CPU/GPU result checks there; assert cross-file coalescing on Apache Spark.
        if not is_databricks_runtime():
            assert _scan_output_batches(gpu_plan) == 1

    assert_cpu_and_gpu_are_equal_collect_with_capture(read, conf=conf,
        gpu_plan_assertion=check_batches)


@ignore_order(local=True)
@pytest.mark.parametrize('v1_enabled_list', ['', 'parquet'])
@pytest.mark.parametrize('ansi_enabled', ['false', 'true'])
def test_parquet_decimal_narrowing_map_key_overflow(spark_tmp_path,
        v1_enabled_list, ansi_enabled):
    data_path = spark_tmp_path + '/PARQUET_DECIMAL_MAP_KEYS'
    values = [(Decimal(value),) for value in
        ['99999999.99', '-99999999.99', '100000000.00', '-100000000.00']]
    with_cpu_session(lambda spark: spark.createDataFrame(values, 'd decimal(18,2)')
        .selectExpr('map(d, 1) as k').coalesce(1).write.parquet(data_path))
    conf = copy_and_update(coalesce_parquet_file_reader_conf, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list,
        # The CPU vectorized reader rejects this precision change.
        'spark.sql.parquet.enableVectorizedReader': 'false',
        'spark.sql.ansi.enabled': ansi_enabled})
    # Inspect the key on the GPU, before collecting an invalid null-key map to the host.
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema('k map<decimal(10,2),int>').parquet(data_path)
            .selectExpr('map_keys(k)[0] as key', 'map_keys(k)[0] is null as key_is_null'),
        conf=conf)


@ignore_order(local=True)
def test_parquet_decimal_narrowing_mixed_file_precisions(spark_tmp_path):
    paths = [f'{spark_tmp_path}/PARQUET_DECIMAL_MIXED_{precision}' for precision in [10, 18]]
    # The COALESCING reader must split batches at this logical-schema boundary,
    # even though both files use INT64 storage. Only precision 18 needs narrowing.
    for precision, data_path in zip([10, 18], paths):
        inputs = ['99999999.99', '-99999999.99']
        if precision == 18:
            inputs += ['100000000.00', '-100000000.00']
        values = [Decimal(value) for value in inputs] + [None]
        with_cpu_session(lambda spark: gen_df(spark,
            [('d', RepeatSeqGen(values, data_type=DecimalType(precision, 2)))], length=len(values))
            .coalesce(1).write.parquet(data_path))
    conf = copy_and_update(coalesce_parquet_file_reader_conf, {
        'spark.sql.sources.useV1SourceList': '',
        'spark.sql.parquet.enableVectorizedReader': 'false',
        'spark.sql.adaptive.enabled': 'false',
        'spark.sql.files.minPartitionNum': '1',
        'spark.sql.files.openCostInBytes': '0',
        'spark.rapids.sql.metrics.level': 'DEBUG'})

    def read(spark):
        df = spark.read.schema('d decimal(10,2)').parquet(*paths)
        assert len(df.inputFiles()) == 2
        return df.selectExpr('d', 'd is null as is_null', 'd + 1 as added')

    def check_batches(cpu_plan, gpu_plan):
        # DBR can keep files in separate partitions despite these file settings.
        # Keep CPU/GPU result checks there; assert schema-dependent batching on Apache Spark.
        if not is_databricks_runtime():
            # Separate batches must result from the schema boundary, not separate partitions.
            assert gpu_plan.execute().getNumPartitions() == 1
            assert _scan_output_batches(gpu_plan) == 2

    assert_cpu_and_gpu_are_equal_collect_with_capture(read, conf=conf,
        gpu_plan_assertion=check_batches)


# These are based on tests from https://issues.apache.org/jira/browse/SPARK-40876
# Plus more
@pytest.mark.parametrize('from_gen, to_gen', [
    (byte_gen, short_gen),
    (ArrayGen(byte_gen), ArrayGen(short_gen)),
    (MapGen(ByteGen(nullable=False), byte_gen), MapGen(ShortGen(nullable=False), short_gen)),
    (byte_gen, int_gen),
    (ArrayGen(byte_gen), ArrayGen(int_gen)),
    pytest.param(byte_gen, long_gen, marks=pytest.mark.skipif(is_before_spark_400(), reason='CPU does not support this on this version')),
    pytest.param(ArrayGen(byte_gen), ArrayGen(long_gen), marks=pytest.mark.skipif(is_before_spark_400(), reason='CPU does not support this on this version')),
    pytest.param(MapGen(ByteGen(nullable=False), byte_gen), MapGen(LongGen(nullable=False), long_gen), marks=pytest.mark.skipif(is_before_spark_400(), reason='CPU does not support this on this version')),
    pytest.param(byte_gen, double_gen, marks=pytest.mark.skipif(is_before_spark_400(), reason='CPU does not support this on this version')),
    (short_gen, int_gen),
    pytest.param(short_gen, long_gen, marks=pytest.mark.skipif(is_before_spark_400(), reason='CPU does not support this on this version')),
    pytest.param(short_gen, double_gen, marks=pytest.mark.skipif(is_before_spark_400(), reason='CPU does not support this on this version')),
    # Int->Short/Byte isn't a widening conversion but Parquet stores both as INT32 so it just works.
    (IntegerGen(min_val=-128, max_val=127, special_cases=[]), byte_gen),
    (IntegerGen(min_val=-32768, max_val=32767, special_cases=[]), short_gen),
    # Verify that if the values are outside of the allowed range that we overflow in
    # the same way...
    (int_gen, byte_gen),
    (int_gen, short_gen),
    pytest.param(int_gen, long_gen, marks=pytest.mark.skipif(is_before_spark_400(), reason='CPU does not support this on this version')),
    pytest.param(ArrayGen(ArrayGen(int_gen)), ArrayGen(ArrayGen(long_gen)), marks=pytest.mark.skipif(is_before_spark_400(), reason='CPU does not support this on this version')),
    pytest.param(int_gen, double_gen, marks=pytest.mark.skipif(is_before_spark_400(), reason='CPU does not support this on this version')),
    pytest.param(int_gen, date_gen, marks=pytest.mark.skipif(is_databricks_version(12, 2), reason='older Databricks versions compute this differently from open source and newer versions')),
    pytest.param(float_gen, double_gen, marks=pytest.mark.skipif(is_before_spark_400(), reason='CPU does not support this on this version')),
    # tzinfo=None makes it timestamp_ntz
    # We don't support reading TimestampNTZ yet, but when we do add it.
    #pytest.param(DateGen(start=date(1970, 1, 1)), TimestampGen(tzinfo=None), 
    #    marks=pytest.mark.skipif(not is_spark_341_or_later(), reason='TimestampNTZType is not supported in this version of pyspark'))
], ids=idfn)
def test_parquet_supported_read_type_changes(spark_tmp_path, from_gen, to_gen):
    data_path = f"{spark_tmp_path}/PARQUET_MAKE_WIDER"

    # Write test data with CPU
    with_cpu_session(
        lambda spark: unary_op_df(spark, from_gen)
        .coalesce(1)
        .write.parquet(data_path)
    )

    # Create target schema for reading
    read_schema = StructType([
        StructField("a", to_gen.data_type)
    ])

    spark_conf = {}
    # The vectorized Parquet reader throws an exception in some cases where the
    # read scale differs from the write scale. We disable the vectorized reader,
    # forcing Spark to use the non-vectorized path for CPU case. This configuration
    # is ignored by the plugin.
    spark_conf['spark.sql.parquet.enableVectorizedReader'] = 'false'

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.schema(read_schema).parquet(data_path), conf=spark_conf)

# These are based on tests from https://issues.apache.org/jira/browse/SPARK-40876
# Plus more
@pytest.mark.parametrize('from_gen, to_gen, conf', [
    (long_gen, int_gen, {}),
    (ArrayGen(long_gen), ArrayGen(int_gen), {}),
    (double_gen, float_gen, {}),
    (float_gen, long_gen, {}),
    (long_gen, date_gen, {}),
    (int_gen, timestamp_gen, {}),
    # tzinfo=None makes it timestamp_ntz
    # We don't support reading TimestampNTZ yet, but when we do add it.
    #pytest.param(int_gen, TimestampGen(tzinfo=None), {}, 
    #    marks=pytest.mark.skipif(not is_spark_341_or_later(), reason='TimestampNTZType is not supported in this version of pyspark')),
    (DateGen(start=date(1600,1,1)), timestamp_gen, {}),
    # Start with 1970 to avoid issues with CORRECTED vs NOT when writing...
    (TimestampGen(start=datetime(1970, 1, 1, tzinfo=timezone.utc)), date_gen, {'spark.sql.parquet.outputTimestampType': 'INT96'}),
    (TimestampGen(start=datetime(1970, 1, 1, tzinfo=timezone.utc)), date_gen, {'spark.sql.parquet.outputTimestampType': 'TIMESTAMP_MICROS'}),
    (TimestampGen(start=datetime(1970, 1, 1, tzinfo=timezone.utc)), date_gen, {'spark.sql.parquet.outputTimestampType': 'TIMESTAMP_MILLIS'}),
    # tzinfo=None makes it timestamp_ntz
    pytest.param(TimestampGen(start=datetime(1970, 1, 1, tzinfo=None), tzinfo=None), date_gen, {'spark.sql.parquet.outputTimestampType': 'INT96'}, 
        marks=pytest.mark.skipif(not is_spark_341_or_later(), reason='TimestampNTZType is not supported in this version of pyspark')),
    pytest.param(TimestampGen(start=datetime(1970, 1, 1, tzinfo=None), tzinfo=None), date_gen, {'spark.sql.parquet.outputTimestampType': 'TIMESTAMP_MICROS'}, 
        marks=pytest.mark.skipif(not is_spark_341_or_later(), reason='TimestampNTZType is not supported in this version of pyspark')),
    pytest.param(TimestampGen(start=datetime(1970, 1, 1, tzinfo=None), tzinfo=None), date_gen, {'spark.sql.parquet.outputTimestampType': 'TIMESTAMP_MILLIS'}, 
        marks=pytest.mark.skipif(not is_spark_341_or_later(), reason='TimestampNTZType is not supported in this version of pyspark')),
    (StringGen("\d"), int_gen, {}),
    (ArrayGen(StringGen("\d")), ArrayGen(int_gen), {}),
    (MapGen(StringGen("\d", nullable=False), int_gen), MapGen(IntegerGen(nullable=False), int_gen), {}),
], ids=idfn)
def test_parquet_unsupported_read_type_changes(spark_tmp_path, from_gen, to_gen, conf):
    data_path = f"{spark_tmp_path}/PARQUET_MAKE_WORSE"

    # Write test data with CPU
    with_cpu_session(
        lambda spark: unary_op_df(spark, from_gen)
        .coalesce(1)
        .write.parquet(data_path),
        conf=conf
    )

    # Create target schema for reading
    read_schema = StructType([
        StructField("a", to_gen.data_type)
    ])

    # The vectorized Parquet reader throws an exception in some cases where the
    # read scale differs from the write scale. We disable the vectorized reader,
    # forcing Spark to use the non-vectorized path for CPU case. This configuration
    # is ignored by the plugin.
    spark_conf= copy_and_update(conf, {'spark.sql.parquet.enableVectorizedReader': False})

    assert_gpu_and_cpu_error(
        lambda spark: spark.read.schema(read_schema).parquet(data_path).collect(), 
        conf=spark_conf,
        error_message=re.compile(r"SchemaColumnConvertNotSupportedException|ParquetDecodingException|PARQUET_CONVERSION_FAILURE|(no valid casts are found)|(Unable to create Parquet converter for data type)|(cannot be cast to)|ClassCastException"))

@pytest.mark.skipif(is_before_spark_320() or is_spark_321cdh(), reason='Encryption is not supported before Spark 3.2.0 or Parquet < 1.12')
@pytest.mark.skipif(os.environ.get('INCLUDE_PARQUET_HADOOP_TEST_JAR', 'false') == 'false', reason='INCLUDE_PARQUET_HADOOP_TEST_JAR is disabled')
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.parametrize('reader_confs', reader_opt_confs)
def test_parquet_read_encryption(spark_tmp_path, reader_confs, v1_enabled_list):

    data_path = spark_tmp_path + '/PARQUET_DATA'
    gen_list = [('one', int_gen), ('two', byte_gen), ('THREE', boolean_gen)]

    encryption_confs = {
        'parquet.encryption.kms.client.class': 'org.apache.parquet.crypto.keytools.mocks.InMemoryKMS',
        'parquet.encryption.key.list': 'keyA:AAECAwQFBgcICQoLDA0ODw== ,  keyB:AAECAAECAAECAAECAAECAA==',
        'parquet.crypto.factory.class': 'org.apache.parquet.crypto.keytools.PropertiesDrivenCryptoFactory'
    }

    conf = copy_and_update(reader_confs, encryption_confs)

    with_cpu_session(
        lambda spark : gen_df(spark, gen_list).write.
            option("parquet.encryption.column.keys" , "keyA:one").
            option("parquet.encryption.footer.key" , "keyB").
            parquet(data_path), conf=encryption_confs)

    # test with missing encryption conf reading encrypted file
    assert_spark_exception(
        lambda: with_gpu_session(
            lambda spark: spark.read.parquet(data_path).collect()),
        error_message='Could not read footer')  # Common message fragment between all Spark versions.
                                                # Note that this isn't thrown explicitly by the plugin.

    assert_spark_exception(
        lambda: with_gpu_session(
            lambda spark: spark.read.parquet(data_path).collect(), conf=conf),
        error_message='The GPU does not support reading encrypted Parquet files')


@pytest.mark.parametrize('reader_type', ['PERFILE', 'COALESCING', 'MULTITHREADED'], ids=idfn)
@pytest.mark.parametrize('chunked', [False, True], ids=idfn)
@pytest.mark.parametrize('num_rows', [0, 4096], ids=idfn)
def test_parquet_count_empty_splits(spark_tmp_path, reader_type, chunked, num_rows):
    data_path = spark_tmp_path + '/PARQUET_DATA'
    split_size = 4096

    def setup_data(spark):
        spark.range(num_rows).selectExpr(
            'id', 'sha2(CAST(id AS STRING), 256) AS payload'
        ).coalesce(1).write.parquet(data_path)
        files = spark.read.parquet(data_path).inputFiles()
        assert len(files) == 1
        midpoints = parquet_row_group_midpoints(spark, files[0])
        if num_rows:
            assert midpoints and builtins.min(midpoints) >= split_size
        else:
            assert not midpoints

    with_cpu_session(setup_data)
    conf = {
        'spark.rapids.sql.format.parquet.reader.type': reader_type,
        'spark.rapids.sql.format.parquet.reader.footer.type': 'NATIVE',
        'spark.rapids.sql.reader.chunked': str(chunked).lower(),
        'spark.sql.files.maxPartitionBytes': str(split_size),
        'spark.sql.parquet.aggregatePushdown': 'false',
    }

    def read_count(spark):
        df = spark.read.parquet(data_path).selectExpr('count(*) AS n')
        assert df.collect() == [Row(n=num_rows)]
        return df

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        read_count,
        exist_classes=r'GpuFileGpuScan parquet .* ReadSchema: struct<>',
        conf=conf)


def test_parquet_read_count(spark_tmp_path):
    parquet_gens = [int_gen, string_gen, double_gen]
    gen_list = [('_c' + str(i), gen) for i, gen in enumerate(parquet_gens)]
    data_path = spark_tmp_path + '/PARQUET_DATA'

    with_cpu_session(lambda spark: gen_df(spark, gen_list).write.parquet(data_path))

    assert_gpu_and_cpu_row_counts_equal(lambda spark: spark.read.parquet(data_path))

    # assert the spark plan of the equivalent SQL query contains no column in read schema
    assert_cpu_and_gpu_are_equal_sql_with_capture(
        lambda spark: spark.read.parquet(data_path), "SELECT COUNT(*) FROM tab", "tab",
        exist_classes=r'GpuFileGpuScan parquet .* ReadSchema: struct<>')

@pytest.mark.parametrize('read_func', [read_parquet_df, read_parquet_sql])
@pytest.mark.parametrize('v1_enabled_list', ["", "parquet"])
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid, ids=idfn)
@pytest.mark.parametrize('col_name', ['K0', 'k0', 'K3', 'k3', 'V0', 'v0'], ids=idfn)
@ignore_order
def test_read_case_col_name(spark_tmp_path, read_func, v1_enabled_list, reader_confs, col_name):
    all_confs = copy_and_update(reader_confs, {
        'spark.sql.sources.useV1SourceList': v1_enabled_list})
    if col_name.lower().startswith('k'):
        # Only a partition column is read, and the hybrid reader does not take a read of no data
        # columns.
        all_confs = copy_and_update(all_confs, {hybrid_fail_on_fallback_key: False})
    gen_list =[('k0', LongGen(nullable=False, min_val=0, max_val=0)),
            ('k1', LongGen(nullable=False, min_val=1, max_val=1)),
            ('k2', LongGen(nullable=False, min_val=2, max_val=2)),
            ('k3', LongGen(nullable=False, min_val=3, max_val=3)),
            ('v0', LongGen()),
            ('v1', LongGen()),
            ('v2', LongGen()),
            ('v3', LongGen())]

    gen = StructGen(gen_list, nullable=False)
    data_path = spark_tmp_path + '/PAR_DATA'
    reader = read_func(data_path)
    with_cpu_session(
            lambda spark : gen_df(spark, gen).write.partitionBy('k0', 'k1', 'k2', 'k3').parquet(data_path))

    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : reader(spark).selectExpr(col_name),
            conf=all_confs)

@pytest.mark.parametrize("reader_confs", reader_opt_confs_with_hybrid_fallback, ids=idfn)
@ignore_order
def test_parquet_column_name_with_dots(spark_tmp_path, reader_confs):
    data_path = spark_tmp_path + "/PARQUET_DATA"
    reader = read_parquet_df(data_path)
    all_confs = reader_confs
    gens = [
        ("a.b", StructGen([
            ("c.d.e", StructGen([
                ("f.g", int_gen),
                ("h", string_gen)])),
            ("i.j", long_gen)])),
        ("k", boolean_gen)]
    with_cpu_session(lambda spark: gen_df(spark, gens).write.parquet(data_path))
    assert_gpu_and_cpu_are_equal_collect(lambda spark: reader(spark), conf=all_confs)
    assert_gpu_and_cpu_are_equal_collect(lambda spark: reader(spark).selectExpr("`a.b`"), conf=all_confs)
    assert_gpu_and_cpu_are_equal_collect(lambda spark: reader(spark).selectExpr("`a.b`.`c.d.e`.`f.g`"),
                                         conf=all_confs)

def test_parquet_partition_batch_row_count_only_splitting(spark_tmp_path):
    data_path = spark_tmp_path + "/PARQUET_DATA"
    def setup_table(spark):
        spark.range(1000).withColumn("p", f.lit("x")).coalesce(1)\
            .write\
            .partitionBy("p")\
            .parquet(data_path)
    with_cpu_session(lambda spark: setup_table(spark))
    assert_gpu_and_cpu_are_equal_collect(lambda spark: spark.read.parquet(data_path).select("p"),
                                         conf={"spark.rapids.sql.columnSizeBytes": "100"})


def _write_parquet_unknown_null_table(
        data_path, with_list=False, with_map=False, field_id=None):
    """Write INT32 physical + UNKNOWN/Null logical annotation (Spark void_in_parquet shape).

    PyArrow writes only to the local filesystem, while spark_tmp_path is created via
    Hadoop FileSystem.mkdirs. On Dataproc the default FS is typically GCS, so writing
    directly to data_path fails with FileNotFoundError. Write locally then copy.
    """
    if with_list:
        table = pa.table({
            'list_void': pa.array([[None, None], [None], None], type=pa.list_(pa.null())),
        })
    elif with_map:
        table = pa.table({
            'map_void': pa.array(
                [{1: None, 2: None}, {3: None}, None],
                type=pa.map_(pa.int32(), pa.null())),
        })
    elif field_id is not None:
        arrow_schema = pa.schema([
            pa.field('void_col', pa.null(), metadata={b'PARQUET:field_id': str(field_id).encode()}),
        ])
        table = pa.Table.from_arrays(
            [pa.array([None, None, None], type=pa.null())], schema=arrow_schema)
    else:
        table = pa.table({
            'id': pa.array([1, 2, 3], type=pa.int32()),
            'void_col': pa.array([None, None, None], type=pa.null()),
        })
    local_dir = tempfile.mkdtemp(prefix='parquet_unknown_')
    try:
        local_file = os.path.join(local_dir, 'part.parquet')
        pq.write_table(table, local_file)
        with_cpu_session(lambda spark: copy_from_local(spark, local_file, data_path))
    finally:
        shutil.rmtree(local_dir, ignore_errors=True)


# SPARK-56045 / SPARK-54220: Parquet UNKNOWN logical type annotation. PyArrow null columns are
# written as INT32 physical + UNKNOWN/Null logical annotation.

dbr_183_unknown_type_annotation_semantics = is_databricks_version(18, 3)
unknown_type_annotation_412_semantics = \
    is_spark_412_or_later() or dbr_183_unknown_type_annotation_semantics

@pytest.mark.skipif(is_spark_411_or_later() or dbr_183_unknown_type_annotation_semantics,
                    reason='pre-SPARK-54220 physical-type behavior')
@pytest.mark.parametrize('reader_confs', reader_opt_confs)
def test_parquet_unknown_type_annotation_pre_411_physical(spark_tmp_path, reader_confs):
    data_path = spark_tmp_path + '/PARQUET_UNKNOWN_PRE_411'
    _write_parquet_unknown_null_table(data_path)

    def read_and_check_schema(spark):
        df = spark.read.parquet(data_path)
        assert df.schema['void_col'].dataType == IntegerType(), \
            f"expected void_col=IntegerType, got {df.schema['void_col'].dataType}"
        return df

    assert_gpu_and_cpu_are_equal_collect(read_and_check_schema, conf=reader_confs)


@pytest.mark.skipif(not unknown_type_annotation_412_semantics,
                    reason='SPARK-56045 requires Spark 4.1.2+')
@pytest.mark.parametrize('reader_confs', reader_opt_confs)
def test_parquet_unknown_type_annotation_default_physical(spark_tmp_path, reader_confs):
    data_path = spark_tmp_path + '/PARQUET_UNKNOWN'
    _write_parquet_unknown_null_table(data_path)

    conf = copy_and_update(reader_confs, {
        'spark.sql.parquet.reader.respectUnknownTypeAnnotation.enabled': 'false',
    })

    def read_and_check_schema(spark):
        df = spark.read.parquet(data_path)
        assert df.schema['void_col'].dataType == IntegerType(), \
            f"expected void_col=IntegerType, got {df.schema['void_col'].dataType}"
        return df

    assert_gpu_and_cpu_are_equal_collect(read_and_check_schema, conf=conf)


@pytest.mark.skipif(
    not (is_spark_411_or_later() or dbr_183_unknown_type_annotation_semantics),
                    reason='SPARK-54220 requires Spark 4.1.1+')
@pytest.mark.parametrize('reader_confs', reader_opt_confs)
@allow_non_gpu('FileSourceScanExec', 'ColumnarToRowExec')
def test_parquet_unknown_type_annotation_respect_nulltype(spark_tmp_path, reader_confs):
    data_path = spark_tmp_path + '/PARQUET_UNKNOWN'
    _write_parquet_unknown_null_table(data_path)

    # Spark 4.1.1 always maps UNKNOWN to NullType; 4.1.2+ needs the conf enabled.
    conf = reader_confs
    if unknown_type_annotation_412_semantics:
        conf = copy_and_update(reader_confs, {
            'spark.sql.parquet.reader.respectUnknownTypeAnnotation.enabled': 'true',
        })

    def read_and_check_schema(spark):
        df = spark.read.parquet(data_path)
        assert df.schema['void_col'].dataType == NullType(), \
            f"expected void_col=NullType, got {df.schema['void_col'].dataType}"
        return df

    # GPU Parquet scan does not support NullType yet; expect CPU fallback.
    assert_gpu_fallback_collect(read_and_check_schema, 'FileSourceScanExec', conf=conf)


@pytest.mark.skipif(not unknown_type_annotation_412_semantics,
                    reason='SPARK-56045 requires Spark 4.1.2+')
@pytest.mark.parametrize('reader_confs', reader_opt_confs)
def test_parquet_unknown_type_annotation_explicit_int_schema(spark_tmp_path, reader_confs):
    """Explicit non-Null schema should strip UNKNOWN even when respect conf is true."""
    data_path = spark_tmp_path + '/PARQUET_UNKNOWN_EXPLICIT'
    _write_parquet_unknown_null_table(data_path)

    read_schema = StructType([
        StructField('id', IntegerType(), True),
        StructField('void_col', IntegerType(), True),
    ])
    conf = copy_and_update(reader_confs, {
        'spark.sql.parquet.reader.respectUnknownTypeAnnotation.enabled': 'true',
    })

    def read_and_check_schema(spark):
        df = spark.read.schema(read_schema).parquet(data_path)
        assert df.schema['void_col'].dataType == IntegerType(), \
            f"expected void_col=IntegerType, got {df.schema['void_col'].dataType}"
        return df

    assert_gpu_and_cpu_are_equal_collect(read_and_check_schema, conf=conf)


@pytest.mark.skipif(not unknown_type_annotation_412_semantics,
                    reason='SPARK-56045 requires Spark 4.1.2+')
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback)
def test_parquet_unknown_type_annotation_preserves_field_id(spark_tmp_path, reader_confs):
    data_path = spark_tmp_path + '/PARQUET_UNKNOWN_FIELD_ID'
    _write_parquet_unknown_null_table(data_path, field_id=7)

    read_schema = StructType([
        StructField('renamed_void', IntegerType(), True, metadata=with_id(7)),
    ])
    conf = copy_and_update(
        reader_confs,
        enable_parquet_field_id_read,
        {'spark.sql.parquet.reader.respectUnknownTypeAnnotation.enabled': 'false'})

    def read_and_check_schema(spark):
        df = spark.read.schema(read_schema).parquet(data_path)
        assert df.schema['renamed_void'].dataType == IntegerType(), \
            f"expected renamed_void=IntegerType, got {df.schema['renamed_void'].dataType}"
        return df

    assert_gpu_and_cpu_are_equal_collect(read_and_check_schema, conf=conf)


@pytest.mark.skipif(not unknown_type_annotation_412_semantics,
                    reason='SPARK-56045 requires Spark 4.1.2+')
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback)
def test_parquet_unknown_type_annotation_list_physical(spark_tmp_path, reader_confs):
    """Primitive-element lists bypass structural clipping; UNKNOWN must still be stripped."""
    data_path = spark_tmp_path + '/PARQUET_UNKNOWN_LIST'
    _write_parquet_unknown_null_table(data_path, with_list=True)

    conf = copy_and_update(reader_confs, {
        'spark.sql.parquet.reader.respectUnknownTypeAnnotation.enabled': 'false',
    })

    def read_and_check_schema(spark):
        df = spark.read.parquet(data_path)
        assert df.schema['list_void'].dataType == ArrayType(IntegerType()), \
            f"expected ArrayType(IntegerType), got {df.schema['list_void'].dataType}"
        return df

    assert_gpu_and_cpu_are_equal_collect(read_and_check_schema, conf=conf)


@pytest.mark.skipif(not unknown_type_annotation_412_semantics,
                    reason='SPARK-56045 requires Spark 4.1.2+')
@pytest.mark.parametrize('reader_confs', reader_opt_confs_with_hybrid_fallback)
def test_parquet_unknown_type_annotation_map_physical(spark_tmp_path, reader_confs):
    """Primitive-value maps bypass structural clipping; UNKNOWN must still be stripped."""
    data_path = spark_tmp_path + '/PARQUET_UNKNOWN_MAP'
    _write_parquet_unknown_null_table(data_path, with_map=True)

    conf = copy_and_update(reader_confs, {
        'spark.sql.parquet.reader.respectUnknownTypeAnnotation.enabled': 'false',
    })

    def read_and_check_schema(spark):
        df = spark.read.parquet(data_path)
        assert df.schema['map_void'].dataType == MapType(IntegerType(), IntegerType()), \
            f"expected MapType(IntegerType, IntegerType), got {df.schema['map_void'].dataType}"
        return df

    assert_gpu_and_cpu_are_equal_collect(read_and_check_schema, conf=conf)
