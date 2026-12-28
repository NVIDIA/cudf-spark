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
from _pytest.mark.structures import ParameterSet
from pyspark.sql.functions import array_contains, broadcast, col, lit
from pyspark.sql.types import *
from asserts import (assert_gpu_and_cpu_are_equal_collect, assert_gpu_and_cpu_row_counts_equal,
                     assert_gpu_fallback_collect, assert_cpu_and_gpu_are_equal_collect_with_capture,
                     assert_cpu_and_gpu_are_equal_sql_with_capture, assert_gpu_and_cpu_are_equal_sql,
                     assert_gpu_and_cpu_error, collect_plan_nodes)
from conftest import is_dataproc_runtime, is_dataproc_serverless_runtime, is_emr_runtime
from data_gen import *
from marks import (allow_non_gpu, disable_ansi_mode, ignore_order, incompat, shuffle_test,
                   validate_execs_in_gpu_plan)
from spark_session import (_get_plugin_conf, with_cpu_session, is_databricks_runtime, is_spark_400_or_later,
                           is_before_spark_340, is_spark_411_or_later, is_spark_420_or_later,
                           is_spark_421_or_later, spark_version)
from src.main.python.spark_session import with_gpu_session
from spark_init_internal import get_spark_i_know_what_i_am_doing

# mark this test as ci_1 for mvn verify sanity check in pre-merge CI
pytestmark = [pytest.mark.nightly_resource_consuming_test, pytest.mark.premerge_ci_1]

all_non_sized_join_types = ['LeftSemi', 'LeftAnti', 'Cross']
all_symmetric_sized_join_types = ['Inner', 'FullOuter']
all_asymmetric_sized_join_types = ['LeftOuter', 'RightOuter']
all_sized_join_types = all_symmetric_sized_join_types + all_asymmetric_sized_join_types
all_join_types = all_non_sized_join_types + all_sized_join_types

all_gen = [StringGen(), ByteGen(), ShortGen(), IntegerGen(), LongGen(),
           BooleanGen(), DateGen(), TimestampGen(), null_gen,
           pytest.param(FloatGen(), marks=[incompat]),
           pytest.param(DoubleGen(), marks=[incompat])] + orderable_decimal_gens

all_gen_no_nulls = [StringGen(nullable=False), ByteGen(nullable=False),
        ShortGen(nullable=False), IntegerGen(nullable=False), LongGen(nullable=False),
        BooleanGen(nullable=False), DateGen(nullable=False), TimestampGen(nullable=False),
        pytest.param(FloatGen(nullable=False), marks=[incompat]),
        pytest.param(DoubleGen(nullable=False), marks=[incompat])]

basic_struct_gen = StructGen([
    ['child' + str(ind), sub_gen]
    for ind, sub_gen in enumerate([StringGen(), ByteGen(), ShortGen(), IntegerGen(), LongGen(),
                                   BooleanGen(), DateGen(), TimestampGen(), null_gen, decimal_gen_64bit])],
    nullable=True)

basic_struct_gen_with_no_null_child = StructGen([
    ['child' + str(ind), sub_gen]
    for ind, sub_gen in enumerate([StringGen(nullable=False), ByteGen(nullable=False),
                                   ShortGen(nullable=False), IntegerGen(nullable=False), LongGen(nullable=False),
                                   BooleanGen(nullable=False), DateGen(nullable=False), TimestampGen(nullable=False)])],
    nullable=True)

basic_struct_gen_with_floats = StructGen([['child0', FloatGen()], ['child1', DoubleGen()]], nullable=False)

nested_2d_struct_gens = StructGen([['child0', basic_struct_gen]], nullable=False)
nested_3d_struct_gens = StructGen([['child0', nested_2d_struct_gens]], nullable=False)
struct_gens = [basic_struct_gen, basic_struct_gen_with_no_null_child, nested_2d_struct_gens, nested_3d_struct_gens]

basic_nested_gens = single_level_array_gens + map_string_string_gen + [all_basic_struct_gen, binary_gen]

# data types supported by AST expressions in joins
join_ast_gen = [
    boolean_gen, byte_gen, short_gen, int_gen, long_gen, date_gen, timestamp_gen, string_gen
]

# data types not supported by AST expressions in joins
join_no_ast_gen = [
    pytest.param(FloatGen(), marks=[incompat]), pytest.param(DoubleGen(), marks=[incompat]),
    null_gen, decimal_gen_64bit
]

# Types to use when running joins on small batches. Small batch joins can take a long time
# to run and are mostly redundant with the normal batch size test, so we only run these on a
# set of representative types rather than all types.

join_small_batch_gens = [ StringGen(), IntegerGen(), orderable_decimal_gen_128bit ]
cartesian_join_small_batch_gens = join_small_batch_gens + [basic_struct_gen, ArrayGen(string_gen)]

_sortmerge_join_conf = {'spark.sql.autoBroadcastJoinThreshold': '-1',
                        'spark.sql.join.preferSortMergeJoin': 'True',
                        'spark.sql.shuffle.partitions': '2',
                        }

# For spark to insert a shuffled hash join it has to be enabled with
# "spark.sql.join.preferSortMergeJoin" = "false" and both sides have to
# be larger than a broadcast hash join would want
# "spark.sql.autoBroadcastJoinThreshold", but one side has to be smaller
# than the number of splits * broadcast threshold and also be at least
# 3 times smaller than the other side.  So it is not likely to happen
# unless we can give it some help.
_hash_join_conf = {'spark.sql.autoBroadcastJoinThreshold': '160',
                   'spark.sql.join.preferSortMergeJoin': 'false',
                   'spark.sql.shuffle.partitions': '2',
                  }

def create_df(spark, data_gen, left_length, right_length, num_slices=None):
    left = binary_op_df(spark, data_gen, length=left_length, num_slices=num_slices)
    right = binary_op_df(spark, data_gen, length=right_length, num_slices=num_slices).withColumnRenamed("a", "r_a")\
            .withColumnRenamed("b", "r_b")
    return left, right

# create a dataframe with 2 columns where one is a nested type to be passed
# along but not used as key and the other can be used as join key
def create_ridealong_df(spark, key_data_gen, data_gen, left_length, right_length):
    left = two_col_df(spark, key_data_gen, data_gen, length=left_length).withColumnRenamed("a", "key")
    right = two_col_df(spark, key_data_gen, data_gen, length=right_length).withColumnRenamed("a", "r_key")\
            .withColumnRenamed("b", "r_b")
    return left, right

# Takes a sequence of list-of-generator and batch size string pairs and returns the
# test parameters, using the batch size setting for each corresponding data generator.
def join_batch_size_test_params(*args):
    params = []
    for (data_gens, batch_size) in args:
        for obj in data_gens:
            if isinstance(obj, ParameterSet):
                params += [ pytest.param(v, batch_size, marks=obj.marks) for v in obj.values ]
            else:
                params += [ pytest.param(obj, batch_size) ]
    return params

@ignore_order(local=True)
@pytest.mark.parametrize('join_type', ['Left', 'Inner', 'LeftSemi', 'LeftAnti'], ids=idfn)
@pytest.mark.parametrize("aqe_enabled", ["true", "false"], ids=idfn)
# https://github.com/NVIDIA/spark-rapids/issues/11100
@allow_non_gpu('EmptyRelationExec')
def test_right_broadcast_nested_loop_join_without_condition_empty(join_type, aqe_enabled):
    def do_join(spark):
        left, right = create_df(spark, long_gen, 50, 0)
        return left.join(broadcast(right), how=join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        "spark.sql.adaptive.enabled": aqe_enabled,
    })

@ignore_order(local=True)
@pytest.mark.parametrize('join_type', ['Left', 'Inner', 'LeftSemi', 'LeftAnti'], ids=idfn)
@pytest.mark.parametrize("aqe_enabled", ["true", "false"], ids=idfn)
# https://github.com/NVIDIA/spark-rapids/issues/11100
@allow_non_gpu('EmptyRelationExec')
def test_left_broadcast_nested_loop_join_without_condition_empty(join_type, aqe_enabled):
    def do_join(spark):
        left, right = create_df(spark, long_gen, 0, 50)
        return left.join(broadcast(right), how=join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        "spark.sql.adaptive.enabled": aqe_enabled,
    })

@ignore_order(local=True)
@pytest.mark.parametrize('join_type', ['Left', 'Inner', 'LeftSemi', 'LeftAnti'], ids=idfn)
@pytest.mark.parametrize("aqe_enabled", ["true", "false"], ids=idfn)
# https://github.com/NVIDIA/spark-rapids/issues/11100
@allow_non_gpu('EmptyRelationExec')
def test_broadcast_nested_loop_join_without_condition_empty(join_type, aqe_enabled):
    def do_join(spark):
        left, right = create_df(spark, long_gen, 0, 0)
        return left.join(broadcast(right), how=join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        "spark.sql.adaptive.enabled": aqe_enabled,
    })

@ignore_order(local=True)
@pytest.mark.parametrize('join_type', ['Left', 'Inner', 'LeftSemi', 'LeftAnti'], ids=idfn)
# https://github.com/NVIDIA/spark-rapids/issues/11100
@allow_non_gpu('EmptyRelationExec')
def test_right_broadcast_nested_loop_join_without_condition_empty_small_batch(join_type):
    def do_join(spark):
        left, right = create_df(spark, long_gen, 50, 0)
        return left.join(broadcast(right), how=join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        'spark.sql.adaptive.enabled': 'true',
    })

@ignore_order(local=True)
@pytest.mark.parametrize('join_type', ['Left', 'Right', 'Inner', 'LeftSemi', 'LeftAnti'], ids=idfn)
# https://github.com/NVIDIA/spark-rapids/issues/11100
@allow_non_gpu('EmptyRelationExec')
def test_empty_broadcast_hash_join(join_type):
    def do_join(spark):
        left, right = create_df(spark, long_gen, 50, 0)
        return left.join(right.hint("broadcast"), left.a == right.r_a, join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        'spark.sql.adaptive.enabled': 'true',
    })

@pytest.mark.parametrize('join_type', ['Left', 'Inner', 'LeftSemi', 'LeftAnti'], ids=idfn)
# https://github.com/NVIDIA/spark-rapids/issues/11100
@allow_non_gpu('EmptyRelationExec')
def test_broadcast_hash_join_constant_keys(join_type):
    def do_join(spark):
        left = spark.range(10).withColumn("s", lit(1))
        right = spark.range(10000).withColumn("r_s", lit(1))
        return left.join(right.hint("broadcast"), left.s == right.r_s, join_type)
    assert_gpu_and_cpu_row_counts_equal(do_join, conf={
        'spark.sql.adaptive.enabled': 'true',
    })


# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen,batch_size', join_batch_size_test_params(
    (all_gen, '1g'),
    (join_small_batch_gens, '1000')), ids=idfn)
@pytest.mark.parametrize('join_type', all_join_types, ids=idfn)
def test_sortmerge_join(data_gen, join_type, batch_size):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 500)
        return left.join(right, left.a == right.r_a, join_type)
    conf = copy_and_update(_sortmerge_join_conf, {
        'spark.rapids.sql.batchSizeBytes': batch_size,
        'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
    })
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=conf)

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', basic_nested_gens + [decimal_gen_128bit], ids=idfn)
@pytest.mark.parametrize('join_type', all_join_types, ids=idfn)
def test_sortmerge_join_ridealong(data_gen, join_type):
    def do_join(spark):
        left, right = create_ridealong_df(spark, short_gen, data_gen, 500, 500)
        return left.join(right, left.key == right.r_key, join_type)
    conf = copy_and_update(_sortmerge_join_conf, {
        'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
    })
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=conf)

# For floating point values the normalization is done using a higher order function. We could probably work around this
# for now it falls back to the CPU
@allow_non_gpu('SortMergeJoinExec', 'SortExec', 'ArrayTransform', 'LambdaFunction',
        'NamedLambdaVariable', 'NormalizeNaNAndZero', 'ShuffleExchangeExec', 'HashPartitioning',
        *non_utc_allow)
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', single_level_array_gens + [binary_gen], ids=idfn)
@pytest.mark.parametrize('join_type', all_join_types, ids=idfn)
def test_sortmerge_join_wrong_key_fallback(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 500)
        return left.join(right, left.a == right.r_a, join_type)
    conf = copy_and_update(_sortmerge_join_conf, {
        'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
    })
    assert_gpu_fallback_collect(do_join, 'SortMergeJoinExec', conf=conf)

# For spark to insert a shuffled hash join it has to be enabled with
# "spark.sql.join.preferSortMergeJoin" = "false" and both sides have to
# be larger than a broadcast hash join would want
# "spark.sql.autoBroadcastJoinThreshold", but one side has to be smaller
# than the number of splits * broadcast threshold and also be at least
# 3 times smaller than the other side.  So it is not likely to happen
# unless we can give it some help. Parameters are setup to try to make
# this happen, if test fails something might have changed related to that.
def hash_join_ridealong(data_gen, join_type, confs):
    def do_join(spark):
        left, right = create_ridealong_df(spark, short_gen, data_gen, 50, 500)
        return left.join(right, left.key == right.r_key, join_type)
    _all_conf = copy_and_update(_hash_join_conf, confs)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=_all_conf)

@validate_execs_in_gpu_plan('GpuShuffledHashJoinExec')
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', basic_nested_gens + [decimal_gen_128bit], ids=idfn)
@pytest.mark.parametrize('join_type', all_non_sized_join_types, ids=idfn)
@pytest.mark.parametrize('sub_part_enabled', ['false', 'true'], ids=['SubPartition_OFF', 'SubPartition_ON'])
@allow_non_gpu(*non_utc_allow)
def test_hash_join_ridealong_non_sized(data_gen, join_type, sub_part_enabled):
    confs = {
        "spark.rapids.sql.test.subPartitioning.enabled": sub_part_enabled,
        'spark.sql.adaptive.enabled': 'false' # Disable AQE as it can change the query plan
    }
    hash_join_ridealong(data_gen, join_type, confs)

@validate_execs_in_gpu_plan('GpuShuffledSymmetricHashJoinExec')
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', basic_nested_gens + [decimal_gen_128bit], ids=idfn)
@pytest.mark.parametrize('join_type', all_symmetric_sized_join_types, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_join_ridealong_symmetric(data_gen, join_type):
    confs = {
        "spark.rapids.sql.join.useShuffledSymmetricHashJoin": "true",
        'spark.sql.adaptive.enabled': 'false' # Disable AQE as it can change the query plan
    }
    hash_join_ridealong(data_gen, join_type, confs)

@validate_execs_in_gpu_plan('GpuShuffledAsymmetricHashJoinExec')
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', basic_nested_gens + [decimal_gen_128bit], ids=idfn)
@pytest.mark.parametrize('join_type', all_asymmetric_sized_join_types, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_join_ridealong_asymmetric(data_gen, join_type):
    confs = {
        "spark.rapids.sql.join.useShuffledAsymmetricHashJoin": "true",
        'spark.sql.adaptive.enabled': 'false' # Disable AQE as it can change the query plan
    }
    hash_join_ridealong(data_gen, join_type, confs)


# test join side is build side for left/right join
# using SHUFFLE_HASH hint to specify the build side
def hash_join_side_is_build_side(data_gen, join_type, confs):
    def do_join(spark):
        left, right = create_ridealong_df(spark, short_gen, data_gen, 50, 500)
        if (join_type == "LeftOuter"):
            return left.hint("SHUFFLE_HASH").join(right, left.key == right.r_key, join_type)
        elif (join_type == "RightOuter"):
            return left.join(right.hint("SHUFFLE_HASH"), left.key == right.r_key, join_type)
        else:
            raise RuntimeError("Only supports left join and right join")

    _all_conf = copy_and_update(_hash_join_conf, confs)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=_all_conf)


# test left outer join with left side is build side
# test right outer join with right side is build side
@validate_execs_in_gpu_plan('GpuShuffledAsymmetricHashJoinExec')
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', basic_nested_gens + [decimal_gen_128bit], ids=idfn)
@pytest.mark.parametrize('join_type', all_asymmetric_sized_join_types, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_join_side_is_build_side_asymmetric(data_gen, join_type):
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    confs = {
        "spark.rapids.sql.join.useShuffledAsymmetricHashJoin": "true",
        'spark.sql.adaptive.enabled': 'false'
    }
    hash_join_side_is_build_side(data_gen, join_type, confs)

@ignore_order(local=True)
@pytest.mark.parametrize('join_type', all_asymmetric_sized_join_types, ids=idfn)
def test_hash_join_side_is_build_side_basic(join_type):
    def _do_join(spark):
        left = [
            (1, ("Alice",)),
            (2, ("Bob",)),
            (3, None),
            (4, (None,)),
        ]
        right = [
            (11, ("Alice",)),
            (33, None),
            (333, None),
            (44, (None,)),
        ]
        schema = StructType([
            StructField("id", IntegerType()),
            StructField("name", StructType([
                StructField("value", StringType())]))])
        left = spark.createDataFrame(left, schema)
        right = spark.createDataFrame(right, schema)
        if (join_type == "LeftOuter"):
            return left.hint("SHUFFLE_HASH").join(right, "name", join_type).select(left.id, left.name, right.id, right.name)
        elif (join_type == "RightOuter"):
            return left.join(right.hint("SHUFFLE_HASH"), "name", join_type).select(left.id, left.name, right.id, right.name)
        else:
            raise RuntimeError("Only supports left join and right join")
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    assert_gpu_and_cpu_are_equal_collect(_do_join, conf={'spark.sql.adaptive.enabled': 'false'})

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
# Not all join types can be translated to a broadcast join, but this tests them to be sure we
# can handle what spark is doing
@pytest.mark.parametrize('join_type', all_join_types, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_broadcast_join_right_table(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 250)
        return left.join(broadcast(right), left.a == right.r_a, join_type)
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    conf = {'spark.sql.adaptive.enabled': 'false'}
    assert_gpu_and_cpu_are_equal_collect(do_join, conf = conf)


@ignore_order(local=True)
@validate_execs_in_gpu_plan('GpuBroadcastHashJoinExec')
@pytest.mark.parametrize('join_type', ['Inner', 'LeftSemi', 'LeftAnti'], ids=idfn)
def test_broadcast_hash_join_reuses_build_across_stream_partitions(join_type):
    def do_join(spark):
        # Stream keys 128-159 have no build-side match, so anti joins produce rows.
        stream = spark.range(0, 4096, 1, 8).select(
            (col('id') % 160).alias('key'), col('id').alias('stream_value'))
        build = spark.range(0, 256, 1, 1).select(
            (col('id') % 128).alias('key'), col('id').alias('build_value'))
        return stream.join(broadcast(build), 'key', join_type)

    conf = {
        'spark.sql.adaptive.enabled': 'false',
        'spark.rapids.sql.join.buildSide': 'FIXED',
        'spark.rapids.sql.join.hashTable.reuse': 'true',
    }
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=conf)


@ignore_order(local=True)
@pytest.mark.parametrize('rows', ['(1)', '(1), (null)', '()'], ids=['no_nulls', 'has_nulls', 'empty'])
def test_broadcast_join_null_aware_anti(rows):
    sub_condition = ''
    if rows == '()':
        # 'VALUES()' is not supported by SQL, so leverage 'WHERE false' to produce
        # an empty right table.
        sub_condition = ' WHERE false'
        rows = '(1)'
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    conf = {'spark.sql.adaptive.enabled': 'false',
            'spark.sql.optimizeNullAwareAntiJoin': 'true'}
    assert_cpu_and_gpu_are_equal_sql_with_capture(
        lambda spark: two_col_df(spark, string_gen, int_gen, length=100),
        sql="SELECT * FROM null_aware_anti_table WHERE b NOT IN ("
            f"SELECT b FROM VALUES {rows} AS sub_right(b){sub_condition})",
        table_name='null_aware_anti_table',
        exist_classes='GpuBroadcastHashJoinExec',
        conf=conf)


# Spark 4.2.1 normalizes floating-point NAAJ keys, so -0.0 matches 0.0. This change is part of
# the SPARK-36082 follow-up (apache/spark#58631) and has no dedicated JIRA.
@pytest.mark.skipif(not is_spark_421_or_later(),
                    reason='Spark normalizes floating-point NAAJ keys since 4.2.1')
@ignore_order(local=True)
@pytest.mark.parametrize('data_type', ['DOUBLE', 'FLOAT'])
def test_broadcast_join_null_aware_anti_floating_point_keys(data_type):
    conf = {'spark.sql.adaptive.enabled': 'false',
            'spark.sql.optimizeNullAwareAntiJoin': 'true'}
    assert_cpu_and_gpu_are_equal_sql_with_capture(
        lambda spark: spark.range(4).selectExpr(
            f"CAST(CASE id WHEN 0 THEN '-0.0' WHEN 1 THEN '2.0' WHEN 2 THEN 'NaN' END "
            f"AS {data_type}) AS key"),
        sql="SELECT * FROM naaj_float_left WHERE key NOT IN ("
            f"SELECT CAST(v AS {data_type}) FROM VALUES ('0.0'), ('1.0'), ('NaN') AS sub_right(v))",
        table_name='naaj_float_left',
        exist_classes='GpuBroadcastHashJoinExec',
        conf=conf)


@pytest.mark.skipif(not is_spark_420_or_later(),
                    reason='Spark only falls back from the NAAJ broadcast hash join since 4.2.0')
@allow_non_gpu('BroadcastExchangeExec', 'BroadcastNestedLoopJoinExec',
               'EqualTo', 'IsNull', 'Or')
@ignore_order(local=True)
def test_broadcast_join_null_aware_anti_build_left_fallback():
    def do_join(spark):
        spark.range(101, 102).selectExpr('id AS key') \
            .createOrReplaceTempView('naaj_small_left')
        # Keep the key nullable so Spark plans a null-aware anti join, but use a condition that
        # does not produce a null so the result also verifies an unmatched row is preserved.
        spark.range(100).selectExpr(
            'IF(id = 200, CAST(NULL AS BIGINT), id) AS key') \
            .createOrReplaceTempView('naaj_large_right')
        return spark.sql(
            'SELECT * FROM naaj_small_left '
            'WHERE key NOT IN (SELECT key FROM naaj_large_right)')

    def assert_build_left_fallback(cpu_plan, gpu_plan):
        for plan_name, plan in [('CPU', cpu_plan), ('GPU', gpu_plan)]:
            joins = [
                node for node in collect_plan_nodes(plan)
                if node.getClass().getSimpleName() == 'BroadcastNestedLoopJoinExec'
            ]
            assert len(joins) == 1, \
                f'Expected one {plan_name} BroadcastNestedLoopJoinExec, found {len(joins)}:\n{plan}'
            join = joins[0]
            assert join.buildSide().toString() == 'BuildLeft', \
                f'Expected {plan_name} NAAJ fallback to build left:\n{plan}'
            assert join.joinType().toString() == 'LeftAnti', \
                f'Expected {plan_name} NAAJ fallback to be LeftAnti:\n{plan}'

    # Spark estimates the two inputs at 8 and 800 bytes. Keeping only the left side below these
    # thresholds produces the BuildLeft nested-loop fallback. Spark 4.2.0 applies the general
    # broadcast threshold to NAAJ; 4.2.1+ falls back only when the right side exceeds both the
    # dedicated NAAJ threshold and the general broadcast threshold.
    conf = {
        'spark.sql.adaptive.enabled': 'false',
        'spark.sql.autoBroadcastJoinThreshold': '100',
        'spark.sql.optimizeNullAwareAntiJoin': 'true',
        'spark.sql.optimizeNullAwareAntiJoin.broadcastThreshold': '100',
    }
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_join,
        exist_classes='BroadcastNestedLoopJoinExec',
        non_exist_classes='GpuBroadcastNestedLoopJoinExec',
        conf=conf,
        require_non_empty=True,
        gpu_plan_assertion=assert_build_left_fallback)


@ignore_order(local=True)
def test_broadcast_nested_loop_join_degen_left_outer_build_no_columns():
    def gen_df_func(spark):
        spark.sql("create or replace temp view right_tbl(r1) as values (22),(33);")
        return unary_op_df(spark, int_gen, length=300)

    # The sql is from https://github.com/NVIDIA/spark-rapids/issues/13731.
    # The degenerate left-outer join (no columns in the build side) only appears
    # from Spark 4.0.0, but ok to test against all the Spark versions.
    assert_gpu_and_cpu_are_equal_sql(gen_df_func,
        sql="SELECT * FROM left_tbl WHERE EXISTS "
            "(SELECT COUNT(*) FROM right_tbl WHERE left_tbl.a = 1);",
        table_name='left_tbl',
                                     # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
                                     conf={'spark.sql.adaptive.enabled': 'false'})

@ignore_order(local=True)
@pytest.mark.skipif(is_databricks_runtime(),
                    reason="GPU does not support InSubqueryExec on Databricks")
@pytest.mark.parametrize('a_val', ['1', '10'], ids=idfn)  # 1: in t1, 10: not in t1
def test_broadcast_nested_loop_join_degen_left_outer_stream_no_columns(a_val):
    def degen_join_func(spark):
        # This repro case is from https://github.com/NVIDIA/spark-rapids/issues/13708.
        # And here does some change to cover more cases.
        spark.sql(f"create or replace temp view t0 as select {a_val} as a;")
        spark.sql("create or replace temp view t1(b) as values (1),(2);")
        spark.sql("create or replace temp view t2(c) as values (22),(33),(44);")
        return spark.sql("select a, cast(c as string) from t0 left join t2 on (a in (select b from t1));")

    assert_gpu_and_cpu_are_equal_collect(degen_join_func)

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', basic_nested_gens + [decimal_gen_128bit], ids=idfn)
# Not all join types can be translated to a broadcast join, but this tests them to be sure we
# can handle what spark is doing
@pytest.mark.parametrize('join_type', all_join_types, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_broadcast_join_right_table_ridealong(data_gen, join_type):
    def do_join(spark):
        left, right = create_ridealong_df(spark, short_gen, data_gen, 500, 500)
        return left.join(broadcast(right), left.key == right.r_key, join_type)

    assert_gpu_and_cpu_are_equal_collect(do_join)

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
# Not all join types can be translated to a broadcast join, but this tests them to be sure we
# can handle what spark is doing
@pytest.mark.parametrize('join_type', all_join_types, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_broadcast_join_right_table_with_job_group(data_gen, join_type):
    with_cpu_session(lambda spark : spark.sparkContext.setJobGroup("testjob1", "test", False))
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 250)
        return left.join(broadcast(right), left.a == right.r_a, join_type)

    conf = {'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
            }
    assert_gpu_and_cpu_are_equal_collect(do_join, conf = conf)

# because this infers the schema for CSV we need to allow some ops to be on the CPU
@allow_non_gpu("CollectLimitExec", "FileSourceScanExec", "DeserializeToObjectExec")
def test_empty_cross_side_with_limit(std_input_path):
    def do_join(spark):
        t0 = spark.read.csv(std_input_path + '/t0.csv', header=True, inferSchema=True)
        t1 = spark.read.csv(std_input_path + '/t1.csv', header=True, inferSchema=True)
        return t0.crossJoin(t1).limit(21)
    assert_gpu_and_cpu_are_equal_collect(
        do_join,
        # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
        conf={'spark.sql.adaptive.enabled': 'false'})

@allow_non_gpu('CollectLimitExec')
def test_empty_right_outer_side_with_limit(std_input_path):
    built_csv_path = std_input_path + '/t1.csv'
    stream_csv_path = std_input_path + '/t0.csv'

    def create_views(spark):
        spark.read.csv(built_csv_path, header=True, inferSchema=True).createOrReplaceTempView("built_table")
        spark.read.csv(stream_csv_path, header=True, inferSchema=True).createOrReplaceTempView("stream_table")

    # create views first on CPU
    with_cpu_session(lambda spark: create_views(spark))

    # limit to 10 rows to produce `LocalLimitExec` node
    def do_join(spark):
        return spark.sql("""
            SELECT '1', CAST(CAST(stream_table.c0 AS int) as string)
            FROM built_table
            RIGHT OUTER JOIN stream_table
            ON TRUE limit 10
        """)
    assert_gpu_and_cpu_are_equal_collect(do_join)

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.order(1) # at the head of xdist worker queue if pytest-order is installed
@pytest.mark.parametrize('data_gen,batch_size', join_batch_size_test_params(
    (all_gen + basic_nested_gens, '1g'),
    (join_small_batch_gens + [basic_struct_gen, ArrayGen(string_gen)], '100')), ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_cartesian_join(data_gen, batch_size):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        return left.crossJoin(right)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        'spark.rapids.sql.batchSizeBytes': batch_size,
    })

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.order(1) # at the head of xdist worker queue if pytest-order is installed
@pytest.mark.parametrize('batch_size', ['100', '1g'], ids=idfn) # set the batch size so we can test multiple stream batches
def test_cartesian_join_special_case_count(batch_size):
    def do_join(spark):
        left, right = create_df(spark, int_gen, 50, 25)
        return left.crossJoin(right).selectExpr('COUNT(*)')
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_join,
        exist_classes='GpuCartesianProductExec',
        conf={'spark.rapids.sql.batchSizeBytes': batch_size})

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.order(1) # at the head of xdist worker queue if pytest-order is installed
@pytest.mark.parametrize('batch_size', ['1000', '1g'], ids=idfn) # set the batch size so we can test multiple stream batches
def test_cartesian_join_special_case_group_by_count(batch_size):
    def do_join(spark):
        left, right = create_df(spark, int_gen, 50, 25)
        return left.crossJoin(right).groupBy('a').count()
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_join,
        exist_classes='GpuCartesianProductExec',
        conf={'spark.rapids.sql.batchSizeBytes': batch_size})

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.order(1) # at the head of xdist worker queue if pytest-order is installed
@pytest.mark.parametrize('data_gen,batch_size', join_batch_size_test_params(
    (all_gen, '1g'),
    (join_small_batch_gens, '100')), ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_cartesian_join_with_condition(data_gen, batch_size):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        # This test is impacted by https://github.com/NVIDIA/spark-rapids/issues/294
        # if the sizes are large enough to have both 0.0 and -0.0 show up 500 and 250
        # but these take a long time to verify so we run with smaller numbers by default
        # that do not expose the error
        return left.join(right, left.b >= right.r_b, "cross")
    conf = copy_and_update(_sortmerge_join_conf, {
        'spark.rapids.sql.batchSizeBytes': batch_size,
    })
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=conf)

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen,batch_size', join_batch_size_test_params(
    (all_gen + basic_nested_gens, '1g'),
    (join_small_batch_gens, '100')), ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_broadcast_nested_loop_join(data_gen, batch_size):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        return left.crossJoin(broadcast(right))
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        'spark.rapids.sql.batchSizeBytes': batch_size,
    })

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('batch_size', ['100', '1g'], ids=idfn) # set the batch size so we can test multiple stream batches
def test_broadcast_nested_loop_join_special_case_count(batch_size):
    def do_join(spark):
        left, right = create_df(spark, int_gen, 50, 25)
        return left.crossJoin(broadcast(right)).selectExpr('COUNT(*)')
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        'spark.rapids.sql.batchSizeBytes': batch_size,
    })

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('batch_size', ['1000', '1g'], ids=idfn) # set the batch size so we can test multiple stream batches
def test_broadcast_nested_loop_join_special_case_group_by_count(batch_size):
    def do_join(spark):
        left, right = create_df(spark, int_gen, 50, 25)
        return left.crossJoin(broadcast(right)).groupBy('a').count()
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_join,
        exist_classes='GpuBroadcastNestedLoopJoinExec',
        conf={'spark.rapids.sql.batchSizeBytes': batch_size})

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen,batch_size', join_batch_size_test_params(
    (join_ast_gen, '1g'),
    ([int_gen], 100)), ids=idfn)
@pytest.mark.parametrize('join_type', ['Left', 'Inner', 'LeftSemi', 'LeftAnti', 'Cross'], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_right_broadcast_nested_loop_join_with_ast_condition(data_gen, join_type, batch_size):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        # This test is impacted by https://github.com/NVIDIA/spark-rapids/issues/294
        # if the sizes are large enough to have both 0.0 and -0.0 show up 500 and 250
        # but these take a long time to verify so we run with smaller numbers by default
        # that do not expose the error
        return left.join(broadcast(right), (left.b >= right.r_b), join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        'spark.rapids.sql.batchSizeBytes': batch_size,
    })

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', join_ast_gen, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_left_broadcast_nested_loop_join_with_ast_condition(data_gen):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        # This test is impacted by https://github.com/NVIDIA/spark-rapids/issues/294
        # if the sizes are large enough to have both 0.0 and -0.0 show up 500 and 250
        # but these take a long time to verify so we run with smaller numbers by default
        # that do not expose the error
        return broadcast(left).join(right, (left.b >= right.r_b), 'Right')
    assert_gpu_and_cpu_are_equal_collect(do_join)

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', [IntegerGen(), LongGen(), pytest.param(FloatGen(), marks=[incompat]), pytest.param(DoubleGen(), marks=[incompat])], ids=idfn)
@pytest.mark.parametrize('join_type', ['Inner', 'Cross'], ids=idfn)
def test_broadcast_nested_loop_join_with_condition_post_filter(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        # This test is impacted by https://github.com/NVIDIA/spark-rapids/issues/294
        # if the sizes are large enough to have both 0.0 and -0.0 show up 500 and 250
        # but these take a long time to verify so we run with smaller numbers by default
        # that do not expose the error
        # AST does not support cast or logarithm yet, so this must be implemented as a post-filter
        return left.join(broadcast(right), left.a > f.log(right.r_a), join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join)

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', [IntegerGen(), LongGen(), pytest.param(FloatGen(), marks=[incompat]), pytest.param(DoubleGen(), marks=[incompat])], ids=idfn)
@pytest.mark.parametrize('join_type', ['Cross', 'Left', 'LeftSemi', 'LeftAnti'], ids=idfn)
# https://github.com/NVIDIA/spark-rapids/issues/12700
@disable_ansi_mode
def test_broadcast_nested_loop_join_with_condition(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        # AST does not support cast or logarithm yet which is supposed to be extracted into child
        # nodes. And this test doesn't cover other join types due to:
        #    (1) build right are not supported for Right
        #    (2) FullOuter: currently is not supported
        # Those fallback reasons are not due to AST. Additionally, this test case changes test_broadcast_nested_loop_join_with_condition_fallback:
        #    (1) adapt double to integer since AST current doesn't support it.
        #    (2) switch to right side build to pass checks of 'Left', 'LeftSemi', 'LeftAnti' join types
        return left.join(broadcast(right), f.round(left.a).cast('integer') > f.round(f.log(right.r_a).cast('integer')), join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        "spark.rapids.sql.castFloatToIntegralTypes.enabled": True,
    })

@allow_non_gpu('BroadcastExchangeExec', 'BroadcastNestedLoopJoinExec', 'Cast', 'GreaterThan', 'Log')
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', [IntegerGen(), LongGen(), pytest.param(FloatGen(), marks=[incompat]), pytest.param(DoubleGen(), marks=[incompat])], ids=idfn)
@pytest.mark.parametrize('join_type', ['Left', 'Right', 'FullOuter', 'LeftSemi', 'LeftAnti'], ids=idfn)
def test_broadcast_nested_loop_join_with_condition_fallback(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        # AST does not support double type which is not split-able into child nodes.
        return broadcast(left).join(right, left.a > f.log(right.r_a), join_type)
    assert_gpu_fallback_collect(do_join, 'BroadcastNestedLoopJoinExec',
                                conf = {# disable AQE as it can change the join type
                                        "spark.sql.adaptive.enabled": "false"})

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', [byte_gen, short_gen, int_gen, long_gen,
                                      float_gen, double_gen,
                                      string_gen, boolean_gen, date_gen, timestamp_gen], ids=idfn)
@pytest.mark.parametrize('join_type', ['Left', 'Right', 'FullOuter', 'LeftSemi', 'LeftAnti'], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_broadcast_nested_loop_join_with_array_contains(data_gen, join_type):
    arr_gen = ArrayGen(data_gen)
    literal = with_cpu_session(lambda spark: gen_scalar(data_gen))
    def do_join(spark):
        left, right = create_df(spark, arr_gen, 50, 25)
        # Array_contains will be pushed down into project child nodes
        return broadcast(left).join(right, array_contains(left.a, literal.cast(data_gen.data_type)) < array_contains(right.r_a, literal.cast(data_gen.data_type)))
    assert_gpu_and_cpu_are_equal_collect(do_join)

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
@pytest.mark.parametrize('join_type', ['Left', 'LeftSemi', 'LeftAnti'], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_right_broadcast_nested_loop_join_condition_missing(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        # This test is impacted by https://github.com/NVIDIA/spark-rapids/issues/294
        # if the sizes are large enough to have both 0.0 and -0.0 show up 500 and 250
        # but these take a long time to verify so we run with smaller numbers by default
        # that do not expose the error
        # Compute the distinct of the join result to verify the join produces a proper dataframe
        # for downstream processing.
        return left.join(broadcast(right), how=join_type).distinct()
    assert_gpu_and_cpu_are_equal_collect(
        do_join,
        conf = {'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
                })

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
@pytest.mark.parametrize('join_type', ['Right'], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_left_broadcast_nested_loop_join_condition_missing(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        # This test is impacted by https://github.com/NVIDIA/spark-rapids/issues/294
        # if the sizes are large enough to have both 0.0 and -0.0 show up 500 and 250
        # but these take a long time to verify so we run with smaller numbers by default
        # that do not expose the error
        # Compute the distinct of the join result to verify the join produces a proper dataframe
        # for downstream processing.
        return broadcast(left).join(right, how=join_type).distinct()
    assert_gpu_and_cpu_are_equal_collect(do_join)

@pytest.mark.parametrize('data_gen', all_gen + single_level_array_gens + [binary_gen], ids=idfn)
@pytest.mark.parametrize('join_type', ['Left', 'LeftSemi', 'LeftAnti'], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_right_broadcast_nested_loop_join_condition_missing_count(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        return left.join(broadcast(right), how=join_type).selectExpr('COUNT(*)')
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    assert_gpu_and_cpu_are_equal_collect(do_join, conf = {'spark.sql.adaptive.enabled': 'false'
                                                          })

@pytest.mark.parametrize('data_gen', all_gen + single_level_array_gens + [binary_gen], ids=idfn)
@pytest.mark.parametrize('join_type', ['Right'], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_left_broadcast_nested_loop_join_condition_missing_count(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        return broadcast(left).join(right, how=join_type).selectExpr('COUNT(*)')
    assert_gpu_and_cpu_are_equal_collect(do_join)

# A join with no condition and no output columns only counts rows. With AQE off, Spark cannot see
# that an RDD-backed build is empty, so the join must count it.
@pytest.mark.parametrize('join_type,build_side', [
    ('Inner', 'right'), ('Inner', 'left'), ('LeftSemi', 'right'), ('LeftAnti', 'right'),
    ('LeftOuter', 'right'), ('RightOuter', 'left')], ids=idfn)
@pytest.mark.parametrize('build_length', [0, 30], ids=idfn)
def test_broadcast_nested_loop_join_condition_missing_count_empty_build(
        join_type, build_side, build_length):
    def do_join(spark):
        stream = gen_df(spark, [('a', int_gen)], length=100, num_slices=1)
        build = gen_df(spark, [('b', int_gen)], length=build_length, num_slices=1)
        if build_side == 'right':
            joined = stream.join(broadcast(build), how=join_type)
        else:
            joined = broadcast(build).join(stream, how=join_type)
        return joined.agg(f.count(lit(1)))
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_join,
        exist_classes='GpuBroadcastNestedLoopJoinExec',
        conf={'spark.sql.adaptive.enabled': 'false'})

@allow_non_gpu('BroadcastExchangeExec', 'BroadcastNestedLoopJoinExec', 'GreaterThanOrEqual', *non_utc_allow)
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
@pytest.mark.parametrize('join_type', ['LeftOuter', 'LeftSemi', 'LeftAnti', 'FullOuter'], ids=idfn)
def test_broadcast_nested_loop_join_with_conditionals_build_left_fallback(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        return broadcast(left).join(right, (left.b >= right.r_b), join_type)
    assert_gpu_fallback_collect(do_join, 'BroadcastNestedLoopJoinExec',
                                conf = {'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
                                        })

@allow_non_gpu('BroadcastExchangeExec', 'BroadcastNestedLoopJoinExec', 'GreaterThanOrEqual', *non_utc_allow)
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
@pytest.mark.parametrize('join_type', ['RightOuter', 'FullOuter'], ids=idfn)
def test_broadcast_nested_loop_with_conditionals_build_right_fallback(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        return left.join(broadcast(right), (left.b >= right.r_b), join_type)
    assert_gpu_fallback_collect(do_join, 'BroadcastNestedLoopJoinExec')

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', all_gen, ids=idfn)
# Not all join types can be translated to a broadcast join, but this tests them to be sure we
# can handle what spark is doing
@pytest.mark.parametrize('join_type', all_join_types, ids=idfn)
# Specify 200 shuffle partitions to test cases where streaming side is empty
# as in https://github.com/NVIDIA/spark-rapids/issues/7516
@pytest.mark.parametrize('shuffle_conf', [{}, {'spark.sql.shuffle.partitions': 200}], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_broadcast_join_left_table(data_gen, join_type, shuffle_conf):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 250, 500)
        return broadcast(left).join(right, left.a == right.r_a, join_type)
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    conf = copy_and_update(shuffle_conf, {'spark.sql.adaptive.enabled': 'false'})
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=conf)

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', join_ast_gen, ids=idfn)
@pytest.mark.parametrize('join_type', all_join_types, ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_broadcast_join_with_conditionals(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 250)
        return left.join(broadcast(right),
                   (left.a == right.r_a) & (left.b >= right.r_b), join_type)
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    assert_gpu_and_cpu_are_equal_collect(do_join, conf = {'spark.sql.adaptive.enabled': 'false'})

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@allow_non_gpu('BroadcastExchangeExec', 'BroadcastHashJoinExec', 'Cast', 'GreaterThan', 'Log', 'SortMergeJoinExec')
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', [long_gen], ids=idfn)
@pytest.mark.parametrize('join_type', ['Left', 'Right', 'FullOuter', 'LeftSemi', 'LeftAnti'], ids=idfn)
def test_broadcast_join_with_condition_ast_op_fallback(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        # AST does not support cast or logarithm yet
        return left.join(broadcast(right),
                         (left.a == right.r_a) & (left.b > f.log(right.r_b)), join_type)
    exec = 'SortMergeJoinExec' if join_type in ['Right', 'FullOuter'] else 'BroadcastHashJoinExec'
    # Disable AQE as it changes the query plan
    assert_gpu_fallback_collect(do_join, exec, conf = {'spark.sql.adaptive.enabled': 'false'})

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@allow_non_gpu('BroadcastExchangeExec', 'BroadcastHashJoinExec', 'Cast', 'GreaterThan', 'SortMergeJoinExec')
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', join_no_ast_gen, ids=idfn)
@pytest.mark.parametrize('join_type', ['Left', 'Right', 'FullOuter', 'LeftSemi', 'LeftAnti'], ids=idfn)
def test_broadcast_join_with_condition_ast_type_fallback(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 50, 25)
        # AST does not support cast or logarithm yet
        return left.join(broadcast(right),
                         (left.a == right.r_a) & (left.b > right.r_b), join_type)
    exec = 'SortMergeJoinExec' if join_type in ['Right', 'FullOuter'] else 'BroadcastHashJoinExec'
    # Disable AQE as it changes the query plan
    assert_gpu_fallback_collect(do_join, exec, conf = {'spark.sql.adaptive.enabled': 'false'})

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', join_no_ast_gen, ids=idfn)
@pytest.mark.parametrize('join_type', ['Inner', 'Cross'], ids=idfn)
def test_broadcast_join_with_condition_post_filter(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 250)
        return left.join(broadcast(right),
                         (left.a == right.r_a) & (left.b > right.r_b), join_type)
    assert_gpu_and_cpu_are_equal_collect(
        do_join,
        conf = {'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
                })

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', join_ast_gen, ids=idfn)
@pytest.mark.parametrize('join_type', ['Left', 'Right', 'Inner', 'FullOuter', 'LeftSemi', 'LeftAnti'], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_sortmerge_join_with_condition_ast(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 250)
        return left.join(right, (left.a == right.r_a) & (left.b >= right.r_b), join_type)
    conf = copy_and_update(_sortmerge_join_conf, {
        'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
    })
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=conf)

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@allow_non_gpu('GreaterThan', 'Log', 'ShuffleExchangeExec', 'SortMergeJoinExec')
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', [long_gen], ids=idfn)
@pytest.mark.parametrize('join_type', ['Left', 'Right', 'FullOuter', 'LeftSemi', 'LeftAnti'], ids=idfn)
def test_sortmerge_join_with_condition_ast_op_fallback(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 250)
        # AST does not support cast or logarithm yet
        return left.join(right, (left.a == right.r_a) & (left.b > f.log(right.r_b)), join_type)
    conf = copy_and_update(_sortmerge_join_conf, {
        'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
    })
    assert_gpu_fallback_collect(do_join, 'SortMergeJoinExec', conf=conf)

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@allow_non_gpu('GreaterThan', 'ShuffleExchangeExec', 'SortMergeJoinExec')
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', join_no_ast_gen, ids=idfn)
@pytest.mark.parametrize('join_type', ['Left', 'Right', 'FullOuter', 'LeftSemi', 'LeftAnti'], ids=idfn)
def test_sortmerge_join_with_condition_ast_type_fallback(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 250)
        return left.join(right, (left.a == right.r_a) & (left.b > right.r_b), join_type)
    conf = copy_and_update(_sortmerge_join_conf, {
        'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
    })
    assert_gpu_fallback_collect(do_join, 'SortMergeJoinExec', conf=conf)


_mixed_df1_with_nulls = [('a', RepeatSeqGen(LongGen(nullable=(True, 20.0)), length= 10)),
                         ('b', IntegerGen()), ('c', LongGen())]
_mixed_df2_with_nulls = [('a', RepeatSeqGen(LongGen(nullable=(True, 20.0)), length= 10)),
                         ('b', StringGen()), ('c', BooleanGen())]


@ignore_order
@pytest.mark.parametrize('join_type', ['Left', 'Right', 'Inner', 'LeftSemi', 'LeftAnti', 'FullOuter', 'Cross'], ids=idfn)
def test_broadcast_join_mixed(join_type):
    def do_join(spark):
        left = gen_df(spark, _mixed_df1_with_nulls, length=500)
        right = gen_df(spark, _mixed_df2_with_nulls, length=500).withColumnRenamed("a", "r_a")\
                .withColumnRenamed("b", "r_b").withColumnRenamed("c", "r_c")
        return left.join(broadcast(right), left.a.eqNullSafe(right.r_a), join_type)
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={'spark.sql.adaptive.enabled': 'false'})

@ignore_order
@allow_non_gpu('DataWritingCommandExec,ExecutedCommandExec,WriteFilesExec')
@pytest.mark.xfail(condition=is_emr_runtime(),
    reason='https://github.com/NVIDIA/spark-rapids/issues/821')
@pytest.mark.parametrize('repartition', ["true", "false"], ids=idfn)
def test_join_bucketed_table(repartition, spark_tmp_table_factory):
    def do_join(spark):
        table_name = spark_tmp_table_factory.get()
        data = [("http://fooblog.com/blog-entry-116.html", "https://fooblog.com/blog-entry-116.html"),
                ("http://fooblog.com/blog-entry-116.html", "http://fooblog.com/blog-entry-116.html")]
        resolved = spark.sparkContext.parallelize(data).toDF(['Url','ResolvedUrl'])
        feature_data = [("http://fooblog.com/blog-entry-116.html", "21")]
        feature = spark.sparkContext.parallelize(feature_data).toDF(['Url','Count'])
        feature.write.bucketBy(400, 'Url').sortBy('Url').format('parquet').mode('overwrite')\
                 .saveAsTable(table_name)
        testurls = spark.sql("SELECT Url, Count FROM {}".format(table_name))
        if (repartition == "true"):
                return testurls.repartition(20).join(resolved, "Url", "inner")
        else:
                return testurls.join(resolved, "Url", "inner")
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        'spark.sql.autoBroadcastJoinThreshold': '-1',
    })


@ignore_order
@pytest.mark.parametrize('join_type', all_sized_join_types, ids=idfn)
@pytest.mark.parametrize('aqe_enabled', [False, True], ids=idfn)
@pytest.mark.parametrize('format', ['parquet', 'orc'], ids=idfn)
def test_bucket_join_io_precache(spark_tmp_table_factory, join_type, aqe_enabled, format):
    left_table = spark_tmp_table_factory.get()
    right_table = spark_tmp_table_factory.get()

    def prepare_data(spark):
        left, right = create_df(spark, IntegerGen(nullable=False), 500, 400)
        left.write.bucketBy(4, 'a').sortBy('a')\
            .format(format).mode('overwrite')\
            .saveAsTable(left_table)
        right.write.bucketBy(4, 'r_a').sortBy('r_a')\
            .format(format).mode('overwrite')\
            .saveAsTable(right_table)
    with_cpu_session(prepare_data)

    def do_join(spark):
        left = spark.table(left_table)
        right = spark.table(right_table)
        return left.join(right, left.a == right.r_a, join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        'spark.sql.autoBroadcastJoinThreshold': '-1',
        'spark.sql.sources.useV1SourceList': format,
        'spark.sql.adaptive.enabled': aqe_enabled})

    def do_join_check_prefetch(spark):
        left = spark.table(left_table)
        right = spark.table(right_table)
        df = left.join(right, left.a == right.r_a, join_type)
        df.collect()
        plan_str = str(df._jdf.queryExecution().executedPlan())
        assert 'Eager_IO_Prefetch' in plan_str
    with_gpu_session(do_join_check_prefetch, conf={
        'spark.sql.autoBroadcastJoinThreshold': '-1',
        'spark.sql.sources.useV1SourceList': format,
        'spark.sql.adaptive.enabled': aqe_enabled})

# Because we disable ShuffleExchangeExec in some cases we need to allow it to not be on the GPU
# and we do the result sorting in python to avoid that shuffle also being off the GPU
@allow_non_gpu('ShuffleExchangeExec', 'HashPartitioning')
@ignore_order(local=True)
@pytest.mark.parametrize('join_type', ['Left', 'Right', 'Inner', 'LeftSemi', 'LeftAnti'], ids=idfn)
@pytest.mark.parametrize('cache_side', ['cache_left', 'cache_right'], ids=idfn)
@pytest.mark.parametrize('cpu_side', ['cache', 'not_cache'], ids=idfn)
@disable_ansi_mode
def test_half_cache_join(join_type, cache_side, cpu_side):
    left_gen = [('a', SetValuesGen(LongType(), range(500))), ('b', IntegerGen())]
    right_gen = [('r_a', SetValuesGen(LongType(), range(500))), ('c', LongGen())]
    def do_join(spark):
        # Try to force the shuffle to be split between CPU and GPU for the join
        # so don't let the shuffle be on the GPU/CPU depending on how the test is configured
        # when we repartition and cache the data
        spark.conf.set('spark.rapids.sql.exec.ShuffleExchangeExec', cpu_side != 'cache')
        left = gen_df(spark, left_gen, length=500)
        right = gen_df(spark, right_gen, length=500)

        if (cache_side == 'cache_left'):
            # Try to force the shuffle to be split between CPU and GPU for the join
            # by default if the operation after the shuffle is not on the GPU then
            # don't do a GPU shuffle, so do something simple after the repartition
            # to make sure that the GPU shuffle is used.
            left = left.repartition('a').selectExpr('b as b', 'a').cache()
            left.count() # populate the cache
        else:
            #cache_right
            # Try to force the shuffle to be split between CPU and GPU for the join
            # by default if the operation after the shuffle is not on the GPU then
            # don't do a GPU shuffle, so do something simple after the repartition
            # to make sure that the GPU shuffle is used.
            right = right.repartition('r_a').selectExpr('c as c', 'r_a').cache()
            right.count() # populate the cache
        # Now turn it back so the other half of the shuffle will be on the oposite side
        spark.conf.set('spark.rapids.sql.exec.ShuffleExchangeExec', cpu_side == 'cache')
        return left.join(right, left.a == right.r_a, join_type)

    # Even though Spark does not know the size of an RDD input so it will not do a broadcast join unless
    # we tell it to, this is just to be safe
    assert_gpu_and_cpu_are_equal_collect(do_join, {
        'spark.sql.autoBroadcastJoinThreshold': '1',
    })

# The condition reads only the stream side, so column pruning leaves a rows-only build.
@pytest.mark.parametrize('build_length', [0, 3], ids=idfn)
@pytest.mark.parametrize('batch_size', ['100', '1g'], ids=idfn)
def test_broadcast_nested_loop_join_rows_only_build(build_length, batch_size):
    def do_join(spark):
        left = gen_df(spark, [('a', SetValuesGen(IntegerType(), [None, 0, 5, 6, 9]))],
                      length=100, num_slices=1)
        right = gen_df(spark, [('b', int_gen)], length=build_length, num_slices=1)
        return left.join(broadcast(right), col('a') > 5, 'left_anti').agg(f.count(lit(1)))
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_join,
        exist_classes='GpuBroadcastNestedLoopJoinExec',
        conf={'spark.sql.adaptive.enabled': 'false',
              'spark.rapids.sql.batchSizeBytes': batch_size})

# Checks the nested loop join a test means to reach, in the CPU and GPU plans: whether it has a
# condition, and which sides have columns. Spark versions and Databricks plan some of these queries
# differently, and a different join would still match the CPU.
def _nested_loop_join_shape(gpu_join_class, has_condition, left_has_columns, right_has_columns):
    want = (has_condition, left_has_columns, right_has_columns)

    def check(cpu_plan, gpu_plan):
        for plan_name, plan, join_class in [('CPU', cpu_plan, 'BroadcastNestedLoopJoinExec'),
                                            ('GPU', gpu_plan, gpu_join_class)]:
            joins = [node for node in collect_plan_nodes(plan)
                     if node.getClass().getSimpleName() == join_class]
            assert len(joins) == 1, \
                f'Expected one {plan_name} {join_class}, found {len(joins)}:\n{plan}'
            join = joins[0]
            got = (join.condition().isDefined(), join.left().output().size() > 0,
                   join.right().output().size() > 0)
            assert got == want, \
                f'Expected {plan_name} (condition, left columns, right columns) {want}:\n{plan}'
    return check

# Before Spark 4.0 the optimizer pushes a one-sided predicate below the join, except one that reads
# the side LEFT ANTI or an outer join keeps, so only these cases keep a condition.
_sequence_condition_kept_before_400 = [
    ('LeftAnti', 'left'), ('LeftOuter', 'left'), ('RightOuter', 'right')]

# Spark 4.0 keeps a predicate that can throw, such as sequence, in the join condition. A predicate
# that reads one side then leaves the other side with rows and no columns.
@ignore_order(local=True)
@allow_non_gpu(*non_utc_allow)
@pytest.mark.parametrize('join_type,build_side', [
    ('Inner', 'left'), ('Inner', 'right'), ('LeftSemi', 'right'), ('LeftAnti', 'right'),
    ('LeftOuter', 'right'), ('RightOuter', 'left')], ids=idfn)
@pytest.mark.parametrize('predicate_side', ['left', 'right'], ids=idfn)
@pytest.mark.parametrize('build_length', [0, 30], ids=idfn)
@pytest.mark.parametrize('batch_size', ['100', '1g'], ids=idfn)
def test_broadcast_nested_loop_join_one_sided_sequence_condition(
        join_type, build_side, predicate_side, build_length, batch_size):
    if (not is_spark_400_or_later() and
            (join_type, predicate_side) not in _sequence_condition_kept_before_400):
        pytest.skip('Spark before 4.0 pushes this predicate below the join, SPARK-46707')

    def do_join(spark):
        values = SetValuesGen(IntegerType(), [None, 0, 5, 6, 9])
        left = gen_df(spark, [('a', values)],
                      length=build_length if build_side == 'left' else 100, num_slices=1)
        right = gen_df(spark, [('b', values)],
                       length=build_length if build_side == 'right' else 100, num_slices=1)
        if build_side == 'left':
            left = broadcast(left)
        else:
            right = broadcast(right)
        name = 'a' if predicate_side == 'left' else 'b'
        side = col(name)
        joined = left.join(right, f.size(f.sequence(side, lit(9), lit(1))) > side, join_type)
        # LeftSemi and LeftAnti return only the left columns.
        return joined.select([c for c in joined.columns if c == name])
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_join,
        conf={'spark.sql.adaptive.enabled': 'false',
              'spark.rapids.sql.batchSizeBytes': batch_size},
        gpu_plan_assertion=_nested_loop_join_shape('GpuBroadcastNestedLoopJoinExec', True,
                                                   predicate_side == 'left',
                                                   predicate_side == 'right'))

# A NOT EXISTS predicate that folds to false keeps its join, because Spark rewrites the subquery
# after it drops joins with a false condition. Both sides then reach the join with no columns.
@pytest.mark.parametrize('build_length', [0, 30], ids=idfn)
def test_broadcast_nested_loop_join_rows_only_sides(spark_tmp_table_factory, build_length):
    outer_table_name = spark_tmp_table_factory.get()
    sub_table_name = spark_tmp_table_factory.get()

    def do_join(spark):
        spark.range(0, 100).selectExpr('CAST(id AS INT) AS a') \
            .createOrReplaceTempView(outer_table_name)
        spark.range(0, build_length).selectExpr('CAST(id AS INT) AS b') \
            .createOrReplaceTempView(sub_table_name)
        return spark.sql(
            'SELECT count(*) FROM {} AS t '
            'WHERE NOT EXISTS (SELECT 1 FROM {} AS s WHERE t.a < t.a)'.format(
                outer_table_name, sub_table_name))
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_join,
        exist_classes='GpuBroadcastNestedLoopJoinExec',
        conf={'spark.sql.adaptive.enabled': 'false'})

# Spark drops a join on a false condition unless these optimizer rules are excluded.
_keep_false_join_conf = {
    'spark.sql.adaptive.enabled': 'false',
    'spark.sql.optimizer.excludedRules': ','.join(
        'org.apache.spark.sql.catalyst.optimizer.' + rule for rule in [
            'PruneFilters', 'PropagateEmptyRelation', 'PushDownPredicates',
            'PushPredicateThroughJoin'])}

def _literal_condition_join(spark_tmp_table_factory, join_type, build_side, condition='false',
                            select='count(*)'):
    left_table_name = spark_tmp_table_factory.get()
    right_table_name = spark_tmp_table_factory.get()

    def do_join(spark):
        spark.range(0, 4).createOrReplaceTempView(left_table_name)
        spark.range(0, 3).createOrReplaceTempView(right_table_name)
        return spark.sql(
            'SELECT /*+ BROADCAST({}) */ {} FROM {} AS l {} JOIN {} AS r ON {}'.format(
                build_side, select, left_table_name, join_type, right_table_name, condition))
    return do_join

# With no columns on either side, an inner join's condition reads nothing, and the plugin sends
# the join to the CPU. Databricks counts a side below the join, which gives that side a column,
# so this selects a literal.
@allow_non_gpu('BroadcastExchangeExec', 'BroadcastNestedLoopJoinExec', *non_utc_allow)
@pytest.mark.parametrize('build_side', ['l', 'r'], ids=idfn)
def test_broadcast_nested_loop_join_rows_only_sides_inner_fallback(
        spark_tmp_table_factory, build_side):
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        _literal_condition_join(spark_tmp_table_factory, 'INNER', build_side, select='1'),
        conf=_keep_false_join_conf,
        gpu_plan_assertion=_nested_loop_join_shape('BroadcastNestedLoopJoinExec', True, False,
                                                   False))

# With a literal true condition, an inner join with no columns on either side runs as an
# unconditional join, which stays on the GPU.
@pytest.mark.parametrize('build_side', ['l', 'r'], ids=idfn)
def test_broadcast_nested_loop_join_rows_only_sides_inner_true_condition(
        spark_tmp_table_factory, build_side):
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        _literal_condition_join(spark_tmp_table_factory, 'INNER', build_side, condition='true',
                                select='1'),
        conf=_keep_false_join_conf,
        gpu_plan_assertion=_nested_loop_join_shape('GpuBroadcastNestedLoopJoinExec', True, False,
                                                   False))

# Without whole-stage codegen, Spark skips the stream of a semi or anti join with no condition
# that keeps no stream row, and the GPU does the same. With codegen, Spark's stream loop reads every
# row, so these tests turn it off. A stream that raises shows whether a join reads it.
_raising_stream_conf = {'spark.sql.adaptive.enabled': 'false',
                        'spark.sql.codegen.wholeStage': 'false'}

def _raising_stream_join(spark_tmp_table_factory, join_type, build_length):
    stream_table_name = spark_tmp_table_factory.get()
    build_table_name = spark_tmp_table_factory.get()

    def do_join(spark):
        spark.range(0, 10).createOrReplaceTempView(stream_table_name)
        gen_df(spark, [('b', int_gen)], length=build_length, num_slices=1) \
            .createOrReplaceTempView(build_table_name)
        return spark.sql(
            "SELECT /*+ BROADCAST(b) */ 1 FROM (SELECT * FROM {} "
            "WHERE raise_error(concat('boom ', id)) IS NULL) AS s {} JOIN {} AS b".format(
                stream_table_name, join_type, build_table_name))
    return do_join

@pytest.mark.parametrize('join_type,build_length', [('LEFT ANTI', 3), ('LEFT SEMI', 0)], ids=idfn)
def test_broadcast_nested_loop_join_count_only_skips_raising_stream(
        spark_tmp_table_factory, join_type, build_length):
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        _raising_stream_join(spark_tmp_table_factory, join_type, build_length),
        conf=_raising_stream_conf,
        gpu_plan_assertion=_nested_loop_join_shape('GpuBroadcastNestedLoopJoinExec', False, False,
                                                   False))

@pytest.mark.parametrize('join_type', ['INNER', 'LEFT OUTER'], ids=idfn)
def test_broadcast_nested_loop_join_count_only_reads_raising_stream(
        spark_tmp_table_factory, join_type):
    do_join = _raising_stream_join(spark_tmp_table_factory, join_type, 3)
    assert_gpu_and_cpu_error(lambda spark: do_join(spark).collect(), _raising_stream_conf, 'boom')

# On Databricks the left side is counted below the join, and a merge count reads the join's output.
@pytest.mark.parametrize('join_type', ['LEFT SEMI', 'LEFT ANTI'], ids=idfn)
def test_broadcast_nested_loop_join_rows_only_sides_false_condition(
        spark_tmp_table_factory, join_type):
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        _literal_condition_join(spark_tmp_table_factory, join_type, 'r'),
        exist_classes='GpuBroadcastNestedLoopJoinExec',
        conf=_keep_false_join_conf)

# A join type that cannot build a side falls back to the CPU with a rows-only build too.
@ignore_order(local=True)
@allow_non_gpu('BroadcastExchangeExec', 'BroadcastNestedLoopJoinExec', 'GreaterThan',
               *non_utc_allow)
@pytest.mark.parametrize('join_type,build_side', [
    ('LeftOuter', 'left'), ('LeftSemi', 'left'), ('LeftAnti', 'left'), ('FullOuter', 'left'),
    ('RightOuter', 'right'), ('FullOuter', 'right')], ids=idfn)
def test_broadcast_nested_loop_join_rows_only_build_unsupported_fallback(join_type, build_side):
    def do_join(spark):
        left = gen_df(spark, [('a', int_gen)], length=50, num_slices=1)
        right = gen_df(spark, [('b', int_gen)], length=25, num_slices=1)
        # The build keeps its rows and no columns, and the condition reads the stream.
        if build_side == 'left':
            return broadcast(left.select()).join(right, right.b > 5, join_type)
        return left.join(broadcast(right.select()), left.a > 5, join_type)
    assert_gpu_fallback_collect(do_join, 'BroadcastNestedLoopJoinExec',
                                conf={'spark.sql.adaptive.enabled': 'false'})

# Tests a GPU hash exchange of rows-only batches: the null-safe join on a literal leaves the
# right side with no columns.
@shuffle_test
@ignore_order(local=True)
@pytest.mark.parametrize('join_type', ['LeftOuter', 'LeftAnti'], ids=idfn)
def test_null_safe_literal_key_join_rows_only_exchange(join_type):
    def do_join(spark):
        left = spark.range(0, 30).selectExpr('CAST(id % 3 AS BIGINT) AS a')
        right = gen_df(spark, [('b', int_gen)], length=5000)
        return left.join(right, left.a.eqNullSafe(lit(1)), join_type).select(left.a)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        'spark.sql.autoBroadcastJoinThreshold': '-1',
        'spark.sql.adaptive.autoBroadcastJoinThreshold': '-1',
        'spark.sql.adaptive.coalescePartitions.enabled': 'false'})

# Tests the GPU hash join on rows-only build batches that come from a CPU shuffle.
@allow_non_gpu('ShuffleExchangeExec', 'HashPartitioning', 'Coalesce', 'IsNull')
@ignore_order(local=True)
@pytest.mark.parametrize('join_type', ['LeftOuter', 'LeftAnti'], ids=idfn)
def test_null_safe_literal_key_join_rows_only_build(join_type):
    def do_join(spark):
        left = spark.range(0, 30).selectExpr('CAST(id % 3 AS INT) AS a')
        right = gen_df(spark, [('b', int_gen)], length=2100)
        return left.join(right, left.a.eqNullSafe(lit(1)), join_type).select(left.a)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf={
        'spark.rapids.sql.exec.ShuffleExchangeExec': 'false',
        'spark.sql.autoBroadcastJoinThreshold': '-1',
        'spark.sql.adaptive.autoBroadcastJoinThreshold': '-1'})

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', struct_gens, ids=idfn)
@pytest.mark.parametrize('join_type', ['Inner', 'Left', 'Right', 'Cross', 'LeftSemi', 'LeftAnti'], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_sortmerge_join_struct_as_key(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 250)
        return left.join(right, left.a == right.r_a, join_type)
    conf = copy_and_update(_sortmerge_join_conf, {
        'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
    })
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=conf)

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', struct_gens, ids=idfn)
@pytest.mark.parametrize('join_type', ['Inner', 'Left', 'Right', 'Cross', 'LeftSemi', 'LeftAnti'], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_sortmerge_join_struct_mixed_key(data_gen, join_type):
    def do_join(spark):
        left = two_col_df(spark, data_gen, int_gen, length=500)
        right = two_col_df(spark, data_gen, int_gen, length=500)
        return left.join(right, (left.a == right.a) & (left.b == right.b), join_type)
    conf = copy_and_update(_sortmerge_join_conf, {
        'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
    })
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=conf)

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', struct_gens, ids=idfn)
@pytest.mark.parametrize('join_type', ['Inner', 'Left', 'Right', 'Cross', 'LeftSemi', 'LeftAnti'], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_sortmerge_join_struct_mixed_key_with_null_filter(data_gen, join_type):
    def do_join(spark):
        left = two_col_df(spark, data_gen, int_gen, length=500)
        right = two_col_df(spark, data_gen, int_gen, length=500)
        return left.join(right, (left.a == right.a) & (left.b == right.b), join_type)
    # Disable constraintPropagation to test null filter on built table with nullable structures.
    # Disable AQE as it can change the join type
    conf = {'spark.sql.constraintPropagation.enabled': 'false',
            'spark.sql.adaptive.enabled': 'false',
            **_sortmerge_join_conf}
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=conf)

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', struct_gens, ids=idfn)
@pytest.mark.parametrize('join_type', ['Inner', 'Left', 'Right', 'Cross', 'LeftSemi', 'LeftAnti'], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_broadcast_join_right_struct_as_key(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 250)
        return left.join(broadcast(right), left.a == right.r_a, join_type)
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    assert_gpu_and_cpu_are_equal_collect(do_join, conf = {'spark.sql.adaptive.enabled': 'false'})

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', struct_gens, ids=idfn)
@pytest.mark.parametrize('join_type', ['Inner', 'Left', 'Right', 'Cross', 'LeftSemi', 'LeftAnti'], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_broadcast_join_right_struct_mixed_key(data_gen, join_type):
    def do_join(spark):
        left = two_col_df(spark, data_gen, int_gen, length=500)
        right = two_col_df(spark, data_gen, int_gen, length=250)
        return left.join(broadcast(right), (left.a == right.a) & (left.b == right.b), join_type)
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    assert_gpu_and_cpu_are_equal_collect(do_join, conf = {'spark.sql.adaptive.enabled': 'false'})

# local sort because of https://github.com/NVIDIA/spark-rapids/issues/84
# After 3.1.0 is the min spark version we can drop this
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', [basic_struct_gen_with_floats], ids=idfn)
@pytest.mark.parametrize('join_type', ['Inner', 'Left', 'Right', 'Cross', 'LeftSemi', 'LeftAnti'], ids=idfn)
def test_sortmerge_join_struct_with_floats_key(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 250)
        return left.join(right, left.a == right.r_a, join_type)
    conf = copy_and_update(_sortmerge_join_conf, {
        'spark.sql.adaptive.enabled': 'false'  # Disable AQE as it can change the join type.
    })
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=conf)

@allow_non_gpu('SortMergeJoinExec', 'SortExec', 'NormalizeNaNAndZero', 'CreateNamedStruct',
        'GetStructField', 'Literal', 'If', 'IsNull', 'ShuffleExchangeExec', 'HashPartitioning',
        *non_utc_allow)
@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', struct_gens, ids=idfn)
@pytest.mark.parametrize('join_type', ['FullOuter'], ids=idfn)
def test_sortmerge_join_struct_as_key_fallback(data_gen, join_type):
    def do_join(spark):
        left, right = create_df(spark, data_gen, 500, 500)
        return left.join(right, left.a == right.r_a, join_type)
    conf = copy_and_update(_sortmerge_join_conf,
                           {# disable AQE as it can change the join type
                            'spark.sql.adaptive.enabled': 'false'})
    assert_gpu_fallback_collect(do_join, 'SortMergeJoinExec', conf=conf)

# Regression test for https://github.com/NVIDIA/spark-rapids/issues/3775
@ignore_order(local=True)
def test_struct_self_join(spark_tmp_table_factory):
    def do_join(spark):
        data = [
            (("Adam ", "", "Green"), "1", "M", 1000),
            (("Bob ", "Middle", "Green"), "2", "M", 2000),
            (("Cathy ", "", "Green"), "3", "F", 3000)
        ]
        schema = (StructType()
                  .add("name", StructType()
                       .add("firstname", StringType())
                       .add("middlename", StringType())
                       .add("lastname", StringType()))
                  .add("id", StringType())
                  .add("gender", StringType())
                  .add("salary", IntegerType()))
        df = spark.createDataFrame(spark.sparkContext.parallelize(data), schema)
        df_name = spark_tmp_table_factory.get()
        df.createOrReplaceTempView(df_name)
        resultdf = spark.sql(
            "select struct(name, struct(name.firstname, name.lastname) as newname)" +
            " as col,name from " + df_name + " union" +
            " select struct(name, struct(name.firstname, name.lastname) as newname) as col,name" +
            " from " + df_name)
        resultdf_name = spark_tmp_table_factory.get()
        resultdf.createOrReplaceTempView(resultdf_name)
        return spark.sql("select a.* from {} a, {} b where a.name=b.name".format(
            resultdf_name, resultdf_name))
    assert_gpu_and_cpu_are_equal_collect(do_join)

# ExistenceJoin occurs in the context of existential subqueries (which is rewritten to SemiJoin) if
# there is an additional condition that may qualify left records even though they don't have
# join partner records from the right.
#
# Thus a query is rewritten roughly as a LeftOuter with an additional Boolean column "exists" added.
# which feeds into a filter "exists OR someOtherPredicate"
# If the condition is something like an AND, it makes the result a subset of a SemiJoin, and
# the optimizer won't use ExistenceJoin.
@ignore_order(local=True)
@pytest.mark.parametrize('numComplementsToExists', [0, 1, 2], ids=(lambda val: f"complements:{val}"))
@pytest.mark.parametrize('aqeEnabled', [
    pytest.param(False, id='aqe:off'),
    # workaround: somehow AQE retains RDDScanExec preventing parent ShuffleExchangeExec
    # from being executed on GPU
    # pytest.param(True, marks=pytest.mark.allow_non_gpu('ShuffleExchangeExec'), id='aqe:on')
])
@pytest.mark.parametrize('conditionalJoin', [False, True], ids=['ast:off', 'ast:on'])
@pytest.mark.parametrize('forceBroadcastHashJoin', [False, True], ids=['broadcastHJ:off', 'broadcastHJ:on'])
def test_existence_join(numComplementsToExists, aqeEnabled, conditionalJoin,
                        forceBroadcastHashJoin, spark_tmp_table_factory):
    leftTable = spark_tmp_table_factory.get()
    rightTable = spark_tmp_table_factory.get()
    def do_join(spark):
        # create non-overlapping ranges to have a mix of exists=true and exists=false

        # left-hand side rows
        lhs_upper_bound = 10
        lhs_data = list((f"left_{v}", v * 10, v * 100) for v in range(2, lhs_upper_bound))
        # duplicate without a match
        lhs_data.append(('left_1', 10, 100))
        # duplicate with a match
        lhs_data.append(('left_2', 20, 200))
        lhs_data.append(('left_null', None, None))
        df_left = spark.createDataFrame(lhs_data)
        df_left.createOrReplaceTempView(leftTable)

        rhs_data = list((f"right_{v}", v * 10, v * 100) for v in range(0, 8))
        rhs_data.append(('right_null', None, None))
        # duplicate every row in the rhs to verify it does not affect
        # the number of output rows, which should be equal to the left table row count
        rhs_data_with_dupes=[]
        for dupe in rhs_data:
            rhs_data_with_dupes.extend([dupe, dupe])

        df_right = spark.createDataFrame(rhs_data_with_dupes)
        df_right.createOrReplaceTempView(rightTable)
        cond = "<=" if conditionalJoin else "="
        res = spark.sql((
            "select * "
            "from {} as l "
            f"where l._2 >= {10 * (lhs_upper_bound - numComplementsToExists)}"
            "   or exists (select * from {} as r where r._2 = l._2 and r._3 {} l._3)"
        ).format(leftTable, rightTable, cond))
        return res
    existenceJoinRegex = r"ExistenceJoin\(exists#[0-9]+\),"
    if conditionalJoin:
        existenceJoinRegex = existenceJoinRegex + r" \(.+ <= .+\)"

    if forceBroadcastHashJoin:
        # hints don't work with ExistenceJoin
        # forcing by upping the size to the estimated right output
        bhjThreshold = "9223372036854775807b"
        existenceJoinRegex = r'BroadcastHashJoin .* ' + existenceJoinRegex
    else:
        bhjThreshold = "-1b"

    assert_cpu_and_gpu_are_equal_collect_with_capture(do_join, existenceJoinRegex,
        conf={
            "spark.sql.adaptive.enabled": aqeEnabled,
            "spark.sql.autoBroadcastJoinThreshold": bhjThreshold,
        })

@ignore_order
@pytest.mark.parametrize('aqeEnabled', [True, False], ids=['aqe:on', 'aqe:off'])
def test_existence_join_in_broadcast_nested_loop_join(spark_tmp_table_factory, aqeEnabled):
    left_table_name = spark_tmp_table_factory.get()
    right_table_name = spark_tmp_table_factory.get()

    def do_join(spark):
        gen = LongGen(min_val=0, max_val=5)

        left_df = binary_op_df(spark, gen)
        left_df.createOrReplaceTempView(left_table_name)
        right_df = binary_op_df(spark, gen)
        right_df.createOrReplaceTempView(right_table_name)

        return spark.sql(("select * "
                          "from {} as l "
                          "where l.a >= 3 "
                          "   or exists (select * from {} as r where l.b < r.b)"
                          ).format(left_table_name, right_table_name))

    capture_regexp = r"GpuBroadcastNestedLoopJoin ExistenceJoin\(exists#[0-9]+\),"
    assert_cpu_and_gpu_are_equal_collect_with_capture(do_join, capture_regexp,
                                                      conf={"spark.sql.adaptive.enabled": aqeEnabled})

@ignore_order
@pytest.mark.parametrize('aqeEnabled', [True, False], ids=['aqe:on', 'aqe:off'])
def test_degenerate_broadcast_nested_loop_existence_join(spark_tmp_table_factory, aqeEnabled):
    left_table_name = spark_tmp_table_factory.get()
    right_table_name = spark_tmp_table_factory.get()

    def do_join(spark):
        gen = LongGen(min_val=0, max_val=5)

        left_df = binary_op_df(spark, gen)
        left_df.createOrReplaceTempView(left_table_name)
        right_df = binary_op_df(spark, gen)
        right_df.createOrReplaceTempView(right_table_name)

        return spark.sql(("select * "
                          "from {} as l "
                          "where l.a >= 3 "
                          "   or exists (select * from {} as r where l.b < l.a)"
                          ).format(left_table_name, right_table_name))

    capture_regexp = r"GpuBroadcastNestedLoopJoin ExistenceJoin\(exists#[0-9]+\),"
    assert_cpu_and_gpu_are_equal_collect_with_capture(do_join, capture_regexp,
                                                      conf={"spark.sql.adaptive.enabled": aqeEnabled})

# Spark 4.0 keeps a sequence predicate in an existence join's condition too. Spark folds
# IF(t.id = t.id, k, 0) to k only after it pulls the correlated predicate out of the subquery, so
# the condition reads only the subquery side and the stream has no columns. A literal outer value
# lets Databricks 17.3 plan the EXISTS as a scalar subquery with no join.
@ignore_order(local=True)
@allow_non_gpu(*non_utc_allow)
@pytest.mark.skipif(not is_spark_400_or_later(),
                    reason='Spark before 4.0 pushes this predicate below the join, SPARK-46707')
@pytest.mark.parametrize('k', [0, 40], ids=idfn)
def test_broadcast_nested_loop_existence_join_one_sided_sequence_condition(
        spark_tmp_table_factory, k):
    outer_table_name = spark_tmp_table_factory.get()
    sub_table_name = spark_tmp_table_factory.get()

    def do_join(spark):
        spark.range(0, 100).createOrReplaceTempView(outer_table_name)
        spark.range(0, 30).selectExpr('CAST(id AS INT) AS b').createOrReplaceTempView(sub_table_name)
        return spark.sql(
            'SELECT EXISTS (SELECT 1 FROM {} AS s '
            'WHERE size(sequence(s.b, 30, 1)) > s.b + IF(t.id = t.id, {}, 0)) AS e '
            'FROM {} AS t'.format(sub_table_name, k, outer_table_name))
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_join,
        conf={'spark.sql.adaptive.enabled': 'false'},
        gpu_plan_assertion=_nested_loop_join_shape('GpuBroadcastNestedLoopJoinExec', True, False,
                                                   True))

# Spark builds an existence join's left side when only the outer table is small enough to
# broadcast.
_existence_join_build_left_conf = {'spark.sql.adaptive.enabled': 'false',
                                   'spark.sql.autoBroadcastJoinThreshold': '1024'}

def _existence_join_build_left(spark_tmp_table_factory, form, predicate):
    outer_table_name = spark_tmp_table_factory.get()
    sub_table_name = spark_tmp_table_factory.get()

    def do_join(spark):
        spark.range(0, 10).selectExpr('CAST(id AS INT) AS a', 'CAST(id % 3 AS INT) AS c') \
            .createOrReplaceTempView(outer_table_name)
        spark.range(0, 1000).selectExpr('CAST(id AS INT) AS b') \
            .createOrReplaceTempView(sub_table_name)
        exists = 'EXISTS (SELECT 1 FROM {} AS s WHERE {})'.format(sub_table_name, predicate)
        if form == 'where':
            return spark.sql('SELECT * FROM {} AS t WHERE t.c > 5 OR {}'.format(
                outer_table_name, exists))
        return spark.sql('SELECT t.a, {} AS e FROM {} AS t'.format(exists, outer_table_name))
    return do_join

# The plugin's iterators take the stream as the outer side, so an existence join building left
# with a condition falls back to the CPU.
@ignore_order(local=True)
@allow_non_gpu('BroadcastExchangeExec', 'BroadcastNestedLoopJoinExec', 'LessThan',
               *non_utc_allow)
@pytest.mark.parametrize('form', ['where', 'select'], ids=idfn)
def test_broadcast_nested_loop_existence_join_build_left_fallback(spark_tmp_table_factory, form):
    if form == 'select' and is_before_spark_340():
        pytest.skip('EXISTS in a select list needs Spark 3.4, SPARK-30220')
    assert_gpu_fallback_collect(
        _existence_join_build_left(spark_tmp_table_factory, form, 's.b < t.a'),
        'BroadcastNestedLoopJoinExec',
        conf=_existence_join_build_left_conf)

# t.a <= t.a folds to a literal true condition, so the existence join building left runs as an
# unconditional join, which stays on the GPU.
@ignore_order(local=True)
@pytest.mark.parametrize('form', ['where', 'select'], ids=idfn)
def test_broadcast_nested_loop_existence_join_build_left_true_condition(
        spark_tmp_table_factory, form):
    if form == 'select' and is_before_spark_340():
        pytest.skip('EXISTS in a select list needs Spark 3.4, SPARK-30220')
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        _existence_join_build_left(spark_tmp_table_factory, form, 't.a <= t.a'),
        conf=_existence_join_build_left_conf,
        gpu_plan_assertion=_nested_loop_join_shape('GpuBroadcastNestedLoopJoinExec', True, True,
                                                   False))

@ignore_order(local=True)
@pytest.mark.parametrize('data_gen', [StringGen(), IntegerGen()], ids=idfn)
@pytest.mark.parametrize("aqe_enabled", [True, False], ids=idfn)
@pytest.mark.parametrize("join_reorder_enabled", [True, False], ids=idfn)
def test_multi_table_hash_join(data_gen, aqe_enabled, join_reorder_enabled):
    def do_join(spark):
        t1 = binary_op_df(spark, data_gen, length=1000)
        t2 = binary_op_df(spark, data_gen, length=800)
        t3 = binary_op_df(spark, data_gen, length=300)
        t4 = binary_op_df(spark, data_gen, length=50)
        return t1.join(t2, t1.a == t2.a, 'Inner') \
                 .join(t3, t2.a == t3.a, 'Inner') \
                 .join(t4, t3.a == t4.a, 'Inner')
    conf = copy_and_update(_hash_join_conf, {
        'spark.sql.adaptive.enabled': aqe_enabled,
        'spark.rapids.sql.optimizer.joinReorder.enabled': join_reorder_enabled,
    })
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=conf)


limited_integral_gens = [byte_gen, ShortGen(max_val=BYTE_MAX), IntegerGen(max_val=BYTE_MAX), LongGen(max_val=BYTE_MAX)]

def hash_join_different_key_integral_types(left_gen, right_gen, join_type):
    def do_join(spark):
        left = unary_op_df(spark, left_gen, length=50)
        right = unary_op_df(spark, right_gen, length=500)
        return left.join(right, left.a == right.a, join_type)
    _all_conf = copy_and_update(_hash_join_conf, {
        "spark.rapids.sql.join.useShuffledSymmetricHashJoin": "true",
        "spark.rapids.sql.join.useShuffledAsymmetricHashJoin": "true",
        "spark.rapids.sql.test.subPartitioning.enabled": True,
        'spark.sql.adaptive.enabled': 'false' # disable AQE as it can change the join type
    })
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=_all_conf)

@validate_execs_in_gpu_plan('GpuShuffledHashJoinExec')
@ignore_order(local=True)
@pytest.mark.parametrize('left_gen', limited_integral_gens, ids=idfn)
@pytest.mark.parametrize('right_gen', limited_integral_gens, ids=idfn)
@pytest.mark.parametrize('join_type', all_non_sized_join_types, ids=idfn)
def test_hash_join_different_key_integral_types_non_sized(left_gen, right_gen, join_type):
    hash_join_different_key_integral_types(left_gen, right_gen, join_type)

@validate_execs_in_gpu_plan('GpuShuffledSymmetricHashJoinExec')
@ignore_order(local=True)
@pytest.mark.parametrize('left_gen', limited_integral_gens, ids=idfn)
@pytest.mark.parametrize('right_gen', limited_integral_gens, ids=idfn)
@pytest.mark.parametrize('join_type', all_symmetric_sized_join_types, ids=idfn)
def test_hash_join_different_key_integral_types_symmetric(left_gen, right_gen, join_type):
    hash_join_different_key_integral_types(left_gen, right_gen, join_type)

@validate_execs_in_gpu_plan('GpuShuffledAsymmetricHashJoinExec')
@ignore_order(local=True)
@pytest.mark.parametrize('left_gen', limited_integral_gens, ids=idfn)
@pytest.mark.parametrize('right_gen', limited_integral_gens, ids=idfn)
@pytest.mark.parametrize('join_type', all_asymmetric_sized_join_types, ids=idfn)
def test_hash_join_different_key_integral_types_asymmetric(left_gen, right_gen, join_type):
    hash_join_different_key_integral_types(left_gen, right_gen, join_type)


bloom_filter_confs = {
    "spark.sql.autoBroadcastJoinThreshold": "1",
    "spark.sql.optimizer.runtime.bloomFilter.applicationSideScanSizeThreshold": 1,
    "spark.sql.optimizer.runtime.bloomFilter.creationSideThreshold": "100GB",
    "spark.sql.optimizer.runtime.bloomFilter.enabled": "true"
}

# Dataproc uses Cast instead of XxHash64 for runtime bloom filter probe keys.
dataproc_bloom_filter_probe_allow = (
    ("Cast",)
    if is_dataproc_runtime() or is_dataproc_serverless_runtime()
    else ()
)

def check_bloom_filter_join(confs, expected_classes, is_multi_column, probe_gen=None):
    def do_join(spark):
        left = spark.range(100000)
        if probe_gen is not None:
            corner_values = list(probe_gen.list_of_special_cases)
            if probe_gen.nullable:
                corner_values.append(None)
            corner_schema = StructType([
                StructField("id", probe_gen.data_type, nullable=probe_gen.nullable)])
            corner_rows = spark.createDataFrame(
                [(value,) for value in corner_values], schema=corner_schema)
            left = left.unionByName(corner_rows)
        if is_multi_column:
            left = left.withColumn("second_id", col("id") % 5)
            right = spark.range(10).withColumn("id2", col("id").cast("string")).withColumn("second_id", col("id") % 5)
            return right.filter("cast(id2 as bigint) % 3 = 0").join(left, (left.id == right.id) & (left.second_id == right.second_id), "inner")
        else:
            right = spark.range(10).withColumn("id2", col("id").cast("string"))
            return right.filter("cast(id2 as bigint) % 3 = 0").join(left, left.id == right.id, "inner")
    all_confs = copy_and_update(bloom_filter_confs, confs)
    assert_cpu_and_gpu_are_equal_collect_with_capture(do_join, expected_classes, conf=all_confs)

@ignore_order(local=True)
@pytest.mark.parametrize("batch_size", ['1g', '1000'], ids=idfn)
@pytest.mark.parametrize("is_multi_column", [False, True], ids=idfn)
@pytest.mark.parametrize("probe_gen", [
    LongGen(special_cases=[LONG_MIN, LONG_MAX, 0, 1, -1])
], ids=idfn)
@pytest.mark.skipif(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/8921")
def test_bloom_filter_join(batch_size, is_multi_column, probe_gen):
    # Runtime bloom-filter rewriting inserts might_contain(...) on the large probe side.
    conf = {"spark.rapids.sql.batchSizeBytes": batch_size}
    check_bloom_filter_join(confs=conf,
                            expected_classes="GpuBloomFilterMightContain,GpuBloomFilterAggregate",
                            is_multi_column=is_multi_column,
                            probe_gen=probe_gen)

@allow_non_gpu(
    "ShuffleExchangeExec", "And", "BloomFilterMightContain", "GetStructField",
    "ScalarSubquery", "XxHash64", "Remainder",
    *dataproc_bloom_filter_probe_allow)
@ignore_order(local=True)
@pytest.mark.parametrize("is_multi_column", [False, True], ids=idfn)
@pytest.mark.skipif(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/8921")
def test_bloom_filter_join_cpu_probe(is_multi_column):
    conf = {"spark.rapids.sql.expression.BloomFilterMightContain": "false"}
    check_bloom_filter_join(confs=conf,
                            expected_classes="BloomFilterMightContain,GpuBloomFilterAggregate",
                            is_multi_column=is_multi_column)

@allow_non_gpu("ObjectHashAggregateExec", "ShuffleExchangeExec")
@ignore_order(local=True)
@pytest.mark.parametrize("is_multi_column", [False, True], ids=idfn)
@pytest.mark.skipif(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/8921")
def test_bloom_filter_join_cpu_build(is_multi_column):
    conf = {"spark.rapids.sql.expression.BloomFilterAggregate": "false"}
    check_bloom_filter_join(confs=conf,
                            expected_classes="GpuBloomFilterMightContain,BloomFilterAggregate",
                            is_multi_column=is_multi_column)

@allow_non_gpu("ObjectHashAggregateExec", "ProjectExec", "ShuffleExchangeExec")
@ignore_order(local=True)
@pytest.mark.parametrize("agg_replace_mode", ["partial", "final"])
@pytest.mark.parametrize("is_multi_column", [False, True], ids=idfn)
@pytest.mark.skipif(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/8921")
def test_bloom_filter_join_split_cpu_build(agg_replace_mode, is_multi_column):
    conf = {"spark.rapids.sql.hashAgg.replaceMode": agg_replace_mode}
    check_bloom_filter_join(confs=conf,
                            expected_classes="GpuBloomFilterMightContain,BloomFilterAggregate,GpuBloomFilterAggregate",
                            is_multi_column=is_multi_column)

@ignore_order(local=True)
@pytest.mark.skipif(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/8921")
def test_bloom_filter_join_with_merge_some_null_filters(spark_tmp_path):
    data_path1 = spark_tmp_path + "/BLOOM_JOIN_DATA1"
    data_path2 = spark_tmp_path + "/BLOOM_JOIN_DATA2"
    with_cpu_session(lambda spark: spark.range(100000).coalesce(1).write.parquet(data_path1))
    with_cpu_session(lambda spark: spark.range(100000).withColumn("id2", col("id").cast("string"))\
                     .coalesce(1).write.parquet(data_path2))
    confs = copy_and_update(bloom_filter_confs,
                            {"spark.sql.files.maxPartitionBytes": "1000"})
    def do_join(spark):
        left = spark.read.parquet(data_path1)
        right = spark.read.parquet(data_path2)
        return right.filter("cast(id2 as bigint) % 3 = 0").join(left, left.id == right.id, "inner")
    assert_gpu_and_cpu_are_equal_collect(do_join, confs)

@ignore_order(local=True)
@pytest.mark.skipif(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/8921")
def test_bloom_filter_join_with_merge_all_null_filters(spark_tmp_path):
    data_path1 = spark_tmp_path + "/BLOOM_JOIN_DATA1"
    data_path2 = spark_tmp_path + "/BLOOM_JOIN_DATA2"
    with_cpu_session(lambda spark: spark.range(100000).write.parquet(data_path1))
    with_cpu_session(lambda spark: spark.range(100000).withColumn("id2", col("id").cast("string")) \
                     .write.parquet(data_path2))
    def do_join(spark):
        left = spark.read.parquet(data_path1)
        right = spark.read.parquet(data_path2)
        return right.filter("cast(id2 as bigint) % 3 = 4").join(left, left.id == right.id, "inner")
    conf = copy_and_update(
        bloom_filter_confs,
        {'spark.sql.adaptive.enabled': 'false'} # disable AQE as it can change the join type
    )
    assert_gpu_and_cpu_are_equal_collect(do_join, conf)


@ignore_order(local=True)
@allow_non_gpu("ProjectExec", "FilterExec", "BroadcastHashJoinExec", "ColumnarToRowExec", "BroadcastExchangeExec", "BatchScanExec")
@pytest.mark.parametrize("disable_build", [True, False])
def test_broadcast_hash_join_fix_fallback_by_inputfile(spark_tmp_path, disable_build):
    data_path_parquet = spark_tmp_path + "/parquet"
    data_path_orc = spark_tmp_path + "/orc"
    # The smaller one (orc) will be the build side (a broadcast)
    with_cpu_session(lambda spark: spark.range(100).write.orc(data_path_orc))
    with_cpu_session(lambda spark: spark.range(10000).withColumn("id2", col("id") + 10)
                     .write.parquet(data_path_parquet))
    def do_join(spark):
        left = spark.read.parquet(data_path_parquet)
        right = spark.read.orc(data_path_orc)
        return left.join(broadcast(right), "id", "inner")\
            .selectExpr("*", "input_file_block_length()")

    if disable_build:
        # To reproduce the error
        # '''
        # java.lang.IllegalStateException: the broadcast must be on the GPU too
        #  	 at com.nvidia.spark.rapids.shims.GpuBroadcastJoinMeta.verifyBuildSideWasReplaced...
        # '''
        scan_name = 'OrcScan'
    else:
        # An additional case that the exec contains the input file expression is not disabled
        # by InputFileBlockRule mistakenly. When the stream side scan runs on CPU, but the
        # build side scan runs on GPU, the InputFileBlockRule will not put the exec on
        # CPU, leading to wrong output.
        scan_name = 'ParquetScan'
    assert_gpu_and_cpu_are_equal_collect(
        do_join,
        conf={"spark.sql.autoBroadcastJoinThreshold": "10M",
              "spark.sql.sources.useV1SourceList": "",
              "spark.rapids.sql.input." + scan_name: False,
              'spark.sql.adaptive.enabled': 'false'} # disable AQE as it can change the join type
    )


@ignore_order(local=True)
@allow_non_gpu("ProjectExec", "BroadcastNestedLoopJoinExec", "ColumnarToRowExec", "BroadcastExchangeExec", "BatchScanExec")
@pytest.mark.parametrize("disable_build", [True, False])
def test_broadcast_nested_join_fix_fallback_by_inputfile(spark_tmp_path, disable_build):
    data_path_parquet = spark_tmp_path + "/parquet"
    data_path_orc = spark_tmp_path + "/orc"
    # The smaller one (orc) will be the build side (a broadcast)
    with_cpu_session(lambda spark: spark.range(50).write.orc(data_path_orc))
    with_cpu_session(lambda spark: spark.range(500).withColumn("id2", col("id") + 10)
                     .write.parquet(data_path_parquet))
    def do_join(spark):
        left = spark.read.parquet(data_path_parquet)
        right = spark.read.orc(data_path_orc)
        return left.crossJoin(broadcast(right)).selectExpr("*", "input_file_block_length()")

    if disable_build:
        # To reproduce the error
        # '''
        # java.lang.IllegalStateException: the broadcast must be on the GPU too
        #  	 at com.nvidia.spark.rapids.shims.GpuBroadcastJoinMeta.verifyBuildSideWasReplaced...
        # '''
        scan_name = 'OrcScan'
    else:
        # An additional case that the exec contains the input file expression is not disabled
        # by InputFileBlockRule mistakenly. When the stream side scan runs on CPU, but the
        # build side scan runs on GPU, the InputFileBlockRule will not put the exec on
        # CPU, leading to wrong output.
        scan_name = 'ParquetScan'
    assert_gpu_and_cpu_are_equal_collect(
        do_join,
        conf={"spark.sql.autoBroadcastJoinThreshold": "-1",
              "spark.sql.sources.useV1SourceList": "",
              "spark.rapids.sql.input." + scan_name: False,
              'spark.sql.adaptive.enabled': 'false'} # disable AQE as it can change the join type
    )

@ignore_order(local=True)
@pytest.mark.parametrize("join_type", ["Inner", "LeftOuter", "RightOuter", "LeftSemi", "LeftAnti"], ids=idfn)
@pytest.mark.parametrize("batch_size", ["500", "1g"], ids=idfn)
def test_distinct_join(join_type, batch_size):
    join_conf = {
        "spark.rapids.sql.batchSizeBytes": batch_size,
    }
    def do_join(spark):
        left_df = spark.range(1024).withColumn("x", f.col("id") + 1)
        right_df = spark.range(768).withColumn("x", f.col("id") + f.col("id"))
        return left_df.join(right_df, ["x"], join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=join_conf)

@validate_execs_in_gpu_plan("GpuShuffledHashJoinExec")
@ignore_order(local=True)
@pytest.mark.inject_oom
@pytest.mark.parametrize("use_condition", [False, True], ids=["EQUI", "CONDITION"])
@pytest.mark.parametrize(
    "build_side", ["left", "right"], ids=["BUILD_LEFT", "BUILD_RIGHT"])
@pytest.mark.parametrize(
    "unmatched_build_rows", [False, True], ids=["ALL_KEYS_MATCH", "SOME_KEYS_UNMATCHED"])
def test_distinct_full_outer_join(build_side, unmatched_build_rows, use_condition):
    join_conf = {
        # The residual addition must use GPU AST; ANSI overflow checks are unsupported there.
        "spark.sql.ansi.enabled": "false",
        "spark.sql.adaptive.enabled": "false",
        "spark.sql.autoBroadcastJoinThreshold": "-1",
        "spark.sql.join.preferSortMergeJoin": "false",
        "spark.sql.shuffle.partitions": "1",
        # Exercise the stream-side iterator across multiple batches.
        "spark.rapids.sql.batchSizeBytes": "1",
        "spark.rapids.sql.join.useShuffledSymmetricHashJoin": "false",
    }

    def do_join(spark):
        if unmatched_build_rows:
            left_rows = [(None, "left_null"), (1, "left_match"),
                         (2, "left_only"), (4, "left_match_2")]
            right_rows = [(None, "right_null"), (1, "right_match"),
                          (3, "right_only"), (4, "right_match_2")]
        else:
            left_rows = [(1, "left_match"), (2, "left_match_2")]
            right_rows = [(1, "right_match"), (2, "right_match_2")]
        left_df = spark.createDataFrame(left_rows, ["join_key", "left_value"])
        right_df = spark.createDataFrame(right_rows, ["join_key", "right_value"])
        if build_side == "left":
            left_df = left_df.hint("SHUFFLE_HASH")
        else:
            right_df = right_df.hint("SHUFFLE_HASH")
        if use_condition:
            # Key 1 matches the equi-join but fails the residual condition.
            condition = ((left_df.join_key == right_df.join_key) &
                         (left_df.join_key + right_df.join_key > 2))
            return left_df.join(right_df, condition, "fullouter")
        return left_df.join(right_df, ["join_key"], "fullouter")

    assert_gpu_and_cpu_are_equal_collect(do_join, conf=join_conf)

@ignore_order(local=True)
@pytest.mark.parametrize("join_type", ["Inner", "FullOuter", "LeftOuter", "RightOuter"], ids=idfn)
@pytest.mark.parametrize("is_left_host_shuffle", [False, True], ids=idfn)
@pytest.mark.parametrize("is_right_host_shuffle", [False, True], ids=idfn)
@pytest.mark.parametrize("is_left_smaller", [False, True], ids=idfn)
@pytest.mark.parametrize("batch_size", ["1024", "1g"], ids=idfn)
def test_sized_join(join_type, is_left_host_shuffle, is_right_host_shuffle,
                    is_left_smaller, batch_size):
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    join_conf = {
        "spark.rapids.sql.join.useShuffledSymmetricHashJoin": "true",
        "spark.rapids.sql.join.useShuffledAsymmetricHashJoin": "true",
        "spark.sql.autoBroadcastJoinThreshold": "1",
        "spark.rapids.sql.batchSizeBytes": batch_size,
        'spark.sql.adaptive.enabled': 'false'
    }
    left_size, right_size = (2048, 1024) if is_left_smaller else (1024, 2048)
    def do_join(spark):
        left_df = gen_df(spark, [
            ("key1", RepeatSeqGen([1, 2, 3, 4, None], data_type=IntegerType())),
            ("ints", int_gen),
            ("key2", RepeatSeqGen([5, 6, 7, None], data_type=LongType())),
            ("floats", float_gen)], left_size)
        right_df = gen_df(spark, [
            ("doubles", double_gen),
            ("key2", RepeatSeqGen([5, 7, None, 8], data_type=LongType())),
            ("shorts", short_gen),
            ("key1", RepeatSeqGen([1, 2, 3, 5, 7, None], data_type=IntegerType()))], right_size)
        # The symmetric join code handles inputs differently based on whether they are coming from
        # host memory or GPU memory. Simple joins produce inputs directly from a shuffle which
        # covers the host memory case. For GPU memory cases, we insert an aggregation to force the
        # respective join input to be from a prior GPU operation in the same stage.
        if not is_left_host_shuffle:
            left_df = left_df.groupBy("key1", "key2").max("ints", "floats")
        if not is_right_host_shuffle:
            right_df = right_df.groupBy("key1", "key2").max("doubles", "shorts")
        return left_df.join(right_df, ["key1", "key2"], join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=join_conf)

@ignore_order(local=True)
@pytest.mark.parametrize("join_type", ["Inner", "FullOuter", "LeftOuter", "RightOuter"], ids=idfn)
@pytest.mark.parametrize("is_left_smaller", [False, True], ids=["LEFT_SMALLER", "RIGHT_SMALLER"])
@pytest.mark.parametrize("is_ast_supported", [False, True], ids=["AST_OFF", "AST_ON"])
@pytest.mark.parametrize("batch_size", ["1024", "1g"], ids=idfn)
def test_sized_join_conditional(join_type, is_ast_supported, is_left_smaller, batch_size):
    if join_type != "Inner" and not is_ast_supported:
        pytest.skip("Only inner joins support a non-AST condition")
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    join_conf = {
        "spark.rapids.sql.join.useShuffledSymmetricHashJoin": "true",
        "spark.rapids.sql.join.useShuffledAsymmetricHashJoin": "true",
        "spark.sql.autoBroadcastJoinThreshold": "1",
        "spark.rapids.sql.batchSizeBytes": batch_size,
        'spark.sql.adaptive.enabled': 'false'
    }
    left_size, right_size = (2048, 1024) if is_left_smaller else (1024, 2048)
    def do_join(spark):
        left_df = gen_df(spark, [
            ("l_key1", RepeatSeqGen([1, 2, 3, 4, None], data_type=IntegerType())),
            ("l_ints", RepeatSeqGen(IntegerGen(), length = 5)),
            ("l_key2", RepeatSeqGen([5, 6, 7, None], data_type=LongType())),
            ("l_floats", float_gen)], left_size)
        right_df = gen_df(spark, [
            ("r_key2", RepeatSeqGen([5, 7, None, 8], data_type=LongType())),
            ("r_ints", RepeatSeqGen(IntegerGen(), length = 3)),
            ("r_key1", RepeatSeqGen([1, 2, 3, 5, 7, None], data_type=IntegerType()))], right_size)
        cond = [left_df.l_key1 == right_df.r_key1, left_df.l_key2 == right_df.r_key2]
        if is_ast_supported:
            cond.append(left_df.l_ints >= right_df.r_ints)
        else:
            # AST does not support logarithm yet
            cond.append(left_df.l_ints >= f.log(right_df.r_ints))
        return left_df.join(right_df, cond, join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=join_conf)


@ignore_order(local=True)
@validate_execs_in_gpu_plan('GpuShuffledAsymmetricHashJoinExec')
@pytest.mark.parametrize(
    'join_strategy', ['AUTO', 'HASH_ONLY', 'INNER_HASH_WITH_POST', 'INNER_SORT_WITH_POST'], ids=idfn)
def test_right_outer_join_root_boolean_condition(join_strategy):
    join_conf = {
        'spark.sql.adaptive.enabled': 'false',
        'spark.sql.autoBroadcastJoinThreshold': '-1',
        'spark.sql.shuffle.partitions': '2',
        'spark.rapids.sql.join.useShuffledAsymmetricHashJoin': 'true',
        'spark.rapids.sql.join.strategy': join_strategy,
        'spark.rapids.sql.join.buildSide': 'FIXED',
    }

    def do_join(spark):
        source = spark.createDataFrame([
            (1, True),
            (2, False),
            (3, True),
            (None, True),
        ], 'c_customer_sk INT, _update BOOLEAN').alias('source')
        target = spark.createDataFrame([
            (1, 100, True),
            (2, 200, True),
            (3, 300, False),
            (None, 400, True),
        ], 'c_customer_sk INT, surrogate_key INT, is_current BOOLEAN').alias('target')
        condition = (source['c_customer_sk'].eqNullSafe(target['c_customer_sk']) &
                     source['_update'] & target['is_current'])
        return source.hint('SHUFFLE_HASH').join(target, condition, 'RightOuter') \
            .select(source['c_customer_sk'].alias('source_key'), source['_update'],
                    target['c_customer_sk'].alias('target_key'), target['surrogate_key'],
                    target['is_current'])

    assert_gpu_and_cpu_are_equal_collect(do_join, conf=join_conf)


@ignore_order(local=True)
@validate_execs_in_gpu_plan('GpuShuffledSymmetricHashJoinExec')
@pytest.mark.parametrize(
    'join_strategy', ['AUTO', 'HASH_ONLY', 'INNER_HASH_WITH_POST', 'INNER_SORT_WITH_POST'], ids=idfn)
def test_full_outer_join_root_boolean_condition(join_strategy):
    join_conf = {
        'spark.sql.adaptive.enabled': 'false',
        'spark.sql.autoBroadcastJoinThreshold': '-1',
        'spark.sql.shuffle.partitions': '2',
        'spark.rapids.sql.join.useShuffledSymmetricHashJoin': 'true',
        'spark.rapids.sql.join.strategy': join_strategy,
        'spark.rapids.sql.join.buildSide': 'FIXED',
    }

    def do_join(spark):
        source = spark.createDataFrame([
            (0, False),
        ], 'customer_key LONG, _update BOOLEAN').alias('source')
        target = spark.createDataFrame([
            (0, True),
        ], 'customer_key LONG, _target_row_present_ BOOLEAN').alias('target')
        condition = ((source['customer_key'] == target['customer_key']) &
                     source['_update'])
        return source.join(target, condition, 'FullOuter') \
            .select(source['customer_key'].alias('source_key'), source['_update'],
                    target['customer_key'].alias('target_key'),
                    target['_target_row_present_'])

    assert_gpu_and_cpu_are_equal_collect(do_join, conf=join_conf)


@pytest.mark.parametrize("join_type", ["LeftOuter", "RightOuter"], ids=idfn)
@pytest.mark.parametrize("is_left_replicated", [False, True], ids=["LEFT_REPLICATED_OFF", "LEFT_REPLICATED_ON"])
@pytest.mark.parametrize("is_conditional", [False, True], ids=["CONDITIONAL_OFF", "CONDITIONAL_ON"])
@pytest.mark.parametrize("is_outer_side_small", [False, True], ids=["OUTER_LARGER_SIDE", "OUTER_SMALLER_SIDE"])
def test_sized_join_high_key_replication(join_type, is_left_replicated, is_conditional,
                                         is_outer_side_small):
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    join_conf = {
        "spark.rapids.sql.join.useShuffledSymmetricHashJoin": "true",
        "spark.rapids.sql.join.useShuffledAsymmetricHashJoin": "true",
        "spark.sql.autoBroadcastJoinThreshold": "1",
        'spark.sql.adaptive.enabled': 'false'
    }
    left_size, right_size = (30000, 40000)
    left_key_gen, right_key_gen = (
        RepeatSeqGen([1, 2, 3, 4, 5, 6, 7, None], data_type=IntegerType()),
        RepeatSeqGen([1, None], data_type=IntegerType()))
    if is_left_replicated:
        left_key_gen, right_key_gen = (right_key_gen, left_key_gen)
    if is_outer_side_small:
        join_conf["spark.rapids.sql.batchSizeBytes"] = "131072"
        if join_type == "LeftOuter":
            left_size = 100
        else:
            right_size = 100
    def do_join(spark):
        left_df = gen_df(spark, [
            ("key1", left_key_gen),
            ("ints", RepeatSeqGen(IntegerGen(), length = 5)),
            ("floats", float_gen)], left_size)
        right_df = gen_df(spark, [
            ("ints2", int_gen),
            ("key2", right_key_gen)], right_size)
        cond = [left_df.key1 == right_df.key2]
        if is_conditional:
            cond.append(left_df.ints >= right_df.ints2)
        return left_df.join(right_df, cond, join_type)
    assert_gpu_and_cpu_row_counts_equal(do_join, conf=join_conf)

@ignore_order(local=True)
@pytest.mark.parametrize("join_type", ["Inner", "LeftOuter", "RightOuter", "LeftSemi", "LeftAnti"], ids=idfn)
@pytest.mark.parametrize("threshold", [0.0, 0.75, 1.0, 2.0], ids=["THRESHOLD_0.0", "THRESHOLD_0.75", "THRESHOLD_1.0", "THRESHOLD_2.0"])
@pytest.mark.parametrize("batch_size", ["1m", "1g"], ids=idfn)
def test_join_gatherer_size_estimate_threshold(join_type, threshold, batch_size):
    """Test that different gatherer size estimate thresholds work correctly and don't crash."""
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    join_conf = {
        "spark.rapids.sql.join.gatherer.sizeEstimateThreshold": str(threshold),
        "spark.rapids.sql.batchSizeBytes": batch_size,
        'spark.sql.adaptive.enabled': 'false'
    }
    # This join explodes but should only produce a small output (about 210,125 rows)
    # We need to use a variable width type to make the specific heuristic kick in.
    def do_join(spark):
        left_df, right_df = create_df(spark, StructGen([
            ("a", RepeatSeqGen([1, 2, 3, 4, None], data_type=IntegerType())),
            ("b", RepeatSeqGen(StringGen(pattern="[abc]{1,5}"), length = 5))], nullable=False), 1024, 1024)
        return left_df.join(right_df, left_df.a == right_df.r_a, join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=join_conf)


@ignore_order(local=True)
@pytest.mark.parametrize("join_type", ["Inner", "LeftOuter", "RightOuter"], ids=idfn)
@pytest.mark.parametrize("build_side", ["AUTO", "FIXED", "SMALLEST"], ids=idfn)
@pytest.mark.parametrize("is_left_smaller", [True, False], ids=["LEFT_SMALLER", "RIGHT_SMALLER"])
def test_join_build_side_selection(join_type, build_side, is_left_smaller):
    """Test that different build side selection strategies work correctly."""
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    join_conf = {
        "spark.rapids.sql.join.buildSide": build_side,
        "spark.rapids.sql.join.useShuffledSymmetricHashJoin": "true",
        "spark.rapids.sql.join.useShuffledAsymmetricHashJoin": "true",
        "spark.sql.autoBroadcastJoinThreshold": "1",
        'spark.sql.adaptive.enabled': 'false'
    }
    left_size, right_size = (512, 2048) if is_left_smaller else (2048, 512)
    def do_join(spark):
        left_df = gen_df(spark, [
            ("l_key", RepeatSeqGen([1, 2, 3, 4, None], data_type=IntegerType())),
            ("l_ints", int_gen),
        ], left_size)
        right_df = gen_df(spark, [
            ("r_key", RepeatSeqGen([1, 2, 3, 4, None], data_type=IntegerType())),
            ("r_ints", int_gen),
        ], right_size)
        return left_df.join(right_df, left_df.l_key == right_df.r_key, join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=join_conf)


@ignore_order(local=True)
@pytest.mark.parametrize("join_type", ["Inner"], ids=idfn)
@pytest.mark.parametrize("build_side", ["AUTO", "FIXED", "SMALLEST"], ids=idfn)
@pytest.mark.parametrize("is_left_smaller", [True, False], ids=["LEFT_SMALLER", "RIGHT_SMALLER"])
def test_join_build_side_selection_conditional(join_type, build_side, is_left_smaller):
    """Test build side selection with conditional (AST) joins."""
    join_conf = {
        "spark.rapids.sql.join.buildSide": build_side,
        "spark.rapids.sql.join.useShuffledSymmetricHashJoin": "true",
        "spark.rapids.sql.join.useShuffledAsymmetricHashJoin": "true",
        "spark.sql.autoBroadcastJoinThreshold": "1",
    }
    left_size, right_size = (512, 2048) if is_left_smaller else (2048, 512)
    def do_join(spark):
        left_df = gen_df(spark, [
            ("l_key", RepeatSeqGen([1, 2, 3, 4, None], data_type=IntegerType())),
            ("l_ints", RepeatSeqGen(IntegerGen(), length=5)),
        ], left_size)
        right_df = gen_df(spark, [
            ("r_key", RepeatSeqGen([1, 2, 3, 4, None], data_type=IntegerType())),
            ("r_ints", RepeatSeqGen(IntegerGen(), length=5)),
        ], right_size)
        # Use an AST-supported inequality condition (comparing integers)
        return left_df.join(right_df, 
            (left_df.l_key == right_df.r_key) & (left_df.l_ints < right_df.r_ints), 
            join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=join_conf)


@ignore_order(local=True)
@pytest.mark.parametrize("join_type", ["Inner", "FullOuter"], ids=idfn)
@pytest.mark.parametrize("build_side", ["AUTO", "FIXED", "SMALLEST"], ids=idfn)
@pytest.mark.parametrize("batch_size", ["1024", "1g"], ids=idfn)
def test_join_build_side_selection_symmetric(join_type, build_side, batch_size):
    """Test build side selection for symmetric joins with different batch sizes."""
    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    join_conf = {
        "spark.rapids.sql.join.buildSide": build_side,
        "spark.rapids.sql.join.useShuffledSymmetricHashJoin": "true",
        "spark.sql.autoBroadcastJoinThreshold": "1",
        "spark.rapids.sql.batchSizeBytes": batch_size,
        'spark.sql.adaptive.enabled': 'false'
    }
    left_size, right_size = (1024, 2048)
    def do_join(spark):
        left_df = gen_df(spark, [
            ("key1", RepeatSeqGen([1, 2, 3, 4, None], data_type=IntegerType())),
            ("ints", int_gen),
        ], left_size)
        right_df = gen_df(spark, [
            ("key1", RepeatSeqGen([1, 2, 3, 4, None], data_type=IntegerType())),
            ("ints", int_gen),
        ], right_size)
        return left_df.join(right_df, ["key1"], join_type)
    assert_gpu_and_cpu_are_equal_collect(do_join, conf=join_conf)


@ignore_order(local=True)
@pytest.mark.parametrize("join_type", ["LeftOuter", "RightOuter"], ids=idfn)
def test_join_degenerate_outer(join_type):
    # A degenerate join shows up with one side of the join (build or probe) has no columns
    # This can happen when a condition only deals with a single side of the join.
    # and the other side has no columns (only rows), because none of the columns
    # are output. The empty side must be the oposite of the condition side, or there
    # would be at least one column output by the join (the condition column).
    if join_type == "LeftOuter":
        empty_side = "right"
        condition_side = "left"
    else:
        # RightOuter
        empty_side = "left"
        condition_side = "right"
    left_size, right_size = (100, 100)
    def do_join(spark):
        left_df = gen_df(spark, [("l_key", RepeatSeqGen([1, 2, 3, 4, None], data_type=IntegerType())), 
          ("l_value", IntegerGen())], left_size)
        right_df = gen_df(spark, [("r_key", RepeatSeqGen([1, 2, 3, 4, None], data_type=IntegerType())),
          ("r_value", IntegerGen())], right_size)
        if condition_side == "left":
            cond = [left_df.l_key.cast("boolean")]
        else:
            cond = [right_df.r_key.cast("boolean")]
        temp_df = left_df.join(right_df, cond, join_type)
        if empty_side == "right":
            return temp_df.selectExpr("l_key", "l_value")
        else:
            return temp_df.selectExpr("r_key", "r_value")
    assert_gpu_and_cpu_are_equal_collect(do_join)


@ignore_order(local=True)
# Only rows-only and payload broadcast cases need the extra driverless/shuffle lane.
@pytest.mark.parametrize('join_type,strategy,projection,enabled,expected_output', [
    pytest.param('inner', 'broadcast', 'count(*)', True, [], marks=shuffle_test),
    ('inner', 'broadcast', 'count(*)', False, ['l_key', 'r_key']),
    pytest.param('inner', 'broadcast', 'l_value', True, ['l_value'], marks=shuffle_test),
    ('left_outer', 'broadcast', 'sum(r_value)', True, ['r_value']),
    ('right_outer', 'shuffle', 'sum(l_value)', True, ['l_value']),
    ('full_outer', 'shuffle', 'sum(r_value)', True, ['r_value']),
    ('full_outer', 'shuffle', 'count(*)', True, []),
    ('left_semi', 'shuffle', 'count(*)', True, []),
    ('left_anti', 'shuffle', 'sum(l_value)', True, ['l_value']),
], ids=['broadcast-count', 'disabled', 'conditional-project', 'left-outer', 'right-outer',
        'full-outer', 'full-outer-count', 'semi', 'anti'])
@pytest.mark.parametrize('aqe', ['false', 'true'])
def test_hash_join_output_gather_pruning(
        join_type, strategy, projection, enabled, expected_output, aqe, spark_tmp_path):
    conf = {
        'spark.sql.adaptive.enabled': aqe,
        'spark.sql.autoBroadcastJoinThreshold': '-1',
        'spark.cudf.sql.join.optimizeColumnGather': str(enabled).lower(),
        'spark.rapids.sql.driverlessBroadcast.enabled': 'true',
    }

    def do_join(spark):
        # Keep payloads independent of the keys: Spark can move a computed payload
        # above a semi/anti join, changing which columns the join needs to emit.
        left = gen_df(spark, [
            ('l_key', RepeatSeqGen(list(range(12)), data_type=LongType())),
            ('l_value', RepeatSeqGen([i * 3 for i in range(12)], data_type=LongType()))
        ], length=12, num_slices=2)
        right = gen_df(spark, [
            ('r_key', RepeatSeqGen(list(range(5, 17)), data_type=LongType())),
            ('r_value', RepeatSeqGen([i * 7 for i in range(5, 17)], data_type=LongType()))
        ], length=12, num_slices=2)
        # File scans also keep Spark 3.3 AQE from retaining a CPU exchange above an RDD scan.
        left.write.mode('overwrite').parquet(spark_tmp_path + '/left')
        right.write.mode('overwrite').parquet(spark_tmp_path + '/right')
        left = spark.read.parquet(spark_tmp_path + '/left')
        right = spark.read.parquet(spark_tmp_path + '/right')
        if strategy == 'broadcast':
            right = broadcast(right)
        else:
            left = left.hint('shuffle_hash')
        condition = left.l_key == right.r_key
        if projection == 'l_value':
            condition = condition & (left.l_value < right.r_value)
        return left.join(right, condition, join_type).selectExpr(projection)

    def check_join_output(_, gpu_plan):
        joins = [node for node in collect_plan_nodes(gpu_plan, include_wrapped=True)
                 if node.getClass().getSimpleName().startswith('Gpu')
                 and node.getClass().getSimpleName().endswith('HashJoinExec')]
        assert len(joins) == 1, str(gpu_plan)
        if strategy == 'broadcast' and not is_databricks_runtime():
            startup = get_spark_i_know_what_i_am_doing().sparkContext.getConf()
            if startup.get('spark.shuffle.manager', '').endswith('RapidsShuffleManager') and \
                    _get_plugin_conf(startup, 'spark.cudf.shuffle.mode', 'MULTITHREADED').upper() == 'UCX':
                assert joins[0].getClass().getSimpleName() == \
                    'GpuDriverlessBroadcastHashJoinExec', str(gpu_plan)
        output = joins[0].output()
        assert [output.apply(i).name() for i in range(output.size())] == expected_output, str(gpu_plan)

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_join, conf=conf, require_non_empty=True, gpu_plan_assertion=check_join_output)


@ignore_order(local=True)
# Keep one case per pruning risk; the main test above already covers AQE on/off.
@pytest.mark.parametrize('join_type,strategy,scenario,projection,expected_output,aqe', [
    ('inner', 'broadcast', 'self', 'r_value', ['r_value'], 'false'),
    ('inner', 'shuffle', 'self', 'r_value, l_value, r_value', ['l_value', 'r_value'], 'true'),
    ('inner', 'broadcast', 'residual', 'count(*)', [], 'false'),
    ('inner', 'shuffle', 'null-safe', 'r_value', ['r_value'], 'false'),
    ('full_outer', 'shuffle', 'filter', 'count(*)', ['l_guard', 'r_guard'], 'false'),
    ('full_outer', 'shuffle', 'distinct', 'count(*)', [], 'false'),
    ('left_outer', 'sized', 'nested', 'r_value', ['r_value'], 'false'),
    ('full_outer', 'sized', 'nested', 'r_value', ['r_value'], 'false'),
], ids=['self-right', 'self-reordered-aqe', 'residual-count', 'null-safe',
        'filter-count', 'distinct-full-count', 'nested-asymmetric', 'nested-symmetric'])
def test_hash_join_output_gather_pruning_edges(
        join_type, strategy, scenario, projection, expected_output, aqe, spark_tmp_path):
    conf = {
        'spark.sql.adaptive.enabled': aqe,
        'spark.sql.autoBroadcastJoinThreshold': '-1',
        'spark.sql.shuffle.partitions': '1',
        'spark.sql.ansi.enabled': 'false',
        'spark.rapids.sql.batchSizeBytes': '100',
        'spark.rapids.sql.join.useShuffledSymmetricHashJoin': str(strategy == 'sized').lower(),
        'spark.rapids.sql.join.useShuffledAsymmetricHashJoin': str(strategy == 'sized').lower(),
    }

    def do_join(spark):
        left = gen_df(spark, [
            ('l_key', RepeatSeqGen([None, 1, 2, 3, 4] if scenario == 'distinct'
                                   else [None, 1, 1, 2, 4], data_type=LongType())),
            ('l_value', RepeatSeqGen([[1], None, [2, 3], [], [4]],
                                    data_type=ArrayType(LongType())) if scenario == 'nested'
             else RepeatSeqGen(['a', None, 'ccc', 'dddd', 'ee'], data_type=StringType())),
            ('l_guard', RepeatSeqGen([0, 1, 2, 3, 4], data_type=LongType()))
        ], length=5, num_slices=2)
        left.write.mode('overwrite').parquet(spark_tmp_path + '/left')
        left = spark.read.parquet(spark_tmp_path + '/left')
        if scenario == 'self':
            right = left.selectExpr('l_key as r_key', 'l_value as r_value', 'l_guard as r_guard')
        else:
            right = gen_df(spark, [
                ('r_key', RepeatSeqGen([None, 1, 2, 3, 5] if scenario == 'distinct'
                                       else [None, 1, 1, 3, 5], data_type=LongType())),
                ('r_value', RepeatSeqGen([[5, 6], [], None, [7], [8]],
                                        data_type=ArrayType(LongType())) if scenario == 'nested'
                 else RepeatSeqGen(['vv', 'www', None, 'x', 'yyyy'], data_type=StringType())),
                ('r_guard', RepeatSeqGen([4, 3, 2, 1, 0], data_type=LongType()))
            ], length=5, num_slices=2)
            right.write.mode('overwrite').parquet(spark_tmp_path + '/right')
            right = spark.read.parquet(spark_tmp_path + '/right')
        if strategy == 'broadcast':
            right = broadcast(right)
        else:
            if join_type == 'left_outer':
                right = right.hint('shuffle_hash')
            else:
                left = left.hint('shuffle_hash')
        if scenario == 'self':
            # Different matching keys make selecting the wrong side observable.
            condition = left.l_key + 1 == right.r_key
        elif scenario == 'null-safe':
            condition = left.l_key.eqNullSafe(right.r_key)
        else:
            condition = left.l_key == right.r_key
        if scenario == 'residual':
            condition = condition & (left.l_guard < right.r_guard)
        joined = left.join(right, condition, join_type)
        if scenario == 'filter':
            joined = joined.filter(left.l_guard.isNull() | right.r_guard.isNull())
        return joined.selectExpr(projection.split(', '))

    def check_join_output(_, gpu_plan):
        joins = [node for node in collect_plan_nodes(gpu_plan, include_wrapped=True)
                 if node.getClass().getSimpleName().startswith('Gpu')
                 and node.getClass().getSimpleName().endswith('HashJoinExec')]
        assert len(joins) == 1, str(gpu_plan)
        join_class = joins[0].getClass().getSimpleName()
        if strategy == 'broadcast':
            assert join_class in ('GpuBroadcastHashJoinExec',
                                  'GpuDriverlessBroadcastHashJoinExec'), str(gpu_plan)
        elif strategy == 'sized':
            expected_class = ('GpuShuffledSymmetricHashJoinExec' if join_type == 'full_outer'
                              else 'GpuShuffledAsymmetricHashJoinExec')
            assert join_class == expected_class, str(gpu_plan)
        else:
            assert join_class == 'GpuShuffledHashJoinExec', str(gpu_plan)
        output = joins[0].output()
        assert [output.apply(i).name() for i in range(output.size())] == expected_output, str(gpu_plan)

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_join, conf=conf, require_non_empty=True, gpu_plan_assertion=check_join_output)


@ignore_order(local=True)
@pytest.mark.parametrize('strategy,scenario', [
    ('broadcast', 'filter-count'),
    ('shuffle', 'literal-distinct'),
])
def test_hash_join_pruned_rows_only_consumers(strategy, scenario, spark_tmp_path):
    conf = {
        'spark.sql.adaptive.enabled': 'false',
        'spark.sql.autoBroadcastJoinThreshold': '-1',
        'spark.sql.shuffle.partitions': '1',
        'spark.cudf.sql.join.optimizeColumnGather': 'true',
        'spark.rapids.sql.metrics.level': 'DEBUG',
        'spark.rapids.sql.test.overrides.splitUntilSize': '1024',
    }

    def query(spark):
        left = gen_df(spark, [('l_key', RepeatSeqGen(list(range(8)),
                      data_type=LongType()))], length=256, num_slices=1)
        right = gen_df(spark, [('r_key', RepeatSeqGen(list(range(8)),
                       data_type=LongType()))], length=32, num_slices=1)
        left.write.mode('overwrite').parquet(spark_tmp_path + '/left')
        right.write.mode('overwrite').parquet(spark_tmp_path + '/right')
        left = spark.read.parquet(spark_tmp_path + '/left')
        right = spark.read.parquet(spark_tmp_path + '/right')
        if strategy == 'broadcast':
            right = broadcast(right)
        else:
            left = left.hint('shuffle_hash')
        joined = left.join(right, left.l_key == right.r_key)
        if scenario == 'filter-count':
            # Keep a nondeterministic filter above the join without depending on RNG parity.
            return joined.filter('rand(7) < 2').selectExpr('count(*)')
        return joined.selectExpr("'abcdefghijklmnopqrstuvwxyz' AS label").distinct()

    def check_output(_, plan):
        nodes = collect_plan_nodes(plan, include_wrapped=True)
        joins = [n for n in nodes if n.getClass().getSimpleName().startswith('Gpu')
                 and n.getClass().getSimpleName().endswith('HashJoinExec')]
        assert len(joins) == 1, str(plan)
        assert joins[0].output().size() == 0, str(plan)
        if scenario == 'filter-count':
            assert any(n.getClass().getSimpleName() == 'GpuFilterExec' for n in nodes), str(plan)
        else:
            splits = [n.metrics().apply('NUM_PRE_SPLITS').value() for n in nodes
                      if n.metrics().contains('NUM_PRE_SPLITS')]
            assert sum(splits) > 0, str(plan)

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        query, conf=conf, require_non_empty=True, gpu_plan_assertion=check_output)


@ignore_order(local=True)
@pytest.mark.parametrize('join_type', ['left_outer', 'right_outer'])
def test_hash_join_pruning_sized_outer_build_reversal(join_type, spark_tmp_path):
    target_size = 1024
    conf = {
        'spark.sql.adaptive.enabled': 'false',
        'spark.sql.autoBroadcastJoinThreshold': '-1',
        'spark.sql.shuffle.partitions': '1',
        'spark.rapids.sql.batchSizeBytes': str(target_size),
        'spark.rapids.sql.join.useShuffledAsymmetricHashJoin': 'true',
        'spark.rapids.sql.metrics.level': 'DEBUG',
    }

    def query(spark):
        small = gen_df(spark, [
            ('small_key', RepeatSeqGen([0, 1, 2, 3, 99], data_type=LongType())),
            ('small_value', RepeatSeqGen([11, 22, 33, 44, 55], data_type=LongType())),
        ], length=5, num_slices=1)
        large = gen_df(spark, [
            ('large_key', RepeatSeqGen(list(range(8)), data_type=LongType())),
            ('large_value', RepeatSeqGen(list(range(100, 116)), data_type=LongType())),
        ], length=5000, num_slices=1)
        small.write.mode('overwrite').parquet(spark_tmp_path + '/small')
        large.write.mode('overwrite').parquet(spark_tmp_path + '/large')
        small = spark.read.parquet(spark_tmp_path + '/small')
        large = spark.read.parquet(spark_tmp_path + '/large')
        if join_type == 'left_outer':
            joined = small.join(large.hint('shuffle_hash'),
                                small.small_key == large.large_key, join_type)
        else:
            joined = large.hint('shuffle_hash').join(small,
                                small.small_key == large.large_key, join_type)
        return joined.select('small_value', 'large_value')

    def check_reversal(_, plan):
        joins = [n for n in collect_plan_nodes(plan, include_wrapped=True)
                 if n.getClass().getSimpleName() == 'GpuShuffledAsymmetricHashJoinExec']
        assert len(joins) == 1, str(plan)
        join = joins[0]
        output = join.output()
        expected = (['small_value', 'large_value'] if join_type == 'left_outer'
                    else ['large_value', 'small_value'])
        assert [output.apply(i).name() for i in range(output.size())] == expected, str(plan)
        # The natural build input has 5000 rows and cannot fit. A single partition and
        # a sub-target build size establish that execution flipped to the five-row side.
        build_bytes = join.metrics().apply('buildDataSize').value()
        assert 0 < build_bytes <= target_size, str(plan)

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        query, conf=conf, require_non_empty=True, gpu_plan_assertion=check_reversal)


# Struct keys with different field names should fall back to CPU
# https://github.com/NVIDIA/spark-rapids/issues/13100
@ignore_order(local=True)
@allow_non_gpu('BroadcastExchangeExec', 'BroadcastHashJoinExec', 'ShuffleExchangeExec',
               'ShuffledHashJoinExec', 'SortMergeJoinExec', 'EqualTo')
@pytest.mark.skipif(not is_spark_400_or_later(),
                    reason="SPARK-51738 relaxed struct field name matching only in Spark 4.0+")
@pytest.mark.parametrize('join_type', ['Inner', 'LeftOuter', 'RightOuter', 'LeftSemi', 'LeftAnti'], ids=idfn)
def test_hash_join_struct_keys_different_field_names_fallback(join_type):
    """
    Test that joins with struct keys having different field names fall back to CPU.

    Spark 4.0+ (SPARK-51738) allows struct comparisons where field names differ but types match.
    The GPU implementation currently requires matching field names, so we fall back to CPU.
    This test ensures no crash occurs and results are correct.
    """
    def do_join(spark):
        # Create left table with struct key having field names 'a' and 'b'
        left_df = spark.range(1, 5).selectExpr(
            "id as left_id",
            "struct(id as a, id * 10 as b) as key"
        )
        # Create right table with struct key having field names 'x' and 'y'
        # (different names but same types)
        right_df = spark.range(2, 6).selectExpr(
            "id as right_id",
            "struct(id as x, id * 10 as y) as key"
        )
        return left_df.join(right_df, left_df.key == right_df.key, join_type)

    # The join should fall back to CPU due to different struct field names
    assert_gpu_fallback_collect(
        do_join,
        'BroadcastHashJoinExec',
        conf={'spark.sql.adaptive.enabled': 'false'}  # disable AQE as it can change the join type
    )
