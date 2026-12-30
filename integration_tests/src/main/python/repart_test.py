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

from asserts import assert_cpu_and_gpu_are_equal_collect_with_capture, assert_gpu_and_cpu_are_equal_collect, assert_gpu_and_cpu_error, assert_gpu_fallback_collect, collect_plan_nodes, plan_metric
from spark_session import (is_before_spark_320, is_databricks_version,
                           is_spark_411_or_later, is_spark_500_or_later,
                           with_cpu_session)
from conftest import is_not_utc
from data_gen import *
from marks import ignore_order, allow_non_gpu, shuffle_test
import pyspark.sql.functions as f

# 4 level nested struct
# each level has a different number of children to avoid a bug in spark < 3.1
nested_struct = StructGen([
    ['child0', StructGen([
        ['child0', StructGen([
            ['child0', StructGen([
                ['child0', DecimalGen(7, 2)],
                ['child1', BooleanGen()],
                ['child2', BooleanGen()],
                ['child3', BooleanGen()]
            ])],
            ['child1', BooleanGen()],
            ['child2', BooleanGen()]
        ])],
        ['child1', BooleanGen()]
    ])]])

# map generators without ArrayType value, since Union on ArrayType is not supported
map_gens = [simple_string_to_string_map_gen,
            MapGen(RepeatSeqGen(IntegerGen(nullable=False), 10), long_gen, max_length=10),
            MapGen(BooleanGen(nullable=False), boolean_gen, max_length=2),
            MapGen(StringGen(pattern='key_[0-9]', nullable=False), simple_string_to_string_map_gen),
            MapGen(
                LongGen(nullable=False),
                MapGen(
                    DecimalGen(7, 2, nullable=False),
                    MapGen(
                        IntegerGen(nullable=False),
                        StringGen(pattern='value_[0-9]', nullable=False),
                        max_length=4),
                    max_length=7),
                max_length=5)]

struct_of_maps = StructGen([['child0', BooleanGen()]] + [
    ['child%d' % (i + 1), gen] for i, gen in enumerate(map_gens)])

@pytest.mark.parametrize('data_gen', [pytest.param((StructGen([['child0', DecimalGen(7, 2)]]),
                                                    StructGen([['child1', IntegerGen()]]))),
                                      # left_struct(child0 = 4 level nested struct, child1 = Int)
                                      # right_struct(child0 = 4 level nested struct, child1 = missing)
                                      (StructGen([['child0', StructGen([['child0', StructGen([['child0', StructGen([['child0',
                                                             StructGen([['child0', DecimalGen(7, 2)]])]])]])]])], ['child1', IntegerGen()]], nullable=False),
                                       StructGen([['child0', StructGen([['child0', StructGen([['child0', StructGen([['child0',
                                                            StructGen([['child0', DecimalGen(7, 2)]])]])]])]])]], nullable=False)),
                                      # left_struct(child0 = 4 level nested struct, child1=missing)
                                      # right_struct(child0 = missing struct, child1 = Int)
                                      (StructGen([['child0', StructGen([['child0', StructGen([['child0', StructGen([['child0',
                                                             StructGen([['child0', DecimalGen(7, 2)]])]])]])]])]], nullable=False),
                                       StructGen([['child1', IntegerGen()]], nullable=False)),
                                      (StructGen([['child0', DecimalGen(7, 2)]], nullable=False),
                                       StructGen([['child1', IntegerGen()]], nullable=False)),
                                      # left_struct(child0 = Map[String, String], child1 = missing map)
                                      # right_struct(child0 = missing map, child1 = Map[Boolean, Boolean])
                                      (StructGen([['child0', simple_string_to_string_map_gen]], nullable=False),
                                       StructGen([['child1', MapGen(BooleanGen(nullable=False), boolean_gen)]], nullable=False))], ids=idfn)
# This tests the union of DF of structs with different types of cols as long as the struct itself
# isn't null. This is a limitation in cudf because we don't support nested types as literals
def test_union_struct_missing_children(data_gen):
    left_gen, right_gen = data_gen
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : binary_op_df(spark, left_gen).unionByName(binary_op_df(
            spark, right_gen), True))

@pytest.mark.parametrize('data_gen', all_gen + map_gens + array_gens_sample +
                                     [all_basic_struct_gen,
                                      StructGen([['child0', DecimalGen(7, 2)]]),
                                      nested_struct,
                                      struct_of_maps], ids=idfn)
# This tests union of two DFs of two cols each. The types of the left col and right col is the same
def test_union(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : binary_op_df(spark, data_gen).union(binary_op_df(spark, data_gen)))

@pytest.mark.parametrize('data_gen', all_gen + map_gens + array_gens_sample +
                                     [all_basic_struct_gen,
                                      StructGen([['child0', DecimalGen(7, 2)]]),
                                      nested_struct,
                                      struct_of_maps], ids=idfn)
# This tests union of two DFs of two cols each. The types of the left col and right col is the same
def test_unionAll(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : binary_op_df(spark, data_gen).unionAll(binary_op_df(spark, data_gen)))

@pytest.mark.parametrize('data_gen', all_gen + map_gens + array_gens_sample +
                                     [all_basic_struct_gen,
                                      pytest.param(all_basic_struct_gen),
                                      pytest.param(StructGen([[ 'child0', DecimalGen(7, 2)]])),
                                      nested_struct,
                                      StructGen([['child0', StructGen([['child0', StructGen([['child0', StructGen([['child0',
                                                            StructGen([['child0', DecimalGen(7, 2)]])]])]])]])], ['child1', IntegerGen()]]),
                                      struct_of_maps], ids=idfn)
# This tests the union of two DFs of structs with missing child column names. The missing child
# column will be replaced by nulls in the output DF. This is a feature added in 3.1+
def test_union_by_missing_col_name(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark : binary_op_df(spark, data_gen).withColumnRenamed("a", "x")
                                .unionByName(binary_op_df(spark, data_gen).withColumnRenamed("a",
                                                                                             "y"), True))


# the first number ('1' and '2') is the nest level
# the second number ('one' and 'two') is the fields number in the struct
base_one = (ArrayGen(StructGen([["ba", StringGen()]]), 1, 1), ArrayGen(StructGen([["bb", StringGen()]]), 1, 1))
base_two = (ArrayGen(StructGen([["ba", StringGen()], ["bb", StringGen()]]), 1, 1), ArrayGen(StructGen([["bb", StringGen()], ["ba", StringGen()]]), 1, 1))
nest_1_one = (StructGen([('b', base_one[0])]), StructGen([('b', base_one[1])]))
nest_1_two = (StructGen([('b', base_two[0])]), StructGen([('b', base_two[1])]))
nest_2_one = (StructGen([('b', ArrayGen(base_one[0], 1, 1))]), StructGen([('b', ArrayGen(base_one[1],1,1))]))
nest_2_two = (StructGen([('b', ArrayGen(base_two[0], 1, 1))]), StructGen([('b', ArrayGen(base_two[1],1,1))]))

@pytest.mark.parametrize('gen_pair', [base_one,   base_two,
                                      nest_1_one, nest_1_two,
                                      nest_2_one, nest_2_two])
def test_union_by_missing_field_name_in_arrays_structs(gen_pair):
    """
    This tests the union of two DFs of arrays of structs with missing field names.
    The missing field will be replaced be nulls in the output DF. This is a feature added in 3.3+
    This test is for https://github.com/NVIDIA/spark-rapids/issues/3953
    Test cases are copies from https://github.com/apache/spark/commit/5241d98800 
    """
    def assert_union_equal(gen1, gen2):
        assert_gpu_and_cpu_are_equal_collect(
            lambda spark: unary_op_df(spark, gen1).unionByName(unary_op_df(spark, gen2), True))
    
    assert_union_equal(gen_pair[0], gen_pair[1])
    assert_union_equal(gen_pair[1], gen_pair[0])



@pytest.mark.parametrize('data_gen', all_gen + map_gens + array_gens_sample +
                                     [all_basic_struct_gen,
                                      StructGen([['child0', DecimalGen(7, 2)]]),
                                      nested_struct,
                                      struct_of_maps], ids=idfn)
def test_union_by_name(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : binary_op_df(spark, data_gen).unionByName(binary_op_df(spark,
                                                                                  data_gen)))


@pytest.mark.parametrize('data_gen', [
    pytest.param([('basic' + str(i), gen) for i, gen in enumerate(all_basic_gens + decimal_gens + [binary_gen])]),
    pytest.param([('struct' + str(i), gen) for i, gen in enumerate(struct_gens_sample)]),
    pytest.param([('array' + str(i), gen) for i, gen in enumerate(array_gens_sample + [ArrayGen(BinaryGen(max_length=5), max_length=5)])]),
    pytest.param([('map' + str(i), gen) for i, gen in enumerate(map_gens_sample)]),
], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_coalesce_types(data_gen):
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen).coalesce(2))

@pytest.mark.parametrize('num_parts', [1, 10, 100, 1000, 2000], ids=idfn)
@pytest.mark.parametrize('length', [0, 2048, 4096], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_coalesce_df(num_parts, length):
    #This should change eventually to be more than just the basic gens
    gen_list = [('_c' + str(i), gen) for i, gen in enumerate(all_basic_gens + decimal_gens + [binary_gen])]
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : gen_df(spark, gen_list, length=length).coalesce(num_parts))

@pytest.mark.parametrize('data_gen', [
    pytest.param([('_c' + str(i), gen) for i, gen in enumerate(all_basic_gens + decimal_gens + [binary_gen])]),
    pytest.param([('s', StructGen([['child0', all_basic_struct_gen]]))]),
    pytest.param([('a', ArrayGen(string_gen))]),
    pytest.param([('m', simple_string_to_string_map_gen)]),
], ids=idfn)
@pytest.mark.parametrize('num_parts', [1, 10, 2345], ids=idfn)
@pytest.mark.parametrize('length', [0, 2048, 4096], ids=idfn)
@ignore_order(local=True) # To avoid extra data shuffle by 'sort on Spark' for this repartition test.
@allow_non_gpu(*non_utc_allow)
def test_repartition_df(data_gen, num_parts, length):
    from pyspark.sql.functions import lit
    assert_gpu_and_cpu_are_equal_collect(
            # Add a computed column to avoid shuffle being optimized back to a CPU shuffle
            lambda spark : gen_df(spark, data_gen, length=length).withColumn('x', lit(1)).repartition(num_parts),
            # disable sort before shuffle so round robin works for maps
            conf = {'spark.sql.execution.sortBeforeRepartition': 'false'})

@pytest.mark.parametrize('data_gen', [
    pytest.param([('_c' + str(i), gen) for i, gen in enumerate(all_basic_gens + decimal_gens)]),
    pytest.param([('s', StructGen([['child0', all_basic_struct_gen]]))]),
    pytest.param([('_c' + str(i), ArrayGen(gen)) for i, gen in enumerate(all_basic_gens + decimal_gens)]),
], ids=idfn)
@pytest.mark.parametrize('num_parts', [1, 10, 2345], ids=idfn)
@pytest.mark.parametrize('length', [0, 2048, 4096], ids=idfn)
@ignore_order(local=True) # To avoid extra data shuffle by 'sort on Spark' for this repartition test.
@allow_non_gpu(*non_utc_allow)
def test_repartition_df_for_round_robin(data_gen, num_parts, length):
    from pyspark.sql.functions import lit
    assert_gpu_and_cpu_are_equal_collect(
        # Add a computed column to avoid shuffle being optimized back to a CPU shuffle
        lambda spark : gen_df(spark, data_gen, length=length).withColumn('x', lit(1)).repartition(num_parts),
        # Enable sort for round robin partition
        conf = {'spark.sql.execution.sortBeforeRepartition': 'true'}) # default is true

@allow_non_gpu('ShuffleExchangeExec', 'RoundRobinPartitioning')
@pytest.mark.parametrize('data_gen', [[('a', simple_string_to_string_map_gen)]], ids=idfn)
@ignore_order(local=True) # To avoid extra data shuffle by 'sort on Spark' for this repartition test.
def test_round_robin_sort_fallback(data_gen):
    from pyspark.sql.functions import lit
    # Disable AQE as it can change the shuffle type
    assert_gpu_fallback_collect(
            # Add a computed column to avoid shuffle being optimized back to a CPU shuffle like in test_repartition_df
            lambda spark : gen_df(spark, data_gen).withColumn('extra', lit(1)).repartition(13),
            'ShuffleExchangeExec',
        conf = {'spark.sql.adaptive.enabled': 'false'})

@allow_non_gpu("ProjectExec", "ShuffleExchangeExec")
@ignore_order(local=True) # To avoid extra data shuffle by 'sort on Spark' for this repartition test.
@pytest.mark.parametrize('num_parts', [2, 10, 17, 19, 32], ids=idfn)
@pytest.mark.parametrize('gen', [([('ag', ArrayGen(StructGen([('b1', long_gen)])))], ['ag'])], ids=idfn)
def test_hash_repartition_exact_fallback(gen, num_parts):
    data_gen = gen[0]
    part_on = gen[1]
    # Disable AQE as it can change the shuffle type
    assert_gpu_fallback_collect(
        lambda spark : gen_df(spark, data_gen, length=1024) \
            .repartition(num_parts, *part_on) \
            .withColumn('id', f.spark_partition_id()) \
            .selectExpr('*'), "ShuffleExchangeExec",
        # Force to use murmur3
        conf = {'spark.rapids.sql.partitioning.hashFunction.enabled': False,
                'spark.sql.adaptive.enabled': 'false'})

@allow_non_gpu("Murmur3Hash")
@pytest.mark.parametrize('data_gen', [ArrayGen(StructGen([('b1', long_gen)]))], ids=idfn)
def test_hash_fallback_bridge(data_gen):
    assert_gpu_fallback_collect(
        lambda spark : unary_op_df(spark, data_gen, length=1024) \
            .selectExpr('*', 'hash(a) as h'), "Murmur3Hash",
        conf = {"spark.rapids.sql.expression.cpuBridge.enabled": True})

@allow_non_gpu("ProjectExec")
@pytest.mark.parametrize('data_gen', [ArrayGen(StructGen([('b1', long_gen)]))], ids=idfn)
def test_hash_fallback(data_gen):
    assert_gpu_fallback_collect(
        lambda spark : unary_op_df(spark, data_gen, length=1024) \
            .selectExpr('*', 'hash(a) as h'), "Murmur3Hash",
        conf = {"spark.rapids.sql.expression.cpuBridge.enabled": False})

@ignore_order(local=True) # To avoid extra data shuffle by 'sort on Spark' for this repartition test.
@pytest.mark.parametrize('num_parts', [1, 2, 10, 17, 19, 32], ids=idfn)
@pytest.mark.parametrize('gen', [
    ([('a', boolean_gen)], ['a']),
    ([('a', byte_gen)], ['a']), 
    ([('a', short_gen)], ['a']),
    ([('a', int_gen)], ['a']),
    ([('a', long_gen)], ['a']),
    ([('a', float_gen)], ['a']),
    ([('a', double_gen)], ['a']),
    ([('a', timestamp_gen)], ['a']),
    ([('a', date_gen)], ['a']),
    ([('a', decimal_gen_32bit)], ['a']),
    ([('a', decimal_gen_64bit)], ['a']),
    ([('a', decimal_gen_128bit)], ['a']),
    ([('a', string_gen)], ['a']),
    ([('a', null_gen)], ['a']),
    ([('a', StructGen([('c0', boolean_gen), ('c1', StructGen([('c1_0', byte_gen), ('c1_1', string_gen), ('c1_2', boolean_gen)]))]))], ['a']), 
    ([('a', long_gen), ('b', StructGen([('b1', long_gen)]))], ['a']),
    ([('a', long_gen), ('b', ArrayGen(long_gen, max_length=2))], ['a']),
    ([('a', byte_gen)], [f.col('a') - 5]), 
    ([('a', ArrayGen(long_gen, max_length=2)), ('b', long_gen)], ['a']),
    ([('a', StructGen([('aa', ArrayGen(long_gen, max_length=2))])), ('b', long_gen)], ['a']),
    ([('a', byte_gen), ('b', boolean_gen)], ['a', 'b']),
    ([('a', short_gen), ('b', string_gen)], ['a', 'b']),
    ([('a', int_gen), ('b', byte_gen)], ['a', 'b']),
    ([('a', long_gen), ('b', null_gen)], ['a', 'b']),
    ([('a', byte_gen), ('b', boolean_gen), ('c', short_gen)], ['a', 'b', 'c']),
    ([('a', float_gen), ('b', double_gen), ('c', short_gen)], ['a', 'b', 'c']),
    ([('a', timestamp_gen), ('b', date_gen), ('c', int_gen)], ['a', 'b', 'c']),
    ([('a', short_gen), ('b', string_gen), ('c', int_gen)], ['a', 'b', 'c']),
    ([('a', decimal_gen_64bit), ('b', decimal_gen_64bit), ('c', decimal_gen_64bit)], ['a', 'b', 'c']),
    ([('a', decimal_gen_128bit), ('b', decimal_gen_128bit), ('c', decimal_gen_128bit)], ['a', 'b', 'c']),
    ], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_repartition_exact(gen, num_parts):
    data_gen = gen[0]
    part_on = gen[1]
    # Disable AQE as it can change the shuffle type
    assert_gpu_and_cpu_are_equal_collect(
            lambda spark : gen_df(spark, data_gen, length=1024)\
                    .repartition(num_parts, *part_on)\
                    .withColumn('id', f.spark_partition_id())\
                    .withColumn('hashed', f.hash(*part_on))\
                    .selectExpr('*', 'pmod(hashed, {})'.format(num_parts)),
        conf = {'spark.sql.adaptive.enabled': 'false'})


@ignore_order(local=True)
@pytest.mark.parametrize('num_parts', [100, 200], ids=idfn)
@pytest.mark.parametrize('empty', [False, True], ids=idfn)
def test_hash_repartition_fused_partition_ids(num_parts, empty):
    # Verify actual shuffle destinations as well as row contents. Computed and nested keys
    # exercise projection, normalization of signed zero/NaN, and Spark's null hashing rules.
    rows = [(0, 0.0, '', []),
            (1, -0.0, 'a\x00b', [1, None]),
            (-1, float('nan'), '中🌍', None),
            (None, None, None, [None]),
            (-(1 << 31), float('-inf'), 'negative', [-1, 0]),
            ((1 << 31) - 1, float('inf'), 'positive', [1, 2])]

    def repartition(spark):
        df = spark.createDataFrame([] if empty else rows * 1024,
                                   'a int, b double, c string, d array<int>')
        keys = [f.col('a').cast('long') + 3, f.col('b'), f.col('c'), f.col('d')]
        return df.repartition(num_parts, *keys).withColumn('partition_id', f.spark_partition_id())

    assert_gpu_and_cpu_are_equal_collect(repartition,
        conf={'spark.sql.adaptive.enabled': 'false',
              'spark.rapids.sql.partitioning.hashFunction.enabled': 'false'})


@ignore_order(local=True)  # To avoid extra data shuffle by 'sort on Spark' for this repartition test.
@pytest.mark.parametrize('num_parts', [1, 2, 10, 17, 19, 32], ids=idfn)
@pytest.mark.parametrize('is_ansi_mode', [False, True], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_repartition_exact_longs_no_overflow(num_parts, is_ansi_mode):
    gen = LongGen(min_val=-1000, max_val=1000, special_cases=[]) if is_ansi_mode else long_gen
    data_gen = [('a', gen)]
    part_on = [f.col('a') + 15]
    # Disable AQE as it can change the shuffle type
    conf = {'spark.sql.ansi.enabled': is_ansi_mode, 'spark.sql.adaptive.enabled': 'false'}

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: gen_df(spark, data_gen, length=1024)
                        .repartition(num_parts, *part_on)
                        .withColumn('id', f.spark_partition_id())
                        .withColumn('hashed', f.hash(*part_on))
                        .selectExpr('*', 'pmod(hashed, {})'.format(num_parts)), conf=conf)


@ignore_order(local=True)  # To avoid extra data shuffle by 'sort on Spark' for this repartition test.
@pytest.mark.parametrize('num_parts', [17], ids=idfn)
@allow_non_gpu(*non_utc_allow)
def test_hash_repartition_long_overflow_ansi_exception(num_parts):
    conf = copy_and_update(ansi_enabled_conf, {})

    def test_function(spark):
        df = gen_df(spark, [('a', long_gen)], length=1024)
        maxVal = df.selectExpr("max(a) as m").head()['m']
        overflowVal = (1 << 63) - maxVal
        return df.withColumn('plus', f.col('a') + overflowVal) \
            .repartition(num_parts, f.col('plus')) \
            .withColumn('id', f.spark_partition_id()) \
            .withColumn('hashed', f.hash(f.col('a') + overflowVal)) \
            .selectExpr('*', 'pmod(hashed, {})'.format(num_parts))

    assert_gpu_and_cpu_error(
        lambda spark: test_function(spark).collect(),
        conf=conf, error_message="ArithmeticException")


# Test a query that should cause Spark to leverage getShuffleRDD
@ignore_order(local=True)
def test_union_with_filter():
    def doit(spark):
        dfa = spark.range(1, 100).withColumn("id2", f.col("id"))
        dfb = dfa.groupBy("id").agg(f.size(f.collect_set("id2")).alias("idc"))
        dfc = dfb.filter(f.col("idc") == 1).select("id")
        return dfc.union(dfc)
    conf = { "spark.sql.adaptive.enabled": "true"}
    assert_gpu_and_cpu_are_equal_collect(doit, conf)


def _assert_union_attribute_map_partitioning(cpu_plan, gpu_plan):
    gpu_unions = [
        node for node in collect_plan_nodes(gpu_plan)
        if node.getClass().getSimpleName() == "GpuUnionExec"
    ]
    assert len(gpu_unions) == 1, f"Expected one GpuUnionExec in:\n{gpu_plan}"
    partitioning = gpu_unions[0].outputPartitioning()
    assert partitioning.getClass().getSimpleName() == "HashPartitioning"
    assert partitioning.numPartitions() == 4


@pytest.mark.skipif(not (is_spark_411_or_later() or is_databricks_version(18, 3)),
                    reason="SPARK-52921 union output partitioning requires Spark 4.1.1+ or DBR 18.3")
@pytest.mark.parametrize(
    "final_query",
    [
        "SELECT id, count(*) AS cnt FROM union4 GROUP BY id",
        """
            SELECT u.id, count(*) AS cnt
            FROM union4 u
            JOIN union_attribute_map_aggregate a ON u.id = a.id
            GROUP BY u.id
        """,
    ],
    ids=["aggregation", "join"])
@ignore_order
def test_union_partitioning_attribute_map(final_query):
    def do_it(spark):
        num_parts = 4
        base = spark.range(0, 40).select(
            (f.col("id") % num_parts).cast("int").alias("id"),
            f.col("id").alias("v"))
        base.createOrReplaceTempView("union_attribute_map_base")
        spark.sql("""
            CREATE OR REPLACE TEMP VIEW union_attribute_map_aggregate AS
            SELECT id, sum(v) AS v
            FROM union_attribute_map_base
            GROUP BY id
        """)
        spark.sql("""
            CREATE OR REPLACE TEMP VIEW union_attribute_map_joined AS
            SELECT b.id, a.v
            FROM union_attribute_map_base b
            JOIN union_attribute_map_aggregate a ON b.id = a.id
            GROUP BY b.id, a.v
        """)
        return spark.sql(f"""
            WITH union4 AS (
              SELECT * FROM union_attribute_map_aggregate
              UNION ALL SELECT * FROM union_attribute_map_joined
              UNION ALL SELECT * FROM union_attribute_map_joined
              UNION ALL SELECT * FROM union_attribute_map_joined
            )
            {final_query}
        """)

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it,
        exist_classes="GpuUnionExec",
        conf={
            "spark.sql.adaptive.enabled": False,
            "spark.sql.autoBroadcastJoinThreshold": -1,
            "spark.sql.shuffle.partitions": 4,
            "spark.sql.unionOutputPartitioning": True,
        },
        require_non_empty=True,
        gpu_plan_assertion=_assert_union_attribute_map_partitioning)


# AQE off: collect_plan_nodes does not descend into AdaptiveSparkPlanExec.
_zero_column_exchange_conf = {'spark.sql.adaptive.enabled': False,
                              'spark.rapids.sql.metrics.level': 'DEBUG'}

def _zero_column_exchanges(plan, partitioning):
    """GPU shuffle exchanges with a zero-column child and the given GPU partitioning."""
    return [node for node in collect_plan_nodes(plan)
            if node.getClass().getSimpleName() == "GpuShuffleExchangeExec"
            and node.gpuOutputPartitioning().getClass().getSimpleName() == partitioning
            and node.children().apply(0).output().isEmpty()]

def _assert_zero_column_exchange(partitioning):
    """Asserts a GPU exchange with the given partitioning over a zero-column child with rows."""
    def assert_plan(cpu_plan, plan):
        exchanges = _zero_column_exchanges(plan, partitioning)
        assert exchanges, \
            "Expected a GPU {} exchange over a zero-column child in:\n{}".format(partitioning, plan)
        for exchange in exchanges:
            child = exchange.children().apply(0)
            rows = plan_metric(child, "numOutputRows")
            assert rows is not None, \
                "Expected a numOutputRows metric on {}; is the metrics level high enough?:\n{}".format(
                    child.getClass().getSimpleName(), plan)
            assert rows > 0, \
                "Expected the zero-column child of the exchange to produce rows, got {} in:\n{}".format(
                    rows, plan)
    return assert_plan

@shuffle_test
def test_range_partition_zero_column_scan(spark_tmp_path):
    # payload exists only so the scan has a column for pruning to drop.
    data_path = spark_tmp_path + '/PARQUET_DATA'
    with_cpu_session(
        lambda spark: spark.range(0, 4000).select(
            f.col('id').alias('key'),
            f.sha2(f.col('id').cast('string'), 256).alias('payload')
        ).repartition(4).write.mode('overwrite').parquet(data_path))

    def do_it(spark):
        return (spark.read.parquet(data_path)
                .select(f.lit(1).cast('long').alias('k'), f.col('payload'))
                .repartitionByRange(4, f.col('k'))
                .agg(f.count(f.lit(1))))

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it,
        conf = _zero_column_exchange_conf,
        gpu_plan_assertion = _assert_zero_column_exchange('GpuRangePartitioning'))

@shuffle_test
def test_range_partition_zero_column_skewed_resample():
    # Hits randomResample, not reservoirSampleAndCount: createRangeBounds only re-samples a
    # partition holding more than three quarters of the rows, hence the skewed filter.
    def do_it(spark):
        skewed = (spark.range(0, 24000, 1, 4)
                  .where((f.col('id') < 6000) | (f.col('id') % 1000 == 0))
                  .select(f.lit(1).cast('long').alias('k')))
        return skewed.repartitionByRange(4, f.col('k')).agg(f.count(f.lit(1)))

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it,
        conf = _zero_column_exchange_conf,
        gpu_plan_assertion = _assert_zero_column_exchange('GpuRangePartitioning'))

@shuffle_test
@pytest.mark.parametrize('num_parts', [4, 200])
@pytest.mark.parametrize('by_partition', [False, True], ids=['count', 'by_partition'])
def test_hash_partition_zero_column_literal_key(num_parts, by_partition):
    # by_partition also checks which partition the rows land in, not just how many arrive.
    def do_it(spark):
        df = (spark.range(0, 4000, 1, 4).select(f.col('id').alias('payload'))
              .select(f.lit(1).cast('long').alias('k'), f.col('payload'))
              .repartition(num_parts, f.col('k')))
        if by_partition:
            df = df.groupBy(f.spark_partition_id().alias('part'))
        return df.agg(f.count(f.lit(1)))

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it,
        conf = _zero_column_exchange_conf,
        gpu_plan_assertion = _assert_zero_column_exchange('GpuHashPartitioning'))


@shuffle_test
@pytest.mark.parametrize('num_parts', [3, 7, 8])
@pytest.mark.parametrize('num_rows', [10, 4001])
def test_round_robin_partition_zero_column(num_parts, num_rows):
    def do_it(spark):
        # Range with no output columns selected -> zero-column child under repartition
        # Using non-divisible row counts ensures remainder destinations across partitions are tested.
        df = spark.range(0, num_rows, 1, 4).select().repartition(num_parts)
        return df.groupBy(f.spark_partition_id().alias('part')).count().orderBy('part')

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        do_it,
        conf = _zero_column_exchange_conf,
        gpu_plan_assertion = _assert_zero_column_exchange('GpuRoundRobinPartitioning'))


@pytest.mark.skipif(not is_spark_500_or_later(),
                    reason="SPARK-58317 PartitioningCollection intersection is Spark 5.0+ only")
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=['aqe_off', 'aqe_on'])
@ignore_order(local=True)
def test_union_partitioning_collection_intersection(aqe_enabled):
    def doit(spark):
        spark.sql("CREATE OR REPLACE TEMPORARY VIEW t1 AS "
                  "SELECT * FROM VALUES (1, 2, 4), (1, 3, 5), (2, 2, 3) AS t1(c1, c2, c3)")
        spark.sql("CREATE OR REPLACE TEMPORARY VIEW t2 AS "
                  "SELECT * FROM VALUES (1, 9), (2, 9) AS t2(c1, x)")
        spark.sql("CREATE OR REPLACE TEMPORARY VIEW t3 AS "
                  "SELECT * FROM VALUES (1, 2, 4), (2, 4, 5), (3, 6, 7) AS t3(c1, c2, c3)")
        spark.sql("CREATE OR REPLACE TEMPORARY VIEW t4 AS "
                  "SELECT * FROM VALUES (1, 9), (3, 9) AS t4(c1, y)")
        return spark.sql("""
            SELECT c1, c2, c3, k, count(*) FROM (
              SELECT /*+ SHUFFLE_HASH(t2) */ t1.c1, t1.c2, t1.c3, t2.c1 AS k
              FROM t1 JOIN t2 ON t1.c1 = t2.c1
              UNION ALL
              SELECT /*+ SHUFFLE_HASH(t4) */ t3.c1, t3.c2, t3.c3, t4.c1 AS k
              FROM t3 LEFT JOIN t4 ON t3.c1 = t4.c1
            ) GROUP BY c1, c2, c3, k
        """)
    conf = {
        "spark.sql.unionOutputPartitioning": "true",
        "spark.sql.autoBroadcastJoinThreshold": "-1",
        "spark.sql.join.preferSortMergeJoin": "false",
        "spark.sql.adaptive.enabled": aqe_enabled,
    }
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        doit,
        exist_classes='GpuUnionExec',
        conf=conf)


@pytest.mark.skipif(not is_spark_500_or_later(),
                    reason="SPARK-58317 PartitioningCollection pass-through is Spark 5.0+ only")
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=['aqe_off', 'aqe_on'])
@ignore_order(local=True)
def test_union_partitioning_collection_multi_candidate(aqe_enabled):
    def doit(spark):
        spark.sql("CREATE OR REPLACE TEMPORARY VIEW t1 AS "
                  "SELECT * FROM VALUES (1, 10), (2, 20), (3, 30) AS t1(c1, v)")
        spark.sql("CREATE OR REPLACE TEMPORARY VIEW t2 AS "
                  "SELECT * FROM VALUES (1, 100), (2, 200) AS t2(c1, w)")
        spark.sql("CREATE OR REPLACE TEMPORARY VIEW t3 AS "
                  "SELECT * FROM VALUES (1, 40), (3, 50) AS t3(c1, v)")
        spark.sql("CREATE OR REPLACE TEMPORARY VIEW t4 AS "
                  "SELECT * FROM VALUES (1, 300), (3, 400) AS t4(c1, w)")
        return spark.sql("""
            SELECT a, b, sum(v), sum(w) FROM (
              SELECT /*+ SHUFFLE_HASH(t2) */ t1.c1 AS a, t2.c1 AS b, t1.v, t2.w
              FROM t1 JOIN t2 ON t1.c1 = t2.c1
              UNION ALL
              SELECT /*+ SHUFFLE_HASH(t4) */ t3.c1 AS a, t4.c1 AS b, t3.v, t4.w
              FROM t3 JOIN t4 ON t3.c1 = t4.c1
            ) GROUP BY a, b
        """)
    conf = {
        "spark.sql.unionOutputPartitioning": "true",
        "spark.sql.autoBroadcastJoinThreshold": "-1",
        "spark.sql.join.preferSortMergeJoin": "false",
        "spark.sql.adaptive.enabled": aqe_enabled,
        "spark.sql.adaptive.coalescePartitions.enabled": "false",
        "spark.sql.shuffle.partitions": "4",
    }

    def _assert_multi_candidate_collection(cpu_plan, gpu_plan):
        union_nodes = [
            node for node in collect_plan_nodes(gpu_plan, include_wrapped=True, deduplicate=True)
            if node.getClass().getSimpleName() == "GpuUnionExec"
        ]
        assert len(union_nodes) == 1, f"Expected 1 GpuUnionExec, got {len(union_nodes)}"
        partitioning = union_nodes[0].outputPartitioning()
        assert partitioning.getClass().getSimpleName() == "PartitioningCollection", \
            f"Expected PartitioningCollection, got {partitioning.getClass().getSimpleName()}"
        assert partitioning.partitionings().size() == 2, \
            f"Expected 2 candidate partitionings, got {partitioning.partitionings().size()}"

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        doit,
        exist_classes='GpuUnionExec',
        conf=conf,
        gpu_plan_assertion=_assert_multi_candidate_collection)


@pytest.mark.skipif(not is_spark_500_or_later(),
                    reason="SPARK-58819 attribute normalization is Spark 5.0+ only")
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=['aqe_off', 'aqe_on'])
@ignore_order(local=True)
def test_union_attribute_normalization(aqe_enabled):
    def doit(spark):
        # t1 and t2 include nulls to ensure nullable input columns
        spark.sql("CREATE OR REPLACE TEMPORARY VIEW t1 AS "
                  "SELECT * FROM VALUES (1, 10), (2, 20), (cast(null as int), 30), (4, 40) AS t1(id, v)")
        spark.sql("CREATE OR REPLACE TEMPORARY VIEW t2 AS "
                  "SELECT * FROM VALUES (1, 30), (3, 40), (cast(null as int), 50), (4, 60) AS t2(id, v)")
        # Child 1: IS NOT NULL narrows id nullability to non-nullable; repartitioned by id
        # Child 2: preserves nullable id with nulls; repartitioned by id
        return spark.sql("""
            SELECT id, sum(v) FROM (
              SELECT /*+ REPARTITION(4, id) */ t1.id, t1.v FROM t1 WHERE t1.id IS NOT NULL
              UNION ALL
              SELECT /*+ REPARTITION(4, id) */ t2.id, t2.v FROM t2
            ) GROUP BY id
        """)
    conf = {
        "spark.sql.unionOutputPartitioning": "true",
        "spark.sql.adaptive.enabled": aqe_enabled,
        "spark.sql.adaptive.coalescePartitions.enabled": "false",
    }

    def _assert_union_preserves_hash_partitioning(cpu_plan, gpu_plan):
        union_nodes = [
            node for node in collect_plan_nodes(gpu_plan, include_wrapped=True, deduplicate=True)
            if node.getClass().getSimpleName() == "GpuUnionExec"
        ]
        assert len(union_nodes) == 1, f"Expected 1 GpuUnionExec, got {len(union_nodes)}"
        union_node = union_nodes[0]
        partitioning = union_node.outputPartitioning()
        assert partitioning.getClass().getSimpleName() == "HashPartitioning", \
            f"Expected HashPartitioning, got {partitioning.getClass().getSimpleName()}"
        assert partitioning.numPartitions() == 4

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        doit,
        exist_classes='GpuUnionExec',
        conf=conf,
        gpu_plan_assertion=_assert_union_preserves_hash_partitioning)


@allow_non_gpu("BatchScanExec")
@pytest.mark.skipif(not is_spark_500_or_later(),
                    reason="Spark 5.0 KeyedPartitioning union support")
@pytest.mark.parametrize('aqe_enabled', ['false', 'true'], ids=['aqe_off', 'aqe_on'])
@ignore_order(local=True)
def test_union_keyed_partitioning(aqe_enabled):
    def doit(spark):
        source = "com.nvidia.spark.rapids.tests.datasourcev2.GroupPartitionsDataSource"
        spark.read.format(source).option("side", "left").load() \
            .createOrReplaceTempView("gp_union_left")
        spark.read.format(source).option("side", "right").load() \
            .createOrReplaceTempView("gp_union_right")
        return spark.sql("""
            SELECT id, sum(value) FROM (
              SELECT id, value FROM gp_union_left
              UNION ALL
              SELECT id, value FROM gp_union_right
            ) GROUP BY id
        """)
    conf = {
        "spark.sql.unionOutputPartitioning": "true",
        "spark.sql.adaptive.enabled": aqe_enabled,
        "spark.sql.sources.v2.bucketing.enabled": "true",
        "spark.sql.sources.v2.bucketing.pushPartValues.enabled": "true",
    }

    def _assert_union_preserves_keyed_partitioning(cpu_plan, gpu_plan):
        nodes = collect_plan_nodes(gpu_plan, include_wrapped=True, deduplicate=True)
        union_nodes = [n for n in nodes if n.getClass().getSimpleName() == "GpuUnionExec"]
        assert len(union_nodes) == 1, f"Expected 1 GpuUnionExec, got {len(union_nodes)}"
        partitioning = union_nodes[0].outputPartitioning()
        assert partitioning.getClass().getSimpleName() == "KeyedPartitioning", \
            f"Expected KeyedPartitioning, got {partitioning.getClass().getSimpleName()}"
        assert partitioning.numPartitions() == 6

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        doit,
        exist_classes='GpuUnionExec,GpuGroupPartitionsExec',
        conf=conf,
        gpu_plan_assertion=_assert_union_preserves_keyed_partitioning)
