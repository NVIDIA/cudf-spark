# Copyright (c) 2025-2026, NVIDIA CORPORATION.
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


# Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

import json

import pytest
from typing import Callable, Dict
from pyspark.sql.types import StringType, IntegerType

from asserts import assert_gpu_and_cpu_writes_are_equal_collect
from conftest import is_databricks_runtime
from data_gen import unary_op_df, int_gen, copy_and_update, SetValuesGen, string_gen, long_gen, \
    gen_df, append_unique_int_col_to_df, DEFAULT_DATA_GEN_LENGTH
from delta_lake_delete_test import delta_delete_enabled_conf
from delta_lake_merge_test import delta_merge_enabled_conf
from delta_lake_update_test import delta_update_enabled_conf
from delta_lake_utils import delta_meta_allow, delta_rtas_truncate_skip, \
    delta_writes_enabled_conf, delta_write_fallback_allow, assert_gpu_and_cpu_delta_logs_equivalent
from marks import allow_non_gpu, delta_lake, ignore_order, disable_ansi_mode, \
    allow_non_gpu_conditional, allow_non_gpu_delta_write_if
from spark_session import is_spark_353_or_later, \
    is_before_spark_353, with_cpu_session, is_spark_400_or_later, is_databricks173_or_later, \
    is_databricks_version, with_spark_session


def assert_liquid_clustering_delta_logs_equivalent(data_path):
    # DBR 17.3 liquid clustering can emit runtime-specific domainMetadata and clustering
    # operation parameters that differ between CPU clustered writes and GPU Delta writes.
    if not is_databricks173_or_later():
        with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


def delta_path_identifier(path):
    return f"delta.`{path}`"


def optimize_liquid_clustered_table(spark, table_identifier):
    if is_databricks173_or_later():
        with_cpu_session(lambda cpu_spark: cpu_spark.sql(
            f"OPTIMIZE {table_identifier}").collect())
    else:
        spark.sql(f"OPTIMIZE {table_identifier}").collect()


@allow_non_gpu(*delta_meta_allow)
@allow_non_gpu_conditional(is_databricks173_or_later(),
                           f"{delta_write_fallback_allow},AtomicCreateTableAsSelectExec,"
                           "AppendDataExecV1")
@allow_non_gpu_delta_write_if(
    is_databricks173_or_later(),
    reason="DBR 17.3 plans Delta liquid CTAS through V2 AtomicCreateTableAsSelectExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_spark_353_or_later(),
                    reason="CTAS with cluster by is only supported on delta 3.3+")
def test_delta_ctas_sql_liquid_clustering(spark_tmp_path, spark_tmp_table_factory):
    view_name = spark_tmp_table_factory.get()
    def write_func(spark, path):
        # Create a temp view to select from for the CTAS operation
        unary_op_df(spark, int_gen).coalesce(1).createOrReplaceTempView(view_name)
        spark.sql(f"""
            CREATE TABLE delta.`{path}`
            USING DELTA
            CLUSTER BY (a)
            AS SELECT * FROM {view_name}
        """)
        optimize_liquid_clustered_table(spark, delta_path_identifier(path))

    data_path = spark_tmp_path + "/DELTA_LIQUID_CLUSTER"

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=delta_writes_enabled_conf)
    assert_liquid_clustering_delta_logs_equivalent(data_path)


@delta_lake
@pytest.mark.skipif(
    not is_databricks_version(18, 3),
    reason="Requires DBR 18.3 expression stats on string clustering keys, absent on DBR 17.3")
@pytest.mark.parametrize("operation, clustering_key, collect_expression_stats, expect_fallback", [
    pytest.param("ctas", "region", True, True, id="ctas-string-stats-on"),
    pytest.param("ctas", "region", False, False, id="ctas-string-stats-off"),
    pytest.param("ctas", "id", True, False, id="ctas-numeric-stats-on"),
    # The RTAS fixture exercises GPU writes with ordinary native statistics layouts.
    pytest.param("rtas", "region", False, False, id="rtas-string-stats-off"),
    pytest.param("rtas", "id", True, False, id="rtas-numeric-stats-on"),
    pytest.param("optimize", "region", True, True, id="optimize-string-stats-on"),
    pytest.param("optimize", "region", False, False, id="optimize-string-stats-off"),
    pytest.param("optimize", "id", True, False, id="optimize-numeric-stats-on"),
])
def test_delta_liquid_write_expression_stats(
        spark_tmp_path, spark_tmp_table_factory, operation, clustering_key,
        collect_expression_stats, expect_fallback):
    gpu_command = {
        "ctas": "GpuAtomicCreateTableAsSelectExec",
        "rtas": "GpuAtomicReplaceTableAsSelectExec",
        "optimize": "GpuOptimizeTableCommandEdge",
    }[operation]
    table = spark_tmp_table_factory.get()
    path = spark_tmp_path + "/expression_stats"
    conf = copy_and_update(delta_writes_enabled_conf, {
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.liquid.eagerClustering.enabled": "false",
        "spark.databricks.delta.properties.defaults.enableDeletionVectors": "false",
        "spark.databricks.delta.expressionStats.collectOnWrite.enabled":
            str(collect_expression_stats).lower(),
        "spark.rapids.sql.command.OptimizeTableCommand": "true",
        "spark.rapids.sql.command.OptimizeTableCommandEdge": "true",
        "spark.sql.adaptive.enabled": "false",
    })
    ddl = (f"USING DELTA CLUSTER BY ({clustering_key}) LOCATION '{path}' "
           "TBLPROPERTIES ('delta.enableDeletionVectors' = 'false')")
    columns = "id, IF(id % 2 = 0, 'us', 'EU') AS region, CAST(id AS STRING) AS value"

    def setup(spark):
        spark.sql(f"CREATE TABLE {table} (id BIGINT, region STRING, value STRING) {ddl}")
        if operation == "optimize":
            for start in range(0, 50, 10):
                spark.sql(f"INSERT INTO {table} SELECT {columns} FROM range({start}, {start + 10})")

    def write(spark):
        callback = spark.sparkContext._jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        callback.startCapture()
        try:
            spark.sql(sql).collect()
            plans = callback.getResultsWithTimeout(10000)
            assert len(plans) > 0, f"No execution plans captured for {operation}"
            assert any(callback.contains(plan, gpu_command) for plan in plans), (
                f"Expected the outer {operation} command to run as {gpu_command}. "
                "Captured plans:\n" + "\n".join(str(plan) for plan in plans))
            cpu_write = any(callback.didFallBack(plan, "DataWritingCommandExec") for plan in plans)
            gpu_write = any(callback.contains(plan, "GpuDataWritingCommandExec") for plan in plans)
            assert (cpu_write, gpu_write) == (expect_fallback, not expect_fallback), (
                f"{operation} with key {clustering_key} and expression stats collection "
                f"{collect_expression_stats}: expected "
                f"{'CPU fallback' if expect_fallback else 'GPU write'}, "
                f"captured CPU writer={cpu_write}, GPU writer={gpu_write}")
        finally:
            callback.endCapture()

    if operation in ("rtas", "optimize"):
        with_cpu_session(setup, conf=conf)
    if operation == "optimize":
        sql = f"OPTIMIZE {table}"
    else:
        command = "REPLACE" if operation == "rtas" else "CREATE"
        sql = f"{command} TABLE {table} {ddl} AS SELECT {columns} FROM range(50)"
    with_spark_session(write, conf=copy_and_update(conf, {
        "spark.rapids.sql.enabled": "true",
        "spark.rapids.sql.test.enabled": "false",
    }))

    def check(spark):
        expected = spark.sql(f"SELECT {columns} FROM range(50)").orderBy("id").collect()
        assert spark.table(table).orderBy("id").collect() == expected
        commit = spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()
        if operation == "optimize":
            assert commit.operation == "OPTIMIZE"
            assert int(commit.operationMetrics["numRemovedFiles"]) > 0
        stats = spark.read.json(f"{path}/_delta_log/{commit.version:020d}.json") \
            .where("add IS NOT NULL").select("add.stats").collect()
        assert stats, f"{operation} did not commit any file statistics"
        for row in stats:
            expression_stats = json.loads(row.stats).get("expressionStats")
            if expect_fallback:
                assert expression_stats and (
                    {"lower_string_string", "upper_string_string"} <= expression_stats.keys()
                ), f"{operation} did not commit the expected expression statistics"
            else:
                assert not expression_stats, f"{operation} unexpectedly committed expression stats"

    with_cpu_session(check, conf=conf)


def create_clustered_table_sql(spark, table_name, path, enable_deletion_vectors=None):
    table_properties = ""
    if enable_deletion_vectors is not None:
        table_properties = f"""
            TBLPROPERTIES ('delta.enableDeletionVectors' = '{str(enable_deletion_vectors).lower()}')"""
    spark.sql(f"""
            CREATE TABLE {table_name}
            (a long, 
             b string, 
             c string, 
             d int, 
             e long,
             unique_int int)
            USING DELTA
            LOCATION '{path}'
            CLUSTER BY (a, b, d)
            {table_properties}
        """)


def gen_df_and_replace_view(spark, view_name, length=DEFAULT_DATA_GEN_LENGTH):
    gen_list = [("a", int_gen),
                ("b", SetValuesGen(StringType(), ["x"])),
                ("c", string_gen),
                ("d", SetValuesGen(IntegerType(), [1, 2, 3])),
                ("e", long_gen)]
    df = gen_df(spark, gen_list, length=length)
    df = append_unique_int_col_to_df(spark, df)
    df.coalesce(1).createOrReplaceTempView(view_name)


def setup_clustered_table_sql(spark, path, table_name, view_name,
                              enable_deletion_vectors=None):
    create_clustered_table_sql(spark, table_name, path, enable_deletion_vectors)
    gen_df_and_replace_view(spark, view_name)
    spark.sql(f"""
            INSERT INTO {table_name}
            SELECT * FROM {view_name}
        """)
    optimize_liquid_clustered_table(spark, table_name)


def assert_db173_gpu_liquid_rtas(spark, replace_sql):
    callback = spark._sc._jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        spark.sql(replace_sql).collect()
        captured_plans = callback.getResultsWithTimeout(10000)
        assert len(captured_plans) > 0, "No execution plans captured for liquid RTAS"
        for gpu_class in [
                "GpuAtomicReplaceTableAsSelectExec",
                "GpuDataWritingCommandExec",
                "GpuWriteFilesExec"]:
            assert any(callback.contains(plan, gpu_class) for plan in captured_plans), \
                f"{gpu_class} is not found in the captured liquid RTAS plans"
        for cpu_class in [
                "AtomicReplaceTableAsSelectExec",
                "DataWritingCommandExec",
                "WriteFilesExec"]:
            assert not any(callback.didFallBack(plan, cpu_class) for plan in captured_plans), \
                f"Captured liquid RTAS plan contains CPU {cpu_class}"
    finally:
        callback.endCapture()


@allow_non_gpu(*delta_meta_allow, "CreateTableExec")
@allow_non_gpu_conditional(is_databricks173_or_later(),
                           f"{delta_write_fallback_allow},AtomicReplaceTableAsSelectExec,"
                           "AppendDataExecV1")
@allow_non_gpu_delta_write_if(
    is_databricks173_or_later(),
    reason="DBR 17.3 plans Delta liquid RTAS through V2 AtomicReplaceTableAsSelectExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_spark_353_or_later(),
                    reason="RTAS with cluster by is only supported on delta 3.3+")
@delta_rtas_truncate_skip
def test_delta_rtas_sql_liquid_clustering(spark_tmp_path, spark_tmp_table_factory):
    def write_func(spark, path):
        table_name = spark_tmp_table_factory.get()
        view_name = spark_tmp_table_factory.get()

        create_clustered_table_sql(spark, table_name, path)
        gen_df_and_replace_view(spark, view_name)
        replace_sql = f"""
            REPLACE TABLE {table_name}
            USING DELTA
            LOCATION '{path}'
            CLUSTER BY (a)
            AS SELECT * FROM {view_name}
        """
        gpu_enabled = str(spark.conf.get(
            "spark.rapids.sql.enabled", "false")).lower() == "true"
        if is_databricks173_or_later() and gpu_enabled:
            assert_db173_gpu_liquid_rtas(spark, replace_sql)
        else:
            spark.sql(replace_sql).collect()
        optimize_liquid_clustered_table(spark, table_name)

    data_path = spark_tmp_path + "/DELTA_LIQUID_CLUSTER"

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=delta_writes_enabled_conf)
    assert_liquid_clustering_delta_logs_equivalent(data_path)



@allow_non_gpu(*delta_meta_allow, "CreateTableExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_spark_353_or_later(),
                    reason="Create table with cluster by is only supported on delta 3.1+")
def test_delta_append_sql_liquid_clustering(spark_tmp_path, spark_tmp_table_factory):
    def write_func(spark, path):
        table_name = spark_tmp_table_factory.get()
        view_name = spark_tmp_table_factory.get()
        create_clustered_table_sql(spark, table_name, path)
        gen_df_and_replace_view(spark, view_name)
        spark.sql(f"""
            INSERT INTO {table_name}
            SELECT * FROM {view_name}
        """)
        optimize_liquid_clustered_table(spark, table_name)

    data_path = spark_tmp_path + "/DELTA_LIQUID_CLUSTER"

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=delta_writes_enabled_conf
    )
    assert_liquid_clustering_delta_logs_equivalent(data_path)


@allow_non_gpu(*delta_meta_allow, "CreateTableExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Databricks plans a clustered INSERT's query a second time")
def test_delta_repeated_clustered_insert_with_broadcast(spark_tmp_path, spark_tmp_table_factory):
    # https://github.com/NVIDIA/cudf-spark/issues/17133
    # Databricks plans a clustered INSERT's query a second time and rewrites that plan on its
    # own. While an earlier plan with an equal broadcast was alive, the INSERT failed with
    # "key not found: GpuBroadcastExchange".
    inserts = 2
    src_path = spark_tmp_path + "/DELTA_CLUSTERED_INSERT_SRC"
    empty_path = spark_tmp_path + "/DELTA_CLUSTERED_INSERT_EMPTY"
    query = f"""
        SELECT t.a + m.n AS a, t.b, t.c, t.d, t.e, t.uniq_int
        FROM {delta_path_identifier(src_path)} t
        CROSS JOIN (SELECT coalesce(max(n), 0) AS n
                    FROM {delta_path_identifier(empty_path)}) m
    """
    conf = copy_and_update(delta_writes_enabled_conf, {
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.exchange.reuse": "true"})

    def setup(spark):
        view_name = spark_tmp_table_factory.get()
        gen_df_and_replace_view(spark, view_name)
        spark.table(view_name).write.format("delta").save(src_path)
        spark.sql(f"CREATE TABLE {delta_path_identifier(empty_path)} (n long) USING DELTA")

    with_cpu_session(setup, conf=conf)

    def write_func(spark, path):
        # The plugin tracks a planned GPU broadcast only while its plan is alive. This DataFrame
        # is planned without AQE, as Databricks plans the INSERT's query the second time, and
        # holding it keeps an equal broadcast alive while the INSERTs are planned.
        spark.conf.set("spark.sql.adaptive.enabled", "false")
        earlier = spark.sql(query)
        earlier.collect()
        spark.conf.set("spark.sql.adaptive.enabled", "true")
        for i in range(inserts):
            table_name = spark_tmp_table_factory.get()
            create_clustered_table_sql(spark, table_name, f"{path}/{i}")
            spark.sql(f"INSERT INTO {table_name} {query}")
        assert earlier is not None

    def read_func(spark, path):
        df = spark.read.format("delta").load(f"{path}/0")
        for i in range(1, inserts):
            df = df.union(spark.read.format("delta").load(f"{path}/{i}"))
        return df

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func, read_func, spark_tmp_path + "/DELTA_CLUSTERED_INSERT_BROADCAST", conf=conf)


@allow_non_gpu(*delta_meta_allow, *delta_write_fallback_allow.split(","))
@delta_lake
@ignore_order
@pytest.mark.skipif(not (is_databricks_version(17, 3) or is_databricks_version(18, 3)),
                    reason="Databricks late-stage eager clustering")
def test_delta_eager_clustered_append_writes_once(spark_tmp_path, spark_tmp_table_factory):
    # https://github.com/NVIDIA/cudf-spark/issues/17132
    # An INSERT from a non-file source into a clustered table uses late-stage eager clustering.
    # On DBR 17.3 the GPU write aborted eager clustering with a ClassCastException and ran the
    # query again without clustering, committing one file per shuffle partition.
    data_path = spark_tmp_path + "/DELTA_EAGER_CLUSTERED_APPEND"
    view_name = spark_tmp_table_factory.get()
    conf = copy_and_update(delta_writes_enabled_conf, {
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.adaptive.coalescePartitions.enabled": "false",
        "spark.databricks.delta.liquid.eagerClustering.enabled": "true",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.optimizeWrite.enabled": "false"})

    def setup(spark):
        for run in ["CPU", "GPU"]:
            create_clustered_table_sql(
                spark, spark_tmp_table_factory.get(), data_path + "/" + run,
                enable_deletion_vectors=False)
        gen_df_and_replace_view(spark, view_name)

    with_cpu_session(setup, conf=conf)

    def append(spark, path):
        # The repartition gives the query a shuffle, so a write that drops eager clustering
        # commits several files where the clustered write commits one.
        spark.sql(f"INSERT INTO {delta_path_identifier(path)} "
                  f"SELECT /*+ REPARTITION(4) */ * FROM {view_name}").collect()

    def assert_no_gpu_delta_writer(callback, plans):
        assert len(plans) > 0, "No execution plans captured for eager clustered append"
        assert not any(callback.contains(plan, "GpuRapidsDeltaWriteExec") for plan in plans), \
            "Eager clustering should write through the CPU Delta writer"

    # Eager clustering writes through the CPU Delta writer; no GPU data-writing operator runs.
    assert_gpu_and_cpu_writes_are_equal_collect(
        append, lambda spark, path: spark.read.format("delta").load(path), data_path,
        conf=conf, required_gpu_classes=[], plan_assertion=assert_no_gpu_delta_writer)

    def committed_files(spark, run):
        history = spark.sql(f"DESCRIBE HISTORY {delta_path_identifier(data_path + '/' + run)}")
        return [r.operationMetrics["numFiles"] for r in
                history.where("operation = 'WRITE'").collect()]

    cpu_files = with_cpu_session(lambda spark: committed_files(spark, "CPU"))
    gpu_files = with_cpu_session(lambda spark: committed_files(spark, "GPU"))
    # Without eager clustering both runs would commit one file per shuffle partition.
    assert cpu_files == ["1"], f"CPU run did not eagerly cluster, committed {cpu_files} files"
    assert gpu_files == cpu_files, \
        f"GPU run committed {gpu_files} files, CPU run committed {cpu_files}"


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not (is_databricks_version(17, 3) or is_databricks_version(18, 3)),
                    reason="Databricks clustered append transaction hooks")
def test_delta_db_non_eager_clustered_append_uses_gpu_writer(
        spark_tmp_path, spark_tmp_table_factory):
    data_path = spark_tmp_path + "/DELTA_CLUSTERED_APPEND"
    view_name = spark_tmp_table_factory.get()
    conf = copy_and_update(delta_writes_enabled_conf, {
        # Non-file inputs otherwise enable native late-stage eager clustering, a CPU fallback.
        "spark.databricks.delta.liquid.eagerClustering.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.optimizeWrite.enabled": "false"})

    def setup(spark):
        for run in ["CPU", "GPU"]:
            create_clustered_table_sql(
                spark, spark_tmp_table_factory.get(), data_path + "/" + run,
                enable_deletion_vectors=False)
        gen_df_and_replace_view(spark, view_name, length=32)

    # Keep table creation outside capture so only the append can satisfy GPU write assertions.
    with_cpu_session(setup, conf=conf)

    def append(spark, path):
        spark.sql(f"INSERT INTO {delta_path_identifier(path)} "
                  f"SELECT * FROM {view_name}").collect()

    def read_and_check(spark, path):
        df = spark.read.format("delta").load(path)
        assert df.count() == 32, f"Expected the clustered append to write 32 rows to {path}"
        return df

    # The transaction writes through GpuFileFormatWriter directly, without a WriteFilesExec.
    # Capture only the INSERT and require its GPU transaction writer, as in the AQE write tests.
    assert_gpu_and_cpu_writes_are_equal_collect(
        append, read_and_check, data_path, conf=conf,
        expected_command="GpuRapidsDeltaWriteExec")


@allow_non_gpu(*delta_meta_allow, "CreateTableExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_spark_353_or_later(),
                    reason="Create table with cluster by is only supported on delta 3.1+")
def test_delta_insert_overwrite_static_sql_liquid_clustering(spark_tmp_path,
                                                               spark_tmp_table_factory):
    def write_func(spark, path):
        table_name = spark_tmp_table_factory.get()
        view_name = spark_tmp_table_factory.get()
        create_clustered_table_sql(spark, table_name, path)
        gen_df_and_replace_view(spark, view_name)
        spark.sql(f"""
            INSERT OVERWRITE TABLE {table_name}
            SELECT * FROM {view_name}
        """)
        optimize_liquid_clustered_table(spark, table_name)

    data_path = spark_tmp_path + "/DELTA_LIQUID_CLUSTER"

    conf = copy_and_update(delta_writes_enabled_conf,
                           {"spark.sql.sources.partitionOverwriteMode": "STATIC"})

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=conf)
    assert_liquid_clustering_delta_logs_equivalent(data_path)


@allow_non_gpu(*delta_meta_allow, "CreateTableExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_spark_353_or_later(),
                    reason="Create table with cluster by is only supported on delta 3.1+")
@pytest.mark.skipif(is_databricks173_or_later(),
                    reason="DBR 17.3 disallows dynamic partition overwrite for liquid clustering")
def test_delta_insert_overwrite_dynamic_sql_liquid_clustering(spark_tmp_path,
                                                                      spark_tmp_table_factory):
    def write_func(spark, path):
        table_name = spark_tmp_table_factory.get()
        view_name = spark_tmp_table_factory.get()
        create_clustered_table_sql(spark, table_name, path)
        gen_df_and_replace_view(spark, view_name)
        spark.sql(f"""
            INSERT OVERWRITE TABLE {table_name}
            SELECT * FROM {view_name}
        """)
        optimize_liquid_clustered_table(spark, table_name)

    data_path = spark_tmp_path + "/DELTA_LIQUID_CLUSTER"

    conf = copy_and_update(delta_writes_enabled_conf,
                           {"spark.sql.sources.partitionOverwriteMode": "DYNAMIC"})

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=conf)
    assert_liquid_clustering_delta_logs_equivalent(data_path)


@allow_non_gpu(*delta_meta_allow, "CreateTableExec")
@allow_non_gpu_conditional(is_databricks173_or_later(),
                           f"{delta_write_fallback_allow},EmptyRelationExec")
@allow_non_gpu_delta_write_if(
    is_databricks173_or_later(),
    reason="DBR 17.3 liquid clustering replaceWhere may use CPU Delta write commands")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_spark_353_or_later(),
                    reason="Create table with cluster by is only supported on delta 3.1+")
def test_delta_insert_overwrite_replace_where_sql_liquid_clustering(spark_tmp_path,
                                                                             spark_tmp_table_factory):

    def write_func(spark, path):
        table_name = spark_tmp_table_factory.get()
        view_name = spark_tmp_table_factory.get()
        create_clustered_table_sql(spark, table_name, path)
        gen_df_and_replace_view(spark, view_name)
        spark.sql(f"""
            INSERT INTO TABLE {table_name}
            REPLACE WHERE b = 'x'
            SELECT * FROM {view_name}
        """)
        optimize_liquid_clustered_table(spark, table_name)

    data_path = spark_tmp_path + "/DELTA_LIQUID_CLUSTER"

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=delta_writes_enabled_conf)
    assert_liquid_clustering_delta_logs_equivalent(data_path)


def do_test_delta_dml_sql_liquid_clustering(spark_tmp_path,
                                                     spark_tmp_table_factory,
                                                     conf: Dict[str, str],
                                                     sql_func: Callable[[str], str]):

    base_data_path = spark_tmp_path + "/DELTA_LIQUID_CLUSTER"
    cpu_data_path = f"{base_data_path}/CPU"
    cpu_table_name = spark_tmp_table_factory.get()
    gpu_data_path = f"{base_data_path}/GPU"
    gpu_table_name = spark_tmp_table_factory.get()

    # DBR 17.3 liquid clustered tables otherwise default into persistent DV writes,
    # which are covered by the existing Delta DML DV fallback tests.
    enable_deletion_vectors = False if is_databricks173_or_later() else None
    with_cpu_session(lambda spark: setup_clustered_table_sql(spark, cpu_data_path,
                                                             cpu_table_name,
                                                             spark_tmp_table_factory.get(),
                                                             enable_deletion_vectors))
    with_cpu_session(lambda spark: setup_clustered_table_sql(spark, gpu_data_path,
                                                             gpu_table_name,
                                                             spark_tmp_table_factory.get(),
                                                             enable_deletion_vectors))

    def modify_table(spark, path):
        table_name = cpu_table_name if path == cpu_data_path else gpu_table_name
        spark.sql(sql_func(table_name))
        optimize_liquid_clustered_table(spark, table_name)

    assert_gpu_and_cpu_writes_are_equal_collect(
        modify_table,
        lambda spark, path: spark.read.format("delta").load(path),
        base_data_path,
        conf=conf)

@allow_non_gpu(*delta_meta_allow)
@allow_non_gpu_conditional(is_databricks173_or_later(),
                           "FileSourceScanExec,ColumnarToRowExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_spark_353_or_later(),
                    reason="Create table with cluster by is only supported on delta 3.1+")
def test_delta_delete_sql_liquid_clustering(spark_tmp_path, spark_tmp_table_factory):

    do_test_delta_dml_sql_liquid_clustering(
        spark_tmp_path, spark_tmp_table_factory, delta_delete_enabled_conf,
        lambda table_name: f"DELETE FROM {table_name} WHERE a > 0")

@allow_non_gpu(*delta_meta_allow, "CreateTableExec", "AppendDataExecV1")
@allow_non_gpu_conditional(is_databricks173_or_later(),
                           "FileSourceScanExec,ColumnarToRowExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_spark_353_or_later(),
                    reason="Create table with cluster by is only supported on delta 3.1+")
@disable_ansi_mode
def test_delta_update_sql_liquid_clustering(spark_tmp_path,
                                            spark_tmp_table_factory):

    do_test_delta_dml_sql_liquid_clustering(
        spark_tmp_path, spark_tmp_table_factory, delta_update_enabled_conf,
        lambda table_name: f"UPDATE {table_name} SET e = e+1 WHERE a > 0")


@allow_non_gpu(*delta_meta_allow)
@allow_non_gpu_conditional(is_spark_400_or_later(), "HashAggregateExec")
@allow_non_gpu_conditional(is_databricks173_or_later(),
                           "FileSourceScanExec,ColumnarToRowExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Spark-RAPIDS plugin supports liquid clustering for Delta IO 3.3+")
def test_delta_merge_sql_liquid_clustering(spark_tmp_path, spark_tmp_table_factory):

    base_source_path = spark_tmp_path + "/DELTA_MERGE_CLUSTERED_SOURCE"
    cpu_source_path = f"{base_source_path}/CPU"
    cpu_source_name = spark_tmp_table_factory.get()
    gpu_source_path = f"{base_source_path}/GPU"
    gpu_source_name = spark_tmp_table_factory.get()
    base_target_path = spark_tmp_path + "/DELTA_MERGE_CLUSTERED_TARGET"
    cpu_target_path = f"{base_target_path}/CPU"
    cpu_target_name = spark_tmp_table_factory.get()
    gpu_target_path = f"{base_target_path}/GPU"
    gpu_target_name = spark_tmp_table_factory.get()

    enable_deletion_vectors = False if is_databricks173_or_later() else None
    with_cpu_session(lambda spark: setup_clustered_table_sql(spark, cpu_source_path,
                                                             cpu_source_name,
                                                             spark_tmp_table_factory.get(),
                                                             enable_deletion_vectors))
    with_cpu_session(lambda spark: setup_clustered_table_sql(spark, gpu_source_path,
                                                             gpu_source_name,
                                                             spark_tmp_table_factory.get(),
                                                             enable_deletion_vectors))
    with_cpu_session(lambda spark: setup_clustered_table_sql(spark, cpu_target_path,
                                                             cpu_target_name,
                                                             spark_tmp_table_factory.get(),
                                                             enable_deletion_vectors))
    with_cpu_session(lambda spark: setup_clustered_table_sql(spark, gpu_target_path,
                                                             gpu_target_name,
                                                             spark_tmp_table_factory.get(),
                                                             enable_deletion_vectors))

    def merge_table(spark, path):
        type = "cpu" if path == cpu_target_path else "gpu"
        source_name = cpu_source_name if type == "cpu" else gpu_source_name
        target_name = cpu_target_name if type == "cpu" else gpu_target_name
        sql = f"""
            MERGE INTO {target_name} as target
            USING {source_name} as source
            ON target.a == source.unique_int
            WHEN MATCHED THEN
              UPDATE SET *
            WHEN NOT MATCHED THEN
              INSERT *
            """
        spark.sql(sql).collect()
        optimize_liquid_clustered_table(spark, target_name)

    read_table = lambda spark, path: spark.read.format("delta").load(path)
    assert_gpu_and_cpu_writes_are_equal_collect(
        merge_table,
        read_table,
        base_target_path,
        conf=delta_merge_enabled_conf)


def create_clustered_delta_table_df(table_name, table_path):
    from delta.tables import DeltaTable
    (DeltaTable.create()
     .tableName(table_name)
     .addColumn("a", dataType="INT")
     .addColumn("b", dataType="STRING")
     .addColumn("c", dataType="STRING")
     .addColumn("d", dataType="INT")
     .addColumn("e", dataType="LONG")
     .clusterBy("a", "b", "d")
     .location(table_path)
     .execute())

def write_to_delta_table_df(spark, path, mode, opts= None):
    if opts is None:
        opts = {}
    gen_list = [("a", int_gen),
                ("b", SetValuesGen(StringType(), ["x"])),
                ("c", string_gen),
                ("d", SetValuesGen(IntegerType(), [1, 2, 3])),
                ("e", long_gen)]
    df_writer = (gen_df(spark, gen_list)
                 .coalesce(1)
                 .write
                 .format("delta")
                 .mode(mode))

    for k, v in opts.items():
        df_writer = df_writer.option(k, v)

    df_writer.save(path)


@allow_non_gpu(*delta_meta_allow, "CreateTableExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_spark_353_or_later(),
                    reason="Create table with cluster by is only supported on delta 3.1+")
def test_delta_append_df_liquid_clustering(spark_tmp_path, spark_tmp_table_factory):
    def write_func(spark, path):
        table_name = spark_tmp_table_factory.get()
        create_clustered_delta_table_df(table_name, path)
        # Create a temp view to select from for the CTAS operation
        write_to_delta_table_df(spark, path, "append")
        optimize_liquid_clustered_table(spark, table_name)

    data_path = spark_tmp_path + "/DELTA_LIQUID_CLUSTER"

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=delta_writes_enabled_conf)
    assert_liquid_clustering_delta_logs_equivalent(data_path)


@allow_non_gpu(*delta_meta_allow, "CreateTableExec")
@delta_lake
@ignore_order
@pytest.mark.parametrize("overwrite_mode", ["STATIC", "DYNAMIC"],
                         ids = lambda val: f"overwrite_mode={val}")
@pytest.mark.skipif(not is_spark_353_or_later(),
                    reason="Create table with cluster by is only supported on delta 3.1+")
def test_delta_insert_overwrite_df_liquid_clustering(spark_tmp_path,
                                                              spark_tmp_table_factory,
                                                              overwrite_mode):
    if is_databricks173_or_later() and overwrite_mode == "DYNAMIC":
        pytest.skip("DBR 17.3 disallows dynamic partition overwrite for liquid clustering")

    def write_func(spark, path):
        table_name = spark_tmp_table_factory.get()
        create_clustered_delta_table_df(table_name, path)
        write_to_delta_table_df(spark, path, "overwrite",
                                opts = {'partitionOverwriteMode': overwrite_mode})
        optimize_liquid_clustered_table(spark, table_name)

    data_path = spark_tmp_path + "/DELTA_LIQUID_CLUSTER"

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=delta_writes_enabled_conf)
    assert_liquid_clustering_delta_logs_equivalent(data_path)


@allow_non_gpu(*delta_meta_allow, "CreateTableExec")
@allow_non_gpu_conditional(is_databricks173_or_later(),
                           f"{delta_write_fallback_allow},EmptyRelationExec")
@allow_non_gpu_delta_write_if(
    is_databricks173_or_later(),
    reason="DBR 17.3 liquid clustering replaceWhere may use CPU Delta write commands")
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_spark_353_or_later(),
                    reason="Create table with cluster by is only supported on delta 3.1+")
def test_delta_insert_overwrite_replace_where_df_liquid_clustering(
        spark_tmp_path, spark_tmp_table_factory):

    def write_func(spark, path):
        table_name = spark_tmp_table_factory.get()
        create_clustered_delta_table_df(table_name, path)
        write_to_delta_table_df(spark, path, "overwrite",
                                opts = {'replaceWhere': " b='x' "})
        optimize_liquid_clustered_table(spark, table_name)

    data_path = spark_tmp_path + "/DELTA_LIQUID_CLUSTER"

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func,
        lambda spark, path: spark.read.format("delta").load(path),
        data_path,
        conf=delta_writes_enabled_conf)
    assert_liquid_clustering_delta_logs_equivalent(data_path)
