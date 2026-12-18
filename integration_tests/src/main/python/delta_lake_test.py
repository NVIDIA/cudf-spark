# Copyright (c) 2022-2026, NVIDIA CORPORATION.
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
from urllib.parse import unquote

import pytest
from conftest import spark_jvm
from pyspark.sql import Row
from asserts import assert_gpu_fallback_collect, assert_gpu_and_cpu_are_equal_collect, \
    assert_cpu_and_gpu_are_equal_collect_with_capture, collect_plan_nodes, plan_metric
from data_gen import *
import delta_lake_utils
from delta_lake_utils import delta_meta_allow, setup_delta_dest_table, \
    deletion_vector_values_with_xfail_reasons, read_delta_path_with_cdf, delta_reorg_xfail, \
    is_oss_delta_lake_42
from marks import allow_non_gpu, allow_non_gpu_conditional, delta_lake, ignore_order
from parquet_test import reader_opt_confs_no_native
from parquet_test_utils import parquet_row_group_midpoints
from spark_session import with_cpu_session, with_gpu_session, is_databricks_runtime, \
    is_spark_320_or_later, is_spark_340_or_later, is_spark_350_or_later, \
    supports_delta_lake_deletion_vectors, is_spark_412_or_later, \
    gpu_supports_delta_dv_scan, is_before_spark_353, is_databricks173_or_later, _get_plugin_conf

_conf = {'spark.rapids.sql.explain': 'ALL'}


def _assert_db173_gpu_delta_scan_if_enabled(spark, df):
    if is_databricks173_or_later() and \
            str(spark.conf.get("spark.rapids.sql.enabled", "false")).lower() == "true":
        plan = df._jdf.queryExecution().executedPlan()
        callback = spark._sc._jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        has_gpu_scan = any(
            callback.contains(plan, scan)
            for scan in ["GpuFileSourceScanExec", "GpuFileGpuScan"])
        assert has_gpu_scan, str(plan)
    return df


def _db_delta_sql_with_gpu_scan_assert(spark, sql):
    return _assert_db173_gpu_delta_scan_if_enabled(spark, spark.sql(sql))


def _db173_native_dv_read_enabled(conf):
    return str(_get_plugin_conf(conf,
                                "spark.cudf.sql.delta.deletionVectors.predicatePushdown.enabled",
                                "true")).lower() == "true" and \
        str(conf.get("spark.databricks.delta.deletionVectors.useMetadataRowIndex",
                     "true")).lower() == "true"


def _db173_expect_delta_dv_cpu_fallback(conf):
    return is_databricks173_or_later() and not _db173_native_dv_read_enabled(conf)


def _assert_delta_dv_read_sql(test_sql, conf):
    if _db173_expect_delta_dv_cpu_fallback(conf):
        assert_gpu_fallback_collect(
            lambda spark: spark.sql(test_sql),
            "FileSourceScanExec",
            conf=conf)
    else:
        assert_gpu_and_cpu_are_equal_collect(
            lambda spark: _db_delta_sql_with_gpu_scan_assert(spark, test_sql),
            conf=conf)


@delta_lake
@allow_non_gpu('FileSourceScanExec')
@pytest.mark.skipif(not (is_databricks_runtime() or is_spark_320_or_later()), \
    reason="Delta Lake is already configured on Databricks and CI supports Delta Lake OSS with Spark 3.2.x so far")
def test_delta_metadata_query_fallback(spark_tmp_table_factory):
    table = spark_tmp_table_factory.get()
    def setup_delta_table(spark):
        df = spark.createDataFrame([(1, 'a'), (2, 'b'), (3, 'c')], ["id", "data"])
        df.write.format("delta").save("/tmp/delta-table/{}".format(table))
    with_cpu_session(setup_delta_table)
    # note that this is just testing that any reads against a delta log json file fall back to CPU and does
    # not test the actual metadata queries that the delta lake plugin generates so does not fully test the
    # plugin code
    assert_gpu_fallback_collect(
        lambda spark : spark.read.json("/tmp/delta-table/{}/_delta_log/00000000000000000000.json".format(table)),
        "FileSourceScanExec", conf = _conf)

@delta_lake
@pytest.mark.skipif(not is_databricks_runtime(), \
    reason="This test is specific to Databricks because we only fall back to CPU for merges on Databricks")
@allow_non_gpu(any = True)
def test_delta_merge_query(spark_tmp_table_factory):
    table_name_1 = spark_tmp_table_factory.get()
    table_name_2 = spark_tmp_table_factory.get()
    def setup_delta_table1(spark):
        df = spark.createDataFrame([('a', 10), ('b', 20)], ["c0", "c1"])
        df.write.format("delta").save("/tmp/delta-table/{}".format(table_name_1))
    def setup_delta_table2(spark):
        df = spark.createDataFrame([('a', 30), ('c', 30)], ["c0", "c1"])
        df.write.format("delta").save("/tmp/delta-table/{}".format(table_name_2))
    with_cpu_session(setup_delta_table1)
    with_cpu_session(setup_delta_table2)
    def merge(spark):
        spark.read.format("delta").load("/tmp/delta-table/{}".format(table_name_1)).createOrReplaceTempView("t1")
        spark.read.format("delta").load("/tmp/delta-table/{}".format(table_name_2)).createOrReplaceTempView("t2")
        return spark.sql("MERGE INTO t1 USING t2 ON t1.c0 = t2.c0 \
            WHEN MATCHED THEN UPDATE SET c1 = t1.c1 + t2.c1 \
            WHEN NOT MATCHED THEN INSERT (c0, c1) VALUES (t2.c0, t2.c1)").collect()
    # run the MERGE on GPU
    with_gpu_session(lambda spark : merge(spark), conf = _conf)
    # check the results on CPU
    result = with_cpu_session(lambda spark: spark.sql("SELECT * FROM t1 ORDER BY c0").collect(), conf=_conf)
    assert [Row(c0='a', c1=40), Row(c0='b', c1=20), Row(c0='c', c1=30)] == result

@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
def test_delta_scan_read(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    def setup_tables(spark):
        setup_delta_dest_table(spark, data_path,
                               dest_table_func=lambda spark: unary_op_df(spark, int_gen),
                               use_cdf=False, enable_deletion_vectors=False)
    with_cpu_session(setup_tables)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql("SELECT * FROM delta.`{}`".format(data_path)))


def prepare_delta_table_with_deletion_vectors(data_path, use_cdf, conf, post_setup_table_sqls):
    num_rows_per_slice = 2048
    num_slices = 3
    target_num_row_groups = 3
    # num_rows_per_slice * 4 bytes per int / target_num_row_groups
    row_group_size = int(num_rows_per_slice * 4 / (target_num_row_groups))
    write_conf = copy_and_update(conf, {
        "parquet.block.size": str(row_group_size)
    })
    def setup_tables(spark):
        num_rows = num_rows_per_slice * num_slices
        setup_delta_dest_table(spark, data_path,
                                dest_table_func=lambda spark: unary_op_df(spark, int_gen, length=num_rows, num_slices=num_slices),
                                use_cdf=use_cdf, enable_deletion_vectors=True)
        for sql in post_setup_table_sqls:
            spark.sql(sql)
    with_cpu_session(setup_tables, conf=write_conf)

    def verify_files_and_row_groups():
        import pyarrow.parquet as pq

        # list files in data_path
        files = [f for f in os.listdir(data_path) if f.endswith(".parquet")]
        files = [f"{data_path}/{f}" for f in files]
        # iterate files to find at least one with more row groups than the target_num_row_groups.
        parquet_file = None
        for f in files:
            metadata = pq.read_metadata(f)
            if metadata.num_row_groups >= target_num_row_groups:
                parquet_file = f
                break
        assert parquet_file is not None, f"Expected at least one parquet file with {target_num_row_groups} row groups in the parquet"
    verify_files_and_row_groups()


def do_test_delta_deletion_vector_read(data_path, use_cdf, conf, test_sql, post_setup_table_sqls=[]):
    prepare_delta_table_with_deletion_vectors(data_path, use_cdf, conf, post_setup_table_sqls)
    _assert_delta_dv_read_sql(test_sql, conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize('keep_order', [True, False])
@pytest.mark.skipif(not gpu_supports_delta_dv_scan(),
                    reason="GPU Delta deletion vector scan support is required")
def test_delta_deletion_vector_combine_files_missing_all_requested_cols(
        spark_tmp_path, keep_order):
    data_path = spark_tmp_path + '/DELTA_DATA'
    conf = {
        'spark.databricks.delta.delete.deletionVectors.persistent': 'true',
        'spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled': 'true',
        'spark.rapids.sql.format.parquet.reader.type': 'MULTITHREADED',
        'spark.rapids.sql.reader.multithreaded.combine.sizeBytes': '1M',
        'spark.rapids.sql.reader.multithreaded.combine.waitTime': '10000',
        'spark.rapids.sql.reader.multithreaded.read.keepOrder': str(keep_order),
        'spark.sql.files.maxPartitionBytes': '1G',
        'spark.sql.files.openCostInBytes': '1',
        'spark.sql.files.minPartitionNum': '1',
        # Databricks background compaction after a DELETE can asynchronously rewrite the
        # DV files and change the file count asserted below.
        'spark.databricks.delta.autoCompact.enabled': 'false',
        'spark.databricks.delta.properties.defaults.autoOptimize.autoCompact': 'false',
        'spark.databricks.delta.delete.enableForceBackgroundAutoCompact': 'false',
    }

    def setup_tables(spark):
        setup_delta_dest_table(
            spark, data_path,
            dest_table_func=lambda spark: spark.range(0, 20, 1, 1)
                .selectExpr('CAST(id AS INT) AS a', 'CAST(id DIV 10 AS INT) AS key'),
            use_cdf=False, enable_deletion_vectors=True, partition_columns=['key'])
        spark.sql(f'DELETE FROM delta.`{data_path}` WHERE a % 5 = 0').collect()
        metrics = _latest_delta_history(spark, data_path)['operationMetrics']
        assert int(metrics.get('numDeletionVectorsAdded', '0')) == 2

        spark.range(20, 40, 1, 1) \
            .selectExpr('CAST(id AS INT) AS a', 'CAST(id * 10 AS INT) AS b', '2 AS key') \
            .write.format('delta').mode('append').option('mergeSchema', 'true').save(data_path)
        spark.sql(f'DELETE FROM delta.`{data_path}` WHERE a >= 20 AND a % 5 = 0').collect()
        metrics = _latest_delta_history(spark, data_path)['operationMetrics']
        assert int(metrics.get('numDeletionVectorsAdded', '0')) == 1
        _assert_no_delta_optimize(spark, data_path)
        assert len(spark.read.format('delta').load(data_path).inputFiles()) == 3

    with_cpu_session(setup_tables, conf=conf)
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.read.format('delta').load(data_path).select('b', 'key'),
        exist_classes=r"Gpu(FileSourceScanExec|FileGpuScan)",
        conf=conf)


@allow_non_gpu("FileSourceScanExec", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("chunk_size", ["2000", "4000", None], ids=idfn)
@pytest.mark.parametrize("dv_predicate_pushdown", [True, False], ids=idfn)
@pytest.mark.parametrize("parquet_reader_type", ["PERFILE", "COALESCING"], ids=idfn)
@pytest.mark.parametrize("use_metadata_row_index", [True, False], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
def test_delta_deletion_vector_read(spark_tmp_path, chunk_size, use_cdf, dv_predicate_pushdown, parquet_reader_type, use_metadata_row_index):
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {"spark.databricks.delta.delete.deletionVectors.persistent": "true",
            "spark.rapids.sql.reader.chunked": f"{chunk_size is not None}",
            "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": f"{dv_predicate_pushdown}",
            "spark.rapids.sql.format.parquet.reader.type": f"{parquet_reader_type}",
            "spark.rapids.sql.reader.batchSizeBytes": f"{chunk_size if chunk_size is not None else '0'}",
            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": f"{use_metadata_row_index}"}

    do_test_delta_deletion_vector_read(
        data_path, use_cdf, conf,
        f"SELECT * FROM delta.`{data_path}`",
        post_setup_table_sqls=[
            "INSERT INTO delta.`{}` VALUES(1)".format(data_path),
            "DELETE FROM delta.`{}` WHERE a = 1".format(data_path)
        ])


# Direct planning of DeltaCDFRelation is supported by OSS Delta 3.3+, which this project uses with
# Spark 3.5.3+. Earlier Delta versions retain the V1 row scan and must allow that CPU fallback.
cdf_fallback = ["RowDataSourceScanExec"] if is_before_spark_353() else []


@allow_non_gpu(*cdf_fallback, *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_databricks_runtime(), reason="OSS Delta CDF test")
@pytest.mark.skipif(is_before_spark_353(), reason="GPU CDF reads require OSS Delta 3.3+")
@pytest.mark.parametrize("column_mapping", [False, True], ids=["legacy_schema", "end_version_schema"])
def test_delta_cdf_read_stays_columnar(spark_tmp_path, column_mapping):
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {} if not column_mapping else {
        "spark.databricks.delta.properties.defaults.columnMapping.mode": "name",
        "spark.databricks.delta.properties.defaults.minReaderVersion": "2",
        "spark.databricks.delta.properties.defaults.minWriterVersion": "5",
        "spark.sql.parquet.fieldId.read.enabled": "true"
    }

    with_cpu_session(
        lambda spark: setup_delta_dest_table(
            spark,
            data_path,
            dest_table_func=lambda spark: spark.createDataFrame(
                [(1, "a"), (2, "b"), (3, "a")], ["id", "data"]),
            use_cdf=True),
        conf=conf)

    def read_cdf(spark):
        return spark.read.format("delta") \
            .option("readChangeFeed", "true") \
            .option("startingVersion", 0) \
            .load(data_path) \
            .groupBy("_change_type") \
            .count()

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        read_cdf,
        exist_classes="GpuFileSourceScanExec,GpuHashAggregateExec",
        non_exist_classes="RowDataSourceScanExec",
        conf=conf)


# AQE can replace the final aggregate over an empty CDF with an empty CPU relation.
@allow_non_gpu("RDDScanExec", "EmptyRelationExec", "LocalTableScanExec", *delta_meta_allow)
@allow_non_gpu_conditional(is_databricks_runtime(), "RowDataSourceScanExec")
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_353(),
                    reason="GPU CDF reads require OSS Delta 3.3+")
@pytest.mark.parametrize("aqe_enabled", ["true", "false"])
@pytest.mark.parametrize("optimize_only", [True, False], ids=["empty_cdf", "nonempty_cdf"])
@pytest.mark.parametrize("project_and_filter", [False, True], ids=["metadata", "renamed_filtered"])
def test_delta_cdf_optimize_range_preserves_attributes(
        spark_tmp_path, aqe_enabled, optimize_only, project_and_filter):
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {
        "spark.sql.adaptive.enabled": aqe_enabled,
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false",
    }

    def setup(spark):
        spark.range(20).repartition(2).write.format("delta") \
            .option("delta.enableChangeDataFeed", "true").save(data_path)
        spark.sql(f"OPTIMIZE delta.`{data_path}`").collect()
        history = spark.sql(f"DESCRIBE HISTORY delta.`{data_path}` LIMIT 1").first()
        assert history.operation == "OPTIMIZE"
        assert int(history.operationMetrics["numRemovedFiles"]) == 2
        return history.version

    optimize_version = with_cpu_session(setup, conf=conf)

    def read_cdf(spark):
        changes = spark.read.format("delta") \
            .option("readChangeFeed", "true") \
            .option("startingVersion", optimize_version if optimize_only else 0) \
            .option("endingVersion", optimize_version).load(data_path)
        if project_and_filter:
            # Preserve pushed predicates and reordered/renamed outputs as well as metadata IDs.
            return changes.where("id >= 10 AND _change_type = 'insert'") \
                .selectExpr("_change_type AS change", "_commit_version AS version") \
                .groupBy("version", "change").count()
        return changes.groupBy("_commit_version", "_change_type").count()

    expected = [] if optimize_only else [
        Row(version=0, change="insert", count=10) if project_and_filter else
        Row(_commit_version=0, _change_type="insert", count=20)]
    assert with_cpu_session(lambda spark: read_cdf(spark).collect(), conf=conf) == expected

    def assert_gpu_plan(cpu_plan, gpu_plan):
        callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        if optimize_only and aqe_enabled == "true":
            # AQE can eliminate the aggregate entirely. Its initial CPU plan still proves that
            # the CDF strategy exposed the internal read instead of retaining an opaque row scan.
            if not is_databricks_runtime() and \
                    gpu_plan.getClass().getSimpleName() == "AdaptiveSparkPlanExec":
                callback.assertNotContain(gpu_plan.initialPlan(), "RowDataSourceScanExec")
        else:
            callback.assertContains(gpu_plan, "GpuHashAggregateExec")
        if not optimize_only and not is_databricks_runtime():
            callback.assertContains(gpu_plan, "GpuFileSourceScanExec")

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        read_cdf,
        # Databricks uses native CDF planning, which can retain a CPU row scan. OSS must use
        # the strategy under test rather than silently falling back to that opaque scan.
        non_exist_classes="" if is_databricks_runtime() else "RowDataSourceScanExec",
        conf=conf,
        gpu_plan_assertion=assert_gpu_plan)


def _test_delta_deletion_vector_read_with_cdf(
        spark_tmp_path, chunk_size, parquet_reader_type, expect_fallback):
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {"spark.databricks.delta.delete.deletionVectors.persistent": "true",
            "spark.rapids.sql.reader.chunked": f"{chunk_size is not None}",
            "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
            "spark.rapids.sql.format.parquet.reader.type": f"{parquet_reader_type}",
            "spark.rapids.sql.reader.batchSizeBytes": f"{chunk_size if chunk_size is not None else '0'}",
            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true"}

    prepare_delta_table_with_deletion_vectors(data_path, True, conf, post_setup_table_sqls=[
        "INSERT INTO delta.`{}` VALUES(1)".format(data_path),
        "DELETE FROM delta.`{}` WHERE a = 1".format(data_path)
    ])

    def read_cdf(spark):
        return read_delta_path_with_cdf(spark, data_path)

    if expect_fallback:
        # Delta 2.4 hides the internal scan behind a V1 row scan. Delta 3.3+ exposes the internal
        # file scan, which still falls back when deletion vectors are not supported on the GPU.
        fallback_class = "RowDataSourceScanExec" if is_before_spark_353() \
            else "FileSourceScanExec"
        assert_gpu_fallback_collect(
            read_cdf,
            fallback_class,
            conf=conf)
    else:
        assert_gpu_and_cpu_are_equal_collect(read_cdf, conf=conf)


@allow_non_gpu(*cdf_fallback, *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("chunk_size", ["2000", "4000", None], ids=idfn)
@pytest.mark.parametrize("parquet_reader_type", ["PERFILE", "COALESCING", "MULTITHREADED"], ids=idfn)
@pytest.mark.skipif(not gpu_supports_delta_dv_scan(),
                    reason="GPU Delta deletion vector scan support is required")
@pytest.mark.skipif(is_databricks_runtime(), reason="https://github.com/NVIDIA/cudf-spark/issues/15365")
def test_delta_deletion_vector_read_with_cdf(spark_tmp_path, chunk_size, parquet_reader_type):
    _test_delta_deletion_vector_read_with_cdf(
        spark_tmp_path, chunk_size, parquet_reader_type, expect_fallback=False)


@allow_non_gpu("ColumnarToRowExec", *cdf_fallback, *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("chunk_size", ["2000", "4000", None], ids=idfn)
@pytest.mark.parametrize("parquet_reader_type", ["PERFILE", "COALESCING", "MULTITHREADED"], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector feature is required")
@pytest.mark.skipif(gpu_supports_delta_dv_scan(),
                    reason="GPU Delta deletion vector scans are supported")
def test_delta_deletion_vector_read_with_cdf_fallback(
        spark_tmp_path, chunk_size, parquet_reader_type):
    _test_delta_deletion_vector_read_with_cdf(
        spark_tmp_path, chunk_size, parquet_reader_type, expect_fallback=True)


def _create_delta_cdf_mixed_filter_files(spark, data_path, second_file_partition):
    # Create one physical file in part=0.
    setup_delta_dest_table(
        spark,
        data_path,
        dest_table_func=lambda spark: spark.range(0, 10, 1, 1).selectExpr(
            "CAST(id AS INT) AS id",
            "CAST(0 AS INT) AS part"),
        use_cdf=True,
        enable_deletion_vectors=True,
        partition_columns=["part"])

    # Create a second physical file.
    spark.range(100, 110, 1, 1).selectExpr(
        "CAST(id AS INT) AS id",
        f"CAST({second_file_partition} AS INT) AS part"
    ).write.format("delta") \
        .mode("append") \
        .partitionBy("part") \
        .save(data_path)

    # Give the part=0 file containing ids 0-9 an existing DV.
    first_delete_count = spark.sql(
        f"DELETE FROM delta.`{data_path}` WHERE part = 0 AND id = 0"
    ).collect()[0][0]
    assert first_delete_count == 1


def _latest_delta_history(spark, data_path):
    return spark.sql(
        f"DESCRIBE HISTORY delta.`{data_path}` LIMIT 1"
    ).select("version", "operationMetrics").first()


def _assert_no_delta_optimize(spark, data_path):
    # Background compaction commits an OPTIMIZE that rewrites the files asserted on by callers.
    operations = [r.operation for r in spark.sql(
        f"DESCRIBE HISTORY delta.`{data_path}`").select("operation").collect()]
    assert "OPTIMIZE" not in operations, f"Unexpected compaction in Delta history: {operations}"


def _commit_delta_cdf_mixed_filter_delete(spark, data_path, delete_condition):
    # In one commit, fully remove the remaining rows from the DV-bearing first file
    # and partially delete the second file.
    mixed_delete_count = spark.sql(
        f"""
        DELETE FROM delta.`{data_path}`
        WHERE {delete_condition}
        """
    ).collect()[0][0]
    assert mixed_delete_count == 11

    history = _latest_delta_history(spark, data_path)
    metrics = history["operationMetrics"]

    assert int(metrics.get("numRemovedFiles", "0")) == 1
    # The fully removed file removes its existing DV.
    assert int(metrics.get("numDeletionVectorsRemoved", "0")) == 1
    # The partially deleted file receives its first DV.
    assert int(metrics.get("numDeletionVectorsAdded", "0")) == 1
    return history["version"]


def _setup_delta_cdf_mixed_filter_different_partitions(spark, data_path):
    _create_delta_cdf_mixed_filter_files(spark, data_path, second_file_partition=1)
    return _commit_delta_cdf_mixed_filter_delete(
        spark,
        data_path,
        "part = 0 OR (part = 1 AND id IN (100, 101))")


def _setup_delta_cdf_mixed_filter_same_partition(spark, data_path):
    _create_delta_cdf_mixed_filter_files(spark, data_path, second_file_partition=0)

    physical_files = spark.read.format("delta").load(data_path) \
        .selectExpr("part", "input_file_name() AS file") \
        .distinct() \
        .collect()
    assert len(physical_files) == 2
    assert {row.part for row in physical_files} == {0}

    return _commit_delta_cdf_mixed_filter_delete(
        spark,
        data_path,
        """
        part = 0 AND (
            (id >= 1 AND id < 10)
            OR id IN (100, 101)
        )
        """)


def _setup_delta_cdf_dv_to_dv_transition(spark, data_path):
    setup_delta_dest_table(
        spark,
        data_path,
        dest_table_func=lambda spark: spark.range(0, 10, 1, 1).selectExpr(
            "CAST(id AS INT) AS id",
            "CAST(0 AS INT) AS part"),
        use_cdf=True,
        enable_deletion_vectors=True,
        partition_columns=["part"])
    base_version = _latest_delta_history(spark, data_path)["version"]

    # Create a historical version whose file has a DV masking id=0.
    first_delete_count = spark.sql(
        f"DELETE FROM delta.`{data_path}` WHERE id = 0"
    ).collect()[0][0]
    assert first_delete_count == 1
    delete_zero_version = _latest_delta_history(spark, data_path)["version"]

    # Return to the original file without a DV, then create a different DV masking id=1.
    spark.sql(
        f"RESTORE TABLE delta.`{data_path}` TO VERSION AS OF {base_version}"
    ).collect()
    second_delete_count = spark.sql(
        f"DELETE FROM delta.`{data_path}` WHERE id = 1"
    ).collect()[0][0]
    assert second_delete_count == 1

    # Restore the DV masking id=0. The commit replaces the current DV masking id=1,
    # so both the deleted-row and re-added-row bitmap differences are non-empty.
    spark.sql(
        f"RESTORE TABLE delta.`{data_path}` TO VERSION AS OF {delete_zero_version}"
    ).collect()
    restore_version = _latest_delta_history(spark, data_path)["version"]

    # Verify that this commit really exercises the old-DV/new-DV CDF path for one file.
    commit_actions = spark.read.json(
        f"{data_path}/_delta_log/{restore_version:020d}.json")
    add_actions = commit_actions.where("add IS NOT NULL") \
        .select("add.path", "add.deletionVector").collect()
    remove_actions = commit_actions.where("remove IS NOT NULL") \
        .select("remove.path", "remove.deletionVector").collect()
    assert len(add_actions) == 1
    assert len(remove_actions) == 1
    assert add_actions[0].path == remove_actions[0].path
    assert add_actions[0].deletionVector is not None
    assert remove_actions[0].deletionVector is not None
    assert add_actions[0].deletionVector != remove_actions[0].deletionVector
    assert "cdc" not in commit_actions.columns or \
        commit_actions.where("cdc IS NOT NULL").count() == 0

    return restore_version


def _delta_cdf_mixed_filter_expected_rows(second_file_partition):
    return [
        Row(id=i, part=0, _change_type="delete")
        for i in range(1, 10)
    ] + [
        Row(id=i, part=second_file_partition, _change_type="delete")
        for i in (100, 101)
    ]


def _run_delta_cdf_commit_read_test(
        spark_tmp_path, parquet_reader_type, setup_table, expected):
    data_path = spark_tmp_path + "/DELTA_DATA"

    conf = {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        "spark.rapids.sql.format.parquet.reader.type": parquet_reader_type,
    }

    commit_version = with_cpu_session(
        lambda spark: setup_table(spark, data_path),
        conf=conf)

    def read_cdf_commit(spark):
        return spark.read.format("delta") \
            .option("readChangeFeed", "true") \
            .option("startingVersion", str(commit_version)) \
            .option("endingVersion", str(commit_version)) \
            .load(data_path) \
            .select("id", "part", "_change_type")

    # Verify that the setup produced exactly the intended CDF rows.
    actual = with_cpu_session(
        lambda spark: read_cdf_commit(spark).collect(),
        conf=conf)
    assert sorted(actual, key=lambda row: (row.part, row.id)) == expected

    # Ensure the CDF scans run on the GPU; do not allow an IF_NOT_CONTAINED
    # branch to pass through a silent CPU fallback.
    assert_gpu_and_cpu_are_equal_collect(
        read_cdf_commit,
        conf=conf)

    # Exercise the row-count-only path by pruning the data column. The alive row count must
    # respect the row-index filters before partition values are appended.
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: read_cdf_commit(spark).select("part", "_change_type"),
        conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize(
    "parquet_reader_type",
    ["MULTITHREADED", "COALESCING"],
    ids=idfn)
@pytest.mark.skipif(
    not supports_delta_lake_deletion_vectors(),
    reason="Delta Lake deletion vector support is required")
@pytest.mark.skipif(
    is_before_spark_353(),
    reason="Spark-RAPIDS native deletion vector reads require Spark 3.5.3+")
@pytest.mark.skipif(
    is_databricks_runtime(),
    reason="https://github.com/NVIDIA/cudf-spark/issues/15365")
def test_delta_cdf_mixed_row_index_filter_types_different_partitions(
        spark_tmp_path, parquet_reader_type):
    """
    Exercise a single CDF commit containing both row-index-filter semantics:

    * part=0 already has a DV and is then fully removed. Its RemoveFile retains
        the old DV and is read with IF_CONTAINED.
    * part=1 is partially deleted. Delta compares its old/new DVs and reads the
        generated difference bitmap with IF_NOT_CONTAINED.

    Delta places the two filter types in separate scan relations under one CDF
    Union, but both must execute correctly in the same query.
    """
    _run_delta_cdf_commit_read_test(
        spark_tmp_path,
        parquet_reader_type,
        setup_table=_setup_delta_cdf_mixed_filter_different_partitions,
        expected=_delta_cdf_mixed_filter_expected_rows(second_file_partition=1))


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize(
    "parquet_reader_type",
    ["MULTITHREADED", "COALESCING"],
    ids=idfn)
@pytest.mark.skipif(
    not supports_delta_lake_deletion_vectors(),
    reason="Delta Lake deletion vector support is required")
@pytest.mark.skipif(
    is_before_spark_353(),
    reason="Spark-RAPIDS native deletion vector reads require Spark 3.5.3+")
@pytest.mark.skipif(
    is_databricks_runtime(),
    reason="https://github.com/NVIDIA/cudf-spark/issues/15365")
def test_delta_cdf_mixed_row_index_filter_types_same_delta_partition(
        spark_tmp_path, parquet_reader_type):
    """
    Exercise both row-index-filter semantics on separate physical files with the
    same Delta partition value. The files are still read by separate CDF scan relations.
    """
    _run_delta_cdf_commit_read_test(
        spark_tmp_path,
        parquet_reader_type,
        setup_table=_setup_delta_cdf_mixed_filter_same_partition,
        expected=_delta_cdf_mixed_filter_expected_rows(second_file_partition=0))


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize(
    "parquet_reader_type",
    ["MULTITHREADED", "COALESCING"],
    ids=idfn)
@pytest.mark.skipif(
    not supports_delta_lake_deletion_vectors(),
    reason="Delta Lake deletion vector support is required")
@pytest.mark.skipif(
    is_before_spark_353(),
    reason="Spark-RAPIDS native deletion vector reads require Spark 3.5.3+")
@pytest.mark.skipif(
    is_databricks_runtime(),
    reason="https://github.com/NVIDIA/cudf-spark/issues/15365")
def test_delta_cdf_dv_to_dv_transition(spark_tmp_path, parquet_reader_type):
    """
    Restore between two non-nested DVs for the same physical file. Delta must report
    rows newly masked by the restored DV as deleted and rows masked only by the old DV
    as re-added.
    """
    _run_delta_cdf_commit_read_test(
        spark_tmp_path,
        parquet_reader_type,
        setup_table=_setup_delta_cdf_dv_to_dv_transition,
        expected=[
            Row(id=0, part=0, _change_type="delete"),
            Row(id=1, part=0, _change_type="insert"),
        ])


@allow_non_gpu("FileSourceScanExec", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("chunk_size", ["2000", "4000", None], ids=idfn)
@pytest.mark.parametrize("dv_predicate_pushdown", [True, False], ids=idfn)
@pytest.mark.parametrize("use_metadata_row_index", [True, False], ids=idfn)
@pytest.mark.parametrize("combine_size", ["0", "1M"], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
def test_delta_deletion_vector_multithreaded_read(spark_tmp_path, chunk_size, use_cdf,
                                                  dv_predicate_pushdown, use_metadata_row_index,
                                                  combine_size):
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {"spark.databricks.delta.delete.deletionVectors.persistent": "true",
            "spark.rapids.sql.reader.chunked": f"{chunk_size is not None}",
            "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": f"{dv_predicate_pushdown}",
            "spark.rapids.sql.format.parquet.reader.type": "MULTITHREADED",
            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": f"{use_metadata_row_index}",
            "spark.rapids.sql.reader.batchSizeBytes": f"{chunk_size if chunk_size is not None else '0'}",
            "spark.rapids.sql.reader.multithreaded.combine.sizeBytes": f"{combine_size}"}

    do_test_delta_deletion_vector_read(
        data_path, use_cdf, conf,
        f"SELECT * FROM delta.`{data_path}`",
        post_setup_table_sqls=[
            "INSERT INTO delta.`{}` VALUES(1)".format(data_path),
            "DELETE FROM delta.`{}` WHERE a = 1".format(data_path)
        ])


@allow_non_gpu("FileSourceScanExec", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("dv_predicate_pushdown", [True, False], ids=idfn)
@pytest.mark.parametrize("use_metadata_row_index", [True, False], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
@pytest.mark.skipif(is_databricks_runtime(), reason="This test is currently failing on Databricks due to https://github.com/nviDIA/spark-rapids/issues/14319")
def test_delta_deletion_vector_multithreaded_combine_count_star(
        spark_tmp_path, use_cdf,  dv_predicate_pushdown, use_metadata_row_index):
    """
    This test verifies the case when reading no columns from a Delta table with deletion vectors.
    In this case, the plugin will create a ColumnarBatch with 0 columns but with a valid row count.
    We should still take the deleted row count into account to make sure the row count in the
    ColumnarBatch is correct.
    """

    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {"spark.databricks.delta.delete.deletionVectors.persistent": "true",
            "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": f"{dv_predicate_pushdown}",
            "spark.rapids.sql.format.parquet.reader.type": "MULTITHREADED",
            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": f"{use_metadata_row_index}",
            "spark.rapids.sql.reader.multithreaded.combine.sizeBytes": "1M",
            "spark.sql.files.maxRecordsPerFile": "200" # set a small maxRecordsPerFile to create more than 1 file in each partition
            }

    def setup_tables(spark):
        col_a_gen = IntegerGen(min_val=0, max_val=100, nullable=False, special_cases=[1, 2, 3])
        col_b_gen = IntegerGen(min_val=0, max_val=32, nullable=False, special_cases=[0])
        num_rows = 20480 # make sure we have enough rows to create multiple files in each partition
        setup_delta_dest_table(spark, data_path,
                               dest_table_func=lambda spark: two_col_df(spark, col_a_gen, col_b_gen, length=num_rows),
                               use_cdf=False, enable_deletion_vectors=True, partition_columns=["b"])
        spark.sql(f"INSERT INTO delta.`{data_path}` VALUES(1, 0)") # make sure there will be a file with one row with a = 1, which will be deleted.
        spark.sql(f"INSERT INTO delta.`{data_path}` VALUES(1, 33)") # make sure there will be a partition with only 1 row, which will be deleted.
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 1")
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 2")
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 3")
    with_cpu_session(setup_tables, conf=conf)

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql(f"SELECT count(*) FROM delta.`{data_path}` WHERE b = 0"),
        conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not gpu_supports_delta_dv_scan(),
                    reason="GPU Delta deletion vector scan support is required")
@pytest.mark.skipif(is_databricks_runtime(),
                    reason="This test targets the OSS multithreaded Delta reader")
def test_delta_deletion_vector_multithreaded_combine_count_star_mixed_dv_no_dv(
        spark_tmp_path):
    """
    Verifies COUNT(*) for one combined batch containing a DV file and a non-DV file.
    The DV file has 5 alive rows and the non-DV file has 20, so the result must be 25.
    """
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.optimizeMetadataQuery.enabled": "false",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        "spark.rapids.sql.format.parquet.reader.type": "MULTITHREADED",
        "spark.rapids.sql.reader.multithreaded.combine.sizeBytes": "1M",
        "spark.sql.files.maxPartitionBytes": "1G",
        "spark.sql.files.openCostInBytes": "1",
        "spark.sql.files.minPartitionNum": "1",
    }

    def setup_tables(spark):
        setup_delta_dest_table(
            spark,
            data_path,
            dest_table_func=lambda spark: spark.range(0, 10, 1, 1)
                .selectExpr("CAST(id AS INT) AS a"),
            use_cdf=False,
            enable_deletion_vectors=True)

        delete_count = spark.sql(
            f"DELETE FROM delta.`{data_path}` WHERE a < 5").collect()[0][0]
        assert delete_count == 5
        delete_metrics = _latest_delta_history(spark, data_path)["operationMetrics"]
        assert int(delete_metrics.get("numDeletionVectorsAdded", "0")) == 1

        spark.range(10, 30, 1, 1) \
            .selectExpr("CAST(id AS INT) AS a") \
            .write.format("delta").mode("append").save(data_path)
        active_files = spark.read.format("delta").load(data_path).inputFiles()
        assert len(active_files) == 2, \
            f"Expected one DV file and one non-DV file, got {active_files}"

    with_cpu_session(setup_tables, conf=conf)

    num_partitions = with_gpu_session(
        lambda spark: spark.read.format("delta").load(data_path)
            .select("a").rdd.getNumPartitions(),
        conf=conf)
    assert num_partitions == 1, \
        f"Expected both files in one FilePartition, got {num_partitions}"

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.sql(f"SELECT count(*) FROM delta.`{data_path}`"),
        exist_classes=r"Gpu(FileSourceScanExec|FileGpuScan).*ReadSchema: struct<>",
        conf=conf)


@allow_non_gpu("FileSourceScanExec", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("dv_predicate_pushdown", [True, False], ids=idfn)
@pytest.mark.parametrize("use_metadata_row_index", [True, False], ids=idfn)
@pytest.mark.parametrize("combine_size", ["0", "1M"], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
def test_delta_deletion_vector_multithreaded_read_partitioned_table(
        spark_tmp_path, dv_predicate_pushdown, use_metadata_row_index, combine_size):
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {"spark.databricks.delta.delete.deletionVectors.persistent": "true",
            "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": f"{dv_predicate_pushdown}",
            "spark.rapids.sql.format.parquet.reader.type": "MULTITHREADED",
            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": f"{use_metadata_row_index}",
            "spark.rapids.sql.reader.multithreaded.combine.sizeBytes": f"{combine_size}",
            "spark.sql.files.maxRecordsPerFile": "200" # set a small maxRecordsPerFile to create more than 1 file in each partition
            }

    def setup_tables(spark):
        col_a_gen = IntegerGen(min_val=0, max_val=100, nullable=False, special_cases=[1])
        col_b_gen = IntegerGen(min_val=0, max_val=32, nullable=False, special_cases=[0])
        setup_delta_dest_table(spark, data_path,
                               dest_table_func=lambda spark: two_col_df(spark, col_a_gen, col_b_gen, length=20480),
                               use_cdf=False, enable_deletion_vectors=True, partition_columns=["b"])
        spark.sql(f"INSERT INTO delta.`{data_path}` VALUES(1, 0)") # make sure there will be a file with one row with a = 1, which will be deleted.
        spark.sql(f"INSERT INTO delta.`{data_path}` VALUES(1, 33)") # make sure there will be a partition with only 1 row, which will be deleted.
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 1")
    with_cpu_session(setup_tables, conf=conf)

    _assert_delta_dv_read_sql("SELECT * FROM delta.`{}`".format(data_path), conf)


@allow_non_gpu("FileSourceScanExec", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("use_chunked_reader", [True, False], ids=idfn)
@pytest.mark.parametrize("dv_predicate_pushdown", [True, False], ids=idfn)
@pytest.mark.parametrize("parquet_reader_type", ["PERFILE", "COALESCING", "MULTITHREADED"], ids=idfn)
@pytest.mark.parametrize("use_metadata_row_index", [True, False], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
def test_delta_empty_deletion_vector_read(spark_tmp_path, use_chunked_reader, use_cdf, dv_predicate_pushdown, parquet_reader_type, use_metadata_row_index):
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {"spark.databricks.delta.delete.deletionVectors.persistent": "true",
            "spark.rapids.sql.reader.chunked": f"{use_chunked_reader}",
            "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": f"{dv_predicate_pushdown}",
            "spark.rapids.sql.format.parquet.reader.type": f"{parquet_reader_type}",
            "spark.databricks.delta.deletionVectors.useMetadataRowIndex": f"{use_metadata_row_index}"}
    do_test_delta_deletion_vector_read(data_path, use_cdf, conf, f"SELECT * FROM delta.`{data_path}`")


def do_test_scan_split(spark_tmp_path, enable_deletion_vectors, expected_num_partitions,
                       post_setup_table_func=None, conf=None, expected_fallback=False):
    import os
    import math

    data_path = spark_tmp_path + "/DELTA_DATA"
    num_rows = 2048
    def setup_tables(spark):
        setup_delta_dest_table(spark, data_path,
                               dest_table_func=lambda spark: unary_op_df(spark, int_gen, length=num_rows, num_slices=1),
                               use_cdf=False, enable_deletion_vectors=enable_deletion_vectors)
        if post_setup_table_func:
            post_setup_table_func(spark, data_path)
    target_num_row_groups = 2
    row_group_size = int(num_rows * 4 / target_num_row_groups) # num_rows * 4 bytes per int / target_num_row_groups
    table_setup_conf = {"parquet.block.size": str(row_group_size)}
    with_cpu_session(setup_tables, table_setup_conf)
    # Verify that we have 1 file with 2 row groups
    def verify_files_and_row_groups():
        # list files in data_path
        files = [f for f in os.listdir(data_path) if f.endswith(".parquet")]
        files = [f"{data_path}/{f}" for f in files]
        # find the most recently modified parquet file
        most_recent_file = max(files, key=os.path.getmtime)
        parquet_file = most_recent_file

        import pyarrow.parquet as pq
        metadata = pq.read_metadata(parquet_file)
        assert metadata.num_row_groups == target_num_row_groups, f"Expected {target_num_row_groups} row groups in the parquet"
        return parquet_file
    data_file = verify_files_and_row_groups()
    file_size = os.path.getsize(data_file)

    read_conf = {"spark.sql.files.maxPartitionBytes": str(math.ceil(file_size/2.0))}
    if conf:
        read_conf = copy_and_update(read_conf, conf)

    read_sql = "SELECT * from delta.`{}`".format(data_path)
    if expected_fallback:
        assert_gpu_fallback_collect(
            lambda spark: spark.sql(read_sql),
            "FileSourceScanExec",
            conf=read_conf)
    else:
        def get_num_partitions(spark):
            df = _db_delta_sql_with_gpu_scan_assert(spark, read_sql)
            return df.rdd.getNumPartitions()
        num_partitions = with_gpu_session(get_num_partitions, conf=read_conf)
        assert num_partitions == expected_num_partitions, f"Expected {expected_num_partitions} partitions for split read"
        assert_gpu_and_cpu_are_equal_collect(
            lambda spark: _db_delta_sql_with_gpu_scan_assert(spark, read_sql), conf=read_conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(is_databricks_runtime() and not is_databricks173_or_later(),
                    reason="Scan split works differently on Databricks before 17.3")
def test_delta_scan_split_with_no_dv(spark_tmp_path):
    do_test_scan_split(spark_tmp_path, enable_deletion_vectors=False, expected_num_partitions=2)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(is_databricks_runtime() and not is_databricks173_or_later(),
                    reason="Deletion vector scan is not supported on Databricks before 17.3")
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Spark-RAPIDS supports scan with deletion vectors starting in Spark 3.5.3")
def test_delta_scan_split_with_DV_enabled_with_no_DV(spark_tmp_path):
    do_test_scan_split(spark_tmp_path, enable_deletion_vectors=True, expected_num_partitions=2)


@allow_non_gpu("FileSourceScanExec", *delta_meta_allow)
@delta_lake
@pytest.mark.parametrize("pushdown_dv_predicate", [True, False], ids=idfn)
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Spark-RAPIDS supports scan with deletion vectors starting in Spark 3.5.3")
def test_delta_scan_split_with_DV_enabled_with_DVs(spark_tmp_path, pushdown_dv_predicate):
    def do_delete(spark, data_path):
        num_deleted = spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 0").collect()[0][0]
        assert num_deleted > 0, "Expected some rows to be deleted"
        metrics = _latest_delta_history(spark, data_path)["operationMetrics"]
        assert int(metrics.get("numDeletionVectorsAdded", "0")) > 0, metrics
    # The cuDF-based reader supports file splits. On DBR 17.3, disabling native DV
    # predicate pushdown falls back to CPU rather than using the old materialized GPU reader.
    expected_fallback = is_databricks173_or_later() and not pushdown_dv_predicate
    expected_num_partitions = 2 if pushdown_dv_predicate or expected_fallback else 1
    conf = {"spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": f"{pushdown_dv_predicate}"}
    do_test_scan_split(spark_tmp_path, enable_deletion_vectors=True,
                       expected_num_partitions=expected_num_partitions,
                       post_setup_table_func=do_delete, conf=conf,
                       expected_fallback=expected_fallback)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.parametrize("pushdown_dv_predicate", [True, False], ids=idfn)
@pytest.mark.skipif(is_databricks_runtime() and not is_databricks173_or_later(),
                    reason="Deletion vector scan is not supported on Databricks before 17.3")
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Spark-RAPIDS supports scan with deletion vectors starting in Spark 3.5.3")
def test_delta_scan_split_with_DV_disabled_with_DVs(spark_tmp_path, pushdown_dv_predicate):
    def do_delete_and_disable_DV(spark, data_path):
        num_deleted = spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 0").collect()[0][0]
        assert num_deleted > 0, "Expected some rows to be deleted"
        metrics = _latest_delta_history(spark, data_path)["operationMetrics"]
        assert int(metrics.get("numDeletionVectorsAdded", "0")) > 0, metrics
        spark.sql(f"ALTER TABLE delta.`{data_path}` SET TBLPROPERTIES " +
                  "('delta.enableDeletionVectors' = 'false')")
    # Existing files retain their deletion vectors after the table property is disabled.
    # DBR 17.3 needs native DV predicate pushdown for a GPU scan, as in the enabled-table test.
    expected_fallback = is_databricks173_or_later() and not pushdown_dv_predicate
    expected_num_partitions = 2 if pushdown_dv_predicate or expected_fallback else 1
    conf = {"spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": f"{pushdown_dv_predicate}"}
    do_test_scan_split(spark_tmp_path, enable_deletion_vectors=True,
                       expected_num_partitions=expected_num_partitions,
                       post_setup_table_func=do_delete_and_disable_DV, conf=conf,
                       expected_fallback=expected_fallback)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(is_databricks_runtime() and not is_databricks173_or_later(),
                    reason="Deletion vector scan is not supported on Databricks before 17.3")
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Spark-RAPIDS supports scan with deletion vectors starting in Spark 3.5.3")
@delta_reorg_xfail
def test_delta_scan_split_with_DV_enabled_after_DVs_materialized(spark_tmp_path):
    def do_delete_and_reorg(spark, data_path):
        num_deleted = spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 0").collect()[0][0]
        assert num_deleted > 0, "Expected some rows to be deleted"
        metrics = _latest_delta_history(spark, data_path)["operationMetrics"]
        assert int(metrics.get("numDeletionVectorsAdded", "0")) > 0, metrics
        spark.sql(f"REORG table delta.`{data_path}` APPLY (PURGE)") # will rewrite files to purge soft-deleted data
        metrics = _latest_delta_history(spark, data_path)["operationMetrics"]
        assert int(metrics.get("numDeletionVectorsRemoved", "0")) > 0, metrics
    do_test_scan_split(spark_tmp_path, enable_deletion_vectors=True, expected_num_partitions=2, post_setup_table_func=do_delete_and_reorg)


# ID mapping is supported starting in Delta Lake 2.2, but currently cannot distinguish
# Delta Lake 2.1 from 2.2 in tests. https://github.com/NVIDIA/spark-rapids/issues/9276
column_mappings = ["name"]
if is_spark_340_or_later() or is_databricks_runtime():
    column_mappings.append("id")

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("reader_confs", reader_opt_confs_no_native, ids=idfn)
@pytest.mark.parametrize("mapping", column_mappings, ids=idfn)
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values_with_xfail_reasons(
                            enabled_xfail_reason=None if is_databricks173_or_later() else
                            'https://github.com/NVIDIA/spark-rapids/issues/12042'), ids=idfn)
def test_delta_read_column_mapping(spark_tmp_path, reader_confs, mapping, enable_deletion_vectors):
    data_path = spark_tmp_path + "/DELTA_DATA"
    gen_list = [("a", int_gen),
                ("b", SetValuesGen(StringType(), ["x", "y", "z"])),
                ("c", string_gen),
                ("d", SetValuesGen(IntegerType(), [1, 2, 3])),
                ("e", long_gen)]
    confs = copy_and_update(reader_confs, {
        "spark.databricks.delta.properties.defaults.columnMapping.mode": mapping,
        "spark.databricks.delta.properties.defaults.minReaderVersion": "2",
        "spark.databricks.delta.properties.defaults.minWriterVersion": "5",
        "spark.sql.parquet.fieldId.read.enabled": "true"
    })
    def create_delta(spark):
        df = gen_df(spark, gen_list).coalesce(1).write.format("delta")
        if supports_delta_lake_deletion_vectors():
            df.option("delta.enableDeletionVectors", str(enable_deletion_vectors).lower())
        df.partitionBy("b", "d") \
        .save(data_path)
    with_cpu_session(create_delta, conf=confs)
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _assert_db173_gpu_delta_scan_if_enabled(
            spark, spark.read.format("delta").load(data_path)), conf=confs)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_353(),
                    reason="Mapped filter pushdown requires OSS Delta 3.3 or later")
def test_delta_renamed_column_range_or_null_pushdown(spark_tmp_path):
    path = spark_tmp_path + "/renamed_column"
    conf = {
        "spark.sql.parquet.filterPushdown": "true",
        "spark.rapids.sql.format.parquet.reader.type": "PERFILE",
        "spark.rapids.sql.metrics.level": "MODERATE",
    }

    def setup(spark):
        rows = [(1, None), (2, 9), (3, 10), (4, 15), (5, 20), (6, 25)]
        # Each file contains one row group. Disable Delta statistics so only Parquet
        # predicate pushdown can rule out the three nonmatching groups.
        spark.createDataFrame(rows, "id int, score int").coalesce(1).write.format("delta") \
            .option("delta.columnMapping.mode", "name") \
            .option("delta.enableDeletionVectors", "false") \
            .option("delta.dataSkippingNumIndexedCols", 0) \
            .option("maxRecordsPerFile", 1).save(path)
        spark.sql(f"ALTER TABLE delta.`{path}` RENAME COLUMN score TO rating")
        files = spark.read.format("delta").load(path).inputFiles()
        assert len(files) == len(rows)
        jvm = spark.sparkContext._jvm
        footer = jvm.org.apache.parquet.hadoop.ParquetFileReader.readFooter(
            spark.sparkContext._jsc.hadoopConfiguration(), jvm.org.apache.hadoop.fs.Path(files[0]))
        physical_columns = {field.getName()
                            for field in footer.getFileMetaData().getSchema().getFields()}
        assert {"score", "rating"}.isdisjoint(physical_columns), physical_columns

    with_cpu_session(setup, conf=conf)

    def read(spark):
        return spark.read.format("delta").load(path) \
            .where("rating IS NULL OR (rating >= 10 AND rating < 20)").select("id")

    expected = [Row(id=1), Row(id=3), Row(id=4)]
    assert sorted(with_cpu_session(lambda spark: read(spark).collect(), conf=conf)) == expected

    def check_pushdown(_cpu_plan, gpu_plan):
        scans = [node for node in collect_plan_nodes(gpu_plan)
                 if node.getClass().getSimpleName() == "GpuFileSourceScanExec"]
        assert len(scans) == 1, gpu_plan
        scan = scans[0]
        pushed = scan.metadata().apply("PushedFilters").replace(" ", "")
        assert "Or(IsNull(rating),And(GreaterThanOrEqual(rating,10),LessThan(rating,20)))" in pushed
        assert plan_metric(scan, "numFiles") == 6
        assert plan_metric(scan, "rowGroupsFetched") == 3

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        read, conf=conf, gpu_plan_assertion=check_pushdown)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_databricks_runtime(), reason="OSS Delta column-mapping scan path")
@pytest.mark.skipif(not gpu_supports_delta_dv_scan(),
                    reason="GPU Delta deletion vector scan support is required")
def test_delta_column_mapping_predicate_pushdown_with_deletion_vector(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    cpu_path = data_path + "/CPU"
    gpu_path = data_path + "/GPU"
    conf = {
        "spark.databricks.delta.properties.defaults.columnMapping.mode": "name",
        "spark.databricks.delta.properties.defaults.minReaderVersion": "2",
        "spark.databricks.delta.properties.defaults.minWriterVersion": "5",
        "spark.databricks.delta.properties.defaults.enableDeletionVectors": "true",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.sql.parquet.fieldId.read.enabled": "true",
        "spark.rapids.sql.format.parquet.reader.type": "PERFILE",
    }

    def setup_table(spark, path):
        spark.createDataFrame(
            [(0, None), (1, "one"), (2, None), (3, "three"), (4, "four")],
            ["id", "payload"]) \
            .write.format("delta").mode("overwrite").save(path)
        deleted = spark.sql(
            f"DELETE FROM delta.`{path}` WHERE id = 4").collect()[0][0]
        assert deleted == 1

    with_cpu_session(lambda spark: setup_table(spark, cpu_path), conf=conf)
    with_cpu_session(lambda spark: setup_table(spark, gpu_path), conf=conf)

    def assert_column_mapping_and_dv(spark, path):
        schema_strings = spark.read.text(path + "/_delta_log/*.json") \
            .selectExpr("get_json_object(value, '$.metaData.schemaString') AS schema") \
            .where("schema IS NOT NULL") \
            .collect()
        assert len(schema_strings) == 1
        fields = json.loads(schema_strings[0][0])["fields"]
        physical_names = {
            field["name"]: field["metadata"]["delta.columnMapping.physicalName"]
            for field in fields
        }
        assert set(physical_names) == {"id", "payload"}
        assert all(logical_name != physical_name
                   for logical_name, physical_name in physical_names.items())
        dv_adds = spark.read.json(path + "/_delta_log/*.json") \
            .where("add.deletionVector IS NOT NULL").count()
        assert dv_adds > 0, f"Expected a deletion-vector AddFile in {path}"
        return physical_names

    with_cpu_session(
        lambda spark: assert_column_mapping_and_dv(spark, cpu_path), conf=conf)
    gpu_physical_names = with_cpu_session(
        lambda spark: assert_column_mapping_and_dv(spark, gpu_path), conf=conf)

    def assert_filter_translation(spark):
        jvm = spark._jvm
        quoting_utils = jvm.org.apache.spark.sql.catalyst.util.QuotingUtils
        java_name_map = jvm.java.util.HashMap()
        for logical_name, physical_name in gpu_physical_names.items():
            java_name_map.put(
                quoting_utils.quoteIfNeeded(logical_name),
                quoting_utils.quoteIfNeeded(physical_name))
        physical_name_map = jvm.org.apache.spark.api.python.PythonUtils \
            .toScalaMap(java_name_map)

        in_values = spark.sparkContext._gateway.new_array(jvm.java.lang.Object, 4)
        for index, value in enumerate([1, 2, 3, 4]):
            in_values[index] = value
        logical_filters = [
            jvm.org.apache.spark.sql.sources.In("id", in_values),
            jvm.org.apache.spark.sql.sources.IsNotNull("payload")]
        translator = jvm.com.nvidia.spark.rapids.delta.common.RapidsDeletionVectors
        translated_filters = [
            translator.translateFilterForColumnMapping(filter_, physical_name_map)
            for filter_ in logical_filters]
        assert all(filter_.isDefined() for filter_ in translated_filters)
        translated_attributes = [
            filter_.get().attribute() for filter_ in translated_filters]
        expected_attributes = [
            quoting_utils.quoteIfNeeded(gpu_physical_names["id"]),
            quoting_utils.quoteIfNeeded(gpu_physical_names["payload"])]
        assert translated_attributes == expected_attributes

    with_gpu_session(assert_filter_translation, conf=conf)

    def filtered_read(spark):
        path = gpu_path if spark.conf.get("spark.rapids.sql.enabled") == "true" else cpu_path
        return spark.read.format("delta").load(path) \
            .where("id IN (1, 2, 3, 4) AND payload IS NOT NULL") \
            .select("id", "payload")

    # id=4 satisfies both predicates in the Parquet file but is removed by the
    # deletion vector. Pin the CPU oracle so CPU/GPU equality cannot pass if both
    # readers accidentally return the deleted row.
    expected = [Row(id=1, payload="one"), Row(id=3, payload="three")]
    cpu_rows = with_cpu_session(
        lambda spark: filtered_read(spark).orderBy("id").collect(), conf=conf)
    assert cpu_rows == expected

    def assert_gpu_pushdown(_cpu_plan, plan):
        from conftest import spark_jvm

        callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        explain_str = str(callback.extractExecutedPlan(plan))
        compact_plan = explain_str.replace(" ", "")
        assert "PushedFilters:" in explain_str, explain_str
        assert "IsNotNull(payload)" in compact_plan, explain_str
        assert "In(id,[1,2,3,4])" in compact_plan, explain_str

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        filtered_read,
        exist_classes="GpuFileSourceScanExec",
        conf=conf,
        require_non_empty=True,
        gpu_plan_assertion=assert_gpu_pushdown)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_spark_412_or_later(), \
    reason="Delta Lake 4.1.0 incompatible with Spark 4.1.2+ - ParquetToSparkSchemaConverter API changed")
@pytest.mark.skipif(not (is_databricks_runtime() or is_spark_340_or_later()), \
                    reason="ParquetToSparkSchemaConverter changes not compatible with Delta Lake")
def test_delta_name_column_mapping_no_field_ids(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    def setup_parquet_table(spark):
        spark.range(10).coalesce(1).write.parquet(data_path)
    def convert_and_setup_name_mapping(spark):
        spark.sql(f"CONVERT TO DELTA parquet.`{data_path}`")
        spark.sql(f"ALTER TABLE delta.`{data_path}` SET TBLPROPERTIES " +
            "('delta.minReaderVersion' = '2', " +
            "'delta.minWriterVersion' = '5', " +
            "'delta.columnMapping.mode' = 'name')")
    # The source schema has no field-ID metadata; conversion disables DVs.
    with_cpu_session(setup_parquet_table, {"spark.sql.parquet.fieldId.write.enabled": "false"})
    with_cpu_session(convert_and_setup_name_mapping, conf={"spark.databricks.delta.properties.defaults.enableDeletionVectors": "false"})
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _assert_db173_gpu_delta_scan_if_enabled(
            spark, spark.read.format("delta").load(data_path)))

@allow_non_gpu("FileSourceScanExec", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("dv_predicate_pushdown", [True, False], ids=idfn)
@pytest.mark.parametrize("use_metadata_row_index", [True, False], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
@pytest.mark.skipif(is_databricks_runtime(), reason="Databricks Spark generates a different query plan for the test query that is not convertible to a GPU plan")
def test_delta_deletion_vector_coalescing_count_star(
        spark_tmp_path, dv_predicate_pushdown, use_metadata_row_index):
    """
    Verifies alive row counts are correct with COUNT(*) (zero-column projection) and
    the COALESCING reader.
    """
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": f"{dv_predicate_pushdown}",
        "spark.rapids.sql.format.parquet.reader.type": "COALESCING",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": f"{use_metadata_row_index}",
        "spark.sql.files.maxRecordsPerFile": "200" # set a small maxRecordsPerFile to create more than 1 file in each partition
    }

    def setup_tables(spark):
        col_a_gen = IntegerGen(min_val=0, max_val=100, nullable=False, special_cases=[1, 2, 3])
        col_b_gen = IntegerGen(min_val=0, max_val=32, nullable=False, special_cases=[0])
        setup_delta_dest_table(spark, data_path,
                               dest_table_func=lambda spark: two_col_df(spark, col_a_gen, col_b_gen, length=20480),
                               use_cdf=False, enable_deletion_vectors=True, partition_columns=["b"])
        spark.sql(f"INSERT INTO delta.`{data_path}` VALUES(1, 0)") # make sure there will be a file with one row with a = 1, which will be deleted.
        spark.sql(f"INSERT INTO delta.`{data_path}` VALUES(1, 33)") # make sure there will be a partition with only 1 row, which will be deleted.
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 1")
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 2")
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 3")
    with_cpu_session(setup_tables, conf=conf)

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql(f"SELECT count(*) FROM delta.`{data_path}` WHERE b = 0"),
        conf=conf)


@allow_non_gpu("FileSourceScanExec", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("dv_predicate_pushdown", [True, False], ids=idfn)
@pytest.mark.parametrize("use_metadata_row_index", [True, False], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
def test_delta_deletion_vector_coalescing_partitioned_table(
        spark_tmp_path, dv_predicate_pushdown, use_metadata_row_index):
    """
    Verifies partition values are attached correctly after DV filtering when files
    from the same partition are coalesced into one batch.
    """
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": f"{dv_predicate_pushdown}",
        "spark.rapids.sql.format.parquet.reader.type": "COALESCING",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": f"{use_metadata_row_index}",
        "spark.sql.files.maxRecordsPerFile": "200" # set a small maxRecordsPerFile to create more than 1 file in each partition
    }

    def setup_tables(spark):
        col_a_gen = IntegerGen(min_val=0, max_val=100, nullable=False, special_cases=[1])
        col_b_gen = IntegerGen(min_val=0, max_val=32, nullable=False, special_cases=[0])
        setup_delta_dest_table(spark, data_path,
                               dest_table_func=lambda spark: two_col_df(spark, col_a_gen, col_b_gen, length=20480),
                               use_cdf=False, enable_deletion_vectors=True, partition_columns=["b"])
        spark.sql(f"INSERT INTO delta.`{data_path}` VALUES(1, 0)") # make sure there will be a file with one row with a = 1, which will be deleted.
        spark.sql(f"INSERT INTO delta.`{data_path}` VALUES(1, 33)") # make sure there will be a partition with only 1 row, which will be deleted.
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 1")
    with_cpu_session(setup_tables, conf=conf)

    _assert_delta_dv_read_sql(f"SELECT * FROM delta.`{data_path}`", conf)


@allow_non_gpu("FileSourceScanExec", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("parquet_reader_type", ["PERFILE", "MULTITHREADED", "COALESCING"],
                         ids=idfn)
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Delta Lake deletion vector support requires Spark 3.5.3+")
def test_delta_deletion_vector_interleaved_file_splits(
        spark_tmp_path, parquet_reader_type):
    """
    Tests deletion vector handling when files are interleaved in a way that causes their
    blocks to be split non-consecutively.
    
    For this test, we set up two files A (large) and B (small) such that:
      - A is split into N PartitionedFiles: [max, ..., max, tail].
      - tail(A) < len(B) < max_split.
      - maxPartitionNum=1 forces all splits + B into ONE FilePartition,
        preserving the length-desc stable sort so A's blocks are split
        non-consecutively around B's.
    """
    import os

    data_path = spark_tmp_path + "/DELTA_DATA"
    max_split = 128 * 1024
    # Row counts tuned for ~148 B/row uncompressed (two SHA-256 hex strings +
    # two ints). File A = 3000 rows -> 4 splits ~[131K, 131K, 131K, 50K];
    # File B = 800 rows -> 1 split ~118K. Gives tail(A) ~50K < B ~118K < 131K.
    col_a_lo, col_a_hi = 0, 3799  # global min/max of column `a`
    a_rows = 3000
    b_split = a_rows  # boundary between A's range and B's range

    write_conf = {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.sql.files.maxRecordsPerFile": "0",
        "parquet.block.size": "16384",
        "spark.sql.parquet.compression.codec": "uncompressed",
    }
    read_conf = {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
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
        spark.sql(
            f"CREATE TABLE delta.`{data_path}` "
            f"(a INT, b INT, payload STRING) USING DELTA "
            f"TBLPROPERTIES ('delta.enableDeletionVectors' = 'true')")
        payload_expr = (
            "concat(sha2(CAST(id AS STRING), 256), "
            "sha2(CAST(id + 17 AS STRING), 256)) AS payload")
        # File A: large enough to split into multiple PartitionedFiles with a
        # tail < max_split, and tuned so tail(A) < len(B) (asserted below).
        spark.range(col_a_lo, b_split) \
             .selectExpr("CAST(id AS INT) AS a",
                         "CAST(id % 100 AS INT) AS b",
                         payload_expr) \
             .repartition(1).write \
             .option("parquet.enable.dictionary", "false") \
             .format("delta").mode("append").save(data_path)
        # File B: single split. Tuned so tail(A) < len(B) < max_split.
        spark.range(b_split, col_a_hi + 1) \
             .selectExpr("CAST(id AS INT) AS a",
                         "CAST(id % 100 AS INT) AS b",
                         payload_expr) \
             .repartition(1).write \
             .option("parquet.enable.dictionary", "false") \
             .format("delta").mode("append").save(data_path)
        # Pin global min(a) in File A and max(a) in File B so mispaired
        # bitmaps directly perturb min(a)/max(a) on the alive set.
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a IN ({col_a_lo}, {col_a_hi})")
        # Noise: make per-file bitmaps dense so mispairing has many positions
        # to corrupt.
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a % 17 = 0")
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a % 23 = 5")

    with_cpu_session(setup_table, conf=write_conf)

    # ---- Preconditions on the engineered layout ----------------------------
    parquet_files = sorted(
        os.path.join(data_path, f) for f in os.listdir(data_path)
        if f.endswith(".parquet"))
    assert len(parquet_files) == 2, \
        f"Expected exactly 2 data files, got {parquet_files}"

    files_by_size = sorted(
        ((os.path.getsize(p), p) for p in parquet_files), reverse=True)
    (a_size, a_path), (b_size, b_path) = files_by_size
    a_tail = a_size % max_split
    assert a_size > max_split, \
        f"File A ({a_size}) must exceed max_split ({max_split}) to split"
    assert 0 < a_tail < b_size < max_split, (
        f"Sort order won't interleave: a_tail={a_tail}, "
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

    # GPU-side check: make sure Spark creates one partition on GPU as expected.
    num_partitions = with_gpu_session(
        lambda spark: spark.read.format("delta").load(data_path)
                           .select("a").rdd.getNumPartitions(),
        conf=read_conf)
    assert num_partitions == 1, \
        f"Expected 1 FilePartition after rescale, got {num_partitions}"

    # ---- Bug surface -------------------------------------------------------
    # min(a): fails if File A's DV doesn't actually delete a=a_lo.
    # max(a): fails if File B's DV doesn't actually delete a=a_hi.
    # sum(a), count(a): backstop wrong-row deletion not touching the extremes.
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql(
            f"SELECT count(a), sum(a), min(a), max(a) FROM delta.`{data_path}`"),
        conf=read_conf)


@allow_non_gpu("FileSourceScanExec", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("reader_type", ["PERFILE", "MULTITHREADED", "COALESCING"], ids=idfn)
@pytest.mark.parametrize("dv_predicate_pushdown", [True, False], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
def test_delta_deletion_vector_mixed_dv_no_dv(spark_tmp_path, reader_type, dv_predicate_pushdown):
    """
    Correctly handles a batch containing both DV-bearing files and files without DVs.
    Non-DV files should use empty bitmaps so all their rows are returned.
    """
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": f"{dv_predicate_pushdown}",
        "spark.rapids.sql.format.parquet.reader.type": reader_type,
        "spark.sql.files.maxRecordsPerFile": "200",
    }

    def setup_tables(spark):
        # Initial data: rows with a=0 and a=1. DELETE only targets a=0, so files
        # containing only a=1 rows will have no DV; files with a=0 rows will.
        col_a_gen = IntegerGen(min_val=0, max_val=1, nullable=False, special_cases=[0, 1])
        setup_delta_dest_table(spark, data_path,
                               dest_table_func=lambda spark: unary_op_df(spark, col_a_gen, length=4000),
                               use_cdf=False, enable_deletion_vectors=True)
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 0")
        # Insert a fresh file with no deletions (guaranteed no DV)
        spark.sql(f"INSERT INTO delta.`{data_path}` VALUES(2)")
    with_cpu_session(setup_tables, conf=conf)

    _assert_delta_dv_read_sql(f"SELECT * FROM delta.`{data_path}`", conf)


@allow_non_gpu("FileSourceScanExec", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("reader_type", ["PERFILE", "MULTITHREADED", "COALESCING"], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
@pytest.mark.skipif(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/7733")
def test_delta_deletion_vector_ignore_missing_files(spark_tmp_path, reader_type):
    """
    When ignoreMissingFiles=true and one DV-bearing file has been removed, the reader
    does not crash and GPU/CPU results agree for the surviving files.
    """
    import os
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.rapids.sql.format.parquet.reader.type": reader_type,
        "spark.sql.files.ignoreMissingFiles": "true",
        "spark.sql.files.maxRecordsPerFile": "200",
        "spark.sql.adaptive.enabled": "false" # disable AQE temporarily until https://github.com/nviDIA/spark-rapids/issues/14319 is resolved.
    }

    def setup_tables(spark):
        setup_delta_dest_table(spark, data_path,
                               dest_table_func=lambda spark: unary_op_df(spark, int_gen, length=4000),
                               use_cdf=False, enable_deletion_vectors=True)
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 0")
    with_cpu_session(setup_tables, conf=conf)

    # Remove one parquet file to simulate a missing file
    parquet_files = sorted(f for f in os.listdir(data_path) if f.endswith(".parquet"))
    assert len(parquet_files) > 1, "Expected multiple parquet files for this test"
    os.remove(os.path.join(data_path, parquet_files[0]))

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql(f"SELECT * FROM delta.`{data_path}`"),
        conf=conf)


@allow_non_gpu("FileSourceScanExec", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("reader_type", ["PERFILE", "MULTITHREADED", "COALESCING"], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
@pytest.mark.skipif(is_databricks_runtime(), reason="https://github.com/NVIDIA/spark-rapids/issues/7733")
def test_delta_deletion_vector_ignore_corrupt_files(spark_tmp_path, reader_type):
    """
    When ignoreCorruptFiles=true, the corrupt file is silently skipped and
    GPU/CPU results agree on the surviving files.
    Note: COALESCING falls back to MULTITHREADED when ignoreCorruptFiles=true.
    """
    import os
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.rapids.sql.format.parquet.reader.type": reader_type,
        "spark.sql.files.ignoreCorruptFiles": "true",
        "spark.sql.files.maxRecordsPerFile": "200",
        "spark.sql.adaptive.enabled": "false" # disable AQE temporarily until https://github.com/nviDIA/spark-rapids/issues/14319 is resolved.
    }

    def setup_tables(spark):
        setup_delta_dest_table(spark, data_path,
                               dest_table_func=lambda spark: unary_op_df(spark, int_gen, length=4000),
                               use_cdf=False, enable_deletion_vectors=True)
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a = 0")
    with_cpu_session(setup_tables, conf=conf)

    # Corrupt one parquet file
    parquet_files = sorted(f for f in os.listdir(data_path) if f.endswith(".parquet"))
    assert len(parquet_files) > 1, "Expected multiple parquet files"
    with open(os.path.join(data_path, parquet_files[0]), "wb") as f:
        f.write(b"NOT A VALID PARQUET FILE")

    # Verify GPU and CPU agree on the result (corrupt file silently skipped).
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.sql(f"SELECT * FROM delta.`{data_path}`"),
        conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Spark-RAPIDS supports scan with deletion vectors starting in Spark 3.5.3")
@pytest.mark.parametrize("dv_predicate_pushdown", [True, False], ids=idfn)
def test_delta_filter_out_metadata_col(spark_tmp_path, dv_predicate_pushdown):
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled":
            f"{dv_predicate_pushdown}",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true"
    }

    col_a_gen = IntegerGen(min_val=0, max_val=100, nullable=False, special_cases=[])
    col_b_gen = IntegerGen(min_val=0, max_val=1, nullable=False, special_cases=[0, 1])

    def create_delta(spark):
        two_col_df(spark, col_a_gen, col_b_gen, length=4000).coalesce(1).write.format("delta") \
            .option("delta.enableDeletionVectors", "true") \
            .partitionBy("a").save(data_path)

        count = spark.sql(f"DELETE FROM delta.`{data_path}` WHERE b = 0").collect()[0][0]
        assert count > 100, "Expected enough rows to be deleted to create deletion vectors"

    def read_table(spark):
        sql = f"SELECT * FROM delta.`{data_path}`"
        if is_databricks173_or_later() and dv_predicate_pushdown:
            df = _db_delta_sql_with_gpu_scan_assert(spark, sql)
        else:
            df = spark.sql(sql)
        is_gpu = str(spark.conf.get("spark.rapids.sql.enabled", "false")).lower() == "true"
        if is_gpu:
            explain_str = str(df._jdf.queryExecution().executedPlan())
            if is_databricks173_or_later():
                if dv_predicate_pushdown:
                    assert "__delta_internal_is_row_deleted" not in explain_str
                    assert "_databricks_internal_edge_computed_column_skip_row" not in explain_str
            else:
                # The `is_row_deleted` column is removed from the plan when the pushdown is enabled.
                is_row_deleted_in_plan = "__delta_internal_is_row_deleted" in explain_str
                assert dv_predicate_pushdown != is_row_deleted_in_plan
        return df

    with_cpu_session(create_delta, conf=conf)
    if is_databricks173_or_later() and not dv_predicate_pushdown:
        assert_gpu_fallback_collect(read_table, "FileSourceScanExec", conf=conf)
    else:
        assert_gpu_and_cpu_are_equal_collect(read_table, conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Spark-RAPIDS supports scan with deletion vectors starting in Spark 3.5.3")
def test_delta_dv_pushdown_keeps_alias_producer(spark_tmp_path, spark_tmp_table_factory):
    """
    Regression test for https://github.com/NVIDIA/cudf-spark/issues/15598:
    DVPredicatePushdown.mergeIdenticalProjects treated a pass-through project over an
    alias-computing project as identical because their exprId sets are equal, and dropped
    the alias's only producer, failing at execution with "Couldn't find <attr>". A
    same-name decimal-to-double cast under a reordering aggregate reproduces that shape.
    """
    data_path = spark_tmp_path + "/DELTA_DATA"
    view_name = spark_tmp_table_factory.get()
    conf = {
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true"
    }

    def create_delta(spark):
        spark.range(2000).selectExpr(
            "CAST(id AS INT) AS order_num",
            "CAST(id % 13 AS INT) AS item_sk",
            "CAST(id AS DECIMAL(38,6)) AS net_paid",
            "CAST(id % 500 AS INT) AS ship_date_sk",
            "id % 7 = 0 AS ingest_deleted"
        ).coalesce(1).write.format("delta") \
            .option("delta.enableDeletionVectors", "true") \
            .save(data_path)
        count = spark.sql(
            f"DELETE FROM delta.`{data_path}` WHERE ingest_deleted AND order_num % 2 = 0") \
            .collect()[0][0]
        assert count > 100, "Expected enough rows to be deleted to create deletion vectors"

    def read_table(spark):
        # The view supplies the soft-delete filter and column pruning; its expansion
        # layers the projects that mergeIdenticalProjects later inspects.
        spark.sql(f"""
            CREATE OR REPLACE TEMPORARY VIEW {view_name} AS
            SELECT order_num, item_sk, net_paid, ship_date_sk
            FROM delta.`{data_path}`
            WHERE NOT ingest_deleted
        """)
        # The same-name cast-alias with the group keys reordered puts a pass-through
        # project over the alias-computing project; the aggregate feeds a shuffle where
        # the unguarded merge caused the bind failure.
        df = spark.sql(f"""
            SELECT order_num, item_sk,
                   SUM(net_paid) AS net_paid,
                   concat_ws(',', sort_array(collect_list(CAST(ship_date_sk AS STRING))))
                       AS ship_dates
            FROM (
                SELECT ship_date_sk,
                       CAST(net_paid AS DOUBLE) AS net_paid,
                       order_num, item_sk
                FROM {view_name}
                WHERE order_num IS NOT NULL AND item_sk IS NOT NULL
            )
            GROUP BY order_num, item_sk
        """)
        return df

    def assert_dv_pushdown_plan(_cpu_plan, plan):
        from conftest import spark_jvm

        # Inspect the plan after collection so an adaptive plan has been finalized.
        # The DV pushdown pass must have run for this test to exercise
        # mergeIdenticalProjects: the internal skip-row columns are gone.
        callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        explain_str = str(callback.extractExecutedPlan(plan))
        assert "__delta_internal_is_row_deleted" not in explain_str
        if is_databricks173_or_later():
            assert "_databricks_internal_edge_computed_column_skip_row" not in explain_str

    with_cpu_session(create_delta, conf=conf)
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        read_table,
        exist_classes=r"Gpu(FileSourceScanExec|FileGpuScan)",
        conf=conf,
        gpu_plan_assertion=assert_dv_pushdown_plan)


def _test_delta_dv_filter_after_native_scan(spark_tmp_path, cpu_bridge_enabled):
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = {
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.expression.In": "false",
        "spark.rapids.sql.expression.InSet": "false",
        "spark.rapids.sql.expression.cpuBridge.enabled": cpu_bridge_enabled,
        "spark.rapids.sql.format.parquet.reader.type": "MULTITHREADED",
        "spark.rapids.sql.reader.chunked": "true"
    }

    def create_delta(spark):
        spark.range(2000).selectExpr(
            "CAST(id AS INT) AS id",
            "CAST(id % 7 AS INT) AS b",
            "CONCAT('p', CAST(id % 4 AS INT)) AS part"
        ).write.format("delta") \
            .option("delta.enableDeletionVectors", "true") \
            .partitionBy("part").save(data_path)

        count = spark.sql(f"DELETE FROM delta.`{data_path}` WHERE id % 5 = 0").collect()[0][0]
        assert count > 100, "Expected enough rows to be deleted to create deletion vectors"

    def read_table(spark):
        df = spark.sql(f"SELECT id, b FROM delta.`{data_path}` WHERE b IN (1, 2, 3)")
        is_gpu = str(spark.conf.get("spark.rapids.sql.enabled", "false")).lower() == "true"
        if is_gpu:
            _assert_db173_gpu_delta_scan_if_enabled(spark, df)
            plan = df._jdf.queryExecution().executedPlan()
            explain_str = str(plan)
            callback = spark._sc._jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
            if is_databricks173_or_later():
                assert callback.contains(plan, "GpuFileGpuScan"), explain_str
                assert "_databricks_internal_edge_computed_column_skip_row" not in explain_str
                assert "__delta_internal_is_row_deleted" not in explain_str
                assert "_metadata" not in explain_str
            else:
                assert callback.contains(plan, "GpuFileSourceScanExec"), explain_str
                assert "__delta_internal_is_row_deleted" not in explain_str
                assert "_metadata" not in explain_str
            if cpu_bridge_enabled:
                assert callback.contains(plan, "GpuFilterExec"), explain_str
                assert not callback.contains(plan, "org.apache.spark.sql.execution.FilterExec"), \
                    explain_str
                assert callback.contains(plan, "GpuCpuBridgeExpression"), explain_str
                assert callback.didFallBack(plan, "In") or callback.didFallBack(plan, "InSet"), \
                    explain_str
            else:
                assert callback.contains(plan, "org.apache.spark.sql.execution.FilterExec"), \
                    explain_str
                assert not callback.contains(plan, "GpuCpuBridgeExpression"), explain_str
        return df

    with_cpu_session(create_delta, conf=conf)
    assert_gpu_and_cpu_are_equal_collect(read_table, conf=conf)


@allow_non_gpu("FilterExec", "In", "InSet", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Spark-RAPIDS supports scan with deletion vectors starting in Spark 3.5.3")
def test_delta_dv_cpu_filter_after_native_scan(spark_tmp_path):
    _test_delta_dv_filter_after_native_scan(spark_tmp_path, cpu_bridge_enabled=False)


@delta_lake
@pytest.mark.skipif(is_databricks_runtime(), reason="Smoke test uses OSS Delta bitmap classes")
@pytest.mark.skipif(not is_spark_350_or_later(), reason="Smoke test covers the Delta 3.x+ matrix")
@pytest.mark.parametrize("serialization_format", ["Native", "Portable"])
def test_delta_bitmap_serialization_java_compatibility(serialization_format):
    def round_trip(spark):
        deletion_vectors = spark._jvm.org.apache.spark.sql.delta.deletionvectors
        bitmap = deletion_vectors.RoaringBitmapArray()
        # Exercise both bitmap containers, including a row index beyond 32 bits.
        row_indices = [1, (1 << 32) + 2]
        for row_index in row_indices:
            bitmap.add(row_index)
        bitmap_format = getattr(deletion_vectors.RoaringBitmapArrayFormat, serialization_format)()
        serialized = bitmap.serializeAsByteArray(bitmap_format)
        restored = deletion_vectors.RoaringBitmapArray.readFrom(serialized)
        assert restored.cardinality() == len(row_indices)
        for row_index in row_indices:
            assert restored.contains(row_index)

    with_cpu_session(round_trip)


# This covers the CPU bridge path: the filter expression runs on the CPU while
# GpuFilterExec remains in the plan. FilterExec still has to be allowed because
# Delta metadata queries run on the CPU by default, and their plans include
# FilterExec. Even when a Delta metadata query runs on the GPU, its filter
# expression is not bridge-compatible because it is nondeterministic.
@allow_non_gpu("FilterExec", "In", "InSet", "ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Spark-RAPIDS supports scan with deletion vectors starting in Spark 3.5.3")
def test_delta_dv_cpu_bridge_filter_after_native_scan(spark_tmp_path):
    _test_delta_dv_filter_after_native_scan(spark_tmp_path, cpu_bridge_enabled=True)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("parquet_reader_type", ["PERFILE", "COALESCING", "MULTITHREADED"], ids=idfn)
@pytest.mark.parametrize("footer_type", ["NATIVE", "JAVA"], ids=idfn)
@pytest.mark.parametrize("query", [
    "SELECT a FROM delta.`{path}`",
    "SELECT a, b FROM delta.`{path}`",
], ids=["one_col", "two_cols"])
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Spark-RAPIDS supports scan with deletion vectors starting in Spark 3.5.3")
def test_delta_deletion_vector_native_footer_multi_row_group(spark_tmp_path, parquet_reader_type,
                                                             footer_type, query):
    """
    Tests deletion vector filtering on a Delta table whose single Parquet file has multiple
    row groups, with deletions targeting rows beyond the first row group. A small
    maxPartitionBytes forces Spark to assign per-row-group splits so the footer reader
    sees only a subset of the file's row groups per split.
    """
    data_path = spark_tmp_path + "/DELTA_DATA"
    num_rows = 10000
    # Small row group size → multiple row groups per file.
    # 10000 rows * 4 bytes * 3 cols = 120KB total; with 10KB row groups we get ~12 row groups.
    row_group_size = 10000

    write_conf = {
        "parquet.block.size": str(row_group_size),
    }
    read_conf = {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.format.parquet.reader.type": parquet_reader_type,
        "spark.rapids.sql.format.parquet.reader.footer.type": footer_type,
        # Force Spark to split the file at row group boundaries so the NATIVE footer
        # reader returns one row group per PartitionedFile split.
        "spark.sql.files.maxPartitionBytes": str(row_group_size),
    }

    def setup_tables(spark):
        # Create a multi-column table with monotonic data so row positions are predictable.
        # coalesce(1) ensures a single data file with multiple row groups.
        spark.range(num_rows).selectExpr(
            "CAST(id AS INT) AS a",
            "CAST(id * 2 AS INT) AS b",
            "CAST(id * 3 AS INT) AS c"
        ).coalesce(1).write.format("delta") \
            .option("delta.enableDeletionVectors", "true") \
            .save(data_path)
        # Delete rows in later row groups. With ~800 rows per row group,
        # rows a >= 5000 are in row group 6+.
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a >= 5000 AND a < 5100")

    with_cpu_session(setup_tables, conf=write_conf)

    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: _db_delta_sql_with_gpu_scan_assert(spark, query.format(path=data_path)),
        conf=read_conf)


@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="DB row-index-filter assertion is specific to Databricks 17.3+")
def test_db173_missing_row_index_filter_assertion_guard():
    def run_guard(spark):
        jvm = spark._sc._jvm
        gateway = spark._sc._gateway
        supports_class = jvm.java.lang.Class.forName(
            "com.databricks.sql.transaction.tahoe.files.SupportsRowIndexFilters")
        def is_db_message_method(method):
            param_names = [p.getName() for p in method.getParameterTypes()]
            return (
                method.getReturnType().getName() == "java.lang.String" and
                param_names == ["java.lang.String", "scala.Option"])

        message_methods = [
            m for m in supports_class.getDeclaredMethods() if is_db_message_method(m)]
        assert len(message_methods) == 1
        message_method = message_methods[0]
        message_method.setAccessible(True)
        # DB generates this assertion message lazily. If DB changes the wording, this
        # should fail.
        message_args = gateway.new_array(jvm.java.lang.Object, 2)
        message_args[0] = "dbfs:/mnt/table/part-00000.parquet"
        message_args[1] = getattr(getattr(jvm.scala, "None$"), "MODULE$")
        db_message = str(message_method.invoke(None, message_args))

        helper = getattr(
            getattr(jvm.com.nvidia.spark.rapids.delta, "RapidsDeletionVectors$"), "MODULE$")
        matcher_message_field = helper.getClass().getDeclaredField(
            "MISSING_ROW_INDEX_FILTER_MESSAGE")
        matcher_message_field.setAccessible(True)
        matcher_message = str(matcher_message_field.get(helper))

        assert matcher_message in db_message

    with_cpu_session(run_guard)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.parametrize("with_plain_file", [False, True], ids=idfn)
@pytest.mark.parametrize("chunked", [False, True], ids=idfn)
@pytest.mark.parametrize("parquet_reader_type", ["PERFILE", "COALESCING", "MULTITHREADED"], ids=idfn)
@pytest.mark.parametrize("footer_type", ["NATIVE", "JAVA"], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Delta Lake deletion vector support is required")
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Spark-RAPIDS supports scan with deletion vectors starting in Spark 3.5.3")
def test_delta_deletion_vector_count_empty_splits(
        spark_tmp_path, parquet_reader_type, footer_type, with_plain_file, chunked):
    data_path = spark_tmp_path + "/DELTA_DATA"
    num_rows = 4096
    split_size = 4096
    conf = {
        "spark.databricks.delta.optimizeMetadataQuery.enabled": "false",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.format.parquet.reader.type": parquet_reader_type,
        "spark.rapids.sql.format.parquet.reader.footer.type": footer_type,
        "spark.rapids.sql.reader.chunked": str(chunked).lower(),
        "spark.sql.files.maxPartitionBytes": str(split_size),
    }

    def setup_table(spark):
        # Wide rows make each file span several splits, including splits containing no
        # row-group midpoint. COUNT(*) prunes all data columns from these empty splits.
        spark.range(num_rows).selectExpr(
            "id", "sha2(CAST(id AS STRING), 256) AS payload"
        ).repartition(8).write.format("delta") \
            .option("delta.enableDeletionVectors", "true").save(data_path)
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE pmod(id, 17) = 0").collect()
        if with_plain_file:
            # Include a file without a DV in the same scan.
            spark.range(num_rows, num_rows + 128).selectExpr(
                "id", "sha2(CAST(id AS STRING), 256) AS payload"
            ).coalesce(1).write.format("delta").mode("append").save(data_path)
        actions = spark.read.json(data_path + "/_delta_log/*.json")
        dv_files = actions.where("add.deletionVector IS NOT NULL").select("add.path").collect()
        assert dv_files
        # Check the fixture actually produces splits without row groups; otherwise the
        # invalid-offset regression can pass without exercising the offending path.
        data_file = data_path + "/" + unquote(dv_files[0][0])
        midpoints = parquet_row_group_midpoints(spark, data_file)
        assert midpoints and min(midpoints) >= split_size

    with_cpu_session(setup_table, conf=conf)

    def read_count(spark):
        df = spark.sql(f"SELECT count(*) FROM delta.`{data_path}`")
        assert df.collect() == [Row(count=3855 + (128 if with_plain_file else 0))]
        return df

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        read_count,
        exist_classes=r"GpuFileGpuScan parquet .* ReadSchema: struct<>",
        conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.parametrize("parquet_reader_type", ["PERFILE", "COALESCING", "MULTITHREADED"],
                         ids=idfn)
@pytest.mark.parametrize("footer_type", ["NATIVE", "JAVA"], ids=idfn)
@pytest.mark.parametrize("query", [
    "SELECT COUNT(*) FROM delta.`{path}` WHERE part = 0",
    "SELECT SUM(part + 1) FROM delta.`{path}` WHERE part = 0",
], ids=["count_star", "partition_aggregate"])
@pytest.mark.skipif(is_before_spark_353(),
                    reason="Spark-RAPIDS supports scan with deletion vectors starting in Spark 3.5.3")
def test_delta_deletion_vector_native_footer_multi_row_group_zero_column_aggregate(
        spark_tmp_path, parquet_reader_type, footer_type, query):
    """
    Tests a zero-column Parquet scan with deletion vectors on a partitioned Delta table where
    each partition's Parquet file has multiple row groups. The queries either count rows or
    reference only a partition column so Spark performs a true zero-column data scan while still
    applying DVs.
    """
    data_path = spark_tmp_path + "/DELTA_DATA"
    num_rows = 10000
    row_group_size = 10000

    write_conf = {
        "parquet.block.size": str(row_group_size),
    }
    read_conf = {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.format.parquet.reader.type": parquet_reader_type,
        "spark.rapids.sql.format.parquet.reader.footer.type": footer_type,
        "spark.sql.files.maxPartitionBytes": str(row_group_size),
    }

    def setup_tables(spark):
        # Partition by a column with few distinct values so each partition has enough
        # rows to produce multiple row groups per file.
        spark.range(num_rows).selectExpr(
            "CAST(id AS INT) AS a",
            "CAST(id % 2 AS INT) AS part"
        ).coalesce(1).write.format("delta") \
            .option("delta.enableDeletionVectors", "true") \
            .partitionBy("part") \
            .save(data_path)
        # Delete rows in later row groups within partition part=0.
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE a >= 5000 AND a < 5100 AND part = 0")

    with_cpu_session(setup_tables, conf=write_conf)

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.sql(query.format(path=data_path)),
        exist_classes=r"GpuFileGpuScan parquet .* ReadSchema: struct<>",
        conf=read_conf)


@delta_lake
@ignore_order
@allow_non_gpu(*delta_meta_allow)
@pytest.mark.skipif(not is_oss_delta_lake_42(), reason="Requires OSS Delta Lake 4.2")
@pytest.mark.parametrize("stats_state", ["missing_stats", "with_stats", "mixed_stats"])
@pytest.mark.parametrize("force_stats", [False, True], ids=["default", "forced"])
@pytest.mark.parametrize("predicate, expected_rows, data_filter, prunes_missing_stats", [
    (None, 100, False, False),
    ("true", 100, False, False),
    ("part = 1", 25, False, True),
    ("part = 0", 25, False, False),
    ("id = 50", 100, True, False),
    ("part = 1 AND id = 49", 25, True, True),
], ids=["no_filter", "true_filter", "partition_with_stats", "partition_without_stats",
        "data_filter", "partition_and_data_filter"])
def test_delta_force_statistics_collection(
        spark_tmp_path, stats_state, force_stats, predicate, expected_rows, data_filter,
        prunes_missing_stats):
    # Model Delta's PreparedDeltaFileIndexRowCountSuite: the Spark setting sums
    # existing numRecords during planning and leaves missing statistics unknown.
    # https://github.com/delta-io/delta/pull/5888
    path = spark_tmp_path + "/force_stats"

    def setup(spark):
        df = spark.range(100).selectExpr("id", "id % 4 AS part").coalesce(1)
        initial = df.where("part != 0") if stats_state == "mixed_stats" else df
        initial.write.format("delta").partitionBy("part") \
            .option("delta.enableDeletionVectors", "false").save(path)
        if stats_state == "mixed_stats":
            # Only partition 0 lacks stats. Pruning it should recover known row counts;
            # retaining it must leave the total unknown instead of returning a partial sum.
            spark.conf.set("spark.databricks.delta.stats.collect", "false")
            df.where("part = 0").write.format("delta").mode("append").save(path)
        spark._jvm.org.apache.spark.sql.delta.DeltaLog.clearCache()

    with_cpu_session(setup, conf={
        "spark.databricks.delta.stats.collect": str(stats_state != "missing_stats").lower()})

    def read_and_check_stats(spark):
        df = spark.read.format("delta").load(path)
        if predicate is not None:
            df = df.where(predicate)
        scans = []

        def find_scans(plan):
            if plan.getClass().getSimpleName() == "LogicalRelation":
                index = plan.relation().location()
                if index.getClass().getSimpleName() == "PreparedDeltaFileIndex":
                    scans.append(index.preparedScan())
            children = plan.children().iterator()
            while children.hasNext():
                find_scans(children.next())

        find_scans(df._jdf.queryExecution().optimizedPlan())
        assert len(scans) == 1, "Expected one prepared Delta scan"
        stats_available = stats_state == "with_stats" or \
            (stats_state == "mixed_stats" and prunes_missing_stats)
        for count in [scans[0].scanned().rows(), scans[0].scanned().logicalRows()]:
            if stats_available and (force_stats or data_filter):
                assert count.isDefined(), "Expected collected scan row counts"
                assert count.get() == expected_rows
            else:
                assert count.isEmpty(), "Expected scan row counts to remain unknown"
        return df

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        read_and_check_stats,
        exist_classes="GpuFileSourceScanExec",
        require_non_empty=True,
        conf={"spark.databricks.delta.alwaysCollectStats.enabled": str(force_stats).lower()})


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order(local=True)
@pytest.mark.skipif(not gpu_supports_delta_dv_scan(),
                    reason="GPU Delta deletion vector scan support is required")
@pytest.mark.parametrize("parquet_reader_type", ["PERFILE", "COALESCING", "MULTITHREADED"],
                         ids=idfn)
@pytest.mark.parametrize("footer_type", ["NATIVE", "JAVA"], ids=idfn)
@pytest.mark.parametrize("deletion_pattern", [
    "middle_row_group", "consecutive_row_groups", "first_row_group",
    "last_two_row_groups", "entire_first_split"
], ids=idfn)
def test_delta_deletion_vector_count_star_after_empty_batch(
        spark_tmp_path, parquet_reader_type, footer_type, deletion_pattern):
    """Check zero-column counts and data reads after fully deleted row groups.

    Each deletion pattern is applied to every original file:
    - middle_row_group: delete the third group, keeping the fourth group in the same split.
    - consecutive_row_groups: delete the second and third groups, keeping the fourth group
      in the same split to check that reading continues after consecutive empty batches.
    - first_row_group: delete the first group, keeping the second group in the same split
      to check that reading continues when the initial batch is empty.
    - last_two_row_groups: delete the final two groups to check clean termination after
      empty trailing batches, including the potentially short final group.
    - entire_first_split: delete all groups in the first split, retaining live groups in
      later splits to check that a split with no surviving rows is handled correctly.

    Other groups lose three rows each. Small batches keep full-sized groups in separate
    batches. Two plain files are appended to check mixed DV/non-DV input. Reader and footer
    parameters exercise all three Parquet readers with both native and Java footer handling.
    """
    data_path = spark_tmp_path + "/DELTA_DATA"
    num_rows = 16384
    appended_rows = 512
    split_bytes = 16384
    conf = {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.optimizeMetadataQuery.enabled": "false",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        "spark.rapids.sql.format.parquet.reader.type": parquet_reader_type,
        "spark.rapids.sql.format.parquet.reader.footer.type": footer_type,
        "spark.rapids.sql.reader.batchSizeRows": "100",
        "spark.rapids.sql.reader.chunked": "false",
        "spark.sql.files.maxPartitionBytes": str(split_bytes),
    }
    write_conf = copy_and_update(conf, {
        "parquet.block.size": "4096",
        "parquet.page.size": "1024",
        "parquet.enable.dictionary": "false",
        # Databricks background compaction after the DELETE can asynchronously rewrite the
        # DV files and change the file count asserted below.
        "spark.databricks.delta.autoCompact.enabled": "false",
        "spark.databricks.delta.properties.defaults.autoOptimize.autoCompact": "false",
        "spark.databricks.delta.delete.enableForceBackgroundAutoCompact": "false",
    })

    def setup_tables(spark):
        spark.range(0, num_rows, 1, 4).selectExpr("id", "id AS payload1", "id AS payload2") \
            .write.format("delta").option("delta.enableDeletionVectors", "true") \
            .save(data_path)
        original_files = spark.read.format("delta").load(data_path).inputFiles()
        assert len(original_files) == 4
        deleted_ids = set()
        jvm = spark.sparkContext._jvm
        hadoop_conf = spark.sparkContext._jsc.hadoopConfiguration()
        for file_path in original_files:
            reader = jvm.org.apache.parquet.hadoop.ParquetFileReader.open(
                hadoop_conf, jvm.org.apache.hadoop.fs.Path(file_path))
            try:
                blocks = list(reader.getFooter().getBlocks())
                assert len(blocks) > 4, "Need multiple empty batches followed by live groups"
                assert sum(b.getRowCount() for b in blocks) == num_rows // 4
                midpoints = [b.getStartingPos() + b.getCompressedSize() // 2 for b in blocks]
                split_ids = [midpoint // split_bytes for midpoint in midpoints]
                if deletion_pattern == "middle_row_group":
                    empty_groups = {2}
                    assert split_ids[2] == split_ids[3]
                elif deletion_pattern == "consecutive_row_groups":
                    empty_groups = {1, 2}
                    assert split_ids[1] == split_ids[2] == split_ids[3]
                elif deletion_pattern == "first_row_group":
                    empty_groups = {0}
                    assert split_ids[0] == split_ids[1]
                elif deletion_pattern == "last_two_row_groups":
                    # Include the preceding group so even a short final group follows
                    # an empty batch. There are no live groups left at end-of-input.
                    empty_groups = {len(blocks) - 2, len(blocks) - 1}
                else:
                    assert deletion_pattern == "entire_first_split"
                    empty_groups = {i for i, split_id in enumerate(split_ids)
                                    if split_id == split_ids[0]}
                    assert len(empty_groups) < len(blocks), "Keep live rows in later splits"
                for index, block in enumerate(blocks):
                    stats = block.getColumns().get(0).getStatistics()
                    first_id = int(stats.genericGetMin())
                    last_id = int(stats.genericGetMax())
                    assert last_id - first_id + 1 == block.getRowCount()
                    assert block.getRowCount() > 3
                    if index in empty_groups:
                        if index != len(blocks) - 1:
                            assert block.getRowCount() > 100, "Deleted group must fill a batch"
                        deleted_ids.update(range(first_id, last_id + 1))
                    else:
                        deleted_ids.update((first_id, first_id + 1, last_id))
            finally:
                reader.close()

        delete_list = ",".join(str(i) for i in sorted(deleted_ids))
        spark.sql(f"DELETE FROM delta.`{data_path}` WHERE id IN ({delete_list})").collect()
        metrics = _latest_delta_history(spark, data_path)["operationMetrics"]
        assert int(metrics.get("numDeletionVectorsAdded", "0")) == 4
        assert set(spark.read.format("delta").load(data_path).inputFiles()) == set(original_files)
        spark.range(num_rows, num_rows + appended_rows, 1, 2) \
            .selectExpr("id", "id AS payload1", "id AS payload2") \
            .write.format("delta").mode("append").save(data_path)
        _assert_no_delta_optimize(spark, data_path)
        assert len(spark.read.format("delta").load(data_path).inputFiles()) == 6
        expected_ids = set(range(num_rows + appended_rows)) - deleted_ids
        actual_ids = {r.id for r in spark.read.format("delta").load(data_path).collect()}
        assert actual_ids == expected_ids
        return sorted(expected_ids)

    expected_ids = with_cpu_session(setup_tables, conf=write_conf)
    expected_count = len(expected_ids)
    query = f"SELECT COUNT(*) AS n FROM delta.`{data_path}`"
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.sql(query),
        exist_classes=r"GpuFileGpuScan parquet .* ReadSchema: struct<>",
        conf=conf)
    assert with_cpu_session(lambda spark: spark.sql(query).collect(), conf=conf) == \
        [Row(n=expected_count)]
    assert with_gpu_session(lambda spark: spark.sql(query).collect(), conf=conf) == \
        [Row(n=expected_count)]

    # Exercise the same reader loops when actual Parquet columns are decoded.
    data_query = f"SELECT id FROM delta.`{data_path}`"
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: spark.sql(data_query),
        exist_classes=r"GpuFileGpuScan parquet .* ReadSchema: struct<id:bigint>",
        conf=conf)
    gpu_ids = with_gpu_session(lambda spark: spark.sql(data_query).collect(), conf=conf)
    assert sorted(row.id for row in gpu_ids) == expected_ids


@delta_lake
@pytest.mark.parametrize(
    "version,is_db,expected_43,expected_42_or_43,expected_41_to_43,expected_40_to_43,"
    "expected_33_to_43", [
        ("3.3.0", False, False, False, False, False, True),
        ("3.3.1", False, False, False, False, False, True),
        ("3.3.2", False, False, False, False, False, True),
        ("3.3.3", False, False, False, False, False, True),
        ("3.3.3-SNAPSHOT", False, False, False, False, False, False),
        ("3.3.4", False, False, False, False, False, False),
        ("3.3.", False, False, False, False, False, False),
        ("3.3.x", False, False, False, False, False, False),
        ("4.0.1", False, False, False, False, True, True),
        ("4.1.0", False, False, False, True, True, True),
        ("4.1.1.0", False, False, False, True, True, True),
        ("4.1.1.3", False, False, False, True, True, True),
        ("4.1.1.10", False, False, False, True, True, True),
        ("4.1.1", False, False, False, False, False, False),
        ("4.1.1.", False, False, False, False, False, False),
        ("4.1.1.x", False, False, False, False, False, False),
        ("4.1.1.\u0663", False, False, False, False, False, False),
        ("4.1.1.3-SNAPSHOT", False, False, False, False, False, False),
        ("4.1.1.3.1", False, False, False, False, False, False),
        ("4.1.2.3", False, False, False, False, False, False),
        ("4.1.1.3", True, False, False, False, False, False),
        ("4.2.0", False, False, True, True, True, True),
        ("4.3.0", False, True, True, True, True, True),
        ("4.3.1", False, True, True, True, True, True),
        ("4.3.2.0", False, True, True, True, True, True),
        ("4.3.2.2", False, True, True, True, True, True),
        ("4.3.2.3", False, True, True, True, True, True),
        ("4.3.2.10", False, True, True, True, True, True),
        ("4.3.2", False, False, False, False, False, False),
        ("4.3.2.", False, False, False, False, False, False),
        ("4.3.2.x", False, False, False, False, False, False),
        ("4.3.2.\u0663", False, False, False, False, False, False),
        ("4.3.2.2-SNAPSHOT", False, False, False, False, False, False),
        ("4.3.2.2.1", False, False, False, False, False, False),
        ("4.3.3", False, False, False, False, False, False),
        ("4.3.", False, False, False, False, False, False),
        ("4.3.x", False, False, False, False, False, False),
        ("4.4.0", False, False, False, False, False, False),
        (None, False, False, False, False, False, False),
        ("3.3.3", True, False, False, False, False, False),
        ("4.3.0", True, False, False, False, False, False),
        ("4.3.2.3", True, False, False, False, False, False),
    ])
def test_oss_delta_lake_version_classifiers(
        monkeypatch, version, is_db,
        expected_43, expected_42_or_43, expected_41_to_43, expected_40_to_43,
        expected_33_to_43):
    monkeypatch.setattr(delta_lake_utils, "is_databricks_runtime", lambda: is_db)
    monkeypatch.setattr(delta_lake_utils, "_loaded_delta_lake_version", lambda: version)
    assert delta_lake_utils.is_supported_oss_delta_lake_43() is expected_43
    assert delta_lake_utils.is_oss_delta_lake_42_or_43() is expected_42_or_43
    assert delta_lake_utils.is_oss_delta_lake_41_to_43() is expected_41_to_43
    assert delta_lake_utils.is_oss_delta_lake_40_to_43() is expected_40_to_43
    assert delta_lake_utils.is_oss_delta_lake_33_to_43() is expected_33_to_43
