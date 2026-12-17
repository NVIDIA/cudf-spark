# Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

import glob
import json
import os
import re

import pyarrow.parquet as pq
import pytest

from asserts import assert_gpu_and_cpu_writes_are_equal_collect, assert_gpu_fallback_write, \
    assert_gpu_and_cpu_are_equal_collect, assert_gpu_fallback_collect, assert_equal, \
    assert_spark_exception, collect_plan_nodes, plan_metric
from data_gen import *
from delta_lake_utils import *
from marks import *
from spark_session import is_before_spark_320, is_databricks_runtime, supports_delta_lake_deletion_vectors, \
    with_cpu_session, with_gpu_session, is_before_spark_353, is_spark_353_or_later, \
    is_databricks173_or_later, supports_delta_lake_row_tracking

delta_delete_enabled_conf = copy_and_update(delta_writes_enabled_conf,
                                            {"spark.rapids.sql.command.DeleteCommand": "true",
                                             "spark.rapids.sql.command.DeleteCommandEdge": "true",
                                             # Background compaction adds commits to one side only.
                                             "spark.databricks.delta.autoCompact.enabled": "false",
                                             "spark.databricks.delta.properties.defaults.autoOptimize.autoCompact": "false",
                                             "spark.databricks.delta.delete.enableForceBackgroundAutoCompact": "false"})


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="DELETE record-count validation was added in OSS Delta 4.3")
def test_delta_delete_num_records_validation_without_dv(spark_tmp_path):
    def do_delete(spark):
        gpu_enabled = str(spark.conf.get("spark.rapids.sql.enabled", "false")).lower() == "true"
        target_path = spark_tmp_path + ("/GPU" if gpu_enabled else "/CPU")
        spark.createDataFrame([(1, "delete"), (2, "keep")], "id INT, value STRING") \
            .coalesce(1) \
            .write.format("delta") \
            .option("delta.enableDeletionVectors", "false") \
            .mode("overwrite") \
            .save(target_path)
        set_delta_num_records(spark, target_path, 0)
        spark.sql(f"DELETE FROM delta.`{target_path}` WHERE id = 1").collect()
        return spark.read.format("delta").load(target_path)

    conf = copy_and_update(delta_delete_enabled_conf, {
        "spark.databricks.delta.numRecordsValidation.enabled": "true"
    })
    assert_gpu_and_cpu_are_equal_collect(do_delete, conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="DELETE record-count validation was added in OSS Delta 4.3")
def test_delta_delete_num_records_validation(spark_tmp_path):
    conf = copy_and_update(delta_delete_enabled_conf, {
        "spark.databricks.delta.numRecordsValidation.enabled": "true",
        "spark.databricks.delta.dmlMetricsFromMetadata.enabled": "true"
    })

    def do_delete(spark):
        gpu_enabled = str(
            spark.conf.get("spark.rapids.sql.enabled", "false")).lower() == "true"
        target_path = spark_tmp_path + ("/GPU" if gpu_enabled else "/CPU")
        (spark.createDataFrame([(1,), (2,)], "id INT")
            .coalesce(1)
            .write.format("delta")
            .option("delta.enableDeletionVectors", "false")
            .save(target_path))
        set_delta_num_records(spark, target_path, -1)
        spark.sql(f"DELETE FROM delta.`{target_path}`").collect()

    assert_spark_exception(
        lambda: with_cpu_session(do_delete, conf=conf),
        "DELTA_NUM_RECORDS_MISMATCH")
    assert_spark_exception(
        lambda: with_gpu_session(do_delete, conf=conf),
        "DELTA_NUM_RECORDS_MISMATCH")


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


def _delta_sql_with_gpu_scan_assert(spark, sql):
    return _assert_db173_gpu_delta_scan_if_enabled(spark, spark.sql(sql))

def delta_sql_delete_test(spark_tmp_path, use_cdf, dest_table_func, delete_sql,
                          check_func, enable_deletion_vectors, partition_columns=None):
    data_path = spark_tmp_path + "/DELTA_DATA"
    def setup_tables(spark):
        setup_delta_dest_tables(spark, data_path, dest_table_func, use_cdf, enable_deletion_vectors, partition_columns)
    def do_delete(spark, path):
        return spark.sql(delete_sql.format(path=path))
    with_cpu_session(setup_tables)
    check_func(data_path, do_delete)

def assert_delta_sql_delete_collect(spark_tmp_path, use_cdf, dest_table_func, delete_sql,
                                    enable_deletion_vectors,
                                    partition_columns=None,
                                    conf=delta_delete_enabled_conf,
                                    skip_sql_result_check=False, expect_write=True,
                                    expected_num_affected_rows=None,
                                    assert_gpu_delete_command=False,
                                    expected_cpu_fallback_class=None,
                                    captured_gpu_plans=None):
    def read_data(spark, path):
        read_func = read_delta_path_with_cdf if use_cdf else read_delta_path
        df = read_func(spark, path)
        return df.sort(df.columns)

    def checker(data_path, do_delete):
        cpu_path = data_path + "/CPU"
        gpu_path = data_path + "/GPU"
        if not skip_sql_result_check:
            # compare resulting dataframe from the delete operation (some older Spark versions return empty here)
            cpu_result = with_cpu_session(lambda spark: do_delete(spark, cpu_path).collect(), conf=conf)
            if expect_write:
                if expected_cpu_fallback_class is not None:
                    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
                    callback.startCapture()
                    try:
                        gpu_result = with_gpu_session(
                            lambda spark: do_delete(spark, gpu_path).collect(), conf=conf)
                        plans = callback.getResultsWithTimeout(10000)
                        assert any(callback.didFallBack(plan, expected_cpu_fallback_class)
                                   for plan in plans), \
                            f"{expected_cpu_fallback_class} fallback was not captured"
                        assert not any(callback.contains(plan, "GpuDeleteCommand")
                                       for plan in plans), \
                            "GPU delete command ran despite expected CPU fallback"
                    finally:
                        callback.endCapture()
                else:
                    expected_command = "GpuDeleteCommand" if assert_gpu_delete_command else None
                    gpu_result = assert_rapids_delta_write(
                        lambda spark: do_delete(spark, gpu_path).collect(), conf=conf,
                        expected_command=expected_command,
                        captured_plans_out=captured_gpu_plans)
            elif assert_gpu_delete_command:
                gpu_result = assert_rapids_gpu_delete_ran(
                    lambda spark: do_delete(spark, gpu_path).collect(), conf=conf)
            else:
                gpu_result = with_gpu_session(
                    lambda spark: do_delete(spark, gpu_path).collect(), conf=conf)
            assert_equal(cpu_result, gpu_result)
            if expected_num_affected_rows is not None:
                assert gpu_result[0][0] == expected_num_affected_rows
        # compare table data results, read both via CPU to make sure GPU write can be read by CPU
        cpu_result = with_cpu_session(lambda spark: read_data(spark, cpu_path).collect(), conf=conf)
        gpu_result = with_cpu_session(lambda spark: read_data(spark, gpu_path).collect(), conf=conf)
        assert_equal(cpu_result, gpu_result)
        # Using partition columns involves sorting, and there's no guarantees on the task
        # partitioning due to random sampling.
        if not partition_columns:
            with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))
    delta_sql_delete_test(spark_tmp_path, use_cdf, dest_table_func, delete_sql, checker, enable_deletion_vectors,
                          partition_columns)

fallback_test_params = [{"spark.rapids.sql.format.delta.write.enabled": "false"},
                        {"spark.rapids.sql.format.parquet.enabled": "false"},
                        {"spark.rapids.sql.format.parquet.write.enabled": "false"},
                        {"spark.rapids.sql.command.DeleteCommand": "false"},
                        ]
if is_before_spark_353():
    # DeleteCommand is disabled by default before Spark 3.5.3
    fallback_test_params.append(delta_writes_enabled_conf)

@allow_non_gpu("ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("disable_conf", fallback_test_params, ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vectors", dml_deletion_vector_values, ids=idfn)
def test_delta_delete_disabled_fallback(spark_tmp_path, disable_conf, enable_deletion_vectors):
    data_path = spark_tmp_path + "/DELTA_DATA"
    def setup_tables(spark):
        setup_delta_dest_tables(spark, data_path,
                                dest_table_func=lambda spark: unary_op_df(spark, int_gen),
                                use_cdf=False, enable_deletion_vectors=enable_deletion_vectors)
    def write_func(spark, path):
        delete_sql="DELETE FROM delta.`{}`".format(path)
        spark.sql(delete_sql)
    with_cpu_session(setup_tables)
    assert_gpu_fallback_write(write_func, read_delta_path, data_path,
                              "ExecutedCommandExec", disable_conf)

@allow_non_gpu_conditional(is_oss_delta_lake_24(), "ExecutedCommandExec")
@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize(
    "use_metadata_row_index",
    [True] if is_databricks_runtime() else [True, False],
    ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(), \
    reason="Deletion vectors new in Delta Lake 2.4 / Apache Spark 3.4")
def test_delta_delete_with_deletion_vectors(
        spark_tmp_path, use_cdf, use_metadata_row_index):
    expect_cpu_fallback = is_oss_delta_lake_24()
    conf = copy_and_update(
        delta_delete_enabled_conf,
        {"spark.databricks.delta.delete.deletionVectors.persistent": "true",
         "spark.databricks.delta.deletionVectors.useMetadataRowIndex":
             str(use_metadata_row_index).lower(),
         "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true"})
    assert_delta_sql_delete_collect(
        spark_tmp_path,
        use_cdf=use_cdf,
        dest_table_func=lambda spark: unary_op_df(spark, int_gen),
        delete_sql="DELETE FROM delta.`{path}` WHERE a = 0",
        enable_deletion_vectors=True,
        conf=conf,
        assert_gpu_delete_command=not expect_cpu_fallback,
        expected_cpu_fallback_class="ExecutedCommandExec" if expect_cpu_fallback else None)

@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors() or is_oss_delta_lake_24() or
                    is_databricks_runtime(),
                    reason="Delta 2.4 runs this DELETE on the CPU, and Databricks reads deletion "
                           "vectors through its own factory")
def test_delta_delete_with_deletion_vectors_hybrid_scan_falls_back(spark_tmp_path):
    """Delta reads do not take the hybrid scan: a DELETE that writes the table's first deletion
    vector stays on parquet-mr, and a read of the table reports the fallback."""
    conf = copy_and_update(delta_delete_enabled_conf, {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        "spark.rapids.sql.format.parquet.reader.type": "MULTITHREADED",
        # The chunked reader makes every scan ineligible, which would hide a Delta read that
        # took the hybrid scan.
        "spark.rapids.sql.reader.chunked": "false",
        "spark.rapids.sql.format.parquet.hybridScan.enabled": "true",
        "spark.rapids.sql.test.format.parquet.hybridScan.failOnFallback": "false"})
    assert_delta_sql_delete_collect(
        spark_tmp_path,
        use_cdf=False,
        dest_table_func=lambda spark: unary_op_df(spark, int_gen),
        delete_sql="DELETE FROM delta.`{path}` WHERE a = 0",
        enable_deletion_vectors=True,
        conf=conf,
        assert_gpu_delete_command=True)

    gpu_path = spark_tmp_path + "/DELTA_DATA/GPU"
    fail_conf = copy_and_update(conf,
        {"spark.rapids.sql.test.format.parquet.hybridScan.failOnFallback": "true"})
    assert_spark_exception(
        lambda: with_gpu_session(
            lambda spark: spark.read.format("delta").load(gpu_path).collect(), conf=fail_conf),
        error_message="the hybrid scan is not supported for this read in this configuration")

@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
def test_delta_delete_deletion_vector_full_file_data_predicate(spark_tmp_path):
    captured_plans = []
    conf = copy_and_update(
        delta_delete_enabled_conf,
        {"spark.databricks.delta.delete.deletionVectors.persistent": "true",
         "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
         "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
         "spark.databricks.delta.autoCompact.enabled": "false",
         "spark.databricks.delta.delete.enableForceBackgroundAutoCompact": "false"})
    assert_delta_sql_delete_collect(
        spark_tmp_path,
        use_cdf=False,
        dest_table_func=lambda spark: spark.createDataFrame(
            [(1, "a", 0), (2, "b", 1)], "id INT, v STRING, p INT").coalesce(1),
        delete_sql="DELETE FROM delta.`{path}` WHERE id >= 0",
        enable_deletion_vectors=True,
        partition_columns=["p"],
        conf=conf,
        expected_num_affected_rows=2,
        assert_gpu_delete_command=True,
        captured_gpu_plans=captured_plans)

    def history_metrics(spark):
        path = spark_tmp_path + "/DELTA_DATA/GPU"
        row = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
            .where("operation = 'DELETE'").orderBy("version", ascending=False).first()
        return row["operationMetrics"]

    metrics = with_cpu_session(history_metrics, conf=conf)
    assert int(metrics["numRemovedFiles"]) == 2
    assert int(metrics["numRemovedBytes"]) > 0
    command_plans = [node for plan in captured_plans for node in collect_plan_nodes(plan)
                     if node.nodeName().startswith("GpuExecute GpuDeleteCommand")]
    assert command_plans, "GPU DELETE command was not captured"
    assert plan_metric(command_plans[-1], "numPartitionsRemovedFrom") == 2
    assert plan_metric(command_plans[-1], "numPartitionsAddedTo") == 0


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.parametrize("enable_deletion_vectors", [True, False], ids=idfn)
@pytest.mark.skipif(is_databricks_runtime() or is_before_spark_353() or
                    not supports_delta_lake_deletion_vectors(),
                    reason="Persistent DV command acceleration requires OSS Delta 3.3 or later")
def test_delta_delete_dv_operation_logging(spark_tmp_path, enable_deletion_vectors):
    # Exercise the shared bitmap generator against each runtime's DeltaLogging API.
    conf = copy_and_update(delta_delete_enabled_conf,
        {"spark.databricks.delta.delete.deletionVectors.persistent": "true"})
    assert_delta_sql_delete_collect(
        spark_tmp_path,
        use_cdf=False,
        dest_table_func=lambda spark: spark.range(1000).selectExpr(
            "id", "CAST(id AS STRING) AS payload").coalesce(1),
        delete_sql="DELETE FROM delta.`{path}` WHERE id % 10 = 0",
        enable_deletion_vectors=enable_deletion_vectors,
        conf=conf,
        expect_write=not enable_deletion_vectors,
        assert_gpu_delete_command=True,
        expected_num_affected_rows=100)

    def check_deletion_vectors(spark):
        for mode in ["CPU", "GPU"]:
            path = spark_tmp_path + "/DELTA_DATA/" + mode
            metrics = spark.sql(f"DESCRIBE HISTORY delta.`{path}` LIMIT 1").first() \
                .operationMetrics
            assert (int(metrics.get("numDeletionVectorsAdded", 0)) > 0) == enable_deletion_vectors
            assert spark.read.format("delta").load(path).count() == 900

    with_cpu_session(check_deletion_vectors, conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(is_databricks_runtime() or not is_oss_delta_lake_42_or_43(),
                    reason="Exercise OSS Delta 4.2 and 4.3 DV reader compatibility")
@pytest.mark.parametrize("reader_type", ["PERFILE", "MULTITHREADED"])
@pytest.mark.parametrize("dv_predicate_pushdown", [True, False], ids=idfn)
@pytest.mark.parametrize("column_mapping_mode", ["none", "name"])
def test_delta_delete_dv_user_row_deleted_column(
        spark_tmp_path, local_tmp_path, reader_type, dv_predicate_pushdown, column_mapping_mode):
    conf = copy_and_update(delta_delete_enabled_conf, {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.rapids.sql.format.parquet.reader.type": reader_type,
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled":
            str(dv_predicate_pushdown).lower()})
    column = "__delta_internal_is_row_deleted"
    path = spark_tmp_path + "/DELTA_DATA"

    def setup_table(spark):
        spark.createDataFrame([(0, 0), (1, 1), (2, 0), (3, 2), (4, None)],
                              f"id INT, `{column}` BYTE").coalesce(1) \
            .write.format("delta").option("delta.enableDeletionVectors", "true") \
            .option("delta.columnMapping.mode", column_mapping_mode).save(path)

    with_cpu_session(setup_table, conf=conf)

    def do_delete(spark):
        return spark.sql(f"DELETE FROM delta.`{path}` WHERE `{column}` = 0").collect()

    gpu_result = assert_rapids_delta_write(
        do_delete, conf=conf,
        required_gpu_classes=[], expected_command="GpuDeleteCommand",
        expected_classes=["GpuFileSourceScanExec"])
    assert gpu_result[0][0] == 2

    def check_survivors(spark):
        # Delta's CPU scan also confuses the two fields after DVs exist. Apply the committed
        # bitmap to the physical Parquet rows directly to verify the surviving user values.
        jvm = spark.sparkContext._jvm
        delta = jvm.org.apache.spark.sql.delta
        snapshot = delta.DeltaLog.forTableWithSnapshot(spark._jsparkSession, path)._2()
        files = snapshot.allFiles().collect()
        assert len(files) == 1
        add = files[0]
        assert add.deletionVector() is not None
        store = delta.storage.dv.HadoopFileSystemDVStore(
            spark.sparkContext._jsc.hadoopConfiguration())
        bitmap = store.read(add.deletionVector(), jvm.org.apache.hadoop.fs.Path(path))
        assert bitmap.cardinality() == 2
        schema = snapshot.metadata().schema()
        def physical_name(name):
            metadata = schema.apply(name).metadata()
            key = "delta.columnMapping.physicalName"
            return metadata.getString(key) if metadata.contains(key) else name
        # spark_tmp_path may use Hadoop storage that PyArrow cannot access directly.
        hadoop_path = jvm.org.apache.hadoop.fs.Path
        parquet_path = hadoop_path(hadoop_path(path), hadoop_path(jvm.java.net.URI(add.path())))
        local_parquet_path = os.path.join(local_tmp_path, "data.parquet")
        parquet_path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration()) \
            .copyToLocalFile(parquet_path, hadoop_path(local_parquet_path))
        physical_rows = pq.read_table(local_parquet_path).to_pylist()
        survivors = [(row[physical_name("id")], row[physical_name(column)])
                     for index, row in enumerate(physical_rows) if not bitmap.contains(index)]
        assert sorted(survivors) == [(1, 1), (3, 2), (4, None)]
        metrics = spark.sql(f"DESCRIBE HISTORY delta.`{path}` LIMIT 1").first().operationMetrics
        assert int(metrics["numDeletionVectorsAdded"]) > 0

    with_cpu_session(check_survivors, conf=conf)


@allow_non_gpu("SortExec, ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(), \
    reason="Deletion vectors new in Delta Lake 2.4 / Apache Spark 3.4")
def test_delta_deletion_vector(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"
    def setup_tables(spark):
        setup_delta_dest_table(spark, data_path,
                                dest_table_func=lambda spark: unary_op_df(spark, int_gen),
                                use_cdf=False, enable_deletion_vectors=True)
    def write_func(path):
        delete_sql="DELETE FROM delta.`{}` where a = 0".format(path)
        def delete_func(spark):
            spark.sql(delete_sql)
        return delete_func

    def read_parquet_sql(data_path):
        return lambda spark : _delta_sql_with_gpu_scan_assert(
            spark, 'select * from delta.`{}`'.format(data_path))

    with_cpu_session(setup_tables)
    with_cpu_session(write_func(data_path))

    assert_gpu_and_cpu_are_equal_collect(read_parquet_sql(data_path))

'''
This test is specifically designed to setup a parquet file with multiple row groups and we 
select a value from the last row group so the first ones get dropped to cause a misalignment 
between the deletion vectors and the parquet file when reading 

Example: only the first two values (-3268, -3267) are deleted 
    <-- Row group 1 -->|<-- Row group 2 -->|<-- Row group 3 -->
   |  -3268, -3267,...|.... 0  ,   1,......|...  3266, 3267  |
dv:|   true, true,....|...false, false,....|... false, false | 

After dropping Row group 1 and 2, we have a misalignment and now it shows 3266 and 3267 as deleted
    <-- Row group 3 -->
   |...  3266, 3267   |
dv:|   true, true,....|...false, false,....|... false, false | 
'''
@allow_non_gpu("SerializeFromObjectExec", "DeserializeToObjectExec",
               "FilterExec", "MapElementsExec", "ProjectExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors() or is_before_spark_353(), \
                    reason="Deletion vectors new in Delta Lake 2.4 / Apache Spark 3.4")
@pytest.mark.parametrize("reader_type", ["PERFILE", "COALESCING", "MULTITHREADED"])
def test_delta_deletion_vector_read_drop_row_group(spark_tmp_path, reader_type):
    data_path = spark_tmp_path + "/DELTA_DATA"
    def setup_tables(spark):
        setup_delta_dest_table(spark, data_path,
                               # create records -3268 .... 3267 in sorted order so we can have predictable row groups
                               # coalesce the partitions to have a single file with multiple row groups
                               dest_table_func=lambda spark: unary_op_df(spark, IntegerGen(nullable=False, min_val=-3268, max_val=3267, special_cases=[]), seed=12345).sort("a").coalesce(1),
                               # limiting the block size to make sure we have more than one row group
                               use_cdf=False, enable_deletion_vectors=True, options={"parquet.block.size": "4096"})
    def write_func(path):
        # choose -3000 to make sure the deleted indices are towards the top of the file
        delete_sql=f"DELETE FROM delta.`{path}` where a < -3000"
        def delete_func(spark):
            count = spark.sql(delete_sql).collect()[0][0]
            assert(count > 0)
        return delete_func

    def read_parquet_sql(data_path, last_rg_value):
        # selecting a number from the last row group to make sure the first row groups are dropped
        return lambda spark : _delta_sql_with_gpu_scan_assert(
            spark, f"select * from delta.`{data_path}` where a = {last_rg_value}")

    enable_conf = copy_and_update(delta_delete_enabled_conf,
                                  {"spark.databricks.delta.delete.deletionVectors.persistent": "true"})

    with_cpu_session(setup_tables, conf=enable_conf)

    # Find all parquet files in the directory
    files = glob.glob(os.path.join(data_path, "*.parquet"))
    assert(len(files) == 1)
    parquet_file = pq.ParquetFile(files[0])
    # We should have more than one row group so we can drop the first ones
    assert(parquet_file.num_row_groups > 1)

    last_rg_index = parquet_file.num_row_groups - 1
    rg_meta = parquet_file.metadata.row_group(last_rg_index)
    stats = rg_meta.column(0).statistics
    lrg_min_value = stats.min

    with_cpu_session(write_func(data_path), conf=enable_conf)

    assert_gpu_and_cpu_are_equal_collect(
        read_parquet_sql(data_path, lrg_min_value),
        conf={"spark.rapids.sql.format.parquet.reader.type": reader_type,
              # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
              "spark.sql.adaptive.enabled": "false"})

@allow_non_gpu("SerializeFromObjectExec", "DeserializeToObjectExec",
               "FilterExec", "MapElementsExec", "ProjectExec")
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors() or is_before_spark_353(), \
                    reason="Deletion vectors new in Delta Lake 2.4 / Apache Spark 3.4")
@pytest.mark.parametrize("reader_type", ["PERFILE", "COALESCING", "MULTITHREADED"])
# a='' shouldn't match anything as a is an int
@pytest.mark.parametrize("condition", ["where a = 0", "", "where a = ''"])
@disable_ansi_mode
def test_delta_deletion_vector_read(spark_tmp_path, reader_type, condition):
    data_path = spark_tmp_path + "/DELTA_DATA"
    def setup_tables(spark):
        setup_delta_dest_table(spark, data_path,
                               dest_table_func=lambda spark: unary_op_df(spark, int_gen),
                               use_cdf=False, enable_deletion_vectors=True)
    def write_func(path):
        delete_sql=f"DELETE FROM delta.`{path}` {condition}"
        def delete_func(spark):
            count = spark.sql(delete_sql).collect()[0][0]
            if condition != "where a = ''":
                assert(count > 0)
            else:
                assert(count == 0)
        return delete_func

    def read_parquet_sql(data_path):
        return lambda spark : _delta_sql_with_gpu_scan_assert(
            spark, f"select * from delta.`{data_path}`")

    enable_conf = copy_and_update(delta_delete_enabled_conf,
                                  {"spark.databricks.delta.delete.deletionVectors.persistent": "true"})

    with_cpu_session(setup_tables, conf=enable_conf)
    with_cpu_session(write_func(data_path), conf=enable_conf)

    assert_gpu_and_cpu_are_equal_collect(
        read_parquet_sql(data_path),
        conf={"spark.rapids.sql.format.parquet.reader.type": reader_type,
              # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
              "spark.sql.adaptive.enabled": "false"})

# Delta names DV files `<prefix>deletion_vector_<id>.bin`, as in its own
# DeletionVectorDescriptor. The prefix is Delta's testOnly.dvFileNamePrefix conf, whose default is
# "test%dv%prefix-" under Spark testing mode on Delta 3.3.x (as in the nightly,
# SPARK_TESTING_ENABLED=1) and under the DELTA_TESTING env var on Delta 4.0+, and empty otherwise.
# The recorder's markers, DvWriterThreadRecordingFileSystem.MARKER_PREFIX plus a DV file name, are
# not DV files. Keep in sync with DvWriterThreadRecordingFileSystem.DV_FILE_NAME.
DV_FILE_NAME = re.compile(r"(?!_dv_writer_).*deletion_vector_[^.]+\.bin")

@allow_non_gpu("ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors() or is_before_spark_353(),
    reason="Persistent-DV command acceleration requires Delta Lake DV support and Spark 3.5.3+")
@pytest.mark.skipif(is_databricks_runtime(),
                    reason="Databricks runs its own DV writer, not the one this test covers, and "
                           "fails on partition values with spaces: "
                           "https://github.com/NVIDIA/cudf-spark/issues/17194")
@pytest.mark.parametrize("command", ["DELETE", "UPDATE", "MERGE_DELETE", "MERGE_UPSERT"])
@pytest.mark.parametrize("random_prefixes", [False, True], ids=["plain", "random_prefixes"])
def test_delta_dml_many_packed_dv_files(spark_tmp_path, command, random_prefixes):
    """One reduce task persists many packed DV files. A packing target of one byte puts every
    deletion vector in its own file and a single shuffle partition puts all of them in one task.
    The table is partitioned by values that need path escaping. The first statement touches only
    a few files, so the second finds files both with and without a DV, and the third merges
    existing DVs. This checks the wiring from the command to the DV writer and the results. That
    the writer overlaps its files is covered by GpuDeletionVectorWriterSuite. On a local table the
    GPU statements also run with a file system that records the thread writing each DV file, to
    check that the command uses the concurrent writer. Databricks runs its own writer, so the
    test is skipped there."""
    data_path = spark_tmp_path + "/DELTA_DATA"
    num_files = 40
    num_rows = num_files * 10
    conf = copy_and_update(delta_delete_enabled_conf, {
        "spark.rapids.sql.command.UpdateCommand": "true",
        "spark.rapids.sql.command.UpdateCommandEdge": "true",
        "spark.rapids.sql.command.MergeIntoCommand": "true",
        "spark.rapids.sql.command.MergeIntoCommandEdge": "true",
        "spark.rapids.sql.delta.lowShuffleMerge.enabled": "false",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.update.deletionVectors.persistent": "true",
        "spark.databricks.delta.merge.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.databricks.delta.deletionVectors.packing.targetSize": "1",
        # One reduce task builds and persists all the deletion vectors.
        "spark.sql.shuffle.partitions": "1",
        # AQE is on: with it off the plan fails on Delta's own file lookup join, with or without
        # the concurrent DV writer. See https://github.com/NVIDIA/cudf-spark/issues/17147.
        "spark.sql.adaptive.enabled": "true"})
    partition_expr = "IF(id % 2 = 0, 'x y', 'p%q')"
    def setup(spark):
        for path in [data_path + "/CPU", data_path + "/GPU"]:
            spark.range(num_rows).selectExpr("id AS a", "id % 7 AS b", partition_expr + " AS p") \
                .repartition(num_files, "a").write.format("delta").partitionBy("p") \
                .option("delta.enableDeletionVectors", "true") \
                .option("delta.randomizeFilePrefixes", str(random_prefixes).lower()).save(path)
    with_cpu_session(setup, conf=conf)

    def source(condition):
        # Rows 0..num_rows-1 exist in the table, the extra ones only matter for the upsert.
        extra = 20 if command == "MERGE_UPSERT" else 0
        return ("(SELECT * FROM (SELECT id AS a, id % 7 AS b, {} AS p FROM range({})) "
                "WHERE {})").format(partition_expr, num_rows + extra, condition)
    def statement(path, condition):
        if command == "DELETE":
            return "DELETE FROM delta.`{}` WHERE {}".format(path, condition)
        if command == "UPDATE":
            return "UPDATE delta.`{}` SET b = -1 WHERE {}".format(path, condition)
        merge = "MERGE INTO delta.`{}` t USING {} s ON t.a = s.a ".format(path, source(condition))
        if command == "MERGE_DELETE":
            return merge + "WHEN MATCHED THEN DELETE"
        return merge + ("WHEN MATCHED THEN UPDATE SET t.b = -1 "
                        "WHEN NOT MATCHED THEN INSERT (a, b, p) VALUES (s.a, s.b, s.p)")
    expected_command = "GpuMergeIntoCommand" if command.startswith("MERGE") \
        else "Gpu{}Command".format(command.capitalize())
    # The recording file system replaces the local one, so it only sees local tables. Session
    # configs reach the Hadoop configuration that Delta passes to the DV writer.
    is_local = "://" not in data_path or data_path.startswith("file:")
    recorder = "com.nvidia.spark.rapids.tests.delta.DvWriterThreadRecordingFileSystem"
    gpu_conf = copy_and_update(conf, {"fs.file.impl": recorder,
                                      "fs.file.impl.disable.cache": "true"}) \
        if is_local else conf
    def dv_file_names(path):
        # spark_tmp_path may be a Hadoop path that the Python process cannot list directly.
        # Random prefixes put the files in subdirectories.
        def names(spark):
            jpath = spark._jvm.org.apache.hadoop.fs.Path(path)
            fs = jpath.getFileSystem(spark._jsc.hadoopConfiguration())
            it = fs.listFiles(jpath, True)
            found = []
            while it.hasNext():
                found.append(it.next().getPath().getName())
            return found
        return with_cpu_session(names, conf=conf)
    def dv_file_count(path):
        return len([n for n in dv_file_names(path) if DV_FILE_NAME.fullmatch(n)])
    def read_table(path):
        return with_cpu_session(lambda spark: spark.sql(
            "SELECT * FROM delta.`{}`".format(path)).sort("a").collect(), conf=conf)

    # A few files, then all files (some with a DV, most without), then all files again (all with).
    for step, condition in enumerate(["a < 5", "b = 3", "b = 5"]):
        with_cpu_session(lambda spark: spark.sql(
            statement(data_path + "/CPU", condition)).collect(), conf=conf)
        markers_before = set(dv_file_names(data_path + "/GPU")) if is_local else set()
        assert_rapids_delta_write(
            lambda spark: spark.sql(statement(data_path + "/GPU", condition)).collect(),
            conf=gpu_conf, expected_command=expected_command)
        cpu_dvs = dv_file_count(data_path + "/CPU")
        assert cpu_dvs >= 1
        if step > 0:
            assert cpu_dvs > 5, "Expected the CPU statement to persist many DV files"
        assert dv_file_count(data_path + "/GPU") == cpu_dvs
        if is_local and step > 0:
            # Many files in one task are written by the concurrent writer's threads. Only the
            # markers this statement added count, as earlier statements leave theirs behind.
            writers = [n for n in set(dv_file_names(data_path + "/GPU")) - markers_before
                       if n.startswith("_dv_writer_gpu-delta-dv-writer")]
            assert writers, "No DV file was written by the concurrent DV writer"
        assert_equal(read_table(data_path + "/CPU"), read_table(data_path + "/GPU"))

@allow_non_gpu("ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors() or is_before_spark_353(),
    reason="Persistent-DV command acceleration requires Delta Lake DV support and Spark 3.5.3+")
@pytest.mark.skipif(is_databricks_runtime(),
                    reason="Databricks runs its own DV bitmap generator, not the one this test "
                           "covers")
@pytest.mark.parametrize("command", ["DELETE", "UPDATE", "MERGE_DELETE"])
@pytest.mark.parametrize("column_name", ["dvFilePath", "path", "DVFILEPATH"])
def test_delta_dml_with_dv_lookup_column_name(spark_tmp_path, command, column_name):
    """The lookup that attaches existing deletion vectors to the matched rows has a path column
    named `path` in Delta 3.3 to 4.2 and `dvFilePath` in Delta 4.3. A column of the table with
    either name, in any case, must not break a DML statement on a table that already has DVs."""
    # Delta's own CPU lookup has the same name problem with its own column name, so there is
    # nothing to compare the GPU with in that case.
    if column_name.lower() == ("dvfilepath" if is_supported_oss_delta_lake_43() else "path"):
        pytest.skip("Delta's own DML fails on a table column named " + column_name)
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(delta_delete_enabled_conf, {
        "spark.rapids.sql.command.UpdateCommand": "true",
        "spark.rapids.sql.command.UpdateCommandEdge": "true",
        "spark.rapids.sql.command.MergeIntoCommand": "true",
        "spark.rapids.sql.command.MergeIntoCommandEdge": "true",
        "spark.rapids.sql.delta.lowShuffleMerge.enabled": "false",
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.update.deletionVectors.persistent": "true",
        "spark.databricks.delta.merge.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        # AQE is on: see https://github.com/NVIDIA/cudf-spark/issues/17147.
        "spark.sql.adaptive.enabled": "true"})
    def setup(spark):
        for path in [data_path + "/CPU", data_path + "/GPU"]:
            spark.range(100).selectExpr("id AS a", "id % 7 AS b", "CAST(id AS STRING) AS `{}`"
                                        .format(column_name)) \
                .repartition(4, "a").write.format("delta") \
                .option("delta.enableDeletionVectors", "true").save(path)
    with_cpu_session(setup, conf=conf)

    def statement(path, condition, source_condition):
        if command == "DELETE":
            return "DELETE FROM delta.`{}` WHERE {}".format(path, condition)
        if command == "UPDATE":
            return "UPDATE delta.`{}` SET b = -1 WHERE {}".format(path, condition)
        # The source carries the column too: every source column goes through the lookup join.
        return ("MERGE INTO delta.`{}` t USING (SELECT id AS a, CAST(id AS STRING) AS `{}` "
                "FROM range(100) WHERE {}) s ON t.a = s.a WHEN MATCHED THEN DELETE").format(
                    path, column_name, source_condition)
    def dv_count(path):
        return with_cpu_session(lambda spark: spark.read.json(path + "/_delta_log/*.json")
                                .where("add.deletionVector IS NOT NULL").count(), conf=conf)
    # The first statement creates DVs, the second finds them and must merge them.
    for condition, source_condition in [("a < 30", "id < 30"), ("b = 3", "id % 7 = 3")]:
        with_cpu_session(lambda spark: spark.sql(
            statement(data_path + "/CPU", condition, source_condition)).collect(), conf=conf)
        gpu_sql = statement(data_path + "/GPU", condition, source_condition)
        assert_rapids_delta_write(
            lambda spark: spark.sql(gpu_sql).collect(),
            conf=conf, expected_command="GpuMergeIntoCommand" if command.startswith("MERGE")
            else "Gpu{}Command".format(command.capitalize()))
        assert dv_count(data_path + "/GPU") > 0
    def read_table(path):
        return with_cpu_session(lambda spark: spark.sql(
            "SELECT * FROM delta.`{}`".format(path)).sort("a").collect(), conf=conf)
    assert_equal(read_table(data_path + "/CPU"), read_table(data_path + "/GPU"))

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [None, ["a"]], ids=idfn)
@pytest.mark.parametrize("enable_deletion_vectors", dml_deletion_vector_values, ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_delete_entire_table(spark_tmp_path, use_cdf, partition_columns, enable_deletion_vectors):
    def generate_dest_data(spark):
        return three_col_df(spark,
                            SetValuesGen(IntegerType(), range(5)),
                            SetValuesGen(StringType(), "abcdefg"),
                            string_gen)
    delete_sql = "DELETE FROM delta.`{path}`"
    # Databricks recently changed how the num_affected_rows is computed
    # on deletes of entire files, RAPIDS Accelerator has yet to be updated.
    # https://github.com/NVIDIA/spark-rapids/issues/8123
    skip_sql_result = is_databricks_runtime()
    assert_delta_sql_delete_collect(spark_tmp_path, use_cdf, generate_dest_data,
                                    delete_sql, enable_deletion_vectors, partition_columns,
                                    skip_sql_result_check=skip_sql_result, expect_write=False)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [["a"], ["a", "b"]], ids=idfn)
@pytest.mark.parametrize("enable_deletion_vectors", dml_deletion_vector_values, ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
def test_delta_delete_partitions(spark_tmp_path, use_cdf, partition_columns, enable_deletion_vectors):
    def generate_dest_data(spark):
        return three_col_df(spark,
                            SetValuesGen(IntegerType(), range(5)),
                            SetValuesGen(StringType(), "abcdefg"),
                            string_gen)
    delete_sql = "DELETE FROM delta.`{path}` WHERE a = 3"
    # Databricks recently changed how the num_affected_rows is computed
    # on deletes of entire files, RAPIDS Accelerator has yet to be updated.
    # https://github.com/NVIDIA/spark-rapids/issues/8123
    skip_sql_result = is_databricks_runtime()
    assert_delta_sql_delete_collect(spark_tmp_path, use_cdf, generate_dest_data,
                                    delete_sql, enable_deletion_vectors, partition_columns,
                                    skip_sql_result_check=skip_sql_result, expect_write=False)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [None, ["a"]], ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@datagen_overrides(seed=0, permanent=True, reason='https://github.com/NVIDIA/spark-rapids/issues/9884')
@pytest.mark.parametrize("enable_deletion_vectors", dml_deletion_vector_values, ids=idfn)
def test_delta_delete_rows(spark_tmp_path, use_cdf, partition_columns, enable_deletion_vectors):
    # Databricks changes the number of files being written, so we cannot compare logs unless there's only one slice
    num_slices_to_test = 1 if is_databricks_runtime() else 10
    def generate_dest_data(spark):
        return three_col_df(spark,
                            SetValuesGen(IntegerType(), range(5)),
                            SetValuesGen(StringType(), "abcdefg"),
                            string_gen, num_slices=num_slices_to_test)
    delete_sql = "DELETE FROM delta.`{path}` WHERE b < 'd'"
    assert_delta_sql_delete_collect(spark_tmp_path, use_cdf, generate_dest_data,
                                    delete_sql, enable_deletion_vectors, partition_columns)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks_runtime(),
                    reason="Databricks whole-table DELETE row-count regression coverage")
def test_delta_delete_entire_table_reports_row_count(spark_tmp_path):
    def generate_dest_data(spark):
        return spark.createDataFrame(
            [(1, "a"), (1, "b"), (2, "c"), (3, "d"), (3, "e")],
            "a INT, b STRING")

    conf = copy_and_update(delta_delete_enabled_conf,
                           {"spark.databricks.delta.dmlMetricsFromMetadata.enabled": "true"})
    delete_sql = "DELETE FROM delta.`{path}`"
    # Whole-table deletes can remove files via Delta metadata only, so there may be
    # no RapidsDeltaWrite plan to capture; validate row count and final contents.
    assert_delta_sql_delete_collect(
        spark_tmp_path, use_cdf=False, dest_table_func=generate_dest_data, delete_sql=delete_sql,
        enable_deletion_vectors=False, conf=conf, expect_write=False,
        expected_num_affected_rows=5, assert_gpu_delete_command=True)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks_runtime(),
                    reason="Databricks metadata-only DELETE row-count regression coverage")
def test_delta_delete_metadata_only_reports_row_count(spark_tmp_path):
    def generate_dest_data(spark):
        return spark.createDataFrame(
            [(1, "a"), (1, "b"), (2, "c"), (3, "d"), (3, "e")],
            "a INT, b STRING")

    conf = copy_and_update(delta_delete_enabled_conf,
                           {"spark.databricks.delta.dmlMetricsFromMetadata.enabled": "true"})
    delete_sql = "DELETE FROM delta.`{path}` WHERE a = 3"
    # Partition predicate deletes can also be metadata-only, so do not require a
    # captured RapidsDeltaWrite plan for this row-count regression check.
    assert_delta_sql_delete_collect(
        spark_tmp_path, use_cdf=False, dest_table_func=generate_dest_data, delete_sql=delete_sql,
        enable_deletion_vectors=False, partition_columns=["a"], conf=conf, expect_write=False,
        expected_num_affected_rows=2, assert_gpu_delete_command=True)

# DELETE history metrics that vary between CPU and GPU runs (timing, file sizes).
_volatile_delete_metric_markers = ("TimeMs", "Bytes")


def latest_delete_operation_metrics(spark, path):
    """Non-volatile operationMetrics of the latest DELETE in the table history, or None if the
    table has no DELETE commit."""
    history = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
        .where("operation = 'DELETE'").orderBy("version", ascending=False).first()
    if history is None:
        return None
    return {name: value for name, value in history["operationMetrics"].items()
            if not any(marker in name for marker in _volatile_delete_metric_markers)}


def row_count_metrics(operation_metrics):
    """The numCopiedRows/numDeletedRows entries (those present) as ints."""
    return {name: int(operation_metrics[name])
            for name in ("numCopiedRows", "numDeletedRows") if name in operation_metrics}


def run_delete_on_cpu_and_gpu(spark_tmp_path, generate_dest_data, delete_sql, conf,
                              enable_deletion_vectors=False, partition_columns=None,
                              expected_command="GpuDeleteCommand"):
    """
    Runs the same DELETE on identical CPU and GPU tables, asserting the GPU command ran and
    that the results, remaining data and the full set of reported history metrics (ignoring
    timing and size metrics) match. Returns (num_affected_rows, cpu_metrics, gpu_metrics).
    """
    data_path = spark_tmp_path + "/DELTA_DATA"
    with_cpu_session(lambda spark: setup_delta_dest_tables(
        spark, data_path, generate_dest_data, use_cdf=False,
        enable_deletion_vectors=enable_deletion_vectors,
        partition_columns=partition_columns))
    cpu_path = data_path + "/CPU"
    gpu_path = data_path + "/GPU"
    cpu_result = with_cpu_session(
        lambda spark: spark.sql(delete_sql.format(path=cpu_path)).collect(), conf=conf)
    gpu_result = assert_rapids_delta_write(
        lambda spark: spark.sql(delete_sql.format(path=gpu_path)).collect(),
        conf=conf, required_gpu_classes=[], expected_command=expected_command)
    assert_equal(cpu_result, gpu_result)

    def read_table_and_metrics(path):
        return with_cpu_session(lambda spark: (
            spark.read.format("delta").load(path).sort("id").collect(),
            latest_delete_operation_metrics(spark, path)), conf=conf)

    cpu_data, cpu_metrics = read_table_and_metrics(cpu_path)
    gpu_data, gpu_metrics = read_table_and_metrics(gpu_path)
    assert_equal(cpu_data, gpu_data)
    # Partitioned tables have no guaranteed task layout, so their commits can legitimately differ.
    if not partition_columns:
        with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))
    if cpu_metrics is None:
        assert gpu_metrics is None
    else:
        assert gpu_metrics is not None
        assert cpu_metrics == gpu_metrics, \
            f"Reported DELETE metrics differ: CPU {cpu_metrics} GPU {gpu_metrics}"
    return gpu_result[0][0], cpu_metrics, gpu_metrics


def two_part_int_data(spark):
    # One file per partition, so the rows a DELETE rewrites don't depend on data layout.
    return spark.createDataFrame([(i, i % 2) for i in range(10)], "id INT, part INT").coalesce(1)


@allow_non_gpu("ExecutedCommandExec", "EmptyRelationExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="Delta 4.3 DELETE zero-metric history regression coverage")
@pytest.mark.parametrize("predicate, metrics_from_metadata, expected_metrics, expected_num_rows", [
    # No commit is made when nothing matches, so there is no history entry; the row count is 0.
    ("id = 999", True, None, 0),
    ("id = 999", False, None, 0),
    # Stats can't prune any file here, so the data is scanned and still nothing matches.
    ("id % 100 = 99", True, None, 0),
    ("part = 1", True, {"numCopiedRows": 0, "numDeletedRows": 5}, 5),
    # Without row-level metadata metrics a partition-only DELETE records no row-count history
    # metrics and reports -1 rows, as on CPU.
    ("part = 1", False, {}, -1),
], ids=["no_match", "no_match_no_row_metrics", "no_match_scanned", "metadata_only",
        "metadata_only_no_row_metrics"])
def test_delta_delete_43_reports_zero_row_count_metrics(
        spark_tmp_path, predicate, metrics_from_metadata, expected_metrics, expected_num_rows):
    conf = copy_and_update(delta_delete_enabled_conf, {
        "spark.databricks.delta.dmlMetricsFromMetadata.enabled": str(metrics_from_metadata).lower()})
    num_rows, _, gpu_metrics = run_delete_on_cpu_and_gpu(
        spark_tmp_path, two_part_int_data, "DELETE FROM delta.`{path}` WHERE " + predicate,
        conf, partition_columns=["part"])
    assert num_rows == expected_num_rows
    assert (None if gpu_metrics is None else row_count_metrics(gpu_metrics)) == expected_metrics


@allow_non_gpu("ExecutedCommandExec", "EmptyRelationExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="Delta 4.3 DELETE zero-metric history regression coverage")
@pytest.mark.parametrize("predicate, expected_deleted, expected_copied", [
    ("id = 3", 1, 9),
    # Every row of every touched file is deleted, so nothing is copied.
    ("id < 100", 10, 0),
    # Nothing matches: no commit, hence no history entry.
    ("id = 999", None, None),
    # Stats can't prune any file here, so the data is scanned and still nothing matches.
    ("id % 100 = 99", None, None),
], ids=["some_rows", "all_rows", "no_match", "no_match_scanned"])
def test_delta_delete_43_rewrite_row_count_metrics(
        spark_tmp_path, predicate, expected_deleted, expected_copied):
    # The history metrics come from the command's SQL metrics, so they don't depend on
    # metrics.alwaysReportSomeZeroMetrics (which only shapes the delta.dml.delete.stats event,
    # covered by test_delta_delete_43_stats_event_honors_always_report_zero_metrics).
    num_rows, _, gpu_metrics = run_delete_on_cpu_and_gpu(
        spark_tmp_path, two_part_int_data, "DELETE FROM delta.`{path}` WHERE " + predicate,
        delta_delete_enabled_conf)
    assert num_rows == (expected_deleted or 0)
    if expected_deleted is None:
        assert gpu_metrics is None
    else:
        # The rewrite path always knows both counts.
        assert row_count_metrics(gpu_metrics) == {
            "numCopiedRows": expected_copied, "numDeletedRows": expected_deleted}


@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="Delta 4.3 DELETE zero-metric runtime shim coverage")
@pytest.mark.parametrize("always_report, expected", [
    (False, None),
    (True, 0),
], ids=idfn)
def test_delta_delete_43_zero_metric_runtime_shim(always_report, expected):
    conf = copy_and_update(delta_delete_enabled_conf, {
        "spark.databricks.delta.metrics.alwaysReportSomeZeroMetrics":
            str(always_report).lower()
    })

    def assert_zero_metric_conversion(spark):
        runtime_shim = spark_jvm().org.apache.spark.sql.delta.rapids.delta43x \
            .Delta43xRuntimeShim()
        empty = spark_jvm().scala.Option.empty()
        reported = runtime_shim.reportSomeZeroMetrics(spark._jsparkSession, empty, empty)
        copied = reported._1()
        deleted = reported._2()
        if expected is None:
            assert copied.isEmpty()
            assert deleted.isEmpty()
        else:
            assert copied.get() == expected
            assert deleted.get() == expected

    with_cpu_session(assert_zero_metric_conversion, conf=conf)


@allow_non_gpu("ExecutedCommandExec", "EmptyRelationExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="Delta 4.3 DELETE zero-metric history regression coverage")
@pytest.mark.parametrize("partition_columns", [None, ["part"]], ids=["unpartitioned", "partitioned"])
@pytest.mark.parametrize("predicate, expected_deleted", [
    ("id = 3", 1),
    # Nothing matches: no commit, hence no history entry.
    ("id = 999", None),
    ("id % 100 = 99", None),
], ids=["match", "no_match", "no_match_scanned"])
def test_delta_delete_43_deletion_vector_row_count_metrics(
        spark_tmp_path, partition_columns, predicate, expected_deleted):
    # A DV DELETE never copies rows, so numCopiedRows is 0 in the history.
    conf = copy_and_update(delta_delete_enabled_conf, {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true"})
    num_rows, _, gpu_metrics = run_delete_on_cpu_and_gpu(
        spark_tmp_path, two_part_int_data, "DELETE FROM delta.`{path}` WHERE " + predicate, conf,
        enable_deletion_vectors=True, partition_columns=partition_columns)
    assert num_rows == (expected_deleted or 0)
    if expected_deleted is None:
        assert gpu_metrics is None
    else:
        assert row_count_metrics(gpu_metrics) == {
            "numCopiedRows": 0, "numDeletedRows": expected_deleted}


@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_lake_row_tracking(),
                    reason="Row tracking needs Delta Lake 3.3 or Databricks 17.3")
def test_delta_delete_preserves_row_tracking(spark_tmp_path):
    conf = copy_and_update(delta_delete_enabled_conf, delta_row_tracking_dml_conf)
    assert_delta_row_tracking_dml(
        spark_tmp_path, "DELETE FROM delta.`{path}` WHERE a IN (2, 3)", conf)


def _tracked_persistent_dv_delete_conf():
    return copy_and_update(delta_delete_enabled_conf, delta_row_tracking_dml_conf, {
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
        "spark.databricks.delta.dmlMetricsFromMetadata.enabled": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true"})


def _setup_tracked_persistent_dv_delete_table(
        spark, path, column_mapping, partitioned=False, row_tracking=True):
    partition_column = ", p INT" if partitioned else ""
    partitioning = "PARTITIONED BY (p)" if partitioned else ""
    spark.sql(
        f"CREATE TABLE delta.`{path}` (id BIGINT{partition_column}) USING DELTA {partitioning} "
        f"TBLPROPERTIES ('delta.enableRowTracking'='{str(row_tracking).lower()}', "
        "'delta.enableDeletionVectors'='true', "
        f"'delta.columnMapping.mode'='{column_mapping}')")
    data = spark.range(5, numPartitions=1)
    if partitioned:
        data = data.selectExpr("id", "CAST(id % 2 AS INT) AS p")
    data.write.format("delta").mode("append").save(path)


def _tracked_delete_rows(spark, table):
    return spark.sql(
        f"SELECT id, _metadata.row_id, _metadata.row_commit_version FROM {table} "
        "ORDER BY id").collect()


def _tracked_delete_latest_version(spark, table):
    return spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first().version


@allow_non_gpu("ColumnarToRowExec", "ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
@pytest.mark.parametrize("column_mapping", ["none", "name"])
@pytest.mark.parametrize("delete_case",
                         ["row", "existing_dv", "mixed_predicate", "enable_row_tracking"])
def test_delta_delete_persistent_dv_row_tracking_fallback(
        spark_tmp_path, column_mapping, delete_case):
    conf = _tracked_persistent_dv_delete_conf()
    path = spark_tmp_path + "/tracked"
    table = f"delta.`{path}`"
    partitioned = delete_case == "mixed_predicate"
    predicate = "p = 1 AND id = 1" if partitioned else "id = 1"

    def setup(spark):
        enable_after_insert = delete_case == "enable_row_tracking"
        _setup_tracked_persistent_dv_delete_table(
            spark, path, column_mapping, partitioned=partitioned,
            row_tracking=not enable_after_insert)
        if enable_after_insert:
            spark.sql(f"ALTER TABLE {table} SET TBLPROPERTIES ('delta.enableRowTracking'='true')")
        if delete_case == "existing_dv":
            assert_equal(spark.sql(f"DELETE FROM {table} WHERE id = 0").collect(), [Row(1)])
            version = _tracked_delete_latest_version(spark, table)
            logs = read_delta_logs(spark, f"{path}/_delta_log/{version:020d}.json")
            assert any(action.get("add", {}).get("deletionVector")
                       for actions in logs.values() for action in actions)
        return _tracked_delete_rows(spark, table), _tracked_delete_latest_version(spark, table)

    before, version = with_cpu_session(setup, conf=conf)
    plans = []
    affected = assert_rapids_delta_write(
        lambda spark: spark.sql(f"DELETE FROM {table} WHERE {predicate}").collect(),
        conf=conf, required_gpu_classes=[], captured_plans_out=plans, require_non_empty=True)
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    assert any(callback.didFallBack(plan, "ExecutedCommandExec") for plan in plans)
    assert not any(callback.contains(plan, "GpuDeleteCommand") for plan in plans)
    assert_equal(affected, [Row(1)])

    def check_commit(spark):
        assert_equal(_tracked_delete_rows(spark, table), [row for row in before if row.id != 1])
        assert _tracked_delete_latest_version(spark, table) == version + 1
        logs = read_delta_logs(spark, f"{path}/_delta_log/{version + 1:020d}.json")
        cardinalities = [action["add"]["deletionVector"]["cardinality"]
                         for actions in logs.values() for action in actions
                         if action.get("add", {}).get("deletionVector")]
        assert cardinalities == ([2] if delete_case == "existing_dv" else [1])

    with_cpu_session(check_commit, conf=conf)


@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
@pytest.mark.parametrize("column_mapping", ["none", "name"])
def test_delta_delete_persistent_dv_row_tracking_disabled(spark_tmp_path, column_mapping):
    conf = copy_and_update(_tracked_persistent_dv_delete_conf(), {
        "spark.databricks.delta.delete.deletionVectors.persistent": "false"})
    # Name mapping generates a random directory for each newly written file.
    _assert_tracked_delete_log_parity(
        spark_tmp_path, column_mapping, conf, " WHERE id = 1", [1],
        ignore_random_add_file_prefix=column_mapping == "name")


@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
@pytest.mark.parametrize("column_mapping", ["none", "name"])
@pytest.mark.parametrize("partition_column", ["p", "P", None],
                         ids=["partition", "partition_case_insensitive", "whole_table"])
def test_delta_delete_persistent_dv_row_tracking_metadata_only(
        spark_tmp_path, column_mapping, partition_column):
    conf = copy_and_update(_tracked_persistent_dv_delete_conf(), {
        "spark.sql.caseSensitive": "false"})
    predicate = f" WHERE {partition_column} = 0" if partition_column else ""
    deleted_ids = [0, 2, 4] if partition_column else [0, 1, 2, 3, 4]
    _assert_tracked_delete_log_parity(
        spark_tmp_path, column_mapping, conf, predicate, deleted_ids,
        partitioned=partition_column is not None)


def _assert_tracked_delete_log_parity(
        spark_tmp_path, column_mapping, conf, predicate, deleted_ids, partitioned=False,
        ignore_random_add_file_prefix=False):
    data_path = spark_tmp_path + "/tracked"

    def delete(spark, table):
        return spark.sql(f"DELETE FROM {table}{predicate}").collect()

    def setup(spark):
        cpu_path = f"{data_path}/CPU"
        _setup_tracked_persistent_dv_delete_table(spark, cpu_path, column_mapping, partitioned)
        # Both commits must remove files from the same snapshot, including physical column names.
        sc = spark.sparkContext
        hadoop_fs = sc._jvm.org.apache.hadoop.fs
        config = sc._jsc.hadoopConfiguration()
        source = hadoop_fs.Path(cpu_path)
        dest = hadoop_fs.Path(f"{data_path}/GPU")
        fs = source.getFileSystem(config)
        assert hadoop_fs.FileUtil.copy(fs, source, fs, dest, False, config)
        table = f"delta.`{cpu_path}`"
        return _tracked_delete_rows(spark, table), _tracked_delete_latest_version(spark, table)

    before, version = with_cpu_session(setup, conf=conf)
    for mode in ("CPU", "GPU"):
        table = f"delta.`{data_path}/{mode}`"
        if mode == "CPU":
            affected = with_cpu_session(lambda spark: delete(spark, table), conf=conf)
        else:
            affected = assert_rapids_delta_write(
                lambda spark: delete(spark, table), conf=conf, required_gpu_classes=[],
                expected_command="GpuDeleteCommand")
        assert_equal(affected, [Row(len(deleted_ids))])
        after, new_version = with_cpu_session(
            lambda spark: (_tracked_delete_rows(spark, table),
                           _tracked_delete_latest_version(spark, table)), conf=conf)
        assert_equal(after, [row for row in before if row.id not in deleted_ids])
        assert new_version == version + 1

    with_cpu_session(
        lambda spark: assert_gpu_and_cpu_latest_delta_log_equivalent(
            spark, data_path, ignore_random_add_file_prefix=ignore_random_add_file_prefix),
        conf=conf)


@allow_non_gpu("ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@inject_oom
@pytest.mark.parametrize("use_chunked_reader", [True, False], ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors() or is_before_spark_353(),
    reason="Deletion vectors new in Delta Lake 2.4 / Apache Spark 3.4")
def test_delta_delete_twice_with_dv(spark_tmp_path, use_chunked_reader):
    """Regression test for https://github.com/NVIDIA/spark-rapids/issues/14442.
    The second DELETE on a DV-enabled table accesses _metadata.file_path and _metadata.row_index
    as nested fields. The plugin must not prune _metadata when its nested fields are still
    referenced."""
    data_path = spark_tmp_path + "/DELTA_DATA"
    def generate_dest_data(spark):
        return two_col_df(spark,
                          IntegerGen(special_cases=[100]),
                          IntegerGen(special_cases=[200]))
    conf = copy_and_update(delta_delete_enabled_conf,
        {"spark.databricks.delta.delete.deletionVectors.persistent": "true",
         "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
         "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
         "spark.rapids.sql.reader.chunked": str(use_chunked_reader).lower()})
    # Setup identical tables for CPU and GPU
    with_cpu_session(lambda spark: setup_delta_dest_tables(spark, data_path,
        generate_dest_data, use_cdf=False, enable_deletion_vectors=True))
    cpu_path = data_path + "/CPU"
    gpu_path = data_path + "/GPU"
    # First delete creates a deletion vector
    first_delete_sql = "DELETE FROM delta.`{path}` WHERE a = 100"
    with_cpu_session(
        lambda spark: spark.sql(first_delete_sql.format(path=cpu_path)).collect(), conf=conf)
    assert_rapids_delta_write(
        lambda spark: spark.sql(first_delete_sql.format(path=gpu_path)).collect(),
        conf=conf, expected_command="GpuDeleteCommand")

    def assert_has_dv(spark, path):
        dv_count = spark.read.json(path + "/_delta_log/*.json") \
            .where("add.deletionVector IS NOT NULL").count()
        assert dv_count > 0, "Expected the first DELETE to create a deletion vector"

    with_cpu_session(lambda spark: assert_has_dv(spark, cpu_path), conf=conf)
    with_cpu_session(lambda spark: assert_has_dv(spark, gpu_path), conf=conf)
    # Second delete reads the table with existing DV, triggering _metadata nested field access
    second_delete_sql = "DELETE FROM delta.`{path}` WHERE b = 200"
    with_cpu_session(lambda spark: spark.sql(second_delete_sql.format(path=cpu_path)).collect(), conf=conf)
    assert_rapids_delta_write(
        lambda spark: spark.sql(second_delete_sql.format(path=gpu_path)).collect(),
        conf=conf, expected_command="GpuDeleteCommand")
    # Verify the final table state matches between CPU and GPU
    cpu_result = with_cpu_session(lambda spark:
        spark.sql("SELECT * FROM delta.`{}`".format(cpu_path)).sort("a", "b").collect(), conf=conf)
    gpu_result = with_cpu_session(lambda spark:
        spark.sql("SELECT * FROM delta.`{}`".format(gpu_path)).sort("a", "b").collect(), conf=conf)
    assert_equal(cpu_result, gpu_result)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [None, ["a"]], ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@datagen_overrides(seed=0, permanent=True, reason='https://github.com/NVIDIA/spark-rapids/issues/9884')
@pytest.mark.parametrize("enable_deletion_vectors", dml_deletion_vector_values, ids=idfn)
def test_delta_delete_dataframe_api(spark_tmp_path, use_cdf, partition_columns, enable_deletion_vectors):
    from delta.tables import DeltaTable
    data_path = spark_tmp_path + "/DELTA_DATA"
    # Databricks changes the number of files being written, so we cannot compare logs unless there's only one slice
    num_slices_to_test = 1 if is_databricks_runtime() else 10
    def generate_dest_data(spark):
        return three_col_df(spark,
                            SetValuesGen(IntegerType(), range(5)),
                            SetValuesGen(StringType(), "abcdefg"),
                            string_gen, num_slices=num_slices_to_test)
    with_cpu_session(lambda spark: setup_delta_dest_tables(spark, data_path, generate_dest_data, use_cdf, enable_deletion_vectors, partition_columns))
    def do_delete(spark, path):
        dest_table = DeltaTable.forPath(spark, path)
        dest_table.delete("b > 'c'")
    read_func = read_delta_path_with_cdf if use_cdf else read_delta_path
    assert_gpu_and_cpu_writes_are_equal_collect(do_delete, read_func, data_path,
                                                conf=delta_delete_enabled_conf)
    with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu("ExecutedCommandExec,ColumnarToRowExec,DataWritingCommandExec", delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@inject_oom
@allow_non_gpu_delta_write_if(True, reason="the command runs on the CPU by design; its jobs are planned by the plugin")
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="GPU IncrementMetric coverage for Databricks 17.3+")
def test_delta_delete_cpu_command_increment_metric_db173(spark_tmp_path):
    # The Databricks DELETE command counts the rows it touches and copies with IncrementMetric
    # inside the jobs it runs, and the plugin plans those jobs whenever the command itself stays
    # on the CPU (disabled by conf here, the way any vetoed delete runs). The DESCRIBE HISTORY
    # row counts come from those metrics, so they must match the CPU run.
    conf = copy_and_update(delta_delete_enabled_conf,
                           {"spark.rapids.sql.command.DeleteCommand": "false",
                            "spark.rapids.sql.command.DeleteCommandEdge": "false"})
    delete_sql = "DELETE FROM delta.`{path}` WHERE a IN (2, 3)"

    def dest_table_func(spark):
        # a = 0..7 in one file: 2 and 3 are deleted, the other 6 rows are copied
        return spark.createDataFrame([(i, i * 10) for i in range(8)], "a INT, b INT").coalesce(1)

    def row_count_metrics(spark, path):
        row = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
            .where("operation = 'DELETE'").orderBy("version", ascending=False).first()
        return {k: int(v) for k, v in row["operationMetrics"].items() if "Rows" in k}

    def checker(data_path, do_delete):
        cpu_path = data_path + "/CPU"
        gpu_path = data_path + "/GPU"
        results = {}
        def write_func(spark, path):
            results[path] = do_delete(spark, path).collect()
        # The standard helper runs the delete on the CPU and on the GPU and compares the tables;
        # the plans are captured across both runs and the GPU expression is looked for below.
        callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
        callback.startCapture()
        try:
            assert_gpu_and_cpu_writes_are_equal_collect(write_func, read_delta_path, data_path, conf=conf)
            captured_plans = callback.getResultsWithTimeout(10000)
        finally:
            callback.endCapture()
        assert_equal(results[cpu_path], results[gpu_path])
        cpu_metrics = with_cpu_session(lambda spark: row_count_metrics(spark, cpu_path))
        gpu_metrics = with_cpu_session(lambda spark: row_count_metrics(spark, gpu_path))
        assert cpu_metrics == gpu_metrics, f"CPU {cpu_metrics} vs GPU {gpu_metrics}"
        expected = {"numDeletedRows": 2, "numCopiedRows": 6}
        assert {k: gpu_metrics.get(k) for k in expected} == expected, gpu_metrics
        plan_strings = [plan.toString() for plan in captured_plans]
        assert any("gpu_increment_metric" in s for s in plan_strings), \
            "no GPU IncrementMetric in the captured DELETE plans:\n" + "\n".join(plan_strings)

    delta_sql_delete_test(spark_tmp_path, use_cdf=False, dest_table_func=dest_table_func,
                          delete_sql=delete_sql, check_func=checker, enable_deletion_vectors=False)


@allow_non_gpu("ColumnarToRowExec", "ArrowEvalPythonExec", "PythonUDF", "BroadcastHashJoinExec",
               "BroadcastExchangeExec", "SortMergeJoinExec", "AggregateExec",
               "HashAggregateExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
@pytest.mark.parametrize("condition_kind", ["python_udf", "in_subquery"])
def test_delta_delete_deletion_vector_multi_file_file_name_conditions(
        spark_tmp_path, condition_kind):
    """Conditions that cannot be pushed into the scan must still tag rows with their own file.

    A Python UDF may merge batches from several files and an IN subquery may plan as a shuffled
    join, so input_file_name() must be attached before such a condition is evaluated.
    """
    conf = copy_and_update(
        delta_delete_enabled_conf,
        {"spark.databricks.delta.delete.deletionVectors.persistent": "true",
         "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
         "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
         "spark.sql.execution.arrow.pyspark.enabled": "true",
         "spark.sql.autoBroadcastJoinThreshold": "-1",
         "spark.databricks.delta.autoCompact.enabled": "false",
         "spark.databricks.delta.delete.enableForceBackgroundAutoCompact": "false"})

    def dest_table(spark):
        import pandas as pd
        from pyspark.sql.functions import pandas_udf

        @pandas_udf("boolean")
        def divisible_by_seven(values: pd.Series) -> pd.Series:
            return values % 7 == 0

        spark.udf.register("divisible_by_seven", divisible_by_seven)
        return spark.range(200).selectExpr("id", "CAST(id AS STRING) AS payload") \
            .repartition(4)

    if condition_kind == "python_udf":
        condition = "divisible_by_seven(id)"
    else:
        condition = "id IN (SELECT id FROM range(200) WHERE id % 7 = 0)"
    assert_delta_sql_delete_collect(
        spark_tmp_path,
        use_cdf=False,
        dest_table_func=dest_table,
        delete_sql="DELETE FROM delta.`{path}` WHERE " + condition,
        enable_deletion_vectors=True,
        conf=conf,
        expected_num_affected_rows=29,
        assert_gpu_delete_command=True)


def delete_stats_events(spark_jvm_, func):
    """
    Runs `func` while collecting Delta's usage events and returns (func result, the payloads of
    the delta.dml.delete.stats events as dicts). Mirrors Log4jUsageLogger.track from Delta,
    which is not callable with a Python function.
    """
    logger = getattr(getattr(spark_jvm_.com.databricks.spark.util, "Log4jUsageLogger$"), "MODULE$")
    getattr(logger, "usageTracker_$eq")(spark_jvm_.scala.collection.mutable.ArrayBuffer())
    try:
        result = func()
        records = [logger.usageTracker().apply(i)
                   for i in range(logger.usageTracker().size())]
    finally:
        getattr(logger, "usageTracker_$eq")(None)
    return result, [json.loads(r.blob()) for r in records
                    if "delta.dml.delete.stats" in r.toString()]


_volatile_event_fields = ("condition", "TimeMs", "Bytes")


def stable_event_fields(event):
    """The event without its table path (in the condition), timing and size fields."""
    return {name: value for name, value in event.items()
            if not any(marker in name for marker in _volatile_event_fields)}


@allow_non_gpu("ExecutedCommandExec", "EmptyRelationExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="Delta 4.3 DELETE zero-metric stats event coverage")
@pytest.mark.parametrize("always_report", [False, True], ids=["flag_off", "flag_on"])
@pytest.mark.parametrize("predicate, partition_columns, deletion_vectors, metrics_from_metadata,"
                         " no_match", [
    ("id = 999", None, False, True, True),
    # Stats can't prune any file here, so the data is scanned and still nothing matches.
    ("id % 100 = 99", None, False, True, True),
    ("part = 1", ["part"], False, True, False),
    ("part = 1", ["part"], False, False, False),
    ("id = 3", None, True, True, False),
    ("id = 999", None, True, True, True),
], ids=["no_match", "no_match_scanned", "metadata_only", "metadata_only_no_row_metrics",
        "dv_match", "dv_no_match"])
def test_delta_delete_43_stats_event_honors_always_report_zero_metrics(
        spark_tmp_path, always_report, predicate, partition_columns, deletion_vectors,
        metrics_from_metadata, no_match):
    """The GPU delta.dml.delete.stats event matches the CPU one, so GpuDeleteCommand applies
    metrics.alwaysReportSomeZeroMetrics the way Delta's DeleteCommand does. Whether the DV and
    metadata-only paths report their row counts as None or Some(0) depends on that flag."""
    data_path = spark_tmp_path + "/DELTA_DATA"
    with_cpu_session(lambda spark: setup_delta_dest_tables(
        spark, data_path, two_part_int_data, use_cdf=False,
        enable_deletion_vectors=deletion_vectors, partition_columns=partition_columns))
    conf = copy_and_update(delta_delete_enabled_conf, {
        "spark.databricks.delta.metrics.alwaysReportSomeZeroMetrics": str(always_report).lower(),
        "spark.databricks.delta.dmlMetricsFromMetadata.enabled": str(metrics_from_metadata).lower(),
        "spark.databricks.delta.delete.deletionVectors.persistent": str(deletion_vectors).lower()})
    jvm = spark_jvm()

    def delete_and_capture_event(table):
        delete_sql = "DELETE FROM delta.`{}/{}` WHERE {}".format(data_path, table, predicate)
        return lambda spark: delete_stats_events(jvm, lambda: spark.sql(delete_sql).collect())

    _, cpu_events = with_cpu_session(delete_and_capture_event("CPU"), conf=conf)
    _, gpu_events = assert_rapids_delta_write(
        delete_and_capture_event("GPU"), conf=conf, required_gpu_classes=[],
        expected_command="GpuDeleteCommand")
    assert len(cpu_events) == 1, f"Expected one CPU delta.dml.delete.stats event: {cpu_events}"
    assert len(gpu_events) == 1, f"Expected one GPU delta.dml.delete.stats event: {gpu_events}"
    assert stable_event_fields(gpu_events[0]) == stable_event_fields(cpu_events[0])
    if no_match:
        # Pinned explicitly so a change of both CPU and GPU behavior can't go unnoticed.
        expected = 0 if always_report else None
        assert gpu_events[0].get("numDeletedRows") == expected
        assert gpu_events[0].get("numCopiedRows") == expected


# DELETE finds the files to rewrite, or the rows its deletion vectors mark, by reading
# input_file_name() with every matching target row. The GPU returns that column as a DICTIONARY32
# instead of a STRING that repeats the path on every row.
# https://github.com/NVIDIA/cudf-spark/issues/13918
@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_oss_delta_lake_33(),
                    reason="The input_file_name() encoding of DML plans is checked on OSS Delta 3.3")
@pytest.mark.parametrize("enable_deletion_vectors", dml_deletion_vector_values, ids=idfn)
def test_delta_delete_input_file_name_dictionary(spark_tmp_path, enable_deletion_vectors):
    captured_plans = []
    conf = copy_and_update(
        delta_delete_enabled_conf,
        {"spark.databricks.delta.delete.deletionVectors.persistent":
             str(enable_deletion_vectors).lower()})
    assert_delta_sql_delete_collect(
        spark_tmp_path,
        use_cdf=False,
        dest_table_func=lambda spark: unary_op_df(spark, int_gen),
        delete_sql="DELETE FROM delta.`{path}` WHERE a > 0",
        enable_deletion_vectors=enable_deletion_vectors,
        conf=conf,
        assert_gpu_delete_command=True,
        captured_gpu_plans=captured_plans)
    encodings = input_file_name_encodings(captured_plans)
    assert encodings and all(encodings), encodings
