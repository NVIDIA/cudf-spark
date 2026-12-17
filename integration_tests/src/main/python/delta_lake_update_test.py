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

import pytest
from pyspark.sql import Row

from asserts import assert_gpu_and_cpu_writes_are_equal_collect, assert_gpu_fallback_write, \
    assert_equal, assert_spark_exception
from data_gen import *
from delta_lake_utils import *
from marks import *
from spark_session import is_before_spark_320, is_databricks_runtime, \
    supports_delta_lake_deletion_vectors, with_cpu_session, with_gpu_session, is_before_spark_353, \
    is_databricks173_or_later, supports_delta_lake_row_tracking

delta_update_enabled_conf = copy_and_update(delta_writes_enabled_conf,
                                            {"spark.rapids.sql.command.UpdateCommand": "true",
                                             "spark.rapids.sql.command.UpdateCommandEdge": "true",
                                             # Background compaction adds commits to one side only.
                                             "spark.databricks.delta.autoCompact.enabled": "false",
                                             "spark.databricks.delta.properties.defaults.autoOptimize.autoCompact": "false",
                                             "spark.databricks.delta.update.enableForceBackgroundAutoCompact": "false"})


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="UPDATE record-count validation was added in OSS Delta 4.3")
def test_delta_update_num_records_validation(spark_tmp_path):
    conf = copy_and_update(delta_update_enabled_conf, {
        "spark.databricks.delta.numRecordsValidation.enabled": "true",
        "spark.databricks.delta.update.deletionVectors.persistent": "true"
    })

    def setup_tables(spark):
        for suffix in ("CPU", "GPU"):
            target_path = f"{spark_tmp_path}/{suffix}"
            setup_delta_dest_table(
                spark, target_path,
                lambda spark: spark.createDataFrame(
                    [(1, "old"), (2, "keep")], "id INT, value STRING").coalesce(1),
                use_cdf=False, enable_deletion_vectors=True)
            set_delta_num_records(spark, target_path, 0, log_version=1)

    with_cpu_session(setup_tables, conf=conf)

    def do_update(spark):
        gpu_enabled = str(spark.conf.get("spark.rapids.sql.enabled", "false")).lower() == "true"
        target_path = spark_tmp_path + ("/GPU" if gpu_enabled else "/CPU")
        return spark.sql(
            f"UPDATE delta.`{target_path}` SET value = 'new'").collect()

    assert_spark_exception(
        lambda: with_cpu_session(do_update, conf=conf), "DELTA_NUM_RECORDS_MISMATCH")
    assert_spark_exception(
        lambda: with_gpu_session(do_update, conf=conf), "DELTA_NUM_RECORDS_MISMATCH")


def delta_sql_update_test(spark_tmp_path, use_cdf, dest_table_func, update_sql,
                          check_func, partition_columns=None, enable_deletion_vectors=False):
    data_path = spark_tmp_path + "/DELTA_DATA"
    def setup_tables(spark):
        setup_delta_dest_tables(spark, data_path, dest_table_func, use_cdf, enable_deletion_vectors, partition_columns)
    def do_update(spark, path):
        return spark.sql(update_sql.format(path=path))
    with_cpu_session(setup_tables)
    check_func(data_path, do_update)

def assert_delta_sql_update_collect(spark_tmp_path, use_cdf, enable_deletion_vectors, dest_table_func,
                                    update_sql,
                                    partition_columns=None,
                                    conf=delta_update_enabled_conf,
                                    captured_gpu_plans=None):
    def read_data(spark, path):
        read_func = read_delta_path_with_cdf if use_cdf else read_delta_path
        df = read_func(spark, path)
        return df.sort(df.columns)
    def checker(data_path, do_update):
        cpu_path = data_path + "/CPU"
        gpu_path = data_path + "/GPU"
        # compare resulting dataframe from the update operation (some older Spark versions return empty here)
        cpu_result = with_cpu_session(lambda spark: do_update(spark, cpu_path).collect(), conf=conf)
        gpu_result = assert_rapids_delta_write(lambda spark: do_update(spark, gpu_path).collect(), conf=conf,
                                               expected_command="GpuUpdateCommand",
                                               captured_plans_out=captured_gpu_plans)
        assert_equal(cpu_result, gpu_result)
        # compare table data results, read both via CPU to make sure GPU write can be read by CPU
        cpu_result = with_cpu_session(lambda spark: read_data(spark, cpu_path).collect(), conf=conf)
        gpu_result = with_cpu_session(lambda spark: read_data(spark, gpu_path).collect(), conf=conf)
        assert_equal(cpu_result, gpu_result)
        # Databricks not guaranteed to write the same number of files due to optimized write when
        # using partitions. Using partition columns involves sorting, and there's no guarantees on
        # the task partitioning due to random sampling.
        if not is_databricks_runtime() and not partition_columns:
            with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))
    delta_sql_update_test(spark_tmp_path, use_cdf, dest_table_func, update_sql, checker,
                          partition_columns, enable_deletion_vectors)

@allow_non_gpu('ColumnarToRowExec', *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(), reason="Deletion vectors aren't supported")
@pytest.mark.skipif((not is_databricks_runtime()) and is_before_spark_353(),
                    reason="Update with deletion vector is only supported after delta.io 3.0.0")
@pytest.mark.parametrize("update_sql", [
    "UPDATE delta.`{path}` SET a = 1 WHERE a = 0",
    "UPDATE delta.`{path}` SET a = 1"
], ids=["predicate", "no_predicate"])
@pytest.mark.parametrize(
    "use_metadata_row_index",
    [True] if is_databricks_runtime() else [True, False],
    ids=idfn)
def test_delta_update_with_deletion_vectors(
        spark_tmp_path, update_sql, use_metadata_row_index):
    conf = copy_and_update(
        delta_update_enabled_conf,
        {"spark.databricks.delta.update.deletionVectors.persistent": "true",
         "spark.databricks.delta.deletionVectors.useMetadataRowIndex":
             str(use_metadata_row_index).lower(),
         "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true"})
    assert_delta_sql_update_collect(
        spark_tmp_path,
        use_cdf=False,
        enable_deletion_vectors=True,
        dest_table_func=lambda spark: unary_op_df(spark, int_gen),
        update_sql=update_sql,
        conf=conf)

@allow_non_gpu("ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(),
                    reason="Deletion vectors are not supported")
@pytest.mark.skipif((not is_databricks_runtime()) and is_before_spark_353(),
                    reason="Update with deletion vector requires delta.io 3.0.0 or later")
def test_delta_update_twice_with_dv(spark_tmp_path):
    data_path = spark_tmp_path + "/DELTA_DATA"

    def generate_dest_data(spark):
        return spark.createDataFrame([(1, 10), (2, 20), (3, 30)], ["a", "b"]).repartition(1)

    conf = copy_and_update(
        delta_update_enabled_conf,
        {"spark.databricks.delta.update.deletionVectors.persistent": "true",
         "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
         "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true"})
    with_cpu_session(lambda spark: setup_delta_dest_tables(
        spark, data_path, generate_dest_data, use_cdf=False, enable_deletion_vectors=True))
    cpu_path = data_path + "/CPU"
    gpu_path = data_path + "/GPU"

    first_update_sql = "UPDATE delta.`{path}` SET b = 11 WHERE a = 1"
    with_cpu_session(
        lambda spark: spark.sql(first_update_sql.format(path=cpu_path)).collect(), conf=conf)
    assert_rapids_delta_write(
        lambda spark: spark.sql(first_update_sql.format(path=gpu_path)).collect(),
        conf=conf, expected_command="GpuUpdateCommand")

    def assert_has_dv(spark, path):
        dv_count = spark.read.json(path + "/_delta_log/*.json") \
            .where("add.deletionVector IS NOT NULL").count()
        assert dv_count > 0, "Expected the first UPDATE to create a deletion vector"

    with_cpu_session(lambda spark: assert_has_dv(spark, cpu_path), conf=conf)
    with_cpu_session(lambda spark: assert_has_dv(spark, gpu_path), conf=conf)

    second_update_sql = "UPDATE delta.`{path}` SET b = 21 WHERE a = 2"
    with_cpu_session(
        lambda spark: spark.sql(second_update_sql.format(path=cpu_path)).collect(), conf=conf)
    assert_rapids_delta_write(
        lambda spark: spark.sql(second_update_sql.format(path=gpu_path)).collect(),
        conf=conf, expected_command="GpuUpdateCommand")

    cpu_result = with_cpu_session(
        lambda spark: spark.read.format("delta").load(cpu_path).sort("a", "b").collect(), conf=conf)
    gpu_result = with_cpu_session(
        lambda spark: spark.read.format("delta").load(gpu_path).sort("a", "b").collect(), conf=conf)
    assert_equal(cpu_result, gpu_result)


@allow_non_gpu('ColumnarToRowExec', *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
def test_delta_update_deletion_vector_history_metrics(spark_tmp_path):
    conf = copy_and_update(
        delta_update_enabled_conf,
        {"spark.databricks.delta.update.deletionVectors.persistent": "true",
         "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
         "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
         "spark.databricks.delta.autoCompact.enabled": "false"})
    assert_delta_sql_update_collect(
        spark_tmp_path,
        use_cdf=False,
        enable_deletion_vectors=True,
        dest_table_func=lambda spark: spark.createDataFrame(
            [(1, 10), (2, 20)], "id INT, v INT").coalesce(1),
        update_sql="UPDATE delta.`{path}` SET v = 100 WHERE id = 1",
        conf=conf)

    def history_metrics(spark, path):
        row = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
            .where("operation = 'UPDATE'").orderBy("version", ascending=False).first()
        return {key: int(row["operationMetrics"].get(key, 0))
                for key in ["numRemovedFiles", "numDeletionVectorsAdded"]}

    data_path = spark_tmp_path + "/DELTA_DATA"
    cpu_metrics = with_cpu_session(
        lambda spark: history_metrics(spark, data_path + "/CPU"), conf=conf)
    gpu_metrics = with_cpu_session(
        lambda spark: history_metrics(spark, data_path + "/GPU"), conf=conf)
    assert cpu_metrics == gpu_metrics, f"CPU {cpu_metrics} vs GPU {gpu_metrics}"
    assert gpu_metrics == {"numRemovedFiles": 0, "numDeletionVectorsAdded": 1}


@allow_non_gpu('ColumnarToRowExec', 'ExternalRDDScanExec', *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
def test_delta_update_partitioned_dv_optimize_write_disabled(spark_tmp_path):
    conf = copy_and_update(delta_update_enabled_conf, {
        "spark.databricks.delta.update.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": "true",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false"})
    assert_delta_sql_update_collect(
        spark_tmp_path,
        use_cdf=False,
        enable_deletion_vectors=True,
        dest_table_func=lambda spark: spark.createDataFrame(
            [(i, i * 3, i // 50) for i in range(100)], "id INT, v INT, p INT")
            .coalesce(1),
        update_sql="UPDATE delta.`{path}` SET v = v + 100 WHERE id = 1",
        partition_columns=["p"],
        conf=conf)

    def history_metrics(spark, path):
        row = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
            .where("operation = 'UPDATE'").orderBy("version", ascending=False).first()
        return {key: int(row["operationMetrics"].get(key, 0))
                for key in ["numUpdatedRows", "numCopiedRows", "numDeletionVectorsAdded"]}

    data_path = spark_tmp_path + "/DELTA_DATA"
    cpu_metrics = with_cpu_session(
        lambda spark: history_metrics(spark, data_path + "/CPU"), conf=conf)
    gpu_metrics = with_cpu_session(
        lambda spark: history_metrics(spark, data_path + "/GPU"), conf=conf)
    assert gpu_metrics == cpu_metrics, f"CPU {cpu_metrics} vs GPU {gpu_metrics}"
    assert gpu_metrics == {
        "numUpdatedRows": 1, "numCopiedRows": 0, "numDeletionVectorsAdded": 1}


@allow_non_gpu('ColumnarToRowExec', 'ExternalRDDScanExec', *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
def test_delta_update_persistent_dv_repeated_with_existing_dv(spark_tmp_path):
    conf = copy_and_update(delta_update_enabled_conf, {
        "spark.databricks.delta.update.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.databricks.delta.optimizeWrite.enabled": "false",
        "spark.databricks.delta.autoCompact.enabled": "false"})
    data_path = spark_tmp_path + "/DELTA_DATA"
    with_cpu_session(lambda spark: setup_delta_dest_tables(
        spark, data_path,
        lambda spark: spark.createDataFrame(
            [(i, i * 10, i % 2) for i in range(8)], "id INT, v INT, p INT").coalesce(1),
        use_cdf=False, enable_deletion_vectors=True, partition_columns=["p"]), conf=conf)

    cpu_path = data_path + "/CPU"
    gpu_path = data_path + "/GPU"
    # (predicate, rows updated, DVs added, DVs updated). Rewriting a file's existing DV is reported
    # by DBR 17.3 as both a new DV and an updated DV, on the CPU and the GPU.
    updates = [("id IN (1, 3)", 2, 1, 0), ("id = 5", 1, 1, 1), ("id = 99", 0, 0, 0)]
    for predicate, expected_rows, expected_added, expected_updated in updates:
        def update(spark, path):
            return spark.sql(f"UPDATE delta.`{path}` SET v = v + 1 WHERE {predicate}").collect()

        cpu_result = with_cpu_session(lambda spark: update(spark, cpu_path), conf=conf)
        gpu_result = assert_rapids_delta_write(
            lambda spark: update(spark, gpu_path), conf=conf,
            required_gpu_classes=delta_write if expected_rows else [],
            expected_command="GpuUpdateCommand")
        assert_equal(cpu_result, gpu_result)
        assert_equal(gpu_result, [Row(expected_rows)])
        if expected_rows:
            def dv_metrics(spark, path):
                row = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
                    .where("operation = 'UPDATE'").orderBy("version", ascending=False).first()
                return {key: int(row["operationMetrics"].get(key, 0)) for key in
                        ("numDeletionVectorsAdded", "numDeletionVectorsUpdated")}

            cpu_metrics = with_cpu_session(lambda spark: dv_metrics(spark, cpu_path), conf=conf)
            gpu_metrics = with_cpu_session(lambda spark: dv_metrics(spark, gpu_path), conf=conf)
            assert_equal(cpu_metrics, gpu_metrics)
            assert_equal(gpu_metrics, {
                "numDeletionVectorsAdded": expected_added,
                "numDeletionVectorsUpdated": expected_updated})

    def read_data(spark, path):
        return spark.read.format("delta").load(path).sort("id").collect()

    cpu_data = with_cpu_session(lambda spark: read_data(spark, cpu_path), conf=conf)
    gpu_data = with_cpu_session(lambda spark: read_data(spark, gpu_path), conf=conf)
    assert_equal(cpu_data, gpu_data)


@allow_non_gpu('ColumnarToRowExec', 'ExternalRDDScanExec', *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
def test_delta_update_persistent_dv_cdf_fallback(spark_tmp_path):
    conf = copy_and_update(delta_update_enabled_conf, {
        "spark.databricks.delta.update.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.databricks.delta.optimizeWrite.enabled": "false"})
    assert_delta_sql_update_collect(
        spark_tmp_path,
        use_cdf=True,
        enable_deletion_vectors=True,
        dest_table_func=lambda spark: spark.createDataFrame(
            [(1, 10), (2, 20)], "id INT, v INT").coalesce(1),
        update_sql="UPDATE delta.`{path}` SET v = v + 1 WHERE id = 1",
        conf=conf)


@allow_non_gpu('ColumnarToRowExec', 'ExternalRDDScanExec', *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
def test_delta_update_persistent_dv_broad_match(spark_tmp_path):
    conf = copy_and_update(delta_update_enabled_conf, {
        "spark.databricks.delta.update.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.databricks.delta.optimizeWrite.enabled": "false"})
    assert_delta_sql_update_collect(
        spark_tmp_path,
        use_cdf=False,
        enable_deletion_vectors=True,
        dest_table_func=lambda spark: spark.createDataFrame(
            [(i, i * 10) for i in range(8)], "id INT, v INT").coalesce(1),
        update_sql="UPDATE delta.`{path}` SET v = v + 1 WHERE id < 6",
        conf=conf)


@allow_non_gpu("ColumnarToRowExec", "ArrowEvalPythonExec", "PythonUDF", "BroadcastHashJoinExec",
               "BroadcastExchangeExec", "SortMergeJoinExec", "AggregateExec",
               "HashAggregateExec", "ExternalRDDScanExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
@pytest.mark.parametrize("condition_kind", ["python_udf", "in_subquery"])
def test_delta_update_persistent_dv_multi_file_file_name_conditions(
        spark_tmp_path, condition_kind):
    """Conditions that cannot be pushed into the scan must still tag rows with their own file."""
    conf = copy_and_update(delta_update_enabled_conf, {
        "spark.databricks.delta.update.deletionVectors.persistent": "true",
        "spark.databricks.delta.deletionVectors.useMetadataRowIndex": "true",
        "spark.sql.execution.arrow.pyspark.enabled": "true",
        "spark.sql.autoBroadcastJoinThreshold": "-1",
        "spark.databricks.delta.optimizeWrite.enabled": "false"})

    def dest_table(spark):
        import pandas as pd
        from pyspark.sql.functions import pandas_udf

        @pandas_udf("boolean")
        def divisible_by_seven(values: pd.Series) -> pd.Series:
            return values % 7 == 0

        spark.udf.register("divisible_by_seven", divisible_by_seven)
        return spark.range(200).selectExpr("id", "id * 10 AS v").repartition(4)

    if condition_kind == "python_udf":
        condition = "divisible_by_seven(id)"
    else:
        condition = "id IN (SELECT id FROM range(200) WHERE id % 7 = 0)"
    assert_delta_sql_update_collect(
        spark_tmp_path,
        use_cdf=False,
        enable_deletion_vectors=True,
        dest_table_func=dest_table,
        update_sql="UPDATE delta.`{path}` SET v = v + 1 WHERE " + condition,
        conf=conf)


@allow_non_gpu('ColumnarToRowExec', delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
@pytest.mark.parametrize("partitioned", [False, True], ids=["row", "mixed_predicate"])
def test_delta_update_persistent_dv_row_tracking_fallback(spark_tmp_path, partitioned):
    conf = copy_and_update(delta_update_enabled_conf, delta_row_tracking_dml_conf)
    conf["spark.databricks.delta.update.deletionVectors.persistent"] = "true"
    data_path = spark_tmp_path + "/DELTA_DATA"
    with_cpu_session(lambda spark: setup_delta_row_tracking_dest_tables(
        spark, data_path, row_tracking_dml_test_df, enable_deletion_vectors=True,
        partition_columns=["b"] if partitioned else None), conf=conf)
    predicate = "b IN ('b', 'c', 'd') AND a IN (1, 2, 3)" if partitioned else "a IN (2, 3)"

    def update(spark, path):
        result = spark.sql(f"UPDATE delta.`{path}` SET c = b WHERE {predicate}").collect()
        assert_equal(result, [Row(2)])

    assert_gpu_fallback_write(
        update, read_delta_path, data_path, delta_write_fallback_check, conf)


@allow_non_gpu('ColumnarToRowExec', 'ExternalRDDScanExec', *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="Persistent-DV command acceleration requires DBR 17.3+")
@pytest.mark.parametrize("partitioned", [False, True], ids=["whole_table", "partition"])
def test_delta_update_persistent_dv_row_tracking_without_bitmap(spark_tmp_path, partitioned):
    conf = copy_and_update(delta_update_enabled_conf, delta_row_tracking_dml_conf)
    conf["spark.databricks.delta.update.deletionVectors.persistent"] = "true"
    data_path = spark_tmp_path + "/DELTA_DATA"
    with_cpu_session(lambda spark: setup_delta_row_tracking_dest_tables(
        spark, data_path, row_tracking_dml_test_df, enable_deletion_vectors=True,
        partition_columns=["b"] if partitioned else None), conf=conf)

    cpu_path = data_path + "/CPU"
    gpu_path = data_path + "/GPU"
    update_sql = "UPDATE delta.`{path}` SET c = b"
    if partitioned:
        update_sql += " WHERE b IN ('b', 'c')"
    cpu_result = with_cpu_session(
        lambda spark: spark.sql(update_sql.format(path=cpu_path)).collect(), conf=conf)
    gpu_result = assert_rapids_delta_write(
        lambda spark: spark.sql(update_sql.format(path=gpu_path)).collect(), conf=conf,
        expected_command="GpuUpdateCommand")
    assert_equal(cpu_result, gpu_result)
    assert_equal(gpu_result, [Row(2 if partitioned else 4)])
    with_cpu_session(lambda spark: assert_gpu_and_cpu_latest_delta_log_equivalent(
        spark, data_path), conf=conf)


fallback_test_params = [{"spark.rapids.sql.format.delta.write.enabled": "false"},
                        {"spark.rapids.sql.format.parquet.write.enabled": "false"},
                        {"spark.rapids.sql.command.UpdateCommand": "false"},
                        ]
if is_before_spark_353():
    # UpdateCommand is disabled by default before Spark 3.5.3
    fallback_test_params.append(delta_writes_enabled_conf)

@allow_non_gpu(delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("disable_conf", fallback_test_params, ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vector", dml_deletion_vector_values, ids=idfn)
def test_delta_update_disabled_fallback(spark_tmp_path, disable_conf, enable_deletion_vector):
    data_path = spark_tmp_path + "/DELTA_DATA"
    def setup_tables(spark):
        setup_delta_dest_tables(spark, data_path,
                                dest_table_func=lambda spark: unary_op_df(spark, int_gen),
                                use_cdf=False, enable_deletion_vectors=enable_deletion_vector)
    def write_func(spark, path):
        update_sql="UPDATE delta.`{}` SET a = 0".format(path)
        spark.sql(update_sql)
    with_cpu_session(setup_tables)
    assert_gpu_fallback_write(write_func, read_delta_path, data_path,
                              delta_write_fallback_check, disable_conf)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_databricks_runtime() and is_before_spark_353(),
                    reason="Delta Lake optimized writes require Spark 3.5.3 or later")
@pytest.mark.parametrize("mapping", ["name", "id"])
@pytest.mark.parametrize("aqe_enabled", [False, True], ids=idfn)
def test_delta_update_optimized_column_mapping_cdf(spark_tmp_path, mapping, aqe_enabled):
    # Include the synthetic __is_cdc partition column.
    data_path = spark_tmp_path + "/DELTA_DATA"
    conf = copy_and_update(delta_update_enabled_conf, {
        "spark.databricks.delta.properties.defaults.columnMapping.mode": mapping,
        "spark.databricks.delta.properties.defaults.minReaderVersion": "2",
        "spark.databricks.delta.properties.defaults.minWriterVersion": "5",
        "spark.sql.parquet.fieldId.read.enabled": "true",
        "spark.databricks.delta.optimizeWrite.enabled": "true",
        "spark.sql.adaptive.enabled": str(aqe_enabled).lower(),
        "spark.sql.shuffle.partitions": "4"
    })

    def generate_dest_data(spark):
        return three_col_df(spark,
                            SetValuesGen(IntegerType(), range(8)),
                            SetValuesGen(StringType(), ["x", "y", "z"]),
                            int_gen, length=128, num_slices=4)

    # Isolate the CDC write: table setup must not depend on optimized-write planning.
    setup_conf = copy_and_update(conf, {"spark.databricks.delta.optimizeWrite.enabled": "false"})
    with_cpu_session(lambda spark: setup_delta_dest_tables(
        spark, data_path, generate_dest_data, use_cdf=True,
        enable_deletion_vectors=False, partition_columns=["b"]), conf=setup_conf)

    assert_gpu_and_cpu_writes_are_equal_collect(
        lambda spark, path: spark.sql(
            f"UPDATE delta.`{path}` SET c = 42 WHERE a % 2 = 0").collect(),
        read_delta_path, data_path, conf=conf, expected_command="GpuUpdateCommand",
        plan_assertion=lambda callback, plans:
            assert_delta_optimized_write(callback, plans, enabled=True,
                                         expected_partition_keys={"b", "__is_cdc"}))

    def check_cdf(spark):
        results = []
        for suffix in ["CPU", "GPU"]:
            cdf = read_delta_path_with_cdf(spark, data_path + "/" + suffix)
            rows = cdf.sort(cdf.columns).collect()
            assert {row._change_type for row in rows} == {
                "insert", "update_preimage", "update_postimage"}
            results.append(rows)
        assert_equal(*results)

    with_cpu_session(check_cdf, conf=conf)


@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [None, ["a"]], ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vector", dml_deletion_vector_values, ids=idfn)
def test_delta_update_entire_table(spark_tmp_path, use_cdf, partition_columns, enable_deletion_vector):
    def generate_dest_data(spark):
        return three_col_df(spark,
                            SetValuesGen(IntegerType(), range(5)),
                            SetValuesGen(StringType(), "abcdefg"),
                            string_gen)
    update_sql = "UPDATE delta.`{path}` SET a = 0"
    assert_delta_sql_update_collect(spark_tmp_path, use_cdf, enable_deletion_vector, generate_dest_data,
                                    update_sql, partition_columns)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [["a"], ["a", "b"]], ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@pytest.mark.parametrize("enable_deletion_vector", dml_deletion_vector_values, ids=idfn)
def test_delta_update_partitions(spark_tmp_path, use_cdf, partition_columns, enable_deletion_vector):
    def generate_dest_data(spark):
        return three_col_df(spark,
                            SetValuesGen(IntegerType(), range(5)),
                            SetValuesGen(StringType(), "abcdefg"),
                            string_gen)
    update_sql = "UPDATE delta.`{path}` SET a = 3 WHERE b < 'c'"
    assert_delta_sql_update_collect(spark_tmp_path, use_cdf, enable_deletion_vector, generate_dest_data,
                                    update_sql, partition_columns)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [None, ["a"]], ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@datagen_overrides(seed=0, permanent=True, reason='https://github.com/NVIDIA/spark-rapids/issues/9884')
@pytest.mark.parametrize("enable_deletion_vector", dml_deletion_vector_values, ids=idfn)
def test_delta_update_rows(spark_tmp_path, use_cdf, partition_columns, enable_deletion_vector):
    # Databricks changes the number of files being written, so we cannot compare logs unless there's only one slice
    num_slices_to_test = 1 if is_databricks_runtime() else 10
    def generate_dest_data(spark):
        return three_col_df(spark,
                            SetValuesGen(IntegerType(), range(5)),
                            SetValuesGen(StringType(), "abcdefg"),
                            string_gen, num_slices=num_slices_to_test)
    update_sql = "UPDATE delta.`{path}` SET c = b WHERE b >= 'd'"
    assert_delta_sql_update_collect(spark_tmp_path, use_cdf, enable_deletion_vector, generate_dest_data,
                                    update_sql, partition_columns)

@allow_non_gpu("HashAggregateExec,ColumnarToRowExec,RapidsDeltaWriteExec,GenerateExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [None, ["a"]], ids=idfn)
@pytest.mark.parametrize("enable_deletion_vectors", dml_deletion_vector_values, ids=idfn)
@pytest.mark.skipif(not supports_delta_lake_deletion_vectors(), reason="Deletion vectors are new in Spark 3.4.0 / DBR 12.2")
@datagen_overrides(seed=0, reason='https://github.com/NVIDIA/spark-rapids/issues/10025')
def test_delta_update_rows_with_dv(spark_tmp_path, use_cdf, partition_columns, enable_deletion_vectors):
    # Databricks changes the number of files being written, so we cannot compare logs unless there's only one slice
    num_slices_to_test = 1 if is_databricks_runtime() else 10
    def generate_dest_data(spark):
        return three_col_df(spark,
                            SetValuesGen(IntegerType(), range(5)),
                            SetValuesGen(StringType(), "abcdefg"),
                            string_gen, num_slices=num_slices_to_test)
    update_sql = "UPDATE delta.`{path}` SET c = b WHERE b >= 'd'"
    assert_delta_sql_update_collect(spark_tmp_path, use_cdf, enable_deletion_vectors, generate_dest_data,
                                    update_sql, partition_columns)

@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not supports_delta_lake_row_tracking(),
                    reason="Row tracking needs Delta Lake 3.3 or Databricks 17.3")
def test_delta_update_preserves_row_tracking(spark_tmp_path):
    conf = copy_and_update(delta_update_enabled_conf, delta_row_tracking_dml_conf)
    assert_delta_row_tracking_dml(
        spark_tmp_path, "UPDATE delta.`{path}` SET c = b WHERE a IN (2, 3)", conf)

@allow_non_gpu(*delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.parametrize("use_cdf", [True, False], ids=idfn)
@pytest.mark.parametrize("partition_columns", [None, ["a"]], ids=idfn)
@pytest.mark.skipif(is_before_spark_320(), reason="Delta Lake writes are not supported before Spark 3.2.x")
@datagen_overrides(seed=0, reason='https://github.com/NVIDIA/spark-rapids/issues/10025')
@pytest.mark.parametrize("enable_deletion_vector", dml_deletion_vector_values, ids=idfn)
def test_delta_update_dataframe_api(spark_tmp_path, use_cdf, partition_columns, enable_deletion_vector):
    from delta.tables import DeltaTable
    data_path = spark_tmp_path + "/DELTA_DATA"
    # Databricks changes the number of files being written, so we cannot compare logs unless there's only one slice
    num_slices_to_test = 1 if is_databricks_runtime() else 10
    def generate_dest_data(spark):
        return three_col_df(spark,
                            SetValuesGen(IntegerType(), range(5)),
                            SetValuesGen(StringType(), "abcdefg"),
                            string_gen, num_slices=num_slices_to_test)
    with_cpu_session(lambda spark: setup_delta_dest_tables(spark, data_path, generate_dest_data, use_cdf, enable_deletion_vector, partition_columns))
    def do_update(spark, path):
        dest_table = DeltaTable.forPath(spark, path)
        dest_table.update(condition="b > 'c'", set={"c": f.col("b"), "a": f.lit(1)})
    read_func = read_delta_path_with_cdf if use_cdf else read_delta_path
    assert_gpu_and_cpu_writes_are_equal_collect(do_update, read_func, data_path, 
                                                conf=delta_update_enabled_conf)
    # Databricks not guaranteed to write the same number of files due to optimized write when
    # using partitions
    if not is_databricks_runtime() or not partition_columns:
        with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))


@allow_non_gpu("ExecutedCommandExec,ColumnarToRowExec,DataWritingCommandExec", delta_write_fallback_allow, *delta_meta_allow)
@delta_lake
@ignore_order
@inject_oom
@allow_non_gpu_delta_write_if(True, reason="the command runs on the CPU by design; its jobs are planned by the plugin")
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="GPU IncrementMetric coverage for Databricks 17.3+")
def test_delta_update_cpu_command_increment_metric_db173(spark_tmp_path):
    # The Databricks UPDATE command counts the rows it updates and copies with
    # ConditionalIncrementMetric in the rewrite job it runs, and the plugin plans that job
    # whenever the command itself stays on the CPU (disabled by conf here, the way any vetoed
    # update runs). The DESCRIBE HISTORY row counts come from those metrics, so they must match
    # the CPU run. inject_oom makes the operator's retry fire around the expression, so its
    # checkpoint and restore run and the counts must not change. The row with a NULL key makes the condition NULL: the CPU counts it
    # as copied and not as updated, and the GPU sum has to leave it out the same way.
    conf = copy_and_update(delta_update_enabled_conf,
                           {"spark.rapids.sql.command.UpdateCommand": "false",
                            "spark.rapids.sql.command.UpdateCommandEdge": "false"})
    update_sql = "UPDATE delta.`{path}` SET b = b + 100 WHERE a >= 4"

    def dest_table_func(spark):
        # a = 0..7 and NULL in one file: 4..7 are updated, the other 5 rows are copied
        return spark.createDataFrame([(i, i * 10) for i in range(8)] + [(None, 80)],
                                     "a INT, b INT").coalesce(1)

    def row_count_metrics(spark, path):
        row = spark.sql(f"DESCRIBE HISTORY delta.`{path}`") \
            .where("operation = 'UPDATE'").orderBy("version", ascending=False).first()
        return {k: int(v) for k, v in row["operationMetrics"].items() if "Rows" in k}

    def checker(data_path, do_update):
        cpu_path = data_path + "/CPU"
        gpu_path = data_path + "/GPU"
        results = {}
        def write_func(spark, path):
            results[path] = do_update(spark, path).collect()
        # The standard helper runs the update on the CPU and on the GPU and compares the tables;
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
        expected = {"numUpdatedRows": 4, "numCopiedRows": 5}
        assert {k: gpu_metrics.get(k) for k in expected} == expected, gpu_metrics
        plan_strings = [plan.toString() for plan in captured_plans]
        assert any("gpu_conditional_increment_metric" in s for s in plan_strings), \
            "no GPU ConditionalIncrementMetric in the captured UPDATE plans:\n" + "\n".join(plan_strings)

    delta_sql_update_test(spark_tmp_path, use_cdf=False, dest_table_func=dest_table_func,
                          update_sql=update_sql, check_func=checker)


# UPDATE finds the files to rewrite, or the rows its deletion vectors mark, by reading
# input_file_name() with every matching target row. The GPU returns that column as a DICTIONARY32
# instead of a STRING that repeats the path on every row.
# https://github.com/NVIDIA/cudf-spark/issues/13918
@allow_non_gpu("ColumnarToRowExec", *delta_meta_allow)
@delta_lake
@ignore_order
@pytest.mark.skipif(not is_oss_delta_lake_33(),
                    reason="The input_file_name() encoding of DML plans is checked on OSS Delta 3.3")
@pytest.mark.parametrize("enable_deletion_vectors", dml_deletion_vector_values, ids=idfn)
def test_delta_update_input_file_name_dictionary(spark_tmp_path, enable_deletion_vectors):
    captured_plans = []
    conf = copy_and_update(
        delta_update_enabled_conf,
        {"spark.databricks.delta.update.deletionVectors.persistent":
             str(enable_deletion_vectors).lower()})
    assert_delta_sql_update_collect(
        spark_tmp_path,
        use_cdf=False,
        enable_deletion_vectors=enable_deletion_vectors,
        dest_table_func=lambda spark: unary_op_df(spark, int_gen),
        update_sql="UPDATE delta.`{path}` SET a = 1 WHERE a > 0",
        conf=conf,
        captured_gpu_plans=captured_plans)
    encodings = input_file_name_encodings(captured_plans)
    assert encodings and all(encodings), encodings
