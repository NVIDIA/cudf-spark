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
from asserts import assert_gpu_and_cpu_writes_are_equal_collect, with_gpu_session
from data_gen import copy_and_update, idfn
from delta_lake_utils import *
from marks import allow_non_gpu, delta_lake, ignore_order
from pyspark.sql.functions import *
from spark_session import is_spark_353_or_later, is_databricks_runtime, \
    is_databricks173_or_later, supports_delta_lake_deletion_vectors

_conf = {'spark.rapids.sql.explain': 'ALL',
         'spark.databricks.delta.autoCompact.minNumFiles': 3}  # Num files before compaction.

def write_to_delta(enable_deletion_vectors, num_rows=30, is_partitioned=False, num_writes=3):
    """
    Returns bound function that writes to a delta table.
    """

    def write(spark, table_path):
        input_data = spark.range(num_rows)
        input_data = input_data.withColumn("part", expr("id % 3")) if is_partitioned \
            else input_data.repartition(1)
        writer = input_data.write.format("delta").mode("append")
        if supports_delta_lake_deletion_vectors():
            writer.option("delta.enableDeletionVectors", str(enable_deletion_vectors).lower())
        for _ in range(num_writes):
            writer.save(table_path)

    return write


def assert_optimized(spark, table_path):
    """
    Asserts that the table at `table_path` has been optimized.
    """
    from delta.tables import DeltaTable
    input_table = DeltaTable.forPath(spark, table_path)
    table_history = input_table.history()
    assert table_history.select("version", "operation").count() > 0, \
        "Expected at least one version in the table history."
    optimize_op_cnt = table_history.select("version") \
        .where("operation = 'OPTIMIZE'") \
        .count()
    # Check that at least one OPTIMIZE operation exists.
    assert optimize_op_cnt > 0, \
        "Expected at least one OPTIMIZE operation in the table history."


def assert_inline_auto_compaction_used_gpu(captured_plans):
    """
    The triggering append is expected to produce one RapidsDeltaWrite plan. Inline
    auto compaction should produce a second one; otherwise the hook likely fell back.
    """
    plan_callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    for class_name in delta_write:
        num_delta_write_plans = len([
            plan for plan in captured_plans if plan_callback.contains(plan, class_name)])
        if num_delta_write_plans >= 2:
            continue
        plan_descriptions = "\n".join(str(plan) for plan in captured_plans)
        assert False, (
            f"Expected at least two {class_name} plans, one for the triggering append "
            f"and one for inline auto compaction, but captured {num_delta_write_plans}:\n"
            f"{plan_descriptions}")


@delta_lake
@allow_non_gpu(*delta_meta_allow)
@pytest.mark.skipif(not is_databricks173_or_later(),
                    reason="DBR 17.3 has the GPU inline auto-compaction hook under test")
def test_auto_compact_dbr173_inline_uses_gpu(spark_tmp_path):
    data_path = spark_tmp_path + "/AUTO_COMPACT_DBR173_GPU_INLINE"
    conf_enable_auto_compact = copy_and_update(
        _conf, {'spark.databricks.delta.autoCompact.enabled': 'true'})

    # Write below the threshold first so the captured write below has exactly one
    # user append and, if inline auto compaction runs on GPU, one compaction write.
    writer = write_to_delta(False, num_writes=2)
    with_gpu_session(func=lambda spark: writer(spark, data_path),
                     conf=conf_enable_auto_compact)

    plan_callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    plan_callback.startCapture()
    try:
        with_gpu_session(
            func=lambda spark: write_to_delta(False, num_writes=1)(spark, data_path),
            conf=conf_enable_auto_compact)
        captured_plans = plan_callback.getResultsWithTimeout(10000)
        assert_inline_auto_compaction_used_gpu(captured_plans)
    finally:
        plan_callback.endCapture()

    with_cpu_session(lambda spark: assert_optimized(spark, data_path), {})


# Auto-configured RapidsShuffleManager may change row ordering.
@ignore_order(local=True)
@delta_lake
@allow_non_gpu(*delta_meta_allow)
@pytest.mark.skipif(not is_databricks_runtime() and not is_spark_353_or_later(),
                    reason="Auto compaction of Delta Lake tables is only supported "
                           "on Apache Spark 3.5.3+")
@pytest.mark.parametrize("auto_compact_conf",
                         ["spark.databricks.delta.autoCompact.enabled",
                          "spark.databricks.delta.properties.defaults.autoOptimize.autoCompact"])
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_auto_compact_basic(spark_tmp_path, auto_compact_conf, enable_deletion_vectors):
    """
    This test checks whether the results of auto compactions on an un-partitioned table
    match, when written via CPU and GPU.
    It also checks that the snapshot metrics (number of files added/removed, etc.)
    match.
    """
    from delta.tables import DeltaTable
    data_path = spark_tmp_path + "/AUTO_COMPACT_TEST_DATA"

    def read_data(spark, table_path):
        return spark.read.format("delta").load(table_path)

    conf_enable_auto_compact = copy_and_update(_conf, {auto_compact_conf: "true"})

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func=write_to_delta(enable_deletion_vectors, is_partitioned=False),
        read_func=read_data,
        base_path=data_path,
        conf=conf_enable_auto_compact)

    def read_metadata(spark, table_path):
        assert_optimized(spark, table_path)
        input_table = DeltaTable.forPath(spark, table_path)
        table_history = input_table.history()
        return table_history.select(
            "version",
            "operation",
            expr("operationMetrics[\"numFiles\"]").alias("numFiles"),
            expr("operationMetrics[\"numRemovedFiles\"]").alias("numRemoved"),
            expr("operationMetrics[\"numAddedFiles\"]").alias("numAdded")
        )

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func=lambda spark, table_path: None,  # Already written.
        read_func=read_metadata,
        base_path=data_path,
        conf=conf_enable_auto_compact)


# Auto Compact on a table with deletion vectors must fall back to the CPU
# (https://github.com/NVIDIA/cudf-spark/issues/17179) instead of failing in the GPU hook.
_dv_auto_compact_skip = pytest.mark.skipif(
    not supports_delta_lake_deletion_vectors() or
    (not is_databricks_runtime() and not is_spark_353_or_later()),
    reason="Needs deletion vectors and auto compaction support")
_auto_compact_enabled_key = "spark.databricks.delta.autoCompact.enabled"


def run_without_gpu(spark, func):
    """Run `func` with the plugin disabled, e.g. for statements that are not GPU accelerated."""
    sql_enabled = spark.conf.get("spark.rapids.sql.enabled")
    spark.conf.set("spark.rapids.sql.enabled", "false")
    try:
        func()
    finally:
        spark.conf.set("spark.rapids.sql.enabled", sql_enabled)


def append_small_file(spark, table_path, start, partitioned=False):
    df = spark.range(start, start + 10).withColumn("part", expr("id % 2"))
    df = df.repartition("part") if partitioned else df.coalesce(1)
    writer = df.write.format("delta").mode("append")
    (writer.partitionBy("part") if partitioned else writer).save(table_path)


def create_dv_table(spark, table_path, partitioned):
    partition_by = "PARTITIONED BY (part)" if partitioned else ""
    run_without_gpu(spark, lambda: spark.sql(
        f"CREATE TABLE delta.`{table_path}` (id BIGINT, part BIGINT) USING delta {partition_by} "
        "TBLPROPERTIES (delta.enableDeletionVectors = true)"))


def delete_rows_with_dvs(spark, table_path):
    """Deletes rows with `id % 3 = 0` and asserts that this wrote deletion vectors."""
    spark.conf.set("spark.databricks.delta.delete.deletionVectors.persistent", "true")
    run_without_gpu(spark, lambda: spark.sql(
        f"DELETE FROM delta.`{table_path}` WHERE id % 3 = 0"))
    dv_added = spark.sql(f"DESCRIBE HISTORY delta.`{table_path}`") \
        .where("operation = 'DELETE'") \
        .selectExpr("operationMetrics['numDeletionVectorsAdded'] as dvs").collect()
    assert len(dv_added) == 1 and int(dv_added[0].dvs) > 0, \
        f"DELETE did not create deletion vectors: {dv_added}"


def assert_deleted_rows_stay_deleted(spark, table_path):
    reappeared_rows = spark.read.format("delta").load(table_path) \
        .where("id % 3 = 0 and id < 30").count()
    assert reappeared_rows == 0, "Deleted rows reappeared"


@ignore_order(local=True)
@delta_lake
@allow_non_gpu(*delta_meta_allow)
@_dv_auto_compact_skip
@pytest.mark.parametrize("partitioned", [False, True], ids=idfn)
def test_auto_compact_deletion_vector_table(spark_tmp_path, partitioned):
    data_path = spark_tmp_path + "/AUTO_COMPACT_DV_TABLE"
    conf = copy_and_update(_conf, {_auto_compact_enabled_key: "true"})

    def write(spark, table_path):
        sql_enabled = spark.conf.get("spark.rapids.sql.enabled")
        create_dv_table(spark, table_path, partitioned)
        for i in range(3):
            append_small_file(spark, table_path, i * 10, partitioned)
        # The fallback must not leave the plugin disabled for the caller's session (guards
        # against disabling it by toggling the shared session conf).
        assert spark.conf.get("spark.rapids.sql.enabled") == sql_enabled

    def read_data(spark, table_path):
        return spark.read.format("delta").load(table_path)

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func=write, read_func=read_data, base_path=data_path, conf=conf)

    def read_table_state(spark, table_path):
        assert_optimized(spark, table_path)
        props = spark.sql(f"SHOW TBLPROPERTIES delta.`{table_path}`") \
            .where("key = 'delta.enableDeletionVectors'").collect()
        assert [r.value for r in props] == ["true"]
        return spark.sql(f"DESCRIBE DETAIL delta.`{table_path}`").select("numFiles")

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func=lambda spark, table_path: None,  # Already written.
        read_func=read_table_state, base_path=data_path, conf=conf)


# The table has active deletion vectors and DV writes stay enabled, so the compaction falls back
# to the CPU and must keep the rows hidden by those deletion vectors deleted.
@ignore_order(local=True)
@delta_lake
@allow_non_gpu(*delta_meta_allow)
@_dv_auto_compact_skip
@pytest.mark.parametrize("partitioned", [False, True], ids=idfn)
def test_auto_compact_deletion_vector_table_with_active_dvs(spark_tmp_path, partitioned):
    data_path = spark_tmp_path + "/AUTO_COMPACT_DV_ACTIVE"
    conf = copy_and_update(_conf, {_auto_compact_enabled_key: "false"})

    def write(spark, table_path):
        create_dv_table(spark, table_path, partitioned)
        for i in range(3):
            append_small_file(spark, table_path, i * 10, partitioned)
        delete_rows_with_dvs(spark, table_path)
        # DV writes remain enabled, so the compaction triggered by this append is a CPU fallback.
        spark.conf.set(_auto_compact_enabled_key, "true")
        append_small_file(spark, table_path, 100, partitioned)

    def read_data(spark, table_path):
        assert_deleted_rows_stay_deleted(spark, table_path)
        return spark.read.format("delta").load(table_path)

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func=write, read_func=read_data, base_path=data_path, conf=conf)

    def read_history(spark, table_path):
        assert_optimized(spark, table_path)
        return spark.sql(f"DESCRIBE DETAIL delta.`{table_path}`").select("numFiles")

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func=lambda spark, table_path: None,  # Already written.
        read_func=read_history, base_path=data_path, conf=conf)


# The table still has deletion vector files although new ones can no longer be written. On OSS
# Delta such a table is compacted on the GPU (Databricks falls back to the CPU for it), and in
# both cases deleted rows must not reappear.
@ignore_order(local=True)
@delta_lake
@allow_non_gpu(*delta_meta_allow)
@_dv_auto_compact_skip
@pytest.mark.parametrize("partitioned", [False, True], ids=idfn)
def test_auto_compact_dv_files_with_dv_writes_disabled(spark_tmp_path, partitioned):
    cpu_path = spark_tmp_path + "/AUTO_COMPACT_DV_FILES_CPU"
    gpu_path = spark_tmp_path + "/AUTO_COMPACT_DV_FILES_GPU"
    conf = copy_and_update(_conf, {_auto_compact_enabled_key: "true"})
    setup_conf = copy_and_update(_conf, {_auto_compact_enabled_key: "false"})

    def setup(spark, table_path):
        create_dv_table(spark, table_path, partitioned)
        for i in range(3):
            append_small_file(spark, table_path, i * 10, partitioned)
        delete_rows_with_dvs(spark, table_path)
        run_without_gpu(spark, lambda: spark.sql(
            f"ALTER TABLE delta.`{table_path}` "
            "SET TBLPROPERTIES (delta.enableDeletionVectors = false)"))

    def trigger(spark, table_path):
        # Auto compaction on this write sees DV files that remain in the table.
        append_small_file(spark, table_path, 100, partitioned)

    with_cpu_session(lambda spark: setup(spark, cpu_path), setup_conf)
    with_gpu_session(lambda spark: setup(spark, gpu_path), setup_conf)
    with_cpu_session(lambda spark: trigger(spark, cpu_path), conf)
    captured_plans = []
    assert_rapids_delta_write(lambda spark: trigger(spark, gpu_path), conf,
                              require_non_empty=True, captured_plans_out=captured_plans)
    if not is_databricks_runtime():
        # Databricks falls back to the CPU for tables that still have DV files.
        assert_inline_auto_compaction_used_gpu(captured_plans)

    def summarize(spark, table_path):
        assert_deleted_rows_stay_deleted(spark, table_path)
        assert_optimized(spark, table_path)
        rows = sorted((r.id, r.part)
                      for r in spark.read.format("delta").load(table_path).collect())
        num_files = spark.sql(f"DESCRIBE DETAIL delta.`{table_path}`").collect()[0].numFiles
        return rows, num_files

    cpu = with_cpu_session(lambda spark: summarize(spark, cpu_path), conf)
    gpu = with_cpu_session(lambda spark: summarize(spark, gpu_path), conf)
    assert cpu == gpu, f"CPU and GPU differ: {cpu} vs {gpu}"


# Compaction of a deletion vector table runs on the CPU while the user's writes stay on the GPU.
@delta_lake
@allow_non_gpu(*delta_meta_allow)
@_dv_auto_compact_skip
def test_auto_compact_deletion_vector_table_keeps_gpu_writes(spark_tmp_path):
    data_path = spark_tmp_path + "/AUTO_COMPACT_DV_GPU_WRITES"
    conf = copy_and_update(_conf, {_auto_compact_enabled_key: "true"})

    def setup(spark):
        create_dv_table(spark, data_path, False)
        for i in range(2):
            append_small_file(spark, data_path, i * 10)

    with_gpu_session(setup, conf=conf)
    plan_callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback

    def count_gpu_delta_writes(start):
        plan_callback.startCapture()
        try:
            with_gpu_session(lambda spark: append_small_file(spark, data_path, start), conf=conf)
            plans = plan_callback.getResultsWithTimeout(10000)
        finally:
            plan_callback.endCapture()
        return len([p for p in plans if plan_callback.contains(p, delta_write[0])])

    def count_optimize_commits():
        return with_cpu_session(lambda spark: spark.sql(
            f"DESCRIBE HISTORY delta.`{data_path}`").where("operation = 'OPTIMIZE'").count(), {})

    assert count_optimize_commits() == 0
    # The third append triggers auto compaction. It must be a CPU OPTIMIZE commit, so the only
    # GPU Delta write is the append itself. The fourth append must still be a GPU write.
    assert count_gpu_delta_writes(20) == 1
    assert count_optimize_commits() == 1
    assert count_gpu_delta_writes(30) == 1


@delta_lake
@allow_non_gpu(*delta_meta_allow)
@pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                    reason="Normalized timestamp partition grouping was added in Delta Lake 4.3")
@pytest.mark.parametrize("normalize_partition_values_on_read", [False, True], ids=idfn)
@pytest.mark.parametrize("session_time_zone", ["UTC", "America/Los_Angeles"], ids=idfn)
@pytest.mark.parametrize("modified_partitions_only", [True, False], ids=idfn)
def test_auto_compact_mixed_timestamp_partition_forms(
        spark_tmp_path, normalize_partition_values_on_read, session_time_zone,
        modified_partitions_only):
    """
    Logically equal timestamp partition values written in different textual forms are
    compacted into one bin only when `spark.databricks.delta.normalizePartitionValuesOnRead`
    is true. With `modified_partitions_only` (Delta's default) the hook scans only the
    triggering insert's partition, so a logically different value (13:00) is just left
    untouched. Without it, the predicate is empty and 13:00 is a compaction candidate, so
    the grouping itself must keep it in its own bin. Auto compaction is
    enabled only for the last insert, which the test captures, so in both settings exactly one
    compaction runs inside the capture window and its GPU execution is asserted. Compares CPU
    and GPU file counts, data and OPTIMIZE metrics. The local form is written in the session
    time zone, which is the main semantic risk of normalization.
    """
    data_path = spark_tmp_path + "/AUTO_COMPACT_TS_PARTITIONS"
    cpu_path, gpu_path = data_path + "/CPU", data_path + "/GPU"
    auto_compact_key = "spark.databricks.delta.autoCompact.enabled"
    scope_conf = {} if modified_partitions_only else {
        "spark.databricks.delta.autoCompact.modifiedPartitionsOnly.enabled": "false",
        "spark.databricks.delta.autoCompact.earlySkipPartitionTable.enabled": "false"}
    conf = copy_and_update(_conf, scope_conf, {
        auto_compact_key: "true",
        "spark.sql.session.timeZone": session_time_zone,
        "spark.databricks.delta.normalizePartitionValuesOnRead":
            str(normalize_partition_values_on_read).lower()})
    setup_conf = copy_and_update(conf, {auto_compact_key: "false"})
    # 12:00 UTC written as a local string and as a UTC string, then a different instant (13:00
    # UTC) that must not be merged into the 12:00 bin, then the local 12:00 form again.
    local_12, local_13 = ("2000-01-01 12:00:00", "2000-01-01 13:00:00") \
        if session_time_zone == "UTC" else ("2000-01-01 04:00:00", "2000-01-01 05:00:00")
    inserts = [(False, local_12), (True, "2000-01-01T12:00:00.000Z"), (False, local_13),
               (False, local_12)]

    def insert(spark, path, start, end):
        for i in range(start, end):
            insert_timestamp_partition_row(spark, path, i, *inserts[i])

    for path in [cpu_path, gpu_path]:
        with_cpu_session(lambda spark: create_timestamp_partitioned_table(spark, path), conf)
    # Only the captured insert may auto compact: the first insert into each raw partition key is
    # compaction-eligible regardless of minNumFiles, so compaction during setup would run
    # outside the capture window and depend on the insert order.
    last = len(inserts) - 1
    with_cpu_session(lambda spark: insert(spark, cpu_path, 0, last), setup_conf)
    with_gpu_session(lambda spark: insert(spark, gpu_path, 0, last), setup_conf)
    with_cpu_session(lambda spark: insert(spark, cpu_path, last, last + 1), conf)
    captured_plans = []
    assert_rapids_delta_write(lambda spark: insert(spark, gpu_path, last, last + 1), conf,
                              require_non_empty=True, captured_plans_out=captured_plans)

    def summarize(spark, path):
        raw_partitions = get_raw_timestamp_partition_values(spark, path)
        history = spark.sql(f"DESCRIBE HISTORY delta.`{path}`")
        optimize = history.where("operation = 'OPTIMIZE'").selectExpr(
            "operationMetrics['numAddedFiles']", "operationMetrics['numRemovedFiles']").collect()
        table = spark.read.format("delta").load(path)
        files_per_ts = [r[1] for r in table.select("ts", input_file_name().alias("f"))
                        .groupBy("ts").agg(count_distinct("f")).orderBy("ts").collect()]
        return (len(table.inputFiles()), len(raw_partitions), files_per_ts,
                sorted(tuple(r) for r in optimize),
                sorted((r[0], r[1]) for r in table.selectExpr(
                    "id", "CAST(ts AS LONG)").collect()))

    cpu = with_cpu_session(lambda spark: summarize(spark, cpu_path), conf)
    gpu = with_cpu_session(lambda spark: summarize(spark, gpu_path), conf)
    assert cpu == gpu, f"CPU and GPU differ: {cpu} vs {gpu}"
    num_files, num_raw_partitions, files_per_ts, optimize_ops, rows = cpu
    # Epoch seconds of 2000-01-01 12:00:00 UTC for ids 0, 1 and 3, and 13:00:00 UTC for id 2.
    utc_12, utc_13 = 946728000, 946731600
    assert rows == [(0, utc_12), (1, utc_12), (2, utc_13), (3, utc_12)], \
        f"Unexpected (id, ts) rows: {rows}"
    assert num_raw_partitions == 3, \
        "Inputs must use three distinct raw partition strings across the log history"
    # The 12:00 forms are one file only when normalized; 13:00 always keeps its own file,
    # including when it is a compaction candidate (modified_partitions_only is false).
    # Exactly one OPTIMIZE ran, in the captured insert, in both settings.
    if normalize_partition_values_on_read:
        expected = ([("1", "3")], [1, 1], 2)
    else:
        expected = ([("1", "2")], [2, 1], 3)
    assert (optimize_ops, files_per_ts, num_files) == expected, \
        f"Expected (OPTIMIZE metrics, files per partition, files) {expected}, " \
        f"got {(optimize_ops, files_per_ts, num_files)}"
    assert_inline_auto_compaction_used_gpu(captured_plans)


@delta_lake
@allow_non_gpu(*delta_meta_allow)
@pytest.mark.skipif(not is_databricks_runtime() and not is_spark_353_or_later(),
                    reason="Auto compaction of Delta Lake tables is only supported "
                           "on Apache Spark 3.5.3+")
@pytest.mark.parametrize("auto_compact_conf",
                         ["spark.databricks.delta.autoCompact.enabled",
                          "spark.databricks.delta.properties.defaults.autoOptimize.autoCompact"])
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_auto_compact_partitioned(spark_tmp_path, auto_compact_conf, enable_deletion_vectors):
    """
    This test checks whether the results of auto compaction on a partitioned table
    match, when written via CPU and GPU.
    Note: The behaviour of compaction itself differs from Databricks, in that
    the plugin enforces `minFiles` restriction uniformly across all partitions.
    Databricks' Delta implementation appears not to.
    """
    from delta.tables import DeltaTable
    data_path = spark_tmp_path + "/AUTO_COMPACT_TEST_DATA_PARTITIONED"

    def read_data(spark, table_path):
        return spark.read.format("delta").load(table_path).orderBy("id", "part")

    conf_enable_auto_compact = copy_and_update(_conf, {auto_compact_conf: "true"})

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func=write_to_delta(enable_deletion_vectors, is_partitioned=True),
        read_func=read_data,
        base_path=data_path,
        conf=conf_enable_auto_compact)

    def read_metadata(spark, table_path):
        assert_optimized(spark, table_path)
        # The snapshots might not look alike, in the partitioned case.
        # Ensure that auto compaction has occurred, even if it's not identical.
        input_table = DeltaTable.forPath(spark, table_path)
        table_history = input_table.history()
        return table_history.select(
            "version",
            "operation",
            expr("operationMetrics[\"numFiles\"] > 0").alias("numFiles_gt_0"),
            expr("operationMetrics[\"numRemovedFiles\"] > 0").alias("numRemoved_gt_0"),
            expr("operationMetrics[\"numAddedFiles\"] > 0").alias("numAdded_gt_0")
        )

    assert_gpu_and_cpu_writes_are_equal_collect(
        write_func=lambda spark, table_path: None,  # Already written.
        read_func=read_metadata,
        base_path=data_path,
        conf=conf_enable_auto_compact)


@delta_lake
@allow_non_gpu(*delta_meta_allow)
@pytest.mark.skipif(not is_databricks_runtime() and not is_spark_353_or_later(),
                    reason="Auto compaction of Delta Lake tables is only supported "
                           "on Apache Spark 3.5.3+")
@pytest.mark.parametrize("auto_compact_conf",
                         ["spark.databricks.delta.autoCompact.enabled",
                          "spark.databricks.delta.properties.defaults.autoOptimize.autoCompact"])
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_auto_compact_disabled(spark_tmp_path, auto_compact_conf, enable_deletion_vectors):
    """
    This test verifies that auto-compaction does not run if disabled.
    """
    from delta.tables import DeltaTable
    data_path = spark_tmp_path + "/AUTO_COMPACT_TEST_CHECK_DISABLED"

    disable_auto_compaction = copy_and_update(_conf, {auto_compact_conf: 'false'})

    writer = write_to_delta(enable_deletion_vectors, num_writes=10)
    with_gpu_session(func=lambda spark: writer(spark, data_path),
                     conf=disable_auto_compaction)

    # 10 writes should correspond to 10 commits.
    # (i.e. there should be no OPTIMIZE commits.)
    def verify_table_history(spark):
        input_table = DeltaTable.forPath(spark, data_path)
        table_history = input_table.history()
        assert table_history.select("version", "operation").count() == 10, \
            "Expected 10 versions, 1 for each WRITE."
        assert table_history.select("version")\
            .where("operation = 'OPTIMIZE'")\
            .count() == 0,\
            "Expected 0 OPTIMIZE operations."

    with_cpu_session(verify_table_history, {})


@delta_lake
# Added 'RapidsDeltaWriteExec', 'CoalesceExec', 'ColumnarToRowExec' to allow_non_gpu
# look at https://github.com/NVIDIA/spark-rapids/issues/12042 for details
@allow_non_gpu(*delta_meta_allow)
@pytest.mark.skipif(not is_databricks_runtime() and not is_spark_353_or_later(),
                    reason="Auto compaction of Delta Lake tables is only supported "
                           "on Apache Spark 3.5.3+")
@pytest.mark.parametrize("enable_deletion_vectors", deletion_vector_values, ids=idfn)
def test_auto_compact_min_num_files(spark_tmp_path, enable_deletion_vectors):
    """
    This test verifies that auto-compaction honours the minNumFiles setting.
    """
    from delta.tables import DeltaTable
    data_path = spark_tmp_path + "/AUTO_COMPACT_TEST_MIN_FILES"
    enable_auto_compaction_on_5 = {
        'spark.databricks.delta.autoCompact.enabled': 'true',  # Enable auto compaction.
        'spark.databricks.delta.autoCompact.minNumFiles': 5  # Num files before compaction.
    }

    # Minimum number of input files == 5.
    # If 4 files are written, there should be no OPTIMIZE.
    writer = write_to_delta(enable_deletion_vectors, num_writes=4)
    with_gpu_session(func=lambda spark: writer(spark, data_path),
                     conf=enable_auto_compaction_on_5)

    def verify_table_history_before_limit(spark):
        input_table = DeltaTable.forPath(spark, data_path)
        table_history = input_table.history()
        assert table_history.select("version", "operation").count() == 4, \
            "Expected 4 versions, 1 for each WRITE."
        assert table_history.select("version") \
                   .where("operation = 'OPTIMIZE'") \
                   .count() == 0, \
            "Expected 0 OPTIMIZE operations."
    with_cpu_session(verify_table_history_before_limit, {})

    # On the 5th file write, auto-OPTIMIZE should kick in.
    with_gpu_session(func=lambda spark: write_to_delta(enable_deletion_vectors, num_writes=1)(spark, data_path),
                     conf=enable_auto_compaction_on_5)

    def verify_table_history_after_limit(spark):
        input_table = DeltaTable.forPath(spark, data_path)
        table_history = input_table.history()
        assert table_history.select("version", "operation").count() == 6, \
            "Expected 6 versions, i.e. 5 WRITEs + 1 OPTIMIZE."
        assert table_history.select("version") \
                   .where("operation = 'OPTIMIZE'") \
                   .count() == 1, \
            "Expected 1 OPTIMIZE operations."
    with_cpu_session(verify_table_history_after_limit, {})
