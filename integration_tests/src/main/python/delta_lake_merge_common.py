# Copyright (c) 2024-2026, NVIDIA CORPORATION.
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

import pyspark.sql.functions as f
import string
from pyspark.sql.types import *

from asserts import *
from data_gen import *
from delta_lake_utils import *
from spark_session import is_databricks_runtime

# Databricks changes the number of files being written, so we cannot compare logs
num_slices_to_test = [10] if is_databricks_runtime() else [1, 10]


# A MERGE target of 8 files of 1,000 rows each, where file g holds the rows of group g
# (id DIV 1000), so the groups of a file's rows tell which files a MERGE touched. `v` is 0 in
# every row, and `note` is NULL in group 4 only.
grouped_merge_target_files = 8


def grouped_merge_target(spark):
    # parallelize splits the rows evenly and in order over the slices, and each slice writes one
    # file. The columns are nullable, as the source's are, so the table has no NOT NULL
    # constraints for the MERGE to check.
    rows = [(key, key // 1000, True, 0, None if key // 1000 == 4 else str(key))
            for key in range(grouped_merge_target_files * 1000)]
    return spark.createDataFrame(
        spark.sparkContext.parallelize(rows, grouped_merge_target_files),
        "id INT, grp INT, is_current BOOLEAN, v INT, note STRING")


def grouped_merge_source(spark, key_ranges):
    """Source rows (id, grp, v) of a MERGE into `grouped_merge_target`: for each
    (first id, row count, v) of `key_ranges`, that many consecutive ids with that v."""
    return spark.createDataFrame(
        [(key, key // 1000, v) for first, count, v in key_ranges
         for key in range(first, first + count)],
        "id INT, grp INT, v INT")


# Clauses of MERGEs into `grouped_merge_target` t USING `grouped_merge_source` s.
touched_files_insert = ("WHEN NOT MATCHED THEN INSERT (id, grp, is_current, v, note) "
                        "VALUES (s.id, s.grp, true, s.v, NULL) ")
# Expires rows 2000..2009 of group 2.
touched_files_expire = ("WHEN NOT MATCHED BY SOURCE AND t.grp = 2 AND t.id < 2010 "
                        "THEN UPDATE SET t.is_current = false ")
# The target's v is 0: a source row with v = 1 takes this action, one with v = -1 or NULL does not.
touched_files_update_if_greater = "WHEN MATCHED AND s.v > t.v THEN UPDATE SET t.v = s.v "

# MERGEs into `grouped_merge_target` where file statistics on grp can skip files. Each entry has
# the merge condition, the clauses, the source key ranges (see `grouped_merge_source`), the
# groups with a changed row, the groups whose files remain after the GPU MERGE's skipping (the
# Databricks CPU MERGE does not skip by every NOT MATCHED BY SOURCE condition), and optionally the
# target's partition columns and more conf for the MERGE.
skipping_merges = {
    # Without WHEN MATCHED and WHEN NOT MATCHED clauses, only the files of rows that can take a
    # NOT MATCHED BY SOURCE action are read: groups 2 and 5.
    "not_matched_by_source_only": {
        "condition": "t.id = s.id",
        "clauses": "WHEN NOT MATCHED BY SOURCE AND t.grp = 2 AND t.id < 2010 THEN DELETE "
                   "WHEN NOT MATCHED BY SOURCE AND t.grp = 5 AND t.id < 5010 "
                   "THEN UPDATE SET t.is_current = false",
        "source": [(100, 10, 1)], "changed": [2, 5], "kept": [2, 5]},
    # The files whose rows can match (group 0) or take the NOT MATCHED BY SOURCE action (group 2).
    "target_only_condition": {
        "condition": "t.id = s.id AND t.grp = 0",
        "clauses": "WHEN MATCHED THEN UPDATE SET t.v = s.v " + touched_files_insert +
                   touched_files_expire,
        "source": [(100, 10, 1), (3000, 5, 1), (9000, 5, 1)], "changed": [0, 2], "kept": [0, 2]},
    # Statistics cannot tell which files hold the rows of the NOT MATCHED BY SOURCE condition, so
    # every file stays.
    "unskippable_not_matched_by_source": {
        "condition": "t.id = s.id AND t.grp = 0",
        "clauses": "WHEN MATCHED THEN UPDATE SET t.v = s.v "
                   "WHEN NOT MATCHED BY SOURCE AND t.id % 1000 < 10 "
                   "THEN UPDATE SET t.is_current = false",
        "source": [(100, 10, 1)], "changed": list(range(grouped_merge_target_files)),
        "kept": list(range(grouped_merge_target_files))},
    # An unconditional NOT MATCHED BY SOURCE clause acts on every target row without a match, so
    # no file can be skipped, whatever the condition of the clause before it.
    "unconditional_not_matched_by_source": {
        "condition": "t.id = s.id",
        "clauses": "WHEN NOT MATCHED BY SOURCE AND t.grp = 2 AND t.id < 2010 THEN DELETE "
                   "WHEN NOT MATCHED BY SOURCE THEN UPDATE SET t.is_current = false",
        "source": [(100, 10, 1)], "changed": list(range(grouped_merge_target_files)),
        "kept": list(range(grouped_merge_target_files))},
    # In a table partitioned by grp, the NOT MATCHED BY SOURCE condition on the partition column
    # leaves group 5, and the target-only merge condition group 0.
    "partition_not_matched_by_source": {
        "condition": "t.id = s.id AND t.grp = 0",
        "clauses": "WHEN MATCHED THEN UPDATE SET t.v = s.v "
                   "WHEN NOT MATCHED BY SOURCE AND t.grp = 5 THEN UPDATE SET t.is_current = false",
        "source": [(100, 10, 1)], "changed": [0, 5], "kept": [0, 5],
        "partition_columns": ["grp"]},
    # In a table partitioned by grp, the NOT MATCHED BY SOURCE condition ORs the partition column
    # and a data column. Statistics hold no partition column, so Delta cannot skip by that OR and
    # keeps every file. A MERGE that passed the two sides as separate filters would skip the file
    # of group 2 or of group 5 and leave its rows unchanged.
    "partition_or_data_not_matched_by_source": {
        "condition": "t.id = s.id",
        "clauses": "WHEN NOT MATCHED BY SOURCE AND (t.grp = 5 OR t.id BETWEEN 2000 AND 2009) "
                   "THEN UPDATE SET t.is_current = false",
        "source": [(100, 10, 1)], "changed": [2, 5],
        "kept": list(range(grouped_merge_target_files)), "partition_columns": ["grp"]},
    # No row is in group 99, so skipping leaves no file. Without an insert clause nothing changes:
    # the MERGE writes nothing, so it does not scan the source again, and failIfSourceChanged has
    # nothing to compare. Empty commits are recorded so that both MERGEs have history metrics.
    "no_file_left": {
        "condition": "t.id = s.id AND t.grp = 99",
        "clauses": "WHEN MATCHED THEN UPDATE SET t.v = s.v",
        "source": [(100, 10, 1)], "changed": [], "kept": [],
        "conf": {"spark.databricks.delta.merge.failIfSourceChanged": "true",
                 "spark.databricks.delta.skipRecordingEmptyCommits": "false"}},
    # As above, with an insert clause: every source row is inserted, and the second source scan
    # must count as many source rows as the first, which reads no target file.
    "no_file_left_insert": {
        "condition": "t.id = s.id AND t.grp = 99",
        "clauses": "WHEN MATCHED THEN UPDATE SET t.v = s.v " + touched_files_insert,
        "source": [(100, 10, 1), (9000, 5, 1)], "changed": [], "kept": [],
        "conf": {"spark.databricks.delta.merge.failIfSourceChanged": "true"}},
}


def merge_commits(spark, path):
    """The actions of each MERGE commit of the Delta table at `path`, in version order."""
    logs = read_delta_logs(spark, path + "/_delta_log/*.json")
    return [actions for _, actions in sorted(logs.items())
            if any(action.get("commitInfo", {}).get("operation") == "MERGE"
                   for action in actions)]


def run_capturing_plans(func, plans_out):
    """Runs `func`, on the CPU or the GPU, and appends the plans it executed to `plans_out`, also
    when it fails."""
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        try:
            result = func()
        except Exception:
            # Keep the plans of the failed run, but never let their capture replace its error: a
            # caller that needs them finds none.
            try:
                plans_out.extend(callback.getResultsWithTimeout(10000))
            except Exception:
                pass
            raise
        plans_out.extend(callback.getResultsWithTimeout(10000))
        return result
    finally:
        callback.endCapture()


def merge_outcome(run):
    """Runs `run` and returns ("succeeded", its result) or ("failed", its error as text)."""
    try:
        return "succeeded", run()
    except Exception as error:
        return "failed", make_exception_info(error).exconly()


# MERGEs of a source (k, v) into a target (k, code, v) whose clause conditions cast the target's
# `code` to INT, which fails under ANSI where `code` is not a number. Each entry has the target
# rows, which go to two files of three rows, the source rows and the clauses. Target rows 1 and
# 2, which source rows 1 and 2 match, are in different files.
#
# The NOT MATCHED BY SOURCE condition casts `code`, which is not a number in the target rows that
# the source matches. A matched row takes no NOT MATCHED BY SOURCE action, so its condition need
# not be evaluated.
_ansi_cast_nmbs_condition = "WHEN NOT MATCHED BY SOURCE AND CAST(t.code AS INT) > 0 THEN "
_ansi_cast_nmbs_between_condition = \
    "WHEN NOT MATCHED BY SOURCE AND CAST(t.code AS INT) BETWEEN 1 AND 10 THEN "
_ansi_cast_nmbs_target = [(1, "x1", 10), (3, "5", 30), (4, "0", 40),
                          (2, "x2", 20), (5, "7", 50), (6, "-1", 60)]
ansi_cast_nmbs_merges = {
    "nmbs_delete": (_ansi_cast_nmbs_target, [(1, 100), (2, 200)],
                    _ansi_cast_nmbs_condition + "DELETE"),
    "nmbs_update": (_ansi_cast_nmbs_target, [(1, 100), (2, 200)],
                    _ansi_cast_nmbs_condition + "UPDATE SET t.v = -1"),
    # With a WHEN MATCHED clause, discovery keeps the pairs and filters the joined rows otherwise.
    "matched_update_nmbs_delete": (
        _ansi_cast_nmbs_target, [(1, 100), (2, 200)],
        "WHEN MATCHED THEN UPDATE SET t.v = s.v " + _ansi_cast_nmbs_condition + "DELETE"),
    # Spark computes the input of BETWEEN once; under AND or OR it does so for every row, ahead
    # of the check that the row has no match.
    "nmbs_between_delete": (_ansi_cast_nmbs_target, [(1, 100), (2, 200)],
                            _ansi_cast_nmbs_between_condition + "DELETE"),
    # The GPU's common subexpression elimination can compute a cast written twice once for every
    # row under AND or OR.
    "nmbs_repeated_cast_delete": (
        _ansi_cast_nmbs_target, [(1, 100), (2, 200)],
        "WHEN NOT MATCHED BY SOURCE AND CAST(t.code AS INT) > 0 AND CAST(t.code AS INT) < 10 "
        "THEN DELETE"),
    "matched_update_nmbs_between_delete": (
        _ansi_cast_nmbs_target, [(1, 100), (2, 200)],
        "WHEN MATCHED THEN UPDATE SET t.v = s.v " + _ansi_cast_nmbs_between_condition + "DELETE"),
}
# The WHEN MATCHED condition casts `code`, which is a number in the target rows that the source
# matches and not one in the others. A row without a match takes no WHEN MATCHED action, so its
# condition need not be evaluated.
_ansi_cast_matched_update = "WHEN MATCHED AND CAST(t.code AS INT) > 0 THEN UPDATE SET t.v = s.v "
_ansi_cast_matched_target = [(1, "5", 10), (3, "x3", 30), (4, "x4", 40),
                             (2, "-1", 20), (5, "x5", 50), (6, "x6", 60)]
_ansi_cast_insert = "WHEN NOT MATCHED THEN INSERT (k, code, v) VALUES (s.k, 'new', s.v)"
ansi_cast_matched_merges = {
    "matched_cast_update": (_ansi_cast_matched_target, [(1, 100), (2, 200)],
                            _ansi_cast_matched_update),
    "matched_cast_update_nmbs_delete": (
        _ansi_cast_matched_target, [(1, 100), (2, 200)],
        _ansi_cast_matched_update + "WHEN NOT MATCHED BY SOURCE AND t.v > 45 THEN DELETE"),
    # Source rows 7 and 8 match nothing and are inserted.
    "matched_cast_update_insert": (_ansi_cast_matched_target,
                                   [(1, 100), (2, 200), (7, 700), (8, 800)],
                                   _ansi_cast_matched_update + _ansi_cast_insert),
    "matched_cast_insert_without_matches": (_ansi_cast_matched_target, [(7, 700), (8, 800)],
                                            _ansi_cast_matched_update + _ansi_cast_insert),
    # Target row 1 matches two source rows of which only one takes the action, so a copy-on-write
    # MERGE keeps one pair per target row with a window, which orders the joined rows by whether
    # they take a WHEN MATCHED action.
    "matched_cast_duplicates": (
        _ansi_cast_matched_target, [(1, 1), (1, 9), (2, 100)],
        "WHEN MATCHED AND CAST(t.code AS INT) > s.v THEN UPDATE SET t.v = s.v"),
    # As matched_cast_update_nmbs_delete and matched_cast_duplicates, with a condition that uses
    # the cast twice (see nmbs_between_delete and nmbs_repeated_cast_delete).
    "matched_between_update_nmbs_delete": (
        _ansi_cast_matched_target, [(1, 100), (2, 200)],
        "WHEN MATCHED AND CAST(t.code AS INT) BETWEEN -5 AND 10 THEN UPDATE SET t.v = s.v "
        "WHEN NOT MATCHED BY SOURCE AND t.v > 45 THEN DELETE"),
    "matched_between_duplicates": (
        _ansi_cast_matched_target, [(1, 1), (1, 9), (2, 100)],
        "WHEN MATCHED AND CAST(t.code AS INT) BETWEEN s.v AND 10 THEN UPDATE SET t.v = s.v"),
    "matched_repeated_cast_duplicates": (
        _ansi_cast_matched_target, [(1, 1), (1, 9), (2, 100)],
        "WHEN MATCHED AND CAST(t.code AS INT) > s.v AND CAST(t.code AS INT) < 10 "
        "THEN UPDATE SET t.v = s.v"),
    # A nondeterministic action value is computed before the merge processor, for the rows that
    # take the clause, which the condition decides.
    "matched_between_nondeterministic_update": (
        _ansi_cast_matched_target, [(1, 100), (2, 200)],
        "WHEN MATCHED AND CAST(t.code AS INT) BETWEEN -5 AND 10 "
        "THEN UPDATE SET t.v = s.v + CAST(rand() * 0 AS INT)"),
}
# The WHEN NOT MATCHED condition divides by zero for source row 1, which matches target row 1,
# and takes no WHEN NOT MATCHED action. Source rows 7 and 8 match nothing. With a WHEN MATCHED
# clause too, the Databricks CPU MERGE evaluates the condition for the matched source rows and
# fails, so there is no such kind here.
ansi_insert_condition_merges = {
    "inserts_divide": (
        _ansi_cast_matched_target, [(1, 100), (7, 700), (8, 800)],
        "WHEN NOT MATCHED AND 10 / (s.k - 1) > 0 THEN INSERT (k, code, v) VALUES (s.k, 'a', s.v) "
        "WHEN NOT MATCHED AND s.v > 750 THEN INSERT (k, code, v) VALUES (s.k, 'b', s.v)"),
}
ansi_cast_merges = dict(ansi_cast_nmbs_merges, **ansi_cast_matched_merges,
                        **ansi_insert_condition_merges)


def assert_ansi_cast_merge(spark_tmp_path, spark_tmp_table_factory, merge_kind, conf,
                           enable_deletion_vectors, expected_command, partition_columns=None):
    """Runs the MERGE `ansi_cast_merges[merge_kind]` under ANSI on the CPU and the GPU, running as
    `expected_command`. Without `partition_columns` the CPU MERGE succeeds, as it evaluates a
    clause's condition only for the rows that the clause applies to, and the GPU MERGE must
    succeed with the same result and table. With them, the MERGE may skip files by evaluating a
    condition on their partition values, and the GPU MERGE must have the CPU MERGE's outcome:
    the same result and table, or an invalid cast."""
    target_rows, source_rows, clauses = ansi_cast_merges[merge_kind]
    conf = copy_and_update(conf, {"spark.sql.ansi.enabled": "true"})
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()

    def dest_table_func(spark):
        return spark.createDataFrame(spark.sparkContext.parallelize(target_rows, 2),
                                     "k INT, code STRING, v INT")

    with_cpu_session(lambda spark: setup_delta_dest_tables(
        spark, data_path, dest_table_func, use_cdf=False,
        enable_deletion_vectors=enable_deletion_vectors, partition_columns=partition_columns),
        conf=conf)

    def do_merge(spark, path):
        spark.createDataFrame(source_rows, "k INT, v INT").createOrReplaceTempView(src_table)
        result = spark.sql(f"MERGE INTO delta.`{path}` t USING {src_table} s ON t.k = s.k " +
                           clauses).collect()
        table = read_delta_path(spark, path)
        return result + table.sort(*table.columns).collect()

    gpu_plans = []
    cpu = merge_outcome(lambda: with_cpu_session(
        lambda spark: do_merge(spark, data_path + "/CPU"), conf=conf))
    gpu = merge_outcome(lambda: run_capturing_plans(lambda: with_gpu_session(
        lambda spark: do_merge(spark, data_path + "/GPU"), conf=conf), gpu_plans))
    # A failed MERGE's error can carry a long Java stack trace, so only its start is shown.
    outcomes = f"CPU {cpu[0]}, GPU {gpu[0]}: CPU {str(cpu[1])[:1000]}, GPU {str(gpu[1])[:1000]}"
    if partition_columns and cpu[0] == "failed":
        assert gpu[0] == "failed" and all("CAST_INVALID_INPUT" in error
                                          for error in [cpu[1], gpu[1]]), outcomes
    else:
        assert cpu[0] == "succeeded" and gpu[0] == "succeeded", outcomes
        assert_equal(cpu[1], gpu[1])
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    assert any(callback.contains(plan, expected_command) for plan in gpu_plans), \
        f"The MERGE did not run as {expected_command}"


# A target that several source rows match: target rows (k, v, cur) and source rows
# (k, v, apply).
dup_match_target_rows = [(1, "a", True), (2, "b", True), (3, "c", True)]
dup_match_target_schema = "k INT, v STRING, cur BOOLEAN"
dup_match_source_schema = "k INT, v STRING, apply BOOLEAN"
# Duplicate matches of an unconditional DELETE are allowed. With CDF the GPU MERGE removes their
# duplicate change rows by target row ID, which must keep the pre and post images of the
# NOT MATCHED BY SOURCE UPDATE. Each entry has the source rows and the MERGE.
dup_match_delete_not_matched_by_source_merges = {
    "unconditional_delete_with_not_matched_by_source_update": (
        [(1, "x", True), (1, "y", False), (4, "d", True)],
        "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
        "WHEN MATCHED THEN DELETE "
        "WHEN NOT MATCHED BY SOURCE THEN UPDATE SET t.cur = false"),
    "unconditional_delete_insert_with_not_matched_by_source_update": (
        [(1, "x", True), (1, "y", False), (4, "d", True), (4, "e", True)],
        "MERGE INTO {dest_table} t USING {src_table} s ON t.k = s.k "
        "WHEN MATCHED THEN DELETE "
        "WHEN NOT MATCHED THEN INSERT (k, v, cur) VALUES (s.k, s.v, true) "
        "WHEN NOT MATCHED BY SOURCE THEN UPDATE SET t.cur = false"),
}


def make_df(spark, gen, num_slices):
    return three_col_df(spark, gen, SetValuesGen(StringType(), string.ascii_lowercase),
                        SetValuesGen(StringType(), string.ascii_uppercase), num_slices=num_slices)


def delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                         src_table_func, dest_table_func, merge_sql, check_func,
                         partition_columns=None):
    data_path = spark_tmp_path + "/DELTA_DATA"
    src_table = spark_tmp_table_factory.get()

    def setup_tables(spark):
        setup_delta_dest_tables(spark, data_path, dest_table_func, use_cdf, enable_deletion_vectors, partition_columns)
        src_table_func(spark).createOrReplaceTempView(src_table)

    def do_merge(spark, path):
        dest_table = spark_tmp_table_factory.get()
        read_delta_path(spark, path).createOrReplaceTempView(dest_table)
        return spark.sql(merge_sql.format(src_table=src_table, dest_table=dest_table)).collect()
    with_cpu_session(setup_tables)
    check_func(data_path, do_merge)

def assert_collect(do_merge, data_path, conf, expect_write=True,
                   expected_command="GpuMergeIntoCommand"):
    """
    Execute the do_merge function in both CPU and GPU sessions and compare the results.
    :param do_merge: A function that takes a Spark session and a path, performs a merge operation, and returns the result.
    :param data_path: The base path where CPU and GPU data are stored.
    :param conf: Configuration settings for the Spark sessions.
    :param expect_write: A boolean indicating whether to expect a write operation in the GPU session.
    :param expected_command: The GPU MERGE command class expected in the captured plan.
    """
    cpu_path = data_path + "/CPU"
    gpu_path = data_path + "/GPU"
    cpu_result = with_cpu_session(lambda spark: do_merge(spark, cpu_path), conf=conf)
    if expect_write:
        gpu_result = assert_rapids_delta_write(lambda spark: do_merge(spark, gpu_path),
                                               conf=conf, expected_command=expected_command)
    else:
        gpu_result = assert_rapids_gpu_merge_ran(
            lambda spark: do_merge(spark, gpu_path), conf=conf,
            expected_command=expected_command)
    assert_equal(cpu_result, gpu_result)

# This method is used for making sure ExecutedCommand fallsback for Spark 3.5.3
# It's defined as a global function because it's used by multiple tests.
def assert_fallback(fallback_class):
    def do_assert(do_merge, read_delta_path, data_path, conf):
        assert_gpu_fallback_write(do_merge, read_delta_path, data_path, fallback_class, conf = conf)
        pytest.xfail(reason="https://github.com/NVIDIA/spark-rapids/issues/12879")
    return do_assert

def assert_delta_sql_merge_collect(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                                   src_table_func, dest_table_func, merge_sql,
                                   compare_logs, assert_func=assert_collect, partition_columns=None, conf=None,
                                   expect_write=True):
    assert conf is not None, "conf must be set"
        
    def read_data(spark, path):
        read_func = read_delta_path_with_cdf if use_cdf else read_delta_path
        df = read_func(spark, path)
        return df.sort(df.columns)

    def checker(data_path, do_merge):
        cpu_path = data_path + "/CPU"
        gpu_path = data_path + "/GPU"
        # compare resulting dataframe from the merge operation (some older Spark versions return empty here)
        assert_func(do_merge, data_path, conf, expect_write=expect_write)
        # compare merged table data results, read both via CPU to make sure GPU write can be read by CPU
        cpu_result = with_cpu_session(lambda spark: read_data(spark, cpu_path).collect(), conf=conf)
        gpu_result = with_cpu_session(lambda spark: read_data(spark, gpu_path).collect(), conf=conf)
        assert_equal(cpu_result, gpu_result)
        # Using partition columns involves sorting, and there's no guarantees on the task
        # partitioning due to random sampling.
        if compare_logs and not partition_columns:
            with_cpu_session(lambda spark: assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path))
    delta_sql_merge_test(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                         src_table_func, dest_table_func, merge_sql, checker, partition_columns)


def do_test_delta_merge_not_match_insert_only(spark_tmp_path, spark_tmp_table_factory, table_ranges,
                                              use_cdf, enable_deletion_vectors, partition_columns, num_slices, compare_logs,
                                              conf, assert_func=assert_collect):
    src_range, dest_range = table_ranges
    src_table_func = lambda spark: make_df(spark, SetValuesGen(IntegerType(), src_range), num_slices)
    dest_table_func = lambda spark: make_df(spark, SetValuesGen(IntegerType(), dest_range), num_slices)
    merge_sql = "MERGE INTO {dest_table} USING {src_table} ON {dest_table}.a == {src_table}.a" \
                " WHEN NOT MATCHED THEN INSERT *"
    assert_delta_sql_merge_collect(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                                   src_table_func, dest_table_func, merge_sql, compare_logs, assert_func,
                                   partition_columns, conf=conf)


def do_test_delta_merge_match_delete_only(spark_tmp_path, spark_tmp_table_factory, table_ranges,
                                          use_cdf, enable_deletion_vectors, partition_columns, num_slices, compare_logs,
                                          conf, assert_func=assert_collect, expect_write=True):
    src_range, dest_range = table_ranges
    src_table_func = lambda spark: make_df(spark, SetValuesGen(IntegerType(), src_range), num_slices)
    dest_table_func = lambda spark: make_df(spark, SetValuesGen(IntegerType(), dest_range), num_slices)
    merge_sql = "MERGE INTO {dest_table} USING {src_table} ON {dest_table}.a == {src_table}.a" \
                " WHEN MATCHED THEN DELETE"
    assert_delta_sql_merge_collect(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                                   src_table_func, dest_table_func, merge_sql, compare_logs, assert_func,
                                   partition_columns, conf=conf, expect_write=expect_write)


def do_test_delta_merge_standard_upsert(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                                        num_slices, compare_logs, conf, assert_func=assert_collect):
    # Need to eliminate duplicate keys in the source table otherwise update semantics are ambiguous
    src_table_func = lambda spark: two_col_df(spark, int_gen, string_gen, num_slices=num_slices).groupBy("a").agg(f.max("b").alias("b"))
    dest_table_func = lambda spark: two_col_df(spark, int_gen, string_gen, seed=1, num_slices=num_slices)
    merge_sql = "MERGE INTO {dest_table} USING {src_table} ON {dest_table}.a == {src_table}.a" \
                " WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"
    assert_delta_sql_merge_collect(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                                   src_table_func, dest_table_func, merge_sql, compare_logs, assert_func,
                                   conf=conf)


def do_test_delta_merge_upsert_with_condition(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                                              merge_sql, num_slices, compare_logs, conf, assert_func=assert_collect):
    # Need to eliminate duplicate keys in the source table otherwise update semantics are ambiguous
    src_table_func = lambda spark: two_col_df(spark, int_gen, string_gen, num_slices=num_slices).groupBy("a").agg(f.max("b").alias("b"))
    dest_table_func = lambda spark: two_col_df(spark, int_gen, string_gen, seed=1, num_slices=num_slices)
    assert_delta_sql_merge_collect(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                                   src_table_func, dest_table_func, merge_sql, compare_logs, assert_func,
                                   conf=conf)


def do_test_delta_merge_upsert_with_unmatchable_match_condition(spark_tmp_path,
                                                                spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                                                                num_slices, compare_logs, conf, assert_func=assert_collect,
                                                                expect_write=True):
    # Need to eliminate duplicate keys in the source table otherwise update semantics are ambiguous
    src_table_func = lambda spark: two_col_df(spark, int_gen, string_gen, num_slices=num_slices).groupBy("a").agg(f.max("b").alias("b"))
    dest_table_func = lambda spark: two_col_df(spark, SetValuesGen(IntegerType(), range(100)), string_gen, seed=1, num_slices=num_slices)
    merge_sql = "MERGE INTO {dest_table} USING {src_table} ON {dest_table}.a == {src_table}.a" \
                " WHEN MATCHED AND {dest_table}.a > 100 THEN UPDATE SET *"
    assert_delta_sql_merge_collect(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                                   src_table_func, dest_table_func, merge_sql, compare_logs, assert_func,
                                   conf=conf, expect_write=expect_write)


def do_test_delta_merge_update_with_aggregation(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                                                conf, assert_func=assert_collect):
    # Need to eliminate duplicate keys in the source table otherwise update semantics are ambiguous
    src_table_func = lambda spark: spark.range(10).withColumn("x", f.col("id") + 1) \
        .select(f.col("id"), (f.col("x") + 1).alias("x")) \
        .drop_duplicates(["id"]) \
        .limit(10)
    dest_table_func = lambda spark: spark.range(5).withColumn("x", f.col("id") + 1)
    merge_sql = "MERGE INTO {dest_table} USING {src_table} ON {dest_table}.id == {src_table}.id" \
                " WHEN MATCHED THEN UPDATE SET {dest_table}.x = {src_table}.x + 2" \
                " WHEN NOT MATCHED AND {src_table}.x < 7 THEN INSERT *"

    assert_delta_sql_merge_collect(spark_tmp_path, spark_tmp_table_factory, use_cdf, enable_deletion_vectors,
                                   src_table_func, dest_table_func, merge_sql,
                                   compare_logs=False, assert_func=assert_func, conf=conf)
