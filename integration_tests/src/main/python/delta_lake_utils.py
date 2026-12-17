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

from functools import lru_cache
import json
import os.path
import pytest
import re
from pyspark.sql import Row

from spark_session import is_databricks122_or_later, supports_delta_lake_deletion_vectors, \
    is_databricks173_or_later, is_spark_353_or_later, is_spark_356_or_later, \
    is_spark_400_or_later, is_spark_local_mode, \
    with_cpu_session, with_gpu_session
from asserts import assert_equal, collect_plan_nodes
from conftest import get_non_gpu_allowed, is_databricks_runtime, spark_jvm

delta_meta_allow = [
    "DeserializeToObjectExec",
    "ShuffleExchangeExec",
    "FileSourceScanExec",
    "FilterExec",
    "MapPartitionsExec",
    "MapElementsExec",
    "ObjectHashAggregateExec",
    "ProjectExec",
    "SerializeFromObjectExec",
    "SortExec",
    "Add",
    "ScalaUDF",
    "And",
    "Subtract",
    "GetStructField",
    "Coalesce",
    "AssertNotNull",
    "Divide",
    "Cast",
    "CaseWhen",
    "GreaterThan",
    "LessThan",
    "KnownNotNull",
    "Or",
    "IsNull",
    "Not",
    "EqualTo",
    "CheckOverflowInTableWrite",
    "JsonToStructs"
]

if is_databricks173_or_later():
    # Databricks DV write/update paths can serialize Delta stats JSON on the CPU bridge.
    delta_meta_allow += ["StructsToJson", "CreateNamedStruct"]

delta_write = ["RapidsDeltaWrite"]


def set_delta_num_records(spark, target_path, num_records, log_version=0):
    """Rewrite the sole AddFile in a Delta log version with a controlled numRecords value."""
    log_path = target_path + f"/_delta_log/{log_version:020d}.json"
    log_files = spark.sparkContext.wholeTextFiles(log_path).collect()
    assert len(log_files) == 1, f"Expected one Delta log file at {log_path}"

    log_uri, contents = log_files[0]
    actions = [json.loads(line) for line in contents.splitlines()]
    add_actions = [action["add"] for action in actions if "add" in action]
    assert len(add_actions) == 1, f"Expected one AddFile action in {log_path}"
    stats = json.loads(add_actions[0]["stats"])
    stats["numRecords"] = num_records
    add_actions[0]["stats"] = json.dumps(stats, separators=(",", ":"))
    rewritten_contents = "\n".join(
        json.dumps(action, separators=(",", ":")) for action in actions) + "\n"

    jvm = spark.sparkContext._jvm
    hadoop_path = jvm.org.apache.hadoop.fs.Path(log_uri)
    fs = hadoop_path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    output = fs.create(hadoop_path, True)
    try:
        output.write(bytearray(rewritten_contents, "utf-8"))
    finally:
        output.close()
    jvm.org.apache.spark.sql.delta.DeltaLog.clearCache()


_SUPPORTED_OSS_DELTA_33_VERSIONS = ("3.3.0", "3.3.1", "3.3.2", "3.3.3")
_SUPPORTED_OSS_DELTA_43_VERSIONS = ("4.3.0", "4.3.1")
_DELTA_432_PATCH_RE = re.compile(r"\A4\.3\.2\.[0-9]+\Z")


@lru_cache(maxsize=1)
def _loaded_delta_lake_version():
    try:
        context_class_loader = (
            spark_jvm().java.lang.Thread.currentThread().getContextClassLoader())
        delta_log_class = context_class_loader.loadClass(
            "org.apache.spark.sql.delta.DeltaLog")
        return delta_log_class.getPackage().getImplementationVersion()
    except Exception:
        # Delta Lake is optional for most integration test runs.
        return None


def _is_delta_rtas_truncate_unsupported():
    if (is_databricks_runtime() or not is_spark_356_or_later()
            or is_spark_400_or_later()):
        return False
    version = _loaded_delta_lake_version()
    if version is None:
        return False
    parts = version.split("-", 1)[0].split(".")[:3]
    return tuple(int(part) for part in parts) < (3, 3, 3)


delta_rtas_truncate_skip = pytest.mark.skipif(
    _is_delta_rtas_truncate_unsupported(),
    reason="OSS Delta before 3.3.3 does not support staged-table truncate validation "
           "on Spark 3.5.6+: https://github.com/delta-io/delta/issues/4671")


def is_oss_delta_lake_24():
    return not is_databricks_runtime() and _loaded_delta_lake_version() == "2.4.0"


def is_oss_delta_lake_33():
    version = _loaded_delta_lake_version()
    return (not is_databricks_runtime()
            and isinstance(version, str) and version.startswith("3.3."))


def is_oss_delta_lake_40():
    return (not is_databricks_runtime()
            and _loaded_delta_lake_version() in ("4.0.0", "4.0.1"))


def is_oss_delta_lake_42():
    return not is_databricks_runtime() and _loaded_delta_lake_version() == "4.2.0"


def is_oss_delta_lake_41_or_42():
    return (not is_databricks_runtime()
            and _loaded_delta_lake_version() in ("4.1.0", "4.2.0"))


def is_oss_delta_lake_42_or_43():
    return is_oss_delta_lake_42() or is_supported_oss_delta_lake_43()


def is_supported_oss_delta_lake_43():
    if is_databricks_runtime():
        return False
    version = _loaded_delta_lake_version()
    return (version in _SUPPORTED_OSS_DELTA_43_VERSIONS
            or (isinstance(version, str) and bool(_DELTA_432_PATCH_RE.match(version))))


def is_oss_delta_lake_40_to_43():
    return is_oss_delta_lake_40() or is_oss_delta_lake_41_to_43()


def is_oss_delta_lake_41_to_43():
    return is_oss_delta_lake_41_or_42() or is_supported_oss_delta_lake_43()


def is_oss_delta_lake_33_to_43():
    version = _loaded_delta_lake_version()
    return (not is_databricks_runtime()
            and (version in _SUPPORTED_OSS_DELTA_33_VERSIONS
                 or is_oss_delta_lake_40_to_43()))


delta_reorg_xfail = pytest.mark.xfail(
    not is_databricks_runtime()
    and not is_spark_local_mode()
    and (_loaded_delta_lake_version() in ("4.0.1", "4.1.0", "4.2.0") or is_supported_oss_delta_lake_43()),
    reason="Delta Lake REORG in 4.0.1, 4.1.0, 4.2.0 and supported 4.3 releases calls "
           "SparkSession.active on executors in distributed mode: "
           "https://github.com/delta-io/delta/issues/7776")


# Parameterize Deletion Vectors only on runtimes that expose the feature in these tests.
def deletion_vector_values_with_xfail_reasons(enabled_xfail_reason=None, disabled_xfail_reason=None):
    # Always include the DV-disabled case. On supported Databricks runtimes it can be marked xfail
    # when the caller needs to document a runtime-specific expectation.
    if is_databricks_runtime() and disabled_xfail_reason is not None:
        enable_deletion_vector = [pytest.param(False, marks=pytest.mark.xfail(reason=disabled_xfail_reason))]
    else:
        enable_deletion_vector = [False]

    # Add the DV-enabled case on supported Databricks runtimes. This parameterizes the feature;
    # it does not imply every runtime has GPU DV scan coverage.
    if is_databricks_runtime():
        if enabled_xfail_reason is None:
            enable_deletion_vector.append(True)
        else:
            enable_deletion_vector.append(pytest.param(True, marks=pytest.mark.xfail(reason=enabled_xfail_reason)))

    return enable_deletion_vector


deletion_vector_values = deletion_vector_values_with_xfail_reasons()
# Persistent-DV DML coverage needs DBR 17.3+ or OSS Delta on Spark 3.5.3+.
dml_deletion_vector_values = [False]
if supports_delta_lake_deletion_vectors() and (
        is_databricks_runtime() or is_spark_353_or_later()):
    dml_deletion_vector_values.append(True)

delta_writes_enabled_conf = {"spark.rapids.sql.format.delta.write.enabled": "true"}

delta_row_tracking_dml_conf = {
    "spark.databricks.delta.optimizeWrite.enabled": "false",
    "spark.databricks.delta.autoCompact.enabled": "false"
}

# DB-17.3 serializes generated wide-schema rows into RDDScanExec task closures for these
# Delta write tests. The default 2048 rows can produce ~33 MB task bodies and OOM in
# TaskSetManager.prepareLaunchingTask. Keep this DB-17.3-only reduction visible until
# https://github.com/NVIDIA/spark-rapids/issues/14775 restores the normal 2048-row coverage.
delta_db173_wide_schema_gen_length = 128 if is_databricks173_or_later() else 2048

delta_write_fallback_allow = "ExecutedCommandExec,DataWritingCommandExec,WriteFilesExec,DeltaInvariantCheckerExec" if is_databricks122_or_later() else "ExecutedCommandExec"
delta_write_fallback_check = "DataWritingCommandExec" if is_databricks122_or_later() else "ExecutedCommandExec"

delta_optimized_write_fallback_allow = "ExecutedCommandExec,DataWritingCommandExec,DeltaOptimizedWriterExec,WriteFilesExec" if is_databricks122_or_later() else "ExecutedCommandExec"

def _fixup_operation_metrics(opm):
    """Update the specified operationMetrics node to facilitate log comparisons"""
    # note that we remove many byte metrics because number of bytes can vary
    # between CPU and GPU.
    metrics_to_remove = ["executionTimeMs", "numOutputBytes", "rewriteTimeMs", "scanTimeMs",
                         "numRemovedBytes", "numAddedBytes", "numTargetBytesAdded", "numTargetBytesInserted",
                         "numTargetBytesUpdated", "numTargetBytesRemoved", "materializeSourceTimeMs",
                         # For OPTIMIZE command, file size distribution can legitimately differ
                         # across CPU and GPU implementations. Ignore percentile and min/max metrics.
                         "p25FileSize", "p50FileSize", "p75FileSize", "minFileSize", "maxFileSize"]
    for k in metrics_to_remove:
        opm.pop(k, None)

TMP_TABLE_PATTERN=re.compile(r"tmp_table_\w+")
TMP_TABLE_PATH_PATTERN=re.compile(r"delta.`[^`]*`")
REF_ID_PATTERN=re.compile(r"#[0-9]+")
ROW_TRACKING_COLUMN_NAME_KEYS = (
    "delta.rowTracking.materializedRowCommitVersionColumnName",
    "delta.rowTracking.materializedRowIdColumnName")


def _normalize_row_tracking_column_names(properties):
    # DBR 17.3 can materialize row tracking column names with random UUIDs.
    # Preserve the presence of these properties while normalizing their values.
    changed = False
    for key in ROW_TRACKING_COLUMN_NAME_KEYS:
        if key in properties:
            properties[key] = key
            changed = True
    return changed


def _fixup_operation_parameters(opp):
    """Update the specified operationParameters node to facilitate log comparisons"""
    for key in ("predicate", "matchedPredicates", "notMatchedPredicates"):
        pred = opp.get(key)
        if pred:
            subbed = TMP_TABLE_PATTERN.sub("tmp_table", pred)
            subbed = TMP_TABLE_PATH_PATTERN.sub("tmp_table", subbed)
            opp[key] = REF_ID_PATTERN.sub("#refid", subbed)
    properties = opp.get("properties")
    if properties:
        try:
            properties_json = json.loads(properties)
        except ValueError:
            return
        if _normalize_row_tracking_column_names(properties_json):
            opp["properties"] = json.dumps(properties_json, sort_keys=True)

def _normalize_delta_history_row(row):
    row_dict = row.asDict(recursive=False)
    operation_metrics = row_dict.get("operationMetrics")
    if isinstance(operation_metrics, dict):
        operation_metrics = dict(operation_metrics)
        _fixup_operation_metrics(operation_metrics)
        row_dict["operationMetrics"] = operation_metrics
    operation_parameters = row_dict.get("operationParameters")
    if isinstance(operation_parameters, dict):
        operation_parameters = dict(operation_parameters)
        _fixup_operation_parameters(operation_parameters)
        row_dict["operationParameters"] = operation_parameters
    return Row(**row_dict)


def assert_delta_history_equal(conf, cpu_table, gpu_table, ignore_metrics=()):
    # Project all columns except for the `timestamp` column, which won't match between CPU and GPU.
    cols = ["version", "userId", "userName", "operation", "operationParameters", "job", "notebook",
            "clusterId", "readVersion", "isolationLevel", "isBlindAppend", "operationMetrics", "userMetadata"]
    cpu_history = with_cpu_session(lambda spark: spark.sql("DESCRIBE HISTORY {}".format(cpu_table))
                                   .select(cols).collect(), conf=conf)
    gpu_history = with_cpu_session(lambda spark: spark.sql("DESCRIBE HISTORY {}".format(gpu_table))
                                   .select(cols).collect(), conf=conf)
    cpu_history = [_normalize_delta_history_row(row) for row in cpu_history]
    gpu_history = [_normalize_delta_history_row(row) for row in gpu_history]
    # The normalized rows hold copies of the metrics maps, so dropping entries is local to the check.
    for row in cpu_history + gpu_history:
        if row["operationMetrics"]:
            for metric in ignore_metrics:
                row["operationMetrics"].pop(metric, None)
    assert_equal(cpu_history, gpu_history)


def assert_delta_log_json_equivalent(filename, c_json, g_json,
                                     liquid_metadata_id_maps=None):
    assert c_json.keys() == g_json.keys(), "Delta log {} has mismatched keys:\nCPU: {}\nGPU: {}".format(filename, c_json, g_json)
    if liquid_metadata_id_maps is None:
        liquid_metadata_id_maps = ({}, {})
    def fixup_path(d):
        """Modify the 'path' value to remove random IDs in the pathname"""
        parts = d["path"].split("-")
        d["path"] = "-".join(parts[0:1]) + ".".join(parts[-1].split(".")[-2:])
    def fixup_liquid_metadata_id(c_tags, g_tags):
        """Remap table-specific liquid IDs while retaining their grouping."""
        for tags, mapping in zip((c_tags, g_tags), liquid_metadata_id_maps):
            if "LIQUID_METADATA_ID" in tags:
                metadata_id = tags["LIQUID_METADATA_ID"]
                tags["LIQUID_METADATA_ID"] = mapping.setdefault(
                    metadata_id, "liquid-metadata-id-{}".format(len(mapping)))
    def del_keys(key_list, c_val, g_val):
        for key in key_list:
            c_val.pop(key, None)
            g_val.pop(key, None)
    def fixup_domain_metadata(d):
        """Normalize generated values in domainMetadata configuration."""
        if d.get("domain") == "com.databricks.liquid" and d.get("configuration"):
            configuration = json.loads(d["configuration"])
            for config_key in ("metadataId", "revisionId"):
                configuration.pop(config_key, None)
            d["configuration"] = json.dumps(configuration, sort_keys=True)
    def fixup_deletion_vector(c_val, g_val):
        # DV storage IDs and offsets are table-specific; compare stable descriptor fields.
        c_dv = c_val.get("deletionVector")
        g_dv = g_val.get("deletionVector")
        if c_dv and g_dv:
            del_keys(("pathOrInlineDv", "offset"), c_dv, g_dv)

    for key, c_val in c_json.items():
        g_val = g_json[key]
        # Strip out the values that are expected to be different
        c_tags = c_val.get("tags", {})
        g_tags = g_val.get("tags", {})
        fixup_liquid_metadata_id(c_tags, g_tags)
        del_keys(["INSERTION_TIME", "MAX_INSERTION_TIME", "MIN_INSERTION_TIME", "ZCUBE_ID",
                  "compactedInto", "optimizeCommandId"], c_tags, g_tags)
        if key == "metaData":
            assert c_val.keys() == g_val.keys(), "Delta log {} 'metaData' keys mismatch:\nCPU: {}\nGPU: {}".format(filename, c_val, g_val)
            del_keys(("createdTime", "id"), c_val, g_val)
            _normalize_row_tracking_column_names(c_val.get("configuration", {}))
            _normalize_row_tracking_column_names(g_val.get("configuration", {}))
        elif key == "add":
            assert c_val.keys() == g_val.keys(), "Delta log {} 'add' keys mismatch:\nCPU: {}\nGPU: {}".format(filename, c_val, g_val)
            del_keys(("modificationTime", "size"), c_val, g_val)
            fixup_deletion_vector(c_val, g_val)
            fixup_path(c_val)
            fixup_path(g_val)
        elif key == "cdc":
            assert c_val.keys() == g_val.keys(), "Delta log {} 'cdc' keys mismatch:\nCPU: {}\nGPU: {}".format(filename, c_val, g_val)
            del_keys(("size",), c_val, g_val)
            fixup_path(c_val)
            fixup_path(g_val)
        elif key == "commitInfo":
            assert c_val.keys() == g_val.keys(), "Delta log {} 'commitInfo' keys mismatch:\nCPU: {}\nGPU: {}".format(filename, c_val, g_val)
            del_keys(("timestamp", "txnId"), c_val, g_val)
            for v in c_val, g_val:
                _fixup_operation_metrics(v.get("operationMetrics", {}))
                _fixup_operation_parameters(v.get("operationParameters", {}))
        elif key == "domainMetadata":
            assert c_val.keys() == g_val.keys(), "Delta log {} 'domainMetadata' keys mismatch:\nCPU: {}\nGPU: {}".format(filename, c_val, g_val)
            fixup_domain_metadata(c_val)
            fixup_domain_metadata(g_val)
        elif key == "remove":
            assert c_val.keys() == g_val.keys(), "Delta log {} 'remove' keys mismatch:\nCPU: {}\nGPU: {}".format(filename, c_val, g_val)
            del_keys(("deletionTimestamp", "size"), c_val, g_val)
            fixup_deletion_vector(c_val, g_val)
            fixup_path(c_val)
            fixup_path(g_val)
        assert c_val == g_val, "Delta log {} is different at key '{}':\nCPU: {}\nGPU: {}".format(filename, key, c_val, g_val)

def _decode_jsons(json_data):
    """Decode the JSON records in a string"""
    jsons = []
    idx = 0
    decoder = json.JSONDecoder()
    while idx < len(json_data):
        js, idx = decoder.raw_decode(json_data, idx=idx)
        jsons.append(js)
        # Skip whitespace between records
        while idx < len(json_data) and json_data[idx].isspace():
            idx += 1
    # reorder to produce a consistent output for comparison
    def json_to_sort_key(j):
        keys = sorted(j.keys())
        stats = sorted([ v.get("stats", "") for v in j.values() ])
        paths = sorted([ v.get("path", "") for v in j.values() ])
        return ','.join(keys + stats + paths)
    jsons.sort(key=json_to_sort_key)
    return jsons

def read_delta_logs(spark, path):
    log_data = spark.sparkContext.wholeTextFiles(path).collect()
    return dict([(os.path.basename(x), _decode_jsons(y)) for x, y in log_data])

def assert_delta_logs_at_paths_equivalent(spark, cpu_path, gpu_path):
    cpu_log_data = spark.sparkContext.wholeTextFiles(cpu_path + "/_delta_log/*").collect()
    gpu_log_data = spark.sparkContext.wholeTextFiles(gpu_path + "/_delta_log/*").collect()
    assert len(cpu_log_data) == len(gpu_log_data), "Different number of Delta log files:\nCPU: {}\nGPU: {}".format(cpu_log_data, gpu_log_data)
    cpu_logs_data = [ (os.path.basename(x), y) for x, y in cpu_log_data if x.endswith(".json") ]
    gpu_logs_dict = dict([ (os.path.basename(x), y) for x, y in gpu_log_data if x.endswith(".json") ])
    # Keep ID equivalence consistent across the complete, chronological history.
    liquid_metadata_id_maps = ({}, {})
    for file, cpu_json_data in sorted(cpu_logs_data):
        gpu_json_data = gpu_logs_dict.get(file)
        assert gpu_json_data, "CPU Delta log file {} is missing from GPU Delta logs".format(file)
        cpu_jsons = _decode_jsons(cpu_json_data)
        gpu_jsons = _decode_jsons(gpu_json_data)
        assert len(cpu_jsons) == len(gpu_jsons), "Different line counts in {}:\nCPU: {}\nGPU: {}".format(file, cpu_json_data, gpu_json_data)
        for cpu_json, gpu_json in zip(cpu_jsons, gpu_jsons):
            assert_delta_log_json_equivalent(
                file, cpu_json, gpu_json, liquid_metadata_id_maps)

def assert_gpu_and_cpu_delta_logs_equivalent(spark, data_path):
    assert_delta_logs_at_paths_equivalent(spark, data_path + "/CPU", data_path + "/GPU")

def assert_delta_add_file_stats_present(spark, path):
    logs = read_delta_logs(spark, path + "/_delta_log/*.json")
    add_actions = [
        action["add"] for actions in logs.values() for action in actions if "add" in action
    ]
    assert len(add_actions) > 0, f"No AddFile actions found in {path}"
    for add in add_actions:
        assert add.get("stats"), f"Missing AddFile statistics in {path}: {add}"
        stats = json.loads(add["stats"])
        assert stats.get("numRecords", 0) > 0, \
            f"Invalid AddFile numRecords in {path}: {stats}"
        assert {"minValues", "maxValues", "nullCount"}.issubset(stats), \
            f"Incomplete AddFile statistics in {path}: {stats}"

def assert_gpu_and_cpu_latest_delta_log_equivalent(
        spark, data_path, ignore_random_add_file_prefix=False):
    cpu_logs = read_delta_logs(spark, data_path + "/CPU/_delta_log/*.json")
    gpu_logs = read_delta_logs(spark, data_path + "/GPU/_delta_log/*.json")
    assert len(cpu_logs) == len(gpu_logs), "Different number of Delta log JSON files:\nCPU: {}\nGPU: {}".format(
        sorted(cpu_logs.keys()), sorted(gpu_logs.keys()))
    latest_file = sorted(cpu_logs.keys())[-1]
    gpu_latest_file = sorted(gpu_logs.keys())[-1]
    assert latest_file == gpu_latest_file, \
        "Latest Delta log differs:\nCPU: {}\nGPU: {}".format(latest_file, gpu_latest_file)
    cpu_jsons = cpu_logs[latest_file]
    gpu_jsons = gpu_logs[latest_file]
    assert len(cpu_jsons) == len(gpu_jsons), "Different line counts in {}:\nCPU: {}\nGPU: {}".format(
        latest_file, cpu_jsons, gpu_jsons)
    liquid_metadata_id_maps = ({}, {})
    for cpu_json, gpu_json in zip(cpu_jsons, gpu_jsons):
        if ignore_random_add_file_prefix:
            for action in (cpu_json, gpu_json):
                if "add" in action:
                    assert not action["add"]["partitionValues"]
                    action["add"]["path"] = os.path.basename(action["add"]["path"])
        assert_delta_log_json_equivalent(
            latest_file, cpu_json, gpu_json, liquid_metadata_id_maps)

def read_delta_path(spark, path):
    return spark.read.format("delta").load(path)

def read_delta_path_with_cdf(spark, path, starting_version=0):
    df = spark.read.format("delta") \
        .option("readChangeFeed", "true").option("startingVersion", starting_version) \
        .load(path)
    assert "_change_type" in df.columns
    assert "_commit_version" in df.columns
    assert "_commit_timestamp" in df.columns
    # Drop the commit timestamp column since it will differ between CPU and GPU
    return df.drop("_commit_timestamp")

def assert_delta_non_data_changing_commit(spark, path, expected_file_actions):
    """Check a commit after initial inserts and return its timestamp-free CDF history."""
    logs = read_delta_logs(spark, path + "/_delta_log/*.json")
    latest_file = sorted(logs)[-1]
    version = int(latest_file.split(".")[0])
    assert version > 0, "Expected a new non-data-changing commit"
    actions = logs[latest_file]
    assert not any("cdc" in action for action in actions), "Unexpected CDC file"
    file_actions = [(kind, action[kind]) for action in actions
                    for kind in ("add", "remove") if kind in action]
    assert {kind for kind, _ in file_actions} == set(expected_file_actions)
    assert all(action["dataChange"] is False for _, action in file_actions)

    # Like Delta's CDCReaderSuite, only the initial inserts should appear in CDF.
    initial = spark.read.format("delta").option("versionAsOf", 0).load(path) \
        .selectExpr("*", "'insert' AS _change_type", "0L AS _commit_version")
    cdf = read_delta_path_with_cdf(spark, path)
    cdf_rows = cdf.sort(cdf.columns).collect()
    assert_equal(initial.sort(initial.columns).collect(), cdf_rows)
    commit_cdf = spark.read.format("delta").option("readChangeFeed", "true") \
        .option("startingVersion", version).option("endingVersion", version).load(path)
    assert commit_cdf.count() == 0, "Non-data-changing commit produced CDF rows"
    return cdf_rows


def schema_to_ddl(spark, schema):
    return spark.sparkContext._jvm.org.apache.spark.sql.types.DataType.fromJson(schema.json()).toDDL()

def setup_delta_dest_table(spark, path, dest_table_func, use_cdf, partition_columns=None, enable_deletion_vectors=False, options=None):
    dest_df = dest_table_func(spark)
    # append to SQL-created table
    writer = dest_df.write.format("delta").mode("append")
    ddl = schema_to_ddl(spark, dest_df.schema)
    table_properties = {}
    table_properties['delta.enableChangeDataFeed'] = str(use_cdf).lower()
    if supports_delta_lake_deletion_vectors():
        table_properties['delta.enableDeletionVectors'] = str(enable_deletion_vectors).lower()
    # if any table properties are specified then we need to use SQL to define the table
    sql_text = "CREATE TABLE delta.`{path}` ({ddl}) USING DELTA".format(path=path, ddl=ddl)
    if partition_columns:
        sql_text += " PARTITIONED BY ({})".format(",".join(partition_columns))
        writer = writer.partitionBy(*partition_columns)
    properties = ', '.join(key + ' = ' + value for key, value in table_properties.items())
    sql_text += " TBLPROPERTIES ({})".format(properties)
    if options:
        options_str = ', '.join(key + ' = ' + value for key, value in options.items())
        sql_text += f" OPTIONS ({options_str}) "
    spark.sql(sql_text)
    writer.save(path)

def setup_delta_dest_tables(spark, data_path, dest_table_func, use_cdf, enable_deletion_vectors, partition_columns=None):
    for name in ["CPU", "GPU"]:
        path = "{}/{}".format(data_path, name)
        setup_delta_dest_table(spark, path, dest_table_func, use_cdf, partition_columns, enable_deletion_vectors)

def setup_delta_row_tracking_dest_table(spark, path, dest_table_func,
                                        enable_deletion_vectors=False, partition_columns=None):
    dest_df = dest_table_func(spark)
    ddl = schema_to_ddl(spark, dest_df.schema)
    partitioning = f"PARTITIONED BY ({', '.join(partition_columns)}) " if partition_columns else ""
    spark.sql(f"CREATE TABLE delta.`{path}` ({ddl}) USING DELTA {partitioning}"
              "TBLPROPERTIES (delta.enableRowTracking = true, "
              f"delta.enableDeletionVectors = {str(enable_deletion_vectors).lower()})")
    dest_df.write.format("delta").mode("append").save(path)

def setup_delta_row_tracking_dest_tables(spark, data_path, dest_table_func,
                                         enable_deletion_vectors=False, partition_columns=None):
    for name in ["CPU", "GPU"]:
        path = "{}/{}".format(data_path, name)
        setup_delta_row_tracking_dest_table(
            spark, path, dest_table_func, enable_deletion_vectors, partition_columns)

def row_tracking_dml_test_df(spark):
    return spark.createDataFrame(
        [(1, "a", "x"), (2, "b", "x"), (3, "c", "x"), (4, "d", "x")],
        "a INT, b STRING, c STRING").coalesce(1)

def assert_delta_row_tracking_dml(spark_tmp_path, dml_sql, conf,
                                  dest_table_func=row_tracking_dml_test_df):
    data_path = spark_tmp_path + "/DELTA_DATA"
    with_cpu_session(lambda spark: setup_delta_row_tracking_dest_tables(
        spark, data_path, dest_table_func), conf=conf)

    cpu_path = data_path + "/CPU"
    gpu_path = data_path + "/GPU"
    cpu_result = with_cpu_session(lambda spark: spark.sql(dml_sql.format(path=cpu_path)).collect(),
                                  conf=conf)
    gpu_result = assert_rapids_delta_write(
        lambda spark: spark.sql(dml_sql.format(path=gpu_path)).collect(), conf=conf)
    assert_equal(cpu_result, gpu_result)

    def read_sorted_delta_path(spark, path):
        df = read_delta_path(spark, path)
        return df.sort(df.columns).collect()
    cpu_data = with_cpu_session(lambda spark: read_sorted_delta_path(spark, cpu_path), conf=conf)
    gpu_data = with_cpu_session(lambda spark: read_sorted_delta_path(spark, gpu_path), conf=conf)
    assert_equal(cpu_data, gpu_data)
    with_cpu_session(lambda spark: assert_gpu_and_cpu_latest_delta_log_equivalent(spark, data_path),
                     conf=conf)

def _assert_oss_delta_dv_metadata_joins(callback, captured_plans):
    """Allow CPU joins/exchanges only for Delta's table-state/touched-file metadata."""
    subquery_expression_class = spark_jvm().java.lang.Class.forName(
        "org.apache.spark.sql.execution.ExecSubqueryExpression")

    def children(node):
        result = node.children()
        nodes = [result.apply(i) for i in range(result.size())]
        name = node.getClass().getSimpleName()
        if not nodes and name == "AdaptiveSparkPlanExec":
            nodes.append(node.executedPlan())
        elif not nodes and name.endswith("QueryStageExec"):
            nodes.append(node.plan())
        elif not nodes and name in ("ReusedExchangeExec", "ReusedSubqueryExec"):
            nodes.append(node.child())
        return nodes

    def subquery_plans(node):
        def from_expression(expression):
            if subquery_expression_class.isInstance(expression):
                yield expression.plan()
            expression_children = expression.children()
            for i in range(expression_children.size()):
                yield from from_expression(expression_children.apply(i))

        expressions = node.expressions()
        for i in range(expressions.size()):
            yield from from_expression(expressions.apply(i))

    def physical_descendants(node):
        yield node
        for child in children(node):
            yield from physical_descendants(child)

    def descendants(node):
        yield node
        for child in children(node):
            yield from descendants(child)
        for subquery in subquery_plans(node):
            yield from descendants(subquery)

    def class_name(node):
        return node.getClass().getSimpleName()

    def check(node, in_metadata_broadcast=False):
        name = class_name(node)
        node_children = children(node)
        if name in ("BroadcastHashJoinExec", "SortMergeJoinExec"):
            assert len(node_children) == 2 and any(
                class_name(child) == "RDDScanExec" and
                "Delta Table State with Stats" in child.nodeName()
                for child in physical_descendants(node_children[0])), \
                "CPU join outside Delta table-state metadata"
            local_scans = [child for child in physical_descendants(node_children[1])
                           if class_name(child) == "LocalTableScanExec"]
            assert len(local_scans) == 1 and local_scans[0].output().size() == 1 and \
                local_scans[0].output().apply(0).name() == "path", \
                "Expected only touched-file paths on the metadata join's right side"
            if name == "BroadcastHashJoinExec":
                assert sum(class_name(child) == "BroadcastExchangeExec"
                           for child in physical_descendants(node_children[1])) == 1, \
                    "Expected one touched-file broadcast in Delta table-state metadata"
            check(node_children[0])
            check(node_children[1], in_metadata_broadcast=True)
            for subquery in subquery_plans(node):
                check(subquery)
            return
        if name == "BroadcastExchangeExec":
            local_scans = [child for child in physical_descendants(node)
                           if class_name(child) == "LocalTableScanExec"]
            assert in_metadata_broadcast and len(local_scans) == 1 and \
                local_scans[0].output().size() == 1 and \
                local_scans[0].output().apply(0).name() == "path", \
                "CPU broadcast exchange outside Delta touched-file metadata"
        for child in node_children:
            check(child, in_metadata_broadcast)
        for subquery in subquery_plans(node):
            check(subquery)

    for plan in captured_plans:
        check(plan)
        # Fail closed if a plan wrapper hides a broadcast from the child traversal.
        for class_to_check in ("BroadcastHashJoinExec", "SortMergeJoinExec", "BroadcastExchangeExec"):
            assert callback.contains(plan, class_to_check) == any(
                class_name(node) == class_to_check for node in descendants(plan)), \
                f"Could not inspect all {class_to_check} nodes in captured Delta plan"


def assert_delta_optimized_write(callback, plans, enabled, expected_partition_keys=None):
    """Check GPU optimized writes, including hash keys when supplied."""
    # Optimized-write exchanges are added after QueryExecution prepares the write stub.
    # Inspect the final writer tree, not an unrelated shuffle in an input/metadata query.
    writer_plans = [plan for plan in plans
                    if callback.contains(plan, "GpuRapidsDeltaWriteExec")]
    assert writer_plans, "No GPU Delta writer plan was captured"
    optimized_exchanges = [node for plan in writer_plans
                           for node in collect_plan_nodes(plan)
                           if node.getClass().getSimpleName() ==
                           "GpuOptimizeWriteExchangeExec"]
    assert bool(optimized_exchanges) == enabled, \
        "Delta write did not use the requested GPU optimized-write plan"
    for plan in writer_plans:
        for cls in ("DeltaOptimizedWriterExec", "OptimizeWriteExchangeExec"):
            assert not callback.didFallBack(plan, cls), \
                f"Delta optimized write used CPU {cls}"
    for exchange in optimized_exchanges:
        assert exchange.metrics().apply("numPartitions").value() > 0, \
            "GPU optimized-write exchange did not execute any partitions"
        if expected_partition_keys is not None:
            partitioning = exchange.partitioning()
            assert partitioning.getClass().getSimpleName() == "GpuHashPartitioning", \
                f"Expected GPU hash partitioning, got {partitioning}"
            keys = partitioning.expressions().iterator()
            actual_keys = set()
            while keys.hasNext():
                actual_keys.add(keys.next().name())
            assert actual_keys == expected_partition_keys, \
                f"Expected GPU optimized-write hash keys {sorted(expected_partition_keys)}, " \
                f"got {sorted(actual_keys)}"


def input_file_name_encodings(captured_plans):
    """
    For every GpuInputFileName in the captured GPU plans, whether it returns a DICTIONARY32
    column (True) or a STRING column that repeats the path on every row (False). Plan strings
    leave the encoding out, so it is read from the expressions.
    https://github.com/NVIDIA/cudf-spark/issues/13918
    """
    def scala_seq(seq):
        it = seq.iterator()
        while it.hasNext():
            yield it.next()

    encodings = []
    for plan in captured_plans:
        for node in collect_plan_nodes(plan, include_wrapped=True, deduplicate=True):
            pending = list(scala_seq(node.expressions()))
            while pending:
                expr = pending.pop()
                if expr.getClass().getSimpleName() == "GpuInputFileName":
                    encodings.append(expr.outputDictionary())
                pending.extend(scala_seq(expr.children()))
    return encodings


def assert_rapids_delta_write(
        do_test, conf, required_gpu_classes=delta_write, require_same_plan=False,
        forbidden_cpu_fallback_classes=None, require_non_empty=False,
        expected_command=None, expected_classes=None, captured_plans_out=None,
        check_metadata_broadcasts=False, plan_assertion=None):
    """
    Validates that a Delta write operation executed on the GPU produces the expected execution plans.
    This function starts a plan capture mechanism using the Spark JVM's ExecutionPlanCaptureCallback,
    runs the provided test function (`do_test`) within a GPU session, and collects the execution plans
    generated during the write operation. It then checks that each expected Delta write class is present
    in at least one captured plan.

    Parameters
    ----------
    do_test : callable
        A function that performs the Delta write operation to be validated.
    conf : dict
        A dictionary of configuration options to be passed to the GPU session.
    required_gpu_classes : list[str]
        GPU class names that must occur in the captured plans.
    require_same_plan : bool
        Whether all required GPU classes must occur in the same captured plan.
    forbidden_cpu_fallback_classes : list[str] or None
        CPU class names that must not be reported as falling back in any captured plan.
    require_non_empty : bool
        When true, require at least one captured plan. This is useful when a no-op is not valid
        evidence for the feature being tested.
    expected_command : str, optional
        Additional GPU command or execution class that must be present in a captured plan.
    expected_classes : iterable of str, optional
        Additional GPU plan classes that must be present in a captured plan.
    captured_plans_out : list, optional
        Append captured plans to this list for inspection of executed SQL metrics.
    check_metadata_broadcasts : bool
        Restrict allowed CPU joins/exchanges to Delta's table-state/touched-file metadata.
    plan_assertion : callable, optional
        Additional assertion called as plan_assertion(callback, captured_plans) after the
        standard checks. Supplying it also enables capture of final writer plans.

    Returns
    -------
    result : Any
        The result returned by the `do_test` function.
    """
    jvm = spark_jvm()
    callback = jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    if plan_assertion is None:
        callback.startCapture()
    else:
        callback.startCaptureWithWritePlans()
    try:
        result = with_gpu_session(do_test, conf=conf)
        captured_plans = callback.getResultsWithTimeout(10000)
        if captured_plans_out is not None:
            captured_plans_out.extend(captured_plans)
        if require_non_empty:
            assert len(captured_plans) > 0, "No execution plans captured for Delta write"
        if expected_command is not None:
            assert any(
                callback.contains(plan, expected_command) for plan in captured_plans), \
                f"{expected_command} is not found in any captured plan"
        if check_metadata_broadcasts or (
                expected_command and expected_command.startswith(
                    ("GpuMergeIntoCommand", "GpuDeleteCommand", "GpuUpdateCommand")) and
                "BroadcastHashJoinExec" in get_non_gpu_allowed() and
                is_oss_delta_lake_40_to_43()):
            # OSS Delta uses a CPU broadcast join to attach stats to the table-state
            # metadata during DV DML. Keep the allowance confined to that metadata query.
            _assert_oss_delta_dv_metadata_joins(callback, captured_plans)
        for cls in expected_classes or ():
            assert any(
                callback.contains(plan, cls) for plan in captured_plans), \
                f"{cls} is not found in any captured plan"
        # Some write functions are no-op. We may not capture any GPU plan.
        if require_same_plan:
            found = any(
                all(callback.contains(plan, cls) for cls in required_gpu_classes)
                for plan in captured_plans)
            assert found, \
                f"No captured plan contains all required GPU classes: {required_gpu_classes}"
        elif len(captured_plans) > 0:
            for cls in required_gpu_classes:
                found = False
                for plan in captured_plans:
                    found = callback.contains(plan, cls)
                    if found:
                        break
                assert found, f"{cls} is not found in any captured plan"
        for plan in captured_plans:
            for cls in forbidden_cpu_fallback_classes or []:
                assert not callback.didFallBack(plan, cls), \
                    f"Captured Delta write plan fell back to CPU {cls}"
        if plan_assertion is not None:
            plan_assertion(callback, captured_plans)
        return result
    finally:
        callback.endCapture()

def assert_db173_gpu_data_writing_command(
        do_test, conf, optimized_write, expected_atomic_gpu_class, aqe_enabled=None,
        expect_legacy_optimized_write=False):
    """Assert DBR 17.3 atomic staging and Delta data writing, including optimize-write scope."""
    if expect_legacy_optimized_write:
        assert optimized_write and aqe_enabled is False, \
            "Legacy optimized write is expected only when optimized write is on and AQE is off"
    jvm = spark_jvm()
    callback = jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        result = with_gpu_session(do_test, conf=conf)
        captured_plans = callback.getResultsWithTimeout(10000)
        assert len(captured_plans) > 0, "No execution plans captured for Delta write"
        required_classes = ["GpuDataWritingCommandExec", "GpuWriteFilesExec"]
        matching_plans = [
            plan for plan in captured_plans
            if all(callback.contains(plan, cls) for cls in required_classes)
        ]
        assert len(matching_plans) > 0, \
            f"No captured plan contains all of {required_classes}"
        assert any(
            callback.contains(plan, expected_atomic_gpu_class)
            for plan in captured_plans
        ), f"{expected_atomic_gpu_class} is not found in the captured atomic write plans"

        gpu_optimized_write = "GpuShuffleExchangeExec"
        cpu_optimized_write = "ShuffleExchangeExec"
        optimized_write_origin = "DELTA_OPTIMIZED_WRITE"
        all_gpu_optimized_plans = [
            plan for plan in captured_plans
            if callback.containsShuffleExchangeWithOrigin(
                plan, gpu_optimized_write, optimized_write_origin)
        ]
        write_gpu_optimized_plans = [
            plan for plan in matching_plans
            if callback.containsShuffleExchangeWithOrigin(
                plan, gpu_optimized_write, optimized_write_origin)
        ]
        cpu_optimized_plans = [
            plan for plan in captured_plans
            if callback.containsShuffleExchangeWithOrigin(
                plan, cpu_optimized_write, optimized_write_origin)
        ]
        legacy_optimized_plans = [
            plan for plan in captured_plans
            if callback.didFallBack(plan, "DeltaOptimizedWriterExec")
        ]
        if expect_legacy_optimized_write:
            assert legacy_optimized_plans, \
                "DBR non-AQE DeltaOptimizedWriterExec was not captured"
            assert not all_gpu_optimized_plans and not cpu_optimized_plans, \
                f"Legacy optimized write unexpectedly used {optimized_write_origin}"
        elif optimized_write:
            assert write_gpu_optimized_plans, \
                f"{gpu_optimized_write} is not found for {optimized_write_origin}"
            assert not legacy_optimized_plans, \
                "AQE optimized write unexpectedly used DeltaOptimizedWriterExec"
        else:
            assert not all_gpu_optimized_plans and not cpu_optimized_plans \
                and not legacy_optimized_plans, \
                "Optimize write is disabled but an optimized-write plan was captured"
        assert not cpu_optimized_plans, \
            f"DBR {optimized_write_origin} shuffle remained on CPU"
        # AQE only produces a final adaptive write plan when optimized write inserts its shuffle.
        if aqe_enabled and optimized_write:
            final_adaptive_write_plans = [
                plan for plan in matching_plans
                if callback.containsFinalAdaptivePlan(plan)
            ]
            assert final_adaptive_write_plans, \
                "AQE is enabled but no final adaptive Delta write plan was captured"
            if optimized_write:
                assert any(
                    callback.containsShuffleQueryStageWithExchangeOrigin(
                        plan, gpu_optimized_write, optimized_write_origin)
                    for plan in final_adaptive_write_plans
                ), (f"AQE is enabled but no final adaptive Delta write plan contains a GPU "
                    f"{optimized_write_origin} shuffle query stage")

        for plan in captured_plans:
            for cpu_class in ["DataWritingCommandExec", "WriteFilesExec"]:
                assert not callback.didFallBack(plan, cpu_class), \
                    f"Captured GPU Delta write also contains CPU {cpu_class}"
            for cpu_atomic_class in [
                    "AtomicCreateTableAsSelectExec", "AtomicReplaceTableAsSelectExec"]:
                assert not callback.didFallBack(plan, cpu_atomic_class), \
                    f"Captured Delta write contains CPU {cpu_atomic_class}"
        return result
    finally:
        callback.endCapture()


def assert_rapids_gpu_merge_ran(do_test, conf, expected_command="GpuMergeIntoCommand"):
    """Runs a Delta MERGE and asserts that the GPU command did not fall back."""
    return assert_rapids_delta_write(
        do_test, conf, required_gpu_classes=[], expected_command=expected_command)


def assert_rapids_gpu_delete_ran(do_test, conf):
    """
    Runs a Delta DELETE on the GPU and asserts the GpuDeleteCommand actually executed
    (i.e. the command did not fall back to CPU). Unlike assert_rapids_delta_write, this
    does not require a write plan, so it works for metadata-only/whole-table deletes that
    remove files via Delta metadata without writing any data files.
    """
    jvm = spark_jvm()
    callback = jvm.org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        result = with_gpu_session(do_test, conf=conf)
        captured_plans = callback.getResultsWithTimeout(10000)
        assert any(callback.contains(plan, "GpuDeleteCommand") for plan in captured_plans), \
            "GpuDeleteCommand not found in any captured plan; DELETE may have fallen back to CPU"
        return result
    finally:
        callback.endCapture()


_UTC_TIMESTAMP_PARTITION_CONF = "spark.databricks.delta.write.utcTimestampPartitionValues"


def create_timestamp_partitioned_table(spark, path):
    """Creates an empty `(id LONG, ts TIMESTAMP)` Delta table partitioned by `ts`."""
    spark.sql(f"""
        CREATE TABLE delta.`{path}` (id LONG, ts TIMESTAMP)
        USING DELTA
        TBLPROPERTIES ('delta.enableDeletionVectors' = 'false')
        PARTITIONED BY (ts)
    """)


def insert_timestamp_partition_row(spark, path, row_id, write_utc_partition_values, ts_literal):
    """
    Inserts one row, writing the partition value either as a UTC ISO string
    (`write_utc_partition_values` true) or as a session-time-zone local string (false), so
    logically equal timestamps get different raw partition strings in the Delta log.
    """
    previous_value = spark.conf.get(_UTC_TIMESTAMP_PARTITION_CONF, None)
    try:
        spark.conf.set(_UTC_TIMESTAMP_PARTITION_CONF, str(write_utc_partition_values).lower())
        spark.sql(f"INSERT INTO delta.`{path}` VALUES ({row_id}, '{ts_literal}')")
    finally:
        if previous_value is None:
            spark.conf.unset(_UTC_TIMESTAMP_PARTITION_CONF)
        else:
            spark.conf.set(_UTC_TIMESTAMP_PARTITION_CONF, previous_value)


def get_raw_timestamp_partition_values(spark, path):
    """
    Returns the distinct raw `ts` partition strings of every AddFile in the whole Delta log
    history, including files that were later removed.
    """
    return {r[0] for r in spark.read.json(path + "/_delta_log/*.json")
            .where("add IS NOT NULL").selectExpr("add.partitionValues.ts").collect()}
