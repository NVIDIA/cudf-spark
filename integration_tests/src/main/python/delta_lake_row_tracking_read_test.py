# Copyright (c) 2026, NVIDIA CORPORATION.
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

from asserts import (assert_cpu_and_gpu_are_equal_collect_with_capture,
                     assert_gpu_fallback_collect, collect_plan_nodes, plan_metric)
from delta_lake_utils import (ROW_TRACKING_COLUMN_NAME_KEYS, delta_meta_allow,
                              is_supported_oss_delta_lake_43)
from marks import allow_non_gpu, delta_lake, ignore_order
from parquet_test_utils import parquet_row_group_midpoints
from spark_session import with_cpu_session


pytestmark = [
    delta_lake,
    ignore_order(local=True),
    allow_non_gpu(*delta_meta_allow),
    pytest.mark.skipif(not is_supported_oss_delta_lake_43(),
                       reason="Requires open-source Delta Lake 4.3"),
]

_SPLIT_BYTES = 8192
_CONF = {
    "spark.rapids.sql.format.parquet.reader.type": "PERFILE",
    "spark.rapids.sql.reader.chunked": "false",
    "spark.rapids.sql.reader.batchSizeRows": "100",
    "spark.rapids.sql.metrics.level": "MODERATE",
    "spark.sql.files.maxPartitionBytes": str(_SPLIT_BYTES),
    "spark.sql.files.openCostInBytes": "0",
    "spark.databricks.delta.stats.skipping": "false",
}


@pytest.fixture
def row_tracking_table(spark_tmp_path):
    path = spark_tmp_path + "/delta"

    def setup(spark):
        spark.sql(f"""
            CREATE TABLE delta.`{path}`
                (id BIGINT, row_id BIGINT, base_row_id BIGINT, p INT)
            USING DELTA PARTITIONED BY (p)
            TBLPROPERTIES (delta.enableRowTracking = true, delta.enableDeletionVectors = true)
        """)
        jvm = spark.sparkContext._jvm
        delta = jvm.org.apache.spark.sql.delta
        log = delta.DeltaLog.forTable(spark._jsparkSession, path)
        operation = getattr(getattr(delta, "DeltaOperations$ManualUpdate$"), "MODULE$")
        properties = log.startTransaction().metadata().configuration()
        version_column, id_column = [properties.apply(key) for key in ROW_TRACKING_COLUMN_NAME_KEYS]
        hadoop_conf = spark.sparkContext._jsc.hadoopConfiguration()
        Path = jvm.org.apache.hadoop.fs.Path
        expected = {}
        row_groups = 0

        # Register hand-written Parquet files through Delta so it assigns the base IDs and
        # default commit versions. Keep one file with no tracking columns, one with mixed
        # values and nulls, one outside the filter range, and one empty file.
        for p, (start, end, stored) in enumerate([
                (0, 2048, False), (2048, 4096, True), (4096, 4608, False), (4608, 4608, False)]):
            data = spark.range(start, end, numPartitions=1).selectExpr(
                "id", "id + 100 AS row_id", "id + 200 AS base_row_id")
            if stored:
                data = data.selectExpr(
                    "*",
                    f"IF(id % 2 = 0, id ^ 2, NULL) AS `{id_column}`",
                    f"IF(id % 3 = 0, CAST(0 AS BIGINT), NULL) AS `{version_column}`")
            directory = f"input-{p}"
            data.write.option("parquet.block.size", 4096).option(
                "parquet.enable.dictionary", "false").option("compression", "uncompressed").parquet(
                    f"{path}/{directory}")
            parquet = Path(f"{path}/{directory}")
            fs = parquet.getFileSystem(hadoop_conf)
            files = list(fs.globStatus(Path(parquet, "*.parquet")))
            assert len(files) == 1
            file = files[0]
            relative = f"{directory}/{file.getPath().getName()}"
            midpoints = parquet_row_group_midpoints(spark, file.getPath().toString())
            row_groups += len(midpoints)
            if p == 0:
                assert len(midpoints) >= 3
                assert len({point // _SPLIT_BYTES for point in midpoints}) > 1
            elif start == end:
                assert not midpoints
            action = delta.actions.Action.fromJson(json.dumps({"add": {
                "path": relative, "partitionValues": {"p": str(p)}, "size": file.getLen(),
                "modificationTime": file.getModificationTime(), "dataChange": True,
                "stats": json.dumps({"numRecords": end - start}),
            }}))
            version = log.startTransaction().commit(jvm.PythonUtils.toSeq([action]), operation)
            add = spark.read.json(f"{path}/_delta_log/{version:020d}.json").where(
                "add IS NOT NULL").select("add").head().add
            for i in range(start, end):
                row_id = i ^ 2 if stored and i % 2 == 0 else add.baseRowId + i - start
                commit_version = 0 if stored and i % 3 == 0 else add.defaultRowCommitVersion
                expected[i] = (row_id, commit_version, p)

        return version, expected, row_groups

    version, expected, row_groups = with_cpu_session(setup)
    return path, version, expected, row_groups


def _read(spark, table):
    path, version, _, _ = table
    return spark.read.format("delta").option("versionAsOf", version).load(path)


@pytest.mark.parametrize("dv_pushdown", ["true", "false"])
def test_delta_row_tracking_perfile(row_tracking_table, dv_pushdown):
    _, _, expected, row_groups = row_tracking_table
    conf = dict(_CONF, **{
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": dv_pushdown,
    })
    tracking = ("_metadata.row_id AS tracking_id",
                "_metadata.row_commit_version AS tracking_version")
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: _read(spark, row_tracking_table).select("id", "row_id", "base_row_id", "p"),
        exist_classes="GpuFileSourceScanExec", non_exist_classes="FileSourceScanExec",
        conf=conf, require_non_empty=True)

    def assert_tracking_projection(_, gpu_plan):
        coalesces = 0
        for node in collect_plan_nodes(gpu_plan, include_wrapped=True):
            if node.getClass().getSimpleName() == "GpuProjectExec":
                roots = node.expressions()
                expressions = [roots.apply(i) for i in range(roots.size())]
                while expressions:
                    expr = expressions.pop()
                    coalesces += expr.getClass().getSimpleName() == "GpuCoalesce"
                    children = expr.children()
                    expressions.extend(children.apply(i) for i in range(children.size()))
        assert coalesces >= 2

    def assert_groups_skipped(cpu_plan, gpu_plan):
        assert_tracking_projection(cpu_plan, gpu_plan)
        scans = [node for node in collect_plan_nodes(gpu_plan, include_wrapped=True)
                 if node.getClass().getSimpleName() == "GpuFileSourceScanExec"]
        assert len(scans) == 1
        fetched = plan_metric(scans[0], "rowGroupsFetched")
        assert 0 < fetched < row_groups

    def filtered(spark):
        return _read(spark, row_tracking_table).where(
            "id BETWEEN 1200 AND 3500 AND id % 3 != 2").selectExpr("id", "p", *tracking)

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        filtered, exist_classes="GpuFileSourceScanExec", non_exist_classes="FileSourceScanExec",
        conf=conf, require_non_empty=True, gpu_plan_assertion=assert_groups_skipped)
    rows = with_cpu_session(lambda spark: filtered(spark).collect(), conf=conf)
    actual = {row.id: (row.tracking_id, row.tracking_version, row.p) for row in rows}
    assert actual == {i: values for i, values in expected.items()
                      if 1200 <= i <= 3500 and i % 3 != 2}

    def tracking_only(spark):
        return _read(spark, row_tracking_table).selectExpr(*tracking)

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        tracking_only, exist_classes="GpuFileSourceScanExec", non_exist_classes="FileSourceScanExec",
        conf=conf, require_non_empty=True, gpu_plan_assertion=assert_tracking_projection)
    all_tracking = with_cpu_session(lambda spark: tracking_only(spark).collect(), conf=conf)
    assert all(row.tracking_id is not None and row.tracking_version is not None
               for row in all_tracking)
    assert len({row.tracking_id for row in all_tracking}) == len(all_tracking) == len(expected)
    assert {(row.tracking_id, row.tracking_version) for row in all_tracking} == {
        (row_id, version) for row_id, version, _ in expected.values()}


@pytest.mark.parametrize("unsupported", ["file_path", "row_index", "chunked", "multithreaded"])
def test_delta_row_tracking_scan_fallback(row_tracking_table, unsupported):
    conf = dict(_CONF)
    columns = ["_metadata.row_id"]
    if unsupported in ("file_path", "row_index"):
        columns.append(f"_metadata.{unsupported}")
    elif unsupported == "chunked":
        conf["spark.rapids.sql.reader.chunked"] = "true"
    else:
        conf["spark.rapids.sql.format.parquet.reader.type"] = "MULTITHREADED"
    assert_gpu_fallback_collect(
        lambda spark: _read(spark, row_tracking_table).selectExpr(*columns),
        "FileSourceScanExec", conf=conf)
