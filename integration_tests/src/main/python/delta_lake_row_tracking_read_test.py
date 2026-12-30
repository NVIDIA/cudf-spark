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

from asserts import (assert_consistent_gpu_cpu_behavior,
                     assert_cpu_and_gpu_are_equal_collect_with_capture,
                     assert_gpu_fallback_collect, collect_plan_nodes, plan_metric)
from conftest import spark_jvm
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
_ROW_TRACKING_READ_ENABLED = "spark.cudf.sql.delta.rowTracking.read.enabled"
_CONF = {
    _ROW_TRACKING_READ_ENABLED: "true",
    "spark.rapids.sql.format.parquet.reader.type": "PERFILE",
    "spark.rapids.sql.reader.chunked": "false",
    "spark.rapids.sql.reader.batchSizeRows": "100",
    "spark.rapids.sql.metrics.level": "MODERATE",
    "spark.sql.files.maxPartitionBytes": str(_SPLIT_BYTES),
    "spark.sql.files.openCostInBytes": "0",
    "spark.databricks.delta.stats.skipping": "false",
}


@pytest.fixture
def row_tracking_table(spark_tmp_path, request):
    path = spark_tmp_path + "/delta"
    partitioned = getattr(request, "param", "partitioned") == "partitioned"
    partition_column = ", p INT" if partitioned else ""
    partition_clause = "PARTITIONED BY (p)" if partitioned else ""

    def setup(spark):
        spark.sql(f"""
            CREATE TABLE delta.`{path}`
                (id BIGINT, row_id BIGINT, base_row_id BIGINT,
                 row_commit_version BIGINT{partition_column})
            USING DELTA {partition_clause}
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
                "id", "id + 100 AS row_id", "id + 200 AS base_row_id",
                "id + 300 AS row_commit_version")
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
                "path": relative, "partitionValues": {"p": str(p)} if partitioned else {},
                "size": file.getLen(),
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


def _get_gpu_file_scan(plan):
    scans = [node for node in collect_plan_nodes(plan, include_wrapped=True)
             if node.getClass().getSimpleName() == "GpuFileSourceScanExec"]
    assert len(scans) == 1, plan
    return scans[0]


def test_delta_row_tracking_read_disabled_by_default(row_tracking_table):
    conf = dict(_CONF)
    del conf[_ROW_TRACKING_READ_ENABLED]

    assert_gpu_fallback_collect(
        lambda spark: _read(spark, row_tracking_table).select(
            "id", "_metadata.row_id", "_metadata.row_commit_version"),
        "FileSourceScanExec", conf=conf)


@pytest.mark.parametrize("dv_pushdown", ["true", "false"])
def test_delta_row_tracking_perfile(row_tracking_table, dv_pushdown):
    _, _, expected, row_groups = row_tracking_table
    conf = dict(_CONF, **{
        "spark.rapids.sql.delta.deletionVectors.predicatePushdown.enabled": dv_pushdown,
    })
    tracking = ("_metadata.row_id AS tracking_id",
                "_metadata.row_commit_version AS tracking_version")

    def assert_scan_format(gpu_plan, expected_formats):
        file_format = _get_gpu_file_scan(gpu_plan).relation().fileFormat()
        assert file_format.getClass().getSimpleName() in expected_formats

    def assert_ordinary_scan(_, gpu_plan):
        assert_scan_format(gpu_plan, {"GpuDelta4xParquetFileFormat", "GpuDeltaParquetFileFormat2"})

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        lambda spark: _read(spark, row_tracking_table).select("id", "row_id", "base_row_id", "p"),
        exist_classes="GpuFileSourceScanExec", non_exist_classes="FileSourceScanExec",
        conf=conf, require_non_empty=True, gpu_plan_assertion=assert_ordinary_scan)

    def assert_tracking_projection(_, gpu_plan):
        assert_scan_format(gpu_plan, {"GpuDelta43xRowTrackingRead"})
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
        fetched = plan_metric(_get_gpu_file_scan(gpu_plan), "rowGroupsFetched")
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


def test_delta_row_tracking_commit_version_only(row_tracking_table):
    _, _, expected, _ = row_tracking_table

    def query(spark):
        return _read(spark, row_tracking_table).select("_metadata.row_commit_version")

    def assert_commit_version_scan(_, gpu_plan):
        scan = _get_gpu_file_scan(gpu_plan)
        assert not scan.relation().partitionSchema().isEmpty()
        file_format = scan.relation().fileFormat()
        assert file_format.getClass().getSimpleName() == "GpuDelta43xRowTrackingRead"
        assert list(file_format.fileConstants().fieldNames()) == ["default_row_commit_version"]
        assert "_tmp_metadata_row_index" not in scan.requiredSchema().fieldNames()

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        query, exist_classes="GpuFileSourceScanExec", non_exist_classes="FileSourceScanExec",
        conf=_CONF, require_non_empty=True, gpu_plan_assertion=assert_commit_version_scan)
    rows = with_cpu_session(lambda spark: query(spark).collect(), conf=_CONF)
    assert sorted(row.row_commit_version for row in rows) == sorted(
        version for _, version, _ in expected.values())


@pytest.mark.parametrize("row_tracking_table", ["unpartitioned"], indirect=True)
def test_delta_row_tracking_unpartitioned(row_tracking_table):
    _, _, expected, _ = row_tracking_table

    def query(spark):
        return _read(spark, row_tracking_table).select(
            "id", "_metadata.row_id", "_metadata.row_commit_version")

    def assert_unpartitioned_scan(_, gpu_plan):
        scan = _get_gpu_file_scan(gpu_plan)
        assert scan.relation().partitionSchema().isEmpty()
        file_format = scan.relation().fileFormat()
        assert file_format.getClass().getSimpleName() == "GpuDelta43xRowTrackingRead"
        assert {"base_row_id", "default_row_commit_version"} <= set(
            file_format.fileConstants().fieldNames())
        assert "_tmp_metadata_row_index" in scan.requiredSchema().fieldNames()

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        query, exist_classes="GpuFileSourceScanExec", non_exist_classes="FileSourceScanExec",
        conf=_CONF, require_non_empty=True, gpu_plan_assertion=assert_unpartitioned_scan)
    rows = with_cpu_session(lambda spark: query(spark).collect(), conf=_CONF)
    assert sorted(tuple(row) for row in rows) == sorted(
        (i, row_id, version) for i, (row_id, version, _) in expected.items())


@pytest.mark.parametrize("field,expected_index", [("row_id", 0), ("row_commit_version", 1)])
def test_delta_row_tracking_predicate_fallback(row_tracking_table, field, expected_index):
    _, _, expected, _ = row_tracking_table
    value = expected[42][expected_index]

    def query(spark):
        return _read(spark, row_tracking_table).where(f"_metadata.{field} = {value}").selectExpr(
            "id", field, f"_metadata.{field} AS tracking_value")

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        query, exist_classes="FileSourceScanExec", non_exist_classes="GpuFileSourceScanExec",
        conf=_CONF, require_non_empty=True)


def test_delta_row_tracking_metadata_filter_not_pushed(row_tracking_table):
    def query(spark):
        return _read(spark, row_tracking_table).where("id = 0").selectExpr(
            "id", "base_row_id", "_metadata.row_id", "_metadata.row_commit_version")

    def check_pushdown(_cpu_plan, gpu_plan):
        scan = _get_gpu_file_scan(gpu_plan)
        assert scan.relation().fileFormat().getClass().getSimpleName() == "GpuDelta43xRowTrackingRead"
        pushed = scan.metadata().apply("PushedFilters")
        assert "EqualTo(id,0)" in pushed

        # Delta resolves tracking predicates through coalesce, so they do not exercise
        # name-based Parquet translation. Inject a simple metadata predicate into an
        # eligible scan. Its name collides with the table's base_row_id column.
        jvm = spark_jvm()
        expressions = jvm.org.apache.spark.sql.catalyst.expressions
        output = scan.output()
        metadata_attr = next(
            attr for attr in (output.apply(i) for i in range(output.size()))
            if attr.name() == "base_row_id"
            and expressions.FileSourceMetadataAttribute.unapply(attr).isDefined())
        data_filters = scan.dataFilters()
        filters = [data_filters.apply(i) for i in range(data_filters.size())]
        id_filter = next(f for f in filters if f.getClass().getSimpleName() == "EqualTo")
        metadata_filter = expressions.EqualTo(metadata_attr, id_filter.right())
        scan_with_metadata_filter = scan.copy(
            scan.relation(), scan.originalOutput(), scan.requiredSchema(), scan.partitionFilters(),
            scan.optionalBucketSet(), scan.optionalNumCoalescedBuckets(),
            jvm.PythonUtils.toSeq(filters + [metadata_filter]), scan.tableIdentifier(),
            scan.disableBucketedScan(), scan.queryUsesInputFile(), scan.requiredPartitionSchema(),
            scan.queryUsesInputFileName(), scan.rapidsConf(), scan.partitionPlanningScan())
        assert scan_with_metadata_filter.metadata().apply("PushedFilters") == pushed

    assert_cpu_and_gpu_are_equal_collect_with_capture(
        query, conf=_CONF, require_non_empty=True, gpu_plan_assertion=check_pushdown)


def test_delta_row_tracking_rejects_reserved_row_index_column(spark_tmp_path):
    path = spark_tmp_path + "/delta"
    row_index_column = "_tmp_metadata_row_index"

    def setup(spark):
        (spark.range(1, numPartitions=1).toDF(row_index_column).write.format("delta")
         .option("delta.enableRowTracking", "true")
         .option("delta.enableDeletionVectors", "false")
         .save(path))

    with_cpu_session(setup)

    def query(spark):
        return (spark.read.format("delta").load(path)
                .select(row_index_column, "_metadata.row_id").collect())

    assert_consistent_gpu_cpu_behavior(
        query, conf=_CONF,
        error_message=f"{row_index_column} is a reserved column name that cannot be read "
        "in combination with _metadata.row_index column.")


@pytest.mark.parametrize("projection", ["_metadata", "_metadata.*"])
def test_delta_row_tracking_whole_metadata_fallback(row_tracking_table, projection):
    assert_gpu_fallback_collect(
        lambda spark: _read(spark, row_tracking_table).selectExpr(projection),
        "FileSourceScanExec", conf=_CONF)


@pytest.mark.parametrize("unsupported", [
    "file_path", "row_index", "chunked", "multithreaded", "auto", "coalescing",
])
def test_delta_row_tracking_scan_fallback(row_tracking_table, unsupported):
    conf = dict(_CONF)
    columns = ["_metadata.row_id"]
    if unsupported in ("file_path", "row_index"):
        columns.append(f"_metadata.{unsupported}")
    elif unsupported == "chunked":
        conf["spark.rapids.sql.reader.chunked"] = "true"
    else:
        conf["spark.rapids.sql.format.parquet.reader.type"] = unsupported.upper()
    assert_gpu_fallback_collect(
        lambda spark: _read(spark, row_tracking_table).selectExpr(*columns),
        "FileSourceScanExec", conf=conf)


def test_delta_row_tracking_range_sampling(row_tracking_table):
    def ordered(spark):
        return _read(spark, row_tracking_table).selectExpr("id", "_metadata.row_id").orderBy("id")

    def assert_boundary_scan(_, gpu_plan):
        boundary_scans = []
        for node in collect_plan_nodes(gpu_plan, include_wrapped=True):
            subqueries = node.subqueries().iterator()
            while subqueries.hasNext():
                plan = subqueries.next()
                if plan.getClass().getSimpleName() == "GpuRangeBoundaryExec":
                    boundary_scans.extend(child for child in collect_plan_nodes(plan)
                                          if child.getClass().getSimpleName() ==
                                          "GpuFileSourceScanExec")
        assert [list(scan.requiredSchema().fieldNames()) for scan in boundary_scans] == [["id"]]

    conf = dict(_CONF, **{
        "spark.cudf.sql.rangePartitioning.sampleKeysOnly": "true",
        "spark.sql.adaptive.enabled": "false",
        "spark.sql.shuffle.partitions": "4",
    })
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        ordered, exist_classes="GpuFileSourceScanExec", conf=conf,
        require_non_empty=True, gpu_plan_assertion=assert_boundary_scan)


@pytest.mark.parametrize("unsupported", ["active_deletion_vector", "column_mapping"])
def test_delta_row_tracking_table_fallback(spark_tmp_path, unsupported):
    path = spark_tmp_path + "/delta"
    has_dv = unsupported == "active_deletion_vector"

    def setup(spark):
        writer = spark.range(16, numPartitions=1).write.format("delta").option(
            "delta.enableRowTracking", "true").option("delta.enableDeletionVectors", has_dv)
        if not has_dv:
            writer = writer.option("delta.columnMapping.mode", "name")
        writer.save(path)
        if has_dv:
            spark.sql(f"DELETE FROM delta.`{path}` WHERE id = 0").collect()
            change = spark.sql(f"DESCRIBE HISTORY delta.`{path}` LIMIT 1").first()
            assert int(change.operationMetrics["numDeletionVectorsAdded"]) == 1
            return change.version
        else:
            files = spark.read.format("delta").load(path).inputFiles()
            assert "id" not in spark.read.parquet(*files).columns
            return 0

    version = with_cpu_session(setup, conf={
        "spark.databricks.delta.delete.deletionVectors.persistent": "true",
    })

    def query(spark):
        return spark.read.format("delta").option("versionAsOf", version).load(path).selectExpr(
            "id", "_metadata.row_id")

    conf = dict(_CONF, **{"spark.databricks.delta.stats.skipping": "true"})
    rows = with_cpu_session(lambda spark: query(spark).collect(), conf=conf)
    assert {tuple(row) for row in rows} == {(i, i) for i in range(int(has_dv), 16)}
    assert_gpu_fallback_collect(query, "FileSourceScanExec", conf=conf)


def test_delta_row_tracking_skipped_group_in_batch(row_tracking_table):
    _, _, expected, _ = row_tracking_table
    first, last = 0, max(i for i, values in expected.items() if values[2] == 0)

    def query(spark):
        return _read(spark, row_tracking_table).where(
            f"p = 0 AND id IN ({first}, {last})").selectExpr("id", "_metadata.row_id")

    def assert_groups_in_one_batch(_, gpu_plan):
        scans = [node for node in collect_plan_nodes(gpu_plan, include_wrapped=True)
                 if node.getClass().getSimpleName() == "GpuFileSourceScanExec"]
        assert len(scans) == 1
        assert plan_metric(scans[0], "rowGroupsFetched") == 2
        assert plan_metric(scans[0], "numOutputBatches") == 1

    # Partition p=0 has one file with at least three row groups. Keep the first and last
    # groups in the same split and batch and prune all groups between them.
    conf = dict(_CONF, **{
        "spark.sql.files.maxPartitionBytes": str(1024 * 1024),
        "spark.sql.files.minPartitionNum": "1",
        "spark.rapids.sql.reader.batchSizeRows": "4096",
    })
    rows = with_cpu_session(lambda spark: query(spark).collect(), conf=conf)
    assert {tuple(row) for row in rows} == {(i, expected[i][0]) for i in (first, last)}
    assert_cpu_and_gpu_are_equal_collect_with_capture(
        query, exist_classes="GpuFileSourceScanExec", conf=conf,
        require_non_empty=True, gpu_plan_assertion=assert_groups_in_one_batch)
