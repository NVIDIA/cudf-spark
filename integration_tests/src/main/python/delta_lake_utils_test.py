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
from types import SimpleNamespace

import pytest
from pyspark.sql import Row

import delta_lake_utils
from delta_lake_utils import (_normalize_delta_history_row,
                              assert_delta_history_equal,
                              assert_delta_logs_at_paths_equivalent)


@pytest.mark.parametrize("cpu_ids,gpu_ids,should_match", [
    (("cpu-a", "cpu-a"), ("gpu-x", "gpu-x"), True),
    (("cpu-a", "cpu-b"), ("gpu-x", "gpu-y"), True),
    (("cpu-a", "cpu-a"), ("gpu-x", "gpu-y"), False),
    (("cpu-a", "cpu-b"), ("gpu-x", "gpu-x"), False),
])
def test_delta_log_liquid_metadata_ids_preserve_history_grouping(
        cpu_ids, gpu_ids, should_match):
    def logs(table, metadata_ids):
        return [
            (f"{table}/_delta_log/{version:020d}.json", json.dumps({
                "add": {
                    "path": f"part-{table}-{version}.parquet",
                    "tags": {"LIQUID_METADATA_ID": metadata_id},
                }}))
            for version, metadata_id in enumerate(metadata_ids)
        ]

    histories = {
        # wholeTextFiles does not guarantee chronological enumeration.
        "CPU/_delta_log/*": list(reversed(logs("CPU", cpu_ids))),
        "GPU/_delta_log/*": logs("GPU", gpu_ids),
    }
    spark = SimpleNamespace(sparkContext=SimpleNamespace(
        wholeTextFiles=lambda path: SimpleNamespace(collect=lambda: histories[path])))

    if should_match:
        assert_delta_logs_at_paths_equivalent(spark, "CPU", "GPU")
    else:
        with pytest.raises(AssertionError, match="LIQUID_METADATA_ID"):
            assert_delta_logs_at_paths_equivalent(spark, "CPU", "GPU")


def test_normalize_delta_history_row_strips_volatile_metrics_and_normalizes_params():
    properties = json.dumps({
        "delta.rowTracking.materializedRowIdColumnName": "row-id-cpu-uuid",
        "delta.rowTracking.materializedRowCommitVersionColumnName": "row-commit-cpu-uuid",
        "delta.enableDeletionVectors": "false",
    })
    row = Row(
        version=0,
        userId="user@example.com",
        userName="user",
        operation="WRITE",
        operationParameters={
            "predicate": "(tmp_table_123.id = #42)",
            "properties": properties,
        },
        job=Row(jobId="job-1", jobName="job", jobRunId="run-1",
                jobOwner="owner", workspaceId="ws", jobParams=None, jobTags=None),
        notebook=Row(notebookId="notebook-1"),
        clusterId="cluster-1",
        readVersion=0,
        isolationLevel="SnapshotIsolation",
        isBlindAppend=True,
        operationMetrics={
            "numOutputBytes": "28501916",
            "executionTimeMs": "1234",
            "numFiles": "1",
            "numOutputRows": "2048",
        },
        userMetadata=None,
    )

    normalized = _normalize_delta_history_row(row)

    assert type(normalized) is Row
    assert normalized.__fields__ == row.__fields__
    # The fixup copies the maps, so the collected row is left untouched.
    assert row["operationMetrics"]["numOutputBytes"] == "28501916"
    assert row["operationParameters"]["predicate"] == "(tmp_table_123.id = #42)"
    assert json.loads(row["operationParameters"]["properties"])[
        "delta.rowTracking.materializedRowIdColumnName"] == "row-id-cpu-uuid"
    assert normalized["operationMetrics"] == {"numFiles": "1", "numOutputRows": "2048"}
    assert normalized["operationParameters"]["predicate"] == "(tmp_table.id = #refid)"
    normalized_properties = json.loads(normalized["operationParameters"]["properties"])
    assert normalized_properties["delta.rowTracking.materializedRowIdColumnName"] == \
        "delta.rowTracking.materializedRowIdColumnName"
    assert normalized_properties["delta.rowTracking.materializedRowCommitVersionColumnName"] == \
        "delta.rowTracking.materializedRowCommitVersionColumnName"
    assert normalized_properties["delta.enableDeletionVectors"] == "false"
    assert isinstance(normalized["job"], Row)
    assert normalized["job"] == row["job"]
    assert isinstance(normalized["notebook"], Row)
    assert normalized["notebook"] == row["notebook"]


def test_normalize_delta_history_row_preserves_none_maps():
    row = Row(
        version=0, userId=None, userName=None, operation="WRITE",
        operationParameters=None, job=None, notebook=None, clusterId=None,
        readVersion=None, isolationLevel=None, isBlindAppend=None,
        operationMetrics=None, userMetadata=None)

    normalized = _normalize_delta_history_row(row)

    assert normalized["operationMetrics"] is None
    assert normalized["operationParameters"] is None


def test_assert_delta_history_equal_normalizes_cpu_and_gpu_history(monkeypatch):
    def history_row(num_output_bytes, execution_time_ms, table_name, ref_id,
                    num_output_rows="2048"):
        properties = {
            "delta.rowTracking.materializedRowIdColumnName":
                "row-id-{}-uuid".format(table_name),
            "delta.rowTracking.materializedRowCommitVersionColumnName":
                "row-commit-{}-uuid".format(table_name),
            "delta.enableDeletionVectors": "false",
        }
        return Row(
            version=0, userId="user", userName="user", operation="WRITE",
            operationParameters={
                "predicate": "(tmp_table_{}.id = #{})".format(table_name, ref_id),
                "properties": json.dumps(properties),
            },
            job=Row(jobId="job-1"), notebook=Row(notebookId="notebook-1"),
            clusterId="cluster-1", readVersion=0,
            isolationLevel="SnapshotIsolation", isBlindAppend=True,
            operationMetrics={
                "numOutputBytes": num_output_bytes,
                "executionTimeMs": execution_time_ms,
                "numFiles": "1",
                "numOutputRows": num_output_rows,
            },
            userMetadata=None)

    tables = {}

    class _FakeQuery:
        def __init__(self, rows):
            self._rows = rows

        def select(self, cols):
            return self

        def collect(self):
            return self._rows

    class _FakeSpark:
        def sql(self, query):
            table = query.rsplit(" ", 1)[-1]
            return _FakeQuery(tables[table])

    captured = {}

    def fake_assert_equal(cpu, gpu):
        captured["cpu"] = cpu
        captured["gpu"] = gpu

    monkeypatch.setattr(delta_lake_utils, "with_cpu_session",
                        lambda func, conf=None: func(_FakeSpark()))
    monkeypatch.setattr(delta_lake_utils, "assert_equal", fake_assert_equal)

    # CPU and GPU histories differ only in volatile metrics and parameters.
    tables["cpu_tbl"] = [history_row("28501916", "1000", "cpu", 42)]
    tables["gpu_tbl"] = [history_row("28117057", "2000", "gpu", 77)]
    assert_delta_history_equal({}, "cpu_tbl", "gpu_tbl")
    assert captured["cpu"] == captured["gpu"]
    assert captured["cpu"][0]["operationMetrics"] == {"numFiles": "1", "numOutputRows": "2048"}

    # A deterministic metric mismatch must still be reported.
    tables["gpu_tbl"] = [history_row("28117057", "2000", "gpu", 77, num_output_rows="2047")]
    assert_delta_history_equal({}, "cpu_tbl", "gpu_tbl")
    assert captured["cpu"] != captured["gpu"]
    assert captured["cpu"][0]["operationMetrics"]["numOutputRows"] != \
        captured["gpu"][0]["operationMetrics"]["numOutputRows"]
