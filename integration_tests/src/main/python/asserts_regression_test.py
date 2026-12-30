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

import pytest

import asserts
from pyspark.sql import Row
from asserts import assert_equal, assert_equal_with_local_sort, collect_plan_nodes
from marks import incompat
from spark_session import _get_plugin_conf, with_cpu_session, with_gpu_session


_canonical_incompat = 'spark.cudf.sql.incompatibleOps.enabled'
_legacy_incompat = 'spark.rapids.sql.incompatibleOps.enabled'


def _patch_cpu_gpu_sessions(monkeypatch):
    monkeypatch.setattr(asserts, "with_cpu_session", lambda func, conf: func("cpu"))
    monkeypatch.setattr(asserts, "with_gpu_session", lambda func, conf: func("gpu"))


def test_assert_gpu_and_cpu_error_requires_cpu_failure(monkeypatch):
    _patch_cpu_gpu_sessions(monkeypatch)

    def gpu_only_failure(mode):
        if mode == "gpu":
            raise RuntimeError("expected error")
        return "cpu result"

    with pytest.raises(AssertionError, match="expected exception"):
        asserts.assert_gpu_and_cpu_error(gpu_only_failure, {}, "expected error")


def test_assert_gpu_and_cpu_error_accepts_matching_failures(monkeypatch):
    _patch_cpu_gpu_sessions(monkeypatch)

    def matching_failure(_):
        raise RuntimeError("expected error")

    asserts.assert_gpu_and_cpu_error(matching_failure, {}, "expected error")


def test_assert_gpu_and_cpu_error_requires_gpu_failure(monkeypatch):
    _patch_cpu_gpu_sessions(monkeypatch)

    def cpu_only_failure(mode):
        if mode == "cpu":
            raise RuntimeError("expected error")
        return "gpu result"

    with pytest.raises(AssertionError, match="expected exception"):
        asserts.assert_gpu_and_cpu_error(cpu_only_failure, {}, "expected error")


def test_assert_gpu_and_cpu_error_rejects_different_gpu_error(monkeypatch):
    _patch_cpu_gpu_sessions(monkeypatch)

    def different_failure(mode):
        if mode == "cpu":
            raise RuntimeError("expected error")
        raise RuntimeError("different error")

    with pytest.raises(AssertionError, match="Expected error 'expected error' did not appear"):
        asserts.assert_gpu_and_cpu_error(different_failure, {}, "expected error")


def test_assert_gpu_and_cpu_same_data_or_error_accepts_matching_results(monkeypatch):
    _patch_cpu_gpu_sessions(monkeypatch)

    asserts.assert_gpu_and_cpu_same_data_or_error(
        lambda _: ["matching result"], {}, "unused error")


def test_assert_gpu_and_cpu_same_data_or_error_accepts_matching_failures(monkeypatch):
    _patch_cpu_gpu_sessions(monkeypatch)

    def matching_failure(_):
        raise RuntimeError("expected error")

    asserts.assert_gpu_and_cpu_same_data_or_error(
        matching_failure, {}, "expected error")


def test_assert_gpu_and_cpu_same_data_or_error_rejects_gpu_only_failure(monkeypatch):
    _patch_cpu_gpu_sessions(monkeypatch)

    def gpu_only_failure(mode):
        if mode == "gpu":
            raise RuntimeError("expected error")
        return "cpu result"

    with pytest.raises(AssertionError, match="no exception was expected"):
        asserts.assert_gpu_and_cpu_same_data_or_error(
            gpu_only_failure, {}, "expected error")


def test_assert_gpu_and_cpu_same_data_or_error_rejects_cpu_only_failure(monkeypatch):
    _patch_cpu_gpu_sessions(monkeypatch)

    def cpu_only_failure(mode):
        if mode == "cpu":
            raise RuntimeError("expected error")
        return "gpu result"

    with pytest.raises(AssertionError, match="expected exception"):
        asserts.assert_gpu_and_cpu_same_data_or_error(
            cpu_only_failure, {}, "expected error")


def test_assert_gpu_and_cpu_same_data_or_error_rejects_different_results(monkeypatch):
    _patch_cpu_gpu_sessions(monkeypatch)

    with pytest.raises(AssertionError, match="string values are different"):
        asserts.assert_gpu_and_cpu_same_data_or_error(
            lambda mode: [mode], {}, "unused error")


def test_assert_equal_row_count_match():
    cpu_count = with_cpu_session(lambda spark: spark.range(12).count())
    gpu_count = with_gpu_session(lambda spark: spark.range(12).count())

    assert_equal(cpu_count, gpu_count)


def test_assert_equal_row_count_mismatch_raises_assertion_error(capsys):
    cpu_count = with_cpu_session(lambda spark: spark.range(2).count())
    gpu_count = with_gpu_session(lambda spark: spark.range(1).count())

    with pytest.raises(AssertionError) as exc_info:
        assert_equal(cpu_count, gpu_count)

    assert "int values are different" in str(exc_info.value)
    captured = capsys.readouterr()
    assert "--- CPU OUTPUT" in captured.out
    assert "+++ GPU OUTPUT" in captured.out
    diff_lines = captured.out.splitlines()
    assert "-2" in diff_lines
    assert "+1" in diff_lines


def test_assert_equal_map_equal_regardless_of_insertion_order():
    assert_equal({'a': 1, 'b': 2}, {'b': 2, 'a': 1})


@pytest.mark.parametrize('cpu,gpu', [
    ({'a': 1, 'b': 2}, {'a': 1, 'b': 3}),   # same keys, different value
    ({'a': 1, 'b': 2}, {'a': 2, 'b': 1}),   # values attached to the wrong keys
    ({'a': 1, 'b': 2}, {'a': 1}),           # entry missing on GPU
    ({'a': 1}, {'a': 1, 'b': 2}),           # extra entry on GPU
    ({'a': 1}, {'b': 1}),                   # different key
], ids=['value', 'swapped_values', 'missing_entry', 'extra_entry', 'key'])
def test_assert_equal_map_mismatch_raises_assertion_error(cpu, gpu):
    # Guards against the dict branch becoming a no-op again (it once compared None to None).
    with pytest.raises(AssertionError):
        assert_equal(cpu, gpu)


def test_assert_equal_nested_map_and_nan_key():
    nan = float('nan')
    # Nested map values and NaN keys go through the _RowCmp ordering the dict branch relies on.
    assert_equal({'x': {2: 'b', 1: 'a'}, 'y': {}}, {'y': {}, 'x': {1: 'a', 2: 'b'}})
    assert_equal({nan: 1, 1.0: 2, -1.0: 3}, {-1.0: 3, 1.0: 2, float('nan'): 1})


@pytest.mark.parametrize('cpu,gpu', [
    ({'x': {1: 'a', 2: 'b'}}, {'x': {1: 'a', 2: 'c'}}),       # nested value differs
    ({'x': {1: 'a', 2: 'b'}}, {'x': {1: 'a'}}),               # nested entry missing
    ({float('nan'): 1, 1.0: 2}, {float('nan'): 9, 1.0: 2}),   # value under a NaN key differs
    ({float('nan'): 1}, {1.0: 1}),                            # NaN key vs. regular key
], ids=['nested_value', 'nested_missing_entry', 'nan_key_value', 'nan_key_vs_regular'])
def test_assert_equal_nested_map_and_nan_key_mismatch_raises_assertion_error(cpu, gpu):
    with pytest.raises(AssertionError):
        assert_equal(cpu, gpu)


def test_assert_equal_with_local_sort_handles_nan_rows():
    # The cudf UDF tests rely on this to compare unordered results that contain NaN.
    cpu = [Row(id=2, v=float('nan')), Row(id=1, v=float('nan'))]
    gpu = [Row(id=1, v=float('nan')), Row(id=2, v=float('nan'))]
    assert_equal_with_local_sort(cpu, gpu)
    with pytest.raises(AssertionError):
        assert_equal_with_local_sort([Row(id=1, v=1.0)], [Row(id=1, v=2.0)])


@pytest.mark.parametrize('deduplicate', [False, True])
def test_collect_plan_nodes_handles_adaptive_stages_and_reuse(deduplicate):
    # The fixture deliberately keeps wrappers opaque to ordinary children traversal.
    # Removing any wrapper handler must lose the producer and fail the assertion.
    from types import SimpleNamespace

    class Nodes:
        def __init__(self, values):
            self.values = iter(values)
            self.pending = None

        def hasNext(self):
            if self.pending is None:
                self.pending = next(self.values, None)
            return self.pending is not None

        def next(self):
            result = self.pending
            self.pending = None
            return result

    class Node:
        def __init__(self, name, identity, children=(), wrapped=None):
            self.name, self.identity, self.nested, self.wrapped = name, identity, children, wrapped

        def getClass(self):
            return SimpleNamespace(getSimpleName=lambda: self.name, getName=lambda: self.name)

        def id(self):
            return self.identity

        def children(self):
            return SimpleNamespace(iterator=lambda: Nodes(self.nested))

        def executedPlan(self):
            return self.wrapped

        def plan(self):
            return self.wrapped

        def child(self):
            return self.wrapped

    producer = Node('GpuShuffleExchangeExec', 1)
    reused = Node('ReusedExchangeExec', 2, wrapped=producer)
    stage = Node('BroadcastQueryStageExec', 3, wrapped=reused)
    root = Node('AdaptiveSparkPlanExec', 4,
                wrapped=Node('UnionExec', 5, children=[stage, stage]))
    assert collect_plan_nodes(root) == [root]
    result = collect_plan_nodes(root, include_wrapped=True, deduplicate=deduplicate)
    assert result.count(producer) == (1 if deduplicate else 2)
    assert result.count(reused) == (1 if deduplicate else 2)
    assert result.count(stage) == (1 if deduplicate else 2)


@pytest.mark.parametrize('name', [_canonical_incompat, _legacy_incompat],
                         ids=['canonical', 'legacy'])
def test_incompat_conf_needs_the_marker_under_either_name(name):
    with pytest.raises(AssertionError, match='incompat fixture'):
        asserts._prep_incompat_conf({name: 'true'})


@incompat
@pytest.mark.parametrize('name', [_canonical_incompat, _legacy_incompat],
                         ids=['canonical', 'legacy'])
def test_incompat_marker_wins_over_either_name(name):
    conf = asserts._prep_incompat_conf({name: 'false'})
    assert _get_plugin_conf(conf, _canonical_incompat) == 'true'
