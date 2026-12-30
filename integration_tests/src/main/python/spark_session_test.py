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

import ast
import os

import pytest
from pyspark import SparkConf

import spark_session
from spark_session import (_get_plugin_conf, with_cpu_session, with_gpu_session,
                           with_spark_session)


_canonical_sql_enabled = 'spark.cudf.sql.enabled'
_legacy_sql_enabled = 'spark.rapids.sql.enabled'
# The plugin reads no setting by these names, so a test can set them freely.
_canonical_probe = 'spark.cudf.test.confReadProbe'
_legacy_probe = 'spark.rapids.test.confReadProbe'
# with_cpu_session and with_gpu_session set these names and drop their spark.cudf.* aliases,
# so a test may read them by this name alone.
_harness_set_names = frozenset([
    'spark.rapids.sql.enabled',
    'spark.rapids.sql.test.enabled',
    'spark.rapids.sql.test.allowedNonGpu',
    'spark.rapids.sql.test.validateExecsInGpuPlan'])


@pytest.mark.parametrize('version, expected', [
    ('3.5.9', (3, 5, 9)),
    ('3.5.10', (3, 5, 10)),
    ('3.5.10-SNAPSHOT', (3, 5, 10)),
    ('3.5.10-amzn-0', (3, 5, 10)),
    ('3.5.10+vendor', (3, 5, 10)),
    ('4.0.0', (4, 0, 0)),
])
def test_spark_version_tuple_handles_multi_digit_patches(version, expected):
    assert spark_session.spark_version_tuple(version) == expected


@pytest.mark.parametrize('version, helper, expected', [
    ('3.2.0', 'is_before_spark_321', True),
    ('3.2.1', 'is_before_spark_321', False),
    ('3.2.10', 'is_before_spark_321', False),
    ('3.3.1', 'is_before_spark_332', True),
    ('3.3.2', 'is_before_spark_332', False),
    ('3.3.10', 'is_before_spark_332', False),
    ('3.5.9', 'is_before_spark_353', False),
    ('3.5.10-SNAPSHOT', 'is_before_spark_353', False),
    ('3.5.10', 'is_before_spark_400', True),
    ('4.0.0', 'is_before_spark_400', False),
])
def test_spark_version_boundaries_use_numeric_order(monkeypatch, version, helper, expected):
    monkeypatch.setattr(spark_session, 'spark_version', lambda: version)
    assert getattr(spark_session, helper)() == expected


def _executed_plan(spark):
    df = spark.range(4).selectExpr('id + 1 AS x')
    df.collect()
    return df._jdf.queryExecution().executedPlan().toString()


def _job_type(spark):
    return spark.sparkContext.getLocalProperty('spark.job.description').rsplit('[', 1)[1]


def test_conflicting_aliases_reach_the_plugin_and_canonical_wins():
    def check(spark):
        # The harness keeps both names so the plugin, not the harness, resolves the conflict.
        assert spark.conf.get(_legacy_sql_enabled) == 'false'
        assert spark.conf.get(_canonical_sql_enabled) == 'true'
        assert 'Gpu' in _executed_plan(spark)
    with_spark_session(check, {_legacy_sql_enabled: 'false', _canonical_sql_enabled: 'true'})


def test_canonical_test_conf_replaces_legacy_default():
    def check(spark):
        assert spark.conf.get('spark.cudf.sql.incompatibleOps.enabled') == 'true'
        assert spark.conf.get('spark.rapids.sql.incompatibleOps.enabled', None) is None
    with_spark_session(check, {'spark.cudf.sql.incompatibleOps.enabled': 'true'})


def test_cpu_session_overrides_canonical_test_conf():
    def check(spark):
        assert spark.conf.get(_legacy_sql_enabled) == 'false'
        assert spark.conf.get(_canonical_sql_enabled, None) is None
        assert _job_type(spark) == 'CPU]'
        assert 'Gpu' not in _executed_plan(spark)
    with_cpu_session(check, {_canonical_sql_enabled: 'true'})


def test_gpu_session_overrides_canonical_test_conf():
    def check(spark):
        assert spark.conf.get(_legacy_sql_enabled) == 'true'
        assert spark.conf.get(_canonical_sql_enabled, None) is None
        assert _job_type(spark) == 'GPU]'
        assert 'Gpu' in _executed_plan(spark)
    with_gpu_session(check, {_canonical_sql_enabled: 'false'})


def test_in_test_legacy_write_reaches_the_plugin():
    def check(spark):
        spark.conf.set(_legacy_sql_enabled, 'false')
        assert 'Gpu' not in _executed_plan(spark)
        spark.conf.set(_legacy_sql_enabled, 'true')
        assert 'Gpu' in _executed_plan(spark)
    with_gpu_session(check)


def _read_dict(settings):
    return _get_plugin_conf(dict(settings), _canonical_probe)


def _read_spark_conf(settings):
    return _get_plugin_conf(SparkConf(loadDefaults=False).setAll(settings.items()),
                            _canonical_probe)


def _read_runtime_conf(settings):
    return with_spark_session(lambda spark: _get_plugin_conf(spark.conf, _canonical_probe),
                              dict(settings))


@pytest.mark.parametrize('read', [_read_dict, _read_spark_conf, _read_runtime_conf],
                         ids=['dict', 'SparkConf', 'RuntimeConfig'])
@pytest.mark.parametrize('settings, expected', [
    ({_canonical_probe: 'canonical'}, 'canonical'),
    ({_legacy_probe: 'legacy'}, 'legacy'),
    ({_canonical_probe: 'canonical', _legacy_probe: 'legacy'}, 'canonical'),
    ({}, None)], ids=['canonical', 'legacy', 'both', 'neither'])
def test_get_plugin_conf_takes_either_name_and_canonical_wins(read, settings, expected):
    assert read(settings) == expected


def _leading_literal(node):
    """The string an expression starts with, such as 'spark.rapids.a.' in 'spark.rapids.a.' + x."""
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        node = node.left
    if isinstance(node, ast.JoinedStr) and node.values:
        node = node.values[0]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _single_name_read(node):
    """The plugin key that node reads by one literal name, through .get, in or a subscript."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
            node.func.attr == 'get' and node.args:
        key = node.args[0]
    elif isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.In, ast.NotIn)):
        key = node.left
    elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        key = node.slice
        # Python 3.8 wraps the key in ast.Index; later versions have no such node.
        if isinstance(key, getattr(ast, 'Index', ())):
            key = key.value
    else:
        return None
    name = _leading_literal(key)
    if name and name.startswith(('spark.cudf.', 'spark.rapids.')) and \
            name not in _harness_set_names:
        return name
    return None


@pytest.mark.parametrize('source, expected', [
    ("conf.get('spark.rapids.a.b')", 'spark.rapids.a.b'),
    ("'spark.rapids.a.b' in conf", 'spark.rapids.a.b'),
    ("conf['spark.rapids.a.b']", 'spark.rapids.a.b'),
    ("conf.get('spark.cudf.a.' + name)", 'spark.cudf.a.'),
    ("conf['spark.rapids.a.b'] = 'x'", None),
    ("spark.conf.get('spark.rapids.sql.enabled')", None),
    ("spark.conf.get('spark.cudf.sql.enabled')", 'spark.cudf.sql.enabled')],
    ids=['get', 'in', 'subscript', 'concatenation', 'write', 'harness_set_name',
         'its_canonical_name'])
def test_single_name_read_check_sees_each_form(source, expected):
    reads = [name for name in map(_single_name_read, ast.walk(ast.parse(source))) if name]
    assert reads == ([expected] if expected else [])


def test_tests_read_plugin_settings_through_get_plugin_conf():
    root = os.path.dirname(os.path.abspath(__file__))
    reads = []
    for directory, _, files in os.walk(root):
        for file in sorted(f for f in files if f.endswith('.py')):
            if file in ('spark_session.py', 'spark_session_test.py'):
                continue
            path = os.path.join(directory, file)
            with open(path, encoding='utf-8') as source:
                tree = ast.parse(source.read(), path)
            for node in ast.walk(tree):
                name = _single_name_read(node)
                if name:
                    reads.append((os.path.relpath(path, root), node.lineno, name))
    assert not reads, ('Read these plugin settings with _get_plugin_conf, which takes the '
                       'spark.cudf.* name first and falls back to spark.rapids.*:\n' +
                       '\n'.join('{}:{}: {}'.format(*read) for read in sorted(reads)))
