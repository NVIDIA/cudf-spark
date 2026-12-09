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

import sys
from types import SimpleNamespace

import pytest

from spark_init_internal import (
    _DEFAULT_EXECUTOR_LC_ALL_ENV,
    _DEFAULT_EXECUTOR_LC_ALL_MISSING_ENV,
    _EXECUTOR_LC_ALL_CONF,
    _apply_default_executor_locale,
)


class _FakeSparkConf:
    jvm_options = {}

    def __init__(self, loadDefaults=True, _jvm=None):
        self.loadDefaults = loadDefaults
        self._jvm = _jvm
        self._settings = dict(type(self).jvm_options) if loadDefaults else {}

    def set(self, key, value):
        self._settings[key] = value

    def contains(self, key):
        return key in self._settings


class _FakeSparkContext:
    _jvm = object()
    ensure_initialized_calls = []

    @classmethod
    def _ensure_initialized(cls, conf=None):
        cls.ensure_initialized_calls.append(conf)


class _FakeBuilder:
    def __init__(self, options=None):
        self._options = dict(options or {})

    def config(self, key, value):
        self._options[key] = value
        return self


@pytest.fixture
def fake_pyspark(monkeypatch):
    _FakeSparkConf.jvm_options = {}
    _FakeSparkContext.ensure_initialized_calls = []
    fake = SimpleNamespace(SparkConf=_FakeSparkConf, SparkContext=_FakeSparkContext)
    monkeypatch.setitem(sys.modules, 'pyspark', fake)
    return fake


def _setup(monkeypatch, default_env, missing_env, builder_options, jvm_options):
    _FakeSparkConf.jvm_options = jvm_options
    _FakeSparkContext.ensure_initialized_calls = []
    if default_env is None:
        monkeypatch.delenv(_DEFAULT_EXECUTOR_LC_ALL_ENV, raising=False)
    else:
        monkeypatch.setenv(_DEFAULT_EXECUTOR_LC_ALL_ENV, default_env)
    if missing_env is None:
        monkeypatch.delenv(_DEFAULT_EXECUTOR_LC_ALL_MISSING_ENV, raising=False)
    else:
        monkeypatch.setenv(_DEFAULT_EXECUTOR_LC_ALL_MISSING_ENV, missing_env)
    return _FakeBuilder(builder_options)


@pytest.mark.parametrize(
    "default_env,missing_env,builder_options,jvm_options,"
    "expected_builder_value,expected_ensure_calls",
    [
        pytest.param('C.UTF-8', None, {'spark.app.name': 't'}, {},
                     'C.UTF-8', 1, id='fallback_when_unset'),
        pytest.param('C.UTF-8', None, {_EXECUTOR_LC_ALL_CONF: 'C'}, {},
                     'C', 0, id='builder_override_wins'),
        pytest.param('C.UTF-8', None, {'spark.app.name': 't'},
                     {_EXECUTOR_LC_ALL_CONF: 'C'},
                     None, 1, id='jvm_conf_override_wins'),
        pytest.param(None, None, {}, {},
                     None, 0, id='noop_when_env_unset'),
        pytest.param(None, '1', {_EXECUTOR_LC_ALL_CONF: 'C'}, {},
                     'C', 0, id='missing_marker_allows_builder_override'),
        pytest.param(None, '1', {}, {_EXECUTOR_LC_ALL_CONF: 'C'},
                     None, 1, id='missing_marker_allows_jvm_conf_override'),
    ],
)
def test_apply_default_executor_locale_precedence(
        monkeypatch, fake_pyspark, default_env, missing_env,
        builder_options, jvm_options, expected_builder_value,
        expected_ensure_calls):
    builder = _setup(monkeypatch, default_env, missing_env,
                     builder_options, jvm_options)
    _apply_default_executor_locale(builder)

    assert builder._options.get(_EXECUTOR_LC_ALL_CONF) == expected_builder_value
    calls = _FakeSparkContext.ensure_initialized_calls
    assert len(calls) == expected_ensure_calls
    if expected_ensure_calls:
        boot_conf = calls[0]
        for key, value in builder_options.items():
            assert boot_conf._settings.get(key) == value


def test_apply_default_executor_locale_missing_candidate_raises(
        monkeypatch, fake_pyspark):
    builder = _setup(monkeypatch, None, '1',
                     {'spark.app.name': 't'}, {})
    with pytest.raises(RuntimeError, match='spark.executorEnv.LC_ALL'):
        _apply_default_executor_locale(builder)
    assert len(_FakeSparkContext.ensure_initialized_calls) == 1
    assert _EXECUTOR_LC_ALL_CONF not in builder._options
