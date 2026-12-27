# Licensed under the Apache License, Version 2.0.

import importlib.util
import io
import os
from pathlib import Path
import struct
import sys
import types
from unittest import mock


def load_worker(helper=None):
    spark = types.ModuleType("pyspark")
    spark.__path__ = []
    spark_worker = types.ModuleType("pyspark.worker")
    spark_worker.local_connect_and_auth = lambda *args: None
    spark_worker.main = lambda *args: None
    serializers = types.ModuleType("pyspark.serializers")
    serializers.SpecialLengths = types.SimpleNamespace(PYTHON_EXCEPTION_THROWN=-2)
    serializers.write_int = lambda value, out: out.write(struct.pack("!i", value))
    def write_with_length(value, out):
        serializers.write_int(len(value), out)
        out.write(value)
    serializers.write_with_length = write_with_length
    util = types.ModuleType("pyspark.util")
    if helper is not None:
        util.try_simplify_traceback = helper
    modules = {"pyspark": spark, "pyspark.worker": spark_worker}
    modules["pyspark.serializers"] = serializers
    modules["pyspark.util"] = util
    path = Path(__file__).resolve().parents[4] / "python" / "rapids" / "worker.py"
    spec = importlib.util.spec_from_file_location("rapids_worker_for_test", path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


def exception_message(worker, env):
    out = io.BytesIO()
    with mock.patch.dict(os.environ, env, clear=True):
        try:
            raise ValueError("original failure")
        except ValueError as exc:
            worker.handle_worker_exception(exc, out)
    data = out.getvalue()
    marker, length = struct.unpack("!ii", data[:8])
    assert marker == -2
    assert length == len(data[8:])
    return data[8:].decode("utf-8")


def test_simplified_traceback():
    helper = mock.Mock(side_effect=lambda tb: tb)
    worker = load_worker(helper)
    message = exception_message(worker, {"SPARK_SIMPLIFIED_TRACEBACK": "1"})
    helper.assert_called_once()
    assert "ValueError: original failure" in message


def test_missing_helper_falls_back_to_full_traceback():
    worker = load_worker()
    assert worker.try_simplify_traceback is None
    message = exception_message(worker, {"SPARK_SIMPLIFIED_TRACEBACK": "1"})
    assert "Traceback (most recent call last)" in message
    assert "ValueError: original failure" in message


def test_hidden_and_full_traceback():
    helper = mock.Mock(side_effect=lambda tb: tb)
    worker = load_worker(helper)
    hidden = exception_message(worker, {"SPARK_HIDE_TRACEBACK": "1", "SPARK_SIMPLIFIED_TRACEBACK": "1"})
    assert hidden == "ValueError: original failure\n"
    full = exception_message(worker, {})
    assert "Traceback (most recent call last)" in full
    assert "ValueError: original failure" in full
    helper.assert_not_called()


if __name__ == "__main__":
    test_simplified_traceback()
    test_missing_helper_falls_back_to_full_traceback()
    test_hidden_and_full_traceback()
    print("3 worker traceback tests passed")