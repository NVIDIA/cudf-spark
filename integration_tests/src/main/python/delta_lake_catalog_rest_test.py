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

import http.client
import json
import os
import re
import threading
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import pytest
from pyspark.sql import functions as F

from asserts import assert_cpu_and_gpu_are_equal_collect_with_capture
from conftest import spark_jvm
from data_gen import idfn
from delta_lake_catalog_managed_test import (
    _assert_catalog_commit_state, _catalog_conf, _catalog_identity_state, _drop_table,
    _error_class, _new_table_name, _normalize_catalog_properties, _preserved_table_state,
    _table_rows,
    unity_catalog_server)
from delta_lake_utils import (assert_rapids_delta_write, delta_meta_allow,
                              is_supported_oss_delta_lake_43)
from marks import allow_non_gpu, delta_lake, unity_catalog
from spark_session import with_cpu_session, with_gpu_session


pytestmark = pytest.mark.skipif(
    not is_supported_oss_delta_lake_43(),
    reason="Unity Catalog Delta REST API routing requires OSS Delta Lake 4.3.0, 4.3.1, or 4.3.2.2")

_SERVER_REJECTION_MESSAGE = "Injected server-side Delta commit rejection"


class _DeltaCommitRejectingProxy:
    """Forward Unity Catalog traffic and reject one armed Delta commit request."""

    _HOP_BY_HOP_HEADERS = {
        "connection", "content-length", "host", "http2-settings", "keep-alive",
        "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade",
    }

    def __init__(self, target_uri):
        target = urlparse(target_uri)
        assert target.scheme == "http" and target.hostname and target.port
        self._target = target
        self._lock = threading.Lock()
        self._reject_next = False
        self.rejected_body = None
        self.commit_requests = []
        self._create_request_paths = []
        self.errors = []
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_DELETE(self):
                proxy._dispatch(self)

            def do_GET(self):
                proxy._dispatch(self)

            def do_PATCH(self):
                proxy._dispatch(self)

            def do_POST(self):
                proxy._dispatch(self)

            def do_PUT(self):
                proxy._dispatch(self)

            def log_message(self, _format, *_args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def uri(self):
        return f"http://127.0.0.1:{self._server.server_port}/"

    def reject_next_commit(self):
        with self._lock:
            self._reject_next = True
            self.rejected_body = None

    def commit_request_count(self):
        with self._lock:
            return len(self.commit_requests)

    def commit_requests_since(self, index):
        with self._lock:
            return self.commit_requests[index:]

    def create_request_paths(self):
        with self._lock:
            return list(self._create_request_paths)

    def _record_and_take_rejection(self, handler, body):
        path = handler.path.split("?", 1)[0]
        is_commit = handler.command == "POST" and "/delta/v1/" in path and \
            b'"add-commit"' in body
        is_create = handler.command == "POST" and "/delta/v1/" in path and \
            path.endswith(("/staging-tables", "/tables"))
        with self._lock:
            if is_commit:
                self.commit_requests.append(json.loads(body))
            if is_create:
                self._create_request_paths.append(path)
            if not is_commit or not self._reject_next:
                return False
            self._reject_next = False
            self.rejected_body = body.decode("utf-8")
            return True

    @staticmethod
    def _send(handler, status, headers, body):
        handler.send_response(status)
        for key, value in headers:
            if key.lower() not in _DeltaCommitRejectingProxy._HOP_BY_HOP_HEADERS:
                handler.send_header(key, value)
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(body)
        handler.close_connection = True

    def _handle(self, handler):
        content_length = int(handler.headers.get("Content-Length", "0"))
        body = handler.rfile.read(content_length) if content_length else b""
        if self._record_and_take_rejection(handler, body):
            response = json.dumps({
                "error_code": "INJECTED_DELTA_COMMIT_REJECTION",
                "message": _SERVER_REJECTION_MESSAGE,
            }).encode("utf-8")
            self._send(handler, 400, [("Content-Type", "application/json")], response)
            return

        headers = {
            key: value for key, value in handler.headers.items()
            if key.lower() not in self._HOP_BY_HOP_HEADERS
        }
        connection = http.client.HTTPConnection(
            self._target.hostname, self._target.port, timeout=30)
        try:
            connection.request(handler.command, handler.path, body=body, headers=headers)
            upstream = connection.getresponse()
            response = upstream.read()
            self._send(handler, upstream.status, upstream.getheaders(), response)
        finally:
            connection.close()

    def _dispatch(self, handler):
        try:
            self._handle(handler)
        except Exception as error:
            with self._lock:
                self.errors.append(repr(error))
            response = repr(error).encode("utf-8")
            try:
                self._send(handler, 502, [("Content-Type", "text/plain")], response)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@contextmanager
def _proxied_unity_catalog(unity_catalog_server):
    """Reload the cached catalog for a proxy URI, then evict it before the proxy closes."""
    with _DeltaCommitRejectingProxy(unity_catalog_server["uri"]) as proxy:
        conf = _catalog_conf({**unity_catalog_server, "uri": proxy.uri})

        def reset_catalog(spark):
            spark._jsparkSession.sessionState().catalogManager().reset()

        with_cpu_session(reset_catalog, conf=conf)
        try:
            yield proxy, conf
        finally:
            with_cpu_session(reset_catalog, conf=conf)


def _catalog_options(rest_api_enabled=None):
    jvm = spark_jvm()
    options = jvm.java.util.HashMap()
    options.put("uri", "http://localhost:1")
    options.put("token", "test-token")
    if rest_api_enabled is not None:
        options.put("deltaRestApi.enabled", str(rest_api_enabled).lower())
    return jvm.org.apache.spark.sql.util.CaseInsensitiveStringMap(options)


def _new_delta_catalog(rest_api_enabled=None):
    jvm = spark_jvm()
    catalog = jvm.org.apache.spark.sql.delta.catalog.DeltaCatalog()
    catalog.initialize("test_uc", _catalog_options(rest_api_enabled))
    catalog.setDelegateCatalog(jvm.io.unitycatalog.rapids.TestUnityCatalog())
    return catalog


def _identifier(spark, namespace, name):
    jvm = spark_jvm()
    namespace_array = spark.sparkContext._gateway.new_array(jvm.java.lang.String, 1)
    namespace_array[0] = namespace
    return jvm.org.apache.spark.sql.connector.catalog.Identifier.of(namespace_array, name)


def _routing_properties(location=None, external=None):
    properties = spark_jvm().java.util.HashMap()
    properties.put("provider", "delta")
    if location is not None:
        properties.put("location", location)
    if external is not None:
        properties.put("external", str(external).lower())
    return properties


def _tag_direct_delta_catalog_write(
        spark, catalog, replace=False, provider="delta", table_properties=None):
    """Exercise the Delta 4.3 provider with a physical write using a direct DeltaCatalog."""
    jvm = spark_jvm()
    empty_map = getattr(getattr(jvm.scala.collection.immutable, "Map$"), "MODULE$").empty()
    empty_seq = getattr(getattr(jvm.scala.collection.immutable, "Nil$"), "MODULE$")
    no_value = jvm.scala.Option.empty()
    properties = empty_map
    for key, value in (table_properties or {}).items():
        properties = properties.updated(key, value)
    provider_option = no_value if provider is None else jvm.scala.Option.apply(provider)
    table_spec_args = [
        properties, provider_option, empty_map,
        no_value, no_value, no_value, no_value, False,
    ]
    if not spark.version.startswith("4.0."):
        # Spark 4.1 adds table constraints to TableSpec.
        table_spec_args.append(empty_seq)
    table_spec = jvm.org.apache.spark.sql.catalyst.plans.logical.TableSpec(*table_spec_args)
    ident = _identifier(spark, "default", f"tagging_{uuid.uuid4().hex}")
    query = spark.range(1)._jdf.queryExecution().analyzed()
    execs = jvm.org.apache.spark.sql.execution.datasources.v2
    rapids = jvm.com.nvidia.spark.rapids
    if replace:
        cpu_exec = execs.AtomicReplaceTableAsSelectExec(
            catalog, ident, empty_seq, query, table_spec, empty_map, True, None)
        meta = rapids.AtomicReplaceTableAsSelectExecMeta(
            cpu_exec, rapids.RapidsConf(empty_map), no_value,
            rapids.NoRuleDataFromReplacementRule())
    else:
        cpu_exec = execs.AtomicCreateTableAsSelectExec(
            catalog, ident, empty_seq, query, table_spec, empty_map, False)
        meta = rapids.AtomicCreateTableAsSelectExecMeta(
            cpu_exec, rapids.RapidsConf(empty_map), no_value,
            rapids.NoRuleDataFromReplacementRule())
    if provider is None:
        assert cpu_exec.properties().get("provider").isEmpty()
        for key, value in (table_properties or {}).items():
            assert cpu_exec.properties().get(key).get() == value
    meta.initReasons()
    jvm.com.nvidia.spark.rapids.delta.delta43x.Delta43xProvider.tagForGpu(cpu_exec, meta)
    return meta.explain(True)


def _assert_rest_cpu_plans(plans, callback, expected_cpu_class):
    assert len(plans) > 0, "No execution plans captured for Delta REST fallback"
    assert any(callback.contains(plan, expected_cpu_class) for plan in plans), \
        f"Delta REST operation did not retain {expected_cpu_class}"
    forbidden_gpu_classes = [
        "GpuAtomicCreateTableAsSelectExec",
        "GpuAtomicReplaceTableAsSelectExec",
        "GpuDeleteCommand",
        "GpuDeltaDynamicPartitionOverwriteCommand",
        "GpuMergeIntoCommand",
        "GpuRapidsDeltaWriteExec",
        "GpuUpdateCommand",
    ]
    for gpu_class in forbidden_gpu_classes:
        assert not any(callback.contains(plan, gpu_class) for plan in plans), \
            f"REST fallback unexpectedly started {gpu_class}"


def _capture_rest_plans(do_test, conf):
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        result = with_gpu_session(do_test, conf=conf)
        plans = callback.getResultsWithTimeout(10000)
        return result, plans, callback
    finally:
        callback.endCapture()


def _assert_rest_gpu_plans(plans, callback, expected_gpu_class):
    assert len(plans) > 0, "No execution plans captured for the Delta REST operation"
    assert any(callback.contains(plan, expected_gpu_class) for plan in plans), \
        f"Delta REST operation did not run {expected_gpu_class} on the GPU: " \
        f"{[str(plan) for plan in plans]}"
    # The data plane must not fall back to the CPU inside the delegated staged write.
    for plan in plans:
        for cpu_class in ("AppendDataExecV1", "OverwriteByExpressionExecV1"):
            assert not callback.didFallBack(plan, cpu_class), \
                f"{cpu_class} fell back to the CPU during the delegated Delta REST write"


def _assert_rest_gpu(do_test, conf, expected_gpu_class):
    """Require that the data plane ran on the GPU while the CPU catalog owned the control plane."""
    result, plans, callback = _capture_rest_plans(do_test, conf)
    _assert_rest_gpu_plans(plans, callback, expected_gpu_class)
    return result


def _assert_rest_gpu_failure(do_test, conf, expected_gpu_class, error_match=None):
    """Prove an injected failure happened after the GPU data plane was selected."""
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        with pytest.raises(Exception, match=error_match):
            with_gpu_session(do_test, conf=conf)
        plans = callback.getResultsWithTimeout(10000)
        _assert_rest_gpu_plans(plans, callback, expected_gpu_class)
    finally:
        callback.endCapture()


def _assert_rest_fallback(do_test, conf, expected_cpu_class):
    """Require fallback before a GPU staged table or Delta transaction is constructed."""
    result, plans, callback = _capture_rest_plans(do_test, conf)
    _assert_rest_cpu_plans(plans, callback, expected_cpu_class)
    return result


def _assert_rest_error(do_test, conf, expected_cpu_class):
    """Capture a failing REST operation and prove it remained on the CPU path."""
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        error_class = _error_class(
            lambda: with_gpu_session(do_test, conf=conf))
        plans = callback.getResultsWithTimeout(10000)
        _assert_rest_cpu_plans(plans, callback, expected_cpu_class)
        return error_class
    finally:
        callback.endCapture()


def _assert_rest_failure(do_test, conf, expected_cpu_class, error_match=None):
    """Prove an injected write failure occurred after selecting the CPU REST plan."""
    callback = spark_jvm().org.apache.spark.sql.rapids.ExecutionPlanCaptureCallback
    callback.startCapture()
    try:
        with pytest.raises(Exception, match=error_match):
            with_gpu_session(do_test, conf=conf)
        plans = callback.getResultsWithTimeout(10000)
        _assert_rest_cpu_plans(plans, callback, expected_cpu_class)
    finally:
        callback.endCapture()


def _delta_log_actions(table, conf, version):
    """Read one catalog table commit through the harness's local backing store."""
    detail = with_cpu_session(
        lambda spark: spark.sql(f"DESCRIBE DETAIL {table}").first().asDict(), conf=conf)
    commit_path = os.path.join(
        urlparse(detail["location"]).path, "_delta_log", f"{version:020}.json")
    with open(commit_path, encoding="utf-8") as commit_file:
        return [json.loads(line) for line in commit_file]


def _latest_version(table, conf):
    return with_cpu_session(
        lambda spark: spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"],
        conf=conf)


def _row_tracking_domain_state(table, conf, require_latest_action=False):
    latest_version = _latest_version(table, conf)
    latest_domains = []
    current_domain = None
    for version in range(latest_version + 1):
        actions = _delta_log_actions(table, conf, version)
        domains = [action["domainMetadata"] for action in actions
                   if action.get("domainMetadata", {}).get("domain") == "delta.rowTracking"]
        assert len(domains) <= 1, \
            f"Expected at most one row-tracking domain action in version {version}: {domains}"
        if domains:
            current_domain = None if domains[0]["removed"] else domains[0]
        if version == latest_version:
            latest_domains = domains

    if require_latest_action:
        assert len(latest_domains) == 1, \
            f"Version {latest_version} did not commit its row-tracking domain intent"
        assert not latest_domains[0]["removed"]
    assert current_domain is not None, "The row-tracking domain was removed"
    configuration = json.loads(current_domain["configuration"])
    assert isinstance(configuration["rowIdHighWaterMark"], int)
    return configuration["rowIdHighWaterMark"]


def _server_owned_delta_state(table, conf):
    detail = with_cpu_session(
        lambda spark: spark.sql(f"DESCRIBE DETAIL {table}").first().asDict(recursive=True),
        conf=conf)
    properties = _normalize_catalog_properties(detail["properties"])
    return {
        "minReaderVersion": detail["minReaderVersion"],
        "minWriterVersion": detail["minWriterVersion"],
        "properties": {
            key: value for key, value in properties.items() if not key.startswith("user.")
        },
        "tableFeatures": sorted(detail["tableFeatures"]),
    }


def _stable_catalog_properties(properties):
    stable = _normalize_catalog_properties(properties)
    stable.pop("delta.lastUpdateVersion", None)
    return {key: value for key, value in stable.items() if not key.startswith("user.")}


def _assert_failed_create_did_not_publish(credential_fs, storage_root):
    failed_uri = credential_fs.getLastFailedCreatePath()
    assert failed_uri, "The injected filesystem failure did not record its target path"
    failed_path = os.path.realpath(urlparse(failed_uri).path)
    tables_root = os.path.realpath(os.path.join(storage_root, "__unitystorage", "tables"))
    assert os.path.commonpath([tables_root, failed_path]) == tables_root

    relative_path = os.path.relpath(failed_path, tables_root)
    table_directory = os.path.join(tables_root, relative_path.split(os.sep, 1)[0])
    assert not os.path.exists(failed_path), \
        f"The failed create left a partial target file at {failed_path}"
    delta_log = os.path.join(table_directory, "_delta_log")
    published_commits = [] if not os.path.isdir(delta_log) else [
        name for name in os.listdir(delta_log) if re.fullmatch(r"[0-9]{20}\.json", name)
    ]
    assert published_commits == [], \
        f"The failed create published Delta commits: {published_commits}"


def _assert_row_tracking_commit_reaches_catalog(
        proxy, start_index, table, conf, expected_high_water_mark):
    """Check generated row tracking in the exact staged file submitted to REST.

    Delta 4.3.0 does not send this generated DML metadata as a separate
    set-domain-metadata update. A clustered RTAS below covers that REST intent form.
    """
    requests = proxy.commit_requests_since(start_index)
    assert len(requests) == 1, f"Expected one Delta commit request, found {requests}"
    add_commits = [
        update["commit"] for update in requests[0]["updates"]
        if update.get("action") == "add-commit"
    ]
    assert len(add_commits) == 1, json.dumps(requests, sort_keys=True)
    commit = add_commits[0]
    assert commit["version"] == _latest_version(table, conf)

    detail = with_cpu_session(
        lambda spark: spark.sql(f"DESCRIBE DETAIL {table}").first().asDict(), conf=conf)
    staged_path = os.path.join(
        urlparse(detail["location"]).path, "_delta_log", "_staged_commits", commit["file-name"])
    assert os.path.getsize(staged_path) == commit["file-size"]
    with open(staged_path, encoding="utf-8") as commit_file:
        staged_actions = [json.loads(line) for line in commit_file]
    domains = [
        action["domainMetadata"] for action in staged_actions
        if action.get("domainMetadata", {}).get("domain") == "delta.rowTracking"
    ]
    assert len(domains) == 1 and not domains[0]["removed"], staged_actions
    assert json.loads(domains[0]["configuration"]) == {
        "domainName": "delta.rowTracking",
        "rowIdHighWaterMark": expected_high_water_mark,
    }


def _assert_clustering_intent_reaches_catalog(proxy, start_index, table, conf):
    requests = proxy.commit_requests_since(start_index)
    assert len(requests) == 1, f"Expected one Delta commit request, found {requests}"
    domain_updates = [
        update["updates"]["delta.clustering"]
        for update in requests[0]["updates"]
        if update.get("action") == "set-domain-metadata" and
        "delta.clustering" in update.get("updates", {})
    ]
    assert len(domain_updates) == 1, json.dumps(requests, sort_keys=True)

    add_commits = [
        update["commit"] for update in requests[0]["updates"]
        if update.get("action") == "add-commit"
    ]
    assert len(add_commits) == 1, json.dumps(requests, sort_keys=True)
    detail = with_cpu_session(
        lambda spark: spark.sql(f"DESCRIBE DETAIL {table}").first().asDict(), conf=conf)
    staged_path = os.path.join(
        urlparse(detail["location"]).path, "_delta_log", "_staged_commits",
        add_commits[0]["file-name"])
    with open(staged_path, encoding="utf-8") as commit_file:
        staged_actions = [json.loads(line) for line in commit_file]
    domains = [
        action["domainMetadata"] for action in staged_actions
        if action.get("domainMetadata", {}).get("domain") == "delta.clustering"
    ]
    assert len(domains) == 1 and not domains[0]["removed"], staged_actions
    staged_configuration = json.loads(domains[0]["configuration"])
    assert staged_configuration.pop("domainName") == "delta.clustering"
    assert domain_updates == [staged_configuration]


@delta_lake
@unity_catalog
def test_delta_rest_api_client_and_routing_detection():
    def check(spark):
        shim = spark_jvm().org.apache.spark.sql.delta.catalog.DeltaCatalogRestApiShim
        enabled = _new_delta_catalog()
        disabled = _new_delta_catalog(False)
        managed = _identifier(spark, "default", "managed_table")
        path = _identifier(spark, "delta", "/tmp/path_table")

        assert shim.isRestApiEnabled(enabled)
        assert not shim.isRestApiEnabled(disabled)
        assert shim.shouldRouteCreate(
            enabled, managed, _routing_properties())
        assert not shim.shouldRouteCreate(
            enabled, managed, _routing_properties(location="/tmp/external"))
        assert not shim.shouldRouteCreate(
            enabled, path, _routing_properties())
        assert shim.shouldRouteReplace(
            enabled, managed, _routing_properties())
        assert not shim.shouldRouteReplace(
            enabled, managed, _routing_properties(external=True))
        assert not shim.shouldRouteReplace(
            enabled, managed, _routing_properties(location="/tmp/external"))
        assert not shim.shouldRouteReplace(
            enabled, path, _routing_properties())

        # The catalog's captured session, not the active caller session, owns path routing.
        catalog_session = spark._jsparkSession.newSession()
        catalog_session.conf().set("spark.sql.runSQLOnFiles", "true")
        caller_session = spark._jsparkSession.newSession()
        caller_session.conf().set("spark.sql.runSQLOnFiles", "false")
        jvm_session = spark_jvm().org.apache.spark.sql.SparkSession
        try:
            jvm_session.setActiveSession(catalog_session)
            path_catalog = _new_delta_catalog()
            jvm_session.setActiveSession(caller_session)
            assert path_catalog.spark().equals(catalog_session)
            assert path_catalog.spark().sessionState().conf().runSQLonFile()
            assert not caller_session.sessionState().conf().runSQLonFile()
            assert not shim.shouldRouteCreate(
                path_catalog, path, _routing_properties())

            # In the reverse mismatch, the caller would incorrectly skip CPU REST routing.
            catalog_session.conf().set("spark.sql.runSQLOnFiles", "false")
            caller_session.conf().set("spark.sql.runSQLOnFiles", "true")
            jvm_session.setActiveSession(catalog_session)
            managed_catalog = _new_delta_catalog()
            jvm_session.setActiveSession(caller_session)
            assert managed_catalog.spark().equals(catalog_session)
            assert not managed_catalog.spark().sessionState().conf().runSQLonFile()
            assert caller_session.sessionState().conf().runSQLonFile()
            assert shim.isRestApiEnabled(managed_catalog)
            assert shim.shouldRouteCreate(
                managed_catalog, path, _routing_properties())
            assert shim.shouldRouteReplace(
                managed_catalog, path, _routing_properties())
        finally:
            jvm_session.setActiveSession(spark._jsparkSession)

    with_cpu_session(check)


@delta_lake
@unity_catalog
def test_delta_rest_direct_catalog_provider_delegates_routed_ctas_and_rtas(unity_catalog_server):
    conf = {**_catalog_conf(unity_catalog_server), "spark.sql.sources.default": "delta"}

    def check(spark):
        catalog = spark._jsparkSession.sessionState().catalogManager().catalog("unity")
        delegate_field = catalog.getClass().getDeclaredField("delegate")
        delegate_field.setAccessible(True)
        delta_catalog = delegate_field.get(catalog)
        shim = spark_jvm().org.apache.spark.sql.delta.catalog.DeltaCatalogRestApiShim
        assert shim.isRestApiEnabled(delta_catalog)

        # Requests Delta routes through its REST client are delegated to it and run on the GPU.
        for replace in (False, True):
            reason = _tag_direct_delta_catalog_write(spark, delta_catalog, replace=replace)
            assert "will run on GPU" in reason, reason
            # Delta treats only the exact lowercase "provider" key as a provider override, so
            # a differently-cased key does not make the write non-Delta.
            reason = _tag_direct_delta_catalog_write(
                spark, delta_catalog, replace=replace, provider=None,
                table_properties={"Provider": "parquet"})
            assert "will run on GPU" in reason, reason
            # A location bypasses Delta's REST routing, so the CPU catalog keeps the request.
            reason = _tag_direct_delta_catalog_write(
                spark, delta_catalog, replace=replace,
                table_properties={"location": "/tmp/rest-external"})
            assert "must run on CPU" in reason, reason

    with_cpu_session(check, conf=conf)


@delta_lake
@unity_catalog
def test_delta_rest_direct_catalog_non_delta_provider_stays_on_cpu():
    def check(spark):
        catalog_session = spark._jsparkSession.newSession()
        catalog_session.conf().set("spark.sql.sources.default", "parquet")
        jvm_session = spark_jvm().org.apache.spark.sql.SparkSession
        try:
            jvm_session.setActiveSession(catalog_session)
            catalog = _new_delta_catalog(False)
        finally:
            jvm_session.setActiveSession(spark._jsparkSession)

        assert catalog.spark().equals(catalog_session)
        assert spark.conf.get("spark.sql.sources.default") == "delta"
        assert catalog_session.conf().get("spark.sql.sources.default") == "parquet"
        shim = spark_jvm().org.apache.spark.sql.delta.catalog.DeltaCatalogRestApiShim
        assert not shim.isRestApiEnabled(catalog)
        for default_provider, provider in (("parquet", None), ("delta", "parquet")):
            catalog_session.conf().set("spark.sql.sources.default", default_provider)
            for replace in (False, True):
                reason = _tag_direct_delta_catalog_write(
                    spark, catalog, replace=replace, provider=provider)
                assert "non-Delta catalog writes must run on CPU" in reason, reason

    with_cpu_session(check, conf={"spark.sql.sources.default": "delta"})


@allow_non_gpu("AtomicReplaceTableExec", "CreateTableExec", *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_schema_only_create_and_replace_fall_back(unity_catalog_server):
    _, table = _new_table_name("delta_rest_schema_only")
    conf = _catalog_conf(unity_catalog_server)

    try:
        _assert_rest_fallback(
            lambda spark: spark.sql(f"""
                CREATE TABLE {table} (id BIGINT, value STRING)
                USING DELTA
                """).collect(), conf=conf, expected_cpu_class="CreateTableExec")
        original_identity = _catalog_identity_state(
            unity_catalog_server["tables_api"], table)

        _assert_rest_fallback(
            lambda spark: spark.sql(f"""
                REPLACE TABLE {table} (id BIGINT, value STRING, replacement BOOLEAN)
                USING DELTA
                """).collect(), conf=conf,
            expected_cpu_class="AtomicReplaceTableExec")
        replaced_identity = _catalog_identity_state(
            unity_catalog_server["tables_api"], table)
        assert replaced_identity["id"] == original_identity["id"]
        assert replaced_identity["location"] == original_identity["location"]
        assert with_cpu_session(
            lambda spark: spark.table(table).schema.simpleString(), conf=conf) == \
            "struct<id:bigint,value:string,replacement:boolean>"
    finally:
        _drop_table(table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec",
               "AtomicReplaceTableAsSelectExec", "OverwriteByExpressionExecV1",
               *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_domain_metadata_intent_reaches_catalog(unity_catalog_server):
    _, table = _new_table_name("delta_rest_domain_metadata")
    with _proxied_unity_catalog(unity_catalog_server) as (proxy, conf):
        try:
            _assert_rest_gpu(
                lambda spark: spark.sql(f"""
                    CREATE TABLE {table}
                    USING DELTA
                    CLUSTER BY (id)
                    AS SELECT * FROM VALUES
                        (1L, 'one'), (2L, 'two') AS source(id, value)
                    """).collect(), conf=conf,
                expected_gpu_class="GpuAtomicCreateTableAsSelectExec")

            commit_index = proxy.commit_request_count()
            _assert_rest_gpu(
                lambda spark: spark.sql(f"""
                    REPLACE TABLE {table}
                    USING DELTA
                    CLUSTER BY (id)
                    AS SELECT * FROM VALUES
                        (3L, 'three'), (4L, 'four') AS source(id, value)
                    """).collect(), conf=conf,
                expected_gpu_class="GpuAtomicReplaceTableAsSelectExec")
            _assert_clustering_intent_reaches_catalog(proxy, commit_index, table, conf)
            assert _table_rows(table, conf) == [(3, "three"), (4, "four")]
            assert proxy.errors == []
        finally:
            _drop_table(table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec", *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_non_delta_catalog_write_stays_on_cpu(unity_catalog_server):
    table_name, table = _new_table_name("delta_rest_non_delta")
    conf = _catalog_conf(unity_catalog_server)

    def create_parquet(spark):
        return spark.sql(f"""
            CREATE TABLE {table} USING PARQUET
            AS SELECT 1L AS id, 'parquet' AS value
            """).collect()

    try:
        cpu_error = _error_class(
            lambda: with_cpu_session(create_parquet, conf=conf))
        gpu_error = _assert_rest_error(
            create_parquet, conf=conf,
            expected_cpu_class="AtomicCreateTableAsSelectExec")
        assert gpu_error == cpu_error
        assert with_cpu_session(
            lambda spark: spark.sql(
                f"SHOW TABLES IN unity.default LIKE '{table_name}'").collect(), conf=conf) == []
    finally:
        _drop_table(table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec",
               "AtomicReplaceTableAsSelectExec", "OverwriteByExpressionExecV1",
               *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_managed_ctas_and_rtas_run_on_gpu(unity_catalog_server):
    _, table = _new_table_name("delta_rest_create_replace")
    with _proxied_unity_catalog(unity_catalog_server) as (proxy, conf):
        try:
            _assert_rest_gpu(
                lambda spark: spark.sql(f"""
                    CREATE TABLE {table}
                    USING DELTA
                    TBLPROPERTIES (
                        'ucTableId' = 'caller-must-not-own-this-id',
                        'user.intent.property' = 'before')
                    AS SELECT * FROM VALUES
                        (1L, 'one'), (2L, 'two') AS source(id, value)
                    """).collect(),
                conf=conf, expected_gpu_class="GpuAtomicCreateTableAsSelectExec")
            create_paths = proxy.create_request_paths()
            assert len(create_paths) == 2, create_paths
            assert create_paths[0].endswith("/staging-tables"), create_paths
            assert create_paths[1].endswith("/tables"), create_paths
            assert create_paths[0].rsplit("/", 1)[0] == create_paths[1].rsplit("/", 1)[0]
            detail = with_cpu_session(
                lambda spark: spark.sql(f"DESCRIBE DETAIL {table}").first().asDict(), conf=conf)
            table_info = unity_catalog_server["tables_api"].getTable(table, None, None)
            original_identity = _catalog_identity_state(
                unity_catalog_server["tables_api"], table)
            original_server_state = _server_owned_delta_state(table, conf)
            original_catalog_properties = _stable_catalog_properties(
                original_identity["properties"])
            _assert_catalog_commit_state(table, detail, table_info, conf)
            assert detail["properties"]["io.unitycatalog.tableId"] == table_info.getTableId()
            assert "ucTableId" not in detail["properties"]

            commit_index = proxy.commit_request_count()
            _assert_rest_gpu(
                lambda spark: spark.sql(f"""
                    REPLACE TABLE {table}
                    USING DELTA
                    TBLPROPERTIES ('user.intent.property' = 'after')
                    AS SELECT * FROM VALUES
                        (3L, 'three'), (4L, 'four') AS source(id, value)
                    """).collect(),
                conf=conf, expected_gpu_class="GpuAtomicReplaceTableAsSelectExec")
            requests = proxy.commit_requests_since(commit_index)
            assert len(requests) == 1, f"Expected one Delta commit request, found {requests}"
            property_updates = [
                update for update in requests[0]["updates"]
                if update.get("action") == "set-properties"
            ]
            assert len(property_updates) == 1, json.dumps(requests, sort_keys=True)
            assert property_updates[0]["updates"]["user.intent.property"] == "after", \
                json.dumps(requests, sort_keys=True)
            replaced = _catalog_identity_state(unity_catalog_server["tables_api"], table)
            replaced_detail = with_cpu_session(
                lambda spark: spark.sql(f"DESCRIBE DETAIL {table}").first().asDict(), conf=conf)
            replaced_info = unity_catalog_server["tables_api"].getTable(table, None, None)
            _assert_catalog_commit_state(table, replaced_detail, replaced_info, conf)
            assert replaced["id"] == original_identity["id"]
            assert replaced["location"] == original_identity["location"]
            assert _server_owned_delta_state(table, conf) == original_server_state
            assert _stable_catalog_properties(replaced["properties"]) == original_catalog_properties
            assert replaced_detail["properties"]["user.intent.property"] == "after"
            assert _table_rows(table, conf) == [(3, "three"), (4, "four")]
            assert_cpu_and_gpu_are_equal_collect_with_capture(
                lambda spark: spark.sql(f"SELECT id, value FROM {table} ORDER BY id"),
                exist_classes="GpuFileSourceScanExec", conf=conf, require_non_empty=True)
            assert proxy.errors == []
        finally:
            _drop_table(table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec",
               "AtomicReplaceTableAsSelectExec", "OverwriteByExpressionExecV1",
               *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_replace_validation_propagates_and_preserves_table(
        unity_catalog_server):
    _, table = _new_table_name("delta_rest_replace_validation")
    conf = _catalog_conf(unity_catalog_server)

    def invalid_replace(spark):
        return spark.sql(f"""
            REPLACE TABLE {table} USING DELTA LOCATION '/tmp/forbidden-replace-location'
            AS SELECT 2L AS id, 'invalid' AS value
            """).collect()

    try:
        _assert_rest_gpu(
            lambda spark: spark.sql(f"""
                CREATE TABLE {table} USING DELTA
                TBLPROPERTIES ('user.validation.property' = 'preserved')
                AS SELECT 1L AS id, 'original' AS value
                """).collect(), conf=conf,
            expected_gpu_class="GpuAtomicCreateTableAsSelectExec")
        before_state = with_cpu_session(
            lambda spark: _preserved_table_state(spark, table), conf=conf)
        before_catalog = _catalog_identity_state(
            unity_catalog_server["tables_api"], table)

        cpu_error = _error_class(
            lambda: with_cpu_session(invalid_replace, conf=conf))
        gpu_error = _assert_rest_error(
            invalid_replace, conf=conf,
            expected_cpu_class="AtomicReplaceTableAsSelectExec")
        assert gpu_error == cpu_error
        assert with_cpu_session(
            lambda spark: _preserved_table_state(spark, table), conf=conf) == before_state
        assert _catalog_identity_state(
            unity_catalog_server["tables_api"], table) == before_catalog
    finally:
        _drop_table(table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec",
               "AtomicReplaceTableAsSelectExec", "OverwriteByExpressionExecV1",
               *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_server_commit_rejection_propagates_and_aborts(unity_catalog_server):
    _, table = _new_table_name("delta_rest_server_rejection")

    with _proxied_unity_catalog(unity_catalog_server) as (proxy, conf):
        try:
            _assert_rest_gpu(
                lambda spark: spark.sql(f"""
                    CREATE TABLE {table} USING DELTA
                    TBLPROPERTIES ('user.rejection.property' = 'preserved')
                    AS SELECT 1L AS id, 'original' AS value
                    """).collect(), conf=conf,
                expected_gpu_class="GpuAtomicCreateTableAsSelectExec")
            before_state = with_cpu_session(
                lambda spark: _preserved_table_state(spark, table), conf=conf)
            before_catalog = _catalog_identity_state(
                unity_catalog_server["tables_api"], table)
            before_server_state = _server_owned_delta_state(table, conf)
            before_catalog_properties = _stable_catalog_properties(
                before_catalog["properties"])

            proxy.reject_next_commit()
            _assert_rest_gpu_failure(
                lambda spark: spark.sql(f"""
                    REPLACE TABLE {table} USING DELTA
                    TBLPROPERTIES ('user.rejection.property' = 'preserved')
                    AS SELECT 2L AS id, 'rejected' AS value
                    """).collect(), conf=conf,
                expected_gpu_class="GpuAtomicReplaceTableAsSelectExec",
                error_match=_SERVER_REJECTION_MESSAGE)
            assert proxy.rejected_body is not None
            assert before_catalog["id"] in proxy.rejected_body
            assert with_cpu_session(
                lambda spark: _preserved_table_state(spark, table), conf=conf) == before_state
            assert _catalog_identity_state(
                unity_catalog_server["tables_api"], table) == before_catalog

            _assert_rest_gpu(
                lambda spark: spark.sql(f"""
                    REPLACE TABLE {table} USING DELTA
                    TBLPROPERTIES ('user.rejection.property' = 'preserved')
                    AS SELECT 3L AS id, 'retry' AS value
                    """).collect(), conf=conf,
                expected_gpu_class="GpuAtomicReplaceTableAsSelectExec")
            retry_catalog = _catalog_identity_state(
                unity_catalog_server["tables_api"], table)
            assert retry_catalog["id"] == before_catalog["id"]
            assert retry_catalog["location"] == before_catalog["location"]
            assert _stable_catalog_properties(
                retry_catalog["properties"]) == before_catalog_properties
            assert _server_owned_delta_state(table, conf) == before_server_state
            assert _latest_version(table, conf) == before_state["identity"]["version"] + 1
            assert _table_rows(table, conf) == [(3, "retry")]
            assert proxy.errors == []
        finally:
            _drop_table(table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec", "ExecutedCommandExec",
               "OverwriteByExpressionExecV1", *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_metadata_changing_writes(unity_catalog_server):
    _, table = _new_table_name("delta_rest_metadata_writes")
    with _proxied_unity_catalog(unity_catalog_server) as (proxy, catalog_conf):
        # Persistent-deletion-vector mutations are a separate documented CPU fallback.
        conf = {**catalog_conf,
                "spark.databricks.delta.delete.deletionVectors.persistent": "false",
                "spark.databricks.delta.update.deletionVectors.persistent": "false",
                "spark.databricks.delta.merge.deletionVectors.persistent": "false"}
        try:
            # Partitioned Unity Catalog creates stay on the CPU, so it creates the table that the
            # accelerated operations below modify.
            _assert_rest_fallback(
                lambda spark: spark.sql(f"""
                    CREATE TABLE {table}
                    USING DELTA
                    PARTITIONED BY (p)
                    AS SELECT * FROM VALUES
                        (1L, 'one', 0), (2L, 'two', 1), (3L, 'three', 1)
                        AS source(id, value, p)
                    """).collect(), conf=conf,
                expected_cpu_class="AtomicCreateTableAsSelectExec")

            def dynamic_overwrite(spark):
                return spark.createDataFrame(
                    [(10, "ten", 0)], "id LONG, value STRING, p INT") \
                    .writeTo(table).overwritePartitions()

            # Without optimized write each task writes many small files, which the GPU writer
            # does slower than the CPU, so the overwrite stays on the CPU.
            _assert_rest_fallback(
                dynamic_overwrite, conf=conf,
                expected_cpu_class="DeltaDynamicPartitionOverwriteCommand")
            create_high_water_mark = _row_tracking_domain_state(
                table, conf, require_latest_action=True)
            optimized_conf = {**conf, "spark.databricks.delta.optimizeWrite.enabled": "true"}

            commit_index = proxy.commit_request_count()
            _assert_rest_gpu(dynamic_overwrite, conf=optimized_conf,
                             expected_gpu_class="GpuDeltaDynamicPartitionOverwriteCommand")
            overwrite_high_water_mark = _row_tracking_domain_state(
                table, conf, require_latest_action=True)
            assert overwrite_high_water_mark > create_high_water_mark
            _assert_row_tracking_commit_reaches_catalog(
                proxy, commit_index, table, conf, overwrite_high_water_mark)

            commit_index = proxy.commit_request_count()
            # Row tracking forces the rewrite scan onto the CPU, and copying every row to the GPU
            # is slower than rewriting on the CPU, so UPDATE stays on the CPU.
            _assert_rest_fallback(
                lambda spark: spark.sql(
                    f"UPDATE {table} SET value = 'TEN' WHERE id = 10").collect(),
                conf=conf, expected_cpu_class="UpdateCommand")
            update_high_water_mark = _row_tracking_domain_state(
                table, conf, require_latest_action=True)
            assert update_high_water_mark > overwrite_high_water_mark
            _assert_row_tracking_commit_reaches_catalog(
                proxy, commit_index, table, conf, update_high_water_mark)

            _assert_rest_gpu(
                lambda spark: spark.sql(f"DELETE FROM {table} WHERE id = 2").collect(), conf=conf,
                expected_gpu_class="GpuDeleteCommand")
            assert _row_tracking_domain_state(table, conf) == update_high_water_mark

            def merge(spark):
                source = f"delta_rest_source_{uuid.uuid4().hex}"
                spark.createDataFrame(
                    [(3, "THREE", 1), (4, "four", 1)], "id LONG, value STRING, p INT") \
                    .createOrReplaceTempView(source)
                return spark.sql(f"""
                    MERGE INTO {table} target USING {source} source ON target.id = source.id
                    WHEN MATCHED THEN UPDATE SET value = source.value
                    WHEN NOT MATCHED THEN INSERT *
                    """).collect()

            commit_index = proxy.commit_request_count()
            _assert_rest_gpu(merge, conf=conf, expected_gpu_class="GpuMergeIntoCommand")
            merge_high_water_mark = _row_tracking_domain_state(
                table, conf, require_latest_action=True)
            assert merge_high_water_mark > update_high_water_mark
            _assert_row_tracking_commit_reaches_catalog(
                proxy, commit_index, table, conf, merge_high_water_mark)
            assert _table_rows(table, conf) == [
                (3, "THREE", 1), (4, "four", 1), (10, "TEN", 0)]
            detail = with_cpu_session(
                lambda spark: spark.sql(f"DESCRIBE DETAIL {table}").first().asDict(), conf=conf)
            assert "rowTracking" in detail["tableFeatures"]
            assert proxy.errors == []
        finally:
            _drop_table(table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec",
               "AtomicReplaceTableAsSelectExec", "OverwriteByExpressionExecV1",
               *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_partitioned_writes_without_optimized_write_fall_back(
        unity_catalog_server):
    _, table = _new_table_name("delta_rest_partitioned_small_files")
    conf = {**_catalog_conf(unity_catalog_server),
            "spark.databricks.delta.optimizeWrite.enabled": "false"}
    source = "SELECT * FROM VALUES (1L, 'one', 0), (2L, 'two', 1) AS source(id, value, p)"
    try:
        _assert_rest_fallback(
            lambda spark: spark.sql(
                f"CREATE TABLE {table} USING DELTA PARTITIONED BY (p) AS {source}").collect(),
            conf=conf, expected_cpu_class="AtomicCreateTableAsSelectExec")
        _assert_rest_fallback(
            lambda spark: spark.sql(
                f"REPLACE TABLE {table} USING DELTA PARTITIONED BY (p) AS {source}").collect(),
            conf=conf, expected_cpu_class="AtomicReplaceTableAsSelectExec")
        # Appends to the partitioned table have the same small-files cost.
        _assert_rest_fallback(
            lambda spark: spark.sql(
                f"INSERT INTO {table} SELECT * FROM VALUES (3L, 'three', 1) "
                "AS source(id, value, p)").collect(),
            conf=conf, expected_cpu_class="AppendDataExecV1")
        assert _table_rows(table, conf) == [(1, "one", 0), (2, "two", 1), (3, "three", 1)]
    finally:
        _drop_table(table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec", *delta_meta_allow)
@delta_lake
@unity_catalog
@pytest.mark.parametrize("enable_via", ["session", "table_property"])
def test_delta_rest_partitioned_ctas_and_append_with_optimized_write_run_on_gpu(
        unity_catalog_server, enable_via):
    """Unity Catalog tables use column mapping, which optimized write must handle."""
    _, table = _new_table_name("delta_rest_partitioned_optimized")
    catalog_conf = _catalog_conf(unity_catalog_server)
    if enable_via == "session":
        conf = {**catalog_conf, "spark.databricks.delta.optimizeWrite.enabled": "true"}
        properties = ""
    else:
        conf = catalog_conf
        properties = "TBLPROPERTIES ('delta.autoOptimize.optimizeWrite' = 'true')"
    try:
        _assert_rest_gpu(
            lambda spark: spark.sql(f"""
                CREATE TABLE {table} USING DELTA PARTITIONED BY (p) {properties}
                AS SELECT * FROM VALUES (1L, 'one', 0), (2L, 'two', 1) AS source(id, value, p)
                """).collect(),
            conf=conf, expected_gpu_class="GpuAtomicCreateTableAsSelectExec")
        _assert_rest_gpu(
            lambda spark: spark.createDataFrame(
                [(3, "three", 0), (4, "four", 1)], "id LONG, value STRING, p INT")
                .writeTo(table).append(),
            conf=conf, expected_gpu_class="GpuAppendDataExecV1")
        assert _table_rows(table, conf) == [
            (1, "one", 0), (2, "two", 1), (3, "three", 0), (4, "four", 1)]
        detail = with_cpu_session(
            lambda spark: spark.sql(f"DESCRIBE DETAIL {table}").first().asDict(), conf=conf)
        assert "columnMapping" in detail["tableFeatures"]
    finally:
        _drop_table(table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec", *delta_meta_allow)
@delta_lake
@unity_catalog
@pytest.mark.parametrize("fail_suffix", [".parquet", ".json"],
                         ids=["data-file", "delta-commit"])
def test_delta_rest_failed_ctas_does_not_publish_partial_table(
        unity_catalog_server, fail_suffix):
    table_name, table = _new_table_name("delta_rest_failed_create")
    credential_fs = spark_jvm().com.nvidia.spark.rapids.tests.delta.CredentialTestFileSystem

    with _proxied_unity_catalog(unity_catalog_server) as (proxy, conf):
        try:
            credential_fs.failNextCreateEndingWith(fail_suffix)
            _assert_rest_gpu_failure(
                lambda spark: spark.sql(f"""
                    CREATE TABLE {table} USING DELTA
                    AS SELECT 1L AS id, 'failed' AS value
                    """).collect(), conf=conf,
                expected_gpu_class="GpuAtomicCreateTableAsSelectExec",
                error_match="Injected create failure")
            create_paths = proxy.create_request_paths()
            assert len(create_paths) == 1, create_paths
            assert create_paths[0].endswith("/staging-tables"), create_paths
            assert with_cpu_session(
                lambda spark: spark.sql(
                    f"SHOW TABLES IN unity.default LIKE '{table_name}'").collect(),
                conf=conf) == []
            _assert_failed_create_did_not_publish(
                credential_fs, unity_catalog_server["storage_root"])

            _assert_rest_gpu(
                lambda spark: spark.sql(f"""
                    CREATE TABLE {table} USING DELTA
                    AS SELECT 2L AS id, 'retry' AS value
                    """).collect(), conf=conf,
                expected_gpu_class="GpuAtomicCreateTableAsSelectExec")
            assert _table_rows(table, conf) == [(2, "retry")]
            history = with_cpu_session(
                lambda spark: spark.sql(f"DESCRIBE HISTORY {table}").collect(), conf=conf)
            assert len(history) == 1
            assert proxy.errors == []
        finally:
            credential_fs.clearInjectedFailure()
            _drop_table(table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec",
               "AtomicReplaceTableAsSelectExec", "OverwriteByExpressionExecV1",
               *delta_meta_allow)
@delta_lake
@unity_catalog
@pytest.mark.parametrize("failure_stage", ["data-file", "delta-commit"],
                         ids=["data-file", "delta-commit"])
def test_delta_rest_failed_rtas_preserves_table(
        unity_catalog_server, failure_stage):
    _, table = _new_table_name("delta_rest_failed_replace")
    conf = _catalog_conf(unity_catalog_server)
    credential_fs = spark_jvm().com.nvidia.spark.rapids.tests.delta.CredentialTestFileSystem

    try:
        _assert_rest_gpu(
            lambda spark: spark.sql(f"""
                CREATE TABLE {table} USING DELTA
                TBLPROPERTIES ('user.atomicity.property' = 'preserved')
                AS SELECT 1L AS id, 'original' AS value
                """).collect(), conf=conf,
            expected_gpu_class="GpuAtomicCreateTableAsSelectExec")
        before_state = with_cpu_session(
            lambda spark: _preserved_table_state(spark, table), conf=conf)
        before_detail = with_cpu_session(
            lambda spark: spark.sql(f"DESCRIBE DETAIL {table}").first().asDict(), conf=conf)
        before_catalog = _catalog_identity_state(
            unity_catalog_server["tables_api"], table)

        fail_suffix = ".parquet" if failure_stage == "data-file" else ".json"
        credential_fs.failNextCreateEndingWith(fail_suffix)
        failure_conf = dict(conf)
        if failure_stage == "delta-commit":
            # A one-shot staged-commit failure is otherwise retried by Delta.
            failure_conf["spark.databricks.delta.maxNonConflictCommitAttempts"] = "0"
        _assert_rest_gpu_failure(
            lambda spark: spark.sql(f"""
                REPLACE TABLE {table} USING DELTA
                TBLPROPERTIES ('user.atomicity.property' = 'preserved')
                AS SELECT 2L AS id, 'failed' AS value
                """).collect(), conf=failure_conf,
            expected_gpu_class="GpuAtomicReplaceTableAsSelectExec",
            error_match="Injected create failure")
        failed_uri = credential_fs.getLastFailedCreatePath()
        assert failed_uri, "The injected filesystem failure did not record its target path"
        if failure_stage == "delta-commit":
            delta_log_path = os.path.realpath(os.path.join(
                urlparse(before_detail["location"]).path, "_delta_log"))
            staged_commits_path = os.path.join(delta_log_path, "_staged_commits")
            failed_path = os.path.realpath(urlparse(failed_uri).path)
            assert os.path.commonpath([staged_commits_path, failed_path]) == \
                staged_commits_path
            assert not os.path.exists(failed_path)

        assert with_cpu_session(
            lambda spark: _preserved_table_state(spark, table), conf=conf) == before_state
        assert _catalog_identity_state(
            unity_catalog_server["tables_api"], table) == before_catalog

        _assert_rest_gpu(
            lambda spark: spark.sql(f"""
                REPLACE TABLE {table} USING DELTA
                TBLPROPERTIES ('user.atomicity.property' = 'preserved')
                AS SELECT 3L AS id, 'replacement' AS value
                """).collect(), conf=conf,
            expected_gpu_class="GpuAtomicReplaceTableAsSelectExec")
        assert _table_rows(table, conf) == [(3, "replacement")]
        assert _latest_version(table, conf) == before_state["identity"]["version"] + 1
    finally:
        credential_fs.clearInjectedFailure()
        _drop_table(table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec", *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_external_and_path_boundaries(
        unity_catalog_server, spark_tmp_path):
    _, external_table = _new_table_name("delta_rest_external")
    external_location = \
        f"s3://test-bucket0{unity_catalog_server['storage_root']}/{uuid.uuid4().hex}"
    path = f"{spark_tmp_path}/delta_rest_path"
    conf = _catalog_conf(unity_catalog_server)

    try:
        _assert_rest_fallback(
            lambda spark: spark.sql(f"""
                CREATE TABLE {external_table} USING DELTA LOCATION '{external_location}'
                AS SELECT 1L AS id, 'external' AS value
                """).collect(), conf=conf,
            expected_cpu_class="AtomicCreateTableAsSelectExec")
        assert_rapids_delta_write(
            lambda spark: spark.sql(f"""
                CREATE TABLE delta.`{path}` USING DELTA
                AS SELECT 2L AS id, 'path' AS value
                """).collect(), conf=conf,
            required_gpu_classes=["GpuRapidsDeltaWriteExec"], require_non_empty=True)
    finally:
        _drop_table(external_table, conf)


_EXISTING_TABLE_INITIAL_ROWS = (
    "SELECT * FROM VALUES (1L, 'one', 0), (2L, 'two', 1), (3L, 'three', 1) "
    "AS source(id, value, p)")


def _extra_row(spark):
    return spark.createDataFrame([(5, "five", 0)], "id LONG, value STRING, p INT")


# name -> (write, expected GPU class). Every write targets an existing partitioned managed table.
_EXISTING_TABLE_WRITES = {
    "insert_into_sql": (
        lambda spark, table: spark.sql(f"INSERT INTO {table} SELECT 6L, 'six', 1").collect(),
        "GpuAppendDataExecV1"),
    "insert_overwrite_no_partition_clause": (
        lambda spark, table: spark.sql(
            f"INSERT OVERWRITE {table} SELECT 7L, 'seven', 0").collect(),
        "GpuOverwriteByExpressionExecV1"),
    "insert_overwrite_static_partition": (
        lambda spark, table: spark.sql(
            f"INSERT OVERWRITE {table} PARTITION (p = 1) SELECT 8L, 'eight'").collect(),
        "GpuOverwriteByExpressionExecV1"),
    "writeTo_overwrite_condition": (
        lambda spark, table: _extra_row(spark).writeTo(table).overwrite(F.col("p") == 0),
        "GpuOverwriteByExpressionExecV1"),
    "v1_append_saveAsTable": (
        lambda spark, table: _extra_row(spark).write.format("delta").mode("append")
        .saveAsTable(table),
        "GpuAppendDataExecV1"),
    "v1_overwrite_saveAsTable": (
        lambda spark, table: _extra_row(spark).write.format("delta").mode("overwrite")
        .saveAsTable(table),
        "GpuOverwriteByExpressionExecV1"),
    "v1_replaceWhere": (
        lambda spark, table: _extra_row(spark).write.format("delta").mode("overwrite")
        .option("replaceWhere", "p = 0").saveAsTable(table),
        "GpuOverwriteByExpressionExecV1"),
    "insertInto": (
        lambda spark, table: _extra_row(spark).write.insertInto(table),
        "GpuAppendDataExecV1"),
    "insertInto_overwrite": (
        lambda spark, table: _extra_row(spark).write.insertInto(table, overwrite=True),
        "GpuOverwriteByExpressionExecV1"),
}


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec",
               "AtomicReplaceTableAsSelectExec", "OverwriteByExpressionExecV1",
               *delta_meta_allow)
@delta_lake
@unity_catalog
@pytest.mark.parametrize("write_name", list(_EXISTING_TABLE_WRITES), ids=idfn)
def test_delta_rest_existing_table_writes_match_cpu_and_run_on_gpu(
        unity_catalog_server, write_name):
    """Appends and overwrites of an existing managed table run on the GPU and match the CPU."""
    write, expected_gpu_class = _EXISTING_TABLE_WRITES[write_name]
    _, cpu_table = _new_table_name("delta_rest_existing_cpu")
    _, gpu_table = _new_table_name("delta_rest_existing_gpu")
    with _proxied_unity_catalog(unity_catalog_server) as (proxy, catalog_conf):
        conf = {**catalog_conf, "spark.databricks.delta.optimizeWrite.enabled": "true"}
        try:
            for table in (cpu_table, gpu_table):
                with_cpu_session(
                    lambda spark, t=table: spark.sql(
                        f"CREATE TABLE {t} USING DELTA PARTITIONED BY (p) AS "
                        f"{_EXISTING_TABLE_INITIAL_ROWS}").collect(), conf=conf)
            with_cpu_session(lambda spark: write(spark, cpu_table), conf=conf)
            commit_index = proxy.commit_request_count()
            _assert_rest_gpu(lambda spark: write(spark, gpu_table), conf=conf,
                             expected_gpu_class=expected_gpu_class)
            # The GPU write commits through the catalog, as the CPU write does.
            assert len(proxy.commit_requests_since(commit_index)) == 1
            assert _table_rows(gpu_table, conf) == _table_rows(cpu_table, conf)
            assert proxy.errors == []
        finally:
            _drop_table(cpu_table, conf)
            _drop_table(gpu_table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec", *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_dynamic_overwrite_with_table_property_optimized_write(unity_catalog_server):
    """The delta.autoOptimize.optimizeWrite table property alone keeps the overwrite on the GPU."""
    _, cpu_table = _new_table_name("delta_rest_dyn_prop_cpu")
    _, gpu_table = _new_table_name("delta_rest_dyn_prop_gpu")
    with _proxied_unity_catalog(unity_catalog_server) as (proxy, catalog_conf):
        # The session setting is left unset: an explicit session value would override the property.
        conf = {**catalog_conf,
                "spark.databricks.delta.delete.deletionVectors.persistent": "false",
                "spark.databricks.delta.update.deletionVectors.persistent": "false",
                "spark.databricks.delta.merge.deletionVectors.persistent": "false"}
        try:
            for table in (cpu_table, gpu_table):
                with_cpu_session(
                    lambda spark, t=table: spark.sql(
                        f"CREATE TABLE {t} USING DELTA PARTITIONED BY (p) "
                        "TBLPROPERTIES ('delta.autoOptimize.optimizeWrite' = 'true') AS "
                        f"{_EXISTING_TABLE_INITIAL_ROWS}").collect(), conf=conf)

            def dynamic_overwrite(spark, table):
                return spark.createDataFrame(
                    [(10, "ten", 0)], "id LONG, value STRING, p INT") \
                    .writeTo(table).overwritePartitions()

            with_cpu_session(lambda spark: dynamic_overwrite(spark, cpu_table), conf=conf)
            _assert_rest_gpu(lambda spark: dynamic_overwrite(spark, gpu_table), conf=conf,
                             expected_gpu_class="GpuDeltaDynamicPartitionOverwriteCommand")
            assert _table_rows(gpu_table, conf) == _table_rows(cpu_table, conf)
            assert proxy.errors == []
        finally:
            _drop_table(cpu_table, conf)
            _drop_table(gpu_table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec", *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_partitioned_rtas_with_optimized_write_runs_on_gpu(unity_catalog_server):
    """A partitioned RTAS keeps the table identity, column mapping and catalog intent."""
    _, table = _new_table_name("delta_rest_partitioned_rtas")
    with _proxied_unity_catalog(unity_catalog_server) as (proxy, catalog_conf):
        conf = {**catalog_conf, "spark.databricks.delta.optimizeWrite.enabled": "true"}
        try:
            _assert_rest_gpu(
                lambda spark: spark.sql(f"""
                    CREATE TABLE {table} USING DELTA PARTITIONED BY (p)
                    TBLPROPERTIES ('user.intent.property' = 'before')
                    AS {_EXISTING_TABLE_INITIAL_ROWS}""").collect(),
                conf=conf, expected_gpu_class="GpuAtomicCreateTableAsSelectExec")
            original = _catalog_identity_state(unity_catalog_server["tables_api"], table)
            commit_index = proxy.commit_request_count()
            _assert_rest_gpu(
                lambda spark: spark.sql(f"""
                    REPLACE TABLE {table} USING DELTA PARTITIONED BY (p)
                    TBLPROPERTIES ('user.intent.property' = 'after')
                    AS SELECT * FROM VALUES (4L, 'four', 0), (5L, 'five', 1), (6L, 'six', 1)
                        AS source(id, value, p)""").collect(),
                conf=conf, expected_gpu_class="GpuAtomicReplaceTableAsSelectExec")
            requests = proxy.commit_requests_since(commit_index)
            assert len(requests) == 1, requests
            replaced = _catalog_identity_state(unity_catalog_server["tables_api"], table)
            assert replaced["id"] == original["id"]
            assert replaced["location"] == original["location"]
            detail = with_cpu_session(
                lambda spark: spark.sql(f"DESCRIBE DETAIL {table}").first().asDict(), conf=conf)
            assert list(detail["partitionColumns"]) == ["p"]
            assert "columnMapping" in detail["tableFeatures"]
            assert detail["properties"]["user.intent.property"] == "after"
            assert _table_rows(table, conf) == [(4, "four", 0), (5, "five", 1), (6, "six", 1)]
            assert proxy.errors == []
        finally:
            _drop_table(table, conf)


@allow_non_gpu("AppendDataExecV1", "AtomicCreateTableAsSelectExec", "CacheTableExec",
               "InMemoryTableScanExec", *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_rtas_invalidates_cached_table(unity_catalog_server):
    """A GPU Unity Catalog RTAS drops the cache of the replaced table and reads the new data."""
    _, table = _new_table_name("delta_rest_cached_rtas")
    conf = _catalog_conf(unity_catalog_server)

    def prepare(spark):
        spark.sql(f"CREATE TABLE {table} USING DELTA AS "
                  "SELECT * FROM VALUES (1L, 'original') AS source(id, value)").collect()
        spark.sql(f"CACHE TABLE {table}").collect()
        assert spark.catalog.isCached(table)
        assert [tuple(r) for r in spark.table(table).collect()] == [(1, "original")]

    def replace(spark):
        assert spark.catalog.isCached(table)
        spark.sql(f"REPLACE TABLE {table} USING DELTA AS "
                  "SELECT * FROM VALUES (2L, 'replaced'), (3L, 'replaced') "
                  "AS source(id, value)").collect()
        assert not spark.catalog.isCached(table)
        assert [tuple(r) for r in spark.table(table).orderBy("id").collect()] == [
            (2, "replaced"), (3, "replaced")]

    try:
        # One GPU session so the cache created by prepare is visible to the captured RTAS.
        def run(spark):
            prepare(spark)
            replace(spark)

        _assert_rest_gpu(run, conf=conf, expected_gpu_class="GpuAtomicReplaceTableAsSelectExec")
    finally:
        _drop_table(table, conf)


@allow_non_gpu("ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_delete_and_persistent_deletion_vectors(unity_catalog_server):
    """Managed tables enable deletion vectors. DELETE rewrites files on the GPU when persistent
    deletion vectors are off, and stays on the CPU when it is configured to write them."""
    _, table = _new_table_name("delta_rest_dv_delete")
    base_conf = {k: v for k, v in _catalog_conf(unity_catalog_server).items()
                 if "deletionVectors" not in k}
    rewrite_conf = {
        **base_conf, "spark.databricks.delta.delete.deletionVectors.persistent": "false"}
    persistent_conf = {
        **base_conf, "spark.databricks.delta.delete.deletionVectors.persistent": "true"}

    def deletion_vectors_added(spark):
        row = spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()
        return int(row["operationMetrics"].get("numDeletionVectorsAdded", "0"))

    try:
        with_cpu_session(
            lambda spark: spark.sql(
                f"CREATE TABLE {table} USING DELTA AS SELECT /*+ COALESCE(1) */ * FROM VALUES "
                "(1L, 'one'), (2L, 'two'), (3L, 'three'), (4L, 'four') AS source(id, value)"
            ).collect(), conf=base_conf)
        detail = with_cpu_session(
            lambda spark: spark.sql(f"DESCRIBE DETAIL {table}").first().asDict(), conf=base_conf)
        assert detail["properties"]["delta.enableDeletionVectors"] == "true"

        _assert_rest_gpu(
            lambda spark: spark.sql(f"DELETE FROM {table} WHERE id = 1").collect(),
            conf=rewrite_conf, expected_gpu_class="GpuDeleteCommand")
        assert _table_rows(table, base_conf) == [(2, "two"), (3, "three"), (4, "four")]
        assert with_cpu_session(deletion_vectors_added, conf=base_conf) == 0

        _assert_rest_fallback(
            lambda spark: spark.sql(f"DELETE FROM {table} WHERE id = 2").collect(),
            conf=persistent_conf, expected_cpu_class="DeleteCommand")
        assert _table_rows(table, base_conf) == [(3, "three"), (4, "four")]
        assert with_cpu_session(deletion_vectors_added, conf=base_conf) > 0

        def merge(spark):
            source = f"delta_rest_dv_merge_source_{uuid.uuid4().hex}"
            spark.createDataFrame([(3, "THREE")], "id LONG, value STRING") \
                .createOrReplaceTempView(source)
            return spark.sql(f"""
                MERGE INTO {table} target USING {source} source ON target.id = source.id
                WHEN MATCHED THEN UPDATE SET value = source.value""").collect()

        _assert_rest_fallback(
            merge, conf={**base_conf, "spark.databricks.delta.merge.deletionVectors.persistent":
                         "true"},
            expected_cpu_class="MergeIntoCommand")
        _assert_rest_gpu(
            merge, conf={**base_conf, "spark.databricks.delta.merge.deletionVectors.persistent":
                         "false"},
            expected_gpu_class="GpuMergeIntoCommand")
        assert _table_rows(table, base_conf) == [(3, "THREE"), (4, "four")]
    finally:
        _drop_table(table, base_conf)


@allow_non_gpu("ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_dml_with_default_persistent_deletion_vector_confs_falls_back(
        unity_catalog_server):
    """With the persistent deletion-vector confs unset, DELETE, UPDATE and MERGE stay on the CPU
    for a managed table, which has deletion vectors enabled."""
    _, table = _new_table_name("delta_rest_dv_default")
    base_conf = {k: v for k, v in _catalog_conf(unity_catalog_server).items()
                 if "deletionVectors" not in k}

    def merge(spark):
        source = f"delta_rest_dv_default_source_{uuid.uuid4().hex}"
        spark.createDataFrame([(3, "THREE")], "id LONG, value STRING") \
            .createOrReplaceTempView(source)
        return spark.sql(f"""
            MERGE INTO {table} target USING {source} source ON target.id = source.id
            WHEN MATCHED THEN UPDATE SET value = source.value""").collect()

    try:
        with_cpu_session(
            lambda spark: spark.sql(
                f"CREATE TABLE {table} USING DELTA AS SELECT /*+ COALESCE(1) */ * FROM VALUES "
                "(1L, 'one'), (2L, 'two'), (3L, 'three'), (4L, 'four') AS source(id, value)"
            ).collect(), conf=base_conf)
        _assert_rest_fallback(
            lambda spark: spark.sql(f"DELETE FROM {table} WHERE id = 1").collect(),
            conf=base_conf, expected_cpu_class="DeleteCommand")
        _assert_rest_fallback(
            lambda spark: spark.sql(
                f"UPDATE {table} SET value = 'TWO' WHERE id = 2").collect(),
            conf=base_conf, expected_cpu_class="UpdateCommand")
        _assert_rest_fallback(merge, conf=base_conf, expected_cpu_class="MergeIntoCommand")
        assert _table_rows(table, base_conf) == [(2, "TWO"), (3, "THREE"), (4, "four")]
    finally:
        _drop_table(table, base_conf)


@allow_non_gpu("ExecutedCommandExec", *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_dynamic_partition_overwrite_with_persistent_deletion_vectors(
        unity_catalog_server):
    """Dynamic partition overwrite stays on the CPU when persistent deletion vectors are set."""
    _, table = _new_table_name("delta_rest_dv_dpo")
    base_conf = {k: v for k, v in _catalog_conf(unity_catalog_server).items()
                 if "deletionVectors" not in k}
    base_conf["spark.databricks.delta.optimizeWrite.enabled"] = "true"

    def overwrite(spark):
        return spark.createDataFrame([(10, "ten", 0)], "id LONG, value STRING, p INT") \
            .writeTo(table).overwritePartitions()

    try:
        with_cpu_session(
            lambda spark: spark.sql(
                f"CREATE TABLE {table} USING DELTA PARTITIONED BY (p) AS "
                f"{_EXISTING_TABLE_INITIAL_ROWS}").collect(), conf=base_conf)
        _assert_rest_fallback(
            overwrite,
            conf={**base_conf, "spark.databricks.delta.dynamicPartitionOverwrite.enabled": "true",
                  "spark.databricks.delta.delete.deletionVectors.persistent": "true"},
            expected_cpu_class="DeltaDynamicPartitionOverwriteCommand")
    finally:
        _drop_table(table, base_conf)


@allow_non_gpu("AppendDataExecV1", "OverwriteByExpressionExecV1", "AtomicCreateTableAsSelectExec",
               "ExecutedCommandExec",                *delta_meta_allow)
@delta_lake
@unity_catalog
def test_delta_rest_insert_overwrite_dynamic_mode_through_sql(unity_catalog_server):
    """INSERT OVERWRITE with partitionOverwriteMode=dynamic matches the CPU and runs on the GPU."""
    _, cpu_table = _new_table_name("delta_rest_sql_dyn_cpu")
    _, gpu_table = _new_table_name("delta_rest_sql_dyn_gpu")
    conf = {**_catalog_conf(unity_catalog_server),
            "spark.databricks.delta.optimizeWrite.enabled": "true",
            "spark.databricks.delta.delete.deletionVectors.persistent": "false",
            "spark.databricks.delta.update.deletionVectors.persistent": "false",
            "spark.databricks.delta.merge.deletionVectors.persistent": "false",
            "spark.sql.sources.partitionOverwriteMode": "dynamic"}
    write = lambda spark, table: spark.sql(
        f"INSERT OVERWRITE {table} SELECT 7L, 'seven', 0").collect()
    try:
        for table in (cpu_table, gpu_table):
            with_cpu_session(
                lambda spark, t=table: spark.sql(
                    f"CREATE TABLE {t} USING DELTA PARTITIONED BY (p) AS "
                    f"{_EXISTING_TABLE_INITIAL_ROWS}").collect(), conf=conf)
        with_cpu_session(lambda spark: write(spark, cpu_table), conf=conf)
        _assert_rest_gpu(lambda spark: write(spark, gpu_table), conf=conf,
                         expected_gpu_class=_DYNAMIC_MODE_GPU_CLASS)
        rows = _table_rows(gpu_table, conf)
        assert rows == _table_rows(cpu_table, conf)
        # Only partition 0 was replaced.
        assert rows == [(2, "two", 1), (3, "three", 1), (7, "seven", 0)]
    finally:
        _drop_table(cpu_table, conf)
        _drop_table(gpu_table, conf)


_DYNAMIC_MODE_GPU_CLASS = "GpuDeltaDynamicPartitionOverwriteCommand"

# Overwrite forms of an existing partitioned table: name -> (write, CPU fallback class).
_OVERWRITE_FORMS = {
    "insert_overwrite": (
        _EXISTING_TABLE_WRITES["insert_overwrite_no_partition_clause"][0],
        "OverwriteByExpressionExecV1"),
    "insert_overwrite_static_partition": (
        _EXISTING_TABLE_WRITES["insert_overwrite_static_partition"][0],
        "OverwriteByExpressionExecV1"),
    "writeTo_overwrite_condition": (
        _EXISTING_TABLE_WRITES["writeTo_overwrite_condition"][0],
        "OverwriteByExpressionExecV1"),
    "insertInto_overwrite": (
        _EXISTING_TABLE_WRITES["insertInto_overwrite"][0], "OverwriteByExpressionExecV1"),
}


@allow_non_gpu("AppendDataExecV1", "OverwriteByExpressionExecV1", "AtomicCreateTableAsSelectExec",
               *delta_meta_allow)
@delta_lake
@unity_catalog
@pytest.mark.parametrize("form", list(_OVERWRITE_FORMS), ids=idfn)
def test_delta_rest_partitioned_overwrite_without_optimized_write_falls_back(
        unity_catalog_server, form):
    write, cpu_class = _OVERWRITE_FORMS[form]
    _, table = _new_table_name("delta_rest_overwrite_small_files")
    conf = {**_catalog_conf(unity_catalog_server),
            "spark.databricks.delta.optimizeWrite.enabled": "false"}
    try:
        with_cpu_session(
            lambda spark: spark.sql(
                f"CREATE TABLE {table} USING DELTA PARTITIONED BY (p) AS "
                f"{_EXISTING_TABLE_INITIAL_ROWS}").collect(), conf=conf)
        _assert_rest_fallback(lambda spark: write(spark, table), conf=conf,
                              expected_cpu_class=cpu_class)
    finally:
        _drop_table(table, conf)


_UNPARTITIONED_WRITES = {
    "insert_into_sql": (
        lambda spark, table: spark.sql(f"INSERT INTO {table} SELECT 6L, 'six'").collect(),
        "GpuAppendDataExecV1"),
    "insert_overwrite": (
        lambda spark, table: spark.sql(f"INSERT OVERWRITE {table} SELECT 7L, 'seven'").collect(),
        "GpuOverwriteByExpressionExecV1"),
    "v1_append_saveAsTable": (
        lambda spark, table: spark.createDataFrame([(5, "five")], "id LONG, value STRING")
        .write.format("delta").mode("append").saveAsTable(table),
        "GpuAppendDataExecV1"),
    "v1_overwrite_saveAsTable": (
        lambda spark, table: spark.createDataFrame([(5, "five")], "id LONG, value STRING")
        .write.format("delta").mode("overwrite").saveAsTable(table),
        "GpuOverwriteByExpressionExecV1"),
}


@allow_non_gpu("AppendDataExecV1", "OverwriteByExpressionExecV1", "AtomicCreateTableAsSelectExec",
               *delta_meta_allow)
@delta_lake
@unity_catalog
@pytest.mark.parametrize("write_name", list(_UNPARTITIONED_WRITES), ids=idfn)
def test_delta_rest_unpartitioned_existing_table_writes_run_on_gpu(
        unity_catalog_server, write_name):
    """Appends and overwrites of an unpartitioned table run on the GPU without optimized write."""
    write, expected_gpu_class = _UNPARTITIONED_WRITES[write_name]
    _, cpu_table = _new_table_name("delta_rest_unpart_cpu")
    _, gpu_table = _new_table_name("delta_rest_unpart_gpu")
    with _proxied_unity_catalog(unity_catalog_server) as (proxy, catalog_conf):
        conf = {**catalog_conf, "spark.databricks.delta.optimizeWrite.enabled": "false"}
        initial = ("SELECT * FROM VALUES (1L, 'one'), (2L, 'two') AS source(id, value)")
        try:
            for table in (cpu_table, gpu_table):
                with_cpu_session(
                    lambda spark, t=table: spark.sql(
                        f"CREATE TABLE {t} USING DELTA AS {initial}").collect(), conf=conf)
            with_cpu_session(lambda spark: write(spark, cpu_table), conf=conf)
            commit_index = proxy.commit_request_count()
            _assert_rest_gpu(lambda spark: write(spark, gpu_table), conf=conf,
                             expected_gpu_class=expected_gpu_class)
            assert len(proxy.commit_requests_since(commit_index)) == 1
            assert _table_rows(gpu_table, conf) == _table_rows(cpu_table, conf)
            assert proxy.errors == []
        finally:
            _drop_table(cpu_table, conf)
            _drop_table(gpu_table, conf)
