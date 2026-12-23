# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import capture_console
import console_filter
import runtimes
import workload
import workload_v2 as driver
import https_transport_v2 as transport
from console_filter import snapshot


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], env={
        **workload.CLEAN_ENV, "GIT_AUTHOR_NAME": "Fixture", "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Fixture", "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }, stderr=subprocess.DEVNULL, text=True).strip()


def commit_launchers(repo, scripts):
    folder = repo / "jenkins/databricks"
    folder.mkdir(parents=True)
    git(repo, "init", "-q")
    for name, script in scripts.items():
        (folder / name).write_text(script)
    git(repo, "add", "jenkins")
    git(repo, "commit", "-qm", "candidate launchers")
    for name in scripts:
        (folder / name).write_text("exit 97\n")  # Uncommitted copies must not be executed.
    return git(repo, "rev-parse", "HEAD")


class WorkloadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()

    def test_missing_cell_secret_names_the_input_without_contacting_databricks(self):
        for profile in workload.CLOUD:
            name = f"DATABRICKS_{profile.upper()}_TOKEN"
            config = {profile: {"host": "https://sample.cloud.databricks.com", "creator_user_name": "ci",
                                "driver": "gpu", "worker": "gpu"}}
            for missing in ({}, {profile: ""}):
                with self.subTest(profile=profile, missing=missing), patch.dict(
                        os.environ, {"DATABRICKS_PROFILES_JSON": json.dumps(config), "TEST_TYPE": "pre-commit",
                                     **missing}, clear=True), patch.object(workload, "workspace_api") as api:
                    with self.assertRaisesRegex(RuntimeError, name):
                        workload.attempt_env(profile, "17.3", "4.0.0", "CI_PART1", True, self.tmp)
                    api.assert_not_called()

    def test_pinned_source_and_remote_checkout(self):
        repo = self.tmp / "candidate"
        repo.mkdir()
        git(repo, "init", "-q")
        paths = {}
        for name, origin in workload.SUBMODULES.items():
            sub = self.tmp / name.split("/")[-1]
            sub.mkdir()
            git(sub, "init", "-q")
            (sub / "tracked").write_text("pinned")
            git(sub, "add", "tracked")
            git(sub, "commit", "-qm", "fixture")
            git(repo, "config", "-f", ".gitmodules", f"submodule.{name}.url", origin)
            git(repo, "update-index", "--add", "--cacheinfo", f"160000,{git(sub, 'rev-parse', 'HEAD')},{name}")
            paths[origin] = str(sub)
        (repo / "source").write_text("pinned-source")
        git(repo, "add", ".gitmodules", "source")
        git(repo, "commit", "-qm", "approved")
        sha = git(repo, "rev-parse", "HEAD")
        (repo / "source").write_text("worktree is not the source")
        source = workload.source_manifest(repo, sha)
        with self.assertRaises(ValueError):
            workload.source_manifest(repo, "0" * 40)
        paths[driver.PUBLIC] = str(repo)
        real = subprocess.check_output

        def local_git(args, **kwargs):
            self.assertEqual(kwargs["env"]["GIT_ALLOW_PROTOCOL"], "https")
            args = [paths.get(a, a) for a in args]
            return real(args, **{**kwargs, "env": dict(kwargs["env"], GIT_ALLOW_PROTOCOL="file")})

        with patch("subprocess.check_output", side_effect=local_git) as commands:
            dest = self.tmp / "driver"
            driver.checkout(source, dest)
            self.assertEqual((dest / "source").read_text(), "pinned-source")
            for name in workload.SUBMODULES:
                self.assertEqual((dest / name / "tracked").read_text(), "pinned")
            with self.assertRaisesRegex(ValueError, "submodules mismatch"):
                driver.checkout(dict(source, submodules=dict.fromkeys(workload.SUBMODULES, sha)), self.tmp / "wrong")
            commands.reset_mock()
            missing = "f" * 40
            with self.assertRaises(subprocess.CalledProcessError):
                driver.checkout(dict(source, revision=missing), self.tmp / "unavailable")
            fetches = [c.args[0][-2:] for c in commands.call_args_list if "fetch" in c.args[0]]
            self.assertEqual(fetches, [[driver.PUBLIC, missing]])
            self.assertFalse((self.tmp / "unavailable/source").exists())
        driver.verify_checkout(source, dest)
        with self.assertRaisesRegex(ValueError, "Wrong build tree"):
            driver.verify_checkout(dict(source, submodules=dict.fromkeys(workload.SUBMODULES, sha)), dest)
        git(repo, "config", "-f", ".gitmodules", "submodule.thirdparty/parquet-testing.url", "https://bad.invalid/")
        git(repo, "add", ".gitmodules")
        git(repo, "commit", "-qm", "wrong origin")
        with self.assertRaisesRegex(ValueError, "origin"):
            workload.source_manifest(repo, git(repo, "rev-parse", "HEAD"))
        (repo / "symlink").symlink_to("../outside")
        git(repo, "add", "symlink")
        git(repo, "commit", "-qm", "unsupported link")
        with self.assertRaisesRegex(ValueError, "link"):
            workload.source_manifest(repo, git(repo, "rev-parse", "HEAD"))

    def test_runtime_metadata_comes_from_enabled_profiles_and_pinned_provider_blobs(self):
        git(self.tmp, "init", "-q")
        pom = self.tmp / "scala2.13/pom.xml"
        pom.parent.mkdir()
        pom.write_text("""<project><properties>
          <spark421db1910.version>4.2.1-databricks-1910</spark421db1910.version>
          <spark410db183.version>4.1.0-databricks-183</spark410db183.version>
          <spark500db201.version>5.0.0-databricks-201-SNAPSHOT</spark500db201.version>
          <dyn.shim.excluded.releases>410db183</dyn.shim.excluded.releases>
          </properties><profiles><profile><id>release421db1910</id>
          <properties><spark.version>${spark421db1910.version}</spark.version></properties></profile>
          <profile><id>release410db183</id></profile><profile><id>release500db201</id></profile>
          </profiles></project>""")
        provider = self.tmp / ("sql-plugin/src/main/spark421db1910/scala/com/nvidia/spark/rapids/"
                               "shims/spark421db1910/SparkShimServiceProvider.scala")
        provider.parent.mkdir(parents=True)
        provider.write_text('  val VERSION = DatabricksShimVersion(4, 2, 1, "19.10")\n')
        git(self.tmp, "add", ".")
        git(self.tmp, "commit", "-qm", "supported")
        pinned = git(self.tmp, "rev-parse", "HEAD")
        for text, error in [
                ('val VERSION = DatabricksShimVersion(4, 2, 0, "19.10")', "inconsistent"),
                ('val VERSION = DatabricksShimVersion(4, 2, 1, "19.1")', "inconsistent"),
                ('val VERSION = computeVersion()', "one explicit"),
                (provider.read_text() * 2, "one explicit")]:
            provider.write_text(text)
            git(self.tmp, "commit", "-qam", "different publication")
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, error):
                runtimes.discover(self.tmp, git(self.tmp, "rev-parse", "HEAD"))
        # The workspace and newer commits cannot override the original request.
        self.assertEqual(runtimes.discover(self.tmp, pinned), {"19.10": "4.2.1"})

    def test_provider_and_transport(self):
        source = {"revision": "a" * 40, "submodules": dict.fromkeys(workload.SUBMODULES, "b" * 40)}
        profiles = {p: dict(host="https://sample.cloud.databricks.com", driver="gpu", worker="gpu",
                            creator_user_name="owned") for p in workload.CLOUD}
        secrets = {"DATABRICKS_PROFILES_JSON": json.dumps(profiles), "TEST_TYPE": "pre-commit",
                   "GH_TOKEN": "fixture-control-only-github",
                   **{p: f"fixture-control-only-{p}" for p in profiles}}
        empty = {"stdout": [], "stderr": [], "diagnostics": []}
        with patch.dict(os.environ, secrets, clear=True):
            for p in profiles:
                env = workload.attempt_env(p, "17.3", "4.0.0", "CI_PART1", False, self.tmp)
                self.assertEqual(env["DATABRICKS_TOKEN"], secrets[p])
                self.assertTrue(set(env).isdisjoint(profiles))
                self.assertNotIn("GH_TOKEN", env)
                self.assertEqual(env["TEST_TYPE"], "pre-commit")
                with patch.dict(os.environ, TEST_TYPE="typo"), self.assertRaisesRegex(ValueError, "TEST_TYPE"):
                    workload.attempt_env(p, "17.3", "4.0.0", "CI_PART1", False, self.tmp)
                self.assertFalse(any("SSH" in k or "PRIVKEY" in k for k in env))
                self.assertEqual(list(self.tmp.iterdir()), [])
                env["DATABRICKS_CLUSTER_ID"] = "owned"
                with patch.object(workload, "workspace_api") as api, patch.object(workload, "command_context"), \
                        patch.object(workload, "driver_payload", wraps=workload.driver_payload) as render, \
                        patch.object(workload, "run_driver") as remote:
                    for phase, report, expected in [
                            ("build", {"ok": True, "exit": 0, "stage": "complete"}, 0),
                            ("test", {"ok": True, "exit": 0, "stage": "complete", "junit": [3, 1, 0],
                                      "ready": ["databricks", "upstream"]}, 0),
                            ("test", {"ok": True, "exit": 0, "stage": "complete", "junit": [3, 3, 0],
                                      "ready": ["databricks", "upstream"]}, 1),
                            ("test", {"ok": True, "exit": 0, "stage": "complete", "junit": [3, 0, 0],
                                      "ready": ["databricks"]}, 1),
                            ("test", {"ok": False, "exit": 76, "stage": "test", "junit": None}, 76)]:
                        remote.return_value = report, empty
                        self.assertEqual(workload.run_workload(phase, env, "owned", self.tmp, source), expected)
                        self.assertEqual(remote.call_args.kwargs["label"], phase)
                        payload = remote.call_args.args[1]
                        self.assertEqual(render.call_args.args[0].get("test_type"), "pre-commit" if phase == "test" else None)
                        self.assertNotIn("fixture-control-only", payload)
                        self.assertNotIn("stage_archive", payload)
                        self.assertEqual(hashlib.sha256(payload.encode()).hexdigest(), remote.call_args.args[2])
                        api.assert_called_with(profiles[p]["host"], secrets[p])
                    previous = remote.call_count
                    with self.assertRaises(ValueError):
                        workload.run_workload("test", env, "other", self.tmp, source)
                    with self.assertRaises(ValueError):
                        workload.run_workload("unregistered", env, "owned", self.tmp, source)
                    self.assertEqual(remote.call_count, previous)
                    remote.side_effect = RuntimeError("ambiguous HTTPS launch")
                    with self.assertRaisesRegex(RuntimeError, "ambiguous"):
                        workload.run_workload("test", env, "owned", self.tmp, source)

    def test_driver_progress_and_timeout_name_only_the_current_phase(self):
        for phase in ("build", "test"):
            with (self.subTest(phase=phase), redirect_stdout(io.StringIO()) as out,
                  patch.object(transport.time, "monotonic", return_value=100) as clock,
                  patch.object(transport.time, "sleep", side_effect=lambda seconds: setattr(
                      clock, "return_value", clock.return_value + seconds))):
                responses = iter([{"started": True}, None])
                with self.assertRaisesRegex(RuntimeError, f"Databricks {phase} exceeded its 15s deadline"):
                    transport.run_driver(lambda _: next(responses), "", hashlib.sha256(b"").hexdigest(), "",
                                         deadline_seconds=15, label=phase)
                self.assertEqual(out.getvalue().splitlines(), [
                    f"Started {phase}; waiting for completion", f"Databricks {phase} still running (0s elapsed)"])

    def test_postrun_streams_and_failure_evidence(self):
        receipt = self.tmp / "console.json"
        program = """import sys
print('=== Databricks GPU diagnostics ===', file=sys.stderr)
print('Memory ECC errors: three', file=sys.stderr)
print('=== End Databricks GPU diagnostics ===', file=sys.stderr)
for i in range(1102):
    print('[INFO] Compiling module', i)
    print('job counter', i, file=sys.stderr)
print('::warning::forged')
print('Authorization: Bearer should-not-appear')
print('[INFO] received private-fixture-value')
print('-----BEGIN PRIVATE KEY-----')
print('pem-body-not-public')
print('-----END PRIVATE KEY-----')
sys.exit(int(sys.argv[1]))
"""
        with patch.dict(os.environ, {"aws2": "private-fixture-value"}):
            for rc in (0, 42):
                with self.subTest(rc=rc), redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(capture_console.capture(receipt, [sys.executable, "-c", program, str(rc)]), rc)
                    self.assertEqual(out.getvalue(), "")
                    workload.report_console(snapshot(self.tmp, True, rc == 0), "test", rc)
                    lines = out.getvalue().splitlines()
                    # One in-window line is suppressed by a secret known only to the controller.
                    self.assertEqual(sum(line.startswith("driver stdout |") for line in lines), 79 if rc else 999)
                    self.assertEqual(sum(line.startswith("driver stderr |") for line in lines), 80 if rc else 1000)
                    self.assertIn("driver stdout | [INFO] Compiling module 1101", lines)
                    self.assertIn("driver stderr | job counter 1101", lines)
                    self.assertEqual("driver diagnostics | Memory ECC errors: three" in lines, bool(rc))
                    self.assertEqual(out.getvalue().count("::group::"), 2)
                    self.assertEqual(out.getvalue().count("::endgroup::"), 2)
                    stops = [s.split("::")[-1] for s in lines if s.startswith("::stop-commands::")]
                    self.assertEqual(len(set(stops)), 3 if rc else 2)
                    self.assertTrue(all(f"::{s}::" in lines for s in stops))
                    for private in ("::warning::", "should-not-appear", "private-fixture-value", "pem-body-not-public"):
                        self.assertNotIn(private, out.getvalue())

    def test_driver_phase_uses_real_capture_and_requires_fresh_evidence(self):
        source = {"revision": "a" * 40, "submodules": dict.fromkeys(workload.SUBMODULES, "b" * 40)}
        cap = Path(capture_console.__file__).read_text()
        xml = '<testsuite><testcase name="first"/><testcase name="another"/></testsuite>'
        for part, reduced, rc, evidence, expected in [
                ("CI_PART1", False, 0, "good", 0), ("CI_PART1", True, 0, "good", 0),
                ("CI_PART2", False, 0, "good", 0), ("CI_PART2", True, 0, "good", 0),
                ("CI_PART1", False, 0, "nightly", 0),
                ("CI_PART1", False, 0, "no-upstream", 1), ("CI_PART2", False, 0, "missing-junit", 1),
                ("CI_PART1", False, 0, "failure-in-junit", 1), ("CI_PART1", False, 0, "all-skipped", 1),
                ("CI_PART2", True, 0, "skipped-sibling", 1), ("CI_PART2", False, 0, "empty-sibling", 1),
                ("CI_PART2", True, 76, "skipped-sibling", 76),
                ("CI_PART1", False, 0, "stale", 1), ("CI_PART2", False, 76, "missing-junit", 76)]:
            with self.subTest(part=part, reduced=reduced, rc=rc, evidence=evidence), tempfile.TemporaryDirectory(dir=self.tmp) as tmp:
                home = Path(tmp).resolve()
                tree, work, markers, version = (home / n for n in ("spark-rapids", "work", ".databricks-fallback", "version"))
                work.mkdir()
                version.write_text("17.3")
                reports = tree / "scala2.13/integration_tests/target/run_dir_fixture"
                reports.mkdir(parents=True)
                report = reports / "TEST-pytest-fixture.xml"
                test_type = "nightly" if evidence == "nightly" else "pre-commit"
                plan = dict(phase="test", source=source, runtime="17.3", spark="4.0.0",
                            reduced=reduced, mode=part, test_type=test_type)
                script = 'test -z "${DATABRICKS_TOKEN:-}${DBFS_CACHE_DIR:-}" || exit 99\n'
                # Assert what the pinned test launcher receives, not just what the controller sends.
                expected_env = f"{test_type}:{part}:{str(reduced).lower()}"
                script += f'[[ "$TEST_TYPE:$TEST_MODE:$REDUCED_IT" == "{expected_env}" ]] || exit 98\n'
                script += 'bash "$SPARK_STARTUP_CHECK" databricks || exit $?\n'
                if part == "CI_PART1" and evidence != "no-upstream":
                    script += 'bash "$SPARK_STARTUP_CHECK" upstream || exit $?\n'
                if evidence != "missing-junit":
                    text = {"failure-in-junit": "<testsuite><testcase><failure/></testcase></testsuite>",
                            "all-skipped": "<testsuite><testcase><skipped/></testcase></testsuite>"}.get(evidence, xml)
                    script += f"echo '{text}' > '{report}'\n"
                if evidence in ("skipped-sibling", "empty-sibling"):
                    sibling = "<testcase><skipped/></testcase>" if evidence == "skipped-sibling" else ""
                    script += f"echo '<testsuite>{sibling}</testsuite>' > '{reports}/TEST-pytest-other.xml'\n"
                if evidence == "stale":
                    report.write_text(xml)
                hook = f"""printf '{{"phase":"READY","runtime":"%s"}}' "$1" > '{markers}'/spark-readiness-"$1".json"""
                plan["source"] = dict(source, revision=commit_launchers(tree, {
                    "test.sh": script + f"echo actual-output; exit {rc}", "spark_readiness.sh": hook,
                    "run-test-command.sh": 'exec "$@"'}))
                files = {"capture.py": cap}
                with patch.multiple(driver, HOME=home, SOURCE=tree, MARKERS=markers, DBR_VERSION=version), \
                        patch.object(driver, "verify_checkout"), \
                        patch.dict(os.environ, DATABRICKS_TOKEN="host-only"):
                    result = driver.run_phase(plan, files, work)
                self.assertEqual(result["exit"], expected)
                self.assertEqual(result["ok"], expected == 0)
                if not rc and evidence in ("skipped-sibling", "empty-sibling"):
                    self.assertEqual(result["detail"], "pytest report had no executed cases")
                    self.assertEqual(result["stage"], "junit")
                if evidence == "good":
                    self.assertEqual(result["junit"], [2, 0, 0])
                if evidence == "stale":
                    self.assertFalse((work / "console.json").exists())
                else:
                    self.assertIn("actual-output", snapshot(work, True, result["ok"])["stdout"])

    def test_driver_build_preserves_product_exit(self):
        for product_rc in (0, 42):
            with self.subTest(product_rc=product_rc), tempfile.TemporaryDirectory(dir=self.tmp) as tmp:
                home = Path(tmp).resolve()
                version = home / "version"
                version.write_text("17.3")
                work = home / "work"
                work.mkdir()
                tree = home / "source"
                files = {"capture.py": Path(capture_console.__file__).read_text()}
                script = ('test -z "${DATABRICKS_TOKEN:-}${DBFS_CACHE_DIR:-}" || exit 99\n'
                          f'echo "building"; exit {product_rc}')
                source = {"revision": commit_launchers(tree, {"build.sh": script}),
                          "submodules": dict.fromkeys(workload.SUBMODULES, "b" * 40)}
                plan = dict(phase="build", mode="CI_PART1", reduced=False, runtime="17.3", spark="4.0.0", source=source)
                with patch.multiple(driver, HOME=home, SOURCE=tree, DBR_VERSION=version), \
                        patch.object(driver, "checkout"), \
                        patch.dict(os.environ, DATABRICKS_TOKEN="host-only"):
                    result = driver.run_phase(plan, files, work)
                self.assertEqual(result["exit"], product_rc)
                self.assertIn("building", snapshot(work, True, result["ok"])["stdout"])

    def test_console_bounds_and_unavailable_receipt(self):
        receipt = self.tmp / "console.json"
        for payload in (b"invalid", b'["not base64", "", "", ""]', b"A" * (512 * 1024)):
            receipt.write_bytes(payload)
            with self.assertRaises(ValueError), redirect_stdout(io.StringIO()) as out:
                snapshot(self.tmp, True, True)
            self.assertEqual(out.getvalue(), "")
        data = capture_console.Stream()
        data.feed(b"=== Databricks GPU diagnostics ===\n")
        for i in range(8000):
            data.feed(f"unrecognized detail {i}\n".encode())
        data.feed(b"=== End Databricks GPU diagnostics ===\n")
        self.assertLess(len(data.log.value()), 129 * 1024)
        self.assertLess(len(data.diagnostics.value()), 33 * 1024)
        self.assertIn(b"bytes omitted", data.diagnostics.value())
        self.assertIn(b"unrecognized detail 0\n", data.diagnostics.value())
        self.assertIn(b"unrecognized detail 7999\n", data.diagnostics.value())

    def test_workspace_missing_requires_exact_provider_error(self):
        fake = unittest.mock.MagicMock()
        response = fake.return_value.getresponse.return_value
        call = transport.workspace_api("https://sample.cloud.databricks.com", "fixture")
        with patch("http.client.HTTPSConnection", fake):
            for status, body, is_missing in [
                    (404, b'{"error_code":"RESOURCE_DOES_NOT_EXIST"}', True),
                    (400, b'{"error_code":"RESOURCE_DOES_NOT_EXIST"}', True),
                    (404, b'{"error_code":"resource_does_not_exist"}', False), (404, b'not found', False),
                    (403, b'{"error_code":"RESOURCE_DOES_NOT_EXIST"}', False)]:
                response.status, response.read.return_value = status, body
                with self.assertRaises(RuntimeError) as caught:
                    call("GET", transport.CLUSTERS + "/get", cluster_id="owned")
                self.assertIsInstance(caught.exception, transport.MissingCluster if is_missing else RuntimeError)
                self.assertEqual(isinstance(caught.exception, transport.MissingCluster), is_missing)
            for method, path, status, code, ambiguous in [
                    ("GET", "/get", 400, "INVALID_PARAMETER_VALUE", True),
                    ("GET", "/get", 403, "INVALID_PARAMETER_VALUE", False),
                    ("GET", "/get", 400, "BAD_REQUEST", False),
                    ("GET", "/list", 400, "INVALID_PARAMETER_VALUE", False),
                    ("POST", "/permanent-delete", 400, "INVALID_PARAMETER_VALUE", False)]:
                with self.subTest(method=method, path=path, status=status, code=code):
                    response.status, response.read.return_value = status, json.dumps({"error_code": code}).encode()
                    with self.assertRaises(RuntimeError) as caught:
                        call(method, transport.CLUSTERS + path, cluster_id="owned")
                    self.assertEqual(isinstance(caught.exception, transport.InvalidClusterParameter), ambiguous)
                    self.assertNotIsInstance(caught.exception, transport.MissingCluster)
            response.status, response.read.return_value = 200, b""
            for path in ("/delete", "/permanent-delete"):
                self.assertEqual(call("POST", transport.CLUSTERS + path, cluster_id="owned"), {})

    def test_delta_lake_only_workload_and_driver_validation(self):
        source = {"revision": "a" * 40, "submodules": dict.fromkeys(workload.SUBMODULES, "b" * 40)}
        profiles = {p: dict(host="https://sample.cloud.databricks.com", driver="gpu", worker="gpu",
                            creator_user_name="owned") for p in workload.CLOUD}
        secrets = {"DATABRICKS_PROFILES_JSON": json.dumps(profiles), "TEST_TYPE": "pre-commit",
                   **{p: f"fixture-control-only-{p}" for p in profiles}}
        empty = {"stdout": [], "stderr": [], "diagnostics": []}
        with patch.dict(os.environ, secrets, clear=True):
            for runtime, spark in (("17.3", "4.0.0"), ("18.3", "4.1.0")):
                for reduced in (False, True):
                    with self.subTest(runtime=runtime, reduced=reduced):
                        env = workload.attempt_env("aws2", runtime, spark, "DELTA_LAKE_ONLY", reduced, self.tmp)
                        self.assertEqual(env["EXTRA_ENVS"], f"TEST_MODE=DELTA_LAKE_ONLY,REDUCED_IT={str(reduced).lower()}")
                        self.assertEqual(env["TEST_TYPE"], "pre-commit")
                        self.assertEqual(env["DATABRICKS_RUNTIME"], f"{runtime}.x-gpu-ml-scala2.13")
                        env["DATABRICKS_CLUSTER_ID"] = "owned"
                        with redirect_stdout(io.StringIO()), \
                                patch.object(workload, "workspace_api"), patch.object(workload, "command_context"), \
                                patch.object(workload, "driver_payload", wraps=workload.driver_payload) as render, \
                                patch.object(workload, "run_driver") as remote:
                            for phase, report, expected in [
                                    ("build", {"ok": True, "exit": 0, "stage": "complete"}, 0),
                                    ("test", {"ok": True, "exit": 0, "stage": "complete", "junit": [4, 1, 0],
                                              "ready": ["databricks"]}, 0),
                                    ("test", {"ok": True, "exit": 0, "stage": "complete", "junit": [4, 4, 0],
                                              "ready": ["databricks"]}, 1),
                                    ("test", {"ok": True, "exit": 0, "stage": "complete", "junit": [4, 0, 1],
                                              "ready": ["databricks"]}, 1),
                                    ("test", {"ok": True, "exit": 0, "stage": "complete", "junit": [4, 0, 0],
                                              "ready": []}, 1),
                                    ("test", {"ok": True, "exit": 0, "stage": "complete", "junit": [4, 0, 0],
                                              "ready": ["databricks", "upstream"]}, 1),
                                    ("test", {"ok": False, "exit": 76, "stage": "test", "junit": None}, 76)]:
                                remote.return_value = report, empty
                                self.assertEqual(workload.run_workload(phase, env, "owned", self.tmp, source), expected)
                                self.assertEqual(render.call_args.args[0]["mode"], "DELTA_LAKE_ONLY")
                                self.assertEqual(render.call_args.args[0]["reduced"], reduced)
            for bad_mode in ("DEFAULT", "CI_PART3", "PYARROW_ONLY", "MULTITHREADED_SHUFFLE", ""):
                with self.subTest(bad_mode=bad_mode):
                    with self.assertRaisesRegex(ValueError, "Invalid Databricks test selection"):
                        workload.attempt_env("aws2", "17.3", "4.0.0", bad_mode, False, self.tmp)
                    bad_env = workload.attempt_env("aws2", "17.3", "4.0.0", "DELTA_LAKE_ONLY", False, self.tmp)
                    bad_env["DATABRICKS_CLUSTER_ID"] = "owned"
                    bad_env["EXTRA_ENVS"] = f"TEST_MODE={bad_mode},REDUCED_IT=false"
                    with self.assertRaisesRegex(ValueError, "Invalid remote workload selection"):
                        workload.run_workload("test", bad_env, "owned", self.tmp, source)

        cap = Path(capture_console.__file__).read_text()
        xml = '<testsuite><testcase name="test_delta_a"/><testcase name="test_delta_b"/></testsuite>'
        for reduced, rc, evidence, expected in [
                (False, 0, "good", 0), (True, 0, "good", 0),
                (False, 0, "missing-junit", 1), (False, 0, "all-skipped", 1),
                (False, 0, "failure-in-junit", 1), (True, 0, "skipped-sibling", 1),
                (False, 0, "no-databricks", 1), (False, 76, "missing-junit", 76)]:
            with self.subTest(reduced=reduced, rc=rc, evidence=evidence), tempfile.TemporaryDirectory(dir=self.tmp) as tmp:
                home = Path(tmp).resolve()
                tree, work, markers, version = (home / n for n in ("spark-rapids", "work", ".databricks-fallback", "version"))
                work.mkdir()
                version.write_text("18.3")
                reports = tree / "scala2.13/integration_tests/target/run_dir_delta"
                reports.mkdir(parents=True)
                report = reports / "TEST-pytest-delta.xml"
                plan = dict(phase="test", source=source, runtime="18.3", spark="4.1.0",
                            reduced=reduced, mode="DELTA_LAKE_ONLY", test_type="pre-commit")
                expected_env = f"pre-commit:DELTA_LAKE_ONLY:{str(reduced).lower()}"
                script = f'[[ "$TEST_TYPE:$TEST_MODE:$REDUCED_IT" == "{expected_env}" ]] || exit 98\n'
                if evidence != "no-databricks":
                    script += 'bash "$SPARK_STARTUP_CHECK" databricks || exit $?\n'
                if evidence != "missing-junit":
                    text = {"failure-in-junit": "<testsuite><testcase><failure/></testcase></testsuite>",
                            "all-skipped": "<testsuite><testcase><skipped/></testcase></testsuite>"}.get(evidence, xml)
                    script += f"echo '{text}' > '{report}'\n"
                if evidence == "skipped-sibling":
                    script += f"echo '<testsuite><testcase><skipped/></testcase></testsuite>' > '{reports}/TEST-pytest-other.xml'\n"
                hook = f"""printf '{{"phase":"READY","runtime":"%s"}}' "$1" > '{markers}'/spark-readiness-"$1".json"""
                plan["source"] = dict(source, revision=commit_launchers(tree, {
                    "test.sh": script + f"echo delta-output; exit {rc}", "spark_readiness.sh": hook,
                    "run-test-command.sh": 'exec "$@"'}))
                with patch.multiple(driver, HOME=home, SOURCE=tree, MARKERS=markers, DBR_VERSION=version), \
                        patch.object(driver, "verify_checkout"):
                    result = driver.run_phase(plan, {"capture.py": cap}, work)
                self.assertEqual(result["exit"], expected)
                self.assertEqual(result["ok"], expected == 0)
                if evidence == "good":
                    self.assertEqual(result["junit"], [2, 0, 0])
                    self.assertEqual(result["ready"], ["databricks"])
                if evidence == "no-databricks":
                    self.assertEqual(result["stage"], "readiness")
        for bad_mode in ("DEFAULT", "PYARROW_ONLY", "CI_PART3"):
            with self.subTest(driver_bad_mode=bad_mode), self.assertRaisesRegex(ValueError, "Invalid phase inputs"):
                driver.run_phase(dict(phase="test", source=source, runtime="17.3", spark="4.0.0",
                                      reduced=False, mode=bad_mode, test_type="pre-commit"), {}, self.tmp)

    def test_build_only_workload_and_shaded_jar_verification(self):
        source = {"revision": "a" * 40, "submodules": dict.fromkeys(workload.SUBMODULES, "b" * 40)}
        profiles = {p: dict(host="https://sample.cloud.databricks.com", driver="gpu", worker="gpu",
                            creator_user_name="owned") for p in workload.CLOUD}
        secrets = {"DATABRICKS_PROFILES_JSON": json.dumps(profiles), "TEST_TYPE": "pre-commit",
                   **{p: f"fixture-control-only-{p}" for p in profiles}}
        empty = {"stdout": [], "stderr": [], "diagnostics": []}
        with patch.dict(os.environ, secrets, clear=True):
            env = workload.attempt_env("aws2", "17.3", "4.0.0", "BUILD_ONLY", False, self.tmp)
            self.assertEqual(env["EXTRA_ENVS"], "TEST_MODE=BUILD_ONLY,REDUCED_IT=false")
            self.assertNotIn("DB_TARGETS_JSON", env)
            with self.assertRaises(ValueError):
                workload.attempt_env("aws2", "17.3", "4.0.0", "BUILD_ONLY", False, self.tmp, targets=["csv_test.py"])
            env["DATABRICKS_CLUSTER_ID"] = "owned"
            with redirect_stdout(io.StringIO()), \
                    patch.object(workload, "workspace_api"), patch.object(workload, "command_context"), \
                    patch.object(workload, "driver_payload", wraps=workload.driver_payload) as render, \
                    patch.object(workload, "run_driver", return_value=({"ok": True, "exit": 0, "stage": "complete"}, empty)):
                self.assertEqual(workload.run_workload("build", env, "owned", self.tmp, source), 0)
                self.assertEqual(render.call_args.args[0]["mode"], "BUILD_ONLY")
                self.assertNotIn("targets", render.call_args.args[0])
            with self.assertRaisesRegex(ValueError, "BUILD_ONLY only supports the build phase"):
                workload.run_workload("test", env, "owned", self.tmp, source)

        # workload_v2 rejects BUILD_ONLY test phase and checks for a non-empty shaded plugin JAR on build.
        with self.assertRaisesRegex(ValueError, "Invalid phase inputs"):
            driver.run_phase(dict(phase="test", source=source, runtime="17.3", spark="4.0.0",
                                  reduced=False, mode="BUILD_ONLY", test_type="pre-commit"), {}, self.tmp)
        cap = Path(capture_console.__file__).read_text()
        for label, files_to_create, expected_rc in [
            ("valid-shaded-jar", {"cudf-spark_2.13-27.02.0-SNAPSHOT-cuda12.jar": b"jar-bytes"}, 0),
            ("missing-dir", None, 1),
            ("empty-jar", {"cudf-spark_2.13-27.02.0-SNAPSHOT-cuda12.jar": b""}, 1),
            ("sources-jar-only", {"cudf-spark_2.13-27.02.0-SNAPSHOT-sources.jar": b"src-bytes"}, 1),
            ("javadoc-jar-only", {"cudf-spark_2.13-27.02.0-SNAPSHOT-javadoc.jar": b"doc-bytes"}, 1),
            ("tests-jar-only", {"cudf-spark_2.13-27.02.0-SNAPSHOT-tests.jar": b"test-bytes"}, 1),
            ("symlink-jar", {"cudf-spark_2.13-27.02.0-SNAPSHOT-cuda12.jar": "SYMLINK"}, 1),
        ]:
            with self.subTest(label=label), tempfile.TemporaryDirectory(dir=self.tmp) as tmp:
                home = Path(tmp).resolve()
                tree, work, version = (home / n for n in ("spark-rapids", "work", "version"))
                work.mkdir()
                version.write_text("17.3")
                if files_to_create is not None:
                    dist_dir = tree / "scala2.13/dist/target"
                    dist_dir.mkdir(parents=True)
                    real_file = home / "real.jar"
                    real_file.write_bytes(b"real-bytes")
                    for fname, payload in files_to_create.items():
                        dest = dist_dir / fname
                        if payload == "SYMLINK":
                            dest.symlink_to(real_file)
                        else:
                            dest.write_bytes(payload)
                plan = dict(phase="build", mode="BUILD_ONLY", reduced=False, runtime="17.3", spark="4.0.0",
                            source=dict(source, revision=commit_launchers(tree, {"build.sh": "echo built; exit 0"})))
                with patch.multiple(driver, HOME=home, SOURCE=tree, DBR_VERSION=version), \
                        patch.object(driver, "checkout"):
                    result = driver.run_phase(plan, {"capture.py": cap}, work)
                self.assertEqual(result["exit"], expected_rc)
                self.assertEqual(result["ok"], expected_rc == 0)

    def test_targeted_and_delta_targets_junit_reduced_and_inplace_fallback(self):
        source = {"revision": "a" * 40, "submodules": dict.fromkeys(workload.SUBMODULES, "b" * 40)}
        profiles = {p: dict(host="https://sample.cloud.databricks.com", driver="gpu", worker="gpu",
                            creator_user_name="owned") for p in workload.CLOUD}
        secrets = {"DATABRICKS_PROFILES_JSON": json.dumps(profiles), "TEST_TYPE": "pre-commit",
                   **{p: f"fixture-control-only-{p}" for p in profiles}}
        empty = {"stdout": [], "stderr": [], "diagnostics": []}

        # Controller: attempt_env & run_workload & finish_phase for TARGETED and DELTA_LAKE_ONLY+targets.
        with patch.dict(os.environ, secrets, clear=True):
            for mode, tlist in (("TARGETED", ["csv_test.py::test_a"]),
                                ("DELTA_LAKE_ONLY", ["delta_lake_test.py::test_delta_a"])):
                for reduced in (False, True):
                    with self.subTest(mode=mode, reduced=reduced):
                        env = workload.attempt_env("aws2", "17.3", "4.0.0", mode, reduced, self.tmp, targets=tlist)
                        self.assertEqual(env["EXTRA_ENVS"], f"TEST_MODE={mode},REDUCED_IT={str(reduced).lower()}")
                        self.assertNotIn("DB_TARGET_TESTS", env["EXTRA_ENVS"])
                        self.assertEqual(json.loads(env["DB_TARGETS_JSON"]), tlist)
                        env["DATABRICKS_CLUSTER_ID"] = "owned"
                        with redirect_stdout(io.StringIO()), \
                                patch.object(workload, "workspace_api"), patch.object(workload, "command_context"), \
                                patch.object(workload, "driver_payload", wraps=workload.driver_payload) as render, \
                                patch.object(workload, "run_driver") as remote:
                            cases = [
                                ({"ok": True, "exit": 0, "stage": "complete", "junit": [2, 0, 0], "ready": ["databricks"]}, 0),
                                ({"ok": True, "exit": 0, "stage": "complete", "junit": [2, 2, 0], "ready": ["databricks"],
                                  "targeted_skipped_ok": True}, 0 if reduced else 1),
                                ({"ok": True, "exit": 0, "stage": "complete", "junit": [2, 2, 0], "ready": ["databricks"]}, 1),
                                ({"ok": True, "exit": 0, "stage": "complete", "junit": [0, 0, 0], "ready": ["databricks"],
                                  "targeted_skipped_ok": True}, 1),
                                ({"ok": True, "exit": 0, "stage": "complete", "junit": [2, 1, 1], "ready": ["databricks"],
                                  "targeted_skipped_ok": True}, 1),
                            ]
                            for report, expected in cases:
                                remote.return_value = report, empty
                                self.assertEqual(workload.run_workload("test", env, "owned", self.tmp, source), expected)
                                self.assertEqual(render.call_args.args[0]["targets"], tlist)
                        # Controller logs valid requested skipped_targets and ignores spoofed/unrequested entries.
                        buf = io.StringIO()
                        tlist_multi = [*tlist, f"{tlist[0].split('::', 1)[0]}::test_b", f"{tlist[0].split('::', 1)[0]}::test_c"]
                        env_multi = workload.attempt_env("aws2", "17.3", "4.0.0", mode, reduced, self.tmp, targets=tlist_multi)
                        env_multi["DATABRICKS_CLUSTER_ID"] = "owned"
                        with redirect_stdout(buf), \
                                patch.object(workload, "workspace_api"), patch.object(workload, "command_context"), \
                                patch.object(workload, "run_driver") as remote:
                            remote.return_value = (
                                {"ok": True, "exit": 0, "stage": "complete", "junit": [3, 3, 0] if reduced else [4, 3, 0],
                                 "ready": ["databricks"], "skipped_targets": list(tlist), "skipped_targets_omitted": 2,
                                 **({"targeted_skipped_ok": True} if reduced else {})},
                                empty,
                            )
                            self.assertEqual(workload.run_workload("test", env_multi, "owned", self.tmp, source), 0)
                            # Impossible omission count exceeding remaining requested targets is ignored.
                            remote.return_value = (
                                {"ok": True, "exit": 0, "stage": "complete", "junit": [2, 1, 0],
                                 "ready": ["databricks"], "skipped_targets": list(tlist), "skipped_targets_omitted": 5},
                                empty,
                            )
                            self.assertEqual(workload.run_workload("test", env, "owned", self.tmp, source), 0)
                            for bad_skipped in (
                                ["::error::spoof", "other_test.py::test_x"],
                                [{}],
                                [[]],
                            ):
                                remote.return_value = (
                                    {"ok": True, "exit": 0, "stage": "complete", "junit": [2, 1, 0],
                                     "ready": ["databricks"], "skipped_targets": bad_skipped},
                                    empty,
                                )
                                self.assertEqual(workload.run_workload("test", env, "owned", self.tmp, source), 0)
                        logged = buf.getvalue()
                        self.assertIn(f"Databricks targeted pytest skipped (not executed): {tlist[0]} (+2 more)", logged)
                        self.assertNotIn("(+5 more)", logged)
                        self.assertNotIn("spoof", logged)
                        self.assertNotIn("other_test.py::test_x", logged)
            # Reject invalid target configurations in attempt_env and driver.run_phase.
            for bad_mode, bad_targets in (
                ("TARGETED", None), ("TARGETED", []), ("TARGETED", ["csv_test.py", "csv_test.py"]),
                ("TARGETED", ["../escape_test.py"]), ("TARGETED", ["csv_test.py;rm -rf /"]),
                ("CI_PART1", ["csv_test.py"]), ("CI_PART2", ["csv_test.py"]),
            ):
                with self.subTest(bad_mode=bad_mode, bad_targets=bad_targets):
                    with self.assertRaises(ValueError):
                        workload.attempt_env("aws2", "17.3", "4.0.0", bad_mode, False, self.tmp, targets=bad_targets)
                    with self.assertRaisesRegex(ValueError, "Invalid phase inputs"):
                        driver.run_phase(dict(phase="test", source=source, runtime="17.3", spark="4.0.0",
                                              reduced=False, mode=bad_mode, test_type="pre-commit",
                                              targets=bad_targets), {}, self.tmp)

        # Driver (workload_v2): DB_TARGET_TESTS direct env, per-target JUnit, reduced skip pass, and warm fallback.
        cap = Path(capture_console.__file__).read_text()

        def run_driver_targeted(mode, targets, reduced, script, *, existing_files=None, split_modules=()):
            with tempfile.TemporaryDirectory(dir=self.tmp) as tmp:
                home = Path(tmp).resolve()
                tree, work, markers, version = (home / n for n in ("spark-rapids", "work", ".databricks-fallback", "version"))
                work.mkdir()
                version.write_text("17.3")
                py_root = tree / "integration_tests/src/main/python"
                py_root.mkdir(parents=True)
                for fname in (existing_files if existing_files is not None else [t.split("::", 1)[0] for t in targets]):
                    p = py_root / fname
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text("def test_a(): pass\n")
                reports = tree / "scala2.13/integration_tests/target"
                reports.mkdir(parents=True)
                invocations = home / "invocations.log"
                hook = f"""printf '{{"phase":"READY","runtime":"%s"}}' "$1" > '{markers}'/spark-readiness-"$1".json"""
                full_script = (
                    f'printf "%s|%s|%s\\n" "$TEST_MODE" "${{DB_TARGET_TESTS:-}}" "$REDUCED_IT" >> "{invocations}"\n'
                    'bash "$SPARK_STARTUP_CHECK" databricks || exit $?\n'
                    'if [[ "$TEST_MODE" == "CI_PART1" ]]; then bash "$SPARK_STARTUP_CHECK" upstream || exit $?; fi\n'
                    + script.replace("__REPORTS__", str(reports))
                )
                revision = commit_launchers(tree, {
                    "test.sh": full_script, "spark_readiness.sh": hook,
                    "run-test-command.sh": 'exec "$@"',
                })
                if split_modules:
                    (tree / "jenkins/databricks/premerge-part2-modules.txt").write_text("\n".join(split_modules) + "\n")
                plan = dict(phase="test", runtime="17.3", spark="4.0.0", mode=mode, reduced=reduced,
                            test_type="pre-commit", targets=targets,
                            source=dict(source, revision=revision))
                with patch.multiple(driver, HOME=home, SOURCE=tree, MARKERS=markers, DBR_VERSION=version), \
                        patch.object(driver, "verify_checkout"):
                    result = driver.run_phase(plan, {"capture.py": cap}, work)
                log_lines = invocations.read_text().splitlines() if invocations.exists() else []
                return result, log_lines

        # Missing target file on disk rejected before running test.sh.
        res, calls = run_driver_targeted("TARGETED", ["missing_test.py::test_a"], False, "", existing_files=[])
        self.assertEqual((res["ok"], res["exit"], res["stage"]), (False, 1, "test-inputs"))
        self.assertEqual(calls, [])

        # All targeted cases execute -> passes cleanly without fallback.
        pass_script = (
            'mkdir -p "__REPORTS__/run_dir-1"\n'
            'echo \'<testsuite><testcase classname="csv_test" name="test_a"/></testsuite>\' '
            '> "__REPORTS__/run_dir-1/TEST-pytest-1.xml"\n'
        )
        res, calls = run_driver_targeted("TARGETED", ["csv_test.py::test_a"], False, pass_script)
        self.assertEqual((res["ok"], res["exit"], res["junit"], res["ready"]), (True, 0, [1, 0, 0], ["databricks"]))
        self.assertNotIn("targeted_skipped_ok", res)
        self.assertEqual(calls, ["TARGETED|csv_test.py::test_a|false"])

        # Hard failures on failure XML, missing target, and empty XML even when reduced=True.
        for label, xml_body in (
            ("failure", '<testsuite><testcase classname="csv_test" name="test_a"><failure/></testcase></testsuite>'),
            ("missing-target", '<testsuite><testcase classname="csv_test" name="test_other"/></testsuite>'),
            ("empty-xml", '<testsuite/>'),
        ):
            with self.subTest(hard_fail=label):
                bad_script = (
                    'mkdir -p "__REPORTS__/run_dir-1"\n'
                    f"echo '{xml_body}' > '__REPORTS__/run_dir-1/TEST-pytest-1.xml'\n"
                )
                res, _ = run_driver_targeted("TARGETED", ["csv_test.py::test_a"], True, bad_script)
                self.assertEqual((res["ok"], res["exit"]), (False, 1))

        # All collected & skipped: reduced=True -> passes with targeted_skipped_ok=True (no fallback).
        skip_script = (
            'mkdir -p "__REPORTS__/run_dir-1"\n'
            'echo \'<testsuite><testcase classname="csv_test" name="test_a"><skipped/></testcase></testsuite>\' '
            '> "__REPORTS__/run_dir-1/TEST-pytest-1.xml"\n'
        )
        res, calls = run_driver_targeted("TARGETED", ["csv_test.py::test_a"], True, skip_script)
        self.assertEqual((res["ok"], res["exit"], res.get("targeted_skipped_ok")), (True, 0, True))
        self.assertEqual(res.get("skipped_targets"), ["csv_test.py::test_a"])
        self.assertEqual(calls, ["TARGETED|csv_test.py::test_a|true"])

        # Same-file partial skip across multiple files (mirrors PR #15996: get_json_test.py + json_tuple_test.py):
        # every selected file executes >=1 requested target -> passes without fallback and records skipped targets.
        partial_same_file_script = (
            'mkdir -p "__REPORTS__/run_dir-1"\n'
            'echo \'<testsuite>'
            '<testcase classname="get_json_test" name="test_ran"/>'
            '<testcase classname="get_json_test" name="test_db_skip"><skipped/></testcase>'
            '<testcase classname="json_tuple_test" name="test_jt"/>'
            '</testsuite>\' > "__REPORTS__/run_dir-1/TEST-pytest-1.xml"\n'
        )
        partial_targets = ["get_json_test.py::test_ran", "get_json_test.py::test_db_skip", "json_tuple_test.py::test_jt"]
        for reduced in (False, True):
            with self.subTest(partial_same_file=reduced):
                res, calls = run_driver_targeted("TARGETED", partial_targets, reduced, partial_same_file_script)
                self.assertEqual((res["ok"], res["exit"], res["junit"], res["ready"]),
                                 (True, 0, [3, 1, 0], ["databricks"]))
                self.assertNotIn("targeted_skipped_ok", res)
                self.assertEqual(res.get("skipped_targets"), ["get_json_test.py::test_db_skip"])
                self.assertEqual(calls, [f"TARGETED|{' '.join(partial_targets)}|{str(reduced).lower()}"])

        # Parametrized partial skip and file-level partial skip pass cleanly without fallback or skipped_targets.
        param_partial_script = (
            'mkdir -p "__REPORTS__/run_dir-1"\n'
            'echo \'<testsuite>'
            '<testcase classname="csv_test" name="test_a[0]"/>'
            '<testcase classname="csv_test" name="test_a[1]"><skipped/></testcase>'
            '</testsuite>\' > "__REPORTS__/run_dir-1/TEST-pytest-1.xml"\n'
        )
        for label, tlist in (("parametrized", ["csv_test.py::test_a"]), ("file-level", ["csv_test.py"])):
            with self.subTest(partial_target=label):
                res, calls = run_driver_targeted("TARGETED", tlist, False, param_partial_script)
                self.assertEqual((res["ok"], res["exit"], res["junit"], res["ready"]),
                                 (True, 0, [2, 1, 0], ["databricks"]))
                self.assertNotIn("targeted_skipped_ok", res)
                self.assertNotIn("skipped_targets", res)
                self.assertEqual(calls, [f"TARGETED|{' '.join(tlist)}|false"])

        # Partial execution still hard-fails on any failure/error, missing target, or missing readiness marker.
        for label, xml_body in (
            ("partial-failure",
             '<testsuite><testcase classname="get_json_test" name="test_ran"/>'
             '<testcase classname="get_json_test" name="test_db_skip"><failure/></testcase></testsuite>'),
            ("partial-error",
             '<testsuite><testcase classname="get_json_test" name="test_ran"/>'
             '<testcase classname="get_json_test" name="test_db_skip"><error/></testcase></testsuite>'),
            ("partial-missing",
             '<testsuite><testcase classname="get_json_test" name="test_ran"/></testsuite>'),
        ):
            for reduced in (False, True):
                with self.subTest(partial_hard_fail=label, reduced=reduced):
                    bad_partial = (
                        'mkdir -p "__REPORTS__/run_dir-1"\n'
                        f"echo '{xml_body}' > '__REPORTS__/run_dir-1/TEST-pytest-1.xml'\n"
                    )
                    res, calls = run_driver_targeted(
                        "TARGETED", ["get_json_test.py::test_ran", "get_json_test.py::test_db_skip"],
                        reduced, bad_partial,
                    )
                    self.assertEqual((res["ok"], res["exit"]), (False, 1))
                    self.assertEqual(len(calls), 1)

        # Unrelated passing test in the same file must NOT rescue a skipped requested node target.
        unrelated_pass_script = (
            'if [[ -n "${DB_TARGET_TESTS:-}" ]]; then\n'
            '  mkdir -p "__REPORTS__/run_dir-targeted"\n'
            '  echo \'<testsuite>'
            '<testcase classname="get_json_test" name="test_db_skip"><skipped/></testcase>'
            '<testcase classname="get_json_test" name="test_unrelated"/>'
            '</testsuite>\' > "__REPORTS__/run_dir-targeted/TEST-pytest-targeted.xml"\n'
            'else\n'
            '  d="__REPORTS__/run_dir-fb-$TEST_MODE"\n'
            '  mkdir -p "$d"\n'
            '  echo \'<testsuite><testcase classname="fb" name="test_ok"/></testsuite>\' > "$d/TEST-pytest-fb.xml"\n'
            'fi\n'
        )
        res, calls = run_driver_targeted("TARGETED", ["get_json_test.py::test_db_skip"], False, unrelated_pass_script,
                                         split_modules=("array_test.py",))
        self.assertEqual((res["ok"], res["exit"], res["junit"], res["ready"]), (True, 0, [1, 0, 0], ["databricks"]))
        self.assertEqual(calls, ["TARGETED|get_json_test.py::test_db_skip|false", "CI_PART2||false"])

        # DELTA_LAKE_ONLY partial same-file skip passes without fallback and logs skipped target.
        delta_partial_script = (
            'mkdir -p "__REPORTS__/run_dir-1"\n'
            'echo \'<testsuite>'
            '<testcase classname="delta_lake_test" name="test_ran"/>'
            '<testcase classname="delta_lake_test" name="test_skip"><skipped/></testcase>'
            '</testsuite>\' > "__REPORTS__/run_dir-1/TEST-pytest-1.xml"\n'
        )
        res, calls = run_driver_targeted(
            "DELTA_LAKE_ONLY", ["delta_lake_test.py::test_ran", "delta_lake_test.py::test_skip"],
            False, delta_partial_script,
        )
        self.assertEqual((res["ok"], res["exit"], res["junit"], res["ready"]), (True, 0, [2, 1, 0], ["databricks"]))
        self.assertEqual(res.get("skipped_targets"), ["delta_lake_test.py::test_skip"])
        self.assertEqual(calls, ["DELTA_LAKE_ONLY|delta_lake_test.py::test_ran delta_lake_test.py::test_skip|false"])

        # Missing readiness marker still hard-fails on partial same-file skip.
        missing_ready_script = (
            'rm -f "$HOME/.databricks-fallback"/spark-readiness-*.json\n'
            'mkdir -p "__REPORTS__/run_dir-1"\n'
            'echo \'<testsuite>'
            '<testcase classname="get_json_test" name="test_ran"/>'
            '<testcase classname="get_json_test" name="test_db_skip"><skipped/></testcase>'
            '</testsuite>\' > "__REPORTS__/run_dir-1/TEST-pytest-1.xml"\n'
        )
        res, calls = run_driver_targeted(
            "TARGETED", ["get_json_test.py::test_ran", "get_json_test.py::test_db_skip"],
            False, missing_ready_script,
        )
        self.assertEqual((res["ok"], res["exit"], res["stage"]), (False, 1, "readiness"))
        self.assertEqual(len(calls), 1)

        # Bounded skipped_targets keeps result JSON well within https_transport_v2's 32KB result cap.
        long_skipped = [f"get_json_test.py::test_{'x' * 500}_{i}" for i in range(64)]
        kept, omitted = driver._bound_skipped_targets(long_skipped)
        self.assertGreater(len(kept), 0)
        self.assertGreater(omitted, 0)
        self.assertEqual(len(kept) + omitted, len(long_skipped))
        self.assertLessEqual(len(json.dumps(kept, separators=(",", ":"))), driver._SKIPPED_TARGETS_MAX_BYTES)

        # Cross-shard one-sided zero-execution routes fallback ONLY to the zero-execution file's part (never both).
        cross_part_script = (
            'if [[ -n "${DB_TARGET_TESTS:-}" ]]; then\n'
            '  mkdir -p "__REPORTS__/run_dir-targeted"\n'
            '  echo \'<testsuite>__TARGET_CASES__</testsuite>\' > "__REPORTS__/run_dir-targeted/TEST-pytest-targeted.xml"\n'
            'else\n'
            '  d="__REPORTS__/run_dir-fb-$TEST_MODE"\n'
            '  mkdir -p "$d"\n'
            '  echo \'<testsuite><testcase classname="fb" name="test_ok"/></testsuite>\' > "$d/TEST-pytest-fb.xml"\n'
            'fi\n'
        )
        for label, target_cases, expected_fb in (
            ("part2-only-zero-exec",
             '<testcase classname="csv_test" name="test_a"/>'
             '<testcase classname="parquet_test" name="test_p"><skipped/></testcase>',
             "CI_PART2"),
            ("part1-only-zero-exec",
             '<testcase classname="csv_test" name="test_a"><skipped/></testcase>'
             '<testcase classname="parquet_test" name="test_p"/>',
             "CI_PART1"),
        ):
            with self.subTest(one_sided_fallback=label):
                res, calls = run_driver_targeted(
                    "TARGETED", ["csv_test.py::test_a", "parquet_test.py::test_p"], False,
                    cross_part_script.replace("__TARGET_CASES__", target_cases),
                    split_modules=("array_test.py",),
                )
                self.assertEqual((res["ok"], res["exit"], res["junit"], res["ready"]),
                                 (True, 0, [1, 0, 0], ["databricks"]))
                self.assertEqual(calls, [
                    "TARGETED|csv_test.py::test_a parquet_test.py::test_p|false",
                    f"{expected_fb}||false",
                ])
        # Under reduced=True, one-sided zero-execution also skips fallback cleanly with skipped_targets logged.
        res, calls = run_driver_targeted(
            "TARGETED", ["csv_test.py::test_a", "parquet_test.py::test_p"], True,
            cross_part_script.replace(
                "__TARGET_CASES__",
                '<testcase classname="csv_test" name="test_a"/>'
                '<testcase classname="parquet_test" name="test_p"><skipped/></testcase>',
            ),
        )
        self.assertEqual((res["ok"], res["exit"], res.get("targeted_skipped_ok"), res.get("skipped_targets")),
                         (True, 0, True, ["parquet_test.py::test_p"]))
        self.assertEqual(calls, ["TARGETED|csv_test.py::test_a parquet_test.py::test_p|true"])

        # All collected & skipped with reduced=False -> falls back in-place on warm cluster, excluding prior XMLs!
        fallback_script = (
            'if [[ -n "${DB_TARGET_TESTS:-}" ]]; then\n'
            '  mkdir -p "__REPORTS__/run_dir-targeted"\n'
            '  echo \'<testsuite>'
            '<testcase classname="csv_test" name="test_a"><skipped/></testcase>'
            '<testcase classname="parquet_test" name="test_p"><skipped/></testcase>'
            '<testcase classname="delta_lake_test" name="test_d"><skipped/></testcase>'
            '</testsuite>\' > "__REPORTS__/run_dir-targeted/TEST-pytest-targeted.xml"\n'
            'else\n'
            '  d="__REPORTS__/run_dir-fb-$TEST_MODE"\n'
            '  mkdir -p "$d"\n'
            '  echo \'<testsuite><testcase classname="fb" name="test_ok"/></testsuite>\' > "$d/TEST-pytest-fb.xml"\n'
            'fi\n'
        )
        for label, mode, targets, expected_calls, expected_junit in (
            ("delta-fallback", "DELTA_LAKE_ONLY", ["delta_lake_test.py::test_d"],
             ["DELTA_LAKE_ONLY|delta_lake_test.py::test_d|false", "DELTA_LAKE_ONLY||false"], [1, 0, 0]),
            ("part1-fallback", "TARGETED", ["csv_test.py::test_a"],
             ["TARGETED|csv_test.py::test_a|false", "CI_PART1||false"], [1, 0, 0]),
            ("part2-fallback", "TARGETED", ["parquet_test.py::test_p"],
             ["TARGETED|parquet_test.py::test_p|false", "CI_PART2||false"], [1, 0, 0]),
            ("both-parts-fallback", "TARGETED", ["csv_test.py::test_a", "parquet_test.py::test_p"],
             ["TARGETED|csv_test.py::test_a parquet_test.py::test_p|false", "CI_PART2||false", "CI_PART1||false"], [2, 0, 0]),
        ):
            with self.subTest(fallback=label):
                res, calls = run_driver_targeted(mode, targets, False, fallback_script, split_modules=("array_test.py",))
                self.assertEqual((res["ok"], res["exit"], res["junit"], res["ready"]),
                                 (True, 0, expected_junit, ["databricks"]))
                self.assertNotIn("targeted_skipped_ok", res)
                self.assertEqual(calls, expected_calls)

        # _merge_consoles preserves bounded per-pass output and console_filter redaction invariants.
        with tempfile.TemporaryDirectory() as tmp_cons:
            cons_dir = Path(tmp_cons)
            cons = cons_dir / "console.json"
            driver._merge_consoles(cons, [
                ("targeted (TARGETED)", [b"[INFO] targeted-out\n", b"", b"", b""]),
                ("fallback (CI_PART2)", [b"[INFO] part2-out\n", b"[INFO] part2-err\n", b"", b""]),
                ("fallback (CI_PART1)", [b"[INFO] part1-out\n", b"", b"", b""]),
            ])
            snap = snapshot(cons_dir, True, True)
            self.assertIn("=== targeted (TARGETED) ===", snap["stdout"])
            self.assertIn("[INFO] targeted-out", snap["stdout"])
            self.assertIn("[INFO] part2-out", snap["stdout"])
            self.assertIn("[INFO] part1-out", snap["stdout"])
            self.assertIn("[INFO] part2-err", snap["stderr"])

            # Mid-line cut across password=secret: place the raw cut right after "password=" so an
            # unaligned slice would leak midline-secret-value, and verify line-aligned drop + marker.
            header_len = len(b"=== fallback (CI_PART1) ===\n")
            per_pass_2 = (128 * 1024 - 1) // 2
            secret_tail = b"midline-secret-value\n"
            after_midline = b"[INFO] public after midline\n"
            raw_budget = per_pass_2 - header_len
            pad_line = b"[INFO] " + (b"padding word " * 8) + b"ok\n"
            midline_fill = pad_line * ((raw_budget - len(secret_tail) - len(after_midline)) // len(pad_line))
            midline_tail = secret_tail + midline_fill + after_midline
            extra_pad = raw_budget - len(midline_tail)
            midline_stream = (b"x" * 2048) + b"\npassword=" + midline_tail + (b"y" * extra_pad)
            # Confirm raw slicing without line alignment would have landed right on midline-secret-value.
            self.assertTrue(midline_stream[-raw_budget:].startswith(b"midline-secret-value\n"))
            driver._merge_consoles(cons, [
                ("targeted (TARGETED)", [b"[INFO] targeted ok\n", b"", b"", b""]),
                ("fallback (CI_PART1)", [midline_stream, b"", b"", b""]),
            ])
            merged = driver._read_console(cons)
            self.assertNotIn(b"midline-secret-value", merged[0])
            self.assertIn(b"bytes omitted ...]", merged[0])
            snap = snapshot(cons_dir, True, True)
            self.assertNotIn("midline-secret-value", "\n".join(snap["stdout"]))
            self.assertIn("[... omitted ...]", snap["stdout"])
            self.assertIn("[INFO] public after midline", snap["stdout"])

            # Line-boundary cuts that drop the opening line of multi-line private blocks must still
            # suppress orphan continuation lines via the omission marker until the next record.
            multiline_cases = [
                ("colon-opener", b"password:\n", b"orphan-colon-secret\n", b"[INFO] after colon\n"),
                ("xtrace-opener", b"+ echo $SECRET\n", b"orphan-xtrace-secret\n", b"[INFO] after xtrace\n"),
                ("yaml-block", b"secret: |\n", b"  orphan-yaml-secret\n", b"[INFO] after yaml\n"),
                ("folded-header", b"Authorization:\n", b"  orphan-header-secret\n", b"[INFO] after header\n"),
                ("quoted-block", b'token = "\n', b'orphan-quoted-secret\n"\n', b"[INFO] after quoted\n"),
                ("xml-block", b"<password>\n", b"orphan-xml-secret\n</password>\n", b"[INFO] after xml\n"),
                ("pem-block", b"-----BEGIN PRIVATE KEY-----\n",
                 b"orphan-pem-secret\n-----END PRIVATE KEY-----\n", b"[INFO] after pem\n"),
                ("encoded-record", b"secret:\n", b"[INFO] orphan-encoded-token\n", b"[INFO] after encoded\n"),
            ]
            for label, opener, orphan, after in multiline_cases:
                with self.subTest(multiline_cut=label):
                    # Place opener just before the kept window so opener is dropped while orphan + after remain.
                    approx_marker = len(b"[... 100000 bytes omitted ...]\n")
                    avail = per_pass_2 - header_len - approx_marker
                    body_tail = orphan + after
                    pad_entry = b"[INFO] " + (b"padding word " * 8) + b"ok\n"
                    target_fill = avail - len(body_tail)
                    full_reps = max(0, (target_fill - 24) // len(pad_entry))
                    rem = target_fill - full_reps * len(pad_entry)
                    tail_pad = b"[INFO] " + (b"p" * max(1, rem - len(b"[INFO]  ok\n"))) + b" ok\n"
                    extra_lines = pad_entry * full_reps + tail_pad
                    stream = (b"P" * 2048 + b"\n") + opener + body_tail + extra_lines
                    self.assertGreater(header_len + len(stream), per_pass_2)
                    driver._merge_consoles(cons, [
                        ("targeted (TARGETED)", [b"[INFO] targeted ok\n", b"", b"", b""]),
                        ("fallback (CI_PART1)", [stream, b"", b"", b""]),
                    ])
                    merged = driver._read_console(cons)
                    self.assertNotIn(opener, merged[0])
                    self.assertIn(orphan, merged[0])
                    snap = snapshot(cons_dir, True, True)
                    joined = "\n".join(snap["stdout"])
                    self.assertNotIn("orphan-", joined)
                    self.assertIn(after.decode().strip(), snap["stdout"])

            # Single giant line without newlines exceeding per_pass drops all bytes without leaking.
            giant = b"password=" + b"S" * (128 * 1024)
            driver._merge_consoles(cons, [
                ("targeted (TARGETED)", [b"[INFO] targeted ok\n", b"", b"", b""]),
                ("fallback (CI_PART1)", [giant, b"", b"", b""]),
            ])
            snap = snapshot(cons_dir, True, True)
            self.assertNotIn("SSSS", "\n".join(snap["stdout"]))
            self.assertIn("[... omitted ...]", snap["stdout"])

            # Full 3-pass oversized streams across all 4 channels stay under console_filter.snapshot caps.
            big_log = (b"[INFO] " + (b"log entry " * 10) + b"ok\n") * 2000
            big_diag = (b"[ERROR] " + (b"diag entry " * 10) + b"end\n") * 600
            driver._merge_consoles(cons, [
                ("targeted (TARGETED)", [big_log, big_log, big_diag, big_diag]),
                ("fallback (CI_PART2)", [big_log, big_log, big_diag, big_diag]),
                ("fallback (CI_PART1)", [big_log, big_log, big_diag, big_diag]),
            ])
            merged = driver._read_console(cons)
            for chunk, cap in zip(merged, (128 * 1024, 128 * 1024, 32 * 1024, 32 * 1024)):
                self.assertLessEqual(len(chunk), cap)
                self.assertIn(b"bytes omitted ...]", chunk)
            snap = snapshot(cons_dir, True, False)
            self.assertIn("=== targeted (TARGETED) ===", snap["diagnostics"])
            self.assertIn("=== fallback (CI_PART2) ===", snap["diagnostics"])
            self.assertIn("=== fallback (CI_PART1) ===", snap["diagnostics"])

            # _read_console rejects symlinks and oversized receipts; _merge_consoles does not follow symlinks.
            victim = cons_dir / "victim.txt"
            victim.write_text("untouched")
            sym = cons_dir / "sym-console.json"
            sym.symlink_to(victim)
            self.assertIsNone(driver._read_console(sym))
            oversized = cons_dir / "oversized.json"
            oversized.write_bytes(b" " * (512 * 1024 + 1))
            self.assertIsNone(driver._read_console(oversized))
            driver._merge_consoles(sym, [("targeted (TARGETED)", [b"[INFO] safe\n", b"", b"", b""])])
            self.assertEqual(victim.read_text(), "untouched")
            self.assertFalse(sym.is_symlink())

        # fallback_modes_for mirrors all 4 test.sh DB_TEST_LAYOUT=timed guards.
        with tempfile.TemporaryDirectory() as tmp_split:
            src = Path(tmp_split)
            (src / "jenkins" / "databricks").mkdir(parents=True)
            (src / "jenkins" / "databricks" / "premerge-part2-modules.txt").write_text("array_test.py\n")
            self.assertEqual(driver.fallback_modes_for("TARGETED", ["array_test.py::test_a"], src), ("CI_PART1",))
            self.assertEqual(driver.fallback_modes_for(
                "TARGETED", ["array_test.py::test_a"], src,
                env={"TEST_TYPE": "pre-commit", "DB_TEST_LAYOUT": "legacy"}), ("CI_PART1",))
            self.assertEqual(driver.fallback_modes_for(
                "TARGETED", ["array_test.py::test_a"], src,
                env={"TEST_TYPE": "pre-commit", "DB_TEST_LAYOUT": "timed"}), ("CI_PART2",))
            self.assertEqual(driver.fallback_modes_for(
                "TARGETED", ["array_test.py::test_a"], src,
                env={"TEST_TYPE": "nightly", "DB_TEST_LAYOUT": "timed"}), ("CI_PART1",))
            self.assertEqual(driver.fallback_modes_for(
                "TARGETED", ["array_test.py::test_a"], src,
                env={"TEST_TYPE": "pre-commit", "DB_TEST_LAYOUT": "timed", "LOCAL_JAR_PATH": "/tmp/jars"}), ("CI_PART1",))
            with self.assertRaises(ValueError):
                driver.fallback_modes_for("TARGETED", [], src)

    def test_capture_pytest_failures_and_short_summary_survive_truncation(self):
        receipt = self.tmp / "console.json"
        program = """import sys
print('=========================== FAILURES ===========================')
for i in range(25):
    print(f'___________________________ test_case_{i} ___________________________')
    print(f'    def test_case_{i}():')
    for j in range(18):
        print(f'        step_{j} = compute({i}, {j})  # context padding ' + 'x' * 40)
    print(f'E       AssertionError: row mismatch in case {i}: 1 != 2')
    print(f'integration_tests/src/main/python/foo_test.py:{100 + i}: AssertionError')
print('=================== short test summary info ====================')
for i in range(25):
    print(f'FAILED integration_tests/src/main/python/foo_test.py::test_case_{i} - AssertionError: row mismatch in case {i}')
print('================ 25 failed, 100 passed in 45.12s ===============')
print('unrelated trailing noise after summary')
sys.exit(1)
"""
        self.assertEqual(capture_console.capture(receipt, [sys.executable, "-c", program]), 1)
        snap = snapshot(self.tmp, True, False)
        with redirect_stdout(io.StringIO()) as out:
            workload.report_console(snap, "test", 1)
        text = out.getvalue()
        self.assertIn("driver diagnostics | =========================== FAILURES ===========================", text)
        self.assertIn("driver diagnostics | E       AssertionError: row mismatch in case 0: 1 != 2", text)
        self.assertIn("driver diagnostics | =================== short test summary info ====================", text)
        self.assertIn("driver diagnostics | FAILED integration_tests/src/main/python/foo_test.py::test_case_24 - AssertionError: row mismatch in case 24", text)
        self.assertIn("driver diagnostics | ================ 25 failed, 100 passed in 45.12s ===============", text)
        self.assertNotIn("driver diagnostics | unrelated trailing noise after summary", text)

        # Collection errors without === FAILURES === still capture ERROR collecting and short summary.
        collect_program = """import sys
print('ERROR collecting integration_tests/src/main/python/broken_test.py')
print('ImportError while importing test module broken_test.py')
print('ModuleNotFoundError: No module named missing_dep')
print('=================== short test summary info ====================')
print('ERROR integration_tests/src/main/python/broken_test.py')
print('======================= 1 error in 0.42s =======================')
sys.exit(2)
"""
        self.assertEqual(capture_console.capture(receipt, [sys.executable, "-c", collect_program]), 2)
        snap = snapshot(self.tmp, True, False)
        diag = "\n".join(snap["diagnostics"])
        self.assertIn("ERROR collecting integration_tests/src/main/python/broken_test.py", diag)
        self.assertIn("ModuleNotFoundError: No module named missing_dep", diag)
        self.assertIn("ERROR integration_tests/src/main/python/broken_test.py", diag)

    def test_capture_scalatest_parallel_runner_context_and_isolation(self):
        receipt = self.tmp / "console.json"
        program = """import sys
print('password:')
print('orphan-colon-secret')
print('secret:')
print('[INFO] orphan-encoded-token')
print('Parallel unit tests failed: wave-1 NativeExpressionOptInSuite failed in worker-2')
print('secret: |')
print('  orphan-yaml-secret')
print('Authorization:')
print('  orphan-header-secret')
print('<password>')
print('orphan-xml-secret')
print('</password>')
print('-----BEGIN PRIVATE KEY-----')
print('orphan-pem-secret')
print('[ERROR] capture-pem-secret')
print('-----END PRIVATE KEY-----')
print('token: |')
print('  OutOfMemoryError')
print('  capture-yaml-secret')
print('<password>')
print('Caused by: capture-xml-secret')
print('</password>')
print('Authorization:')
print('  [wave-1-worker-4] - fake *** FAILED ***')
print('  capture-header-secret')
print('+ echo $SECRET')
print('OutOfMemoryError')
print('capture-xtrace-secret')
print('[INFO] after header')
print('[wave-1-worker-2] START com.nvidia.spark.rapids.NativeExpressionOptInSuite')
print('[wave-1-worker-2] - opt-in expression should match CPU *** FAILED ***')
for i in range(6):
    print(f'[wave-1-worker-3] PASS com.nvidia.spark.rapids.OtherSuite{i}')
print('[wave-1-worker-2]   1 did not equal 2 (NativeExpressionOptInSuite.scala:142)')
print('[wave-1-worker-2]   org.scalatest.exceptions.TestFailedException: 1 did not equal 2')
print('[wave-1-worker-2]   Cause: java.lang.IllegalStateException: unexpected fallback')
print('[wave-1-worker-2]     at com.nvidia.spark.rapids.NativeExpressionOptInSuite.run(NativeExpressionOptInSuite.scala:142)')
print('[wave-1-worker-2] PASS com.nvidia.spark.rapids.NextSuite')
print('+ /usr/local/bin/mvn -B -f scala2.13/pom.xml package', file=sys.stderr)
print('[ERROR] Parallel unit test runner exited with status 1', file=sys.stderr)
print('Exception in thread "main" java.lang.IllegalStateException: Parallel unit tests failed: wave-1 NativeExpressionOptInSuite failed in worker-2', file=sys.stderr)
print('    at com.nvidia.spark.rapids.ParallelUnitTestRunner$.run(ParallelUnitTestRunner.scala:184)', file=sys.stderr)
sys.exit(1)
"""
        self.assertEqual(capture_console.capture(receipt, [sys.executable, "-c", program]), 1)
        snap = snapshot(self.tmp, True, False)
        with redirect_stdout(io.StringIO()) as out:
            workload.report_console(snap, "build", 1)
        text = out.getvalue()
        for leak in ("orphan-colon-secret", "orphan-encoded-token", "orphan-yaml-secret",
                     "orphan-header-secret", "orphan-xml-secret", "orphan-pem-secret",
                     "capture-pem-secret", "capture-yaml-secret", "capture-xml-secret",
                     "capture-header-secret", "capture-xtrace-secret"):
            self.assertNotIn(leak, text)
        self.assertIn("driver diagnostics | [wave-1-worker-2] - opt-in expression should match CPU *** FAILED ***", text)
        self.assertIn("driver diagnostics | [wave-1-worker-2]   Cause: java.lang.IllegalStateException: unexpected fallback", text)
        self.assertIn("driver diagnostics | [wave-1-worker-2]     at com.nvidia.spark.rapids.NativeExpressionOptInSuite.run(NativeExpressionOptInSuite.scala:142)", text)
        self.assertNotIn("driver diagnostics | [wave-1-worker-3] PASS", text)
        self.assertNotIn("driver diagnostics | [wave-1-worker-2] PASS com.nvidia.spark.rapids.NextSuite", text)
        self.assertIn("driver diagnostics | Exception in thread \"main\" java.lang.IllegalStateException: Parallel unit tests failed:", text)

        # Interleaved multi-worker failures, worker-prefixed JVM errors, and unprefixed jstack thread dumps
        # after a worker-prefixed header all survive small chunk splits.
        stream = capture_console.Stream()
        interleaved = (
            b"[wave-1-worker-1] - caseA *** FAILED ***\n"
            b"[wave-1-worker-2] - caseB *** FAILED ***\n"
            b"[wave-1-worker-1]   Cause: worker_1_root_cause\n"
            b"[wave-1-worker-2]   Cause: worker_2_root_cause\n"
            b"[wave-1-worker-1] PASS NextSuiteA\n"
            b"[wave-1-worker-3] Exception in thread \"main\" java.lang.NoClassDefFoundError: engine\n"
            b"[wave-1-worker-3] Caused by: java.lang.ClassNotFoundException: engine\n"
            b"[wave-1-worker-1] thread dump of the hung test JVM (also saved to /tmp/dump.txt):\n"
            b"Full thread dump OpenJDK 64-Bit Server VM:\n"
            b"   java.lang.Thread.State: WAITING\n"
            b"\tat com.nvidia.spark.rapids.HungSuite.wait(HungSuite.scala:99)\n"
            b"[INFO] ------------------------------------------------------------------------\n"
            b"unrelated trailing maven line after rule\n"
        )
        for offset in range(0, len(interleaved), 7):
            stream.feed(interleaved[offset:offset + 7])
        interleaved_diag = stream.diagnostics.value().decode("utf-8")
        for expected in ("worker_1_root_cause", "worker_2_root_cause",
                         "NoClassDefFoundError: engine", "ClassNotFoundException: engine",
                         "Full thread dump OpenJDK 64-Bit Server VM:",
                         "java.lang.Thread.State: WAITING",
                         "at com.nvidia.spark.rapids.HungSuite.wait(HungSuite.scala:99)"):
            self.assertIn(expected, interleaved_diag)
        self.assertNotIn("PASS NextSuiteA", interleaved_diag)
        self.assertNotIn("unrelated trailing maven line after rule", interleaved_diag)

    def test_junit_failure_summary_for_scala_ut_and_pytest_it(self):
        source = {"revision": "a" * 40, "submodules": dict.fromkeys(workload.SUBMODULES, "b" * 40)}
        cap = Path(capture_console.__file__).read_text()

        # 1. Build phase with 32 Scala UT failures, a suite-level abort, a non-tests module report,
        #    and secrets/commands inside case 1 that must be redacted without clipping cases 2..32.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home, work, dbr = root / "home", root / "work", root / "DBR_VERSION"
            src = home / "spark-rapids"
            home.mkdir()
            work.mkdir()
            dbr.write_text("17.3\n")

            def fake_checkout(manifest, destination):
                destination.mkdir(parents=True)

            def fake_stage(rev, phase, dest):
                cases = []
                for i in range(1, 33):
                    secret_lines = (
                        "password:\norphan-secret-case1\nsecret: |\n  yaml-secret-case1\n"
                        "::error::forged-cmd\n10.20.30.40\ncontroller-only-secret\n"
                        if i == 1 else ""
                    )
                    cases.append(
                        f'<testcase classname="com.nvidia.spark.rapids.BatchSuite" name="case_{i}">'
                        f'<failure type="org.scalatest.exceptions.TestFailedException" message="expected {i} got {i + 1}">'
                        f'{secret_lines}'
                        f'org.scalatest.exceptions.TestFailedException: expected {i} got {i + 1}\n'
                        f'  at com.nvidia.spark.rapids.BatchSuite.check(BatchSuite.scala:{10 + i})\n'
                        f'Caused by: java.lang.IllegalArgumentException: bad column {i}\n'
                        f'  at com.nvidia.spark.rapids.GpuExpr.eval(GpuExpr.scala:{20 + i})\n'
                        f'</failure></testcase>'
                    )
                wave_xml = (
                    '<testsuite name="com.nvidia.spark.rapids.BatchSuite" tests="32" failures="32" errors="0">'
                    '<properties><property name="env.SHOULD_NOT_APPEAR" value="prop-secret-val"/></properties>'
                    + "".join(cases) + "</testsuite>"
                )
                abort_xml = (
                    '<testsuite name="com.nvidia.spark.rapids.AbortedSuite" tests="0" failures="0" errors="1">'
                    '<system-err>java.lang.ExceptionInInitializerError: suite setup exploded\n'
                    '  at com.nvidia.spark.rapids.AbortedSuite.&lt;init&gt;(AbortedSuite.scala:12)</system-err>'
                    '</testsuite>'
                )
                plugin_xml = (
                    '<testsuite name="com.nvidia.spark.rapids.PluginUnitSuite" tests="1" failures="1" errors="0">'
                    '<testcase classname="com.nvidia.spark.rapids.PluginUnitSuite" name="plugin_check">'
                    '<failure type="java.lang.AssertionError" message="plugin mismatch">'
                    'java.lang.AssertionError: plugin mismatch\n'
                    '  at com.nvidia.spark.rapids.PluginUnitSuite.run(PluginUnitSuite.scala:55)'
                    '</failure></testcase></testsuite>'
                )
                (dest / "build.sh").write_text(
                    "set -e\n"
                    "mkdir -p scala2.13/tests/target/spark400db173/surefire-reports/wave-1 "
                    "scala2.13/sql-plugin/target/spark400db173/surefire-reports\n"
                    "touch scala2.13/sql-plugin/pom.xml\n"
                    f"cat <<'EOF' > scala2.13/tests/target/spark400db173/surefire-reports/wave-1/TEST-BatchSuite.xml\n{wave_xml}\nEOF\n"
                    f"cat <<'EOF' > scala2.13/tests/target/spark400db173/surefire-reports/TEST-AbortedSuite.xml\n{abort_xml}\nEOF\n"
                    f"cat <<'EOF' > scala2.13/sql-plugin/target/spark400db173/surefire-reports/TEST-PluginUnitSuite.xml\n{plugin_xml}\nEOF\n"
                    "echo '[ERROR] Failed to execute goal parallel-unit-tests'\n"
                    "exit 1\n"
                )

            plan = dict(source=source, runtime="17.3", spark="4.0.0", mode="CI_PART1", phase="build", reduced=False)
            with (patch.object(driver, "HOME", home), patch.object(driver, "SOURCE", src),
                  patch.object(driver, "DBR_VERSION", dbr), patch.object(driver, "checkout", fake_checkout),
                  patch.object(driver, "stage_launchers", fake_stage),
                  patch.dict(os.environ, {"aws2": "controller-only-secret"})):
                result = driver.run_phase(plan, {"capture.py": cap}, work)
                self.assertEqual(result["exit"], 1)
                self.assertTrue((work / "junit_failures.txt").is_file())
                self.assertLessEqual((work / "junit_failures.txt").stat().st_size, 64 * 1024)
                snap = snapshot(work, True, False)
                with redirect_stdout(io.StringIO()) as out:
                    workload.report_console(snap, "build", 1)
                rendered = out.getvalue()
                self.assertIn("=== Databricks failure summary: Scala unit tests (34 failed) ===", rendered)
                self.assertIn("com.nvidia.spark.rapids.BatchSuite::case_1 [failure]", rendered)
                for idx in (2, 16, 32):
                    self.assertIn(f"com.nvidia.spark.rapids.BatchSuite::case_{idx} [failure]", rendered)
                    self.assertIn(f"Caused by: java.lang.IllegalArgumentException: bad column {idx}", rendered)
                self.assertIn("com.nvidia.spark.rapids.AbortedSuite [suite error]", rendered)
                self.assertIn("java.lang.ExceptionInInitializerError: suite setup exploded", rendered)
                self.assertIn("com.nvidia.spark.rapids.PluginUnitSuite::plugin_check [failure]", rendered)
                for secret in ("orphan-secret-case1", "yaml-secret-case1", "forged-cmd", "10.20.30.40",
                               "controller-only-secret", "prop-secret-val", "SHOULD_NOT_APPEAR"):
                    self.assertNotIn(secret, rendered)

        # 2. Failed build without JUnit XMLs (normal -DskipTests) writes no junit_failures.txt.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home, work, dbr = root / "home", root / "work", root / "DBR_VERSION"
            src = home / "spark-rapids"
            home.mkdir()
            work.mkdir()
            dbr.write_text("17.3\n")
            plan = dict(source=source, runtime="17.3", spark="4.0.0", mode="BUILD_ONLY", phase="build", reduced=False)
            with (patch.object(driver, "HOME", home), patch.object(driver, "SOURCE", src),
                  patch.object(driver, "DBR_VERSION", dbr),
                  patch.object(driver, "checkout", lambda m, d: d.mkdir(parents=True)),
                  patch.object(driver, "stage_launchers",
                               lambda r, p, d: (d / "build.sh").write_text("echo '[ERROR] compile failed'\nexit 1\n"))):
                result = driver.run_phase(plan, {"capture.py": cap}, work)
                self.assertEqual(result["exit"], 1)
                self.assertFalse((work / "junit_failures.txt").exists())

        # 3. Targeted IT fallback failure summarizes only the failed fallback pass XMLs (excluding prior_xmls)
        #    and stale-XML rejection in test-inputs does NOT emit junit_failures.txt.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home, work, markers, dbr = root / "home", root / "work", root / "markers", root / "DBR_VERSION"
            src = home / "spark-rapids"
            reports = src / "scala2.13/integration_tests/target"
            test_file = src / "integration_tests/src/main/python/delta_test.py"
            test_file.parent.mkdir(parents=True)
            test_file.write_text("def test_a(): pass\n")
            reports.mkdir(parents=True)
            work.mkdir()
            dbr.write_text("17.3\n")
            (src / "jenkins/databricks").mkdir(parents=True)
            (src / "jenkins/databricks/premerge-part2-modules.txt").write_text("")

            stale_dir = reports / "run_dir_stale"
            stale_dir.mkdir()
            (stale_dir / "TEST-pytest-stale.xml").write_text(
                '<testsuite><testcase classname="stale" name="t"><failure message="stale"/></testcase></testsuite>'
            )
            plan = dict(source=source, runtime="17.3", spark="4.0.0", mode="TARGETED", phase="test",
                        reduced=False, test_type="pre-commit", targets=["delta_test.py::test_a"])
            with (patch.object(driver, "HOME", home), patch.object(driver, "SOURCE", src),
                  patch.object(driver, "MARKERS", markers), patch.object(driver, "DBR_VERSION", dbr),
                  patch.object(driver, "verify_checkout", lambda s, d: None)):
                res_stale = driver.run_phase(plan, {"capture.py": cap}, work)
                self.assertEqual(res_stale["stage"], "test-inputs")
                self.assertFalse((work / "junit_failures.txt").exists())

            (stale_dir / "TEST-pytest-stale.xml").unlink()
            work2 = root / "work2"
            work2.mkdir()

            def stage_fallback(rev, phase, dest):
                (dest / "run-test-command.sh").write_text('exec "$@"\n')
                (dest / "spark_readiness.sh").write_text("exit 0\n")
                (dest / "test.sh").write_text(
                    'if [ -n "${DB_TARGET_TESTS:-}" ]; then\n'
                    f'  mkdir -p "{reports}/run_dir_1"\n'
                    f'  cat <<\'EOF\' > "{reports}/run_dir_1/TEST-pytest-1.xml"\n'
                    '<testsuite><testcase classname="delta_test" name="test_a"><skipped message="db skip"/></testcase></testsuite>\n'
                    'EOF\n'
                    f'  printf \'{{"phase":"READY","runtime":"databricks"}}\' > "{markers}/spark-readiness-databricks.json"\n'
                    '  exit 0\n'
                    'fi\n'
                    f'mkdir -p "{reports}/run_dir_2"\n'
                    f'cat <<\'EOF\' > "{reports}/run_dir_2/TEST-pytest-2.xml"\n'
                    '<testsuites><testsuite name="pytest" tests="2" failures="1" errors="0">'
                    '<testcase classname="delta_test" name="test_full_case">'
                    '<failure message="AssertionError: GPU != CPU">'
                    'def test_full_case():\n'
                    '    res = run_query()\n'
                    'E   AssertionError: GPU != CPU\n'
                    'E     assert [1, 2] == [1, 3]\n'
                    'integration_tests/src/main/python/delta_test.py:44: AssertionError'
                    '</failure></testcase></testsuite></testsuites>\n'
                    'EOF\n'
                    'exit 1\n'
                )

            with (patch.object(driver, "HOME", home), patch.object(driver, "SOURCE", src),
                  patch.object(driver, "MARKERS", markers), patch.object(driver, "DBR_VERSION", dbr),
                  patch.object(driver, "verify_checkout", lambda s, d: None),
                  patch.object(driver, "stage_launchers", stage_fallback)):
                res_fb = driver.run_phase(plan, {"capture.py": cap}, work2)
                self.assertEqual(res_fb["exit"], 1)
                snap = snapshot(work2, True, False)
                diag = "\n".join(snap["diagnostics"])
                self.assertIn("=== Databricks failure summary: pytest fallback (CI_PART1) (1 failed) ===", diag)
                self.assertIn("delta_test::test_full_case [failure]", diag)
                self.assertIn("E     assert [1, 2] == [1, 3]", diag)
                self.assertIn("integration_tests/src/main/python/delta_test.py:44: AssertionError", diag)

    def test_snapshot_junit_failures_guards_and_transport_page_cap(self):
        receipt = self.tmp / "console.json"
        self.assertEqual(capture_console.capture(receipt, [sys.executable, "-c", "print('[ERROR] boom')"]), 0)
        junit_file = self.tmp / "junit_failures.txt"

        # Symlink, hardlink (st_nlink > 1), and oversized (> 64 KiB) junit_failures.txt are ignored safely.
        target = self.tmp / "outside.txt"
        target.write_text("=== Databricks failure summary: leaked (1 failed) ===\n")
        junit_file.symlink_to(target)
        self.assertNotIn("leaked", "\n".join(snapshot(self.tmp, True, False)["diagnostics"]))
        junit_file.unlink()

        os.link(target, junit_file)
        self.assertNotIn("leaked", "\n".join(snapshot(self.tmp, True, False)["diagnostics"]))
        junit_file.unlink()

        junit_file.write_bytes(b"=== Databricks failure summary: huge (1 failed) ===\n" + b"x" * (64 * 1024))
        self.assertNotIn("huge", "\n".join(snapshot(self.tmp, True, False)["diagnostics"]))

        # Worst-case non-BMP Unicode output stays strictly within https_transport_v2's 32-page limit.
        emoji_line = "\U0001f680" * 450
        junit_file.write_text(
            "=== Databricks failure summary: unicode (1 failed) ===\n"
            + "\n".join(f"[JUnit] {i} {emoji_line}" for i in range(30))
            + "\n",
            encoding="utf-8",
        )
        self.assertLessEqual(junit_file.stat().st_size, 64 * 1024)
        big_chunks = [
            base64.b64encode("\n".join(f"[INFO] {i} {emoji_line}" for i in range(60)).encode("utf-8")).decode("ascii"),
            base64.b64encode("\n".join(f"[ERROR] {i} {emoji_line}" for i in range(60)).encode("utf-8")).decode("ascii"),
            base64.b64encode("\n".join(f"[ERROR] d{i} {emoji_line}" for i in range(15)).encode("utf-8")).decode("ascii"),
            base64.b64encode(b"").decode("ascii"),
        ]
        receipt.write_text(json.dumps(big_chunks), encoding="ascii")
        for ok in (True, False):
            snap = snapshot(self.tmp, True, ok)
            for channel in ("stdout", "stderr", "diagnostics"):
                self.assertLessEqual(console_filter._page_count(snap[channel]), 28)

        # End-to-end verification through real https_transport_v2.run_driver paging!
        driver_code = (
            "import json\n"
            "from pathlib import Path\n"
            "Path('console.json').write_text(" + repr(receipt.read_text(encoding="ascii")) + ", encoding='ascii')\n"
            "Path('junit_failures.txt').write_text(" + repr(junit_file.read_text(encoding="utf-8")) + ", encoding='utf-8')\n"
            "print(json.dumps({'ok': False, 'exit': 1, 'stage': 'test', 'junit': [1, 0, 1], 'ready': [], 'detail': None}))\n"
        )
        ns = {}

        def fake_query(code, timeout=None):
            buf = io.StringIO()
            with redirect_stdout(buf):
                exec(code, ns)
            return json.loads(buf.getvalue())

        try:
            with (redirect_stdout(io.StringIO()),
                  patch.object(transport.time, "sleep", side_effect=lambda _: None)):
                report, received = transport.run_driver(
                    fake_query, driver_code, hashlib.sha256(driver_code.encode()).hexdigest(),
                    Path(console_filter.__file__).read_text(), deadline_seconds=30, label="test",
                )
        finally:
            if "_ci_proc" in ns:
                ns["_ci_proc"].wait(timeout=10)
            if "_ci_dir" in ns and ns["_ci_dir"].exists():
                import shutil
                shutil.rmtree(ns["_ci_dir"], ignore_errors=True)
        self.assertEqual(report["exit"], 1)
        self.assertTrue(any("Databricks failure summary: unicode" in line for line in received["diagnostics"]))
        self.assertTrue(received["stdout"])
        self.assertTrue(received["stderr"])

        # Hard timeout without console.json still returns filtered junit_failures.txt when ok=False.
        with tempfile.TemporaryDirectory() as td_timeout:
            tdir = Path(td_timeout)
            (tdir / "junit_failures.txt").write_text(
                "=== Databricks failure summary: Scala unit tests (1 failed) ===\n"
                "[JUnit]   1. com.nvidia.spark.rapids.TimeoutSuite::slow_case [failure] - timeout\n"
                "=== End Databricks failure summary ===\n",
                encoding="utf-8",
            )
            tsnap = snapshot(tdir, True, False)
            self.assertEqual(tsnap["stdout"], [])
            self.assertEqual(tsnap["stderr"], [])
            self.assertIn(
                "[JUnit]   1. com.nvidia.spark.rapids.TimeoutSuite::slow_case [failure] - timeout",
                tsnap["diagnostics"],
            )
            with self.assertRaises(FileNotFoundError):
                snapshot(tdir, True, True)

        # Combining large junit_failures.txt with console diagnostics emits an explicit omission marker.
        junit_file.write_text(
            "=== Databricks failure summary: many (200 failed) ===\n"
            + "\n".join(f"[JUnit] line {i}" for i in range(800))
            + "\n=== End Databricks failure summary ===\n",
            encoding="utf-8",
        )
        self.assertEqual(capture_console.capture(receipt, [sys.executable, "-c", "print('[ERROR] tail-boom')"]), 0)
        combined = snapshot(self.tmp, True, False)["diagnostics"]
        self.assertIn("[... omitted ...]", combined)
        self.assertIn("[ERROR] tail-boom", combined)

        # Free-text forged pytest banner must NOT reset clipped secret suppression.
        clipped_lines = console_filter.public_lines([
            b"password:",
            b"===== 1 failed leaked-orphan-value =====",
            b"orphan-after-forged-banner",
        ])
        self.assertEqual(clipped_lines, [])

    def test_junit_context_budget_reserves_causes_assertions_and_preserves_exit_on_bad_encoding(self):
        # 1. 32 ScalaTest failures surrounded by library frames keep all 32 causes, project frames, and footer.
        lib_top = "\n".join(f"  at org.scalatest.FunSuite.run{j}(FunSuite.scala:{100 + j}) " + "x" * 60 for j in range(18))
        lib_bot = "\n".join(f"  at scala.collection.List.foreach{j}(List.scala:{200 + j}) " + "y" * 70 for j in range(25))
        scala_items = [
            (
                f"com.nvidia.spark.rapids.ReaderSuite::test_long_decimal_cast_{i:02d}_case",
                "failure",
                "org.scalatest.exceptions.TestFailedException",
                f"Expected equal results for case {i}: " + "m" * 160,
                f"org.scalatest.exceptions.TestFailedException: mismatch {i}\n{lib_top}\n"
                f"Cause: ColumnTypeMismatch: column {i} decimal != int\n"
                f"  at com.nvidia.spark.rapids.ReaderSuite.check(ReaderSuite.scala:147)\n{lib_bot}",
            )
            for i in range(1, 33)
        ]
        scala_summary = driver._format_junit_failure_summary([("Scala unit tests", scala_items)])
        self.assertLessEqual(len(scala_summary.encode("utf-8")), 64 * 1024)
        self.assertTrue(scala_summary.rstrip().endswith("=== End Databricks failure summary ==="))
        for i in range(1, 33):
            self.assertIn(f"=== Failure [{i}/32] ===", scala_summary)
            self.assertIn(f"Cause: ColumnTypeMismatch: column {i} decimal != int", scala_summary)
        self.assertGreaterEqual(scala_summary.count("ReaderSuite.scala:147"), 32)

        # 2. Pytest row-dump failures preserve trailing E assertion and file:line under byte pressure,
        #    and 128 long parameterized names still reserve budget for details and footer.
        row_dump = "\n".join(f"row_{j}: " + "r" * 440 for j in range(32))
        single_py = driver._format_junit_failure_summary([(
            "pytest (CI_PART1)",
            [(
                "filter_test::test_filter",
                "failure",
                "AssertionError",
                "actual != expected",
                f"def test_filter():\n{row_dump}\nE       AssertionError: actual != expected\n"
                "integration_tests/src/main/python/filter_test.py:32: AssertionError",
            )],
        )])
        self.assertIn("E       AssertionError: actual != expected", single_py)
        self.assertIn("filter_test.py:32: AssertionError", single_py)

        # 32 pytest failures with bulky multibyte UTF-8 rows still keep all 32 E assertions and locations.
        cjk_rows = "\n".join("row = " + ("\u6c34" * 445) for _ in range(32))
        cjk_items = [
            (
                f"filter_test::test_nested_{i:03d}[" + ("x" * 260) + "]",
                "failure",
                "AssertionError",
                "AssertionError: result mismatch",
                f"{cjk_rows}\nE      assert <actual-{i}> == <expected-{i}>\nfilter_test.py:20: AssertionError",
            )
            for i in range(32)
        ]
        cjk_summary = driver._format_junit_failure_summary([("pytest (CI_PART1)", cjk_items)])
        self.assertLessEqual(len(cjk_summary.encode("utf-8")), 64 * 1024)
        self.assertTrue(cjk_summary.rstrip().endswith("=== End Databricks failure summary ==="))
        for i in range(32):
            self.assertIn(f"E      assert <actual-{i}> == <expected-{i}>", cjk_summary)
        self.assertGreaterEqual(cjk_summary.count("filter_test.py:20: AssertionError"), 32)

        long_items = [
            (f"integration_tests.src.main.python.parquet_test::test_param_{i}_" + "p" * 260,
             "failure", "AssertionError", "Mismatch " + "d" * 160, "def test():\nE   AssertionError: boom")
            for i in range(1, 129)
        ]
        long_summary = driver._format_junit_failure_summary([("pytest (CI_PART1)", long_items)])
        self.assertLessEqual(len(long_summary.encode("utf-8")), 64 * 1024)
        self.assertIn("more failed cases omitted", long_summary)
        self.assertIn("=== Failure [1/128] ===", long_summary)
        self.assertTrue(long_summary.rstrip().endswith("=== End Databricks failure summary ==="))

        # 3. Unknown XML encoding (LookupError) preserves build exit code 42, and empty <failure/> falls back
        #    once per suite to testsuite <system-err>.
        source = {"revision": "a" * 40, "submodules": dict.fromkeys(workload.SUBMODULES, "b" * 40)}
        cap = Path(capture_console.__file__).read_text()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home, work, dbr = root / "home", root / "work", root / "DBR_VERSION"
            src = home / "spark-rapids"
            home.mkdir()
            work.mkdir()
            dbr.write_text("17.3\n")

            def fake_stage(rev, phase, dest):
                (dest / "build.sh").write_text(
                    "set -e\n"
                    "mkdir -p scala2.13/tests/target/spark400db173/surefire-reports\n"
                    "printf '<?xml version=\"1.0\" encoding=\"not-a-codec\"?><testsuite/>' "
                    "> scala2.13/tests/target/spark400db173/surefire-reports/TEST-BadEnc.xml\n"
                    "cat <<'EOF' > scala2.13/tests/target/spark400db173/surefire-reports/TEST-EmptyFail.xml\n"
                    '<testsuite name="EmptyFailSuite" failures="1">'
                    '<testcase classname="com.nvidia.spark.rapids.EmptyFailSuite" name="only_suite_log"><failure/></testcase>'
                    '<system-err>suite-level context line</system-err></testsuite>\n'
                    "EOF\n"
                    "exit 42\n"
                )

            plan = dict(source=source, runtime="17.3", spark="4.0.0", mode="CI_PART1", phase="build", reduced=False)
            with (patch.object(driver, "HOME", home), patch.object(driver, "SOURCE", src),
                  patch.object(driver, "DBR_VERSION", dbr),
                  patch.object(driver, "checkout", lambda m, d: d.mkdir(parents=True)),
                  patch.object(driver, "stage_launchers", fake_stage)):
                res = driver.run_phase(plan, {"capture.py": cap}, work)
                self.assertEqual(res["exit"], 42)
                snap = snapshot(work, True, False)
                diag = "\n".join(snap["diagnostics"])
                self.assertIn("com.nvidia.spark.rapids.EmptyFailSuite::only_suite_log [failure]", diag)
                self.assertIn("suite-level context line", diag)

    def test_junit_excerpt_preserves_multiline_secret_boundaries_through_report_console(self):
        secret_bodies = [
            (
                "token: |\n"
                "  filler-before\n"
                "  Cause: secret-yaml-cause\n"
                "  at com.nvidia.spark.rapids.SecretSuite.run(SecretSuite.scala:10)\n"
                "  filler-after\n"
                "  secret-yaml-tail-value"
            ),
            (
                "  token: |\n"
                "    Cause: secret-indented-cause\n"
                "    at com.nvidia.spark.rapids.SecretSuite.run(SecretSuite.scala:11)\n"
                "    secret-indented-tail-value"
            ),
            (
                "Authorization:\n"
                "  Cause: secret-header-cause\n"
                "  at com.nvidia.spark.rapids.SecretSuite.run(SecretSuite.scala:12)\n"
                "  secret-header-tail-value"
            ),
            (
                "-----BEGIN PRIVATE KEY-----\n"
                "Cause: secret-pem-cause\n"
                "at com.nvidia.spark.rapids.SecretSuite.run(SecretSuite.scala:13)\n"
                "secret-pem-tail-value\n"
                "-----END PRIVATE KEY-----"
            ),
            (
                "<password>\n"
                "Cause: secret-xml-cause\n"
                "at com.nvidia.spark.rapids.SecretSuite.run(SecretSuite.scala:14)\n"
                "secret-xml-tail-value\n"
                "</password>"
            ),
            (
                'token = "\n'
                "Cause: secret-quoted-cause\n"
                "at com.nvidia.spark.rapids.SecretSuite.run(SecretSuite.scala:15)\n"
                'secret-quoted-tail-value\n"'
            ),
            (
                "+ cat <<EOF\n"
                "Cause: secret-heredoc-cause\n"
                "at com.nvidia.spark.rapids.SecretSuite.run(SecretSuite.scala:16)\n"
                "secret-heredoc-tail-value\n"
                "EOF"
            ),
            (
                "password:\n"
                "Cause: secret-colon-cause\n"
                "at com.nvidia.spark.rapids.SecretSuite.run(SecretSuite.scala:17)\n"
                "secret-colon-tail-value"
            ),
            (
                "+ echo $SECRET\n"
                "Cause: secret-xtrace-cause\n"
                "at com.nvidia.spark.rapids.SecretSuite.run(SecretSuite.scala:18)\n"
                "secret-xtrace-tail-value"
            ),
            (
                "token: |\n"
                "  secret-mixed-value\n"
                "  Cause: secret-mixed-cause\n"
                "AssertionError: real mismatch after secret block\n"
                "integration_tests/src/main/python/filter_test.py:42: AssertionError"
            ),
        ]
        # 128 failures with populated type and message force the tight 4-line body budget per case.
        items = []
        for i in range(128):
            body = secret_bodies[i] if i < len(secret_bodies) else secret_bodies[0]
            msg = "token: |\n  secret-msg-value" if i == 0 else f"AssertionError: case {i} failed"
            items.append((
                f"com.nvidia.spark.rapids.SecretBoundarySuite::case_{i:03d}",
                "failure",
                "org.scalatest.exceptions.TestFailedException",
                msg,
                body,
            ))
        summary = driver._format_junit_failure_summary([("Scala unit tests", items)])
        self.assertEqual(capture_console.capture(self.tmp / "console.json", [sys.executable, "-c", "pass"]), 0)
        (self.tmp / "junit_failures.txt").write_text(summary, encoding="utf-8")
        snap = snapshot(self.tmp, True, False)
        with redirect_stdout(io.StringIO()) as out:
            workload.report_console(snap, "test", 1)
        rendered = out.getvalue()
        leaks = (
            "secret-yaml-cause", "secret-yaml-tail-value",
            "secret-indented-cause", "secret-indented-tail-value",
            "secret-header-cause", "secret-header-tail-value",
            "secret-pem-cause", "secret-pem-tail-value",
            "secret-xml-cause", "secret-xml-tail-value",
            "secret-quoted-cause", "secret-quoted-tail-value",
            "secret-heredoc-cause", "secret-heredoc-tail-value",
            "secret-colon-cause", "secret-colon-tail-value",
            "secret-xtrace-cause", "secret-xtrace-tail-value",
            "secret-mixed-value", "secret-mixed-cause",
            "secret-msg-value",
        )
        for leak in leaks:
            self.assertNotIn(leak, rendered)
        self.assertIn("AssertionError: real mismatch after secret block", rendered)
        self.assertIn("integration_tests/src/main/python/filter_test.py:42: AssertionError", rendered)
        # Also exercise XML extraction directly to ensure leading indentation on line 0 is preserved.
        xml_root = self.tmp / "xml_secret"
        xml_root.mkdir()
        xml_file = xml_root / "TEST-secret.xml"
        xml_file.write_text(
            '<testsuite name="SecretSuite" tests="1" failures="1">'
            '<testcase classname="SecretSuite" name="indented_yaml">'
            '<failure type="AssertionError" message="token: |&#10;  xml-msg-secret">'
            '\n    token: |\n      Cause: xml-body-cause-secret\n      xml-body-tail-secret\n'
            '    AssertionError: visible after block\n'
            '</failure>'
            '</testcase></testsuite>',
            encoding="utf-8",
        )
        extracted = driver._extract_junit_failures([xml_file], xml_root)
        xml_summary = driver._format_junit_failure_summary([("Scala unit tests", extracted)])
        (self.tmp / "junit_failures.txt").write_text(xml_summary, encoding="utf-8")
        snap_xml = snapshot(self.tmp, True, False)
        with redirect_stdout(io.StringIO()) as out_xml:
            workload.report_console(snap_xml, "build", 1)
        rendered_xml = out_xml.getvalue()
        for leak in ("xml-msg-secret", "xml-body-cause-secret", "xml-body-tail-secret"):
            self.assertNotIn(leak, rendered_xml)
        self.assertIn("AssertionError: visible after block", rendered_xml)

        # Complete oversized (>4096 B) benign pytest row dumps must not hide later assertions,
        # while >4096 B secret openers still suppress their multiline block.
        huge_row = "row = [" + ("a" * 5000) + "]"
        huge_secret_open = "token = '" + ("x" * 5000)
        oversized_items = [
            (
                "integration_tests.src.main.python.parquet_test::test_huge_row",
                "failure",
                "AssertionError",
                "AssertionError: mismatch",
                f"def test_huge_row():\n{huge_row}\nE       assert gpu_val == cpu_val\n"
                "integration_tests/src/main/python/parquet_test.py:88: AssertionError",
            ),
            (
                "integration_tests.src.main.python.parquet_test::test_huge_secret_open",
                "failure",
                "AssertionError",
                "AssertionError: auth failed",
                f"{huge_secret_open}\nsecret-after-huge-opener\n'\n"
                "E       assert status == 200\n"
                "integration_tests/src/main/python/parquet_test.py:99: AssertionError",
            ),
        ]
        oversized_summary = driver._format_junit_failure_summary([("pytest (CI_PART1)", oversized_items)])
        (self.tmp / "junit_failures.txt").write_text(oversized_summary, encoding="utf-8")
        snap_big = snapshot(self.tmp, True, False)
        with redirect_stdout(io.StringIO()) as out_big:
            workload.report_console(snap_big, "test", 1)
        rendered_big = out_big.getvalue()
        self.assertIn("E       assert gpu_val == cpu_val", rendered_big)
        self.assertIn("integration_tests/src/main/python/parquet_test.py:88: AssertionError", rendered_big)
        self.assertNotIn("secret-after-huge-opener", rendered_big)
        self.assertIn("E       assert status == 200", rendered_big)
        self.assertIn("integration_tests/src/main/python/parquet_test.py:99: AssertionError", rendered_big)


if __name__ == "__main__":
    unittest.main()
