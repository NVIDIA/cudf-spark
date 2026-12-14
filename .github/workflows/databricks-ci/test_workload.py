# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
                    self.assertEqual(sum(line.startswith("driver stdout |") for line in lines), 9 if rc else 999)
                    self.assertEqual(sum(line.startswith("driver stderr |") for line in lines), 10 if rc else 1000)
                    self.assertIn("driver stdout | [INFO] Compiling module 1101", lines)
                    self.assertIn("driver stderr | job counter 1101", lines)
                    self.assertEqual("driver diagnostics | Memory ECC errors: three" in lines, bool(rc))
                    self.assertEqual(out.getvalue().count("::group::"), 0 if rc else 2)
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


if __name__ == "__main__":
    unittest.main()
