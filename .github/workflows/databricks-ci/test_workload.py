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
                            # The 17.3 CI_PART1 build also runs the Scala unit tests.
                            ("build", {"ok": True, "exit": 0, "stage": "complete", "unit_junit": [5, 1, 0]}, 0),
                            ("build", {"ok": True, "exit": 0, "stage": "complete"}, 1),
                            ("build", {"ok": True, "exit": 0, "stage": "complete", "unit_junit": [2, 2, 0]}, 1),
                            ("build", {"ok": True, "exit": 0, "stage": "complete", "unit_junit": [5, 0, 1]}, 1),
                            ("build", {"ok": False, "exit": 42, "stage": "build", "unit_junit": [5, 0, 1]}, 42),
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
                        self.assertEqual(render.call_args.args[0].get("unit_tests"), True if phase == "build" else None)
                        self.assertEqual(remote.call_args.kwargs["deadline_seconds"],
                                         (95 + workload.UNIT_TEST_MINUTES) * 60 if phase == "build" else 275 * 60)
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

    def test_unit_tests_run_only_in_the_selected_runtime_part1_build(self):
        source = {"revision": "a" * 40, "submodules": dict.fromkeys(workload.SUBMODULES, "b" * 40)}
        profiles = {"aws2": dict(host="https://sample.cloud.databricks.com", driver="gpu", worker="gpu",
                                 creator_user_name="owned")}
        secrets = {"DATABRICKS_PROFILES_JSON": json.dumps(profiles), "TEST_TYPE": "pre-commit", "aws2": "fixture"}
        build_report = {"ok": True, "exit": 0, "stage": "complete"}
        empty = {"stdout": [], "stderr": [], "diagnostics": []}
        with patch.dict(os.environ, secrets, clear=True), \
                patch.object(workload, "workspace_api"), patch.object(workload, "command_context"), \
                patch.object(workload, "driver_payload", wraps=workload.driver_payload) as render, \
                patch.object(workload, "run_driver", return_value=(build_report, empty)) as remote:
            for runtime, mode, targets, unit_tests in [
                    ("17.3", "CI_PART1", None, True), ("17.3", "CI_PART2", None, False),
                    ("18.3", "CI_PART1", None, False), ("17.3", "BUILD_ONLY", None, False),
                    ("17.3", "TARGETED", ["csv_test.py::test_a"], False)]:
                with self.subTest(runtime=runtime, mode=mode), redirect_stdout(io.StringIO()):
                    env = workload.attempt_env("aws2", runtime, "4.0.0", mode, False, self.tmp, targets=targets)
                    env["DATABRICKS_CLUSTER_ID"] = "owned"
                    self.assertEqual(workload.run_workload("build", env, "owned", self.tmp, source),
                                     1 if unit_tests else 0)
                    self.assertEqual(render.call_args.args[0].get("unit_tests"), True if unit_tests else None)
                    self.assertEqual(remote.call_args.kwargs["deadline_seconds"],
                                     (95 + (workload.UNIT_TEST_MINUTES if unit_tests else 0)) * 60)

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

    def test_driver_build_runs_unit_tests_and_requires_their_reports(self):
        source = {"revision": "a" * 40, "submodules": dict.fromkeys(workload.SUBMODULES, "b" * 40)}
        files = {"capture.py": Path(capture_console.__file__).read_text()}
        reports = "scala2.13/tests/target/spark400db173/surefire-reports/wave-1"
        good = '<testsuite><testcase name="a"/><testcase name="b"><skipped/></testcase></testsuite>'
        for unit_tests, evidence, product_rc, expected_rc, expected_counts in [
                (True, good, 0, 0, [2, 1, 0]),
                (True, '<testsuite><testcase name="a"><failure/></testcase></testsuite>', 0, 1, [1, 0, 1]),
                (True, '<testsuite><testcase name="a"><skipped/></testcase></testsuite>', 0, 1, [1, 1, 0]),
                (True, None, 0, 1, [0, 0, 0]),
                (True, good, 42, 42, [2, 1, 0]),
                (True, "SYMLINK", 0, 1, None),
                (False, None, 0, 0, None)]:
            with self.subTest(unit_tests=unit_tests, evidence=evidence, product_rc=product_rc), \
                    tempfile.TemporaryDirectory(dir=self.tmp) as tmp:
                home = Path(tmp).resolve()
                version = home / "version"
                version.write_text("17.3")
                work = home / "work"
                work.mkdir()
                tree = home / "source"
                # Assert what the pinned build launcher receives, not just what the controller sends.
                script = ('test -z "${DATABRICKS_TOKEN:-}${DBFS_CACHE_DIR:-}" || exit 99\n'
                          f'[[ "${{RUN_UNIT_TESTS:-false}}" == "{str(unit_tests).lower()}" ]] || exit 98\n')
                if evidence == "SYMLINK":
                    target = home / "outside.xml"
                    target.write_text(good)
                    script += f"mkdir -p {reports} && ln -s '{target}' {reports}/TEST-Linked.xml\n"
                elif evidence is not None:
                    script += f"mkdir -p {reports} && echo '{evidence}' > {reports}/TEST-Suite.xml\n"
                script += f"exit {product_rc}"
                plan = dict(phase="build", mode="CI_PART1", reduced=False, runtime="17.3", spark="4.0.0",
                            source=dict(source, revision=commit_launchers(tree, {"build.sh": script})))
                if unit_tests:
                    plan["unit_tests"] = True
                with patch.multiple(driver, HOME=home, SOURCE=tree, DBR_VERSION=version), \
                        patch.object(driver, "checkout"), \
                        patch.object(driver.subprocess, "run", wraps=subprocess.run) as run, \
                        patch.dict(os.environ, DATABRICKS_TOKEN="host-only"):
                    result = driver.run_phase(plan, files, work)
                self.assertEqual(result["exit"], expected_rc)
                self.assertEqual(result["ok"], expected_rc == 0)
                self.assertEqual(result.get("unit_junit"), expected_counts)
                self.assertEqual("unit_junit" in result, unit_tests)
                if expected_rc == 1:
                    self.assertEqual(result["stage"], "junit")
                budget = (75 + (driver.UNIT_TEST_MINUTES if unit_tests else 0)) * 60
                self.assertIn(budget, [c.kwargs.get("timeout") for c in run.call_args_list])
        for invalid in (dict(unit_tests="true"), dict(unit_tests=True, mode="CI_PART2"),
                        dict(unit_tests=True, mode="BUILD_ONLY"),
                        dict(unit_tests=True, phase="test", test_type="pre-commit")):
            plan = dict(phase="build", mode="CI_PART1", reduced=False, runtime="17.3", spark="4.0.0", source=source)
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Invalid phase inputs"):
                driver.run_phase({**plan, **invalid}, files, self.tmp)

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
        self.assertEqual(calls, ["TARGETED|csv_test.py::test_a|true"])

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


if __name__ == "__main__":
    unittest.main()
