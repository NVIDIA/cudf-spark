# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise trusted revision selection and workload results using GitHub API snapshots."""

from copy import deepcopy
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import source

with patch.object(sys, "path", [str(source.HERE.parent / "gpu-ci"), *sys.path]):
    from groups import gpu_matrix
    import select_impact


BASE, HEAD, MERGE, OTHER = (c * 40 for c in "abcd")


class ControllerWorkflowTest(unittest.TestCase):
    def test_only_elected_controller_can_plan_or_launch_cells(self):
        """Check the YAML gates as well as the Python election; neither works alone."""
        workflow = source.HERE.parent / "databricks-ci.yml"
        # Ruby's standard YAML parser handles the anchors used by GitHub Actions.
        parsed = json.loads(subprocess.check_output([
            "ruby", "-rjson", "-ryaml", "-e",
            "puts JSON.generate(YAML.safe_load(File.read(ARGV.fetch(0)), aliases: true))", str(workflow)]))
        events = parsed.get("on", parsed.get("true"))  # YAML 1.1 can decode 'on' as a boolean.
        self.assertEqual(events["workflow_run"]["types"], ["requested"])
        jobs = parsed["jobs"]
        steps = jobs["select"]["steps"]
        owner, = [step for step in steps if step.get("id") == "owner"]
        self.assertIn("source.py --owner", owner["run"])
        protected_steps = [step for step in steps if step.get("id") in ("source", "plan")
                           or step.get("with", {}).get("path") == "candidate"]
        self.assertEqual(len(protected_steps), 3)
        for step in protected_steps:
            self.assertLess(steps.index(owner), steps.index(step))
            self.assertEqual(step.get("if"), "steps.owner.outputs.controller == github.run_id")
        self.assertEqual(jobs["select"]["outputs"]["controller"], "${{ steps.owner.outputs.controller }}")
        self.assertEqual(jobs["lane"]["needs"], "select")
        self.assertEqual(jobs["lane"]["uses"], "./.github/workflows/databricks-ci-cell.yml")
        self.assertIn("needs.select.outputs.controller == github.run_id", jobs["lane"]["if"].split(" && "))
        self.assertNotIn("||", jobs["lane"]["if"])


def rerun_job(row):
    return dict(row, run_attempt=2, started_at="2026-12-02T02:00:01Z", completed_at="2026-12-02T02:00:15Z")


class GithubReadTest(unittest.TestCase):
    def test_retry_get_only_for_transient_errors(self):
        for detail, retry in ((b"Get: unexpected EOF", True), (b"gh: unavailable (HTTP 503)", True),
                              (b"gh: bad token (HTTP 401)", False), (b"gh: not found (HTTP 404)", False),
                              (b"gh: EOF (HTTP 403)", False), (b"gh: rejected (HTTP 422)", False)):
            failure = subprocess.CalledProcessError(1, "gh", stderr=detail)
            with (self.subTest(detail=detail), patch.object(source.time, "sleep") as sleep,
                  patch.object(subprocess, "check_output", side_effect=[failure, b'{"id":9}']) as get):
                if retry:
                    self.assertEqual(source.api("actions/runs/9"), {"id": 9})
                    self.assertEqual(get.call_count, 2)
                    self.assertLessEqual(get.call_args_list[1].kwargs["timeout"], get.call_args_list[0].kwargs["timeout"])
                    sleep.assert_called_once_with(1)
                else:
                    with self.assertRaisesRegex(ValueError, "GitHub GET actions/runs/9 failed"):
                        source.api("actions/runs/9")
                    self.assertEqual(get.call_count, 1)
                    sleep.assert_not_called()
                self.assertEqual(get.call_args.args[0][0:4], ["gh", "api", "--method", "GET"])

    def test_only_newly_requested_run_reads_retry_not_found(self):
        missing = subprocess.CalledProcessError(1, "gh", stderr=b"gh: not found (HTTP 404)")
        for initial in (False, True):
            with (self.subTest(initial=initial), patch.object(source.time, "sleep") as sleep,
                  patch.object(subprocess, "check_output", side_effect=[missing, b'{"id":9}'])):
                if initial:
                    self.assertEqual(source.api("actions/runs/9", registering_run=True), {"id": 9})
                    sleep.assert_called_once_with(1)
                else:
                    with self.assertRaisesRegex(ValueError, "HTTP 404"):
                        source.api("actions/runs/9")
                    sleep.assert_not_called()

    def test_deadline_exhaustion_and_invalid_response_are_not_retried(self):
        failure = subprocess.CalledProcessError(1, "gh", stderr=b"gh: (HTTP 502)")
        with (patch.object(source.time, "monotonic", side_effect=[0, 0, 14.8]),
              patch.object(subprocess, "check_output", side_effect=failure) as get,
              self.assertRaisesRegex(ValueError, "HTTP 502, attempt 1/3")):
            source.api("pulls/8", timeout=15)
        self.assertEqual(get.call_count, 1)

        with patch.object(subprocess, "check_output", return_value=b"not JSON") as get, self.assertRaises(ValueError):
            source.api("pulls/8")
        self.assertEqual(get.call_count, 1)

    def test_transient_read_stops_after_three_attempts(self):
        failure = subprocess.CalledProcessError(1, "gh", stderr=b"unexpected EOF")
        with (patch.object(source.time, "sleep") as sleep,
              patch.object(subprocess, "check_output", side_effect=failure) as get,
              self.assertRaisesRegex(ValueError, "EOF, attempt 3/3")):
            source.api("pulls/8")
        self.assertEqual(get.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])


class StandaloneImpactTest(unittest.TestCase):
    scala = "tests/src/test/scala/example/ImpactFixtureSuite.scala"
    python = "integration_tests/src/main/python/impact_fixture_test.py"
    suite = """package example
import org.scalatest.funsuite.AnyFunSuite

class ImpactFixtureSuite extends AnyFunSuite {
  test("filter") { assert(1 == 1) }
}
"""
    cases = """import pytest

def twice(x):
    return x + x

@pytest.mark.parametrize("value", [1, 2])
def test_impact_twice(value):
    assert twice(value) == 2 * value

def test_impact_zero():
    assert twice(0) == 0
"""
    full = {"unit": None, "integration": None}

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.git("init", "-q")
        self.base = self.commit({
            self.scala: self.suite, self.python: self.cases,
            select_impact.RULES_PATH: (source.HERE.parents[2] / select_impact.RULES_PATH).read_text(),
            select_impact.DB_RULES_PATH: (source.HERE / "paths.json").read_text(),
            ".github/gpu-ci-suites.json": json.dumps({"suites": {"integration": {
                "shard_overrides": {"impact_fixture_test.py": 2}}}}),
        })

    def git(self, *args):
        return subprocess.check_output(["git", "-c", "user.name=Fixture", "-c", "user.email=ci@example.invalid",
                                        "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                                       cwd=self.root, text=True).strip()

    def commit(self, files):
        for name, contents in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if contents is None:
                path.unlink()
            elif isinstance(contents, bytes):
                path.write_bytes(contents)
            else:
                path.write_text(contents, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD")

    def plan(self, base, merge):
        return select_impact.select_impact(self.root, base, merge, runtime="standalone")

    def test_release_pr_cannot_change_its_own_gpu_cutoff(self):
        catalog = ".github/gpu-ci-suites.json"
        repo = source.HERE.parents[2]
        config = json.loads((repo / catalog).read_text())
        configs = {floor: json.dumps(dict(config, minimum_release=floor)) for floor in ("90.12", "91.01")}
        expected = {g["group"] for suite in config["suites"].values() for g in suite["groups"]}
        files = {p: (repo / p).read_text() for p in
                 ("pom.xml", "scala2.13/pom.xml", ".github/actions/spark-archive-cache/releases.json")}
        no_catalog = self.commit({**files, catalog: None})
        base = self.commit({catalog: configs["90.12"]})
        raised = self.commit({catalog: configs["91.01"], "product.scala": "changed"})

        def groups(base, merge):
            rev = dict(branch="release/90.12", base=base, merge=merge, policy="0000")
            return {r["group"] for r in source.standalone_rows(self.root, rev)}

        with patch.object(source, "GPU_POLICY", self.root / catalog), patch.dict(os.environ, GITHUB_WORKSPACE=str(self.root)):
            self.assertEqual(groups(base, raised), expected)
            self.assertEqual(groups(no_catalog, raised), set())  # First rollout: use the configured floor.
            lowered = self.commit({catalog: configs["90.12"], "product.scala": "changed again"})
            self.assertEqual(groups(raised, lowered), set())
            self.assertEqual(groups(no_catalog, lowered), expected)
            invalid = self.commit({catalog: "{}"})
            with self.assertRaisesRegex(ValueError, "minimum_release"):
                groups(invalid, lowered)
            with self.assertRaises(subprocess.CalledProcessError):
                groups("f" * 40, lowered)

    def test_unavailable_path_selector_requires_a_runnable_fallback(self):
        runner = source.HERE.parent / "gpu-ci/select-groups.sh"
        catalog = ".github/gpu-ci-suites.json"
        group = {"group": "unit-212-1", "scala": "2.12", "shims": [{"shim": "340", "unit-group": "ut1"}]}
        files = {
            "pom.xml": "<project><profiles><profile><id>release340</id></profile></profiles></project>",
            "scala2.13/pom.xml": "<project/>",
            ".github/actions/spark-archive-cache/releases.json": "{}",
        }
        for suites, expected in (({}, None), ({"unit": {"enabled": False}}, None),
                                 ({"unit": {"groups": [group]}}, group["group"])):
            with self.subTest(suites=suites):
                base = self.commit({**files, catalog: json.dumps({"suites": suites})})
                # A proposed catalog must not suppress its own validation.
                candidate = {"unit": {"enabled": False, "exclude_paths": ["**"], "groups": [group]}}
                merge = self.commit({catalog: json.dumps({"suites": candidate}), "change": str(base)})
                # This workspace intentionally has no checkout of the shared path selector.
                result = subprocess.run(["bash", runner, self.root, base, merge],
                                        env={**os.environ, "GITHUB_WORKSPACE": str(self.root)},
                                        capture_output=True, text=True)
                if expected is None:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Cannot select fallback GPU suites", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual([r["group"] for r in json.loads(result.stdout)["include"]], [expected])

    def test_body_edits_select_only_the_changed_suite_and_case(self):
        scala = self.commit({self.scala: self.suite.replace("1 == 1", "2 == 2")})
        python = self.commit({self.python: self.cases.replace("2 * value", "value * 2")})
        suites = ["example.ImpactFixtureSuite"]
        nodes = {2: ["impact_fixture_test.py::test_impact_twice"]}
        self.assertEqual(self.plan(self.base, scala), {"unit": suites, "integration": {}})
        self.assertEqual(self.plan(scala, python), {"unit": [], "integration": nodes})
        self.assertEqual(self.plan(self.base, python), {"unit": suites, "integration": nodes})

    def test_pytest_collection_or_unreadable_source_keeps_full_coverage(self):
        for label, changed in [
            ("decorator", self.cases.replace("[1, 2]", "[1, 2, 3]")),
            ("shared helper", self.cases.replace("x + x", "2 * x")),
            ("added case", self.cases + "\ndef test_impact_other():\n    assert twice(3) == 6\n"),
            ("renamed case", self.cases.replace("test_impact_twice", "test_impact_double")),
            ("invalid syntax", self.cases.replace("def test_impact_zero():", "def test_impact_zero(:")),
            ("unreadable blob", self.cases.encode() + b"\xff"),
        ]:
            with self.subTest(label):
                self.assertEqual(self.plan(self.base, self.commit({self.python: changed})), self.full)

    def test_images_and_docs_do_not_hide_or_broaden_real_edits(self):
        docs = self.commit({"jenkins/databricks/README.md": "Guide", "guide/graph.PNG": b"\x89PNG",
                            "skills/databricks/example.py": "# handled by Skills CI"})
        self.assertEqual(self.plan(self.base, docs), {"unit": [], "integration": {}})
        merge = self.git("commit-tree", f"{docs}^{{tree}}", "-p", self.base, "-p", docs, "-m", "test merge")
        db = runpy.run_path(str(source.HERE / "select-impact.py"))["select"]
        for title, expected in (("Update guide", False), ("[Databricks] guide", True),
                                ("[skip ci] [databricks] guide", False)):
            self.assertEqual(db(self.root, self.base, docs, merge, title)["run"], expected)
        changed = self.commit({self.python: self.cases.replace("2 * value", "value * 2")})
        self.assertEqual(self.plan(self.base, changed),
                         {"unit": [], "integration": {2: ["impact_fixture_test.py::test_impact_twice"]}})
        renamed = self.commit({self.python: None, "guide/renamed.png": self.cases})
        self.assertEqual(self.plan(self.base, renamed), self.full)
        different_dir = self.commit({"DOCS/IMG/build.sh": "# new code"})
        self.assertEqual(self.plan(renamed, different_dir), self.full)

    def test_shared_scala_suite_keeps_full_coverage(self):
        base = self.commit({"tests/src/test/scala/example/Consumer.scala":
                            "package example\nclass Consumer extends ImpactFixtureSuite\n"})
        merge = self.commit({self.scala: self.suite.replace("1 == 1", "2 == 2")})
        self.assertEqual(self.plan(base, merge), self.full)

    def test_pytest_case_collected_from_another_module_keeps_full_coverage(self):
        base = self.commit({"integration_tests/src/main/python/second_fixture_test.py":
                            "from impact_fixture_test import test_impact_twice\n"})
        merge = self.commit({self.python: self.cases.replace("2 * value", "value * 2")})
        self.assertEqual(self.plan(base, merge), self.full)

    def test_adding_or_renaming_a_test_file_keeps_full_coverage(self):
        new_path = self.python.replace("impact_fixture_test", "other_fixture_test")
        added = self.commit({new_path: self.cases})
        renamed = self.commit({self.python: None})
        self.assertEqual(self.plan(self.base, added), self.full)
        self.assertEqual(self.plan(self.base, renamed), self.full)


class SourceTest(unittest.TestCase):
    minimum_release = "90.12"
    first_release_branch = f"release/{minimum_release}"
    previous_release_branch = "release/90.11"
    next_release_branch = "release/91.01"

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.gpu_policy = root / "gpu-ci-suites.json"
        self.gpu_policy.write_text(json.dumps({"minimum_release": self.minimum_release}))
        self.patch(patch.object(source, "GPU_POLICY", self.gpu_policy))
        self.event, self.output = root / "event.json", root / "output"
        self.run = dict(id=88, run_attempt=1, workflow_id=7, path=".github/workflows/gpu-ci.yml",
                        event="push", head_branch="pull-request/12", head_sha=HEAD,
                        actor={"login": "copy-pr-bot[bot]"}, head_repository={"full_name": source.REPO},
                        status="completed", conclusion="success")
        original = dict(self.run, status="queued", conclusion=None)
        self.event.write_text(json.dumps({"action": "requested", "workflow_run": original}))
        self.pr = dict(number=12, state="open", title="Documentation", mergeable=True, merge_commit_sha=MERGE,
                       head={"sha": HEAD, "ref": "topic", "repo": {"full_name": "contributor/fork"}},
                       base={"sha": BASE, "ref": "main", "repo": {"full_name": source.REPO}})
        self.parents = [{"sha": BASE}, {"sha": HEAD}]
        self.target_ref = {"ref": "refs/heads/main", "object": {"type": "commit", "sha": BASE}}
        self.db = [dict(kind="databricks", runtime=v, mode=f"CI_PART{i}", group=f"db-{v}-part{i}")
                   for v in ("17.3", "18.3") for i in (1, 2)]
        self.matrix = json.dumps({"include": self.db})
        self.cells = [dict(run_id=99, run_attempt=1, name=f"Lane {row['group']} / Databricks / Cell",
                           status="completed", conclusion="success",
                           steps=[dict(name=name, status="completed", conclusion="success") for name in
                                  ("Build and test on Databricks", "Confirm cluster cleanup")])
                      for row in self.db]
        self.db_history = {1: {"total_count": 4, "jobs": self.cells}}
        self.copy, self.latest = HEAD, 88
        self.run_id, self.pr_number = 88, 12
        self.patch(patch.dict(os.environ, {"GITHUB_REPOSITORY": source.REPO, "GITHUB_REF": "refs/heads/main",
                   "GITHUB_EVENT_NAME": "workflow_run",
                   "GITHUB_RUN_ID": "99", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_EVENT_PATH": str(self.event),
                   "GITHUB_OUTPUT": str(self.output),
                   "PATH": os.defpath, "PLAN_RESULT": "success", "MATRIX": '{"include":[]}',
                   "LANE_RESULT": "skipped", "SELECTION_ATTEMPT": "1", "EXPECTED_BASE": BASE, "EXPECTED_HEAD": HEAD,
                   "EXPECTED_MERGE": MERGE, "EXPECTED_TARGET": "main", "EXPECTED_POLICY": "0000"}, clear=True))
        self.patch(patch.object(source, "api", side_effect=self.api))
        self.patch(patch.object(source.time, "sleep"))
        self.posts = self.patch(patch.object(source.subprocess, "run"))
        self.posts.return_value.stdout = "67\n"

    def patch(self, p):
        self.addCleanup(p.stop)
        return p.start()

    def api(self, path, *, timeout=45):
        branch = f"pull-request/{self.pr_number}"
        views = {f"actions/runs/{self.run_id}": self.run, "actions/workflows/gpu-ci.yml": {"id": 7},
                 f"git/ref/heads/{branch}": {"object": {"sha": self.copy}},
                 f"git/ref/heads/{self.pr['base']['ref']}": self.target_ref,
                 f"actions/workflows/7/runs?branch={branch}&event=push&head_sha={HEAD}&per_page=1":
                     {"workflow_runs": [{"id": self.latest}]},
                 f"pulls/{self.pr_number}": self.pr,
                 f'git/commits/{self.pr["merge_commit_sha"]}': {"sha": self.pr["merge_commit_sha"], "parents": self.parents}}
        views["actions/runs/99/attempts/2"] = dict(id=99, run_attempt=2, run_started_at="2026-12-02T02:00:00Z")
        views.update({f"actions/runs/99/attempts/{n}/jobs?per_page=100": page for n, page in self.db_history.items()})
        return deepcopy(views[path])

    def invoke(self, *args):
        with patch.object(sys, "argv", ["source.py", *args]):
            source.main()

    def owner_fixture(self):
        start = "2001-01-01T00:00:00Z"
        self.run.update(created_at=start, run_number=5)
        self.patch(patch.dict(os.environ, GITHUB_RUN_NUMBER="4", GITHUB_SHA=BASE))
        current = dict(self.run, id=99, run_number=4, workflow_id=9, head_sha=BASE, event="workflow_run",
                       repository={"full_name": source.REPO}, head_branch="main", path=".github/workflows/databricks-ci.yml",
                       display_title="Databricks for GPU 88")
        anchor = dict(current, id=96, run_number=1, created_at="2000-12-31T23:59:59Z")
        rows = [current, dict(current, id=98, run_number=3, event="workflow_dispatch"),
                dict(current, id=97, run_number=2, display_title="Databricks for GPU 77")]
        base_api = self.api

        def get(path, **kwargs):
            if path == "actions/runs/99":
                return deepcopy(current)
            if path.startswith("actions/workflows/9/runs?created=%3C%3D2001-") and "&per_page=100&page=" in path:
                offset = (int(path.rsplit("=", 1)[1]) - 1) * 100
                history = [*rows, anchor]
                return {"workflow_runs": deepcopy(history[offset:offset + 100]), "total_count": len(history)}
            return base_api(path, timeout=kwargs.get("timeout", 45))

        self.patch(patch.object(source, "api", side_effect=get))
        return current, rows

    def test_first_protected_registration_owns_every_attempt(self):
        current, rows = self.owner_fixture()
        self.invoke("--owner")
        self.assertEqual(self.output.read_text(), "controller=99\n")
        # An earlier matching name on workflow_dispatch is not the protected controller.
        rows[1]["display_title"] = current["display_title"]
        self.assertEqual(source.controller_owner(self.run), current["id"])
        for age in ("queued", "in_progress", "completed"):
            with self.subTest(age=age):
                rows[2].update(display_title=current["display_title"], status=age,
                               conclusion="failure" if age == "completed" else None)
                self.assertEqual(source.controller_owner(self.run), 97)
        with patch.dict(os.environ, GITHUB_RUN_ATTEMPT="2"):  # The API can still show attempt 1.
            self.assertEqual(source.controller_owner(self.run), 97)
        with patch.dict(os.environ, GITHUB_RUN_ATTEMPT="2"), patch.dict(current, run_attempt=2):
            self.assertEqual(source.controller_owner(self.run), 97)
        self.posts.assert_not_called()

    def test_four_registrations_for_one_approval_release_only_one_matrix(self):
        current, rows = self.owner_fixture()
        registrations = [dict(current, run_number=n, id=95 + n) for n in range(4, 8)]
        original_get = source.api.side_effect
        planned = []
        rows.remove(current)

        def read(path, **kwargs):
            if path == f"actions/runs/{current['id']}":
                return deepcopy(current)
            return original_get(path, **kwargs)

        with patch.object(source, "api", side_effect=read):
            for row in registrations:
                rows.insert(0, dict(row))
                current.update(row)
                with patch.dict(os.environ, GITHUB_RUN_ID=str(row["id"]), GITHUB_RUN_NUMBER=str(row["run_number"])):
                    self.invoke("--owner")
                    owner = int(self.output.read_text().strip().split("=")[1])
                    self.output.unlink()
                    self.assertEqual(owner, registrations[0]["id"])
                    if owner == row["id"]:
                        runtimes = {r["runtime"]: {} for r in self.db}
                        with patch.object(source.subprocess, "check_output", side_effect=[
                                b'{"run":true,"reduced_it":false}', json.dumps(runtimes).encode()]):
                            self.invoke("--candidate", ".")
                        outputs = dict(line.split("=", 1) for line in self.output.read_text().splitlines())
                        planned.extend(r["group"] for r in json.loads(outputs["matrix"])["include"])
                        self.output.unlink()
        self.assertCountEqual(planned, [r["group"] for r in self.db])
        self.posts.assert_not_called()

    def test_missing_registration_never_authorizes_a_duplicate(self):
        current, rows = self.owner_fixture()
        earlier = rows.pop()
        earlier["display_title"] = current["display_title"]
        with self.assertRaisesRegex(ValueError, "Incomplete controller registrations"):
            self.invoke("--owner")
        self.assertFalse(self.output.exists())
        self.assertEqual([call.args for call in source.time.sleep.call_args_list], [(1,), (2,)])
        source.time.sleep.side_effect = lambda _: rows.append(earlier)
        self.assertEqual(source.controller_owner(self.run), earlier["id"])
        with patch.dict(earlier, head_branch=None):
            with self.assertRaisesRegex(ValueError, "Incomplete identity"):
                source.controller_owner(self.run)
        with patch.dict(earlier, display_title=""):
            with self.assertRaisesRegex(ValueError, "Unrecognized protected controller title"):
                source.controller_owner(self.run)
        self.posts.assert_not_called()

    def test_requested_admission_waits_for_its_native_registration_only(self):
        self.owner_fixture()
        get = source.api.side_effect
        listing = "actions/workflows/7/runs?"
        for number, expected_delays in ((4, [1, 2]), (6, [])):
            records = iter([[], [dict(id=87, run_number=number)], [self.run]] if number == 4 else
                           [[dict(id=90, run_number=number)]])
            def read(path, **kw):
                return {"workflow_runs": next(records)} if path.startswith(listing) else get(path, **kw)
            with self.subTest(number=number), patch.object(source, "api", side_effect=read):
                source.time.sleep.reset_mock()
                if number == 6:
                    with self.assertRaisesRegex(ValueError, "newer GPU"):
                        self.invoke("--owner")
                else:
                    self.invoke("--owner")
                self.assertEqual([call.args[0] for call in source.time.sleep.call_args_list], expected_delays)

    def test_owner_can_be_queued_on_the_second_page(self):
        current, rows = self.owner_fixture()
        current["run_number"] = 103
        rows[:] = [dict(current, id=1000 + n, run_number=n, display_title="Databricks for GPU 77")
                   for n in range(103, 1, -1)]
        rows[0] = current
        rows[-1].update(display_title=current["display_title"], status="queued", conclusion=None)
        with patch.dict(os.environ, GITHUB_RUN_NUMBER="103"):
            self.assertEqual(source.controller_owner(self.run), 1002)
        self.posts.assert_not_called()

    def test_db_controller_never_dispatches_standalone(self):
        with patch.object(source.subprocess, "check_output", return_value=b'{"run":false,"reduced_it":false}') as plan:
            self.invoke("--candidate", ".")
        cmd = plan.call_args.args[0]
        self.assertEqual(Path(cmd[2]).resolve(), source.HERE / "select-impact.py")
        self.assertEqual(cmd[-6:], ["--base", BASE, "--head", HEAD, "--merge", MERGE])
        self.assertEqual(plan.call_count, 1)
        self.assertIn('matrix={"include":[]}', self.output.read_text().splitlines())
        self.posts.assert_not_called()

    def test_only_initial_db_lookup_is_unpinned(self):
        pin = dict(base=BASE, head=HEAD, merge=MERGE, target="main", policy="0000")
        rev = {k: v for k, v in pin.items() if k != "target"}
        with (patch.object(source, "verify", return_value=(self.pr, rev)) as verify,
              patch.object(source, "db_rows", return_value=self.db), patch.dict(os.environ, DB_RUNTIME="17.3", DB_MODE="CI_PART1")):
            self.invoke()
            verify.assert_called_once_with(self.run, "12", selected=None)
            for args in (("--candidate", "."), ("--candidate", ".", "--cell"), ("--receipt",)):
                with self.subTest(args=args):
                    verify.reset_mock()
                    self.invoke(*args)
                    verify.assert_called_once_with(self.run, "12", selected=(BASE, MERGE))
                    with patch.dict(os.environ, EXPECTED_TARGET=""), self.assertRaisesRegex(ValueError, "Missing trusted"):
                        self.invoke(*args)
                    self.assertEqual(verify.call_count, 1)

    def test_failed_selection_retains_verified_job_identity(self):
        self.invoke()
        verified = dict(line.split("=", 1) for line in self.output.read_text().splitlines())
        self.output.unlink()  # Each Actions step has its own output file.
        with (patch.object(source.subprocess, "check_output", side_effect=[b'{"run":true,"reduced_it":false}', b'{}']),
              self.assertRaisesRegex(ValueError, "No supported Databricks runtime")):
            self.invoke("--candidate", ".")
        self.assertFalse(self.output.exists())

        workflow = (source.HERE.parent / "databricks-ci.yml").read_text()
        select = workflow.split("\n  select:\n", 1)[1].split("\n    steps:\n", 1)[0]
        bindings = re.findall(r"^\s+([\w-]+): \$\{\{ steps\.(\w+)\.outputs\.(\w+) \}\}$", select, re.M)
        steps = {"owner": {"controller": "99"}, "source": verified, "plan": {}}
        outputs = {name: steps[step].get(key, "") for name, step, key in bindings}
        self.assertEqual(outputs, {"controller": "99", "base": BASE, "head": HEAD, "merge": MERGE, "base-branch": "main",
                                   "pull-number": "12", "policy": "0000", "matrix": "", "profile-keys": "",
                                   "selection-attempt": ""})
        name = workflow.split("\n  result:\n    name: ", 1)[1].splitlines()[0]
        marker = re.sub(r"\$\{\{ needs\.select\.outputs\.([\w-]+) \}\}", lambda m: outputs[m[1]], name)
        self.assertEqual(marker, f"Databricks result {MERGE} policy 0000 target main")
        with (patch.dict(os.environ, PLAN_RESULT="failure", MATRIX=outputs["matrix"],
                         SELECTION_ATTEMPT=outputs["selection-attempt"]),
              self.assertRaisesRegex(ValueError, "Databricks selection did not pass")):
            self.invoke("--receipt")

    def test_cluster_impact_is_independent_of_cpu_helper_tests(self):
        impact = runpy.run_path(str(source.HERE / "select-impact.py"))["cluster_impact"]
        cases = [
            ([], False),
            ([".github/workflows/gpu-ci/job_receipts.py", "README.md"], False),
            ([".github/actions/spark-archive-cache/archive.py"], False),
            ([".github/workflows/databricks-cleanup.yml"], True),
            ([".github/workflows/databricks-controller-check.yml"], False),
            ([".github/workflows/databricks-controller-check.yml", "jenkins/databricks/build.sh"], True),
            (["scala2.13/delta-lake/pom.xml"], True),
            (["sql-plugin/src/main/spark400db173/Compat.scala"], True),
            (["sql-plugin/src/main/spark400/Compat.scala"], False),
            (["skills/databricks/setup.sh", "skills/docs.md"], False),
            (["skills/databricks/setup.sh", "README.md"], False),
            (["jenkins/databricks/README.md", "docs/img/databricks.png", "delta-lake/usage.rst"], False),
            (["guide/databricks.PNG", "screenshots/delta-lake/overview.webp"], False),
            (["SKILLS/databricks/entry.sh"], True),
            (["jenkins/databricks/README.md", "scala2.13/delta-lake/pom.xml"], True),
        ]
        for paths, expected in cases:
            with self.subTest(paths=paths):
                self.assertEqual(impact([os.fsencode(path) for path in paths]), expected)

    def test_combined_lane_selection_from_the_same_changes(self):
        root = source.HERE.parents[2]
        db_select = runpy.run_path(str(source.HERE / "select-impact.py"))["select"]
        catalog = json.loads((root / ".github/gpu-ci-suites.json").read_text())["suites"]
        scala = "tests/src/test/scala/com/nvidia/spark/rapids/ExampleSuite.scala"
        python = "integration_tests/src/main/python/example_test.py"
        db = "jenkins/databricks/test.sh"
        suite, case = ["com.nvidia.spark.rapids.ExampleSuite"], ["example_test.py::test_example"]
        ut_full = {r["group"]: None for r in catalog["unit"]["groups"]}
        it_full = {r["group"]: None for r in catalog["integration"]["groups"]}
        ut_target = dict.fromkeys(ut_full, suite)
        it_target = {r["group"]: case for r in catalog["integration"]["groups"] if r["shard"] == 1}
        unavailable = subprocess.CalledProcessError(128, ["git", "diff"])
        versions = json.dumps({"17.3": "4.0.0", "18.3": "4.1.0"})
        combinations = [
            ([scala], ut_target, {}, False),
            ([python], {}, it_target, False),
            ([scala, db], ut_target, {}, True),
            ([python, db], {}, it_target, True),
            ([scala, python], ut_target, it_target, False),
            ([scala, python, db], ut_target, it_target, True),
            ([".github/workflows/gpu-ci/check-reports.py", python, db], ut_full, it_target, True),
            ([scala, ".github/workflows/gpu-ci/it.sh"], ut_target, it_full, False),
            ([db], {}, {}, True),
            (["pom.xml", scala, python], ut_full, it_full, False),
            (None, ut_full, it_full, True),  # Neither selector can read the diff.
        ]

        def base_json(repo, ref, path):
            self.assertEqual(ref, BASE)
            return json.loads((repo / path).read_text())

        for paths, ut, it, needs_db in combinations:
            with self.subTest(paths=paths):
                diff = unavailable if paths is None else b"\0".join(os.fsencode(p) for p in paths)
                with patch.object(subprocess, "check_output", side_effect=[f"{MERGE} {BASE} {HEAD}".encode(), diff]):
                    db_plan = db_select(root, BASE, HEAD, MERGE, self.pr["title"])
                self.assertEqual(db_plan["run"], needs_db)

                modes = {p: "100755" if p.endswith(".sh") else "100644" for p in paths or []}
                raw = b"".join(f":{mode} {mode} aabbcc ddeeff M\0{p}\0".encode() for p, mode in modes.items())
                with (
                    patch.object(subprocess, "check_output", side_effect=[unavailable if paths is None else raw]),
                    patch.object(select_impact, "base_json", side_effect=base_json),
                    patch.object(select_impact, "affected_suites", return_value=suite),
                    patch.object(select_impact, "affected_cases", return_value={1: case}),
                ):
                    standalone = gpu_matrix(root, ["unit", "integration"], BASE, MERGE)["include"]
                self.output.unlink(missing_ok=True)
                with (
                    patch.object(source, "standalone_rows", side_effect=AssertionError("DB must not dispatch UT/IT")),
                    patch.object(subprocess, "check_output", side_effect=[json.dumps(db_plan), versions]),
                ):
                    self.invoke("--candidate", str(root))
                outputs = dict(line.split("=", 1) for line in self.output.read_text().splitlines())
                rows = json.loads(outputs["matrix"])["include"]
                self.assertEqual({r["group"]: r.get("targets") for r in standalone}, ut | it)
                self.assertEqual(rows, self.db if needs_db else [])

    def test_missing_invalid_or_disagreeing_base_rules_keep_full_standalone(self):
        root = source.HERE.parents[2]
        kinds = ["unit", "integration"]
        full = gpu_matrix(root, kinds)
        db_path = "jenkins/databricks/test.sh"
        current_rules = json.loads((root / select_impact.RULES_PATH).read_text())
        for base_rules in (FileNotFoundError("no impact policy"), {"file_owners": {}}, current_rules):
            def base_json(repo, ref, path):
                self.assertEqual(ref, BASE)  # Never use the candidate's policy to drop its own lanes.
                if path == select_impact.DB_RULES_PATH:
                    return {"cluster": {"exclusive_files": []}}
                self.assertEqual(path, select_impact.RULES_PATH)
                if isinstance(base_rules, Exception):
                    raise base_rules
                return base_rules

            with (
                self.subTest(base_rules=base_rules),
                patch.object(select_impact, "modified_files", return_value={db_path: "100755"}),
                patch.object(select_impact, "base_json", side_effect=base_json),
            ):
                self.assertEqual(gpu_matrix(root, kinds, BASE, MERGE), full)

    def test_db_selection_preserves_reduced_policy_and_checks_selected_cells(self):
        self.pr["title"] = "[Databricks] [REDUCED-IT]"
        impact = b'{"run":true,"reduced_it":true}'
        versions = b'{"17.3":"4.0.0","18.3":"4.1.0"}'
        with (patch.dict(os.environ, EXPECTED_POLICY="0110", DB_MODE="CI_PART1"),
              patch.object(source.subprocess, "check_output", side_effect=[impact, versions] * 3)):
            self.invoke("--candidate", ".")
            outputs = dict(line.split("=", 1) for line in self.output.read_text().splitlines())
            self.assertEqual(json.loads(outputs["matrix"])["include"], self.db)
            self.assertEqual(json.loads(outputs["profile_keys"]),
                             {p: f"DATABRICKS_{p.upper()}_TOKEN" for p in ("aws2", "aws", "azure3")})
            self.assertEqual((outputs["policy"], outputs["selection_attempt"]), ("0110", "1"))
            with patch.dict(os.environ, DB_RUNTIME="17.3"):
                self.invoke("--cell", "--candidate", ".")
            with patch.dict(os.environ, DB_RUNTIME="99.1"), self.assertRaisesRegex(ValueError, "not selected"):
                self.invoke("--cell", "--candidate", ".")
        self.posts.assert_not_called()

    def test_protected_databricks_jobs_use_github_hosted_runners(self):
        jobs = (("databricks-ci-cell.yml", "cell"), ("databricks-cleanup.yml", "reconcile"))
        for filename, job in jobs:
            with self.subTest(job=job):
                workflow = (source.HERE.parent / filename).read_text()
                settings = workflow.split(f"\n  {job}:\n", 1)[1].split("\n    steps:", 1)[0]
                self.assertIn("    runs-on: ubuntu-latest", settings.splitlines())
                self.assertIn("    environment: databricks-ci", settings.splitlines())
                self.assertNotIn("vars.DATABRICKS_CI_ENABLED", settings)

    def test_only_first_native_start_can_schedule_db(self):
        with patch.dict(os.environ, GITHUB_EVENT_NAME="push"), self.assertRaisesRegex(ValueError, "original native"):
            self.invoke()
        for action, attempt in (("in_progress", 1), ("completed", 1), ("requested", 2), ("in_progress", 2)):
            self.event.write_text(json.dumps({"action": action, "workflow_run": dict(self.run, run_attempt=attempt)}))
            with self.assertRaisesRegex(ValueError, "original native"):
                self.invoke()
        source.api.assert_not_called()

    def test_db_plans_runs_and_confirms_cells_after_native_failure_or_rerun(self):
        for attempt, status, conclusion in ((1, "queued", None), (1, "completed", "failure"), (2, "queued", None),
                                            (2, "completed", "cancelled")):
            with (self.subTest(attempt=attempt, status=status),
                  patch.dict(self.run, run_attempt=attempt, status=status, conclusion=conclusion),
                  patch.object(source, "db_rows", return_value=self.db),
                  patch.dict(os.environ, DB_RUNTIME="17.3", DB_MODE="CI_PART1",
                             MATRIX=self.matrix, LANE_RESULT="success")):
                source.api.reset_mock()
                self.invoke()
                self.invoke("--candidate", ".")
                self.invoke("--candidate", ".", "--cell")
                self.invoke("--receipt")
                self.assertIn("actions/runs/99/attempts/1/jobs?per_page=100",
                              [call.args[0] for call in source.api.call_args_list])
        self.posts.assert_not_called()

    def test_changed_title_cannot_reuse_previous_green(self):
        for title in ("[Databricks]", "[REDUCED-IT]", "[serial ut]", "[skip ci]"):
            with self.subTest(title=title), patch.dict(self.pr, {"title": title}):
                with self.assertRaises(ValueError):
                    self.invoke("--receipt")
                self.posts.assert_not_called()

    def test_selected_requires_success_and_skip_requires_no_cells(self):
        for selected, result, ok in ((self.matrix, "success", True), (self.matrix, "skipped", False),
                                     ('{"include":[]}', "success", False), ("", "skipped", False)):
            with self.subTest(selected=selected, result=result), patch.dict(os.environ,
                    {"MATRIX": selected, "LANE_RESULT": result}):
                self.posts.reset_mock()
                if ok:
                    self.invoke("--receipt")
                else:
                    with self.assertRaises(ValueError):
                        self.invoke("--receipt")
                self.posts.assert_not_called()

    def test_failed_or_cancelled_work_never_reports_success(self):
        for field, result in (("plan", "failure"),
                              ("plan", "cancelled"), ("db", "failure"), ("db", "cancelled")):
            with self.subTest(field=field, result=result):
                self.posts.reset_mock()
                with patch.dict(
                        os.environ, {"PLAN_RESULT": result} if field == "plan" else
                        {"LANE_RESULT": result} if field == "db" else {}):
                    with self.assertRaises((ValueError, SystemExit)):
                        self.invoke("--receipt")
                self.posts.assert_not_called()

    def test_failed_only_replay_keeps_verified_siblings_from_same_controller(self):
        with patch.dict(os.environ, GITHUB_RUN_ATTEMPT="2", MATRIX=self.matrix, LANE_RESULT="success"):
            rerun = rerun_job(self.cells[-1])
            self.cells[-1]["conclusion"] = "failure"
            self.db_history[2] = {"total_count": 1, "jobs": [rerun]}
            self.invoke("--receipt")
            self.posts.assert_not_called()
            self.posts.reset_mock()
            new_plan = rerun_job(dict(name="select", run_id=99, status="completed", conclusion="success"))
            self.db_history[2] = {"total_count": 2, "jobs": [rerun, new_plan]}
            with self.assertRaisesRegex(ValueError, "Missing passing jobs"):
                self.invoke("--receipt")
            self.posts.assert_not_called()

    def test_cleanup_warning_does_not_change_verified_workload_result(self):
        build, cleanup = self.cells[-1]["steps"]
        with patch.dict(os.environ, MATRIX=self.matrix, LANE_RESULT="success"):
            for teardown in ("failure", "skipped"):
                with self.subTest(teardown=teardown), patch.dict(cleanup, conclusion=teardown):
                    self.invoke("--receipt")
            for missing in ("failure", "skipped"):
                with self.subTest(workload=missing), patch.dict(build, conclusion=missing), self.assertRaises(ValueError):
                    self.invoke("--receipt")

    def test_bad_current_cell_cannot_fall_back_to_its_older_success(self):
        cell = rerun_job(self.cells[-1])
        cases = ([dict(cell, conclusion="cancelled")], [dict(cell, conclusion="skipped")],
                 [dict(cell, status="queued", conclusion=None)], [cell, cell],
                 [dict(cell, steps=[dict(step, conclusion="skipped") for step in cell["steps"]])],
                 [dict(cell, steps=cell["steps"][1:])], [dict(cell, steps=cell["steps"] * 2)],
                 [dict(cell, run_id=88)], [dict(cell, run_attempt=1)], [dict(cell, name="Lane db-99-part1 / Databricks / Cell")])
        for rows in cases:
            with self.subTest(rows=rows), patch.dict(os.environ, GITHUB_RUN_ATTEMPT="2", MATRIX=self.matrix,
                                                     LANE_RESULT="success"):
                self.posts.reset_mock()
                self.db_history[2] = {"total_count": len(rows), "jobs": rows}
                with self.assertRaises(ValueError):
                    self.invoke("--receipt")
                self.posts.assert_not_called()

    def test_missing_unseen_truncated_job_history_or_api_failure_sets_failure(self):
        for page in ({"total_count": 4, "jobs": self.cells[:-1]},
                     {"total_count": 3, "jobs": self.cells[:-1]}, {"jobs": []}, None):
            with self.subTest(page=page), patch.dict(os.environ, MATRIX=self.matrix, LANE_RESULT="success"):
                self.posts.reset_mock()
                self.db_history = {1: page} if page is not None else {}
                with self.assertRaises((ValueError, KeyError)):
                    self.invoke("--receipt")
                self.posts.assert_not_called()

    def test_result_only_rerun_requires_four_actual_previous_successes(self):
        self.db_history[2] = {"total_count": 1, "jobs": [{"name": "result", "run_id": 99, "run_attempt": 2}]}
        with patch.dict(os.environ, GITHUB_RUN_ATTEMPT="2", MATRIX=self.matrix, LANE_RESULT="success"):
            self.invoke("--receipt")
            self.posts.assert_not_called()
            for conclusion in ("failure", "cancelled", "skipped"):
                self.posts.reset_mock()
                with patch.dict(self.cells[-1], conclusion=conclusion), self.assertRaisesRegex(ValueError, "attempt 1"):
                    self.invoke("--receipt")
                self.posts.assert_not_called()
            self.posts.reset_mock()
            with patch("job_receipts.time") as clock, self.assertRaisesRegex(ValueError, "Timed out"):
                clock.monotonic.side_effect = [0, 1, 91]
                self.invoke("--receipt")
            self.posts.assert_not_called()

    def test_pending_and_stale_parents_share_readiness_budget(self):
        pending = dict(self.pr, mergeable=None, merge_commit_sha=None)
        stale = dict(self.pr, merge_commit_sha=OTHER)
        for snapshots, waits in (([self.pr], []), ([stale, self.pr], [2]), ([pending, stale, self.pr], [2, 5])):
            pr_reads = iter(snapshots)

            def read(path, *, timeout):
                if path == "pulls/12":
                    return next(pr_reads)
                if path == f"git/commits/{OTHER}":
                    return {"sha": OTHER, "parents": [{"sha": OTHER}, {"sha": HEAD}]}
                return self.api(path)

            with (self.subTest(waits=waits), patch.dict(os.environ, EXPECTED_MERGE=""),
                  patch.object(source.time, "sleep") as sleep, patch.object(source, "api", side_effect=read) as get):
                _, revisions = source.verify(self.run, "12")
                self.assertEqual(revisions["merge"], MERGE)
                self.assertEqual([c.args[0] for c in sleep.call_args_list], waits)
                self.assertEqual([c.args[0] for c in get.call_args_list].count("pulls/12"), len(snapshots))
                self.assertEqual([c.args[0] for c in get.call_args_list].count("git/ref/heads/pull-request/12"), len(waits))
                self.assertEqual(sum(c.args[0].startswith("git/commits/") for c in get.call_args_list),
                                 sum(p["mergeable"] is True for p in snapshots))
                if not waits:
                    self.assertEqual(get.call_count, 2)  # Matching PR base needs no target-ref GET.
                budgets = [c.kwargs["timeout"] for c in get.call_args_list]
                self.assertTrue(45 >= max(budgets) >= min(budgets) > 0)
                self.assertEqual(budgets, sorted(budgets, reverse=True))
                self.posts.assert_not_called()

        with (patch.object(source.time, "monotonic", side_effect=[0, 0, 44]),
              patch.object(source, "api", return_value=pending) as get, patch.object(source.time, "sleep") as sleep,
              self.assertRaisesRegex(ValueError, "Timed out")):
            source.verify(self.run, "12")
        get.assert_called_once()
        sleep.assert_not_called()

        self.parents = [{"sha": OTHER}, {"sha": HEAD}]
        with (patch.dict(os.environ, EXPECTED_BASE="", EXPECTED_MERGE=""), patch.object(source.time, "sleep") as sleep,
              patch.object(source, "api", side_effect=self.api) as get,
              self.assertRaisesRegex(ValueError, "3 readiness checks.*unexpected parents")):
            source.verify(self.run, "12")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 5])
        self.assertLessEqual(get.call_count, 11)  # Three PR/commit/ref observations and two copy rechecks.

    def test_readiness_retry_does_not_follow_changed_identity(self):
        pending = dict(self.pr, mergeable=None, merge_commit_sha=None)
        for changes in ({"base": dict(self.pr["base"], sha=OTHER)},
                        {"base": dict(self.pr["base"], ref=self.first_release_branch)},
                        {"head": dict(self.pr["head"], ref="another")}, {"head": dict(self.pr["head"], sha=OTHER)},
                        {"head": dict(self.pr["head"], repo={"full_name": "another/fork"})}, {"title": "[skip ci]"}):
            snapshots = iter((pending, dict(self.pr, **changes)))

            def read(path, *, timeout):
                return next(snapshots) if path == "pulls/12" else self.api(path)

            with (self.subTest(changes=changes), patch.dict(os.environ, EXPECTED_BASE="", EXPECTED_POLICY=""),
                  patch.object(source, "api", side_effect=read) as get, self.assertRaises(ValueError)):
                source.verify(self.run, "12")
            self.assertEqual(get.call_count, 3)  # PR, copied ref, changed PR; never fetch its commit.
        for changed in (dict(self.pr, mergeable=False), dict(self.pr, merge_commit_sha=OTHER)):
            with patch.object(source, "api", return_value=changed) as get, self.assertRaises(ValueError):
                source.verify(self.run, "12")
            get.assert_called_once()
        self.posts.assert_not_called()

    def test_wrong_merge_lineage_cannot_publish(self):
        for parents in ([HEAD, BASE], [BASE, OTHER], [OTHER, HEAD], [BASE, HEAD, OTHER]):
            with self.subTest(parents=parents):
                self.parents = [{"sha": sha} for sha in parents]
                with patch.object(source.time, "sleep") as sleep, self.assertRaisesRegex(ValueError, "parents"):
                    self.invoke("--receipt")
                sleep.assert_not_called()
                self.posts.assert_not_called()

    def test_base_advanced_after_plan_with_same_head(self):
        self.pr["base"]["sha"] = OTHER
        self.pr["merge_commit_sha"] = "e" * 40
        self.target_ref["object"]["sha"] = OTHER
        def read(path, *, timeout=45):
            if path == f"git/commits/{MERGE}":
                return {"sha": MERGE, "parents": [{"sha": BASE}, {"sha": HEAD}]}
            self.assertNotEqual(path, f"git/commits/{self.pr['merge_commit_sha']}")
            return self.api(path)
        with patch.object(source, "api", side_effect=read), patch.object(source, "db_rows", return_value=self.db) as rows:
            with patch.dict(os.environ, DB_RUNTIME="17.3", DB_MODE="CI_PART1"):
                self.invoke("--candidate", ".", "--cell")
            self.assertEqual(rows.call_args.args[1]["merge"], MERGE)
            self.invoke("--receipt")
        self.posts.assert_not_called()

    def test_stale_pr_base_accepts_only_verified_target_parent(self):
        self.parents[0]["sha"] = OTHER
        for target, pinned_base, pinned_merge in (("main", "", ""), (self.first_release_branch, OTHER, MERGE)):
            with (self.subTest(target=target), patch.dict(self.pr["base"], ref=target),
                  patch.dict(os.environ, EXPECTED_BASE=pinned_base, EXPECTED_MERGE=pinned_merge, EXPECTED_TARGET=target)):
                self.target_ref = {"ref": f"refs/heads/{target}", "object": {"type": "commit", "sha": OTHER}}
                source.api.reset_mock()
                # Model eight seconds spent on each completed GET, including the commit lookup.
                with patch.object(source.time, "monotonic", side_effect=lambda: 8 * source.api.call_count):
                    _, revisions = source.verify(self.run, "12")
                self.assertEqual((revisions["base"], revisions["head"], revisions["merge"]), (OTHER, HEAD, MERGE))
                calls = source.api.call_args_list
                self.assertEqual([c.args[0] for c in calls],
                                 ["pulls/12", f"git/commits/{MERGE}", f"git/ref/heads/{target}"])
                self.assertEqual([c.kwargs["timeout"] for c in calls], [45, 37, 29])
                source.time.sleep.assert_not_called()
        self.posts.assert_not_called()

    def test_unproven_parent_or_changed_pin_cannot_replace_pr_base(self):
        cases = (
            ("wrong ref", OTHER, HEAD, "refs/heads/topic", "commit", OTHER, ""),
            ("tag object", OTHER, HEAD, "refs/heads/main", "tag", OTHER, ""),
            ("target moved", OTHER, HEAD, "refs/heads/main", "commit", BASE, ""),
            ("wrong head", OTHER, BASE, "refs/heads/main", "commit", OTHER, ""),
            ("malformed sha", "short", HEAD, "refs/heads/main", "commit", "short", ""),
            ("old pin", OTHER, HEAD, "refs/heads/main", "commit", OTHER, BASE),
        )
        for label, first, second, ref, kind, sha, pinned in cases:
            with self.subTest(label=label), patch.dict(os.environ, EXPECTED_BASE=pinned):
                self.parents = [{"sha": first}, {"sha": second}]
                self.target_ref = {"ref": ref, "object": {"type": kind, "sha": sha}}
                source.api.reset_mock()
                with self.assertRaises(ValueError):
                    source.verify(self.run, "12")
                self.assertLessEqual(source.api.call_count, 3)  # The pinned merge's parents cannot change.
                source.time.sleep.assert_not_called()
                self.posts.assert_not_called()

    def test_wrong_actor_repository_or_attempt_cannot_publish(self):
        for change in ({"actor": {"login": "someone"}}, {"head_repository": {"full_name": "fork/repo"}},
                       {"run_attempt": 0}, {"workflow_id": 8}, {"event": "workflow_dispatch"}):
            with self.subTest(change=change), patch.dict(self.run, change):
                with self.assertRaisesRegex(ValueError, "copy-pr-bot"):
                    self.invoke("--receipt")
                self.posts.assert_not_called()

    def test_approval_superseded_or_copy_moved(self):
        for self.latest, self.copy in ((90, HEAD), (88, OTHER)):
            with (patch.dict(self.run, run_attempt=2, status="completed", conclusion="failure"),
                  self.assertRaises(ValueError)):
                self.invoke("--receipt")
            self.posts.assert_not_called()

    def test_skip_or_unsupported_branch_does_not_call_selectors(self):
        for branch, title, policy in (("main", "[skip ci]", "1000"),
                                      (self.previous_release_branch, "[databricks]", "0100")):
            with self.subTest(branch=branch), patch.dict(self.pr["base"], ref=branch), patch.dict(self.pr, title=title):
                with patch.dict(os.environ, EXPECTED_POLICY=policy, EXPECTED_TARGET=branch), patch.object(source.subprocess, "check_output") as cmd:
                    self.invoke("--candidate", ".")
                    cmd.assert_not_called()
                    self.assertIn('matrix={"include":[]}', self.output.read_text().splitlines())

    def test_release_eligibility_uses_configured_floor(self):
        for branch, eligible in ((self.previous_release_branch, False), (self.first_release_branch, True),
                                 (self.next_release_branch, True), ("main", True), ("topic", False),
                                 ("release/99.00", False), ("release/99.13", False)):
            with (self.subTest(branch=branch), patch.dict(self.pr["base"], ref=branch),
                  patch.dict(os.environ, EXPECTED_TARGET=branch)):
                self.output.unlink(missing_ok=True)
                self.invoke()
                self.assertIn(f"eligible={str(eligible).lower()}", self.output.read_text().splitlines())

    def test_invalid_rollout_policy_cannot_select_or_skip_work(self):
        for contents in ("{", "[]", "{}", '{"minimum_release": 1}', '{"minimum_release": "90.13"}'):
            with self.subTest(contents=contents):
                self.gpu_policy.write_text(contents)
                with self.assertRaises(ValueError):
                    self.invoke()
                self.assertFalse(self.output.exists())
        self.gpu_policy.unlink()
        with self.assertRaises(FileNotFoundError):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_db_lane_limit_keeps_receipts_on_one_page(self):
        rows = [{"group": str(i)} for i in range(source.MAX_LANES + 1)]
        with patch.object(source, "db_rows", return_value=rows), self.assertRaisesRegex(ValueError, "at most"):
            self.invoke("--candidate", ".")
        self.assertFalse(self.output.exists())
