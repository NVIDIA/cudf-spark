# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the trusted status controller using independent GitHub API snapshots."""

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

import join
import source

with patch.object(sys, "path", [str(source.HERE.parent / "gpu-ci"), *sys.path]):
    from groups import gpu_matrix
    import select_impact


BASE, HEAD, MERGE, OTHER = (c * 40 for c in "abcd")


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

    def test_retry_budget_does_not_apply_to_status_writes(self):
        failure = subprocess.CalledProcessError(1, "gh", stderr=b"unexpected EOF")
        with (patch.object(source.time, "sleep") as sleep,
              patch.object(subprocess, "check_output", side_effect=failure) as get,
              self.assertRaisesRegex(ValueError, "EOF, attempt 3/3")):
            source.api("pulls/8")
        self.assertEqual(get.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])
        with patch.object(subprocess, "run", side_effect=failure) as post, self.assertRaises(subprocess.CalledProcessError):
            source.post_status(MERGE, "pending", "GPU CI is running", run_id=99)
        post.assert_called_once()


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


class JoinedGateTest(unittest.TestCase):
    def setUp(self):
        self.rev = dict(base=BASE, head=HEAD, merge=MERGE, policy="0000", target="main", native=88)
        self.native = dict(id=88, run_attempt=1, head_sha=HEAD, run_started_at="2026-12-02T01:00:00Z",
                           status="completed", conclusion="success", path=join.NATIVE, event="push", workflow_id=7,
                           head_branch="pull-request/12", actor={"login": "copy-pr-bot[bot]"},
                           repository={"full_name": source.REPO}, head_repository={"full_name": source.REPO})
        self.db = dict(self.native, id=99, path=join.DB, workflow_id=10, display_title="Databricks for GPU 88",
                       event="workflow_run", head_branch="main", head_repository={"full_name": source.REPO},
                       repository={"full_name": source.REPO})
        def row(run, name, *steps):
            passed = {"status": "completed", "conclusion": "success"}
            return dict(run_id=run, run_attempt=1, name=name, steps=[dict(name=s, **passed) for s in steps], **passed)
        self.queued = row(88, "Lane ut-1 / Standalone", "Run the shim group")
        self.direct = row(88, "Lane it-1 / Direct / worker", "Run GPU tests for it-1", "Upload group JUnit results")
        self.rows = {88: [row(88, "select"), self.queued, self.direct,
                          row(88, f"Standalone GPU result {MERGE} policy 0000 target main")],
                     99: [row(99, f"Databricks result {MERGE} policy 0000 target main", "Confirm Databricks receipts")]}
        self.groups = ["ut-1", "it-1"]
        self.first = self.native.copy()
        self.extra = {}
        get = patch.object(join, "api", side_effect=self.get)
        self.getter = get.start()
        self.addCleanup(get.stop)

    def get(self, path, *, timeout=45):
        if path.startswith("actions/workflows/10/runs?"):
            self.assertIn("branch=main&event=workflow_run&created=", path)
            return {"total_count": 1, "workflow_runs": [self.db]}
        for run, rows in self.rows.items():
            if path == f"actions/runs/{run}/attempts/1/jobs?per_page=100":
                return {"total_count": len(rows), "jobs": rows}
        return ({"actions/runs/99": self.db, "actions/workflows/databricks-ci.yml": {"id": 10},
                 "actions/runs/88/attempts/1": self.first} | self.extra)[path]

    def decision(self):
        return join.decision(self.native, self.db, self.rev, self.groups)[0]

    def test_independent_finish_orders_failure_and_cancellation(self):
        self.assertEqual(self.decision(), "success")
        for run in (self.native, self.db):
            with patch.dict(run, status="in_progress", conclusion=None):
                self.assertEqual(self.decision(), "pending")
            for outcome in ("cancelled", "failure", "timed_out", "skipped", None):
                with patch.dict(run, conclusion=outcome):
                    self.assertEqual(self.decision(), "failure")
            with patch.dict(run, status="in_progress", conclusion="success"), self.assertRaises(ValueError):
                self.decision()
        self.assertEqual(join.decision(self.native, None, self.rev, [])[0], "pending")

    def test_stale_revision_skipped_and_spoofed_job_evidence(self):
        for row, changes in ((self.rows[99][0], {"name": f"Databricks result {OTHER} policy 0000 target main"}),
                             (self.rows[88][-1], {"conclusion": "skipped"}), (self.rows[99][0], {"steps": []}),
                             (self.queued, {"run_id": 89}), (self.direct, {"steps": self.direct["steps"][:1]}),
                             (self.direct, {"conclusion": "skipped"})):
            with self.subTest(changes=changes), patch.dict(row, changes), self.assertRaises(ValueError):
                self.decision()
        self.rows[88].append(dict(self.queued, name="Lane it-1 / Standalone"))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.decision()

    def test_same_merge_retarget_needs_both_new_receipts_even_for_empty_plan(self):
        self.groups = []
        self.rows[88] = [self.rows[88][0], self.rows[88][-1]]
        self.rev["target"] = "release/27.02"
        for run_id, label in ((88, "Standalone GPU"), (99, "Databricks")):
            with self.assertRaisesRegex(ValueError, f"Missing passing revision receipt: {label}"):
                self.decision()
            self.rows[run_id][-1]["name"] = f"{label} result {MERGE} policy 0000 target release/27.02"
        self.assertEqual(self.decision(), "success")

    def test_attempt_two_reuses_only_successful_work_from_same_selection(self):
        self.native["run_attempt"] = 2
        self.assertEqual(join.db_run(self.native)["id"], 99)
        jobs = [rerun_job(self.rows[88][-1]), rerun_job(self.queued)]
        self.extra["actions/runs/88/attempts/2"] = dict(self.native, run_started_at="2026-12-02T02:00:00Z")
        self.extra["actions/runs/88/attempts/2/jobs?per_page=100"] = {"jobs": jobs, "total_count": 2}
        self.assertEqual(self.decision(), "success")  # The direct native sibling and DB cells did not rerun.
        for bad in ("cancelled", "skipped", "failure"):
            with patch.dict(jobs[1], conclusion=bad), self.assertRaises(ValueError):
                self.decision()
        jobs[1] = rerun_job(self.rows[88][0])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.decision()

    def test_projected_select_and_lane_are_not_executions_or_a_fresh_result(self):
        self.native["run_attempt"] = 2
        prior = {"run_attempt": 2, "started_at": "2026-12-02T01:01:00Z", "completed_at": "2026-12-02T01:50:00Z",
                 "steps": []}
        fresh = rerun_job(self.rows[88][-1])
        rows = [dict(self.rows[88][0], **prior), dict(self.direct, **prior), rerun_job(self.queued), fresh]
        self.extra["actions/runs/88/attempts/2"] = dict(self.native, run_started_at="2026-12-02T02:00:00Z")
        self.extra["actions/runs/88/attempts/2/jobs?per_page=100"] = {"jobs": rows, "total_count": len(rows)}
        self.assertEqual(self.decision(), "success")
        with patch.dict(fresh, prior), self.assertRaisesRegex(ValueError, "revision receipt"):
            self.decision()
        with patch.dict(rows[1], conclusion="cancelled"), self.assertRaisesRegex(ValueError, "did not pass"):
            self.decision()

    def test_only_trusted_controller_can_bind_native_run(self):
        self.assertEqual(join.db_run(self.native)["id"], 99)
        for changes in ({"workflow_id": 9}, {"head_branch": "pull-request/12"}, {"event": "push"},
                        {"repository": {"full_name": "example/fork"}}, {"path": join.NATIVE}):
            with patch.dict(self.db, changes), self.assertRaises(ValueError):
                join.db_run(self.native)
        with patch.dict(self.db, display_title="Databricks already scheduled"):
            self.assertIsNone(join.db_run(self.native))
        with self.assertRaisesRegex(ValueError, "More than one"):
            join.db_run(self.native, notified_id=101)

    def test_join_posts_only_on_the_merge_named_by_the_trusted_db_result(self):
        newer = "e" * 40
        self.extra[f"git/commits/{MERGE}"] = {"sha": MERGE, "parents": [{"sha": BASE}, {"sha": HEAD}]}
        self.extra[f"git/commits/{newer}"] = {"sha": newer, "parents": [{"sha": OTHER}, {"sha": HEAD}]}
        self.extra["pulls/12"] = {"number": 12, "state": "open", "mergeable": True, "merge_commit_sha": newer,
                                 "head": {"sha": HEAD, "ref": "topic", "repo": {"full_name": "contributor/fork"}},
                                 "base": {"sha": OTHER, "ref": "main", "repo": {"full_name": source.REPO}}, "title": "PR"}
        with (patch.object(join, "event_run", return_value=self.native), patch.object(source, "api", side_effect=self.get),
              patch.object(join, "request", return_value=(self.native, "12")),
              patch.dict(os.environ, REVISION=json.dumps(self.rev), PLAN="success", GROUPS_JSON=json.dumps(self.groups),
                         GITHUB_RUN_ID="111"), patch.object(join, "post_status") as post):
            join.main("gate")
            post.assert_called_once_with(MERGE, "success", "All selected standalone and Databricks tests passed", 88)
            post.reset_mock()
            with (patch.dict(self.rows[88][-1], name=f"Standalone GPU result {newer} policy 0000 target main"),
                  self.assertRaisesRegex(ValueError, "same tested revision")):
                join.main("gate")
            with (patch.dict(self.native, status="in_progress", conclusion=None),
                  patch.dict(self.db, conclusion="failure"),
                  patch.dict(self.rows[88][-1], name=f"Standalone GPU result {newer} policy 0000 target main"),
                  patch.object(join, "cancel_sibling") as cancel, self.assertRaisesRegex(ValueError, "same tested revision")):
                join.main("gate")
            cancel.assert_not_called()
            post.assert_not_called()
            with patch.dict(self.extra["pulls/12"]["base"], ref="release/27.02"), self.assertRaisesRegex(ValueError, "target"):
                join.main("gate")
            with patch.dict(self.extra["pulls/12"], title="[skip ci]"), self.assertRaisesRegex(ValueError, "policy"):
                join.main("gate")
            with patch.dict(self.extra[f"git/commits/{MERGE}"], parents=[{"sha": HEAD}, {"sha": BASE}]), self.assertRaisesRegex(ValueError, "merge"):
                join.main("gate")
            self.rows[99].append(dict(self.rows[99][0]))
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                join.main("gate")
            self.rows[99].clear()
            self.rows[99].append(dict(self.queued, run_id=99))  # No trusted DB marker. A copied marker is not sufficient.
            with self.assertRaisesRegex(ValueError, "no verified revision marker"):
                join.main("gate")
            post.assert_not_called()
            with (patch.dict(self.db, status="in_progress", conclusion=None),
                  patch.dict(os.environ, REVISION=json.dumps(dict(self.rev, base=OTHER, merge=newer)))):
                join.main("gate")
                post.assert_called_once_with(newer, "pending", "Waiting for standalone and Databricks results", 88)
                with patch.dict(self.native, conclusion="failure"), self.assertRaisesRegex(ValueError, "same tested revision"):
                    join.main("gate")
                post.assert_called_once()
                post.reset_mock()
                with (patch.dict(self.native, conclusion="failure"),
                      patch.dict(self.rows[88][-1], name=f"Standalone GPU result {newer} policy 0000 target main"),
                      patch.object(join, "cancel_sibling")):
                    join.main("gate")
                self.assertEqual(post.call_args.args[:2], (newer, "failure"))

    def test_stale_notification_cannot_post_after_second_identity_read(self):
        original = (self.native, "12", self.rev, self.db)
        changed = (self.native, "12", dict(self.rev, merge=OTHER), self.db)
        with (patch.dict(os.environ, REVISION=json.dumps(self.rev), GROUPS_JSON=json.dumps(self.groups), PLAN="success"),
              patch.object(join, "event_run", return_value={"path": join.NATIVE}),
              patch.object(join, "identity", side_effect=[original, changed]), patch.object(join, "post_status") as post,
              self.assertRaisesRegex(ValueError, "state changed")):
            join.main("gate")
        post.assert_not_called()

    def test_failure_requests_only_normal_cancel_of_opposite_running_attempt(self):
        for failed, target in ((self.native, self.db), (self.db, self.native)):
            with (self.subTest(source=failed["path"]), patch.dict(failed, conclusion="failure"),
                  patch.dict(target, status="in_progress", conclusion=None),
                  patch.dict(self.rows[failed["id"]][-1], conclusion="failure"),
                  patch.dict(os.environ, EVENT_ACTION="completed", GITHUB_RUN_ATTEMPT="1"),
                  patch.object(join, "identity", return_value=(self.native, "12", self.rev, self.db)),
                  patch.object(join.subprocess, "run") as send):
                self.extra["actions/runs/88"] = self.native
                event = dict(failed, updated_at="2026-12-02T02:00:00Z")
                def cancel():
                    join.cancel_sibling(event, self.native, self.db, self.rev, failed["id"])
                cancel()
                send.assert_called_once_with(["gh", "api", "--method", "POST", "--silent",
                    f"repos/{source.REPO}/actions/runs/{target['id']}/cancel"], check=True, timeout=15)
                send.reset_mock()
                with patch.dict(target, run_started_at=event["updated_at"]):
                    cancel()
                with patch.dict(target, run_attempt=2), patch.dict(self.extra, {f"actions/runs/{target['id']}/attempts/2":
                        dict(target, run_started_at="2026-12-02T02:01:00Z")}):
                    cancel()  # The run-level start may refer to the first attempt; the exact retry is newer.
                with patch.dict(target, status="completed", conclusion="success"):
                    cancel()
                with patch.dict(event, run_attempt=2):
                    cancel()
                with patch.dict(os.environ, EVENT_ACTION="in_progress"):
                    cancel()
                with patch.dict(os.environ, GITHUB_RUN_ATTEMPT="2"):
                    cancel()
                with patch.dict(self.rows[failed["id"]][-1], name="result for a different revision"):
                    cancel()
                with patch.dict(self.rev, target="release/27.02"):
                    cancel()
                label = "Standalone GPU" if target is self.native else "Databricks"
                with patch.dict(self.rows[target["id"]][-1], name=f"{label} result {OTHER} policy 0000 target main"):
                    cancel()
                # A failed-only rerun can show active work but no selector executed in that attempt.
                with patch.dict(self.rows, {target["id"]: [dict(self.rows[target["id"]][0], name="Active lane",
                                                                status="in_progress", conclusion=None)]}):
                    cancel()
                send.assert_not_called()
                with patch.dict(target, status="completed", conclusion="cancelled"):
                    self.assertEqual(join.decision(self.native, self.db, self.rev, self.groups)[2], failed["id"])

    def test_cancel_rechecks_actual_target_after_binding_and_never_retries_an_uncertain_post(self):
        self.native["conclusion"] = "failure"
        self.rows[88][-1]["conclusion"] = "failure"
        self.db.update(status="in_progress", conclusion=None)
        event = dict(self.native, updated_at="2026-12-02T02:00:00Z")
        def cancel():
            join.cancel_sibling(event, self.native, self.db, self.rev, 88)
        with (patch.dict(os.environ, EVENT_ACTION="completed", GITHUB_RUN_ATTEMPT="1"),
              patch.object(join, "identity", return_value=(self.native, "12", self.rev, self.db)),
              patch.object(join.subprocess, "run", side_effect=subprocess.TimeoutExpired("gh", 15)) as send):
            for changes in ({"run_attempt": 2}, {"status": "completed", "conclusion": "success"},
                            {"head_branch": "other"}, {"repository": {"full_name": "example/fork"}},
                            {"display_title": "Databricks for GPU 101"}):
                with self.subTest(changes=changes), patch.object(join, "api", side_effect=lambda path, **kw:
                        dict(self.db, **changes) if path == "actions/runs/99" else self.get(path, **kw)):
                    cancel()
            send.assert_not_called()
            with self.assertRaises(subprocess.TimeoutExpired):
                cancel()
            self.assertEqual(send.call_count, 1)

    def test_cancellation_needs_failure_from_current_attempt(self):
        self.native.update(conclusion="failure", run_attempt=2, run_started_at="2026-12-02T02:00:00Z")
        self.db.update(status="in_progress", conclusion=None)
        event = dict(self.native, updated_at="2026-12-02T02:01:00Z")
        marker = dict(rerun_job(self.rows[88][-1]), conclusion="failure")
        self.extra.update({"actions/runs/88/attempts/2/jobs?per_page=100": {"jobs": [marker], "total_count": 1},
                           "actions/runs/88/attempts/2": self.native})
        with (patch.dict(os.environ, EVENT_ACTION="completed", GITHUB_RUN_ATTEMPT="1"),
              patch.object(join, "identity", return_value=(self.native, "12", self.rev, self.db)),
              patch.object(join.subprocess, "run") as send):
            with patch.dict(marker, started_at="2026-12-02T01:01:00Z", completed_at="2026-12-02T01:15:00Z"):
                join.cancel_sibling(event, self.native, self.db, self.rev, 88)
            send.assert_not_called()
            join.cancel_sibling(event, self.native, self.db, self.rev, 88)
            send.assert_called_once()

    def test_join_records_primary_failure_before_uncertain_cancel(self):
        self.native["conclusion"] = self.rows[88][-1]["conclusion"] = "failure"
        self.db.update(status="in_progress", conclusion=None)
        event = dict(self.native, updated_at="2026-12-02T02:00:00Z")
        with (patch.dict(os.environ, EVENT_ACTION="completed", GITHUB_RUN_ATTEMPT="1", GITHUB_RUN_ID="111",
                         PLAN="success", REVISION=json.dumps(self.rev), GROUPS_JSON=json.dumps(self.groups)),
              patch.object(join, "event_run", return_value=event),
              patch.object(join, "identity", return_value=(self.native, "12", self.rev, self.db)),
              patch.object(join, "post_status") as post):
            def uncertain(*args, **kwargs):
                post.assert_called_once_with(MERGE, "failure", "Standalone did not pass; inspect or re-run failed jobs", 88)
                raise subprocess.TimeoutExpired("gh", 15)
            with patch.object(join.subprocess, "run", side_effect=uncertain) as send, self.assertRaises(subprocess.TimeoutExpired):
                join.main("gate")
            send.assert_called_once()

    def test_failed_lane_cancels_running_sibling_before_its_result_job_exists(self):
        newer = "e" * 40
        self.extra[f"git/commits/{MERGE}"] = {"sha": MERGE, "parents": [{"sha": BASE}, {"sha": HEAD}]}
        self.extra["pulls/12"] = {"number": 12, "state": "open", "title": "PR", "merge_commit_sha": newer,
                                 "mergeable": True, "head": {"sha": HEAD, "ref": "topic", "repo": {"full_name": "u/f"}},
                                 "base": {"sha": OTHER, "ref": "main", "repo": {"full_name": source.REPO}}}
        for failed, running in ((self.db, self.native), (self.native, self.db)):
            event = dict(failed, status="completed", conclusion="failure", updated_at="2026-12-02T02:00:00Z")
            self.extra["actions/runs/88"] = self.native
            step = dict(name=f"Selected {MERGE} policy 0000 target main", status="completed", conclusion="success")
            selector = dict(self.rows[running["id"]][0], name="select", steps=[step])
            with (self.subTest(failed=failed["path"]), patch.dict(failed, conclusion="failure"),
                  patch.dict(running, status="in_progress", conclusion=None),
                  patch.dict(self.rows[failed["id"]][-1], conclusion="failure"),
                  patch.dict(self.rows, {running["id"]: [selector]}), patch.object(join, "event_run", return_value=event),
                  patch.object(join, "request", return_value=(self.native, "12")),
                  patch.object(source, "api", side_effect=self.get), patch.object(join, "post_status") as post,
                  patch.object(join.subprocess, "run") as send,
                  patch.dict(os.environ, REVISION=json.dumps(self.rev), PLAN="success", GROUPS_JSON=json.dumps(self.groups),
                             EVENT_ACTION="completed", GITHUB_RUN_ATTEMPT="1", GITHUB_RUN_ID="111")):
                join.main("gate")
                self.assertEqual(post.call_args.args[:2], (MERGE, "failure"))
                self.assertEqual(send.call_args.args[0][-1], f"repos/{source.REPO}/actions/runs/{running['id']}/cancel")
                send.assert_called_once()

    def test_selector_does_not_substitute_for_terminal_or_conflicting_result(self):
        step = dict(name=f"Selected {MERGE} policy 0000 target main", status="completed", conclusion="success")
        select = dict(self.rows[88][0], steps=[step])
        running = dict(self.native, status="in_progress", conclusion=None)
        self.assertEqual(join.revision_names(self.native, [select], "Standalone GPU"), [])
        self.assertEqual(join.revision_names(running, [dict(select, conclusion="failure")], "Standalone GPU"), [])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            join.revision_names(running, [select, dict(self.rows[88][-1], name=f"Standalone GPU result {OTHER}")],
                                "Standalone GPU")


class SourceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.event, self.output = root / "event.json", root / "output"
        self.run = dict(id=88, run_attempt=1, workflow_id=7, path=".github/workflows/gpu-ci.yml",
                        event="push", head_branch="pull-request/12", head_sha=HEAD,
                        actor={"login": "copy-pr-bot[bot]"}, head_repository={"full_name": source.REPO},
                        status="completed", conclusion="success")
        self.event.write_text(json.dumps({"action": "in_progress", "workflow_run": deepcopy(self.run)}))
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
        with (patch.object(source.subprocess, "check_output", return_value=b'{"run":true,"reduced_it":false}'),
              self.assertRaisesRegex(ValueError, "Databricks is required")):
            self.invoke("--candidate", ".")
        self.assertFalse(self.output.exists())

        workflow = (source.HERE.parent / "databricks-ci.yml").read_text()
        select = workflow.split("\n  select:\n", 1)[1].split("\n    steps:\n", 1)[0]
        bindings = re.findall(r"^\s+([\w-]+): \$\{\{ steps\.(\w+)\.outputs\.(\w+) \}\}$", select, re.M)
        steps = {"source": verified, "plan": {}}
        outputs = {name: steps[step].get(key, "") for name, step, key in bindings}
        self.assertEqual(outputs, {"base": BASE, "head": HEAD, "merge": MERGE, "base-branch": "main",
                                   "pull-number": "12", "policy": "0000", "matrix": "", "selection-attempt": ""})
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
                    patch.dict(os.environ, DB_ENABLED="true", DB_RUNNER_GROUP="test-only"),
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

    def test_db_selection_preserves_reduced_policy_and_requires_configured_runner(self):
        self.pr["title"] = "[Databricks] [REDUCED-IT]"
        env = {"EXPECTED_POLICY": "0110", "DB_ENABLED": "true"}
        impact = b'{"run":true,"reduced_it":true}'
        versions = b'{"17.3":"4.0.0","18.3":"4.1.0"}'
        with patch.dict(os.environ, env), patch.object(source.subprocess, "check_output", return_value=impact) as cmd:
            with self.assertRaisesRegex(ValueError, "runner group"):
                self.invoke("--candidate", ".")
            with patch.dict(os.environ, DB_RUNNER_GROUP="test-only"):
                with patch.dict(os.environ, DB_ENABLED="false"), self.assertRaisesRegex(ValueError, "required"):
                    self.invoke("--candidate", ".")
                cmd.side_effect = [impact, versions]
                self.invoke("--candidate", ".")
                outputs = dict(line.split("=", 1) for line in self.output.read_text().splitlines())
                self.assertEqual(json.loads(outputs["matrix"])["include"], self.db)
                self.assertEqual((outputs["policy"], outputs["selection_attempt"]), ("0110", "1"))
                for runtime, valid in (("17.3", True), ("99.1", False)):
                    cmd.side_effect = [impact, versions]
                    with patch.dict(os.environ, DB_RUNTIME=runtime, DB_MODE="CI_PART1"):
                        if valid:
                            self.invoke("--cell", "--candidate", ".")
                        else:
                            with self.assertRaisesRegex(ValueError, "not selected"):
                                self.invoke("--cell", "--candidate", ".")
        self.posts.assert_not_called()

    def test_only_first_native_start_can_schedule_db(self):
        for action, attempt in (("completed", 1), ("in_progress", 2)):
            self.event.write_text(json.dumps({"action": action, "workflow_run": dict(self.run, run_attempt=attempt)}))
            with self.assertRaisesRegex(ValueError, "original native"):
                self.invoke()
        self.event.write_text(json.dumps({"action": "in_progress", "workflow_run": self.run}))
        with patch.dict(self.run, run_attempt=2, status="in_progress", conclusion=None):
            self.invoke()
        with patch.dict(self.run, status="completed", conclusion="cancelled"), self.assertRaises(ValueError):
            self.invoke()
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

    def test_bad_current_cell_cannot_fall_back_to_its_older_success(self):
        cell = rerun_job(self.cells[-1])
        cases = ([dict(cell, conclusion="cancelled")], [dict(cell, conclusion="skipped")],
                 [dict(cell, status="queued", conclusion=None)], [cell, cell],
                 [dict(cell, steps=[dict(step, conclusion="skipped") for step in cell["steps"]])],
                 [dict(cell, steps=cell["steps"][:1])], [dict(cell, steps=cell["steps"] * 2)],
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
        for changes in ({"base": dict(self.pr["base"], sha=OTHER)}, {"base": dict(self.pr["base"], ref="release/27.02")},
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
        for target, pinned_base, pinned_merge in (("main", "", ""), ("release/99.01", OTHER, MERGE)):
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
            with self.assertRaises(ValueError):
                self.invoke("--receipt")
            self.posts.assert_not_called()

    def test_skip_or_unsupported_branch_does_not_call_selectors(self):
        for branch, title, policy in (("main", "[skip ci]", "1000"), ("release/26.12", "[databricks]", "0100")):
            with self.subTest(branch=branch), patch.dict(self.pr["base"], ref=branch), patch.dict(self.pr, title=title):
                with patch.dict(os.environ, EXPECTED_POLICY=policy, EXPECTED_TARGET=branch), patch.object(source.subprocess, "check_output") as cmd:
                    self.invoke("--candidate", ".")
                    cmd.assert_not_called()
                    self.assertIn('matrix={"include":[]}', self.output.read_text().splitlines())

    def test_db_lane_limit_keeps_receipts_on_one_page(self):
        rows = [{"group": str(i)} for i in range(source.MAX_LANES + 1)]
        with patch.object(source, "db_rows", return_value=rows), self.assertRaisesRegex(ValueError, "at most"):
            self.invoke("--candidate", ".")
        self.assertFalse(self.output.exists())
