# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "gpu-ci"), *sys.path]):
    import copied
    import db_result
    import job_receipts
    import standalone

TEST_RELEASE_FLOOR = "90.12"
TEST_RELEASE_BRANCH = f"release/{TEST_RELEASE_FLOOR}"


class DatabricksGateTest(unittest.TestCase):
    def setUp(self):
        self.parent, self.sha, self.merge = 40, "a" * 40, "e" * 40
        self.title = "Databricks for GPU 40"
        self.run = dict(id=50, run_number=7, run_attempt=1, head_sha="c" * 40,
                        repository=dict(full_name=db_result.REPO), head_repository=dict(full_name=db_result.REPO),
                        head_branch="main", path=db_result.WORKFLOW, workflow_id=29, event="workflow_run",
                        actor=dict(login="copy-pr-bot[bot]"), display_title=self.title, status="completed", conclusion="success")
        self.runs = [self.run]
        self.receipt = dict(name=f"Databricks result {self.merge} policy 0110 target main",
                            id=60, run_id=50, run_attempt=1, head_sha=self.run["head_sha"], status="completed",
                            conclusion="success", steps=[dict(name="Confirm Databricks receipts",
                                                             status="completed", conclusion="success")])
        self.jobs = [self.receipt]
        self.requests = []
        self.now = 0
        self.waits = []
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, GITHUB_SHA=self.sha).start()
        patch.object(db_result, "api", side_effect=self.get).start()
        patch.object(db_result.time, "monotonic", side_effect=lambda: self.now).start()
        patch.object(db_result.time, "sleep", side_effect=self.advance).start()

    def advance(self, delay):
        self.now += delay
        self.waits.append(delay)

    def get(self, path, *, timeout):
        self.requests.append(path)
        self.assertTrue(0 < timeout <= 45)
        if path == "actions/workflows/databricks-ci.yml":
            return dict(id=29, path=db_result.WORKFLOW)
        if path == "actions/runs/40/attempts/1":
            return dict(id=40, run_attempt=1, head_sha=self.sha,
                        created_at="2026-11-30T22:00:00Z", run_started_at="2026-11-30T22:01:00Z")
        if path.startswith("actions/workflows/29/runs?"):
            self.assertIn("created=2026-11-30", path)
            return dict(total_count=len(self.runs), workflow_runs=self.runs)
        if path == "actions/runs/50":
            return self.run
        if path == f"actions/runs/50/attempts/{self.run['run_attempt']}/jobs?per_page=100":
            return dict(total_count=len(self.jobs), jobs=self.jobs)
        if path == "actions/runs/50/attempts/2":
            return dict(id=50, run_attempt=2, run_started_at="2026-12-03T00:00:00Z")
        self.fail(f"Unexpected GET: {path}")

    def gate(self):
        db_result.wait_for_result(self.parent, self.merge, "0110", "main")

    def test_success_requires_trusted_receipt_even_with_no_cells(self):
        self.gate()  # The protected workflow proves its own no-impact decision.
        for record, change in ((self.run, dict(path="gpu-ci.yml")), (self.run, dict(head_branch="feature")),
                               (self.run, dict(event="workflow_dispatch")), (self.run, dict(workflow_id=30)),
                               (self.run, dict(head_repository=dict(full_name="fork/repo"))),
                               (self.run, dict(actor=dict(login="contributor"))),
                               (self.receipt, dict(head_sha=self.merge)), (self.receipt, dict(run_id=51)),
                               (self.receipt, dict(name=self.receipt["name"].replace("0110", "0000"))),
                               (self.receipt, dict(name=self.receipt["name"].replace("main", TEST_RELEASE_BRANCH))),
                               (self.receipt, dict(name=self.receipt["name"].replace(self.merge, self.sha))),
                               (self.receipt, dict(conclusion="skipped")), (self.receipt, dict(steps=[])),
                               (self.receipt["steps"][0], dict(conclusion="cancelled"))):
            with self.subTest(change=change), patch.dict(record, change), self.assertRaises(ValueError):
                self.gate()
        for name in ("Databricks for GPU 41", "Databricks already scheduled"):
            with patch.dict(self.run, display_title=name), self.assertRaisesRegex(ValueError, "No unique"):
                self.gate()

    def test_gpu_rerun_uses_latest_db_attempt_and_rejects_inherited_job(self):
        self.run["run_attempt"] = self.receipt["run_attempt"] = 2
        self.receipt.update(started_at="2026-12-03T00:00:15Z", completed_at="2026-12-03T00:00:31Z")
        self.gate()
        with patch.dict(self.receipt, started_at="2026-12-02T00:01:00Z", completed_at="2026-12-02T00:01:15Z"), \
                self.assertRaisesRegex(ValueError, "No executed Databricks result"):
            self.gate()
        self.assertNotIn("actions/runs/50/attempts/1/jobs?per_page=100", self.requests)

    def test_pending_controller_and_rerun_during_receipt_read(self):
        sequence = [dict(self.run, status="in_progress", conclusion=None), self.run, self.run]

        def get(path, *, timeout):
            return sequence.pop(0) if path == "actions/runs/50" else self.get(path, timeout=timeout)

        with patch.object(db_result, "api", side_effect=get):
            self.gate()
            self.assertEqual(self.waits, [10])
            sequence.extend([self.run, dict(self.run, run_attempt=2, status="queued", conclusion=None)])
            with self.assertRaisesRegex(ValueError, "attempt changed"):
                self.gate()
        with patch.object(db_result, "api", side_effect=PermissionError("HTTP 403")) as denied, \
                self.assertRaises(PermissionError):
            self.gate()
        denied.assert_called_once()

    def test_carried_native_job_cannot_hide_new_db_failure_on_gpu_rerun(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, GITHUB_STEP_SUMMARY=directory + "/summary"):
            db_result.wait_for_result(self.parent, self.merge, "0110", "main", verify_only=True)
            self.assertIn("/actions/runs/50)", (Path(directory) / "summary").read_text())
        for state, conclusion in (("in_progress", None), ("completed", "failure")):
            with patch.dict(self.run, run_attempt=2, status=state, conclusion=conclusion), self.assertRaises(ValueError):
                db_result.wait_for_result(self.parent, self.merge, "0110", "main", verify_only=True)
        self.assertEqual(self.waits, [])

    def test_no_borrowing_pass_from_a_duplicate_or_unrelated_controller(self):
        older = dict(self.run, id=49, run_number=6, conclusion="cancelled")
        self.runs.insert(0, older)
        self.gate()
        with patch.dict(older, conclusion="success"):
            self.gate()  # Two no-impact controllers can both finish before either is superseded.
            for state in ("failure", "cancelled", "timed_out"):
                with patch.dict(self.run, conclusion=state), self.assertRaisesRegex(ValueError, f"attempt 1: {state}"):
                    self.gate()
        with patch.dict(older, conclusion="failure"), self.assertRaisesRegex(ValueError, "Conflicting"):
            self.gate()
        self.runs.clear()
        start = self.now
        with self.assertRaisesRegex(ValueError, "No unique"):
            self.gate()
        self.assertLessEqual(self.now - start, 5 * 60)

    def test_replacement_after_first_listing_is_observed_before_concluding(self):
        for conclusion in ("cancelled", "success"):
            old = dict(self.run, id=49, run_number=6, conclusion=conclusion)
            sequence = [[old], [old], [old, self.run]] if conclusion == "cancelled" else [[old], [old, self.run]]

            def get(path, *, timeout):
                if path.startswith("actions/workflows/29/runs?") and sequence:
                    rows = sequence.pop(0)
                    return dict(workflow_runs=rows, total_count=len(rows))
                if path == "actions/runs/49":
                    return old
                if path == "actions/runs/49/attempts/1/jobs?per_page=100":
                    return dict(jobs=[dict(self.receipt, run_id=49)], total_count=1)
                return self.get(path, timeout=timeout)

            with (self.subTest(conclusion=conclusion), TemporaryDirectory() as directory,
                  patch.dict(os.environ, GITHUB_STEP_SUMMARY=directory + "/summary"),
                  patch.object(db_result, "api", side_effect=get), patch.dict(self.run, conclusion="failure")):
                with self.assertRaisesRegex(ValueError, "runs/50/attempts/1"):
                    self.gate()
                self.assertEqual((Path(directory) / "summary").read_text().splitlines(), [
                    "[Databricks workflow run 50](https://github.com/NVIDIA/cudf-spark/actions/runs/50)"])


class RerunReceiptTest(unittest.TestCase):
    def setUp(self):
        self.name = "Lane it / Direct / worker"
        self.step = "Run GPU tests for it"
        self.original = dict(id=100, run_id=40, run_attempt=1, name=self.name, status="completed", conclusion="success",
                             started_at="2026-12-01T14:03:12Z", completed_at="2026-12-01T14:16:23Z",
                             steps=[dict(name=self.step, status="completed", conclusion="success")])
        self.copies = [dict(self.original, id=101, run_attempt=2, steps=[]),
                       dict(self.original, id=102, run_attempt=2, steps=[]),
                       dict(self.original, id=103, run_attempt=2, name="select")]
        self.meta = dict(id=40, run_attempt=2, run_started_at="2026-12-02T00:51:26Z")

    def get(self, path, *, timeout):
        self.assertTrue(0 < timeout <= 15)
        if path == "actions/runs/40/attempts/2":
            return self.meta
        pages = {"actions/runs/40/attempts/2/jobs?per_page=100": self.copies,
                 "actions/runs/40/attempts/1/jobs?per_page=100": [self.original]}
        return {"jobs": pages[path], "total_count": len(pages[path])}

    def verify(self, selection_attempt=1):
        job_receipts.require_jobs(40, 2, {self.name: [self.step]}, set(), self.get, selection_attempt)

    def test_duplicate_copies_need_a_real_earlier_execution_from_same_selection(self):
        self.verify()
        with patch.dict(self.original, steps=[]), self.assertRaisesRegex(ValueError, "expected one"):
            self.verify()
        with patch.object(job_receipts.time, "sleep"), self.assertRaisesRegex(ValueError, "Missing passing"):
            self.verify(selection_attempt=2)

    def test_only_proven_older_success_can_be_discarded(self):
        for changes in (dict(started_at=None), dict(completed_at="not a timestamp"),
                        dict(started_at="2026-12-01T14:03:12"), dict(completed_at=self.meta["run_started_at"]),
                        dict(completed_at="2026-12-01T14:00:00Z"), dict(conclusion="failure"),
                        dict(conclusion="cancelled"), dict(conclusion="skipped"), dict(status="pending", conclusion=None)):
            with (self.subTest(changes=changes), patch.dict(self.copies[0], changes), patch.object(job_receipts.time, "sleep"),
                  self.assertRaises(ValueError)):
                self.verify()
        for changes in (dict(id=41), dict(run_attempt=1), dict(run_started_at=None)):
            with self.subTest(changes=changes), patch.dict(self.meta, changes), self.assertRaises(ValueError):
                self.verify()
        current = dict(self.original, run_attempt=2, started_at=self.meta["run_started_at"], completed_at="2026-12-02T00:52:00Z")
        self.copies.extend([current, dict(current, id=104)])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.verify()


class ApprovedWorkerTest(unittest.TestCase):
    def test_revision_check_imports_from_worker_sparse_checkout(self):
        root = Path(standalone.__file__).resolve().parents[3]
        workflow = (root / ".github/workflows/gpu-ci-worker.yml").read_text()
        paths = workflow.split("sparse-checkout: |\n", 1)[1].split("sparse-checkout-cone-mode:", 1)[0].split()
        with TemporaryDirectory() as tmp:
            for path in paths:
                dest = Path(tmp) / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / path, dest)
            subprocess.run([sys.executable, "-I", "-B", "-c",
                            "import runpy; runpy.run_path('.github/workflows/gpu-ci/standalone.py')"],
                           cwd=tmp, check=True)

    def setUp(self):
        self.base, self.head, self.merge = (letter * 40 for letter in "abc")
        self.branch = "pull-request/8"
        self.row = {"kind": "unit", "group": "first", "arch": "amd64", "scala": "2.12"}
        self.inputs = {"row": json.dumps(self.row), "pull-number": "8", "head-sha": self.head,
                       "base-branch": "main", "base-sha": self.base, "merge-sha": self.merge,
                       "approval-run-id": "40", "approval-run-attempt": "2", "title-policy": "0011"}
        self.parent = {"id": 40, "run_attempt": 2, "event": "push", "status": "in_progress", "conclusion": None,
                       "path": ".github/workflows/gpu-ci.yml", "head_branch": self.branch, "head_sha": self.head,
                       "actor": {"login": "copy-pr-bot[bot]"}, "head_repository": {"full_name": standalone.REPO}}
        self.pr = {"number": 8, "state": "open", "head": {"sha": self.head, "ref": "feature",
                    "repo": {"full_name": "contributor/repo"}}, "base": {"sha": self.base, "ref": "main",
                    "repo": {"full_name": standalone.REPO}}, "mergeable": True, "merge_commit_sha": self.merge,
                   "title": "Change [reduced-it] [serial-ut]"}
        self.ref = {"object": {"sha": self.head}}
        self.commit = {"sha": self.merge, "parents": [{"sha": self.base}, {"sha": self.head}]}
        self.listing = {"workflow_runs": [{"id": 40, "run_attempt": 1, "status": "queued"}]}
        self.marker = dict(name=f"Selected {self.merge} policy 0011 target main", status="completed", conclusion="success")
        self.selector = dict(name="select", run_id=40, run_attempt=2, head_sha=self.head,
                             started_at="2026-01-02T01:00:01Z", completed_at="2026-01-02T01:00:30Z",
                             status="completed", conclusion="success", steps=[self.marker])
        self.selection_page = {"total_count": 1, "jobs": [self.selector]}
        self.data = {
            f"git/ref/heads/{self.branch}": self.ref,
            f"actions/workflows/gpu-ci.yml/runs?branch={self.branch}&event=push&head_sha={self.head}&per_page=1":
                self.listing,
            "actions/runs/40": self.parent,
            "actions/runs/40/attempts/2": dict(id=40, run_attempt=2, run_started_at="2026-01-02T01:00:00Z"),
            "actions/runs/40/attempts/2/jobs?per_page=100": self.selection_page,
            "pulls/8": self.pr, f"git/commits/{self.merge}": self.commit,
        }
        def get(path, **_):
            return self.data[path]
        self.addCleanup(patch.stopall)
        self.receipts = patch.object(copied, "api", side_effect=get).start()
        patch.object(standalone, "api", get).start()
        patch.object(sys.modules["source"], "api", get).start()
        patch.dict(os.environ, {"GITHUB_REPOSITORY": standalone.REPO, "GITHUB_REF": "refs/heads/" + self.branch,
                                "GITHUB_SHA": self.head, "GITHUB_RUN_ID": "40", "GITHUB_RUN_ATTEMPT": "2",
                                "GITHUB_EVENT_NAME": "push", "GITHUB_ACTOR": "copy-pr-bot[bot]",
                                "APPROVAL_RUN_ID": "40", "APPROVAL_RUN_ATTEMPT": "2", "RUNNER_ARCH": "X64",
                                "WORKER_MINUTES": "150", "INPUTS": json.dumps(self.inputs)}, clear=True).start()

    def test_native_and_queued_worker_recheck_same_copy_and_merge_on_retry(self):
        standalone.active_copy("8", self.head, "40", "2")
        for event, run_id, run_attempt, status in (("push", "40", "1", "queued"), ("push", "40", "2", "queued"),
                                                   ("workflow_dispatch", "12345", "1", "in_progress")):
            approval_attempt = run_attempt if event == "push" else "2"
            workload = {**self.inputs, "approval-run-attempt": approval_attempt}
            with self.subTest(event=event, attempt=approval_attempt), TemporaryDirectory() as directory:
                output, env = Path(directory) / "output", Path(directory) / "env"
                with (patch.dict(self.parent, status=status, run_attempt=int(approval_attempt)),
                      patch.object(standalone.time, "sleep") as sleep,
                      patch.dict(os.environ, GITHUB_EVENT_NAME=event, GITHUB_RUN_ID=run_id, GITHUB_RUN_ATTEMPT=run_attempt,
                                 APPROVAL_RUN_ATTEMPT=approval_attempt, INPUTS=json.dumps(workload),
                                 GITHUB_OUTPUT=str(output), GITHUB_ENV=str(env))):
                    standalone.worker()
                sleep.assert_not_called()
                self.assertEqual(output.read_text().splitlines(), ["parallel-ut=false", "reduced-it=true"])
                self.assertIn("GPU_ARCH=amd64", env.read_text().splitlines())

    def test_queued_exception_is_only_for_a_worker_in_its_own_approved_push(self):
        self.parent["status"] = "queued"
        for changes in ({"GITHUB_EVENT_NAME": "workflow_dispatch"}, {"GITHUB_ACTOR": "maintainer"},
                        {"GITHUB_RUN_ID": "41"}, {"GITHUB_RUN_ATTEMPT": "1"}):
            with (self.subTest(changes=changes), patch.dict(os.environ, changes), patch.object(standalone.time, "sleep"),
                  self.assertRaisesRegex(ValueError, "after 3 startup checks.*queued")):
                standalone.validate(self.inputs, "40", "2")
        for check in (copied.revision, lambda: self.gate([], "false", "skipped")):
            with (self.subTest(check=check), patch.object(standalone.time, "sleep"),
                  self.assertRaisesRegex(ValueError, "after 3 startup checks.*queued")):
                check()
        for status in ("requested", "pending", "waiting"):
            with (self.subTest(status=status), patch.dict(self.parent, status=status), patch.object(standalone.time, "sleep"),
                  self.assertRaisesRegex(ValueError, f"after 3 startup checks.*{status}")):
                standalone.validate(self.inputs, "40", "2")
        self.receipts.assert_not_called()

    def test_native_queued_worker_cannot_skip_denied_latest_run_lookup(self):
        self.parent["status"] = "queued"
        with (patch.object(standalone, "api", side_effect=[self.ref, ValueError("HTTP 403")]) as read,
              patch.object(standalone, "verify") as verify, patch.object(standalone.time, "sleep") as sleep,
              self.assertRaisesRegex(ValueError, "HTTP 403")):
            standalone.validate(self.inputs, "40", "2")
        self.assertEqual([call.args[0] for call in read.call_args_list], [
            "git/ref/heads/" + self.branch,
            f"actions/workflows/gpu-ci.yml/runs?branch={self.branch}&event=push&head_sha={self.head}&per_page=1",
        ])
        sleep.assert_not_called()
        verify.assert_not_called()

    def test_refuse_superseded_run_attempt_source_and_title(self):
        self.parent["status"] = "queued"
        cases = [(self.parent, {"id": 41}), (self.parent, {"run_attempt": 3}),
                 (self.parent, {"conclusion": "cancelled", "status": "completed"}),
                 (self.parent, {"actor": {"login": "maintainer"}}), (self.parent, {"path": "other.yml"}),
                 (self.ref, {"object": {"sha": self.base}}), (self.pr, {"state": "closed"}),
                 (self.pr, {"title": "changed title policy"}), (self.pr["base"], {"ref": TEST_RELEASE_BRANCH}),
                 (self.commit, {"parents": [{"sha": self.head}, {"sha": self.base}]})]
        for record, changes in cases:
            with self.subTest(changes=changes), patch.dict(record, changes), patch.dict(os.environ, EXPECTED_MERGE=self.merge):
                with self.assertRaises(ValueError):
                    standalone.validate(self.inputs, "40", "2")
        with patch.dict(os.environ, APPROVAL_RUN_ID="39"), self.assertRaisesRegex(ValueError, "approved GPU source"):
            standalone.worker()
        with patch.dict(os.environ, RUNNER_ARCH="ARM64"), self.assertRaisesRegex(ValueError, "architecture"):
            standalone.worker()

    @patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_RUN_ID="12345", GITHUB_RUN_ATTEMPT="1")
    def test_startup_requires_both_visible_ownership_and_a_fresh_active_run(self):
        def recheck(delay):
            if delay == 2:
                self.listing["workflow_runs"] = [{"id": 40}]
            else:
                self.parent["status"] = "in_progress"

        with (patch.dict(self.listing, workflow_runs=[]), patch.dict(self.parent, status="queued"),
              patch.object(standalone.time, "sleep", side_effect=recheck) as sleep):
            standalone.validate(self.inputs, "40", "2")
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 5])

        with (patch.dict(self.parent, status="queued"), patch.object(standalone.time, "sleep") as sleep,
              self.assertRaisesRegex(ValueError, "after 3 startup checks.*queued")):
            standalone.validate(self.inputs, "40", "2")
        self.assertEqual(sleep.call_count, 2)

        with (patch.dict(self.listing, workflow_runs=[]), patch.object(standalone.time, "monotonic", side_effect=[0, 1, 2, 29]),
              patch.object(standalone.time, "sleep") as sleep, self.assertRaisesRegex(ValueError, "timed out.*no matching")):
            standalone.validate(self.inputs, "40", "2")
        sleep.assert_not_called()

        def supersede(_):
            self.listing["workflow_runs"] = [{"id": 41}]
            self.parent["status"] = "in_progress"

        with (patch.dict(self.parent, status="queued"), patch.object(standalone.time, "sleep", side_effect=supersede) as sleep,
              self.assertRaisesRegex(ValueError, "latest copy run ID is 41")):
            standalone.validate(self.inputs, "40", "2")
        sleep.assert_called_once_with(2)

    def test_supersession_terminal_and_unknown_state_do_not_retry(self):
        self.parent["status"] = "queued"
        for record, changes, reason in (
            (self.listing, {"workflow_runs": [{"id": 41}]}, "latest copy run ID is 41"),
            (self.parent, {"run_attempt": 3}, "expected run_attempt=2, got 3"),
            (self.parent, {"status": "completed", "conclusion": "cancelled"}, "completed.*cancelled"),
            (self.parent, {"conclusion": "failure"}, "queued.*failure"),
            (self.parent, {"status": "in_progress", "conclusion": "failure"}, "in_progress.*failure"),
        ):
            with (self.subTest(changes=changes), patch.dict(record, changes), patch.object(standalone.time, "sleep") as sleep,
                  self.assertRaisesRegex(ValueError, reason)):
                standalone.validate(self.inputs, "40", "2")
            sleep.assert_not_called()
        del self.parent["conclusion"]
        with self.assertRaisesRegex(ValueError, "missing run conclusion"):
            standalone.validate(self.inputs, "40", "2")

    def gate(self, rows, registered, lane, *, plan_result="success", selected_at=1, db_result="success"):
        plan = {"result": plan_result, "outputs": {"head": self.head, "merge": self.merge, "base": self.base,
                "policy": "0011", "branch": "main", "number": "8", "registered": registered,
                "matrix": json.dumps({"include": rows}), "attempt": str(selected_at)}}
        with patch.dict(os.environ, PLAN=json.dumps(plan), LANE_RESULT=lane, DB_RESULT=db_result):
            copied.result()

    def test_gpu_gate_requires_db_even_with_no_standalone_lanes(self):
        for result in ("failure", "cancelled", "skipped", ""):
            with self.subTest(result=result), self.assertRaisesRegex(ValueError, "Databricks CI did not pass"):
                self.gate([], "false", "skipped", db_result=result)

    def test_db_check_cannot_turn_green_after_copy_or_selection_changed(self):
        with patch.dict(os.environ, EXPECTED_BASE=self.base, EXPECTED_MERGE=self.merge,
                        EXPECTED_POLICY="0011", EXPECTED_TARGET="main"):
            copied.confirm()
            for record, changes in ((self.pr["base"], dict(ref=TEST_RELEASE_BRANCH)), (self.pr, dict(title="[databricks]")),
                                    (self.pr, dict(state="closed")), (self.pr["head"], dict(sha="d" * 40)),
                                    (self.ref["object"], dict(sha="d" * 40)), (self.listing["workflow_runs"][0], dict(id=41))):
                with self.subTest(changes=changes), patch.dict(record, changes), self.assertRaises(ValueError):
                    copied.confirm()

    def test_copied_selection_and_no_work(self):
        with TemporaryDirectory() as tmp, patch.object(sys.modules["source"], "GPU_POLICY", Path(tmp, "suites.json")):
            policy = Path(tmp, "suites.json")
            policy.write_text(json.dumps({"minimum_release": TEST_RELEASE_FLOOR}))
            cases = (("main", "Change", "true"), ("release/90.11", "Change", "true"),
                     (TEST_RELEASE_BRANCH, "Change", "true"), ("release/91.01", "Change", "true"),
                     ("release/90.13", "Change", "false"), ("topic", "Change", "false"),
                     (TEST_RELEASE_BRANCH, "Change [skip ci]", "false"), ("main", "Change [skip ci]", "false"))
            for index, (branch, title, checkout) in enumerate(cases):
                with self.subTest(branch=branch, title=title), patch.dict(self.pr["base"], ref=branch), patch.dict(self.pr, title=title):
                    rev = copied.revision()
                    self.assertEqual(rev["checkout"], checkout)
                    if checkout == "false":
                        out = Path(tmp, f"out-{index}")
                        with patch.dict(os.environ, GITHUB_OUTPUT=str(out), REVISION=json.dumps(rev)):
                            copied.select()  # No candidate checkout for an ineligible push.
                        self.assertEqual(dict(line.split("=", 1) for line in out.read_text().splitlines()),
                                         {"matrix": '{"include":[]}', "registered": "false"})
        self.gate([], "false", "skipped")  # A successful docs-only selection.
        for rows, lane, plan in (([], "success", "success"), ([], "skipped", "failure"),
                                 ([self.row], "skipped", "success"), ([self.row], "failure", "success"),
                                 ([self.row], "cancelled", "success")):
            with self.subTest(lane=lane, plan=plan), self.assertRaises(ValueError):
                self.gate(rows, "false", lane, plan_result=plan)
        with patch.dict(self.parent, id=41), self.assertRaisesRegex(ValueError, "expected id=40, got 41"):
            self.gate([], "false", "skipped")
        self.receipts.assert_not_called()

    def test_main_advancing_after_selection_does_not_invalidate_work(self):
        """Keep the tested merge even if GitHub has refreshed, or is rebuilding, its synthetic merge."""
        for current_merge in (self.merge, "e" * 40, None):
            with (self.subTest(current_merge=current_merge), patch.dict(self.pr["base"], sha="f" * 40),
                  patch.dict(self.pr, merge_commit_sha=current_merge, mergeable=None)):
                standalone.validate(self.inputs, "40", "2")
                self.gate([], "false", "skipped")
                with self.assertRaisesRegex(ValueError, "did not all pass"):
                    self.gate([self.row], "false", "failure")
        for record, change in ((self.pr["head"], {"sha": "d" * 40}), (self.pr["base"], {"ref": TEST_RELEASE_BRANCH}),
                               (self.pr, {"title": "[skip ci]"}), (self.pr, {"state": "closed"}),
                               (self.commit, {"parents": [{"sha": "f" * 40}, {"sha": self.head}]})):
            with self.subTest(change=change), patch.dict(record, change), self.assertRaises(ValueError):
                self.gate([], "false", "skipped")

    def test_dispatched_worker_cannot_supply_an_alternative_merge_with_the_same_parents(self):
        other = "e" * 40
        self.data[f"git/commits/{other}"] = dict(self.commit, sha=other)
        with (patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_RUN_ID="41"),
              self.assertRaisesRegex(ValueError, "revision or test policy changed")):
            standalone.validate(dict(self.inputs, **{"merge-sha": other}), "40", "2")

    @patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_RUN_ID="41", GITHUB_RUN_ATTEMPT="1")
    def test_dispatch_keeps_selected_merge_but_requires_matching_live_pr_and_parents(self):
        # The current attempt carries the successful select on a failed-jobs rerun.
        new_base, new_merge = "d" * 40, "e" * 40
        self.pr["base"]["sha"] = new_base
        self.pr["merge_commit_sha"] = new_merge
        self.data[f"git/commits/{new_merge}"] = dict(sha=new_merge, parents=[{"sha": new_base}, {"sha": self.head}])
        self.assertEqual(standalone.validate(self.inputs, "40", "2"), (self.row, "0011"))
        for record, update in ((self.pr["head"], dict(sha=new_base)), (self.pr, dict(state="closed")),
                               (self.pr, dict(title="Skip [skip ci]")), (self.pr["base"], dict(ref=TEST_RELEASE_BRANCH)),
                               (self.commit, dict(parents=[{"sha": self.head}, {"sha": self.base}]))):
            with self.subTest(update=update), patch.dict(record, update), self.assertRaises(ValueError):
                standalone.validate(self.inputs, "40", "2")

    @patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_RUN_ID="41", GITHUB_RUN_ATTEMPT="1")
    def test_dispatched_retry_verifies_original_selection_not_its_copied_steps(self):
        original = dict(self.selector, run_attempt=1, started_at="2026-01-01T01:00:01Z",
                        completed_at="2026-01-01T01:00:30Z")
        self.data["actions/runs/40/attempts/1/jobs?per_page=100"] = {"total_count": 1, "jobs": [original]}
        for copied_steps in ([], [self.marker]):
            with (self.subTest(copied_steps=bool(copied_steps)),
                  patch.dict(self.selector, started_at=original["started_at"], completed_at=original["completed_at"],
                             steps=copied_steps)):
                self.assertEqual(standalone.validate(self.inputs, "40", "2"), (self.row, "0011"))
                for mutation in ({"conclusion": "failure"}, {"head_sha": "d" * 40}, {"steps": []}):
                    with self.subTest(mutation=mutation), patch.dict(original, mutation), self.assertRaises(ValueError):
                        standalone.validate(self.inputs, "40", "2")
        for mutation in ({"conclusion": "failure"}, {"conclusion": "cancelled"}, {"steps": []}):
            with self.subTest(mutation=mutation), patch.dict(self.selector, mutation), self.assertRaises(ValueError):
                standalone.validate(self.inputs, "40", "2")

    def test_inherited_selector_does_not_hide_intervening_failure(self):
        inherited = dict(self.selector, run_attempt=3, steps=[])
        failed = dict(self.selector, conclusion="failure")
        with patch.object(standalone, "api", side_effect=[
            {"total_count": 1, "jobs": [inherited]},
            dict(id=40, run_attempt=3, run_started_at="2026-01-03T00:00:00Z"),
            {"total_count": 1, "jobs": [failed]},
        ]) as get, self.assertRaisesRegex(ValueError, "attempt 2.*failure"):
            standalone.dispatch_marker(dict(self.parent, run_attempt=3), standalone.time.monotonic() + 30)
        self.assertEqual(get.call_count, 3)

    @patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_RUN_ID="41", GITHUB_RUN_ATTEMPT="1")
    def test_dispatch_rejects_an_unproven_parent_selection(self):
        for record, update in ((self.selection_page, dict(jobs=[], total_count=0)),
                               (self.selection_page, dict(total_count=101)),
                               (self.selection_page, dict(jobs=[self.selector] * 2, total_count=2)),
                               (self.selector, dict(run_id=41)), (self.selector, dict(run_attempt=1)),
                               (self.selector, dict(head_sha="f" * 40)), (self.selector, dict(conclusion="failure")),
                               (self.selector, dict(steps=[])), (self.selector, dict(steps=[self.marker] * 2)),
                               (self.marker, dict(conclusion="skipped")), (self.marker, dict(status="in_progress")),
                               (self.marker, dict(name=f"Selected {self.merge} policy 0011 target {TEST_RELEASE_BRANCH}")),
                               (self.marker, dict(name=f"Selected {self.merge} policy 1011 target main"))):
            with (self.subTest(update=update), patch.dict(record, update),
                  patch.object(standalone.time, "sleep"), self.assertRaises(ValueError)):
                standalone.validate(self.inputs, "40", "2")

    def test_only_delayed_parent_receipt_visibility_is_polled(self):
        pending = {**self.selector, "status": "in_progress", "conclusion": None}
        pages = [{"total_count": 0, "jobs": []}, {"total_count": 1, "jobs": [pending]}, self.selection_page,
                 self.data["actions/runs/40/attempts/2"]]
        with (patch.object(standalone, "api", side_effect=pages) as get,
              patch.object(standalone.time, "sleep") as sleep):
            self.assertEqual(standalone.dispatch_marker(self.parent, standalone.time.monotonic() + 30), self.marker["name"])
            self.assertEqual(get.call_count, 4)
            self.assertEqual([c.args for c in sleep.call_args_list], [(2,), (5,)])
        failed = {"total_count": 1, "jobs": [{**self.selector, "conclusion": "failure"}]}
        for failure in (PermissionError("HTTP 403"), failed):
            with (self.subTest(failure=failure), patch.object(standalone, "api", side_effect=[failure]) as get,
                  patch.object(standalone.time, "sleep") as sleep):
                with self.assertRaises((ValueError, PermissionError)):
                    standalone.dispatch_marker(self.parent, standalone.time.monotonic() + 30)
                get.assert_called_once()
                sleep.assert_not_called()

    def test_selected_route_requires_current_passing_work_on_failed_only_rerun(self):
        def job(name, attempt, steps=(), result="success"):
            return {"run_id": 40, "run_attempt": attempt, "name": name, "status": "completed", "conclusion": result,
                    "started_at": f"2026-12-0{attempt}T01:00:01Z", "completed_at": f"2026-12-0{attempt}T01:01:00Z",
                    "steps": [{"name": step, "status": "completed", "conclusion": "success"} for step in steps]}

        def page(attempt, *jobs):
            self.data[f"actions/runs/40/attempts/{attempt}/jobs?per_page=100"] = {"total_count": len(jobs), "jobs": list(jobs)}

        self.data["actions/runs/40/attempts/2"] = dict(id=40, run_attempt=2, run_started_at="2026-12-02T01:00:00Z")
        rows = [self.row, dict(self.row, group="second", kind="integration")]
        for flag, suffix in (("false", "Direct / worker"), ("true", "Standalone")):
            def lane(group, attempt):
                steps = (f"Run GPU tests for {group}", "Upload group JUnit results") if flag == "false" else ("Run the shim group",)
                return job(f"Lane {group} / {suffix}", attempt, steps)

            first, second = lane("first", 1), lane("second", 2)
            inactive = job("Lane second / " + ("Standalone" if flag == "false" else "Direct"), 2, result="skipped")
            page(1, job("select", 1), first, lane("second", 1))
            page(2, second, inactive)
            with self.subTest(route=suffix):
                self.gate(rows, flag, "success")
                self.assertEqual([call.args[0] for call in self.receipts.call_args_list],
                                 ["actions/runs/40/attempts/2/jobs?per_page=100", "actions/runs/40/attempts/2",
                                  "actions/runs/40/attempts/1/jobs?per_page=100"])
                self.receipts.reset_mock()
                for state in ("failure", "cancelled", "skipped"):
                    with patch.dict(second, conclusion=state), self.assertRaisesRegex(ValueError, "passing execution"):
                        self.gate(rows, flag, "success")
                for step in second["steps"]:
                    with patch.dict(step, conclusion="skipped"), self.assertRaisesRegex(ValueError, "passing execution"):
                        self.gate(rows, flag, "success")
                with patch.dict(inactive, conclusion="success"), self.assertRaisesRegex(ValueError, "Inactive route"):
                    self.gate(rows, flag, "success")
                page(2, job("select", 2), second)
                with patch.object(job_receipts.time, "sleep"), self.assertRaisesRegex(ValueError, "Missing passing"):
                    self.gate(rows, flag, "success", selected_at=2)
                self.receipts.reset_mock()
