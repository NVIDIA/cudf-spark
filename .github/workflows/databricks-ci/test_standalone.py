# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import chdir
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "gpu-ci"), *sys.path]):
    import copied
    import job_receipts
    import standalone
    from source import api as github_api

TEST_RELEASE_FLOOR = "90.12"
TEST_RELEASE_BRANCH = f"release/{TEST_RELEASE_FLOOR}"


class RerunReceiptTest(unittest.TestCase):
    def setUp(self):
        self.name = "Lane it / Standalone"
        self.step = "Run the shim group"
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
                       "path": ".github/workflows/gpu-premerge.yml", "workflow_id": 7,
                       "head_branch": self.branch, "head_sha": self.head,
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
            f"actions/workflows/7/runs?branch={self.branch}&event=push&head_sha={self.head}&per_page=1":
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

    def test_dispatched_worker_rechecks_approved_copy_and_merge_on_retry(self):
        standalone.active_copy("8", self.head, "40", "2")
        with TemporaryDirectory() as directory:
            output, env = Path(directory) / "output", Path(directory) / "env"
            with (patch.object(standalone.time, "sleep") as sleep,
                  patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_RUN_ID="12345",
                             GITHUB_RUN_ATTEMPT="1", GITHUB_OUTPUT=str(output), GITHUB_ENV=str(env))):
                standalone.worker()
            sleep.assert_not_called()
            self.assertEqual(output.read_text().splitlines(), ["parallel-ut=false", "reduced-it=true"])
            self.assertIn("GPU_ARCH=amd64", env.read_text().splitlines())

    def test_pending_parent_is_insufficient_for_selection_worker_and_gate(self):
        self.parent["status"] = "queued"
        for check in (copied.revision, lambda: self.gate([], "skipped")):
            with (self.subTest(check=check), patch.object(standalone.time, "sleep"),
                  self.assertRaisesRegex(ValueError, "after 6 startup checks.*queued")):
                check()
        for status in ("queued", "requested", "pending", "waiting"):
            with (self.subTest(status=status), patch.dict(self.parent, status=status),
                  patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_RUN_ID="41", GITHUB_RUN_ATTEMPT="1"),
                  patch.object(standalone.time, "sleep"),
                  self.assertRaisesRegex(ValueError, f"after 6 startup checks.*{status}")):
                standalone.validate(self.inputs, "40", "2")
        self.receipts.assert_not_called()

    def test_worker_requires_a_visible_registered_parent_workflow(self):
        self.parent["status"] = "queued"
        for error in ("HTTP 403", "HTTP 404"):
            with (self.subTest(error=error),
                  patch.object(standalone, "api", side_effect=[self.parent, ValueError(error)]) as read,
                  patch.object(standalone, "verify") as verify, patch.object(standalone.time, "sleep") as sleep,
                  self.assertRaisesRegex(ValueError, error)):
                standalone.validate(self.inputs, "40", "2")
            self.assertEqual([call.args[0] for call in read.call_args_list], [
                "actions/runs/40",
                f"actions/workflows/7/runs?branch={self.branch}&event=push&head_sha={self.head}&per_page=1",
            ])
            sleep.assert_not_called()
            verify.assert_not_called()

    def test_refuse_superseded_run_attempt_source_and_title(self):
        cases = [(self.parent, {"id": 41}), (self.parent, {"run_attempt": 3}),
                 (self.parent, {"conclusion": "cancelled", "status": "completed"}),
                 (self.parent, {"actor": {"login": "maintainer"}}), (self.parent, {"path": ".github/workflows/gpu-ci.yml"}),
                 (self.parent, {"workflow_id": None}), (self.parent, {"workflow_id": True}),
                 (self.parent, {"workflow_id": 0}),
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

        # Reusable workflow fan-out can keep the parent run in 'pending' beyond 7s before flipping to in_progress.
        sleeps = 0
        def activate_on_fourth(_):
            nonlocal sleeps
            sleeps += 1
            if sleeps == 3:
                self.parent["status"] = "in_progress"

        with (patch.dict(self.parent, status="pending"),
              patch.object(standalone.time, "sleep", side_effect=activate_on_fourth) as sleep):
            standalone.validate(self.inputs, "40", "2")
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 5, 5])

        with (patch.dict(self.parent, status="queued"), patch.object(standalone.time, "sleep") as sleep,
              self.assertRaisesRegex(ValueError, "after 6 startup checks.*queued")):
            standalone.validate(self.inputs, "40", "2")
        self.assertEqual(sleep.call_count, 5)

        with (patch.dict(self.listing, workflow_runs=[]), patch.object(standalone.time, "monotonic", side_effect=[0, 1, 2, 3, 29]),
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

    def test_pending_parent_rechecks_after_attempt_jobs_404(self):
        jobs = "actions/runs/40/attempts/2/jobs?per_page=100"

        def get(path, *, timeout):
            if path == jobs and self.parent["status"] == "pending":
                return github_api(path, timeout=timeout)
            return self.data[path]

        def activate(_):
            self.parent["status"] = "in_progress"

        missing = subprocess.CalledProcessError(1, "gh", stderr=b"gh: Not Found (HTTP 404)")
        with (patch.dict(self.parent, status="pending"), patch.object(standalone, "api", side_effect=get),
              patch.object(subprocess, "check_output", side_effect=missing) as lookup,
              patch.object(standalone.time, "sleep", side_effect=activate) as sleep):
            self.assertEqual(standalone.validate(self.inputs, "40", "2"), (self.row, "0011"))
        lookup.assert_called_once()
        sleep.assert_called_once()

        for code, reason, polls in ((404, "after 6 startup checks.*pending.*HTTP 404", 6), (403, "HTTP 403", 1)):
            failure = subprocess.CalledProcessError(1, "gh", stderr=f"gh: error (HTTP {code})".encode())
            with (self.subTest(code=code), patch.dict(self.parent, status="pending"),
                  patch.object(standalone, "api", side_effect=get),
                  patch.object(subprocess, "check_output", side_effect=failure) as lookup,
                  patch.object(standalone.time, "sleep") as sleep, patch.object(standalone, "dispatch_marker") as marker,
                  self.assertRaisesRegex(ValueError, reason)):
                standalone.validate(self.inputs, "40", "2")
            self.assertEqual(lookup.call_count, polls)
            self.assertEqual(sleep.call_count, polls - 1)
            marker.assert_not_called()

    def test_pending_parent_accepts_only_verified_in_progress_attempt_job(self):
        running = dict(id=901, name="Databricks 17.3 / BUILD_ONLY / Cell", run_id=40, run_attempt=2,
                       head_sha=self.head, status="in_progress", conclusion=None)
        for status in ("queued", "requested", "pending", "waiting"):
            with (self.subTest(status=status), patch.dict(self.parent, status=status),
                  patch.dict(self.selection_page, total_count=2, jobs=[self.selector, running]),
                  patch.object(standalone.time, "sleep") as sleep):
                standalone.active_copy("8", self.head, "40", "2")
                standalone.validate(self.inputs, "40", "2")
                sleep.assert_not_called()

        # Multi-page attempt job listings corroborate when a valid in_progress job appears on a later page.
        page1 = {"total_count": 2, "jobs": [self.selector]}
        page2 = {"total_count": 2, "jobs": [running]}
        with (patch.dict(self.parent, status="pending"),
              patch.dict(self.data, {
                  "actions/runs/40/attempts/2/jobs?per_page=100": page1,
                  "actions/runs/40/attempts/2/jobs?per_page=100&page=2": page2,
              }),
              patch.object(standalone.time, "sleep") as sleep):
            standalone.active_run("8", self.head, "40", "2")
            sleep.assert_not_called()

        # Invalid/non-matching in_progress candidates must not corroborate a pending parent run.
        for bad_job in (
            dict(running, head_sha=self.base),
            dict(running, id=0),
            dict(running, id=True),
            {k: v for k, v in running.items() if k != "id"},
            dict(running, conclusion="failure"),
            {k: v for k, v in running.items() if k != "conclusion"},
            dict(running, status="queued"),
        ):
            with (self.subTest(bad_job=bad_job), patch.dict(self.parent, status="pending"),
                  patch.dict(self.selection_page, total_count=2, jobs=[self.selector, bad_job]),
                  patch.object(standalone.time, "sleep") as sleep,
                  self.assertRaisesRegex(ValueError, "after 6 startup checks.*pending")):
                standalone.active_run("8", self.head, "40", "2")
            self.assertEqual(sleep.call_count, 5)

        # Malformed/mismatched attempt job pages or terminal/superseded runs fail closed immediately.
        for bad_page in (
            {"total_count": 2, "jobs": [self.selector, dict(running, run_id=41)]},
            {"total_count": 2, "jobs": [self.selector, dict(running, run_attempt=1)]},
            {"total_count": True, "jobs": [running]},
            {"total_count": 0, "jobs": [running]},
            {"total_count": 2, "jobs": []},
            {"total_count": standalone.MAX_ATTEMPT_JOBS + 1, "jobs": [running]},
        ):
            with (self.subTest(bad_page=bad_page), patch.dict(self.parent, status="queued"),
                  patch.dict(self.selection_page, bad_page),
                  patch.object(standalone.time, "sleep") as sleep,
                  self.assertRaisesRegex(ValueError, "Incomplete or mismatched jobs")):
                standalone.active_run("8", self.head, "40", "2")
            sleep.assert_not_called()

        # Runaway pagination (> MAX_ATTEMPT_JOB_PAGES) fails closed immediately.
        many_pages = {
            f"actions/runs/40/attempts/2/jobs?per_page=100{'' if p == 1 else f'&page={p}'}":
                {"total_count": standalone.MAX_ATTEMPT_JOB_PAGES + 1, "jobs": [self.selector]}
            for p in range(1, standalone.MAX_ATTEMPT_JOB_PAGES + 2)
        }
        with (patch.dict(self.parent, status="queued"), patch.dict(self.data, many_pages),
              patch.object(standalone.time, "sleep") as sleep,
              self.assertRaisesRegex(ValueError, "Incomplete or mismatched jobs")):
            standalone.active_run("8", self.head, "40", "2")
        sleep.assert_not_called()

        # Extra attempt-job lookup latency is deducted from subsequent startup sleeps so dispatch_marker keeps its budget.
        now = [0.0]
        polls = [0]
        def fake_monotonic():
            return now[0]
        def fake_sleep(seconds):
            now[0] += seconds
        def slow_api(path, *, timeout):
            self.assertGreater(timeout, 0)
            now[0] += 0.34
            if path == "actions/runs/40":
                polls[0] += 1
                if polls[0] == 6:
                    self.parent["status"] = "in_progress"
            if path.endswith("/jobs?per_page=100") and polls[0] <= 3:
                raise ValueError(f"GitHub GET {path} failed (HTTP 404, attempt 1/3)")
            return self.data[path]
        with (patch.dict(self.parent, status="pending"),
              patch.object(standalone, "api", side_effect=slow_api),
              patch.object(standalone.time, "monotonic", side_effect=fake_monotonic),
              patch.object(standalone.time, "sleep", side_effect=fake_sleep),
              patch.object(job_receipts.time, "monotonic", side_effect=fake_monotonic)):
            standalone.validate(self.inputs, "40", "2")
        self.assertEqual(polls[0], 6)
        self.assertLess(now[0], 30.0)

        with (patch.dict(self.parent, status="pending"),
              patch.dict(self.data, {
                  "actions/runs/40/attempts/2/jobs?per_page=100": {"total_count": 2, "jobs": [self.selector]},
                  "actions/runs/40/attempts/2/jobs?per_page=100&page=2": {"total_count": 3, "jobs": [running]},
              }),
              patch.object(standalone.time, "sleep") as sleep,
              self.assertRaisesRegex(ValueError, "Inconsistent job count")):
            standalone.active_run("8", self.head, "40", "2")
        sleep.assert_not_called()

        with (patch.dict(self.parent, status="pending", conclusion="cancelled"),
              patch.dict(self.selection_page, total_count=2, jobs=[self.selector, running]),
              patch.object(standalone.time, "sleep") as sleep,
              self.assertRaisesRegex(ValueError, "pending.*cancelled")):
            standalone.active_run("8", self.head, "40", "2")
        sleep.assert_not_called()

        with (patch.dict(self.parent, status="pending"),
              patch.dict(self.listing, workflow_runs=[{"id": 41}]),
              patch.dict(self.selection_page, total_count=2, jobs=[self.selector, running]),
              patch.object(standalone.time, "sleep") as sleep,
              self.assertRaisesRegex(ValueError, "latest copy run ID is 41")):
            standalone.active_run("8", self.head, "40", "2")
        sleep.assert_not_called()

    def gate(self, rows, lane, *, plan_result="success", selected_at=1, db_result="skipped", db=()):
        plan = {"result": plan_result, "outputs": {"head": self.head, "merge": self.merge, "base": self.base,
                "policy": "0011", "branch": "main", "number": "8",
                "matrix": json.dumps({"include": rows}), "db_matrix": json.dumps({"include": db}),
                "attempt": str(selected_at)}}
        with patch.dict(os.environ, PLAN=json.dumps(plan), LANE_RESULT=lane, DB_RESULT=db_result):
            copied.result()

    def databricks_cells(self):
        """Create the selected matrix and matching native reusable-workflow job receipts."""
        rows, jobs = [], []
        for runtime in ("17.3", "18.3"):
            for part in (1, 2):
                mode = f"CI_PART{part}"
                rows.append(dict(kind="databricks", runtime=runtime, mode=mode, group=f"db-{runtime}-part{part}"))
                steps = [dict(name=step, status="completed", conclusion="success")
                         for step in ("Verify the selected revision", "Build and test on Databricks")]
                jobs.append(dict(self.selector, name=f"Databricks {runtime} / {mode} / Cell", steps=steps))
        return rows, jobs

    def test_gpu_gate_requires_all_selected_databricks_cells_and_both_workload_steps(self):
        rows, jobs = self.databricks_cells()
        for result in ("failure", "cancelled", "skipped", ""):
            with self.subTest(result=result), self.assertRaisesRegex(ValueError, "Databricks CI did not pass"):
                self.gate([], "skipped", db_result=result, db=rows)
        with self.assertRaisesRegex(ValueError, "Databricks CI did not pass"):
            self.gate([], "skipped", db_result="success")

        def verify():
            self.gate([], "skipped", db_result="success", db=rows, selected_at=2)

        placeholder = dict(self.selector, name="Lane ${{ matrix.group }}", conclusion="skipped", steps=[])
        page = self.selection_page
        all_jobs = [self.selector, placeholder, *jobs]
        page.update(total_count=len(all_jobs), jobs=all_jobs)
        verify()
        with patch.dict(placeholder, conclusion="success"), self.assertRaisesRegex(ValueError, "did not skip"):
            verify()
        for job in jobs:
            visible = [row for row in all_jobs if row is not job]
            with (self.subTest(missing=job["name"]), patch.dict(page, total_count=len(visible), jobs=visible),
                  patch.object(job_receipts.time, "sleep"), self.assertRaisesRegex(ValueError, "Missing passing jobs")):
                verify()
        for name in ("Databricks 99.0 / CI_PART1 / Cell", "Databricks 17.3 / CI_PART1 / Other",
                     "Databricks unplanned"):
            extra = dict(jobs[0], name=name)
            with (self.subTest(extra=name), patch.dict(page, total_count=len(all_jobs) + 1, jobs=[*all_jobs, extra]),
                  self.assertRaisesRegex(ValueError, "Duplicate or unexpected job")):
                verify()
        for status in ("skipped", "failure", "cancelled"):
            with (self.subTest(status=status), patch.dict(jobs[0], conclusion=status),
                  self.assertRaisesRegex(ValueError, status)):
                verify()
        for step in jobs[-1]["steps"]:
            remaining = [s for s in jobs[-1]["steps"] if s is not step]
            with (self.subTest(step=step["name"]), patch.dict(jobs[-1], steps=remaining),
                  self.assertRaisesRegex(ValueError, step["name"])):
                verify()
            for status in ("skipped", "failure"):
                with (self.subTest(step=step["name"], status=status), patch.dict(step, conclusion=status),
                      self.assertRaisesRegex(ValueError, step["name"])):
                    verify()

    def test_standalone_gate_accepts_only_a_skipped_empty_databricks_matrix(self):
        lane = dict(self.selector, name="Lane first / Standalone",
                    steps=[dict(name="Run the shim group", status="completed", conclusion="success")])
        placeholder = dict(self.selector, name="Databricks ${{ matrix.runtime }} / ${{ matrix.mode }}",
                           conclusion="skipped", steps=[])
        self.selection_page.update(total_count=3, jobs=[self.selector, lane, placeholder])
        self.gate([self.row], "success", selected_at=2)
        with patch.dict(placeholder, conclusion="success"), self.assertRaisesRegex(ValueError, "did not skip"):
            self.gate([self.row], "success", selected_at=2)
        with (patch.dict(placeholder, name="Databricks 17.3 / CI_PART1 / Cell"),
              self.assertRaisesRegex(ValueError, "Duplicate or unexpected job")):
            self.gate([self.row], "success", selected_at=2)

    def test_databricks_gate_rechecks_original_cell_success_without_masking_a_new_failure(self):
        rows, current = self.databricks_cells()
        original = [dict(job, run_attempt=1, started_at="2026-01-01T01:00:00Z",
                         completed_at="2026-01-01T02:00:00Z") for job in current]
        self.data["actions/runs/40/attempts/1/jobs?per_page=100"] = dict(total_count=4, jobs=original)
        # GitHub can list carried successes again under the new attempt, with old timestamps and no steps.
        carried = [dict(job, run_attempt=2, steps=[]) for job in original[:-1]]
        retried = current[-1]
        self.selection_page.update(total_count=4, jobs=[*carried, retried])
        self.gate([], "skipped", db_result="success", db=rows)
        with patch.dict(original[0], steps=[]), self.assertRaisesRegex(ValueError, "Verify the selected revision"):
            self.gate([], "skipped", db_result="success", db=rows)
        with patch.dict(retried, conclusion="failure"), self.assertRaisesRegex(ValueError, "attempt 2: completed / failure"):
            self.gate([], "skipped", db_result="success", db=rows)

    def test_gate_cannot_turn_green_after_copy_or_selection_changed(self):
        self.gate([], "skipped")
        for record, changes in ((self.pr["base"], dict(ref=TEST_RELEASE_BRANCH)), (self.pr, dict(title="[databricks]")),
                                (self.pr, dict(state="closed")), (self.pr["head"], dict(sha="d" * 40)),
                                (self.ref["object"], dict(sha="d" * 40)), (self.listing["workflow_runs"][0], dict(id=41))):
            with self.subTest(changes=changes), patch.dict(record, changes), self.assertRaises(ValueError):
                self.gate([], "skipped")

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
                                         {"matrix": '{"include":[]}', "db_matrix": '{"include":[]}', "profile_keys": "{}"})
        self.gate([], "skipped")  # A successful docs-only selection.
        for rows, lane, plan in (([], "success", "success"), ([], "skipped", "failure"),
                                 ([self.row], "skipped", "success"), ([self.row], "failure", "success"),
                                 ([self.row], "cancelled", "success")):
            with self.subTest(lane=lane, plan=plan), self.assertRaises(ValueError):
                self.gate(rows, lane, plan_result=plan)
        with patch.dict(self.parent, id=41), self.assertRaisesRegex(ValueError, "expected id=40, got 41"):
            self.gate([], "skipped")
        self.receipts.assert_not_called()

    def test_selected_standalone_lane_needs_no_registration_lookup(self):
        rev = copied.revision()
        with (patch.dict(os.environ, REVISION=json.dumps(rev)), patch.object(copied, "eligible_target", return_value=True),
              patch.object(copied, "standalone_rows", return_value=[self.row]),
              patch.object(copied, "databricks_rows", return_value=[]), patch.object(copied, "output") as emit):
            copied.select()
        self.assertEqual({key: json.loads(value) for key, value in emit.call_args.kwargs.items()},
                         {"matrix": {"include": [self.row]}, "db_matrix": {"include": []}, "profile_keys": {}})
        self.receipts.assert_not_called()

    def test_direct_databricks_call_forwards_only_its_named_workspace_credentials(self):
        expected = {"aws2": "DATABRICKS_AWS2_TOKEN", "aws": "DATABRICKS_AWS_TOKEN", "azure3": "DATABRICKS_AZURE3_TOKEN"}
        rev = copied.revision()
        rev["profile_keys"] = {"aws2": "OTHER_SECRET", "extra": "OTHER_SECRET"}
        with (patch.dict(os.environ, REVISION=json.dumps(rev), OTHER_SECRET="unused", DATABRICKS_AWS2_TOKEN="dummy"),
              patch.object(copied, "eligible_target", return_value=True),
              patch.object(copied, "standalone_rows", return_value=[]),
              patch.object(copied, "databricks_rows", return_value=[{"group": "db-99.1-part1"}]),
              patch.object(copied, "output") as emit):
            copied.select()
        keys = json.loads(emit.call_args.kwargs["profile_keys"])
        self.assertEqual(keys, expected)

        workflows = Path(__file__).resolve().parents[1]
        caller = (workflows / "gpu-premerge.yml").read_text()
        self.assertIn("PROFILE_KEYS: ${{ steps.plan.outputs.profile_keys }}", caller)
        self.assertIn("steps.profiles.outcome == 'success' && steps.plan.outputs.profile_keys", caller)
        cell = caller.split("uses: ./.github/workflows/databricks-ci.yml", 1)[1].split("    with:", 1)[0]
        aliases = cell.split("    secrets:\n", 1)[1]
        self.assertEqual(set(re.findall(r"^      (\w+):", aliases, re.MULTILINE)), set(keys))
        for alias, key in keys.items():
            binding = "secrets[fromJSON(needs.select.outputs.profile-keys || '{}')." + alias + "]"
            self.assertIn(alias + ": ${{ " + binding + " }}", aliases)
            self.assertNotIn(key, caller)

        # Feed the workflow's verifier the step output, including valid JSON with incorrect destinations.
        verifier = workflows / "databricks-ci/profiles.py"
        selected = emit.call_args.kwargs["profile_keys"]
        invalid = ({}, {**keys, "extra": "OTHER_SECRET"}, {**keys, "aws": keys["aws2"]},
                   {**keys, "aws": "OTHER_SECRET"}, {"aws": keys["aws"]})
        duplicate = '{"aws":"OTHER_SECRET",' + selected[1:]
        for raw in (selected, "", duplicate, *(json.dumps(value, separators=(",", ":")) for value in invalid)):
            with self.subTest(mapping=raw):
                run = subprocess.run([sys.executable, "-I", str(verifier)], env={"PROFILE_KEYS": raw},
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode == 0, raw == selected)
                if raw != selected:
                    self.assertIn("do not match", run.stderr)

    def test_copied_db_matrix_uses_approved_copy_rules_and_pinned_runtime_metadata(self):
        repo = Path(__file__).resolve().parents[3]
        with TemporaryDirectory() as tmp, chdir(tmp), patch.dict(os.environ, PATH=os.defpath):
            subprocess.run(["git", "clone", "--quiet", "--shared", "--no-checkout", str(repo), "candidate"], check=True)

            def git(*args):
                return subprocess.check_output(["git", "-C", "candidate", "-c", "user.name=Fixture", "-c",
                                                "user.email=ci@example.invalid", *args], text=True).strip()

            base = git("rev-parse", "HEAD")
            git("read-tree", base)
            catalog = Path("candidate/.github/gpu-ci-suites.json")
            catalog.parent.mkdir(parents=True)
            catalog.write_text(json.dumps({"minimum_release": TEST_RELEASE_FLOOR}))
            git("add", ".github/gpu-ci-suites.json")
            base = git("commit-tree", git("write-tree"), "-p", base, "-m", "target floor")
            Path("candidate/README.md").write_text("Docs only\n")
            git("add", "README.md")
            tree = git("write-tree")
            head = git("commit-tree", tree, "-p", base, "-m", "docs")
            merge = git("commit-tree", tree, "-p", base, "-p", head, "-m", "merge")
            # Candidate supplies merge rules and runtime metadata; copied.select() imports only sibling modules next to itself.
            untrusted = Path("candidate/.github/workflows/databricks-ci/source.py")
            untrusted.parent.mkdir(parents=True)
            untrusted.write_text("raise AssertionError('executed candidate selector')\n")
            policy = sys.modules["source"].title_policy

            def matrix(title, branch="main", merge_sha=merge, head_sha=head):
                rev = dict(base=base, head=head_sha, merge=merge_sha, branch=branch, checkout="true",
                           policy=policy(title), title_json=json.dumps(title))
                with (patch.dict(os.environ, REVISION=json.dumps(rev)),
                      patch.object(copied, "standalone_rows", return_value=[]), patch.object(copied, "output") as emit):
                    copied.select()
                self.assertEqual(emit.call_args.kwargs["matrix"], '{"include":[]}')
                return json.loads(emit.call_args.kwargs["db_matrix"])["include"]

            versions = json.loads(subprocess.check_output([sys.executable, "-I",
                str(repo / ".github/workflows/databricks-ci/runtimes.py"), "--candidate", "candidate", "--merge-sha", merge]))
            expected = [dict(kind="databricks", group=f"db-{v}-part{n}", runtime=v, mode=f"CI_PART{n}")
                        for v in sorted(versions) for n in (1, 2)]
            self.assertTrue(expected)
            self.assertEqual(matrix("docs"), [])
            self.assertEqual(matrix("docs [databricks] [reduced-it]"), expected)
            # Release eligibility reads strictly from the verified PR merge catalog, ignoring control GPU_POLICY.
            with patch.object(sys.modules["source"], "GPU_POLICY", Path(tmp, "missing-copy-policy.json")):
                self.assertEqual(matrix("[Databricks]", TEST_RELEASE_BRANCH), expected)
                self.assertEqual(matrix("[databricks]", "release/90.11"), [])
            # A PR raising minimum_release on merge takes effect immediately on release branches.
            catalog.write_text(json.dumps({"minimum_release": "91.01"}))
            git("add", ".github/gpu-ci-suites.json")
            raised_tree = git("write-tree")
            raised_head = git("commit-tree", raised_tree, "-p", base, "-m", "raise floor")
            raised_merge = git("commit-tree", raised_tree, "-p", base, "-p", raised_head, "-m", "merge raise floor")
            self.assertEqual(matrix("[Databricks]", TEST_RELEASE_BRANCH, merge_sha=raised_merge, head_sha=raised_head), [])
            self.assertEqual(matrix("[skip ci] [databricks]"), [])
            self.receipts.assert_not_called()

    def test_main_advancing_after_selection_does_not_invalidate_work(self):
        """Keep the tested merge even if GitHub has refreshed, or is rebuilding, its synthetic merge."""
        for current_merge in (self.merge, "e" * 40, None):
            with (self.subTest(current_merge=current_merge), patch.dict(self.pr["base"], sha="f" * 40),
                  patch.dict(self.pr, title="[WIP] Reworded title [reduced-it] [serial-ut]",
                             merge_commit_sha=current_merge, mergeable=None)):
                standalone.validate(self.inputs, "40", "2")
                self.gate([], "skipped")
                with self.assertRaisesRegex(ValueError, "did not all pass"):
                    self.gate([self.row], "failure")
        for record, change in ((self.pr["head"], {"sha": "d" * 40}), (self.pr["base"], {"ref": TEST_RELEASE_BRANCH}),
                               (self.pr, {"title": "[skip ci]"}), (self.pr, {"state": "closed"}),
                               (self.commit, {"parents": [{"sha": "f" * 40}, {"sha": self.head}]})):
            with self.subTest(change=change), patch.dict(record, change), self.assertRaises(ValueError):
                self.gate([], "skipped")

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
        for failure in (PermissionError("HTTP 403"), ValueError("HTTP 404"), failed):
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
        def lane(group, attempt):
            return job(f"Lane {group} / Standalone", attempt, ("Set up job", "Run the shim group"))

        first, second = lane("first", 1), lane("second", 2)
        page(1, job("select", 1), first, lane("second", 1))
        page(2, second)
        self.gate(rows, "success")
        self.assertEqual([call.args[0] for call in self.receipts.call_args_list],
                         ["actions/runs/40/attempts/2/jobs?per_page=100", "actions/runs/40/attempts/2",
                          "actions/runs/40/attempts/1/jobs?per_page=100"])
        for state in ("failure", "cancelled", "skipped"):
            with (self.subTest(state=state), patch.dict(second, conclusion=state),
                  self.assertRaisesRegex(ValueError, "passing execution")):
                self.gate(rows, "success")
        setup, work = second["steps"]
        with patch.dict(work, conclusion="skipped"), self.assertRaisesRegex(ValueError, "passing execution"):
            self.gate(rows, "success")
        for steps in ([setup], [setup, work, work]):
            with self.subTest(steps=steps), patch.dict(second, steps=steps), self.assertRaisesRegex(ValueError, "expected one"):
                self.gate(rows, "success")
        page(2, second, second)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.gate(rows, "success")
        page(2, job("Lane second / Direct / worker", 2, ("Run GPU tests for second", "Upload group JUnit results")))
        with self.assertRaisesRegex(ValueError, "unexpected job"):
            self.gate(rows, "success")
        page(2, job("select", 2), second)
        with patch.object(job_receipts.time, "sleep"), self.assertRaisesRegex(ValueError, "Missing passing"):
            self.gate(rows, "success", selected_at=2)

    def test_gpu_gate_accepts_delta_lake_only_and_single_dbr_and_rejects_mismatched_slugs(self):
        steps = [dict(name=step, status="completed", conclusion="success")
                 for step in ("Verify the selected revision", "Build and test on Databricks")]
        placeholder = dict(self.selector, name="Lane ${{ matrix.group }}", conclusion="skipped", steps=[])
        delta_rows = [dict(kind="databricks", runtime=v, mode="DELTA_LAKE_ONLY", group=f"db-{v}-delta")
                      for v in ("17.3", "18.3")]
        delta_jobs = [dict(self.selector, name=f"Databricks {v} / DELTA_LAKE_ONLY / Cell", steps=steps)
                      for v in ("17.3", "18.3")]
        all_jobs = [self.selector, placeholder, *delta_jobs]
        self.selection_page.update(total_count=len(all_jobs), jobs=all_jobs)
        self.gate([], "skipped", db_result="success", db=delta_rows, selected_at=2)

        # Single-DBR DELTA_LAKE_ONLY cell.
        single_jobs = [self.selector, placeholder, delta_jobs[1]]
        self.selection_page.update(total_count=len(single_jobs), jobs=single_jobs)
        self.gate([], "skipped", db_result="success", db=[delta_rows[1]], selected_at=2)

        # TARGETED, DELTA_LAKE_ONLY+targets, and BUILD_ONLY cells pass copied.result() when group & targets are valid.
        for mode, slug, targets in (
            ("TARGETED", "targeted", ["cast_test.py::test_c"]),
            ("DELTA_LAKE_ONLY", "delta", ["delta_lake_test.py::test_d"]),
            ("BUILD_ONLY", "build", None),
        ):
            row = dict(kind="databricks", runtime="18.3", mode=mode, group=f"db-18.3-{slug}")
            if targets is not None:
                row["targets"] = targets
            job = dict(self.selector, name=f"Databricks 18.3 / {mode} / Cell", steps=steps)
            self.selection_page.update(total_count=3, jobs=[self.selector, placeholder, job])
            with self.subTest(valid_mode=mode):
                self.gate([], "skipped", db_result="success", db=[row], selected_at=2)

        # Mismatched group slug, unknown mode, or invalid mode/targets pairing is rejected before querying receipts.
        for bad_row in (
            dict(kind="databricks", runtime="18.3", mode="DELTA_LAKE_ONLY", group="db-18.3-part1"),
            dict(kind="databricks", runtime="18.3", mode="UNKNOWN_MODE", group="db-18.3-delta"),
            dict(kind="databricks", runtime="18.3", mode="TARGETED", group="db-18.3-targeted"),
            dict(kind="databricks", runtime="18.3", mode="BUILD_ONLY", group="db-18.3-build", targets=["cast_test.py"]),
            dict(kind="databricks", runtime="18.3", mode="TARGETED", group="db-18.3-build", targets=["cast_test.py"]),
        ):
            with self.subTest(bad_row=bad_row), self.assertRaises(ValueError):
                self.gate([], "skipped", db_result="success", db=[bad_row], selected_at=2)

    def test_verify_group_sh_accepts_verified_narrowed_shims_and_rejects_spoofed_shims(self):
        repo = Path(standalone.__file__).resolve().parents[3]
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "work"
            sub = Path(tmp) / "parquet-sub"
            root.mkdir()
            sub.mkdir()

            def git(cwd, *args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=Fixture", "-c", "user.email=ci@example.invalid",
                     "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
                     "-c", "protocol.file.allow=always", *args],
                    cwd=cwd, text=True,
                ).strip()

            git(sub, "init", "-q")
            (sub / "data").mkdir()
            (sub / "data/sample.parquet").write_bytes(b"PAR1")
            git(sub, "add", "-A")
            git(sub, "commit", "-qm", "parquet")

            git(root, "init", "-q")
            git(root, "submodule", "add", "-q", str(sub), "thirdparty/parquet-testing")
            copy_files = [
                ".github/gpu-ci-suites.json",
                ".github/actions/spark-archive-cache/releases.json",
                ".github/workflows/databricks-ci/paths.json",
                "pom.xml",
                "scala2.13/pom.xml",
                *(".github/workflows/gpu-ci/" + f for f in (
                    "groups.py", "impact-rules.json", "impact_common.py", "it.py", "it_impact.py",
                    "select_impact.py", "ut_impact.py", "verify-group.sh",
                )),
                *("build/" + f for f in (
                    "shimpler_source_graph.py", "shimpler_source_resolver.py",
                    "shimpler_source_selectors.py", "shimpler_source_targets.py",
                )),
            ]
            for rel in copy_files:
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(repo / rel, dest)
            suite_rel = "tests/src/test/scala/example/VerifySuite.scala"
            suite_src = (
                "package example\nimport org.scalatest.funsuite.AnyFunSuite\n\n"
                'class VerifySuite extends AnyFunSuite {\n  test("ok") { assert(1 == 1) }\n}\n'
            )
            (root / suite_rel).parent.mkdir(parents=True, exist_ok=True)
            (root / suite_rel).write_text(suite_src)
            git(root, "add", "-A")
            git(root, "commit", "-qm", "base")
            base = git(root, "rev-parse", "HEAD")

            def commit_change(rel, text):
                git(root, "checkout", "-q", base)
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text)
                git(root, "add", "--", rel)
                git(root, "commit", "-qm", "change")
                return git(root, "rev-parse", "HEAD")

            def run_verify(merge_sha, workload):
                out = Path(tmp) / "github-output"
                out.write_text("")
                env = {
                    **os.environ,
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "KIND": workload["kind"],
                    "GROUP": workload["group"],
                    "GPU_ARCH": workload.get("arch", "amd64"),
                    "BASE_SHA": base,
                    "MERGE_SHA": merge_sha,
                    "WORKLOAD": json.dumps(workload),
                    "GITHUB_OUTPUT": str(out),
                }
                proc = subprocess.run(["bash", ".github/workflows/gpu-ci/verify-group.sh"],
                                      cwd=root, env=env, capture_output=True, text=True)
                return proc, out.read_text()

            # 1a. Valid narrowed unit shims without targets (spark420 non-Suite helper -> unit-213-2 shim 420 only).
            m420_helper = commit_change(
                "tests/src/test/spark420/scala/example/S420Helper.scala",
                '/*** spark-rapids-shim-json-lines\n{"spark":["420"],"carryForward":"sameMinor"}\n'
                'spark-rapids-shim-json-lines ***/\npackage example\nobject S420Helper\n',
            )
            narrowed_row = {"kind": "unit", "group": "unit-213-2", "scala": "2.13",
                            "shims": [{"shim": "420", "unit-group": "scala213"}]}
            proc, out = run_verify(m420_helper, narrowed_row)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(out, "")

            # 1b. Valid narrowed unit shims WITH targeted versioned suite (spark420 S420Suite -> targets=["example.S420Suite"]).
            m420 = commit_change(
                "tests/src/test/spark420/scala/example/S420Suite.scala",
                '/*** spark-rapids-shim-json-lines\n{"spark":["420"],"carryForward":"sameMinor"}\n'
                'spark-rapids-shim-json-lines ***/\npackage example\nclass S420Suite extends AnyFunSuite {\n  test("a") { assert(true) }\n}\n',
            )
            narrowed_targeted_row = dict(narrowed_row, targets=["example.S420Suite"])
            proc, out = run_verify(m420, narrowed_targeted_row)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(out.strip(), 'targets=["example.S420Suite"]')

            # 2. Valid targeted suite emits targets to GITHUB_OUTPUT.
            m_suite = commit_change(suite_rel, suite_src.replace("1 == 1", "2 == 2"))
            targeted_row = {
                "kind": "unit", "group": "unit-213-1", "scala": "2.13",
                "shims": [{"shim": "401", "unit-group": "scala213"},
                          {"shim": "430", "unit-group": "scala213"}],
                "targets": ["example.VerifySuite"],
            }
            proc, out = run_verify(m_suite, targeted_row)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(out.strip(), 'targets=["example.VerifySuite"]')

            # 2b. PR adding a scala_suite_bases entry in impact-rules.json + matching suite passes verify-group.sh replay.
            git(root, "checkout", "-q", base)
            pr_rules = json.loads((root / ".github/workflows/gpu-ci/impact-rules.json").read_text())
            pr_rules["scala_suite_bases"].append("CustomLeafBase")
            (root / ".github/workflows/gpu-ci/impact-rules.json").write_text(json.dumps(pr_rules))
            custom_suite = "tests/src/test/scala/example/CustomBaseSuite.scala"
            (root / custom_suite).write_text(
                "package example\nclass CustomBaseSuite extends CustomLeafBase {\n"
                '  test("ok") { assert(true) }\n}\n'
            )
            git(root, "add", "--", ".github/workflows/gpu-ci/impact-rules.json", custom_suite)
            git(root, "commit", "-qm", "pr scala_suite_bases + CustomBaseSuite")
            m_pr_rules = git(root, "rev-parse", "HEAD")
            pr_targeted_row = {
                "kind": "unit", "group": "unit-213-1", "scala": "2.13",
                "shims": [{"shim": "401", "unit-group": "scala213"},
                          {"shim": "430", "unit-group": "scala213"}],
                "targets": ["example.CustomBaseSuite"],
            }
            proc, out = run_verify(m_pr_rules, pr_targeted_row)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(out.strip(), 'targets=["example.CustomBaseSuite"]')

            # 3. Spoofed / unverified narrowed shims fail verification.
            m_prod = commit_change("sql-plugin/src/main/scala/Product.scala", "object Product\n")
            for label, merge_sha, bad_row in (
                ("narrowed shims on full-coverage diff", m_prod, narrowed_row),
                ("missing targets on versioned suite diff", m420, narrowed_row),
                ("empty shims", m420_helper, dict(narrowed_row, shims=[])),
                ("duplicate shims", m420_helper, dict(narrowed_row, shims=[{"shim": "420", "unit-group": "scala213"}] * 2)),
                ("foreign shim from another group", m420_helper, dict(narrowed_row, shims=[{"shim": "330", "unit-group": "ut2"}])),
                ("spoofed target on full-coverage diff", m_prod, targeted_row),
            ):
                with self.subTest(label):
                    proc, _ = run_verify(merge_sha, bad_row)
                    self.assertNotEqual(proc.returncode, 0, f"expected failure for {label}")


class CheckReportsTest(unittest.TestCase):
    SCRIPT = Path(__file__).resolve().parents[1] / "gpu-ci" / "check-reports.py"
    WORKER = Path(__file__).resolve().parents[1] / "gpu-ci-worker.yml"

    @staticmethod
    def write_xml(directory, filename, classname, *, failed=False, skipped=False, raw=None):
        directory.mkdir(parents=True, exist_ok=True)
        if raw is not None:
            (directory / filename).write_text(raw)
            return
        body = '<failure message="boom"/>' if failed else ('<skipped/>' if skipped else "")
        failures = "1" if failed else "0"
        (directory / filename).write_text(
            f'<testsuite name="{classname}" tests="1" errors="0" failures="{failures}">'
            f'<testcase classname="{classname}" name="case1">{body}</testcase></testsuite>\n'
        )

    def run_check(self, cwd, runner_temp, *args):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "RUNNER_TEMP": str(runner_temp)}
        return subprocess.run([sys.executable, str(self.SCRIPT), *args],
                              cwd=cwd, env=env, capture_output=True, text=True)

    def test_stages_failed_upstream_sql_plugin_reports_when_tests_never_ran(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "repo"
            rtemp = Path(tmp).resolve() / "temp"
            rtemp.mkdir(parents=True)
            mod = root / "scala2.13" / "sql-plugin"
            mod.mkdir(parents=True)
            (mod / "pom.xml").write_text("<project/>\n")
            self.write_xml(mod / "target/spark401/surefire-reports", "TEST-ArmSuite.xml",
                           "com.nvidia.spark.rapids.ArmSuite", failed=True)

            proc = self.run_check(root, rtemp, "2.13", "401", "scala213")
            self.assertNotEqual(proc.returncode, 0)
            staged = rtemp / "unit-junit/spark401/modules/sql-plugin/TEST-ArmSuite.xml"
            self.assertTrue(staged.is_file(), f"expected staged upstream XML; stderr={proc.stderr}")
            self.assertIn('failures="1"', staged.read_text())

    def test_stages_classifierless_integration_tests_and_keeps_tests_evidence_mandatory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "repo"
            rtemp = Path(tmp).resolve() / "temp"
            rtemp.mkdir(parents=True)
            for rel, reports_sub, cls in (
                ("sql-plugin", "target/spark330/surefire-reports", "com.nvidia.spark.rapids.ArmSuite"),
                ("integration_tests", "target/surefire-reports", "com.nvidia.spark.rapids.functionsSuite"),
            ):
                mod = root / rel
                mod.mkdir(parents=True)
                (mod / "pom.xml").write_text("<project/>\n")
                self.write_xml(mod / reports_sub, f"TEST-{cls.rsplit('.', 1)[-1]}.xml", cls)

            # Passing upstream modules must never satisfy missing tests/ evidence.
            proc = self.run_check(root, rtemp, "2.12", "330", "ut2")
            self.assertNotEqual(proc.returncode, 0)
            self.assertTrue((rtemp / "unit-junit/spark330/modules/sql-plugin/TEST-ArmSuite.xml").is_file())
            self.assertTrue((rtemp / "unit-junit/spark330/modules/integration_tests/TEST-functionsSuite.xml").is_file())

            # Once tests/ also passes, full ut2 passes with all reports staged.
            self.write_xml(root / "tests/target/spark330/surefire-reports", "TEST-SampleSuite.xml",
                           "com.nvidia.spark.rapids.SampleSuite")
            proc = self.run_check(root, rtemp, "2.12", "330", "ut2")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((rtemp / "unit-junit/spark330/surefire-reports/TEST-SampleSuite.xml").is_file())

    def test_upstream_failure_suite_abort_or_invalid_xml_fails_even_when_tests_pass(self):
        for label, kwargs in (
            ("testcase failure", dict(failed=True)),
            ("suite-level error attr", dict(raw='<testsuite name="S" tests="0" errors="1" failures="0"/>')),
            ("mismatched testcase count", dict(
                raw='<testsuite name="S" tests="2" errors="0" failures="0"><testcase classname="S" name="t"/></testsuite>')),
            ("non-testsuite root", dict(raw='<bad/>')),
            ("malformed xml", dict(raw='<testsuite')),
        ):
            with self.subTest(label), TemporaryDirectory() as tmp:
                root = Path(tmp).resolve() / "repo"
                rtemp = Path(tmp).resolve() / "temp"
                rtemp.mkdir(parents=True)
                self.write_xml(root / "tests/target/spark340/surefire-reports", "TEST-OkSuite.xml",
                               "com.nvidia.spark.rapids.OkSuite")
                mod = root / "udf-compiler"
                mod.mkdir(parents=True)
                (mod / "pom.xml").write_text("<project/>\n")
                self.write_xml(mod / "target/spark340/surefire-reports", "TEST-OpcodeSuite.xml",
                               "com.nvidia.spark.rapids.OpcodeSuite", **kwargs)
                proc = self.run_check(root, rtemp, "2.12", "340", "ut2")
                self.assertNotEqual(proc.returncode, 0)
                self.assertTrue((rtemp / "unit-junit/spark340/modules/udf-compiler/TEST-OpcodeSuite.xml").is_file())

    def test_scala_and_shim_isolation_and_symlink_rejection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "repo"
            rtemp = Path(tmp).resolve() / "temp"
            rtemp.mkdir(parents=True)
            self.write_xml(root / "tests/target/spark340/surefire-reports", "TEST-OkSuite.xml",
                           "com.nvidia.spark.rapids.OkSuite")
            # Different Scala root and different shim must not be staged for 2.12 / 340.
            for rel, sub in (
                ("scala2.13/sql-plugin", "target/spark340/surefire-reports"),
                ("sql-plugin", "target/spark356/surefire-reports"),
            ):
                mod = root / rel
                mod.mkdir(parents=True)
                (mod / "pom.xml").write_text("<project/>\n")
                self.write_xml(mod / sub, "TEST-OtherSuite.xml", "com.nvidia.spark.rapids.OtherSuite", failed=True)

            proc = self.run_check(root, rtemp, "2.12", "340", "ut2")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse((rtemp / "unit-junit/spark340/modules").exists())

            # Symlinked upstream report directory must be rejected before rglob, even when empty.
            ext_dir = Path(tmp).resolve() / "ext_reports"
            ext_dir.mkdir()
            linked_mod = root / "udf-compiler"
            linked_mod.mkdir(parents=True)
            (linked_mod / "pom.xml").write_text("<project/>\n")
            (linked_mod / "target/spark340").mkdir(parents=True)
            (linked_mod / "target/spark340/surefire-reports").symlink_to(ext_dir)
            proc = self.run_check(root, rtemp, "2.12", "340", "ut2")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("linked JUnit report", proc.stderr)
            (linked_mod / "target/spark340/surefire-reports").unlink()

            # Symlinked upstream JUnit report file must be rejected.
            outside = Path(tmp).resolve() / "outside.xml"
            outside.write_text('<testsuite name="X" tests="1" errors="0" failures="0"><testcase classname="X" name="t"/></testsuite>')
            bad_dir = root / "sql-plugin/target/spark340/surefire-reports"
            bad_dir.mkdir(parents=True)
            (bad_dir / "TEST-Linked.xml").symlink_to(outside)
            proc = self.run_check(root, rtemp, "2.12", "340", "ut2")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("linked JUnit report", proc.stderr)

    def test_scala213_delta_and_targeted_skip_exit_code_preserved(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "repo"
            rtemp = Path(tmp).resolve() / "temp"
            rtemp.mkdir(parents=True)
            t401 = root / "scala2.13/tests/target/spark401"
            self.write_xml(t401 / "unit-reports", "TEST-Unit.xml", "com.nvidia.spark.rapids.UnitSuite")
            self.write_xml(t401 / "filecache-reports", "TEST-FC.xml",
                           "org.apache.spark.sql.rapids.filecache.FileCacheIntegrationSuite")
            self.write_xml(t401 / "surefire-reports", "TEST-D401.xml",
                           "org.apache.spark.sql.delta.rapids.DeltaRuntimeShimSuite")
            t411 = root / "scala2.13/tests/target/spark411/surefire-reports"
            self.write_xml(t411, "TEST-D411a.xml", "org.apache.spark.sql.delta.rapids.DeltaRuntimeShimSuite")
            self.write_xml(t411, "TEST-D411b.xml", "org.apache.spark.sql.delta.rapids.GpuDeletionVectorWriterSuite")
            sql_mod = root / "scala2.13/sql-plugin"
            sql_mod.mkdir(parents=True)
            (sql_mod / "pom.xml").write_text("<project/>\n")
            self.write_xml(sql_mod / "target/spark401/surefire-reports", "TEST-AllSkipped.xml",
                           "com.nvidia.spark.rapids.SkippedSuite", skipped=True)

            proc = self.run_check(root, rtemp, "2.13", "401", "scala213")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((rtemp / "unit-junit/spark401/modules/sql-plugin/TEST-AllSkipped.xml").is_file())

            # Targeted mode still returns 3 when all cases in selected suite are skipped.
            self.write_xml(root / "tests/target/spark330/surefire-reports", "TEST-Sel.xml",
                           "example.SelSuite", skipped=True)
            proc = self.run_check(root, rtemp, "2.12", "330", "ut1", "example.SelSuite")
            self.assertEqual(proc.returncode, 3, proc.stderr)

    def test_worker_upload_requires_files_on_success_and_warns_on_early_failure(self):
        text = self.WORKER.read_text()
        self.assertIn("if-no-files-found: ${{ steps.test.outcome == 'success' && 'error' || 'warn' }}", text)
