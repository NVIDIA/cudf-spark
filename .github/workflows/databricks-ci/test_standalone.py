# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import chdir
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
    import db_admission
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
        self.workflow_blob = "cea09dfa608774a84a4037e8dac2e0e60964ae88"
        self.requests = []
        self.now = 0
        self.waits = []
        self.addCleanup(patch.stopall)
        # Mock result links must never be written to the real runner's job summary.
        patch.dict(os.environ, {"GITHUB_SHA": self.sha}, clear=True).start()
        patch.object(db_result, "api", side_effect=self.get).start()
        patch.object(db_result, "confirm").start()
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
        if path.startswith(f"contents/{db_result.WORKFLOW}?ref="):
            return dict(type="file", path=db_result.WORKFLOW, sha=self.workflow_blob)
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

    def empty_jobs(self):
        select, cell = self.cell_jobs()
        self.jobs = [select, dict(cell, name="Lane ${{ matrix.group }} / Databricks", conclusion="skipped"), self.receipt]

    def admit(self, *groups):
        db_admission.wait_for_admission(self.parent, self.merge, "0110", "main", list(groups))

    def test_admission_starts_observers_when_last_workload_enters(self):
        _, first = self.cell_jobs()
        queued = dict(first, name=first["name"].replace("part1", "part2"), id=63,
                      status="queued", conclusion=None, steps=[])
        self.jobs.append(queued)
        groups = ("db-17.3-part1", "db-17.3-part2")
        def advance(delay):
            self.advance(delay)
            queued.update(status="in_progress", steps=[dict(first["steps"][1], status="in_progress", conclusion=None)])

        with (patch.dict(self.run, status="in_progress", conclusion=None), patch.object(db_result, "confirm") as confirm,
              patch.dict(first, conclusion="failure"), patch.dict(first["steps"][-1], conclusion="failure"),
              patch.object(db_result.time, "sleep", side_effect=advance)):
            self.admit(*groups)
            self.assertEqual(self.waits, [10])
            self.assertEqual(self.requests.count("actions/runs/50/attempts/1/jobs?per_page=100"), 2)
            confirm.assert_called_once()

    def test_admission_keeps_sibling_queued_on_isolated_teardown_only(self):
        _, cell = self.cell_jobs()
        groups = ["db-17.3-part1", "db-17.3-part2"]
        self.jobs.append(dict(cell, id=63, name=f"Lane {groups[1]} / Databricks / Cell",
                              status="queued", conclusion=None, steps=[]))
        revision = f"{self.merge} policy 0110 target main"
        running = dict(self.run, status="in_progress", conclusion=None)

        def observe():
            db_admission.admission_state(running, revision, lambda attempt: self.jobs, False, groups=groups)

        for outcome in ("cancelled", "timed_out"):
            with (self.subTest(outcome=outcome), patch.dict(cell, conclusion=outcome),
                  patch.dict(cell["steps"][-1], name="Clean up the cluster", conclusion=outcome)):
                with self.assertRaisesRegex(job_receipts.NotVisible, "job 63"):
                    observe()
                with patch.dict(cell["steps"][1], conclusion="failure"):
                    observe()  # A failed build releases the named observers immediately.

    def test_admission_exposes_failed_cell_or_qualified_selector_while_sibling_queued(self):
        select, first = self.cell_jobs()
        second = dict(first, name=first["name"].replace("part1", "part2"), id=63)
        self.jobs.append(second)
        groups = ("db-17.3-part1", "db-17.3-part2")
        with (patch.dict(self.run, status="in_progress", conclusion=None), patch.object(db_result, "confirm") as confirm,
              patch.dict(first, status="queued", conclusion=None, steps=[])):
            with patch.dict(second, status="in_progress", conclusion=None,
                            steps=[dict(second["steps"][0], conclusion="failure")]):
                self.admit(*groups)
            with patch.dict(second, status="completed", conclusion="cancelled", steps=[]):
                self.admit(*groups)
            self.jobs = [select]
            with patch.dict(select, conclusion="failure"), patch.dict(select["steps"][0], conclusion="failure"):
                self.admit(*groups)
                with patch.dict(select["steps"][0], name=f"Selected {self.sha} policy 0110 target main"), \
                        self.assertRaisesRegex(ValueError, "requested revision"):
                    self.admit(*groups)
            self.assertEqual(self.waits, [])
            self.assertEqual(confirm.call_count, 4)

    def test_admission_queue_deadline_and_empty_selection(self):
        self.admit()
        self.assertEqual(self.requests, [])
        _, first = self.cell_jobs()
        with (patch.dict(self.run, status="in_progress", conclusion=None),
              patch.dict(first, status="queued", conclusion=None, steps=[]),
              self.assertRaisesRegex(ValueError, "runs/50/attempts/1.*job 62")):
            self.admit("db-17.3-part1")
        self.assertLess(self.now, 345 * 60)
        self.assertGreaterEqual(self.now, 345 * 60 - 90)

    def test_admission_rejects_wrong_owner_or_copy(self):
        select, cell = self.cell_jobs()
        with (patch.object(db_result, "confirm"), patch.dict(select, head_sha=self.sha),
              self.assertRaisesRegex(ValueError, "another execution")):
            self.admit("db-17.3-part1")
        self.jobs.append(dict(cell, name=cell["name"].replace("17.3", "99.0"), head_sha=self.sha))
        with patch.object(db_result, "confirm"), patch.dict(cell, conclusion="failure"):
            for result in ("success", "failure"):
                with patch.dict(select, conclusion=result), self.assertRaisesRegex(ValueError, "mismatched Databricks lane"):
                    self.admit("db-17.3-part1")
        self.jobs.pop()
        with patch.object(db_result, "confirm", side_effect=ValueError("copy changed")), \
                self.assertRaisesRegex(ValueError, "copy changed"):
            self.admit("db-17.3-part1")

    def test_admission_selective_rerun_starts_before_second_workload_finishes(self):
        select, first = self.cell_jobs()
        second = dict(first, id=63, name=first["name"].replace("part1", "part2"))
        original = [select, first, second]
        # GitHub projects the original successful row under a new ID, with its old timestamps.
        carried = dict(first, run_attempt=2, id=70, steps=[], started_at="2026-12-02T00:00:10Z",
                       completed_at="2026-12-02T01:00:00Z")
        running = dict(second, run_attempt=2, id=71, status="in_progress", conclusion=None,
                       steps=[dict(second["steps"][1], status="in_progress", conclusion=None)])
        self.jobs = [carried, running]
        def get(path, *, timeout):
            if path == "actions/runs/50/attempts/1/jobs?per_page=100":
                return dict(total_count=len(original), jobs=original)
            return self.get(path, timeout=timeout)

        with (patch.object(db_result, "api", side_effect=get), patch.object(db_result, "confirm"),
              patch.dict(self.run, status="in_progress", conclusion=None, run_attempt=2)):
            self.admit("db-17.3-part1", "db-17.3-part2")
            self.jobs.append(dict(running, name=running["name"].replace("17.3", "99.0")))
            with self.assertRaisesRegex(ValueError, "mismatched Databricks lane"):
                self.admit("db-17.3-part1", "db-17.3-part2")
            self.assertEqual(self.waits, [])

    def cell_jobs(self):
        def step(name):
            return dict(name=name, status="completed", conclusion="success")

        selection = dict(self.receipt, id=61, name="select",
                         steps=[step(f"Selected {self.merge} policy 0110 target main")])
        cell = dict(self.receipt, id=62, name="Lane db-17.3-part1 / Databricks / Cell",
                    steps=list(map(step, ["Verify the selected revision", "Build and test on Databricks",
                                          "Confirm cluster cleanup"])))
        self.jobs = [selection, cell]
        return selection, cell

    def cell(self, group="db-17.3-part1"):
        db_result.wait_for_result(self.parent, self.merge, "0110", "main", cell=group)

    def finalize(self, *groups):
        db_result.wait_for_result(self.parent, self.merge, "0110", "main", finalize=list(groups))

    def test_owner_and_legacy_replacement_use_different_registrations(self):
        select, cell = self.cell_jobs()
        self.run["run_number"] = 8
        duplicate = dict(self.run, id=51, run_number=9)
        self.runs.append(duplicate)
        # Legacy #8 cancelled, replacement #9 ran. With explicit ownership #9 is a skipped duplicate.
        def get(path, *, timeout):
            if path == "actions/runs/51":
                return duplicate
            if path == "actions/runs/51/attempts/1/jobs?per_page=100":
                jobs = [dict(select, run_id=51), dict(cell, run_id=51, id=63)]
                return dict(jobs=jobs, total_count=2)
            return self.get(path, timeout=timeout)

        with (patch.object(db_result, "api", side_effect=get), patch.object(db_result, "confirm"),
              TemporaryDirectory() as directory, patch.dict(os.environ, GITHUB_STEP_SUMMARY=directory + "/summary")):
            with patch.dict(self.run, conclusion="cancelled"):
                self.cell()
                self.assertIn("runs/51/job/63", (Path(directory) / "summary").read_text())
            self.workflow_blob = "f" * 40
            with self.assertRaisesRegex(ValueError, "Identify the controller"):
                self.cell()  # Unknown workflow version is not a legacy replacement.
            for name in ("Identify the controller for this GPU run", "Verify the owned GPU request"):
                select["steps"].append(dict(name=name, status="completed", conclusion="success"))
            self.cell()
            self.assertIn("runs/50/job/62", (Path(directory) / "summary").read_text())
            with patch.dict(select["steps"][-1], conclusion="skipped"), self.assertRaisesRegex(ValueError, "skipped"):
                self.cell()

    def test_late_legacy_registration_keeps_completed_selection_and_rechecks_its_latest_attempt(self):
        selection, cell = self.cell_jobs()
        self.run.update(run_number=9, run_started_at="2026-12-03T00:00:00Z")
        self.receipt["completed_at"] = "2026-12-03T01:00:00Z"
        self.jobs.append(self.receipt)
        original = dict(self.run)
        original_jobs = [r.copy() for r in self.jobs]
        cancelled = dict(original, id=49, run_number=8, conclusion="cancelled")
        prior_cell = dict(cell, id=59, run_id=49, conclusion="cancelled",
                          steps=[dict(s, conclusion="skipped") for s in cell["steps"]])
        prior_rows = [dict(selection, run_id=49), prior_cell]
        late = dict(original, id=51, run_number=10, created_at="2026-12-03T01:00:01Z",
                    status="in_progress", conclusion=None)
        self.runs = [cancelled, self.run, late]

        def get(path, *, timeout):
            if path == "actions/runs/49/attempts/1/jobs?per_page=100":
                return dict(total_count=len(prior_rows), jobs=prior_rows)
            if path == "actions/runs/50/attempts/1":
                return original
            if path == "actions/runs/50/attempts/1/jobs?per_page=100":
                return dict(total_count=len(original_jobs), jobs=original_jobs)
            if path == "actions/runs/51":
                return late
            if path == "actions/runs/51/attempts/1/jobs?per_page=100":
                rows = [dict(r, run_id=51) for r in original_jobs]
                rows[1] = dict(rows[1], conclusion="failure", steps=[dict(cell["steps"][1], conclusion="failure")])
                return dict(total_count=len(rows), jobs=rows)
            return self.get(path, timeout=timeout)

        group = "db-17.3-part1"
        with patch.object(db_result, "api", side_effect=get):
            self.finalize(group)
            self.assertEqual(self.waits, [])
            self.assertEqual(sum("workflows/29/runs?" in req for req in self.requests), 1)
            for outcome in ("failure", "timed_out"):
                with (self.subTest(outcome=outcome), patch.dict(prior_cell["steps"][1], conclusion=outcome),
                      self.assertRaisesRegex(ValueError, f"runs/49/job/59.*Build and test on Databricks: {outcome}")):
                    self.finalize(group)
            for build in ("cancelled", "success"):
                with (patch.dict(prior_cell["steps"][1], conclusion=build),
                      patch.dict(prior_cell["steps"][-1], conclusion="failure")):
                    self.finalize(group)  # Cleanup is not a product failure.
            with patch.dict(prior_cell, steps=[], runner_id=0):
                self.finalize(group)  # GitHub cancelled this job before assigning a runner.
            with patch.dict(prior_cell, steps=[], runner_id=123), self.assertRaisesRegex(ValueError, "missing step"):
                self.finalize(group)
            with (patch.dict(prior_rows[0], conclusion="cancelled"),
                  patch.dict(prior_cell, name="Lane ${{ matrix.group }} / Databricks", conclusion="skipped", steps=[])):
                self.finalize(group)  # The initial selector was cancelled before it scheduled any cell.
            with patch.dict(prior_cell, run_id=51), self.assertRaisesRegex(ValueError, "mismatched jobs"):
                self.finalize(group)
            with patch.dict(prior_cell, run_attempt=2), self.assertRaisesRegex(ValueError, "mismatched jobs"):
                self.finalize(group)
            with patch.dict(prior_cell, head_sha=self.sha), self.assertRaisesRegex(ValueError, "Ambiguous selection"):
                self.finalize(group)
            with patch.dict(late, run_number=11):
                with self.assertRaisesRegex(ValueError, "runs/51/job/62"):
                    self.finalize(group)  # Unknown intervening registration.
                other_parent = dict(late, id=52, run_number=10, display_title="Databricks for GPU 41")
                with patch.object(self, "runs", [*self.runs, other_parent]):
                    self.finalize(group)
            with patch.dict(original_jobs[-1], head_sha=self.sha), self.assertRaisesRegex(ValueError, "Historical"):
                self.finalize(group)
            with self.assertRaisesRegex(ValueError, "Unexpected Databricks selection"):
                self.finalize("db-17.3-part2")
            for registered in ("2026-12-03T00:59:59Z", original_jobs[-1]["completed_at"]):
                with (self.subTest(registered=registered), patch.dict(late, created_at=registered),
                      self.assertRaisesRegex(ValueError, "runs/51/job/62: Build and test on Databricks: failure")):
                    self.finalize(group)
            # A failed manual retry of the completed controller must supersede its first pass.
            self.run.update(run_attempt=2, run_started_at="2026-12-03T02:00:00Z", conclusion="failure")
            self.jobs = [dict(cell, run_attempt=2, conclusion="failure",
                              steps=[dict(cell["steps"][1], conclusion="failure")])]
            with self.assertRaisesRegex(ValueError, "runs/50/job/62: Build and test on Databricks: failure"):
                self.finalize(group)

    def owned_registrations(self, listings, *, election="success"):
        """Model independent visibility of an elected owner and a later registration."""
        self.workflow_blob = "f" * 40
        select, cell = self.cell_jobs()
        identify = dict(name="Identify the controller for this GPU run", status="completed", conclusion="success")
        verify = dict(identify, name="Verify the owned GPU request")
        select["steps"] = [identify, verify, *select["steps"]]
        duplicate = dict(self.run, id=51, run_number=8, conclusion=election)
        by_id = {50: self.run, 51: duplicate}
        duplicate_select = dict(select, id=71, run_id=51, conclusion=election, steps=[
            dict(identify, conclusion=election), dict(verify, conclusion="skipped"),
            dict(verify, name="Selected  policy  target ", conclusion="skipped")])
        skipped_lane = dict(cell, id=72, run_id=51, name="Lane ${{ matrix.group }} / Databricks",
                            conclusion="skipped", steps=[])
        skipped_result = dict(self.receipt, id=73, run_id=51, name="Databricks result  policy  target ",
                              conclusion="skipped", steps=[])
        pages = iter(listings)

        def get(path, *, timeout):
            if path.startswith("actions/workflows/29/runs?"):
                rows = [by_id[i] for i in next(pages, listings[-1])]
                return dict(workflow_runs=rows, total_count=len(rows))
            if path == "actions/runs/51":
                return duplicate
            if path == "actions/runs/51/attempts/1/jobs?per_page=100":
                return dict(jobs=[duplicate_select, skipped_lane, skipped_result], total_count=3)
            return self.get(path, timeout=timeout)

        return patch.object(db_result, "api", side_effect=get)

    def test_owned_observer_finds_earlier_owner_after_duplicate_only_listings(self):
        for sightings in (1, 2):
            with (self.subTest(sightings=sightings),
                  self.owned_registrations([[51]] * sightings + [[51, 50]]),
                  TemporaryDirectory() as directory,
                  patch.dict(os.environ, GITHUB_STEP_SUMMARY=directory + "/summary")):
                self.cell()
                self.assertIn("runs/50/job/62)", (Path(directory) / "summary").read_text())

    def test_owned_observer_keeps_verified_owner_when_only_duplicate_is_listed(self):
        with (self.owned_registrations([[50], [51], [51, 50]]), TemporaryDirectory() as directory,
              patch.dict(os.environ, GITHUB_STEP_SUMMARY=directory + "/summary"),
              patch("builtins.print", wraps=print) as output):
            self.cell()
            self.assertIn("runs/50/job/62)", (Path(directory) / "summary").read_text())
            self.assertFalse(any(str(call.args[0]).startswith("Databricks workflow run 51:")
                                 for call in output.call_args_list))

    def test_owned_admission_with_only_a_skipped_duplicate_waits_and_fails_closed(self):
        with self.owned_registrations([[51]]), self.assertRaises(ValueError):
            self.admit("db-17.3-part1")
        self.assertGreater(self.now, 0)
        self.assertLessEqual(self.now, 345 * 60)

    def test_failed_election_on_duplicate_recovers_earlier_owner(self):
        with (self.owned_registrations([[51], [51], [51, 50]], election="failure"),
              TemporaryDirectory() as directory,
              patch.dict(os.environ, GITHUB_STEP_SUMMARY=directory + "/summary")):
            self.cell()
            self.assertIn("runs/50/job/62)", (Path(directory) / "summary").read_text())

    def test_failed_election_without_earlier_owner_preserves_failure(self):
        with (self.owned_registrations([[51]], election="failure"),
              self.assertRaisesRegex(ValueError, r"runs/51/attempts/1.*Identify the controller.*failure")):
            self.cell()
        self.assertGreater(self.now, 0)
        self.assertLessEqual(self.now, 5 * 60)

    def test_finalizer_checks_exact_matrix_and_accepts_only_attributable_cleanup(self):
        _, cell = self.cell_jobs()
        groups = ("db-17.3-part1", "db-17.3-part2", "db-18.3-part1", "db-18.3-part2")
        for i, group in enumerate(groups[1:], 1):
            self.jobs.append(dict(cell, id=cell["id"] + i, name=f"Lane {group} / Databricks / Cell"))
        with patch.object(db_result, "confirm"):
            with (patch.dict(self.run, status="in_progress", conclusion=None),
                  patch.dict(cell, status="in_progress", conclusion=None),
                  patch.dict(cell["steps"][-1], status="in_progress", conclusion=None)):
                self.finalize(*groups)
                self.assertEqual(self.waits, [])  # Workload passed; no wait for cleanup or controller join.
                with self.assertRaisesRegex(ValueError, "Unexpected Databricks selection"):
                    self.finalize(groups[0])
                with self.assertRaisesRegex(ValueError, "empty selection"):
                    self.finalize()
            with patch.dict(self.run, conclusion="failure"), self.assertRaisesRegex(ValueError, "cleanup-only explanation"):
                self.finalize(*groups)
            failed_join = dict(self.receipt, conclusion="failure",
                               steps=[dict(name="Confirm Databricks receipts", status="completed", conclusion="failure")])
            self.jobs.append(failed_join)
            with (patch.dict(self.run, conclusion="failure"), patch.dict(cell, conclusion="failure"),
                  patch.dict(cell["steps"][-1], conclusion="failure")):
                self.finalize(*groups)
                with patch.dict(cell["steps"][1], conclusion="failure"), self.assertRaisesRegex(ValueError, "Build and test"):
                    self.finalize(*groups)
                with patch.dict(failed_join["steps"][0], name="Checkout"), self.assertRaisesRegex(ValueError, "not isolated"):
                    self.finalize(*groups)

    def test_finalizer_no_work_requires_placeholder_and_qualified_result(self):
        select, cell = self.cell_jobs()
        placeholder = dict(cell, name="Lane ${{ matrix.group }} / Databricks", conclusion="skipped")
        self.jobs = [select, placeholder, self.receipt]
        with patch.object(db_result, "confirm"):
            self.finalize()
            for row, changes in [(self.receipt["steps"][0], dict(conclusion="skipped")),
                                 (placeholder, dict(conclusion="success")), (select, dict(conclusion="skipped"))]:
                with patch.dict(row, changes), self.assertRaises(ValueError):
                    self.finalize()
            self.jobs.remove(placeholder)
            with self.assertRaisesRegex(ValueError, "No skipped empty"):
                self.finalize()
            self.assertEqual(self.waits, [2, 2])

    def test_actual_and_continued_teardown_outcomes_require_a_passing_workload(self):
        _, cell = self.cell_jobs()
        setup, build, confirmed = cell["steps"]
        cleanup = dict(confirmed, name="Clean up the cluster")
        warning = dict(confirmed, name="Report unconfirmed cluster cleanup")
        cell["steps"] = [setup, build, cleanup, confirmed, warning]
        with patch.dict(confirmed, conclusion="skipped"):
            # A continued failure appears as step success; only the protected warning says what happened.
            self.assertTrue(db_result.workload_receipt(cell))
            with patch.dict(warning, conclusion="skipped"):
                self.assertFalse(db_result.workload_receipt(cell))
            for result in ("cancelled", "failure", "timed_out"):
                with self.subTest(result=result), patch.dict(cell, conclusion=result), patch.dict(cleanup, conclusion=result):
                    self.assertTrue(db_result.workload_receipt(cell))
                    for conclusion in ("failure", "skipped", "cancelled"):
                        with patch.dict(build, conclusion=conclusion), self.assertRaisesRegex(ValueError, "Build and test"):
                            db_result.workload_receipt(cell)
                    with patch.dict(setup, conclusion="skipped"), self.assertRaisesRegex(ValueError, "Verify the selected"):
                        db_result.workload_receipt(cell)
                    with patch.dict(cell, steps=cell["steps"][1:]), self.assertRaisesRegex(ValueError, "missing step"):
                        db_result.workload_receipt(cell)
                    with patch.dict(warning, conclusion="failure"), self.assertRaisesRegex(ValueError, "Report unconfirmed"):
                        db_result.workload_receipt(cell)
            with patch.dict(cell, conclusion="cancelled"), patch.dict(cleanup, conclusion="failure"), \
                    self.assertRaisesRegex(ValueError, "No teardown step explains cancelled"):
                db_result.workload_receipt(cell)

    def test_cancelled_controller_requires_every_workload_and_an_explained_join(self):
        _, cell = self.cell_jobs()
        other = dict(cell, id=63, name=cell["name"].replace("part1", "part2"), steps=[s.copy() for s in cell["steps"]])
        cleanup = dict(cell["steps"][-1], name="Clean up the cluster", conclusion="cancelled")
        cell.update(conclusion="cancelled", steps=[*cell["steps"][:2], cleanup])
        join = dict(self.receipt, conclusion="failure", steps=[dict(self.receipt["steps"][0], conclusion="failure")])
        self.jobs.extend([other, join])
        groups = ["db-17.3-part1", "db-17.3-part2"]
        with patch.dict(self.run, conclusion="cancelled"):
            self.finalize(*groups)
            with patch.dict(other["steps"][1], conclusion="skipped"), self.assertRaisesRegex(ValueError, "Build and test"):
                self.finalize(*groups)
            with patch.dict(join["steps"][0], conclusion="cancelled"), self.assertRaisesRegex(ValueError, "not isolated"):
                self.finalize(*groups)
            with patch.dict(cell, conclusion="failure"), self.assertRaisesRegex(ValueError, "cleanup-only explanation"):
                self.finalize(*groups)
            self.jobs.append(dict(join, name="Unrelated job", id=99, conclusion="cancelled"))
            with self.assertRaisesRegex(ValueError, "not isolated"):
                self.finalize(*groups)

    def test_finalize_row_shape(self):
        row = dict(kind="databricks", runtime="17.3", mode="CI_PART1", group="db-17.3-part1")
        self.assertEqual(db_result.matrix_groups(json.dumps({"include": [row]})), [row["group"]])
        self.assertEqual(db_result.matrix_groups('{"include":[]}'), [])
        for invalid in ({}, {"include": [None]}, {"include": [{}]}, {"include": [row, row]},
                        {"include": [dict(row, mode="CI_PART2")]}):
            with self.assertRaises(ValueError):
                db_result.matrix_groups(json.dumps(invalid))

    def test_empty_plan_waits_for_real_protected_result(self):
        select, cell = self.cell_jobs()
        placeholder = dict(cell, name="Lane ${{ matrix.group }} / Databricks", conclusion="skipped")
        self.jobs = [select, placeholder, self.receipt]
        def get(path, *, timeout):
            result = self.get(path, timeout=timeout)
            if path == "actions/runs/50" and self.requests.count(path) == 1:
                return dict(self.run, status="in_progress", conclusion=None)
            return result
        with patch.object(db_result, "api", side_effect=get), patch.object(db_result, "confirm"):
            self.finalize()
            self.assertEqual(self.waits, [10])

    def test_cells_expose_own_job_without_waiting_for_siblings(self):
        _, cell = self.cell_jobs()
        self.jobs.append(dict(cell, id=63, name=cell["name"].replace("part1", "part2"),
                              status="in_progress", conclusion=None))
        with (patch.object(db_result, "confirm") as confirm, TemporaryDirectory() as directory,
              patch.dict(os.environ, GITHUB_STEP_SUMMARY=directory + "/summary"),
              patch.dict(self.run, status="in_progress", conclusion=None)):
            self.cell()
            self.assertIn("/actions/runs/50/job/62)", (Path(directory) / "summary").read_text())
            # Surface the product failure while this cell is cleaning up and the sibling is still running.
            with (patch.dict(cell, status="in_progress", conclusion=None),
                  patch.dict(cell["steps"][1], conclusion="failure"),
                  patch.dict(cell["steps"][2], status="in_progress", conclusion=None),
                  self.assertRaisesRegex(ValueError, "runs/50/job/62: Build and test on Databricks: failure")):
                self.cell()
            self.assertEqual(confirm.call_count, 2)
            self.assertEqual(self.waits, [])

    def test_cell_identity_selection_and_cleanup(self):
        select, cell = self.cell_jobs()
        with patch.object(db_result, "confirm"):
            for row, changes in [(cell, dict(head_sha=self.sha)), (cell, dict(id=True)), (cell, dict(run_id=999)),
                                 (select["steps"][0], dict(name=f"Selected {self.sha} policy 0110 target main")),
                                 (select["steps"][0], dict(name=f"Selected {self.merge} policy 0110 target release/26.12")),
                                 (select["steps"][0], dict(name=f"Selected {self.merge} policy 0000 target main")),
                                 (cell["steps"][0], dict(conclusion="skipped")), (cell["steps"][1], dict(conclusion="skipped")),
                                 (cell, dict(steps=cell["steps"][:1])), (cell, dict(conclusion="cancelled"))]:
                with self.subTest(changes=changes), patch.dict(row, changes), self.assertRaises(ValueError):
                    self.cell()
            self.jobs.append(cell.copy())
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                self.cell()
            self.jobs.pop()
            with self.assertRaisesRegex(ValueError, "No executed Lane db-18.3-part2"):
                self.cell("db-18.3-part2")
        with patch.object(db_result, "confirm", side_effect=ValueError("copied branch advanced")), \
                self.assertRaisesRegex(ValueError, "copied branch advanced"):
            self.cell()
        self.requests.clear()
        with self.assertRaisesRegex(ValueError, "Invalid Databricks cell"):
            self.cell("db-18.3-part2/other")
        self.assertEqual(self.requests, [])

    def test_cell_metadata_lag_after_controller_completed(self):
        self.cell_jobs()
        path = "actions/runs/50/attempts/1/jobs?per_page=100"

        def get(endpoint, *, timeout):
            data = self.get(endpoint, timeout=timeout)
            if endpoint == path and self.requests.count(path) < 3:
                return dict(total_count=1, jobs=self.jobs[:1])
            return data

        with patch.object(db_result, "api", side_effect=get), patch.object(db_result, "confirm"):
            self.cell()
        self.assertEqual(self.waits, [2, 2])

    def test_cancelled_cell_uses_replacement_job_not_superseded_link(self):
        select, cell = self.cell_jobs()
        old = dict(self.run, id=49, run_number=6, status="in_progress", conclusion=None)
        old_jobs = [dict(select, run_id=49), dict(cell, id=59, run_id=49, conclusion="cancelled")]
        listings = [[old], [old], [dict(old, status="completed", conclusion="cancelled"), self.run]]

        def get(path, *, timeout):
            if path.startswith("actions/workflows/29/runs?") and listings:
                runs = listings.pop(0)
                return dict(total_count=len(runs), workflow_runs=runs)
            if path == "actions/runs/49":
                return old
            if path == "actions/runs/49/attempts/1/jobs?per_page=100":
                return dict(jobs=old_jobs, total_count=2)
            return self.get(path, timeout=timeout)

        with (patch.object(db_result, "api", side_effect=get), patch.object(db_result, "confirm"),
              TemporaryDirectory() as directory, patch.dict(os.environ, GITHUB_STEP_SUMMARY=directory + "/summary")):
            self.cell()
            self.assertEqual(self.waits, [4])
            self.assertIn("/runs/50/job/62)", (Path(directory) / "summary").read_text())

    def test_cell_partial_rerun_qualified_history_and_fresh_selection_barrier(self):
        previous = list(self.cell_jobs())
        self.run["run_attempt"] = 2
        current_result = dict(self.receipt, run_attempt=2, started_at="2026-12-03T00:00:10Z", completed_at="2026-12-03T00:01:00Z")
        self.jobs = [current_result]

        def get(path, *, timeout):
            if path == "actions/runs/50/attempts/1/jobs?per_page=100":
                return dict(total_count=len(previous), jobs=previous)
            return self.get(path, timeout=timeout)

        with patch.object(db_result, "api", side_effect=get), patch.object(db_result, "confirm"):
            self.cell()  # Current aggregate proves all cells; link to the actual execution in attempt 1.
            self.jobs.append(dict(previous[0], run_attempt=2, started_at=current_result["started_at"],
                                  completed_at=current_result["completed_at"]))
            with self.assertRaisesRegex(ValueError, "No executed"):
                self.cell()  # Never reuse a cell from before a new selection.
            self.jobs[1] = dict(previous[1], run_attempt=2, status="completed", conclusion="failure")
            with self.assertRaisesRegex(ValueError, "completed / failure"):
                self.cell()  # Never hide a new failure with an old pass.
            self.jobs = [current_result]
            with patch.dict(current_result, steps=[]), self.assertRaisesRegex(ValueError, "Confirm Databricks receipts"):
                self.cell()
            carried = dict(previous[1], run_attempt=2, id=73, started_at="2026-12-02T00:00:10Z",
                           completed_at="2026-12-02T00:01:00Z", steps=[])
            self.jobs = [dict(current_result, conclusion="failure"), carried]
            with patch.dict(self.run, conclusion="failure"):
                self.cell()  # A failed sibling does not erase this cell's proven earlier execution.
                self.jobs.pop()
                with self.assertRaisesRegex(ValueError, "No visible Lane"):
                    self.cell()  # Missing alone is not evidence of an inherited success.
            sibling = dict(previous[1], name="Lane db-17.3-part2 / Databricks / Cell", id=75)
            previous.append(sibling)
            self.jobs = [carried, dict(sibling, id=76, run_attempt=2, status="in_progress", conclusion=None,
                                      steps=sibling["steps"][:-1] + [dict(name="Confirm cluster cleanup",
                                                                         status="in_progress", conclusion=None)])]
            with patch.dict(self.run, status="in_progress", conclusion=None):
                self.waits.clear()
                self.finalize("db-17.3-part1", "db-17.3-part2")
                self.assertEqual(self.waits, [])  # Proven prior pass and current successful workload; no wait for teardown.

    def test_success_requires_trusted_receipt_even_with_no_cells(self):
        self.empty_jobs()
        self.finalize()  # The protected workflow proves its own no-impact decision.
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
                self.finalize()
        for name in ("Databricks for GPU 41", "Databricks already scheduled"):
            with patch.dict(self.run, display_title=name), self.assertRaisesRegex(ValueError, "No unique"):
                self.finalize()

    def test_gpu_rerun_uses_latest_db_attempt_and_rejects_inherited_job(self):
        self.empty_jobs()
        self.run["run_attempt"] = 2
        for row in self.jobs:
            row.update(run_attempt=2, started_at="2026-12-03T00:00:15Z", completed_at="2026-12-03T00:00:31Z")
        self.finalize()
        with patch.dict(self.receipt, started_at="2026-12-02T00:01:00Z", completed_at="2026-12-02T00:01:15Z"), \
                self.assertRaisesRegex(ValueError, "No empty-matrix aggregate receipt"):
            self.finalize()
        self.assertNotIn("actions/runs/50/attempts/1/jobs?per_page=100", self.requests)

    def test_pending_controller_and_rerun_during_receipt_read(self):
        self.empty_jobs()
        sequence = [dict(self.run, status="in_progress", conclusion=None), self.run, self.run]
        rerun = dict(self.run, run_attempt=2, conclusion="failure")

        def get(path, *, timeout):
            if path == "actions/runs/50":
                return sequence.pop(0)
            if path == "actions/runs/50/attempts/2/jobs?per_page=100":
                jobs = [dict(r, run_attempt=2, started_at="2026-12-03T00:00:15Z",
                             completed_at="2026-12-03T00:00:31Z") for r in self.jobs]
                return dict(total_count=len(jobs), jobs=jobs)
            return self.get(path, timeout=timeout)

        with patch.object(db_result, "api", side_effect=get):
            self.finalize()
            self.assertEqual(self.waits, [10])
            sequence.extend([self.run, rerun, rerun, rerun])
            with self.assertRaisesRegex(ValueError, "attempts/2: Databricks empty-matrix controller: completed / failure"):
                self.finalize()
            self.assertEqual(sequence, [])
        with patch.object(db_result, "api", side_effect=PermissionError("HTTP 403")) as denied, \
                self.assertRaises(PermissionError):
            self.finalize()
        denied.assert_called_once()

    def test_carried_native_job_cannot_hide_new_db_failure_on_gpu_rerun(self):
        self.empty_jobs()
        with TemporaryDirectory() as directory, patch.dict(os.environ, GITHUB_STEP_SUMMARY=directory + "/summary"):
            self.finalize()
            self.assertIn("/actions/runs/50)", (Path(directory) / "summary").read_text())
        for row in self.jobs:
            row.update(run_attempt=2, started_at="2026-12-03T00:00:15Z", completed_at="2026-12-03T00:00:31Z")
        with patch.dict(self.run, run_attempt=2, conclusion="failure"), self.assertRaisesRegex(ValueError, "failure"):
            self.finalize()
        self.assertEqual(self.waits, [])

    def test_no_borrowing_pass_from_a_duplicate_or_unrelated_controller(self):
        self.empty_jobs()
        older = dict(self.run, id=49, run_number=6, conclusion="cancelled")
        self.runs.insert(0, older)
        self.finalize()
        with patch.dict(older, conclusion="success"):
            self.finalize()  # Two no-impact controllers can both finish before either is superseded.
            for state in ("failure", "cancelled", "timed_out"):
                with patch.dict(self.run, conclusion=state), self.assertRaisesRegex(ValueError, f"completed / {state}"):
                    self.finalize()
        with patch.dict(older, conclusion="failure"), self.assertRaisesRegex(ValueError, "Conflicting"):
            self.finalize()
        self.runs.clear()
        start = self.now
        with self.assertRaisesRegex(ValueError, "No unique"):
            self.finalize()
        self.assertLessEqual(self.now - start, 5 * 60)

    def test_replacement_after_first_listing_is_observed_before_concluding(self):
        self.empty_jobs()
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
                    return dict(jobs=[dict(row, run_id=49) for row in self.jobs], total_count=len(self.jobs))
                return self.get(path, timeout=timeout)

            with (self.subTest(conclusion=conclusion), TemporaryDirectory() as directory,
                  patch.dict(os.environ, GITHUB_STEP_SUMMARY=directory + "/summary"),
                  patch.object(db_result, "api", side_effect=get), patch.dict(self.run, conclusion="failure")):
                with self.assertRaisesRegex(ValueError, "runs/50/attempts/1"):
                    self.finalize()
                self.assertEqual((Path(directory) / "summary").read_text().splitlines(), [
                    "[Databricks workflow run 50](https://github.com/NVIDIA/cudf-spark/actions/runs/50)"])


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
                  self.assertRaisesRegex(ValueError, "after 3 startup checks.*queued")):
                check()
        for status in ("queued", "requested", "pending", "waiting"):
            with (self.subTest(status=status), patch.dict(self.parent, status=status),
                  patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_RUN_ID="41", GITHUB_RUN_ATTEMPT="1"),
                  patch.object(standalone.time, "sleep"),
                  self.assertRaisesRegex(ValueError, f"after 3 startup checks.*{status}")):
                standalone.validate(self.inputs, "40", "2")
        self.receipts.assert_not_called()

    def test_worker_cannot_skip_denied_latest_run_lookup(self):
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

    def gate(self, rows, lane, *, plan_result="success", selected_at=1, db_result="skipped", db=()):
        plan = {"result": plan_result, "outputs": {"head": self.head, "merge": self.merge, "base": self.base,
                "policy": "0011", "branch": "main", "number": "8",
                "matrix": json.dumps({"include": rows}), "db_matrix": json.dumps({"include": db}),
                "attempt": str(selected_at)}}
        with patch.dict(os.environ, PLAN=json.dumps(plan), LANE_RESULT=lane, DB_RESULT=db_result):
            copied.result()

    def test_gpu_gate_requires_db_even_with_no_standalone_lanes(self):
        db = [dict(kind="databricks", runtime="99.1", mode="CI_PART1", group="db-99.1-part1")]
        for result in ("failure", "cancelled", "skipped", ""):
            with self.subTest(result=result), self.assertRaisesRegex(ValueError, "Databricks CI did not pass"):
                self.gate([], "skipped", db_result=result, db=db)
        with self.assertRaisesRegex(ValueError, "Databricks CI did not pass"):
            self.gate([], "skipped", db_result="success")
        step = dict(name="Confirm Databricks cell build and tests", status="completed", conclusion="success")
        job = dict(self.selector, name="Databricks 99.1 / CI_PART1", steps=[step])
        self.data["actions/runs/40/attempts/2/jobs?per_page=100"] = {"total_count": 1, "jobs": [job]}
        self.gate([], "skipped", db_result="success", db=db)
        with patch.dict(step, conclusion="skipped"), self.assertRaisesRegex(ValueError, "passing execution"):
            self.gate([], "skipped", db_result="success", db=db)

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
                                         {"matrix": '{"include":[]}', "db_matrix": '{"include":[]}'})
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
        with (patch.dict(os.environ, REVISION=json.dumps(rev)), patch.object(copied, "standalone_rows", return_value=[self.row]),
              patch.object(copied, "databricks_rows", return_value=[]), patch.object(copied, "output") as emit):
            copied.select()
        self.assertEqual({key: json.loads(value) for key, value in emit.call_args.kwargs.items()},
                         {"matrix": {"include": [self.row]}, "db_matrix": {"include": []}})
        self.receipts.assert_not_called()

    def test_copied_db_matrix_uses_trusted_rules_and_pinned_runtime_metadata(self):
        repo = Path(__file__).resolve().parents[3]
        with TemporaryDirectory() as tmp, chdir(tmp), patch.dict(os.environ, PATH=os.defpath):
            Path("db-control").symlink_to(repo, target_is_directory=True)
            subprocess.run(["git", "clone", "--quiet", "--shared", "--no-checkout", str(repo), "candidate"], check=True)

            def git(*args):
                return subprocess.check_output(["git", "-C", "candidate", "-c", "user.name=Fixture", "-c",
                                                "user.email=ci@example.invalid", *args], text=True).strip()

            base = git("rev-parse", "HEAD")
            git("read-tree", base)
            Path("candidate/README.md").write_text("Docs only\n")
            git("add", "README.md")
            tree = git("write-tree")
            head = git("commit-tree", tree, "-p", base, "-m", "docs")
            merge = git("commit-tree", tree, "-p", base, "-p", head, "-m", "merge")
            # A copied PR must not get to select its own cluster rules.
            untrusted = Path("candidate/.github/workflows/databricks-ci/source.py")
            untrusted.parent.mkdir(parents=True)
            untrusted.write_text("raise AssertionError('executed candidate selector')\n")
            policy = sys.modules["source"].title_policy

            def matrix(title, branch="main"):
                rev = dict(base=base, head=head, merge=merge, branch=branch, checkout="true",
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
            floor = json.loads((repo / ".github/gpu-ci-suites.json").read_text())["minimum_release"]
            self.assertEqual(matrix("docs"), [])
            self.assertEqual(matrix("docs [databricks] [reduced-it]"), expected)
            self.assertEqual(matrix("[Databricks]", f"release/{floor}"), expected)
            self.assertEqual(matrix("[databricks]", "release/00.01"), [])
            self.assertEqual(matrix("[skip ci] [databricks]"), [])
            self.receipts.assert_not_called()

    def test_main_advancing_after_selection_does_not_invalidate_work(self):
        """Keep the tested merge even if GitHub has refreshed, or is rebuilding, its synthetic merge."""
        for current_merge in (self.merge, "e" * 40, None):
            with (self.subTest(current_merge=current_merge), patch.dict(self.pr["base"], sha="f" * 40),
                  patch.dict(self.pr, merge_commit_sha=current_merge, mergeable=None)):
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
