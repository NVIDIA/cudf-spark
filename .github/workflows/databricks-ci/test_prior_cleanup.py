# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("prior_cleanup", Path(__file__).with_name("prior-cleanup.py"))
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

CELL = "Databricks 17.3 / CI_PART1 / Cell"
BRANCH, HEAD = "pull-request/7", "a" * 40
START = "2025-01-01T00:00:00Z"
END = "2025-01-01T01:00:00Z"
LATER = "2025-01-01T02:00:00Z"


def job(run=1, attempt=1, name=CELL, outcome="failure", steps=()):
    return {"id": 123, "name": name, "run_id": run, "run_attempt": attempt, "head_sha": HEAD, "status": "completed",
            "conclusion": outcome, "started_at": START, "completed_at": END, "steps": list(steps)}


def step(name, outcome):
    return {"name": name, "status": "completed", "conclusion": outcome, "started_at": LATER, "completed_at": LATER}


def preflight_steps():
    """Model the Actions steps when every workspace preflight failed before allocation."""
    return [step(guard.BUILD, "failure"), step("Clean up the cluster", "success"),
            step("Confirm cluster cleanup", "success"), step(guard.REMOVAL, "skipped"),
            step(guard.PREFLIGHT, "success"), step("Report unconfirmed cluster cleanup", "skipped")]


def listing(*rows):
    return {"total_count": len(rows), "jobs": list(rows)}


class PriorCleanupTest(unittest.TestCase):
    def setUp(self):
        ref = {"full_name": guard.REPO}
        self.current = {"id": 1, "run_attempt": 2, "status": "in_progress", "conclusion": None, "repository": ref,
                        "path": guard.NATIVE_WORKFLOW, "event": "push", "head_sha": HEAD}
        self.current.update(head_branch=BRANCH, head_repository=ref, actor={"login": "copy-pr-bot[bot]"})
        self.prior = dict(self.current, run_attempt=1, status="completed", conclusion="failure",
                          run_started_at=START, updated_at=END)
        self.steps = [step(guard.BUILD, "failure"), step(guard.REMOVAL, "success")]
        self.history = "actions/runs/1/attempts/1/jobs?per_page=100"
        self.data = {"actions/runs/1": self.current, self.history: listing(job(steps=self.steps)),
                     "actions/runs/1/attempts/1": self.prior}

    def verify(self, attempt=2):
        return guard.verify(self.data.__getitem__, 1, attempt, "17.3", "CI_PART1", BRANCH, HEAD)

    def test_first_attempt_needs_no_api_or_retry_ticket(self):
        self.assertIsNone(guard.verify(lambda _: self.fail("unexpected GET"), 1, 1, "17.3", "CI_PART1", BRANCH, HEAD))

    def test_retry_ticket_is_scoped_to_exact_failed_and_cleaned_cell(self):
        self.assertEqual(self.verify(), "1:2:17.3:CI_PART1")
        for runtime, mode in (("18.3", "CI_PART1"), ("17.3", "CI_PART2")):
            with self.subTest(runtime=runtime, mode=mode), self.assertRaisesRegex(ValueError, "Missing Actions record"):
                guard.verify(self.data.__getitem__, 1, 2, runtime, mode, BRANCH, HEAD)

    def test_failed_selector_requires_an_unexpanded_db_matrix(self):
        selector = job(name="select")
        queued = dict(selector, conclusion="cancelled", runner_id=0, started_at=None)
        placeholder = job(name="Databricks ${{ matrix.runtime }} / ${{ matrix.mode }}", outcome="skipped")
        for history in (listing(selector), listing(selector, placeholder), listing(dict(selector, conclusion="cancelled")),
                        listing(dict(selector, conclusion="timed_out")), listing(queued), listing(queued, placeholder)):
            self.data[self.history] = history
            self.assertEqual(self.verify(), "1:2:17.3:CI_PART1")
        for history in (listing(dict(selector, conclusion="success"), placeholder),
                        listing(dict(selector, head_sha="b" * 40)), listing(dict(selector, completed_at=LATER)),
                        listing(dict(queued, runner_id=1)), listing(dict(queued, steps=[step("plan", "cancelled")])),
                        listing(dict(queued, completed_at=LATER)), listing(queued, job()),
                        listing(selector, selector), listing(selector, dict(placeholder, conclusion="failure")),
                        listing(selector, dict(placeholder, steps=[step(guard.BUILD, "failure")])),
                        listing(selector, job(name="Databricks 18.3 / CI_PART1 / Cell"))):
            with self.subTest(history=history), self.assertRaises(ValueError):
                self.data[self.history] = history
                self.verify()

    def test_cancelled_before_runner_assignment_requires_explicit_evidence(self):
        row = dict(job(outcome="cancelled"), runner_id=0, started_at=None)
        self.data[self.history] = listing(row)
        self.assertEqual(self.verify(), "1:2:17.3:CI_PART1")
        for bad in ({k: v for k, v in row.items() if k != "started_at"},
                    {k: v for k, v in row.items() if k != "runner_id"},
                    dict(row, runner_id=False), dict(row, runner_id=1), dict(row, started_at=START),
                    dict(row, runner_name="assigned"), dict(row, runner_group_name="GitHub Actions"),
                    dict(row, conclusion="failure"), dict(row, completed_at=LATER),
                    dict(row, steps=[step(guard.BUILD, "cancelled")])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.data[self.history] = listing(bad)
                self.verify()

    def test_cancelled_before_runner_assignment_accepts_created_at_timestamp_and_rejects_spoofing(self):
        unassigned = dict(job(outcome="cancelled"), runner_id=0, runner_name="", runner_group_name="",
                          created_at=START, started_at=START, completed_at=END, steps=[])
        for valid in (unassigned,
                      dict(unassigned, started_at="2025-01-01T00:00:00.000Z")):
            with self.subTest(valid=valid):
                self.data[self.history] = listing(valid)
                self.assertEqual(self.verify(), "1:2:17.3:CI_PART1")

        # Also applies to an unassigned cancelled selector before matrix expansion.
        queued_select = dict(unassigned, name="select")
        self.data[self.history] = listing(queued_select)
        self.assertEqual(self.verify(), "1:2:17.3:CI_PART1")

        for bad in (
            dict(unassigned, started_at=END),
            {k: v for k, v in unassigned.items() if k != "created_at"},
            dict(unassigned, runner_group_name="GitHub Actions"),
            dict(unassigned, runner_group_id=2),
            dict(unassigned, runner_group_id=False),
            dict(unassigned, created_at="not-a-date", started_at="not-a-date"),
            dict(unassigned, created_at=LATER, started_at=LATER, completed_at=LATER),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.data[self.history] = listing(bad)
                self.verify()

    def test_pending_current_run_requires_active_matching_cell_job(self):
        attempt2 = "actions/runs/1/attempts/2/jobs?per_page=100"
        active_cell = dict(job(attempt=2, name=CELL), id=999, status="in_progress", conclusion=None)
        for status in ("queued", "requested", "pending", "waiting"):
            with self.subTest(status=status):
                self.data["actions/runs/1"] = dict(self.current, status=status, conclusion=None)
                self.data[attempt2] = listing(active_cell)
                self.assertEqual(self.verify(), "1:2:17.3:CI_PART1")

        # Missing or non-None conclusion or non-int IDs on the current run are rejected without consulting attempt jobs.
        self.data.pop(attempt2, None)
        no_conclusion = {k: v for k, v in self.current.items() if k != "conclusion"}
        for bad_run in (
            dict(no_conclusion, status="in_progress"),
            dict(no_conclusion, status="pending"),
            dict(self.current, status="pending", conclusion="cancelled"),
            dict(self.current, status="in_progress", conclusion="failure"),
            dict(self.current, id=True),
            dict(self.current, run_attempt=True),
        ):
            with (self.subTest(bad_run=bad_run), patch.object(guard.time, "sleep") as sleep,
                  self.assertRaisesRegex(ValueError, "Not the active native GPU attempt")):
                self.data["actions/runs/1"] = bad_run
                self.verify()
            sleep.assert_not_called()

        # Transient queued cell visibility on a pending current run polls briefly and succeeds once in_progress.
        self.data["actions/runs/1"] = dict(self.current, status="pending", conclusion=None)
        lagging_cell = dict(active_cell, status="queued")
        self.data[attempt2] = listing(lagging_cell)
        def become_active(_):
            lagging_cell["status"] = "in_progress"
        with patch.object(guard.time, "sleep", side_effect=become_active) as sleep:
            self.assertEqual(self.verify(), "1:2:17.3:CI_PART1")
        sleep.assert_called_once_with(2)

        # Persistently queued cell stops after bounded polls or when the remaining deadline cannot cover the sleep.
        self.data[attempt2] = listing(dict(active_cell, status="queued"))
        with (patch.object(guard.time, "sleep") as sleep,
              self.assertRaisesRegex(ValueError, "Not the active native GPU attempt")):
            self.verify()
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 5, 5])
        with (patch.object(guard.time, "monotonic", return_value=10.0), patch.object(guard.time, "sleep") as sleep,
              self.assertRaisesRegex(ValueError, "Not the active native GPU attempt")):
            guard.verify(self.data.__getitem__, 1, 2, "17.3", "CI_PART1", BRANCH, HEAD, deadline=11.0)
        sleep.assert_not_called()

        # Non-retryable cell mismatches fail closed immediately without polling.
        sibling = dict(active_cell, name="Databricks 18.3 / CI_PART1 / Cell")
        for bad_jobs in (
            listing(sibling),
            listing(dict(active_cell, status="completed", conclusion="cancelled")),
            listing(dict(active_cell, conclusion="failure")),
            listing({k: v for k, v in active_cell.items() if k != "conclusion"}),
            listing(dict(active_cell, head_sha="b" * 40)),
            listing(dict(active_cell, id=0)),
            listing(dict(active_cell, id=True)),
            listing(dict(active_cell, run_attempt=1)),
        ):
            with (self.subTest(bad_jobs=bad_jobs), patch.object(guard.time, "sleep") as sleep,
                  self.assertRaises(ValueError)):
                self.data[attempt2] = bad_jobs
                self.verify()
            sleep.assert_not_called()

    def test_workflow_exports_ticket_only_for_verified_history(self):
        workflow = (Path(__file__).resolve().parents[1] / "databricks-ci.yml").read_text()
        marker = workflow.split("      - name: " + guard.REMOVAL + "\n", 1)[1].splitlines()[0]
        self.assertIn("steps.teardown.outcome == 'success' && steps.teardown.outputs.allocated_cleaned == 'true'", marker)
        preflight = workflow.split("      - name: " + guard.PREFLIGHT + "\n", 1)[1].split("        run:", 1)[0]
        self.assertIn("steps.attempts.outputs.no_create_requested == 'true'", preflight)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "env"
            env = dict(GITHUB_RUN_ID="1", GITHUB_RUN_ATTEMPT="2", GITHUB_ENV=str(output), GITHUB_REPOSITORY=guard.REPO,
                       GITHUB_EVENT_NAME="push", GITHUB_REF=f"refs/heads/{BRANCH}", GITHUB_REF_PROTECTED="true",
                       GITHUB_SHA=HEAD, GITHUB_ACTOR="copy-pr-bot[bot]",
                       GITHUB_WORKFLOW_REF=f"{guard.REPO}/{guard.NATIVE_WORKFLOW}@refs/heads/{BRANCH}")
            def api(cmd, **kwargs):
                self.assertEqual(cmd[:4], ["gh", "api", "--method", "GET"])
                return json.dumps(self.data[cmd[4].removeprefix(f"repos/{guard.REPO}/")])
            with (patch.dict(os.environ, env, clear=True), patch.object(guard.subprocess, "check_output", api),
                  patch.object(sys, "argv", ["prior-cleanup.py", "--runtime", "17.3", "--mode", "CI_PART1"])):
                guard.main()
                self.assertEqual(output.read_text(), "DB_RETRY_SLOT=1:2:17.3:CI_PART1\n")
                output.unlink()
                self.data[self.history] = listing(job())
                with self.assertRaisesRegex(ValueError, "no new cluster"):
                    guard.main()
                self.assertFalse(output.exists())

    def test_cancelled_sibling_must_have_an_explicit_unstarted_build(self):
        build = step(guard.BUILD, "skipped")
        for steps in ([build], [build, step("Clean up the cluster", "skipped"), step(guard.REMOVAL, "skipped")]):
            self.data[self.history] = listing(job(outcome="cancelled", steps=steps))
            self.assertEqual(self.verify(), "1:2:17.3:CI_PART1")
        for steps in ([], [build, build], [dict(build, status="in_progress")], [build, step(guard.REMOVAL, "success")],
                      [build, step("Clean up the cluster", "failure")], [step(guard.BUILD, "cancelled")],
                      [step(guard.BUILD, "cancelled"), step("Confirm cluster cleanup", "success")]):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                self.data[self.history] = listing(job(outcome="cancelled", steps=steps))
                self.verify()

    def test_interrupted_build_requires_its_own_positive_removal(self):
        for job_result in ("cancelled", "failure", "timed_out"):
            for build_result in ("failure", "cancelled", "timed_out"):
                with self.subTest(job=job_result, build=build_result):
                    self.data[self.history] = listing(job(outcome=job_result, steps=[
                        step(guard.BUILD, build_result), step(guard.REMOVAL, "success")]))
                    self.assertEqual(self.verify(), "1:2:17.3:CI_PART1")

    def test_failed_preflight_allows_only_its_own_failed_cell_to_retry(self):
        steps = preflight_steps()
        self.data[self.history] = listing(job(steps=steps))
        self.assertEqual(self.verify(), "1:2:17.3:CI_PART1")
        for outcome in ("success", "timed_out", "cancelled", "skipped"):
            with self.subTest(outcome=outcome), self.assertRaises(ValueError):
                self.data[self.history] = listing(job(outcome=outcome, steps=steps))
                self.verify()
        # A real, removed allocation uses the existing receipt even with the new step present.
        self.data[self.history] = listing(job(steps=self.steps + [step(guard.PREFLIGHT, "skipped")]))
        self.assertEqual(self.verify(), "1:2:17.3:CI_PART1")

    def test_unknown_creation_or_contradictory_preflight_never_grants_retry(self):
        steps = preflight_steps()
        for name, outcomes in (
                (guard.BUILD, ("timed_out", "cancelled", "success", "skipped")),
                (guard.PREFLIGHT, (None, "skipped", "failure")),
                (guard.REMOVAL, (None, "success", "failure")),
                ("Clean up the cluster", ("failure", "cancelled", "timed_out")),
                ("Confirm cluster cleanup", (None, "skipped")),
                ("Report unconfirmed cluster cleanup", ("success",))):
            for outcome in outcomes:
                with self.subTest(name=name, outcome=outcome), self.assertRaises(ValueError):
                    rows = steps.copy()
                    index = next(i for i, s in enumerate(rows) if s["name"] == name)
                    if outcome is None:
                        rows.pop(index)
                    else:
                        rows[index] = step(name, outcome)
                    self.data[self.history] = listing(job(steps=rows))
                    self.verify()
        proof = next(s for s in steps if s["name"] == guard.PREFLIGHT)
        for rows in ([proof] + [s for s in steps if s != proof], steps + [proof]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.data[self.history] = listing(job(steps=rows))
                self.verify()

    def test_retry_after_checkout_or_revision_failure_requires_a_skipped_allocation(self):
        for setup in ("Checkout", "Verify the selected revision"):
            for outcome in ("failure", "timed_out"):
                with self.subTest(setup=setup, outcome=outcome):
                    steps = [step(setup, outcome), step(guard.BUILD, "skipped"), step("Clean up the cluster", "skipped")]
                    self.data[self.history] = listing(job(outcome=outcome, steps=steps))
                    self.assertEqual(self.verify(), "1:2:17.3:CI_PART1")
                    for bad in (steps[:1], steps[:2] + [step("Clean up the cluster", "failure")]):
                        self.data[self.history] = listing(job(outcome=outcome, steps=bad))
                        with self.assertRaisesRegex(ValueError, "no new cluster"):
                            self.verify()

    def test_passing_skipped_or_ambiguous_receipts_never_grant_retry(self):
        for outcome in ("success", "cancelled", "skipped", "timed_out", "neutral", "failure"):
            for steps in ([], [step(guard.BUILD, "failure"), step("Confirm cluster cleanup", "success")],
                          [step(guard.BUILD, "success"), step(guard.REMOVAL, "success")],
                          [step(guard.BUILD, "failure"), step(guard.REMOVAL, "skipped")],
                          self.steps[::-1], self.steps * 2, self.steps):
                if outcome in ("cancelled", "failure", "timed_out") and steps == self.steps:
                    continue
                with self.subTest(outcome=outcome, steps=steps), self.assertRaises(ValueError):
                    self.data[self.history] = listing(job(outcome=outcome, steps=steps))
                    self.verify()  # No global janitor endpoint in the fixture: it cannot authorize another create.

    def test_incomplete_history_or_wrong_controller_denies_retry(self):
        original = self.data[self.history]
        for history in (listing(), listing(job(), job()), dict(original, total_count=101),
                        listing(job(attempt=2)), listing(job(name="select", outcome="success")),
                        listing(dict(job(), status="in_progress")),
                        listing(dict(job(outcome="cancelled", steps=[step(guard.BUILD, "skipped")]), head_sha="b" * 40)),
                        listing(dict(job(outcome="cancelled", steps=[step(guard.BUILD, "skipped")]), id=None))):
            with self.subTest(history=history), self.assertRaises(ValueError):
                self.data[self.history] = history
                self.verify()
        self.data[self.history] = original
        for changes in (dict(id=2), dict(run_attempt=3), dict(path="other"), dict(event="workflow_run"),
                        dict(head_branch="topic"), dict(actor={"login": "someone"}), dict(status="completed")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.data["actions/runs/1"] = dict(self.current, **changes)
                self.verify()

    def test_failed_only_rerun_cannot_hide_an_earlier_unconfirmed_allocation(self):
        self.current["run_attempt"] = 3
        second = "actions/runs/1/attempts/2/jobs?per_page=100"
        self.data[second] = listing(job(attempt=2, name="result"))
        self.assertEqual(self.verify(3), "1:3:17.3:CI_PART1")
        self.data[self.history] = listing(job(steps=[step(guard.BUILD, "failure")]))
        with self.assertRaisesRegex(ValueError, "no new cluster"):
            self.verify(3)
        self.data[self.history] = listing(job(steps=self.steps))
        self.data["actions/runs/1/attempts/2"] = dict(self.prior, run_attempt=2, run_started_at=LATER, updated_at=LATER)
        self.data[second] = listing(dict(job(attempt=2, name="select", outcome="success"), started_at=LATER, completed_at=LATER))
        with self.assertRaisesRegex(ValueError, "Missing Actions record"):
            self.verify(3)

    def test_carried_selector_does_not_change_a_selective_rerun(self):
        self.current["run_attempt"] = 3
        prior_select = job(name="select", outcome="success")
        self.data[self.history] = listing(prior_select, job(steps=self.steps))
        self.data["actions/runs/1/attempts/2"] = dict(self.prior, run_attempt=2, run_started_at=LATER, updated_at=LATER)
        second = "actions/runs/1/attempts/2/jobs?per_page=100"
        result = job(attempt=2, name="result")
        carried = dict(prior_select, run_attempt=2, id=456)
        for history in (listing(result), listing(result, carried),
                        listing(result, dict(carried, steps=[step("select", "success")]))):
            self.data[second] = history
            self.assertEqual(self.verify(3), "1:3:17.3:CI_PART1")
        for invalid in (dict(carried, completed_at=LATER), dict(carried, started_at=None),
                        dict(carried, started_at=END, completed_at=START), dict(carried, head_sha="b" * 40),
                        dict(carried, id=0)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.data[second] = listing(result, invalid)
                self.verify(3)
        self.data[second] = listing(result, carried)
        for first in (job(steps=[step(guard.BUILD, "failure")]), job(outcome="success", steps=[step(guard.BUILD, "success")])):
            with self.subTest(first=first), self.assertRaises(ValueError):
                self.data[self.history] = listing(prior_select, first)
                self.verify(3)

    def test_later_unallocated_cell_cannot_erase_an_earlier_success_or_unknown_allocation(self):
        self.current["run_attempt"] = 3
        self.data["actions/runs/1/attempts/2"] = dict(self.prior, run_attempt=2, run_started_at=LATER, updated_at=LATER)
        for row in (job(outcome="cancelled", steps=[step(guard.BUILD, "skipped")]), job(steps=preflight_steps()),
                    job(name="select"), dict(job(outcome="cancelled"), runner_id=0, started_at=None)):
            second = dict(row, run_attempt=2, started_at=LATER if row["started_at"] else None, completed_at=LATER)
            self.data["actions/runs/1/attempts/2/jobs?per_page=100"] = listing(second)
            self.data[self.history] = listing(job(steps=self.steps))
            self.assertEqual(self.verify(3), "1:3:17.3:CI_PART1")
            for first in (job(outcome="success", steps=[step(guard.BUILD, "success")]),
                          job(steps=[step(guard.BUILD, "failure")]), job(outcome="cancelled", steps=[])):
                with self.subTest(later=row, first=first), self.assertRaisesRegex(ValueError, "no new cluster"):
                    self.data[self.history] = listing(first)
                    self.verify(3)

    def test_corrupt_or_carried_timestamps_do_not_authorize_a_new_retry(self):
        for row in (dict(job(steps=self.steps), completed_at="not a date"), dict(job(steps=self.steps), started_at=LATER)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.data[self.history] = listing(row)
                self.verify()
        self.current["run_attempt"] = 3
        self.data[self.history] = listing(job(steps=self.steps))
        self.data["actions/runs/1/attempts/2/jobs?per_page=100"] = listing(job(attempt=2, steps=self.steps))
        self.data["actions/runs/1/attempts/2"] = dict(self.prior, run_attempt=2, run_started_at=LATER, updated_at=LATER)
        with self.assertRaisesRegex(ValueError, "Inconsistent completion time"):
            self.verify(3)

    def test_delta_lake_only_job_name_and_retry_ticket_guards(self):
        delta_cell = "Databricks 17.3 / DELTA_LAKE_ONLY / Cell"
        self.assertIsNone(guard.verify(lambda _: self.fail("unexpected GET"), 1, 1, "17.3", "DELTA_LAKE_ONLY", BRANCH, HEAD))
        self.data[self.history] = listing(job(name=delta_cell, steps=self.steps))
        self.assertEqual(guard.verify(self.data.__getitem__, 1, 2, "17.3", "DELTA_LAKE_ONLY", BRANCH, HEAD),
                         "1:2:17.3:DELTA_LAKE_ONLY")
        for runtime, mode in (("17.3", "CI_PART1"), ("17.3", "CI_PART2"), ("18.3", "DELTA_LAKE_ONLY")):
            with self.subTest(runtime=runtime, mode=mode), self.assertRaisesRegex(ValueError, "Missing Actions record"):
                guard.verify(self.data.__getitem__, 1, 2, runtime, mode, BRANCH, HEAD)
        for bad_mode in ("DEFAULT", "CI_PART3", "PYARROW_ONLY"):
            with self.subTest(bad_mode=bad_mode), self.assertRaisesRegex(ValueError, "Unknown Databricks test part"):
                guard.verify(self.data.__getitem__, 1, 2, "17.3", bad_mode, BRANCH, HEAD)

        # Preflight failure and unstarted cancelled sibling work for DELTA_LAKE_ONLY; missing removal is rejected.
        self.data[self.history] = listing(job(name=delta_cell, steps=preflight_steps()))
        self.assertEqual(guard.verify(self.data.__getitem__, 1, 2, "17.3", "DELTA_LAKE_ONLY", BRANCH, HEAD),
                         "1:2:17.3:DELTA_LAKE_ONLY")
        self.data[self.history] = listing(job(name=delta_cell, outcome="cancelled", steps=[step(guard.BUILD, "skipped")]))
        self.assertEqual(guard.verify(self.data.__getitem__, 1, 2, "17.3", "DELTA_LAKE_ONLY", BRANCH, HEAD),
                         "1:2:17.3:DELTA_LAKE_ONLY")
        self.data[self.history] = listing(job(name=delta_cell, steps=[step(guard.BUILD, "failure")]))
        with self.assertRaisesRegex(ValueError, "no new cluster"):
            guard.verify(self.data.__getitem__, 1, 2, "17.3", "DELTA_LAKE_ONLY", BRANCH, HEAD)

        # CLI accepts DELTA_LAKE_ONLY and exports DB_RETRY_SLOT, rejecting unknown modes.
        delta_183 = "Databricks 18.3 / DELTA_LAKE_ONLY / Cell"
        self.data[self.history] = listing(job(name=delta_183, steps=self.steps))
        with TemporaryDirectory() as directory:
            output = Path(directory) / "env"
            env = dict(GITHUB_RUN_ID="1", GITHUB_RUN_ATTEMPT="2", GITHUB_ENV=str(output), GITHUB_REPOSITORY=guard.REPO,
                       GITHUB_EVENT_NAME="push", GITHUB_REF=f"refs/heads/{BRANCH}", GITHUB_REF_PROTECTED="true",
                       GITHUB_SHA=HEAD, GITHUB_ACTOR="copy-pr-bot[bot]",
                       GITHUB_WORKFLOW_REF=f"{guard.REPO}/{guard.NATIVE_WORKFLOW}@refs/heads/{BRANCH}")
            def api(cmd, **kwargs):
                return json.dumps(self.data[cmd[4].removeprefix(f"repos/{guard.REPO}/")])
            with (patch.dict(os.environ, env, clear=True), patch.object(guard.subprocess, "check_output", api),
                  patch.object(sys, "argv", ["prior-cleanup.py", "--runtime", "18.3", "--mode", "DELTA_LAKE_ONLY"])):
                guard.main()
                self.assertEqual(output.read_text(), "DB_RETRY_SLOT=1:2:18.3:DELTA_LAKE_ONLY\n")
            with (patch.dict(os.environ, env, clear=True), contextlib.redirect_stderr(io.StringIO()),
                  patch.object(sys, "argv", ["prior-cleanup.py", "--runtime", "18.3", "--mode", "DEFAULT"]),
                  self.assertRaises(SystemExit) as exited):
                guard.main()
            self.assertEqual(exited.exception.code, 2)

    def test_targeted_and_build_only_job_names_and_retry_tickets(self):
        for mode in ("TARGETED", "BUILD_ONLY"):
            cell = f"Databricks 17.3 / {mode} / Cell"
            other_mode = "BUILD_ONLY" if mode == "TARGETED" else "TARGETED"
            with self.subTest(mode=mode):
                self.assertIsNone(guard.verify(lambda _: self.fail("unexpected GET"), 1, 1, "17.3", mode, BRANCH, HEAD))
                self.data[self.history] = listing(job(name=cell, steps=self.steps))
                self.assertEqual(guard.verify(self.data.__getitem__, 1, 2, "17.3", mode, BRANCH, HEAD),
                                 f"1:2:17.3:{mode}")
                for runtime, wrong_mode in (("17.3", other_mode), ("17.3", "CI_PART1"), ("18.3", mode)):
                    with self.assertRaisesRegex(ValueError, "Missing Actions record"):
                        guard.verify(self.data.__getitem__, 1, 2, runtime, wrong_mode, BRANCH, HEAD)
                self.data[self.history] = listing(job(name=cell, steps=preflight_steps()))
                self.assertEqual(guard.verify(self.data.__getitem__, 1, 2, "17.3", mode, BRANCH, HEAD),
                                 f"1:2:17.3:{mode}")
                self.data[self.history] = listing(job(name=cell, steps=[step(guard.BUILD, "failure")]))
                with self.assertRaisesRegex(ValueError, "no new cluster"):
                    guard.verify(self.data.__getitem__, 1, 2, "17.3", mode, BRANCH, HEAD)
                self.data[self.history] = listing(job(name=cell, steps=self.steps))
                with TemporaryDirectory() as directory:
                    output = Path(directory) / "env"
                    env = dict(GITHUB_RUN_ID="1", GITHUB_RUN_ATTEMPT="2", GITHUB_ENV=str(output),
                               GITHUB_REPOSITORY=guard.REPO, GITHUB_EVENT_NAME="push",
                               GITHUB_REF=f"refs/heads/{BRANCH}", GITHUB_REF_PROTECTED="true",
                               GITHUB_SHA=HEAD, GITHUB_ACTOR="copy-pr-bot[bot]",
                               GITHUB_WORKFLOW_REF=f"{guard.REPO}/{guard.NATIVE_WORKFLOW}@refs/heads/{BRANCH}")
                    def api(cmd, **kwargs):
                        return json.dumps(self.data[cmd[4].removeprefix(f"repos/{guard.REPO}/")])
                    with (patch.dict(os.environ, env, clear=True), patch.object(guard.subprocess, "check_output", api),
                          patch.object(sys, "argv", ["prior-cleanup.py", "--runtime", "17.3", "--mode", mode])):
                        guard.main()
                        self.assertEqual(output.read_text(), f"DB_RETRY_SLOT=1:2:17.3:{mode}\n")
