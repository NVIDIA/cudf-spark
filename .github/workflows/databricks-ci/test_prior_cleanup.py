# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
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


def listing(*rows):
    return {"total_count": len(rows), "jobs": list(rows)}


class PriorCleanupTest(unittest.TestCase):
    def setUp(self):
        ref = {"full_name": guard.REPO}
        self.current = {"id": 1, "run_attempt": 2, "status": "in_progress", "repository": ref,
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

    def test_workflow_exports_ticket_only_for_verified_history(self):
        workflow = Path(__file__).resolve().parents[1] / "databricks-ci.yml"
        marker = workflow.read_text().split("      - name: " + guard.REMOVAL + "\n", 1)[1].splitlines()[0]
        self.assertIn("steps.teardown.outcome == 'success' && steps.teardown.outputs.allocated_cleaned == 'true'", marker)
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
                        listing(job(attempt=2)), listing(job(name="select")), listing(dict(job(), status="in_progress")),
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
        self.data[second] = listing(job(attempt=2, name="select"))
        with self.assertRaisesRegex(ValueError, "Missing Actions record"):
            self.verify(3)

    def test_later_skipped_build_cannot_erase_an_earlier_success_or_unknown_allocation(self):
        self.current["run_attempt"] = 3
        second = dict(job(attempt=2, outcome="cancelled", steps=[step(guard.BUILD, "skipped")]),
                      started_at=LATER, completed_at=LATER)
        self.data["actions/runs/1/attempts/2/jobs?per_page=100"] = listing(second)
        self.data["actions/runs/1/attempts/2"] = dict(self.prior, run_attempt=2, run_started_at=LATER, updated_at=LATER)
        self.assertEqual(self.verify(3), "1:3:17.3:CI_PART1")
        for first in (job(outcome="success", steps=[step(guard.BUILD, "success")]),
                      job(steps=[step(guard.BUILD, "failure")]), job(outcome="cancelled", steps=[])):
            with self.subTest(first=first), self.assertRaisesRegex(ValueError, "no new cluster"):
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
