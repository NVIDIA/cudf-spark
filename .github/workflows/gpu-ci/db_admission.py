# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wait for protected Databricks cells to start before allocating native result observers."""

from functools import partial
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from db_result import NotVisible, check, matrix_groups, required_step, selected_cell, wait_for_result, workload_receipt


def admission_state(run, revision, jobs, owned, *, groups):
    """Release observers together on admission or a verified failure. Each observer judges its own workload."""
    attempt = run["run_attempt"]
    rows = jobs(attempt)
    selectors = [row for row in rows if row["name"] == "select"]
    check(len(selectors) <= 1, "Ambiguous Databricks selection")
    expected = {f"Lane {group} / Databricks / Cell" for group in groups}
    lanes = [row for row in rows if row["name"].startswith("Lane ")]
    if selectors and selectors[0]["status"] == "completed" and selectors[0]["conclusion"] != "success":
        expected.add("Lane ${{ matrix.group }} / Databricks")
    check(len({row["name"] for row in lanes}) == len(lanes) and
          all(row["name"] in expected and row["head_sha"] == run["head_sha"] and row["run_attempt"] == attempt
              for row in lanes), "Unexpected or mismatched Databricks lane in admission")
    if selectors:
        select = selectors[0]
        check(select["run_attempt"] == attempt and select["head_sha"] == run["head_sha"],
              "Databricks selection belongs to another execution")
        if select["status"] == "completed" and select["conclusion"] in ("failure", "cancelled", "timed_out"):
            if owned:
                required_step(select, "Identify the controller for this GPU run")
                required_step(select, "Verify the owned GPU request")
            markers = [s["name"] for s in select["steps"] if s["name"].startswith("Selected ")]
            check(markers == [f"Selected {revision}"], "Failed Databricks selection lacks the requested revision")
            print(f"Protected selection {select['id']}: {select['conclusion']}; releasing native observers", flush=True)
            return

    pending = []
    failures = []
    for group in groups:
        try:
            job = selected_cell(run, group, revision, jobs, owned)
        except NotVisible as exc:
            pending.append(str(exc))
            continue
        status, conclusion = job["status"], job["conclusion"]
        if status == "completed":
            check(conclusion in ("success", "failure", "cancelled", "timed_out", "skipped"),
                  f"Unexpected terminal result for {group}: {conclusion}")
        else:
            check(status in ("in_progress", "queued", "waiting", "pending", "requested") and conclusion is None,
                  f"Invalid state for {group} job {job['id']}: {status} / {conclusion}")
        steps = job.get("steps", [])
        bad = [s["name"] for s in steps if s["status"] == "completed" and s["conclusion"] in
               ("failure", "cancelled", "timed_out")]
        if bad or (status == "completed" and conclusion != "success"):
            if steps:
                try:
                    if workload_receipt(job, report_cleanup=False):
                        continue  # Only cleanup failed. Preserve queued siblings' observation windows.
                except ValueError:
                    pass  # The failure could not be isolated to cleanup. Let the named checks report it.
            failures.append(f"{group} job {job['id']}: {bad or conclusion}")
            continue
        if status == "completed":
            continue
        build = [s for s in steps if s["name"] == "Build and test on Databricks"]
        check(len(build) <= 1, f"Ambiguous workload step for {group} job {job['id']}")
        if not build or (build[0]["status"], build[0]["conclusion"]) not in (
                ("in_progress", None), ("completed", "success")):
            pending.append(f"{group} job {job['id']}")

    if failures:
        print("Releasing native observers after protected failure: " + ", ".join(failures), flush=True)
    elif pending:
        raise NotVisible("Waiting for Databricks workload admission: " + ", ".join(pending))
    else:
        # Require the complete selection before the ordinary all-cells-ready handoff.
        selected_cell(run, groups[0], revision, jobs, owned, expected=groups)


def wait_for_admission(parent, merge, policy, branch, groups):
    """Give selected cells time to start without using their result observers' runtime budget."""
    if groups:
        wait_for_result(parent, merge, policy, branch, admit=partial(admission_state, groups=groups))


if __name__ == "__main__":
    wait_for_admission(int(os.environ["GITHUB_RUN_ID"]), os.environ["EXPECTED_MERGE"],
                       os.environ["EXPECTED_POLICY"], os.environ["EXPECTED_TARGET"], matrix_groups(os.environ["DB_MATRIX"]))
