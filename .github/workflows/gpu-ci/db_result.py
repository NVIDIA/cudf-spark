# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wait for the trusted Databricks controller paired with this copy-push GPU run."""

import argparse
from datetime import datetime, timedelta
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlencode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "databricks-ci"))
from job_receipts import NotVisible, attempt_jobs, passed
from source import REPO, api, check

WORKFLOW = ".github/workflows/databricks-ci.yml"


def controller(run, parent, workflow):
    """Reject a lookalike run, including a pushed or manually dispatched workflow."""
    check(run["path"] == WORKFLOW and run["workflow_id"] == workflow and run["event"] == "workflow_run"
          and run["display_title"] == f"Databricks for GPU {parent}" and run["head_branch"] == "main"
          and run["repository"]["full_name"] == run["head_repository"]["full_name"] == REPO
          and run["actor"]["login"] == "copy-pr-bot[bot]" and re.fullmatch(r"[0-9a-f]{40}", run["head_sha"])
          and all(type(run[k]) is int and run[k] > 0 for k in ("id", "run_number", "run_attempt")),
          f"Unexpected identity for Databricks controller {run.get('id')} of GPU run {parent}")
    return run


def find_controller(parent, workflow, query, get):
    """Find the newest controller; never use an older pass or ignore a conflicting failure."""
    path = f"actions/workflows/{workflow}/runs?{query}"
    page = get(path)
    count, runs = page["total_count"], list(page["workflow_runs"])
    check(type(count) is int and 0 <= count <= 1000, "Databricks run lookup exceeds the API result limit")
    for n in range(2, (count + 99) // 100 + 1):
        page = get(f"{path}&page={n}")
        check(page["total_count"] == count, "Databricks run listing changed during lookup")
        runs.extend(page["workflow_runs"])
    check(len(runs) == len({r["id"] for r in runs}) == count, "Incomplete Databricks run listing")
    matches = sorted((controller(r, parent, workflow) for r in runs
                      if r["display_title"] == f"Databricks for GPU {parent}"), key=lambda r: r["run_number"])
    if not matches:
        return None
    check(len({r["run_number"] for r in matches}) == len(matches), "Ambiguous Databricks run order")
    for earlier in matches[:-1]:
        if earlier["status"] != "completed" and earlier["conclusion"] is None:
            return None  # Give a superseded controller time to finish cancellation.
        check(earlier["status"] == "completed" and earlier["conclusion"] in ("cancelled", "success"),
              f"Conflicting Databricks controllers for GPU run {parent}: {earlier['id']}, {matches[-1]['id']}")
    return matches[-1]["id"]


def wait_for_result(parent, merge, policy, branch, *, verify_only=False):
    """Verify the latest DB attempt and its revision-specific result, including an intentional empty matrix."""
    deadline = time.monotonic() + (90 if verify_only else 350 * 60)

    def get(path):
        remaining = deadline - time.monotonic()
        check(remaining > 0, f"Timed out reading Databricks results for GPU run {parent}")
        return api(path, timeout=min(45, remaining))

    wf = get("actions/workflows/databricks-ci.yml")
    check(wf["path"] == WORKFLOW and type(wf["id"]) is int and wf["id"] > 0, "Invalid Databricks workflow")
    first = get(f"actions/runs/{parent}/attempts/1")
    check(first["id"] == parent and first["run_attempt"] == 1 and first["head_sha"] == os.environ["GITHUB_SHA"],
          "Original GPU run does not match this copy")
    # An old GPU failed-jobs replay must look around the original approval, not today's runs.
    start = datetime.fromisoformat(first["created_at"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(first["run_started_at"].replace("Z", "+00:00")) + timedelta(days=1)
    query = urlencode(dict(event="workflow_run", branch="main", per_page=100,
                           created=f"{start.isoformat()}..{end.isoformat()}"))
    discovery = time.monotonic() + 5 * 60
    run_id = None
    while run_id is None:
        run_id = find_controller(parent, wf["id"], query, get)
        if run_id is None:
            check(not verify_only and time.monotonic() + 10 < discovery,
                  f"No unique Databricks controller found for GPU run {parent}")
            time.sleep(10)

    last_id, last_number = None, 0
    delay = 10
    marker = f"Databricks result {merge} policy {policy} target {branch}"
    while True:
        path = f"actions/runs/{run_id}"
        url = f"https://github.com/{REPO}/{path}"
        run = controller(get(path), parent, wf["id"])
        check(run["id"] == run_id, f"Unexpected Databricks run at {url}")
        if last_id != run_id:
            check(run["run_number"] > last_number, f"Databricks lookup moved back to an older controller: {url}")
            print(f"Checking Databricks: {url}", flush=True)
            if "GITHUB_STEP_SUMMARY" in os.environ:
                # This step owns its summary. On replacement, keep the link to the actual controller.
                with open(os.environ["GITHUB_STEP_SUMMARY"], "w", encoding="utf-8") as out:
                    print(f"[Databricks workflow run {run_id}]({url})", file=out)
            last_id, last_number = run_id, run["run_number"]
        if run["status"] == "completed":
            attempt = run["run_attempt"]
            if run["conclusion"] == "cancelled":
                # The cancelled controller may be visible before the same event's replacement.
                for pause in ((0,) if verify_only else (0, 4, 12)):
                    check(time.monotonic() + pause < deadline, f"Timed out checking replacement for {url}")
                    if pause:
                        time.sleep(pause)
                    newest = find_controller(parent, wf["id"], query, get)
                    if newest is not None and newest != run_id:
                        run_id = newest
                        break
                if run_id != last_id:
                    continue
            check(run["conclusion"] == "success",
                  f"Databricks attempt {attempt}: {run['conclusion']}. Inspect {url}/attempts/{attempt}; "
                  "re-run failed Databricks jobs before re-running the GPU CI gate.")
            for retry in range(3):
                try:
                    rows = attempt_jobs(run_id, attempt, api, deadline=deadline)
                    receipts = [r for r in rows if r["name"].startswith("Databricks result ")]
                    if not receipts:
                        raise NotVisible(f"No executed Databricks result in {url}/attempts/{attempt}")
                    check(len(receipts) == 1 and receipts[0]["name"] == marker and receipts[0]["run_attempt"] == attempt
                          and receipts[0]["head_sha"] == run["head_sha"], f"Mismatched '{marker}' in {url}")
                    passed(receipts[0], marker)
                    steps = [s for s in receipts[0]["steps"] if s["name"] == "Confirm Databricks receipts"]
                    check(len(steps) == 1, f"Missing Databricks cell and cleanup confirmation in {url}")
                    passed(steps[0], f"{marker}: {steps[0]['name']}")
                    break
                except NotVisible:
                    if retry == 2 or time.monotonic() + 2 >= deadline:
                        raise
                    time.sleep(2)
            newest = find_controller(parent, wf["id"], query, get)
            check(newest is not None, f"Cannot confirm latest Databricks controller: {url}")
            if newest != run_id:
                run_id = newest
                continue
            latest = controller(get(path), parent, wf["id"])
            check((latest["id"], latest["run_attempt"], latest["head_sha"], latest["status"], latest["conclusion"]) ==
                  (run_id, attempt, run["head_sha"], "completed", "success"), f"Databricks attempt changed: {url}")
            print(f"Confirmed {marker}: {url}/attempts/{attempt}")
            return
        check(run["status"] in ("queued", "requested", "waiting", "pending", "in_progress") and run["conclusion"] is None,
              f"Unexpected Databricks state at {url}: {run['status']} / {run['conclusion']}")
        check(not verify_only, f"Databricks is still {run['status']}: {url}; re-run the gate after it finishes")
        check(time.monotonic() + delay < deadline, f"Timed out waiting for {url}; retry the gate after Databricks finishes")
        time.sleep(delay)
        delay = min(delay * 2, 90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Recheck a previously passing DB job without waiting")
    args = parser.parse_args()
    wait_for_result(int(os.environ["GITHUB_RUN_ID"]), os.environ["EXPECTED_MERGE"],
                    os.environ["EXPECTED_POLICY"], os.environ["EXPECTED_TARGET"], verify_only=args.verify_only)
