# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grant a native retry slot only for a proven unstarted workload or a removed, unsuccessful allocation."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Trusted checkout, including under python -I.
from runtimes import runtime_label
from source import NATIVE_WORKFLOW, REPO, native_pr

BUILD = "Build and test on Databricks"
REMOVAL = "Confirm allocated cluster removal"
PREFLIGHT = "Confirm no cluster creation was requested"
TEARDOWN = "Clean up the cluster"
CONFIRMED = "Confirm cluster cleanup"
UNCONFIRMED = "Report unconfirmed cluster cleanup"
TEARDOWN_STEPS = {TEARDOWN, CONFIRMED, UNCONFIRMED, REMOVAL, PREFLIGHT}
UNSUCCESSFUL = {"failure", "cancelled", "timed_out"}
TERMINAL = {"success", "failure", "cancelled", "skipped", "timed_out", "action_required",
            "neutral", "stale", "startup_failure"}


def require(ok, message):
    """Reject evidence that cannot establish whether a prior allocation was cleaned up."""
    if not ok:
        raise ValueError(message)


def timestamp(value):
    """Parse a UTC Actions timestamp for comparing attempt and cleanup times."""
    require(isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z", value),
            "Expected a UTC timestamp from Actions")
    return datetime.fromisoformat(value[:-1] + "+00:00")


def jobs(get, run, attempt):
    """Read a complete page of jobs belonging to the exact workflow run attempt."""
    require(type(run) is int and run > 0 and type(attempt) is int and attempt > 0, "Invalid Actions run/attempt ID")
    result = get(f"actions/runs/{run}/attempts/{attempt}/jobs?per_page=100")
    rows = result["jobs"]
    # These workflows have fewer than 100 jobs. Never infer absence from a truncated page.
    require(isinstance(rows, list) and len(rows) == result["total_count"] <= 100 and
            all(j["run_id"] == run and j.get("run_attempt") == attempt and j["name"] for j in rows),
            f"Incomplete or mismatched jobs for run {run}, attempt {attempt}")
    return rows


def named(rows, name):
    """Find a single named record, returning an empty mapping when it is absent."""
    hits = [r for r in rows if r["name"] == name]
    require(len(hits) <= 1, f"Ambiguous Actions record for {name}")
    return hits[0] if hits else {}


def completed(row, conclusion):
    """Check whether a job or step finished with the specified conclusion."""
    return row.get("status") == "completed" and row.get("conclusion") == conclusion


def attempt_window(get, run, attempt):
    """Read the time bounds of the exact completed native GPU attempt."""
    prior = get(f"actions/runs/{run}/attempts/{attempt}")
    require(prior["id"] == run and prior["run_attempt"] == attempt and prior["path"] == NATIVE_WORKFLOW and
            prior["status"] == "completed" and prior["conclusion"] in TERMINAL,
            f"Cannot establish when GPU attempt {attempt} finished")
    start, end = timestamp(prior["run_started_at"]), timestamp(prior["updated_at"])
    require(start <= end, f"Inconsistent GPU run times for attempt {attempt}")
    return start, end


def never_assigned(row):
    """Recognize an explicit Actions cancellation before a runner started the job."""
    return (completed(row, "cancelled") and type(row.get("runner_id")) is int and row["runner_id"] == 0
            and not row.get("runner_name") and "started_at" in row and row["started_at"] is None
            and row.get("steps") == [])


def verify_receipt(get, run, attempt, row, head):
    """Reject a job receipt from another commit or outside the original attempt window."""
    require(type(row.get("id")) is int and row["id"] > 0 and row.get("head_sha") == head,
            f"Wrong or missing job identity for {row['name']}, attempt {attempt}")
    start, end = attempt_window(get, run, attempt)
    finished = timestamp(row["completed_at"])
    started = start if never_assigned(row) else timestamp(row.get("started_at"))
    require(start <= started <= finished <= end, f"Inconsistent completion time for {row['name']}, attempt {attempt}")


def inherited_selector(get, run, attempt, row, head):
    """A selective rerun can list a successful selector that finished before this attempt started."""
    if not completed(row, "success"):
        return False
    require(type(row.get("id")) is int and row["id"] > 0 and row.get("head_sha") == head,
            f"Wrong or missing selector identity for attempt {attempt}")
    boundary, _ = attempt_window(get, run, attempt)
    return timestamp(row.get("started_at")) <= timestamp(row.get("completed_at")) < boundary


def verify(get, run, attempt, runtime, mode, branch, head):
    """Authorize a scheduled cell retry from its own receipts; never schedule or count missing work."""
    require(run > 0 and 1 <= attempt <= 32, "Invalid run or more than 31 previous attempts to check")
    runtime_label(runtime)
    require(mode in ("CI_PART1", "CI_PART2"), "Unknown Databricks test part")
    if attempt == 1:
        return None
    current = get(f"actions/runs/{run}")
    require(current["id"] == run and current["run_attempt"] == attempt and current["status"] == "in_progress"
            and current["path"] == NATIVE_WORKFLOW and current["event"] == "push" and current["head_sha"] == head
            and current["head_branch"] == branch and current["actor"]["login"] == "copy-pr-bot[bot]"
            and current["repository"]["full_name"] == current["head_repository"]["full_name"] == REPO,
            "Not the active native GPU attempt")
    cell = f"Databricks {runtime} / {mode} / Cell"
    retryable = False
    for n in range(1, attempt):
        history = jobs(get, run, n)
        require(history, f"No job history for GPU attempt {n}")
        row = named(history, cell)
        if not row:
            selector = named(history, "select")
            if retryable and (not selector or inherited_selector(get, run, n, selector, head)):
                continue  # A selective rerun may omit an already accounted-for lane.
            # Databricks needs a successful selector before its matrix can expand.
            db_jobs = [j for j in history if j["name"].lower().startswith("databricks")]
            placeholder = named(db_jobs, "Databricks ${{ matrix.runtime }} / ${{ matrix.mode }}")
            unexpanded = not db_jobs or (len(db_jobs) == 1 and completed(placeholder, "skipped")
                                         and placeholder.get("steps") == [])
            require(selector.get("status") == "completed" and selector.get("conclusion") in UNSUCCESSFUL and unexpanded,
                    f"Missing Actions record for {cell}, attempt {n}")
            verify_receipt(get, run, n, selector, head)
            retryable = True
            continue
        steps = row["steps"]
        build, removal = named(steps, BUILD), named(steps, REMOVAL)
        # A setup failure or fail-fast cancellation can skip the only allocating step.
        unsuccessful = row["status"] == "completed" and row["conclusion"] in UNSUCCESSFUL
        unstarted = (unsuccessful and completed(build, "skipped")
                     and all(completed(s, "skipped") for s in steps if s["name"] in TEARDOWN_STEPS))
        removed = (unsuccessful and build.get("status") == "completed" and build.get("conclusion") in UNSUCCESSFUL
                   and completed(removal, "success") and steps.index(build) < steps.index(removal))
        preflight = named(steps, PREFLIGHT)
        if preflight and not completed(preflight, "skipped"):
            # A failed preflight proves no create only for this cell, before allocator entry.
            retry_safe = (completed(row, "failure") and completed(build, "failure") and completed(preflight, "success")
                          and completed(named(steps, TEARDOWN), "success") and completed(named(steps, CONFIRMED), "success")
                          and completed(named(steps, UNCONFIRMED), "skipped")
                          and completed(removal, "skipped") and steps.index(build) < steps.index(preflight))
        else:
            retry_safe = never_assigned(row) or unstarted or removed
        require(retry_safe, f"{cell}, attempt {n}: no proof of an unstarted workload, no create request, or "
                            "confirmed removal after an unsuccessful build; no new cluster authorized")
        verify_receipt(get, run, n, row, head)
        retryable = True
    return f"{run}:{attempt}:{runtime}:{mode}"


def main():
    """Export a slot only for a cell GitHub actually scheduled again; this is not a passing test receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=runtime_label)
    parser.add_argument("--mode", required=True, choices=("CI_PART1", "CI_PART2"))
    args = parser.parse_args()
    branch = "pull-request/" + native_pr()
    deadline = time.monotonic() + 90

    def get(path):
        """Read GitHub API evidence within the remaining cleanup-check deadline."""
        remaining = deadline - time.monotonic()
        require(remaining > 0, "Timed out checking prior Databricks cleanup")
        return json.loads(subprocess.check_output(["gh", "api", "--method", "GET", f"repos/{REPO}/{path}"],
                                                  timeout=min(15, remaining)))

    slot = verify(get, int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"]), args.runtime, args.mode,
                  branch, os.environ["GITHUB_SHA"])
    if slot:
        with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
            print(f"DB_RETRY_SLOT={slot}", file=env)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"Databricks cleanup admission failed: {exc}")
