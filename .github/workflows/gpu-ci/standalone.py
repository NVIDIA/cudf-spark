# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the active copy-push attempt, PR revision and requested standalone lane."""

import json
import os
from pathlib import Path
import re
import sys
import time

# All helpers come from the same copy approved by the bot.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "databricks-ci"))
from job_receipts import NotVisible, attempt_jobs, passed
from source import NATIVE_WORKFLOW, REPO, api, check, verify


def check_revision(inputs, pr, rev):
    """Reject a skipped or changed PR target, merge or title policy after workload selection."""
    check(rev["policy"][0] == "0" and inputs["title-policy"] == rev["policy"]
          and inputs["base-branch"] == pr["base"]["ref"] and inputs["base-sha"] == rev["base"]
          and inputs["merge-sha"] == rev["merge"], "PR revision or test policy changed")


def dispatch_marker(parent, deadline):
    """Verify the latest executed selector, walking back only past proven copies of older successes."""
    run, current = parent["id"], parent["run_attempt"]
    for delay in (0, 2, 5):
        if time.monotonic() + delay >= deadline:
            break
        if delay:
            time.sleep(delay)
        try:
            for attempt in range(current, max(0, current - 32), -1):
                jobs = attempt_jobs(run, attempt, api, deadline=deadline, name="select", head_sha=parent["head_sha"])
                if not jobs:  # Only timestamp-proven inherited successes were visible in this attempt.
                    continue
                check(len(jobs) == 1, "Ambiguous parent GPU selector")
                passed(jobs[0], f"Parent GPU selector in attempt {attempt}")
                markers = [step for step in jobs[0]["steps"] if step["name"].startswith("Selected ")]
                check(len(markers) == 1 and (markers[0]["status"], markers[0]["conclusion"]) == ("completed", "success"),
                      "Missing or ambiguous successful parent GPU selection; re-run all jobs")
                return markers[0]["name"]
            raise ValueError(f"No original GPU selector found within 32 attempts of run {run}; re-run all jobs")
        except NotVisible:
            continue
    raise ValueError(f"No completed GPU selector visible for run {run} attempt {current}; re-run failed jobs")


PENDING_STATUSES = ("queued", "requested", "pending", "waiting")
MAX_ATTEMPT_JOB_PAGES = 10
MAX_ATTEMPT_JOBS = 100 * MAX_ATTEMPT_JOB_PAGES


def has_active_attempt_job(run_id, attempt, sha, remaining):
    """Return True only when an exact-attempt job for this head SHA is actively in_progress."""
    seen = 0
    total = None
    found = False
    page_num = 1
    while True:
        suffix = "" if page_num == 1 else f"&page={page_num}"
        page = api(f"actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100{suffix}", timeout=remaining())
        check(isinstance(page, dict), f"Invalid jobs response for run {run_id} attempt {attempt}")
        rows = page.get("jobs")
        count = page.get("total_count")
        check(isinstance(rows, list) and type(count) is int and 0 <= count <= MAX_ATTEMPT_JOBS,
              f"Incomplete or mismatched jobs for run {run_id} attempt {attempt}")
        if total is None:
            total = count
        else:
            check(count == total, f"Inconsistent job count for run {run_id} attempt {attempt}")
        for job in rows:
            check(isinstance(job, dict)
                  and type(job.get("run_id")) is int and job["run_id"] == run_id
                  and type(job.get("run_attempt")) is int and job["run_attempt"] == attempt,
                  f"Incomplete or mismatched jobs for run {run_id} attempt {attempt}")
            if (type(job.get("id")) is int and job["id"] > 0
                    and job.get("head_sha") == sha
                    and job.get("status") == "in_progress"
                    and "conclusion" in job and job["conclusion"] is None):
                found = True
        seen += len(rows)
        if seen >= total:
            check(seen == total, f"Incomplete or mismatched jobs for run {run_id} attempt {attempt}")
            return found
        check(len(rows) > 0 and page_num < MAX_ATTEMPT_JOB_PAGES,
              f"Incomplete or mismatched jobs for run {run_id} attempt {attempt}")
        page_num += 1


def active_run(number, sha, run_id, attempt):
    """Verify the current copy ref, latest push and active attempt within one startup budget."""
    branch = f"pull-request/{number}"
    check(os.environ["GITHUB_REPOSITORY"] == REPO and all(re.fullmatch(r"[1-9][0-9]*", s) for s in (number, run_id, attempt))
          and os.environ["GITHUB_REF"] == "refs/heads/" + branch
          and os.environ["GITHUB_SHA"] == sha and re.fullmatch(r"[0-9a-f]{40}", sha),
          "Invalid approved GPU source or run attempt")
    label = f"GPU CI run {run_id} attempt {attempt}"
    deadline = time.monotonic() + 30
    reason = "not yet visible"

    def remaining():
        """Return the seconds left for startup checks, or fail with the last observation."""
        left = deadline - time.monotonic()
        check(left > 0, f"{label}: startup check timed out ({reason})")
        return left

    lookup_debt = 0.0
    for delay in (0, 2, 5, 5, 5, 5):
        if delay:
            wait = delay
            if lookup_debt >= 0.05:
                used = min(delay, lookup_debt)
                wait = delay - used
                lookup_debt -= used
            if wait:
                check(remaining() > wait, f"{label}: startup check timed out ({reason})")
                time.sleep(wait)
            else:
                remaining()
        copy = api(f"actions/runs/{run_id}", timeout=remaining())
        expected = {"id": int(run_id), "run_attempt": int(attempt), "path": NATIVE_WORKFLOW,
                    "event": "push", "head_branch": branch, "head_sha": sha,
                    "actor_login": "copy-pr-bot[bot]", "head_repo": REPO}
        observed = dict(copy, actor_login=(copy.get("actor") or {}).get("login"),
                        head_repo=(copy.get("head_repository") or {}).get("full_name"))
        for key, value in expected.items():
            actual = observed.get(key)
            check(type(actual) is type(value) and actual == value,
                  f"{label}: expected {key}={value!r}, got {actual!r}")
        # The first approved push can register this workflow before its file exists on main.
        workflow = copy.get("workflow_id")
        check(type(workflow) is int and workflow > 0, f"{label}: missing or invalid workflow registration")
        runs = api(f"actions/workflows/{workflow}/runs?branch={branch}&event=push&head_sha={sha}&per_page=1",
                   timeout=remaining())["workflow_runs"]
        check(isinstance(runs, list) and len(runs) <= 1, f"{label}: invalid latest-run response")
        # A new SHA will not appear in the head_sha-filtered run list.
        ref = api(f"git/ref/heads/{branch}", timeout=remaining())["object"]["sha"]
        check(ref == sha, f"Copied branch has advanced: expected {sha}, got {ref!r}")
        if not runs:
            reason = "no matching push visible in workflow run list"
            continue
        latest = runs[0].get("id")
        check(type(latest) is int and latest == int(run_id), f"{label}: latest copy run ID is {latest!r}")
        check("conclusion" in copy, f"{label}: missing run conclusion")
        status, conclusion = copy.get("status"), copy["conclusion"]
        if conclusion is None and status == "in_progress":
            return copy, deadline
        reason = f"run status={status!r}, conclusion={conclusion!r}"
        check(status in PENDING_STATUSES and conclusion is None, f"{label}: {reason}")
        lookup_started = time.monotonic()
        try:
            if has_active_attempt_job(int(run_id), int(attempt), sha, remaining):
                return copy, deadline
        except ValueError as exc:
            if "HTTP 404" not in str(exc):
                raise
            # The run can appear before its attempt jobs. Recheck ownership on the next poll.
            reason += f"; {exc}"
        lookup_debt += max(0.0, time.monotonic() - lookup_started)
    raise ValueError(f"{label}: not active after 6 startup checks ({reason})")


def active_copy(number, sha, run_id, attempt, *, worker=False, selected=None):
    """Verify the PR revision and, for a dispatched worker, its parent's selection."""
    copy, deadline = active_run(number, sha, run_id, attempt)
    marker = dispatch_marker(copy, deadline) if worker else None
    pr, rev = verify(copy, number, selected=selected)
    if worker:
        check(marker == f"Selected {rev['merge']} policy {rev['policy']} target {pr['base']['ref']}",
              "PR revision or test policy changed from the parent GPU selection")
    return pr, rev


def validate(inputs, run_id, attempt):
    """Bind a unit or integration workload to its approval attempt and return its row and verified title policy."""
    row = json.loads(inputs["row"])
    check(inputs["approval-run-id"] == run_id and inputs["approval-run-attempt"] == attempt
          and row["kind"] in ("unit", "integration"), "Invalid approved GPU source or run attempt")
    pr, rev = active_copy(inputs["pull-number"], inputs["head-sha"], run_id, attempt, worker=True,
                          selected=(inputs["base-sha"], inputs["merge-sha"]))
    check_revision(inputs, pr, rev)
    return row, rev["policy"]


def worker():
    """Check approval and runner architecture, then export the test flags and workload deadline."""
    row, policy = validate(json.loads(os.environ["INPUTS"]), os.environ["APPROVAL_RUN_ID"],
                           os.environ["APPROVAL_RUN_ATTEMPT"])
    arch = row["arch"]
    check(arch in ("amd64", "arm64") and os.environ["RUNNER_ARCH"] == {"amd64": "X64", "arm64": "ARM64"}[arch],
          "Runner architecture does not match the GPU workload")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print("parallel-ut=" + str(policy[3] == "0").lower(), file=out)
        print("reduced-it=" + str(policy[2] == "1").lower(), file=out)
    with open(os.environ["GITHUB_ENV"], "a") as out:
        print(f"GPU_ARCH={arch}", file=out)
        print(f"GPU_DEADLINE={int(time.time()) + (int(os.environ['WORKER_MINUTES']) - 30) * 60}", file=out)


if __name__ == "__main__":
    worker()
