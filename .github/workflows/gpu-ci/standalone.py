# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the active copy-push attempt, PR revision and requested standalone lane."""

import json
import os
from pathlib import Path
import re
import sys
import time

# Both files come from the same copy approved by the bot.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "databricks-ci"))
from source import REPO, api, check, verify


def check_revision(inputs, pr, rev):
    """Reject a skipped or changed PR target, merge or title policy after workload selection."""
    check(rev["policy"][0] == "0" and inputs["title-policy"] == rev["policy"]
          and inputs["base-branch"] == pr["base"]["ref"] and inputs["base-sha"] == rev["base"]
          and inputs["merge-sha"] == rev["merge"], "PR revision or test policy changed")


def dispatch_marker(parent, deadline):
    """Read the parent attempt's successful selection; allow brief API lag, never a failed or ambiguous receipt."""
    run, attempt = parent["id"], parent["run_attempt"]
    path = f"actions/runs/{run}/attempts/{attempt}/jobs?per_page=100"
    for delay in (0, 2, 5):
        if time.monotonic() + delay >= deadline:
            break
        if delay:
            time.sleep(delay)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        page = api(path, timeout=remaining)
        jobs = page["jobs"]
        check(isinstance(jobs, list) and type(page["total_count"]) is int and len(jobs) == page["total_count"] <= 100,
              "Incomplete parent jobs while verifying dispatched GPU selection")
        selectors = [job for job in jobs if job["name"] == "select"]
        check(len(selectors) <= 1, "Ambiguous parent GPU selector")
        if not selectors:
            continue
        job = selectors[0]
        check(type(job["run_id"]) is int and type(job["run_attempt"]) is int
              and (job["run_id"], job["run_attempt"], job["head_sha"]) == (run, attempt, parent["head_sha"]),
              "Parent GPU selector identity does not match")
        state = job["status"], job["conclusion"]
        if state[0] in ("queued", "in_progress", "pending", "waiting", "requested") and state[1] is None:
            continue
        check(state == ("completed", "success"), f"Parent GPU selector did not pass: {state}")
        markers = [step for step in job["steps"] if step["name"].startswith("Selected ")]
        check(len(markers) == 1 and (markers[0]["status"], markers[0]["conclusion"]) == ("completed", "success"),
              "Missing or ambiguous successful parent GPU selection; re-run all jobs")
        return markers[0]["name"]
    raise ValueError(f"No completed GPU selector visible for run {run} attempt {attempt}; re-run failed jobs")


def active_copy(number, sha, run_id, attempt, *, worker=False, selected=None):
    """Verify the latest copy and its active attempt; allow for startup delays, never for denied API reads."""
    branch = f"pull-request/{number}"
    check(os.environ["GITHUB_REPOSITORY"] == REPO and all(re.fullmatch(r"[1-9][0-9]*", s) for s in (number, run_id, attempt))
          and os.environ["GITHUB_REF"] == "refs/heads/" + branch
          and os.environ["GITHUB_SHA"] == sha and re.fullmatch(r"[0-9a-f]{40}", sha),
          "Invalid approved GPU source or run attempt")
    label = f"GPU CI run {run_id} attempt {attempt}"
    # A native worker is already executing in this push even if the run API still reports queued.
    native_worker = (worker and os.environ.get("GITHUB_EVENT_NAME") == "push"
                     and os.environ.get("GITHUB_ACTOR") == "copy-pr-bot[bot]"
                     and os.environ.get("GITHUB_RUN_ID") == run_id
                     and os.environ.get("GITHUB_RUN_ATTEMPT") == attempt)
    deadline = time.monotonic() + 30
    reason = "not yet visible"

    def remaining():
        """Return the seconds left for startup checks, or fail with the last observation."""
        left = deadline - time.monotonic()
        check(left > 0, f"{label}: startup check timed out ({reason})")
        return left

    for delay in (0, 2, 5):
        if delay:
            check(remaining() > delay, f"{label}: startup check timed out ({reason})")
            time.sleep(delay)
        ref = api(f"git/ref/heads/{branch}", timeout=remaining())["object"]["sha"]
        check(ref == sha, f"Copied branch has advanced: expected {sha}, got {ref!r}")
        # The list establishes which copy owns this SHA; read lifecycle state from the run itself.
        runs = api(f"actions/workflows/gpu-ci.yml/runs?branch={branch}&event=push&head_sha={sha}&per_page=1",
                   timeout=remaining())["workflow_runs"]
        check(isinstance(runs, list) and len(runs) <= 1, f"{label}: invalid latest-run response")
        if not runs:
            reason = "no matching push visible in workflow run list"
            continue
        latest = runs[0].get("id")
        check(type(latest) is int and latest == int(run_id), f"{label}: latest copy run ID is {latest!r}")
        copy = api(f"actions/runs/{run_id}", timeout=remaining())
        expected = {"id": int(run_id), "run_attempt": int(attempt), "path": ".github/workflows/gpu-ci.yml",
                    "event": "push", "head_branch": branch, "head_sha": sha,
                    "actor_login": "copy-pr-bot[bot]", "head_repo": REPO}
        observed = dict(copy, actor_login=(copy.get("actor") or {}).get("login"),
                        head_repo=(copy.get("head_repository") or {}).get("full_name"))
        for key, value in expected.items():
            actual = observed.get(key)
            check(type(actual) is type(value) and actual == value,
                  f"{label}: expected {key}={value!r}, got {actual!r}")
        check("conclusion" in copy, f"{label}: missing run conclusion")
        status, conclusion = copy.get("status"), copy["conclusion"]
        if conclusion is None and (status == "in_progress" or (native_worker and status == "queued")):
            # A dispatched worker must corroborate its inputs with the verified parent's selection.
            dispatched = worker and not native_worker
            marker = dispatch_marker(copy, deadline) if dispatched else None
            pr, rev = verify(copy, number, selected=selected)
            if dispatched:
                check(marker == f"Selected {rev['merge']} policy {rev['policy']} target {pr['base']['ref']}",
                      "PR revision or test policy changed from the parent GPU selection")
            return pr, rev
        reason = f"run status={status!r}, conclusion={conclusion!r}"
        check(status in ("queued", "requested", "pending", "waiting") and conclusion is None, f"{label}: {reason}")
    raise ValueError(f"{label}: not active after 3 startup checks ({reason})")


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
