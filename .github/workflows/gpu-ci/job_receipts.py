# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the latest execution of each required matrix job on a selective rerun."""

from datetime import datetime
import time


class NotVisible(ValueError):
    """The jobs API may not have exposed the terminal result yet."""


def passed(row, label):
    """Require a completed success; distinguish a still-running job or step from a terminal failure."""
    if row["status"] in ("queued", "in_progress", "waiting", "pending", "requested") and row["conclusion"] is None:
        raise NotVisible(f"{label}: still {row['status']}")
    if (row["status"], row["conclusion"]) != ("completed", "success"):
        raise ValueError(f"{label}: {row['status']} / {row['conclusion']}; a passing execution is required")


def _timestamp(row, key):
    """Read a timezone-aware timestamp for comparison across run attempts."""
    value = row.get(key)
    if isinstance(value, str):
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if timestamp.tzinfo is not None:
            return timestamp
    raise ValueError(f"Missing or ambiguous {key} in rerun receipts")


def attempt_jobs(run, attempt, api, *, deadline=None, name=None, head_sha=None):
    """Return actual executions, optionally requiring a visible job with the expected name and head."""
    def get(path):
        """Fetch receipt data without exceeding the remaining verification budget."""
        timeout = 15 if deadline is None else min(15, deadline - time.monotonic())
        if timeout <= 0:
            raise ValueError("Timed out checking matrix job receipts")
        return api(path, timeout=timeout)

    path = f"actions/runs/{run}/attempts/{attempt}"
    page = get(path + "/jobs?per_page=100")
    jobs = page["jobs"]
    if (not isinstance(jobs, list) or type(page["total_count"]) is not int
            or len(jobs) != page["total_count"] or len(jobs) > 100
            or any(not isinstance(j, dict) or not isinstance(j.get("name"), str)
                   or type(j.get("run_id")) is not int or j["run_id"] != run
                   or type(j.get("run_attempt", attempt)) is not int
                   or j.get("run_attempt", attempt) != attempt for j in jobs)):
        raise ValueError(f"Incomplete or mismatched jobs for run {run} attempt {attempt}")
    if name is not None:
        jobs = [j for j in jobs if j["name"] == name]
        if any(j.get("head_sha") != head_sha or j.get("run_attempt") != attempt for j in jobs):
            raise ValueError(f"Mismatched {name} receipt for run {run} attempt {attempt}")
    if not jobs:
        raise NotVisible(f"No visible {name or 'jobs'} for run {run} attempt {attempt}")
    def successful(job):
        """Identify completed successes eligible for the rerun timestamp check."""
        return (job.get("status"), job.get("conclusion")) == ("completed", "success")

    if attempt == 1 or not any(map(successful, jobs)):
        return jobs

    meta = get(path)
    if (type(meta.get("id")) is not int or meta["id"] != run
            or type(meta.get("run_attempt")) is not int or meta["run_attempt"] != attempt):
        raise ValueError(f"Mismatched rerun metadata for run {run} attempt {attempt}")
    boundary = _timestamp(meta, "run_started_at")
    # GitHub can repeat prior successes under new job IDs, with or without steps.
    # Never count these copies: verify the original execution in the older attempt.
    current_jobs = []
    for job in jobs:
        if successful(job):
            start, end = _timestamp(job, "started_at"), _timestamp(job, "completed_at")
            if start <= end < boundary:
                continue
            if not boundary <= start <= end:
                raise ValueError(f"Ambiguous execution time for {job['name']} in attempt {attempt}")
        current_jobs.append(job)
    return current_jobs


def require_jobs(run, current, steps, inactive, api, selection_attempt):
    """Verify jobs and steps for this selection. Poll delayed receipts, but propagate denied API reads."""
    if not steps or run < 1 or not 1 <= selection_attempt <= current:
        raise ValueError("Invalid run, selection attempt or empty matrix")
    deadline = time.monotonic() + 90
    for retry in range(3):
        needed = set(steps)
        try:
            # Newest execution wins. An explicit cancellation/failure must never borrow an older pass.
            for attempt in range(current, max(selection_attempt - 1, current - 32), -1):
                jobs = attempt_jobs(run, attempt, api, deadline=deadline)
                by_name = {}
                for job in jobs:
                    name = job["name"]
                    if name == "select" or name.startswith("Lane ") or name in steps:
                        if name in inactive and (job["status"], job["conclusion"]) != ("completed", "skipped"):
                            raise ValueError(f"Inactive route {name} did not skip in attempt {attempt}")
                        if name in by_name or (name != "select" and name not in steps and name not in inactive):
                            raise ValueError(f"Duplicate or unexpected job {name} in attempt {attempt}")
                        by_name[name] = job
                for name in needed.intersection(by_name):
                    job = by_name[name]
                    label = f"{name} in attempt {attempt}"
                    passed(job, label)
                    for step in steps[name]:
                        matches = [s for s in job["steps"] if s["name"] == step]
                        if len(matches) != 1:
                            raise ValueError(f"{label}: expected one '{step}' step, found {len(matches)}")
                        passed(matches[0], f"{label}: {step}")
                    needed.remove(name)
                if "select" in by_name:
                    passed(by_name["select"], f"select in attempt {attempt}")
                if not needed:
                    return
                if "select" in by_name:
                    break  # The previous selection may describe a different merge or workload.
            raise NotVisible("Missing passing jobs: " + ", ".join(sorted(needed)) + ". Re-run all jobs.")
        except NotVisible:
            if retry == 2 or time.monotonic() + 2 >= deadline:
                raise
            time.sleep(2)


def require_lanes(run, current, rows, *, api, selection_attempt=1):
    """Require the actual workload steps; Databricks teardown is tracked independently for safe retries."""
    steps, inactive, groups = {}, set(), set()
    for row in rows:
        group, kind = row["group"], row["kind"]
        if not isinstance(group, str) or not group or group in groups:
            raise ValueError("Invalid or duplicate selected GPU group")
        groups.add(group)
        standalone = f"Lane {group} / Standalone"
        db = f"Lane {group} / Databricks"
        if kind in ("unit", "integration"):
            steps[standalone] = ("Run the shim group",)
            inactive.update((db, db + " / Cell"))
        elif kind == "databricks":
            steps[db + " / Cell"] = ("Build and test on Databricks",)
            inactive.add(standalone)
        else:
            raise ValueError(f"Unknown lane kind: {kind}")
    require_jobs(run, current, steps, inactive, api, selection_attempt)
