# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconcile native and trusted Databricks results without dispatching or waiting for tests."""

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source import REPO, api, check, eligible_branch, post_status, request, standalone_rows, verify
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu-ci"))
from job_receipts import NotVisible, attempt_jobs

DB = ".github/workflows/databricks-ci.yml"
NATIVE = ".github/workflows/gpu-ci.yml"


def db_parent(run, workflow_id):
    """Verify the Databricks controller identity and return its originating native run ID."""
    title = re.fullmatch(r"Databricks for GPU ([1-9][0-9]*)", run["display_title"])
    check(title and run["path"] == DB and run["workflow_id"] == workflow_id and run["head_branch"] == "main"
          and run["event"] == "workflow_run" and run["repository"]["full_name"] == REPO
          and run["head_repository"]["full_name"] == REPO, "Not a trusted Databricks controller")
    return int(title[1])


def event_run():
    """Read the triggering workflow run from the GitHub event payload."""
    return json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["workflow_run"]


def identity():
    """Resolve the event to its current approved copy and verified PR merge."""
    event = event_run()
    notified_id = None
    if event["path"] == DB:
        current = api(f"actions/runs/{int(event['id'])}")
        check((current["id"], current["run_attempt"], current["head_sha"]) ==
              (event["id"], event["run_attempt"], event["head_sha"]), "Superseded Databricks notification")
        parent = db_parent(current, api("actions/workflows/databricks-ci.yml")["id"])
        notified_id = current["id"]
        event = api(f"actions/runs/{parent}")
    else:
        check(event["path"] == NATIVE, "Unexpected GPU workflow")
    native, number = request(event)
    db = db_run(native, notified_id)
    marker = db_marker(db) if db else None
    selected = None
    if marker:
        # The trusted marker records the merge, whose immutable first parent is the selected base.
        commit = api(f"git/commits/{marker[1]}")
        parents = [p["sha"] for p in commit["parents"]]
        check(commit["sha"] == marker[1] and len(parents) == 2 and parents[1] == native["head_sha"],
              "Databricks result does not identify a merge of this copied head")
        selected = (parents[0], marker[1])
    pr, rev = verify(native, number, selected=selected)
    rev = dict(**rev, target=pr["base"]["ref"], native=native["id"])
    if marker:
        check((rev["policy"], rev["target"]) == (marker[2], marker[3]), "Databricks result policy or target changed")
    return native, number, rev, db


def db_run(native, notified_id=None):
    """Find the unique trusted Databricks run scheduled by the first native attempt."""
    # The first native start schedules the DB work; newer native attempts do not.
    first = native if native["run_attempt"] == 1 else api(f"actions/runs/{native['id']}/attempts/1")
    check(first["id"] == native["id"] and first["run_attempt"] == 1 and first["head_sha"] == native["head_sha"],
          "Missing original native attempt")
    start = datetime.fromisoformat(first["run_started_at"].replace("Z", "+00:00"))
    window = "..".join(t.isoformat(timespec="seconds") for t in (start - timedelta(minutes=5), start + timedelta(days=1)))
    params = urlencode(dict(branch="main", event="workflow_run", created=window, per_page=100))
    workflow = api("actions/workflows/databricks-ci.yml")["id"]
    path = f"actions/workflows/{workflow}/runs?{params}"
    page = api(path)
    count, runs = page["total_count"], page["workflow_runs"]
    check(type(count) is int and 0 <= count <= 1000 and isinstance(runs, list), "Invalid Databricks run lookup")
    for n in range(2, (count + 99) // 100 + 1):
        more = api(f"{path}&page={n}")
        check(more["total_count"] == count, "Databricks run list changed during lookup")
        runs.extend(more["workflow_runs"])
    check(len(runs) == len({r["id"] for r in runs}) == count, "Incomplete Databricks run lookup")
    matches = {r["id"] for r in runs if r["display_title"] == f"Databricks for GPU {native['id']}"}
    if notified_id is not None:
        matches.add(notified_id)  # The terminal notification can beat the workflow list.
    check(len(matches) <= 1, "More than one Databricks workflow owns this native run")
    if matches:
        run_id = matches.pop()
        run = api(f"actions/runs/{int(run_id)}")
        check(run["id"] == run_id and db_parent(run, workflow) == native["id"],
              "Databricks source mismatch")
        return run


def passed(row):
    """Return whether a workflow, job or step finished successfully."""
    return (row["status"], row["conclusion"]) == ("completed", "success")


def revision_names(run, rows, label):
    """Identify active work from its completed selector before the result job exists."""
    prefix = label + " result "
    names = [row["name"] for row in rows if row["name"].startswith(prefix)]
    if run["status"] == "completed":
        return names  # A selection step is never a completion receipt.
    selectors = [row for row in rows if row["name"] == "select"]
    check(len(selectors) <= 1, f"Ambiguous {label} selector")
    if selectors and passed(selectors[0]):
        plans = [prefix + step["name"].removeprefix("Selected ") for step in selectors[0]["steps"]
                 if step["name"].startswith("Selected ") and passed(step)]
        check(len(plans) <= 1 and (not names or not plans or names == plans),
              f"Conflicting {label} revision markers")
        return names or plans
    return names


def db_marker(db):
    """Read the selected or terminal merge from the verified controller's current attempt."""
    try:
        rows = attempt_jobs(db["id"], db["run_attempt"], api)
    except NotVisible:
        if db["status"] == "completed":
            raise
        return None
    names = revision_names(db, rows, "Databricks")
    check(len(names) <= 1, "Ambiguous Databricks result marker")
    marker = re.fullmatch(r"Databricks result ([0-9a-f]{40}) policy ([01]{4}) target (\S+)", names[0]) if names else None
    check(marker or db["status"] != "completed", "Terminal Databricks run has no verified revision marker")
    return marker


def marker_name(label, rev):
    """Format the result job name that binds a merge, title policy and target branch."""
    return f"{label} result {rev['merge']} policy {rev['policy']} target {rev['target']}"


def marker_matches(run, rev, label):
    """Confirm this attempt selected the revision before reporting failure or cancelling work."""
    rows = attempt_jobs(run["id"], run["run_attempt"], api)
    return revision_names(run, rows, label) == [marker_name(label, rev)]


def receipt(run, rev, label, deadline):
    """Check the current attempt's result marker and return its job records."""
    rows = attempt_jobs(run["id"], run["run_attempt"], api, deadline=deadline)
    expected = marker_name(label, rev)
    markers = [r for r in rows if r["name"].startswith(label + " result ")]
    check(len(markers) == 1 and markers[0]["name"] == expected and passed(markers[0]),
          f"Missing passing revision receipt: {expected}")
    if label == "Databricks":
        steps = [s for s in markers[0]["steps"] if s["name"] == "Confirm Databricks receipts"]
        check(len(steps) == 1 and passed(steps[0]), "Databricks did not confirm its cells and cleanup")
    return rows


def native_lanes(run, current_rows, groups, deadline):
    """Verify each selected group ran on exactly one route since the most recent selection."""
    routes = {}
    for group in groups:
        check(re.fullmatch(r"[a-z0-9-]+", group) and group not in routes, "Invalid selected standalone group")
        base = "Lane " + group
        routes[group] = {base + " / Standalone": ("Run the shim group",),
                         base + " / Direct / worker": (f"Run GPU tests for {group}", "Upload group JUnit results")}
    allowed = {name for choices in routes.values() for name in choices} | {f"Lane {g} / Direct" for g in routes}
    latest = {}
    for attempt in range(run["run_attempt"], max(0, run["run_attempt"] - 32), -1):
        rows = current_rows if attempt == run["run_attempt"] else attempt_jobs(run["id"], attempt, api, deadline=deadline)
        lanes = {r["name"]: r for r in rows if r["name"].startswith("Lane ")}
        check(len(lanes) == sum(r["name"].startswith("Lane ") for r in rows), "Duplicate standalone lane")
        skipped = {n for n, r in lanes.items() if (r["status"], r["conclusion"]) == ("completed", "skipped")}
        check(set(lanes) <= allowed or (not groups and set(lanes) == skipped), "Unexpected standalone lane")
        for name in lanes.keys() - skipped:
            check(any(name in choices for choices in routes.values()), f"Unexpected active route: {name}")
        for name, job in lanes.items():
            latest.setdefault(name, job)  # A newer failed/cancelled/skipped execution wins over an older pass.
        selectors = [r for r in rows if r["name"] == "select"]
        if selectors:
            check(len(selectors) == 1 and passed(selectors[0]), "No passing native selection")
            break  # Do not reuse a receipt across a new selection.
    else:
        raise ValueError("Cannot establish the selection attempt; re-run all native jobs")
    for group, choices in routes.items():
        active = [n for n in choices if n in latest and latest[n]["conclusion"] != "skipped"]
        check(len(active) == 1, f"Expected exactly one executed route for {group}")
        name = active[0]
        job = latest[name]
        check(passed(job), f"Standalone lane did not pass: {name}")
        for step in choices[name]:
            matches = [s for s in job["steps"] if s["name"] == step]
            check(len(matches) == 1 and passed(matches[0]), f"Missing passing step: {name} / {step}")


def decision(native, db, rev, groups):
    """Determine the combined gate state, description and run to link from the status."""
    pair = [(native, "Standalone"), (db, "Databricks")]
    # A sibling cancelled by fail-fast must not hide the original test failure.
    for run, label in sorted(pair, key=lambda item: bool(item[0] and item[0]["conclusion"] == "cancelled")):
        if run is None:
            continue
        if run["status"] == "completed" and run["conclusion"] != "success":
            return "failure", f"{label} did not pass; inspect or re-run failed jobs", run["id"]
        check(passed(run) or (run["status"] in ("queued", "in_progress", "waiting", "pending", "requested")
                              and run["conclusion"] is None), f"Invalid {label} workflow state")
    if db is None or not (passed(native) and passed(db)):
        return "pending", "Waiting for standalone and Databricks results", native["id"]
    deadline = time.monotonic() + 90
    native_lanes(native, receipt(native, rev, "Standalone GPU", deadline), groups, deadline)
    receipt(db, rev, "Databricks", deadline)  # Trusted main verified every selected cell and its cleanup.
    return "success", "All selected standalone and Databricks tests passed", native["id"]


def stamp(run):
    """Identify a workflow run attempt and its observed state for a later comparison."""
    return run and tuple(run[k] for k in ("id", "run_attempt", "status", "conclusion"))


def attempt_start(run):
    """Read the start time for the exact attempt involved in a cancellation decision."""
    exact = run if run["run_attempt"] == 1 else api(f"actions/runs/{run['id']}/attempts/{run['run_attempt']}", timeout=10)
    check(stamp(exact) == stamp(run) and exact["head_sha"] == run["head_sha"], "Sibling cancellation attempt changed")
    return datetime.fromisoformat(exact["run_started_at"].replace("Z", "+00:00"))


def cancel_sibling(event, native, db, rev, failed_id):
    """Request normal cancellation only while the failed attempt still owns a running sibling."""
    if (not db or os.environ["EVENT_ACTION"] != "completed" or os.environ["GITHUB_RUN_ATTEMPT"] != "1"
            or event["id"] != failed_id):
        return
    failed, target = (native, db) if failed_id == native["id"] else (db, native)
    if (failed["id"] != failed_id or event["status"] != "completed" or stamp(event) != stamp(failed)
            or event["head_sha"] != failed["head_sha"] or failed["conclusion"] not in ("failure", "timed_out", "cancelled")
            or (target["status"], target["conclusion"]) != ("in_progress", None)):
        return
    # A delayed terminal event must not cancel a sibling that started/restarted after the failure.
    ended = datetime.fromisoformat(event["updated_at"].replace("Z", "+00:00"))
    started = attempt_start(target)
    if ended.tzinfo is None or started.tzinfo is None or started >= ended:
        return
    label = "Standalone GPU" if failed_id == native["id"] else "Databricks"
    expected = marker_name(label, rev)
    rows = attempt_jobs(failed_id, failed["run_attempt"], api)
    markers = [r for r in rows if r["name"].startswith(label + " result ")]
    if (len(markers) != 1 or markers[0]["name"] != expected or markers[0]["status"] != "completed"
            or markers[0]["conclusion"] not in ("failure", "timed_out", "cancelled", "skipped")):
        print("Not cancelling sibling without a terminal failure receipt for this revision")
        return
    if failed["run_attempt"] > 1:
        first = attempt_start(failed)
        execution = datetime.fromisoformat(markers[0]["started_at"].replace("Z", "+00:00"))
        finished = datetime.fromisoformat(markers[0]["completed_at"].replace("Z", "+00:00"))
        if not (first <= execution <= finished <= ended):
            print("Not cancelling sibling for a failure predating the current attempt")
            return
    latest, _, latest_rev, confirmed_db = identity()
    if latest_rev != rev or stamp(latest) != stamp(native) or stamp(confirmed_db) != stamp(db):
        print("Not cancelling sibling: ownership or attempt changed")
        return
    target_label = "Standalone GPU" if target["id"] == native["id"] else "Databricks"
    if not marker_matches(target, rev, target_label):
        print(f"Not cancelling {target_label} sibling without a matching revision marker")
        return
    # GitHub's normal cancel endpoint takes a run ID, not an attempt. Read the target immediately before POST.
    current = api(f"actions/runs/{target['id']}", timeout=10)
    keys = ("path", "workflow_id", "event", "head_branch", "head_sha", "run_started_at")
    if (stamp(current) != stamp(target) or any(current[k] != target[k] for k in keys)
            or any(current[k]["full_name"] != REPO for k in ("repository", "head_repository"))
            or (current["path"] == NATIVE and current["actor"]["login"] != "copy-pr-bot[bot]")
            or (current["path"] == DB and current["display_title"] != f"Databricks for GPU {native['id']}")):
        print("Not cancelling sibling: target is no longer the exact active attempt")
        return
    subprocess.run(["gh", "api", "--method", "POST", "--silent",
                    f"repos/{REPO}/actions/runs/{current['id']}/cancel"], check=True, timeout=15)
    print(f"Requested normal cancellation of run {current['id']} attempt {current['run_attempt']}; cleanup is separate")


def output(**values):
    """Append named step outputs to the GitHub Actions output file."""
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        for key, value in values.items():
            print(f"{key}={value}", file=out)


def main(mode):
    """Resolve the source, select standalone groups or report the combined result."""
    if mode == "groups":
        rev = json.loads(os.environ["REVISION"])
        rows = standalone_rows(Path("candidate").resolve(), rev) if os.environ["ELIGIBLE"] == "true" else []
        output(groups=json.dumps([r["group"] for r in rows], separators=(",", ":")))
        return
    native, number, rev, db = identity()
    if mode == "source":
        output(number=number, revision=json.dumps(rev, separators=(",", ":")), merge=rev["merge"],
               eligible=str(eligible_branch(rev["target"], rev["policy"])).lower())
        return
    check(mode == "gate" and json.loads(os.environ["REVISION"]) == rev, "Gate selection is stale")
    event = event_run()
    try:
        check(os.environ["PLAN"] == "success", "Trusted standalone selection did not pass")
        status = decision(native, db, rev, json.loads(os.environ["GROUPS_JSON"]))
    except (ValueError, TypeError, KeyError) as exc:
        print(f"Cannot confirm GPU receipts: {exc}", file=sys.stderr)
        status = ("failure", "Could not confirm GPU test receipts; inspect the result workflow",
                  int(os.environ["GITHUB_RUN_ID"]))
    if status[0] == "failure":
        check(marker_matches(native, rev, "Standalone GPU"), "Native and Databricks do not confirm the same tested revision")
    latest, _, latest_rev, confirmed_db = identity()
    check(latest_rev == rev and stamp(latest) == stamp(native) and stamp(confirmed_db) == stamp(db),
          "Workflow state changed during reconciliation; the newer notification owns the gate")
    post_status(rev["merge"], *status)
    if status[0] == "failure" and status[2] in (native["id"], db and db["id"]):
        cancel_sibling(event, native, db, rev, status[2])
    if status[0] == "failure" and status[2] == int(os.environ["GITHUB_RUN_ID"]):
        raise SystemExit(status[1])  # A failed receipt check can be retried without rerunning either workload.


if __name__ == "__main__":
    main(sys.argv[1])
