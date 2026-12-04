# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wait for the trusted Databricks controller paired with this copy-push GPU run."""

import argparse
from datetime import datetime, timedelta
from functools import lru_cache, partial
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlencode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "databricks-ci"))
from copied import confirm
from job_receipts import NotVisible, _timestamp, attempt_jobs, passed
from source import REPO, api, check

WORKFLOW = ".github/workflows/databricks-ci.yml"
# Only these deployed workflow blobs used replacement instead of explicit controller ownership.
LEGACY = {"d7d98484680dadac614a7856e135d106fe4e08e7", "cea09dfa608774a84a4037e8dac2e0e60964ae88"}
CELL = re.compile(r"db-([0-9]+[.][0-9]+)-part([12])")


def controller(run, parent, workflow):
    """Reject a lookalike run, including a pushed or manually dispatched workflow."""
    check(run["path"] == WORKFLOW and run["workflow_id"] == workflow and run["event"] == "workflow_run"
          and run["display_title"] == f"Databricks for GPU {parent}" and run["head_branch"] == "main"
          and run["repository"]["full_name"] == run["head_repository"]["full_name"] == REPO
          and run["actor"]["login"] == "copy-pr-bot[bot]" and re.fullmatch(r"[0-9a-f]{40}", run["head_sha"])
          and all(type(run[k]) is int and run[k] > 0 for k in ("id", "run_number", "run_attempt")),
          f"Unexpected identity for Databricks controller {run.get('id')} of GPU run {parent}")
    return run


def find_controller(parent, workflow, query, get, owned, finished_before, check_cancelled, *, before=None):
    """Use the elected controller, or the legacy replacement whose verified result preceded the next registration."""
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
    protocols = {owned(r["head_sha"]) for r in matches}
    check(len(protocols) == 1, "Databricks registrations span different ownership protocols")
    if before is not None:
        check(protocols == {True}, "Databricks ownership protocol changed during discovery")
        if matches[0]["run_number"] >= before:
            return None
    if protocols == {True}:
        return matches[0]["id"]  # The owner must also have executed its protected ownership step.
    visible = {r.get("run_number") for r in runs}
    for earlier, later in zip(matches, matches[1:]):
        # An unaccounted-for registration could have overlapped the completed run.
        first, last = earlier["run_number"], later["run_number"]
        complete = last - first <= count and all(n in visible for n in range(first + 1, last))
        if complete and finished_before(earlier, later):
            return earlier["id"]
        if earlier["status"] != "completed" and earlier["conclusion"] is None:
            return None  # Give a superseded controller time to finish cancellation.
        check(earlier["status"] == "completed" and earlier["conclusion"] in ("cancelled", "success"),
              f"Conflicting Databricks controllers for GPU run {parent}: {earlier['id']}, {matches[-1]['id']}")
        if earlier["conclusion"] == "cancelled":
            check_cancelled(earlier)
    return matches[-1]["id"]


def named_step(row, name):
    """Read a single verifier step, distinguishing missing metadata from duplicates."""
    steps = [s for s in row["steps"] if s["name"] == name]
    if not steps:
        raise NotVisible(f"{row['name']}: missing step {name}")
    check(len(steps) == 1, f"Duplicate {name} in {row['name']}")
    return steps[0]


def required_step(row, name):
    """Require a successful execution of the named step."""
    passed(named_step(row, name), name)


def elected_owner(run, jobs):
    """Qualify the controller from its real select execution, including on a failed-jobs rerun."""
    for attempt in range(run["run_attempt"], max(0, run["run_attempt"] - 32), -1):
        selectors = [row for row in jobs(attempt) if row["name"] == "select"]
        if not selectors:
            continue
        check(len(selectors) == 1 and selectors[0]["run_attempt"] == attempt
              and selectors[0]["head_sha"] == run["head_sha"], "Ambiguous Databricks ownership receipt")
        select = selectors[0]
        identify = named_step(select, "Identify the controller for this GPU run")
        if identify["status"] == "completed" and identify["conclusion"] in ("failure", "cancelled", "timed_out"):
            # This run could not establish ownership. An earlier registration may still be appearing.
            raise NotVisible(f"{identify['name']}: {identify['conclusion']} on Databricks run {run['id']}")
        passed(identify, identify["name"])
        verify = named_step(select, "Verify the owned GPU request")
        if (verify["status"], verify["conclusion"]) == ("completed", "skipped"):
            passed(select, "Databricks selection with skipped ownership verification")
            return False
        passed(verify, verify["name"])
        return True
    raise NotVisible("No executed Databricks ownership selection")


def selected_cell(run, group, revision, jobs, owned, expected=None):
    """Verify the original qualified selection and actual execution, stopping at any fresh selection."""
    name = f"Lane {group} / Databricks / Cell"
    cell = None
    for attempt in range(run["run_attempt"], max(0, run["run_attempt"] - 32), -1):
        rows = jobs(attempt)
        selected = [r for r in rows if r["name"] == "select"]
        cells = [r for r in rows if r["name"] == name]
        check(len(selected) <= 1 and len(cells) <= 1 and all(
            r["run_attempt"] == attempt and r["head_sha"] == run["head_sha"] for r in selected + cells),
            f"Ambiguous selection or cell receipt for {name}, attempt {attempt}")
        if cell is None and cells:
            cell = cells[0]
        if selected:
            passed(selected[0], "Databricks selection")
            if owned:
                required_step(selected[0], "Identify the controller for this GPU run")
                required_step(selected[0], "Verify the owned GPU request")
            markers = [s["name"] for s in selected[0]["steps"] if s["name"].startswith("Selected ")]
            if markers:
                check(markers == [f"Selected {revision}"], "Databricks selection is for a different revision or policy")
            required_step(selected[0], f"Selected {revision}")
            if expected is not None:
                lanes = [r for r in rows if r["name"].startswith("Lane ")]
                check(all(r["run_attempt"] == attempt and r["head_sha"] == run["head_sha"] for r in lanes),
                      "Databricks lane did not belong to the selected attempt")
                if expected:
                    names = {f"Lane {g} / Databricks / Cell" for g in expected}
                    actual = [r["name"] for r in lanes]
                    check(len(actual) == len(set(actual)) and set(actual) <= names, "Unexpected Databricks selection")
                    if set(actual) != names:
                        raise NotVisible("Incomplete Databricks selection")
                else:
                    if not lanes:
                        raise NotVisible("No skipped empty Databricks matrix receipt")
                    check(len(lanes) == 1 and lanes[0]["name"] == "Lane ${{ matrix.group }} / Databricks"
                          and (lanes[0]["status"], lanes[0]["conclusion"]) == ("completed", "skipped"),
                          "Databricks did not execute an empty selection")
                    return
            break
        if group is not None and cell is None and attempt == run["run_attempt"]:
            # On an active replay, don't consult history without a concrete sibling execution.
            if run["status"] != "completed" and not any(
                re.fullmatch(r"Lane db-[0-9]+[.][0-9]+-part[12] / Databricks / Cell", r["name"])
                and r["head_sha"] == run["head_sha"] and r["run_attempt"] == attempt for r in rows
            ):
                raise NotVisible(f"No current Databricks lane execution yet for attempt {attempt}")
            if run["conclusion"] != "success":
                # A failed sibling cannot attest this lane. Require GitHub's timestamp-proven
                # carried success: a name-filtered read raises if absent, and returns [] only for copies.
                actual = jobs(attempt, name)
                if actual:
                    raise NotVisible(f"{name} changed while checking the latest attempt")
                continue
            markers = [r for r in rows if r["name"].startswith("Databricks result ")]
            if not markers:
                raise NotVisible("Current Databricks rerun has no executed aggregate receipt yet")
            check(len(markers) == 1 and markers[0]["name"] == f"Databricks result {revision}"
                  and markers[0]["head_sha"] == run["head_sha"] and markers[0]["run_attempt"] == attempt,
                  "Unqualified aggregate receipt on Databricks rerun")
            passed(markers[0], markers[0]["name"])
            required_step(markers[0], "Confirm Databricks receipts")
    else:
        raise NotVisible(f"No qualified Databricks selection for {name}")
    if cell is None:
        raise NotVisible(f"No executed {name} in this Databricks selection")
    check(type(cell["id"]) is int and cell["id"] > 0, f"Invalid job ID for {name}")
    return cell


def workload_receipt(job, *, report_cleanup=True):
    """Gate on successful setup and workload, not teardown; never infer a pass from an ambiguous failure."""
    teardown, confirmed = "Clean up the cluster", "Confirm cluster cleanup"
    bad = [s for s in job["steps"] if s["status"] == "completed"
           and s["conclusion"] not in ("success", "skipped")]
    for step in bad:
        check(step["name"] in (teardown, confirmed) and step["conclusion"] in ("failure", "cancelled", "timed_out"),
              f"{step['name']}: {step['conclusion']}")
    if job["status"] == "completed" and job["conclusion"] != "success" and not bad:
        passed(job, job["name"])  # No evidence that cleanup alone caused this terminal failure.
    check((job["status"] == "completed" and job["conclusion"] in ("success", "failure", "cancelled", "timed_out"))
          or (job["status"] in ("queued", "waiting", "in_progress", "pending", "requested") and job["conclusion"] is None),
          "Invalid Databricks cell state")
    required_step(job, "Verify the selected revision")
    required_step(job, "Build and test on Databricks")
    if job["status"] == "completed" and job["conclusion"] in ("cancelled", "timed_out"):
        evidence = ("cancelled", "timed_out") if job["conclusion"] == "timed_out" else ("cancelled",)
        check(any(s["conclusion"] in evidence for s in bad),
              f"No teardown step explains {job['conclusion']} Databricks job {job['id']}")
    # GitHub reports success for a continued failure. The protected workflow records its actual outcome.
    completed = [(s["name"], s["conclusion"]) for s in job["steps"] if s["status"] == "completed"]
    warning = all(completed.count(pair) == 1 for pair in ((teardown, "success"), (confirmed, "skipped"),
                                                          ("Report unconfirmed cluster cleanup", "success")))
    if report_cleanup and (bad or warning):
        outcome = bad[0]["conclusion"] if bad else "unconfirmed"
        print(f"Databricks job {job['id']}: workload passed; cluster cleanup {outcome}", flush=True)
    return bool(bad or warning)


def matrix_groups(raw):
    """Accept only the exact runtime/part rows emitted by the native selector, including an explicit empty plan."""
    matrix = json.loads(raw)
    check(isinstance(matrix, dict) and matrix.keys() == {"include"} and isinstance(matrix["include"], list),
          "Missing Databricks selection matrix")
    groups = []
    for row in matrix["include"]:
        check(isinstance(row, dict) and isinstance(row.get("group"), str), "Invalid Databricks matrix row")
        match = CELL.fullmatch(row["group"])
        check(match and row.get("kind") == "databricks" and row.get("runtime") == match[1]
              and row.get("mode") == f"CI_PART{match[2]}" and row["group"] not in groups, "Invalid Databricks matrix row")
        groups.append(row["group"])
    return groups


def wait_for_result(parent, merge, policy, branch, *, cell=None, finalize=None, admit=None):
    """Verify the latest DB attempt and its revision-specific result, including an intentional empty matrix."""
    check(sum(mode is not None for mode in (cell, finalize, admit)) == 1, "Expected one Databricks observation mode")
    minutes = 5 if finalize is not None else 345 if admit is not None else 350
    deadline = time.monotonic() + minutes * 60
    if cell is not None:
        check(CELL.fullmatch(cell), "Invalid Databricks cell group")

    read_deadline = deadline

    def get(path):
        """Bound a GitHub read by the time remaining for this observer."""
        remaining = read_deadline - time.monotonic()
        check(remaining > 0, f"Timed out reading Databricks results for GPU run {parent}")
        return api(path, timeout=min(45, remaining))

    @lru_cache(maxsize=32)
    def owned(sha):
        """Read the workflow revision GitHub actually ran, independently of the PR's proposed controller."""
        entry = get(f"contents/{WORKFLOW}?ref={sha}")
        check(entry["type"] == "file" and entry["path"] == WORKFLOW and re.fullmatch("[0-9a-f]{40}", entry["sha"]),
              "Cannot establish protected Databricks workflow version")
        return entry["sha"] not in LEGACY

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
    discovery = deadline if admit is not None else time.monotonic() + 5 * 60
    revision = f"{merge} policy {policy} target {branch}"
    marker = f"Databricks result {revision}"
    sealed = set()
    checked_cancelled = set()

    def historical_jobs(run):
        """Read a protected controller's attempt-specific job pages once per verification."""
        @lru_cache(maxsize=32)
        def jobs(n, name=None):
            """Read only actual executions from this controller, within the observer's current deadline."""
            return attempt_jobs(run["id"], n, api, deadline=read_deadline, name=name, head_sha=run["head_sha"])
        return jobs

    def check_cancelled(run):
        """Do not discard a completed product failure when a legacy controller is cancelled."""
        groups = [cell] if cell else finalize
        key = (run["id"], run["run_attempt"], run["head_sha"])
        if not groups or key in checked_cancelled:
            return  # Admission only locates cells; the named observers and final gate judge them.
        jobs = historical_jobs(run)
        rows = jobs(run["run_attempt"])
        selectors = [r for r in rows if r["name"] == "select"]
        if (run["run_attempt"] == 1 and len(selectors) == 1 and selectors[0]["head_sha"] == run["head_sha"]
                and selectors[0]["run_attempt"] == run["run_attempt"] and selectors[0]["status"] == "completed"
                and selectors[0]["conclusion"] in ("skipped", "cancelled")
                and all(r["name"] == "Lane ${{ matrix.group }} / Databricks" and r["conclusion"] == "skipped"
                        and not r["steps"] for r in rows if r["name"].startswith("Lane "))):
            checked_cancelled.add(key)
            return  # Selection never released any workload.
        for group in groups:
            job = selected_cell(run, group, revision, jobs, False, finalize)
            target = f"https://github.com/{REPO}/actions/runs/{run['id']}/job/{job['id']}"
            check(job["status"] == "completed", f"Incomplete cancelled predecessor lane: {target}")
            if (job["conclusion"] in ("skipped", "cancelled") and not job["steps"]
                    and "runner_id" in job and job["runner_id"] in (None, 0)):
                continue  # Never allocated a runner.
            build = named_step(job, "Build and test on Databricks")
            check(build["status"] == "completed" and build["conclusion"] in ("success", "skipped", "cancelled"),
                  f"Cancelled predecessor attempt {job['run_attempt']} at {target}: {build['name']}: {build['conclusion']}")
        checked_cancelled.add(key)

    def finished_before(run, later):
        """A completed legacy result keeps its controller ID across late deliveries and manual attempts."""
        if (run["status"] != "completed" or run["conclusion"] != "success") and run["run_attempt"] == 1:
            return False
        if run["head_sha"] != later["head_sha"] or not later.get("created_at"):
            return False
        cutoff = _timestamp(later, "created_at")
        candidate = run
        for number in range(run["run_attempt"], max(0, run["run_attempt"] - 32), -1):
            if number != run["run_attempt"]:
                candidate = controller(get(f"actions/runs/{run['id']}/attempts/{number}"), parent, wf["id"])
                check((candidate["id"], candidate["run_attempt"], candidate["head_sha"]) ==
                      (run["id"], number, run["head_sha"]), "Mismatched historical Databricks attempt")
            started = _timestamp(candidate, "run_started_at")
            if started == cutoff:
                return False
            if started < cutoff:
                break
        else:
            return False
        if (candidate["status"], candidate["conclusion"]) != ("completed", "success"):
            return False
        # This protected aggregate verifies the exact selection and all of its executed cells.
        jobs = historical_jobs(run)
        rows = jobs(number)
        results = [r for r in rows if r["name"].startswith("Databricks result ")]
        check(len(results) == 1, f"Ambiguous historical Databricks result in run {run['id']} attempt {number}")
        result = results[0]
        completed = _timestamp(result, "completed_at")
        check(started <= completed, "Databricks result completed before its attempt started")
        if completed >= cutoff:
            return False
        check(result["name"] == marker and result["head_sha"] == run["head_sha"] and result["run_attempt"] == number,
              f"Historical Databricks result did not confirm {revision} in run {run['id']} attempt {number}")
        passed(result, marker)
        required_step(result, "Confirm Databricks receipts")
        expected = finalize if finalize is not None else matrix_groups(os.environ["DB_MATRIX"])
        for group in expected or [None]:
            checked = selected_cell(candidate, group, revision, jobs, False, expected)
            if checked is not None:
                workload_receipt(checked, report_cleanup=False)
        if run["id"] not in sealed:
            print(f"Databricks run {run['id']} confirmed {revision} before later registration {later['id']}", flush=True)
            sealed.add(run["id"])
        return True

    find = partial(find_controller, parent, wf["id"], query, get, owned, finished_before, check_cancelled)

    def discover(until, before=None):
        """After a proven duplicate, only an earlier protected registration can be the owner."""
        nonlocal read_deadline
        detail = f" after skipped duplicate #{before}" if before is not None else ""
        pause = 10
        read_deadline = min(deadline, until)
        try:
            while True:
                candidate = find(before=before)
                if candidate is not None:
                    return candidate
                check(time.monotonic() + pause < read_deadline,
                      f"No unique Databricks controller found for GPU run {parent}{detail} before the discovery deadline")
                time.sleep(pause)
                if admit is not None:
                    pause = min(pause * 2, 90)
        finally:
            read_deadline = deadline

    run_id = discover(discovery)
    owner_deadline = None
    last_id, last_number = None, 0
    delay = 10
    last_link = None
    last_attempt, terminal_reads = None, 0

    def link(label, target):
        """Show the canonical job link once; replace a superseded link in the step summary."""
        nonlocal last_link
        if last_link != target:
            print(f"{label}: {target}", flush=True)
            if "GITHUB_STEP_SUMMARY" in os.environ:
                with open(os.environ["GITHUB_STEP_SUMMARY"], "w", encoding="utf-8") as out:
                    print(f"[{label}]({target})", file=out)
            last_link = target

    def latest_id(cancelled):
        """A cancelled controller or cell can appear just before its replacement registration."""
        if run_id in sealed:
            return run_id  # The latest attempt of this proven owner is still re-read before returning.
        for pause in ((0, 4, 12) if cancelled else (0,)):
            check(time.monotonic() + pause < deadline, f"Timed out checking replacement for Databricks run {run_id}")
            if pause:
                time.sleep(pause)
            newest = find()
            if newest is not None and newest != run_id:
                break
        return newest

    while True:
        path = f"actions/runs/{run_id}"
        url = f"https://github.com/{REPO}/{path}"
        run = controller(get(path), parent, wf["id"])
        check(run["id"] == run_id, f"Unexpected Databricks run at {url}")
        uses_election = owned(run["head_sha"])
        if not uses_election and last_id != run_id:
            check(run["run_number"] > last_number or run_id in sealed,
                  f"Databricks lookup moved back to an unverified older controller: {url}")
            link(f"Databricks workflow run {run_id}", url)
            last_id, last_number = run_id, run["run_number"]
        attempt = run["run_attempt"]
        if last_attempt != (run_id, attempt):
            last_attempt, terminal_reads = (run_id, attempt), 0
        if not uses_election and (run["status"], run["conclusion"]) == ("completed", "cancelled"):
            newest = latest_id(True)
            if newest is not None and newest != run_id:
                run_id = newest
                continue
        check((run["status"] == "completed" and isinstance(run["conclusion"], str))
              or (run["status"] in ("queued", "requested", "waiting", "pending", "in_progress")
                  and run["conclusion"] is None), f"Invalid Databricks state: {url}")
        problem = None
        job = None
        target = f"{url}/attempts/{attempt}"

        @lru_cache(maxsize=64)
        def jobs(n, name=None):
            """Reuse one view of this attempt while checking the selected cells."""
            return attempt_jobs(run_id, n, api, deadline=deadline, name=name, head_sha=run["head_sha"])

        subject = "Databricks workload admission" if admit is not None else cell or "Databricks selection"
        try:
            if uses_election and last_id != run_id:
                check(last_id is None, "Databricks ownership protocol changed during observation")
                if not elected_owner(run, jobs):
                    if owner_deadline is None:
                        owner_deadline = min(deadline, time.monotonic() + 60)
                    run_id = discover(owner_deadline, before=run["run_number"])
                    continue
                link(f"Databricks workflow run {run_id}", url)
                last_id = run_id
            cleanup_failures = set()
            groups = [cell] if finalize is None else finalize or [None]
            if admit is not None:
                admit(run, revision, jobs, uses_election)
                groups = []
            for group in groups:
                job = None
                job = selected_cell(run, group, revision, jobs, uses_election, finalize)
                if job is not None:
                    target = f"{url}/job/{job['id']}"
                    if cell:
                        link(f"Databricks {cell}", target)
                    advisory = workload_receipt(job)
                    if finalize and run["status"] == "completed" and run["conclusion"] != "success":
                        if job["status"] != "completed":
                            raise NotVisible("Waiting for terminal Databricks lane receipts")
                        if advisory and job["run_attempt"] == attempt and job["conclusion"] != "success":
                            cleanup_failures.add(job["conclusion"])
            if finalize and run["status"] == "completed" and run["conclusion"] != "success":
                # A workload that merely logged a cleanup warning cannot explain a cancelled controller.
                check(cleanup_failures and (run["conclusion"] == "failure" or run["conclusion"] in cleanup_failures),
                      f"No verified cleanup-only explanation for Databricks controller {run['conclusion']}")
                lanes = {f"Lane {g} / Databricks / Cell" for g in finalize}
                failed = [r for r in jobs(attempt) if r["conclusion"] not in ("success", "skipped")
                          and r["name"] not in lanes]
                check(len(failed) == 1 and failed[0]["name"] == marker and failed[0]["head_sha"] == run["head_sha"]
                      and failed[0]["run_attempt"] == attempt and failed[0]["status"] == "completed"
                      and failed[0]["conclusion"] == "failure" and all(s["status"] == "completed" for s in failed[0]["steps"])
                      and [(s["name"], s["conclusion"]) for s in failed[0]["steps"]
                           if s["conclusion"] not in ("success", "skipped")] == [("Confirm Databricks receipts", "failure")],
                      "Protected controller failure was not isolated to cleanup and its aggregate receipt")
            if finalize == []:
                if run["status"] != "completed":
                    raise NotVisible("Waiting for trusted empty-matrix result")
                passed(run, "Databricks empty-matrix controller")
                rows = [r for r in jobs(attempt) if r["name"].startswith("Databricks result ")]
                if not rows:
                    raise NotVisible("No empty-matrix aggregate receipt")
                check(len(rows) == 1 and rows[0]["name"] == marker and rows[0]["head_sha"] == run["head_sha"]
                      and rows[0]["run_attempt"] == attempt, "Unqualified Databricks empty-matrix result")
                passed(rows[0], marker)
                required_step(rows[0], "Confirm Databricks receipts")
        except NotVisible as exc:
            if uses_election and last_id is None:
                earlier = find(before=run["run_number"])
                if earlier is not None:
                    run_id = earlier
                    continue
            if run["status"] == "completed" or (job is not None and job["status"] == "completed"):
                terminal_reads += 1
            else:
                terminal_reads = 0
            pause = 2 if terminal_reads else min(delay, 10) if finalize is not None else delay
            check(terminal_reads < 3 and time.monotonic() + pause < deadline,
                  f"Cannot verify {subject} in {target}: {exc}")
            time.sleep(pause)
            delay = min(delay * 2, 90)
            continue
        except ValueError as exc:
            problem = exc
        # A superseded controller's cancelled cell is not the result of its replacement.
        # A verified election belongs to this run across reruns, even if a listing temporarily omits it.
        newest = run_id if uses_election else latest_id(
            run["status"] != "completed" and job is not None and job["conclusion"] == "cancelled")
        if newest is None:
            check(time.monotonic() + delay < deadline, f"Cannot confirm current controller: {target}")
            time.sleep(delay)
            continue
        if newest != run_id:
            run_id = newest
            continue
        latest = controller(get(path), parent, wf["id"])
        check(latest["id"] == run_id and latest["head_sha"] == run["head_sha"], "Databricks controller changed")
        if latest["run_attempt"] != attempt:
            check(latest["run_attempt"] > attempt, "Databricks attempt moved backwards")
            continue
        if latest["conclusion"] != run["conclusion"] and (latest["conclusion"] == "cancelled" or finalize is not None):
            continue
        confirm()  # Verify the canonical copy, both merge parents, target and title policy.
        if problem is not None:
            raise ValueError(f"{subject} at {target}: {problem}") from problem
        print(f"Confirmed {subject} for {revision}: {target}")
        return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cell", help="Observe one selected group, e.g. db-17.3-part1")
    mode.add_argument("--finalize", action="store_true", help="Verify the native DB_MATRIX against the protected selection")
    args = parser.parse_args()
    wait_for_result(int(os.environ["GITHUB_RUN_ID"]), os.environ["EXPECTED_MERGE"],
                    os.environ["EXPECTED_POLICY"], os.environ["EXPECTED_TARGET"], cell=args.cell,
                    finalize=matrix_groups(os.environ["DB_MATRIX"]) if args.finalize else None)
