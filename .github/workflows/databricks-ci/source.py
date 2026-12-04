# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the copy bot's PR revision; never load Python or Actions from the candidate."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import quote

REPO = "NVIDIA/cudf-spark"
HERE = Path(__file__).resolve().parent
GPU_POLICY = HERE.parents[1] / "gpu-ci-suites.json"
RELEASE_VERSION = r"[0-9]{2}\.(?:0[1-9]|1[0-2])"
# Keep room for selection and result in the 100-job receipt page.
MAX_LANES = 98


class GitHubReadUnavailable(ValueError):
    """The GET could not complete within its transient retry budget."""


def api(path, *, timeout=45, registering_run=False):
    """Retry transient GitHub reads within the caller's deadline."""
    deadline = time.monotonic() + timeout
    for attempt in (1, 2, 3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise GitHubReadUnavailable(f"GitHub GET {path} exhausted its {timeout:g}s budget")
        try:
            return json.loads(subprocess.check_output(["gh", "api", "--method", "GET", f"repos/{REPO}/{path}"],
                                                      stderr=subprocess.PIPE, timeout=remaining))
        except subprocess.TimeoutExpired as exc:
            raise GitHubReadUnavailable(f"GitHub GET {path} timed out (attempt {attempt}/3)") from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or b"").decode(errors="replace")
            http = re.search(r"\bHTTP (\d{3})\b", detail)
            transport = re.search(r"\b(EOF|connection reset by peer|connection refused|"
                                  r"TLS handshake timeout|i/o timeout)\b", detail, re.I)
            transient = int(http[1]) in (408, 500, 502, 503, 504) if http else bool(transport)
            if registering_run and http and http[1] == "404":
                transient = True  # A requested event can precede the run ID becoming readable.
            match = http or transport
            cause = match[0] if match else f"gh exit {exc.returncode}"
            message = f"GitHub GET {path} failed ({cause}, attempt {attempt}/3)"
            if not transient:
                raise ValueError(message) from exc
            if attempt == 3 or deadline - time.monotonic() <= attempt:
                raise GitHubReadUnavailable(message) from exc
            print(f"{message}; retrying in {attempt}s", file=sys.stderr)
            time.sleep(attempt)


def check(ok, message):
    """Raise a validation error when the required condition is not met."""
    if not ok:
        raise ValueError(message)


def request(original=None, *, allow_newer_attempt=False, registering=False):
    """Verify the latest copy-bot run for the copied head and return it with the PR number."""
    if original is None:
        original = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["workflow_run"]
    path = "actions/runs/" + str(int(original["id"]))
    run = api(path, timeout=15, registering_run=True) if registering else api(path)
    branch = run["head_branch"]
    match = re.fullmatch(r"pull-request/([1-9][0-9]*)", branch)
    check(os.environ["GITHUB_REPOSITORY"] == REPO and os.environ["GITHUB_REF"] == "refs/heads/main"
          and match and run["event"] == "push" and run["path"] == ".github/workflows/gpu-ci.yml"
          and run["head_repository"]["full_name"] == REPO and run["actor"]["login"] == "copy-pr-bot[bot]"
          and run["workflow_id"] == api("actions/workflows/gpu-ci.yml")["id"]
          and run["id"] == original["id"] and (run["run_attempt"] == original["run_attempt"] or
              (allow_newer_attempt and 0 < original["run_attempt"] < run["run_attempt"]))
          and run["head_sha"] == original["head_sha"],
          "Not the current copy-pr-bot GPU CI request")
    head = run["head_sha"]
    check(api(f"git/ref/heads/{branch}")["object"]["sha"] == head, "Copied branch has advanced")
    listing = f"actions/workflows/{run['workflow_id']}/runs?branch={branch}&event=push&head_sha={head}&per_page=1"
    for delay in ((0, 1, 2) if registering else (0,)):
        if delay:
            time.sleep(delay)
        runs = api(listing, timeout=10 if registering else 45)["workflow_runs"]
        if runs and runs[0]["id"] == run["id"]:
            return run, match[1]
        check(registering and (not runs or runs[0]["run_number"] < run["run_number"]),
              "A newer GPU CI registration owns this PR result")
    raise ValueError(f"GPU registration {run['id']} did not become visible in the copied branch listing")


def controller_owner(parent):
    """Elect the first protected controller for this native run, including queued registrations."""
    run_id = int(os.environ["GITHUB_RUN_ID"])
    deadline = time.monotonic() + 45

    def get(path):
        """Keep every registration lookup inside the same ownership-verification deadline."""
        remaining = deadline - time.monotonic()
        check(remaining > 0, f"Timed out verifying controller ownership for GPU run {parent['id']}")
        return api(path, timeout=min(remaining, 15))

    current = api(f"actions/runs/{run_id}", timeout=15, registering_run=True)
    title = f"Databricks for GPU {parent['id']}"
    workflow = current["workflow_id"]

    def protected_title(row):
        """Return the run title only for registrations from the trusted workflow and bot."""
        identity = (row.get("event"), row.get("head_branch"), row.get("path"),
                    (row.get("repository") or {}).get("full_name"), (row.get("head_repository") or {}).get("full_name"),
                    (row.get("actor") or {}).get("login"))
        check(all(isinstance(value, str) and value for value in identity),
              f"Incomplete identity for controller registration {row['id']}")
        if identity != ("workflow_run", "main", ".github/workflows/databricks-ci.yml", REPO, REPO, "copy-pr-bot[bot]"):
            return None
        value = row["display_title"]
        check(isinstance(value, str) and (value == "Databricks already scheduled"
              or re.fullmatch(r"Databricks for GPU [1-9][0-9]*", value)),
              f"Unrecognized protected controller title on run {row['id']}")
        return value

    last = current["run_number"]
    check(current["id"] == run_id and last == int(os.environ["GITHUB_RUN_NUMBER"]) and last > 0
          and 0 < current["run_attempt"] <= int(os.environ["GITHUB_RUN_ATTEMPT"])
          and current["head_sha"] == os.environ["GITHUB_SHA"] and protected_title(current) == title,
          f"Unexpected controller identity for run {run_id}")
    start, end = parent["created_at"], current["created_at"]
    check(start <= end, "Databricks controller predates native approval")
    # Pin the upper bound to this controller's original creation, even on a much later retry.
    window = f"actions/workflows/{workflow}/runs?created={quote('<=' + end, safe='')}&per_page=100"
    for delay in (0, 1, 2):
        if delay:
            time.sleep(delay)
        # Read all statuses, branches, and events. An omitted run number could hide a queued
        # owner; the search ends only at a run strictly older than the native approval, or run 1.
        rows = []
        for page in range(1, 11):
            batch = get(f"{window}&page={page}")["workflow_runs"]
            rows.extend(r for r in batch if r["run_number"] <= last)
            if len(batch) < 100 or any(r["created_at"] < start for r in rows):
                break
        first = 1 + max((r["run_number"] for r in rows if r["created_at"] < start), default=0)
        ordered = sorted((r for r in rows if r["run_number"] >= first), key=lambda r: r["run_number"])
        if not ordered or len(ordered) != last - first + 1 or any(
                r["run_number"] != n for n, r in enumerate(ordered, first)):
            continue
        check(all(r["workflow_id"] == workflow and start <= r["created_at"] <= end for r in ordered)
              and len({r["id"] for r in ordered}) == len(ordered) and ordered[-1]["id"] == run_id
              and protected_title(ordered[-1]) == title, "Inconsistent controller registration history")
        return next(r["id"] for r in ordered if protected_title(r) == title)
    raise ValueError(f"Incomplete controller registrations for GPU run {parent['id']}; retry selection on run {run_id}")


def title_policy(title):
    """Encode only the PR title flags that affect CI selection."""
    return "".join("1" if re.search(regex, title, re.I) else "0" for regex in
                   (r"\[skip ci\]", r"\[databricks\]", r"\[reduced-it\]", r"\[serial[ -]ut\]"))


def verify(run, number, *, selected=None):
    """Verify the current PR identity; after selection, keep the exact base and merge already chosen."""
    head = run["head_sha"]
    deadline = time.monotonic() + 45
    initial = None

    def remaining():
        """Return the time left in the shared merge-readiness budget."""
        left = deadline - time.monotonic()
        check(left > 0, f"Timed out waiting for the test merge of PR #{number}")
        return left

    for delay in (0, 2, 5):
        if delay:
            check(remaining() > delay, f"Timed out waiting for the test merge of PR #{number}")
            time.sleep(delay)
            copy = api(f"git/ref/heads/{run['head_branch']}", timeout=remaining())
            check(copy["object"]["sha"] == head, "Copied branch has advanced")
        pr = api(f"pulls/{number}", timeout=remaining())
        base, merge = selected if selected is not None else (pr["base"]["sha"], pr.get("merge_commit_sha"))
        check(pr["number"] == int(number) and pr["state"] == "open" and pr["head"]["sha"] == head
              and pr["base"]["repo"]["full_name"] == REPO, "PR is closed or no longer matches the copied head")
        if selected is None:
            check(pr["mergeable"] is True or pr["mergeable"] is None, "No current testable PR merge")
        shas = (base, head) if selected is None and merge is None else (base, head, merge)
        check(all(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}", sha) for sha in shas), "Invalid PR revision")
        policy = title_policy(pr["title"])
        identity = (pr["base"]["ref"], base, pr["head"]["repo"]["full_name"], pr["head"]["ref"], policy)
        check(initial is None or initial == identity, "PR source, target or test policy changed while waiting")
        initial = identity
        revisions = {"base": base, "head": head, "merge": merge, "policy": policy}
        for key, value in {"head": head, "merge": merge, "policy": policy, "target": pr["base"]["ref"]}.items():
            expected = os.environ.get("EXPECTED_" + key.upper())
            check(not expected or (key == "merge" and value is None) or expected == value,
                  "PR revision changed after selection")
        if selected is None and (pr["mergeable"] is None or merge is None):
            reason = "GitHub has not computed a test merge"
            continue
        commit = api(f"git/commits/{merge}", timeout=remaining())
        check(commit["sha"] == merge, "Unexpected synthetic merge commit identity")
        parents = [p["sha"] for p in commit["parents"]]
        if selected is not None:
            check(parents == [base, head], "Selected merge does not have the selected base and PR head as parents")
        elif len(parents) == 2 and parents[1] == head and parents[0] != base:
            # pulls.get can lag the merge ref after the target advances. Corroborate its first parent.
            target = pr["base"]["ref"]
            live = api(f"git/ref/heads/{quote(target, safe='/')}", timeout=remaining())
            obj = live.get("object") if isinstance(live, dict) else None
            check(isinstance(obj, dict) and live.get("ref") == f"refs/heads/{target}"
                  and obj.get("type") == "commit" and isinstance(obj.get("sha"), str)
                  and re.fullmatch(r"[0-9a-f]{40}", obj["sha"]), f"Invalid target branch ref: {target}")
            if parents[0] == obj["sha"]:
                print(f"Verified merge base {parents[0]} against refs/heads/{target} (PR reported {base})",
                      file=sys.stderr)
            base = revisions["base"] = obj["sha"]
        if parents == [base, head]:
            expected = os.environ.get("EXPECTED_BASE")
            check(not expected or expected == base, "PR revision changed after selection")
            return pr, revisions
        reason = f"Synthetic merge {merge} has unexpected parents: expected {[base, head]}, got {parents}"
        check(not os.environ.get("EXPECTED_MERGE"), reason)  # A pinned Git commit cannot acquire new parents.
    raise ValueError(f"PR #{number} after 3 readiness checks: {reason}")


def db_rows(candidate, revisions, title):
    """Select Databricks runtime and test-part pairs for the verified merge."""
    plan = json.loads(subprocess.check_output([
        sys.executable, "-I", str(HERE / "select-impact.py"), "--repo", str(candidate),
        "--base", revisions["base"], "--head", revisions["head"], "--merge", revisions["merge"],
    ], env={"PATH": os.environ["PATH"], "PR_TITLE": title}, timeout=90))
    check(type(plan["run"]) is bool and type(plan["reduced_it"]) is bool
          and plan["reduced_it"] == (revisions["policy"][2] == "1"), "Invalid Databricks selection")
    if not plan["run"]:
        return []
    versions = json.loads(subprocess.check_output([
        sys.executable, "-I", str(HERE / "runtimes.py"), "--candidate", str(candidate), "--merge-sha", revisions["merge"],
    ], timeout=45))
    check(isinstance(versions, dict) and versions and all(re.fullmatch(r"[0-9]+\.[0-9]+", v) for v in versions),
          "No supported Databricks runtime found for the selected merge")
    return [dict(kind="databricks", group=f"db-{version}-part{n}", runtime=version, mode=f"CI_PART{n}")
            for version in sorted(versions) for n in (1, 2)]


def eligible_branch(branch, policy, *, catalog_text=None):
    """Check whether the target release or main branch and skip policy allow GPU CI."""
    catalog = json.loads(GPU_POLICY.read_text(encoding="utf-8") if catalog_text is None else catalog_text)
    minimum = catalog.get("minimum_release") if isinstance(catalog, dict) else None
    check(isinstance(minimum, str) and re.fullmatch(RELEASE_VERSION, minimum),
          f"Expected minimum_release in YY.MM format in {GPU_POLICY}")
    release = re.fullmatch(rf"release/({RELEASE_VERSION})", branch)
    return policy[0] == "0" and (branch == "main" or bool(release and release[1] >= minimum))


def standalone_rows(candidate, revisions):
    """Run the trusted standalone selector on the candidate and validate its matrix rows."""
    if revisions["branch"] != "main":
        # Read the selected merge's verified first parent. Only an absent catalog uses the first-rollout floor.
        path = ".github/gpu-ci-suites.json"
        base = revisions["base"]
        entry = subprocess.check_output(["git", "ls-tree", base, "--", path], cwd=candidate)
        text = subprocess.check_output(["git", "show", f"{base}:{path}"], cwd=candidate) if entry else None
        if not eligible_branch(revisions["branch"], revisions["policy"], catalog_text=text):
            return []
    matrix = json.loads(subprocess.check_output([
        "bash", str(HERE.parent / "gpu-ci" / "select-groups.sh"), str(candidate), revisions["base"], revisions["merge"],
    ], cwd=HERE.parents[2], timeout=90))
    rows = matrix["include"]
    check(isinstance(rows, list) and all(r["kind"] in ("unit", "integration") for r in rows),
          "Invalid standalone GPU selection")
    return rows


def require_lanes(rows):
    """Verify successful job and step receipts for the selected lanes across attempts."""
    # python -I: load only trusted controller code, never the checked-out candidate.
    sys.path.insert(0, str(HERE.parent / "gpu-ci"))
    from job_receipts import require_lanes as verify_jobs

    verify_jobs(int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"]), rows,
                selection_attempt=int(os.environ["SELECTION_ATTEMPT"]), api=api)


def main():
    """Verify the approved source, plan Databricks cells or confirm their workload results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", action="store_true", help="Identify the sole protected controller for this approval")
    parser.add_argument("--candidate", type=Path, help="Also select tests for the checked-out merge")
    parser.add_argument("--cell", action="store_true", help="Verify this Databricks runtime and part before allocation")
    parser.add_argument("--receipt", action="store_true", help="Confirm the required DB builds and tests")
    args = parser.parse_args()
    if args.cell and not args.candidate:
        parser.error("--cell requires --candidate")
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    check(os.environ["GITHUB_EVENT_NAME"] == "workflow_run" and event["action"] == "requested"
          and event["workflow_run"]["run_attempt"] == 1,
          "Databricks can start only on the original native GPU run")
    # The original copy starts Databricks once. Later standalone results and retries are independent.
    run, number = request(event["workflow_run"], allow_newer_attempt=True, registering=args.owner)
    if args.owner:
        owner = controller_owner(run)
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            print(f"controller={owner}", file=out)
        print(f"Databricks controller for GPU run {run['id']}: {owner}")
        return
    selected = None
    if args.candidate or args.receipt:
        check(all(os.environ.get("EXPECTED_" + k) for k in ("BASE", "HEAD", "MERGE", "TARGET", "POLICY")),
              "Missing trusted Databricks selection revision")
        selected = (os.environ["EXPECTED_BASE"], os.environ["EXPECTED_MERGE"])
    pr, revisions = verify(run, number, selected=selected)
    if args.receipt:
        check(os.environ["PLAN_RESULT"] == "success", "Databricks selection did not pass")
        rows = json.loads(os.environ["MATRIX"])["include"]
        check(isinstance(rows, list) and all(r["kind"] == "databricks" for r in rows)
              and os.environ["LANE_RESULT"] == ("success" if rows else "skipped"),
              "Selected Databricks cells did not all pass")
        if rows:
            require_lanes(rows)
        return
    target = pr["base"]["ref"]
    eligible = eligible_branch(target, revisions["policy"])
    outputs = {**revisions, "base_branch": target, "pull_number": number, "eligible": str(eligible).lower()}
    if args.candidate:
        candidate = args.candidate.resolve()
        rows = db_rows(candidate, revisions, pr["title"]) if eligible else []
        if args.cell:
            check(any((r["runtime"], r["mode"]) == (os.environ["DB_RUNTIME"], os.environ["DB_MODE"]) for r in rows),
                  "Databricks cell is not selected for this merge")
        else:
            # Standalone workers use this module from a sparse checkout without the DB planner.
            sys.path.insert(0, str(HERE))
            from profiles import secret_names

            check(len(rows) <= MAX_LANES, f"GPU CI selected {len(rows)} lanes; at most {MAX_LANES} fit on one job receipt page")
            check(len({r["group"] for r in rows}) == len(rows), "Duplicate GPU CI lane groups")
            outputs.update(matrix=json.dumps({"include": rows}, separators=(",", ":")),
                           profile_keys=json.dumps(secret_names(), separators=(",", ":")),
                           selection_attempt=os.environ["GITHUB_RUN_ATTEMPT"])
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        for name, value in outputs.items():
            print(f"{name}={value}", file=out)


if __name__ == "__main__":
    main()
