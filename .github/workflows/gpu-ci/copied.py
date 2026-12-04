# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select and report GPU lanes on a copy-pr-bot push. No workspace credentials."""

import json
import os
from pathlib import Path
import re
import runpy
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "databricks-ci"))
from job_receipts import require_jobs
from source import RELEASE_VERSION, api, check, eligible_branch, standalone_rows
from standalone import active_copy


def output(**values):
    """Append single-line step outputs for the caller's GitHub Actions job."""
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        for name, value in values.items():
            print(f"{name}={value}", file=out)


def revision(selected=None):
    """Verify the copy and identify targets whose checkout is needed for selection."""
    ref = re.fullmatch(r"refs/heads/pull-request/([1-9][0-9]*)", os.environ["GITHUB_REF"])
    check(ref and os.environ["GITHUB_EVENT_NAME"] == "push", "Expected a copied PR push")
    pr, rev = active_copy(ref[1], os.environ["GITHUB_SHA"], os.environ["GITHUB_RUN_ID"],
                          os.environ["GITHUB_RUN_ATTEMPT"], selected=selected)
    branch = pr["base"]["ref"]
    checkout = eligible_branch(branch, rev["policy"])
    if rev["policy"][0] == "0" and re.fullmatch(rf"release/{RELEASE_VERSION}", branch):
        # The copy's proposed floor cannot decide whether we inspect the target's policy.
        checkout = True
    context = dict(**rev, number=ref[1], branch=branch, checkout=str(checkout).lower())
    if selected is None:
        # JSON keeps the verified title on one output line. Only policy flags bind the final result.
        context["title_json"] = json.dumps(pr["title"])
    return context


def databricks_rows(candidate, rev):
    """Use the trusted controller's branch and path rules, with runtime data from the tested merge."""
    controller = runpy.run_path("db-control/.github/workflows/databricks-ci/source.py")
    title = json.loads(rev["title_json"])
    check(controller["title_policy"](title) == rev["policy"], "Databricks title policy does not match selection")
    if not controller["eligible_branch"](rev["branch"], rev["policy"]):
        return []
    rows = controller["db_rows"](candidate, rev, title)
    check(len(rows) <= controller["MAX_LANES"] and len({row["group"] for row in rows}) == len(rows),
          "Too many or duplicate Databricks lanes")
    return rows


def select():
    """Emit the selected GPU groups and whether main has a dispatchable worker definition."""
    rev = json.loads(os.environ["REVISION"])
    rows, db = [], []
    if rev["checkout"] == "true":
        candidate = Path("candidate").resolve()
        rows = standalone_rows(candidate, rev)
        db = databricks_rows(candidate, rev)
    registered = False
    if rows:
        # Relative workflow_call works on the first PR, before a dispatch worker exists on main.
        files = api("contents/.github/workflows?ref=main")
        check(isinstance(files, list) and 0 < len(files) < 1000, "Incomplete main workflow listing")
        registered = any(f["type"] == "file" and f["name"] == "gpu-ci-worker.yml" for f in files)
    output(matrix=json.dumps({"include": rows}, separators=(",", ":")),
           db_matrix=json.dumps({"include": db}, separators=(",", ":")), registered=str(registered).lower())


def confirm():
    """Revalidate the active copy, its PR and the policy bound to the Databricks receipt."""
    rev = revision((os.environ["EXPECTED_BASE"], os.environ["EXPECTED_MERGE"]))
    check((rev["branch"], rev["policy"]) == (os.environ["EXPECTED_TARGET"], os.environ["EXPECTED_POLICY"]),
          "Databricks target or test policy changed")


def result():
    """Require the trusted DB result and passing standalone lanes for the approved revision."""
    plan = json.loads(os.environ["PLAN"])
    check(plan["result"] == "success", "Standalone GPU selection did not succeed")
    selected = plan["outputs"]
    db = json.loads(selected["db_matrix"])["include"]
    check(isinstance(db, list) and os.environ["DB_RESULT"] == ("success" if db else "skipped"),
          f"Databricks CI did not pass the selected lanes: {os.environ['DB_RESULT']}")
    tested = revision((selected["base"], selected["merge"]))
    check(all(selected.get(k) == v for k, v in tested.items() if k != "checkout"),
          "PR changed after standalone GPU selection")
    rows = json.loads(selected["matrix"])["include"]
    check(isinstance(rows, list) and os.environ["LANE_RESULT"] == ("success" if rows else "skipped"),
          "Selected standalone GPU lanes did not all pass")
    check(selected["registered"] in ("true", "false"), "Missing standalone worker route")
    steps, inactive = {}, set()
    for row in db:
        check(row["kind"] == "databricks" and re.fullmatch(r"[0-9]+\.[0-9]+", row["runtime"])
              and row["mode"] in ("CI_PART1", "CI_PART2")
              and row["group"] == f"db-{row['runtime']}-part{row['mode'][-1]}", "Invalid Databricks group")
        steps[f"Databricks {row['runtime']} / {row['mode']}"] = ("Confirm Databricks cell build and tests",)
    if rows:
        for row in rows:
            group = row["group"]
            check(row["kind"] in ("unit", "integration") and re.fullmatch(r"[a-z0-9-]+", group),
                  "Invalid standalone job")
            queued = f"Lane {group} / Standalone"
            direct = f"Lane {group} / Direct"
            native = direct + " / worker"
            if selected["registered"] == "true":
                steps[queued] = ("Run the shim group",)
                inactive.update((direct, native))
            else:
                steps[native] = (f"Run GPU tests for {group}", "Upload group JUnit results")
                inactive.add(queued)
    check(len(steps) == len(rows) + len(db), "Duplicate GPU CI group")
    if steps:
        require_jobs(int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"]),
                     steps, inactive, api, int(selected["attempt"]))
    print(f"GPU CI passed: {len(db)} Databricks and {len(rows)} standalone groups")


if __name__ == "__main__":
    {"revision": lambda: output(**revision()), "select": select, "confirm": confirm, "result": result}[sys.argv[1]]()
