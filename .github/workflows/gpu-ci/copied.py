# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select and report GPU lanes on a copy-pr-bot push. No workspace credentials."""

import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "databricks-ci"))
from job_receipts import require_jobs
from profiles import secret_names
from source import (MODE_SLUGS, RELEASE_VERSION, api, check, db_rows,
                    eligible_target, standalone_rows, title_policy, validate_targets)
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
    # Pre-checkout and final gate only check branch shape and skip policy; merge catalog floor is verified after checkout.
    checkout = rev["policy"][0] == "0" and (
        branch == "main" or bool(re.fullmatch(rf"release/{RELEASE_VERSION}", branch))
    )
    context = dict(**rev, number=ref[1], branch=branch, checkout=str(checkout).lower())
    if selected is None:
        # JSON keeps the verified title on one output line. Only policy flags bind the final result.
        context["title_json"] = json.dumps(pr["title"])
    return context


def databricks_rows(candidate, rev):
    """Select Databricks cells using the verified merge's selection rules and runtime data."""
    title = json.loads(rev["title_json"])
    check(title_policy(title) == rev["policy"], "Databricks title policy does not match selection")
    return db_rows(candidate, rev, title)


def select():
    """Select standalone and Databricks jobs for the approved merge."""
    rev = json.loads(os.environ["REVISION"])
    rows, db = [], []
    candidate = Path("candidate").resolve()
    if rev["checkout"] == "true" and eligible_target(
        candidate, rev["merge"], rev["branch"], rev["policy"], base=rev["base"]
    ):
        rows = standalone_rows(candidate, rev)
        db = databricks_rows(candidate, rev)
    output(matrix=json.dumps({"include": rows}, separators=(",", ":")),
           db_matrix=json.dumps({"include": db}, separators=(",", ":")),
           profile_keys=json.dumps(secret_names() if db else {}, separators=(",", ":")))


def result():
    """Require the selected Databricks and standalone workloads to pass on the approved revision."""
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
    steps = {}
    for row in db:
        slug = MODE_SLUGS.get(row.get("mode"))
        check(row["kind"] == "databricks" and re.fullmatch(r"[0-9]+\.[0-9]+", row["runtime"])
              and slug is not None and row["group"] == f"db-{row['runtime']}-{slug}",
              "Invalid Databricks group")
        validate_targets(row.get("targets"), row["mode"])
        steps[f"Databricks {row['runtime']} / {row['mode']} / Cell"] = (
            "Verify the selected revision", "Build and test on Databricks")
    for row in rows:
        group = row["group"]
        check(row["kind"] in ("unit", "integration") and re.fullmatch(r"[a-z0-9-]+", group),
              "Invalid standalone job")
        steps[f"Lane {group} / Standalone"] = ("Run the shim group",)
    check(len(steps) == len(rows) + len(db), "Duplicate GPU CI group")
    if steps:
        inactive = set()
        if not rows:
            inactive.add("Lane ${{ matrix.group }}")
        if not db:
            inactive.add("Databricks ${{ matrix.runtime }} / ${{ matrix.mode }}")
        require_jobs(int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"]),
                     steps, inactive, api, int(selected["attempt"]))
    print(f"GPU CI passed: {len(db)} Databricks and {len(rows)} standalone groups")


if __name__ == "__main__":
    {"revision": lambda: output(**revision()), "select": select, "result": result}[sys.argv[1]]()
