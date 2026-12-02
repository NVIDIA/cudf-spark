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
    check(rev["policy"][0] == "0" and inputs["title-policy"] == rev["policy"]
          and inputs["base-branch"] == pr["base"]["ref"] and inputs["base-sha"] == rev["base"]
          and inputs["merge-sha"] == rev["merge"], "PR revision or test policy changed")


def active_copy(number, sha, run_id, attempt):
    branch = f"pull-request/{number}"
    check(os.environ["GITHUB_REPOSITORY"] == REPO and all(re.fullmatch(r"[1-9][0-9]*", s) for s in (number, run_id, attempt))
          and os.environ["GITHUB_REF"] == "refs/heads/" + branch
          and os.environ["GITHUB_SHA"] == sha and re.fullmatch(r"[0-9a-f]{40}", sha),
          "Invalid approved GPU source or run attempt")
    check(api(f"git/ref/heads/{branch}")["object"]["sha"] == sha, "Copied branch has advanced")
    # Also reject an older run on the same SHA when a newer copy owns the check.
    runs = api(f"actions/workflows/gpu-ci.yml/runs?branch={branch}&event=push&head_sha={sha}&per_page=1")["workflow_runs"]
    copy = runs[0] if runs else {}
    check(str(copy.get("id")) == run_id and str(copy.get("run_attempt")) == attempt
          and copy["path"] == ".github/workflows/gpu-ci.yml" and copy["event"] == "push"
          and copy["actor"]["login"] == "copy-pr-bot[bot]" and copy["head_repository"]["full_name"] == REPO
          and copy["head_branch"] == branch and copy["head_sha"] == sha
          and copy["status"] == "in_progress" and copy["conclusion"] is None,
          "Not the current active GPU CI copy-push attempt")
    return verify(copy, number)


def validate(inputs, run_id, attempt):
    row = json.loads(inputs["row"])
    check(inputs["approval-run-id"] == run_id and inputs["approval-run-attempt"] == attempt
          and row["kind"] in ("unit", "integration"), "Invalid approved GPU source or run attempt")
    pr, rev = active_copy(inputs["pull-number"], inputs["head-sha"], run_id, attempt)
    check_revision(inputs, pr, rev)
    return row, rev["policy"]


def worker():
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
