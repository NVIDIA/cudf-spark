# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the copy bot's PR revision and candidate merge checkout before executing candidate scripts."""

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
NATIVE_WORKFLOW = ".github/workflows/gpu-premerge.yml"
HERE = Path(__file__).resolve().parent
GPU_POLICY = HERE.parents[1] / "gpu-ci-suites.json"
RELEASE_VERSION = r"[0-9]{2}\.(?:0[1-9]|1[0-2])"
# The native approval admits at most four DB cells; never silently drop a runtime.
MAX_LANES = 4
MODE_SLUGS = {
    "CI_PART1": "part1",
    "CI_PART2": "part2",
    "DELTA_LAKE_ONLY": "delta",
    "TARGETED": "targeted",
    "BUILD_ONLY": "build",
}
VALID_MODES = tuple(MODE_SLUGS)
TARGET_RE = re.compile(r"(?:[a-z0-9_]+/)*[a-z0-9_]+_test\.py(?:::test_[a-zA-Z0-9_]+)?")
MAX_TARGETS = 256


class GitHubReadUnavailable(ValueError):
    """The GET could not complete within its transient retry budget."""


def api(path, *, timeout=45):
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

    for delay in (0, 2, 5, 5, 5, 5):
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
        head_repo = (pr["head"].get("repo") or {}).get("full_name")
        identity = (pr["base"]["ref"], head_repo, pr["head"]["ref"], policy)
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
        try:
            commit = api(f"git/commits/{merge}", timeout=remaining())
        except ValueError as exc:
            if selected is None and not os.environ.get("EXPECTED_MERGE") and "HTTP 404" in str(exc):
                reason = f"Synthetic merge {merge} is not readable yet"
                continue
            raise
        check(commit["sha"] == merge, "Unexpected synthetic merge commit identity")
        parents = [p["sha"] for p in commit["parents"]]
        if selected is not None:
            check(parents == [base, head], "Selected merge does not have the selected base and PR head as parents")
        elif len(parents) == 2 and parents[1] == head and parents[0] != base:
            # pulls.get and refs/heads/<target> can advance independently of merge_commit_sha.
            # Accept parents[0] only when it is verified as an ancestor of refs/heads/<target>.
            if isinstance(parents[0], str) and re.fullmatch(r"[0-9a-f]{40}", parents[0]):
                target = pr["base"]["ref"]
                try:
                    lineage = api(f"compare/{parents[0]}...refs/heads/{quote(target, safe='/')}?per_page=1",
                                  timeout=remaining())
                except ValueError as exc:
                    if not os.environ.get("EXPECTED_MERGE") and "HTTP 404" in str(exc):
                        reason = f"Synthetic merge base {parents[0]} is not readable yet"
                        continue
                    raise
                merge_base = (lineage.get("merge_base_commit") or {}).get("sha") if isinstance(lineage, dict) else None
                if (isinstance(lineage, dict) and lineage.get("status") in ("ahead", "identical")
                        and merge_base == parents[0]):
                    print(f"Verified merge base {parents[0]} against refs/heads/{target} (PR reported {base})",
                          file=sys.stderr)
                    base = revisions["base"] = parents[0]
        if parents == [base, head]:
            expected = os.environ.get("EXPECTED_BASE")
            check(not expected or expected == base, "PR revision changed after selection")
            return pr, revisions
        reason = f"Synthetic merge {merge} has unexpected parents: expected {[base, head]}, got {parents}"
        check(not os.environ.get("EXPECTED_MERGE"), reason)  # A pinned Git commit cannot acquire new parents.
    raise ValueError(f"PR #{number} after 6 readiness checks: {reason}")


def validate_targets(targets, mode):
    """Validate optional Databricks pytest targets against mode and safe target syntax."""
    if targets is None:
        check(mode != "TARGETED", "TARGETED mode requires pytest targets")
        return None
    check(mode in ("TARGETED", "DELTA_LAKE_ONLY"),
          "Databricks pytest targets are only permitted for TARGETED or DELTA_LAKE_ONLY")
    check(isinstance(targets, list) and bool(targets) and len(targets) <= MAX_TARGETS
          and len(targets) == len(set(targets))
          and all(isinstance(t, str) and TARGET_RE.fullmatch(t) for t in targets),
          "Invalid Databricks pytest targets")
    return list(targets)


def db_rows(candidate, revisions, title):
    """Select Databricks runtime and test-part pairs for the verified merge."""
    plan = json.loads(subprocess.check_output([
        sys.executable, "-I", str(HERE / "select-impact.py"), "--repo", str(candidate),
        "--base", revisions["base"], "--head", revisions["head"], "--merge", revisions["merge"],
    ], env={"PATH": os.environ["PATH"], "PR_TITLE": title}, timeout=90))
    check(type(plan["run"]) is bool and type(plan["reduced_it"]) is bool
          and plan["reduced_it"] == (revisions["policy"][2] == "1"), "Invalid Databricks selection")
    modes = plan.get("modes")
    if modes is None:
        modes = ["CI_PART1", "CI_PART2"]
    check(modes in (["CI_PART1", "CI_PART2"], ["DELTA_LAKE_ONLY"], ["TARGETED"], ["BUILD_ONLY"]),
          "Invalid Databricks selection")
    targets = validate_targets(plan.get("targets"), modes[0] if len(modes) == 1 else "")
    selected_runtimes = plan.get("runtimes")
    if selected_runtimes is not None:
        check(isinstance(selected_runtimes, list) and selected_runtimes
              and len(selected_runtimes) == len(set(selected_runtimes))
              and all(isinstance(v, str) and re.fullmatch(r"[0-9]+\.[0-9]+", v) for v in selected_runtimes),
              "Invalid Databricks selection")
    if not plan["run"]:
        return []
    versions = json.loads(subprocess.check_output([
        sys.executable, "-I", str(HERE / "runtimes.py"), "--candidate", str(candidate), "--merge-sha", revisions["merge"],
    ], timeout=45))
    check(isinstance(versions, dict) and versions and all(re.fullmatch(r"[0-9]+\.[0-9]+", v) for v in versions),
          "No supported Databricks runtime found for the selected merge")
    if selected_runtimes is not None:
        check(set(selected_runtimes).issubset(versions),
              "Selected Databricks runtime is not supported for the selected merge")
        target_versions = sorted(selected_runtimes)
    else:
        target_versions = sorted(versions)
    rows = []
    for version in target_versions:
        for mode in modes:
            row = dict(kind="databricks", group=f"db-{version}-{MODE_SLUGS[mode]}", runtime=version, mode=mode)
            if targets is not None:
                row["targets"] = list(targets)
            rows.append(row)
    check(len(rows) <= MAX_LANES, f"Selected {len(rows)} Databricks cells; this workflow allows at most {MAX_LANES}")
    return rows


def eligible_branch(branch, policy, *, catalog_text=None):
    """Check whether the target release or main branch and skip policy allow GPU CI."""
    catalog = json.loads(GPU_POLICY.read_text(encoding="utf-8") if catalog_text is None else catalog_text)
    minimum = catalog.get("minimum_release") if isinstance(catalog, dict) else None
    check(isinstance(minimum, str) and re.fullmatch(RELEASE_VERSION, minimum),
          f"Expected minimum_release in YY.MM format in {GPU_POLICY}")
    release = re.fullmatch(rf"release/({RELEASE_VERSION})", branch)
    return policy[0] == "0" and (branch == "main" or bool(release and release[1] >= minimum))


def eligible_target(candidate, merge, branch, policy, *, base=None):
    """Validate target eligibility strictly from the verified PR merge's suite catalog."""
    if policy[0] != "0":
        return False
    is_release = bool(re.fullmatch(rf"release/{RELEASE_VERSION}", branch))
    if branch != "main" and not is_release:
        return False
    path = ".github/gpu-ci-suites.json"
    entry = subprocess.check_output(["git", "--no-replace-objects", "ls-tree", merge, "--", path], cwd=candidate)
    if not entry:
        if is_release:
            base_entry = (
                subprocess.check_output(["git", "--no-replace-objects", "ls-tree", base, "--", path], cwd=candidate)
                if base is not None
                else b""
            )
            if not base_entry:
                # Pre-catalog release branch (neither base nor merge has a GPU suite catalog).
                return False
        check(False, f"Missing {path} in selected merge {merge}")
    text = subprocess.check_output(["git", "--no-replace-objects", "show", f"{merge}:{path}"], cwd=candidate)
    return eligible_branch(branch, policy, catalog_text=text)


def standalone_rows(candidate, revisions):
    """Select standalone matrix rows after the shared target eligibility check."""
    matrix = json.loads(subprocess.check_output([
        "bash", str(HERE.parent / "gpu-ci" / "select-groups.sh"), str(candidate), revisions["base"], revisions["merge"],
    ], cwd=HERE.parents[2], timeout=90))
    rows = matrix["include"]
    check(isinstance(rows, list) and all(r["kind"] in ("unit", "integration") for r in rows),
          "Invalid standalone GPU selection")
    return rows


def native_pr():
    """Return the PR number only for the protected GPU workflow on an approved numeric copy branch."""
    ref = os.environ["GITHUB_REF"]
    match = re.fullmatch(r"refs/heads/pull-request/([1-9][0-9]*)", ref)
    check(match and os.environ["GITHUB_REPOSITORY"] == REPO and os.environ["GITHUB_EVENT_NAME"] == "push"
          and os.environ["GITHUB_WORKFLOW_REF"] == f"{REPO}/{NATIVE_WORKFLOW}@{ref}"
          and os.environ["GITHUB_REF_PROTECTED"] == "true" and os.environ["GITHUB_ACTOR"] == "copy-pr-bot[bot]",
          "Expected the protected native copy-bot GPU workflow")
    return match[1]


def verify_candidate_parents(candidate, base, head, merge):
    """Verify candidate checkout HEAD is merge and its ordered parents are [base, head]."""
    check(subprocess.check_output(
        ["git", "--no-replace-objects", "-C", str(candidate), "rev-parse", "HEAD"], text=True,
    ).strip() == merge, "Candidate checkout is not the selected Databricks merge")
    parents = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", str(candidate), "show", "-s", "--format=%P", "HEAD"], text=True,
    ).strip().split()
    check(parents == [base, head], "Candidate checkout parents do not match the selected base and PR head")


def verify_cell(candidate, *, bootstrap=False):
    """Bind this cell to the native bot run's selected merge, PR policy and runtime plan."""
    number = native_pr()
    expected = {k: os.environ["EXPECTED_" + k.upper()] for k in ("base", "merge", "head", "target", "policy")}
    head, run, attempt = (os.environ[k] for k in ("GITHUB_SHA", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"))
    check(all(re.fullmatch(r"[0-9a-f]{40}", expected[k]) for k in ("base", "merge", "head"))
          and expected["head"] == head and re.fullmatch(r"0[01]{3}", expected["policy"]),
          "Invalid or skipped native Databricks selection")
    sys.path.insert(0, str(HERE.parent / "gpu-ci"))
    sys.path.insert(0, str(HERE))
    from standalone import active_copy

    pr, revisions = active_copy(number, head, run, attempt, worker=True, selected=(expected["base"], expected["merge"]))
    check(pr["base"]["ref"] == expected["target"] and all(revisions[k] == expected[k] for k in revisions),
          "Databricks source or policy changed after selection")
    verify_candidate_parents(candidate, revisions["base"], revisions["head"], revisions["merge"])
    if bootstrap:
        return
    check(eligible_target(candidate, revisions["merge"], expected["target"], revisions["policy"],
                          base=revisions["base"]),
          "Databricks target is ineligible under the selected merge policy")
    rows = db_rows(candidate, revisions, pr["title"])
    raw_targets = os.environ.get("DB_TARGETS_JSON", "")
    expected_targets = json.loads(raw_targets) if raw_targets else None
    matched = [r for r in rows if (r["runtime"], r["mode"]) == (os.environ["DB_RUNTIME"], os.environ["DB_MODE"])]
    check(len(matched) == 1 and matched[0].get("targets") == expected_targets,
          "Databricks cell is not selected for this merge")


def main():
    """Verify a native Databricks cell immediately before the credentialed workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--bootstrap", action="store_true",
                        help="Verify PR identity and candidate merge parents before executing candidate scripts")
    args = parser.parse_args()
    verify_cell(args.candidate.resolve(), bootstrap=args.bootstrap)


if __name__ == "__main__":
    main()
