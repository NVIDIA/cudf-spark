# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One reviewed AWS2 diagnostic. A lost create response never authorizes another create."""

import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


CONTROL = "8cbed59fe8afa7000ce0574afbf8a1b5eac05c23"
REPO = "NVIDIA/cudf-spark"
BRANCH = "pull-request/17162"
WORKFLOW = ".github/workflows/17162-validation-aws2.yml"
CASE = "range" + "_test.py::test_simple_" + "range"
NODE = "g4dn.4xlarge"


def require(ok, reason):
    """Reject an unverified condition rather than allocating or crediting the run."""
    if not ok:
        raise ValueError(reason)


def gate():
    """Bind the approved run to this workflow and the immutable control checkout."""
    e = os.environ
    ref = "refs/heads/" + BRANCH
    require(e["GITHUB_REPOSITORY"] == REPO and e["GITHUB_REF"] == ref and
            e["GITHUB_WORKFLOW_REF"] == f"{REPO}/{WORKFLOW}@{ref}" and
            e["GITHUB_EVENT_NAME"] == "push" and e["GITHUB_ACTOR"] == "copy-pr-bot[bot]" and
            e["GITHUB_RUN_ATTEMPT"] == "1" and e["GITHUB_RUN_ID"] == e["APPROVED_RUN"] and
            re.fullmatch(r"[1-9][0-9]*", e["APPROVED_RUN"]) and
            re.fullmatch("[0-9a-f]{40}", e["APPROVED_MERGE"]) and
            re.fullmatch("[0-9a-f]{40}", e["GITHUB_SHA"]) and e["GITHUB_WORKFLOW_SHA"] == e["GITHUB_SHA"],
            "Not the independently approved first bot push for PR 17162")


def verify():
    """Corroborate both parents of the immutable merge with the open PR and current refs."""
    head, merge = os.environ["GITHUB_SHA"], os.environ["APPROVED_MERGE"]
    pr, rev = source.verify({"head_branch": BRANCH, "head_sha": head}, "17162")
    require(pr["base"]["ref"] == "main" and rev["merge"] == merge and rev["policy"][0] == "0",
            "Approved merge, target or skip policy changed")
    for branch, expected in ((BRANCH, head), ("main", rev["base"])):
        ref = source.api(f"git/ref/heads/{branch}")
        require(ref["ref"] == "refs/heads/" + branch and ref["object"]["type"] == "commit" and
                ref["object"]["sha"] == expected, "Current branch no longer matches approval")
    parents = subprocess.check_output(["git", "--no-replace-objects", "-C", "objects", "show", "-s",
                                       "--format=%H %P", "HEAD"], text=True).split()
    require(parents == [merge, rev["base"], head], "Fetched merge does not match the approved parents")
    workload.source_manifest("objects", merge)
    require(attempts.discover(Path("objects"), merge).get("17.3") == "4.0.0", "DBR 17.3 is not enabled")
    print(f"Verified PR 17162: base={parents[1]} head={head} tested merge={merge}")


def terminal_run():
    """Allow independent operator recovery only for the exact concluded sandbox run and tested head."""
    rid, merge = os.environ["APPROVED_RUN"], os.environ["APPROVED_MERGE"]
    require(re.fullmatch(r"[1-9][0-9]*", rid) and re.fullmatch("[0-9a-f]{40}", merge), "Invalid recovery pins")
    run = source.api(f"actions/runs/{rid}/attempts/1")
    commit = source.api(f"git/commits/{merge}")
    require(run["id"] == int(rid) and run["run_attempt"] == 1 and run["status"] == "completed" and
            run["conclusion"] and run["path"] == WORKFLOW and run["event"] == "push" and
            run["head_repository"]["full_name"] == REPO and run["head_branch"] == BRANCH and
            run["actor"]["login"] == "copy-pr-bot[bot]" and commit["sha"] == merge and
            len(commit["parents"]) == 2 and commit["parents"][1]["sha"] == run["head_sha"],
            "Cannot establish the terminal sandbox run and tested head; refusing recovery")


def inventory(api, tag):
    """Search the entire sandbox inventory; a partial page sequence is not proof of ownership."""
    params = {"page_size": 50}
    seen, matches = set(), []
    for _ in range(100):
        page = api("GET", attempts.https.CLUSTERS + "/list", **params)
        require(isinstance(page, dict) and not set(page) - {"clusters", "prev_page_token", "next_page_token"}
                and isinstance(page.get("clusters", []), list), "Invalid cluster listing")
        for row in page.get("clusters", []):
            cid = attempts.https.identifier(row, "cluster_id")
            if row.get("cluster_name") == tag or (row.get("custom_tags") or {}).get("CI_BUILD_TAG") == tag:
                matches.append(cid)
        token = page.get("next_page_token", "")
        if token == "":
            return matches
        require(isinstance(token, str) and token not in seen, "Invalid cluster inventory continuation")
        seen.add(token)
        params["page_token"] = token
    raise RuntimeError("Cluster inventory exceeded page limit")


def controller_env():
    """Use only the dedicated environment's AWS2 endpoint, expected principal and compute policy."""
    e = os.environ
    fields = {"SANDBOX_HOST": "SANDBOX_17162_HOST", "SANDBOX_CREATOR": "SANDBOX_17162_CREATOR",
              "SANDBOX_POLICY": "SANDBOX_17162_POLICY_ID", "DATABRICKS_SANDBOX_TOKEN": "DATABRICKS_AWS2_TOKEN"}
    missing = [name for key, name in fields.items() if not e.get(key, "").strip()]
    require(not missing, "Missing AWS2 sandbox settings: " + ", ".join(missing))
    require(re.fullmatch(r"https://[a-z0-9.-]+\.cloud\.databricks\.com", e["SANDBOX_HOST"]),
            "Invalid AWS2 sandbox setting: SANDBOX_17162_HOST")
    require(e["SANDBOX_CREATOR"].strip() == e["SANDBOX_CREATOR"],
            "Invalid AWS2 sandbox setting: SANDBOX_17162_CREATOR")
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", e["SANDBOX_POLICY"]),
            "Invalid AWS2 sandbox setting: SANDBOX_17162_POLICY_ID")
    token = e["DATABRICKS_SANDBOX_TOKEN"]
    require(token.isascii() and token.isprintable() and token == token.strip(),
            "Invalid AWS2 sandbox setting: DATABRICKS_AWS2_TOKEN")
    tag = f"pr17162-aws2-{e['APPROVED_RUN']}-1"
    return dict(DATABRICKS_HOST=e["SANDBOX_HOST"], DATABRICKS_TOKEN=e["DATABRICKS_SANDBOX_TOKEN"],
                CI_CREATOR=e["SANDBOX_CREATOR"], CI_REPO=REPO, CI_WORKFLOW=WORKFLOW,
                WORKSPACE="pr17162-sandbox", NODE_NAME=tag, DB_TYPE="aws2", BUILD_TAG=tag, DB_RUNTIME="17.3",
                DATABRICKS_RUNTIME="17.3.x-gpu-ml-scala2.13", DATABRICKS_DRIVER=NODE, DATABRICKS_WORKER=NODE,
                DATABRICKS_CLOUD="aws", IDLE_TIMEOUT="10", BASE_SPARK_VERSION="4.0.0")


def owned(api, env, cid):
    """Check the policy as well as the pinned controller's creator, name, workflow and tags."""
    info = attempts.owned(api, env, cid)
    require(info.get("policy_id") == os.environ["SANDBOX_POLICY"], "Wrong cluster policy; refusing to act")
    return info


def cleanup(api, env, path):
    """Recover a unique lost ID by tag, or leave an explicit unresolved receipt; never reallocate."""
    state = json.loads(path.read_text())
    tag = env["BUILD_TAG"]
    if not state["cluster_id"]:
        for delay in (0, 5, 15, 30):
            time.sleep(delay)
            ids = inventory(api, tag)
            if ids:
                require(len(ids) == 1, f"Ambiguous cluster identity for {tag}; manual reconciliation required")
                owned(api, env, ids[0])
                state["cluster_id"] = ids[0]
                attempts.save_state(path, state)
                break
        require(state["cluster_id"], f"No confirmed cluster ID for {tag}; do not retry; owner must reconcile")
    cid = state["cluster_id"]
    if not state.get("purge_requested"):
        owned(api, env, cid)
    attempts.cleanup(path, env, cid)
    print(f"Confirmed terminated and removed: tag={tag}, cluster_id={cid}", flush=True)


CASE_CHECK = """
if report["ok"]:
    cases = [(c.get("classname", "").split(".")[-1], c.get("name")) for path in
             (SOURCE / "scala2.13/integration_tests/target").glob("run_dir*/TEST-pytest-*.xml")
             for c in ET.parse(path).getroot().iter("testcase")]
    if cases != [("range" + "_test", "test_simple_" + "range")] or report["junit"] != [1, 0, 0]:
        raise ValueError("Expected exactly one passing range GPU case")
"""


def exercise(api, cid, manifest):
    """Run the actual candidate launchers on the driver and distinguish expected from product failure."""
    fmt = (workload.HERE / "console_filter.py").read_text()
    driver = (workload.DB / "workload_v2.py").read_text()
    capture = (workload.HERE / "capture_console.py").read_text()
    for phase, minutes in (("build", 83), ("test", 32), ("negative control", 2)):
        if phase == "negative control":
            payload = "raise SystemExit(42)"
        else:
            plan = dict(phase=phase, runtime="17.3", spark="4.0.0", mode="CI_PART1", reduced=False, source=manifest)
            # Product scripts may populate DBFS on cache misses. Use a driver-local cache instead.
            setup = "import os, tempfile\nos.environ['DBFS_CACHE_DIR'] = tempfile.mkdtemp()\n"
            if phase == "test":
                setup += f"os.environ.update(TESTS={CASE!r}, TEST_PARALLEL='0')\n"
            files = {"capture.py": setup + capture}
            payload = driver + f"\nreport = run_phase({plan!r}, {files!r}, Path.cwd())\n"
            if phase == "test":
                payload += CASE_CHECK
            payload += "\nprint(json.dumps(report))\n"
        with workload.command_context(api, cid) as query:
            report, _ = workload.run_driver(query, payload, hashlib.sha256(payload.encode()).hexdigest(),
                                            fmt, deadline_seconds=minutes * 60, label=phase)
        if phase == "negative control":
            require(report.get("ok") is False and report.get("exit") == 42, "Expected driver exit 42 was not observed")
            print("Negative control: driver returned exit 42 as expected; no retry")
        else:
            # Only typed counts and exit evidence belong in the public run, never arbitrary driver streams.
            rc = workload.finish_phase(plan, report, {key: [] for key in attempts.https.CHANNELS})
            require(rc == 0, f"Candidate {phase} failed (exit={rc}); no replacement")
            print(f"Confirmed {phase}: " + (CASE if phase == "test" else manifest["revision"]), flush=True)


def preflight(api, env, path):
    """Check eligibility without allocating; the ready receipt means no create was submitted."""
    tag = env["BUILD_TAG"]
    require(not os.path.lexists(path), f"Create intent already exists for {tag}; reconcile before retry")
    require(not inventory(api, tag), f"Cluster already exists for {tag}; refusing to create")
    create_intent(path.with_suffix(".ready"), env)


def run(api, env, path):
    """Claim the trusted preflight receipt once, before any create can reach the provider."""
    ready = path.with_suffix(".ready")
    state = json.loads(ready.read_text())
    require(not os.path.lexists(path) and state["cluster_id"] is None and
            all(state[k] == env[v] for k, v in attempts.IDENTITY.items()),
            "Missing or mismatched AWS2 create intent")
    manifest = workload.source_manifest("objects", os.environ["APPROVED_MERGE"])
    spec = dict(attempts.cluster_spec(env), policy_id=os.environ["SANDBOX_POLICY"])
    tag = env["BUILD_TAG"]
    print(f"Submitting one AWS2 create: tag={tag}, merge={manifest['revision']}", flush=True)
    ready.rename(path)
    result = api("POST", attempts.https.CLUSTERS + "/create", **spec)
    cid = attempts.https.identifier(result, "cluster_id")
    print(f"AWS2 allocation: tag={tag}, cluster_id={cid}", flush=True)
    attempts.save_state(path, dict(state, cluster_id=cid))
    info = attempts.https.wait("Sandbox GPU startup", lambda: owned(api, env, cid), "state", "RUNNING",
                               {"PENDING", "RESTARTING", "RESIZING"}, 25 * 60)
    require(all(info.get(k) == spec[k] for k in ("num_workers", "spark_version", "node_type_id",
                "data_security_mode", "single_user_name", "autotermination_minutes")) and
            (info.get("driver_node_type_id") or info["node_type_id"]) == NODE,
            "Allocated cluster does not match the bounded sandbox spec")
    exercise(api, cid, manifest)


def create_intent(path, env):
    """Create a private, never-overwritten receipt for allocation or independent tag reconciliation."""
    state = dict(schema=1, cluster_id=None, **{k: env[v] for k, v in attempts.IDENTITY.items()})
    with path.open("x") as f:
        json.dump(state, f)
    return state


def main(op):
    """Needing cleanup is independent of whether the candidate PR or its branch is still open."""
    if op == "recover":
        terminal_run()
    else:
        gate()
    if op == "verify":
        verify()
        return
    state = Path(os.environ["RUNNER_TEMP"]) / f"pr17162-aws2-{os.environ['APPROVED_RUN']}.json"
    if op == "cleanup" and not os.path.lexists(state):
        require(state.with_suffix(".ready").is_file(), "No local receipt; reconcile the ownership tag independently")
        print("AWS2 create was not submitted; no cleanup required")
        return
    env = controller_env()
    api = workload.workspace_api(env["DATABRICKS_HOST"], env["DATABRICKS_TOKEN"])
    require(api("GET", "/api/2.0/preview/scim/v2/Me", attributes="userName").get("userName") == env["CI_CREATOR"],
            "Sandbox principal does not match the approved identity")
    if op == "preflight":
        preflight(api, env, state)
        return
    if op == "run":
        run(api, env, state)
        return
    if op in ("cleanup", "recover"):
        if op == "recover" and not state.exists():
            create_intent(state, env)
        require(state.is_file(), "No local receipt; reconcile the ownership tag independently")
        cleanup(api, env, state)
        return
    raise ValueError("Unknown sandbox operation")


if __name__ == "__main__":
    control = Path(os.environ["GITHUB_WORKSPACE"]).resolve() / "control"
    require(subprocess.check_output(["git", "-C", str(control), "rev-parse", "HEAD"], text=True).strip() == CONTROL,
            "Missing immutable control checkout")
    sys.path.insert(0, str(control / ".github/workflows/databricks-ci"))
    import attempts
    import source
    import workload

    # This private controller uses one sandbox owner tag for create, lookup and cleanup.
    attempts.MANAGER = "cudf-spark-pr17162-validation"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("Cancelled; reconcile the sandbox ownership tag"))
    main(sys.argv[1])
