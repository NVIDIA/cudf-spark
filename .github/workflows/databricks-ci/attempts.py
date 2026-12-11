# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one Databricks matrix cell with at most one cluster creation request per admitted attempt."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
from tempfile import TemporaryDirectory
import time


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # Trusted checkout, including under python -I.
sys.path.insert(0, str(HERE.parent / "gpu-ci"))
from profiles import CLOUD
from runtimes import discover, runtime_label
from source import VALID_MODES, validate_targets
from standalone import active_run

DB = HERE.parents[2] / "jenkins/databricks"
sys.path.insert(0, str(DB))
import https_transport_v2 as https
from workload_v2 import TEST_MODES

ALLOWED_MODES = tuple(dict.fromkeys((*TEST_MODES, *VALID_MODES)))

PROVIDERS = tuple(CLOUD)
REPO = "NVIDIA/cudf-spark"
WORKFLOW = ".github/workflows/gpu-premerge.yml"
MANAGER = "cudf-spark-gpu-ci"
LEGACY_WORKFLOW = ".github/workflows/databricks-ci.yml"
LEGACY_MANAGER = "cudf-spark-databricks-ci"


def managed_tags(profile, tag, workflow=WORKFLOW):
    """Return the exact ownership tags for the native or legacy allocating workflow."""
    manager = {WORKFLOW: MANAGER, LEGACY_WORKFLOW: LEGACY_MANAGER}[workflow]
    return {"CI_MANAGED_BY": manager, "CI_REPOSITORY": REPO, "CI_WORKFLOW": workflow,
            "CI_PROFILE": profile, "CI_BUILD_TAG": tag}


# These diagnostic codes come from the provider API, not a marker on the PR driver.
PROVIDER_TERMINATIONS = {"AWS_INSUFFICIENT_INSTANCE_CAPACITY_FAILURE", "CLOUD_PROVIDER_RESOURCE_STOCKOUT",
                         "CLUSTER_OPERATION_TIMEOUT", "INSTANCE_UNREACHABLE", "SPOT_INSTANCE_TERMINATION",
                         "BOOTSTRAP_TIMEOUT"}
IDENTITY = {"workspace": "DATABRICKS_HOST", "jenkins_workspace": "WORKSPACE",
            "jenkins_node": "NODE_NAME", "build_tag": "BUILD_TAG",
            "runtime": "DB_RUNTIME", "profile": "DB_TYPE", "creator": "CI_CREATOR",
            "repository": "CI_REPO", "workflow": "CI_WORKFLOW"}


class Failure(Exception):
    pass


def require_native_workflow():
    """Require the original bot push to a protected canonical copy ref, including on job reruns."""
    ref = os.environ.get("GITHUB_REF", "")
    if (os.environ.get("GITHUB_REPOSITORY") != REPO or os.environ.get("GITHUB_EVENT_NAME") != "push"
            or os.environ.get("GITHUB_ACTOR") != "copy-pr-bot[bot]" or os.environ.get("GITHUB_REF_PROTECTED") != "true"
            or not re.fullmatch(r"refs/heads/pull-request/[1-9][0-9]*", ref)
            or os.environ.get("GITHUB_WORKFLOW_REF") != f"{REPO}/{WORKFLOW}@{ref}"):
        raise Failure("Databricks attempts require a protected copy-bot GPU CI push in " + REPO)


def state_at(path, env, expected_id=None):
    """Read saved cluster state only if its owner and cluster ID match this attempt."""
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise Failure("Missing or unreadable cluster state; no replacement permitted") from exc
    if (not isinstance(state, dict) or type(state.get("schema")) is not int or state["schema"] != 1
            or any(not env.get(v) or state.get(k) != env[v] for k, v in IDENTITY.items())):
        raise Failure("Foreign cluster state; refusing to use or delete the cluster")
    cluster = state.get("cluster_id")
    if not isinstance(cluster, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", cluster):
        raise Failure(f"No confirmed cluster ID; reconcile CI_BUILD_TAG={env['BUILD_TAG']}; no replacement permitted")
    if expected_id is not None and cluster != expected_id:
        raise Failure("Recorded cluster ID changed; refusing to act on the replacement")
    return state


def cluster_spec(env):
    """Build a dedicated single-node cluster specification for the selected profile and creator."""
    # Keep the Jenkins cloud/node/disk defaults, but use a dedicated command-capable driver.
    from clusterutils import ClusterUtils
    spec = ClusterUtils.generate_create_templ(
        None, env["BUILD_TAG"], env["DATABRICKS_RUNTIME"], int(env["IDLE_TIMEOUT"]),
        0, env["DATABRICKS_DRIVER"], env["DATABRICKS_WORKER"], env["DATABRICKS_CLOUD"],
        env.get("INIT_SCRIPT_PATHS", ""), env.get("DB_ZONE", "auto"))
    del spec["ssh_public_keys"]
    tags = managed_tags(env["DB_TYPE"], env["BUILD_TAG"])
    spec.update(cluster_name=env["BUILD_TAG"], data_security_mode="SINGLE_USER",
                single_user_name=env["CI_CREATOR"], custom_tags={**tags, "ResourceClass": "SingleNode"},
                spark_conf={"spark.databricks.cluster.profile": "singleNode", "spark.master": "local[*, 4]"})
    return spec


def save_state(path, state):
    """Replace the saved cluster state atomically."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state))
    temporary.replace(path)


def owned(api, env, cid):
    """Fetch a cluster and verify its ID, name, creator and ownership tags."""
    info = api("GET", https.CLUSTERS + "/get", cluster_id=cid)
    tags = managed_tags(env["DB_TYPE"], env["BUILD_TAG"])
    observed = info.get("custom_tags")
    if (info.get("cluster_id") != cid or info.get("cluster_name") != env["BUILD_TAG"]
            or info.get("creator_user_name") != env["CI_CREATOR"] or not isinstance(observed, dict)
            or any(observed.get(k) != v for k, v in tags.items())):
        raise Failure("Workspace returned a foreign cluster identity; refusing to use or delete it")
    return info


def confirmed_infra(info):
    """Return a confirmed infrastructure termination code to explain a failed allocation or test."""
    if info.get("state") not in {"TERMINATING", "TERMINATED", "INTERNAL_ERROR", "ERROR"}:
        return None
    reason = info.get("termination_reason")
    if not isinstance(reason, dict):
        return None
    code, kind = reason.get("code"), reason.get("type")
    if code in {"AWS_INSUFFICIENT_INSTANCE_CAPACITY_FAILURE", "CLOUD_PROVIDER_RESOURCE_STOCKOUT"}:
        return code
    if (code in PROVIDER_TERMINATIONS and kind in {"CLOUD_FAILURE", "SERVICE_FAULT"}
            and (code != "BOOTSTRAP_TIMEOUT" or kind == "SERVICE_FAULT")):
        return code
    return None


def absent_from_inventory(list_page, cid, deadline):
    """Return whether a complete cluster listing confirms the ID is absent before the deadline."""
    # Unfiltered list includes recently terminated clusters. An incomplete scan proves nothing.
    params = {"page_size": 50}
    seen = set()
    while len(seen) < 100 and time.monotonic() < deadline:
        page = list_page(params)
        if not isinstance(page, dict) or set(page) - {"clusters", "next_page_token", "prev_page_token"}:
            raise Failure("Invalid clusters/list response while confirming removal")
        rows = page.get("clusters", [])  # The API may omit an empty repeated field.
        if not isinstance(rows, list):
            raise Failure("Invalid clusters/list response while confirming removal")
        if time.monotonic() >= deadline:
            break
        for row in rows:
            listed_id = row.get("cluster_id") if isinstance(row, dict) else None
            if not isinstance(listed_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", listed_id):
                raise Failure("Invalid cluster ID in clusters/list while confirming removal")
            if listed_id == cid:
                if row.get("state") != "TERMINATED":
                    raise Failure("Purged cluster still listed without confirmed TERMINATED state")
                return False
        token = page.get("next_page_token", "")
        if token == "":
            return True
        if not isinstance(token, str) or token in seen:
            raise Failure("Invalid or repeated clusters/list continuation token")
        seen.add(token)
        params = {**params, "page_token": token}
    raise Failure("Cluster removal unconfirmed: clusters/list exceeded its time or page limit")


def cleanup(path, env, cluster=None):
    """Terminate and purge the owned cluster, then record confirmation that it is gone."""
    receipt = path.with_name("cluster-id")
    if receipt.exists():
        original = receipt.read_text()
        if cluster is not None and cluster != original:
            raise Failure("Recorded cluster ID changed; refusing cleanup")
        cluster = original
    state = state_at(path, env, cluster)
    if state.get("cleanup_complete") is True and state.get("termination_confirmed") is True:
        return
    cid = state["cluster_id"]
    api = https.workspace_api(env["DATABRICKS_HOST"], env["DATABRICKS_TOKEN"])
    if not state.get("purge_requested"):
        def observe():
            """Check ownership and request termination once if the cluster is still active."""
            info = owned(api, env, cid)
            if info.get("state") in {"PENDING", "RUNNING", "RESTARTING", "RESIZING", "ERROR", "INTERNAL_ERROR"}:
                if not state.get("termination_requested"):
                    state["termination_requested"] = True
                    save_state(path, state)
                    api("POST", https.CLUSTERS + "/delete", cluster_id=cid)
            return info

        try:
            https.wait("Cluster termination", observe, "state", "TERMINATED",
                       {"PENDING", "RUNNING", "RESTARTING", "RESIZING", "TERMINATING", "ERROR", "INTERNAL_ERROR"}, 180)
        except https.MissingCluster as exc:
            raise Failure("Cluster missing before termination confirmation; withholding replacement") from exc
        state.update(termination_confirmed=True, purge_requested=True)
        save_state(path, state)
        if api("POST", https.CLUSTERS + "/permanent-delete", cluster_id=cid) != {}:
            raise Failure("Unexpected permanent-delete response; purge acceptance not confirmed")
        state["purge_accepted"] = True
        save_state(path, state)
        print("Cluster termination confirmed; permanent deletion accepted", flush=True)
    if state.get("termination_confirmed") is not True:
        raise Failure("No confirmed termination before purge; withholding replacement")

    deadline = time.monotonic() + 90

    def removed():
        """Check that the purged cluster is absent, using the listing when lookup is inconclusive."""
        try:
            return {"removed": False} if owned(api, env, cid)["state"] == "TERMINATED" else {}
        except https.MissingCluster:
            return {"removed": True}
        except https.InvalidClusterParameter:
            if state.get("purge_accepted") is not True:
                raise
            absent = absent_from_inventory(lambda params: api("GET", https.CLUSTERS + "/list", **params),
                                           cid, deadline)
            if absent:
                print("Cluster removal confirmed by clusters/list after GET returned HTTP 400 INVALID_PARAMETER_VALUE",
                      flush=True)
            return {"removed": absent}

    https.wait("Cluster removal", removed, "removed", True, {False}, 90)
    state["cleanup_complete"] = True
    save_state(path, state)


def run_attempt(api, path, env, workload):
    """Issue the cell's only create request, clean failures and leave successful teardown to the post step."""
    cluster = None
    spec = cluster_spec(env)
    state = dict(schema=1, cluster_id=None, **{k: env[v] for k, v in IDENTITY.items()})
    with path.open("x") as file:
        json.dump(state, file)
    (path.parent.parent / (path.parent.name + ".started")).touch(exist_ok=False)
    try:
        created = api("POST", https.CLUSTERS + "/create", **spec)
        cluster = https.identifier(created, "cluster_id")
        state.update(cluster_id=cluster)
        save_state(path, state)
        with path.with_name("cluster-id").open("x") as file:
            file.write(cluster)

        def starting():
            """Poll the owned cluster and report provider failures during startup."""
            info = owned(api, env, cluster)
            reason = confirmed_infra(info)
            if reason:
                raise Failure(f"Cluster startup: {reason}; no replacement permitted")
            return info

        ready = https.wait("Cluster startup", starting, "state", "RUNNING", {"PENDING", "RESTARTING", "RESIZING"}, 1800)
        if (type(ready.get("num_workers")) is not int or ready["num_workers"] != 0
                or ready.get("node_type_id") != spec["node_type_id"]
                or (ready.get("driver_node_type_id") or ready.get("node_type_id")) != spec["driver_node_type_id"]
                or ready.get("spark_version") != spec["spark_version"]
                or ready.get("data_security_mode") != spec["data_security_mode"]
                or ready.get("single_user_name") != spec["single_user_name"]):
            raise Failure("Allocated cluster does not match the dedicated single-node runtime or principal")
        env = dict(env, DATABRICKS_CLUSTER_ID=cluster)
        phases = ("build",) if re.search(r"(?:^|,)TEST_MODE=BUILD_ONLY(?:,|$)", env.get("EXTRA_ENVS", "")) else ("build", "test")
        for phase in phases:
            rc = workload(phase, env, cluster)
            if rc:
                # Neither a product exit code nor driver-controlled output authorizes fallback.
                if phase == "test" and rc > 0 and rc not in (124, 130, 137, 143):
                    try:
                        reason = confirmed_infra(owned(api, env, cluster))
                    except (Failure, RuntimeError) as exc:
                        raise Failure(f"Test failed (exit={rc}); provider classification unavailable: {exc}") from exc
                    if reason:
                        raise Failure(f"Test exit={rc}; provider terminated cluster: {reason}; no replacement permitted")
                raise Failure(f"{phase.capitalize()} failed (exit={rc}); not retrying")
    except BaseException as primary:
        try:
            cleanup(path, env, cluster)
        except Exception as exc:
            raise Failure(f"{primary}; cleanup: {exc}") from exc
        raise


def run_row(args, adapter):
    """Run one selected cell, or clean it up and report whether a known allocation was removed."""
    require_native_workflow()
    runtime_label(args.runtime)
    if args.mode not in ALLOWED_MODES:
        raise Failure(f"Unsupported Databricks test mode: {args.mode}")
    root = args.state_dir.absolute()
    if root.is_symlink() or root.parent.resolve() != Path(os.environ["RUNNER_TEMP"]).resolve():
        raise Failure("State directory must be a direct child of RUNNER_TEMP")
    root = root.resolve()
    run, attempt = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    if not all(re.fullmatch(r"[1-9][0-9]*", n) for n in (run, attempt)):
        raise Failure("Invalid GitHub run identity")
    node = f"gpu-ci-{run}-{attempt}"
    owner = f"{node}-{args.runtime}-{args.mode}"
    marker = root / "owner"
    receipt = root / "cleanup-complete"
    private = root / "work"
    post = args.operation == "cleanup"
    if post:
        if not marker.is_file() or marker.read_text() != owner:
            raise Failure("Cannot confirm ownership of the attempt directory")
        if receipt.is_file():
            return receipt.read_text() == "allocated"
        removed = False
    else:
        if attempt != "1" and os.environ.get("DB_RETRY_SLOT") != f"{run}:{attempt}:{args.runtime}:{args.mode}":
            raise Failure(f"No verified failed-cell retry for {args.runtime}/{args.mode} in rerun {run}/{attempt}; "
                          "no cluster requested")
        if args.candidate is None or not re.fullmatch(r"[0-9a-f]{40}", args.merge_sha or ""):
            raise Failure("Run requires a candidate checkout and merge SHA")
        if root.is_relative_to(args.candidate.resolve()) or args.candidate.resolve().is_relative_to(root):
            raise Failure("Candidate checkout and state directory must be disjoint")
        raw_targets = getattr(args, "targets_json", None)
        try:
            targets = validate_targets(json.loads(raw_targets) if raw_targets else None, args.mode)
        except (ValueError, json.JSONDecodeError) as exc:
            raise Failure(f"Invalid Databricks targets: {exc}") from exc
        spark = discover(args.candidate, args.merge_sha).get(args.runtime)
        if not spark:
            raise Failure(f"DBR {args.runtime} is not enabled at {args.merge_sha}")
        root.mkdir(mode=0o700)  # Never overwrite state left by an earlier invocation.
        marker.write_text(owner)
        private.mkdir(mode=0o700)

    allocation_started = False
    try:
        if not post:
            source = adapter.source_manifest(args.candidate.resolve(), args.merge_sha)
        for profile in PROVIDERS:
            identity = dict(DB_TYPE=profile, DB_RUNTIME=args.runtime, WORKSPACE=str(root),
                            NODE_NAME=node, CI_REPO=REPO, CI_WORKFLOW=WORKFLOW)
            if post:
                # Older runs recorded up to two attempts in each profile.
                for number in (1, 2):
                    label = f"{profile}-{number}"
                    path = root / label / "state.json"
                    started = root / (label + ".started")
                    if started.exists() or path.exists() or path.with_name("cluster-id").exists():
                        cleanup(path, dict(adapter.cleanup_env(profile), **identity, BUILD_TAG=f"{owner}-{label}",
                                           CI_CREATOR=adapter.creator_name(profile)))
                        removed = True
                continue
            label = f"{profile}-1"
            directory = root / label
            directory.mkdir(mode=0o700)
            with TemporaryDirectory(dir=private) as scratch:
                scratch = Path(scratch)
                if targets is not None:
                    env = adapter.attempt_env(profile, args.runtime, spark, args.mode, args.reduced, scratch,
                                              targets=targets)
                else:
                    env = adapter.attempt_env(profile, args.runtime, spark, args.mode, args.reduced, scratch)
                env.update(identity, CI_CREATOR=adapter.creator_name(profile), BUILD_TAG=f"{owner}-{label}",
                           IDLE_TIMEOUT="390", DB_ZONE="auto")
                print(f"DBR {args.runtime}, {args.mode}: {label}", flush=True)
                api = https.workspace_api(env["DATABRICKS_HOST"], env["DATABRICKS_TOKEN"])
                try:
                    principal = api("GET", "/api/2.0/preview/scim/v2/Me", attributes="userName")
                except https.TransientRequest as exc:
                    print(f"{profile} preflight unavailable: {exc}; no cluster requested", flush=True)
                    if profile == PROVIDERS[-1]:
                        raise Failure(f"No available profile; {profile} preflight: {exc}") from exc
                    continue
                if principal.get("userName") != env["CI_CREATOR"]:
                    raise Failure("Workspace principal does not match the configured cluster creator")
                # A newer copy can supersede this one during planning or workspace preflight.
                try:
                    active_run(os.environ["GITHUB_REF"].rsplit("/", 1)[1], os.environ["GITHUB_SHA"], run, attempt)
                except ValueError as exc:
                    raise Failure(f"Databricks allocation not authorized: {exc}") from exc
                allocation_started = True  # A lost create response is not proof of non-allocation.
                run_attempt(api, directory / "state.json", env, lambda phase, e, cid:
                            adapter.run_workload(phase, e, cid, scratch, source))
                return
        if post:
            # An empty cleanup is a successful teardown, not proof that an allocated cluster was removed.
            with receipt.open("x") as file:
                file.write("allocated" if removed else "")
            for directory in root.iterdir():
                if directory.is_dir():
                    shutil.rmtree(directory)
            return removed
    except Exception:
        if not post and not allocation_started and (output := os.environ.get("GITHUB_OUTPUT")):
            with open(output, "a", encoding="utf-8") as file:
                print("no_create_requested=true", file=file)
        raise
    finally:
        # Do not leave driver workload scratch on the worker.
        if private.is_dir():
            shutil.rmtree(private)


def main():
    """Run or clean up the selected Databricks cell using the trusted workload adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("run", "cleanup"))
    parser.add_argument("--runtime", required=True, type=runtime_label)
    parser.add_argument("--mode", required=True, choices=ALLOWED_MODES)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--merge-sha")
    parser.add_argument("--reduced", action="store_true")
    parser.add_argument("--targets-json")
    args = parser.parse_args()
    # The worker invokes this script with python -I from a trusted checkout.
    import workload

    def interrupt(signum, _frame):
        """Stop the attempt on cancellation without authorizing a replacement cluster."""
        raise Failure(f"Cancelled by signal {signum}; no replacement permitted")

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    removed = run_row(args, workload)
    if args.operation == "cleanup" and removed:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print("allocated_cleaned=true", file=output)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("Databricks CI: " + (str(error) if isinstance(error, (Failure, RuntimeError))
                                    else type(error).__name__), file=sys.stderr)
        sys.exit(1)
