# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sweep one configured CI workspace after its exact owning GitHub run attempt has finished."""

import argparse
import os
from pathlib import Path
import re
import sys
import time

# The workflow uses python -I and checks out this directory from trusted main.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from attempts import (Failure, LEGACY_MANAGER, LEGACY_WORKFLOW, MANAGER, PROVIDERS, REPO, WORKFLOW,
                      absent_from_inventory, managed_tags)
from runtimes import RUNTIME
from workload import creator_name, profile_config


PROVIDER_RE = "|".join(re.escape(p) for p in PROVIDERS)
# A previously supported DBR or future test mode can still own a managed cluster.
OWNER = re.compile(
    rf"(?:gha|gpu-ci)-([1-9][0-9]{{0,19}})-([1-9][0-9]{{0,3}})-({RUNTIME})-"
    rf"[A-Z][A-Z0-9_]{{1,63}}-({PROVIDER_RE})-[12]"
)
TERMINAL = {"success", "failure", "cancelled", "timed_out", "skipped", "neutral", "action_required",
            "stale", "startup_failure"}


def owner_workflow(tag):
    """Distinguish original main-controller names from native GPU job names."""
    return LEGACY_WORKFLOW if tag.startswith("gha-") else WORKFLOW


class SweepError(Exception):
    pass


class InvalidClusterLookup(SweepError):
    """A rejected GET is not itself proof that a cluster is gone."""


def ownership(info, profile, creator, *, listing=False):
    """Identify the run attempt that owns a cluster, or return None for an unrelated cluster."""
    if not isinstance(info, dict):
        raise SweepError("Invalid cluster record")
    actual_creator = info.get("creator_user_name")
    if isinstance(actual_creator, str) and actual_creator and actual_creator != creator:
        return None
    tags = info.get("custom_tags")
    if tags is None:
        tags = {}
    if not isinstance(tags, dict):
        raise SweepError("Invalid cluster tags")
    if tags.get("CI_MANAGED_BY") not in (LEGACY_MANAGER, MANAGER):
        name = info.get("cluster_name")
        if isinstance(name, str) and OWNER.fullmatch(name):
            raise SweepError("CI-named cluster is missing its management tag")
        return None
    tag = tags.get("CI_BUILD_TAG")
    match = OWNER.fullmatch(tag) if isinstance(tag, str) else None
    if (not match or info.get("cluster_name") != tag
            or any(tags.get(k) != v for k, v in managed_tags(match[4], tag, owner_workflow(tag)).items())):
        raise SweepError("Incomplete or inconsistent managed-cluster identity")
    if match[4] != profile:  # Two configured profiles can point at the same workspace.
        return None
    if actual_creator != creator and not listing:
        raise SweepError("Managed cluster has no verified creator")
    return tag, int(match[1]), int(match[2])


def terminal_attempt(github, workflow, run_id, attempt):
    """Verify the owning workflow attempt and report whether it has finished."""
    run = github(f"actions/runs/{run_id}/attempts/{attempt}")
    if (not isinstance(run, dict) or any(not isinstance(run.get(k), dict) or run[k].get("full_name") != REPO
                                         for k in ("repository", "head_repository"))
            or any(type(run.get(k)) is not int or run[k] != v for k, v in
                   (("id", run_id), ("run_attempt", attempt)))):
        raise SweepError("GitHub run attempt identity does not match the cluster owner")
    # Older clusters belong to the main controller; new ones belong to the copy bot's GPU run.
    if run.get("path") != workflow["path"]:
        raise SweepError("Cluster name does not match its GitHub workflow")
    if run["path"] == WORKFLOW and run.get("event") == "push":
        if (not isinstance(run.get("head_branch"), str) or not re.fullmatch(r"pull-request/[1-9][0-9]*", run["head_branch"])
                or not isinstance(run.get("actor"), dict) or run["actor"].get("login") != "copy-pr-bot[bot]"):
            raise SweepError("GitHub GPU run is not a copy-bot push")
    elif (run["path"], run.get("head_branch"), run.get("event")) != (LEGACY_WORKFLOW, "main", "workflow_run"):
        raise SweepError("Unrecognized cluster-owning workflow or ref")
    if type(run.get("workflow_id")) is not int or run["workflow_id"] != workflow["id"]:
        raise SweepError("GitHub run attempt identity does not match the cluster owner")
    if run.get("status") == "completed" and run.get("conclusion") in TERMINAL:
        return True
    if run.get("status") in {"queued", "in_progress", "requested", "waiting", "pending"} and (
            "conclusion" in run and run["conclusion"] is None):
        return False
    raise SweepError("GitHub run attempt has indeterminate status")


def candidates(db, profile, creator):
    """Collect matching clusters across all inventory pages before deleting any, isolating per-cluster errors."""
    # Finish pagination before deleting; mutation can change the contents of later pages.
    result, tainted, tokens, errors = {}, set(), set(), 0
    params = {"page_size": 100}
    for _ in range(100):
        page = db("GET", "list", params)
        entries = page.get("clusters", [])
        if not isinstance(entries, list):
            raise SweepError("Invalid clusters/list response")
        for info in entries:
            cid = info.get("cluster_id") if isinstance(info, dict) else None
            label = cid if isinstance(cid, str) and cid else "<unknown>"
            try:
                owner = ownership(info, profile, creator, listing=True)
                if not owner:
                    continue
                if not isinstance(cid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", cid):
                    raise SweepError("Invalid managed cluster ID")
                if cid in tainted:
                    continue
                if info.get("creator_user_name") != creator:
                    detail = db("GET", "get", {"cluster_id": cid})
                    if detail is None:
                        continue
                    if detail.get("cluster_id") != cid:
                        raise SweepError("Unexpected cluster ID from workspace")
                    actual = detail.get("creator_user_name")
                    if isinstance(actual, str) and actual and actual != creator:
                        continue
                    if ownership(detail, profile, creator) != owner:
                        raise SweepError("Cannot confirm inventory ownership")
                if result.setdefault(cid, owner) != owner:
                    result.pop(cid, None)
                    tainted.add(cid)
                    raise SweepError("Inconsistent managed cluster in workspace listing")
            except SweepError as exc:
                errors += 1
                print(f"::warning::{profile}: cluster {label}: {exc}", file=sys.stderr)
        token = page.get("next_page_token")
        if token is None or token == "":
            return result, errors
        if not isinstance(token, str) or token in tokens:
            raise SweepError("Invalid or repeated clusters/list page token")
        tokens.add(token)
        params = {"page_size": 100, "page_token": token}
    raise SweepError("Cluster listing exceeded the page budget")


def remove(db, profile, creator, cid, owner):
    """Terminate and purge one verified orphan and report whether this sweep removed it."""
    data = {"cluster_id": cid}
    deadline = time.monotonic() + 180
    terminating = purging = False
    while time.monotonic() < deadline:
        try:
            info = db("GET", "get", data)
        except InvalidClusterLookup:
            if not purging:
                raise
            try:
                if absent_from_inventory(lambda params: db("GET", "list", params), cid, deadline):
                    return True
            except Failure as exc:
                raise SweepError(str(exc)) from exc
            time.sleep(max(0, min(10, deadline - time.monotonic())))
            continue
        if info is None:  # Already absent; e.g. inline cleanup completed since the list.
            return purging
        if info.get("cluster_id") != cid or ownership(info, profile, creator) != owner:
            raise SweepError("Workspace ownership changed; skipping deletion")
        state = info.get("state")
        if time.monotonic() >= deadline:
            break
        if state == "TERMINATED":
            if not purging:
                receipt = db("POST", "permanent-delete", data)
                if receipt is None:
                    return False
                if receipt != {}:
                    raise SweepError("Workspace did not confirm the permanent-delete request")
                purging = True
        elif purging or state not in {
            "PENDING", "RUNNING", "RESTARTING", "RESIZING", "TERMINATING", "ERROR", "INTERNAL_ERROR"
        }:
            raise SweepError("Unexpected cluster state; withholding further deletion")
        elif not terminating and state != "TERMINATING":
            if db("POST", "delete", data) is None:
                return False
            terminating = True
        time.sleep(max(0, min(10, deadline - time.monotonic())))
    raise SweepError("Removal was not confirmed within the deadline")


def sweep(db, github, profile, creator):
    """Remove clusters owned by finished attempts and return the matched and removed counts."""
    matches, errors = candidates(db, profile, creator)
    if not matches and not errors:
        return 0, 0
    workflows = {}
    deleted = 0
    for cid, owner in matches.items():
        tag, run, attempt = owner
        try:
            path = owner_workflow(tag)
            if path not in workflows:
                wf = github("actions/workflows/" + path.rsplit("/", 1)[1])
                if (not isinstance(wf, dict) or wf.get("path") != path
                        or type(wf.get("id")) is not int or wf["id"] <= 0):
                    raise SweepError("Cannot verify the cluster-owning workflow")
                workflows[path] = wf
            if terminal_attempt(github, workflows[path], run, attempt):
                deleted += int(remove(db, profile, creator, cid, owner))
        except SweepError as exc:
            errors += 1
            print(f"::warning::{profile}: cluster {cid}: {exc}", file=sys.stderr)
    if errors:
        raise SweepError(f"{errors} managed cluster(s) could not be verified or cleaned; retry on next sweep")
    return len(matches), deleted


def transport(base, token):
    """Create an authenticated JSON API client for one cleanup service."""
    import requests

    def call(method, endpoint, data=None):
        """Send a bounded request without redirects and distinguish missing clusters from rejected lookups."""
        try:
            response = requests.request(method, base + endpoint, headers={"Authorization": "Bearer " + token},
                                        **({"params": data} if method == "GET" else {"json": data}),
                                        timeout=(10, 30), allow_redirects=False)
            if endpoint in {"get", "delete", "permanent-delete"} and response.status_code in (400, 404):
                try:
                    detail = response.json()
                except ValueError:
                    detail = None
                error = detail.get("error_code") if isinstance(detail, dict) else None
                # A route or proxy 404 is not proof that this cluster no longer exists.
                if error == "RESOURCE_DOES_NOT_EXIST":
                    return None
                if (response.status_code, method, endpoint, error) == (400, "GET", "get", "INVALID_PARAMETER_VALUE"):
                    raise InvalidClusterLookup("Cleanup cluster GET: HTTP 400 INVALID_PARAMETER_VALUE")
            if endpoint in {"Me", "list", "permanent-delete"} and response.status_code != 200:
                raise SweepError(f"Cleanup API {method} {endpoint}: HTTP {response.status_code}")
            if not 200 <= response.status_code < 300:
                raise SweepError(f"Cleanup API {method} {endpoint}: HTTP {response.status_code}")
            result = response.json() if response.content or method == "GET" else {}
            if not isinstance(result, dict):
                raise SweepError(f"Cleanup API {method}: invalid response")
            return result
        except (requests.RequestException, ValueError) as exc:
            raise SweepError(f"Cleanup API {method}: {type(exc).__name__}") from exc
    return call


def main():
    """Sweep the selected workspace profile and report how many managed clusters were removed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROVIDERS, required=True)
    profile = parser.parse_args().profile
    creator = creator_name(profile)
    host = profile_config(profile)["host"].rstrip("/")
    token = os.environ["DATABRICKS_TOKEN"]
    scim = transport(host + "/api/2.0/preview/scim/v2/", token)
    if scim("GET", "Me", {"attributes": "userName"}).get("userName") != creator:
        raise SweepError(f"{profile}: workspace principal does not match the configured cluster creator")
    db = transport(host + "/api/2.1/clusters/", token)
    gh = transport(f"https://api.github.com/repos/{REPO}/", os.environ["GH_TOKEN"])
    matched, removed = sweep(db, lambda path: gh("GET", path), profile, creator)
    print(f"{profile}: {matched} managed cluster(s) listed, {removed} removed")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit("Databricks cleanup: " + (str(error) if isinstance(error, SweepError) else type(error).__name__))
