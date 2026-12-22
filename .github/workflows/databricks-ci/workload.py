# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare an immutable source manifest. Run build and test only on a disposable Databricks driver."""

import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys

from console_filter import public_lines
from profiles import CLOUD, secret_names
from runtimes import SPARK_VERSION, runtime_label
from source import VALID_MODES, validate_targets


HERE = Path(__file__).resolve().parent
DB = HERE.parents[2] / "jenkins/databricks"
sys.path.insert(0, str(DB))  # Trusted checkout, also with python -I.
from https_transport_v2 import WORKSPACE_URL, command_context, run_driver, workspace_api
from workload_v2 import SUBMODULES, TEST_MODES, TEST_TYPES, UNIT_TEST_MINUTES, gitlinks, validate_source

ALLOWED_MODES = tuple(dict.fromkeys((*TEST_MODES, *VALID_MODES)))
# Run the Scala unit tests once per pre-merge run, on the runtimes where they pass (#1320).
UNIT_TEST_RUNTIMES = frozenset({"17.3"})

CLEAN_ENV = {"PATH": os.defpath, "LANG": "C", "GIT_CONFIG_NOSYSTEM": "1",
             "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1"}


def source_manifest(candidate, merge_sha):
    """Verify the checkout, submodule pins and origins before preparing the driver source manifest."""
    if not re.fullmatch("[0-9a-f]{40}", merge_sha):
        raise ValueError("Expected an exact candidate revision")
    candidate = Path(candidate).resolve()

    def read(*args):
        """Read candidate Git metadata locally without replacement objects or network access."""
        return subprocess.check_output(["git", "--no-replace-objects", "-c", "protocol.allow=never", "-C",
                                        str(candidate), *args], env=CLEAN_ENV, stderr=subprocess.DEVNULL, timeout=60)

    if (read("rev-parse", "HEAD").strip().decode() != merge_sha or
            Path(os.fsdecode(read("rev-parse", "--show-toplevel").rstrip(b"\n"))) != candidate):
        raise ValueError("Candidate checkout does not match selected revision")
    source = {"revision": merge_sha, "submodules": gitlinks(read("ls-tree", "-rz", merge_sha))}
    validate_source(source)
    for path, origin in SUBMODULES.items():
        declared = read("config", "--no-includes", "--blob", merge_sha + ":.gitmodules", "--get",
                        f"submodule.{path}.url").decode().strip()
        if declared.removesuffix(".git") != origin.removesuffix(".git"):
            raise ValueError("Unexpected submodule origin")
    return source


def profile_config(profile):
    """Load a supported provider profile and validate its protected workspace URL."""
    if profile not in CLOUD:
        raise ValueError("Unknown Databricks CI provider")
    config = json.loads(os.environ["DATABRICKS_PROFILES_JSON"])[profile]
    if not WORKSPACE_URL.fullmatch(config["host"]):
        raise ValueError("Invalid protected workspace URL")
    return config


def cleanup_env(profile):
    """Build the cleanup environment with only the selected provider's workspace and token."""
    host = profile_config(profile)["host"].rstrip("/")
    token = os.environ.get(profile)
    if not token:
        raise RuntimeError(f"No token supplied for Databricks profile {profile}; "
                           f"check {secret_names()[profile]} in the databricks-ci environment")
    return {**CLEAN_ENV, "DATABRICKS_HOST": host, "DATABRICKS_TOKEN": token}


def creator_name(profile):
    """Return the configured CI service principal used to verify cluster ownership."""
    creator = profile_config(profile).get("creator_user_name")
    if not isinstance(creator, str) or not creator or creator.strip() != creator:
        raise ValueError("Configure the exclusive CI service principal for the Databricks profile")
    return creator


def attempt_env(profile, runtime, spark, part, reduced, directory, targets=None):
    """Build the provider environment for the selected runtime and test part."""
    creator_name(profile)
    runtime_label(runtime)
    test_type = os.environ.get("TEST_TYPE")
    if test_type not in TEST_TYPES:
        raise ValueError("Missing or unsupported Databricks TEST_TYPE")
    if (not re.fullmatch(SPARK_VERSION, spark) or part not in ALLOWED_MODES
            or type(reduced) is not bool):
        raise ValueError("Invalid Databricks test selection")
    validated_targets = validate_targets(targets, part)
    cfg = profile_config(profile)
    for key in ("driver", "worker"):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", cfg[key]):
            raise ValueError("Invalid configured node type")
    env = {**cleanup_env(profile),
           "DATABRICKS_CLOUD": CLOUD[profile], "DATABRICKS_DRIVER": cfg["driver"],
           "DATABRICKS_WORKER": cfg["worker"], "NUM_WORKERS": "0",
           "DATABRICKS_RUNTIME": runtime + ".x-gpu-ml-scala2.13", "BASE_SPARK_VERSION": spark, "TEST_TYPE": test_type,
           "EXTRA_ENVS": f"TEST_MODE={part},REDUCED_IT={str(reduced).lower()}"}
    if validated_targets is not None:
        env["DB_TARGETS_JSON"] = json.dumps(validated_targets, separators=(",", ":"))
    return env


def report_console(snapshot, phase, rc):
    """Print bounded, locally filtered driver output with workflow command processing disabled."""
    hidden = [os.environ[p] for p in CLOUD if os.environ.get(p)]
    for channel in ("stdout", "stderr", "diagnostics"):
        if not rc and channel == "diagnostics":
            continue
        # The remote formatter is not a security boundary. Filter again locally before publishing.
        lines = public_lines([s.encode() for s in snapshot[channel]], hidden)
        lines = lines[-(80 if rc and channel != "diagnostics" else 1000):]
        if not lines:
            continue
        marker = secrets.token_hex(24)
        grouped = channel != "diagnostics"
        if grouped:
            print(f"::group::Databricks {phase} {channel}", flush=True)
        print(f"::stop-commands::{marker}", flush=True)
        try:
            for line in lines:
                print(f"driver {channel} | {line}", flush=True)
        finally:
            print(f"::{marker}::", flush=True)
            if grouped:
                print("::endgroup::", flush=True)


def driver_payload(plan, files):
    """Build the remote Python program from the trusted runner, phase plan and helper files."""
    return ((DB / "workload_v2.py").read_text() +
            f"\nprint(json.dumps(run_phase({plan!r}, {files!r}, Path.cwd())))\n")


def run_workload(phase, env, cluster_id, directory, source):
    """Send trusted plumbing, not controller credentials. The driver loads the candidate launchers."""
    validate_source(source)
    if cluster_id != env["DATABRICKS_CLUSTER_ID"] or phase not in ("build", "test"):
        raise ValueError("Unexpected workload cluster or phase")
    options = re.fullmatch(r"TEST_MODE=(CI_PART[12]|DELTA_LAKE_ONLY|TARGETED|BUILD_ONLY),REDUCED_IT=(true|false)",
                           env["EXTRA_ENVS"])
    spark = env["BASE_SPARK_VERSION"]
    if not options or not re.fullmatch(SPARK_VERSION, spark):
        raise ValueError("Invalid remote workload selection")
    runtime = env["DATABRICKS_RUNTIME"].removesuffix(".x-gpu-ml-scala2.13")
    runtime_label(runtime)
    mode = options[1]
    if mode == "BUILD_ONLY" and phase != "build":
        raise ValueError("BUILD_ONLY only supports the build phase")
    raw_targets = env.get("DB_TARGETS_JSON")
    targets = validate_targets(json.loads(raw_targets) if raw_targets else None, mode)
    plan = dict(source=source, runtime=runtime, spark=spark, mode=mode, phase=phase,
                reduced=options[2] == "true")
    if targets is not None:
        plan["targets"] = targets
    unit_tests = phase == "build" and mode == "CI_PART1" and runtime in UNIT_TEST_RUNTIMES
    if unit_tests:
        plan["unit_tests"] = True
    if phase == "test":
        plan["test_type"] = env["TEST_TYPE"]
    files = {"capture.py": (HERE / "capture_console.py").read_text()}
    payload = driver_payload(plan, files)
    call = workspace_api(env["DATABRICKS_HOST"], env["DATABRICKS_TOKEN"])
    outcome = None
    try:
        with command_context(call, cluster_id) as query:
            report, snapshot = run_driver(query, payload, hashlib.sha256(payload.encode()).hexdigest(),
                                          (HERE / "console_filter.py").read_text(),
                                          deadline_seconds=((95 + (UNIT_TEST_MINUTES if unit_tests else 0))
                                                            if phase == "build" else 275) * 60, label=phase)
            outcome = finish_phase(plan, report, snapshot)
    except RuntimeError as exc:
        if outcome is not None:
            raise RuntimeError(f"Databricks {phase} exit={outcome}; context cleanup unconfirmed: {exc}") from exc
        raise
    return outcome


def finish_phase(plan, report, snapshot):
    """Report the driver exit status and require test readiness and passing JUnit evidence."""
    phase, mode = plan["phase"], plan["mode"]
    rc = report.get("exit")
    if type(rc) is not int or not 0 <= rc <= 255 or report.get("ok") is not (rc == 0):
        raise RuntimeError("Missing or inconsistent driver phase exit")
    try:
        report_console(snapshot, phase, rc)
    except (OSError, UnicodeError, ValueError):
        print("Driver console unavailable; preserving phase result", flush=True)
    stage = report.get("stage")
    if rc:
        reason = stage if stage in ("runtime", "checkout", "build", "test-inputs", "test", "junit", "readiness") else "driver"
        detail = report.get("detail")
        safe = isinstance(detail, str) and re.fullmatch(
            r"timeout|subprocess|invalid evidence|pytest report had no executed cases|errno [0-9]{1,3}", detail)
        suffix = f", {detail}" if safe else ""
        print(f"Databricks {phase}: {reason} failed (exit={rc}{suffix})", flush=True)
    if phase == "test":
        if mode == "BUILD_ONLY":
            raise RuntimeError("BUILD_ONLY does not support a test phase")
        counts = report.get("junit")
        if not isinstance(counts, list) or len(counts) != 3 or any(type(x) is not int or not 0 <= x <= 10**8 for x in counts):
            return rc or 1
        total, skipped, failed = counts
        print(f"Databricks pytest JUnit: {total} cases, {skipped} skipped, {failed} failed", flush=True)
        expected = ["databricks", "upstream"] if mode == "CI_PART1" else ["databricks"]
        targeted_skipped_ok = (
            bool(plan.get("reduced"))
            and bool(plan.get("targets"))
            and mode in ("TARGETED", "DELTA_LAKE_ONLY")
            and report.get("targeted_skipped_ok") is True
            and total > 0
        )
        if (total <= skipped and not targeted_skipped_ok) or failed or report.get("ready") != expected:
            return rc or 1
    if plan.get("unit_tests"):
        counts = report.get("unit_junit")
        if not isinstance(counts, list) or len(counts) != 3 or any(type(x) is not int or not 0 <= x <= 10**8 for x in counts):
            return rc or 1
        total, skipped, failed = counts
        print(f"Databricks Scala unit test JUnit: {total} cases, {skipped} skipped, {failed} failed", flush=True)
        if total <= skipped or failed:
            return rc or 1
    return rc if rc or stage == "complete" else 1
