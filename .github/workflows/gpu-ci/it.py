# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select pytest files and retain evidence from each standalone test invocation."""

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET


TEST_ROOT = Path("integration_tests/src/main/python")
TARGET_RE = re.compile(r"(?:[a-z0-9_]+/)*[a-z0-9_]+_test\.py(?:::test_[a-zA-Z0-9_]+)?")


@lru_cache(maxsize=1)
def shard_overrides(root):
    """Load the validated filename-to-shard assignments from the GPU suite catalog."""
    catalog = json.loads((root / ".github/gpu-ci-suites.json").read_text())
    overrides = catalog["suites"]["integration"]["shard_overrides"]
    if not isinstance(overrides, dict) or any(type(s) is not int or s not in (1, 2) for s in overrides.values()):
        raise ValueError("Integration shard overrides must map filenames to shard 1 or 2")
    return overrides


def shard_for(filename, root=Path(".")):
    """Choose the configured shard for a file, or split by a stable filename hash."""
    return shard_overrides(root).get(filename, 1 + hashlib.sha256(filename.encode()).digest()[0] % 2)


def targets(shard):
    """Return this shard's validated pytest targets (files or node IDs), or [] for a full-shard run."""
    if "TARGETS_JSON" not in os.environ:
        return []
    nodes = json.loads(os.environ["TARGETS_JSON"])
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("A targeted run requires a nonempty list of pytest targets")
    for node in nodes:
        if not isinstance(node, str) or not TARGET_RE.fullmatch(node):
            raise ValueError("Invalid targeted pytest target")
        filename = node.split("::", 1)[0]
        if not (TEST_ROOT / filename).is_file() or shard_for(filename) != shard:
            raise ValueError(f"Unknown or wrong-shard target: {node}")
    if len(set(nodes)) != len(nodes):
        raise ValueError("Duplicate pytest target")
    return nodes


def _junit_target_keys(test, required_files):
    """Map a JUnit testcase element to the file target and optional top-level node ID it satisfies."""
    classname = (test.get("classname") or "").strip()
    parts = [p for p in classname.split(".") if p]
    if not parts:
        return set()
    if len(parts) >= 4 and parts[:4] == ["integration_tests", "src", "main", "python"]:
        parts = parts[4:]
    elif len(parts) >= 3 and parts[:3] == ["src", "main", "python"]:
        parts = parts[3:]
    if not parts:
        return set()

    rel_file = None
    is_class_method = False
    for end in range(len(parts), 0, -1):
        candidate = "/".join(parts[:end]) + ".py"
        if candidate in required_files or (TEST_ROOT / candidate).is_file():
            rel_file = candidate
            is_class_method = end < len(parts)
            break
    if rel_file is None:
        for idx in range(len(parts) - 1, -1, -1):
            if parts[idx].endswith("_test") or parts[idx].startswith("test_"):
                rel_file = "/".join(parts[:idx + 1]) + ".py"
                is_class_method = idx + 1 < len(parts)
                break
    if rel_file is None:
        rel_file = f"{parts[-1]}.py"

    keys = {rel_file}
    name = (test.get("name") or "").split("[", 1)[0]
    if name and not is_class_method:
        keys.add(f"{rel_file}::{name}")
    return keys


def select_files(shard):
    """Format the targeted files/node IDs or the full shard's test files for the pytest launcher."""
    nodes = targets(shard)
    if nodes:
        return " ".join(nodes)
    files = {p.relative_to(TEST_ROOT).as_posix() for p in TEST_ROOT.rglob("*.py")
             if p.is_file() and (p.name.startswith("test_") or p.name.endswith("_test.py"))}
    selected = sorted(f for f in files if shard_for(f) == shard)
    if not selected or any(any(c.isspace() for c in item) for item in selected):
        raise ValueError("Empty partition or a filename unsupported by the pytest launcher")
    return " ".join(selected)


def collect(target, output, phase, before):
    """Copy this phase's new JUnit reports and verify case execution; return 42 when skipped targets need a full shard."""
    previous = set(before.read_text(encoding="utf-8").splitlines())
    reports = sorted(p for p in target.glob("run_dir-*/TEST-pytest-*.xml") if str(p) not in previous)
    if not reports:
        raise ValueError(f"{phase}: pytest produced no JUnit report")
    failed = False
    required = set(targets(int(os.environ["IT_SHARD"]))) if "TARGETS_JSON" in os.environ else set()
    required_files = {item.split("::", 1)[0] for item in required}
    executed, skipped = set(), set()
    for i, path in enumerate(reports, start=1):
        dest = output / f"{phase}-{i}.xml"
        shutil.copyfile(path, dest)
        tests = list(ET.parse(dest).getroot().iter("testcase"))
        ran = sum(t.find("skipped") is None for t in tests)
        if required:
            for test in tests:
                has_problem = test.find("error") is not None or test.find("failure") is not None
                is_skipped = test.find("skipped") is not None
                if has_problem:
                    continue
                seen = skipped if is_skipped else executed
                seen.update(_junit_target_keys(test, required_files))
        print(f"{dest.name}: {ran}/{len(tests)} cases executed", flush=True)
        failed |= not tests or (not required and not ran)
        failed |= any(t.find("error") is not None or t.find("failure") is not None for t in tests)
    if failed:
        raise ValueError(f"{phase}: failed or no executed pytest cases")
    missing = required - executed - skipped
    if missing:
        raise ValueError(f"{phase}: missing targets: {', '.join(sorted(missing))}")
    skipped_only = (required & skipped) - executed
    if skipped_only:
        executed_files = {item.split("::", 1)[0] for item in (required & executed)}
        unexecuted_files = required_files - executed_files
        fallback_targets = {item for item in skipped_only if item.split("::", 1)[0] in unexecuted_files}
        skipped_targets = ", ".join(sorted(skipped_only))
        if not fallback_targets:
            print(f"{phase}: collected but skipped (other targeted cases executed in every selected file): "
                  f"{skipped_targets}; skipping full-shard fallback", flush=True)
            return 0
        if os.environ.get("REDUCED_IT", "false").lower() == "true":
            print(f"{phase}: collected but skipped under REDUCED_IT=true: {skipped_targets}; "
                  "skipping full-shard fallback", flush=True)
            return 0
        unexecuted_targets = ", ".join(sorted(fallback_targets))
        print(f"{phase}: collected but skipped with zero executed targets in file(s) "
              f"({', '.join(sorted(unexecuted_files))}): {unexecuted_targets}; running full shard", flush=True)
        return 42  # Request full coverage, only after a successful launcher and complete JUnit evidence.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    files = commands.add_parser("files")
    files.add_argument("shard", type=int, choices=(1, 2))
    evidence = commands.add_parser("reports")
    evidence.add_argument("target", type=Path)
    evidence.add_argument("output", type=Path)
    evidence.add_argument("phase")
    evidence.add_argument("before", type=Path)
    args = parser.parse_args()
    if args.command == "files":
        print(select_files(args.shard))
    else:
        raise SystemExit(collect(args.target, args.output, args.phase, args.before))
