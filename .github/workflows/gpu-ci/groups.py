# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate selected shim assignments before reserving any GPU runners."""

import argparse
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


def gpu_matrix(root, suites, base=None, merge=None):
    """Validate the configured shim groups and return the Actions matrix, narrowed to affected tests when possible."""
    catalog = json.loads((root / ".github/gpu-ci-suites.json").read_text())
    archives = json.loads((root / ".github/actions/spark-archive-cache/releases.json").read_text())
    groups = []
    seen_groups = set()
    seen_shims = set()
    it_shards = {}
    profiles = {}
    for scala, pom in (("2.12", "pom.xml"), ("2.13", "scala2.13/pom.xml")):
        profiles[scala] = {node.text for node in ET.parse(root / pom).findall(
            "./{*}profiles/{*}profile/{*}id")}

    for kind in suites:
        if kind not in ("unit", "integration") or not catalog["suites"][kind]["groups"]:
            raise ValueError(f"Unknown or empty GPU suite: {kind}")
        groups.extend(dict(row, kind=kind) for row in catalog["suites"][kind]["groups"])
    for row in groups:
        name, scala = row["group"], row["scala"]
        if row.setdefault("arch", "amd64") not in ("amd64", "arm64"):
            raise ValueError(f"{name}: unsupported GPU architecture {row['arch']}")
        if not re.fullmatch(r"[a-z0-9-]+", name) or name in seen_groups:
            raise ValueError(f"Invalid or duplicate GPU group: {name}")
        if scala not in profiles:
            raise ValueError(f"{name}: unsupported Scala version {scala}")
        seen_groups.add(name)
        if row["kind"] == "integration":
            shim, shard = row["shim"], row["shard"]
            if shim != archives[scala]["version"].replace(".", "") or f"release{shim}" not in profiles[scala]:
                raise ValueError(f"{name}: Spark archive does not match the configured shim {shim}")
            shards = it_shards.setdefault((scala, shim), [])
            if type(shard) is not int or shard not in (1, 2) or shard in shards:
                raise ValueError(f"{name}: invalid or duplicate integration shard")
            shards.append(shard)
            continue
        if not row["shims"]:
            raise ValueError(f"{name}: empty unit shim list")
        for entry in row["shims"]:
            shim, mode = entry["shim"], entry["unit-group"]
            if (not re.fullmatch(r"[0-9]+", shim) or f"release{shim}" not in profiles[scala]
                    or (scala, shim) in seen_shims):
                raise ValueError(f"{name}: unknown or duplicate Scala {scala} shim {shim}")
            modes = ("ut1", "ut2") if scala == "2.12" else ("scala213",)
            if mode not in modes:
                raise ValueError(f"{name}: invalid unit mode {mode} for Scala {scala}")
            seen_shims.add((scala, shim))
    if any(set(shards) != {1, 2} for shards in it_shards.values()):
        raise ValueError("Each integration-test shim requires both case partitions")
    if base and merge:
        try:
            from select_impact import select_impact

            plan = select_impact(root, base, merge, runtime="standalone")
            unit_shims = None
            if "unit_shims" in plan and plan["unit_shims"] is not None:
                unit_shims = {(s, v) for s, v in plan["unit_shims"]}
            it_scalas = None
            if "integration_scalas" in plan and plan["integration_scalas"] is not None:
                it_scalas = set(plan["integration_scalas"])
            selected = []
            for row in groups:
                kind = row["kind"]
                targets = plan.get(kind)
                if kind == "unit":
                    if targets == []:
                        continue
                    if unit_shims is not None:
                        shims = [entry for entry in row["shims"] if (row["scala"], entry["shim"]) in unit_shims]
                        if not shims:
                            continue
                        row = dict(row, shims=shims)
                    selected.append(row if targets is None else dict(row, targets=targets))
                    continue
                if it_scalas is not None and row["scala"] not in it_scalas:
                    continue
                if targets is None:
                    selected.append(row)
                    continue
                if row["shard"] not in targets:
                    continue
                shard_targets = targets[row["shard"]]
                if shard_targets is None:
                    selected.append(row)
                elif shard_targets:
                    selected.append(dict(row, targets=shard_targets))
            groups = selected
        except Exception as exc:
            print(f"::warning::Standalone impact selection failed; running full default GPU suites: {exc}",
                  file=sys.stderr)
    return {"include": groups}


if __name__ == "__main__":
    # Under python -I, load sibling impact helpers only from this workflow's checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", type=json.loads)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--base")
    parser.add_argument("--merge")
    args = parser.parse_args()
    if bool(args.base) != bool(args.merge):
        parser.error("--base and --merge must be supplied together")
    print(json.dumps(gpu_matrix(args.repo, args.suites, args.base, args.merge), separators=(",", ":")))
