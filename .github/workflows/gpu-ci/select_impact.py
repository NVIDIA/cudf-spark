# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select tests for one runtime from the complete base-to-merge diff.

Examples (runtime, changed files -> plan):
  standalone, pom.xml and a test file -> full UT and IT
  standalone, check-reports.py and one isolated pytest case -> full UT and targeted IT
  standalone, jenkins/databricks/test.sh only -> no standalone jobs; Databricks runs
See ut_impact.py and it_impact.py for inputs that select individual suites or cases.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from impact_common import (
    IDENT_RE,
    SCALA_VERSION_RE,
    matches_ignore,
    valid_rel_pattern,
    validate_it_special_phases,
    validate_ut_rules,
)
from it_impact import affected_cases
import ut_impact
from ut_impact import affected_suites

affected_ut_shims = getattr(ut_impact, "affected_ut_shims", None)
affected_product_shims = getattr(ut_impact, "affected_product_shims", None)


RULES_PATH = ".github/workflows/gpu-ci/impact-rules.json"
DB_RULES_PATH = ".github/workflows/databricks-ci/paths.json"
SUITES_PATH = ".github/gpu-ci-suites.json"
REQUIRED_RULE_KEYS = frozenset({"file_owners", "scala_suite_bases", "pytest_decorators", "ignore_paths"})
OPTIONAL_RULE_KEYS = frozenset({
    "path_owners",
    "module_routes",
    "ut_rules",
    "it_special_phases",
})
BUILTIN_PATH_OWNERS = frozenset({"unit", "integration", "databricks_only", "databricks_shim", "product_shim"})
RAW_EDIT = re.compile(
    r":(?:(?P<m_mode>100644|100755) (?P=m_mode) [0-9a-f]+ [0-9a-f]+ M"
    r"|000000 (?P<a_mode>100644|100755) 0+ [0-9a-f]+ A"
    r"|(?P<d_mode>100644|100755) 000000 [0-9a-f]+ 0+ D)"
)


def base_json(root, base, path):
    """Read selection policy from the target commit, not the proposed branch."""
    raw = subprocess.check_output(["git", "--no-replace-objects", "show", f"{base}:{path}"], cwd=root,
                                  stderr=subprocess.DEVNULL)
    return json.loads(raw)


def path_glob_regex(pattern):
    """Compile a path glob where '*' stays within one segment and '**' spans zero or more directories."""
    if not valid_rel_pattern(pattern):
        raise ValueError(f"Invalid path glob pattern: {pattern!r}")
    segments = pattern.split("/")
    regex_parts = []
    for idx, seg in enumerate(segments):
        is_last = idx == len(segments) - 1
        if seg == "**":
            regex_parts.append(".+" if is_last else "(?:.+/)?")
        else:
            piece = "[^/]*".join(re.escape(part) for part in seg.split("*"))
            regex_parts.append(piece if is_last else piece + "/")
    return re.compile("^" + "".join(regex_parts) + "$")


def match_path_owner(path, compiled_owners):
    """Return the unique path_owners category for a path, failing on conflicting matches."""
    matched = {owner for regex, owner in compiled_owners if regex.fullmatch(path)}
    if len(matched) > 1:
        raise ValueError(f"Conflicting path_owners for {path}: {sorted(matched)}")
    return next(iter(matched), None)


def _validate_scalas_list(scalas, label):
    """Ensure a route scalas list is a non-empty list of valid Scala binary versions."""
    if (not isinstance(scalas, list) or not scalas
            or not all(isinstance(s, str) and SCALA_VERSION_RE.fullmatch(s) for s in scalas)):
        raise ValueError(f"{label} must be a nonempty list of Scala versions")


def _validate_module_routes(routes):
    """Validate declarative module_routes entries mapping route names to unit/integration policies."""
    if not isinstance(routes, dict):
        raise ValueError("module_routes must be an object")
    for name, cfg in routes.items():
        if not isinstance(name, str) or not IDENT_RE.fullmatch(name) or name in BUILTIN_PATH_OWNERS:
            raise ValueError(f"Invalid module_routes name: {name!r}")
        if not isinstance(cfg, dict) or set(cfg) != {"unit", "integration"}:
            raise ValueError(f"module_routes.{name} must define unit and integration")
        unit_cfg = cfg["unit"]
        if unit_cfg not in ("full", "skip"):
            if not isinstance(unit_cfg, dict) or set(unit_cfg) != {"scalas"}:
                raise ValueError(f"module_routes.{name}.unit must be 'full', 'skip', or {{'scalas': [...]}}")
            _validate_scalas_list(unit_cfg["scalas"], f"module_routes.{name}.unit.scalas")
        it_cfg = cfg["integration"]
        if it_cfg in ("full", "skip"):
            continue
        if not isinstance(it_cfg, dict) or not it_cfg or not it_cfg.keys() <= {"shard", "scalas"}:
            raise ValueError(f"Invalid module_routes.{name}.integration specification")
        if "shard" in it_cfg:
            shard = it_cfg["shard"]
            if type(shard) is not int or shard not in (1, 2):
                raise ValueError(f"module_routes.{name}.integration.shard must be 1 or 2")
        if "scalas" in it_cfg:
            _validate_scalas_list(it_cfg["scalas"], f"module_routes.{name}.integration.scalas")
    return routes


def load_rules(root, base):
    """Validate the configuration that permits narrowing a standalone run."""
    # A PR cannot opt itself into narrower testing by changing its own rules.
    rules = base_json(root, base, RULES_PATH)
    if (not isinstance(rules, dict) or not REQUIRED_RULE_KEYS.issubset(rules)
            or not rules.keys() <= (REQUIRED_RULE_KEYS | OPTIONAL_RULE_KEYS)):
        raise ValueError("Incomplete GPU impact rules")
    if not isinstance(rules["ignore_paths"], list) or not all(isinstance(p, str) and p for p in rules["ignore_paths"]):
        raise ValueError("Invalid GPU ignore paths")
    owners = rules["file_owners"]
    if not isinstance(owners, dict) or any(not isinstance(k, str) or not k or v not in ("unit", "integration", "full")
                                           for k, v in owners.items()):
        raise ValueError("file_owners must map exact paths to unit, integration, or full")

    module_routes = _validate_module_routes(rules.get("module_routes", {}))
    valid_path_owners = BUILTIN_PATH_OWNERS | set(module_routes)
    path_owners = rules.get("path_owners", {})
    if (not isinstance(path_owners, dict)
            or any(not isinstance(k, str) or not k or v not in valid_path_owners for k, v in path_owners.items())):
        raise ValueError("path_owners must map path globs to a built-in owner or a module_routes key")
    for pattern in path_owners:
        path_glob_regex(pattern)

    ut_rules = validate_ut_rules(rules["ut_rules"]) if "ut_rules" in rules else None
    it_special_phases = validate_it_special_phases(rules["it_special_phases"]) if "it_special_phases" in rules else None

    for key in ("scala_suite_bases", "pytest_decorators"):
        names = rules[key]
        pattern = r"[A-Za-z_]\w*" if key == "scala_suite_bases" else r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
        if not isinstance(names, list) or not all(isinstance(n, str) and re.fullmatch(pattern, n, re.ASCII)
                                                  for n in names):
            raise ValueError(f"{key} must be a list of literal names")

    return dict(
        rules,
        path_owners=path_owners,
        module_routes=module_routes,
        ut_rules=ut_rules,
        it_special_phases=it_special_phases,
    )


def _db_cluster_matcher(cluster):
    """Build an exclusive-file set and include_regex matcher from a Databricks paths.json block."""
    exclusive = cluster.get("exclusive_files")
    if not isinstance(exclusive, list) or not all(isinstance(p, str) and p for p in exclusive):
        raise ValueError("invalid Databricks exclusive_files")
    patterns = cluster.get("include_regex")
    if patterns is None:
        regex = None
    elif isinstance(patterns, list) and patterns and all(isinstance(p, str) and p for p in patterns):
        regex = re.compile("|".join(f"(?:{p})" for p in patterns), re.DOTALL)
    else:
        raise ValueError("invalid Databricks include_regex")
    return set(exclusive), regex


def db_only_files(root, base, paths, *, pattern_db_paths=()):
    """Return DB-owned files only when the controller and target branch agree."""
    # Do not omit standalone coverage if the target branch and the running DB
    # controller disagree about a file's ownership.
    controller = Path(__file__).resolve().parents[1] / "databricks-ci/paths.json"
    cur_exclusive, cur_regex = _db_cluster_matcher(json.loads(controller.read_text())["cluster"])
    hits_exclusive = cur_exclusive.intersection(paths)
    extra = set(pattern_db_paths) - hits_exclusive
    if not hits_exclusive and not extra:
        return set()
    target_exclusive, target_regex = _db_cluster_matcher(base_json(root, base, DB_RULES_PATH)["cluster"])
    if hits_exclusive and not hits_exclusive.issubset(target_exclusive):
        raise ValueError("Databricks-only paths differ on the target branch")
    for path in extra:
        cur_ok = path in cur_exclusive or bool(cur_regex and cur_regex.search(path))
        target_ok = path in target_exclusive or bool(target_regex and target_regex.search(path))
        if not (cur_ok and target_ok):
            raise ValueError(f"Databricks-only path is not covered on both controller and target branch: {path}")
    return hits_exclusive | extra


def modified_files(root, base, merge, ignored, *, file_owners=()):
    """Return non-doc A/M/D regular-file edits and modes; None means cannot safely narrow."""
    if not all(re.fullmatch(r"[0-9a-f]{40}", rev) for rev in (base, merge)):
        return None
    raw = subprocess.check_output(
        ["git", "--no-replace-objects", "diff", "--raw", "-z", "--no-renames", "--no-ext-diff",
         "--ignore-submodules=none", base, merge, "--"],
        cwd=root,
    ).decode("utf-8")
    fields = raw.rstrip("\0").split("\0") if raw else []
    if len(fields) % 2:
        return None
    edits = {}
    for meta, path in zip(fields[::2], fields[1::2]):
        if path not in file_owners and matches_ignore(path, ignored):
            continue
        match = RAW_EDIT.fullmatch(meta)
        if not match:
            return None
        edits[path] = match.group("m_mode") or match.group("a_mode") or match.group("d_mode")
    return edits


def configured_unit_shims(root):
    """Read configured standalone UT (scala, shim) pairs from the suite catalog, if present."""
    catalog_path = Path(root) / SUITES_PATH
    if not catalog_path.is_file():
        return []
    catalog = json.loads(catalog_path.read_text())
    unit = catalog.get("suites", {}).get("unit")
    if not isinstance(unit, dict) or not isinstance(unit.get("groups"), list):
        return []
    return [(row["scala"], entry["shim"]) for row in unit["groups"] for entry in row.get("shims", [])]


def configured_integration_shims(root):
    """Read unique configured standalone IT (scala, shim) pairs from the suite catalog, if present."""
    catalog_path = Path(root) / SUITES_PATH
    if not catalog_path.is_file():
        return []
    catalog = json.loads(catalog_path.read_text())
    integration = catalog.get("suites", {}).get("integration")
    if not isinstance(integration, dict) or not isinstance(integration.get("groups"), list):
        return []
    pairs = {(row["scala"], row["shim"]) for row in integration["groups"] if "scala" in row and "shim" in row}
    return sorted(pairs)


def _versioned_ut_regex(ut_rules):
    """Compile the versioned/scala-specific UT path regex from ut_rules.versioned_path_prefixes."""
    prefixes = ut_rules["versioned_path_prefixes"] if ut_rules else ()
    if not prefixes:
        return None
    escaped = "|".join(re.escape(p) for p in prefixes)
    return re.compile(rf"^(?:{escaped})(?:spark[^/]+|scala-2\.\d+)/")


def _normalize_shim_pairs(shims, configured_set):
    """Validate a list of (scala, shim) pairs against configured_set, returning a set or None."""
    if not isinstance(shims, list):
        return None
    normalized = set()
    for item in shims:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not all(isinstance(v, str) for v in item):
            return None
        pair = (item[0], item[1])
        if pair not in configured_set:
            return None
        normalized.add(pair)
    return normalized if normalized else None


def _resolve_ut_shims(root, base, merge, ut_paths, ut_rules, configured):
    """Return restricted set of (scala, shim) pairs for ut_paths, or None when all configured shims apply."""
    resolver = affected_ut_shims if affected_ut_shims is not None else getattr(ut_impact, "affected_ut_shims", None)
    versioned_re = _versioned_ut_regex(ut_rules)
    if (resolver is None or versioned_re is None or not ut_paths or not configured
            or not all(versioned_re.match(p) for p in ut_paths)):
        return None
    configured_set = set(configured)
    shims = resolver(root, base, merge, ut_paths, configured, ut_rules=ut_rules)
    normalized = _normalize_shim_pairs(shims, configured_set)
    if not normalized or normalized == configured_set:
        return None
    return normalized


def _resolve_product_shims(root, base, merge, product_paths, ut_rules, configured_ut, configured_it):
    """Resolve versioned sql-plugin product shim edits via ut_impact.affected_product_shims."""
    resolver = (affected_product_shims if affected_product_shims is not None
                else getattr(ut_impact, "affected_product_shims", None))
    if resolver is None or not product_paths:
        return {"db_only": False, "db_only_paths": [], "ut_shims": None, "it_scalas": None}
    result = resolver(root, base, merge, product_paths, configured_ut, configured_it, ut_rules=ut_rules)
    if (not isinstance(result, dict)
            or not {"db_only", "ut_shims", "it_scalas"}.issubset(result)
            or not set(result).issubset({"db_only", "db_only_paths", "ut_shims", "it_scalas"})):
        return {"db_only": False, "db_only_paths": [], "ut_shims": None, "it_scalas": None}
    return result


def _valid_it_cases(cases):
    """Check that affected_cases returned a shard-to-targets/None mapping."""
    if not isinstance(cases, dict) or not cases:
        return False
    for shard, targets in cases.items():
        if type(shard) is not int or shard not in (1, 2):
            return False
        if targets is not None and (not isinstance(targets, list) or not targets
                                    or not all(isinstance(t, str) and t for t in targets)):
            return False
    return True


def select_impact(root, base, merge, *, runtime):
    """Choose suites and cases, keeping full coverage when an edit is ambiguous."""
    full = {"unit": None, "integration": None}
    if runtime == "databricks":
        return full
    if runtime != "standalone":
        raise ValueError(f"Unknown test runtime: {runtime}")
    try:
        rules = load_rules(root, base)
        paths = modified_files(root, base, merge, rules["ignore_paths"], file_owners=rules["file_owners"])
        if paths is None:
            return full
        if not paths:
            return {"unit": [], "integration": {}}

        compiled_path_owners = [(path_glob_regex(pat), owner) for pat, owner in rules["path_owners"].items()]
        path_owner_map = {path: match_path_owner(path, compiled_path_owners) for path in paths}
        configured_ut = configured_unit_shims(root)
        configured_it = configured_integration_shims(root)
        configured_ut_set = set(configured_ut)
        all_it_scalas = {scala for scala, _ in configured_it}

        pattern_db_paths = set()
        product_shim_paths = []
        legacy_db_shim_paths = []
        for path, owner in path_owner_map.items():
            if owner == "databricks_only":
                pattern_db_paths.add(path)
            elif owner == "databricks_shim" and paths[path] == "100644":
                legacy_db_shim_paths.append(path)
            elif owner == "product_shim" and paths[path] == "100644":
                product_shim_paths.append(path)

        # Legacy base rules (e.g. 4d9ae1bb11) use databricks_shim solely to detect DB-only shims.
        if legacy_db_shim_paths:
            for path in legacy_db_shim_paths:
                res = _resolve_product_shims(
                    root, base, merge, [path], rules["ut_rules"], configured_ut, configured_it,
                )
                if res.get("db_only") is True:
                    pattern_db_paths.add(path)

        product_shim_plan = None
        if product_shim_paths:
            product_shim_plan = _resolve_product_shims(
                root, base, merge, product_shim_paths, rules["ut_rules"], configured_ut, configured_it,
            )
            db_only_shim_paths = product_shim_plan.get("db_only_paths")
            if db_only_shim_paths:
                pattern_db_paths.update(db_only_shim_paths)
            elif product_shim_plan.get("db_only") is True:
                pattern_db_paths.update(product_shim_paths)

        exclusive = db_only_files(root, base, paths, pattern_db_paths=pattern_db_paths)
        if exclusive.intersection(rules["file_owners"]):
            raise ValueError("conflicting standalone and Databricks file owners")

        has_path_owners = bool(compiled_path_owners)
        module_routes = rules["module_routes"]
        unit_full, unit_all_shims, ut_fallback_full = False, False, False
        it_full, it_all_scalas, it_fallback_full = False, False, False
        route_it_shards, scoped_it_scalas = set(), set()
        scoped_ut_shims = set()
        ut_paths, scala_suites = [], []
        python_tests = []
        handled_product_shims = False

        for path, mode in paths.items():
            if path in exclusive:
                continue
            if path in rules["file_owners"]:
                owner = rules["file_owners"][path]
                if owner == "unit":
                    unit_full = unit_all_shims = True
                elif owner == "integration":
                    it_full = it_all_scalas = True
                else:
                    unit_full = unit_all_shims = True
                    it_full = it_all_scalas = True
                continue
            if mode != "100644":
                return full  # Only a known launcher or DB-only script can be an executable edit.
            owner = path_owner_map[path]
            if owner == "unit":
                ut_paths.append(path)
                if path.endswith("Suite.scala") or path.endswith("/RapidsTestSettings.scala"):
                    scala_suites.append(path)
                else:
                    unit_full = True
            elif owner == "integration":
                it_all_scalas = True
                if path.endswith("_test.py"):
                    python_tests.append(path)
                else:
                    it_full = True
            elif owner == "product_shim":
                # Product code never narrows to -Dsuites; resolve UT shims & IT scalas from shimpler.
                unit_full = True
                if not handled_product_shims:
                    handled_product_shims = True
                    p_ut = product_shim_plan["ut_shims"] if product_shim_plan else None
                    p_it = product_shim_plan["it_scalas"] if product_shim_plan else None
                    if p_ut is None:
                        unit_all_shims = True
                    else:
                        norm = _normalize_shim_pairs(p_ut, configured_ut_set)
                        if norm is None:
                            unit_all_shims = True
                        else:
                            scoped_ut_shims.update(norm)
                    if p_it is None:
                        it_full = it_all_scalas = True
                    elif isinstance(p_it, list):
                        if p_it:
                            if not all(isinstance(s, str) and s in all_it_scalas for s in p_it):
                                it_full = it_all_scalas = True
                            else:
                                it_full = True
                                scoped_it_scalas.update(p_it)
                    else:
                        it_full = it_all_scalas = True
            elif owner in module_routes:
                route = module_routes[owner]
                unit_cfg = route["unit"]
                if unit_cfg == "full":
                    unit_full = unit_all_shims = True
                elif isinstance(unit_cfg, dict):
                    unit_full = True
                    matched_route_ut = {(s, v) for s, v in configured_ut if s in unit_cfg["scalas"]}
                    if not matched_route_ut:
                        unit_all_shims = True
                    else:
                        scoped_ut_shims.update(matched_route_ut)
                it_cfg = route["integration"]
                if it_cfg == "full":
                    it_full = it_all_scalas = True
                elif isinstance(it_cfg, dict):
                    if "shard" in it_cfg:
                        route_it_shards.add(it_cfg["shard"])
                    else:
                        it_full = True
                    if "scalas" in it_cfg:
                        scoped_it_scalas.update(it_cfg["scalas"])
                    else:
                        it_all_scalas = True
            elif not has_path_owners and path.endswith("Suite.scala"):
                ut_paths.append(path)
                scala_suites.append(path)
                ut_fallback_full = True
            elif not has_path_owners and path.endswith("_test.py"):
                python_tests.append(path)
                it_all_scalas = True
                it_fallback_full = True
            else:
                return full

        # Resolve UT and IT plans independently so narrowing failure in one family never widens the other.
        unit_shims = None
        if not unit_full and not ut_paths:
            unit = []
        else:
            if unit_full:
                unit = None
            else:
                suites = affected_suites(
                    root, base, merge, scala_suites, rules["scala_suite_bases"],
                    ut_rules=rules["ut_rules"],
                    configured_shims=configured_ut or None,
                )
                if suites:
                    unit = suites
                elif ut_fallback_full:
                    return full
                else:
                    unit = None
            if not unit_all_shims:
                combined_ut_shims = set(scoped_ut_shims)
                if ut_paths:
                    ut_path_shims = _resolve_ut_shims(root, base, merge, ut_paths, rules["ut_rules"], configured_ut)
                    if ut_path_shims is None:
                        combined_ut_shims = None
                    else:
                        combined_ut_shims.update(ut_path_shims)
                if combined_ut_shims and combined_ut_shims != configured_ut_set:
                    unit_shims = [[scala, shim] for scala, shim in sorted(combined_ut_shims)]

        integration_scalas = None
        if not it_full and not python_tests and not route_it_shards:
            integration = {}
        elif it_full:
            integration = None
            if not it_all_scalas and scoped_it_scalas and (not all_it_scalas or scoped_it_scalas < all_it_scalas):
                integration_scalas = sorted(scoped_it_scalas)
        elif python_tests:
            cases = affected_cases(
                root, base, merge, python_tests, rules["pytest_decorators"],
                special_phases=rules["it_special_phases"],
            )
            if _valid_it_cases(cases):
                integration = dict(cases)
                for shard in route_it_shards:
                    integration[shard] = None
                if integration.get(1) is None and 1 in integration and integration.get(2) is None and 2 in integration:
                    integration = None
            elif it_fallback_full:
                return full
            else:
                integration = None
        else:
            integration = None if route_it_shards == {1, 2} else {shard: None for shard in sorted(route_it_shards)}
            if not it_all_scalas and scoped_it_scalas and (not all_it_scalas or scoped_it_scalas < all_it_scalas):
                integration_scalas = sorted(scoped_it_scalas)

        plan = {"unit": unit, "integration": integration}
        if unit_shims is not None:
            plan["unit_shims"] = unit_shims
        if integration_scalas is not None:
            plan["integration_scalas"] = integration_scalas
        return plan
    except Exception as exc:
        print(f"::warning::Cannot determine standalone test impact; running full coverage: {exc}", file=sys.stderr)
    return full


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime", required=True, choices=("standalone", "databricks"))
    parser.add_argument("base", help="Base commit SHA")
    parser.add_argument("merge", help="Tested merge commit SHA")
    args = parser.parse_args()
    print(json.dumps(select_impact(Path.cwd(), args.base, args.merge, runtime=args.runtime)))
