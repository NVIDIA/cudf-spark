# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan Databricks CI from authenticated PR metadata and Git objects.

Examples: README.md -> skip; delta-lake/common/Foo.scala -> DELTA_LAKE_ONLY on all DBRs;
delta-lake/delta-spark410db183/Foo.scala -> DELTA_LAKE_ONLY on DBR 18.3;
sql-plugin/src/main/spark410db183/Bar.scala (carryForward=none for 410db183) -> CI_PART1/2 on DBR 18.3;
cast_test.py (+1 case) + [databricks] -> TARGETED; delta_lake_test.py (+1 case) -> DELTA_LAKE_ONLY + targets;
tests/.../FooSuite.scala + [databricks] -> BUILD_ONLY; [skip ci] + [databricks] -> skip.
"""

import argparse
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
GPU_CI_DIR = HERE.parent / "gpu-ci"
for _path in (str(HERE), str(GPU_CI_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from impact_common import (
    load_pom_graph,
    load_shimpler_modules,
    matches_ignore,
    parse_shim_selectors,
    read_git_blob,
    validate_it_special_phases,
)
from it import TARGET_RE, TEST_ROOT
import it_impact
from runtimes import PROVIDER

DEFAULT_MODES = ["CI_PART1", "CI_PART2"]
DELTA_MODES = ["DELTA_LAKE_ONLY"]
TARGETED_MODES = ["TARGETED"]
BUILD_ONLY_MODES = ["BUILD_ONLY"]
MARKER_NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", re.ASCII)


def _compile_regex_list(raw, label, *, require_group=False):
    """Validate and compile a list of non-empty regular expression strings."""
    if not isinstance(raw, list) or not all(isinstance(s, str) and s for s in raw):
        raise ValueError(f"Invalid {label}")
    compiled = []
    for pattern in raw:
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid regex in {label}: {pattern}") from exc
        if require_group and regex.groups < 1:
            raise ValueError(f"{label} regex must capture a shim identifier: {pattern}")
        compiled.append(regex)
    return tuple(compiled)


def _parse_delta_only(raw, label):
    """Validate optional cluster.delta_only narrowing rules from paths.json."""
    if raw is None:
        return None
    expected_keys = {"dir_regex", "marked_test_regex", "exclude_files", "required_markers"}
    if not isinstance(raw, dict) or raw.keys() != expected_keys:
        raise ValueError(f"Invalid {label}")
    dir_patterns = _compile_regex_list(raw["dir_regex"], f"{label}.dir_regex")
    test_patterns = _compile_regex_list(raw["marked_test_regex"], f"{label}.marked_test_regex")
    exclude_files = raw["exclude_files"]
    if not isinstance(exclude_files, list) or not all(isinstance(s, str) and s for s in exclude_files):
        raise ValueError(f"Invalid {label}.exclude_files")
    markers = raw["required_markers"]
    if (not isinstance(markers, list) or not markers
            or not all(isinstance(s, str) and MARKER_NAME.fullmatch(s) for s in markers)):
        raise ValueError(f"Invalid {label}.required_markers")
    return {
        "dir_patterns": dir_patterns,
        "marked_test_patterns": test_patterns,
        "exclude_files": frozenset(exclude_files),
        "required_markers": frozenset(markers),
    }


def _parse_single_runtime(raw, label):
    """Validate optional cluster.single_runtime narrowing rules from paths.json."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or raw.keys() != {"shim_regex", "delta_module_regex"}:
        raise ValueError(f"Invalid {label}")
    return {
        "shim_patterns": _compile_regex_list(raw["shim_regex"], f"{label}.shim_regex"),
        "delta_module_patterns": _compile_regex_list(
            raw["delta_module_regex"], f"{label}.delta_module_regex", require_group=True
        ),
    }


def _parse_targeted(raw, label):
    """Validate optional cluster.targeted narrowing rules from paths.json."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or raw.keys() != {"exclude_files", "exclude_markers", "max_targets"}:
        raise ValueError(f"Invalid {label}")
    exclude_files = raw["exclude_files"]
    if not isinstance(exclude_files, list) or not all(isinstance(s, str) and s for s in exclude_files):
        raise ValueError(f"Invalid {label}.exclude_files")
    exclude_markers = raw["exclude_markers"]
    if (not isinstance(exclude_markers, list)
            or not all(isinstance(s, str) and MARKER_NAME.fullmatch(s) for s in exclude_markers)):
        raise ValueError(f"Invalid {label}.exclude_markers")
    max_targets = raw["max_targets"]
    if type(max_targets) is not int or max_targets <= 0:
        raise ValueError(f"Invalid {label}.max_targets")
    return {
        "exclude_files": frozenset(exclude_files),
        "exclude_markers": frozenset(exclude_markers),
        "max_targets": max_targets,
    }


def _parse_build_only_prefixes(raw, label):
    """Validate optional cluster.build_only_prefixes narrowing rules from paths.json."""
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw or not all(isinstance(s, str) and s for s in raw):
        raise ValueError(f"Invalid {label}")
    return tuple(raw)


def _load_cluster_rules(repo=None, base=None):
    """Read cluster path and narrowing rules, enforcing target-branch policy when available."""
    rules = json.loads((HERE / "paths.json").read_text())["cluster"]
    patterns, exclusive = list(rules["include_regex"]), list(rules["exclusive_files"])
    execution_files = list(rules.get("execution_files", []))
    exclude_patterns = list(rules.get("exclude_regex", []))
    ignored = list(json.loads((GPU_CI_DIR / "impact-rules.json").read_text())["ignore_paths"])
    if not (isinstance(patterns, list) and patterns and isinstance(exclusive, list)
            and isinstance(execution_files, list) and isinstance(ignored, list)
            and all(isinstance(s, str) and s for s in patterns + exclusive + execution_files + ignored)):
        raise ValueError("Invalid GPU ignore paths or Databricks cluster rules")
    _compile_regex_list(exclude_patterns, "Databricks cluster.exclude_regex")
    delta_only = _parse_delta_only(rules.get("delta_only"), "Databricks cluster.delta_only")
    single_runtime = _parse_single_runtime(rules.get("single_runtime"), "Databricks cluster.single_runtime")
    targeted = _parse_targeted(rules.get("targeted"), "Databricks cluster.targeted")
    build_only_prefixes = _parse_build_only_prefixes(
        rules.get("build_only_prefixes"), "Databricks cluster.build_only_prefixes"
    )
    if repo is not None and base is not None:
        base_rules_raw = read_git_blob(repo, base, ".github/workflows/gpu-ci/impact-rules.json", optional=True)
        if base_rules_raw is not None:
            base_ignored = json.loads(base_rules_raw).get("ignore_paths")
            if not (isinstance(base_ignored, list) and all(isinstance(s, str) and s for s in base_ignored)):
                raise ValueError("Invalid base GPU ignore paths")
            # A PR must not suppress Databricks selection by broadening ignore_paths on its own head.
            base_ignored_set = set(base_ignored)
            ignored = [glob for glob in ignored if glob in base_ignored_set]
        base_paths_raw = read_git_blob(repo, base, ".github/workflows/databricks-ci/paths.json", optional=True)
        if base_paths_raw is not None:
            base_cluster = json.loads(base_paths_raw).get("cluster")
            if not isinstance(base_cluster, dict):
                raise ValueError("Invalid base Databricks cluster rules")
            base_patterns = base_cluster.get("include_regex")
            base_exclusive = base_cluster.get("exclusive_files")
            base_execution = base_cluster.get("execution_files", [])
            if not (isinstance(base_patterns, list) and base_patterns and isinstance(base_exclusive, list)
                    and isinstance(base_execution, list)
                    and all(isinstance(s, str) and s for s in base_patterns + base_exclusive + base_execution)):
                raise ValueError("Invalid base Databricks cluster rules")
            base_exclude = base_cluster.get("exclude_regex", [])
            _compile_regex_list(base_exclude, "base Databricks cluster.exclude_regex")
            # Preserve every trigger rule on base, and intersect exclude_regex so a PR cannot exclude itself.
            patterns = list(dict.fromkeys([*base_patterns, *patterns]))
            exclusive = list(dict.fromkeys([*base_exclusive, *exclusive]))
            execution_files = list(dict.fromkeys([*base_execution, *execution_files]))
            base_exclude_set = set(base_exclude)
            exclude_patterns = [pat for pat in exclude_patterns if pat in base_exclude_set]
            # Read narrowing rules strictly from base (older bases without optional keys fail closed to None).
            delta_only = _parse_delta_only(base_cluster.get("delta_only"), "base Databricks cluster.delta_only")
            single_runtime = _parse_single_runtime(
                base_cluster.get("single_runtime"), "base Databricks cluster.single_runtime"
            )
            targeted = _parse_targeted(base_cluster.get("targeted"), "base Databricks cluster.targeted")
            build_only_prefixes = _parse_build_only_prefixes(
                base_cluster.get("build_only_prefixes"), "base Databricks cluster.build_only_prefixes"
            )
    return (patterns, exclusive, execution_files, exclude_patterns, ignored,
            delta_only, single_runtime, targeted, build_only_prefixes)


def _effective_cluster_paths(paths, ignored, exclusive, exclude_patterns, execution_files=()):
    """Filter out shared ignore_paths and non-protected cluster.exclude_regex paths."""
    exclude_re = re.compile("|".join(f"(?:{p})" for p in exclude_patterns), re.DOTALL) if exclude_patterns else None
    protected = set(exclusive) | set(execution_files)
    result = []
    for path in map(os.fsdecode, paths):
        if path in protected:
            result.append(path)
            continue
        if matches_ignore(path, ignored):
            continue
        if exclude_re is not None and exclude_re.search(path):
            continue
        result.append(path)
    return result


def cluster_impact(paths, *, repo=None, base=None):
    """Decide whether the non-documentation paths need a Databricks cluster."""
    patterns, exclusive, execution_files, exclude_patterns, ignored, _, _, _, _ = _load_cluster_rules(repo, base)
    match = re.compile("|".join(f"(?:{p})" for p in patterns), re.DOTALL)
    protected = set(exclusive) | set(execution_files)
    for path in _effective_cluster_paths(paths, ignored, exclusive, exclude_patterns, execution_files):
        if path in protected or match.search(path):
            return True
    return False


def _expr_is_delta_marker(node, required_markers):
    """Check whether an AST decorator or pytestmark element denotes a required Delta marker."""
    target = node.func if isinstance(node, ast.Call) else node
    try:
        return ast.unparse(target) in required_markers
    except Exception:
        return False


def _pytestmark_has_delta_lake(tree, required_markers):
    """Return True if module-level pytestmark unambiguously applies a required Delta marker to all tests."""
    marked = False
    for stmt in tree.body:
        if isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "pytestmark":
                    marked = False
            continue
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            if "pytestmark" not in targets:
                continue
            val = stmt.value
            elems = val.elts if isinstance(val, (ast.List, ast.Tuple)) else [val]
            marked = any(_expr_is_delta_marker(el, required_markers) for el in elems)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "pytestmark":
            val = stmt.value
            elems = val.elts if isinstance(val, (ast.List, ast.Tuple)) else [val]
            if any(_expr_is_delta_marker(el, required_markers) for el in elems):
                marked = True
    return marked


def _all_tests_marked_delta_lake(repo, base, merge, path, required_markers):
    """Verify via AST on both base and merge that every test in path executes under `-m delta_lake`."""
    found = False
    for rev in (base, merge):
        raw = read_git_blob(repo, rev, path, optional=True)
        if raw is None:
            continue
        found = True
        try:
            tree = ast.parse(raw.decode("utf-8"))
        except (SyntaxError, UnicodeDecodeError, RecursionError):
            return False
        if _pytestmark_has_delta_lake(tree, required_markers):
            continue
        saw_test = False
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                saw_test = True
                if not any(_expr_is_delta_marker(d, required_markers) for d in node.decorator_list):
                    return False
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                class_marked = any(_expr_is_delta_marker(d, required_markers) for d in node.decorator_list)
                for member in node.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith("test_"):
                        saw_test = True
                        if not class_marked and not any(
                            _expr_is_delta_marker(d, required_markers) for d in member.decorator_list
                        ):
                            return False
        if not saw_test:
            return False
    return found


def _is_pure_delta(repo, base, merge, path, delta_only):
    """Return whether a path is exclusively Delta Lake code or a fully @delta_lake-marked test."""
    if any(pattern.match(path) for pattern in delta_only["dir_patterns"]):
        return True
    if (path not in delta_only["exclude_files"]
            and any(pattern.fullmatch(path) for pattern in delta_only["marked_test_patterns"])):
        return _all_tests_marked_delta_lake(repo, base, merge, path, delta_only["required_markers"])
    return False


def _is_all_pure_delta(repo, base, merge, effective_paths, delta_only):
    """Return True when every effective changed path is verified pure Delta-only."""
    try:
        return bool(delta_only and effective_paths and all(
            _is_pure_delta(repo, base, merge, path, delta_only) for path in effective_paths
        ))
    except Exception as exc:
        print(f"::warning::Databricks Delta narrowing failed; skipping DELTA_LAKE_ONLY: {exc}", file=sys.stderr)
        return False


def _load_it_rules(repo, base):
    """Load standalone pytest_decorators and it_special_phases strictly from base when available."""
    raw = read_git_blob(repo, base, ".github/workflows/gpu-ci/impact-rules.json", optional=True)
    if raw is not None:
        rules = json.loads(raw)
    else:
        rules = json.loads((GPU_CI_DIR / "impact-rules.json").read_text())
    if not isinstance(rules, dict):
        raise ValueError("Invalid GPU impact rules")
    decorators = rules.get("pytest_decorators")
    if not isinstance(decorators, list) or not all(isinstance(s, str) and s for s in decorators):
        raise ValueError("Invalid pytest_decorators in GPU impact rules")
    special_phases = rules.get("it_special_phases")
    if special_phases is not None:
        special_phases = validate_it_special_phases(special_phases)
    return tuple(decorators), special_phases


def _target_has_excluded_marker_at(repo, rev, target, excluded_markers):
    """Return True if a targeted pytest file or node references any excluded marker at rev."""
    if not excluded_markers:
        return False
    rel, _, func_name = target.partition("::")
    full_path = (TEST_ROOT / rel).as_posix()
    raw = read_git_blob(repo, rev, full_path, optional=True)
    if raw is None:
        return False
    mod = it_impact._parse_module(raw.decode("utf-8"))
    if mod is None:
        return True
    if not func_name:
        return bool(it_impact._special_markers_in_node(mod["tree"], excluded_markers))
    if not mod["pm_simple"]:
        return True
    defs = it_impact._module_defs_by_name(mod["non_tests"])
    fn = mod["tests"].get(func_name)
    nodes = list(mod["pm_marks"]) + (list(fn.decorator_list) if fn is not None else [])
    pending, visited = set(), set()
    for node in nodes:
        if it_impact._special_markers_in_node(node, excluded_markers):
            return True
        pending.update(s.id for s in ast.walk(node) if isinstance(s, ast.Name) and isinstance(s.ctx, ast.Load))
    while pending:
        name = pending.pop()
        if name in visited or name not in defs:
            continue
        visited.add(name)
        for defn in defs[name]:
            if it_impact._special_markers_in_node(defn, excluded_markers):
                return True
            pending.update(s.id for s in ast.walk(defn) if isinstance(s, ast.Name) and isinstance(s.ctx, ast.Load))
    return False


def _target_has_excluded_marker(repo, base, merge, target, excluded_markers):
    """Return True if a targeted pytest file or node references any excluded marker on base or merge."""
    return any(_target_has_excluded_marker_at(repo, rev, target, excluded_markers) for rev in (base, merge))


def _classify_target_delta(repo, base, merge, target, delta_only):
    """Classify one selected pytest target on base+merge as 'delta', 'non_delta', or 'mixed'."""
    required_markers = (
        delta_only["required_markers"]
        if delta_only is not None
        else frozenset({"delta_lake", "pytest.mark.delta_lake"})
    )
    delta_names = frozenset(m.rsplit(".", 1)[-1] for m in required_markers)
    rel, _, func_name = target.partition("::")
    full_path = (TEST_ROOT / rel).as_posix()
    if not func_name:
        if delta_only is not None and _all_tests_marked_delta_lake(repo, base, merge, full_path, required_markers):
            return "delta"
        if not _target_has_excluded_marker(repo, base, merge, target, delta_names):
            return "non_delta"
        return "mixed"
    states = set()
    for rev in (base, merge):
        raw = read_git_blob(repo, rev, full_path, optional=True)
        if raw is None:
            if rev == merge:
                return "mixed"
            continue
        try:
            source_text = raw.decode("utf-8")
            mod = it_impact._parse_module(source_text)
        except (SyntaxError, UnicodeDecodeError, RecursionError):
            return "mixed"
        if mod is None or not mod["pm_simple"]:
            return "mixed"
        fn = mod["tests"].get(func_name)
        if fn is None:
            if rev == merge:
                return "mixed"
            continue
        is_marked = (
            _pytestmark_has_delta_lake(mod["tree"], required_markers)
            or any(_expr_is_delta_marker(d, required_markers) for d in fn.decorator_list)
        )
        if is_marked:
            states.add("delta")
        elif not _target_has_excluded_marker_at(repo, rev, target, delta_names):
            states.add("non_delta")
        else:
            return "mixed"
    if states == {"delta"}:
        return "delta" if delta_only is not None else "mixed"
    if states == {"non_delta"}:
        return "non_delta"
    return "mixed"


def _select_targets(repo, base, merge, effective_paths, targeted, delta_only):
    """Return (mode, targets) for pure Python IT diffs, or (None, None) when full mode is required."""
    if not targeted or not effective_paths:
        return None, None
    exclude_files = targeted["exclude_files"]
    for path in effective_paths:
        rel_path = Path(path)
        if not rel_path.is_relative_to(TEST_ROOT):
            return None, None
        if rel_path.relative_to(TEST_ROOT).as_posix() in exclude_files:
            return None, None
    try:
        decorators, special_phases = _load_it_rules(repo, base)
        by_shard = it_impact.affected_cases(
            Path(repo), base, merge, effective_paths, decorators, special_phases=special_phases
        )
        if not by_shard or any(nodes is None or not nodes for nodes in by_shard.values()):
            return None, None
        targets = sorted({node for nodes in by_shard.values() for node in nodes})
        if not targets or len(targets) > targeted["max_targets"]:
            return None, None
        excluded_markers = {m.rsplit(".", 1)[-1] for m in targeted["exclude_markers"]}
        kinds = set()
        for target in targets:
            if not TARGET_RE.fullmatch(target):
                return None, None
            if target.split("::", 1)[0] in exclude_files:
                return None, None
            if _target_has_excluded_marker(repo, base, merge, target, excluded_markers):
                return None, None
            kind = _classify_target_delta(repo, base, merge, target, delta_only)
            if kind == "mixed":
                return None, None
            kinds.add(kind)
        if kinds == {"delta"}:
            return DELTA_MODES[0], targets
        if kinds == {"non_delta"}:
            return TARGETED_MODES[0], targets
        return None, None
    except Exception as exc:
        print(f"::warning::Databricks targeted selection failed; falling back to mode selection: {exc}", file=sys.stderr)
        return None, None


def _db_profile_metadata(repo, rev, pom_cache):
    """Load the shimpler source graph and active non-SNAPSHOT DBR profiles at rev."""
    graph = load_pom_graph(repo, rev, "scala2.13/pom.xml", cache=pom_cache)
    pom_bytes = read_git_blob(repo, rev, "scala2.13/pom.xml")
    pom = ET.fromstring(pom_bytes)
    props = pom.find("{*}properties")
    if props is None:
        raise ValueError("Missing Scala 2.13 POM properties")
    excluded = {s.strip() for s in props.findtext("{*}dyn.shim.excluded.releases", "").split(",")}
    shim_to_runtime = {}
    shim_to_modules = {}
    for profile in pom.findall("{*}profiles/{*}profile"):
        release = profile.findtext("{*}id", "")
        if not release.startswith("release") or "db" not in release:
            continue
        shim = release.removeprefix("release")
        if shim in excluded:
            continue
        if not re.fullmatch(r"[0-9]+db[0-9]*", shim):
            raise ValueError("Unsupported Databricks release profile ID")
        pin = props.findtext(f"{{*}}spark{shim}.version", "")
        if pin.endswith("SNAPSHOT"):
            continue
        if profile.findtext("{*}properties/{*}spark.version") != "${spark" + shim + ".version}":
            raise ValueError(f"Unexpected Spark version source for {release}")
        provider = (f"sql-plugin/src/main/spark{shim}/scala/com/nvidia/spark/rapids/"
                    f"shims/spark{shim}/SparkShimServiceProvider.scala")
        matches = PROVIDER.findall(read_git_blob(repo, rev, provider).decode("utf-8"))
        if len(matches) != 1:
            raise ValueError(f"Expected one explicit DatabricksShimVersion in {provider}")
        major, minor, patch, runtime = matches[0]
        spark = f"{major}.{minor}.{patch}"
        base_digits, suffix = shim.split("db")
        if (base_digits != spark.replace(".", "") or (suffix and suffix != runtime.replace(".", ""))
                or pin != spark + "-databricks" + ("-" + suffix if suffix else "")
                or runtime in shim_to_runtime.values()):
            raise ValueError(f"Duplicate runtime or inconsistent Scala POM/provider versions for {release}")
        shim_to_runtime[shim] = runtime
        shim_to_modules[shim] = {
            m.text.strip() for m in profile.findall("{*}modules/{*}module") if m.text and m.text.strip()
        }
    return graph, shim_to_runtime, shim_to_modules


def _first_match(patterns, path):
    """Return the first regex match for path, or None."""
    for pattern in patterns:
        match = pattern.match(path)
        if match is not None:
            return match
    return None


def _select_runtimes(repo, base, merge, effective_paths, single_runtime):
    """Narrow to affected DBRs when every effective file targets exact DBR shim/delta profiles."""
    if not single_runtime or not effective_paths:
        return None
    shim_patterns = single_runtime["shim_patterns"]
    delta_module_patterns = single_runtime["delta_module_patterns"]
    if not all(_first_match(shim_patterns, p) or _first_match(delta_module_patterns, p) for p in effective_paths):
        return None
    try:
        _, resolver_mod, selectors_mod, external_targets = load_shimpler_modules()
        pom_cache = {}
        base_graph, base_shims, base_modules = _db_profile_metadata(repo, base, pom_cache)
        merge_graph, merge_shims, merge_modules = _db_profile_metadata(repo, merge, pom_cache)
        if not merge_shims or base_shims != merge_shims or len(merge_shims) < 2:
            return None
        active_shims = set(merge_shims)
        affected = set()
        delta_poms = {}
        for path in effective_paths:
            if _first_match(shim_patterns, path):
                file_shims = set()
                found = False
                for rev, graph in ((base, base_graph), (merge, merge_graph)):
                    raw = read_git_blob(repo, rev, path, optional=True)
                    if raw is None:
                        continue
                    found = True
                    selectors = parse_shim_selectors(
                        raw.decode("utf-8"), graph, resolver_mod, selectors_mod, external_targets
                    )
                    if not selectors:
                        return None
                    for selector in selectors:
                        matched = selectors_mod.selector_membership(graph, selector) & active_shims
                        if matched:
                            if selector.kind != "exact" or any(graph[target] is not None for target in matched):
                                return None
                            file_shims |= matched
                if not found or not file_shims:
                    return None
                affected.update(merge_shims[shim] for shim in file_shims)
            else:
                shim = _first_match(delta_module_patterns, path)[1]
                if shim not in active_shims:
                    return None
                module = f"delta-lake/delta-spark{shim}"
                if module not in base_modules[shim] or module not in merge_modules[shim]:
                    return None
                for other in active_shims - {shim}:
                    if module in base_modules[other] or module in merge_modules[other]:
                        return None
                    for rev in (base, merge):
                        key = (rev, other)
                        if key not in delta_poms:
                            pom_213 = read_git_blob(
                                repo, rev, f"scala2.13/delta-lake/delta-spark{other}/pom.xml", optional=True
                            )
                            pom_root = read_git_blob(
                                repo, rev, f"delta-lake/delta-spark{other}/pom.xml", optional=True
                            )
                            if pom_213 is None and pom_root is None:
                                return None
                            delta_poms[key] = (
                                (pom_213.decode("utf-8") if pom_213 is not None else "")
                                + "\n"
                                + (pom_root.decode("utf-8") if pom_root is not None else "")
                            )
                        if f"delta-spark{shim}" in delta_poms[key]:
                            return None
                affected.add(merge_shims[shim])
        if not affected or affected >= set(merge_shims.values()):
            return None
        return sorted(affected)
    except Exception as exc:
        print(f"::warning::Databricks runtime narrowing failed; using all active runtimes: {exc}", file=sys.stderr)
        return None


def select(repo, base, head, merge, title):
    """Verify the merge parents, then apply title overrides before changed-path rules."""
    if not all(re.fullmatch(r"[0-9a-f]{40}", rev) for rev in (base, head, merge)):
        raise ValueError("Expected full PR base, head and merge commit SHAs")
    if not title.strip():
        raise ValueError("Missing authenticated PR title")

    def git(*args):
        """Read the requested objects without honoring local Git replacement refs."""
        return subprocess.check_output(["git", "--no-replace-objects", "-C", str(repo), *args], timeout=30)

    # Even a skip must be for the currently authorized head merged into its exact base.
    lineage = git("rev-list", "--no-walk", "--parents", merge, "--").decode("ascii").split()
    if lineage != [merge, base, head]:
        raise ValueError("Test merge parents do not match the authorized PR base and head")

    modes = list(DEFAULT_MODES)
    runtimes = None
    targets = None
    title = title.lower()
    if "[skip ci]" in title:
        run, reason = False, "skip-ci-title"
    else:
        force_db = "[databricks]" in title
        try:
            diff = git("diff", "--raw", "-z", "--no-renames", "--no-ext-diff",
                       "--no-textconv", "--ignore-submodules=none", base, merge, "--")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            run, reason = True, "changed-paths-unavailable"
        else:
            try:
                raw_fields = diff.rstrip(b"\0").split(b"\0") if diff else []
                if len(raw_fields) % 2:
                    raise ValueError("Unexpected raw git diff output")
                paths = []
                unsafe_mode_paths = set()
                for idx in range(0, len(raw_fields), 2):
                    meta = raw_fields[idx].decode("ascii").lstrip(":").split()
                    raw_path = raw_fields[idx + 1]
                    if len(meta) != 5 or meta[4] not in ("A", "M", "D"):
                        raise ValueError(f"Unsupported diff entry: {meta!r}")
                    old_mode, new_mode, status = meta[0], meta[1], meta[4]
                    paths.append(raw_path)
                    allowed_regular = (
                        (status == "A" and old_mode == "000000" and new_mode in ("100644", "100755"))
                        or (status == "D" and old_mode in ("100644", "100755") and new_mode == "000000")
                        or (status == "M" and old_mode == new_mode and new_mode in ("100644", "100755"))
                    )
                    if not allowed_regular:
                        unsafe_mode_paths.add(raw_path.decode("utf-8", errors="surrogateescape"))
                (patterns, exclusive, execution_files, exclude_patterns, ignored, delta_only,
                 single_runtime, targeted, build_only_prefixes) = _load_cluster_rules(repo, base)
                effective = _effective_cluster_paths(paths, ignored, exclusive, exclude_patterns, execution_files)
                match = re.compile("|".join(f"(?:{p})" for p in patterns), re.DOTALL)
                protected = set(exclusive) | set(execution_files)
                path_run = any(path in protected or match.search(path) for path in effective)
                run = path_run or force_db
                reason = "databricks-path" if path_run else ("databricks-title" if force_db else "no-databricks-impact")
                if run and not (unsafe_mode_paths & set(effective)):
                    pure_delta = _is_all_pure_delta(repo, base, merge, effective, delta_only)
                    runtimes = _select_runtimes(repo, base, merge, effective, single_runtime)
                    target_mode, selected_targets = _select_targets(
                        repo, base, merge, effective, targeted, delta_only
                    )
                    if target_mode is not None and selected_targets is not None:
                        modes = [target_mode]
                        targets = selected_targets
                    elif (force_db and not path_run and build_only_prefixes is not None
                          and effective and all(p.startswith(build_only_prefixes) for p in effective)):
                        modes = list(BUILD_ONLY_MODES)
                    elif pure_delta:
                        modes = list(DELTA_MODES)
                    else:
                        modes = list(DEFAULT_MODES)
            except Exception as exc:
                print(
                    f"::warning::Databricks impact selection failed; running full default CI_PART1/CI_PART2 across all runtimes: {exc}",
                    file=sys.stderr,
                )
                run, reason, modes, runtimes, targets = True, "impact-fallback", list(DEFAULT_MODES), None, None

    return {
        "run": run,
        "reduced_it": "[reduced-it]" in title,
        "reason": reason,
        "modes": modes,
        "runtimes": runtimes,
        "targets": targets,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    for arg in ("base", "head", "merge"):
        parser.add_argument("--" + arg, required=True)
    args = parser.parse_args()
    try:
        result = select(args.repo, args.base, args.head, args.merge, os.environ["PR_TITLE"])
    except (KeyError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Cannot verify Databricks selection: {exc}\n")
    print(json.dumps(result, separators=(",", ":")))
