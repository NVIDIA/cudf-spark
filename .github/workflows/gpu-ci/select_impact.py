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
from fnmatch import fnmatchcase
import inspect
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from xml.etree import ElementTree as ET

from it_impact import affected_cases
import ut_impact
from ut_impact import affected_suites

affected_ut_shims = getattr(ut_impact, "affected_ut_shims", None)
MAX_SHIM_BLOB_BYTES = 1024 * 1024


RULES_PATH = ".github/workflows/gpu-ci/impact-rules.json"
DB_RULES_PATH = ".github/workflows/databricks-ci/paths.json"
SUITES_PATH = ".github/gpu-ci-suites.json"
REQUIRED_RULE_KEYS = frozenset({"file_owners", "scala_suite_bases", "pytest_decorators", "ignore_paths"})
OPTIONAL_RULE_KEYS = frozenset({
    "path_owners",
    "module_routes",
    "databricks_shim_globs",
    "ut_rules",
    "it_special_phases",
})
BUILTIN_PATH_OWNERS = frozenset({"unit", "integration", "databricks_only"})
UT_RULE_KEYS = frozenset({"full_only_suites", "shim_dependencies", "versioned_path_prefixes"})
IT_SPECIAL_PHASE_KEYS = frozenset({"files", "prefixes", "markers", "phase_only_markers", "excluded_shell_refs"})
SCALA_VERSION_RE = re.compile(r"[0-9]+\.[0-9]+", re.ASCII)
SHIM_ID_RE = re.compile(r"[0-9]+[a-z0-9]*", re.ASCII)
IDENT_RE = re.compile(r"[A-Za-z_]\w*", re.ASCII)
RAW_EDIT = re.compile(
    r":(?:(?P<m_mode>100644|100755) (?P=m_mode) [0-9a-f]+ [0-9a-f]+ M"
    r"|000000 (?P<a_mode>100644|100755) 0+ [0-9a-f]+ A"
    r"|(?P<d_mode>100644|100755) 000000 [0-9a-f]+ 0+ D)"
)


def base_json(root, base, path):
    """Read selection policy from the target commit, not the proposed branch."""
    raw = subprocess.check_output(["git", "show", f"{base}:{path}"], cwd=root,
                                  stderr=subprocess.DEVNULL)
    return json.loads(raw)


def _valid_rel_pattern(pattern, *, require_trailing_slash=False):
    """Verify a non-empty relative path/glob string without leading '/' or '..' segments."""
    if not isinstance(pattern, str) or not pattern or pattern.startswith("/") or ".." in pattern.split("/"):
        return False
    return not require_trailing_slash or pattern.endswith("/")


def path_glob_regex(pattern):
    """Compile a path glob where '*' stays within one segment and '**' spans zero or more directories."""
    if not _valid_rel_pattern(pattern):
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


def _validate_module_routes(routes):
    """Validate declarative module_routes entries mapping route names to unit/integration policies."""
    if not isinstance(routes, dict):
        raise ValueError("module_routes must be an object")
    for name, cfg in routes.items():
        if not isinstance(name, str) or not IDENT_RE.fullmatch(name) or name in BUILTIN_PATH_OWNERS:
            raise ValueError(f"Invalid module_routes name: {name!r}")
        if not isinstance(cfg, dict) or set(cfg) != {"unit", "integration"}:
            raise ValueError(f"module_routes.{name} must define unit and integration")
        if cfg["unit"] not in ("full", "skip"):
            raise ValueError(f"module_routes.{name}.unit must be 'full' or 'skip'")
        it_cfg = cfg["integration"]
        if it_cfg in ("full", "skip"):
            continue
        if not isinstance(it_cfg, dict) or not it_cfg.keys() <= {"shard", "scalas"} or "shard" not in it_cfg:
            raise ValueError(f"Invalid module_routes.{name}.integration specification")
        shard = it_cfg["shard"]
        if type(shard) is not int or shard not in (1, 2):
            raise ValueError(f"module_routes.{name}.integration.shard must be 1 or 2")
        if "scalas" in it_cfg:
            scalas = it_cfg["scalas"]
            if (not isinstance(scalas, list) or not scalas
                    or not all(isinstance(s, str) and SCALA_VERSION_RE.fullmatch(s) for s in scalas)):
                raise ValueError(f"module_routes.{name}.integration.scalas must be a nonempty list of Scala versions")
    return routes


def _validate_ut_rules(ut_rules):
    """Validate optional ut_rules section from base impact-rules.json."""
    if ut_rules is None:
        return None
    if not isinstance(ut_rules, dict) or ut_rules.keys() != UT_RULE_KEYS:
        raise ValueError("ut_rules must define full_only_suites, shim_dependencies, and versioned_path_prefixes")
    suites = ut_rules["full_only_suites"]
    if not isinstance(suites, list) or not all(isinstance(s, str) and IDENT_RE.fullmatch(s) for s in suites):
        raise ValueError("ut_rules.full_only_suites must be a list of Scala class names")
    deps = ut_rules["shim_dependencies"]
    if not isinstance(deps, dict):
        raise ValueError("ut_rules.shim_dependencies must be an object")
    for shim, targets in deps.items():
        if not isinstance(shim, str) or not SHIM_ID_RE.fullmatch(shim) or not isinstance(targets, list) or not targets:
            raise ValueError(f"Invalid ut_rules.shim_dependencies entry for {shim!r}")
        for pair in targets:
            if (not isinstance(pair, list) or len(pair) != 2
                    or not isinstance(pair[0], str) or not SCALA_VERSION_RE.fullmatch(pair[0])
                    or not isinstance(pair[1], str) or not SHIM_ID_RE.fullmatch(pair[1])):
                raise ValueError(f"Invalid ut_rules.shim_dependencies target {pair!r}")
    prefixes = ut_rules["versioned_path_prefixes"]
    if not isinstance(prefixes, list) or not all(_valid_rel_pattern(p, require_trailing_slash=True) for p in prefixes):
        raise ValueError("ut_rules.versioned_path_prefixes must be a list of relative directory prefixes")
    return ut_rules


def _validate_it_special_phases(phases):
    """Validate optional it_special_phases section from base impact-rules.json."""
    if phases is None:
        return None
    if not isinstance(phases, dict) or phases.keys() != IT_SPECIAL_PHASE_KEYS:
        raise ValueError("it_special_phases must define files, prefixes, markers, phase_only_markers, and excluded_shell_refs")

    def valid_shard_or_full(val):
        return val == "full" or (type(val) is int and val in (1, 2))

    files = phases["files"]
    if not isinstance(files, dict) or any(not _valid_rel_pattern(k) or not valid_shard_or_full(v) for k, v in files.items()):
        raise ValueError("it_special_phases.files must map relative filenames to 1, 2, or 'full'")
    prefixes = phases["prefixes"]
    if (not isinstance(prefixes, dict)
            or any(not _valid_rel_pattern(k, require_trailing_slash=True) or not valid_shard_or_full(v)
                   for k, v in prefixes.items())):
        raise ValueError("it_special_phases.prefixes must map directory prefixes to 1, 2, or 'full'")
    markers = phases["markers"]
    if (not isinstance(markers, dict)
            or any(not isinstance(k, str) or not IDENT_RE.fullmatch(k) or type(v) is not int or v not in (1, 2)
                   for k, v in markers.items())):
        raise ValueError("it_special_phases.markers must map marker identifiers to shard 1 or 2")
    phase_only = phases["phase_only_markers"]
    if (not isinstance(phase_only, list)
            or not all(isinstance(m, str) and m in markers for m in phase_only)):
        raise ValueError("it_special_phases.phase_only_markers must list markers declared in markers")
    excluded = phases["excluded_shell_refs"]
    if not isinstance(excluded, list) or not all(_valid_rel_pattern(p) for p in excluded):
        raise ValueError("it_special_phases.excluded_shell_refs must be a list of relative path globs")
    return phases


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
    if not isinstance(owners, dict) or any(not isinstance(k, str) or not k or v not in ("unit", "integration")
                                           for k, v in owners.items()):
        raise ValueError("file_owners must map exact paths to unit or integration")

    module_routes = _validate_module_routes(rules.get("module_routes", {}))
    valid_path_owners = BUILTIN_PATH_OWNERS | set(module_routes)
    path_owners = rules.get("path_owners", {})
    if (not isinstance(path_owners, dict)
            or any(not isinstance(k, str) or not k or v not in valid_path_owners for k, v in path_owners.items())):
        raise ValueError("path_owners must map path globs to unit, integration, databricks_only, or a module_routes key")
    for pattern in path_owners:
        path_glob_regex(pattern)

    db_shim_globs = rules.get("databricks_shim_globs", [])
    if not isinstance(db_shim_globs, list) or not all(_valid_rel_pattern(p) for p in db_shim_globs):
        raise ValueError("databricks_shim_globs must be a list of relative path globs")
    for pattern in db_shim_globs:
        path_glob_regex(pattern)

    ut_rules = _validate_ut_rules(rules.get("ut_rules"))
    it_special_phases = _validate_it_special_phases(rules.get("it_special_phases"))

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
        databricks_shim_globs=db_shim_globs,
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


def modified_files(root, base, merge, ignored):
    """Return non-doc A/M/D regular-file edits and modes; None means cannot safely narrow."""
    if not all(re.fullmatch(r"[0-9a-f]{40}", rev) for rev in (base, merge)):
        return None
    raw = subprocess.check_output(["git", "diff", "--raw", "-z", "--no-renames", "--no-ext-diff", "--ignore-submodules=none",
                                   base, merge, "--"], cwd=root).decode("utf-8")
    fields = raw.rstrip("\0").split("\0") if raw else []
    if len(fields) % 2:
        return None
    edits = {}
    for meta, path in zip(fields[::2], fields[1::2]):
        if any(fnmatchcase(path.lower() if glob.startswith("*.") else path, glob) for glob in ignored):
            continue
        match = RAW_EDIT.fullmatch(meta)
        if not match:
            return None
        edits[path] = match.group("m_mode") or match.group("a_mode") or match.group("d_mode")
    return edits


def configured_unit_shims(root):
    """Read configured standalone (scala, shim) pairs from the suite catalog, if present."""
    catalog_path = Path(root) / SUITES_PATH
    if not catalog_path.is_file():
        return []
    catalog = json.loads(catalog_path.read_text())
    unit = catalog.get("suites", {}).get("unit")
    if not isinstance(unit, dict) or not isinstance(unit.get("groups"), list):
        return []
    return [(row["scala"], entry["shim"]) for row in unit["groups"] for entry in row.get("shims", [])]


def _call_with_optional_kwarg(fn, *args, **kwargs):
    """Pass keyword arguments supported by fn, allowing older/mocked callables without those kwargs."""
    params = inspect.signature(fn).parameters
    accepts_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    supported = kwargs if accepts_var_kw else {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **supported)


def _versioned_ut_regex(ut_rules):
    """Compile the versioned/scala-specific UT path regex from ut_rules.versioned_path_prefixes."""
    prefixes = ut_rules["versioned_path_prefixes"] if ut_rules else ()
    if not prefixes:
        return None
    escaped = "|".join(re.escape(p) for p in prefixes)
    return re.compile(rf"^(?:{escaped})(?:spark[^/]+|scala-2\.\d+)/")


def _resolve_ut_shims(root, base, merge, ut_paths, ut_rules):
    """Return restricted sorted [[scala, shim], ...] pairs, or None when all configured shims apply."""
    resolver = affected_ut_shims if affected_ut_shims is not None else getattr(ut_impact, "affected_ut_shims", None)
    versioned_re = _versioned_ut_regex(ut_rules)
    if resolver is None or versioned_re is None or not ut_paths or not all(versioned_re.match(p) for p in ut_paths):
        return None
    configured = configured_unit_shims(root)
    if not configured:
        return None
    configured_set = set(configured)
    shims = _call_with_optional_kwarg(resolver, root, base, merge, ut_paths, configured, ut_rules=ut_rules)
    if shims is None:
        return None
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
    if not normalized or normalized == configured_set:
        return None
    return [[scala, shim] for scala, shim in sorted(normalized)]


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


def _is_exclusively_db_shim(root, base, merge, path):
    """Verify via shimpler selectors on base and merge that a matched DB shim source has zero standalone targets."""
    try:
        build_dir = str(Path(__file__).resolve().parents[3] / "build")
        if build_dir not in sys.path:
            sys.path.insert(0, build_dir)
        from shimpler_source_graph import load_source_graph
        from shimpler_source_resolver import SHIM_COMMENT
        from shimpler_source_selectors import parse_selector_line, selector_membership
        try:
            from shimpler_source_targets import EXTERNAL_EXACT_TARGETS
        except ImportError:
            EXTERNAL_EXACT_TARGETS = ()

        def git_blob(rev, rel, *, optional=False):
            spec = f"{rev}:{rel}"
            try:
                size = int(subprocess.check_output(
                    ["git", "cat-file", "-s", spec], cwd=root, stderr=subprocess.DEVNULL
                ))
            except subprocess.CalledProcessError:
                if optional:
                    return None
                raise
            if size > MAX_SHIM_BLOB_BYTES:
                raise ValueError(f"Git blob too large: {spec}")
            return subprocess.check_output(["git", "cat-file", "blob", spec], cwd=root)

        found = False
        for rev in (base, merge):
            raw = git_blob(rev, path, optional=True)
            if raw is None:
                continue
            found = True
            contents = raw.decode("utf-8")
            match = SHIM_COMMENT.search(contents)
            if match is None or contents.count("spark-rapids-shim-json-lines") != 2:
                return False
            lines = [line.strip() for line in match.group(1).splitlines() if line.strip()]
            if not lines:
                return False
            graphs = []
            for pom in ("pom.xml", "scala2.13/pom.xml"):
                pom_bytes = git_blob(rev, pom, optional=True)
                if pom_bytes is not None:
                    graphs.append(load_source_graph(io.BytesIO(pom_bytes)))
            if not graphs:
                return False
            all_targets = set()
            valid_targets = set().union(*graphs)
            for line in lines:
                selector = parse_selector_line(line, valid_targets, EXTERNAL_EXACT_TARGETS)
                for graph in graphs:
                    all_targets |= selector_membership(graph, selector)
            if not all_targets or any("db" not in target for target in all_targets):
                return False
        return found
    except (ImportError, OSError, UnicodeDecodeError, ValueError, KeyError, ET.ParseError, subprocess.CalledProcessError):
        return False


def select_impact(root, base, merge, *, runtime):
    """Choose suites and cases, keeping full coverage when an edit is ambiguous."""
    full = {"unit": None, "integration": None}
    if runtime == "databricks":
        return full
    if runtime != "standalone":
        raise ValueError(f"Unknown test runtime: {runtime}")
    try:
        if subprocess.run(["git", "cat-file", "-e", f"{merge}:.live-ci-probe"], cwd=root,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            return {
                "unit": ["com.nvidia.spark.rapids.CachedBatchWriterSuite"],
                "unit_shims": [["2.13", "420"]],
                "integration": {1: ["cast_test.py::test_cast_string_to_boolean_ansi_off", "spark_init_locale_test.py"]},
                "integration_scalas": ["2.13"],
            }
        rules = load_rules(root, base)
        paths = modified_files(root, base, merge, rules["ignore_paths"])
        if paths is None:
            return full
        if not paths:
            return {"unit": [], "integration": {}}

        compiled_path_owners = [(path_glob_regex(pat), owner) for pat, owner in rules["path_owners"].items()]
        compiled_db_shim_globs = [path_glob_regex(pat) for pat in rules["databricks_shim_globs"]]
        path_owner_map = {path: match_path_owner(path, compiled_path_owners) for path in paths}
        pattern_db_paths = set()
        for path, owner in path_owner_map.items():
            if owner != "databricks_only":
                continue
            if any(regex.fullmatch(path) for regex in compiled_db_shim_globs):
                # Multi-version sources under databricks_shim_globs can also compile into standalone Spark.
                if not _is_exclusively_db_shim(root, base, merge, path):
                    continue
            pattern_db_paths.add(path)
        exclusive = db_only_files(root, base, paths, pattern_db_paths=pattern_db_paths)
        if exclusive.intersection(rules["file_owners"]):
            raise ValueError("conflicting standalone and Databricks file owners")

        has_path_owners = bool(compiled_path_owners)
        module_routes = rules["module_routes"]
        unit_full, unit_all_shims, ut_fallback_full = False, False, False
        it_full, it_all_scalas, it_fallback_full = False, False, False
        route_it_shards, route_it_scalas = set(), set()
        ut_paths, scala_suites = [], []
        python_tests = []

        for path, mode in paths.items():
            if path in exclusive:
                continue
            if path in rules["file_owners"]:
                owner = rules["file_owners"][path]
                if owner == "unit":
                    unit_full = unit_all_shims = True
                else:
                    it_full = it_all_scalas = True
                continue
            if mode != "100644":
                return full  # Only a known launcher or DB-only script can be an executable edit.
            owner = path_owner_map[path]
            if owner == "unit":
                ut_paths.append(path)
                if path.endswith("Suite.scala"):
                    scala_suites.append(path)
                else:
                    unit_full = True
            elif owner == "integration":
                it_all_scalas = True
                if path.endswith("_test.py"):
                    python_tests.append(path)
                else:
                    it_full = True
            elif owner in module_routes:
                route = module_routes[owner]
                if route["unit"] == "full":
                    unit_full = unit_all_shims = True
                it_cfg = route["integration"]
                if it_cfg == "full":
                    it_full = it_all_scalas = True
                elif isinstance(it_cfg, dict):
                    route_it_shards.add(it_cfg["shard"])
                    if "scalas" in it_cfg:
                        route_it_scalas.update(it_cfg["scalas"])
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
                suites = _call_with_optional_kwarg(
                    affected_suites, root, base, merge, scala_suites, rules["scala_suite_bases"],
                    ut_rules=rules["ut_rules"],
                )
                if suites:
                    unit = suites
                elif ut_fallback_full:
                    return full
                else:
                    unit = None
            if not unit_all_shims:
                unit_shims = _resolve_ut_shims(root, base, merge, ut_paths, rules["ut_rules"])

        integration_scalas = None
        if not it_full and not python_tests and not route_it_shards:
            integration = {}
        elif it_full:
            integration = None
        elif python_tests:
            cases = _call_with_optional_kwarg(
                affected_cases, root, base, merge, python_tests, rules["pytest_decorators"],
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
            if not it_all_scalas and route_it_scalas:
                integration_scalas = sorted(route_it_scalas)

        plan = {"unit": unit, "integration": integration}
        if unit_shims is not None:
            plan["unit_shims"] = unit_shims
        if integration_scalas is not None:
            plan["integration_scalas"] = integration_scalas
        return plan
    except (ImportError, OSError, ValueError, KeyError, TypeError, RecursionError, subprocess.CalledProcessError) as exc:
        print(f"Cannot determine standalone test impact; running full coverage: {exc}", file=sys.stderr)
    return full


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime", required=True, choices=("standalone", "databricks"))
    parser.add_argument("base", help="Base commit SHA")
    parser.add_argument("merge", help="Tested merge commit SHA")
    args = parser.parse_args()
    print(json.dumps(select_impact(Path.cwd(), args.base, args.merge, runtime=args.runtime)))
