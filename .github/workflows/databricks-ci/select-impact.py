# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan Databricks CI from authenticated PR metadata and Git objects.

Examples: README.md -> skip; delta-lake/common/Foo.scala -> DELTA_LAKE_ONLY on all DBRs;
delta-lake/delta-spark410db183/Foo.scala -> DELTA_LAKE_ONLY on DBR 18.3;
sql-plugin/src/main/spark410db183/Bar.scala (carryForward=none for 410db183) -> CI_PART1/2 on DBR 18.3;
README.md + [databricks] -> full run; [skip ci] + [databricks] -> skip.
"""

import argparse
import ast
from fnmatch import fnmatchcase
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE.parents[2] / "build"
for _path in (str(HERE), str(BUILD_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from runtimes import PROVIDER
from shimpler_source_graph import load_source_graph
from shimpler_source_resolver import SHIM_COMMENT
from shimpler_source_selectors import parse_selector_line, selector_membership
try:
    from shimpler_source_targets import EXTERNAL_EXACT_TARGETS
except ImportError:
    EXTERNAL_EXACT_TARGETS = ()

DEFAULT_MODES = ["CI_PART1", "CI_PART2"]
DELTA_MODES = ["DELTA_LAKE_ONLY"]
PURE_DELTA_DIR = re.compile(r"^(?:scala2\.13/)?delta-lake/")
PURE_DELTA_TEST = re.compile(
    r"^integration_tests/src/main/python/delta_(?:lake[^/]*|variant_shredding|zorder)_test\.py$"
)
# Unmarked utility tests do not run under `pytest -m delta_lake --delta_lake`.
EXCLUDED_DELTA_TESTS = frozenset({"integration_tests/src/main/python/delta_lake_utils_test.py"})
DB_SHIM_FILE = re.compile(r"^sql-plugin/src/main/spark([0-9]+db[0-9]*)/.*\.(?:scala|java)$")
DB_DELTA_FILE = re.compile(r"^(?:scala2\.13/)?delta-lake/delta-spark([0-9]+db[0-9]*)/")
MAX_BLOB_BYTES = 1024 * 1024
DELTA_MARKERS = frozenset({"delta_lake", "pytest.mark.delta_lake"})


def _load_cluster_rules(git=None, base=None):
    """Read cluster path rules and shared GPU ignore globs, enforcing target-branch policy when available."""
    rules = json.loads((HERE / "paths.json").read_text())["cluster"]
    patterns, exclusive = list(rules["include_regex"]), list(rules["exclusive_files"])
    ignored = list(json.loads((HERE.parent / "gpu-ci/impact-rules.json").read_text())["ignore_paths"])
    if not (isinstance(patterns, list) and patterns and isinstance(exclusive, list) and isinstance(ignored, list)
            and all(isinstance(s, str) and s for s in patterns + exclusive + ignored)):
        raise ValueError("Invalid GPU ignore paths or Databricks cluster rules")
    if git is not None and base is not None:
        base_rules_raw = _read_blob(git, base, ".github/workflows/gpu-ci/impact-rules.json", optional=True)
        if base_rules_raw is not None:
            base_ignored = json.loads(base_rules_raw).get("ignore_paths")
            if not (isinstance(base_ignored, list) and all(isinstance(s, str) and s for s in base_ignored)):
                raise ValueError("Invalid base GPU ignore paths")
            # A PR must not suppress Databricks selection by broadening ignore_paths on its own head.
            base_ignored_set = set(base_ignored)
            ignored = [glob for glob in ignored if glob in base_ignored_set]
        base_paths_raw = _read_blob(git, base, ".github/workflows/databricks-ci/paths.json", optional=True)
        if base_paths_raw is not None:
            base_cluster = json.loads(base_paths_raw).get("cluster", {})
            base_patterns = base_cluster.get("include_regex")
            base_exclusive = base_cluster.get("exclusive_files")
            if not (isinstance(base_patterns, list) and base_patterns and isinstance(base_exclusive, list)
                    and all(isinstance(s, str) and s for s in base_patterns + base_exclusive)):
                raise ValueError("Invalid base Databricks cluster rules")
            # Preserve every trigger rule present on base so a PR cannot remove coverage from itself.
            patterns = list(dict.fromkeys([*base_patterns, *patterns]))
            exclusive = list(dict.fromkeys([*base_exclusive, *exclusive]))
    return patterns, exclusive, ignored


def _non_ignored_paths(paths, ignored):
    """Filter out documentation and image paths matching the shared ignore globs."""
    result = []
    for path in map(os.fsdecode, paths):
        # Only filename extensions are case-insensitive; Git directory names are literal.
        if any(fnmatchcase(path.lower() if glob.startswith("*.") else path, glob) for glob in ignored):
            continue
        result.append(path)
    return result


def cluster_impact(paths, *, git=None, base=None):
    """Decide whether the non-documentation paths need a Databricks cluster."""
    patterns, exclusive, ignored = _load_cluster_rules(git, base)
    match = re.compile("|".join(f"(?:{p})" for p in patterns), re.DOTALL)
    for path in _non_ignored_paths(paths, ignored):
        if path in exclusive or match.search(path):
            return True
    return False


def _expr_is_delta_marker(node):
    """Check whether an AST decorator or pytestmark element denotes @delta_lake."""
    target = node.func if isinstance(node, ast.Call) else node
    try:
        return ast.unparse(target) in DELTA_MARKERS
    except Exception:
        return False


def _pytestmark_has_delta_lake(tree):
    """Return True if module-level pytestmark unambiguously applies delta_lake to all tests."""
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
            marked = any(_expr_is_delta_marker(el) for el in elems)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "pytestmark":
            val = stmt.value
            elems = val.elts if isinstance(val, (ast.List, ast.Tuple)) else [val]
            if any(_expr_is_delta_marker(el) for el in elems):
                marked = True
    return marked


def _all_tests_marked_delta_lake(git, base, merge, path):
    """Verify via AST on both base and merge that every test in path executes under `-m delta_lake`."""
    found = False
    for rev in (base, merge):
        raw = _read_blob(git, rev, path, optional=True)
        if raw is None:
            continue
        found = True
        try:
            tree = ast.parse(raw.decode("utf-8"))
        except (SyntaxError, UnicodeDecodeError, RecursionError):
            return False
        if _pytestmark_has_delta_lake(tree):
            continue
        saw_test = False
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                saw_test = True
                if not any(_expr_is_delta_marker(d) for d in node.decorator_list):
                    return False
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                class_marked = any(_expr_is_delta_marker(d) for d in node.decorator_list)
                for member in node.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith("test_"):
                        saw_test = True
                        if not class_marked and not any(_expr_is_delta_marker(d) for d in member.decorator_list):
                            return False
        if not saw_test:
            return False
    return found


def _is_pure_delta(git, base, merge, path):
    """Return whether a path is exclusively Delta Lake code or a fully @delta_lake-marked test."""
    if PURE_DELTA_DIR.match(path):
        return True
    if PURE_DELTA_TEST.fullmatch(path) and path not in EXCLUDED_DELTA_TESTS:
        return _all_tests_marked_delta_lake(git, base, merge, path)
    return False


def _select_modes(git, base, merge, non_ignored):
    """Narrow to DELTA_LAKE_ONLY only when every non-ignored changed file is pure Delta-only."""
    if non_ignored and all(_is_pure_delta(git, base, merge, path) for path in non_ignored):
        return list(DELTA_MODES)
    return list(DEFAULT_MODES)


def _read_blob(git, rev, path, *, optional=False):
    """Read a bounded Git blob at rev:path, returning None when optional and absent."""
    spec = f"{rev}:{path}"
    try:
        size = int(git("cat-file", "-s", spec, quiet=optional))
    except subprocess.CalledProcessError:
        if optional:
            return None
        raise
    if size > MAX_BLOB_BYTES:
        raise ValueError(f"Git blob too large: {spec}")
    return git("cat-file", "blob", spec)


def _db_profile_metadata(git, rev):
    """Load the shimpler source graph and active non-SNAPSHOT DBR profiles at rev."""
    pom_bytes = _read_blob(git, rev, "scala2.13/pom.xml")
    graph = load_source_graph(io.BytesIO(pom_bytes))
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
        matches = PROVIDER.findall(_read_blob(git, rev, provider).decode("utf-8"))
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


def _select_runtimes(git, base, merge, non_ignored):
    """Narrow to affected DBRs when every non-ignored file targets exact DBR shim/delta profiles."""
    if not non_ignored or not all(DB_SHIM_FILE.match(p) or DB_DELTA_FILE.match(p) for p in non_ignored):
        return None
    try:
        base_graph, base_shims, base_modules = _db_profile_metadata(git, base)
        merge_graph, merge_shims, merge_modules = _db_profile_metadata(git, merge)
        if not merge_shims or base_shims != merge_shims or len(merge_shims) < 2:
            return None
        active_shims = set(merge_shims)
        affected = set()
        delta_poms = {}
        for path in non_ignored:
            if DB_SHIM_FILE.match(path):
                file_shims = set()
                found = False
                for rev, graph in ((base, base_graph), (merge, merge_graph)):
                    raw = _read_blob(git, rev, path, optional=True)
                    if raw is None:
                        continue
                    found = True
                    contents = raw.decode("utf-8")
                    match = SHIM_COMMENT.search(contents)
                    if match is None or contents.count("spark-rapids-shim-json-lines") != 2:
                        return None
                    lines = [line.strip() for line in match.group(1).splitlines() if line.strip()]
                    if not lines:
                        return None
                    for line in lines:
                        selector = parse_selector_line(line, graph, EXTERNAL_EXACT_TARGETS)
                        matched = selector_membership(graph, selector) & active_shims
                        if matched:
                            if selector.kind != "exact" or any(graph[target] is not None for target in matched):
                                return None
                            file_shims |= matched
                if not found or not file_shims:
                    return None
                affected.update(merge_shims[shim] for shim in file_shims)
            else:
                shim = DB_DELTA_FILE.match(path)[1]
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
                            pom_213 = _read_blob(
                                git, rev, f"scala2.13/delta-lake/delta-spark{other}/pom.xml", optional=True
                            )
                            pom_root = _read_blob(
                                git, rev, f"delta-lake/delta-spark{other}/pom.xml", optional=True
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
    except (ImportError, OSError, UnicodeDecodeError, ValueError, KeyError, ET.ParseError, subprocess.SubprocessError):
        return None


def select(repo, base, head, merge, title):
    """Verify the merge parents, then apply title overrides before changed-path rules."""
    if not all(re.fullmatch(r"[0-9a-f]{40}", rev) for rev in (base, head, merge)):
        raise ValueError("Expected full PR base, head and merge commit SHAs")
    if not title.strip():
        raise ValueError("Missing authenticated PR title")

    def git(*args, quiet=False):
        """Read the requested objects without honoring local Git replacement refs."""
        kwargs = {"timeout": 30}
        if quiet:
            kwargs["stderr"] = subprocess.DEVNULL
        return subprocess.check_output(["git", "--no-replace-objects", "-C", str(repo), *args], **kwargs)

    # Even a skip must be for the currently authorized head merged into its exact base.
    lineage = git("rev-list", "--no-walk", "--parents", merge, "--").decode("ascii").split()
    if lineage != [merge, base, head]:
        raise ValueError("Test merge parents do not match the authorized PR base and head")

    modes = list(DEFAULT_MODES)
    runtimes = None
    title = title.lower()
    if "[skip ci]" in title:
        run, reason = False, "skip-ci-title"
    elif "[databricks]" in title:
        run, reason = True, "databricks-title"
    else:
        try:
            diff = git("diff", "--name-only", "-z", "--no-renames", "--no-ext-diff",
                       "--no-textconv", "--ignore-submodules=none", base, merge, "--")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            run, reason = True, "changed-paths-unavailable"
        else:
            paths = diff.rstrip(b"\0").split(b"\0") if diff else []
            run = cluster_impact(paths, git=git, base=base)
            reason = "databricks-path" if run else "no-databricks-impact"
            if run:
                _, _, ignored = _load_cluster_rules(git, base)
                non_ignored = _non_ignored_paths(paths, ignored)
                modes = _select_modes(git, base, merge, non_ignored)
                runtimes = _select_runtimes(git, base, merge, non_ignored)

    return {
        "run": run,
        "reduced_it": "[reduced-it]" in title,
        "reason": reason,
        "modes": modes,
        "runtimes": runtimes,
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
