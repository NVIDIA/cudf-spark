# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared Git, shimpler, ignore-glob, and impact-rule helpers for GPU CI selectors."""

from fnmatch import fnmatchcase
from functools import lru_cache
import io
import json
from pathlib import Path
import re
import subprocess
import sys


MAX_BLOB_BYTES = 1024 * 1024
TRUSTED_BUILD_DIR = Path(__file__).resolve().parents[3] / "build"

UT_RULE_REQUIRED_KEYS = frozenset({"full_only_suites", "shim_dependencies", "versioned_path_prefixes"})
UT_RULE_OPTIONAL_KEYS = frozenset({"scala_suite_mixins", "shared_suite_roots"})
IT_SPECIAL_PHASE_KEYS = frozenset({"files", "prefixes", "markers", "phase_only_markers", "excluded_shell_refs"})

IDENT_RE = re.compile(r"[A-Za-z_]\w*", re.ASCII)
SCALA_VERSION_RE = re.compile(r"[0-9]+\.[0-9]+", re.ASCII)
SHIM_ID_RE = re.compile(r"[0-9]+[a-z0-9]*", re.ASCII)
PREFIX_SEG_RE = re.compile(r"[A-Za-z0-9_.-]+", re.ASCII)
REL_TEST_FILE_RE = re.compile(r"(?:[a-z0-9_]+/)*[a-z0-9_]+_test\.py", re.ASCII)
IT_PREFIX_RE = re.compile(r"(?:[a-z0-9_]+/)+", re.ASCII)


def git_blob_oid(root, rev, path):
    """Return the Git object ID for rev:path without honoring replace refs, or None when absent."""
    try:
        oid = subprocess.check_output(
            ["git", "--no-replace-objects", "rev-parse", "--verify", "-q", f"{rev}:{path}"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            timeout=30,
        ).decode("ascii").strip()
    except subprocess.CalledProcessError:
        return None
    return oid if re.fullmatch(r"[0-9a-f]{40}", oid) else None


def read_git_blob(root, rev, path, *, optional=False, max_bytes=MAX_BLOB_BYTES):
    """Read a bounded Git blob at rev:path without honoring replace refs."""
    spec = f"{rev}:{path}"
    try:
        size = int(subprocess.check_output(
            ["git", "--no-replace-objects", "cat-file", "-s", spec],
            cwd=root,
            stderr=subprocess.DEVNULL,
            timeout=30,
        ))
    except subprocess.CalledProcessError:
        if optional:
            return None
        raise
    if size > max_bytes:
        raise ValueError(f"Git blob too large: {spec}")
    return subprocess.check_output(
        ["git", "--no-replace-objects", "cat-file", "blob", spec],
        cwd=root,
        timeout=30,
    )


@lru_cache(maxsize=1)
def load_shimpler_modules():
    """Import shim source graph/resolver/selector helpers from this trusted checkout."""
    build_dir = str(TRUSTED_BUILD_DIR)
    if build_dir not in sys.path:
        sys.path.insert(0, build_dir)
    import shimpler_source_graph
    import shimpler_source_resolver
    import shimpler_source_selectors
    try:
        from shimpler_source_targets import EXTERNAL_EXACT_TARGETS
    except ImportError:
        EXTERNAL_EXACT_TARGETS = ()
    return (
        shimpler_source_graph,
        shimpler_source_resolver,
        shimpler_source_selectors,
        tuple(EXTERNAL_EXACT_TARGETS),
    )


def load_pom_graph(root, rev, pom_path, cache=None, *, optional=False):
    """Load a POM shimpler source graph at rev, caching by (pom_blob_oid,) when cache is provided."""
    key = None
    if cache is not None:
        oid = git_blob_oid(root, rev, pom_path)
        if oid is None:
            if optional:
                return None
            raise ValueError(f"Missing {pom_path} at {rev}")
        key = (oid,)
        if key in cache:
            return cache[key]
    raw = read_git_blob(root, rev, pom_path, optional=optional)
    if raw is None:
        return None
    graph_mod, _, _, _ = load_shimpler_modules()
    graph = graph_mod.load_source_graph(io.BytesIO(raw))
    if key is not None:
        cache[key] = graph
    return graph


def parse_shim_selectors(contents, valid_targets, resolver_mod, selectors_mod, external_targets):
    """Parse shimpler selector lines from a source header, returning a tuple or None when invalid."""
    match = resolver_mod.SHIM_COMMENT.search(contents)
    if match is None or contents.count("spark-rapids-shim-json-lines") != 2:
        return None
    lines = [line.strip() for line in match.group(1).splitlines() if line.strip()]
    if not lines:
        return None
    try:
        return tuple(
            selectors_mod.parse_selector_line(line, valid_targets, external_targets)
            for line in lines
        )
    except (ValueError, json.JSONDecodeError):
        return None


def matches_ignore(path, ignored):
    """Return whether a repo-relative path matches any shared ignore_paths glob."""
    return any(fnmatchcase(path.lower() if glob.startswith("*.") else path, glob) for glob in ignored)


def valid_rel_pattern(pattern, *, require_trailing_slash=False):
    """Check a non-empty relative path/glob without leading '/' or '..' segments."""
    if not isinstance(pattern, str) or not pattern or pattern.startswith("/") or ".." in pattern.split("/"):
        return False
    return not require_trailing_slash or pattern.endswith("/")


def validate_ut_rules(ut_rules):
    """Validate and normalize the ut_rules section of impact-rules.json."""
    if (not isinstance(ut_rules, dict) or not UT_RULE_REQUIRED_KEYS.issubset(ut_rules)
            or not ut_rules.keys() <= (UT_RULE_REQUIRED_KEYS | UT_RULE_OPTIONAL_KEYS)):
        raise ValueError("ut_rules must define full_only_suites, shim_dependencies, and versioned_path_prefixes")

    suites = ut_rules["full_only_suites"]
    if not isinstance(suites, list) or not all(isinstance(s, str) and IDENT_RE.fullmatch(s) for s in suites):
        raise ValueError("ut_rules.full_only_suites must be a list of Scala class names")

    deps = ut_rules["shim_dependencies"]
    if not isinstance(deps, dict):
        raise ValueError("ut_rules.shim_dependencies must be an object")
    normalized_deps = {}
    for shim, targets in deps.items():
        if not isinstance(shim, str) or not SHIM_ID_RE.fullmatch(shim) or not isinstance(targets, list) or not targets:
            raise ValueError(f"Invalid ut_rules.shim_dependencies entry for {shim!r}")
        normalized_pairs = []
        for pair in targets:
            if (not isinstance(pair, list) or len(pair) != 2
                    or not isinstance(pair[0], str) or not SCALA_VERSION_RE.fullmatch(pair[0])
                    or not isinstance(pair[1], str) or not SHIM_ID_RE.fullmatch(pair[1])):
                raise ValueError(f"Invalid ut_rules.shim_dependencies target {pair!r}")
            normalized_pairs.append([pair[0], pair[1]])
        normalized_deps[shim] = normalized_pairs

    prefixes = ut_rules["versioned_path_prefixes"]
    if not isinstance(prefixes, list):
        raise ValueError("ut_rules.versioned_path_prefixes must be a list of relative directory prefixes")
    for prefix in prefixes:
        if (not valid_rel_pattern(prefix, require_trailing_slash=True)
                or not all(PREFIX_SEG_RE.fullmatch(seg) for seg in prefix.rstrip("/").split("/"))):
            raise ValueError(f"Invalid ut_rules.versioned_path_prefixes entry: {prefix!r}")

    # These Maven roots are compiled on every standalone shim. Never let versioned
    # sources bypass base/merge Shimpler resolution.
    shared = ut_rules.get("shared_suite_roots", [])
    if not isinstance(shared, list) or not all(
            isinstance(root, str) and re.fullmatch(r"tests/src/test/(?!spark\d|scala-)[\w-]+/scala/", root, re.ASCII)
            for root in shared):
        raise ValueError("ut_rules.shared_suite_roots must list unversioned Scala source directories")

    mixins = ut_rules.get("scala_suite_mixins", [])
    if not isinstance(mixins, list) or not all(isinstance(m, str) and IDENT_RE.fullmatch(m) for m in mixins):
        raise ValueError("ut_rules.scala_suite_mixins must be a list of Scala trait names")

    return {
        "full_only_suites": list(suites),
        "shim_dependencies": normalized_deps,
        "versioned_path_prefixes": list(prefixes),
        "shared_suite_roots": list(shared),
        "scala_suite_mixins": list(mixins),
    }


def validate_it_special_phases(special_phases):
    """Validate and normalize the it_special_phases section of impact-rules.json."""
    if not isinstance(special_phases, dict) or special_phases.keys() != IT_SPECIAL_PHASE_KEYS:
        raise ValueError(
            "it_special_phases must define files, prefixes, markers, phase_only_markers, and excluded_shell_refs"
        )

    def valid_shard_or_full(val):
        return val == "full" or (type(val) is int and val in (1, 2))

    files = special_phases["files"]
    if (not isinstance(files, dict)
            or any(not isinstance(k, str) or not REL_TEST_FILE_RE.fullmatch(k) or not valid_shard_or_full(v)
                   for k, v in files.items())):
        raise ValueError("it_special_phases.files must map relative test filenames to 1, 2, or 'full'")

    prefixes = special_phases["prefixes"]
    if (not isinstance(prefixes, dict)
            or any(not isinstance(k, str) or not IT_PREFIX_RE.fullmatch(k) or not valid_shard_or_full(v)
                   for k, v in prefixes.items())):
        raise ValueError("it_special_phases.prefixes must map relative directory prefixes to 1, 2, or 'full'")

    markers = special_phases["markers"]
    if (not isinstance(markers, dict)
            or any(not isinstance(k, str) or not IDENT_RE.fullmatch(k) or type(v) is not int or v not in (1, 2)
                   for k, v in markers.items())):
        raise ValueError("it_special_phases.markers must map marker identifiers to shard 1 or 2")

    phase_only = special_phases["phase_only_markers"]
    if not isinstance(phase_only, list) or not all(isinstance(m, str) and m in markers for m in phase_only):
        raise ValueError("it_special_phases.phase_only_markers must list markers declared in markers")

    excluded = special_phases["excluded_shell_refs"]
    if (not isinstance(excluded, list)
            or any(not valid_rel_pattern(p) or p.startswith(("-", ":(")) for p in excluded)):
        raise ValueError("it_special_phases.excluded_shell_refs must be a list of relative path globs")

    return {
        "files": dict(files),
        "prefixes": dict(prefixes),
        "markers": dict(markers),
        "phase_only_markers": list(phase_only),
        "excluded_shell_refs": list(excluded),
    }
