# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select standalone ScalaTest suites and UT shims from a complete base-to-merge diff.

Examples (paths relative to tests/src/test/scala/com/nvidia/spark/rapids/):
  OrcScanRetrySuite.scala (edit an assertion) -> ["com.nvidia.spark.rapids.OrcScanRetrySuite"]
  OrcScanSuite.scala and OrcScanRetrySuite.scala (edit assertions in both)
    -> ["com.nvidia.spark.rapids.OrcScanRetrySuite", "com.nvidia.spark.rapids.OrcScanSuite"]
  OrcScanSuite.scala and the root pom.xml -> [] (full workload, not a skip)
"""

from functools import lru_cache
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET


SUITE_PATH = re.compile(r"tests/src/test/scala/((?:[a-zA-Z_]\w*/)+)([A-Z]\w*Suite)\.scala", re.ASCII)
SUITE_NAME = re.compile(r"[A-Za-z_]\w*", re.ASCII)
SCALA_VERSION_SUFFIX = re.compile(r"scala-(2\.12|2\.13)/.+", re.ASCII)
SHIM_SOURCE_SUFFIX = re.compile(
    r"(spark[0-9]{3}[a-z0-9]*)/(java|scala(?:-(2\.12|2\.13))?)/(.+\.(?:scala|java))",
    re.ASCII,
)
UT_RULE_KEYS = frozenset({"full_only_suites", "shim_dependencies", "versioned_path_prefixes"})
POM_FOR_SCALA = {"2.12": "pom.xml", "2.13": "scala2.13/pom.xml"}
LOCAL_RULES_PATH = Path(__file__).resolve().with_name("impact-rules.json")
TRUSTED_BUILD_DIR = Path(__file__).resolve().parents[3] / "build"


def _resolve_ut_rules(ut_rules):
    """Validate explicit ut_rules or load ut_rules from the local impact-rules.json."""
    if ut_rules is None:
        data = json.loads(LOCAL_RULES_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "ut_rules" not in data:
            raise ValueError("Missing ut_rules in local impact-rules.json")
        ut_rules = data["ut_rules"]
    if not isinstance(ut_rules, dict) or not ut_rules.keys() <= UT_RULE_KEYS:
        raise ValueError("Invalid ut_rules structure")

    raw_suites = ut_rules.get("full_only_suites", ())
    if (not isinstance(raw_suites, (list, tuple, set, frozenset))
            or not all(isinstance(s, str) and SUITE_NAME.fullmatch(s) for s in raw_suites)):
        raise ValueError("full_only_suites must be a list of literal suite names")
    full_only_suites = frozenset(raw_suites)

    raw_deps = ut_rules.get("shim_dependencies", {})
    if not isinstance(raw_deps, dict):
        raise ValueError("shim_dependencies must be a mapping")
    shim_dependencies = {}
    for target, pairs in raw_deps.items():
        if not isinstance(target, str) or not target or not isinstance(pairs, (list, tuple)):
            raise ValueError(f"Invalid shim_dependencies entry for {target!r}")
        normalized = []
        for pair in pairs:
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                    or not all(isinstance(v, str) and v for v in pair)):
                raise ValueError(f"Invalid shim_dependencies target pair for {target!r}")
            normalized.append((pair[0], pair[1]))
        shim_dependencies[target] = tuple(normalized)

    raw_prefixes = ut_rules.get("versioned_path_prefixes", ())
    if not isinstance(raw_prefixes, (list, tuple)):
        raise ValueError("versioned_path_prefixes must be a list of path prefixes")
    prefixes = []
    for prefix in raw_prefixes:
        if (not isinstance(prefix, str) or not prefix or not prefix.endswith("/")
                or prefix.startswith("/") or ".." in prefix.split("/")
                or not all(re.fullmatch(r"[A-Za-z0-9_.-]+", seg, re.ASCII) for seg in prefix.rstrip("/").split("/"))):
            raise ValueError(f"Invalid versioned_path_prefixes entry: {prefix!r}")
        prefixes.append(prefix)
    versioned_path_prefixes = tuple(sorted(set(prefixes), key=len, reverse=True))
    return full_only_suites, shim_dependencies, versioned_path_prefixes


@lru_cache(maxsize=1)
def _shimpler_modules():
    """Import shim source graph/resolver helpers from this trusted checkout, never the candidate."""
    build_dir = str(TRUSTED_BUILD_DIR)
    if build_dir not in sys.path:
        sys.path.insert(0, build_dir)
    import shimpler_source_graph
    import shimpler_source_resolver
    import shimpler_source_selectors
    import shimpler_source_targets
    return (
        shimpler_source_graph,
        shimpler_source_resolver,
        shimpler_source_selectors,
        shimpler_source_targets,
    )


def _scan_scala_structure(source):
    """Strip Scala comments/strings and return (top_level_code, all_code), or None if malformed."""
    if r"\u" in source:
        return None
    n = len(source)
    i = 0
    # Stack entries: ("code", depth) | ("interp", depth) | ("str", triple, interp, raw)
    stack = [("code", 0)]
    top_chars = []
    all_chars = []

    def emit(ch):
        all_chars.append(ch)
        if len(stack) == 1 and stack[0] == ("code", 0):
            top_chars.append(ch)
        elif ch == "\n":
            top_chars.append("\n")

    def prev_ident(pos):
        j = pos
        while j > 0 and (source[j - 1].isalnum() or source[j - 1] == "_"):
            j -= 1
        return source[j:pos]

    while i < n:
        kind = stack[-1][0]
        if kind in ("code", "interp"):
            ch = source[i]
            if ch == "/" and i + 1 < n and source[i + 1] == "/":
                i += 2
                while i < n and source[i] != "\n":
                    i += 1
                emit(" ")
                continue
            if ch == "/" and i + 1 < n and source[i + 1] == "*":
                i += 2
                cdepth = 1
                while i < n and cdepth > 0:
                    if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                        cdepth += 1
                        i += 2
                    elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                        cdepth -= 1
                        i += 2
                    else:
                        if source[i] == "\n":
                            emit("\n")
                        i += 1
                if cdepth != 0:
                    return None
                emit(" ")
                continue
            if ch == '"':
                ident = prev_ident(i)
                interp = bool(ident) and (ident[0].isalpha() or ident[0] == "_")
                is_raw = ident == "raw"
                if source[i:i + 3] == '"""':
                    stack.append(("str", True, interp, is_raw))
                    i += 3
                else:
                    stack.append(("str", False, interp, is_raw))
                    i += 1
                emit(" ")
                continue
            if ch == "'":
                if i + 3 < n and source[i + 1] == "\\" and source[i + 3] == "'":
                    i += 4
                    emit(" ")
                    continue
                if i + 2 < n and source[i + 1] not in ("'", "\\", "\n") and source[i + 2] == "'":
                    i += 3
                    emit(" ")
                    continue
                emit(ch)
                i += 1
                continue
            if ch == "`":
                j = i + 1
                while j < n and source[j] not in ("`", "\n"):
                    j += 1
                if j >= n or source[j] != "`":
                    return None
                for c in "__id__":
                    emit(c)
                i = j + 1
                continue
            if ch == "{":
                emit("{")
                stack[-1] = (kind, stack[-1][1] + 1)
                i += 1
                continue
            if ch == "}":
                depth = stack[-1][1]
                if kind == "interp" and depth == 0:
                    stack.pop()
                    emit(" ")
                    i += 1
                    continue
                if depth == 0:
                    return None
                stack[-1] = (kind, depth - 1)
                emit("}")
                i += 1
                continue
            emit(ch)
            i += 1
        else:
            _, triple, interp, is_raw = stack[-1]
            ch = source[i]
            if interp and ch == "$":
                if i + 1 < n and source[i + 1] == "$":
                    i += 2
                    continue
                if i + 1 < n and source[i + 1] == "{":
                    stack.append(("interp", 0))
                    i += 2
                    continue
            if triple:
                if source[i:i + 3] == '"""':
                    i += 3
                    while i < n and source[i] == '"':
                        i += 1
                    stack.pop()
                    continue
                if ch == "\n":
                    emit("\n")
                i += 1
            else:
                if ch == "\n":
                    return None
                if not is_raw and ch == "\\":
                    if i + 1 >= n:
                        return None
                    i += 2
                    continue
                if ch == '"':
                    stack.pop()
                    i += 1
                    continue
                i += 1
    if stack != [("code", 0)]:
        return None
    return "".join(top_chars), "".join(all_chars)


def suite_header(source, package, name, bases):
    """Return the header of a single targetable ScalaTest suite, or None for an unrecognized file shape."""
    scanned = _scan_scala_structure(source)
    if scanned is None:
        return None
    top_code, all_code = scanned
    # Only the suite class may exist at top level; inner helper types inside its body are allowed.
    if (re.findall(r"\b(?:package|class|object|trait)\b", top_code) != ["package", "class"]
            or not re.search(rf"^[ \t]*package {re.escape(package)}[ \t]*$", top_code, re.MULTILINE)
            or "@" in top_code
            or re.search(
                r"\b(?:DoNotDiscover|nestedSuites|WrapWith|RunWith|Suites)\b|"
                r"@[ \t]*(?:Test|ParameterizedTest|RepeatedTest)\b",
                all_code,
            )):
        return None
    declaration = re.search(
        rf"^[ \t]*(?:final[ \t]+)?class[ \t]+{re.escape(name)}\s+extends\s+([A-Za-z_]\w*)"
        r"(?:\s+with\s+[A-Za-z_]\w*)*\s*\{",
        top_code,
        re.MULTILINE,
    )
    if (not declaration
            or declaration[1] not in bases
            or not re.fullmatch(r"\s*\}\s*", top_code[declaration.end():])
            or not re.search(r"^\s+test\w*\(", all_code, re.MULTILINE)):
        return None
    return f"package {package}\n" + " ".join(declaration.group(0).split())


def _ls_tree_entry(root, rev, path):
    """Return (mode, blob_oid) for a path at rev, or None if absent."""
    raw = subprocess.check_output(["git", "ls-tree", "-z", rev, "--", path], cwd=root)
    if not raw:
        return None
    entries = raw.rstrip(b"\0").split(b"\0")
    if len(entries) != 1:
        return None
    meta, entry_path = entries[0].split(b"\t", 1)
    if entry_path.decode("utf-8") != path:
        return None
    mode, obj_type, oid = meta.decode("ascii").split(" ")
    if obj_type != "blob":
        return None
    return mode, oid


def affected_suites(root, base, merge, paths, bases, *, ut_rules=None):
    """Return sorted leaf suite FQCNs. An empty list means run the full plan, never skip."""
    def git(*args):
        """Read UTF-8 Git output for the suite comparison."""
        return subprocess.check_output(["git", *args], cwd=root).decode("utf-8")

    if not paths:
        return []
    suites = []
    try:
        full_only_suites, _, _ = _resolve_ut_rules(ut_rules)
        for rev in (base, merge):
            subprocess.check_output(
                ["git", "rev-parse", "--verify", "-q", f"{rev}^{{commit}}"],
                cwd=root,
                stderr=subprocess.DEVNULL,
            )
        for path in paths:
            match = SUITE_PATH.fullmatch(path)
            if not match:
                return []
            package, name = match[1][:-1].replace("/", "."), match[2]
            if name in full_only_suites:
                return []
            merge_entry = _ls_tree_entry(root, merge, path)
            if merge_entry is None or merge_entry[0] != "100644":
                return []  # Deletions or non-regular files keep full UT coverage.
            new = suite_header(git("show", f"{merge}:{path}"), package, name, bases)
            if new is None:
                return []
            base_entry = _ls_tree_entry(root, base, path)
            if base_entry is not None:
                if base_entry[0] != "100644":
                    return []
                old = suite_header(git("show", f"{base}:{path}"), package, name, bases)
                if old is None or old != new:
                    return []
            # Include runtime scripts/config: e.g. filecache-enabled and locale-specific invocations.
            # This module's examples and human-readable docs are not suite consumers.
            refs = subprocess.run(["git", "grep", "-q", "-I", "-F", "-w", "-e", name, base, merge, "--",
                                   f":(exclude){path}", ":(exclude).github/workflows/gpu-ci/ut_impact.py",
                                   ":(exclude)*.md", ":(exclude)*.rst", ":(exclude)*.adoc"], cwd=root)
            if refs.returncode != 1:  # A reference or a failed lookup keeps full coverage.
                return []
            suites.append(f"{package}.{name}")
    except (OSError, UnicodeError, ValueError, TypeError, subprocess.CalledProcessError):
        return []
    return sorted(set(suites))


def _load_pom_graphs(root, rev, needed_scalas, graph_mod):
    """Load shim source graphs from pom.xml / scala2.13/pom.xml at rev."""
    graphs = {}
    for scala, pom_rel in POM_FOR_SCALA.items():
        entry = _ls_tree_entry(root, rev, pom_rel)
        if entry is None:
            if scala in needed_scalas:
                raise ValueError(f"Missing {pom_rel} at {rev}")
            continue
        raw = subprocess.check_output(["git", "show", f"{rev}:{pom_rel}"], cwd=root)
        graphs[scala] = graph_mod.load_source_graph(io.BytesIO(raw))
    if len(graphs) > 1:
        g212, g213 = graphs["2.12"], graphs["2.13"]
        for target in set(g212).intersection(g213):
            if graph_mod.source_lineage(g212, target) != graph_mod.source_lineage(g213, target):
                raise ValueError(f"Different source parents for {target} across Scala trees")
    return graphs


def _parse_git_variant(root, rev, physical, logical, valid_targets, resolver_mod, selectors_mod, targets_mod):
    """Parse one annotated shim variant directly from a Git blob."""
    contents = subprocess.check_output(["git", "show", f"{rev}:{physical}"], cwd=root).decode("utf-8")
    match = resolver_mod.SHIM_COMMENT.search(contents)
    if match is None:
        raise ValueError(f"Unannotated shim source: {physical}")
    if contents.count("spark-rapids-shim-json-lines") != 2:
        raise ValueError(f"Malformed shim selector block in {physical}")
    lines = [line.strip() for line in match.group(1).splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Empty shim selector block in {physical}")
    selectors = tuple(
        selectors_mod.parse_selector_line(line, valid_targets, targets_mod.EXTERNAL_EXACT_TARGETS)
        for line in lines
    )
    if resolver_mod._has_versioned_path(logical) and any(s.kind != "exact" for s in selectors):
        raise ValueError(f"{physical}: versioned source paths require carryForward none")
    anchors = [min(selector.targets) for selector in selectors]
    if anchors != sorted(set(anchors)):
        raise ValueError(f"{physical}: shim selectors must be unique and sorted")
    return resolver_mod.SourceVariant(logical, physical, selectors)


def _list_test_blobs(root, rev, prefix):
    """Return {repo_path: blob_oid} for regular files under a versioned test prefix at rev."""
    raw = subprocess.check_output(["git", "ls-tree", "-r", "-z", rev, "--", prefix.rstrip("/")], cwd=root)
    blobs = {}
    if not raw:
        return blobs
    for record in raw.rstrip(b"\0").split(b"\0"):
        meta, path_bytes = record.split(b"\t", 1)
        mode, obj_type, oid = meta.decode("ascii").split(" ")
        if obj_type == "blob" and mode in ("100644", "100755"):
            blobs[path_bytes.decode("utf-8")] = oid
    return blobs


def affected_ut_shims(root, base, merge, paths, configured_shims, *, ut_rules=None):
    """Map versioned UT shim edits to exact (scala, shim) tuples from configured_shims, or None for full UT."""
    configured = {(str(scala), str(shim)) for scala, shim in configured_shims}
    if not paths or not configured:
        return None
    try:
        _, shim_dependencies, versioned_path_prefixes = _resolve_ut_rules(ut_rules)
        if not versioned_path_prefixes:
            return None
        graph_mod, resolver_mod, selectors_mod, targets_mod = _shimpler_modules()
        needed_scalas = {scala for scala, _ in configured}
        graphs = {}
        valid_targets = {}
        for rev in (base, merge):
            subprocess.check_output(
                ["git", "rev-parse", "--verify", "-q", f"{rev}^{{commit}}"],
                cwd=root,
                stderr=subprocess.DEVNULL,
            )
            graphs[rev] = _load_pom_graphs(root, rev, needed_scalas, graph_mod)
            valid_targets[rev] = set().union(*(g.keys() for g in graphs[rev].values()))

        tree_cache = {}
        selected = set()

        for path in paths:
            prefix = next((p for p in versioned_path_prefixes if path.startswith(p)), None)
            if prefix is None:
                return None
            rest = path[len(prefix):]

            scala_match = SCALA_VERSION_SUFFIX.fullmatch(rest)
            if scala_match:
                matched = {(s, v) for s, v in configured if s == scala_match[1]}
                if not matched:
                    return None
                selected.update(matched)
                continue

            shim_match = SHIM_SOURCE_SUFFIX.fullmatch(rest)
            if not shim_match:
                return None

            _owner, language, forced_scala, rel = shim_match.groups()
            logical = f"src/test/{language}/{rel}"
            sibling_re = re.compile(
                rf"^{re.escape(prefix)}spark[0-9]{{3}}[a-z0-9]*/{re.escape(language)}/{re.escape(rel)}$",
                re.ASCII,
            )
            variants = {}
            blob_oids = {}
            for rev in (base, merge):
                key = (rev, prefix)
                if key not in tree_cache:
                    tree_cache[key] = _list_test_blobs(root, rev, prefix)
                prefix_blobs = tree_cache[key]
                siblings = sorted(p for p in prefix_blobs if sibling_re.fullmatch(p))
                blob_oids[rev] = {p: prefix_blobs[p] for p in siblings}
                variants[rev] = [
                    _parse_git_variant(
                        root, rev, phys, logical, valid_targets[rev],
                        resolver_mod, selectors_mod, targets_mod,
                    )
                    for phys in siblings
                ]

            scalas = (forced_scala,) if forced_scala else tuple(sorted(needed_scalas))
            affected_targets = set()
            for scala in scalas:
                g_base = graphs[base].get(scala, {})
                g_merge = graphs[merge].get(scala, {})
                for target in set(g_base) | set(g_merge):
                    sel_base = (resolver_mod.resolve_sources(g_base, variants[base], target).get(logical)
                                if target in g_base else None)
                    sel_merge = (resolver_mod.resolve_sources(g_merge, variants[merge], target).get(logical)
                                 if target in g_merge else None)
                    id_base = None if sel_base is None else (sel_base.physical_path, blob_oids[base][sel_base.physical_path])
                    id_merge = None if sel_merge is None else (sel_merge.physical_path, blob_oids[merge][sel_merge.physical_path])
                    if id_base != id_merge:
                        affected_targets.add((scala, target))

            matched = affected_targets & configured
            if not matched:
                return None  # Unrepresented shim (e.g. 500/421/411-only/DB) or no-op fails safe to full UT.
            for _scala, target in affected_targets:
                for dep_pair in shim_dependencies.get(target, ()):
                    if dep_pair in configured:
                        matched.add(dep_pair)
            selected.update(matched)

        return sorted(selected) if selected else None
    except (ImportError, OSError, UnicodeError, ValueError, KeyError, TypeError, ET.ParseError, subprocess.CalledProcessError):
        return None
