# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select standalone ScalaTest suites and UT shims from a complete base-to-merge diff.

Examples (paths relative to tests/src/test/scala/com/nvidia/spark/rapids/):
  OrcScanRetrySuite.scala (edit an assertion) -> ["com.nvidia.spark.rapids.OrcScanRetrySuite"]
  OrcScanSuite.scala and OrcScanRetrySuite.scala (edit assertions in both)
    -> ["com.nvidia.spark.rapids.OrcScanRetrySuite", "com.nvidia.spark.rapids.OrcScanSuite"]
  OrcScanSuite.scala and the root pom.xml -> [] (full workload, not a skip)
"""

import json
from pathlib import Path
import re
import subprocess
import sys

from impact_common import (
    load_pom_graph,
    load_shimpler_modules,
    parse_shim_selectors,
    read_git_blob,
    validate_ut_rules,
)


SUITE_SUFFIX = r"((?:[a-zA-Z_]\w*/)+)([A-Z]\w*Suite)\.scala"
VERSIONED_SUITE_PATH = re.compile(
    r"tests/src/test/(?:scala-(?:2\.12|2\.13)|spark[0-9]{3}[a-z0-9]*/scala(?:-(?:2\.12|2\.13))?)/" + SUITE_SUFFIX,
    re.ASCII,
)
RAPIDS_TEST_SETTINGS_PATH = re.compile(
    r"tests/src/test/spark[0-9]{3}[a-z0-9]*/scala/org/apache/spark/sql/rapids/utils/RapidsTestSettings\.scala",
    re.ASCII,
)
SCALA_VERSION_SUFFIX = re.compile(r"scala-(2\.12|2\.13)/.+", re.ASCII)
SHIM_SOURCE_SUFFIX = re.compile(
    r"(spark[0-9]{3}[a-z0-9]*)/(java|scala(?:-(2\.12|2\.13))?)/(.+\.(?:scala|java))",
    re.ASCII,
)
POM_FOR_SCALA = {"2.12": "pom.xml", "2.13": "scala2.13/pom.xml"}
PRODUCT_SHIM_PREFIX = "sql-plugin/src/main/"
LOCAL_RULES_PATH = Path(__file__).resolve().with_name("impact-rules.json")
SUITES_CATALOG_PATH = ".github/gpu-ci-suites.json"
RAPIDS_SUITES_PACKAGE = "org.apache.spark.sql.rapids.suites"
RAPIDS_SETTINGS_EXCLUDE = ":(exclude)tests/src/test/*/scala/org/apache/spark/sql/rapids/utils/RapidsTestSettings.scala"

_CODE_TOK = re.compile(r'//[^\n]*|/\*|"""|"|\'(?:\\.|[^\'\\\n])\'|`[^`\n]*`|`|[{}]')
_COMMENT_TOK = re.compile(r"/\*|\*/|\n")
_TRIPLE_TOK = re.compile(r'"""+|\$\$|\$\{|\n')
_STR_TOK = re.compile(r'\\.|"|\$\$|\$\{|\n')
_RAW_STR_TOK = re.compile(r'"|\$\$|\$\{|\n')
_FORBIDDEN_SETTINGS_KW = re.compile(r"\b(?:val|var|def|class|object|trait|override|if|for|while|match)\b")


def _resolve_ut_rules(ut_rules):
    """Validate explicit ut_rules or load ut_rules from the local impact-rules.json."""
    if ut_rules is None:
        data = json.loads(LOCAL_RULES_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "ut_rules" not in data:
            raise ValueError("Missing ut_rules in local impact-rules.json")
        ut_rules = data["ut_rules"]
    validated = validate_ut_rules(ut_rules)
    full_only_suites = frozenset(validated["full_only_suites"])
    shim_dependencies = {
        target: tuple((pair[0], pair[1]) for pair in pairs)
        for target, pairs in validated["shim_dependencies"].items()
    }
    versioned_path_prefixes = tuple(sorted(set(validated["versioned_path_prefixes"]), key=len, reverse=True))
    scala_suite_mixins = frozenset(validated.get("scala_suite_mixins", ()))
    return (full_only_suites, shim_dependencies, versioned_path_prefixes, scala_suite_mixins,
            tuple(validated["shared_suite_roots"]))


def _scan_scala_structure(source):
    """Strip Scala comments/strings and return (top_level_code, all_code), or None if malformed."""
    if r"\u" in source:
        return None
    n, i, stack, top, all_c = len(source), 0, [("code", 0)], [], []

    def emit(text):
        all_c.append(text)
        if stack == [("code", 0)]:
            top.append(text)
        elif "\n" in text:
            top.append("\n" * text.count("\n"))

    while i < n:
        kind = stack[-1][0]
        if kind in ("code", "interp"):
            m = _CODE_TOK.search(source, i)
            if not m:
                emit(source[i:])
                break
            if m.start() > i:
                emit(source[i:m.start()])
            tok, i = m.group(0), m.end()
            if tok.startswith("//") or tok.startswith("'"):
                emit(" ")
            elif tok == "/*":
                cdepth = 1
                while cdepth > 0:
                    cm = _COMMENT_TOK.search(source, i)
                    if not cm:
                        return None
                    i = cm.end()
                    if cm.group(0) == "/*":
                        cdepth += 1
                    elif cm.group(0) == "*/":
                        cdepth -= 1
                    else:
                        emit("\n")
                emit(" ")
            elif tok in ('"""', '"'):
                j = m.start()
                while j > 0 and (source[j - 1].isalnum() or source[j - 1] == "_"):
                    j -= 1
                ident = source[j:m.start()]
                interp = bool(ident) and (ident[0].isalpha() or ident[0] == "_")
                stack.append(("str", tok == '"""', interp, ident == "raw"))
                emit(" ")
            elif tok == "`":
                return None
            elif tok.startswith("`"):
                emit("__id__")
            elif tok == "{":
                emit("{")
                stack[-1] = (kind, stack[-1][1] + 1)
            elif tok == "}":
                depth = stack[-1][1]
                if kind == "interp" and depth == 0:
                    stack.pop()
                    emit(" ")
                elif depth == 0:
                    return None
                else:
                    stack[-1] = (kind, depth - 1)
                    emit("}")
        else:
            _, triple, interp, is_raw = stack[-1]
            pat = _TRIPLE_TOK if triple else (_RAW_STR_TOK if is_raw else _STR_TOK)
            m = pat.search(source, i)
            if not m:
                return None
            tok, i = m.group(0), m.end()
            if tok == "\n":
                if not triple:
                    return None
                emit("\n")
            elif interp and tok == "$$":
                continue
            elif interp and tok == "${":
                stack.append(("interp", 0))
            elif triple and tok.startswith('"""'):
                stack.pop()
            elif not triple and tok == '"':
                stack.pop()
    return ("".join(top), "".join(all_c)) if stack == [("code", 0)] else None


def _suite_header_info(source, package, name, bases, mixins=(), *, require_settings=False):
    """Return (normalized_header, matched_by_mixin) for a single targetable ScalaTest suite, or None."""
    scanned = _scan_scala_structure(source)
    if scanned is None:
        return None
    top_code, all_code = scanned
    # The only other allowed top-level type is the suite's own settings companion.
    # The scanner has already hidden the class and companion bodies in top_code.
    companion = re.search(
        rf"^[ \t]*object\s+{re.escape(name)}\s+extends\s+SuiteTestSettings\[\s*{re.escape(name)}\s*\]"
        r"\s*\(\s*strictGpuValidation\s*=\s*(?:true|false)\s*\)\s*(?:\{\s*\})?\s*\Z",
        top_code, re.MULTILINE,
    )
    if companion:
        if package != RAPIDS_SUITES_PACKAGE or not re.search(
                rf"^[ \t]*override\s+protected\s+def\s+suiteSettings"
                rf"(?:\s*:\s*SuiteTestSettings\[\s*(?:_|{re.escape(name)})\s*\])?"
                rf"\s*=\s*{re.escape(name)}[ \t]*$",
                all_code, re.MULTILINE):
            return None
        top_code = top_code[:companion.start()]
    elif require_settings:
        return None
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
        rf"^[ \t]*(?:final[ \t]+)?class[ \t]+{re.escape(name)}\s+extends\s+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)"
        r"((?:\s+with\s+[A-Za-z_]\w*)*)\s*(\{)?",
        top_code,
        re.MULTILINE,
    )
    if not declaration:
        return None
    with_traits = re.findall(r"\bwith\s+([A-Za-z_]\w*)", declaration[2])
    by_base = declaration[1] in bases
    by_mixin = bool(mixins and any(trait in mixins for trait in with_traits))
    if not (by_base or by_mixin):
        return None
    is_shared = "SharedSuite" in with_traits
    if is_shared and not companion:
        return None
    if companion and (not by_mixin or not is_shared):
        return None
    if "." in declaration[1] and not companion:
        return None
    has_brace = bool(declaration[3])
    tail = top_code[declaration.end():]
    if has_brace:
        if not re.fullmatch(r"\s*\}\s*", tail):
            return None
    elif not by_mixin or not re.fullmatch(r"\s*", tail):
        return None
    if not by_mixin and not re.search(r"^\s+test\w*\(", all_code, re.MULTILINE):
        return None
    header = f"package {package}\n" + " ".join(declaration.group(0).split())
    return header + (f"\nobject {name}" if companion else ""), by_mixin


def suite_header(source, package, name, bases, *, mixins=()):
    """Return the header of a single targetable ScalaTest suite, or None for an unrecognized file shape."""
    info = _suite_header_info(source, package, name, bases, mixins=mixins)
    return None if info is None else info[0]


def _parse_rapids_test_settings(source):
    """Split RapidsTestSettings into (outside_lines, {suite_name: block_lines}), or None if unrecognized."""
    scanned = _scan_scala_structure(source)
    if scanned is None:
        return None
    top_code, all_code = scanned
    if (re.findall(r"\b(?:package|class|object|trait)\b", top_code) != ["package", "class"]
            or not re.search(r"^[ \t]*package org\.apache\.spark\.sql\.rapids\.utils[ \t]*$", top_code, re.MULTILINE)
            or not re.search(r"^[ \t]*import org\.apache\.spark\.sql\.rapids\.suites\._[ \t]*$", top_code, re.MULTILINE)
            or len(re.findall(r"\._(?:\s|$)", top_code)) != 1
            or "@" in top_code):
        return None
    decl = re.search(r"^[ \t]*class[ \t]+RapidsTestSettings\s+extends\s+BackendTestSettings\s*\{", top_code, re.MULTILINE)
    if not decl or not re.fullmatch(r"\s*\}\s*", top_code[decl.end():]):
        return None

    raw_lines = source.split("\n")
    code_lines = all_code.split("\n")
    if len(raw_lines) != len(code_lines):
        return None
    open_idx = top_code[:decl.end()].count("\n")
    close_idx = len(code_lines) - 1
    while close_idx > open_idx and not code_lines[close_idx].strip():
        close_idx -= 1
    if close_idx <= open_idx or code_lines[close_idx].strip() != "}":
        return None

    outside = [line.strip() for line in code_lines[:open_idx + 1] if line.strip()]
    entries = {}
    current = None
    paren_depth = 0
    for raw_line, code_line in zip(raw_lines[open_idx + 1:close_idx], code_lines[open_idx + 1:close_idx]):
        code_stripped = code_line.strip()
        if not code_stripped:
            if current is not None and paren_depth > 0:
                entries[current].append(raw_line)
            elif raw_line.strip() and not raw_line.lstrip().startswith(("//", "/*", "*")):
                outside.append(raw_line)
            continue
        if current is not None:
            if paren_depth > 0 or code_stripped.startswith("."):
                if _FORBIDDEN_SETTINGS_KW.search(code_stripped) or ";" in code_stripped or "enableSuite" in code_stripped:
                    return None
                entries[current].append(raw_line if paren_depth > 0 else raw_line.strip())
                paren_depth += code_stripped.count("(") - code_stripped.count(")")
                if paren_depth < 0:
                    return None
                continue
            current = None
        enable = re.match(r"^enableSuite\[([A-Z]\w*Suite)\](.*)$", code_stripped)
        if enable:
            name, rest = enable[1], enable[2]
            if name in entries or _FORBIDDEN_SETTINGS_KW.search(rest) or ";" in rest or "enableSuite" in rest:
                return None
            entries[name] = [raw_line.strip()]
            paren_depth = rest.count("(") - rest.count(")")
            if paren_depth < 0:
                return None
            current = name
        else:
            outside.append(raw_line.strip())
    if paren_depth != 0:
        return None
    return tuple(outside), {name: tuple(lines) for name, lines in entries.items()}


def _ls_tree_entry(root, rev, path):
    """Return (mode, blob_oid) for a path at rev, or None if absent."""
    raw = subprocess.check_output(["git", "--no-replace-objects", "ls-tree", "-z", rev, "--", path], cwd=root)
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


def _default_configured_shims(root):
    """Read configured standalone (scala, shim) pairs from root's suite catalog if available."""
    catalog_path = Path(root) / SUITES_CATALOG_PATH
    if not catalog_path.is_file():
        return []
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    unit = catalog.get("suites", {}).get("unit")
    if not isinstance(unit, dict) or not isinstance(unit.get("groups"), list):
        return []
    return [(row["scala"], entry["shim"]) for row in unit["groups"] for entry in row.get("shims", [])]


def _load_pom_graphs(root, rev, needed_scalas, graph_mod, pom_cache):
    """Load shim source graphs from pom.xml / scala2.13/pom.xml at rev using blob-OID caching."""
    graphs = {}
    for scala, pom_rel in POM_FOR_SCALA.items():
        graph = load_pom_graph(root, rev, pom_rel, cache=pom_cache, optional=scala not in needed_scalas)
        if graph is not None:
            graphs[scala] = graph
    if len(graphs) > 1:
        g212, g213 = graphs["2.12"], graphs["2.13"]
        for target in set(g212).intersection(g213):
            if graph_mod.source_lineage(g212, target) != graph_mod.source_lineage(g213, target):
                raise ValueError(f"Different source parents for {target} across Scala trees")
    return graphs


def _parse_git_variant(root, rev, physical, blob_oid, logical, valid_targets,
                       resolver_mod, selectors_mod, external_targets, variant_cache):
    """Parse one annotated shim variant from a Git blob, caching by (blob_oid, logical)."""
    cache_key = (blob_oid, logical, frozenset(valid_targets))
    cached = variant_cache.get(cache_key)
    if cached is not None:
        return resolver_mod.SourceVariant(logical, physical, cached)
    contents = read_git_blob(root, rev, physical).decode("utf-8")
    selectors = parse_shim_selectors(contents, valid_targets, resolver_mod, selectors_mod, external_targets)
    if selectors is None:
        raise ValueError(f"Unannotated or invalid shim source: {physical}")
    if resolver_mod._has_versioned_path(logical) and any(s.kind != "exact" for s in selectors):
        raise ValueError(f"{physical}: versioned source paths require carryForward none")
    anchors = [min(selector.targets) for selector in selectors]
    if anchors != sorted(set(anchors)):
        raise ValueError(f"{physical}: shim selectors must be unique and sorted")
    variant_cache[cache_key] = selectors
    return resolver_mod.SourceVariant(logical, physical, selectors)


def _list_test_blobs(root, rev, prefix):
    """Return {repo_path: blob_oid} for regular files under a versioned test prefix at rev."""
    raw = subprocess.check_output(
        ["git", "--no-replace-objects", "ls-tree", "-r", "-z", rev, "--", prefix.rstrip("/")],
        cwd=root,
    )
    blobs = {}
    if not raw:
        return blobs
    for record in raw.rstrip(b"\0").split(b"\0"):
        meta, path_bytes = record.split(b"\t", 1)
        mode, obj_type, oid = meta.decode("ascii").split(" ")
        if obj_type == "blob" and mode in ("100644", "100755"):
            blobs[path_bytes.decode("utf-8")] = oid
    return blobs


def _resolve_ut_shims_by_path(root, base, merge, paths, configured, shim_dependencies, versioned_path_prefixes):
    """Return per-path (matched_shims, compiled_in_merge) pairs, or None if any path cannot be narrowed."""
    if not versioned_path_prefixes:
        return None
    graph_mod, resolver_mod, selectors_mod, external_targets = load_shimpler_modules()
    needed_scalas = {scala for scala, _ in configured}
    pom_cache = {}
    variant_cache = {}
    graphs = {}
    valid_targets = {}
    for rev in (base, merge):
        subprocess.check_output(
            ["git", "--no-replace-objects", "rev-parse", "--verify", "-q", f"{rev}^{{commit}}"],
            cwd=root,
            stderr=subprocess.DEVNULL,
        )
        graphs[rev] = _load_pom_graphs(root, rev, needed_scalas, graph_mod, pom_cache)
        valid_targets[rev] = set().union(*(g.keys() for g in graphs[rev].values()))

    tree_cache = {}
    per_path = []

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
            compiled = set(matched) if _ls_tree_entry(root, merge, path) is not None else set()
            per_path.append((matched, compiled))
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
                    root, rev, phys, blob_oids[rev][phys], logical, valid_targets[rev],
                    resolver_mod, selectors_mod, external_targets, variant_cache,
                )
                for phys in siblings
            ]

        scalas = (forced_scala,) if forced_scala else tuple(sorted(needed_scalas))
        affected_targets = set()
        compiled_in_merge = set()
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
                if sel_merge is not None and sel_merge.physical_path == path:
                    compiled_in_merge.add((scala, target))
                if id_base != id_merge:
                    affected_targets.add((scala, target))

        matched = affected_targets & configured
        if not matched:
            return None  # Unrepresented shim or no-op fails safe to full UT.
        for _scala, target in affected_targets:
            for dep_pair in shim_dependencies.get(target, ()):
                if dep_pair in configured:
                    matched.add(dep_pair)
        per_path.append((matched, compiled_in_merge & configured))

    return per_path


def affected_suites(root, base, merge, paths, bases, *, ut_rules=None, configured_shims=None):
    """Return sorted leaf suite FQCNs. An empty list means run the full plan, never skip."""
    if not paths:
        return []
    suites = []
    try:
        full_only_suites, shim_dependencies, versioned_path_prefixes, scala_suite_mixins, shared_roots = (
            _resolve_ut_rules(ut_rules)
        )
        for rev in (base, merge):
            subprocess.check_output(
                ["git", "--no-replace-objects", "rev-parse", "--verify", "-q", f"{rev}^{{commit}}"],
                cwd=root,
                stderr=subprocess.DEVNULL,
            )

        # Shared wrappers use the same all-shim scope as ordinary unversioned tests.
        # A mix with versioned sources still goes through the uniform-shim guard.
        roots = "|".join(map(re.escape, ["tests/src/test/scala/", *shared_roots]))
        unversioned = re.compile(rf"(?:{roots})" + SUITE_SUFFIX, re.ASCII)
        has_versioned = any(not unversioned.fullmatch(path) for path in paths)
        if has_versioned:
            shims_input = configured_shims if configured_shims is not None else _default_configured_shims(root)
            configured = {(str(s), str(v)) for s, v in shims_input}
            if not configured:
                return []
            resolved = _resolve_ut_shims_by_path(
                root, base, merge, paths, configured, shim_dependencies, versioned_path_prefixes,
            )
            if not resolved:
                return []
            # Uniform-shim guard: every path must target the exact same shim set and compile on every shim in it.
            uniform_shims = resolved[0][0]
            if any(matched != uniform_shims or not matched <= compiled for matched, compiled in resolved):
                return []

        for path in paths:
            if RAPIDS_TEST_SETTINGS_PATH.fullmatch(path):
                base_entry = _ls_tree_entry(root, base, path)
                merge_entry = _ls_tree_entry(root, merge, path)
                if (base_entry is None or base_entry[0] != "100644"
                        or merge_entry is None or merge_entry[0] != "100644"):
                    return []
                old_settings = _parse_rapids_test_settings(read_git_blob(root, base, path).decode("utf-8"))
                new_settings = _parse_rapids_test_settings(read_git_blob(root, merge, path).decode("utf-8"))
                if (old_settings is None or new_settings is None
                        or old_settings[0] != new_settings[0]
                        or not old_settings[1].keys() <= new_settings[1].keys()):
                    return []
                changed_names = sorted(
                    name for name, body in new_settings[1].items() if old_settings[1].get(name) != body
                )
                if not changed_names or any(name in full_only_suites for name in changed_names):
                    return []
                for name in changed_names:
                    refs = subprocess.run(
                        ["git", "--no-replace-objects", "grep", "-q", "-I", "-F", "-w", "-e", name, base, merge, "--",
                         RAPIDS_SETTINGS_EXCLUDE,
                         f":(exclude)tests/src/test/*/scala/org/apache/spark/sql/rapids/suites/{name}.scala",
                         ":(exclude).github/workflows/gpu-ci/ut_impact.py",
                         ":(exclude)*.md", ":(exclude)*.rst", ":(exclude)*.adoc"],
                        cwd=root,
                    )
                    if refs.returncode != 1:
                        return []
                suites.extend(f"{RAPIDS_SUITES_PACKAGE}.{name}" for name in changed_names)
                continue

            match = unversioned.fullmatch(path) or VERSIONED_SUITE_PATH.fullmatch(path)
            if not match:
                return []
            package, name = match[1][:-1].replace("/", "."), match[2]
            if name in full_only_suites:
                return []
            merge_entry = _ls_tree_entry(root, merge, path)
            if merge_entry is None or merge_entry[0] != "100644":
                return []  # Deletions or non-regular files keep full UT coverage.
            new_info = _suite_header_info(
                read_git_blob(root, merge, path).decode("utf-8"),
                package, name, bases, mixins=scala_suite_mixins,
                require_settings=path.startswith(shared_roots),
            )
            if new_info is None:
                return []
            new_hdr, is_mixin = new_info
            base_entry = _ls_tree_entry(root, base, path)
            if base_entry is not None:
                if base_entry[0] != "100644":
                    return []
                old_info = _suite_header_info(
                    read_git_blob(root, base, path).decode("utf-8"),
                    package, name, bases, mixins=scala_suite_mixins,
                )
                if old_info is None or old_info[0] != new_hdr:
                    return []
            # Include runtime scripts/config: e.g. filecache-enabled and locale-specific invocations.
            # This module's examples and human-readable docs are not suite consumers.
            excludes = [
                f":(exclude){path}", ":(exclude).github/workflows/gpu-ci/ut_impact.py",
                ":(exclude)*.md", ":(exclude)*.rst", ":(exclude)*.adoc",
            ]
            if is_mixin:
                excludes.append(RAPIDS_SETTINGS_EXCLUDE)
            refs = subprocess.run(
                ["git", "--no-replace-objects", "grep", "-q", "-I", "-F", "-w", "-e", name, base, merge, "--", *excludes],
                cwd=root,
            )
            if refs.returncode != 1:  # A reference or a failed lookup keeps full coverage.
                return []
            suites.append(f"{package}.{name}")
    except Exception as exc:
        print(f"::warning::ut_impact.affected_suites fallback to full UT: {exc}", file=sys.stderr)
        return []
    return sorted(set(suites))


def affected_ut_shims(root, base, merge, paths, configured_shims, *, ut_rules=None):
    """Map versioned UT shim edits to exact (scala, shim) tuples from configured_shims, or None for full UT."""
    configured = {(str(scala), str(shim)) for scala, shim in configured_shims}
    if not paths or not configured:
        return None
    try:
        _, shim_dependencies, versioned_path_prefixes, _, _ = _resolve_ut_rules(ut_rules)
        resolved = _resolve_ut_shims_by_path(
            root, base, merge, paths, configured, shim_dependencies, versioned_path_prefixes,
        )
        if not resolved:
            return None
        selected = set().union(*(matched for matched, _ in resolved))
        return sorted(selected) if selected else None
    except Exception as exc:
        print(f"::warning::ut_impact.affected_ut_shims fallback to full UT: {exc}", file=sys.stderr)
        return None


def affected_product_shims(root, base, merge, paths, configured_ut_shims, configured_it_shims, *, ut_rules=None):
    """Map versioned sql-plugin product shim edits to DB-only status, affected UT shims, and IT scalas."""
    fail_safe = {"db_only": False, "db_only_paths": [], "ut_shims": None, "it_scalas": None}
    if not paths:
        return fail_safe
    configured_ut = {(str(scala), str(shim)) for scala, shim in configured_ut_shims}
    configured_it = {(str(scala), str(shim)) for scala, shim in configured_it_shims}
    try:
        _, shim_dependencies, _, _, _ = _resolve_ut_rules(ut_rules)
        graph_mod, resolver_mod, selectors_mod, external_targets = load_shimpler_modules()
        needed_scalas = {scala for scala, _ in configured_ut | configured_it}
        pom_cache = {}
        variant_cache = {}
        graphs = {}
        valid_targets = {}
        for rev in (base, merge):
            subprocess.check_output(
                ["git", "--no-replace-objects", "rev-parse", "--verify", "-q", f"{rev}^{{commit}}"],
                cwd=root,
                stderr=subprocess.DEVNULL,
            )
            graphs[rev] = _load_pom_graphs(root, rev, needed_scalas, graph_mod, pom_cache)
            if not graphs[rev]:
                return fail_safe
            valid_targets[rev] = set().union(*(g.keys() for g in graphs[rev].values()))

        tree_cache = {}
        all_db_only = True
        db_only_paths = []
        selected_ut = set()
        selected_it_scalas = set()
        ut_needs_all = False

        for path in paths:
            if not path.startswith(PRODUCT_SHIM_PREFIX):
                return fail_safe
            rest = path[len(PRODUCT_SHIM_PREFIX):]
            shim_match = SHIM_SOURCE_SUFFIX.fullmatch(rest)
            if not shim_match:
                return fail_safe
            _owner, language, forced_scala, rel = shim_match.groups()
            logical = f"src/main/{language}/{rel}"
            sibling_re = re.compile(
                rf"^{re.escape(PRODUCT_SHIM_PREFIX)}spark[0-9]{{3}}[a-z0-9]*/{re.escape(language)}/{re.escape(rel)}$",
                re.ASCII,
            )
            variants = {}
            blob_oids = {}
            for rev in (base, merge):
                if rev not in tree_cache:
                    tree_cache[rev] = _list_test_blobs(root, rev, PRODUCT_SHIM_PREFIX)
                prefix_blobs = tree_cache[rev]
                siblings = sorted(p for p in prefix_blobs if sibling_re.fullmatch(p))
                blob_oids[rev] = {p: prefix_blobs[p] for p in siblings}
                variants[rev] = [
                    _parse_git_variant(
                        root, rev, phys, blob_oids[rev][phys], logical, valid_targets[rev],
                        resolver_mod, selectors_mod, external_targets, variant_cache,
                    )
                    for phys in siblings
                ]

            scalas = (forced_scala,) if forced_scala else tuple(sorted(set(graphs[base]) | set(graphs[merge])))
            affected_targets = set()
            for scala in scalas:
                g_base = graphs[base].get(scala, {})
                g_merge = graphs[merge].get(scala, {})
                for target in set(g_base) | set(g_merge):
                    sel_base = (resolver_mod.resolve_sources(g_base, variants[base], target).get(logical)
                                if target in g_base else None)
                    sel_merge = (resolver_mod.resolve_sources(g_merge, variants[merge], target).get(logical)
                                 if target in g_merge else None)
                    id_base = (None if sel_base is None
                               else (sel_base.physical_path, blob_oids[base][sel_base.physical_path]))
                    id_merge = (None if sel_merge is None
                                else (sel_merge.physical_path, blob_oids[merge][sel_merge.physical_path]))
                    if id_base != id_merge:
                        affected_targets.add((scala, target))

            if not affected_targets:
                return fail_safe
            if all("db" in target for _, target in affected_targets):
                db_only_paths.append(path)
                continue

            all_db_only = False
            non_db = {(scala, target) for scala, target in affected_targets if "db" not in target}
            path_ut = set(non_db & configured_ut)
            for _scala, target in non_db:
                for dep_pair in shim_dependencies.get(target, ()):
                    if dep_pair in configured_ut:
                        path_ut.add(dep_pair)
            path_it = non_db & configured_it
            if not path_ut and not path_it:
                return fail_safe
            if configured_ut and not path_ut:
                ut_needs_all = True
            selected_ut |= path_ut
            selected_it_scalas.update(scala for scala, _ in path_it)

        if all_db_only:
            return {"db_only": True, "db_only_paths": sorted(db_only_paths), "ut_shims": [], "it_scalas": []}

        ut_result = None if (ut_needs_all or not selected_ut or selected_ut == configured_ut) else sorted(selected_ut)
        all_it_scalas = {scala for scala, _ in configured_it}
        if not configured_it:
            it_result = None
        elif not selected_it_scalas:
            it_result = []
        elif selected_it_scalas == all_it_scalas:
            it_result = None
        else:
            it_result = sorted(selected_it_scalas)
        return {"db_only": False, "db_only_paths": sorted(db_only_paths), "ut_shims": ut_result, "it_scalas": it_result}
    except Exception as exc:
        print(f"::warning::ut_impact.affected_product_shims fallback to full standalone: {exc}", file=sys.stderr)
        return fail_safe
