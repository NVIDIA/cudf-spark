# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Detect affected standalone pytest cases, files, or phase-owning shards."""

# Examples (paths relative to integration_tests/src/main/python/):
#   parquet_test.py: edit only an assertion in test_parquet_decimal_scale_change_boundaries
#     -> {2: ["parquet_test.py::test_parquet_decimal_scale_change_boundaries"]}
#   cast_test.py (unimported): add new def test_* + brand-new _const/_helper + additive import
#     -> {1: ["cast_test.py::test_new_case"]}
#   avro_test.py or configured prefix (e.g. iceberg/*_test.py) -> {phase_shard: None}
#   parquet_test.py (imported by other tests): edit module-level helper -> {} (full IT)

import ast
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import warnings

from impact_common import REL_TEST_FILE_RE, read_git_blob, validate_it_special_phases
from it import TEST_ROOT, shard_for

LOCAL_RULES_PATH = Path(__file__).resolve().parent / "impact-rules.json"
FORBIDDEN_HOOKS = frozenset({"pytest_plugins", "pytest_collection_modifyitems", "pytest_generate_tests"})
TEST_FILE_RE = re.compile(r"[a-z0-9_]+_test\.py")
TEST_FUNC_RE = re.compile(r"test_[a-zA-Z0-9_]+")
PREMERGE_CI_1_MARKS = frozenset({"pytest.mark.premerge_ci_1", "premerge_ci_1"})


def _load_special_phases(special_phases):
    """Validate and normalize special-phase config, loading local impact-rules.json when None."""
    if special_phases is None:
        raw_rules = json.loads(LOCAL_RULES_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw_rules, dict) or "it_special_phases" not in raw_rules:
            raise ValueError("Missing it_special_phases in local impact-rules.json")
        special_phases = raw_rules["it_special_phases"]
    validated = validate_it_special_phases(special_phases)
    return {
        "files": validated["files"],
        "prefixes": sorted(validated["prefixes"].items(), key=lambda item: len(item[0]), reverse=True),
        "markers": validated["markers"],
        "phase_only_markers": frozenset(validated["phase_only_markers"]),
        "excluded_shell_refs": tuple(validated["excluded_shell_refs"]),
    }


def _expand_decorators(decorators):
    """Expand bare marker names to {m, pytest.mark.m} while remaining compatible with pytest.mark.*."""
    expanded = set()
    for name in decorators:
        expanded.add(name)
        if "." not in name:
            expanded.add(f"pytest.mark.{name}")
        elif name.startswith("pytest.mark.") and "." not in name[12:]:
            expanded.add(name[12:])
    return expanded


def _parse_ast(source):
    """Parse Python source without emitting SyntaxWarning noise from legacy test escape sequences."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


def _special_markers_in_node(node, phase_markers):
    """Return any special-phase marker names referenced as identifiers or attributes in an AST node."""
    return {
        sub.id if isinstance(sub, ast.Name) else sub.attr
        for sub in ast.walk(node)
        if (isinstance(sub, ast.Name) and sub.id in phase_markers)
        or (isinstance(sub, ast.Attribute) and sub.attr in phase_markers)
    }


def _mark_nodes(expr):
    """Expand a marks= or pytestmark expression into individual decorator/marker AST nodes."""
    if isinstance(expr, ast.Constant) and expr.value is None:
        return []
    if isinstance(expr, (ast.List, ast.Tuple)):
        return [m for elt in expr.elts for m in _mark_nodes(elt)]
    if isinstance(expr, ast.IfExp):
        return _mark_nodes(expr.body) + _mark_nodes(expr.orelse)
    return [expr]


def _parametrize_marks_ok(argvalues, expanded_decorators):
    """Verify any pytest.param(..., marks=...) inside parametrize values uses allowed decorators."""
    for sub in ast.walk(argvalues):
        if isinstance(sub, ast.Call) and ast.unparse(sub.func) in {"pytest.param", "param"}:
            for kw in sub.keywords:
                if kw.arg == "marks" and any(not _decorator_ok(m, expanded_decorators) for m in _mark_nodes(kw.value)):
                    return False
    return True


def _decorator_ok(node, expanded_decorators):
    """Validate one decorator node against an already-expanded allowed decorator set."""
    marker = ast.unparse(node.func if isinstance(node, ast.Call) else node)
    if marker not in expanded_decorators:
        return False
    if marker not in {"pytest.mark.parametrize", "parametrize"}:
        return True
    if not isinstance(node, ast.Call) or len(node.args) > 2 or any(isinstance(a, ast.Starred) for a in node.args):
        return False
    kw_map = {}
    for kw in node.keywords:
        if kw.arg not in {"argnames", "argvalues", "ids"} or kw.arg in kw_map:
            return False
        kw_map[kw.arg] = kw.value
    if ("argnames" in kw_map and len(node.args) >= 1) or ("argvalues" in kw_map and len(node.args) >= 2):
        return False
    argnames = node.args[0] if len(node.args) >= 1 else kw_map.get("argnames")
    argvalues = node.args[1] if len(node.args) >= 2 else kw_map.get("argvalues")
    if argnames is None or argvalues is None:
        return False
    if isinstance(argnames, ast.Constant):
        if not isinstance(argnames.value, str):
            return False
    elif not isinstance(argnames, (ast.Tuple, ast.List, ast.Name)):
        return False
    return _parametrize_marks_ok(argvalues, expanded_decorators)


def ordinary_decorator(node, decorators):
    """Check that a test decorator is allowed for targeting, including expanded parametrize forms."""
    return _decorator_ok(node, _expand_decorators(decorators))


def _parse_module(source):
    """Parse a test module into tests, non-test statements, pytestmark info, and class tests."""
    tree = _parse_ast(source)
    if any((isinstance(s, ast.Name) and s.id in FORBIDDEN_HOOKS)
           or (isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name in FORBIDDEN_HOOKS)
           for s in ast.walk(tree)):
        return None
    lines = source.splitlines(keepends=True)
    tests, test_sources, non_tests, class_tests, pm_marks = {}, {}, [], [], []
    pm_simple = True
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and TEST_FUNC_RE.fullmatch(node.name):
            if node.name in tests:
                return None
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
            tests[node.name] = node
            test_sources[node.name] = "".join(lines[start:node.end_lineno])
            continue
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            methods = [m for m in node.body if isinstance(m, ast.FunctionDef) and TEST_FUNC_RE.fullmatch(m.name)]
            if methods:
                class_tests.append((node, methods))
        is_pm_assign = (isinstance(node, ast.Assign) and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "pytestmark")
        is_pm_ann = (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                     and node.target.id == "pytestmark" and node.value is not None)
        if is_pm_assign or is_pm_ann:
            marks = _mark_nodes(node.value)
            kept = [m for m in marks if ast.unparse(m) not in PREMERGE_CI_1_MARKS]
            pm_marks.extend(kept)
            if not (is_pm_assign and len(marks) == 1 and not kept):
                non_tests.append(node)
        else:
            non_tests.append(node)
            if any(isinstance(sub, ast.Name) and sub.id == "pytestmark" for sub in ast.walk(node)):
                pm_simple = False
    return {
        "tree": tree, "tests": tests, "test_sources": test_sources,
        "non_tests": non_tests, "class_tests": class_tests,
        "pm_simple": pm_simple, "pm_marks": pm_marks,
    }


def _module_defs_by_name(non_tests):
    """Map top-level defined names to their AST nodes for decorator constant resolution."""
    defs = {}
    for node in non_tests:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs.setdefault(node.name, []).append(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defs.setdefault(target.id, []).append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defs.setdefault(node.target.id, []).append(node)
    return defs


def _inspect_decorators(nodes, defs_by_name, known, phase_markers):
    """Validate decorators and referenced module constants, returning special markers or None if disallowed."""
    if not all(_decorator_ok(d, known) for d in nodes):
        return None
    special = set()
    pending, visited = set(), set()
    for node in nodes:
        special.update(_special_markers_in_node(node, phase_markers))
        pending.update(s.id for s in ast.walk(node) if isinstance(s, ast.Name) and isinstance(s.ctx, ast.Load))
    while pending:
        name = pending.pop()
        if name in visited or name not in defs_by_name:
            continue
        visited.add(name)
        for defn in defs_by_name[name]:
            if not _parametrize_marks_ok(defn, known):
                return None
            special.update(_special_markers_in_node(defn, phase_markers))
            pending.update(s.id for s in ast.walk(defn) if isinstance(s, ast.Name) and isinstance(s.ctx, ast.Load))
    return special


def _evaluate_scope(mods, rel, file_shard, decorators, phases, *, test_names=None):
    """Evaluate whole-file (test_names=None) or specific test functions -> ('targets'|'shard'|'full', payload)."""
    if (test_names is None and not (mods[-1]["tests"] or mods[-1]["class_tests"])) or (
            test_names is not None and not test_names):
        return "full", None
    phase_markers, phase_only = phases["markers"], phases["phase_only_markers"]
    known = _expand_decorators(decorators) | _expand_decorators(phase_markers)
    all_special, all_phase_only = set(), True

    for mod in mods:
        if not mod["pm_simple"]:
            return "full", None
        defs = _module_defs_by_name(mod["non_tests"])
        pm_special = _inspect_decorators(mod["pm_marks"], defs, known, phase_markers)
        if pm_special is None:
            return "full", None
        all_special.update(pm_special)
        pm_is_phase_only = bool(pm_special & phase_only)
        units = (
            [(fn.decorator_list,) for fn in mod["tests"].values()]
            + [(cls.decorator_list, m.decorator_list) for cls, methods in mod["class_tests"] for m in methods]
            if test_names is None
            else [(mod["tests"][n].decorator_list,) for n in test_names if n in mod["tests"]]
        )
        for dec_lists in units:
            unit_special = set()
            for decs in dec_lists:
                found = _inspect_decorators(decs, defs, known, phase_markers)
                if found is None:
                    return "full", None
                unit_special.update(found)
            all_special.update(unit_special)
            if not (pm_is_phase_only or (unit_special & phase_only)):
                all_phase_only = False

    if all_special:
        phase_shards = {phase_markers[m] for m in all_special}
        needed = phase_shards if all_phase_only else (phase_shards | {file_shard})
        return ("shard", next(iter(needed))) if len(needed) == 1 else ("full", None)
    return ("targets", [rel]) if test_names is None else ("targets", [f"{rel}::{n}" for n in sorted(test_names)])


def _import_bindings(stmts):
    """Extract ({local_name: binding_tuple}, has_star) from top-level import statements."""
    bindings, has_star = {}, False
    for node in stmts:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bindings[alias.asname or alias.name.split(".", 1)[0]] = ("import", alias.name, alias.asname)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    has_star = True
                else:
                    bindings[alias.asname or alias.name] = ("from", node.level, node.module, alias.name)
    return bindings, has_star


def _brand_new_private_only(old, old_mod, new_mod):
    """Return True when non-test edits add only unused additive imports and brand-new _private defs."""
    old_imports, old_star = _import_bindings(old_mod["non_tests"])
    new_imports, new_star = _import_bindings(new_mod["non_tests"])
    if (new_star and not old_star) or any(new_imports.get(k) != v for k, v in old_imports.items()):
        return False
    added_names = set(new_imports) - set(old_imports)

    old_stmts = [n for n in old_mod["non_tests"] if not isinstance(n, (ast.Import, ast.ImportFrom))]
    new_stmts = [n for n in new_mod["non_tests"] if not isinstance(n, (ast.Import, ast.ImportFrom))]
    old_counts = Counter(ast.dump(n) for n in old_stmts)
    new_counts = Counter(ast.dump(n) for n in new_stmts)
    if any(new_counts[d] < c for d, c in old_counts.items()):
        return False

    remaining = Counter(old_counts)
    for node in new_stmts:
        dump = ast.dump(node)
        if remaining[dump] > 0:
            remaining[dump] -= 1
            continue
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_") and not node.decorator_list:
            added_names.add(node.name)
        elif isinstance(node, ast.Assign) and node.targets and all(
                isinstance(t, ast.Name) and t.id.startswith("_") for t in node.targets):
            added_names.update(t.id for t in node.targets)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id.startswith("_"):
            added_names.add(node.target.id)
        else:
            return False
    return all(not re.search(rf"\b{re.escape(name)}\b", old) for name in added_names)


def _no_in_file_callers(old, new, old_tests, changed_or_added):
    """Confirm no unchanged code in the same module references any changed or added test name."""
    for name in changed_or_added:
        pat = rf"\b{re.escape(name)}\b"
        if name in old_tests:
            if len(re.findall(pat, old)) != 1 or len(re.findall(pat, new)) != 1:
                return False
        elif re.search(pat, old):
            return False
    return True


def _git_grep_blobs(root, rev, path, excluded_refs, globs, words):
    """Return matching Git blob specs at rev for fixed whole-word patterns across globs."""
    if not words:
        return []
    patterns = [arg for word in words for arg in ("-e", word)]
    excludes = [*(f":(exclude){ref}" for ref in excluded_refs), f":(exclude){path}"]
    found = subprocess.run(
        ["git", "--no-replace-objects", "grep", "-I", "-l", "-z", "-F", "-w", *patterns, rev, "--", *globs, *excludes],
        capture_output=True, cwd=root, encoding="utf-8")
    if found.returncode == 1:
        return []
    found.check_returncode()
    return [blob for blob in found.stdout.rstrip("\0").split("\0") if blob]


def _python_importers(root, rev, path, excluded_refs):
    """Inspect other Python files at rev for imports or dynamic references to path's module stem."""
    stem = Path(path).stem
    is_imported, wildcard_or_module, imported_names = False, False, set()
    for blob in _git_grep_blobs(root, rev, path, excluded_refs, ("*.py",), (stem,)):
        tree = _parse_ast(subprocess.check_output(["git", "--no-replace-objects", "show", blob], cwd=root))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name.split(".")[-1] == stem for a in node.names):
                is_imported = wildcard_or_module = True
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[-1] == stem:
                is_imported = True
                for alias in node.names:
                    if alias.name == "*":
                        wildcard_or_module = True
                    else:
                        imported_names.add(alias.name)
                node.module = None
        if re.search(rf"\b{re.escape(stem)}\b", ast.dump(tree)):
            is_imported = wildcard_or_module = True
    return is_imported, wildcard_or_module, imported_names


def _test_names_referenced_in_py(root, rev, path, excluded_refs, names):
    """Check whether other Python files at rev reference any of the given test names."""
    blobs = _git_grep_blobs(root, rev, path, excluded_refs, ("*.py",), names)
    if not blobs:
        return False
    word_re = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in names) + r")\b")
    return any(word_re.search(ast.dump(_parse_ast(
        subprocess.check_output(["git", "--no-replace-objects", "show", blob], cwd=root)))) for blob in blobs)


def _apply_result(selected, shard, items):
    """Merge a shard target list or full-shard marker (None) into selected."""
    if items is None:
        selected[shard] = None
    elif shard not in selected or selected[shard] is not None:
        selected.setdefault(shard, []).extend(items)


def _apply_scope(selected, file_shard, kind, payload):
    """Merge an _evaluate_scope outcome into selected; return False when full IT ({}) is required."""
    if kind == "full":
        return False
    _apply_result(selected, payload if kind == "shard" else file_shard, None if kind == "shard" else payload)
    return True


def affected_cases(root, base, merge, paths, decorators, *, special_phases=None):
    """Return shard -> targeted pytest node IDs/filenames (or None for full shard), or {} for full IT."""
    if not paths:
        return {}
    selected = {}
    try:
        phases = _load_special_phases(special_phases)
        for rev in (base, merge):
            subprocess.check_call(
                ["git", "--no-replace-objects", "rev-parse", "--verify", "-q", f"{rev}^{{commit}}"],
                cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        phase_files, phase_prefixes = phases["files"], phases["prefixes"]
        phase_markers, excluded_refs = phases["markers"], phases["excluded_shell_refs"]

        for path in paths:
            rel_path = Path(path)
            if not rel_path.is_relative_to(TEST_ROOT):
                return {}
            rel = rel_path.relative_to(TEST_ROOT).as_posix()
            file_route = phase_files.get(rel)
            prefix_route = (None if file_route is not None else next(
                (rt for pfx, rt in phase_prefixes if rel.startswith(pfx) and REL_TEST_FILE_RE.fullmatch(rel[len(pfx):])),
                None,
            ))
            if file_route is None and prefix_route is None and not TEST_FILE_RE.fullmatch(rel):
                return {}

            old_raw = read_git_blob(root, base, path, optional=True)
            new_raw = read_git_blob(root, merge, path, optional=True)
            if new_raw is None:
                return {}
            old = old_raw.decode("utf-8") if old_raw is not None else None
            new = new_raw.decode("utf-8")
            new_mod = _parse_module(new)
            old_mod = _parse_module(old) if old is not None else None
            if new_mod is None or (old is not None and old_mod is None):
                return {}

            file_shard = shard_for(rel, root)
            mods = [m for m in (old_mod, new_mod) if m is not None]
            revs = (base, merge) if old is not None else (merge,)

            if file_route is not None or prefix_route is not None:
                route = file_route if file_route is not None else prefix_route
                if route == "full" or any(_python_importers(root, rev, path, excluded_refs)[0] for rev in revs):
                    return {}
                if file_route is not None:
                    if any(phase_markers[m] != route
                           for mod in mods for m in _special_markers_in_node(mod["tree"], phase_markers)):
                        return {}
                    if route != file_shard:
                        kind, payload = _evaluate_scope(mods, rel, file_shard, decorators, phases)
                        if kind != "shard" or payload != route:
                            return {}
                else:
                    kind, payload = _evaluate_scope(mods, rel, file_shard, decorators, phases)
                    if kind == "full" or (kind == "shard" and payload != route) or (
                            kind != "shard" and file_shard != route):
                        return {}
                _apply_result(selected, route, None)
                continue

            if old is None:
                if (_python_importers(root, merge, path, excluded_refs)[0]
                        or _git_grep_blobs(root, merge, path, excluded_refs, ("*.sh",), (Path(path).stem,))):
                    return {}
                if not _apply_scope(selected, file_shard, *_evaluate_scope([new_mod], rel, file_shard, decorators, phases)):
                    return {}
                continue

            old_tests, new_tests = old_mod["tests"], new_mod["tests"]
            changed_or_added = {
                name for name in new_tests
                if name not in old_tests or old_mod["test_sources"][name] != new_mod["test_sources"][name]
            }
            deleted_tests = set(old_tests) - set(new_tests)
            non_tests_unchanged = ([ast.dump(n) for n in old_mod["non_tests"]]
                                   == [ast.dump(n) for n in new_mod["non_tests"]])

            if non_tests_unchanged and not deleted_tests:
                if not changed_or_added:
                    return {}
                if _no_in_file_callers(old, new, old_tests, changed_or_added):
                    for rev in (base, merge):
                        _, wildcard_or_mod, imported_names = _python_importers(root, rev, path, excluded_refs)
                        if (wildcard_or_mod or (imported_names & changed_or_added)
                                or _test_names_referenced_in_py(root, rev, path, excluded_refs, changed_or_added)
                                or _git_grep_blobs(root, rev, path, excluded_refs, ("*.sh",),
                                                   (Path(path).stem, *changed_or_added))):
                            return {}
                    if not _apply_scope(selected, file_shard, *_evaluate_scope(
                            mods, rel, file_shard, decorators, phases, test_names=changed_or_added)):
                        return {}
                    continue

            if any(_python_importers(root, rev, path, excluded_refs)[0]
                   or _git_grep_blobs(root, rev, path, excluded_refs, ("*.sh",), (Path(path).stem,))
                   for rev in (base, merge)):
                return {}

            if (not deleted_tests and changed_or_added
                    and _brand_new_private_only(old, old_mod, new_mod)
                    and _no_in_file_callers(old, new, old_tests, changed_or_added)):
                if not _apply_scope(selected, file_shard, *_evaluate_scope(
                        mods, rel, file_shard, decorators, phases, test_names=changed_or_added)):
                    return {}
                continue

            if not _apply_scope(selected, file_shard, *_evaluate_scope(mods, rel, file_shard, decorators, phases)):
                return {}
    except Exception as exc:
        print(f"::warning::IT impact selection failed; running full IT coverage: {exc}", file=sys.stderr)
        return {}

    if selected.get(1) is None and 1 in selected and selected.get(2) is None and 2 in selected:
        return {}
    return {shard: (None if nodes is None else sorted(set(nodes))) for shard, nodes in selected.items()}
