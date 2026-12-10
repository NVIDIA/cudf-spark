# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Detect affected standalone pytest cases, files, or phase-owning shards."""

# Examples (paths relative to integration_tests/src/main/python/):
#   parquet_test.py: edit only an assertion in test_parquet_decimal_scale_change_boundaries
#     -> {2: ["parquet_test.py::test_parquet_decimal_scale_change_boundaries"]}
#   cast_test.py (unimported): add new def test_* + private _helper/_const + additive import
#     -> {1: ["cast_test.py::test_new_case"]}
#   avro_test.py or iceberg/*_test.py -> {phase_shard: None} (full phase-owning shard)
#   parquet_test.py (imported by other tests): edit module-level helper -> {} (full IT)

import ast
import json
from pathlib import Path
import re
import subprocess
import warnings

from it import TEST_ROOT, shard_for

LOCAL_RULES_PATH = Path(__file__).resolve().parent / "impact-rules.json"
SPECIAL_PHASE_KEYS = frozenset({"files", "prefixes", "markers", "phase_only_markers", "excluded_shell_refs"})
FORBIDDEN_HOOKS = frozenset({"pytest_plugins", "pytest_collection_modifyitems", "pytest_generate_tests"})
TEST_FILE_RE = re.compile(r"[a-z0-9_]+_test\.py")
REL_TEST_FILE_RE = re.compile(r"(?:[a-z0-9_]+/)*[a-z0-9_]+_test\.py")
TEST_FUNC_RE = re.compile(r"test_[a-zA-Z0-9_]+")
MARKER_NAME_RE = re.compile(r"[A-Za-z_]\w*", re.ASCII)
PREFIX_RE = re.compile(r"(?:[a-z0-9_]+/)+")


def _valid_route(value, *, allow_full):
    """Return True for a shard route (1 or 2), plus 'full' when permitted."""
    if type(value) is int and value in (1, 2):
        return True
    return allow_full and value == "full"


def _load_special_phases(special_phases):
    """Validate and normalize special-phase config, loading from local impact-rules.json when None."""
    if special_phases is None:
        raw_rules = json.loads(LOCAL_RULES_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw_rules, dict) or "it_special_phases" not in raw_rules:
            raise ValueError("Missing it_special_phases in local impact-rules.json")
        special_phases = raw_rules["it_special_phases"]
    if not isinstance(special_phases, dict) or set(special_phases) != SPECIAL_PHASE_KEYS:
        raise ValueError("Invalid it_special_phases schema")

    files = special_phases["files"]
    if not isinstance(files, dict) or any(
            not isinstance(k, str) or not REL_TEST_FILE_RE.fullmatch(k) or not _valid_route(v, allow_full=True)
            for k, v in files.items()):
        raise ValueError("Invalid it_special_phases.files")

    prefixes = special_phases["prefixes"]
    if not isinstance(prefixes, dict) or any(
            not isinstance(k, str) or not PREFIX_RE.fullmatch(k) or not _valid_route(v, allow_full=True)
            for k, v in prefixes.items()):
        raise ValueError("Invalid it_special_phases.prefixes")

    markers = special_phases["markers"]
    if not isinstance(markers, dict) or any(
            not isinstance(k, str) or not MARKER_NAME_RE.fullmatch(k) or not _valid_route(v, allow_full=False)
            for k, v in markers.items()):
        raise ValueError("Invalid it_special_phases.markers")

    phase_only = special_phases["phase_only_markers"]
    if not isinstance(phase_only, list) or any(not isinstance(m, str) or m not in markers for m in phase_only):
        raise ValueError("Invalid it_special_phases.phase_only_markers")

    excluded = special_phases["excluded_shell_refs"]
    if not isinstance(excluded, list) or any(
            not isinstance(p, str) or not p or p.startswith(("-", ":(")) for p in excluded):
        raise ValueError("Invalid it_special_phases.excluded_shell_refs")

    return {
        "files": dict(files),
        "prefixes": sorted(prefixes.items(), key=lambda item: len(item[0]), reverse=True),
        "markers": dict(markers),
        "phase_only_markers": frozenset(phase_only),
        "excluded_shell_refs": tuple(excluded),
    }


def _git_show_optional(root, rev, path):
    """Return UTF-8 file contents at rev, or None when the path does not exist in that commit."""
    exists = subprocess.run(["git", "cat-file", "-e", f"{rev}:{path}"],
                            cwd=root, capture_output=True)
    if exists.returncode != 0:
        subprocess.check_call(["git", "cat-file", "-e", f"{rev}^{{commit}}"],
                              cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return None
    return subprocess.check_output(["git", "show", f"{rev}:{path}"], cwd=root).decode("utf-8")


def _special_markers_in_node(node, phase_markers):
    """Return any special-phase marker names referenced as identifiers or attributes in an AST node."""
    found = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in phase_markers:
            found.add(sub.id)
        elif isinstance(sub, ast.Attribute) and sub.attr in phase_markers:
            found.add(sub.attr)
    return found


def _mark_nodes(expr):
    """Expand a marks= or pytestmark expression into individual decorator/marker AST nodes."""
    if isinstance(expr, ast.Constant) and expr.value is None:
        return []
    if isinstance(expr, (ast.List, ast.Tuple)):
        nodes = []
        for elt in expr.elts:
            nodes.extend(_mark_nodes(elt))
        return nodes
    if isinstance(expr, ast.IfExp):
        return _mark_nodes(expr.body) + _mark_nodes(expr.orelse)
    return [expr]


def _parametrize_marks_ok(argvalues, decorators):
    """Verify any pytest.param(..., marks=...) inside parametrize values uses allowed decorators."""
    for sub in ast.walk(argvalues):
        if not isinstance(sub, ast.Call):
            continue
        callee = ast.unparse(sub.func)
        if callee not in {"pytest.param", "param"}:
            continue
        for kw in sub.keywords:
            if kw.arg != "marks":
                continue
            for mark in _mark_nodes(kw.value):
                if not ordinary_decorator(mark, decorators):
                    return False
    return True


def ordinary_decorator(node, decorators):
    """Check that a test decorator is allowed for targeting, including expanded parametrize forms."""
    marker = ast.unparse(node.func if isinstance(node, ast.Call) else node)
    if marker not in decorators:
        return False
    if marker == "pytest.mark.parametrize":
        if not isinstance(node, ast.Call) or len(node.args) > 2:
            return False
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            return False
        seen_kw = set()
        argnames = node.args[0] if len(node.args) >= 1 else None
        argvalues = node.args[1] if len(node.args) >= 2 else None
        for kw in node.keywords:
            if kw.arg is None or kw.arg not in {"argnames", "argvalues", "ids"} or kw.arg in seen_kw:
                return False
            seen_kw.add(kw.arg)
            if kw.arg == "argnames":
                if argnames is not None:
                    return False
                argnames = kw.value
            elif kw.arg == "argvalues":
                if argvalues is not None:
                    return False
                argvalues = kw.value
        if argnames is None or argvalues is None:
            return False
        if isinstance(argnames, ast.Constant):
            if not isinstance(argnames.value, str):
                return False
        elif not isinstance(argnames, (ast.Tuple, ast.List, ast.Name)):
            return False
        return _parametrize_marks_ok(argvalues, decorators)
    return True


def _arg_names(args):
    """Return parameter names bound by a function or lambda argument list."""
    names = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def _bind_target_names(target, bound):
    """Add bare Name targets bound by an assignment or comprehension target."""
    if isinstance(target, ast.Name):
        bound.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _bind_target_names(elt, bound)
    elif isinstance(target, ast.Starred):
        _bind_target_names(target.value, bound)


def _scope_locals(stmts):
    """Return (local_bound, explicit_globals) directly within one function scope, excluding nested scopes."""
    bound, explicit_globals, nonlocals = set(), set(), set()

    def visit(n):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
            return
        if isinstance(n, ast.Lambda):
            return
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # Walrus targets (:=) inside comprehensions bind in the enclosing function scope.
            for sub in ast.walk(n):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    bound.add(sub.target.id)
            return
        if isinstance(n, ast.ExceptHandler):
            # ExceptHandler.name is scoped only to its handler body and deleted on exit.
            for child in n.body:
                visit(child)
            return
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, ast.Global):
            explicit_globals.update(n.names)
        elif isinstance(n, ast.Nonlocal):
            nonlocals.update(n.names)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for alias in n.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name.split(".", 1)[0])
        for child in ast.iter_child_nodes(n):
            visit(child)

    for stmt in stmts:
        visit(stmt)
    return bound - explicit_globals - nonlocals, explicit_globals


def _collect_free(node, bound, out):
    """Recursively collect free ast.Name loads respecting Python function, comprehension and except scopes."""
    if node is None:
        return
    if isinstance(node, ast.Name):
        if isinstance(node.ctx, ast.Load) and node.id not in bound:
            out.add(node.id)
        return
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = node.args
        for extra in (*node.decorator_list, *args.defaults, *(d for d in args.kw_defaults if d is not None),
                      node.returns):
            _collect_free(extra, bound, out)
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
            if arg is not None and arg.annotation is not None:
                _collect_free(arg.annotation, bound, out)
        local_bound, explicit_globals = _scope_locals(node.body)
        child_bound = (bound - explicit_globals) | _arg_names(args) | local_bound
        for stmt in node.body:
            _collect_free(stmt, child_bound, out)
        return
    if isinstance(node, ast.Lambda):
        args = node.args
        for extra in (*args.defaults, *(d for d in args.kw_defaults if d is not None)):
            _collect_free(extra, bound, out)
        _collect_free(node.body, bound | _arg_names(args), out)
        return
    if isinstance(node, ast.ClassDef):
        for extra in (*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)):
            _collect_free(extra, bound, out)
        # Class scope is skipped by nested methods in Python; keeping enclosing bound is sound.
        for stmt in node.body:
            _collect_free(stmt, bound, out)
        return
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        comp_bound = set(bound)
        for idx, gen in enumerate(node.generators):
            # Outermost comprehension iterator evaluates in enclosing scope; inner ones in comprehension scope.
            _collect_free(gen.iter, bound if idx == 0 else comp_bound, out)
            _collect_free(gen.target, comp_bound, out)
            _bind_target_names(gen.target, comp_bound)
            for cond in gen.ifs:
                _collect_free(cond, comp_bound, out)
        if isinstance(node, ast.DictComp):
            _collect_free(node.key, comp_bound, out)
            _collect_free(node.value, comp_bound, out)
        else:
            _collect_free(node.elt, comp_bound, out)
        return
    if isinstance(node, ast.ExceptHandler):
        _collect_free(node.type, bound, out)
        handler_bound = bound | ({node.name} if node.name else set())
        for stmt in node.body:
            _collect_free(stmt, handler_bound, out)
        return
    for child in ast.iter_child_nodes(node):
        _collect_free(child, bound, out)


def _free_loaded_names(node):
    """Return identifier names loaded inside a function or statement without a local binding."""
    out = set()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        _collect_free(node, frozenset(), out)
        return out
    if isinstance(node, ast.Assign):
        _collect_free(node.value, frozenset(), out)
        for target in node.targets:
            if not isinstance(target, ast.Name):
                _collect_free(target, frozenset(), out)
        return out
    if isinstance(node, ast.AnnAssign):
        if node.annotation is not None:
            _collect_free(node.annotation, frozenset(), out)
        if node.value is not None:
            _collect_free(node.value, frozenset(), out)
        if not isinstance(node.target, ast.Name):
            _collect_free(node.target, frozenset(), out)
        return out
    _collect_free(node, frozenset(), out)
    return out


def _stmt_source(lines, node):
    """Return the exact source lines for a top-level statement, including any decorators."""
    start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))]) - 1
    return "".join(lines[start:node.end_lineno])


def _is_premerge_ci_1_pytestmark(node):
    """Return True for a module-level pytestmark = [pytest.mark.premerge_ci_1] statement."""
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
        return False
    target = node.targets[0]
    if not isinstance(target, ast.Name) or target.id != "pytestmark":
        return False
    marks = _mark_nodes(node.value)
    return len(marks) == 1 and ast.unparse(marks[0]) == "pytest.mark.premerge_ci_1"


def _extract_pytestmark_nodes(tree):
    """Return (simple_ok, mark_nodes) for module-level pytestmark assignments."""
    marks = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "pytestmark":
            marks.extend(m for m in _mark_nodes(node.value) if ast.unparse(m) != "pytest.mark.premerge_ci_1")
            continue
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "pytestmark" and node.value is not None:
            marks.extend(m for m in _mark_nodes(node.value) if ast.unparse(m) != "pytest.mark.premerge_ci_1")
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id == "pytestmark":
                return False, marks
    return True, marks


def _has_forbidden_hooks(tree):
    """Return True if the module defines or references pytest collection/plugin hooks."""
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Name) and sub.id in FORBIDDEN_HOOKS:
            return True
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name in FORBIDDEN_HOOKS:
            return True
    return False


def _stmt_defined_names(node):
    """Return (kind, names) classifying a non-test top-level statement for private-helper tracking."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return "import", set()
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
        return "docstring", set()
    if isinstance(node, ast.FunctionDef) and node.name.startswith("_") and not node.decorator_list:
        return "private", {node.name}
    if isinstance(node, ast.Assign):
        names = set()
        for target in node.targets:
            if not isinstance(target, ast.Name) or not target.id.startswith("_"):
                return "other", set()
            names.add(target.id)
        return ("private", names) if names else ("other", set())
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id.startswith("_"):
        return "private", {node.target.id}
    return "other", set()


def _import_bindings(stmts):
    """Extract ({local_name: binding_tuple}, has_star) from top-level import statements."""
    bindings = {}
    has_star = False
    for node in stmts:
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".", 1)[0]
                bindings[local] = ("import", alias.name, alias.asname)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    has_star = True
                else:
                    local = alias.asname or alias.name
                    bindings[local] = ("from", node.level, node.module, alias.name)
    return bindings, has_star


def _parse_ast(source):
    """Parse Python source without emitting SyntaxWarning noise from legacy test escape sequences."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


def _parse_module(source):
    """Parse a test module into tests, non-test statements, pytestmark info, and symbol tables."""
    tree = _parse_ast(source)
    if _has_forbidden_hooks(tree):
        return None
    lines = source.splitlines(keepends=True)
    tests = {}
    test_sources = {}
    non_tests = []
    class_tests = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and TEST_FUNC_RE.fullmatch(node.name):
            if node.name in tests:
                return None
            tests[node.name] = node
            test_sources[node.name] = _stmt_source(lines, node)
            continue
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            methods = [m for m in node.body if isinstance(m, ast.FunctionDef) and TEST_FUNC_RE.fullmatch(m.name)]
            if methods:
                class_tests.append((node, methods))
        if not _is_premerge_ci_1_pytestmark(node):
            non_tests.append(node)
    pm_simple, pm_marks = _extract_pytestmark_nodes(tree)
    return {
        "tree": tree,
        "tests": tests,
        "test_sources": test_sources,
        "non_tests": non_tests,
        "class_tests": class_tests,
        "pm_simple": pm_simple,
        "pm_marks": pm_marks,
    }


def _module_defs_by_name(non_tests):
    """Map top-level defined names (private or public) to their AST nodes."""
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


def _transitive_decorator_defs(nodes, defs_by_name):
    """Return all module-level definition nodes transitively referenced by decorator AST nodes."""
    result = []
    pending = set()
    for node in nodes:
        pending.update(_free_loaded_names(node))
    visited = set()
    while pending:
        name = pending.pop()
        if name in visited or name not in defs_by_name:
            continue
        visited.add(name)
        for defn in defs_by_name[name]:
            result.append(defn)
            pending.update(_free_loaded_names(defn))
    return result


def _transitive_special_markers(nodes, defs_by_name, phase_markers):
    """Collect special-phase markers on nodes and on module definitions they reference."""
    found = set()
    for node in nodes:
        found.update(_special_markers_in_node(node, phase_markers))
    for defn in _transitive_decorator_defs(nodes, defs_by_name):
        found.update(_special_markers_in_node(defn, phase_markers))
    return found


def _decorators_allowed(nodes, defs_by_name, decorators):
    """Check decorators and any pytest.param(..., marks=...) inside referenced module constants."""
    if not all(ordinary_decorator(d, decorators) for d in nodes):
        return False
    for defn in _transitive_decorator_defs(nodes, defs_by_name):
        if not _parametrize_marks_ok(defn, decorators):
            return False
    return True


def _exclude_pathspecs(excluded_refs, path):
    """Build git grep pathspec exclusions from configured excluded refs plus the changed file."""
    return [*(f":(exclude){ref}" for ref in excluded_refs), f":(exclude){path}"]


def _python_importers(root, rev, path, excluded_refs):
    """Inspect other Python files at rev for imports or dynamic references to path's module stem."""
    stem = Path(path).stem
    found = subprocess.run(
        ["git", "grep", "-I", "-l", "-z", "-F", "-w", "-e", stem, rev, "--",
         "*.py", *_exclude_pathspecs(excluded_refs, path)],
        capture_output=True, cwd=root, encoding="utf-8")
    if found.returncode == 1:
        return False, False, set()
    found.check_returncode()
    is_imported = False
    wildcard_or_module = False
    imported_names = set()
    for blob in found.stdout.rstrip("\0").split("\0"):
        if not blob:
            continue
        tree = _parse_ast(subprocess.check_output(["git", "show", blob], cwd=root))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(alias.name.split(".")[-1] == stem for alias in node.names):
                    is_imported = True
                    wildcard_or_module = True
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[-1] == stem:
                is_imported = True
                for alias in node.names:
                    if alias.name == "*":
                        wildcard_or_module = True
                    else:
                        imported_names.add(alias.name)
                node.module = None
        if re.search(rf"\b{re.escape(stem)}\b", ast.dump(tree)):
            is_imported = True
            wildcard_or_module = True
    return is_imported, wildcard_or_module, imported_names


def _shell_referenced(root, rev, path, excluded_refs, names=()):
    """Check whether standalone shell scripts at rev reference the module stem or test names."""
    words = [Path(path).stem, *names]
    patterns = [arg for word in words for arg in ("-e", word)]
    found = subprocess.run(
        ["git", "grep", "-I", "-l", "-z", "-F", "-w", *patterns, rev, "--",
         "*.sh", *_exclude_pathspecs(excluded_refs, path)],
        capture_output=True, cwd=root, encoding="utf-8")
    if found.returncode == 1:
        return False
    found.check_returncode()
    return True


def _test_names_referenced_in_py(root, rev, path, excluded_refs, names):
    """Check whether other Python files at rev reference any of the given test names."""
    if not names:
        return False
    patterns = [arg for word in names for arg in ("-e", word)]
    found = subprocess.run(
        ["git", "grep", "-I", "-l", "-z", "-F", "-w", *patterns, rev, "--",
         "*.py", *_exclude_pathspecs(excluded_refs, path)],
        capture_output=True, cwd=root, encoding="utf-8")
    if found.returncode == 1:
        return False
    found.check_returncode()
    word_re = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in names) + r")\b")
    for blob in found.stdout.rstrip("\0").split("\0"):
        if not blob:
            continue
        tree = _parse_ast(subprocess.check_output(["git", "show", blob], cwd=root))
        if word_re.search(ast.dump(tree)):
            return True
    return False


def _route_special_shards(special_markers, all_phase_only, file_shard, phase_markers):
    """Resolve special-phase markers to a single full shard, or None when cross-shard full IT is needed."""
    phase_shards = {phase_markers[m] for m in special_markers}
    needed = set(phase_shards)
    if not all_phase_only:
        needed.add(file_shard)
    if len(needed) == 1:
        return next(iter(needed))
    return None


def _file_has_tests(mod):
    """Return True if the parsed module defines at least one top-level or Test-class test."""
    return bool(mod["tests"] or mod["class_tests"])


def _known_decorators(decorators, phase_markers):
    """Return allowed target decorators plus known special-phase marker names."""
    known = set(decorators)
    for marker in phase_markers:
        known.add(marker)
        known.add(f"pytest.mark.{marker}")
    return known


def _evaluate_whole_file(mod_list, rel, file_shard, decorators, phases):
    """Decide file target, single full phase shard, or full IT ({}) for a whole-file scope."""
    if not _file_has_tests(mod_list[-1]):
        return "full", None
    phase_markers = phases["markers"]
    phase_only_markers = phases["phase_only_markers"]
    known = _known_decorators(decorators, phase_markers)
    all_special = set()
    all_phase_only = True
    for mod in mod_list:
        if not mod["pm_simple"]:
            return "full", None
        defs = _module_defs_by_name(mod["non_tests"])
        if not _decorators_allowed(mod["pm_marks"], defs, known):
            return "full", None
        pm_special = _transitive_special_markers(mod["pm_marks"], defs, phase_markers)
        all_special.update(pm_special)
        pm_is_phase_only = bool(pm_special & phase_only_markers)
        for fn in mod["tests"].values():
            if not _decorators_allowed(fn.decorator_list, defs, known):
                return "full", None
            fn_special = _transitive_special_markers(fn.decorator_list, defs, phase_markers)
            all_special.update(fn_special)
            if not (pm_is_phase_only or (fn_special & phase_only_markers)):
                all_phase_only = False
        for cls, methods in mod["class_tests"]:
            if not _decorators_allowed(cls.decorator_list, defs, known):
                return "full", None
            cls_special = _transitive_special_markers(cls.decorator_list, defs, phase_markers)
            all_special.update(cls_special)
            cls_is_phase_only = pm_is_phase_only or bool(cls_special & phase_only_markers)
            for m in methods:
                if not _decorators_allowed(m.decorator_list, defs, known):
                    return "full", None
                m_special = _transitive_special_markers(m.decorator_list, defs, phase_markers)
                all_special.update(m_special)
                if not (cls_is_phase_only or (m_special & phase_only_markers)):
                    all_phase_only = False

    if all_special:
        shard = _route_special_shards(all_special, all_phase_only, file_shard, phase_markers)
        return ("shard", shard) if shard is not None else ("full", None)
    return "targets", [rel]


def _evaluate_test_subset(old_mod, new_mod, names, rel, file_shard, decorators, phases):
    """Decide node targets, single full phase shard, or full IT ({}) for specific test functions."""
    if not names:
        return "full", None
    phase_markers = phases["markers"]
    phase_only_markers = phases["phase_only_markers"]
    known = _known_decorators(decorators, phase_markers)
    mods = [m for m in (old_mod, new_mod) if m is not None]
    all_special = set()
    all_phase_only = True
    for mod in mods:
        if not mod["pm_simple"]:
            return "full", None
        defs = _module_defs_by_name(mod["non_tests"])
        if not _decorators_allowed(mod["pm_marks"], defs, known):
            return "full", None
        pm_special = _transitive_special_markers(mod["pm_marks"], defs, phase_markers)
        all_special.update(pm_special)
        pm_is_phase_only = bool(pm_special & phase_only_markers)
        for name in names:
            fn = mod["tests"].get(name)
            if fn is None:
                continue
            if not _decorators_allowed(fn.decorator_list, defs, known):
                return "full", None
            fn_special = _transitive_special_markers(fn.decorator_list, defs, phase_markers)
            all_special.update(fn_special)
            if not (pm_is_phase_only or (fn_special & phase_only_markers)):
                all_phase_only = False

    if all_special:
        shard = _route_special_shards(all_special, all_phase_only, file_shard, phase_markers)
        return ("shard", shard) if shard is not None else ("full", None)
    return "targets", [f"{rel}::{name}" for name in sorted(names)]


def _analyze_private_non_test_diff(old_mod, new_mod):
    """Return (private_only, dirty_names) for non-test top-level edits in an unimported module."""
    old_non_imports = [n for n in old_mod["non_tests"] if not isinstance(n, (ast.Import, ast.ImportFrom))]
    new_non_imports = [n for n in new_mod["non_tests"] if not isinstance(n, (ast.Import, ast.ImportFrom))]

    old_imports, old_star = _import_bindings(old_mod["non_tests"])
    new_imports, new_star = _import_bindings(new_mod["non_tests"])
    if new_star and not old_star:
        return False, set()
    for name, binding in old_imports.items():
        if new_imports.get(name) != binding:
            return False, set()
    added_imports = set(new_imports) - set(old_imports)

    old_dumps = [ast.dump(n) for n in old_non_imports]
    new_dumps = [ast.dump(n) for n in new_non_imports]
    old_counts = {}
    for d in old_dumps:
        old_counts[d] = old_counts.get(d, 0) + 1
    new_counts = {}
    for d in new_dumps:
        new_counts[d] = new_counts.get(d, 0) + 1

    dirty = set()
    for node, dump in zip(old_non_imports, old_dumps):
        if old_counts[dump] != new_counts.get(dump, 0):
            kind, names = _stmt_defined_names(node)
            if kind == "docstring":
                continue
            if kind != "private":
                return False, set()
            dirty.update(names)
    for node, dump in zip(new_non_imports, new_dumps):
        if new_counts[dump] != old_counts.get(dump, 0):
            kind, names = _stmt_defined_names(node)
            if kind == "docstring":
                continue
            if kind != "private":
                return False, set()
            dirty.update(names)

    # Check if an added import shadows a free name already loaded by an existing statement or test.
    if added_imports:
        old_free_non_tests = set()
        for node in old_non_imports:
            old_free_non_tests.update(_free_loaded_names(node))
        if added_imports & old_free_non_tests:
            return False, set()
        for fn in old_mod["tests"].values():
            dirty.update(added_imports & _free_loaded_names(fn))

    # Propagate dirty private names through remaining top-level non-test definitions.
    changed = True
    while changed:
        changed = False
        for mod in (old_mod, new_mod):
            for node in mod["non_tests"]:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                if not (_free_loaded_names(node) & dirty):
                    continue
                kind, names = _stmt_defined_names(node)
                if kind != "private":
                    return False, set()
                if not names.issubset(dirty):
                    dirty.update(names)
                    changed = True
    return True, dirty


def _close_in_file_test_refs(old_mod, new_mod, names):
    """Expand affected test names to include any in-file tests referencing them; return None if non-tests do."""
    affected = set(names)
    for mod in (old_mod, new_mod):
        for node in mod["non_tests"]:
            if _free_loaded_names(node) & affected:
                return None
    changed = True
    while changed:
        changed = False
        for mod in (old_mod, new_mod):
            for test_name, fn in mod["tests"].items():
                if test_name not in affected and (_free_loaded_names(fn) & affected):
                    affected.add(test_name)
                    changed = True
    return affected


def _record_result(selected, shard, items):
    """Merge a shard target list or full-shard marker (None) into selected."""
    if items is None:
        selected[shard] = None
    elif shard not in selected or selected[shard] is not None:
        selected.setdefault(shard, []).extend(items)


def _match_prefix_route(rel, prefixes):
    """Return the configured shard/'full' route for the longest matching prefix, or None."""
    for prefix, route in prefixes:
        if rel.startswith(prefix) and REL_TEST_FILE_RE.fullmatch(rel[len(prefix):]):
            return route
    return None


def affected_cases(root, base, merge, paths, decorators, *, special_phases=None):
    """Return shard -> targeted pytest node IDs/filenames (or None for full shard), or {} for full IT."""
    if not paths:
        return {}
    selected = {}
    try:
        phases = _load_special_phases(special_phases)
        phase_files = phases["files"]
        phase_prefixes = phases["prefixes"]
        phase_markers = phases["markers"]
        excluded_refs = phases["excluded_shell_refs"]

        for path in paths:
            rel_path = Path(path)
            if not rel_path.is_relative_to(TEST_ROOT):
                return {}
            rel = rel_path.relative_to(TEST_ROOT).as_posix()
            file_route = phase_files.get(rel)
            prefix_route = _match_prefix_route(rel, phase_prefixes) if file_route is None else None
            if file_route is None and prefix_route is None and not TEST_FILE_RE.fullmatch(rel):
                return {}

            old = _git_show_optional(root, base, path)
            new = _git_show_optional(root, merge, path)
            if new is None:
                return {}  # Deleted test file -> full IT.

            new_mod = _parse_module(new)
            old_mod = _parse_module(old) if old is not None else None
            if new_mod is None or (old is not None and old_mod is None):
                return {}

            file_shard = shard_for(rel, root)

            # Files explicitly configured for special it.sh phases never exit-0 via default targeted mode.
            if file_route is not None:
                if file_route == "full":
                    return {}
                revs = (base, merge) if old is not None else (merge,)
                if any(_python_importers(root, rev, path, excluded_refs)[0] for rev in revs):
                    return {}
                mods = [m for m in (old_mod, new_mod) if m is not None]
                if any(phase_markers[m] != file_route
                       for mod in mods for m in _special_markers_in_node(mod["tree"], phase_markers)):
                    return {}
                if file_route != file_shard:
                    kind, payload = _evaluate_whole_file(mods, rel, file_shard, decorators, phases)
                    if kind != "shard" or payload != file_route:
                        return {}
                _record_result(selected, file_route, None)
                continue

            # Configured subdirectory prefixes (e.g. iceberg/) route to their configured shard or full IT.
            if prefix_route is not None:
                if prefix_route == "full":
                    return {}
                revs = (base, merge) if old is not None else (merge,)
                if any(_python_importers(root, rev, path, excluded_refs)[0] for rev in revs):
                    return {}
                mods = [m for m in (old_mod, new_mod) if m is not None]
                kind, payload = _evaluate_whole_file(mods, rel, file_shard, decorators, phases)
                if kind == "full" or (kind == "shard" and payload != prefix_route) or (
                        kind != "shard" and file_shard != prefix_route):
                    return {}
                _record_result(selected, prefix_route, None)
                continue

            # Newly added top-level *_test.py file.
            if old is None:
                if _python_importers(root, merge, path, excluded_refs)[0] or _shell_referenced(
                        root, merge, path, excluded_refs):
                    return {}
                kind, payload = _evaluate_whole_file([new_mod], rel, file_shard, decorators, phases)
                if kind == "full":
                    return {}
                _record_result(selected, payload if kind == "shard" else file_shard,
                               None if kind == "shard" else payload)
                continue

            # Modified existing top-level *_test.py file.
            old_tests, new_tests = old_mod["tests"], new_mod["tests"]
            changed_or_added = {
                name for name in new_tests
                if name not in old_tests or old_mod["test_sources"][name] != new_mod["test_sources"][name]
            }
            deleted_tests = set(old_tests) - set(new_tests)
            old_non_dumps = [ast.dump(n) for n in old_mod["non_tests"]]
            new_non_dumps = [ast.dump(n) for n in new_mod["non_tests"]]
            non_tests_unchanged = old_non_dumps == new_non_dumps

            if non_tests_unchanged:
                surviving_deleted_callers = set()
                if deleted_tests:
                    deleted_closure = _close_in_file_test_refs(old_mod, new_mod, deleted_tests)
                    if deleted_closure is None:
                        return {}
                    surviving_deleted_callers = (deleted_closure - deleted_tests) & set(new_tests)
                seed = changed_or_added | surviving_deleted_callers
                if not seed:
                    return {}
                affected = _close_in_file_test_refs(old_mod, new_mod, seed)
                if affected is None:
                    return {}
                affected_surviving = affected & set(new_tests)
                if not affected_surviving:
                    return {}
                for rev in (base, merge):
                    _, wildcard_or_mod, imported_names = _python_importers(root, rev, path, excluded_refs)
                    if (wildcard_or_mod or (imported_names & (affected | deleted_tests))
                            or _test_names_referenced_in_py(root, rev, path, excluded_refs, affected | deleted_tests)
                            or _shell_referenced(root, rev, path, excluded_refs, affected | deleted_tests)):
                        return {}
                kind, payload = _evaluate_test_subset(
                    old_mod, new_mod, affected_surviving, rel, file_shard, decorators, phases
                )
                if kind == "full":
                    return {}
                _record_result(selected, payload if kind == "shard" else file_shard,
                               None if kind == "shard" else payload)
                continue

            # Non-test / module-level code changed: imported modules must widen to full IT.
            if any(_python_importers(root, rev, path, excluded_refs)[0]
                   or _shell_referenced(root, rev, path, excluded_refs)
                   for rev in (base, merge)):
                return {}

            private_only, dirty_names = _analyze_private_non_test_diff(old_mod, new_mod)
            if private_only:
                deleted_ok = True
                affected = set(changed_or_added)
                if deleted_tests:
                    deleted_closure = _close_in_file_test_refs(old_mod, new_mod, deleted_tests)
                    if deleted_closure is None:
                        deleted_ok = False
                    else:
                        affected.update((deleted_closure - deleted_tests) & set(new_tests))
                if deleted_ok:
                    for mod in (old_mod, new_mod):
                        for name, fn in mod["tests"].items():
                            if _free_loaded_names(fn) & dirty_names:
                                affected.add(name)
                    if affected:
                        closed = _close_in_file_test_refs(old_mod, new_mod, affected)
                        closed_surviving = (closed & set(new_tests)) if closed is not None else set()
                        if closed_surviving:
                            kind, payload = _evaluate_test_subset(
                                old_mod, new_mod, closed_surviving, rel, file_shard, decorators, phases
                            )
                            if kind == "full":
                                return {}
                            _record_result(selected, payload if kind == "shard" else file_shard,
                                           None if kind == "shard" else payload)
                            continue

            # Unimported module-level edit that could not narrow to specific tests -> whole file or phase shard.
            kind, payload = _evaluate_whole_file([old_mod, new_mod], rel, file_shard, decorators, phases)
            if kind == "full":
                return {}
            _record_result(selected, payload if kind == "shard" else file_shard,
                           None if kind == "shard" else payload)
    except (OSError, subprocess.CalledProcessError, SyntaxError, UnicodeError, ValueError, RecursionError):
        return {}

    if selected.get(1) is None and 1 in selected and selected.get(2) is None and 2 in selected:
        return {}
    return {shard: (None if nodes is None else sorted(set(nodes))) for shard, nodes in selected.items()}
