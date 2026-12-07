"""Backward Feature Stripping (FeatureBench-style) task synthesis engine.

Constructs hard, multi-file end-to-end tasks directly from a repository's current HEAD:
1. Dynamically traces line execution of target F2P tests vs. P2P regression tests via
   zero-dependency stdlib `sys.settrace` (or precomputed coverage maps).
2. Identifies AST units (functions, methods, internal classes) exclusively covered by F2P
   with zero overlap in P2P regression execution.
3. Strips implementation bodies & docstrings (stubbing public entry points with
   `NotImplementedError` and deleting unreferenced F2P-exclusive internal helpers).
4. Detects white-box test coupling to private/deleted internal symbols and scans for
   residual clue leakage.
5. Emits a standard StoicEval immutable task package (`base.tar.gz` with hidden F2P tests
   removed + `reference.patch` + `tests.patch` + `source.json` with tiered `f2p_weights`)
   ready for `LiveEvalPipeline.process_task` and the 4-layer stratified scorer.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any

from stoiceval_live.config import EngineConfig, RepoProfile, matches_any_glob
from stoiceval_live.runtime.runners import PytestRunner
from stoiceval_live.runtime.scorer import classify_f2p_check_tiers
from stoiceval_live.select.selector import (
    EXCLUDED_SECURITY,
    HARD_FEATURE,
    STATE_TOPIC,
    is_non_code_pr,
)
from stoiceval_live.utils import UTC, atomic_write_json, format_iso, run_pgroup
from stoiceval_live.watch.github import github_rest_get

_TRACE_PLUGIN_FILENAME = "_stoiceval_trace_plugin.py"
_TRACE_PLUGIN_SOURCE = r'''
import json
import os
from pathlib import Path
import sys
import threading

_ROOT = Path(os.environ["STOICEVAL_TRACE_ROOT"]).resolve()
_ROOT_STR = str(_ROOT) + os.sep
_OUT = Path(os.environ["STOICEVAL_TRACE_OUT"])
_HITS = {}
_RESOLVED_CACHE = {}
_BACKEND = "sys.settrace"
_MON_TOOL_ID = None
_MON_STARTED = False


def _match_root(raw_fn):
    cached = _RESOLVED_CACHE.get(raw_fn)
    if cached is not None:
        return cached
    if raw_fn.startswith(_ROOT_STR):
        rel = raw_fn[len(_ROOT_STR):].replace(os.sep, "/")
    else:
        try:
            rel = Path(raw_fn).resolve().relative_to(_ROOT).as_posix()
        except (ValueError, OSError):
            rel = ""
    _RESOLVED_CACHE[raw_fn] = rel
    return rel


# --- PEP 669 sys.monitoring backend (Python 3.12+) ---

def _try_acquire_monitoring():
    global _MON_TOOL_ID, _BACKEND
    mon = getattr(sys, "monitoring", None)
    if mon is None:
        return False
    candidates = [
        getattr(mon, "COVERAGE_ID", 1),
        getattr(mon, "PROFILER_ID", 2),
        4,
        5,
    ]
    for tid in candidates:
        try:
            mon.use_tool_id(tid, "stoiceval_stripper")
            _MON_TOOL_ID = tid
            _BACKEND = "sys.monitoring"
            return True
        except ValueError:
            continue
    return False


def _mon_on_py_start(code, instruction_offset):
    rel = _match_root(code.co_filename)
    if rel:
        sys.monitoring.set_local_events(_MON_TOOL_ID, code, sys.monitoring.events.LINE)
    return sys.monitoring.DISABLE


def _mon_on_line(code, line_number):
    rel = _match_root(code.co_filename)
    if rel:
        bucket = _HITS.get(rel)
        if bucket is None:
            bucket = set()
            _HITS[rel] = bucket
        bucket.add(line_number)
    return sys.monitoring.DISABLE


# --- sys.settrace fallback (Python 3.11 or occupied monitoring tool IDs) ---

def _line_tracer(frame, event, arg):
    if event == "line":
        rel = _match_root(frame.f_code.co_filename)
        if rel:
            bucket = _HITS.get(rel)
            if bucket is None:
                bucket = set()
                _HITS[rel] = bucket
            bucket.add(frame.f_lineno)
    return _line_tracer


def _call_tracer(frame, event, arg):
    if event == "call":
        if _match_root(frame.f_code.co_filename):
            return _line_tracer
        return None
    return None


def pytest_sessionstart(session):
    _try_acquire_monitoring()


def pytest_runtest_setup(item):
    global _MON_STARTED
    if _MON_TOOL_ID is not None:
        if not _MON_STARTED:
            mon = sys.monitoring
            mon.register_callback(_MON_TOOL_ID, mon.events.PY_START, _mon_on_py_start)
            mon.register_callback(_MON_TOOL_ID, mon.events.LINE, _mon_on_line)
            mon.set_events(_MON_TOOL_ID, mon.events.PY_START)
            _MON_STARTED = True
    else:
        sys.settrace(_call_tracer)
        threading.settrace(_call_tracer)


def pytest_runtest_teardown(item, nextitem):
    if _MON_TOOL_ID is None:
        sys.settrace(None)
        threading.settrace(None)


def pytest_sessionfinish(session, exitstatus):
    if _MON_TOOL_ID is not None:
        mon = sys.monitoring
        try:
            mon.set_events(_MON_TOOL_ID, 0)
            mon.register_callback(_MON_TOOL_ID, mon.events.PY_START, None)
            mon.register_callback(_MON_TOOL_ID, mon.events.LINE, None)
            mon.free_tool_id(_MON_TOOL_ID)
        except Exception:
            pass
    else:
        sys.settrace(None)
        threading.settrace(None)

    payload = {
        "backend": _BACKEND,
        "hits": {rel: sorted(lines) for rel, lines in _HITS.items()},
    }
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    _OUT.write_text(json.dumps(payload), encoding="utf-8")
'''


@dataclass(frozen=True)
class StripConfig:
    """Difficulty slider, anti-contamination recency window, and safety policies."""

    min_units: int = 1
    max_units: int = 80
    min_files: int = 1
    max_files: int = 15
    min_stripped_lines: int = 8
    min_unit_body_lines: int = 1
    strip_globs: tuple[str, ...] = ()
    strip_internal_helpers: bool = True
    whitebox_policy: str = "flag"  # "flag" | "exclude" | "preserve_stub"
    strip_docs_and_changelogs: bool = True
    strict_residual_gate: bool = True
    recent_days: int | None = None
    min_recent_unit_ratio: float = 0.5
    allow_shallow_recency: bool = False
    stub_message: str = "Feature stripped for StoicEval benchmark"
    trace_timeout_sec: int = 300


@dataclass(frozen=True)
class StripUnit:
    """One AST unit selected for stubbing or deletion."""

    path: str
    qualname: str
    name: str
    kind: str  # "function" | "method" | "class"
    start_line: int
    body_start_line: int
    end_line: int
    action: str  # "stub" | "delete"
    is_public: bool
    hit_lines: int
    body_lines: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "qualname": self.qualname,
            "name": self.name,
            "kind": self.kind,
            "start_line": self.start_line,
            "body_start_line": self.body_start_line,
            "end_line": self.end_line,
            "action": self.action,
            "is_public": self.is_public,
            "hit_lines": self.hit_lines,
            "body_lines": self.body_lines,
        }


@dataclass
class WhiteboxCouplingReport:
    """Report of F2P test nodes that couple to private or deleted internal symbols."""

    clean_checks: list[str]
    coupled_checks: list[str]
    details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean_count": len(self.clean_checks),
            "coupled_count": len(self.coupled_checks),
            "clean_checks": list(self.clean_checks),
            "coupled_checks": list(self.coupled_checks),
            "details": list(self.details),
        }


class StripValidationError(ValueError):
    """Raised when a feature cannot be cleanly isolated within difficulty/safety constraints."""


# ---------------------------------------------------------------------------
# Step 1: Zero-dependency dynamic execution tracer (PEP 669 sys.monitoring + settrace fallback)
# ---------------------------------------------------------------------------

def trace_pytest_execution_detailed(
    repo_root: Path,
    checks: list[str],
    *,
    python_roots: tuple[str, ...] = (".",),
    pytest_args: tuple[str, ...] = (),
    python_executable: str | None = None,
    timeout_sec: int = 300,
) -> tuple[dict[str, set[int]], str]:
    """Run `checks` under PEP 669 `sys.monitoring` (3.12+) or `sys.settrace` fallback."""
    if not checks:
        return {}, "none"
    py = python_executable or sys.executable
    root_resolved = repo_root.resolve()
    with tempfile.TemporaryDirectory(prefix="stoiceval-trace-") as td:
        td_path = Path(td)
        (td_path / _TRACE_PLUGIN_FILENAME).write_text(_TRACE_PLUGIN_SOURCE, encoding="utf-8")
        out_json = td_path / "trace.json"
        py_entries = [str(td_path), *(str(root_resolved / r) for r in python_roots)]
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(py_entries),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_ADDOPTS": "",
            "STOICEVAL_TRACE_ROOT": str(root_resolved),
            "STOICEVAL_TRACE_OUT": str(out_json),
        }
        cmd = [
            py,
            "-m",
            "pytest",
            "-q",
            "-p",
            "_stoiceval_trace_plugin",
            *pytest_args,
            *checks,
        ]
        proc = run_pgroup(
            cmd,
            cwd=root_resolved,
            env=env,
            timeout=timeout_sec,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if not out_json.is_file():
            out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
            raise StripValidationError(
                f"Dynamic trace plugin produced no output (rc={proc.returncode}): {out[-600:]}"
            )
        raw = json.loads(out_json.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "hits" in raw and "backend" in raw:
            backend = str(raw["backend"])
            hits_map = raw["hits"]
        else:
            backend = "sys.settrace"
            hits_map = raw
        return {rel: set(int(x) for x in lines) for rel, lines in hits_map.items()}, backend


def trace_pytest_execution(
    repo_root: Path,
    checks: list[str],
    *,
    python_roots: tuple[str, ...] = (".",),
    pytest_args: tuple[str, ...] = (),
    python_executable: str | None = None,
    timeout_sec: int = 300,
) -> dict[str, set[int]]:
    """Run `checks` under PEP 669 `sys.monitoring` / `sys.settrace` and return executed lines."""
    hits, _backend = trace_pytest_execution_detailed(
        repo_root,
        checks,
        python_roots=python_roots,
        pytest_args=pytest_args,
        python_executable=python_executable,
        timeout_sec=timeout_sec,
    )
    return hits


# ---------------------------------------------------------------------------
# Step 2: AST exclusive-ownership analysis & difficulty slider
# ---------------------------------------------------------------------------

def _extract_dunder_all(tree: ast.Module) -> set[str]:
    exported: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "__all__":
                    if isinstance(stmt.value, (ast.List, ast.Tuple, ast.Set)):
                        for elt in stmt.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                exported.add(elt.value)
    return exported


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_overload_decorated(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in getattr(node, "decorator_list", ()):
        try:
            text = ast.unparse(dec).lower()
        except Exception:
            text = ""
        if text == "overload" or text.endswith(".overload"):
            return True
    return False


def _collect_module_init_calls(tree: ast.Module) -> set[str]:
    """Return function names invoked at module import time (decorators + top-level statements)."""
    names: set[str] = set()
    for node in ast.walk(tree):
        for dec in getattr(node, "decorator_list", ()):
            target = dec.func if isinstance(dec, ast.Call) else dec
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, ast.Attribute):
                names.add(target.attr)
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name):
                    names.add(sub.func.id)
                elif isinstance(sub.func, ast.Attribute):
                    names.add(sub.func.attr)
    return names


def _first_body_stmt_start_line(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    first_stmt = node.body[0]
    decs = [d.lineno for d in getattr(first_stmt, "decorator_list", ())]
    return min([first_stmt.lineno, *decs])


def _node_start_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
    decs = [d.lineno for d in getattr(node, "decorator_list", ())]
    return min([node.lineno, *decs])


def _executable_body_range(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int]:
    stmts = list(node.body)
    if stmts and _is_docstring_stmt(stmts[0]):
        stmts = stmts[1:]
    if not stmts:
        return node.body[0].lineno, node.end_lineno or node.lineno
    return stmts[0].lineno, node.end_lineno or stmts[-1].lineno


def _collect_identifiers(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
    return names


def _collect_test_direct_imports(repo_root: Path, test_files: set[str]) -> set[str]:
    """Return symbol names directly imported or called in F2P test files."""
    syms: set[str] = set()
    for rel in test_files:
        fp = repo_root / rel
        if not fp.is_file():
            continue
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    syms.add(alias.name)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    syms.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    syms.add(node.func.attr)
    return syms


def find_strippable_units(
    repo_root: Path,
    *,
    f2p_covered: dict[str, set[int]],
    p2p_covered: dict[str, set[int]],
    profile: RepoProfile,
    f2p_test_files: set[str],
    config: StripConfig | None = None,
) -> list[StripUnit]:
    """Identify AST functions/methods/classes covered exclusively by F2P (zero P2P overlap)."""
    cfg = config or StripConfig()
    test_imported_syms = _collect_test_direct_imports(repo_root, f2p_test_files)

    # First pass: parse candidate source files and find all F2P-exclusive raw units
    file_trees: dict[str, ast.Module] = {}
    raw_units_by_file: dict[str, list[dict[str, Any]]] = {}

    for rel, f2p_lines in sorted(f2p_covered.items()):
        if not rel.endswith(".py"):
            continue
        if not profile.is_source_file(rel):
            continue
        if cfg.strip_globs and not matches_any_glob(rel, cfg.strip_globs):
            continue
        fp = repo_root / rel
        if not fp.is_file():
            continue
        try:
            source_text = fp.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source_text)
        except (OSError, SyntaxError):
            continue
        file_trees[rel] = tree
        p2p_lines = p2p_covered.get(rel, set())
        dunder_all = _extract_dunder_all(tree)
        module_init_calls = _collect_module_init_calls(tree)
        file_units: list[dict[str, Any]] = []

        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _is_overload_decorated(stmt) or stmt.name in module_init_calls:
                    continue
                exec_start, exec_end = _executable_body_range(stmt)
                body_span = set(range(exec_start, exec_end + 1))
                f2p_hits = body_span & f2p_lines
                p2p_hits = body_span & p2p_lines
                body_len = exec_end - exec_start + 1
                if f2p_hits and not p2p_hits and body_len >= cfg.min_unit_body_lines:
                    is_public = (not stmt.name.startswith("_")) and (
                        (not dunder_all) or (stmt.name in dunder_all) or (stmt.name in test_imported_syms)
                    )
                    file_units.append(
                        {
                            "path": rel,
                            "qualname": stmt.name,
                            "name": stmt.name,
                            "kind": "function",
                            "node": stmt,
                            "start_line": _node_start_line(stmt),
                            "body_start_line": _first_body_stmt_start_line(stmt),
                            "end_line": stmt.end_lineno or exec_end,
                            "is_public": is_public,
                            "hit_lines": len(f2p_hits),
                            "body_lines": body_len,
                        }
                    )
            elif isinstance(stmt, ast.ClassDef):
                methods = [
                    m
                    for m in stmt.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and not _is_overload_decorated(m)
                ]
                exclusive_methods: list[dict[str, Any]] = []
                any_p2p_in_class = False
                for m in methods:
                    exec_start, exec_end = _executable_body_range(m)
                    body_span = set(range(exec_start, exec_end + 1))
                    f2p_hits = body_span & f2p_lines
                    p2p_hits = body_span & p2p_lines
                    if p2p_hits:
                        any_p2p_in_class = True
                        continue
                    body_len = exec_end - exec_start + 1
                    if f2p_hits and body_len >= cfg.min_unit_body_lines:
                        exclusive_methods.append(
                            {
                                "path": rel,
                                "qualname": f"{stmt.name}.{m.name}",
                                "name": m.name,
                                "kind": "method",
                                "node": m,
                                "start_line": _node_start_line(m),
                                "body_start_line": _first_body_stmt_start_line(m),
                                "end_line": m.end_lineno or exec_end,
                                "is_public": not m.name.startswith("_") or m.name == "__init__",
                                "hit_lines": len(f2p_hits),
                                "body_lines": body_len,
                            }
                        )

                class_is_public = (not stmt.name.startswith("_")) and (
                    (not dunder_all) or (stmt.name in dunder_all) or (stmt.name in test_imported_syms)
                )
                class_body_span = set(range(stmt.body[0].lineno, (stmt.end_lineno or stmt.lineno) + 1))
                whole_class_exclusive = (
                    not any_p2p_in_class
                    and not (class_body_span & p2p_lines)
                    and len(exclusive_methods) > 0
                    and len(exclusive_methods) == len(methods)
                    and not class_is_public
                )
                if whole_class_exclusive:
                    file_units.append(
                        {
                            "path": rel,
                            "qualname": stmt.name,
                            "name": stmt.name,
                            "kind": "class",
                            "node": stmt,
                            "start_line": _node_start_line(stmt),
                            "body_start_line": stmt.body[0].lineno,
                            "end_line": stmt.end_lineno or stmt.lineno,
                            "is_public": False,
                            "hit_lines": sum(m["hit_lines"] for m in exclusive_methods),
                            "body_lines": sum(m["body_lines"] for m in exclusive_methods),
                        }
                    )
                else:
                    file_units.extend(exclusive_methods)

        if file_units:
            raw_units_by_file[rel] = file_units

    # Collect identifiers referenced by surviving (non-stripped) source code across the repo
    # so deleting an F2P-exclusive internal helper never breaks surviving code or P2P imports.
    surviving_refs: set[str] = set()
    stripped_node_ids_by_file = {
        rel: {id(u["node"]) for u in units} for rel, units in raw_units_by_file.items()
    }
    for path in sorted(repo_root.rglob("*.py")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root).as_posix()
        if not profile.is_source_file(rel):
            continue
        tree = file_trees.get(rel)
        if tree is None:
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, SyntaxError):
                continue
        stripped_ids = stripped_node_ids_by_file.get(rel, set())
        for stmt in tree.body:
            if id(stmt) in stripped_ids:
                continue
            if isinstance(stmt, ast.ClassDef):
                for member in stmt.body:
                    if id(member) not in stripped_ids:
                        surviving_refs.update(_collect_identifiers(member))
            else:
                surviving_refs.update(_collect_identifiers(stmt))

    # Rank files by total F2P hit lines and cap at max_files / max_units
    ranked_files = sorted(
        raw_units_by_file.items(),
        key=lambda item: (-sum(u["hit_lines"] for u in item[1]), item[0]),
    )[: cfg.max_files]

    selected: list[StripUnit] = []
    for _rel, units in ranked_files:
        for u in units:
            if len(selected) >= cfg.max_units:
                break
            can_delete = (
                cfg.strip_internal_helpers
                and u["kind"] in {"function", "class"}
                and (u["name"].startswith("_") or not u["is_public"])
                and u["name"] not in surviving_refs
            )
            if (
                can_delete
                and cfg.whitebox_policy == "preserve_stub"
                and u["name"] in test_imported_syms
                and not u["name"].startswith("_")
            ):
                can_delete = False
            action = "delete" if can_delete else "stub"
            selected.append(
                StripUnit(
                    path=u["path"],
                    qualname=u["qualname"],
                    name=u["name"],
                    kind=u["kind"],
                    start_line=u["start_line"],
                    body_start_line=u["body_start_line"],
                    end_line=u["end_line"],
                    action=action,
                    is_public=u["is_public"],
                    hit_lines=u["hit_lines"],
                    body_lines=u["body_lines"],
                )
            )
    return selected


# ---------------------------------------------------------------------------
# Step 3: AST-guided source stripping & residual clue checks
# ---------------------------------------------------------------------------

def apply_strip_units_to_source(
    source_text: str,
    units: list[StripUnit],
    *,
    stub_message: str = "Feature stripped for StoicEval benchmark",
) -> str:
    """Rewrite a Python source file by stubbing/deleting `units` (preserving untouched code)."""
    if not units:
        return source_text
    lines = source_text.splitlines(keepends=True)
    tree = ast.parse(source_text)

    # Index AST nodes by (start_line, end_line, name) for exact signature/body offsets
    node_map: dict[tuple[int, int, str], ast.AST] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            node_map[(_node_start_line(stmt), stmt.end_lineno or stmt.lineno, stmt.name)] = stmt
        if isinstance(stmt, ast.ClassDef):
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    node_map[(_node_start_line(member), member.end_lineno or member.lineno, member.name)] = member

    # Apply in reverse line order so earlier line numbers remain valid
    for unit in sorted(units, key=lambda u: u.start_line, reverse=True):
        s_idx = unit.start_line - 1
        e_idx = unit.end_line  # exclusive slice index
        if unit.action == "delete":
            del lines[s_idx:e_idx]
            continue

        node = node_map.get((unit.start_line, unit.end_line, unit.name))
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        def_line = lines[node.lineno - 1]
        def_indent = def_line[: len(def_line) - len(def_line.lstrip(" \t"))]
        body_indent = def_indent + "    "
        stub_line = f"{body_indent}raise NotImplementedError({stub_message!r})\n"

        first_stmt = node.body[0]
        first_stmt_decs = [d.lineno for d in getattr(first_stmt, "decorator_list", ())]
        body_start_ln = min([first_stmt.lineno, *first_stmt_decs])
        body_idx = body_start_ln - 1
        is_inline_body = (
            body_start_ln == first_stmt.lineno
            and bool(lines[body_idx][: first_stmt.col_offset].strip())
        )
        if is_inline_body:
            # Body starts inline on the closing signature line, e.g. `def f(x): return x` or `) -> E: ...`
            header = lines[body_idx][: first_stmt.col_offset].rstrip() + "\n"
            lines[body_idx:e_idx] = [header, stub_line]
        else:
            # Multi-line signature: strip comment-only hint lines between signature and first body stmt
            while body_idx > node.lineno and lines[body_idx - 1].lstrip().startswith("#"):
                body_idx -= 1
            lines[body_idx:e_idx] = [stub_line]

    rewritten = "".join(lines)
    # Verify syntactically valid Python
    ast.parse(rewritten)
    return rewritten


_CHANGELOG_NAME_RE = re.compile(
    r"^(?:changelog|changes|history|news|releases|release[_-]?notes)(?:\.[a-z0-9]+)?$",
    re.I,
)
_DOC_ROOT_DIRS = frozenset({"docs", "doc", "documentation", "site", "guides", "examples"})
_DOC_SUFFIXES = frozenset({".md", ".mdx", ".rst", ".txt", ".ipynb", ".py"})


def find_leaking_doc_files(
    repo_root: Path,
    *,
    stripped_units: list[StripUnit],
    stripped_source_paths: list[str],
) -> list[str]:
    """Identify changelog files and docs/examples mentioning stripped symbols or modules."""
    keywords: set[str] = set()
    for u in stripped_units:
        if len(u.name) >= 5:
            keywords.add(u.name)
        if len(u.qualname) >= 5:
            keywords.add(u.qualname)
        for part in u.qualname.split("."):
            if len(part) >= 5:
                keywords.add(part)
    for rel in stripped_source_paths:
        stem = Path(rel).stem.lstrip("_")
        if len(stem) >= 4 and stem not in {"init", "main", "core", "base", "utils", "types"}:
            keywords.add(stem)

    kw_pat = (
        re.compile(
            r"\b(?:" + "|".join(re.escape(k) for k in sorted(keywords, key=len, reverse=True)[:120]) + r")\b"
        )
        if keywords
        else None
    )

    leaking: list[str] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root).as_posix()
        parts = Path(rel).parts
        if any(p.startswith(".") for p in parts):
            continue
        fname = path.name
        if _CHANGELOG_NAME_RE.match(fname):
            leaking.append(rel)
            continue
        if parts and parts[0].lower() in _DOC_ROOT_DIRS and path.suffix.lower() in _DOC_SUFFIXES:
            if kw_pat is None:
                continue
            try:
                if path.stat().st_size > 1_000_000:
                    continue
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if kw_pat.search(content):
                leaking.append(rel)
    return sorted(dict.fromkeys(leaking))


def check_residual_clues(
    stripped_sources: dict[str, str],
    reference_patch: str,
    *,
    deleted_symbols: set[str] | None = None,
    surviving_doc_texts: dict[str, str] | None = None,
    min_consecutive_lines: int = 3,
    min_block_chars: int = 120,
) -> list[str]:
    """Verify stripped baseline files & surviving docs do not retain gold code blocks or deleted symbols."""
    findings: list[str] = []
    blocks_by_file: dict[str, list[str]] = {}
    current: str | None = None
    run: list[str] = []

    def _flush_run() -> None:
        nonlocal run
        if current is not None and len(run) >= min_consecutive_lines:
            # Slide window of `min_consecutive_lines` non-trivial code lines
            for idx in range(len(run) - min_consecutive_lines + 1):
                snippet = "\n".join(run[idx : idx + min_consecutive_lines])
                if len(snippet) >= min_block_chars:
                    blocks_by_file.setdefault(current, []).append(snippet)
        run = []

    in_triple_quote: str | None = None
    for line in reference_patch.splitlines():
        if line.startswith("+++ b/"):
            _flush_run()
            in_triple_quote = None
            current = line[6:].strip()
            blocks_by_file.setdefault(current, [])
        elif line.startswith("+") and not line.startswith("+++") and current is not None:
            stripped = line[1:].strip()
            if in_triple_quote is not None:
                if in_triple_quote in stripped:
                    in_triple_quote = None
                _flush_run()
                continue
            for q in ('"""', "'''"):
                if stripped.startswith(q) or stripped.startswith(f"r{q}") or stripped.startswith(f"f{q}"):
                    if stripped.count(q) == 1:
                        in_triple_quote = q
                    _flush_run()
                    stripped = ""
                    break
            if (
                stripped
                and not stripped.startswith(("#", "def ", "async def ", "class ", "from ", "import "))
            ):
                run.append(stripped)
            else:
                _flush_run()
        else:
            in_triple_quote = None
            _flush_run()
    _flush_run()

    for rel, base_text in stripped_sources.items():
        normalized_base = "\n".join(ln.strip() for ln in base_text.splitlines())
        for block in blocks_by_file.get(rel, ()):
            if block in normalized_base:
                findings.append(f"residual multi-line implementation block in {rel}: {block[:80]}")
                break

    del_syms = sorted(s for s in (deleted_symbols or set()) if len(s) >= 5)
    if del_syms:
        del_pat = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in del_syms) + r")\b")
        for rel, base_text in stripped_sources.items():
            m = del_pat.search(base_text)
            if m:
                findings.append(f"deleted internal symbol `{m.group(0)}` remains in {rel}")
        for rel, doc_text in (surviving_doc_texts or {}).items():
            m = del_pat.search(doc_text)
            if m:
                findings.append(f"deleted internal symbol `{m.group(0)}` leaked in doc {rel}")
    return findings


# ---------------------------------------------------------------------------
# Anti-contamination recency filter & watch-queue -> stripper bridge
# ---------------------------------------------------------------------------

def find_recent_git_files(
    repo_root: Path,
    *,
    recent_days: int,
    now: datetime | None = None,
    allow_shallow: bool = False,
) -> set[str]:
    """Return repo-relative file paths added or modified within `recent_days`."""
    if recent_days <= 0:
        raise StripValidationError("recent_days must be a positive integer")
    root = repo_root.resolve()
    ref_now = (now or datetime.now(UTC)).astimezone(UTC)
    cutoff = ref_now - timedelta(days=recent_days)

    is_shallow = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "--is-shallow-repository"],
        text=True,
    ).strip().lower() == "true"
    if is_shallow and not allow_shallow:
        oldest_raw = subprocess.check_output(
            ["git", "-C", str(root), "log", "--reverse", "--format=%cI", "-n", "1"],
            text=True,
        ).strip()
        if oldest_raw:
            oldest_dt = datetime.fromisoformat(oldest_raw.replace("Z", "+00:00")).astimezone(UTC)
            if oldest_dt > cutoff:
                raise StripValidationError(
                    f"Shallow clone history starts at {format_iso(oldest_dt)}, newer than "
                    f"recent_days={recent_days} cutoff ({format_iso(cutoff)}); unshallow or fetch "
                    f"with `--shallow-since={cutoff.date().isoformat()}` to enforce recency safely."
                )

    raw_files = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "log",
            f"--since={format_iso(cutoff)}",
            "--name-only",
            "--pretty=format:",
        ],
        text=True,
    )
    return {
        ln.strip().lstrip("./")
        for ln in raw_files.splitlines()
        if ln.strip()
    }


def nominate_strip_targets_from_queue(
    db: sqlite3.Connection,
    *,
    repo: str,
    profile: RepoProfile,
    config: EngineConfig,
    days: int = 90,
    max_targets: int = 5,
    max_inspect: int = 30,
    now: datetime | None = None,
    api_fn: Callable[[str], Any] = github_rest_get,
) -> list[dict[str, Any]]:
    """Bridge `watch` SQLite queue -> `stripper`: cluster recent feature PRs (last 1-3 months)."""
    norm_repo = repo.strip().lower()
    ref_now = (now or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    since_iso = format_iso(ref_now - timedelta(days=days))
    rows = db.execute(
        "SELECT number, merged_at, source FROM candidates "
        "WHERE repo = ? AND merged_at >= ? "
        "ORDER BY merged_at DESC, number DESC",
        (norm_repo, since_iso),
    ).fetchall()

    # Cluster recent substantial feature PRs by subsystem directory + test files
    clusters: dict[str, dict[str, Any]] = {}
    inspected = 0
    for pr_num, merged_at, raw_source in rows:
        if inspected >= max_inspect:
            break
        pr = json.loads(raw_source)
        if is_non_code_pr(pr):
            continue
        title = str(pr.get("title") or "")
        labels = [str(lbl["name"]) for lbl in (pr.get("labels") or {}).get("nodes", [])]
        header = f"{title} {' '.join(labels)}"
        if EXCLUDED_SECURITY.search(header):
            continue
        if not (HARD_FEATURE.search(header) or STATE_TOPIC.search(header)):
            continue

        inspected += 1
        try:
            files = list(api_fn(f"repos/{norm_repo}/pulls/{int(pr_num)}/files?per_page=100"))
        except Exception:
            continue

        src_files = [
            str(f["filename"])
            for f in files
            if f.get("status") != "removed" and profile.is_source_file(str(f["filename"]))
        ]
        test_files = [
            str(f["filename"])
            for f in files
            if f.get("status") != "removed" and profile.matches_test_path(str(f["filename"]))
        ]
        code_changes = sum(
            int(f.get("changes") or 0)
            for f in files
            if str(f["filename"]) in set(src_files)
        )
        if not src_files or not test_files:
            continue
        if code_changes < config.min_code_changes:
            continue

        # Subsystem cluster key: deepest shared source directory (or primary source stem)
        parents = [Path(p).parent.as_posix() for p in src_files]
        primary_dir = max(set(parents), key=parents.count)
        slug = re.sub(r"[^a-z0-9]+", "-", primary_dir.lower()).strip("-") or "core"
        bucket = clusters.setdefault(
            primary_dir,
            {
                "repo": norm_repo,
                "subsystem": primary_dir,
                "task_id": f"{norm_repo.split('/')[1]}-recent-{slug}"[:48].rstrip("-"),
                "recent_days": days,
                "merged_prs": [],
                "source_files": [],
                "f2p_selectors": [],
                "total_code_changes": 0,
                "latest_merged_at": str(merged_at),
            },
        )
        bucket["merged_prs"].append({"number": int(pr_num), "title": title, "merged_at": str(merged_at)})
        bucket["source_files"] = list(dict.fromkeys([*bucket["source_files"], *src_files]))
        bucket["f2p_selectors"] = list(dict.fromkeys([*bucket["f2p_selectors"], *test_files]))
        bucket["total_code_changes"] += code_changes
        if str(merged_at) > bucket["latest_merged_at"]:
            bucket["latest_merged_at"] = str(merged_at)

    ranked = sorted(
        clusters.values(),
        key=lambda c: (-c["total_code_changes"], -len(c["source_files"]), c["subsystem"]),
    )
    return ranked[:max_targets]


# ---------------------------------------------------------------------------
# Step 4: White-box test coupling detector
# ---------------------------------------------------------------------------

def detect_whitebox_test_coupling(
    repo_root: Path,
    f2p_checks: list[str],
    *,
    deleted_symbols: set[str],
    package_roots: set[str],
) -> WhiteboxCouplingReport:
    """Detect F2P test nodes coupled to deleted internal helpers or private (`_...`) repo symbols."""
    file_ast_cache: dict[str, ast.Module | None] = {}
    file_imports_private: dict[str, set[str]] = {}
    file_local_privates: dict[str, set[str]] = {}

    def _get_tree(rel: str) -> ast.Module | None:
        if rel not in file_ast_cache:
            fp = repo_root / rel
            try:
                tree = ast.parse(fp.read_text(encoding="utf-8", errors="replace"))
            except (OSError, SyntaxError):
                tree = None
            file_ast_cache[rel] = tree
            priv_imps: set[str] = set()
            local_privs: set[str] = set()
            if tree is not None:
                for node in tree.body:
                    if isinstance(node, ast.ImportFrom):
                        mod = node.module or ""
                        top = mod.split(".", 1)[0]
                        if not package_roots or top in package_roots:
                            for alias in node.names:
                                nm = alias.name
                                if nm in deleted_symbols or (
                                    nm.startswith("_") and not (nm.startswith("__") and nm.endswith("__"))
                                ):
                                    priv_imps.add(alias.asname or nm)
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if node.name.startswith("_") and not (
                            node.name.startswith("__") and node.name.endswith("__")
                        ):
                            local_privs.add(node.name)
                        if isinstance(node, ast.ClassDef):
                            for member in node.body:
                                if (
                                    isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                                    and member.name.startswith("_")
                                    and not (member.name.startswith("__") and member.name.endswith("__"))
                                ):
                                    local_privs.add(member.name)
                    elif isinstance(node, ast.Assign):
                        for tgt in node.targets:
                            if (
                                isinstance(tgt, ast.Name)
                                and tgt.id.startswith("_")
                                and not (tgt.id.startswith("__") and tgt.id.endswith("__"))
                            ):
                                local_privs.add(tgt.id)
            file_imports_private[rel] = priv_imps
            file_local_privates[rel] = local_privs
        return file_ast_cache[rel]

    def _find_test_node(tree: ast.Module, selector: str) -> ast.AST | None:
        parts = selector.split("::")[1:]
        if len(parts) == 1:
            for item in tree.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == parts[0]:
                    return item
        elif len(parts) == 2:
            cls_name, fn_name = parts
            for item in tree.body:
                if isinstance(item, ast.ClassDef) and item.name == cls_name:
                    for member in item.body:
                        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name == fn_name:
                            return member
        return tree

    clean: list[str] = []
    coupled: list[str] = []
    details: list[dict[str, Any]] = []

    for chk in f2p_checks:
        rel = chk.split("::", 1)[0]
        tree = _get_tree(rel)
        if tree is None:
            clean.append(chk)
            continue
        target_ast = _find_test_node(tree, chk)
        assert target_ast is not None
        file_priv = file_imports_private.get(rel, set())
        local_priv = file_local_privates.get(rel, set())
        reasons: list[dict[str, str]] = []

        for sub in ast.walk(target_ast):
            # 1. Direct import inside test function
            if isinstance(sub, ast.ImportFrom):
                mod = sub.module or ""
                top = mod.split(".", 1)[0]
                if not package_roots or top in package_roots:
                    for alias in sub.names:
                        nm = alias.name
                        if nm in deleted_symbols:
                            reasons.append({"symbol": nm, "reason": "imports_deleted_internal"})
                        elif nm.startswith("_") and not (nm.startswith("__") and nm.endswith("__")):
                            reasons.append({"symbol": nm, "reason": "imports_private_symbol"})
            # 2. Direct reference to module-level imported private/deleted symbol or deleted name
            elif isinstance(sub, ast.Name):
                if sub.id in deleted_symbols:
                    reasons.append({"symbol": sub.id, "reason": "references_deleted_internal"})
                elif sub.id in file_priv:
                    reasons.append({"symbol": sub.id, "reason": "uses_imported_private_symbol"})
            # 3. Attribute access to private/deleted helper (`obj._internal_helper`),
            #    excluding test-class `self._...`/`cls._...` and helpers defined in the test file itself
            elif isinstance(sub, ast.Attribute):
                is_test_self = isinstance(sub.value, ast.Name) and sub.value.id in {"self", "cls"}
                if sub.attr in deleted_symbols and not is_test_self:
                    reasons.append({"symbol": sub.attr, "reason": "accesses_deleted_internal"})
                elif (
                    not is_test_self
                    and sub.attr not in local_priv
                    and sub.attr.startswith("_")
                    and not (sub.attr.startswith("__") and sub.attr.endswith("__"))
                    and len(sub.attr) >= 4
                ):
                    reasons.append({"symbol": sub.attr, "reason": "accesses_private_attribute"})
            # 4. mock.patch("pkg.mod._helper") / monkeypatch.setattr(mod, "_helper", ...)
            elif isinstance(sub, ast.Call):
                call_name = (
                    sub.func.attr
                    if isinstance(sub.func, ast.Attribute)
                    else (sub.func.id if isinstance(sub.func, ast.Name) else "")
                )
                if call_name in {"patch", "object", "setattr"}:
                    for arg in sub.args[:2]:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            tail = arg.value.rsplit(".", 1)[-1]
                            if tail in deleted_symbols or (
                                tail.startswith("_") and not (tail.startswith("__") and tail.endswith("__"))
                            ):
                                reasons.append({"symbol": arg.value, "reason": f"patches_internal_via_{call_name}"})

        if reasons:
            coupled.append(chk)
            dedup = list({(r["symbol"], r["reason"]): r for r in reasons}.values())
            details.append({"check": chk, "couplings": dedup})
        else:
            clean.append(chk)

    return WhiteboxCouplingReport(clean_checks=clean, coupled_checks=coupled, details=details)


# ---------------------------------------------------------------------------
# Step 5: Hide F2P tests from base.tar.gz & synthesize immutable task package
# ---------------------------------------------------------------------------

def _strip_unused_deleted_imports(
    source_text: str,
    *,
    deleted_symbols: set[str],
) -> str:
    """Remove top-level `from ... import ...` bindings to deleted/private symbols no longer used."""
    tree = ast.parse(source_text)
    used_names: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Name):
                used_names.add(sub.id)

    lines = source_text.splitlines(keepends=True)
    edits: list[tuple[int, int, str]] = []
    for stmt in tree.body:
        if not isinstance(stmt, ast.ImportFrom):
            continue
        kept_aliases: list[ast.alias] = []
        removed_any = False
        for alias in stmt.names:
            bound = alias.asname or alias.name
            is_dead_internal = (
                alias.name in deleted_symbols
                or (
                    alias.name.startswith("_")
                    and not (alias.name.startswith("__") and alias.name.endswith("__"))
                )
            ) and bound not in used_names
            if is_dead_internal:
                removed_any = True
            else:
                kept_aliases.append(alias)
        if not removed_any:
            continue
        start_ln = stmt.lineno
        end_ln = stmt.end_lineno or stmt.lineno
        if not kept_aliases:
            edits.append((start_ln, end_ln, ""))
        else:
            dots = "." * (stmt.level or 0)
            mod = stmt.module or ""
            rendered = ", ".join(
                f"{a.name} as {a.asname}" if a.asname else a.name for a in kept_aliases
            )
            edits.append((start_ln, end_ln, f"from {dots}{mod} import {rendered}\n"))

    for start_ln, end_ln, replacement in sorted(edits, key=lambda e: e[0], reverse=True):
        if replacement:
            lines[start_ln - 1 : end_ln] = [replacement]
        else:
            del lines[start_ln - 1 : end_ln]
    rewritten = "".join(lines)
    ast.parse(rewritten)
    return rewritten


def _strip_f2p_tests_from_file(source_text: str, f2p_selectors_in_file: set[str]) -> str:
    """Remove only the specified F2P test functions from a mixed F2P+P2P test file."""
    tree = ast.parse(source_text)
    lines = source_text.splitlines(keepends=True)
    ranges_to_delete: list[tuple[int, int]] = []
    class_needs_pass: list[tuple[int, str]] = []

    target_names = {sel.split("::", 1)[1] for sel in f2p_selectors_in_file if "::" in sel}

    for item in tree.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if item.name in target_names:
                ranges_to_delete.append((_node_start_line(item), item.end_lineno or item.lineno))
        elif isinstance(item, ast.ClassDef):
            remaining_members = 0
            class_ranges: list[tuple[int, int]] = []
            for member in item.body:
                if (
                    isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and f"{item.name}::{member.name}" in target_names
                ):
                    class_ranges.append((_node_start_line(member), member.end_lineno or member.lineno))
                else:
                    remaining_members += 1
            if class_ranges:
                if remaining_members == 0:
                    ranges_to_delete.append((_node_start_line(item), item.end_lineno or item.lineno))
                else:
                    ranges_to_delete.extend(class_ranges)

    for start_ln, end_ln in sorted(ranges_to_delete, key=lambda r: r[0], reverse=True):
        del lines[start_ln - 1 : end_ln]
    for insert_ln, text in sorted(class_needs_pass, reverse=True):
        lines.insert(insert_ln, text)
    return "".join(lines)


def _discover_repo_test_nodes(
    repo_root: Path,
    profile: RepoProfile,
    *,
    exclude_nodes: set[str],
    max_nodes: int,
) -> list[str]:
    adapter = PytestRunner()
    search_root = (
        repo_root / profile.test_prefix
        if profile.test_prefix and profile.test_prefix != "."
        else repo_root
    )
    if not search_root.exists():
        return []
    found: list[str] = []
    for path in sorted(search_root.rglob("*.py")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root).as_posix()
        if not profile.matches_test_path(rel):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for node in adapter.extract_all_test_nodes(rel, text):
            if node not in exclude_nodes:
                found.append(node)
                if len(found) >= max_nodes:
                    return found
    return found


def _expand_f2p_selectors(repo_root: Path, raw_f2p: list[str]) -> list[str]:
    """Expand file/directory F2P arguments into exact pytest node selectors."""
    adapter = PytestRunner()
    expanded: list[str] = []
    for item in raw_f2p:
        norm = item.lstrip("./")
        if "::" in norm:
            expanded.append(norm)
            continue
        target = repo_root / norm
        if target.is_file():
            nodes = adapter.extract_all_test_nodes(
                norm,
                target.read_text(encoding="utf-8", errors="replace"),
                fallback_to_skipped=True,
            )
            expanded.extend(nodes or [norm])
        elif target.is_dir():
            for fp in sorted(target.rglob("test_*.py")):
                rel = fp.relative_to(repo_root).as_posix()
                nodes = adapter.extract_all_test_nodes(
                    rel,
                    fp.read_text(encoding="utf-8", errors="replace"),
                    fallback_to_skipped=True,
                )
                expanded.extend(nodes)
        else:
            expanded.append(norm)
    return list(dict.fromkeys(expanded))


def build_stripped_task_package(
    repo_root: Path,
    destination: Path,
    *,
    task_id: str,
    profile: RepoProfile,
    f2p_selectors: list[str],
    p2p_selectors: list[str] | None = None,
    strip_config: StripConfig | None = None,
    engine_config: EngineConfig | None = None,
    f2p_covered: dict[str, set[int]] | None = None,
    p2p_covered: dict[str, set[int]] | None = None,
    instruction_stub: str | None = None,
) -> Path:
    """Synthesize a complete, immutable StoicEval task package by stripping a feature from HEAD."""
    if not re.fullmatch(r"[a-z0-9-]+", task_id):
        raise StripValidationError(f"Invalid task_id: {task_id}")
    cfg = strip_config or StripConfig()
    eng = engine_config or EngineConfig()
    repo_resolved = repo_root.resolve()

    head_sha = subprocess.check_output(
        ["git", "-C", str(repo_resolved), "rev-parse", "HEAD"], text=True
    ).strip()

    f2p_checks = _expand_f2p_selectors(repo_resolved, f2p_selectors)
    if not f2p_checks:
        raise StripValidationError("No F2P test nodes found for backward feature stripping")

    if p2p_selectors is not None:
        p2p_checks = [
            c for c in _expand_f2p_selectors(repo_resolved, p2p_selectors) if c not in set(f2p_checks)
        ][: eng.max_p2p_checks]
    else:
        p2p_checks = _discover_repo_test_nodes(
            repo_resolved,
            profile,
            exclude_nodes=set(f2p_checks),
            max_nodes=eng.max_p2p_checks,
        )

    # Step 1: Dynamic execution tracing (PEP 669 sys.monitoring on 3.12+, sys.settrace fallback)
    tracer_backend = "precomputed"
    if f2p_covered is None:
        f2p_covered, f2p_backend = trace_pytest_execution_detailed(
            repo_resolved,
            f2p_checks,
            python_roots=profile.python_roots,
            pytest_args=profile.pytest_args,
            python_executable=profile.python_executable,
            timeout_sec=cfg.trace_timeout_sec,
        )
        tracer_backend = f2p_backend
    if p2p_covered is None:
        p2p_covered, p2p_backend = trace_pytest_execution_detailed(
            repo_resolved,
            p2p_checks,
            python_roots=profile.python_roots,
            pytest_args=profile.pytest_args,
            python_executable=profile.python_executable,
            timeout_sec=cfg.trace_timeout_sec,
        )
        if tracer_backend == "precomputed":
            tracer_backend = p2p_backend

    f2p_test_files = {c.split("::", 1)[0] for c in f2p_checks}

    # Optional anti-contamination recency filter (only strip recently added/modified features)
    recent_files: set[str] | None = None
    if cfg.recent_days is not None:
        recent_files = find_recent_git_files(
            repo_resolved,
            recent_days=cfg.recent_days,
            allow_shallow=cfg.allow_shallow_recency,
        )
        f2p_covered_filtered = {
            rel: lines for rel, lines in f2p_covered.items() if rel in recent_files
        }
        if not f2p_covered_filtered:
            raise StripValidationError(
                f"No F2P-covered source files were modified within recent_days={cfg.recent_days}"
            )
    else:
        f2p_covered_filtered = f2p_covered

    # Step 2: Find F2P-exclusive AST units
    units = find_strippable_units(
        repo_resolved,
        f2p_covered=f2p_covered_filtered,
        p2p_covered=p2p_covered,
        profile=profile,
        f2p_test_files=f2p_test_files,
        config=cfg,
    )
    touched_files = sorted({u.path for u in units})
    total_stripped_lines = sum(u.body_lines for u in units)
    if (
        len(units) < cfg.min_units
        or len(touched_files) < cfg.min_files
        or total_stripped_lines < cfg.min_stripped_lines
    ):
        raise StripValidationError(
            f"Stripped scope below floor: units={len(units)} (min {cfg.min_units}), "
            f"files={len(touched_files)} (min {cfg.min_files}), "
            f"lines={total_stripped_lines} (min {cfg.min_stripped_lines})"
        )

    recent_unit_ratio = (
        round(sum(1 for u in units if u.path in recent_files) / len(units), 4)
        if (recent_files is not None and units)
        else None
    )
    if (
        recent_unit_ratio is not None
        and recent_unit_ratio < cfg.min_recent_unit_ratio
    ):
        raise StripValidationError(
            f"Recency ratio {recent_unit_ratio:.2f} below min_recent_unit_ratio={cfg.min_recent_unit_ratio:.2f}"
        )

    # Step 3: White-box test coupling analysis
    deleted_symbols = {u.name for u in units if u.action == "delete"}
    package_roots = {
        Path(p).parts[0]
        for p in touched_files
        if Path(p).parts and Path(p).parts[0] not in {"src", "python", "libs"}
    }
    for root in profile.python_roots:
        r_dir = repo_resolved / root
        if r_dir.is_dir():
            for child in r_dir.iterdir():
                if child.is_dir() and (child / "__init__.py").is_file():
                    package_roots.add(child.name)

    wb_report = detect_whitebox_test_coupling(
        repo_resolved,
        f2p_checks,
        deleted_symbols=deleted_symbols,
        package_roots=package_roots,
    )
    if cfg.whitebox_policy == "exclude":
        if not wb_report.clean_checks:
            raise StripValidationError("All F2P tests are white-box coupled to internal symbols")
        f2p_checks = list(wb_report.clean_checks)
        f2p_test_files = {c.split("::", 1)[0] for c in f2p_checks}

    # Step 4: Materialize stripped base snapshot + exact patches inside a scratch git repo
    units_by_file: dict[str, list[StripUnit]] = {}
    for u in units:
        units_by_file.setdefault(u.path, []).append(u)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="stoiceval-strip-") as td:
        td_path = Path(td)
        synth_repo = td_path / "synth_repo"
        synth_repo.mkdir()
        # Export clean HEAD tree (tracked files only, no .git metadata)
        archive_bytes = subprocess.check_output(
            ["git", "-C", str(repo_resolved), "archive", head_sha]
        )
        subprocess.run(
            ["tar", "-xf", "-"],
            input=archive_bytes,
            cwd=synth_repo,
            check=True,
        )

        # Save original HEAD copies of stripped source files and F2P test files
        orig_sources = {
            rel: (synth_repo / rel).read_bytes() for rel in touched_files
        }
        orig_tests = {
            rel: (synth_repo / rel).read_bytes()
            for rel in sorted(f2p_test_files)
            if (synth_repo / rel).is_file()
        }

        # Apply source stripping
        stripped_sources_text: dict[str, str] = {}
        for rel, file_units in units_by_file.items():
            orig_text = orig_sources[rel].decode("utf-8", errors="replace")
            rewritten = apply_strip_units_to_source(
                orig_text, file_units, stub_message=cfg.stub_message
            )
            (synth_repo / rel).write_text(rewritten, encoding="utf-8")
            stripped_sources_text[rel] = rewritten

        # Hide F2P tests from base.tar.gz while preserving any P2P tests sharing the same file
        p2p_by_file: dict[str, set[str]] = {}
        for chk in p2p_checks:
            p2p_by_file.setdefault(chk.split("::", 1)[0], set()).add(chk)
        f2p_by_file: dict[str, set[str]] = {}
        for chk in f2p_checks:
            f2p_by_file.setdefault(chk.split("::", 1)[0], set()).add(chk)

        excluded_by_file: dict[str, set[str]] = {}
        if cfg.whitebox_policy == "exclude" and wb_report.coupled_checks:
            for chk in wb_report.coupled_checks:
                excluded_by_file.setdefault(chk.split("::", 1)[0], set()).add(chk)

        hidden_test_paths = sorted(orig_tests.keys())
        for rel in hidden_test_paths:
            if rel in p2p_by_file:
                # Mixed file: strip F2P (and any excluded white-box) test functions from base
                to_strip = f2p_by_file.get(rel, set()) | excluded_by_file.get(rel, set())
                cleaned_test = _strip_f2p_tests_from_file(
                    orig_tests[rel].decode("utf-8", errors="replace"),
                    to_strip,
                )
                if rel in excluded_by_file:
                    cleaned_test = _strip_unused_deleted_imports(
                        cleaned_test, deleted_symbols=deleted_symbols
                    )
                (synth_repo / rel).write_text(cleaned_test, encoding="utf-8")
            else:
                # Pure F2P test file: remove completely from blind base workspace
                (synth_repo / rel).unlink(missing_ok=True)

        # Strip changelogs and leaking feature docs/examples from base.tar.gz
        stripped_doc_files: list[str] = []
        if cfg.strip_docs_and_changelogs:
            stripped_doc_files = find_leaking_doc_files(
                synth_repo,
                stripped_units=units,
                stripped_source_paths=touched_files,
            )
            for doc_rel in stripped_doc_files:
                (synth_repo / doc_rel).unlink(missing_ok=True)

        # Collect surviving doc texts (e.g. root README / remaining docs) for residual clue audit
        surviving_doc_texts: dict[str, str] = {}
        for doc_fp in sorted(synth_repo.rglob("*")):
            if not doc_fp.is_file() or doc_fp.suffix.lower() not in {".md", ".mdx", ".rst"}:
                continue
            doc_rel = doc_fp.relative_to(synth_repo).as_posix()
            if any(part.startswith(".") for part in Path(doc_rel).parts):
                continue
            try:
                if doc_fp.stat().st_size <= 512_000:
                    surviving_doc_texts[doc_rel] = doc_fp.read_text(
                        encoding="utf-8", errors="ignore"
                    )
            except OSError:
                continue

        # Commit stripped base -> restore HEAD -> commit gold -> export exact patches & base.tar.gz
        def sgit(*args: str) -> bytes:
            return subprocess.check_output(["git", "-C", str(synth_repo), *args])

        sgit("init", "-q")
        sgit("add", "-A")
        sgit(
            "-c", "user.name=StoicEval",
            "-c", "user.email=stoiceval@local",
            "-c", "commit.gpgSign=false",
            "commit", "-qm", "stripped-base",
        )
        synth_base_sha = sgit("rev-parse", "HEAD").decode("utf-8").strip()

        # Restore original HEAD sources and tests (sanitizing excluded white-box tests/imports)
        for rel, content in orig_sources.items():
            (synth_repo / rel).write_bytes(content)
        for rel, content in orig_tests.items():
            (synth_repo / rel).parent.mkdir(parents=True, exist_ok=True)
            if rel in excluded_by_file:
                sanitized = _strip_f2p_tests_from_file(
                    content.decode("utf-8", errors="replace"),
                    excluded_by_file[rel],
                )
                sanitized = _strip_unused_deleted_imports(
                    sanitized,
                    deleted_symbols=deleted_symbols,
                )
                (synth_repo / rel).write_text(sanitized, encoding="utf-8")
            else:
                (synth_repo / rel).write_bytes(content)

        sgit("add", "-A")
        sgit(
            "-c", "user.name=StoicEval",
            "-c", "user.email=stoiceval@local",
            "-c", "commit.gpgSign=false",
            "commit", "-qm", "head-gold",
        )
        synth_gold_sha = sgit("rev-parse", "HEAD").decode("utf-8").strip()

        ref_patch_bytes = sgit(
            "diff", "--binary", synth_base_sha, synth_gold_sha, "--", *touched_files
        )
        tests_patch_bytes = sgit(
            "diff", "--binary", synth_base_sha, synth_gold_sha, "--", *hidden_test_paths
        )
        if not ref_patch_bytes:
            raise StripValidationError("Empty reference.patch produced after stripping")
        if not tests_patch_bytes:
            raise StripValidationError("Empty tests.patch produced after hiding F2P tests")

        ref_patch_text = ref_patch_bytes.decode("utf-8", errors="replace")
        tests_patch_text = tests_patch_bytes.decode("utf-8", errors="replace")
        residual = check_residual_clues(
            stripped_sources_text,
            ref_patch_text,
            deleted_symbols=deleted_symbols,
            surviving_doc_texts=surviving_doc_texts,
        )
        if cfg.strict_residual_gate and residual:
            raise StripValidationError(
                "Residual clue hard gate failed: " + "; ".join(residual[:5])
            )

        # Package immutable task directory
        stage = td_path / "task"
        stage.mkdir()
        (stage / "reference.patch").write_bytes(ref_patch_bytes)
        (stage / "tests.patch").write_bytes(tests_patch_bytes)

        with (stage / "base.tar.gz").open("wb") as raw:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=5
            ) as packed:
                with subprocess.Popen(
                    ["git", "-C", str(synth_repo), "archive", synth_base_sha],
                    stdout=subprocess.PIPE,
                ) as proc:
                    assert proc.stdout is not None
                    shutil.copyfileobj(proc.stdout, packed)
                    if proc.wait() != 0:
                        raise RuntimeError("git archive failed on stripped base")

        f2p_weights = classify_f2p_check_tiers(f2p_checks, tests_patch=tests_patch_text)
        public_entries = sorted({u.qualname for u in units if u.is_public})
        default_instruction = instruction_stub or (
            f"Implement the missing subsystem in `{profile.repo}` covering public entry point(s): "
            f"{', '.join(f'`{e}`' for e in public_entries[:12]) or 'see stripped stubs'}.\n\n"
            f"All existing regression tests must continue to pass.\n"
        )
        (stage / "instruction.md").write_text(
            default_instruction.rstrip() + "\n", encoding="utf-8"
        )

        meta: dict[str, Any] = {
            "id": task_id,
            "origin": "backward_feature_strip",
            "repo": profile.repo,
            "head_commit": head_sha,
            "base_commit": synth_base_sha,
            "merge_commit": synth_gold_sha,
            "runner": profile.runner,
            "task_mode": "feature_contract",
            "source_glob": profile.source_prefix.rstrip("/") + "/**"
            if profile.source_prefix not in ("", ".")
            else "**",
            "source_globs": list(profile.effective_source_globs()),
            "excluded_source_globs": list(profile.excluded_source_globs),
            "build_cmd": list(profile.build_cmd),
            "source_paths": touched_files,
            "test_paths": hidden_test_paths,
            "test_prefix": profile.test_prefix,
            "skipped_test_prefixes": list(profile.skipped_test_prefixes),
            "python_roots": list(profile.python_roots),
            "pytest_args": list(profile.pytest_args),
            "f2p_checks": f2p_checks,
            "p2p_checks": p2p_checks,
            "checks": list(dict.fromkeys([*f2p_checks, *p2p_checks])),
            "f2p_weights": f2p_weights,
            "stripped_summary": {
                "tracer_backend": tracer_backend,
                "units_count": len(units),
                "files_count": len(touched_files),
                "stripped_lines": total_stripped_lines,
                "stubbed_units": sum(1 for u in units if u.action == "stub"),
                "deleted_internal_units": sum(1 for u in units if u.action == "delete"),
                "strip_globs": list(cfg.strip_globs),
                "stripped_doc_files": stripped_doc_files,
                "recent_days": cfg.recent_days,
                "recent_unit_ratio": recent_unit_ratio,
                "residual_clue_warnings": residual,
            },
            "stripped_units": [u.to_dict() for u in units],
            "whitebox_couplings": wb_report.to_dict(),
            "hardware": profile.hardware,
            "timeout_sec": max(profile.timeout_sec, 240),
            "p2p_timeout_sec": eng.p2p_timeout_sec,
        }
        atomic_write_json(stage / "source.json", meta)

        if destination.exists():
            shutil.rmtree(destination)
        stage.rename(destination)
    return destination
