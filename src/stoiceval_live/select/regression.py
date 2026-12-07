"""Three-layer P2P regression test selection and SQLite coverage reverse index."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

from stoiceval_live.runtime.runners import changed_patch_lines_by_file, get_runner
from stoiceval_live.utils import run_pgroup, utc_now_iso


def decode_coverage_numbits(blob: bytes) -> list[int]:
    """Decode a coverage.py SQLite `line_bits.numbits` bitset into 1-based line numbers."""
    lines: list[int] = []
    for byte_idx, byte_val in enumerate(blob):
        if byte_val == 0:
            continue
        base = byte_idx * 8
        for bit in range(8):
            if byte_val & (1 << bit):
                lines.append(base + bit)
    return lines


class CoverageReverseIndex:
    """Persistent SQLite reverse index mapping source file/lines -> covering test nodes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS coverage_hits (
                    repo TEXT NOT NULL,
                    commit_sha TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    line_no INTEGER NOT NULL,
                    test_node TEXT NOT NULL,
                    duration_ms REAL NOT NULL DEFAULT 0.0,
                    PRIMARY KEY (repo, source_path, line_no, test_node)
                );
                CREATE INDEX IF NOT EXISTS idx_cov_repo_path_line
                    ON coverage_hits (repo, source_path, line_no);
                CREATE TABLE IF NOT EXISTS coverage_meta (
                    repo TEXT PRIMARY KEY,
                    commit_sha TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    total_tests INTEGER NOT NULL,
                    total_hits INTEGER NOT NULL
                );
                """
            )

    def has_repo(self, repo: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM coverage_meta WHERE repo = ?",
                (repo.strip().lower(),),
            ).fetchone()
            return row is not None

    def record_hits(
        self,
        repo: str,
        commit_sha: str,
        hits: list[tuple[str, int, str, float]],
    ) -> int:
        """Replace coverage mapping for `repo` with `(source_path, line_no, test_node, duration_ms)`."""
        norm_repo = repo.strip().lower()
        normalized = [
            (norm_repo, commit_sha, src.lstrip("./"), int(ln), node, float(dur))
            for src, ln, node, dur in hits
            if src and node and int(ln) > 0
        ]
        unique_tests = {row[4] for row in normalized}
        with self._connect() as conn:
            conn.execute("DELETE FROM coverage_hits WHERE repo = ?", (norm_repo,))
            if normalized:
                conn.executemany(
                    "INSERT OR REPLACE INTO coverage_hits "
                    "(repo, commit_sha, source_path, line_no, test_node, duration_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    normalized,
                )
            conn.execute(
                "INSERT OR REPLACE INTO coverage_meta "
                "(repo, commit_sha, updated_at, total_tests, total_hits) "
                "VALUES (?, ?, ?, ?, ?)",
                (norm_repo, commit_sha, utc_now_iso(), len(unique_tests), len(normalized)),
            )
        return len(normalized)

    def query_covering_tests(
        self,
        repo: str,
        changed_lines_by_file: dict[str, set[int]],
        *,
        max_nodes: int = 300,
    ) -> list[str]:
        """Return test nodes covering changed lines (ranked by line overlap DESC, duration ASC)."""
        if not changed_lines_by_file or max_nodes <= 0:
            return []
        norm_repo = repo.strip().lower()
        line_scores: dict[str, int] = {}
        file_scores: dict[str, int] = {}
        durations: dict[str, float] = {}

        with self._connect() as conn:
            for raw_path, lines in changed_lines_by_file.items():
                src_path = raw_path.lstrip("./")
                if lines:
                    placeholders = ",".join("?" for _ in lines)
                    rows = conn.execute(
                        f"SELECT test_node, COUNT(*) AS hits, MIN(duration_ms) "
                        f"FROM coverage_hits "
                        f"WHERE repo = ? AND source_path = ? AND line_no IN ({placeholders}) "
                        f"GROUP BY test_node",
                        (norm_repo, src_path, *sorted(lines)),
                    ).fetchall()
                    for node, hit_cnt, dur in rows:
                        line_scores[node] = line_scores.get(node, 0) + int(hit_cnt)
                        durations[node] = min(durations.get(node, float("inf")), float(dur))

                # Also collect file-level coverage overlap as secondary signal
                f_rows = conn.execute(
                    "SELECT test_node, COUNT(*) AS hits, MIN(duration_ms) "
                    "FROM coverage_hits "
                    "WHERE repo = ? AND source_path = ? "
                    "GROUP BY test_node",
                    (norm_repo, src_path),
                ).fetchall()
                for node, hit_cnt, dur in f_rows:
                    file_scores[node] = file_scores.get(node, 0) + int(hit_cnt)
                    durations[node] = min(durations.get(node, float("inf")), float(dur))

        all_nodes = set(line_scores) | set(file_scores)
        ranked = sorted(
            all_nodes,
            key=lambda n: (
                -line_scores.get(n, 0),
                -file_scores.get(n, 0),
                durations.get(n, 0.0),
                n,
            ),
        )
        return ranked[:max_nodes]

    def build_from_pytest_coverage(
        self,
        repo: str,
        commit_sha: str,
        repo_root: Path,
        *,
        test_prefix: str = "tests/",
        python_roots: tuple[str, ...] = (".",),
        pytest_args: tuple[str, ...] = (),
        python_executable: str | None = None,
        timeout_sec: int = 600,
    ) -> dict[str, Any]:
        """Run `pytest --cov --cov-context=test` in `repo_root` and ingest `.coverage` SQLite."""
        py = python_executable or sys.executable
        root_resolved = repo_root.resolve()
        with tempfile.TemporaryDirectory(prefix="stoiceval-cov-index-") as td:
            cov_file = Path(td) / ".coverage"
            junit_file = Path(td) / "junit.xml"
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join(str(root_resolved / r) for r in python_roots),
                "COVERAGE_FILE": str(cov_file),
            }
            target = test_prefix if (root_resolved / test_prefix).exists() else "."
            cmd = [
                py,
                "-m",
                "pytest",
                "-q",
                "--cov=.",
                "--cov-context=test",
                f"--junitxml={junit_file}",
                *pytest_args,
                target,
            ]
            proc = run_pgroup(
                cmd,
                cwd=root_resolved,
                env=env,
                timeout=timeout_sec,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if not cov_file.is_file():
                out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
                raise RuntimeError(
                    "Coverage database was not produced (ensure pytest-cov is installed in target env): "
                    + out[-500:]
                )

            durations_ms = _parse_junit_durations_ms(junit_file) if junit_file.is_file() else {}
            hits = _extract_hits_from_coverage_db(cov_file, root_resolved, durations_ms)
            inserted = self.record_hits(repo, commit_sha, hits)
            return {
                "repo": repo.strip().lower(),
                "commit_sha": commit_sha,
                "hits": inserted,
                "tests": len({h[2] for h in hits}),
                "pytest_returncode": proc.returncode,
            }


def _parse_junit_durations_ms(junit_file: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        root = ET.parse(junit_file).getroot()
    except ET.ParseError:
        return out
    for case in root.findall(".//testcase"):
        cn = (case.get("classname") or "").strip()
        name = (case.get("name") or "").strip()
        if not name:
            continue
        try:
            dur = float(case.get("time") or 0.0) * 1000.0
        except ValueError:
            dur = 0.0
        key = f"{cn}::{name}" if cn else name
        out[key] = dur
        out[name] = dur
    return out


def _normalize_pytest_context(raw_context: str) -> str | None:
    ctx = (raw_context or "").strip()
    if not ctx or ctx == "empty":
        return None
    if "|" in ctx:
        ctx = ctx.split("|", 1)[0].strip()
    if not ctx or "::" not in ctx:
        return None
    return ctx


def _extract_hits_from_coverage_db(
    cov_file: Path,
    repo_root: Path,
    durations_ms: dict[str, float],
) -> list[tuple[str, int, str, float]]:
    hits: list[tuple[str, int, str, float]] = []
    with sqlite3.connect(str(cov_file)) as cov_db:
        rows = cov_db.execute(
            """
            SELECT f.path, c.context, lb.numbits
            FROM line_bits lb
            JOIN file f ON f.id = lb.file_id
            JOIN context c ON c.id = lb.context_id
            """
        ).fetchall()
    for raw_path, raw_ctx, blob in rows:
        test_node = _normalize_pytest_context(str(raw_ctx))
        if not test_node:
            continue
        p = Path(str(raw_path))
        try:
            rel = p.resolve().relative_to(repo_root).as_posix()
        except ValueError:
            continue
        fn_tail = test_node.split("::")[-1]
        dur = durations_ms.get(fn_tail, 0.0)
        for ln in decode_coverage_numbits(bytes(blob)):
            hits.append((rel, ln, test_node, dur))
    return hits


# ---------------------------------------------------------------------------
# Layer 2: Static Reverse-Import & Mirrored-Module Discovery
# ---------------------------------------------------------------------------

def _module_candidates_from_source(
    source_paths: list[str],
    python_roots: tuple[str, ...],
) -> tuple[set[str], set[str], set[str]]:
    """Return `(exact_modules, parent_packages, stems)` derived from modified source paths."""
    exact_modules: set[str] = set()
    parent_packages: set[str] = set()
    stems: set[str] = set()
    strip_prefixes = tuple(dict.fromkeys([*python_roots, "src", "python"]))
    for raw in source_paths:
        rel = raw.lstrip("./")
        p = Path(rel)
        stem = p.stem.lstrip("_")
        if stem and stem != "init" and len(stem) >= 3:
            stems.add(stem.lower())
        if p.parent.name and p.parent.name not in {"src", "python", "lib", "libs"}:
            stems.add(p.parent.name.lstrip("_").lower())

        mod_rel = rel
        for pref in strip_prefixes:
            norm = pref.strip("./")
            if norm and mod_rel.startswith(norm + "/"):
                mod_rel = mod_rel[len(norm) + 1 :]
                break
        if mod_rel.endswith("/__init__.py"):
            mod = mod_rel[: -len("/__init__.py")].replace("/", ".")
        elif mod_rel.endswith(".py"):
            mod = mod_rel[:-3].replace("/", ".")
        else:
            mod = ""
        if mod:
            exact_modules.add(mod)
            parts = mod.split(".")
            for depth in range(1, len(parts)):
                parent_packages.add(".".join(parts[:depth]))
            if len(parts) == 1:
                parent_packages.add(mod)
    return exact_modules, parent_packages, stems


def _score_python_test_file(
    rel_path: str,
    source_text: str,
    *,
    exact_modules: set[str],
    parent_packages: set[str],
    stems: set[str],
    modified_symbols: set[str],
) -> int:
    score = 0
    lower_path = rel_path.lower()
    path_parts = {part.lower() for part in Path(lower_path).parts}
    file_stem = Path(lower_path).stem
    for stem in stems:
        if stem in path_parts or f"_{stem}" in file_stem or f"{stem}_" in file_stem or file_stem == f"test_{stem}":
            score += 6
            break

    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return score

    imported_mods: set[str] = set()
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                imported_mods.add(mod)
            for alias in node.names:
                imported_names.add(alias.name)
                if mod:
                    imported_mods.add(f"{mod}.{alias.name}")

    if any(
        imp == target or imp.startswith(target + ".")
        for imp in imported_mods
        for target in exact_modules
    ):
        score += 10
    elif any(
        imp == pkg or imp.startswith(pkg + ".")
        for imp in imported_mods
        for pkg in parent_packages
    ):
        score += 4
        if modified_symbols and (imported_names & modified_symbols):
            score += 8
    return score


def _score_generic_test_file(
    rel_path: str,
    source_text: str,
    *,
    source_paths: list[str],
    stems: set[str],
    modified_symbols: set[str],
) -> int:
    score = 0
    lower_path = rel_path.lower()
    src_dirs = {Path(s).parent.as_posix() for s in source_paths}
    if Path(rel_path).parent.as_posix() in src_dirs:
        score += 10
    for stem in stems:
        if stem in lower_path:
            score += 6
            break
        if re.search(rf"\b{re.escape(stem)}\b", source_text):
            score += 4
            break
    if modified_symbols:
        for sym in list(modified_symbols)[:20]:
            if len(sym) >= 4 and re.search(rf"\b{re.escape(sym)}\b", source_text):
                score += 8
                break
    return score


def discover_static_p2p_tests(
    repo_root: Path,
    *,
    source_paths: list[str],
    test_prefix: str,
    runner: str = "pytest",
    python_roots: tuple[str, ...] = (".",),
    skipped_test_prefixes: tuple[str, ...] = (),
    exclude_files: set[str] | None = None,
    modified_symbols: set[str] | None = None,
    max_files: int = 40,
    max_nodes: int = 300,
) -> list[str]:
    """Layer 2: discover regression tests via static reverse-import and mirrored module layout."""
    if max_files <= 0 or max_nodes <= 0 or not source_paths:
        return []
    adapter = get_runner(runner)
    excluded = set(exclude_files or ())
    mod_syms = set(modified_symbols or ())
    exact_modules, parent_packages, stems = _module_candidates_from_source(
        source_paths, python_roots
    )

    search_root = repo_root / test_prefix if test_prefix and test_prefix != "." else repo_root
    if not search_root.exists():
        return []

    scored_files: list[tuple[int, str, str]] = []
    for path in sorted(search_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root).as_posix()
        if rel in excluded:
            continue
        if skipped_test_prefixes and rel.startswith(skipped_test_prefixes):
            continue
        if not adapter.is_test_file(rel, test_prefix):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if adapter.name == "pytest":
            sc = _score_python_test_file(
                rel,
                text,
                exact_modules=exact_modules,
                parent_packages=parent_packages,
                stems=stems,
                modified_symbols=mod_syms,
            )
        else:
            sc = _score_generic_test_file(
                rel,
                text,
                source_paths=source_paths,
                stems=stems,
                modified_symbols=mod_syms,
            )
        if sc > 0:
            scored_files.append((sc, rel, text))

    scored_files.sort(key=lambda item: (-item[0], item[1]))
    selected_nodes: list[str] = []
    for _score, rel, text in scored_files[:max_files]:
        nodes = adapter.extract_all_test_nodes(rel, text)
        if not nodes:
            nodes = [rel]
        for node in nodes:
            selected_nodes.append(node)
            if len(selected_nodes) >= max_nodes:
                return selected_nodes
    return selected_nodes


# ---------------------------------------------------------------------------
# Unified 3-Layer Selection Funnel
# ---------------------------------------------------------------------------

def select_p2p_candidates(
    *,
    repo: str,
    repo_root: Path,
    source_paths: list[str],
    reference_patch: str,
    f2p_checks: list[str],
    layer1_controls: list[str],
    test_prefix: str,
    runner: str = "pytest",
    python_roots: tuple[str, ...] = (".",),
    skipped_test_prefixes: tuple[str, ...] = (),
    coverage_index: CoverageReverseIndex | None = None,
    enable_static: bool = True,
    enable_coverage: bool = True,
    max_p2p_checks: int = 300,
    max_p2p_files: int = 40,
) -> tuple[list[str], dict[str, Any]]:
    """Select P2P regression checks via 3-layer funnel:
    Layer 1: all same-file control tests from modified test files
    Layer 3: dynamic coverage reverse-index hits (highest precision when available)
    Layer 2: static reverse-import & mirrored-module tests across the repo
    """
    f2p_set = set(f2p_checks)
    f2p_files = {chk.split("::", 1)[0] for chk in f2p_checks}
    selected: list[str] = []
    seen: set[str] = set(f2p_set)
    counts = {
        "layer1_same_file": 0,
        "layer3_coverage": 0,
        "layer2_static_import": 0,
    }

    def _add(nodes: list[str], bucket: str) -> None:
        for node in nodes:
            if len(selected) >= max_p2p_checks:
                return
            if not node or node in seen:
                continue
            if skipped_test_prefixes and node.startswith(skipped_test_prefixes):
                continue
            seen.add(node)
            selected.append(node)
            counts[bucket] += 1

    # Layer 1: All same-file control tests
    _add(layer1_controls, "layer1_same_file")

    # Layer 3: Dynamic coverage reverse index (if built for this repo)
    if (
        enable_coverage
        and coverage_index is not None
        and len(selected) < max_p2p_checks
        and coverage_index.has_repo(repo)
    ):
        changed_lines = changed_patch_lines_by_file(reference_patch)
        cov_nodes = coverage_index.query_covering_tests(
            repo,
            changed_lines,
            max_nodes=max_p2p_checks - len(selected),
        )
        _add(cov_nodes, "layer3_coverage")

    # Layer 2: Static reverse-import & mirrored-module discovery
    if enable_static and len(selected) < max_p2p_checks:
        adapter = get_runner(runner)
        mod_syms = adapter.extract_modified_symbols(reference_patch)
        static_nodes = discover_static_p2p_tests(
            repo_root,
            source_paths=source_paths,
            test_prefix=test_prefix,
            runner=runner,
            python_roots=python_roots,
            skipped_test_prefixes=skipped_test_prefixes,
            exclude_files=f2p_files,
            modified_symbols=mod_syms,
            max_files=max_p2p_files,
            max_nodes=max_p2p_checks - len(selected),
        )
        _add(static_nodes, "layer2_static_import")

    report = {
        **counts,
        "total_candidates": len(selected),
        "budget_max_checks": max_p2p_checks,
        "budget_max_files": max_p2p_files,
    }
    return selected, report
