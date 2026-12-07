"""Multi-language test runner adapters with unified JUnit XML and static checks."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import shlex
import sys
from typing import Any, Protocol


def added_patch_lines(patch: str) -> list[int]:
    """Return 1-based line numbers added in the post-patch side of a unified diff."""
    at = 0
    lines: list[int] = []
    for line in patch.splitlines():
        if line.startswith("@@"):
            match = re.search(r"\+(\d+)", line)
            if match:
                at = int(match.group(1))
        elif line.startswith("+") and not line.startswith("+++"):
            lines.append(at)
            at += 1
        elif line.startswith(" "):
            at += 1
    return lines


def changed_patch_lines_by_file(patch: str) -> dict[str, set[int]]:
    """Map each modified file path in a unified diff to its 1-based baseline/post line numbers."""
    result: dict[str, set[int]] = {}
    current_file: str | None = None
    old_line = 0
    new_line = 0
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            current_file = None
            continue
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            result.setdefault(current_file, set())
            continue
        if line.startswith("@@") and current_file is not None:
            m = re.search(r"-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?", line)
            if m:
                old_line = int(m.group(1))
                new_line = int(m.group(2))
            continue
        if current_file is None:
            continue
        if line.startswith("-") and not line.startswith("---"):
            result[current_file].add(old_line)
            old_line += 1
        elif line.startswith("+") and not line.startswith("+++"):
            result[current_file].add(new_line)
            new_line += 1
        elif line.startswith(" "):
            old_line += 1
            new_line += 1
    return {path: lines for path, lines in result.items() if lines}


def _find_brace_block_end(lines: list[str], start_idx: int) -> int:
    """Find the 0-based closing line of a `{ ... }` block starting at or after `start_idx`."""
    depth = 0
    opened = False
    for idx in range(start_idx, len(lines)):
        text = lines[idx]
        for ch in text:
            if ch == "{":
                depth += 1
                opened = True
            elif ch == "}":
                depth -= 1
                if opened and depth <= 0:
                    return idx
    return min(len(lines) - 1, start_idx + 1)


class RunnerAdapter(Protocol):
    """Language/framework abstraction for test discovery, execution, and static gates."""

    name: str
    default_source_suffixes: tuple[str, ...]
    default_test_suffixes: tuple[str, ...]

    def is_test_file(self, path: str, test_prefix: str) -> bool: ...

    def extract_test_nodes(
        self, path: str, source_text: str, patch: str
    ) -> tuple[list[str], list[str]]: ...

    def extract_all_test_nodes(self, path: str, source_text: str) -> list[str]: ...

    def build_command(
        self,
        checks: list[str],
        *,
        report_path: Path,
        extra_args: list[str],
        executable: str | None = None,
        scratch_dir: Path | None = None,
    ) -> list[str]: ...

    def build_env(
        self, work: Path, meta: dict[str, Any], base_env: dict[str, str]
    ) -> dict[str, str]: ...

    def build_docker_command(
        self,
        checks: list[str],
        *,
        report_container_path: str,
        extra_args: list[str],
        meta: dict[str, Any],
    ) -> tuple[list[str], dict[str, str]]: ...

    def build_harbor_test_script(self, meta: dict[str, Any], checks: list[str]) -> str: ...

    def count_meaningful_tests(self, extra_test_code: str) -> tuple[int, str | None]: ...

    def extract_private_symbols(self, reference_patch: str) -> set[str]: ...

    def extract_modified_symbols(self, reference_patch: str) -> set[str]: ...

    def extra_test_path(self) -> str: ...

    def validate_extra_test_syntax(self, code: str, path: str) -> str | None: ...


# ---------------------------------------------------------------------------
# Python / Pytest Runner
# ---------------------------------------------------------------------------

def _has_skip_decorator(node: ast.AST) -> bool:
    for dec in getattr(node, "decorator_list", ()):
        text = ast.unparse(dec).lower()
        if any(
            tok in text
            for tok in (
                "mark.skip",
                "skipif",
                "unittest.skip",
                "requires_",
                "skip_if",
                "pytest.skip",
                "xfail",
            )
        ):
            return True
    return False


def _is_meaningful_py_assert(node: ast.Assert) -> bool:
    test = node.test
    if isinstance(test, ast.Constant):
        return False
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.left, ast.Constant)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
    ):
        return False
    return True


def _is_py_assertion_call(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr in {"raises", "warns", "fail"} or func.attr.startswith("assert")
    if isinstance(func, ast.Name):
        return func.id in {"raises", "warns"} or func.id.startswith("assert")
    return False


def _has_real_py_assertion(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert) and _is_meaningful_py_assert(node):
            return True
        if isinstance(node, ast.Call) and _is_py_assertion_call(node):
            return True
    return False


class PytestRunner:
    """Adapter for Python repositories tested with pytest (including mixed-language extensions)."""

    name = "pytest"
    default_source_suffixes = (".py",)
    default_test_suffixes = (".py",)

    def is_test_file(self, path: str, test_prefix: str) -> bool:
        if test_prefix and not path.startswith(test_prefix):
            return False
        fname = Path(path).name
        return path.endswith(".py") and (
            fname.startswith("test_") or fname.endswith("_test.py")
        )

    def extract_test_nodes(
        self, path: str, source_text: str, patch: str
    ) -> tuple[list[str], list[str]]:
        changed = set(added_patch_lines(patch))
        tree = ast.parse(source_text)
        selected: list[str] = []
        selected_skipped: list[str] = []
        control: list[str] = []
        for item in tree.body:
            class_skipped = isinstance(item, ast.ClassDef) and _has_skip_decorator(item)
            methods = (
                [(item, "")]
                if not isinstance(item, ast.ClassDef)
                else [
                    (member, item.name + "::")
                    for member in item.body
                    if item.name.startswith("Test")
                ]
            )
            for node, prefix in methods:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if not node.name.startswith("test_"):
                    continue
                first = min([node.lineno] + [d.lineno for d in node.decorator_list])
                end_line = node.end_lineno or node.lineno
                selector = f"{path}::{prefix}{node.name}"
                is_skipped = class_skipped or _has_skip_decorator(node)
                if any(first <= ln <= end_line for ln in changed):
                    (selected_skipped if is_skipped else selected).append(selector)
                elif not is_skipped:
                    control.append(selector)
        if not selected and selected_skipped:
            selected = selected_skipped
        return selected, control

    def extract_all_test_nodes(
        self, path: str, source_text: str, *, fallback_to_skipped: bool = False
    ) -> list[str]:
        try:
            tree = ast.parse(source_text)
        except SyntaxError:
            return []
        nodes: list[str] = []
        skipped_nodes: list[str] = []
        for item in tree.body:
            class_skipped = isinstance(item, ast.ClassDef) and _has_skip_decorator(item)
            methods = (
                [(item, "")]
                if not isinstance(item, ast.ClassDef)
                else [
                    (member, item.name + "::")
                    for member in item.body
                    if item.name.startswith("Test")
                ]
            )
            for node, prefix in methods:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if not node.name.startswith("test_"):
                    continue
                selector = f"{path}::{prefix}{node.name}"
                if class_skipped or _has_skip_decorator(node):
                    skipped_nodes.append(selector)
                else:
                    nodes.append(selector)
        if not nodes and fallback_to_skipped:
            return skipped_nodes
        return nodes

    def build_command(
        self,
        checks: list[str],
        *,
        report_path: Path,
        extra_args: list[str],
        executable: str | None = None,
        scratch_dir: Path | None = None,
    ) -> list[str]:
        del scratch_dir
        py = executable or sys.executable
        return [
            py,
            "-m",
            "pytest",
            "-q",
            "--junitxml",
            str(report_path),
            *extra_args,
            *checks,
        ]

    def build_env(
        self, work: Path, meta: dict[str, Any], base_env: dict[str, str]
    ) -> dict[str, str]:
        roots = meta.get("python_roots") or [meta.get("python_root", ".")]
        import os

        return {
            **base_env,
            "PYTHONPATH": os.pathsep.join(str(work / r) for r in roots),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_ADDOPTS": "",
        }

    def build_docker_command(
        self,
        checks: list[str],
        *,
        report_container_path: str,
        extra_args: list[str],
        meta: dict[str, Any],
    ) -> tuple[list[str], dict[str, str]]:
        roots = meta.get("python_roots") or [meta.get("python_root", ".")]
        env = {
            "PYTHONPATH": ":".join(f"/work/{r}" for r in roots),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_ADDOPTS": "",
        }
        cmd = [
            "python",
            "-m",
            "pytest",
            "-q",
            "--junitxml",
            report_container_path,
            *extra_args,
            *checks,
        ]
        return cmd, env

    def build_harbor_test_script(self, meta: dict[str, Any], checks: list[str]) -> str:
        checks_joined = " ".join(shlex.quote(c) for c in checks)
        pytest_args = " ".join(shlex.quote(a) for a in (meta.get("pytest_args") or []))
        roots = ":".join(meta.get("python_roots") or [meta.get("python_root", ".")])
        build_lines = _render_harbor_build_cmd(meta)
        return (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "git apply /tests/tests.patch\n"
            f"{build_lines}"
            f'export PYTHONPATH="{roots}"\n'
            "export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1\n"
            'export PYTEST_ADDOPTS=""\n'
            f"python -m pytest -q {pytest_args} {checks_joined}\n"
        )

    def count_meaningful_tests(self, extra_test_code: str) -> tuple[int, str | None]:
        if not (extra_test_code or "").strip():
            return 0, None
        try:
            tree = ast.parse(extra_test_code)
        except SyntaxError as exc:
            return 0, f"syntax error in extra_pytest: {exc.msg}"

        count = 0
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if stmt.name.startswith("test_") and _has_real_py_assertion(stmt):
                    count += 1
            elif isinstance(stmt, ast.ClassDef):
                for member in stmt.body:
                    if (
                        isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and member.name.startswith("test_")
                        and _has_real_py_assertion(member)
                    ):
                        count += 1
        return count, None

    def extract_private_symbols(self, reference_patch: str) -> set[str]:
        return {
            sym
            for sym in re.findall(
                r"(?m)^\+\s*(?:async\s+def|def|class)\s+(_[A-Za-z0-9_]{5,})\b",
                reference_patch,
            )
            if not (sym.startswith("__") and sym.endswith("__"))
        }

    def extract_modified_symbols(self, reference_patch: str) -> set[str]:
        syms: set[str] = set()
        for line in reference_patch.splitlines():
            if line.startswith("@@"):
                hunk = re.search(r"@@\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]{3,})\b", line)
                if hunk:
                    syms.add(hunk.group(1))
            elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
                defn = re.match(
                    r"^[+-]\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]{3,})\b",
                    line,
                )
                if defn:
                    syms.add(defn.group(1))
        return {s for s in syms if not (s.startswith("__") and s.endswith("__"))}

    def extra_test_path(self) -> str:
        return "tests/test_stoiceval_author_contract.py"

    def validate_extra_test_syntax(self, code: str, path: str) -> str | None:
        try:
            compile(code, path, "exec")
        except SyntaxError as exc:
            return str(exc)
        return None


# ---------------------------------------------------------------------------
# Rust / cargo-nextest Runner
# ---------------------------------------------------------------------------

_RUST_TEST_ATTR = re.compile(
    r"^\s*#\[(?:[A-Za-z0-9_:]+::)?(?:test|rstest)\b"
)
_RUST_IGNORE_ATTR = re.compile(r"^\s*#\[ignore\b")
_RUST_FN_DEF = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]"
)
_RUST_ASSERT = re.compile(
    r"\b(?:assert!|assert_eq!|assert_ne!|assert_matches!|debug_assert!|panic!)|#\[should_panic"
)
_RUST_TRIVIAL_ASSERT = re.compile(
    r"assert!\(\s*true\s*\)|assert_eq!\(\s*(\d+|true|false)\s*,\s*\1\s*\)"
)


class CargoNextestRunner:
    """Adapter for Rust repositories tested via `cargo nextest` with JUnit XML."""

    name = "cargo-nextest"
    default_source_suffixes = (".rs",)
    default_test_suffixes = (".rs",)

    def is_test_file(self, path: str, test_prefix: str) -> bool:
        if test_prefix and not path.startswith(test_prefix):
            return False
        if not path.endswith(".rs"):
            return False
        fname = Path(path).name
        return (
            "/tests/" in f"/{path}"
            or fname.endswith("_test.rs")
            or fname == "tests.rs"
        )

    def _scan_rust_tests(self, source_text: str) -> list[tuple[str, int, int, bool]]:
        lines = source_text.splitlines()
        out: list[tuple[str, int, int, bool]] = []
        idx = 0
        while idx < len(lines):
            if _RUST_TEST_ATTR.match(lines[idx]):
                attr_start = idx
                is_ignored = False
                scan = idx
                while scan < len(lines) and (
                    lines[scan].strip().startswith("#[") or not lines[scan].strip()
                ):
                    if _RUST_IGNORE_ATTR.match(lines[scan]):
                        is_ignored = True
                    scan += 1
                if scan < len(lines):
                    fn_m = _RUST_FN_DEF.match(lines[scan])
                    if fn_m:
                        end_idx = _find_brace_block_end(lines, scan)
                        out.append((fn_m.group(1), attr_start + 1, end_idx + 1, is_ignored))
                        idx = end_idx + 1
                        continue
            idx += 1
        return out

    def extract_test_nodes(
        self, path: str, source_text: str, patch: str
    ) -> tuple[list[str], list[str]]:
        changed = set(added_patch_lines(patch))
        selected: list[str] = []
        selected_skipped: list[str] = []
        control: list[str] = []
        for fn_name, start_ln, end_ln, ignored in self._scan_rust_tests(source_text):
            selector = f"{path}::{fn_name}"
            if any(start_ln <= ln <= end_ln for ln in changed):
                (selected_skipped if ignored else selected).append(selector)
            elif not ignored:
                control.append(selector)
        if not selected and selected_skipped:
            selected = selected_skipped
        return selected, control

    def extract_all_test_nodes(self, path: str, source_text: str) -> list[str]:
        return [
            f"{path}::{fn_name}"
            for fn_name, _s, _e, ignored in self._scan_rust_tests(source_text)
            if not ignored
        ]

    @staticmethod
    def _filter_expr(checks: list[str]) -> list[str]:
        terms: list[str] = []
        for chk in checks:
            if "::" in chk:
                fn_name = chk.split("::")[-1]
                terms.append(f"test({fn_name})")
            else:
                stem = Path(chk).stem
                terms.append(f"binary({stem}) | test({stem})")
        if not terms:
            return []
        return ["-E", " | ".join(dict.fromkeys(terms))]

    def build_command(
        self,
        checks: list[str],
        *,
        report_path: Path,
        extra_args: list[str],
        executable: str | None = None,
        scratch_dir: Path | None = None,
    ) -> list[str]:
        cargo = executable or "cargo"
        cmd = [cargo, "nextest", "run", "--no-fail-fast"]
        if scratch_dir is not None:
            cfg = scratch_dir / "stoiceval-nextest.toml"
            cfg.write_text(
                f'[profile.stoiceval.junit]\npath = "{report_path.as_posix()}"\n',
                encoding="utf-8",
            )
            cmd.extend(["--config-file", str(cfg), "--profile", "stoiceval"])
        cmd.extend(extra_args)
        cmd.extend(self._filter_expr(checks))
        return cmd

    def build_env(
        self, work: Path, meta: dict[str, Any], base_env: dict[str, str]
    ) -> dict[str, str]:
        del work, meta
        return {**base_env, "CARGO_NET_OFFLINE": "true"}

    def build_docker_command(
        self,
        checks: list[str],
        *,
        report_container_path: str,
        extra_args: list[str],
        meta: dict[str, Any],
    ) -> tuple[list[str], dict[str, str]]:
        del meta
        filt = " ".join(shlex.quote(x) for x in self._filter_expr(checks))
        args = " ".join(shlex.quote(a) for a in extra_args)
        shell_cmd = (
            f"cat <<'EOF' > /tmp/stoiceval-nextest.toml\n"
            f"[profile.stoiceval.junit]\n"
            f'path = "{report_container_path}"\n'
            f"EOF\n"
            f"cargo nextest run --no-fail-fast --config-file /tmp/stoiceval-nextest.toml "
            f"--profile stoiceval {args} {filt}"
        )
        return ["bash", "-lc", shell_cmd], {"CARGO_NET_OFFLINE": "true"}

    def build_harbor_test_script(self, meta: dict[str, Any], checks: list[str]) -> str:
        filt = " ".join(shlex.quote(x) for x in self._filter_expr(checks))
        args = " ".join(shlex.quote(a) for a in (meta.get("pytest_args") or []))
        build_lines = _render_harbor_build_cmd(meta)
        return (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "git apply /tests/tests.patch\n"
            f"{build_lines}"
            "export CARGO_NET_OFFLINE=true\n"
            f"cargo nextest run --no-fail-fast {args} {filt}\n"
        )

    def count_meaningful_tests(self, extra_test_code: str) -> tuple[int, str | None]:
        if not (extra_test_code or "").strip():
            return 0, None
        lines = extra_test_code.splitlines()
        count = 0
        for _fn, start_ln, end_ln, _ign in self._scan_rust_tests(extra_test_code):
            body = "\n".join(lines[start_ln - 1 : end_ln])
            cleaned = _RUST_TRIVIAL_ASSERT.sub("", body)
            if _RUST_ASSERT.search(cleaned):
                count += 1
        return count, None

    def extract_private_symbols(self, reference_patch: str) -> set[str]:
        return {
            sym
            for sym in re.findall(
                r"(?m)^\+\s*(?:async\s+)?(?:fn|struct|enum)\s+([a-z_][A-Za-z0-9_]{4,})\b",
                reference_patch,
            )
            if not sym.startswith("test_")
        }

    def extract_modified_symbols(self, reference_patch: str) -> set[str]:
        syms: set[str] = set()
        for line in reference_patch.splitlines():
            if line.startswith("@@"):
                hunk = re.search(
                    r"@@.*\b(?:fn|struct|enum|trait|impl)\s+([A-Za-z_][A-Za-z0-9_]{3,})\b",
                    line,
                )
                if hunk:
                    syms.add(hunk.group(1))
            elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
                defn = re.match(
                    r"^[+-]\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum)\s+([A-Za-z_][A-Za-z0-9_]{3,})\b",
                    line,
                )
                if defn:
                    syms.add(defn.group(1))
        return syms

    def extra_test_path(self) -> str:
        return "tests/stoiceval_author_contract.rs"

    def validate_extra_test_syntax(self, code: str, path: str) -> str | None:
        del path
        if code.count("{") != code.count("}"):
            return "unbalanced braces in Rust test code"
        return None


# ---------------------------------------------------------------------------
# Go / gotestsum Runner
# ---------------------------------------------------------------------------

_GO_TEST_FN = re.compile(r"^\s*func\s+(Test[A-Za-z0-9_]+)\s*\(")
_GO_ASSERT = re.compile(r"\b(?:t\.(?:Error|Errorf|Fatal|Fatalf|Fail|FailNow)|assert\.|require\.)")


class GoTestRunner:
    """Adapter for Go repositories tested via `gotestsum` (JUnit XML)."""

    name = "go-test"
    default_source_suffixes = (".go",)
    default_test_suffixes = (".go",)

    def is_test_file(self, path: str, test_prefix: str) -> bool:
        if test_prefix and test_prefix != "." and not path.startswith(test_prefix):
            return False
        return path.endswith("_test.go")

    def _scan_go_tests(self, source_text: str) -> list[tuple[str, int, int, bool]]:
        lines = source_text.splitlines()
        out: list[tuple[str, int, int, bool]] = []
        idx = 0
        while idx < len(lines):
            m = _GO_TEST_FN.match(lines[idx])
            if m:
                end_idx = _find_brace_block_end(lines, idx)
                body = "\n".join(lines[idx : end_idx + 1])
                is_skipped = bool(re.search(r"\bt\.Skip(?:f|Now)?\s*\(", body))
                out.append((m.group(1), idx + 1, end_idx + 1, is_skipped))
                idx = end_idx + 1
                continue
            idx += 1
        return out

    @staticmethod
    def _pkg_dir(path: str) -> str:
        parent = Path(path).parent.as_posix()
        return "." if parent in ("", ".") else f"./{parent}"

    def extract_test_nodes(
        self, path: str, source_text: str, patch: str
    ) -> tuple[list[str], list[str]]:
        changed = set(added_patch_lines(patch))
        pkg = self._pkg_dir(path)
        selected: list[str] = []
        selected_skipped: list[str] = []
        control: list[str] = []
        for fn_name, start_ln, end_ln, skipped in self._scan_go_tests(source_text):
            selector = f"{pkg}::{fn_name}"
            if any(start_ln <= ln <= end_ln for ln in changed):
                (selected_skipped if skipped else selected).append(selector)
            elif not skipped:
                control.append(selector)
        if not selected and selected_skipped:
            selected = selected_skipped
        return selected, control

    def extract_all_test_nodes(self, path: str, source_text: str) -> list[str]:
        pkg = self._pkg_dir(path)
        return [
            f"{pkg}::{fn_name}"
            for fn_name, _s, _e, skipped in self._scan_go_tests(source_text)
            if not skipped
        ]

    @staticmethod
    def _split_go_checks(checks: list[str]) -> tuple[list[str], list[str]]:
        pkgs: list[str] = []
        names: list[str] = []
        for chk in checks:
            if "::" in chk:
                pkg, name = chk.split("::", 1)
                pkgs.append(pkg if pkg.startswith(".") else f"./{pkg}")
                names.append(re.escape(name))
            else:
                pkgs.append(chk if chk.startswith(".") else f"./{chk}")
        unique_pkgs = list(dict.fromkeys(pkgs)) or ["./..."]
        run_flags = ["-run", f"^({'|'.join(dict.fromkeys(names))})$"] if names else []
        return unique_pkgs, run_flags

    def build_command(
        self,
        checks: list[str],
        *,
        report_path: Path,
        extra_args: list[str],
        executable: str | None = None,
        scratch_dir: Path | None = None,
    ) -> list[str]:
        del scratch_dir
        exe = executable or "gotestsum"
        pkgs, run_flags = self._split_go_checks(checks)
        return [exe, "--junitfile", str(report_path), "--", *extra_args, *run_flags, *pkgs]

    def build_env(
        self, work: Path, meta: dict[str, Any], base_env: dict[str, str]
    ) -> dict[str, str]:
        del work, meta
        return {**base_env, "GOPROXY": "off"}

    def build_docker_command(
        self,
        checks: list[str],
        *,
        report_container_path: str,
        extra_args: list[str],
        meta: dict[str, Any],
    ) -> tuple[list[str], dict[str, str]]:
        del meta
        pkgs, run_flags = self._split_go_checks(checks)
        cmd = [
            "gotestsum",
            "--junitfile",
            report_container_path,
            "--",
            *extra_args,
            *run_flags,
            *pkgs,
        ]
        return cmd, {"GOPROXY": "off"}

    def build_harbor_test_script(self, meta: dict[str, Any], checks: list[str]) -> str:
        pkgs, run_flags = self._split_go_checks(checks)
        args = " ".join(shlex.quote(a) for a in (meta.get("pytest_args") or []))
        tail = " ".join(shlex.quote(x) for x in [*run_flags, *pkgs])
        build_lines = _render_harbor_build_cmd(meta)
        return (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "git apply /tests/tests.patch\n"
            f"{build_lines}"
            "export GOPROXY=off\n"
            f"go test -v {args} {tail}\n"
        )

    def count_meaningful_tests(self, extra_test_code: str) -> tuple[int, str | None]:
        if not (extra_test_code or "").strip():
            return 0, None
        lines = extra_test_code.splitlines()
        count = 0
        for _fn, start_ln, end_ln, _skip in self._scan_go_tests(extra_test_code):
            body = "\n".join(lines[start_ln - 1 : end_ln])
            if _GO_ASSERT.search(body):
                count += 1
        return count, None

    def extract_private_symbols(self, reference_patch: str) -> set[str]:
        return set(
            re.findall(
                r"(?m)^\+\s*func\s+(?:\([^)]*\)\s*)?([a-z][A-Za-z0-9_]{4,})\s*\(",
                reference_patch,
            )
        )

    def extract_modified_symbols(self, reference_patch: str) -> set[str]:
        syms: set[str] = set()
        for line in reference_patch.splitlines():
            if line.startswith("@@"):
                hunk = re.search(
                    r"@@.*\bfunc\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]{3,})\s*\(",
                    line,
                )
                if hunk:
                    syms.add(hunk.group(1))
            elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
                defn = re.match(
                    r"^[+-]\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]{3,})\s*\(",
                    line,
                )
                if defn:
                    syms.add(defn.group(1))
        return syms

    def extra_test_path(self) -> str:
        return "stoiceval_author_contract_test.go"

    def validate_extra_test_syntax(self, code: str, path: str) -> str | None:
        del path
        if code.count("{") != code.count("}"):
            return "unbalanced braces in Go test code"
        return None


# ---------------------------------------------------------------------------
# TypeScript / JavaScript Vitest Runner
# ---------------------------------------------------------------------------

_VITEST_SUFFIXES = (
    ".test.ts",
    ".spec.ts",
    ".test.tsx",
    ".spec.tsx",
    ".test.js",
    ".spec.js",
    ".test.jsx",
    ".spec.jsx",
    ".test.mjs",
    ".spec.mjs",
)
_VITEST_CASE = re.compile(
    r"^\s*(?:it|test)(?:\.(skip|only|todo))?\(\s*(['\"`])(.+?)\2"
)
_VITEST_EXPECT = re.compile(
    r"\bexpect\s*\(.+?\)\s*\.(?:not\.)?(?:to[A-Z]|resolves|rejects)"
)
_VITEST_TRIVIAL = re.compile(
    r"expect\(\s*(true|false|\d+)\s*\)\.to(?:Be|Equal)\(\s*\1\s*\)"
)


class VitestRunner:
    """Adapter for TypeScript/JavaScript repositories tested via `vitest` (JUnit XML)."""

    name = "vitest"
    default_source_suffixes = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
    default_test_suffixes = _VITEST_SUFFIXES

    def is_test_file(self, path: str, test_prefix: str) -> bool:
        if test_prefix and not path.startswith(test_prefix):
            return False
        return path.endswith(_VITEST_SUFFIXES)

    def _scan_vitest_cases(self, source_text: str) -> list[tuple[str, int, int, bool]]:
        lines = source_text.splitlines()
        out: list[tuple[str, int, int, bool]] = []
        idx = 0
        while idx < len(lines):
            m = _VITEST_CASE.match(lines[idx])
            if m:
                modifier, _quote, title = m.groups()
                end_idx = _find_brace_block_end(lines, idx)
                is_skipped = modifier in {"skip", "todo"}
                out.append((title, idx + 1, end_idx + 1, is_skipped))
                idx = end_idx + 1
                continue
            idx += 1
        return out

    def extract_test_nodes(
        self, path: str, source_text: str, patch: str
    ) -> tuple[list[str], list[str]]:
        changed = set(added_patch_lines(patch))
        selected: list[str] = []
        selected_skipped: list[str] = []
        control: list[str] = []
        for title, start_ln, end_ln, skipped in self._scan_vitest_cases(source_text):
            selector = f"{path}::{title}"
            if any(start_ln <= ln <= end_ln for ln in changed):
                (selected_skipped if skipped else selected).append(selector)
            elif not skipped:
                control.append(selector)
        if not selected and selected_skipped:
            selected = selected_skipped
        return selected, control

    def extract_all_test_nodes(self, path: str, source_text: str) -> list[str]:
        return [
            f"{path}::{title}"
            for title, _s, _e, skipped in self._scan_vitest_cases(source_text)
            if not skipped
        ]

    @staticmethod
    def _split_vitest_checks(checks: list[str]) -> tuple[list[str], list[str]]:
        files: list[str] = []
        titles: list[str] = []
        for chk in checks:
            if "::" in chk:
                fpath, title = chk.split("::", 1)
                files.append(fpath)
                titles.append(re.escape(title))
            else:
                files.append(chk)
        unique_files = list(dict.fromkeys(files))
        title_args = ["-t", "|".join(dict.fromkeys(titles))] if titles else []
        return unique_files, title_args

    def build_command(
        self,
        checks: list[str],
        *,
        report_path: Path,
        extra_args: list[str],
        executable: str | None = None,
        scratch_dir: Path | None = None,
    ) -> list[str]:
        del scratch_dir
        files, title_args = self._split_vitest_checks(checks)
        base = [executable, "run"] if executable else ["npx", "vitest", "run"]
        return [
            *base,
            "--reporter=junit",
            f"--outputFile={report_path}",
            *extra_args,
            *title_args,
            *files,
        ]

    def build_env(
        self, work: Path, meta: dict[str, Any], base_env: dict[str, str]
    ) -> dict[str, str]:
        del work, meta
        return {**base_env, "CI": "true"}

    def build_docker_command(
        self,
        checks: list[str],
        *,
        report_container_path: str,
        extra_args: list[str],
        meta: dict[str, Any],
    ) -> tuple[list[str], dict[str, str]]:
        del meta
        files, title_args = self._split_vitest_checks(checks)
        cmd = [
            "npx",
            "vitest",
            "run",
            "--reporter=junit",
            f"--outputFile={report_container_path}",
            *extra_args,
            *title_args,
            *files,
        ]
        return cmd, {"CI": "true"}

    def build_harbor_test_script(self, meta: dict[str, Any], checks: list[str]) -> str:
        files, title_args = self._split_vitest_checks(checks)
        args = " ".join(shlex.quote(a) for a in (meta.get("pytest_args") or []))
        tail = " ".join(shlex.quote(x) for x in [*title_args, *files])
        build_lines = _render_harbor_build_cmd(meta)
        return (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "git apply /tests/tests.patch\n"
            f"{build_lines}"
            "export CI=true\n"
            f"npx vitest run {args} {tail}\n"
        )

    def count_meaningful_tests(self, extra_test_code: str) -> tuple[int, str | None]:
        if not (extra_test_code or "").strip():
            return 0, None
        lines = extra_test_code.splitlines()
        count = 0
        for _title, start_ln, end_ln, _skip in self._scan_vitest_cases(extra_test_code):
            body = "\n".join(lines[start_ln - 1 : end_ln])
            cleaned = _VITEST_TRIVIAL.sub("", body)
            if _VITEST_EXPECT.search(cleaned):
                count += 1
        return count, None

    def extract_private_symbols(self, reference_patch: str) -> set[str]:
        return set(
            re.findall(
                r"(?m)^\+\s*(?:async\s+)?(?:function|class)\s+([_A-Za-z][A-Za-z0-9_]{4,})\b",
                reference_patch,
            )
        )

    def extract_modified_symbols(self, reference_patch: str) -> set[str]:
        syms: set[str] = set()
        for line in reference_patch.splitlines():
            if line.startswith("@@"):
                hunk = re.search(
                    r"@@.*\b(?:function|class)\s+([A-Za-z_][A-Za-z0-9_]{3,})\b", line
                )
                if hunk:
                    syms.add(hunk.group(1))
            elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
                defn = re.match(
                    r"^[+-]\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_][A-Za-z0-9_]{3,})\b",
                    line,
                )
                if defn:
                    syms.add(defn.group(1))
        return syms

    def extra_test_path(self) -> str:
        return "tests/stoiceval_author_contract.test.ts"

    def validate_extra_test_syntax(self, code: str, path: str) -> str | None:
        del path
        if code.count("{") != code.count("}"):
            return "unbalanced braces in TypeScript/JavaScript test code"
        return None


def _render_harbor_build_cmd(meta: dict[str, Any]) -> str:
    build_cmd = meta.get("build_cmd") or []
    if not build_cmd:
        return ""
    return " ".join(shlex.quote(str(part)) for part in build_cmd) + "\n"


_RUNNERS: dict[str, RunnerAdapter] = {
    "pytest": PytestRunner(),
    "cargo-nextest": CargoNextestRunner(),
    "go-test": GoTestRunner(),
    "vitest": VitestRunner(),
}


def get_runner(name: str | None = None) -> RunnerAdapter:
    """Resolve a registered multi-language RunnerAdapter by name (default: pytest)."""
    key = (name or "pytest").strip().lower()
    if key not in _RUNNERS:
        supported = ", ".join(sorted(_RUNNERS))
        raise ValueError(f"Unsupported test runner '{key}'; expected one of: {supported}")
    return _RUNNERS[key]
