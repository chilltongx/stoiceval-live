"""Offline multi-language verifiers with dual-track F2P/P2P JUnit grading."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Protocol
import xml.etree.ElementTree as ET

from stoiceval_live.runtime.offline import OfflineLimits, pin_image, run_offline
from stoiceval_live.runtime.runners import get_runner
from stoiceval_live.utils import run_pgroup, sha256_file, sha256_json, unpack_blind_workspace


@dataclass
class GradeResult:
    verdict: str  # "pass" | "fail" | "infra_error"
    summary: str
    exit_code: int
    seconds: float
    log_path: str
    log_sha256: str
    target_failures: list[str]
    scope: str = "all"
    check_outcomes: dict[str, str] = field(default_factory=dict)
    f2p_passed: int = 0
    f2p_failed: int = 0
    p2p_passed: int = 0
    p2p_failed: int = 0
    case_digests: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "summary": self.summary,
            "exit_code": self.exit_code,
            "seconds": self.seconds,
            "log_path": self.log_path,
            "log_sha256": self.log_sha256,
            "target_failures": list(self.target_failures),
            "scope": self.scope,
            "check_outcomes": dict(self.check_outcomes),
            "f2p_passed": self.f2p_passed,
            "f2p_failed": self.f2p_failed,
            "p2p_passed": self.p2p_passed,
            "p2p_failed": self.p2p_failed,
            "case_digests": dict(self.case_digests),
        }


class VerifierBackend(Protocol):
    """Grades an optional candidate patch against a task's hidden tests."""

    @property
    def identity(self) -> str: ...

    def grade(
        self,
        task_dir: Path,
        candidate_patch: Path | None,
        log_path: Path,
        *,
        scope: str = "all",
    ) -> GradeResult: ...


def resolve_scoped_checks(
    meta: dict[str, Any], scope: str = "all"
) -> tuple[list[str], list[str], list[str]]:
    """Return `(active_checks, f2p_checks, p2p_checks)` for a grading scope."""
    f2p = list(dict.fromkeys(meta.get("f2p_checks", meta.get("checks")) or []))
    f2p_set = set(f2p)
    p2p = [c for c in dict.fromkeys(meta.get("p2p_checks") or []) if c not in f2p_set]
    if scope == "f2p":
        return f2p, f2p, p2p
    if scope == "p2p":
        return p2p, f2p, p2p
    return list(dict.fromkeys([*f2p, *p2p])), f2p, p2p


def _build_apply_patch_cmd(
    meta: dict[str, Any],
    candidate_patch: Path,
    *,
    ignore_whitespace: bool = False,
) -> list[str]:
    globs = list(meta.get("source_globs") or [])
    if not globs:
        globs = [str(meta.get("source_glob", "**"))]
    cmd = ["git", "apply", "--numstat", "--apply"]
    if ignore_whitespace:
        cmd.append("--ignore-whitespace")
    # git apply uses the first matching pattern. Protect test files even for "**".
    for excl in meta.get("excluded_source_globs") or ():
        if excl:
            cmd.append(f"--exclude={excl}")
    for test_path in meta.get("test_paths") or ():
        if test_path:
            cmd.append(f"--exclude={test_path}")
    for glob in globs:
        if glob:
            cmd.append(f"--include={glob}")
    cmd.append(str(candidate_patch.resolve()))
    return cmd


def _apply_candidate_patch(
    meta: dict[str, Any],
    candidate_patch: Path,
    cwd: Path,
) -> subprocess.CompletedProcess[str]:
    """Apply candidate patch, retrying with --ignore-whitespace for CRLF/LF mismatches."""
    applied = subprocess.run(
        _build_apply_patch_cmd(meta, candidate_patch),
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if applied.returncode != 0:
        applied = subprocess.run(
            _build_apply_patch_cmd(meta, candidate_patch, ignore_whitespace=True),
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    if applied.returncode == 0 and not applied.stdout.strip():
        return subprocess.CompletedProcess(applied.args, 1, "", "No applicable source changes")
    return applied


def _module_parts_match(cn_mod: list[str], mod_parts: list[str]) -> bool:
    if not cn_mod or not mod_parts or cn_mod[-1] != mod_parts[-1]:
        return False
    if len(cn_mod) <= len(mod_parts):
        return mod_parts[-len(cn_mod) :] == cn_mod
    return cn_mod[-len(mod_parts) :] == mod_parts


def match_junit_cases(
    check: str,
    cases: list[ET.Element],
    *,
    runner: str = "pytest",
) -> list[ET.Element]:
    """Return JUnit testcase elements matching a runner-specific selector."""
    if runner == "cargo-nextest":
        target = check.split("::")[-1] if "::" in check else Path(check).stem
        return [
            node
            for node in cases
            if (node.get("name") or "") == target
            or (node.get("name") or "").endswith("::" + target)
            or ("::" not in check and target in (node.get("classname") or ""))
        ]

    if runner == "go-test":
        if "::" in check:
            pkg_part, fn = check.split("::", 1)
            pkg_norm = pkg_part.lstrip("./")
            matched_go: list[ET.Element] = []
            for node in cases:
                name = node.get("name") or ""
                cn = (node.get("classname") or "").lstrip("./")
                if not (name == fn or name.startswith(fn + "/")):
                    continue
                if pkg_norm and cn and not (cn == pkg_norm or cn.endswith("/" + pkg_norm)):
                    continue
                matched_go.append(node)
            return matched_go
        pkg_norm = check.lstrip("./")
        return [
            node
            for node in cases
            if not pkg_norm or (node.get("classname") or "").endswith(pkg_norm)
        ]

    if runner == "vitest":
        if "::" in check:
            file_part, title = check.split("::", 1)
            matched_v: list[ET.Element] = []
            for node in cases:
                name = node.get("name") or ""
                cn = node.get("classname") or ""
                if file_part and cn != file_part and not cn.endswith("/" + file_part):
                    continue
                if name == title or name.endswith(" > " + title):
                    matched_v.append(node)
            return matched_v
        return [
            node for node in cases if (node.get("classname") or "").endswith(check)
        ]

    # Default: pytest JUnit matching
    if "::" in check:
        file_part, *node_parts = check.split("::")
        fn_name: str | None = node_parts[-1]
        class_parts = node_parts[:-1]
    else:
        file_part = check
        fn_name = None
        class_parts = []
    mod_parts = [p for p in Path(file_part).with_suffix("").parts if p not in (".", "")]
    matched: list[ET.Element] = []
    for node in cases:
        cn_parts = [p for p in (node.get("classname") or "").split(".") if p]
        name = node.get("name") or ""
        if fn_name is not None:
            if not (name == fn_name or name.startswith(fn_name + "[")):
                continue
            if class_parts:
                if (
                    len(cn_parts) <= len(class_parts)
                    or cn_parts[-len(class_parts) :] != class_parts
                ):
                    continue
                cn_mod = cn_parts[: -len(class_parts)]
            else:
                cn_mod = cn_parts
            if _module_parts_match(cn_mod, mod_parts):
                matched.append(node)
        else:
            if not mod_parts:
                matched.append(node)
                continue
            stem = mod_parts[-1]
            if any(
                part == stem and _module_parts_match(cn_parts[: idx + 1], mod_parts)
                for idx, part in enumerate(cn_parts)
            ):
                matched.append(node)
    return matched


def analyze_junit_checks(
    report_path: Path,
    checks: list[str],
    *,
    runner: str = "pytest",
    identities: dict[str, str] | None = None,
) -> dict[str, str]:
    """Classify each requested check selector from a JUnit XML report."""
    if not report_path.exists():
        return {}
    try:
        cases = ET.parse(report_path).findall(".//testcase")
    except ET.ParseError:
        return {}
    outcomes: dict[str, str] = {}
    for chk in checks:
        matched = match_junit_cases(chk, cases, runner=runner)
        if identities is not None and matched:
            identities[chk] = sha256_json(sorted(
                (c.get("classname", ""), c.get("name", ""), c.find("skipped") is not None)
                for c in matched
            ))
        if not matched:
            outcomes[chk] = "missing"
        elif any(c.find("error") is not None for c in matched):
            outcomes[chk] = "error"
        elif any(c.find("failure") is not None for c in matched):
            outcomes[chk] = "fail"
        elif all(c.find("skipped") is not None for c in matched):
            outcomes[chk] = "skip"
        else:
            outcomes[chk] = "pass"
    return outcomes


def _track_digests(identities: dict[str, str], f2p: list[str], p2p: list[str]) -> dict[str, str]:
    return {
        name: sha256_json({key: identities[key] for key in checks})
        for name, checks in (("f2p", f2p), ("p2p", p2p))
        if checks and all(key in identities for key in checks)
    }


def _summarize_track_counts(
    outcomes: dict[str, str],
    f2p_checks: list[str],
    p2p_checks: list[str],
) -> tuple[int, int, int, int]:
    f2p_pass = sum(1 for c in f2p_checks if outcomes.get(c) == "pass")
    f2p_fail = sum(1 for c in f2p_checks if outcomes.get(c) in {"fail", "error"})
    p2p_pass = sum(1 for c in p2p_checks if outcomes.get(c) == "pass")
    p2p_fail = sum(1 for c in p2p_checks if outcomes.get(c) in {"fail", "error"})
    return f2p_pass, f2p_fail, p2p_pass, p2p_fail


_IMPORT_NAME_ERR_RE = re.compile(
    r"ImportError:\s+cannot import name\s+'([^']+)'\s+from\s+'([^']+)'"
)
_MOD_NOT_FOUND_RE = re.compile(
    r"ModuleNotFoundError:\s+No module named\s+'([^']+)'"
)


def _repo_owned_packages(meta: dict[str, Any]) -> set[str]:
    repo = str(meta.get("repo") or "").strip().lower()
    pkgs: set[str] = set()
    for sp in meta.get("source_paths") or ():
        parts = [p for p in Path(str(sp)).parts if p not in (".", "src", "python", "libs")]
        if parts:
            pkgs.add(parts[0])
    if "/" in repo:
        pkgs.add(repo.split("/", 1)[1].replace("-", "_"))
    if repo == "pydantic/pydantic-ai":
        pkgs.update({"pydantic_ai", "pydantic_ai_slim", "pydantic_ai_harness", "pydantic_graph", "pydantic_evals"})
    elif repo == "openai/openai-agents-python":
        pkgs.add("agents")
    elif repo == "sgl-project/sglang":
        pkgs.update({"sglang", "sgl_kernel"})
    return pkgs


def is_missing_repo_symbol_error(output_text: str, meta: dict[str, Any]) -> str | None:
    """Return error summary if pytest collection failed due to a missing repo-owned symbol/module."""
    owned = _repo_owned_packages(meta)
    for match in _IMPORT_NAME_ERR_RE.finditer(output_text or ""):
        sym, mod = match.group(1), match.group(2)
        if mod.split(".", 1)[0] in owned:
            return f"cannot import name '{sym}' from '{mod}'"
    for match in _MOD_NOT_FOUND_RE.finditer(output_text or ""):
        mod = match.group(1)
        if mod.split(".", 1)[0] in owned:
            return f"No module named '{mod}'"
    return None


def evaluate_junit_report(
    report_path: Path,
    pytest_returncode: int,
    meta: dict[str, Any],
    *,
    requested_checks: list[str] | None = None,
) -> tuple[int, str]:
    """Validate JUnit XML integrity: reject empty, errored, or silently skipped suites."""
    if pytest_returncode not in (0, 1) or not report_path.exists():
        return 2, "NOT_EVALUATED: test runner did not complete"
    try:
        cases = ET.parse(report_path).findall(".//testcase")
    except ET.ParseError:
        return 2, "NOT_EVALUATED: malformed JUnit XML report"
    errored = [c for c in cases if c.find("error") is not None]
    executed = [
        c for c in cases if c.find("error") is None and c.find("skipped") is None
    ]
    if errored:
        message = errored[0].find("error").get("message", "").splitlines()
        reason = message[0][:240] if message else "no message"
        return 2, f"NOT_EVALUATED: {len(errored)} JUnit errors, first: {reason}"
    if not executed:
        return 2, "NOT_EVALUATED: empty or all-skipped checks"
    checks_to_verify = (
        requested_checks if requested_checks is not None else list(meta.get("checks", ()))
    )
    runner = str(meta.get("runner") or "pytest")
    failures = {case for case in executed if case.find("failure") is not None}
    if bool(failures) != bool(pytest_returncode):
        return 2, "NOT_EVALUATED: runner exit code disagrees with JUnit failures"
    for check in checks_to_verify:
        matched = match_junit_cases(check, cases, runner=runner)
        if not matched:
            return 2, f"NOT_EVALUATED: missing requested check: {check}"
        skipped = sum(c.find("skipped") is not None for c in matched)
        if skipped and (skipped == len(matched) or not meta.get("allow_partial_skips")):
            return 2, f"NOT_EVALUATED: skipped requested check: {check}"
        failures.difference_update(matched)
    if checks_to_verify and failures:
        return 2, "NOT_EVALUATED: failure outside requested checks"
    return pytest_returncode, ("PASS" if pytest_returncode == 0 else "FAIL")


def _extract_target_failures(log_text: str) -> list[str]:
    return [
        line[:600]
        for line in log_text.splitlines()
        if line.startswith(("FAILED ", "SUBFAILED", "FAIL:", "INVALID_PATCH", "--- FAIL:"))
    ][:25]


def _grading_identity() -> str:
    return sha256_json({
        name: sha256_file(Path(__file__).with_name(name))
        for name in ("verifier.py", "scorer.py", "coding_controls.py", "runners.py")
    })[:16]


class LocalPytestVerifier:
    """Isolated temp-dir multi-runner grader with multi-glob filtering and JUnit integrity checks."""

    def __init__(
        self,
        *,
        python_by_repo: dict[str, str] | None = None,
        executable_by_repo: dict[str, str] | None = None,
        default_python: str | None = None,
    ) -> None:
        self.python_by_repo = {
            k.lower(): v for k, v in (python_by_repo or {}).items()
        }
        self.executable_by_repo = {
            k.lower(): v for k, v in (executable_by_repo or {}).items()
        }
        self.default_python = default_python or sys.executable

    @property
    def identity(self) -> str:
        executables = sha256_json([self.default_python, self.python_by_repo, self.executable_by_repo])
        return f"local-runner-v3:{_grading_identity()}:{executables[:16]}"

    def _executable_for(self, repo: str, runner_name: str) -> str | None:
        norm = repo.lower()
        if norm in self.executable_by_repo:
            return self.executable_by_repo[norm]
        if runner_name == "pytest":
            return self.python_by_repo.get(norm, self.default_python)
        return None

    def grade(
        self,
        task_dir: Path,
        candidate_patch: Path | None,
        log_path: Path,
        *,
        scope: str = "all",
    ) -> GradeResult:
        meta = json.loads((task_dir / "source.json").read_text(encoding="utf-8"))
        repo_name = str(meta.get("repo", ""))
        runner_name = str(meta.get("runner") or "pytest")
        adapter = get_runner(runner_name)
        exe = self._executable_for(repo_name, runner_name)
        active_checks, f2p_checks, p2p_checks = resolve_scoped_checks(meta, scope=scope)
        timeout = int(meta.get("timeout_sec", 180))
        if scope == "p2p":
            timeout = max(timeout, int(meta.get("p2p_timeout_sec", 300)))

        started = time.monotonic()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logs: list[str] = []
        rc = 2
        summary = "NOT_EVALUATED"
        outcomes: dict[str, str] = {}

        if not active_checks:
            logs.append(f"NOT_EVALUATED: no checks in scope={scope}")
            return self._finalize(
                log_path, logs, 2, logs[0], started, scope=scope, outcomes={}, f2p=f2p_checks, p2p=p2p_checks
            )

        with tempfile.TemporaryDirectory(prefix="stoiceval-grade-") as scratch:
            scratch_path = Path(scratch)
            work = scratch_path / "repo"
            unpack_blind_workspace(task_dir, work)

            if candidate_patch is not None and candidate_patch.stat().st_size > 0:
                applied = _apply_candidate_patch(meta, candidate_patch, work)
                if applied.returncode != 0:
                    logs.append(applied.stdout + applied.stderr)
                    logs.append("INVALID_PATCH")
                    return self._finalize(
                        log_path,
                        logs,
                        1,
                        "INVALID_PATCH",
                        started,
                        scope=scope,
                        outcomes=outcomes,
                        f2p=f2p_checks,
                        p2p=p2p_checks,
                    )

            applied_tests = subprocess.run(
                ["git", "apply", str((task_dir / "tests.patch").resolve())],
                cwd=work,
                capture_output=True,
                text=True,
                check=False,
            )
            if applied_tests.returncode != 0:
                logs.append(applied_tests.stdout + applied_tests.stderr)
                if candidate_patch is not None:
                    logs.append("FAIL: candidate patch conflicts with tests.patch")
                    rc, summary = 1, "FAIL: candidate patch conflicts with tests.patch"
                else:
                    logs.append("NOT_EVALUATED: tests.patch failed to apply on baseline")
                    rc, summary = 2, "NOT_EVALUATED: tests.patch failed to apply on baseline"
                return self._finalize(
                    log_path,
                    logs,
                    rc,
                    summary,
                    started,
                    scope=scope,
                    outcomes=outcomes,
                    f2p=f2p_checks,
                    p2p=p2p_checks,
                )

            env = adapter.build_env(work, meta, dict(os.environ))

            # Optional build step for compiled / hybrid repositories (Rust/C++/TS extensions)
            build_cmd = [str(part) for part in (meta.get("build_cmd") or ())]
            if build_cmd:
                build_out = scratch_path / "build.out"
                try:
                    with build_out.open("w", encoding="utf-8") as bf:
                        bproc = run_pgroup(
                            build_cmd,
                            cwd=work,
                            env=env,
                            timeout=timeout,
                            stdout=bf,
                            stderr=subprocess.STDOUT,
                        )
                    logs.append(build_out.read_text(encoding="utf-8", errors="replace"))
                    if bproc.returncode != 0:
                        msg = (
                            "FAIL: build_cmd failed on candidate patch"
                            if candidate_patch is not None
                            else "NOT_EVALUATED: build_cmd failed on baseline"
                        )
                        logs.append(msg)
                        return self._finalize(
                            log_path,
                            logs,
                            1 if candidate_patch is not None else 2,
                            msg,
                            started,
                            scope=scope,
                            outcomes=outcomes,
                            f2p=f2p_checks,
                            p2p=p2p_checks,
                        )
                except subprocess.TimeoutExpired:
                    if build_out.exists():
                        logs.append(build_out.read_text(encoding="utf-8", errors="replace"))
                    logs.append("NOT_EVALUATED: build_cmd timeout")
                    return self._finalize(
                        log_path,
                        logs,
                        2,
                        "NOT_EVALUATED: build_cmd timeout",
                        started,
                        scope=scope,
                        outcomes=outcomes,
                        f2p=f2p_checks,
                        p2p=p2p_checks,
                    )

            if runner_name == "pytest" and scope != "p2p":
                py = exe or self.default_python
                export_checks: list[tuple[str, str]] = []
                if "required_export" in meta:
                    mod_name, sym_name = meta["required_export"]
                    export_checks.append((mod_name, sym_name))
                for pair in meta.get("required_exports") or ():
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        t_pair = (str(pair[0]), str(pair[1]))
                        if t_pair not in export_checks:
                            export_checks.append(t_pair)
                for mod_name, sym_name in export_checks:
                    probe_rc, probe_msg = self._probe_export(
                        py, mod_name, sym_name, work, env, timeout
                    )
                    if probe_rc != 0:
                        logs.append(probe_msg)
                        return self._finalize(
                            log_path,
                            logs,
                            probe_rc,
                            probe_msg,
                            started,
                            scope=scope,
                            outcomes=outcomes,
                            f2p=f2p_checks,
                            p2p=p2p_checks,
                        )

                for mod_name in meta.get("required_modules") or ():
                    probe_rc, probe_msg = self._probe_module(py, mod_name, work, env, timeout)
                    if probe_rc != 0:
                        logs.append(probe_msg)
                        return self._finalize(
                            log_path,
                            logs,
                            probe_rc,
                            probe_msg,
                            started,
                            scope=scope,
                            outcomes=outcomes,
                            f2p=f2p_checks,
                            p2p=p2p_checks,
                        )

            report = scratch_path / "result.xml"
            runner_out = scratch_path / "runner.out"
            identities: dict[str, str] = {}
            cmd = adapter.build_command(
                active_checks,
                report_path=report,
                extra_args=list(meta.get("pytest_args", [])),
                executable=exe,
                scratch_dir=scratch_path,
            )
            try:
                with runner_out.open("w", encoding="utf-8") as out_f:
                    proc = run_pgroup(
                        cmd,
                        cwd=work,
                        env=env,
                        timeout=timeout,
                        stdout=out_f,
                        stderr=subprocess.STDOUT,
                    )
                runner_text = runner_out.read_text(encoding="utf-8", errors="replace")
                logs.append(runner_text)
                outcomes = analyze_junit_checks(
                    report, active_checks, runner=runner_name, identities=identities
                )
                rc, summary = evaluate_junit_report(
                    report,
                    int(proc.returncode or 0),
                    meta,
                    requested_checks=active_checks,
                )
                if runner_name == "pytest" and int(proc.returncode or 0) == 2 and rc == 2:
                    missing_repo_sym = is_missing_repo_symbol_error(runner_text, meta)
                    if missing_repo_sym:
                        rc = 1
                        summary = (
                            f"FAIL: missing repo symbol or module during test collection ({missing_repo_sym})"
                        )
                logs.append(summary)
            except subprocess.TimeoutExpired:
                if runner_out.exists():
                    logs.append(runner_out.read_text(encoding="utf-8", errors="replace"))
                summary = "NOT_EVALUATED: verifier timeout"
                logs.append(summary)
                rc = 2

        return self._finalize(
            log_path,
            logs,
            rc,
            summary,
            started,
            scope=scope,
            outcomes=outcomes,
            f2p=f2p_checks,
            p2p=p2p_checks,
            identities=identities,
        )

    def _probe_export(
        self,
        py: str,
        module: str,
        symbol: str,
        work: Path,
        env: dict[str, str],
        timeout: int,
    ) -> tuple[int, str]:
        try:
            proc = run_pgroup(
                [
                    py,
                    "-c",
                    "import importlib, sys; m = importlib.import_module(sys.argv[1]); "
                    "sys.exit(0 if hasattr(m, sys.argv[2]) else 3)",
                    module,
                    symbol,
                ],
                cwd=work,
                env=env,
                timeout=timeout,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        except subprocess.TimeoutExpired:
            return 2, "NOT_EVALUATED: package import timed out"
        if proc.returncode == 3:
            return 1, f"FAIL: missing public API {module}.{symbol}"
        if proc.returncode != 0:
            return 2, "NOT_EVALUATED: public API probe could not import package"
        return 0, ""

    def _probe_module(
        self,
        py: str,
        module: str,
        work: Path,
        env: dict[str, str],
        timeout: int,
    ) -> tuple[int, str]:
        code = (
            "import importlib.util, sys\n"
            "try:\n"
            "    spec = importlib.util.find_spec(sys.argv[1])\n"
            "except ModuleNotFoundError:\n"
            "    spec = None\n"
            "sys.exit(0 if spec is not None else 3)"
        )
        try:
            proc = run_pgroup(
                [py, "-c", code, module],
                cwd=work,
                env=env,
                timeout=timeout,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        except subprocess.TimeoutExpired:
            return 2, "NOT_EVALUATED: module probe timed out"
        if proc.returncode == 3:
            return 1, f"FAIL: missing required module {module}"
        if proc.returncode != 0:
            return 2, f"NOT_EVALUATED: module probe failed for {module}"
        return 0, ""

    def _finalize(
        self,
        log_path: Path,
        logs: list[str],
        rc: int,
        summary: str,
        started: float,
        *,
        scope: str,
        outcomes: dict[str, str],
        f2p: list[str],
        p2p: list[str],
        identities: dict[str, str] | None = None,
    ) -> GradeResult:
        text = "\n".join(part for part in logs if part).rstrip() + "\n"
        log_path.write_text(text, encoding="utf-8")
        verdict = "pass" if rc == 0 else ("fail" if rc == 1 else "infra_error")
        f2p_p, f2p_f, p2p_p, p2p_f = _summarize_track_counts(outcomes, f2p, p2p)
        return GradeResult(
            verdict=verdict,
            summary=summary,
            exit_code=rc,
            seconds=round(time.monotonic() - started, 2),
            log_path=str(log_path),
            log_sha256=sha256_file(log_path),
            target_failures=_extract_target_failures(text),
            scope=scope,
            check_outcomes=outcomes,
            f2p_passed=f2p_p,
            f2p_failed=f2p_f,
            p2p_passed=p2p_p,
            p2p_failed=p2p_f,
            case_digests=_track_digests(identities or {}, f2p, p2p),
        )


class DockerPytestVerifier:
    """Network-disabled (`--network=none`) multi-runner Docker container verifier."""

    def __init__(
        self,
        *,
        image_by_repo: dict[str, str],
        default_image: str = "python:3.12-slim",
        limits: OfflineLimits = OfflineLimits(),
    ) -> None:
        self.limits = limits
        self._images: dict[str, str] = {}
        self.image_by_repo = {k.lower(): v for k, v in image_by_repo.items()}
        self.default_image = default_image

    @property
    def identity(self) -> str:
        runtime = sha256_file(Path(__file__).with_name("offline.py"))
        return f"docker-runner-v4:{_grading_identity()}:{runtime[:16]}:{self.limits}"

    def image_for(self, repo: str) -> str:
        ref = self.image_by_repo.get(repo.lower(), self.default_image)
        if ref not in self._images:
            self._images[ref] = pin_image(ref)
        return self._images[ref]

    def identity_for(self, repo: str) -> str:
        return f"{self.identity}:{self.image_for(repo)}"

    def grade(
        self,
        task_dir: Path,
        candidate_patch: Path | None,
        log_path: Path,
        *,
        scope: str = "all",
    ) -> GradeResult:
        meta = json.loads((task_dir / "source.json").read_text(encoding="utf-8"))
        image = self.image_for(str(meta.get("repo", "")))
        runner_name = str(meta.get("runner") or "pytest")
        adapter = get_runner(runner_name)
        active_checks, f2p_checks, p2p_checks = resolve_scoped_checks(meta, scope=scope)
        timeout = int(meta.get("timeout_sec", 180))
        if scope == "p2p":
            timeout = max(timeout, int(meta.get("p2p_timeout_sec", 300)))

        started = time.monotonic()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        outcomes: dict[str, str] = {}

        if not active_checks:
            summary = f"NOT_EVALUATED: no checks in scope={scope}"
            log_path.write_text(summary + "\n", encoding="utf-8")
            return GradeResult(
                verdict="infra_error",
                summary=summary,
                exit_code=2,
                seconds=round(time.monotonic() - started, 2),
                log_path=str(log_path),
                log_sha256=sha256_file(log_path),
                target_failures=[],
                scope=scope,
            )

        with tempfile.TemporaryDirectory(prefix="stoiceval-docker-") as scratch:
            scratch_path = Path(scratch)
            work = scratch_path / "repo"
            unpack_blind_workspace(task_dir, work)
            if candidate_patch is not None and candidate_patch.stat().st_size > 0:
                applied = _apply_candidate_patch(meta, candidate_patch, work)
                if applied.returncode != 0:
                    log_path.write_text(
                        applied.stdout + applied.stderr + "\nINVALID_PATCH\n",
                        encoding="utf-8",
                    )
                    return GradeResult(
                        verdict="fail",
                        summary="INVALID_PATCH",
                        exit_code=1,
                        seconds=round(time.monotonic() - started, 2),
                        log_path=str(log_path),
                        log_sha256=sha256_file(log_path),
                        target_failures=["INVALID_PATCH"],
                        scope=scope,
                    )
            applied_tests = subprocess.run(
                ["git", "apply", str((task_dir / "tests.patch").resolve())],
                cwd=work,
                capture_output=True,
                text=True,
                check=False,
            )
            if applied_tests.returncode != 0:
                summary = (
                    "FAIL: candidate patch conflicts with tests.patch"
                    if candidate_patch is not None
                    else "NOT_EVALUATED: tests.patch failed to apply"
                )
                log_path.write_text(
                    applied_tests.stdout + applied_tests.stderr + "\n" + summary + "\n",
                    encoding="utf-8",
                )
                rc = 1 if candidate_patch is not None else 2
                return GradeResult(
                    verdict="fail" if rc == 1 else "infra_error",
                    summary=summary,
                    exit_code=rc,
                    seconds=round(time.monotonic() - started, 2),
                    log_path=str(log_path),
                    log_sha256=sha256_file(log_path),
                    target_failures=_extract_target_failures(summary),
                    scope=scope,
                )

            runner_cmd, runner_env = adapter.build_docker_command(
                active_checks,
                report_container_path="/out/result.xml",
                extra_args=list(meta.get("pytest_args", [])),
                meta=meta,
            )
            build_cmd = [str(part) for part in (meta.get("build_cmd") or ())]
            if build_cmd:
                combined = (
                    " ".join(shlex.quote(p) for p in build_cmd)
                    + " && "
                    + " ".join(shlex.quote(p) for p in runner_cmd)
                )
                container_cmd = ["bash", "-lc", combined]
            else:
                container_cmd = runner_cmd

            out_file = scratch_path / "docker.log"
            reports = scratch_path / "reports"
            identities: dict[str, str] = {}
            try:
                with out_file.open("w", encoding="utf-8") as handle:
                    returncode = run_offline(
                        image, container_cmd, work=work, output=reports, env=runner_env,
                        timeout=timeout, log=handle, limits=self.limits,
                    )
                raw_log = out_file.read_text(encoding="utf-8", errors="replace")
                report_xml = reports / "result.xml"
                outcomes = analyze_junit_checks(
                    report_xml, active_checks, runner=runner_name, identities=identities
                )
                rc, summary = evaluate_junit_report(
                    report_xml,
                    returncode,
                    meta,
                    requested_checks=active_checks,
                )
            except subprocess.TimeoutExpired:
                raw_log = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
                rc, summary = 2, "NOT_EVALUATED: docker verifier timeout"

        text = raw_log.rstrip() + "\n" + summary + "\n"
        log_path.write_text(text, encoding="utf-8")
        verdict = "pass" if rc == 0 else ("fail" if rc == 1 else "infra_error")
        f2p_p, f2p_f, p2p_p, p2p_f = _summarize_track_counts(outcomes, f2p_checks, p2p_checks)
        return GradeResult(
            verdict=verdict,
            summary=summary,
            exit_code=rc,
            seconds=round(time.monotonic() - started, 2),
            log_path=str(log_path),
            log_sha256=sha256_file(log_path),
            target_failures=_extract_target_failures(text),
            scope=scope,
            check_outcomes=outcomes,
            f2p_passed=f2p_p,
            f2p_failed=f2p_f,
            p2p_passed=p2p_p,
            p2p_failed=p2p_f,
            case_digests=_track_digests(identities, f2p_checks, p2p_checks),
        )


# Explicit multi-language aliases alongside backward-compatible names
LocalRunnerVerifier = LocalPytestVerifier
DockerRunnerVerifier = DockerPytestVerifier
