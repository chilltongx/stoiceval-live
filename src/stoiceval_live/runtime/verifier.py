"""Offline pytest verifiers (local isolated workspace and network-disabled Docker)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Protocol
import xml.etree.ElementTree as ET

from stoiceval_live.package.packager import unpack_blind_workspace
from stoiceval_live.utils import run_pgroup, sha256_file


@dataclass
class GradeResult:
    verdict: str  # "pass" | "fail" | "infra_error"
    summary: str
    exit_code: int
    seconds: float
    log_path: str
    log_sha256: str
    target_failures: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "summary": self.summary,
            "exit_code": self.exit_code,
            "seconds": self.seconds,
            "log_path": self.log_path,
            "log_sha256": self.log_sha256,
            "target_failures": list(self.target_failures),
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
    ) -> GradeResult: ...


def _module_parts_match(cn_mod: list[str], mod_parts: list[str]) -> bool:
    if not cn_mod or not mod_parts or cn_mod[-1] != mod_parts[-1]:
        return False
    if len(cn_mod) <= len(mod_parts):
        return mod_parts[-len(cn_mod) :] == cn_mod
    return cn_mod[-len(mod_parts) :] == mod_parts


def match_junit_cases(check: str, cases: list[ET.Element]) -> list[ET.Element]:
    """Return JUnit testcase elements matching a pytest selector."""
    if "::" in check:
        file_part, *node_parts = check.split("::")
        fn: str | None = node_parts[-1]
        class_parts = node_parts[:-1]
    else:
        file_part = check
        fn = None
        class_parts = []
    mod_parts = [p for p in Path(file_part).with_suffix("").parts if p not in (".", "")]
    matched: list[ET.Element] = []
    for node in cases:
        cn_parts = [p for p in (node.get("classname") or "").split(".") if p]
        name = node.get("name") or ""
        if fn is not None:
            if not (name == fn or name.startswith(fn + "[")):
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


def evaluate_junit_report(
    report_path: Path,
    pytest_returncode: int,
    meta: dict[str, Any],
) -> tuple[int, str]:
    """Validate JUnit XML integrity: reject empty, errored, or silently skipped suites."""
    if pytest_returncode not in (0, 1) or not report_path.exists():
        return 2, "NOT_EVALUATED: pytest did not complete"
    cases = ET.parse(report_path).findall(".//testcase")
    errored = [c for c in cases if c.find("error") is not None]
    executed = [
        c for c in cases if c.find("error") is None and c.find("skipped") is None
    ]
    if not executed or errored:
        return 2, "NOT_EVALUATED: empty, errored, or all-skipped checks"
    if pytest_returncode == 0 and not meta.get("allow_partial_skips"):
        skipped_checks = []
        for check in meta.get("checks", ()):
            matched = match_junit_cases(check, cases)
            if matched and all(c.find("skipped") is not None for c in matched):
                skipped_checks.append(check)
        if skipped_checks:
            return (
                2,
                "NOT_EVALUATED: skipped requested checks: " + ", ".join(skipped_checks),
            )
    return pytest_returncode, ("PASS" if pytest_returncode == 0 else "FAIL")


def _extract_target_failures(log_text: str) -> list[str]:
    return [
        line[:600]
        for line in log_text.splitlines()
        if line.startswith(("FAILED ", "SUBFAILED", "FAIL:", "INVALID_PATCH"))
    ][:25]


class LocalPytestVerifier:
    """Isolated temp-dir pytest grader with source-glob filtering and JUnit integrity checks."""

    def __init__(
        self,
        *,
        python_by_repo: dict[str, str] | None = None,
        default_python: str | None = None,
    ) -> None:
        self.python_by_repo = {
            k.lower(): v for k, v in (python_by_repo or {}).items()
        }
        self.default_python = default_python or sys.executable

    @property
    def identity(self) -> str:
        return f"local-pytest-v1:{sha256_file(Path(__file__))[:16]}"

    def _python_for(self, repo: str) -> str:
        return self.python_by_repo.get(repo.lower(), self.default_python)

    def grade(
        self,
        task_dir: Path,
        candidate_patch: Path | None,
        log_path: Path,
    ) -> GradeResult:
        meta = json.loads((task_dir / "source.json").read_text(encoding="utf-8"))
        py = self._python_for(str(meta.get("repo", "")))
        timeout = int(meta.get("timeout_sec", 180))
        started = time.monotonic()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logs: list[str] = []
        rc = 2
        summary = "NOT_EVALUATED"

        with tempfile.TemporaryDirectory(prefix="stoiceval-grade-") as scratch:
            work = Path(scratch) / "repo"
            unpack_blind_workspace(task_dir, work)

            if candidate_patch is not None and candidate_patch.stat().st_size > 0:
                source_glob = str(meta.get("source_glob", "**"))
                apply_cmd = [
                    "git",
                    "apply",
                    f"--include={source_glob}",
                    str(candidate_patch.resolve()),
                ]
                applied = subprocess.run(
                    apply_cmd, cwd=work, capture_output=True, text=True
                )
                if applied.returncode != 0:
                    logs.append(applied.stdout + applied.stderr)
                    logs.append("INVALID_PATCH")
                    rc, summary = 1, "INVALID_PATCH"
                    return self._finalize(log_path, logs, rc, summary, started)

            applied_tests = subprocess.run(
                ["git", "apply", str((task_dir / "tests.patch").resolve())],
                cwd=work,
                capture_output=True,
                text=True,
            )
            if applied_tests.returncode != 0:
                logs.append(applied_tests.stdout + applied_tests.stderr)
                if candidate_patch is not None:
                    logs.append("FAIL: candidate patch conflicts with tests.patch")
                    rc, summary = 1, "FAIL: candidate patch conflicts with tests.patch"
                else:
                    logs.append("NOT_EVALUATED: tests.patch failed to apply on baseline")
                    rc, summary = 2, "NOT_EVALUATED: tests.patch failed to apply on baseline"
                return self._finalize(log_path, logs, rc, summary, started)

            roots = meta.get("python_roots") or [meta.get("python_root", ".")]
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join(str(work / r) for r in roots),
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                "PYTEST_ADDOPTS": "",
            }

            if "required_export" in meta:
                mod_name, sym_name = meta["required_export"]
                probe_rc, probe_msg = self._probe_export(py, mod_name, sym_name, work, env, timeout)
                if probe_rc != 0:
                    logs.append(probe_msg)
                    return self._finalize(log_path, logs, probe_rc, probe_msg, started)

            for mod_name in meta.get("required_modules") or ():
                probe_rc, probe_msg = self._probe_module(py, mod_name, work, env, timeout)
                if probe_rc != 0:
                    logs.append(probe_msg)
                    return self._finalize(log_path, logs, probe_rc, probe_msg, started)

            report = Path(scratch) / "result.xml"
            pytest_out = Path(scratch) / "pytest.out"
            cmd = [
                py,
                "-m",
                "pytest",
                "-q",
                "--junitxml",
                str(report),
                *meta.get("pytest_args", []),
                *meta["checks"],
            ]
            try:
                with pytest_out.open("w", encoding="utf-8") as out_f:
                    proc = run_pgroup(
                        cmd,
                        cwd=work,
                        env=env,
                        timeout=timeout,
                        stdout=out_f,
                        stderr=subprocess.STDOUT,
                    )
                logs.append(pytest_out.read_text(encoding="utf-8", errors="replace"))
                rc, summary = evaluate_junit_report(report, int(proc.returncode or 0), meta)
                logs.append(summary)
            except subprocess.TimeoutExpired:
                if pytest_out.exists():
                    logs.append(pytest_out.read_text(encoding="utf-8", errors="replace"))
                summary = "NOT_EVALUATED: verifier timeout"
                logs.append(summary)
                rc = 2

        return self._finalize(log_path, logs, rc, summary, started)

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
    ) -> GradeResult:
        text = "\n".join(part for part in logs if part).rstrip() + "\n"
        log_path.write_text(text, encoding="utf-8")
        verdict = "pass" if rc == 0 else ("fail" if rc == 1 else "infra_error")
        return GradeResult(
            verdict=verdict,
            summary=summary,
            exit_code=rc,
            seconds=round(time.monotonic() - started, 2),
            log_path=str(log_path),
            log_sha256=sha256_file(log_path),
            target_failures=_extract_target_failures(text),
        )


class DockerPytestVerifier:
    """Network-disabled (`--network=none`) Docker container verifier."""

    def __init__(
        self,
        *,
        image_by_repo: dict[str, str],
        default_image: str = "python:3.12-slim",
    ) -> None:
        self.image_by_repo = {k.lower(): v for k, v in image_by_repo.items()}
        self.default_image = default_image

    @property
    def identity(self) -> str:
        return f"docker-pytest-v1:{sha256_file(Path(__file__))[:16]}"

    def grade(
        self,
        task_dir: Path,
        candidate_patch: Path | None,
        log_path: Path,
    ) -> GradeResult:
        meta = json.loads((task_dir / "source.json").read_text(encoding="utf-8"))
        image = self.image_by_repo.get(str(meta.get("repo", "")).lower(), self.default_image)
        timeout = int(meta.get("timeout_sec", 180))
        started = time.monotonic()
        log_path.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="stoiceval-docker-") as scratch:
            scratch_path = Path(scratch)
            work = scratch_path / "repo"
            unpack_blind_workspace(task_dir, work)
            if candidate_patch is not None and candidate_patch.stat().st_size > 0:
                source_glob = str(meta.get("source_glob", "**"))
                applied = subprocess.run(
                    ["git", "apply", f"--include={source_glob}", str(candidate_patch.resolve())],
                    cwd=work,
                    capture_output=True,
                    text=True,
                )
                if applied.returncode != 0:
                    log_path.write_text(applied.stdout + applied.stderr + "\nINVALID_PATCH\n", encoding="utf-8")
                    return GradeResult(
                        verdict="fail",
                        summary="INVALID_PATCH",
                        exit_code=1,
                        seconds=round(time.monotonic() - started, 2),
                        log_path=str(log_path),
                        log_sha256=sha256_file(log_path),
                        target_failures=["INVALID_PATCH"],
                    )
            applied_tests = subprocess.run(
                ["git", "apply", str((task_dir / "tests.patch").resolve())],
                cwd=work,
                capture_output=True,
                text=True,
            )
            if applied_tests.returncode != 0:
                summary = (
                    "FAIL: candidate patch conflicts with tests.patch"
                    if candidate_patch is not None
                    else "NOT_EVALUATED: tests.patch failed to apply"
                )
                log_path.write_text(applied_tests.stdout + applied_tests.stderr + "\n" + summary + "\n", encoding="utf-8")
                rc = 1 if candidate_patch is not None else 2
                return GradeResult(
                    verdict="fail" if rc == 1 else "infra_error",
                    summary=summary,
                    exit_code=rc,
                    seconds=round(time.monotonic() - started, 2),
                    log_path=str(log_path),
                    log_sha256=sha256_file(log_path),
                    target_failures=_extract_target_failures(summary),
                )

            roots = meta.get("python_roots") or [meta.get("python_root", ".")]
            pypath = ":".join(f"/work/{r}" for r in roots)
            cmd = [
                "docker",
                "run",
                "--rm",
                "--network=none",
                "-v",
                f"{work}:/work",
                "-v",
                f"{scratch_path}:/out",
                "-w",
                "/work",
                "-e",
                f"PYTHONPATH={pypath}",
                "-e",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
                "-e",
                "PYTEST_ADDOPTS=",
                image,
                "python",
                "-m",
                "pytest",
                "-q",
                "--junitxml",
                "/out/result.xml",
                *meta.get("pytest_args", []),
                *meta["checks"],
            ]
            out_file = scratch_path / "docker.log"
            try:
                with out_file.open("w", encoding="utf-8") as handle:
                    proc = run_pgroup(
                        cmd, timeout=timeout, stdout=handle, stderr=subprocess.STDOUT
                    )
                raw_log = out_file.read_text(encoding="utf-8", errors="replace")
                rc, summary = evaluate_junit_report(
                    scratch_path / "result.xml", int(proc.returncode or 0), meta
                )
            except subprocess.TimeoutExpired:
                raw_log = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
                rc, summary = 2, "NOT_EVALUATED: docker verifier timeout"

        text = raw_log.rstrip() + "\n" + summary + "\n"
        log_path.write_text(text, encoding="utf-8")
        verdict = "pass" if rc == 0 else ("fail" if rc == 1 else "infra_error")
        return GradeResult(
            verdict=verdict,
            summary=summary,
            exit_code=rc,
            seconds=round(time.monotonic() - started, 2),
            log_path=str(log_path),
            log_sha256=sha256_file(log_path),
            target_failures=_extract_target_failures(text),
        )
