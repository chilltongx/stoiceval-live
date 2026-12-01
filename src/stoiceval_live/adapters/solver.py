"""Pluggable coding-agent solver adapters for blind evaluation trials."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import shlex
import subprocess
import time
from typing import Any, Callable, Protocol

from stoiceval_live.utils import run_pgroup


@dataclass
class SolverAttempt:
    """Outcome of one isolated blind solving attempt."""

    solver_name: str
    patch_path: Path
    timed_out: bool = False
    seconds: float = 0.0
    exit_code: int = 0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SolverAdapter(Protocol):
    """Runs a candidate solver in a blind workspace containing only base repo + TASK.md."""

    name: str

    def solve(
        self,
        *,
        workspace: Path,
        attempt_dir: Path,
        timeout_sec: int = 900,
    ) -> SolverAttempt: ...


def _init_git_baseline(workspace: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-C", str(workspace), *args],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    if not (workspace / ".git").exists():
        git("init", "-q")
    git("add", "-A")
    git(
        "-c",
        "user.name=StoicEval",
        "-c",
        "user.email=stoiceval@local",
        "-c",
        "commit.gpgSign=false",
        "commit",
        "--allow-empty",
        "-qm",
        "baseline",
    )


def _capture_git_diff(workspace: Path, patch_path: Path) -> None:
    subprocess.run(
        ["git", "-C", str(workspace), "add", "-A"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    diff = subprocess.run(
        [
            "git",
            "-C",
            str(workspace),
            "diff",
            "--cached",
            "--binary",
            "HEAD",
            "--",
            ".",
            ":(exclude)TASK.md",
        ],
        check=True,
        capture_output=True,
    ).stdout
    patch_path.write_bytes(diff)


class CommandSolverAdapter:
    """Invoke any external coding-agent CLI (Codex, Claude Code, Aider, OpenHands, etc.).

    `command_template` supports placeholders:
      - `{workspace}`: unpacked blind repository directory
      - `{task_file}`: path to `{workspace}/TASK.md`
      - `{attempt_dir}`: directory for solver stdout/stderr logs
      - `{model}`: solver name / model identifier
    """

    def __init__(
        self,
        name: str,
        command_template: list[str] | str,
        *,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.command_template = (
            shlex.split(command_template)
            if isinstance(command_template, str)
            else list(command_template)
        )
        self.extra_env = dict(extra_env or {})

    def solve(
        self,
        *,
        workspace: Path,
        attempt_dir: Path,
        timeout_sec: int = 900,
    ) -> SolverAttempt:
        attempt_dir.mkdir(parents=True, exist_ok=True)
        _init_git_baseline(workspace)
        fmt = {
            "workspace": str(workspace),
            "task_file": str(workspace / "TASK.md"),
            "attempt_dir": str(attempt_dir),
            "model": self.name,
        }
        cmd = [part.format(**fmt) for part in self.command_template]
        env = {**os.environ, **self.extra_env}
        log_path = attempt_dir / "solver.log"
        started = time.monotonic()
        timed_out = False
        exit_code = 0
        error: str | None = None
        with log_path.open("w", encoding="utf-8") as log_file:
            try:
                proc = run_pgroup(
                    cmd,
                    cwd=workspace,
                    env=env,
                    timeout=timeout_sec,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                )
                exit_code = int(proc.returncode or 0)
            except subprocess.TimeoutExpired:
                timed_out = True
                exit_code = 124
            except OSError as exc:
                error = str(exc)
                exit_code = 1
        patch_path = attempt_dir / "candidate.patch"
        _capture_git_diff(workspace, patch_path)
        return SolverAttempt(
            solver_name=self.name,
            patch_path=patch_path,
            timed_out=timed_out,
            seconds=round(time.monotonic() - started, 2),
            exit_code=exit_code,
            error=error,
            metadata={"solver_log": str(log_path)},
        )


class FunctionSolverAdapter:
    """In-process solver callback (useful for testing, replay, or custom Python agents)."""

    def __init__(
        self,
        name: str,
        fn: Callable[[Path, Path], bytes | None],
    ) -> None:
        self.name = name
        self.fn = fn

    def solve(
        self,
        *,
        workspace: Path,
        attempt_dir: Path,
        timeout_sec: int = 900,
    ) -> SolverAttempt:
        attempt_dir.mkdir(parents=True, exist_ok=True)
        _init_git_baseline(workspace)
        started = time.monotonic()
        patch_path = attempt_dir / "candidate.patch"
        maybe_patch = self.fn(workspace, attempt_dir)
        if maybe_patch is not None:
            patch_path.write_bytes(maybe_patch)
        else:
            _capture_git_diff(workspace, patch_path)
        return SolverAttempt(
            solver_name=self.name,
            patch_path=patch_path,
            seconds=round(time.monotonic() - started, 2),
        )
