"""Bounded, offline Docker execution for a single disposable coding task."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
from typing import IO
import uuid

from stoiceval_live.utils import run_pgroup


def pin_image(reference: str) -> str:
    image = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", reference],
        text=True,
        timeout=30,
    ).strip()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("Expected a locally available immutable Docker image")
    return image


@dataclass(frozen=True)
class OfflineLimits:
    cpus: int = 4
    memory: str = "8g"
    pids: int = 512


def run_offline(
    image: str,
    command: list[str],
    *,
    work: Path,
    output: Path,
    env: dict[str, str],
    timeout: int,
    log: IO,
    limits: OfflineLimits = OfflineLimits(),
) -> int:
    """Only fresh scratch directories are mounted. No parent trial directory is shared."""
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("A pinned image is required")
    if work.resolve().is_relative_to(output.resolve()) or output.resolve().is_relative_to(
        work.resolve()
    ):
        raise ValueError("Work and report directories must be disjoint")
    output.mkdir(mode=0o700, exist_ok=False)
    uid, gid = os.getuid(), os.getgid()
    if not uid:
        uid = gid = 1000
        subprocess.run(["chown", "-R", "1000:1000", str(work), str(output)], check=True)
    name = "stoic-coding-" + uuid.uuid4().hex[:16]
    args = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network=none",
        "--read-only",
        "--user",
        f"{uid}:{gid}",
        "--cpus",
        str(limits.cpus),
        "--memory",
        limits.memory,
        "--pids-limit",
        str(limits.pids),
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,nodev,mode=1777",
        "--ulimit",
        "stack=67108864:67108864",
        "-w",
        "/work",
        "-v",
        f"{work.resolve()}:/work:rw",
        "-v",
        f"{output.resolve()}:/out:rw",
    ]
    settings = {
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "PYTHONHASHSEED": "0",
        "XDG_CACHE_HOME": "/tmp/cache",
        "TZ": "UTC",
        **env,
    }
    for key, value in settings.items():
        args.extend(["-e", f"{key}={value}"])
    try:
        proc = run_pgroup(
            [*args, image, *command], timeout=timeout, stdout=log, stderr=subprocess.STDOUT
        )
    except BaseException:
        subprocess.run(["docker", "rm", "-f", name], timeout=60, capture_output=True)
        raise
    return proc.returncode
