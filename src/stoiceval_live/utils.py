"""Shared filesystem, hashing, locking, and subprocess utilities."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

UTC = timezone.utc


def utc_now_iso() -> str:
    return (
        datetime.now(UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def format_iso(value: datetime) -> str:
    return (
        value.astimezone(UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def parse_instant(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("timestamp requires UTC 'Z' or an explicit offset")
    return result.astimezone(UTC).replace(microsecond=0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: Any) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(path, text)


@contextmanager
def file_lock(lock_path: Path, *, blocking: bool = True) -> Iterator[bool]:
    """Advisory POSIX file lock (no-op fallback on platforms without fcntl)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as handle:
        if fcntl is None:
            yield True
            return
        flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            fcntl.flock(handle.fileno(), flags)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass


def _copy_or_hardlink(src: str, dst: str) -> str:
    src_path = Path(src)
    if (
        src_path.name == "base.tar.gz"
        and src_path.is_file()
        and not src_path.is_symlink()
    ):
        try:
            os.chmod(src_path, 0o444)
        except OSError:
            pass
        try:
            os.link(src, dst)
            return dst
        except OSError:
            pass
    return shutil.copy2(src, dst)


def copy_task_tree(src: Path, dst: Path) -> Path:
    """Copy a task directory, hardlinking immutable base.tar.gz when safe."""
    shutil.copytree(src, dst, copy_function=_copy_or_hardlink)
    return Path(dst)


def unpack_blind_workspace(task_dir: Path, destination: Path) -> Path:
    """Unpack ONLY base.tar.gz + instruction.md (as TASK.md). Zero private eval files."""
    destination.mkdir(parents=True, exist_ok=False)
    subprocess.run(
        ["tar", "-xzf", str(task_dir / "base.tar.gz"), "-C", str(destination)],
        check=True,
    )
    shutil.copyfile(task_dir / "instruction.md", destination / "TASK.md")
    return destination


def freeze_task(
    source: Path,
    destination: Path,
    *,
    overrides: dict[str, str] | None = None,
) -> Path:
    """Atomically materialize an immutable task snapshot directory."""
    if destination.exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as td:
        stage = Path(td) / "task"
        copy_task_tree(source, stage)
        for name, content in (overrides or {}).items():
            (stage / name).write_text(content, encoding="utf-8")
        stage.rename(destination)
    return destination


def task_fingerprint(task_dir: Path, *, verifier_salt: str = "") -> str:
    """Content-addressed SHA-256 fingerprint covering all top-level task files."""
    hashes = {
        p.name: sha256_file(p)
        for p in sorted(task_dir.iterdir())
        if p.is_file()
    }
    if verifier_salt:
        hashes["__verifier__"] = verifier_salt
    return sha256_json(hashes)


def _kill_pgroup(pid: int) -> None:
    if os.name == "posix":
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def run_pgroup(
    args: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
    stdout: Any = None,
    stderr: Any = None,
) -> subprocess.Popen[Any]:
    """Run a command in its own process group so timeouts reap all grandchildren."""
    kwargs: dict[str, Any] = {
        "cwd": cwd,
        "env": env,
        "stdout": stdout,
        "stderr": stderr,
    }
    if os.name == "posix":
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(args, **kwargs)
    try:
        proc.wait(timeout=timeout)
        return proc
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            _kill_pgroup(proc.pid)
        else:
            proc.kill()
        proc.wait()
        raise
    finally:
        if proc.poll() is None:
            if os.name == "posix":
                _kill_pgroup(proc.pid)
            else:
                proc.kill()
            proc.wait()
        elif os.name == "posix":
            _kill_pgroup(proc.pid)
