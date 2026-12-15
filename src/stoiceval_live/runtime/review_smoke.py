"""CPU environment smoke test for packaged review tasks.

Runs the test files touched by the PR on `base + pr.patch` to prove the package's environment can
execute tests at all. PoC results from packages whose smoke run failed must not count toward model
capability scores.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

from stoiceval_live.runtime.review_grader import _apply_patch_text, _build_local_poc_env
from stoiceval_live.engine.review_release import execution_digest
from stoiceval_live.utils import atomic_write_json, sha256_file, sha256_json

_TEST_FILE_RE = re.compile(r"(^|/)(test_[^/]*\.py|[^/]*_test\.py)$")
_DIFF_PATH_RE = re.compile(r"^\+\+\+ b/(.+)$", re.MULTILINE)
MAX_SMOKE_FILES = 5


def touched_test_files(pr_patch: str) -> list[str]:
    files: list[str] = []
    for path in _DIFF_PATH_RE.findall(pr_patch):
        path = path.strip()
        if not path.endswith(".py") or path in files:
            continue
        if _TEST_FILE_RE.search(path) or path.startswith(("testing/", "tests/")):
            files.append(path)
    return files[:MAX_SMOKE_FILES]


def smoke_review_package(package_dir: Path, *, timeout_sec: int = 300) -> dict[str, Any]:
    gt = json.loads((package_dir / "ground_truth.json").read_text(encoding="utf-8"))
    base_tar = package_dir / "blind" / "base.tar.gz"
    pr_patch = (package_dir / "blind" / "pr.patch").read_text(encoding="utf-8", errors="replace")
    result: dict[str, Any] = {
        "task_id": gt.get("task_id") or package_dir.name,
        "execution_digest": execution_digest(package_dir),
    }

    if str(gt.get("hardware") or "cpu") != "cpu":
        result["status"] = "skipped_gpu"
    else:
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "repo"
            repo_dir.mkdir()
            with tarfile.open(base_tar, "r:gz") as tf:
                if hasattr(tarfile, "data_filter"):
                    tf.extractall(repo_dir, filter="data")
                else:
                    tf.extractall(repo_dir)
            if not (repo_dir / "pyproject.toml").is_file():
                result["status"] = "skipped_non_python"
            else:
                try:
                    _apply_patch_text(repo_dir, pr_patch)
                except RuntimeError as exc:
                    result.update(
                        {"status": "failed", "returncode": None, "tail": str(exc)[-1000:]}
                    )
                else:
                    files = [f for f in touched_test_files(pr_patch) if (repo_dir / f).is_file()]
                    if not files:
                        result["status"] = "no_tests"
                    else:
                        try:
                            report = Path(tmp) / "smoke.xml"
                            inputs = {path: sha256_file(repo_dir / path) for path in files}
                            proc = subprocess.run(
                                [
                                    sys.executable,
                                    "-m",
                                    "pytest",
                                    "-x",
                                    "-q",
                                    "--junitxml",
                                    str(report),
                                    *files,
                                ],
                                cwd=repo_dir,
                                env=_build_local_poc_env(repo_dir),
                                capture_output=True,
                                text=True,
                                encoding="utf-8",
                                errors="replace",
                                timeout=timeout_sec,
                            )
                            cases = (
                                ET.parse(report).findall(".//testcase") if report.exists() else []
                            )
                            passed = sorted(
                                (case.get("classname", ""), case.get("name", ""))
                                for case in cases
                                if not any(
                                    case.find(tag) is not None
                                    for tag in ("error", "failure", "skipped")
                                )
                            )
                            result.update(
                                {
                                    "status": "ok" if proc.returncode == 0 and passed else "failed",
                                    "executed": len(passed),
                                    "checks_digest": sha256_json(
                                        {"files": inputs, "passed": passed}
                                    ),
                                    "returncode": proc.returncode,
                                    "files": files,
                                    "tail": (proc.stdout + proc.stderr)[-1500:],
                                }
                            )
                        except subprocess.TimeoutExpired:
                            result.update(
                                {
                                    "status": "failed",
                                    "returncode": None,
                                    "files": files,
                                    "tail": "timeout",
                                }
                            )
                        except ET.ParseError:
                            result.update(
                                {"status": "failed", "files": files, "tail": "invalid smoke report"}
                            )
    atomic_write_json(package_dir / "env_smoke.json", result)
    return result


def smoke_review_packages(
    packages_dir: Path,
    *,
    task_ids: list[str] | None = None,
    timeout_sec: int = 300,
    out_path: Path | None = None,
) -> dict[str, Any]:
    manifest = json.loads((packages_dir / "manifest.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for entry in manifest.get("tasks") or []:
        if entry.get("status") != "ok":
            continue
        if task_ids and entry["task_id"] not in set(task_ids):
            continue
        pkg_dir = Path(entry["package_dir"])
        if not pkg_dir.is_dir():
            pkg_dir = packages_dir / pkg_dir.name
        rows.append(smoke_review_package(pkg_dir, timeout_sec=timeout_sec))
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    report = {"counts": counts, "tasks": rows}
    if out_path is not None:
        atomic_write_json(out_path, report)
    return report
