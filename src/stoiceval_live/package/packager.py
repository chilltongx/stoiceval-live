"""Immutable task packaging, blind workspace export, amendments, and Harbor export."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
from typing import Any, Callable

from stoiceval_live.config import EngineConfig
from stoiceval_live.utils import (
    atomic_write_json,
    copy_task_tree,
    sha256_file,
    task_fingerprint,
)
from stoiceval_live.watch.github import github_rest_get


def build_task_package(task_dir: Path, git_repo: Path) -> Path:
    """Build deterministic base.tar.gz, reference.patch, and tests.patch from a git repo."""
    meta = json.loads((task_dir / "source.json").read_text(encoding="utf-8"))
    merge = meta["merge_commit"]
    base = subprocess.check_output(
        ["git", "-C", str(git_repo), "rev-parse", f"{merge}^1"],
        text=True,
    ).strip()
    if base != meta["base_commit"]:
        raise ValueError("Recorded base_commit must equal the merge commit's first parent")

    with tempfile.TemporaryDirectory(dir=task_dir) as scratch:
        stage = Path(scratch)
        for patch_name, paths in (
            ("reference.patch", meta["source_paths"]),
            ("tests.patch", meta["test_paths"]),
        ):
            patch = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(git_repo),
                    "diff",
                    "--binary",
                    base,
                    merge,
                    "--",
                    *paths,
                ]
            )
            if not patch:
                raise ValueError(f"Empty patch generated for {patch_name}")
            (stage / patch_name).write_bytes(patch)

        with (stage / "base.tar.gz").open("wb") as raw:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=5
            ) as packed:
                with subprocess.Popen(
                    ["git", "-C", str(git_repo), "archive", base],
                    stdout=subprocess.PIPE,
                ) as proc:
                    assert proc.stdout is not None
                    shutil.copyfileobj(proc.stdout, packed)
                    if proc.wait() != 0:
                        raise RuntimeError("git archive failed")

        for item in stage.iterdir():
            item.replace(task_dir / item.name)
    return task_dir


def unpack_blind_workspace(task_dir: Path, destination: Path) -> Path:
    """Unpack ONLY base.tar.gz + instruction.md (as TASK.md). Zero private eval files."""
    destination.mkdir(parents=True, exist_ok=False)
    subprocess.run(
        ["tar", "-xzf", str(task_dir / "base.tar.gz"), "-C", str(destination)],
        check=True,
    )
    shutil.copyfile(task_dir / "instruction.md", destination / "TASK.md")
    return destination


def materialize_recipe(
    recipe: dict[str, Any],
    root: Path,
    *,
    config: EngineConfig,
    db: sqlite3.Connection | None = None,
    window: dict[str, Any] | None = None,
    api_fn: Callable[[str], Any] = github_rest_get,
) -> Path:
    """Fetch a PR merge commit from GitHub and materialize a content-addressed task package."""
    repo = str(recipe["repo"]).strip().lower()
    number = int(recipe["number"])
    commit = str(recipe["merge_commit"])
    if repo not in config.repo_profiles or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Unsupported repository or invalid 40-char merge commit SHA")

    merged_at_expected: str | None = None
    if db is not None and window is not None:
        row = db.execute(
            "SELECT merged_at FROM candidates WHERE repo=? AND number=? AND merged_at BETWEEN ? AND ?",
            (repo, number, window["since"], window["until"]),
        ).fetchone()
        if row is None:
            raise ValueError(f"PR absent from scan window: {repo}#{number}")
        merged_at_expected = str(row[0])

    task_id = str(recipe["id"])
    if not re.fullmatch(r"[a-z0-9-]+", task_id):
        raise ValueError(f"Invalid task id: {task_id}")

    root.mkdir(parents=True, exist_ok=True)
    dest = root / task_id
    if dest.exists():
        previous = json.loads((dest / "recipe.json").read_text(encoding="utf-8"))
        if previous == recipe:
            return dest
        key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
        rev = root / "versions" / key / task_id
        if rev.exists():
            return rev
        rev.parent.mkdir(parents=True, exist_ok=True)
        prev_core = {k: v for k, v in previous.items() if k not in {"checks", "instruction"}}
        next_core = {k: v for k, v in recipe.items() if k not in {"checks", "instruction"}}
        if prev_core == next_core:
            with tempfile.TemporaryDirectory(dir=rev.parent) as td:
                stage = Path(td) / "task"
                copy_task_tree(dest, stage)
                meta = json.loads((stage / "source.json").read_text(encoding="utf-8"))
                meta["checks"] = recipe["checks"]
                (stage / "instruction.md").write_text(
                    recipe["instruction"].rstrip() + "\n", encoding="utf-8"
                )
                atomic_write_json(stage / "source.json", meta)
                atomic_write_json(stage / "recipe.json", recipe)
                stage.rename(rev)
            return rev
        dest = rev

    pr = api_fn(f"repos/{repo}/pulls/{number}")
    if pr["merge_commit_sha"] != commit:
        raise ValueError("GitHub merge_commit_sha differs from recipe")
    if merged_at_expected is not None and pr["merged_at"] != merged_at_expected:
        raise ValueError("GitHub merged_at differs from recorded queue row")

    with tempfile.TemporaryDirectory(dir=root) as td:
        stage = Path(td) / "package"
        stage.mkdir()
        checkout = Path(td) / "checkout"
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)

        def git(*args: str) -> str:
            return subprocess.check_output(
                ["git", "-C", str(checkout), *args], text=True
            ).strip()

        git(
            "fetch",
            "--quiet",
            "--no-tags",
            "--depth=2",
            f"https://github.com/{repo}.git",
            commit,
        )
        base = git("rev-parse", f"{commit}^1")
        changed_files = git("diff", "--name-only", base, commit).splitlines()
        src_prefix = str(recipe["source_glob"]).removesuffix("**")
        implementation = [
            p for p in changed_files if p.startswith(src_prefix) and p.endswith(".py")
        ]
        if (
            not implementation
            or not recipe["test_paths"]
            or not all(
                p in changed_files and (p.startswith(("tests/", "test/")) or "/tests/" in p)
                for p in recipe["test_paths"]
            )
        ):
            raise ValueError("Recipe must include changed implementation and regression test files")

        meta: dict[str, Any] = {
            k: v
            for k, v in recipe.items()
            if k
            in (
                "checks",
                "source_glob",
                "python_root",
                "python_roots",
                "pytest_args",
                "test_paths",
                "required_modules",
                "required_export",
            )
        }
        meta.update(
            repo=repo,
            number=number,
            pr=pr["html_url"],
            pr_created_at=pr["created_at"],
            merged_at=pr["merged_at"],
            merge_commit=commit,
            base_commit=base,
            source_paths=implementation,
            hardware=recipe.get("hardware") or "cpu",
            timeout_sec=int(recipe.get("timeout_sec", 180)),
        )
        atomic_write_json(stage / "source.json", meta)
        atomic_write_json(stage / "recipe.json", recipe)
        (stage / "instruction.md").write_text(
            str(recipe["instruction"]).rstrip() + "\n", encoding="utf-8"
        )
        build_task_package(stage, checkout)
        stage.rename(dest)
    return dest


def amend_checks(source: Path, amendments_dir: Path, root: Path) -> Path:
    """Attach versioned black-box checks/instructions alongside upstream tests.patch."""
    extra = amendments_dir / source.name / "checks.py"
    if not extra.is_file():
        return source
    content = extra.read_text(encoding="utf-8").rstrip() + "\n"
    instruction = extra.with_name("instruction.md")
    checks_json = extra.with_name("checks.json")
    identity = hashlib.sha256(
        (source / "tests.patch").read_bytes()
        + content.encode("utf-8")
        + (source / "source.json").read_bytes()
        + (source / "instruction.md").read_bytes()
        + (source / "reference.patch").read_bytes()
        + (instruction.read_bytes() if instruction.exists() else b"")
        + (checks_json.read_bytes() if checks_json.exists() else b"")
    ).hexdigest()
    dest = root / identity / source.name
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    test_rel = "tests/test_stoiceval_" + source.name.replace("-", "_") + ".py"
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        task = Path(td) / "task"
        copy_task_tree(source, task)
        lines = content.splitlines(keepends=True)
        diff = (
            f"diff --git a/{test_rel} b/{test_rel}\n"
            f"new file mode 100644\n--- /dev/null\n+++ b/{test_rel}\n"
            f"@@ -0,0 +1,{len(lines)} @@\n"
            + "".join("+" + line for line in lines)
        )
        with (task / "tests.patch").open("a", encoding="utf-8") as patch_file:
            patch_file.write(diff)
        meta = json.loads((task / "source.json").read_text(encoding="utf-8"))
        if checks_json.is_file():
            meta["checks"] = json.loads(checks_json.read_text(encoding="utf-8"))
        if instruction.is_file():
            shutil.copyfile(instruction, task / "instruction.md")
        meta["checks"].append(test_rel)
        meta["stoiceval_added_checks"] = [
            {"path": test_rel, "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
        ]
        atomic_write_json(task / "source.json", meta)
        task.rename(dest)
    return dest


def export_blind_release(
    index_path: Path,
    task_id: str,
    destination: Path,
    *,
    allow_ineligible: bool = False,
    verifier_salt: str = "",
) -> Path:
    """Export one verified, approved task release into a clean blind workspace."""
    rows = json.loads(index_path.read_text(encoding="utf-8"))["tasks"]
    row = next((r for r in rows if r["id"] == task_id), None)
    if not row or not row.get("release") or not row.get("review"):
        raise ValueError(f"Task {task_id} has no approved release in {index_path}")
    if not allow_ineligible and row.get("score_eligible") is False:
        raise ValueError(
            f"Task {task_id} is marked score_eligible=False; pass allow_ineligible=True to override"
        )
    task = Path(row["release"])
    decision = json.loads(Path(row["review"]).read_text(encoding="utf-8"))
    if decision.get("decision") != "accept":
        raise ValueError("Task review decision is not 'accept'")
    for fname in ("instruction.md", "source.json", "tests.patch", "reference.patch"):
        if decision.get("inputs_sha256", {}).get(fname) != sha256_file(task / fname):
            raise ValueError(f"Checksum mismatch between review receipt and release file: {fname}")
    if task_fingerprint(task, verifier_salt=verifier_salt) != row["version"]:
        raise ValueError("Release directory fingerprint mismatch")
    return unpack_blind_workspace(task, destination)


def export_harbor_task(task_dir: Path, destination: Path) -> Path:
    """Export a frozen task into a Harbor-compatible directory layout."""
    meta = json.loads((task_dir / "source.json").read_text(encoding="utf-8"))
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(task_dir / "instruction.md", destination / "instruction.md")
    env_dir = destination / "environment"
    tests_dir = destination / "tests"
    sol_dir = destination / "solution"
    env_dir.mkdir()
    tests_dir.mkdir()
    sol_dir.mkdir()
    shutil.copyfile(task_dir / "base.tar.gz", env_dir / "base.tar.gz")
    shutil.copyfile(task_dir / "tests.patch", tests_dir / "tests.patch")
    shutil.copyfile(task_dir / "source.json", tests_dir / "source.json")
    shutil.copyfile(task_dir / "reference.patch", sol_dir / "reference.patch")
    checks_joined = " ".join(meta.get("checks") or [])
    pytest_args = " ".join(meta.get("pytest_args") or [])
    roots = ":".join(meta.get("python_roots") or [meta.get("python_root", ".")])
    test_sh = f"""#!/usr/bin/env bash
set -euo pipefail
git apply /tests/tests.patch
export PYTHONPATH="{roots}"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTEST_ADDOPTS=""
python -m pytest -q {pytest_args} {checks_joined}
"""
    test_sh_path = tests_dir / "test.sh"
    test_sh_path.write_text(test_sh, encoding="utf-8")
    test_sh_path.chmod(0o755)
    atomic_write_json(
        destination / "task.json",
        {
            "id": task_dir.name,
            "repo": meta.get("repo"),
            "base_commit": meta.get("base_commit"),
            "timeout_sec": meta.get("timeout_sec", 180),
            "hardware": meta.get("hardware", "cpu"),
        },
    )
    return destination
