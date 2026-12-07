"""Immutable task packaging, 3-layer P2P enrichment, blind export, and Harbor export."""

from __future__ import annotations

from collections.abc import Callable
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
from typing import Any

from stoiceval_live.config import EngineConfig
from stoiceval_live.runtime.runners import get_runner
from stoiceval_live.select.regression import (
    CoverageReverseIndex,
    select_p2p_candidates,
)
from stoiceval_live.utils import (
    atomic_write_json,
    copy_task_tree,
    sha256_file,
    task_fingerprint,
    unpack_blind_workspace,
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


def enrich_task_p2p_checks(
    task_dir: Path,
    *,
    config: EngineConfig,
    coverage_index: CoverageReverseIndex | None = None,
    baseline_root: Path | None = None,
) -> dict[str, Any]:
    """Run the 3-layer P2P regression funnel over a packaged task and update `source.json`."""
    meta = json.loads((task_dir / "source.json").read_text(encoding="utf-8"))
    if not config.enable_p2p_regression:
        return {"skipped": True}
    ref_patch = (task_dir / "reference.patch").read_text(encoding="utf-8", errors="replace")
    f2p_checks = list(meta.get("f2p_checks") or meta.get("checks") or [])
    layer1_controls = list(meta.get("p2p_checks") or [])
    runner = str(meta.get("runner") or "pytest")
    test_prefix = str(meta.get("test_prefix") or "tests/")
    python_roots = tuple(meta.get("python_roots") or (meta.get("python_root", "."),))
    skipped_prefixes = tuple(meta.get("skipped_test_prefixes") or ())

    def _run_with_root(root_path: Path) -> tuple[list[str], dict[str, Any]]:
        return select_p2p_candidates(
            repo=str(meta.get("repo") or ""),
            repo_root=root_path,
            source_paths=list(meta.get("source_paths") or []),
            reference_patch=ref_patch,
            f2p_checks=f2p_checks,
            layer1_controls=layer1_controls,
            test_prefix=test_prefix,
            runner=runner,
            python_roots=python_roots,
            skipped_test_prefixes=skipped_prefixes,
            coverage_index=coverage_index,
            enable_static=config.enable_static_p2p,
            enable_coverage=config.enable_coverage_p2p,
            max_p2p_checks=config.max_p2p_checks,
            max_p2p_files=config.max_p2p_files,
        )

    if baseline_root is not None:
        p2p_checks, report = _run_with_root(baseline_root)
    else:
        with tempfile.TemporaryDirectory(prefix="stoiceval-p2p-scan-") as td:
            unpacked = Path(td) / "repo"
            unpack_blind_workspace(task_dir, unpacked)
            p2p_checks, report = _run_with_root(unpacked)

    meta["f2p_checks"] = f2p_checks
    meta["p2p_checks"] = p2p_checks
    meta["checks"] = list(dict.fromkeys([*f2p_checks, *p2p_checks]))
    meta["p2p_selection"] = report
    atomic_write_json(task_dir / "source.json", meta)
    return report


def materialize_recipe(
    recipe: dict[str, Any],
    root: Path,
    *,
    config: EngineConfig,
    db: sqlite3.Connection | None = None,
    window: dict[str, Any] | None = None,
    coverage_index: CoverageReverseIndex | None = None,
    api_fn: Callable[[str], Any] = github_rest_get,
) -> Path:
    """Fetch a PR merge commit from GitHub and materialize a content-addressed task package."""
    repo = str(recipe["repo"]).strip().lower()
    number = int(recipe["number"])
    commit = str(recipe["merge_commit"])
    if repo not in config.repo_profiles or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Unsupported repository or invalid 40-char merge commit SHA")
    profile = config.repo_profiles[repo]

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
        prev_core = {
            k: v
            for k, v in previous.items()
            if k not in {"checks", "f2p_checks", "p2p_checks", "instruction"}
        }
        next_core = {
            k: v
            for k, v in recipe.items()
            if k not in {"checks", "f2p_checks", "p2p_checks", "instruction"}
        }
        if prev_core == next_core:
            with tempfile.TemporaryDirectory(dir=rev.parent) as td:
                stage = Path(td) / "task"
                copy_task_tree(dest, stage)
                meta = json.loads((stage / "source.json").read_text(encoding="utf-8"))
                meta["checks"] = recipe["checks"]
                if "f2p_checks" in recipe:
                    meta["f2p_checks"] = recipe["f2p_checks"]
                if "p2p_checks" in recipe:
                    meta["p2p_checks"] = recipe["p2p_checks"]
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
        recipe_globs = tuple(
            recipe.get("source_globs")
            or (str(recipe.get("source_glob") or "**"),)
        )
        implementation = [
            p
            for p in changed_files
            if p not in set(recipe.get("test_paths") or ())
            and profile.is_source_file(p, allowed_globs=recipe_globs)
        ]
        if (
            not implementation
            or not recipe["test_paths"]
            or not all(p in changed_files for p in recipe["test_paths"])
        ):
            raise ValueError("Recipe must include changed implementation and regression test files")

        f2p_checks = list(recipe.get("f2p_checks") or recipe.get("checks") or [])
        p2p_initial = list(recipe.get("p2p_checks") or [])
        meta: dict[str, Any] = {
            k: v
            for k, v in recipe.items()
            if k
            in (
                "checks",
                "f2p_checks",
                "p2p_checks",
                "runner",
                "task_mode",
                "source_glob",
                "source_globs",
                "excluded_source_globs",
                "build_cmd",
                "test_prefix",
                "skipped_test_prefixes",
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
            runner=recipe.get("runner") or profile.runner,
            source_globs=list(recipe_globs),
            excluded_source_globs=list(
                recipe.get("excluded_source_globs") or profile.excluded_source_globs
            ),
            build_cmd=list(recipe.get("build_cmd") or profile.build_cmd),
            test_prefix=str(recipe.get("test_prefix") or profile.test_prefix),
            skipped_test_prefixes=list(
                recipe.get("skipped_test_prefixes") or profile.skipped_test_prefixes
            ),
            f2p_checks=f2p_checks,
            p2p_checks=p2p_initial,
            checks=list(dict.fromkeys([*f2p_checks, *p2p_initial])),
            hardware=recipe.get("hardware") or "cpu",
            timeout_sec=int(recipe.get("timeout_sec", 180)),
        )
        atomic_write_json(stage / "source.json", meta)
        atomic_write_json(stage / "recipe.json", recipe)
        (stage / "instruction.md").write_text(
            str(recipe["instruction"]).rstrip() + "\n", encoding="utf-8"
        )
        build_task_package(stage, checkout)

        # Populate Layer 2 (static reverse-import) + Layer 3 (coverage reverse index) P2P candidates
        if config.enable_p2p_regression:
            git("checkout", "-q", base)
            enrich_task_p2p_checks(
                stage,
                config=config,
                coverage_index=coverage_index,
                baseline_root=checkout,
            )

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
        meta.setdefault("checks", []).append(test_rel)
        if "f2p_checks" in meta:
            meta["f2p_checks"].append(test_rel)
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
    checks = list(meta.get("checks") or [])
    adapter = get_runner(meta.get("runner", "pytest"))
    test_sh = adapter.build_harbor_test_script(meta, checks)
    test_sh_path = tests_dir / "test.sh"
    test_sh_path.write_text(test_sh, encoding="utf-8")
    test_sh_path.chmod(0o755)
    atomic_write_json(
        destination / "task.json",
        {
            "id": task_dir.name,
            "repo": meta.get("repo"),
            "runner": meta.get("runner", "pytest"),
            "task_mode": meta.get("task_mode", "feature_contract"),
            "base_commit": meta.get("base_commit"),
            "timeout_sec": meta.get("timeout_sec", 180),
            "hardware": meta.get("hardware", "cpu"),
        },
    )
    return destination
