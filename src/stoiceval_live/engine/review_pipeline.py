"""End-to-end Maintainer PR Review pipeline: mine -> fetch SHAs -> blind pack -> verify."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import threading
import time
from typing import Any

from stoiceval_live.adapters.llm import OpenAICompatibleProvider, StructuredLLMProvider
from stoiceval_live.config import RepoProfile
from stoiceval_live.engine.review_release import require_draft, select_review_tasks
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.memory import repository
from stoiceval_live.memory.review_rules import freeze_review_guidance, guidance_text
from stoiceval_live.package.review_packager import (
    build_after_fix_counterpart,
    build_review_package,
    export_blind_review_workspace,
)
from stoiceval_live.runtime.review_poc import POC_FILE_SCHEMA, POC_INSTRUCTIONS
from stoiceval_live.runtime.review_grader import (
    ReviewGrade,
    ReviewVerdict,
    classify_poc_outcome,
    grade_review_verdict,
    summarize_fix_pairs,
    summarize_review_grades,
    verify_review_poc,
)
from stoiceval_live.select.review_miner import (
    TECHNICAL_ONLY_CLASS_RATIOS,
    ReviewAnchor,
    ReviewSnapshotCandidate,
    classify_pr_candidates,
    dedup_one_snapshot_per_pr,
    fetch_review_prs,
    fetch_review_prs_by_number,
    infer_hardware,
    stratified_balance,
)
from stoiceval_live.supervision.hitl import (
    HITL_DISAGREEMENT,
    HITL_PRE_BLOCK_SIGNOFF,
    HitlHandler,
    HitlPauseException,
    HitlRequest,
    detect_voter_disagreement,
    record_hitl_feedback_to_memory,
)
from stoiceval_live.supervision.multi_agent import (
    FinderLens,
    assess_pr_review_risk,
    extract_patch_files,
    extract_patch_hunk_lines,
    load_repo_review_guidelines,
    normalize_review_path,
    run_multi_agent_review_panel,
    should_run_security_lens,
    slice_baseline_around_hunks,
    slice_payload_for_findings,
    structured_turn_with_retry,
    sum_usage,
)
from stoiceval_live.supervision.protocol import (
    MessageBus,
    export_mermaid_sequence,
    summarize_trace,
)
from stoiceval_live.utils import atomic_write_json, atomic_write_text

LEAK_MENTION_RE = re.compile(r"(?<![\w/])@(?!contributor\b)[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
LEAK_GH_LINK_RE = re.compile(r"https?://github\.com/[^\s)]+/(?:pull|issues)/\d+")


def _anchor_from_dict(a: dict[str, Any]) -> ReviewAnchor:
    allowed = ReviewAnchor.__dataclass_fields__.keys()
    data = {k: v for k, v in a.items() if k in allowed}
    data["path"] = str(data.get("path") or "")
    data["summary"] = str(data.get("summary") or "")
    data.setdefault("line", None)
    return ReviewAnchor(**data)


def candidate_from_dict(data: dict[str, Any]) -> ReviewSnapshotCandidate:
    anchors = [_anchor_from_dict(a) for a in (data.get("anchors") or []) if isinstance(a, dict)]
    context_anchors = [
        _anchor_from_dict(a) for a in (data.get("context_anchors") or []) if isinstance(a, dict)
    ]
    return ReviewSnapshotCandidate(
        repo=str(data["repo"]),
        pr_number=int(data["pr_number"]),
        label=str(data["label"]),
        base_sha=str(data["base_sha"]),
        head_sha=str(data["head_sha"]),
        snapshot_ts=str(data.get("snapshot_ts") or ""),
        title=str(data.get("title") or ""),
        body=str(data.get("body") or ""),
        changed_files=list(data.get("changed_files") or []),
        hardware=str(data.get("hardware") or "cpu"),
        source_url=str(data.get("source_url") or ""),
        final_head_sha=str(data.get("final_head_sha") or ""),
        anchors=anchors,
        revert_pr_number=data.get("revert_pr_number"),
        revert_title=str(data.get("revert_title") or ""),
        label_rule=str(data.get("label_rule") or ""),
        label_tier=str(data.get("label_tier") or ""),
        context_anchors=context_anchors,
        followup_pr=data.get("followup_pr"),
        last_edited_at=data.get("last_edited_at"),
        body_edited_after_snapshot=bool(data.get("body_edited_after_snapshot") or False),
        repair_support=dict(data.get("repair_support") or {}),
    )


def mine_review_candidates(
    repos: list[str],
    *,
    days: int = 120,
    max_prs: int = 250,
    per_repo: int = 10,
    seed: int = 42,
    out_path: Path | None = None,
    pr_numbers: list[str] | None = None,
    hardware_filter: bool = True,
    technical_only: bool = False,
) -> dict[str, Any]:
    """Mine, deduplicate, and stratified-balance review candidates across repos.

    `pr_numbers` (`N` or `owner/repo#N`) re-mines specific PRs: no balancing/limits are applied
    and dropped PRs are reported under `dropped`.
    """
    all_selected: list[ReviewSnapshotCandidate] = []
    repo_stats: dict[str, dict[str, int]] = {}
    dropped_all: list[dict[str, Any]] = []
    ratios = TECHNICAL_ONLY_CLASS_RATIOS if technical_only else None

    if pr_numbers:
        by_repo: dict[str, list[int]] = {}
        for token in pr_numbers:
            token = str(token).strip()
            if "#" in token:
                repo_part, _, num_part = token.rpartition("#")
            else:
                if len(repos) != 1:
                    raise ValueError("--pr-number without owner/repo# requires exactly one --repo")
                repo_part, num_part = repos[0], token
            by_repo.setdefault(repo_part, []).append(int(num_part))
        for repo, nums in by_repo.items():
            raw_prs = fetch_review_prs_by_number(repo, sorted(set(nums)))
            dropped: list[dict[str, Any]] = []
            candidates, stats = classify_pr_candidates(
                repo,
                raw_prs,
                dropped=dropped,
                hardware_filter=hardware_filter,
                technical_only=technical_only,
            )
            all_selected.extend(dedup_one_snapshot_per_pr(candidates, seed=seed))
            repo_stats[repo] = stats
            found = {int(p["number"]) for p in raw_prs}
            classified = {c.pr_number for c in candidates} | {d["pr_number"] for d in dropped}
            for d in dropped:
                dropped_all.append({"repo": repo, **d})
            for n in sorted(set(nums)):
                if n not in found:
                    dropped_all.append({"repo": repo, "pr_number": n, "reason": "not_found"})
                elif n not in classified:
                    dropped_all.append({"repo": repo, "pr_number": n, "reason": "unclassified_or_noise"})
    else:
        for repo in repos:
            raw_prs = fetch_review_prs(repo, days=days, max_prs=max_prs)
            dropped = []
            candidates, stats = classify_pr_candidates(
                repo,
                raw_prs,
                dropped=dropped,
                hardware_filter=hardware_filter,
                technical_only=technical_only,
            )
            deduped = dedup_one_snapshot_per_pr(candidates, seed=seed)
            balanced = stratified_balance(deduped, target_total=per_repo, ratios=ratios, seed=seed)
            all_selected.extend(balanced)
            repo_stats[repo] = stats
            dropped_all.extend({"repo": repo, **d} for d in dropped)

    payload = {
        "repos": repos,
        "days": days,
        "max_prs": max_prs,
        "per_repo": per_repo,
        "technical_only": technical_only,
        "total_selected": len(all_selected),
        "repo_stats": repo_stats,
        "dropped": dropped_all,
        "candidates": [c.to_dict() for c in all_selected],
    }
    if out_path is not None:
        atomic_write_json(out_path, payload)
    return payload


def ensure_bare_repo(repo: str, repos_cache_dir: Path) -> Path:
    """Ensure a local bare git mirror exists for `owner/repo`."""
    repos_cache_dir.mkdir(parents=True, exist_ok=True)
    slug = repo.replace("/", "__")
    bare_dir = repos_cache_dir / f"{slug}.git"
    if not bare_dir.exists():
        url = f"https://github.com/{repo}.git"
        subprocess.run(
            ["git", "clone", "--bare", "--filter=blob:none", url, str(bare_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
    return bare_dir


def _has_commit(git_repo: Path, sha: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(git_repo), "cat-file", "-e", f"{sha}^{{commit}}"],
        capture_output=True,
    )
    return proc.returncode == 0


def fetch_pr_commits(
    git_repo: Path,
    pr_number: int,
    base_sha: str,
    head_sha: str,
) -> None:
    """Fetch `base_sha` and `head_sha` (or `refs/pull/<id>/head` for closed PRs) into `git_repo`."""
    missing = [sha for sha in (base_sha, head_sha) if not _has_commit(git_repo, sha)]
    if not missing:
        return

    # Try fetching exact SHAs first
    proc = subprocess.run(
        ["git", "-C", str(git_repo), "fetch", "--no-tags", "origin", *missing],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not _has_commit(git_repo, head_sha):
        # Fallback: fetch GitHub PR head ref (works for closed/unmerged PRs)
        subprocess.run(
            [
                "git",
                "-C",
                str(git_repo),
                "fetch",
                "--no-tags",
                "origin",
                f"refs/pull/{pr_number}/head:refs/remotes/origin/pr-{pr_number}",
            ],
            capture_output=True,
            text=True,
        )
    for sha in (base_sha, head_sha):
        if not _has_commit(git_repo, sha):
            raise RuntimeError(f"Commit {sha[:12]} for PR #{pr_number} is unreachable in {git_repo}")


def verify_blind_package(package_dir: Path) -> list[str]:
    """Self-check a packaged task for .git, ground_truth, or metadata leakage."""
    errors: list[str] = []
    if (package_dir / "blind" / "fixed.patch").exists():
        errors.append("fixed.patch leaked into blind workspace")
    with tempfile.TemporaryDirectory() as tmp:
        ws = export_blind_review_workspace(package_dir, Path(tmp) / "ws")
        if (ws / "repo" / ".git").exists():
            errors.append(".git directory leaked into blind workspace")
        if (ws / "ground_truth.json").exists() or (ws / "repo" / "ground_truth.json").exists():
            errors.append("ground_truth.json leaked into blind workspace")
        if (ws / "post_review.patch").exists() or (package_dir / "blind" / "post_review.patch").exists():
            errors.append("post_review.patch leaked into blind workspace")
        patch_file = ws / "pr.patch"
        if not patch_file.is_file() or patch_file.stat().st_size == 0:
            errors.append("blind/pr.patch is missing or empty")
        ctx_file = ws / "PR_CONTEXT.md"
        if not ctx_file.is_file():
            errors.append("blind/PR_CONTEXT.md is missing")
        else:
            ctx = ctx_file.read_text(encoding="utf-8")
            if LEAK_MENTION_RE.search(ctx):
                errors.append("Unsanitized @mention found in PR_CONTEXT.md")
            if LEAK_GH_LINK_RE.search(ctx):
                errors.append("Unsanitized GitHub PR/issue URL found in PR_CONTEXT.md")
    return errors


def pack_review_candidates(
    candidates: list[ReviewSnapshotCandidate],
    *,
    out_dir: Path,
    repos_cache_dir: Path,
    include_after_fix: bool = False,
) -> dict[str, Any]:
    """Fetch PR commits, build blind packages, and run anti-leakage checks.

    When `include_after_fix=True`, also packages anchor-projected after-fix `merge_ready`
    counterparts into the same `out_dir` and records `pairs` in `manifest.json` so
    paired flip-rate evaluation runs automatically in a single blind pass.
    """
    require_draft(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0

    for cand in candidates:
        pkg_dir = out_dir / cand.task_id
        entry: dict[str, Any] = {
            "task_id": cand.task_id,
            "repo": cand.repo,
            "pr_number": cand.pr_number,
            "label": cand.label,
            "hardware": cand.hardware,
            "package_dir": str(pkg_dir),
            "status": "ok",
            "errors": [],
        }
        bare_repo: Path | None = None
        try:
            bare_repo = ensure_bare_repo(cand.repo, repos_cache_dir)
            fetch_pr_commits(bare_repo, cand.pr_number, cand.base_sha, cand.head_sha)
            if cand.final_head_sha and cand.final_head_sha != cand.head_sha:
                try:
                    fetch_pr_commits(bare_repo, cand.pr_number, cand.base_sha, cand.final_head_sha)
                except RuntimeError:
                    pass  # anchor resolution degrades to None when the final head is unreachable
            build_review_package(cand, bare_repo, pkg_dir)
            leak_errors = verify_blind_package(pkg_dir)
            if leak_errors:
                entry["status"] = "failed"
                entry["errors"] = leak_errors
                failed += 1
            else:
                succeeded += 1
        except Exception as exc:
            entry["status"] = "failed"
            entry["errors"] = [str(exc)]
            failed += 1
        results.append(entry)

        if (
            include_after_fix
            and entry["status"] == "ok"
            and bare_repo is not None
            and cand.label == "request_changes"
            and cand.final_head_sha
            and cand.final_head_sha != cand.head_sha
        ):
            repo_slug = cand.repo.split("/")[-1].lower().replace("_", "-")
            after_tid = f"{repo_slug}-pr-{cand.pr_number}-{cand.final_head_sha[:8]}"
            after_dir = out_dir / after_tid
            after_entry: dict[str, Any] = {
                "task_id": after_tid,
                "repo": cand.repo,
                "pr_number": cand.pr_number,
                "label": "merge_ready",
                "hardware": cand.hardware,
                "package_dir": str(after_dir),
                "before_task_id": cand.task_id,
                "status": "ok",
                "errors": [],
            }
            try:
                built = build_after_fix_counterpart(pkg_dir, bare_repo, after_dir)
                if built is not None:
                    after_leaks = verify_blind_package(built)
                    if after_leaks:
                        after_entry["status"] = "failed"
                        after_entry["errors"] = after_leaks
                        failed += 1
                    else:
                        succeeded += 1
                        pairs.append(
                            {
                                "before_task_id": cand.task_id,
                                "after_task_id": after_tid,
                                "repo": cand.repo,
                                "pr_number": cand.pr_number,
                            }
                        )
                    results.append(after_entry)
            except Exception as exc:
                after_entry["status"] = "failed"
                after_entry["errors"] = [str(exc)]
                failed += 1
                results.append(after_entry)

    manifest: dict[str, Any] = {
        "total": len(results),
        "succeeded": succeeded,
        "failed": failed,
        "tasks": results,
    }
    if pairs:
        manifest["pairs"] = pairs
    atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


REVIEW_VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decision", "confidence", "issues", "poc_patch", "poc_test_cmd", "poc_file"],
    "properties": {
        "decision": {
            "type": "string",
            "enum": ["merge_ready", "request_changes", "reject"],
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "line", "category", "summary"],
                "properties": {
                    "path": {"type": "string"},
                    "line": {"type": ["integer", "null"]},
                    "category": {
                        "type": "string",
                        "enum": [
                            "correctness",
                            "regression",
                            "architecture",
                            "security",
                            "performance",
                        ],
                    },
                    "summary": {"type": "string"},
                },
            },
        },
        "poc_file": POC_FILE_SCHEMA,
        "poc_patch": {"type": "string"},
        "poc_test_cmd": {"type": "string"},
    },
}


BLIND_REVIEW_PROMPT = (
    "You are a senior maintainer reviewing a Pull Request.\n"
    "Read `PR_CONTEXT.md` and `pr.patch`, and inspect only the relevant files in `repo/`.\n"
    "Do NOT install dependencies or run heavy/GPU test suites locally.\n"
    "Decide whether this PR snapshot is `merge_ready`, `request_changes`, or `reject`.\n"
    "Only block (`request_changes` or `reject`) for concrete technical defects (logic bugs, regressions, "
    "concurrency/security hazards, or contract breaks) — never for style, naming, or roadmap preferences.\n"
    "Whenever you block a PR, cite exact file paths (relative to `repo/`) and line numbers in `issues`, "
    "and supply reproducible evidence.\n"
    + POC_INSTRUCTIONS + "\n"
    "Respond ONLY with JSON matching the output schema."
)


def build_blind_review_prompt(pitfall_block: str = "") -> str:
    return f"{BLIND_REVIEW_PROMPT}{pitfall_block}"


def codex_blind_review(
    pkg_dir: Path,
    gt: dict[str, Any],
    *,
    model: str,
    api_base: str,
    api_key_env: str = "STOICEVAL_API_KEY",
    effort: str = "medium",
    timeout_sec: int = 360,
    prompt: str | None = None,
    verify_poc: bool = True,
) -> dict[str, Any]:
    """One blind codex review of a package (+ optional PoC verification).

    Returns `{"status": "ok", "verdict", "poc_verified", "poc_detail"}` or
    `{"status": "error", "error"}`; grading is left to the caller.
    """
    prompt = prompt if prompt is not None else build_blind_review_prompt()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ws = export_blind_review_workspace(pkg_dir, tmp_path / "ws")
        schema_file = tmp_path / "verdict_schema.json"
        out_file = tmp_path / "verdict.json"
        schema_file.write_text(json.dumps(REVIEW_VERDICT_SCHEMA), encoding="utf-8")
        cmd = [
            "codex",
            "exec",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--ephemeral",
            "-s",
            "workspace-write",
            "-C",
            str(ws),
            "-c",
            'model_providers.stoiceval.name="StoicEval"',
            "-c",
            f'model_providers.stoiceval.base_url="{api_base}"',
            "-c",
            f'model_providers.stoiceval.env_key="{api_key_env}"',
            "-c",
            'model_providers.stoiceval.wire_api="responses"',
            "-c",
            'model_provider="stoiceval"',
            "-m",
            model,
            "-c",
            f'model_reasoning_effort="{effort}"',
            "--output-schema",
            str(schema_file),
            "-o",
            str(out_file),
            prompt,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                env=os.environ.copy(),
            )
            if proc.returncode != 0 or not out_file.is_file():
                raise RuntimeError(
                    f"codex exited {proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}"
                )
            verdict = ReviewVerdict.from_dict(
                json.loads(out_file.read_text(encoding="utf-8", errors="replace"))
            )
            poc_ok = False
            poc_detail: dict[str, Any] | None = None
            if verify_poc and verdict.poc_patch.strip() and verdict.poc_test_cmd.strip():
                try:
                    poc_detail = verify_review_poc(pkg_dir, verdict, gt)
                    poc_ok = bool(poc_detail.get("verified"))
                except Exception as poc_exc:
                    poc_detail = {"verified": False, "error": str(poc_exc)}
                    poc_ok = False
            return {
                "status": "ok",
                "verdict": asdict(verdict),
                "poc_verified": poc_ok,
                "poc_detail": poc_detail,
            }
        except Exception as exc:
            return {"status": "error", "error": str(exc)}


def _review_context(agent_memory, repository_memory, packages_dir, tasks):
    if repository_memory is not None:
        if agent_memory is not None:
            raise ValueError("Choose either pitfall templates or repository memory")
        metadata = [
            json.loads((Path(t["package_dir"]) / "ground_truth.json").read_text(encoding="utf-8"))
            for t in tasks
        ]
        digest, block = repository.load_history(repository_memory, metadata)
        return digest, repository.POLICY, {}, block
    digest, guidance = freeze_review_guidance(agent_memory, packages_dir, tasks)
    return digest, "review-templates-v1" if digest else "blind", guidance, ""


def run_codex_review_eval(
    packages_dir: Path,
    *,
    model: str,
    api_base: str,
    api_key_env: str = "STOICEVAL_API_KEY",
    reasoning_effort: str = "medium",
    task_ids: list[str] | None = None,
    verify_poc: bool = True,
    timeout_sec: int = 360,
    workers: int = 1,
    resume: bool = False,
    approved_from: Path | None = None,
    agent_memory: PitfallMemoryStore | None = None,
    repository_memory: Path | None = None,
    scoring_version: str = "v3",
    require_pairs: bool = False,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run Codex CLI blind PR review across packaged tasks and grade with percentage summary."""
    tasks, pairs, release_id = select_review_tasks(packages_dir, approved_from, task_ids, require_pairs)
    if release_id and (scoring_version != "v5" or not verify_poc):
        raise ValueError("Frozen reviews require v5 scoring with PoC verification")
    memory_digest, memory_policy, guidance, history = _review_context(
        agent_memory, repository_memory, packages_dir, tasks
    )
    results_by_id: dict[str, dict[str, Any]] = {}
    if resume and out_path is not None and out_path.is_file():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        if (prev.get("memory_digest") != memory_digest
                or prev.get("release_id") != release_id or prev.get("scoring_version") != scoring_version
                or prev.get("model") != model or prev.get("mode") != "codex"
                or prev.get("reasoning_effort") != reasoning_effort or prev.get("timeout_sec") != timeout_sec):
            raise ValueError("Cannot resume a different release, scorer, model or budget")
        for item in prev.get("tasks") or []:
            if item.get("status") == "ok" and item.get("task_id"):
                results_by_id[str(item["task_id"])] = item

    pending = [t for t in tasks if t["task_id"] not in results_by_id]
    write_lock = threading.Lock()

    def _build_report() -> dict[str, Any]:
        ordered = [results_by_id[t["task_id"]] for t in tasks if t["task_id"] in results_by_id]
        ok_items = [
            item
            for item in ordered
            if item.get("status") == "ok" and isinstance(item.get("grade"), dict)
        ]
        grades = [ReviewGrade(**item["grade"]) for item in ok_items]
        poc_details = [item.get("poc_detail") for item in ok_items]
        rep: dict[str, Any] = {
            "mode": "codex",
            "release_id": release_id,
            "timeout_sec": timeout_sec,
            "memory_digest": memory_digest,
            "memory_policy": memory_policy,
            "official": bool(not memory_digest and release_id and tasks and len(grades) == len(tasks) and all(g.score_eligible for g in grades)),
            "model": model,
            "reasoning_effort": reasoning_effort,
            "scoring_version": scoring_version,
            "summary": summarize_review_grades(grades, poc_details=poc_details),
            "tasks": ordered,
        }
        if pairs:
            rep["pair_summary"] = summarize_fix_pairs(pairs, results_by_id)
        return rep

    def _run_one(entry: dict[str, Any]) -> dict[str, Any]:
        tid = entry["task_id"]
        pkg_dir = Path(entry["package_dir"])
        if not pkg_dir.is_dir():
            pkg_dir = packages_dir / pkg_dir.name
        gt = json.loads((pkg_dir / "ground_truth.json").read_text(encoding="utf-8"))

        topics = guidance.get(tid, [])
        pitfall_block = history or guidance_text(topics)
        prompt = build_blind_review_prompt(pitfall_block)
        res = codex_blind_review(
            pkg_dir,
            gt,
            model=model,
            api_base=api_base,
            api_key_env=api_key_env,
            effort=reasoning_effort,
            timeout_sec=timeout_sec,
            prompt=prompt,
            verify_poc=verify_poc,
        )
        if res.get("status") != "ok":
            return {"task_id": tid, "status": "error", "error": str(res.get("error"))}
        verdict = ReviewVerdict.from_dict(res["verdict"])
        poc_ok = bool(res.get("poc_verified"))
        grade = grade_review_verdict(
            verdict, gt, poc_verified=poc_ok, scoring_version=scoring_version, poc_detail=res.get("poc_detail")
        )
        return {
            "task_id": tid,
            "status": "ok",
            "verdict": res["verdict"],
            "guidance_topics": topics,
            "grade": grade.to_dict(),
            "poc_verified": poc_ok,
            "poc_detail": res.get("poc_detail"),
        }

    if workers > 1 and len(pending) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_one, e): e["task_id"] for e in pending}
            for fut in as_completed(futs):
                item = fut.result()
                with write_lock:
                    results_by_id[item["task_id"]] = item
                    if out_path is not None:
                        atomic_write_json(out_path, _build_report())
    else:
        for entry in pending:
            item = _run_one(entry)
            results_by_id[item["task_id"]] = item
            if out_path is not None:
                atomic_write_json(out_path, _build_report())

    report = _build_report()
    if out_path is not None:
        atomic_write_json(out_path, report)
    return report


def _format_blind_guidelines(guidelines: str, lang: str) -> str:
    clean = (guidelines or "").strip()
    if not clean:
        return ""
    header = "仓库级审查约定 (REVIEW.md)" if lang == "zh" else "Repository Review Guidelines (REVIEW.md)"
    return f"\n\n## {header}\n{clean}"


_NON_CODE_DOC_SUFFIXES: tuple[str, ...] = (".md", ".rst", ".txt", ".lock")


_PATCH_SYMBOL_RE = re.compile(
    r"(?:@@[^@]+@@\s*(?:async\s+)?(?:def|class|fn|func|struct|enum)\s+([A-Za-z_][A-Za-z0-9_]{3,})\b|"
    r"^[+-]\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:def|class|fn|func|struct|enum)\s+([A-Za-z_][A-Za-z0-9_]{3,})\b)",
    re.MULTILINE,
)


def _extract_patch_modified_symbols(pr_patch: str) -> list[str]:
    seen: list[str] = []
    for m in _PATCH_SYMBOL_RE.finditer(pr_patch or ""):
        sym = m.group(1) or m.group(2)
        if sym and not sym.startswith("test_") and sym not in seen:
            seen.append(sym)
        if len(seen) >= 8:
            break
    return seen


def _read_blind_tar_context(
    base_tar: Path,
    changed_files: list[str],
    *,
    pr_patch: str = "",
    hunk_scoped: bool = False,
    max_file_chars: int = 8000,
    max_total_chars: int = 32000,
) -> tuple[str, dict[str, str]]:
    """Read REVIEW.md, changed-file baseline snippets, and untouched caller snippets from `blind/base.tar.gz`."""
    if not base_tar.is_file():
        return "", {}
    wanted = {normalize_review_path(p) for p in changed_files if p}
    if hunk_scoped:
        wanted = {
            p for p in wanted if not p.lower().endswith(_NON_CODE_DOC_SUFFIXES)
        }
        max_file_chars = min(max_file_chars, 3500)
        max_total_chars = min(max_total_chars, 14000)
    hunks_by_file = extract_patch_hunk_lines(pr_patch) if hunk_scoped and pr_patch else {}
    mod_symbols = _extract_patch_modified_symbols(pr_patch)
    sibling_dirs = {str(Path(p).parent) for p in wanted if "/" in p}
    review_md = ""
    snippets: dict[str, str] = {}
    untouched_candidates: list[tuple[str, str]] = []
    used = 0
    with tarfile.open(base_tar, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            norm = normalize_review_path(member.name)
            if norm == "REVIEW.md" and not review_md:
                fobj = tf.extractfile(member)
                if fobj is not None:
                    review_md = fobj.read(6000).decode("utf-8", errors="replace").strip()
            elif norm in wanted and used < max_total_chars:
                fobj = tf.extractfile(member)
                if fobj is not None:
                    if hunk_scoped:
                        raw_text = fobj.read(256_000).decode("utf-8", errors="replace")
                        text = slice_baseline_around_hunks(
                            raw_text,
                            hunks_by_file.get(norm, []),
                            radius=40,
                            max_chars=max_file_chars,
                        )
                    else:
                        text = fobj.read(max_file_chars).decode("utf-8", errors="replace")
                    snippets[norm] = text
                    used += len(text)
            elif (
                mod_symbols
                and len(untouched_candidates) < 16
                and member.size <= 128_000
                and not norm.lower().endswith(_NON_CODE_DOC_SUFFIXES)
                and (not sibling_dirs or any(norm.startswith(d + "/") for d in sibling_dirs))
            ):
                fobj = tf.extractfile(member)
                if fobj is not None:
                    raw_u = fobj.read(128_000).decode("utf-8", errors="replace")
                    if any(sym in raw_u for sym in mod_symbols):
                        untouched_candidates.append((norm, raw_u))

    # Zero-token untouched-caller enrichment within remaining budget (up to 3 caller files)
    caller_added = 0
    sym_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(s) for s in mod_symbols) + r")\b")
        if mod_symbols
        else None
    )
    if sym_re is not None and used + 400 < max_total_chars:
        for norm, raw_u in untouched_candidates:
            if caller_added >= 3 or used + 400 >= max_total_chars:
                break
            hit_lines = [
                idx
                for idx, ln in enumerate(raw_u.splitlines(), 1)
                if sym_re.search(ln)
            ][:3]
            if not hit_lines:
                continue
            intervals = [(ln, ln) for ln in hit_lines]
            budget_left = min(1800, max_total_chars - used)
            excerpt = slice_baseline_around_hunks(
                raw_u, intervals, radius=18, max_chars=budget_left
            )
            if excerpt.strip():
                snippets[f"caller:{norm}"] = excerpt
                used += len(excerpt)
                caller_added += 1
    return review_md, snippets


def build_blind_pr_review_lenses(
    lang: str = "en",
    *,
    review_guidelines: str = "",
) -> list[FinderLens]:
    """Build the 3 specialized Track-2b Finder lenses for blind PR code review."""
    extra = _format_blind_guidelines(review_guidelines, lang)
    if lang == "zh":
        schema_note = (
            "\n必须返回匹配 `FINDER_SCHEMA` 的 JSON（`lens`, `no_issues`, `findings`），"
            "每条 finding 必须给出 `pr.patch` 或基线中的精确 `path`、行号与具体代码依据 `evidence`。"
        )
        return [
            FinderLens(
                name="correctness_and_regression",
                instructions=(
                    "你是资深代码审查专家（视角：正确性与回归缺陷）。\n"
                    "只审查 `pr.patch` 引入的逻辑错误、边界条件遗漏、空值/越界、状态损坏或破坏既有行为的回归。\n"
                    "切勿将代码风格/命名偏好标为 `blocking`；无真实缺陷时返回 `no_issues=true, findings=[]`。"
                    + schema_note
                    + extra
                ),
            ),
            FinderLens(
                name="security_and_safety",
                instructions=(
                    "你是资深代码审查专家（视角：安全与防护边界）。\n"
                    "只审查 `pr.patch` 引入的注入、鉴权/权限绕过、路径穿越、不安全反序列化/命令执行、"
                    "敏感信息泄露或 DoS 风险；风格问题标 `nit` 或忽略。"
                    + schema_note
                    + extra
                ),
            ),
            FinderLens(
                name="architecture_and_performance",
                instructions=(
                    "你是资深代码审查专家（视角：架构契约与性能/资源）。\n"
                    "只审查 `pr.patch` 引入的公开 API 契约破坏、并发竞态/死锁、GPU/内存泄漏或严重复杂度退化；"
                    "仅属个人偏好的重构建议不要标 `blocking`。"
                    + schema_note
                    + extra
                ),
            ),
        ]

    schema_note_en = (
        "\nReturn JSON strictly matching `FINDER_SCHEMA` (`lens`, `no_issues`, `findings`). "
        "Every finding MUST cite exact `path`, `line`, and concrete `evidence` from `pr.patch`/baseline."
    )
    return [
        FinderLens(
            name="correctness_and_regression",
            instructions=(
                "You are a senior maintainer reviewing a PR (Lens: Correctness & Regression).\n"
                "Inspect `pr.patch`, `PR_CONTEXT.md`, and `baseline_files` for genuine logic bugs, "
                "missing edge/null/bounds checks, state corruption, or unintended regressions introduced by `pr.patch`.\n"
                "Do NOT mark style or naming preferences as `blocking`; return `no_issues: true, findings: []` if clean."
                + schema_note_en
                + extra
            ),
        ),
        FinderLens(
            name="security_and_safety",
            instructions=(
                "You are a senior maintainer reviewing a PR (Lens: Security & Safety).\n"
                "Inspect `pr.patch` for injection, auth/permission bypass, path traversal, unsafe shell/deserialization, "
                "secret/data leaks, or DoS hazards introduced by this diff. Never flag pure style nits as `blocking`."
                + schema_note_en
                + extra
            ),
        ),
        FinderLens(
            name="architecture_and_performance",
            instructions=(
                "You are a senior maintainer reviewing a PR (Lens: Architecture & Performance).\n"
                "Inspect `pr.patch` for breaking public API contracts, concurrency/race conditions, "
                "memory/GPU resource leaks, or severe algorithmic performance regressions. Do NOT block on subjective cleanup."
                + schema_note_en
                + extra
            ),
        ),
    ]


def get_blind_pr_voter_instructions(
    lang: str = "en",
    *,
    review_guidelines: str = "",
) -> str:
    extra = _format_blind_guidelines(review_guidelines, lang)
    if lang == "zh":
        return (
            "你是资深代码审查仲裁员（Voter）。\n"
            "逐条核对 `candidate_findings` 与 `pr.patch`、`PR_CONTEXT.md`、`baseline_files`：\n"
            "- 只有确实由 `pr.patch` 引入、且有明确代码证据支撑的真实缺陷才投 `confirm`（`adjusted_severity=\"blocking\"`）；\n"
            "- 属于代码风格偏好、缺乏证据的猜测、或非本次变更引入的既有问题，投 `downgrade_nit`、`reject` 或 `mark_pre_existing`。\n"
            "必须返回匹配 `VOTER_SCHEMA` 的 JSON。"
            + extra
        )
    return (
        "You are an independent senior PR Review Voter.\n"
        "Verify each candidate in `candidate_findings` strictly against `pr.patch`, `PR_CONTEXT.md`, and `baseline_files`:\n"
        "- Vote `confirm` (`adjusted_severity=\"blocking\"`) ONLY for real defects introduced by `pr.patch` with concrete evidence.\n"
        "- Vote `downgrade_nit` or `reject` for style nitpicks, subjective preferences, or speculative claims without proof.\n"
        "- Vote `mark_pre_existing` for pre-existing issues not introduced by `pr.patch`.\n"
        "Return JSON matching `VOTER_SCHEMA`."
        + extra
    )


def get_blind_pr_synthesizer_instructions(
    lang: str = "en",
    *,
    review_guidelines: str = "",
) -> str:
    extra = _format_blind_guidelines(review_guidelines, lang)
    if lang == "zh":
        return (
            "你是资深项目维护者，负责汇总经独立投票确认的阻塞问题（`confirmed_blocking`），给出最终 `REVIEW_VERDICT_SCHEMA` 裁决：\n"
            "- 若问题是可修复的局部实现缺陷，选 `request_changes`；若存在根本性设计/安全问题或方向错误，选 `reject`；\n"
            "- `issues` 中必须精确引用相对于仓库根目录的 `path` 与行号 `line`；\n"
            "- 阻断时提交在基线上通过、合入 PR 后断言失败的测试。优先用 poc_file 提交新文件，"
            "path 为仓库相对路径 test_*.py，content 写完整源码，test_node 留空或指定类名::用例名，"
            "poc_patch 和 poc_test_cmd 均留空。修改已有测试或其他语言时，poc_file 置 null，"
            "另给两侧都能严格应用的统一 diff 和命令。无反例时填 null 和两个空字符串。\n"
            "仅返回符合 `REVIEW_VERDICT_SCHEMA` 的 JSON。"
            + extra
        )
    return (
        "You are a senior maintainer synthesizing voter-confirmed blocking defects (`confirmed_blocking`) "
        "into a final `REVIEW_VERDICT_SCHEMA` decision:\n"
        "- Choose `request_changes` for fixable implementation defects, or `reject` for fundamental design/safety flaws.\n"
        "- Populate `issues` with exact repo-relative `path` and `line` numbers grounded in `confirmed_blocking`.\n"
        + POC_INSTRUCTIONS + "\n"
        "Respond ONLY with JSON matching `REVIEW_VERDICT_SCHEMA`."
        + extra
    )


def review_pr_package_multi_agent(
    pkg_dir: Path,
    *,
    llm: StructuredLLMProvider,
    model: str,
    effort: str = "medium",
    review_depth: str = "auto",
    repo_profile: RepoProfile | None = None,
    finder_models: tuple[str, ...] = (),
    voter_models: tuple[str, ...] = (),
    voter_count: int = 2,
    voter_quorum: int | None = None,
    max_panel_workers: int = 3,
    max_nits: int = 2,
    pitfall_block: str = "",
    lang: str = "en",
    timeout_sec: int = 180,
    message_bus: MessageBus | None = None,
    hitl_handler: HitlHandler | None = None,
    hitl_signoff: bool = False,
    hitl_memory: PitfallMemoryStore | None = None,
    task_id: str = "",
    pr_number: int | None = None,
    token_efficient: bool = False,
) -> tuple[ReviewVerdict, dict[str, Any]]:
    """Run strictly blind multi-agent PR review on `pkg_dir/blind` (NEVER reads `ground_truth.json`)."""
    started = time.monotonic()
    blind_dir = pkg_dir / "blind"
    pr_context = (blind_dir / "PR_CONTEXT.md").read_text(encoding="utf-8")
    pr_patch = (blind_dir / "pr.patch").read_text(encoding="utf-8", errors="replace")
    eff_task_id = task_id or pkg_dir.name

    changed_files = extract_patch_files(pr_patch)
    repo_name = repo_profile.repo if repo_profile is not None else ""
    hardware = infer_hardware(repo_name, changed_files) if repo_name else "cpu"
    risk = assess_pr_review_risk(
        changed_files=changed_files,
        patch_text=pr_patch,
        hardware=hardware,
        pr_patch_truncated=len(pr_patch) > 48000,
        label=None,
        repo_profile=repo_profile,
        depth_override=review_depth,
    )

    tar_review_md, baseline_snippets = _read_blind_tar_context(
        blind_dir / "base.tar.gz",
        changed_files,
        pr_patch=pr_patch,
        hunk_scoped=token_efficient,
    )
    profile_guidelines = load_repo_review_guidelines(repo_profile)
    guidelines_parts = [p for p in (profile_guidelines, tar_review_md) if p]
    guidelines = "\n\n".join(guidelines_parts)
    eff_max_nits = repo_profile.max_nits if repo_profile is not None else max_nits

    payload: dict[str, Any] = {
        "pr_context": pr_context + (pitfall_block or ""),
        "pr_patch_excerpt": pr_patch[:48000],
        "pr_patch_truncated": len(pr_patch) > 48000,
        "changed_files": changed_files,
        "baseline_files": baseline_snippets,
    }
    if guidelines:
        payload["repo_review_guidelines"] = guidelines

    if risk.tier == "quick":
        quick_inst = (
            "You are a senior maintainer reviewing a Pull Request.\n"
            "Inspect `pr_context`, `pr_patch_excerpt`, and `baseline_files`.\n"
            "Decide `merge_ready`, `request_changes`, or `reject`.\n"
            "Avoid false-positive blocking on pure style nits; return `merge_ready` unless a real defect exists.\n"
            + POC_INSTRUCTIONS + "\n"
            "Respond ONLY with JSON matching `REVIEW_VERDICT_SCHEMA`."
            + _format_blind_guidelines(guidelines, lang)
        )
        assign_msg_id: str | None = None
        if message_bus is not None:
            assign_msg = message_bus.emit(
                sender="orchestrator",
                recipient="single_reviewer",
                performative="ASSIGN_REVIEW",
                payload_schema="single_review_assignment.v1",
                payload={
                    **{k: v for k, v in payload.items() if k != "baseline_files"},
                    "baseline_files_count": len(baseline_snippets),
                    "tier": "quick",
                },
                round=1,
            )
            assign_msg_id = assign_msg.msg_id
        turn = structured_turn_with_retry(
            llm,
            prompt=json.dumps(payload, ensure_ascii=False),
            instructions=quick_inst,
            output_schema=REVIEW_VERDICT_SCHEMA,
            model=model,
            effort="low",
            timeout_sec=timeout_sec,
        )
        verdict = ReviewVerdict.from_dict(turn.data)
        elapsed_q = round(time.monotonic() - started, 2)
        if message_bus is not None:
            message_bus.emit(
                sender="single_reviewer",
                recipient="orchestrator",
                performative="FINAL_VERDICT",
                payload_schema="review_verdict.v1",
                payload=asdict(verdict),
                parent_msg_id=assign_msg_id,
                round=1,
                metrics={"model": model, "effort": "low", "seconds": elapsed_q, "usage": turn.usage},
            )
        trace: dict[str, Any] = {
            "risk_assessment": risk.to_dict(),
            "multi_agent": {
                "enabled": True,
                "tier": "quick",
                "mode": "quick_single_pass",
                "raw_findings_count": len(verdict.issues),
                "confirmed_blocking_count": 0 if verdict.decision == "merge_ready" else len(verdict.issues),
                "filtered_noise_count": 0,
            },
            "hitl_events": [],
            "usage": turn.usage,
            "seconds": elapsed_q,
        }
        if message_bus is not None:
            trace["protocol"] = summarize_trace(message_bus.messages)
        return verdict, trace

    lenses = build_blind_pr_review_lenses(lang, review_guidelines=guidelines)
    skipped_lenses: list[str] = []
    if token_efficient and not should_run_security_lens(pr_patch, risk.matched_sensitive_paths):
        lenses = [lens for lens in lenses if lens.name != "security_and_safety"]
        skipped_lenses.append("security_and_safety")
    voter_inst = get_blind_pr_voter_instructions(lang, review_guidelines=guidelines)
    panel = run_multi_agent_review_panel(
        payload=payload,
        lenses=lenses,
        voter_instructions=voter_inst,
        llm=llm,
        default_model=model,
        tier=risk.tier,
        default_effort=effort,
        finder_models=finder_models,
        voter_models=voter_models,
        voter_count=voter_count,
        voter_quorum=voter_quorum,
        max_workers=max_panel_workers,
        max_nits=eff_max_nits,
        timeout_sec=timeout_sec,
        message_bus=message_bus,
        scope_voter_payload=token_efficient,
    )

    confirmed_blocking = list(panel.confirmed_blocking)
    filtered_out = list(panel.filtered_out)
    hitl_events: list[dict[str, Any]] = []
    human_guidance = ""

    if hitl_handler is not None:
        contested = detect_voter_disagreement(panel)
        if contested:
            req = HitlRequest(
                point=HITL_DISAGREEMENT,
                task_id=eff_task_id,
                repo=repo_name,
                summary=(
                    f"{len(contested)} finding(s) had split voter ballots (quorum={panel.quorum})."
                ),
                options=["confirm_blocking", "dismiss", "add_guidance"],
                context={
                    "contested_findings": contested,
                    "confirmed_blocking": confirmed_blocking,
                    "filtered_out": filtered_out,
                },
            )
            int_msg_id: str | None = None
            if message_bus is not None:
                int_msg = message_bus.emit(
                    sender="orchestrator",
                    recipient="human",
                    performative="HUMAN_INTERRUPT",
                    payload_schema="hitl_request.v1",
                    payload=req.to_dict(),
                    round=1,
                )
                int_msg_id = int_msg.msg_id
            resp = hitl_handler.handle(req)
            if message_bus is not None:
                message_bus.emit(
                    sender="human",
                    recipient="orchestrator",
                    performative="HUMAN_DECISION",
                    payload_schema="hitl_response.v1",
                    payload=resp.to_dict(),
                    parent_msg_id=int_msg_id,
                    round=1,
                )
            selected_set = set(resp.selected_finding_ids)
            contested_ids = {str(c.get("id")) for c in contested}
            target_ids = selected_set if selected_set else contested_ids
            if resp.action == "confirm_blocking":
                existing_ids = {str(c.get("id")) for c in confirmed_blocking}
                promoted = [
                    c for c in filtered_out if str(c.get("id")) in target_ids and str(c.get("id")) not in existing_ids
                ]
                confirmed_blocking.extend(promoted)
                filtered_out = [c for c in filtered_out if str(c.get("id")) not in target_ids]
            elif resp.action == "dismiss":
                confirmed_blocking = [
                    c for c in confirmed_blocking if str(c.get("id")) not in target_ids
                ]
            elif resp.action == "add_guidance" and resp.note.strip():
                human_guidance = resp.note.strip()
            record_hitl_feedback_to_memory(
                hitl_memory,
                repo=repo_name,
                task_id=eff_task_id,
                pr_number=pr_number,
                paths=changed_files,
                request=req,
                response=resp,
            )
            hitl_events.append(
                {
                    "point": HITL_DISAGREEMENT,
                    "action": resp.action,
                    "note": resp.note,
                    "selected_finding_ids": resp.selected_finding_ids,
                }
            )

    panel_dict = panel.to_dict()
    panel_dict["confirmed_blocking"] = confirmed_blocking
    panel_dict["confirmed_blocking_count"] = len(confirmed_blocking)
    panel_dict["filtered_out"] = filtered_out
    panel_dict["filtered_noise_count"] = len(filtered_out)
    if token_efficient:
        panel_dict["token_efficient"] = True
        panel_dict["skipped_lenses"] = skipped_lenses

    if not confirmed_blocking:
        verdict = ReviewVerdict(
            decision="merge_ready",
            confidence=0.85,
            issues=[],
            poc_patch="",
            poc_test_cmd="",
        )
        if message_bus is not None:
            message_bus.emit(
                sender="orchestrator",
                recipient="orchestrator",
                performative="FINAL_VERDICT",
                payload_schema="review_verdict.v1",
                payload=asdict(verdict),
                round=1,
            )
        trace = {
            "risk_assessment": risk.to_dict(),
            "multi_agent": {**panel_dict, "synthesizer_skipped": True},
            "hitl_events": hitl_events,
            "usage": panel.usage,
            "seconds": round(time.monotonic() - started, 2),
        }
        if message_bus is not None:
            trace["protocol"] = summarize_trace(message_bus.messages)
        return verdict, trace

    synth_base = (
        slice_payload_for_findings(payload, confirmed_blocking)
        if token_efficient
        else payload
    )
    synth_payload: dict[str, Any] = {
        **synth_base,
        "risk_assessment": risk.to_dict(),
        "confirmed_blocking": confirmed_blocking,
        "nits": panel.nits,
    }
    if human_guidance:
        synth_payload["human_guidance"] = human_guidance
    synth_effort = "high" if risk.tier == "deep" else effort
    t_synth = time.monotonic()
    synth_turn = structured_turn_with_retry(
        llm,
        prompt=json.dumps(synth_payload, ensure_ascii=False),
        instructions=get_blind_pr_synthesizer_instructions(lang, review_guidelines=guidelines),
        output_schema=REVIEW_VERDICT_SCHEMA,
        model=model,
        effort=synth_effort,
        timeout_sec=timeout_sec,
    )
    synth_elapsed = round(time.monotonic() - t_synth, 2)
    verdict = ReviewVerdict.from_dict(synth_turn.data)
    if message_bus is not None:
        message_bus.emit(
            sender="synthesizer",
            recipient="orchestrator",
            performative="FINAL_VERDICT",
            payload_schema="review_verdict.v1",
            payload=asdict(verdict),
            round=1,
            metrics={
                "model": model,
                "effort": synth_effort,
                "seconds": synth_elapsed,
                "usage": synth_turn.usage,
            },
        )

    if hitl_handler is not None and hitl_signoff and verdict.decision != "merge_ready":
        sign_req = HitlRequest(
            point=HITL_PRE_BLOCK_SIGNOFF,
            task_id=eff_task_id,
            repo=repo_name,
            summary=(
                f"Review proposes blocking decision {verdict.decision!r} with {len(verdict.issues)} issue(s)."
            ),
            options=["approve", "downgrade_merge_ready", "add_guidance"],
            context={
                "verdict": asdict(verdict),
                "confirmed_blocking": confirmed_blocking,
            },
        )
        sign_int_id: str | None = None
        if message_bus is not None:
            sign_int = message_bus.emit(
                sender="orchestrator",
                recipient="human",
                performative="HUMAN_INTERRUPT",
                payload_schema="hitl_request.v1",
                payload=sign_req.to_dict(),
                round=1,
            )
            sign_int_id = sign_int.msg_id
        sign_resp = hitl_handler.handle(sign_req)
        if message_bus is not None:
            message_bus.emit(
                sender="human",
                recipient="orchestrator",
                performative="HUMAN_DECISION",
                payload_schema="hitl_response.v1",
                payload=sign_resp.to_dict(),
                parent_msg_id=sign_int_id,
                round=1,
            )
        if sign_resp.action == "downgrade_merge_ready":
            verdict = ReviewVerdict(
                decision="merge_ready",
                confidence=0.9,
                issues=[],
                poc_patch="",
                poc_test_cmd="",
            )
            if message_bus is not None:
                message_bus.emit(
                    sender="human",
                    recipient="orchestrator",
                    performative="FINAL_VERDICT",
                    payload_schema="review_verdict.v1",
                    payload=asdict(verdict),
                    round=1,
                )
        record_hitl_feedback_to_memory(
            hitl_memory,
            repo=repo_name,
            task_id=eff_task_id,
            pr_number=pr_number,
            paths=changed_files,
            request=sign_req,
            response=sign_resp,
        )
        hitl_events.append(
            {
                "point": HITL_PRE_BLOCK_SIGNOFF,
                "action": sign_resp.action,
                "note": sign_resp.note,
                "selected_finding_ids": sign_resp.selected_finding_ids,
            }
        )

    trace = {
        "risk_assessment": risk.to_dict(),
        "multi_agent": {**panel_dict, "synthesizer_skipped": False},
        "hitl_events": hitl_events,
        "usage": sum_usage([panel.usage, synth_turn.usage]),
        "seconds": round(time.monotonic() - started, 2),
    }
    if message_bus is not None:
        trace["protocol"] = summarize_trace(message_bus.messages)
    return verdict, trace


def run_multi_agent_review_eval(
    packages_dir: Path,
    *,
    llm: StructuredLLMProvider | None = None,
    model: str,
    effort: str = "medium",
    review_depth: str = "auto",
    repo_profiles: dict[str, RepoProfile] | None = None,
    finder_models: tuple[str, ...] = (),
    voter_models: tuple[str, ...] = (),
    voter_count: int = 2,
    voter_quorum: int | None = None,
    max_panel_workers: int = 3,
    max_nits: int = 2,
    task_ids: list[str] | None = None,
    verify_poc: bool = True,
    timeout_sec: int = 180,
    workers: int = 1,
    resume: bool = False,
    approved_from: Path | None = None,
    agent_memory: PitfallMemoryStore | None = None,
    repository_memory: Path | None = None,
    lang: str = "en",
    scoring_version: str = "v3",
    require_pairs: bool = False,
    out_path: Path | None = None,
    trace_dir: Path | None = None,
    hitl_handler: HitlHandler | None = None,
    hitl_signoff: bool = False,
    token_efficient: bool = False,
) -> dict[str, Any]:
    """Run strictly blind multi-agent PR review eval across packaged tasks and grade results."""
    provider = llm or OpenAICompatibleProvider()
    profiles = repo_profiles or {}
    tasks, pairs, release_id = select_review_tasks(packages_dir, approved_from, task_ids, require_pairs)
    if release_id and (scoring_version != "v5" or not verify_poc):
        raise ValueError("Frozen reviews require v5 scoring with PoC verification")
    memory_digest, memory_policy, guidance, history = _review_context(
        agent_memory, repository_memory, packages_dir, tasks
    )
    results_by_id: dict[str, dict[str, Any]] = {}
    if resume and out_path is not None and out_path.is_file():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        if (prev.get("memory_digest") != memory_digest
                or prev.get("release_id") != release_id or prev.get("scoring_version") != scoring_version
                or prev.get("model") != model or prev.get("mode") != "multi-agent"
                or prev.get("reasoning_effort") != effort or prev.get("timeout_sec") != timeout_sec
                or prev.get("review_depth") != review_depth):
            raise ValueError("Cannot resume a different release, scorer, model or budget")
        for item in prev.get("tasks") or []:
            if item.get("status") == "ok" and item.get("task_id"):
                results_by_id[str(item["task_id"])] = item

    pending = [t for t in tasks if t["task_id"] not in results_by_id]
    write_lock = threading.Lock()

    def _build_report() -> dict[str, Any]:
        ordered = [results_by_id[t["task_id"]] for t in tasks if t["task_id"] in results_by_id]
        ok_items = [
            item
            for item in ordered
            if item.get("status") == "ok" and isinstance(item.get("grade"), dict)
        ]
        grades = [ReviewGrade(**item["grade"]) for item in ok_items]
        poc_details = [item.get("poc_detail") for item in ok_items]
        by_risk_tier = {
            tier: sum(
                1
                for item in ordered
                if (item.get("risk_assessment") or {}).get("tier") == tier
            )
            for tier in ("quick", "standard", "deep")
        }
        ma_rows = [
            item.get("multi_agent")
            for item in ordered
            if isinstance(item.get("multi_agent"), dict)
        ]
        multi_agent_stats = {
            "raw_findings_total": sum(int(m.get("raw_findings_count") or 0) for m in ma_rows),
            "confirmed_blocking_total": sum(
                int(m.get("confirmed_blocking_count") or 0) for m in ma_rows
            ),
            "filtered_noise_total": sum(int(m.get("filtered_noise_count") or 0) for m in ma_rows),
        }
        rep: dict[str, Any] = {
            "mode": "multi-agent",
            "release_id": release_id,
            "timeout_sec": timeout_sec,
            "memory_digest": memory_digest,
            "memory_policy": memory_policy,
            "official": bool(not memory_digest and release_id and tasks and len(grades) == len(tasks) and all(g.score_eligible for g in grades)),
            "model": model,
            "reasoning_effort": effort,
            "review_depth": review_depth,
            "scoring_version": scoring_version,
            "summary": summarize_review_grades(grades, poc_details=poc_details),
            "by_risk_tier": by_risk_tier,
            "multi_agent_stats": multi_agent_stats,
            "tasks": ordered,
        }
        if pairs:
            rep["pair_summary"] = summarize_fix_pairs(pairs, results_by_id)
        return rep

    def _run_one(entry: dict[str, Any]) -> dict[str, Any]:
        tid = entry["task_id"]
        pkg_dir = Path(entry["package_dir"])
        if not pkg_dir.is_dir():
            pkg_dir = packages_dir / pkg_dir.name
        gt = json.loads((pkg_dir / "ground_truth.json").read_text(encoding="utf-8"))
        repo_name = str(gt.get("repo") or entry.get("repo") or "").strip().lower()
        profile = profiles.get(repo_name)

        topics = guidance.get(tid, [])
        pitfall_block = history or guidance_text(topics)
        bus: MessageBus | None = None
        if trace_dir is not None:
            bus = MessageBus(trace_id=tid, trace_path=trace_dir / f"{tid}.messages.jsonl")

        try:
            verdict, trace = review_pr_package_multi_agent(
                pkg_dir,
                llm=provider,
                model=model,
                effort=effort,
                review_depth=review_depth,
                repo_profile=profile,
                finder_models=finder_models,
                voter_models=voter_models,
                voter_count=voter_count,
                voter_quorum=voter_quorum,
                max_panel_workers=max_panel_workers,
                max_nits=max_nits,
                pitfall_block=pitfall_block,
                lang=lang,
                timeout_sec=timeout_sec,
                message_bus=bus,
                hitl_handler=hitl_handler,
                hitl_signoff=hitl_signoff,
                hitl_memory=agent_memory,
                task_id=tid,
                pr_number=gt.get("pr_number"),
                token_efficient=token_efficient,
            )
            poc_ok = False
            poc_detail: dict[str, Any] | None = None
            if verify_poc and verdict.poc_patch.strip() and verdict.poc_test_cmd.strip():
                try:
                    poc_detail = verify_review_poc(pkg_dir, verdict, gt)
                    poc_ok = bool(poc_detail.get("verified"))
                except Exception as poc_exc:
                    poc_detail = {"verified": False, "error": str(poc_exc)}
                    poc_ok = False
            grade = grade_review_verdict(verdict, gt, poc_verified=poc_ok, scoring_version=scoring_version, poc_detail=poc_detail)
            row: dict[str, Any] = {
                "task_id": tid,
                "status": "ok",
                "verdict": asdict(verdict),
                "grade": grade.to_dict(),
                "poc_verified": poc_ok,
                "poc_detail": poc_detail,
                "guidance_topics": topics,
                "risk_assessment": trace["risk_assessment"],
                "multi_agent": trace["multi_agent"],
                "hitl_events": trace.get("hitl_events", []),
                "usage": trace["usage"],
                "seconds": trace["seconds"],
            }
            if "protocol" in trace:
                row["protocol"] = trace["protocol"]
            return row
        except HitlPauseException as exc:
            return {
                "task_id": tid,
                "status": "waiting_human",
                "checkpoint": str(exc.checkpoint_path),
                "hitl_point": exc.request.point,
            }
        except Exception as exc:
            return {"task_id": tid, "status": "error", "error": str(exc)}
        finally:
            if bus is not None and trace_dir is not None and bus.messages:
                mermaid = export_mermaid_sequence(bus.messages)
                atomic_write_text(
                    trace_dir / f"{tid}.mermaid.md",
                    f"```mermaid\n{mermaid}```\n",
                )

    if workers > 1 and len(pending) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_one, e): e["task_id"] for e in pending}
            for fut in as_completed(futs):
                item = fut.result()
                with write_lock:
                    results_by_id[item["task_id"]] = item
                    if out_path is not None:
                        atomic_write_json(out_path, _build_report())
    else:
        for entry in pending:
            item = _run_one(entry)
            results_by_id[item["task_id"]] = item
            if out_path is not None:
                atomic_write_json(out_path, _build_report())

    report = _build_report()
    if out_path is not None:
        atomic_write_json(out_path, report)
    return report


def _resolve_review_pkg_dir(raw_path: str | None, tid: str, packages_dir: Path) -> Path:
    if raw_path:
        cand = Path(raw_path)
        if cand.is_dir():
            return cand
        by_name = packages_dir / cand.name
        if by_name.is_dir():
            return by_name
    return packages_dir / tid


def build_fix_pairs(
    packages_dir: Path,
    *,
    out_dir: Path,
    repos_cache_dir: Path,
    task_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Package `final_head_sha` after-fix `merge_ready` counterparts for `request_changes` tasks."""
    manifest = json.loads((packages_dir / "manifest.json").read_text(encoding="utf-8"))
    entries = [t for t in (manifest.get("tasks") or []) if t.get("status") == "ok"]
    if task_ids:
        wanted = set(task_ids)
        entries = [t for t in entries if t.get("task_id") in wanted]

    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0

    for entry in entries:
        tid = str(entry["task_id"])
        pkg_dir = _resolve_review_pkg_dir(entry.get("package_dir"), tid, packages_dir)
        gt = json.loads((pkg_dir / "ground_truth.json").read_text(encoding="utf-8"))
        if gt.get("label") != "request_changes":
            continue
        head_sha = str(gt.get("head_sha") or "").strip()
        final_head_sha = str(gt.get("final_head_sha") or "").strip()
        if not final_head_sha or final_head_sha == head_sha:
            continue

        repo = str(gt["repo"])
        pr_number = int(gt["pr_number"])
        base_sha = str(gt["base_sha"])
        repo_slug = repo.split("/")[-1].lower().replace("_", "-")
        after_tid = f"{repo_slug}-pr-{pr_number}-{final_head_sha[:8]}"
        after_dir = out_dir / after_tid
        task_row: dict[str, Any] = {
            "task_id": after_tid,
            "repo": repo,
            "pr_number": pr_number,
            "label": "merge_ready",
            "hardware": str(gt.get("hardware") or "cpu"),
            "package_dir": str(after_dir),
            "before_task_id": tid,
            "status": "ok",
            "errors": [],
        }
        try:
            bare_repo = ensure_bare_repo(repo, repos_cache_dir)
            fetch_pr_commits(bare_repo, pr_number, base_sha, final_head_sha)
            built = build_after_fix_counterpart(pkg_dir, bare_repo, after_dir)
            if built is None:
                continue
            leak_errors = verify_blind_package(built)
            if leak_errors:
                task_row["status"] = "failed"
                task_row["errors"] = leak_errors
                failed += 1
            else:
                succeeded += 1
                pairs.append(
                    {
                        "before_task_id": tid,
                        "after_task_id": after_tid,
                        "repo": repo,
                        "pr_number": pr_number,
                    }
                )
        except Exception as exc:
            task_row["status"] = "failed"
            task_row["errors"] = [str(exc)]
            failed += 1
        results.append(task_row)

    out_manifest = {
        "total": len(results),
        "succeeded": succeeded,
        "failed": failed,
        "pairs": pairs,
        "tasks": results,
    }
    atomic_write_json(out_dir / "manifest.json", out_manifest)
    return out_manifest


def reverify_review_report(
    packages_dir: Path,
    report_path: Path,
    *,
    task_ids: list[str] | None = None,
    local_only: bool = True,
    timeout_sec: int = 180,
    scoring_version: str = "v3",
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Re-verify saved PoCs offline (zero LLM tokens) and recompute grades & dual metrics."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    selected, pairs, release_id = select_review_tasks(packages_dir, task_ids=task_ids)
    if release_id and (release_id != report.get("release_id") or scoring_version != "v5"):
        raise ValueError("Report and frozen release must match and use v5")
    pkg_map = {
        str(t["task_id"]): _resolve_review_pkg_dir(t.get("package_dir"), str(t["task_id"]), packages_dir)
        for t in selected
    }

    wanted = set(task_ids) if task_ids else None
    source_tasks = list(report.get("tasks") or [])
    if wanted is not None:
        source_tasks = [t for t in source_tasks if t.get("task_id") in wanted]

    updated_tasks: list[dict[str, Any]] = []
    grades: list[ReviewGrade] = []
    poc_details: list[dict[str, Any] | None] = []

    for item in source_tasks:
        tid = str(item.get("task_id") or "")
        if item.get("status") != "ok" or not isinstance(item.get("verdict"), dict):
            updated_tasks.append(dict(item))
            continue

        if tid not in pkg_map:
            raise ValueError(f"Task not in selected packages: {tid}")
        pkg_dir = pkg_map[tid]
        gt = json.loads((pkg_dir / "ground_truth.json").read_text(encoding="utf-8"))
        verdict = ReviewVerdict.from_dict(item["verdict"])

        row = dict(item)
        has_poc = bool(verdict.poc_patch.strip() and verdict.poc_test_cmd.strip())
        if has_poc:
            if local_only and str(gt.get("hardware") or "cpu") == "gpu-4090":
                existing = dict(item.get("poc_detail") or {}) if item.get("poc_detail") else None
                if existing is not None:
                    existing["outcome"] = classify_poc_outcome(existing)
                poc_detail = existing
                poc_ok = bool(item.get("poc_verified"))
                row["poc_reverified"] = False
            else:
                poc_detail = verify_review_poc(pkg_dir, verdict, gt, timeout_sec=timeout_sec)
                poc_ok = bool(poc_detail.get("verified"))
                row["poc_reverified"] = True
        else:
            poc_detail = None
            poc_ok = False
            row["poc_reverified"] = False

        grade = grade_review_verdict(verdict, gt, poc_verified=poc_ok, scoring_version=scoring_version, poc_detail=poc_detail)
        previous = item.get("grade") or {}
        if scoring_version == "v5" and grade.score_eligible and (
            previous.get("adjudication_reason") in {
                "possible_independent_regression", "outside_reference_anchors", "inconsistent_replay",
            }
            or item.get("poc_outcome") in {"persists_after_fix", "refuted_by_fix"}
        ):
            grade.needs_adjudication = True
            grade.score_eligible = False
            grade.adjudication_reason = "inconsistent_replay"
        row["poc_verified"] = poc_ok
        row["poc_detail"] = poc_detail
        row["poc_outcome"] = classify_poc_outcome(poc_detail)
        row["grade"] = grade.to_dict()

        updated_tasks.append(row)
        grades.append(grade)
        poc_details.append(poc_detail)

    out_report: dict[str, Any] = {
        **{k: v for k, v in report.items() if k not in {"summary", "tasks", "pair_summary"}},
        "source_report": str(report_path),
        "official": bool(
            report.get("official") is True and release_id and report.get("scoring_version") == "v5"
            and grades and len(grades) == len(selected) == len(report["tasks"])
            and {grade.task_id for grade in grades} == set(pkg_map)
            and all(grade.score_eligible for grade in grades)
        ),
        "local_only": local_only,
        "scoring_version": scoring_version,
        "summary": summarize_review_grades(grades, poc_details=poc_details),
        "tasks": updated_tasks,
    }
    if pairs:
        by_id = {str(t["task_id"]): t for t in updated_tasks if t.get("task_id")}
        out_report["pair_summary"] = summarize_fix_pairs(pairs, by_id)
    if out_path is not None:
        atomic_write_json(out_path, out_report)
    return out_report
