"""Online Upstream Discovery Sidecar: collect, verify on HEAD, audit, and publish.

Strictly decoupled from the offline evaluation mainline (`review-eval`, `review-probe`,
`review-supervise`, `review-arbitrate`, `review-reverify`). Reads only saved JSON
artifacts and writes into an isolated sidecar store.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
from typing import Any, Callable

from stoiceval_live.adapters.llm import StructuredLLMProvider
from stoiceval_live.runtime.review_grader import (
    WSL2GpuRunner,
    _apply_patch_text,
    _build_local_poc_env,
    _is_invalid_failure,
)
from stoiceval_live.supervision.multi_agent import structured_turn_with_retry
from stoiceval_live.utils import atomic_write_json, atomic_write_text, utc_now_iso

UPSTREAM_REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "verdict",
        "is_genuine_regression",
        "still_relevant_on_head",
        "possible_duplicate_issues",
        "severity",
        "confidence",
        "rationale",
        "issue_title",
        "issue_body_markdown",
        "suggested_fix_markdown",
    ],
    "properties": {
        "verdict": {"type": "string", "enum": ["approve", "reject", "needs_human"]},
        "is_genuine_regression": {"type": "boolean"},
        "still_relevant_on_head": {"type": "boolean"},
        "possible_duplicate_issues": {"type": "array", "items": {"type": "string"}},
        "severity": {"type": "string", "enum": ["critical", "high", "medium", "low"]},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
        "issue_title": {"type": "string"},
        "issue_body_markdown": {"type": "string"},
        "suggested_fix_markdown": {"type": "string"},
    },
}

_LEAK_PATH_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local_unix_path", re.compile(r"/(?:Users|home|Volumes)/[^\s\"'`]+")),
    ("local_win_path", re.compile(r"[A-Za-z]:\\Users\\[^\s\"'`]+")),
)
_LEAK_TOKEN_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_like_key", re.compile(r"\bsk-[A-Za-z0-9_-]{10,}")),
    ("github_token", re.compile(r"\b(?:gh[opsu]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,})")),
)
_LEAK_JARGON_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stoiceval", re.compile(r"\bstoiceval\b", re.IGNORECASE)),
    ("ground_truth", re.compile(r"\bground_truth\b", re.IGNORECASE)),
    ("merge_ready", re.compile(r"\bmerge_ready\b", re.IGNORECASE)),
    ("blind_review", re.compile(r"\bblind review\b", re.IGNORECASE)),
    ("poc_bonus", re.compile(r"\bpoc_bonus\b", re.IGNORECASE)),
    ("anchor_hit", re.compile(r"\banchor_hit\b", re.IGNORECASE)),
)


def sanitize_and_check_issue_draft(title: str, body: str) -> tuple[bool, list[str]]:
    """Verify an issue title/body has no local paths, secret tokens, or eval jargon."""
    combined = f"{title or ''}\n{body or ''}"
    violations: list[str] = []
    if not str(title or "").strip():
        violations.append("empty_title")
    if not str(body or "").strip():
        violations.append("empty_body")
    for name, pat in (*_LEAK_PATH_RES, *_LEAK_TOKEN_RES, *_LEAK_JARGON_RES):
        if pat.search(combined):
            violations.append(name)
    return (len(violations) == 0, violations)


def _resolve_package_dir(
    task_id: str,
    packages_dir: Path,
    manifest_map: dict[str, Path],
) -> Path | None:
    if task_id in manifest_map and manifest_map[task_id].is_dir():
        return manifest_map[task_id]
    direct = packages_dir / task_id
    if direct.is_dir():
        return direct
    return None


def _load_manifest_map(packages_dir: Path) -> dict[str, Path]:
    manifest_path = packages_dir / "manifest.json"
    mapping: dict[str, Path] = {}
    if not manifest_path.is_file():
        return mapping
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in data.get("tasks") or []:
        tid = str(entry.get("task_id") or "").strip()
        raw_dir = str(entry.get("package_dir") or "").strip()
        if not tid or not raw_dir:
            continue
        cand = Path(raw_dir)
        if not cand.is_dir():
            cand = packages_dir / cand.name
        if cand.is_dir():
            mapping[tid] = cand
    return mapping


def _extract_poc_verified(entry: dict[str, Any]) -> bool:
    if entry.get("poc_verified") is True:
        return True
    grade = entry.get("grade") or {}
    if isinstance(grade, dict) and grade.get("poc_verified") is True:
        return True
    detail = entry.get("poc_detail") or {}
    return isinstance(detail, dict) and detail.get("verified") is True


def _extract_gt_label(entry: dict[str, Any], gt: dict[str, Any]) -> str:
    grade = entry.get("grade") or {}
    return str(
        entry.get("label")
        or (grade.get("ground_truth_label") if isinstance(grade, dict) else "")
        or gt.get("label")
        or ""
    ).strip()


def _discovery_summary_row(rec: dict[str, Any]) -> dict[str, Any]:
    hv = rec.get("head_verify") or {}
    ar = rec.get("agent_review") or {}
    pub = rec.get("publication") or {}
    dc = rec.get("dedup_check") or {}
    matched = dc.get("matched_issue") if isinstance(dc, dict) else None
    return {
        "discovery_id": rec["discovery_id"],
        "repo": rec.get("repo", ""),
        "pr_number": rec.get("pr_number"),
        "task_id": rec.get("task_id", ""),
        "status": rec.get("status", "queued"),
        "head_status": hv.get("head_status"),
        "agent_verdict": ar.get("verdict"),
        "duplicate_issue_url": matched.get("url") if isinstance(matched, dict) else None,
        "published_issue_url": pub.get("issue_url"),
        "updated_at": rec.get("updated_at"),
    }


def rebuild_discovery_index(store_dir: Path) -> dict[str, Any]:
    """Scan `<store_dir>/*/record.json` and atomically write `<store_dir>/index.json`."""
    store_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for rec_path in sorted(store_dir.glob("*/record.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        records.append(_discovery_summary_row(rec))
    by_status: dict[str, int] = {}
    for row in records:
        st = str(row.get("status") or "unknown")
        by_status[st] = by_status.get(st, 0) + 1
    index_payload = {
        "updated_at": utc_now_iso(),
        "total": len(records),
        "by_status": by_status,
        "discoveries": records,
    }
    atomic_write_json(store_dir / "index.json", index_payload)
    return index_payload


def load_discovery_index(store_dir: Path) -> dict[str, Any]:
    index_path = store_dir / "index.json"
    if index_path.is_file():
        return json.loads(index_path.read_text(encoding="utf-8"))
    return rebuild_discovery_index(store_dir)


def _load_record(store_dir: Path, discovery_id: str) -> tuple[Path, dict[str, Any]]:
    rec_dir = store_dir / discovery_id
    rec_path = rec_dir / "record.json"
    if not rec_path.is_file():
        raise FileNotFoundError(f"Discovery record not found: {rec_path}")
    return rec_dir, json.loads(rec_path.read_text(encoding="utf-8"))


def _save_record(rec_dir: Path, rec: dict[str, Any]) -> None:
    rec["updated_at"] = utc_now_iso()
    atomic_write_json(rec_dir / "record.json", rec)


def collect_discoveries(
    report_paths: list[Path],
    packages_dir: Path,
    out_dir: Path,
    *,
    include_all_verified_blocks: bool = False,
) -> dict[str, Any]:
    """Collect PoC-verified latent bugs from saved review-eval/probe/reverify reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_map = _load_manifest_map(packages_dir)

    added = 0
    skipped_existing = 0
    candidates_seen = 0

    for report_path in report_paths:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        source_str = str(report_path)

        # Normalize entries from either `review-probe` (`quarantined`) or `tasks` list.
        raw_items: list[dict[str, Any]] = []
        if isinstance(report.get("quarantined"), list) and "tasks" not in report:
            for q in report["quarantined"]:
                raw_items.append({"task_id": q.get("task_id"), "verdict": q.get("verdict"), "poc_detail": q.get("poc_detail"), "poc_verified": True, "_from_probe": True})
        for t in report.get("tasks") or []:
            if isinstance(t, dict):
                raw_items.append(t)

        for entry in raw_items:
            tid = str(entry.get("task_id") or "").strip()
            if not tid:
                continue
            pkg_dir = _resolve_package_dir(tid, packages_dir, manifest_map)
            if pkg_dir is None or not (pkg_dir / "ground_truth.json").is_file():
                continue
            gt = json.loads((pkg_dir / "ground_truth.json").read_text(encoding="utf-8"))

            is_probe_quarantined = entry.get("status") == "quarantined" or bool(entry.get("_from_probe"))
            poc_verified = _extract_poc_verified(entry) or is_probe_quarantined
            if not poc_verified:
                continue

            gt_label = _extract_gt_label(entry, gt)
            grade = entry.get("grade") or {}
            extra_finding = isinstance(grade, dict) and bool(grade.get("extra_verified_finding"))
            qualifies = (
                is_probe_quarantined
                or gt_label == "merge_ready"
                or extra_finding
                or include_all_verified_blocks
            )
            if not qualifies:
                continue

            verdict_dict = entry.get("verdict") or {}
            poc_patch = str(verdict_dict.get("poc_patch") or "")
            poc_test_cmd = str(verdict_dict.get("poc_test_cmd") or "")
            if not poc_patch.strip() or not poc_test_cmd.strip():
                continue

            candidates_seen += 1
            digest = hashlib.sha256(f"{poc_patch}\n{poc_test_cmd}".encode("utf-8")).hexdigest()[:8]
            discovery_id = f"{tid}-{digest}"
            rec_dir = out_dir / discovery_id
            rec_path = rec_dir / "record.json"

            if rec_path.is_file():
                existing = json.loads(rec_path.read_text(encoding="utf-8"))
                sources = list(existing.get("source_reports") or [])
                if source_str not in sources:
                    sources.append(source_str)
                    existing["source_reports"] = sources
                    _save_record(rec_dir, existing)
                skipped_existing += 1
                continue

            pr_patch_path = pkg_dir / "blind" / "pr.patch"
            pr_patch_excerpt = (
                pr_patch_path.read_text(encoding="utf-8", errors="replace")[:12000]
                if pr_patch_path.is_file()
                else ""
            )
            now = utc_now_iso()
            record = {
                "discovery_id": discovery_id,
                "task_id": tid,
                "repo": str(gt.get("repo") or ""),
                "pr_number": gt.get("pr_number"),
                "pr_title": str(gt.get("title") or ""),
                "source_url": str(gt.get("source_url") or ""),
                "original_label": gt_label,
                "hardware": str(gt.get("hardware") or "cpu"),
                "final_head_sha": gt.get("final_head_sha") or gt.get("head_sha"),
                "package_dir": str(pkg_dir),
                "source_reports": [source_str],
                "source_model": report.get("model"),
                "status": "queued",
                "issues": list(verdict_dict.get("issues") or []),
                "poc_patch": poc_patch,
                "poc_test_cmd": poc_test_cmd,
                "pr_patch_excerpt": pr_patch_excerpt,
                "head_verify": None,
                "agent_review": None,
                "publication": None,
                "created_at": now,
                "updated_at": now,
            }
            rec_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(rec_path, record)
            added += 1

    index = rebuild_discovery_index(out_dir)
    return {
        "added": added,
        "skipped_existing": skipped_existing,
        "candidates_seen": candidates_seen,
        "total": index["total"],
        "by_status": index["by_status"],
        "store_dir": str(out_dir),
    }


def _resolve_maintainer_task_map(task_dirs: list[Path]) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for root in task_dirs:
        if (root / "task.json").is_file():
            try:
                tid = str(json.loads((root / "task.json").read_text(encoding="utf-8")).get("task_id") or root.name)
                mapping[tid] = root
            except Exception:
                mapping[root.name] = root
        elif root.is_dir():
            for sub in sorted(root.iterdir()):
                if sub.is_dir() and (sub / "task.json").is_file():
                    try:
                        tid = str(json.loads((sub / "task.json").read_text(encoding="utf-8")).get("task_id") or sub.name)
                        mapping[tid] = sub
                    except Exception:
                        mapping[sub.name] = sub
    return mapping


def collect_maintainer_discoveries(
    grade_paths: list[Path],
    task_dirs: list[Path],
    out_dir: Path,
    *,
    poc_map: dict[str, dict[str, Any]] | None = None,
    source_model: str | None = None,
) -> dict[str, Any]:
    """Collect JUSTIFIED_NEW_BUG Type-A findings from live-pr-maintainer `grade_v2.json` files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    task_map = _resolve_maintainer_task_map(task_dirs)
    pocs = poc_map or {}

    added = 0
    skipped_existing = 0
    candidates_seen = 0
    discovery_ids: list[str] = []

    for gp in grade_paths:
        grade_data = json.loads(gp.read_text(encoding="utf-8"))
        tid = str(grade_data.get("task_id") or "").strip()
        tdir = task_map.get(tid)
        if tdir is None or not (tdir / "hidden" / "ground_truth.json").is_file():
            continue

        gt = json.loads((tdir / "hidden" / "ground_truth.json").read_text(encoding="utf-8"))
        task_meta = json.loads((tdir / "task.json").read_text(encoding="utf-8")) if (tdir / "task.json").is_file() else {}
        prs_meta = {p.get("id"): p for p in (task_meta.get("prs") or []) if isinstance(p, dict)}
        repo = str(gt.get("repo") or "").strip()
        repo_short = repo.split("/")[-1] if "/" in repo else repo

        audit = grade_data.get("rubric_audit") or {}
        flags = list(audit.get("dataset_audit_flags") or [])
        findings_map = grade_data.get("decisions_findings") or {}
        verdicts = audit.get("type_a_reject_verdicts") or {}
        source_str = str(gp)

        for pid in flags:
            gt_pr = (gt.get("prs") or {}).get(pid) or {}
            meta_pr = prs_meta.get(pid) or {}
            pr_num = meta_pr.get("upstream_pr") or meta_pr.get("number") or gt_pr.get("upstream_pr")
            if pr_num is None:
                continue

            poc_entry = pocs.get(f"{tid}:{pid}") or pocs.get(f"{repo}#{pr_num}") or {}
            poc_patch = str(poc_entry.get("poc_patch") or "")
            poc_test_cmd = str(poc_entry.get("poc_test_cmd") or "")
            if not poc_patch.strip() or not poc_test_cmd.strip():
                continue

            candidates_seen += 1
            digest = hashlib.sha256(f"{poc_patch}\n{poc_test_cmd}".encode("utf-8")).hexdigest()[:8]
            discovery_id = f"{repo_short}-pr-{pr_num}-{pid}-{digest}"
            discovery_ids.append(discovery_id)
            rec_dir = out_dir / discovery_id
            rec_path = rec_dir / "record.json"

            if rec_path.is_file():
                existing = json.loads(rec_path.read_text(encoding="utf-8"))
                sources = list(existing.get("source_reports") or [])
                if source_str not in sources:
                    sources.append(source_str)
                    existing["source_reports"] = sources
                    _save_record(rec_dir, existing)
                skipped_existing += 1
                continue

            raw_findings = findings_map.get(pid) if isinstance(findings_map, dict) else []
            issues: list[dict[str, Any]] = []
            for f in (raw_findings or []):
                if isinstance(f, dict) and str(f.get("summary") or "").strip():
                    issues.append(
                        {
                            "path": str(f.get("file") or f.get("path") or ""),
                            "line": poc_entry.get("line"),
                            "category": "regression",
                            "summary": str(f.get("summary") or "").strip(),
                        }
                    )
            if not issues:
                rationale = str((verdicts.get(pid) or {}).get("rationale") or "").strip()
                if rationale:
                    issues.append({"path": "", "line": poc_entry.get("line"), "category": "regression", "summary": rationale})

            patch_file = tdir / "prs" / f"{pid}.patch"
            pr_patch_excerpt = patch_file.read_text(encoding="utf-8", errors="replace")[:12000] if patch_file.is_file() else ""
            hardware = "gpu-4090" if repo in _HEAVY_REPOS else "cpu"
            now = utc_now_iso()
            record = {
                "discovery_id": discovery_id,
                "task_id": tid,
                "repo": repo,
                "pr_number": int(pr_num),
                "pr_title": str(meta_pr.get("title") or ""),
                "source_url": f"https://github.com/{repo}/pull/{pr_num}",
                "original_label": str(gt_pr.get("category") or "A_merge"),
                "hardware": hardware,
                "final_head_sha": meta_pr.get("target_commit") or meta_pr.get("head_commit"),
                "package_dir": str(tdir),
                "source_reports": [source_str],
                "source_model": source_model or "gpt-6.2-astra",
                "status": "queued",
                "issues": issues,
                "poc_patch": poc_patch,
                "poc_test_cmd": poc_test_cmd,
                "pr_patch_excerpt": pr_patch_excerpt,
                "head_verify": None,
                "agent_review": None,
                "publication": None,
                "created_at": now,
                "updated_at": now,
            }
            rec_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(rec_path, record)
            added += 1

    index = rebuild_discovery_index(out_dir)
    return {
        "added": added,
        "skipped_existing": skipped_existing,
        "candidates_seen": candidates_seen,
        "discovery_ids": discovery_ids,
        "total": index["total"],
        "by_status": index["by_status"],
        "store_dir": str(out_dir),
    }


def _default_git_runner(args: list[str], cwd: Path | None = None, timeout_sec: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )


def _default_cmd_runner(cmd: str, cwd: Path, env: dict[str, str], timeout_sec: int) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            ["bash", "-c", cmd],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout[-2000:],
            "stderr": proc.stderr[-2000:],
            "timed_out": False,
        }
    except subprocess.TimeoutExpired:
        return {
            "returncode": -1,
            "stdout": "",
            "stderr": f"Command timed out after {timeout_sec}s",
            "timed_out": True,
        }


def _prepare_upstream_head_worktree(
    repo: str,
    dest_dir: Path,
    *,
    repos_cache: Path | None,
    repo_checkouts: dict[str, Path] | None,
    git_runner: Callable[..., subprocess.CompletedProcess[str]],
) -> str:
    """Populate `dest_dir` with a clean checkout of upstream HEAD and return HEAD SHA."""
    if repo_checkouts and repo in repo_checkouts:
        src = Path(repo_checkouts[repo])
        if not src.is_dir():
            raise FileNotFoundError(f"Configured repo checkout missing for {repo}: {src}")
        res = git_runner(["git", "clone", "--quiet", "--depth", "1", f"file://{src.resolve()}", str(dest_dir)])
        if res.returncode != 0:
            raise RuntimeError(f"git clone from local checkout failed: {res.stderr.strip()}")
    else:
        cache_root = repos_cache or Path(".stoiceval/upstream-repos")
        cache_root.mkdir(parents=True, exist_ok=True)
        cached = cache_root / repo.replace("/", "__")
        remote_url = f"https://github.com/{repo}.git"
        if (cached / ".git").is_dir():
            fetch = git_runner(["git", "-C", str(cached), "fetch", "--quiet", "--depth", "1", "origin", "HEAD"])
            if fetch.returncode != 0:
                raise RuntimeError(f"git fetch failed for {repo}: {fetch.stderr.strip()}")
            co = git_runner(["git", "-C", str(cached), "checkout", "--quiet", "FETCH_HEAD"])
            if co.returncode != 0:
                raise RuntimeError(f"git checkout FETCH_HEAD failed for {repo}: {co.stderr.strip()}")
        else:
            clone = git_runner(["git", "clone", "--quiet", "--depth", "1", remote_url, str(cached)])
            if clone.returncode != 0:
                raise RuntimeError(f"git clone failed for {repo}: {clone.stderr.strip()}")
        res = git_runner(["git", "clone", "--quiet", "--depth", "1", f"file://{cached.resolve()}", str(dest_dir)])
        if res.returncode != 0:
            raise RuntimeError(f"git clone from cache failed: {res.stderr.strip()}")

    rev = git_runner(["git", "-C", str(dest_dir), "rev-parse", "HEAD"])
    if rev.returncode != 0:
        raise RuntimeError(f"git rev-parse HEAD failed: {rev.stderr.strip()}")
    return rev.stdout.strip()


def _extract_head_context_excerpts(work_dir: Path, issues: list[dict[str, Any]], max_chars: int = 4000) -> dict[str, str]:
    excerpts: dict[str, str] = {}
    budget = max_chars
    seen: set[str] = set()
    for issue in issues:
        raw_path = str(issue.get("path") or "").strip().lstrip("/")
        if not raw_path or raw_path in seen:
            continue
        seen.add(raw_path)
        candidate = work_dir / raw_path
        if not candidate.is_file():
            continue
        lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
        line_no = issue.get("line")
        if isinstance(line_no, int) and line_no > 0:
            lo = max(0, line_no - 30)
            hi = min(len(lines), line_no + 30)
        else:
            lo, hi = 0, min(len(lines), 80)
        snippet = "\n".join(f"{idx + 1}: {lines[idx]}" for idx in range(lo, hi))
        if len(snippet) > budget:
            snippet = snippet[:budget]
        excerpts[raw_path] = snippet
        budget -= len(snippet)
        if budget <= 0:
            break
    return excerpts


_HEAVY_REPOS: frozenset[str] = frozenset(
    {
        "astral-sh/ruff",
        "sgl-project/sglang",
        "triton-lang/triton",
        "flashinfer-ai/flashinfer",
        "pola-rs/polars",
        "duckdb/duckdb",
    }
)
_HEAVY_CMD_RE = re.compile(r"\b(?:cargo|rustc|cmake|ninja|nvcc)\b", re.IGNORECASE)
_REMOTE_VERIFY_SECTION_RE = re.compile(
    r"^---(HEAD_SHA|EXCERPT_JSON|APPLY_RC|TEST_RC|TEST_STDOUT|TEST_STDERR)---\r?$",
    re.MULTILINE,
)


def _needs_remote_host(hardware: str, poc_test_cmd: str, repo: str) -> bool:
    """True when verifying on HEAD requires the remote 4090/WSL2 host instead of local Mac."""
    if str(hardware or "").strip() == "gpu-4090":
        return True
    if _HEAVY_CMD_RE.search(poc_test_cmd or ""):
        return True
    return str(repo or "").strip() in _HEAVY_REPOS


def _parse_remote_verify_sections(stdout: str) -> dict[str, str]:
    sections = {
        "HEAD_SHA": "",
        "EXCERPT_JSON": "",
        "APPLY_RC": "",
        "TEST_RC": "",
        "TEST_STDOUT": "",
        "TEST_STDERR": "",
    }
    text = stdout or ""
    anchor = text.find("---HEAD_SHA---")
    if anchor >= 0:
        text = text[anchor:]
    matches = list(_REMOTE_VERIFY_SECTION_RE.finditer(text))
    for idx, match in enumerate(matches):
        key = match.group(1)
        start = match.end()
        if start < len(text) and text[start] == "\n":
            start += 1
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections[key] = text[start:end].rstrip("\n")
    return sections


def _verify_discovery_on_remote_wsl(
    rec: dict[str, Any],
    remote_runner: WSL2GpuRunner,
    timeout_sec: int,
) -> dict[str, Any]:
    """Verify discovery PoC against upstream HEAD inside remote WSL2 (4090/Rust host)."""
    repo = str(rec.get("repo") or "")
    repo_slug = repo.replace("/", "__")
    poc_b64 = base64.b64encode(str(rec.get("poc_patch") or "").encode("utf-8")).decode("ascii")
    issues_b64 = base64.b64encode(json.dumps(list(rec.get("issues") or [])).encode("utf-8")).decode("ascii")
    poc_cmd = str(rec.get("poc_test_cmd") or "")
    remote_venv = str(getattr(remote_runner, "remote_venv", "") or "")

    script = f"""set -e
export PATH="/root/.cargo/bin:$PATH"
if [ -d {shlex.quote(remote_venv + "/bin")} ]; then
  export PATH={shlex.quote(remote_venv + "/bin")}:"$PATH"
fi
export CARGO_TARGET_DIR="/tmp/stoiceval-cargo-target"
CACHE_DIR="/tmp/stoiceval-upstream-cache/{repo_slug}"
mkdir -p /tmp/stoiceval-upstream-cache
if [ -d "$CACHE_DIR/.git" ]; then
  git -C "$CACHE_DIR" fetch --quiet --depth 1 origin HEAD
  git -C "$CACHE_DIR" checkout --quiet FETCH_HEAD
else
  git clone --quiet --depth 1 https://github.com/{repo}.git "$CACHE_DIR"
fi
WORK_DIR=$(mktemp -d /tmp/stoiceval-verify-XXXXXX)
cleanup() {{ rm -rf "$WORK_DIR"; }}
trap cleanup EXIT
git clone --quiet --depth 1 "file://$CACHE_DIR" "$WORK_DIR"
cd "$WORK_DIR"
echo "---HEAD_SHA---"
git rev-parse HEAD
echo "---EXCERPT_JSON---"
python3 - <<'PY'
import base64, json
from pathlib import Path
issues = json.loads(base64.b64decode("{issues_b64}").decode("utf-8"))
excerpts = {{}}
budget = 4000
for issue in issues:
    p = str(issue.get("path") or "").strip().lstrip("/")
    if not p or p in excerpts:
        continue
    fp = Path(p)
    if not fp.is_file():
        continue
    lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
    ln = issue.get("line")
    lo = max(0, ln - 30) if isinstance(ln, int) and ln > 0 else 0
    hi = min(len(lines), ln + 30) if isinstance(ln, int) and ln > 0 else min(len(lines), 80)
    snip = "\\n".join(f"{{i+1}}: {{lines[i]}}" for i in range(lo, hi))[:budget]
    excerpts[p] = snip
    budget -= len(snip)
    if budget <= 0:
        break
print(json.dumps(excerpts, ensure_ascii=False))
PY
set +e
python3 -c 'import base64, sys; sys.stdout.buffer.write(base64.b64decode("{poc_b64}"))' | git apply --recount --whitespace=nowarn - >/tmp/stoiceval_apply.log 2>&1
APPLY_RC=$?
if [ "$APPLY_RC" -ne 0 ] && command -v patch >/dev/null 2>&1; then
  python3 -c 'import base64, sys; sys.stdout.buffer.write(base64.b64decode("{poc_b64}"))' | patch -p1 --forward --fuzz=2 --no-backup-if-mismatch >/tmp/stoiceval_apply.log 2>&1
  APPLY_RC=$?
fi
echo "---APPLY_RC---"
echo "$APPLY_RC"
if [ "$APPLY_RC" -ne 0 ]; then
  echo "---TEST_RC---"
  echo "-1"
  echo "---TEST_STDOUT---"
  cat /tmp/stoiceval_apply.log 2>/dev/null | tail -n 40
  echo "---TEST_STDERR---"
  exit 0
fi
timeout {int(timeout_sec)} bash -c {shlex.quote(poc_cmd)} >/tmp/stoiceval_test.out 2>/tmp/stoiceval_test.err
TEST_RC=$?
echo "---TEST_RC---"
echo "$TEST_RC"
echo "---TEST_STDOUT---"
tail -c 2000 /tmp/stoiceval_test.out 2>/dev/null || true
echo "---TEST_STDERR---"
tail -c 2000 /tmp/stoiceval_test.err 2>/dev/null || true
"""
    proc = remote_runner.run_bash(script)
    sections = _parse_remote_verify_sections(proc.stdout or "")
    head_sha = sections["HEAD_SHA"].strip() or None
    if proc.returncode != 0 or not head_sha:
        return {
            "discovery_id": rec["discovery_id"],
            "repo": repo,
            "runner": "wsl2_remote",
            "head_status": "head_env_failed",
            "upstream_head_sha": head_sha,
            "ssh_returncode": proc.returncode,
            "error": (proc.stderr or proc.stdout or "")[-1000:],
            "verified_at": utc_now_iso(),
        }

    excerpts: dict[str, str] = {}
    if sections["EXCERPT_JSON"].strip():
        try:
            excerpts = json.loads(sections["EXCERPT_JSON"].strip())
        except json.JSONDecodeError:
            excerpts = {}

    try:
        apply_rc = int(sections["APPLY_RC"].strip() or "-1")
    except ValueError:
        apply_rc = -1
    if apply_rc != 0:
        return {
            "discovery_id": rec["discovery_id"],
            "repo": repo,
            "runner": "wsl2_remote",
            "head_status": "head_patch_apply_failed",
            "upstream_head_sha": head_sha,
            "error": sections["TEST_STDOUT"][-500:],
            "head_context_excerpts": excerpts,
            "verified_at": utc_now_iso(),
        }

    try:
        test_rc = int(sections["TEST_RC"].strip() or "-1")
    except ValueError:
        test_rc = -1
    track = {
        "returncode": test_rc,
        "stdout": sections["TEST_STDOUT"],
        "stderr": sections["TEST_STDERR"],
        "timed_out": test_rc == 124,
    }
    if track["timed_out"]:
        head_status = "head_env_failed"
    elif test_rc == 0:
        head_status = "already_fixed"
    elif _is_invalid_failure(track, poc_cmd):
        head_status = "head_env_failed"
    else:
        head_status = "still_reproduces"

    return {
        "discovery_id": rec["discovery_id"],
        "repo": repo,
        "runner": "wsl2_remote",
        "head_status": head_status,
        "upstream_head_sha": head_sha,
        "track": track,
        "head_context_excerpts": excerpts,
        "verified_at": utc_now_iso(),
    }


def verify_discovery_on_head(
    store_dir: Path,
    discovery_id: str,
    *,
    repos_cache: Path | None = None,
    repo_checkouts: dict[str, Path] | None = None,
    timeout_sec: int = 180,
    allow_local_gpu_fallback: bool = False,
    allow_local_heavy_fallback: bool = False,
    remote_runner: WSL2GpuRunner | None = None,
    git_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    cmd_runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Online check: test whether a discovery's PoC still reproduces on upstream HEAD."""
    rec_dir, rec = _load_record(store_dir, discovery_id)
    git_exec = git_runner or _default_git_runner
    cmd_exec = cmd_runner or _default_cmd_runner

    hardware = str(rec.get("hardware") or "cpu")
    poc_test_cmd = str(rec.get("poc_test_cmd") or "")
    repo = str(rec.get("repo") or "")
    allow_local = allow_local_gpu_fallback or allow_local_heavy_fallback

    if _needs_remote_host(hardware, poc_test_cmd, repo):
        if remote_runner is not None:
            verify_payload = _verify_discovery_on_remote_wsl(rec, remote_runner, timeout_sec)
            atomic_write_json(rec_dir / "head_verify.json", verify_payload)
            rec["head_verify"] = verify_payload
            if rec.get("status") not in {"agent_approved", "agent_rejected", "needs_human", "published"}:
                rec["status"] = str(verify_payload["head_status"])
            _save_record(rec_dir, rec)
            rebuild_discovery_index(store_dir)
            return verify_payload
        if not allow_local:
            verify_payload = {
                "discovery_id": discovery_id,
                "repo": repo,
                "head_status": "requires_remote_verify",
                "upstream_head_sha": None,
                "note": "Task requires remote 4090/WSL2 host (GPU or Rust/C++ build); pass --remote-ssh-target.",
                "verified_at": utc_now_iso(),
            }
            atomic_write_json(rec_dir / "head_verify.json", verify_payload)
            rec["head_verify"] = verify_payload
            if rec.get("status") == "queued":
                rec["status"] = "requires_remote_verify"
            _save_record(rec_dir, rec)
            rebuild_discovery_index(store_dir)
            return verify_payload

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp) / "repo"
        try:
            head_sha = _prepare_upstream_head_worktree(
                str(rec["repo"]),
                work_dir,
                repos_cache=repos_cache,
                repo_checkouts=repo_checkouts,
                git_runner=git_exec,
            )
        except Exception as exc:
            verify_payload = {
                "discovery_id": discovery_id,
                "repo": rec.get("repo"),
                "head_status": "head_env_failed",
                "upstream_head_sha": None,
                "error": str(exc),
                "verified_at": utc_now_iso(),
            }
            atomic_write_json(rec_dir / "head_verify.json", verify_payload)
            rec["head_verify"] = verify_payload
            if rec.get("status") == "queued":
                rec["status"] = "head_env_failed"
            _save_record(rec_dir, rec)
            rebuild_discovery_index(store_dir)
            return verify_payload

        excerpts = _extract_head_context_excerpts(work_dir, list(rec.get("issues") or []))
        try:
            _apply_patch_text(work_dir, str(rec.get("poc_patch") or ""))
        except Exception as exc:
            verify_payload = {
                "discovery_id": discovery_id,
                "repo": rec.get("repo"),
                "head_status": "head_patch_apply_failed",
                "upstream_head_sha": head_sha,
                "error": str(exc),
                "head_context_excerpts": excerpts,
                "verified_at": utc_now_iso(),
            }
            atomic_write_json(rec_dir / "head_verify.json", verify_payload)
            rec["head_verify"] = verify_payload
            if rec.get("status") in {"queued", "head_env_failed"}:
                rec["status"] = "head_patch_apply_failed"
            _save_record(rec_dir, rec)
            rebuild_discovery_index(store_dir)
            return verify_payload

        track = cmd_exec(
            str(rec.get("poc_test_cmd") or ""),
            work_dir,
            _build_local_poc_env(work_dir),
            timeout_sec,
        )
        rc = int(track.get("returncode", -1))
        if track.get("timed_out"):
            head_status = "head_env_failed"
        elif rc == 0:
            head_status = "already_fixed"
        elif _is_invalid_failure(track, str(rec.get("poc_test_cmd") or "")):
            head_status = "head_env_failed"
        else:
            head_status = "still_reproduces"

        verify_payload = {
            "discovery_id": discovery_id,
            "repo": rec.get("repo"),
            "head_status": head_status,
            "upstream_head_sha": head_sha,
            "track": track,
            "head_context_excerpts": excerpts,
            "verified_at": utc_now_iso(),
        }
        atomic_write_json(rec_dir / "head_verify.json", verify_payload)
        rec["head_verify"] = verify_payload
        if rec.get("status") not in {"agent_approved", "agent_rejected", "needs_human", "published"}:
            rec["status"] = head_status
        _save_record(rec_dir, rec)
        rebuild_discovery_index(store_dir)
        return verify_payload


def verify_discoveries_on_head(
    store_dir: Path,
    *,
    discovery_ids: list[str] | None = None,
    repos_cache: Path | None = None,
    repo_checkouts: dict[str, Path] | None = None,
    timeout_sec: int = 180,
    allow_local_gpu_fallback: bool = False,
    allow_local_heavy_fallback: bool = False,
    remote_runner: WSL2GpuRunner | None = None,
    git_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    cmd_runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    index = load_discovery_index(store_dir)
    target_ids = discovery_ids or [
        row["discovery_id"]
        for row in (index.get("discoveries") or [])
        if row.get("status") not in {"duplicate_upstream", "published"}
    ]
    results = [
        verify_discovery_on_head(
            store_dir,
            did,
            repos_cache=repos_cache,
            repo_checkouts=repo_checkouts,
            timeout_sec=timeout_sec,
            allow_local_gpu_fallback=allow_local_gpu_fallback,
            allow_local_heavy_fallback=allow_local_heavy_fallback,
            remote_runner=remote_runner,
            git_runner=git_runner,
            cmd_runner=cmd_runner,
        )
        for did in target_ids
    ]
    counts: dict[str, int] = {}
    for r in results:
        st = str(r.get("head_status") or "unknown")
        counts[st] = counts.get(st, 0) + 1
    return {"total": len(results), "counts": counts, "results": results}


def _default_gh_runner(args: list[str], timeout_sec: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )


_GENERIC_SYMBOL_NOISE: frozenset[str] = frozenset(
    {
        "AssertionError",
        "RuntimeError",
        "ValueError",
        "TypeError",
        "Exception",
        "TemporaryDirectory",
        "Path",
        "Warning",
        "PytestRemovedIn10Warning",
        "ParseOptions",
        "Parsed",
        "Tokenizer",
        "WordPiece",
        "Metaspace",
        "Sequence",
    }
)
_BACKTICK_IDENT_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]{4,})`")
_SNAKE_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)\b")
_CAMEL_IDENT_RE = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "when", "into", "still",
        "after", "only", "under", "error", "warning", "warnings", "fix", "fixes",
    }
)


def extract_search_symbols(rec: dict[str, Any], *, max_terms: int = 5) -> list[str]:
    """Extract short, high-signal technical identifiers for GitHub issue duplicate search."""
    candidates: list[str] = []
    seen_lower: set[str] = set()

    def _add(tok: str) -> None:
        clean = tok.strip()
        low = clean.lower()
        if not clean or low in seen_lower or clean in _GENERIC_SYMBOL_NOISE:
            return
        seen_lower.add(low)
        candidates.append(clean)

    summaries = [str(i.get("summary") or "") for i in (rec.get("issues") or [])]
    # Priority 1: backticked identifiers in issue summaries
    for s in summaries:
        for m in _BACKTICK_IDENT_RE.findall(s):
            if len(m) >= 5:
                _add(m)

    # Priority 2: snake_case & multi-hump CamelCase identifiers (>= 8 chars)
    blobs = [*summaries, str(rec.get("poc_patch") or ""), str(rec.get("pr_patch_excerpt") or "")[:4000]]
    for text in blobs:
        for m in _SNAKE_IDENT_RE.findall(text):
            if len(m) >= 8 and not m.startswith("test_"):
                _add(m)
        for m in _CAMEL_IDENT_RE.findall(text):
            if len(m) >= 8:
                _add(m)

    if not candidates:
        words = [
            w
            for w in re.findall(r"[A-Za-z0-9_]{4,}", str(rec.get("pr_title") or ""))
            if w.lower() not in _STOPWORDS
        ]
        if words:
            _add(" ".join(words[:4]))

    return candidates[:max_terms]


def _normalize_gh_issue(raw: dict[str, Any], matched_query: str) -> dict[str, Any]:
    author = raw.get("author")
    login = author.get("login") if isinstance(author, dict) else ""
    return {
        "number": raw.get("number"),
        "title": str(raw.get("title") or ""),
        "state": str(raw.get("state") or ""),
        "url": str(raw.get("url") or ""),
        "author_login": str(login or ""),
        "matched_queries": [matched_query],
    }


def search_upstream_duplicates(
    repo: str,
    query_terms: list[str],
    *,
    limit: int = 8,
    include_my_issues: bool = True,
    gh_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> list[dict[str, Any]]:
    """Best-effort search for existing upstream issues via separate short queries + `@me`."""
    gh_exec = gh_runner or _default_gh_runner
    merged: dict[int, dict[str, Any]] = {}

    def _run_gh(cmd: list[str], tag: str) -> None:
        try:
            proc = gh_exec(cmd, 60)
            if proc.returncode != 0:
                return
            data = json.loads(proc.stdout or "[]")
            if not isinstance(data, list):
                return
            for raw in data:
                if not isinstance(raw, dict) or raw.get("number") is None:
                    continue
                num = int(raw["number"])
                norm = _normalize_gh_issue(raw, tag)
                if num in merged:
                    if tag not in merged[num]["matched_queries"]:
                        merged[num]["matched_queries"].append(tag)
                else:
                    merged[num] = norm
        except Exception:
            return

    for term in [t.strip() for t in query_terms if t and t.strip()][:4]:
        _run_gh(
            [
                "gh",
                "issue",
                "list",
                "-R",
                repo,
                "--state",
                "all",
                "--limit",
                str(limit),
                "--search",
                term,
                "--json",
                "number,title,state,url,author",
            ],
            term,
        )

    if include_my_issues:
        _run_gh(
            [
                "gh",
                "issue",
                "list",
                "-R",
                repo,
                "--author",
                "@me",
                "--state",
                "all",
                "--limit",
                "20",
                "--json",
                "number,title,state,url,author",
            ],
            "author:@me",
        )

    return list(merged.values())


def match_duplicate_issue(
    rec: dict[str, Any],
    candidates: list[dict[str, Any]],
    symbols: list[str],
) -> dict[str, Any] | None:
    """High-precision deterministic match for OPEN symbol-hit or self-filed upstream issues."""
    strong_symbols = [
        s
        for s in symbols
        if ("_" in s and len(s) >= 8) or (_CAMEL_IDENT_RE.fullmatch(s) and len(s) >= 12)
    ]
    summary_text = " ".join(str(i.get("summary") or "") for i in (rec.get("issues") or []))
    info_words = [
        w.lower()
        for w in re.findall(r"[A-Za-z0-9_]{5,}", f"{rec.get('pr_title', '')} {summary_text}")
        if w.lower() not in _STOPWORDS
    ]
    info_words_uniq = list(dict.fromkeys(info_words))[:12]

    for cand in candidates:
        title_low = str(cand.get("title") or "").lower()
        state_up = str(cand.get("state") or "").upper()
        is_mine = "author:@me" in (cand.get("matched_queries") or [])

        if state_up == "OPEN":
            for sym in strong_symbols:
                if sym.lower() in title_low:
                    return {**cand, "match_reason": f"open_issue_symbol:{sym}"}

        if is_mine:
            for sym in symbols:
                if sym.lower() in title_low:
                    return {**cand, "match_reason": f"already_filed_by_self:{sym}"}
            hits = [w for w in info_words_uniq if w in title_low]
            if len(hits) >= 2:
                return {**cand, "match_reason": f"already_filed_by_self_keywords:{','.join(hits[:3])}"}

    return None


def dedup_discovery(
    store_dir: Path,
    discovery_id: str,
    *,
    gh_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Front-end pre-check: detect if an upstream issue already exists before verify/review/publish."""
    rec_dir, rec = _load_record(store_dir, discovery_id)
    repo = str(rec.get("repo") or "")
    symbols = extract_search_symbols(rec)
    candidates = search_upstream_duplicates(repo, symbols, include_my_issues=True, gh_runner=gh_runner)
    match = match_duplicate_issue(rec, candidates, symbols)
    payload = {
        "discovery_id": discovery_id,
        "repo": repo,
        "symbols": symbols,
        "duplicate_found": match is not None,
        "matched_issue": match,
        "candidate_issues": candidates,
        "checked_at": utc_now_iso(),
    }
    atomic_write_json(rec_dir / "dedup_check.json", payload)
    rec["dedup_check"] = payload
    if match is not None and rec.get("status") != "published":
        rec["status"] = "duplicate_upstream"
    _save_record(rec_dir, rec)
    rebuild_discovery_index(store_dir)
    return payload


def dedup_discoveries(
    store_dir: Path,
    *,
    discovery_ids: list[str] | None = None,
    gh_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    index = load_discovery_index(store_dir)
    target_ids = discovery_ids or [
        row["discovery_id"]
        for row in (index.get("discoveries") or [])
        if row.get("status") != "published"
    ]
    results = [dedup_discovery(store_dir, did, gh_runner=gh_runner) for did in target_ids]
    dup_count = sum(1 for r in results if r["duplicate_found"])
    return {
        "total": len(results),
        "duplicates_found": dup_count,
        "clean": len(results) - dup_count,
        "results": results,
    }


def _upstream_reviewer_instructions(lang: str = "en") -> str:
    if lang == "zh":
        return (
            "你是一个全新的、独立的开源仓库问题复核 Agent，负责判断一个从历史已合并 PR 中挖掘出的"
            "潜在缺陷是否值得向原仓库维护者提交公开 GitHub Issue。\n"
            "注意：主路只移交了历史发现描述、最小复现测试（`poc_patch` + `poc_test_cmd`）和原 PR 补丁摘录，并未附带源码修复补丁。\n"
            "严格审查规则：\n"
            "1. 结合 `head_verify.head_context_excerpts` 中的上游最新 `HEAD` 源码独立核验：如果该行为其实是原 PR 预期的新特性或契约变更，或仅靠违反基础类型约定的病态输入触发，必须 `reject`。\n"
            "2. 如果上游最新 `HEAD` 已经修复（`head_status == 'already_fixed'`），或与已有公开 Issue 明显重复，必须 `reject`。\n"
            "3. 仅当它是真实、可复现、违反公开契约/不变量/安全边界的回归问题时，才可 `approve`，撰写礼貌、克制、工程化的 `issue_title` 与 `issue_body_markdown`，并在 `suggested_fix_markdown` 中基于最新 `HEAD` 源码总结清晰、可落地的修改建议（不要盲信历史快照中的旧修改提示）。\n"
            "4. 所有文本严禁包含任何本机路径（如 `/Users/...`）、API Key、或内部评测术语（如 `stoiceval`、`ground_truth`、`merge_ready`、`blind review`）。\n"
            "只返回匹配 schema 的 JSON。"
        )
    return (
        "You are a fresh, independent open-source Bug Triage Reviewer Agent deciding whether a "
        "latent defect discovered in a merged PR warrants filing a public GitHub issue upstream.\n"
        "Note: the mainline only handed over its reported `issues`, minimal reproduction (`poc_patch` + `poc_test_cmd`), "
        "and original `pr_patch_excerpt` (no source fix patch).\n"
        "Strict review rules:\n"
        "1. Independently inspect the live upstream `HEAD` excerpts (`head_verify.head_context_excerpts`): REJECT (`verdict='reject'`) "
        "if the behavior is actually an intended feature/contract change of the PR, or relies on a pathological caller violating basic type invariants.\n"
        "2. REJECT if `head_verify.head_status == 'already_fixed'` on upstream HEAD, or if it clearly duplicates an existing upstream issue.\n"
        "3. APPROVE (`verdict='approve'`) ONLY when it is a genuine, reproducible regression or contract/safety violation. "
        "Write a concise, polite, open-source-ready `issue_title` and `issue_body_markdown` "
        "(Summary, Triggering PR/Commit, Minimal Reproduction, Expected vs Actual, Environment), and summarize a concrete, "
        "up-to-date fix approach in `suggested_fix_markdown` grounded in the current `HEAD` code.\n"
        "4. NEVER include local filesystem paths (`/Users/...`), tokens, or internal benchmark terms "
        "(`stoiceval`, `ground_truth`, `merge_ready`, `blind review`).\n"
        "Return ONLY valid JSON matching the schema."
    )


def review_discovery_with_agent(
    store_dir: Path,
    discovery_id: str,
    *,
    llm: StructuredLLMProvider,
    model: str,
    effort: str = "high",
    check_duplicates: bool = True,
    gh_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    timeout_sec: int = 240,
    lang: str = "en",
) -> dict[str, Any]:
    """Run a brand-new independent Reviewer Agent to re-audit and draft an upstream issue."""
    rec_dir, rec = _load_record(store_dir, discovery_id)

    duplicates: list[dict[str, Any]] = []
    if check_duplicates:
        symbols = extract_search_symbols(rec)
        duplicates = search_upstream_duplicates(str(rec.get("repo") or ""), symbols, gh_runner=gh_runner)

    payload = {
        "discovery_id": discovery_id,
        "repo": rec.get("repo"),
        "pr_number": rec.get("pr_number"),
        "pr_title": rec.get("pr_title"),
        "source_url": rec.get("source_url"),
        "reported_issues": rec.get("issues"),
        "poc_patch": rec.get("poc_patch"),
        "poc_test_cmd": rec.get("poc_test_cmd"),
        "pr_patch_excerpt": rec.get("pr_patch_excerpt"),
        "head_verify": rec.get("head_verify"),
        "existing_upstream_issues": duplicates,
    }
    turn = structured_turn_with_retry(
        llm,
        prompt=json.dumps(payload, ensure_ascii=False),
        instructions=_upstream_reviewer_instructions(lang),
        output_schema=UPSTREAM_REVIEW_SCHEMA,
        model=model,
        effort=effort,
        timeout_sec=timeout_sec,
    )
    raw = dict(turn.data) if isinstance(turn.data, dict) else {}
    verdict = str(raw.get("verdict") or "needs_human").strip().lower()
    if verdict not in {"approve", "reject", "needs_human"}:
        verdict = "needs_human"

    title = str(raw.get("issue_title") or "").strip()
    body = str(raw.get("issue_body_markdown") or "").strip()
    suggested_fix = str(raw.get("suggested_fix_markdown") or "").strip()
    rendered_body = body
    if suggested_fix and suggested_fix.lower() not in body.lower() and "## suggested fix" not in body.lower():
        rendered_body = f"{body}\n\n## Suggested Fix\n{suggested_fix}".strip()

    draft_ok, violations = sanitize_and_check_issue_draft(title, rendered_body)
    if verdict == "approve" and not draft_ok:
        verdict = "needs_human"

    review_payload = {
        "discovery_id": discovery_id,
        "model": model,
        "effort": effort,
        "verdict": verdict,
        "is_genuine_regression": bool(raw.get("is_genuine_regression")),
        "still_relevant_on_head": bool(raw.get("still_relevant_on_head")),
        "possible_duplicate_issues": list(raw.get("possible_duplicate_issues") or []),
        "searched_duplicates": duplicates,
        "severity": str(raw.get("severity") or "medium"),
        "confidence": float(raw.get("confidence") or 0.0),
        "rationale": str(raw.get("rationale") or ""),
        "issue_title": title,
        "issue_body_markdown": body,
        "suggested_fix_markdown": suggested_fix,
        "rendered_issue_body": rendered_body,
        "draft_safety_ok": draft_ok,
        "draft_safety_violations": violations,
        "usage": turn.usage,
        "reviewed_at": utc_now_iso(),
    }
    atomic_write_json(rec_dir / "agent_review.json", review_payload)
    atomic_write_text(rec_dir / "issue_draft.md", f"# {title}\n\n{rendered_body}\n")

    status_map = {
        "approve": "agent_approved",
        "reject": "agent_rejected",
        "needs_human": "needs_human",
    }
    rec["agent_review"] = review_payload
    if rec.get("status") != "published":
        rec["status"] = status_map[verdict]
    _save_record(rec_dir, rec)
    rebuild_discovery_index(store_dir)
    append_experience_entry(
        store_dir,
        {
            "discovery_id": discovery_id,
            "stage": "agent_review",
            "repo": str(rec.get("repo") or ""),
            "pr_number": rec.get("pr_number"),
            "status": rec.get("status"),
            "verdict": verdict,
            "severity": review_payload["severity"],
            "confidence": review_payload["confidence"],
            "issue_title": title,
            "rationale": review_payload["rationale"],
            "suggested_fix": suggested_fix,
            "model": model,
            "timestamp": review_payload["reviewed_at"],
        },
    )
    return review_payload


def review_discoveries(
    store_dir: Path,
    *,
    discovery_ids: list[str] | None = None,
    llm: StructuredLLMProvider,
    model: str,
    effort: str = "high",
    check_duplicates: bool = True,
    include_already_fixed: bool = False,
    gh_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    timeout_sec: int = 240,
    lang: str = "en",
) -> dict[str, Any]:
    index = load_discovery_index(store_dir)
    skip_statuses = {"published", "duplicate_upstream"} if include_already_fixed else {"published", "duplicate_upstream", "already_fixed"}
    target_ids = discovery_ids or [
        row["discovery_id"]
        for row in (index.get("discoveries") or [])
        if row.get("status") not in skip_statuses
    ]
    results = [
        review_discovery_with_agent(
            store_dir,
            did,
            llm=llm,
            model=model,
            effort=effort,
            check_duplicates=check_duplicates,
            gh_runner=gh_runner,
            timeout_sec=timeout_sec,
            lang=lang,
        )
        for did in target_ids
    ]
    counts: dict[str, int] = {}
    for r in results:
        v = str(r.get("verdict") or "unknown")
        counts[v] = counts.get(v, 0) + 1
    return {"total": len(results), "counts": counts, "results": results}


def publish_discovery_issue(
    store_dir: Path,
    discovery_id: str,
    *,
    dry_run: bool = True,
    confirm_publish: bool = False,
    allow_needs_human: bool = False,
    check_duplicates: bool = True,
    target_repo: str | None = None,
    labels: list[str] | None = None,
    gh_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Publish an approved discovery draft to GitHub via `gh issue create` (dry-run by default)."""
    rec_dir, rec = _load_record(store_dir, discovery_id)
    status = str(rec.get("status") or "")
    if status == "published":
        pub = rec.get("publication") or {}
        return {
            "discovery_id": discovery_id,
            "status": "skipped_already_published",
            "issue_url": pub.get("issue_url"),
            "dry_run": True,
        }
    if status == "duplicate_upstream":
        dc = rec.get("dedup_check") or {}
        matched = dc.get("matched_issue") if isinstance(dc, dict) else None
        return {
            "discovery_id": discovery_id,
            "status": "skipped_duplicate_upstream",
            "duplicate_issue_url": matched.get("url") if isinstance(matched, dict) else None,
            "dry_run": True,
        }

    allowed = {"agent_approved"}
    if allow_needs_human:
        allowed.add("needs_human")
    if status not in allowed:
        raise ValueError(
            f"Discovery {discovery_id} has status={status!r}, which is not eligible for publish "
            f"(allowed: {sorted(allowed)})"
        )

    if check_duplicates:
        dedup_res = dedup_discovery(store_dir, discovery_id, gh_runner=gh_runner)
        if dedup_res["duplicate_found"]:
            matched = dedup_res.get("matched_issue") or {}
            return {
                "discovery_id": discovery_id,
                "status": "skipped_duplicate_upstream",
                "duplicate_issue_url": matched.get("url"),
                "dry_run": True,
            }

    review = rec.get("agent_review") or {}
    title = str(review.get("issue_title") or "").strip()
    body = str(review.get("rendered_issue_body") or review.get("issue_body_markdown") or "").strip()
    draft_ok, violations = sanitize_and_check_issue_draft(title, body)
    if not draft_ok:
        raise ValueError(f"Issue draft failed safety check: {violations}")

    effective_repo = str(target_repo or rec.get("repo") or "").strip()
    if not effective_repo:
        raise ValueError("Target repository is empty")

    effective_dry_run = bool(dry_run) or (not bool(confirm_publish))
    cmd_preview = [
        "gh",
        "issue",
        "create",
        "-R",
        effective_repo,
        "--title",
        title,
        "--body-file",
        "<issue_body.md>",
    ]
    for lbl in labels or []:
        if lbl.strip():
            cmd_preview.extend(["--label", lbl.strip()])

    if effective_dry_run:
        return {
            "discovery_id": discovery_id,
            "status": "dry_run",
            "dry_run": True,
            "target_repo": effective_repo,
            "title": title,
            "body_preview": body,
            "cmd": cmd_preview,
        }

    gh_exec = gh_runner or _default_gh_runner
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(body + "\n")
    try:
        cmd = [
            "gh",
            "issue",
            "create",
            "-R",
            effective_repo,
            "--title",
            title,
            "--body-file",
            str(tmp_path),
        ]
        for lbl in labels or []:
            if lbl.strip():
                cmd.extend(["--label", lbl.strip()])
        proc = gh_exec(cmd, 60)
        if proc.returncode != 0:
            raise RuntimeError(f"gh issue create failed: {(proc.stderr or proc.stdout).strip()}")
        issue_url = (proc.stdout or "").strip().splitlines()[-1].strip()
    finally:
        tmp_path.unlink(missing_ok=True)

    publication = {
        "target_repo": effective_repo,
        "issue_url": issue_url,
        "labels": list(labels or []),
        "published_at": utc_now_iso(),
    }
    rec["publication"] = publication
    rec["status"] = "published"
    _save_record(rec_dir, rec)
    rebuild_discovery_index(store_dir)
    append_experience_entry(
        store_dir,
        {
            "discovery_id": discovery_id,
            "stage": "published",
            "repo": effective_repo,
            "pr_number": rec.get("pr_number"),
            "status": "published",
            "issue_title": title,
            "issue_url": issue_url,
            "timestamp": publication["published_at"],
        },
    )
    return {
        "discovery_id": discovery_id,
        "status": "published",
        "dry_run": False,
        **publication,
    }


def _default_jules_runner(args: list[str], timeout_sec: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )


def _load_ledger_entries(store_dir: Path) -> list[dict[str, Any]]:
    ledger_path = store_dir / "experience_ledger.jsonl"
    if not ledger_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                entries.append(obj)
        except json.JSONDecodeError:
            continue
    return entries


def rebuild_experience_summary(store_dir: Path) -> dict[str, Any]:
    """Summarize `experience_ledger.jsonl` into `experience_summary.md` grouped by repo."""
    store_dir.mkdir(parents=True, exist_ok=True)
    entries = _load_ledger_entries(store_dir)

    latest_by_id: dict[str, dict[str, Any]] = {}
    for e in entries:
        did = str(e.get("discovery_id") or "")
        if did:
            prev = latest_by_id.get(did) or {}
            merged = {**prev, **{k: v for k, v in e.items() if v not in (None, "")}}
            latest_by_id[did] = merged

    by_repo: dict[str, list[dict[str, Any]]] = {}
    status_counts: dict[str, int] = {}
    for row in latest_by_id.values():
        repo = str(row.get("repo") or "unknown")
        by_repo.setdefault(repo, []).append(row)
        st = str(row.get("status") or row.get("stage") or "unknown")
        status_counts[st] = status_counts.get(st, 0) + 1

    md = [
        "# Upstream Discovery Experience Summary",
        "",
        f"- **Updated**: {utc_now_iso()}",
        f"- **Total Tracked Discoveries**: {len(latest_by_id)}",
        f"- **Ledger Events**: {len(entries)}",
        f"- **Status Breakdown**: {json.dumps(status_counts, ensure_ascii=False)}",
        "",
    ]
    for repo in sorted(by_repo):
        md.append(f"## `{repo}`")
        md.append("")
        for r in sorted(by_repo[repo], key=lambda x: str(x.get("discovery_id") or "")):
            title = str(r.get("issue_title") or r.get("pr_title") or r.get("discovery_id") or "")
            st = str(r.get("status") or r.get("stage") or "")
            pr_num = r.get("pr_number")
            ref = f"#{pr_num}" if pr_num is not None else ""
            url = r.get("pr_url") or r.get("issue_url") or r.get("duplicate_issue_url") or r.get("jules_url") or ""
            link_part = f" ([link]({url}))" if url else ""
            md.append(f"- **`{r.get('discovery_id')}`** {ref} [{st}]{link_part}: {title}")
            if r.get("rationale"):
                md.append(f"  - *Lesson/Rationale*: {str(r['rationale'])[:300]}")
            if r.get("suggested_fix"):
                md.append(f"  - *Fix Pattern*: {str(r['suggested_fix'])[:300]}")
        md.append("")

    atomic_write_text(store_dir / "experience_summary.md", "\n".join(md))
    return {
        "total_discoveries": len(latest_by_id),
        "total_events": len(entries),
        "status_counts": status_counts,
        "ledger_path": str(store_dir / "experience_ledger.jsonl"),
        "summary_path": str(store_dir / "experience_summary.md"),
    }


def append_experience_entry(store_dir: Path, entry: dict[str, Any]) -> None:
    """Append a normalized experience event to `experience_ledger.jsonl` and refresh summary."""
    store_dir.mkdir(parents=True, exist_ok=True)
    record = {"recorded_at": utc_now_iso(), **entry}
    ledger_path = store_dir / "experience_ledger.jsonl"
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    rebuild_experience_summary(store_dir)


def backfill_experience_ledger(store_dir: Path) -> dict[str, Any]:
    """Scan all `*/record.json` in `store_dir` and backfill missing ledger events."""
    existing = _load_ledger_entries(store_dir)
    seen_keys = {(str(e.get("discovery_id") or ""), str(e.get("stage") or "")) for e in existing}
    added = 0

    for rec_path in sorted(store_dir.glob("*/record.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        did = str(rec.get("discovery_id") or rec_path.parent.name)
        repo = str(rec.get("repo") or "")
        pr_num = rec.get("pr_number")
        status = str(rec.get("status") or "queued")
        ar = rec.get("agent_review") or {}
        dc = rec.get("dedup_check") or {}
        pub = rec.get("publication") or {}
        jules = rec.get("jules") or {}

        candidates: list[dict[str, Any]] = []
        if dc:
            matched = dc.get("matched_issue") if isinstance(dc, dict) else None
            candidates.append(
                {
                    "discovery_id": did,
                    "stage": "dedup",
                    "repo": repo,
                    "pr_number": pr_num,
                    "status": "duplicate_upstream" if dc.get("duplicate_found") else status,
                    "pr_title": rec.get("pr_title"),
                    "duplicate_issue_url": matched.get("url") if isinstance(matched, dict) else None,
                    "rationale": (matched or {}).get("match_reason") if isinstance(matched, dict) else "",
                    "timestamp": dc.get("checked_at") or rec.get("updated_at"),
                }
            )
        if ar:
            candidates.append(
                {
                    "discovery_id": did,
                    "stage": "agent_review",
                    "repo": repo,
                    "pr_number": pr_num,
                    "status": status,
                    "verdict": ar.get("verdict"),
                    "severity": ar.get("severity"),
                    "confidence": ar.get("confidence"),
                    "issue_title": ar.get("issue_title"),
                    "rationale": ar.get("rationale"),
                    "suggested_fix": ar.get("suggested_fix_markdown"),
                    "model": ar.get("model"),
                    "timestamp": ar.get("reviewed_at") or rec.get("updated_at"),
                }
            )
        if pub:
            candidates.append(
                {
                    "discovery_id": did,
                    "stage": "published",
                    "repo": pub.get("target_repo") or repo,
                    "pr_number": pr_num,
                    "status": "published",
                    "issue_title": ar.get("issue_title") or rec.get("pr_title"),
                    "issue_url": pub.get("issue_url"),
                    "pr_url": pub.get("pr_url"),
                    "timestamp": pub.get("published_at") or rec.get("updated_at"),
                }
            )
        if jules:
            candidates.append(
                {
                    "discovery_id": did,
                    "stage": "jules_pulled" if jules.get("pulled_at") else "jules_dispatched",
                    "repo": repo,
                    "pr_number": pr_num,
                    "status": status,
                    "jules_url": jules.get("session_url"),
                    "session_id": jules.get("session_id"),
                    "timestamp": jules.get("pulled_at") or jules.get("dispatched_at") or rec.get("updated_at"),
                }
            )
        if not candidates:
            candidates.append(
                {
                    "discovery_id": did,
                    "stage": "queued",
                    "repo": repo,
                    "pr_number": pr_num,
                    "status": status,
                    "pr_title": rec.get("pr_title"),
                    "timestamp": rec.get("updated_at"),
                }
            )

        ledger_path = store_dir / "experience_ledger.jsonl"
        with ledger_path.open("a", encoding="utf-8") as fh:
            for item in candidates:
                key = (item["discovery_id"], item["stage"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                fh.write(json.dumps({"recorded_at": utc_now_iso(), **item}, ensure_ascii=False) + "\n")
                added += 1

    summary = rebuild_experience_summary(store_dir)
    return {"added_events": added, **summary}


def build_jules_session_prompt(rec: dict[str, Any]) -> str:
    """Build a self-contained, sanitized English prompt for Google Jules CLI."""
    review = rec.get("agent_review") or {}
    title = str(review.get("issue_title") or rec.get("pr_title") or rec.get("discovery_id") or "").strip()
    body = str(review.get("issue_body_markdown") or "").strip()
    fix = str(review.get("suggested_fix_markdown") or "").strip()
    poc_patch = str(rec.get("poc_patch") or "").strip()
    poc_cmd = str(rec.get("poc_test_cmd") or "").strip()

    parts = [
        f"Fix the following regression in this repository: {title}",
        "",
    ]
    if body:
        parts.extend(["## Problem Context", body, ""])
    if fix:
        parts.extend(["## Suggested Fix Approach", fix, ""])
    if poc_patch:
        parts.extend(["## Minimal Reproduction Patch (for local verification only; do not leave temporary PoC files behind)", "```diff", poc_patch, "```", ""])
    if poc_cmd:
        parts.extend([f"Verification command for the PoC: `{poc_cmd}`", ""])
    parts.extend([
        "## Requirements",
        "1. Implement the minimal, idiomatic fix against the current default branch.",
        "2. Add a focused regression test in the appropriate existing test file.",
        "3. Run the relevant unit tests (and confirm the reproduction passes) before finishing.",
    ])
    return "\n".join(parts).strip()


def send_discovery_to_jules(
    store_dir: Path,
    discovery_id: str,
    *,
    fork_owner: str = "chilltongx",
    target_repo: str | None = None,
    dry_run: bool = True,
    confirm_send: bool = False,
    allow_needs_human: bool = False,
    jules_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Dispatch an approved discovery to Google Jules CLI (`jules remote new`, dry-run by default)."""
    rec_dir, rec = _load_record(store_dir, discovery_id)
    status = str(rec.get("status") or "")
    if status in {"duplicate_upstream", "already_fixed"}:
        raise ValueError(f"Discovery {discovery_id} has status={status!r} and cannot be sent to Jules")
    allowed = {"agent_approved", "published"}
    if allow_needs_human:
        allowed.add("needs_human")
    if status not in allowed:
        raise ValueError(
            f"Discovery {discovery_id} has status={status!r}, not eligible for Jules (allowed: {sorted(allowed)})"
        )

    review = rec.get("agent_review") or {}
    title = str(review.get("issue_title") or rec.get("pr_title") or "").strip()
    prompt = build_jules_session_prompt(rec)
    draft_ok, violations = sanitize_and_check_issue_draft(title, prompt)
    if not draft_ok:
        raise ValueError(f"Jules prompt failed safety check: {violations}")

    orig_repo = str(rec.get("repo") or "").strip()
    repo_name = orig_repo.split("/")[-1] if "/" in orig_repo else orig_repo
    jules_repo = str(target_repo or (f"{fork_owner}/{repo_name}" if repo_name else "")).strip()
    if not jules_repo or "/" not in jules_repo:
        raise ValueError(f"Invalid target Jules repository: {jules_repo!r}")

    cmd = ["jules", "remote", "new", "--repo", jules_repo, "--session", prompt]
    effective_dry_run = bool(dry_run) or (not bool(confirm_send))
    if effective_dry_run:
        return {
            "discovery_id": discovery_id,
            "status": "dry_run",
            "dry_run": True,
            "jules_repo": jules_repo,
            "title": title,
            "prompt_preview": prompt[:1500],
            "cmd": ["jules", "remote", "new", "--repo", jules_repo, "--session", "<prompt>"],
        }

    exec_jules = jules_runner or _default_jules_runner
    proc = exec_jules(cmd, 120)
    if proc.returncode != 0:
        raise RuntimeError(f"jules remote new failed: {(proc.stderr or proc.stdout).strip()}")

    out_text = (proc.stdout or "").strip()
    url_m = re.search(r"https://jules\.google\.com/[^\s]+", out_text)
    id_m = re.search(r"(?:session(?:\s+id)?[:#\s]+|/)(\d{4,})", out_text, re.IGNORECASE)
    if not id_m:
        id_m = re.search(r"\b(\d{6,})\b", out_text)
    session_id = id_m.group(1) if id_m else None
    session_url = url_m.group(0) if url_m else (f"https://jules.google.com/session/{session_id}" if session_id else None)

    jules_payload = {
        "jules_repo": jules_repo,
        "session_id": session_id,
        "session_url": session_url,
        "raw_output": out_text[:1000],
        "dispatched_at": utc_now_iso(),
    }
    atomic_write_json(rec_dir / "jules_session.json", jules_payload)
    rec["jules"] = jules_payload
    _save_record(rec_dir, rec)
    rebuild_discovery_index(store_dir)
    append_experience_entry(
        store_dir,
        {
            "discovery_id": discovery_id,
            "stage": "jules_dispatched",
            "repo": orig_repo,
            "pr_number": rec.get("pr_number"),
            "status": status,
            "issue_title": title,
            "session_id": session_id,
            "jules_url": session_url,
            "timestamp": jules_payload["dispatched_at"],
        },
    )
    return {"discovery_id": discovery_id, "status": "dispatched", "dry_run": False, **jules_payload}


def pull_jules_result(
    store_dir: Path,
    discovery_id: str,
    *,
    session_id: str | None = None,
    jules_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Pull a completed Jules session patch via `jules remote pull --session <id>`."""
    rec_dir, rec = _load_record(store_dir, discovery_id)
    jules_info = dict(rec.get("jules") or {})
    sid = str(session_id or jules_info.get("session_id") or "").strip()
    if not sid:
        raise ValueError(f"No Jules session_id found for {discovery_id}; pass --session-id")

    exec_jules = jules_runner or _default_jules_runner
    proc = exec_jules(["jules", "remote", "pull", "--session", sid], 120)
    if proc.returncode != 0:
        raise RuntimeError(f"jules remote pull failed: {(proc.stderr or proc.stdout).strip()}")

    diff_text = proc.stdout or ""
    patch_path = rec_dir / "jules_patch.diff"
    atomic_write_text(patch_path, diff_text)
    hygiene_ok, violations = sanitize_and_check_issue_draft("jules_patch", diff_text or "(empty)")

    jules_info.update(
        {
            "session_id": sid,
            "patch_path": str(patch_path),
            "patch_bytes": len(diff_text.encode("utf-8")),
            "hygiene_ok": hygiene_ok,
            "hygiene_violations": violations,
            "pulled_at": utc_now_iso(),
        }
    )
    atomic_write_json(rec_dir / "jules_session.json", jules_info)
    rec["jules"] = jules_info
    _save_record(rec_dir, rec)
    rebuild_discovery_index(store_dir)
    append_experience_entry(
        store_dir,
        {
            "discovery_id": discovery_id,
            "stage": "jules_pulled",
            "repo": str(rec.get("repo") or ""),
            "pr_number": rec.get("pr_number"),
            "status": str(rec.get("status") or ""),
            "session_id": sid,
            "jules_url": jules_info.get("session_url"),
            "timestamp": jules_info["pulled_at"],
        },
    )
    return {"discovery_id": discovery_id, "status": "pulled", **jules_info}
