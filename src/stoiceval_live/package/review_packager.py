"""History-carved, metadata-sanitized blind packaging for PR review tasks."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
from typing import Any

from stoiceval_live.select.review_miner import ReviewSnapshotCandidate
from stoiceval_live.utils import atomic_write_json

CONSTITUTION_DOCS: tuple[str, ...] = (
    "CONTRIBUTING.md",
    "CONTRIBUTING.rst",
    "ARCHITECTURE.md",
    "MAINTAINERS.md",
    ".github/CONTRIBUTING.md",
    ".github/MAINTAINER.md",
    "CODEOWNERS",
    ".github/CODEOWNERS",
)

MENTION_RE = re.compile(r"(?<![\w/])@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
GH_PR_LINK_RE = re.compile(
    r"https?://github\.com/[^\s)]+/(?:pull|issues|actions/runs|commit)/[^\s)]+"
)
PR_REF_RE = re.compile(r"(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|(?<!\w))#\d+\b")
BADGE_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")


_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_CHECKLIST_SECTION_RE = re.compile(
    r"^#{1,6}\s*Checklist\b.*?(?=^#{1,6}\s|\Z)", re.DOTALL | re.IGNORECASE | re.MULTILINE
)
_CI_LINE_RE = re.compile(
    r"(/tag-and-rerun-ci|/rerun|rerun-failed|ci status)", re.IGNORECASE
)
_REVIEW_DRIFT_LINE_RE = re.compile(
    r"(per (the )?review|as suggested by|addressed (the )?review|review feedback|"
    r"updated (per|after) (feedback|review))",
    re.IGNORECASE,
)


def strip_pr_boilerplate(text: str) -> str:
    """Deterministically drop templates, CI commands and post-review narration from a PR body."""
    cleaned = _HTML_COMMENT_RE.sub("", text or "")
    cleaned = _CHECKLIST_SECTION_RE.sub("", cleaned)
    kept = [
        line
        for line in cleaned.splitlines()
        if not _CI_LINE_RE.search(line) and not _REVIEW_DRIFT_LINE_RE.search(line)
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


# A high placeholder version keeps `minversion`-style checks in the repo's own config satisfied
# (a 0.0.0 pytest fails its own `minversion = "2.0"`).
VERSION_FILE_CONTENT = (
    '__version__ = version = "999.0.0+stoiceval"\n'
    '__version_tuple__ = version_tuple = (999, 0, 0, "stoiceval")\n'
)


def _detect_scm_version_file(git_repo: Path, base_sha: str) -> str | None:
    """Return the setuptools_scm generated version file path (repo-relative), if configured."""
    proc = subprocess.run(
        ["git", "-C", str(git_repo), "show", f"{base_sha}:pyproject.toml"],
        capture_output=True,
    )
    if proc.returncode != 0:
        return None
    try:
        data = tomllib.loads(proc.stdout.decode("utf-8", errors="replace"))
    except tomllib.TOMLDecodeError:
        return None
    scm = ((data.get("tool") or {}).get("setuptools_scm")) or {}
    rel = scm.get("version_file") or scm.get("write_to")
    return str(rel) if rel else None


def _write_base_archive(git_repo: Path, effective_base: str, out_path: Path) -> None:
    """Write deterministic base.tar.gz, injecting the setuptools_scm version file when needed."""
    version_rel = _detect_scm_version_file(git_repo, effective_base)
    with out_path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=5) as packed:
            with subprocess.Popen(
                ["git", "-C", str(git_repo), "archive", "--format=tar", effective_base],
                stdout=subprocess.PIPE,
            ) as proc:
                assert proc.stdout is not None
                if version_rel is None:
                    shutil.copyfileobj(proc.stdout, packed)
                else:
                    seen_version = False
                    with tarfile.open(fileobj=proc.stdout, mode="r|") as tin:
                        with tarfile.open(fileobj=packed, mode="w|", format=tarfile.PAX_FORMAT) as tout:
                            for member in tin:
                                if member.name == version_rel:
                                    seen_version = True
                                fileobj = tin.extractfile(member) if member.isreg() else None
                                tout.addfile(member, fileobj)
                            if not seen_version:
                                data = VERSION_FILE_CONTENT.encode("utf-8")
                                info = tarfile.TarInfo(version_rel)
                                info.size = len(data)
                                info.mtime = 0
                                info.mode = 0o644
                                tout.addfile(info, io.BytesIO(data))
                if proc.wait() != 0:
                    raise RuntimeError("git archive failed for review effective_base")


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", re.MULTILINE)


def compute_anchor_resolution(
    git_repo: Path,
    rc_sha: str,
    final_head_sha: str,
    anchors: list[dict[str, Any]],
    *,
    window: int = 5,
) -> list[bool | None]:
    """Whether code near each anchor changed between the review snapshot and the final head."""
    if not rc_sha or not final_head_sha or rc_sha == final_head_sha:
        return [None] * len(anchors)
    results: list[bool | None] = []
    for anchor in anchors:
        path = str(anchor.get("path") or "")
        if not path:
            results.append(None)
            continue
        proc = subprocess.run(
            ["git", "-C", str(git_repo), "diff", "-U0", rc_sha, final_head_sha, "--", path],
            capture_output=True,
            text=True,
            errors="replace",
        )
        if proc.returncode != 0:
            results.append(None)
            continue
        diff_text = proc.stdout
        line = anchor.get("line")
        if line is None:
            results.append(bool(diff_text.strip()))
            continue
        lo, hi = int(line) - window, int(line) + window
        hit = False
        for m in _HUNK_RE.finditer(diff_text):
            start = int(m.group(1))
            count = int(m.group(2)) if m.group(2) is not None else 1
            end = start + max(count, 1) - 1
            if start <= hi and end >= lo:
                hit = True
                break
        results.append(hit)
    return results


def sanitize_pr_text(text: str) -> str:
    """Strip social identifiers, badges, and PR/issue cross-references to prevent leakage."""
    cleaned = BADGE_IMG_RE.sub("", text or "")
    cleaned = GH_PR_LINK_RE.sub("[redacted-link]", cleaned)
    cleaned = MENTION_RE.sub("@contributor", cleaned)
    cleaned = PR_REF_RE.sub("#[redacted]", cleaned)
    return cleaned.strip()


def _resolve_effective_base(git_repo: Path, base_sha: str, head_sha: str) -> str:
    """Resolve `merge-base(base_sha, head_sha)` so unrelated `main` commits are excluded."""
    proc = subprocess.run(
        ["git", "-C", str(git_repo), "merge-base", base_sha, head_sha],
        capture_output=True,
        text=True,
    )
    resolved = proc.stdout.strip()
    if proc.returncode == 0 and resolved:
        return resolved
    return base_sha


def _detect_constitution_docs(git_repo: Path, base_sha: str) -> list[str]:
    present: list[str] = []
    for rel in CONSTITUTION_DOCS:
        proc = subprocess.run(
            ["git", "-C", str(git_repo), "cat-file", "-e", f"{base_sha}:{rel}"],
            capture_output=True,
        )
        if proc.returncode == 0:
            present.append(rel)
    return present


def build_review_package(
    candidate: ReviewSnapshotCandidate,
    git_repo: Path,
    dest_dir: Path,
) -> Path:
    """Create a history-carved, blind PR review package + isolated ground_truth.json.

    Package layout:
      - blind/base.tar.gz       (git archive at base_sha; ZERO .git history)
      - blind/pr.patch          (git diff base_sha..head_sha)
      - blind/PR_CONTEXT.md     (sanitized PR title, body, and repo guide pointers)
      - ground_truth.json       (evaluator-only label, anchors, revert info, hardware)
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    blind_dir = dest_dir / "blind"
    blind_dir.mkdir(parents=True, exist_ok=True)

    effective_base = _resolve_effective_base(git_repo, candidate.base_sha, candidate.head_sha)

    with tempfile.TemporaryDirectory(dir=dest_dir) as scratch:
        stage = Path(scratch)
        patch = subprocess.check_output(
            [
                "git",
                "-C",
                str(git_repo),
                "diff",
                "--binary",
                effective_base,
                candidate.head_sha,
            ]
        )
        if not patch:
            raise ValueError(
                f"Empty diff between {effective_base} and {candidate.head_sha}"
            )
        (stage / "pr.patch").write_bytes(patch)

        _write_base_archive(git_repo, effective_base, stage / "base.tar.gz")

        guides = _detect_constitution_docs(git_repo, effective_base)
        sanitized_title = sanitize_pr_text(candidate.title)
        sanitized_body = sanitize_pr_text(strip_pr_boilerplate(candidate.body)) or "(No description provided.)"
        guide_section = (
            "\n".join(f"- `{g}`" for g in guides)
            if guides
            else "- (Inspect repository root for style/architecture conventions.)"
        )
        context_md = (
            f"# Pull Request Review Task\n\n"
            f"## Title\n{sanitized_title}\n\n"
            f"## Description\n{sanitized_body}\n\n"
            f"## Repository Guidelines Available in Workspace\n{guide_section}\n\n"
            f"## Instructions\n"
            f"Review `pr.patch` against the baseline repository in this workspace.\n"
            f"Decide whether this PR snapshot should be `merge_ready`, `request_changes`, or `reject`.\n"
            f"If you flag a correctness, regression, or edge-case bug, include a reproducible `poc_patch`.\n"
        )
        (stage / "PR_CONTEXT.md").write_text(context_md, encoding="utf-8")

        for fname in ("base.tar.gz", "pr.patch", "PR_CONTEXT.md"):
            (stage / fname).replace(blind_dir / fname)

    actual_files = [
        line.strip()
        for line in subprocess.check_output(
            [
                "git",
                "-C",
                str(git_repo),
                "diff",
                "--name-only",
                effective_base,
                candidate.head_sha,
            ],
            text=True,
        ).splitlines()
        if line.strip()
    ]

    gt: dict[str, Any] = candidate.to_dict()
    if (
        candidate.label == "request_changes"
        and candidate.final_head_sha
        and candidate.final_head_sha != candidate.head_sha
    ):
        resolution = compute_anchor_resolution(
            git_repo, candidate.head_sha, candidate.final_head_sha, list(gt.get("anchors") or [])
        )
        for anchor_dict, resolved in zip(gt.get("anchors") or [], resolution):
            anchor_dict["addressed_by_code"] = resolved
        post = subprocess.run(
            ["git", "-C", str(git_repo), "diff", candidate.head_sha, candidate.final_head_sha],
            capture_output=True,
        )
        if post.returncode == 0 and post.stdout:
            # evaluator-only: lives at the package root, never inside blind/
            (dest_dir / "post_review.patch").write_bytes(post.stdout)
    if actual_files:
        gt["changed_files"] = actual_files
    gt["effective_base_sha"] = effective_base
    gt["constitution_docs"] = guides
    atomic_write_json(dest_dir / "ground_truth.json", gt)
    return dest_dir


def export_blind_review_workspace(package_dir: Path, destination: Path) -> Path:
    """Unpack ONLY blind artifacts into `destination`, guaranteeing zero ground-truth or .git leakage."""
    blind_dir = package_dir / "blind"
    if not (blind_dir / "base.tar.gz").is_file():
        raise FileNotFoundError(f"Missing blind/base.tar.gz in {package_dir}")

    destination.mkdir(parents=True, exist_ok=True)
    repo_dir = destination / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(blind_dir / "base.tar.gz", "r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(repo_dir, filter="data")
        else:
            tf.extractall(repo_dir)

    if (repo_dir / ".git").exists():
        shutil.rmtree(repo_dir / ".git")

    shutil.copyfile(blind_dir / "pr.patch", destination / "pr.patch")
    shutil.copyfile(blind_dir / "PR_CONTEXT.md", destination / "PR_CONTEXT.md")
    return destination


def _anchors_support_fix_pair(anchors: list[dict[str, Any]]) -> bool:
    """Pair only when a blocking anchor was demonstrably addressed by code.

    Legacy packages without any `addressed_by_code` info keep the old behaviour.
    """
    if not any(a.get("addressed_by_code") is not None for a in anchors):
        return True
    marked = any(a.get("blocking") is not None for a in anchors)
    return any(
        a.get("addressed_by_code") is True and (a.get("blocking") is True if marked else True)
        for a in anchors
    )


def build_after_fix_counterpart(
    package_dir: Path,
    git_repo: Path,
    dest_dir: Path,
) -> Path | None:
    """Build an after-fix (`final_head_sha`) blind `merge_ready` package paired with a `request_changes` package."""
    gt_path = package_dir / "ground_truth.json"
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    if gt.get("label") != "request_changes":
        return None
    head_sha = str(gt.get("head_sha") or "").strip()
    final_head_sha = str(gt.get("final_head_sha") or "").strip()
    if not final_head_sha or final_head_sha == head_sha:
        return None
    if not _anchors_support_fix_pair(list(gt.get("anchors") or [])):
        return None

    after_cand = ReviewSnapshotCandidate(
        repo=str(gt["repo"]),
        pr_number=int(gt["pr_number"]),
        label="merge_ready",
        base_sha=str(gt["base_sha"]),
        head_sha=final_head_sha,
        snapshot_ts=str(gt.get("snapshot_ts") or ""),
        title=str(gt.get("title") or ""),
        body=str(gt.get("body") or ""),
        changed_files=list(gt.get("changed_files") or []),
        hardware=str(gt.get("hardware") or "cpu"),
        source_url=str(gt.get("source_url") or ""),
        final_head_sha=final_head_sha,
        anchors=[],
    )
    build_review_package(after_cand, git_repo, dest_dir)
    after_gt_path = dest_dir / "ground_truth.json"
    after_gt = json.loads(after_gt_path.read_text(encoding="utf-8"))
    after_gt["pair_role"] = "after_fix"
    after_gt["pair_origin_task_id"] = str(gt.get("task_id") or package_dir.name)
    after_gt["pair_origin_head_sha"] = head_sha
    atomic_write_json(after_gt_path, after_gt)
    return dest_dir
