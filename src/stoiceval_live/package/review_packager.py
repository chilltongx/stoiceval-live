"""History-carved, metadata-sanitized blind packaging for PR review tasks."""

from __future__ import annotations

import gzip
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
from typing import Any

from stoiceval_live.select.review_miner import ReviewSnapshotCandidate
from stoiceval_live.utils import atomic_write_json, format_iso, parse_instant, sha256_file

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


def _scm_compat_version(repo: Path, base: str, cutoff: str) -> tuple[str, tuple, str]:
    """Use an ancestor tag visible at review time, never a synthetic upper bound."""
    fallback = ("0.0.0+stoiceval", (0, 0, 0, "stoiceval"), "unverified_fallback")
    git = ["git", "-C", str(repo)]
    result = subprocess.run(
        [*git, "describe", "--tags", "--abbrev=0", "--match", "[0-9]*", "--match", "v[0-9]*", base],
        text=True,
        capture_output=True,
    )
    tag = result.stdout.strip()
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(\.?dev\d+|a\d+|b\d+|rc\d+)?", tag)
    if result.returncode or not match:
        return fallback
    created = subprocess.check_output(
        [*git, "for-each-ref", "--format=%(creatordate:iso-strict)", f"refs/tags/{tag}"], text=True
    ).strip()
    try:
        if parse_instant(created) > parse_instant(cutoff):
            return fallback
    except ValueError:
        return fallback
    parts = tuple(int(value) for value in match.groups()[:3])
    if match[4]:
        parts += (match[4].lstrip("."),)
    return tag.removeprefix("v"), parts, "ancestor_tag"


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


def _write_base_archive(
    git_repo: Path, effective_base: str, out_path: Path, cutoff: str
) -> dict[str, str] | None:
    """Write deterministic base.tar.gz, injecting the setuptools_scm version file when needed."""
    version_rel = _detect_scm_version_file(git_repo, effective_base)
    version_info = None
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
                        with tarfile.open(
                            fileobj=packed, mode="w|", format=tarfile.PAX_FORMAT
                        ) as tout:
                            for member in tin:
                                if member.name == version_rel:
                                    seen_version = True
                                fileobj = tin.extractfile(member) if member.isreg() else None
                                tout.addfile(member, fileobj)
                            if not seen_version:
                                version, parts, origin = _scm_compat_version(
                                    git_repo, effective_base, cutoff
                                )
                                version_info = {
                                    "path": version_rel,
                                    "value": version,
                                    "origin": origin,
                                }
                                data = (
                                    f"__version__ = version = {version!r}\n"
                                    f"__version_tuple__ = version_tuple = {parts!r}\n"
                                ).encode()
                                info = tarfile.TarInfo(version_rel)
                                info.size = len(data)
                                info.mtime = 0
                                info.mode = 0o644
                                tout.addfile(info, io.BytesIO(data))
                if proc.wait() != 0:
                    raise RuntimeError("git archive failed for review effective_base")
    return version_info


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
    raise ValueError("Cannot establish a common base for this review snapshot")


def _context_policy(candidate: ReviewSnapshotCandidate) -> str:
    try:
        snapshot = parse_instant(candidate.snapshot_ts)
        if candidate.body_edited_after_snapshot or (
            candidate.last_edited_at and parse_instant(candidate.last_edited_at) > snapshot
        ):
            return "withheld_late_edit"
        if candidate.last_edited_at is None:
            return "withheld_unknown_time"
    except ValueError:
        return "withheld_unknown_time"
    return "as_of_snapshot"


_RANGES = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


class _NoRepair(ValueError):
    """There is no attributable, independently applicable local repair."""


def _anchor_edits(
    delta: bytes, anchors: list[dict[str, Any]], support: dict[str, str]
) -> list[tuple[slice, slice]]:
    edits = []
    pending = set(support)
    for match in _RANGES.finditer(delta):
        old_start, old_count = int(match[1]), int(match[2] or 1)
        new_start, new_count = int(match[3]), int(match[4] or 1)
        touched = False
        for anchor in anchors:
            line = anchor.get("line")
            if line and old_start - 5 <= int(line) < old_start + max(1, old_count) + 5:
                anchor["addressed_by_code"] = True
                touched |= anchor.get("blocking") is not False
        key = str(old_start)
        if touched or key in pending:
            pending.discard(key)
            old_offset = old_start - int(old_count > 0)
            new_offset = new_start - int(new_count > 0)
            edits.append(
                (
                    slice(old_offset, old_offset + old_count),
                    slice(new_offset, new_offset + new_count),
                )
            )
    if pending:
        raise _NoRepair("unknown_support_hunk")
    return edits


def _restore_moved_imports(
    delta: bytes, edits: list[tuple[slice, slice]], original: list[bytes], target: list[bytes]
) -> None:
    """Keep a removed local import when the same statement was hoisted outside the anchor."""
    removed = {
        line.strip()
        for old, _ in edits
        for line in original[old]
        if line.lstrip().startswith((b"import ", b"from "))
    }
    if not removed:
        return
    for match in _RANGES.finditer(delta):
        if match[2] != b"0" or int(match[4] or 1) != 1:
            continue
        start, index = int(match[1]), int(match[3]) - 1
        extra = (slice(start, start), slice(index, index + 1))
        if target[index].rstrip() in removed and extra not in edits:
            edits.append(extra)
    edits.sort(key=lambda edit: edit[0].start)


def _project_repair(
    repo: Path, candidate: ReviewSnapshotCandidate, base: str, anchors: list[dict[str, Any]]
) -> tuple[bytes, bytes, str]:
    """Reapply the final PR (not upstream drift), then splice anchored edits in old coordinates."""
    paths = sorted(
        {anchor["path"] for anchor in anchors if anchor.get("path") and anchor.get("line")}
    )
    if not paths:
        raise _NoRepair("no_localizable_anchor")
    for path, support in candidate.repair_support.items():
        source = Path(path)
        if (
            path not in paths
            or set(source.parts) & {"test", "testing", "tests", "docs", "changelog"}
            or source.stem.startswith("test_")
            or source.stem.endswith("_test")
            or not isinstance(support, dict)
            or not support
            or not all(isinstance(reason, str) and reason.strip() for reason in support.values())
        ):
            raise _NoRepair("invalid_support_scope")
    try:
        final_base = _resolve_effective_base(repo, candidate.base_sha, candidate.final_head_sha)
    except ValueError as exc:
        raise _NoRepair("unknown_repair_base") from exc
    git = ["git", "-C", str(repo.resolve()), "--literal-pathspecs"]
    head = candidate.head_sha
    objects = subprocess.check_output(
        [*git, "rev-parse", "--path-format=absolute", "--git-path", "objects"], text=True
    ).strip()
    with tempfile.TemporaryDirectory() as scratch:
        env = dict(
            os.environ,
            GIT_INDEX_FILE=str(Path(scratch) / "index"),
            GIT_OBJECT_DIRECTORY=scratch,
            GIT_ALTERNATE_OBJECT_DIRECTORIES=objects,
        )

        def run(*args: str, content: bytes | None = None) -> bytes:
            return subprocess.check_output([*git, *args], env=env, input=content)

        diff = ["diff", "--no-renames", "--no-ext-diff", "--no-textconv"]
        active = set(
            os.fsdecode(
                run(
                    *diff,
                    "--diff-filter=AM",
                    "--name-only",
                    "-z",
                    final_base,
                    candidate.final_head_sha,
                    "--",
                    *paths,
                )
            ).split("\0")
        )
        known = run("ls-tree", "-z", head, "--", *paths).split(b"\0")
        modes = {}
        for entry in known:
            if entry:
                info, _, name = entry.partition(b"\t")
                modes[os.fsdecode(name)] = info.split()[0].decode()
        paths = [
            path for path in paths if path in active and modes.get(path) in {"100644", "100755"}
        ]
        if not paths:
            raise _NoRepair("no_final_pr_change_on_anchor_paths")
        if not set(candidate.repair_support) <= set(paths):
            raise _NoRepair("unattributable_support_path")
        run("read-tree", base)
        proposed = run(*diff, "--binary", final_base, candidate.final_head_sha, "--", *paths)
        applied = subprocess.run(
            [*git, "apply", "--cached", "--whitespace=nowarn", "-"],
            input=proposed,
            env=env,
            capture_output=True,
        )
        if applied.returncode:
            raise _NoRepair("final_pr_does_not_apply_to_original_base")
        updates = {}
        for path in paths:
            delta = run(*diff, "--cached", "-U0", head, "--", path)
            edits = _anchor_edits(
                delta,
                [anchor for anchor in anchors if anchor.get("path") == path],
                candidate.repair_support.get(path, {}),
            )
            if not edits:
                continue
            original = io.BytesIO(run("cat-file", "blob", f"{head}:{path}")).readlines()
            target = io.BytesIO(run("cat-file", "blob", f":{path}")).readlines()
            if path.endswith((".py", ".pyi")):
                _restore_moved_imports(delta, edits, original, target)
            for old_span, new_span in reversed(edits):
                original[old_span] = target[new_span]
            content = b"".join(original)
            if path.endswith((".py", ".pyi")):
                try:
                    compile(content, path, "exec", dont_inherit=True)
                except (SyntaxError, ValueError) as exc:
                    raise _NoRepair("invalid_projected_python") from exc
            updates[path] = run("hash-object", "-w", "--stdin", content=content).decode().strip()
        if not updates or not any(
            anchor.get("addressed_by_code") and anchor.get("blocking") is not False
            for anchor in anchors
        ):
            raise _NoRepair("no_attributable_anchor_change")
        run("read-tree", head)
        for path, oid in updates.items():
            run("update-index", "--cacheinfo", modes[path], oid, path)
        post = run(*diff, "--cached", "--binary", head)
        fixed = run(*diff, "--cached", "--binary", base)
        return post, fixed, final_base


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

        version_info = _write_base_archive(git_repo, effective_base, stage / "base.tar.gz", candidate.snapshot_ts)

        guides = _detect_constitution_docs(git_repo, effective_base)
        policy = _context_policy(candidate)
        title = candidate.title if policy == "as_of_snapshot" else ""
        body = candidate.body if policy == "as_of_snapshot" else ""
        sanitized_title = sanitize_pr_text(title) or "Review the proposed change"
        sanitized_body = sanitize_pr_text(strip_pr_boilerplate(body)) or "(No description provided.)"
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
            f"If you flag a correctness, regression, or edge-case bug, include a reproducible `poc_file` or strict `poc_patch` with its test command.\n"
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
    if version_info:
        gt["scm_compat_version"] = version_info
    gt.update(title=title, body=body, context_policy=policy)
    for filename in ("post_review.patch", "fixed.patch", "env_smoke.json", "review_supervision.json"):
        (dest_dir / filename).unlink(missing_ok=True)
    if (
        candidate.label == "request_changes"
        and candidate.final_head_sha
        and candidate.final_head_sha != candidate.head_sha
    ):
        for anchor in gt["anchors"]:
            anchor["addressed_by_code"] = False if anchor.get("line") else None
        try:
            post, fixed, final_base = _project_repair(git_repo, candidate, effective_base, gt["anchors"])
            if not post or not fixed or fixed == patch:
                raise _NoRepair("no_nonempty_anchor_local_counterfactual")
        except _NoRepair as exc:
            for anchor in gt["anchors"]:
                anchor["addressed_by_code"] = None
            gt["repair_unavailable"] = str(exc)
        else:
            (dest_dir / "post_review.patch").write_bytes(post)
            (dest_dir / "fixed.patch").write_bytes(fixed)
            gt["repair"] = {
                "kind": "same_base_projection_v2",
                "source_base_sha": final_base,
                "base_sha": effective_base,
                "source_sha": candidate.final_head_sha,
                "base_archive_sha256": sha256_file(blind_dir / "base.tar.gz"),
                "proposal_sha256": sha256_file(blind_dir / "pr.patch"),
                "sha256": sha256_file(dest_dir / "fixed.patch"),
            }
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
    """Use the same public context and base; the final head is evidence, not a replacement tree."""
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

    fixed = package_dir / "fixed.patch"
    repair = gt.get("repair") or {}
    if not fixed.is_file() or repair.get("base_sha") != gt.get("effective_base_sha"):
        return None
    if sha256_file(fixed) != repair.get("sha256") or repair.get("source_sha") != final_head_sha:
        raise ValueError("Counterfactual does not match its repair evidence")
    blind = dest_dir / "blind"
    blind.mkdir(parents=True, exist_ok=True)
    for name in ("base.tar.gz", "PR_CONTEXT.md"):
        shutil.copyfile(package_dir / "blind" / name, blind / name)
    shutil.copyfile(fixed, blind / "pr.patch")
    for name in ("post_review.patch", "fixed.patch", "env_smoke.json", "review_supervision.json"):
        (dest_dir / name).unlink(missing_ok=True)
    after_gt_path = dest_dir / "ground_truth.json"
    after_gt = {key: gt[key] for key in (
        "repo", "pr_number", "base_sha", "effective_base_sha", "title", "body", "hardware",
        "source_url", "final_head_sha", "constitution_docs", "context_policy", "scm_compat_version",
    ) if key in gt}
    slug = gt["repo"].split("/")[-1].lower().replace("_", "-")
    after_gt.update(
        task_id=f"{slug}-pr-{gt['pr_number']}-{final_head_sha[:8]}",
        label="merge_ready", anchors=[], head_sha=final_head_sha,
        snapshot_ts=format_iso(parse_instant(subprocess.check_output(
            ["git", "-C", str(git_repo), "show", "-s", "--format=%cI", final_head_sha], text=True
        ).strip())),
        context_cutoff_ts=gt["snapshot_ts"], projected_patch_sha256=repair["sha256"],
        changed_files=re.findall(r"^diff --git a/.* b/(.+)$", fixed.read_text(errors="replace"), re.M),
    )
    after_gt["pair_role"] = "after_fix"
    after_gt["pair_origin_task_id"] = str(gt.get("task_id") or package_dir.name)
    after_gt["pair_origin_head_sha"] = head_sha
    atomic_write_json(after_gt_path, after_gt)
    return dest_dir
