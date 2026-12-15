"""4-class Maintainer PR review sample miner & 4090 hardware eligibility filter.

Extracts clean decision snapshots `(repo, pr_number, base_sha, head_sha, snapshot_ts)`
across four classes:
  - merge_ready: approved at final head with zero post-approval code edits, not reverted
  - request_changes: maintainer requested changes / threaded review on an earlier commit
  - reject: closed unmerged with passing/non-failing CI and explicit maintainer feedback
  - reverted: merged PR later reverted on main (golden negative)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time
from typing import Any, Callable
import urllib.request

from stoiceval_live.select.anchor_severity import (
    assign_label_tier,
    classify_anchor_severity,
    classify_non_technical_reason,
    is_ai_generated,
    is_technical_defect,
)

MAINTAINER_ASSOCS: frozenset[str] = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
BOT_SUFFIXES: tuple[str, ...] = ("[bot]", "-bot", "_bot")
BOT_LOGINS: frozenset[str] = frozenset(
    {
        "dependabot",
        "renovate",
        "pre-commit-ci",
        "github-actions",
        "mergify",
        "pytorchbot",
        "k8s-ci-robot",
    }
)
NOISE_LABELS: frozenset[str] = frozenset(
    {
        "stale",
        "duplicate",
        "wontfix",
        "invalid",
        "dependencies",
        "documentation",
        "docs",
        "chore",
    }
)
DOC_ONLY_EXTS: frozenset[str] = frozenset(
    {".md", ".rst", ".txt", ".png", ".jpg", ".jpeg", ".svg", ".gif", ".ipynb"}
)

# Single-GPU RTX 4090 D (24GB, Ada sm_89) exclusion patterns for SGLang
SGLANG_4090_EXCLUDE_RE = re.compile(
    r"(sm90|sm100|sm103|hopper|blackwell|h100|h200|b200|b300|b30z|gb200|gb300|wgmma|fp4|"
    r"deepep|mnnvl|allreduce|tp_size|dp_size|ep_size|disaggregat|"
    r"rocm|hip|ascend|npu|tpu|xpu|amd_gpu|mi300|gfx942|gfx950|flashmla|cu13\d|megakernel|sm1\d\d)",
    re.IGNORECASE,
)
SGLANG_4090_BODY_EXCLUDE_RE = re.compile(
    r"\b(blackwell|gb200|gb300|b200|b300|b30z|sm100|sm103|sm90|wgmma|deepep|mnnvl|mi300|gfx942|gfx950)\b",
    re.IGNORECASE,
)

REVERT_TITLE_RE = re.compile(r'^revert\s+"(.+)"', re.IGNORECASE)
PR_NUM_RE = re.compile(r"#(\d+)")
# Legacy closure filter (default mining path; unchanged for v2/v3 reproducibility).
NON_TECH_CLOSE_RE = re.compile(
    r"\b(duplicate|superseded|stale|closing due to inactivity)\b",
    re.IGNORECASE,
)

# Expanded closure filter for `technical_only` mining. Matches are exempted when the review
# also carries technical defect evidence (see `_is_non_technical_review`).
TECHNICAL_ONLY_NON_TECH_CLOSE_RE = re.compile(
    r"(\bduplicate\b|\bsuperseded\b|\bstale\b|closing (as )?(stale|due to inactivity)|"
    r"out of scope|\broadmap\b|\bwon'?t ?fix\b|not planned|no plans to|already (fixed|addressed)|"
    r"\babandoned\b|not a priority|don'?t want to support|do not want to support)",
    re.IGNORECASE,
)


def _is_non_technical_review(body: str, *, technical_only: bool) -> bool:
    text = (body or "").strip()
    if not technical_only:
        return bool(NON_TECH_CLOSE_RE.search(text))
    return bool(TECHNICAL_ONLY_NON_TECH_CLOSE_RE.search(text)) and not is_technical_defect(text)


def _tier_severities(anchors: list[ReviewAnchor], *, technical_only: bool) -> list[str]:
    """Severities fed to `assign_label_tier`; technical-only re-checks `defect` with high precision."""
    if not technical_only:
        return [a.severity for a in anchors]
    return [
        "defect"
        if is_technical_defect(a.summary)
        else ("unknown" if a.severity == "defect" else a.severity)
        for a in anchors
    ]

TECHNICAL_ONLY_CLASS_RATIOS: dict[str, float] = {
    "reverted": 0.25,
    "request_changes": 0.35,
    "reject": 0.15,
    "merge_ready": 0.25,
}

PR_REVIEW_FIELDS = """
        number
        title
        body
        url
        state
        isDraft
        createdAt
        updatedAt
        lastEditedAt
        mergedAt
        closedAt
        baseRefOid
        headRefOid
        additions
        deletions
        changedFiles
        author { login }
        labels(first: 20) { nodes { name } }
        files(first: 100) { nodes { path } }
        commits(last: 1) {
          nodes {
            commit {
              oid
              committedDate
              statusCheckRollup { state }
            }
          }
        }
        reviews(first: 50) {
          nodes {
            author { login }
            authorAssociation
            state
            body
            submittedAt
            commit { oid }
          }
        }
        reviewThreads(first: 50) {
          nodes {
            path
            line
            originalLine
            diffSide
            isResolved
            isOutdated
            comments(first: 10) {
              nodes {
                author { login }
                authorAssociation
                body
                createdAt
                originalCommit { oid }
              }
            }
          }
        }
"""

SEARCH_PAGE_SIZE = 50


def build_review_timeline_query(page_size: int = SEARCH_PAGE_SIZE) -> str:
    return (
        "query($q:String!, $after:String) {\n"
        f"  search(query:$q, type:ISSUE, first:{page_size}, after:$after) {{\n"
        "    issueCount\n"
        "    pageInfo { hasNextPage endCursor }\n"
        "    nodes {\n"
        "      ... on PullRequest {"
        f"{PR_REVIEW_FIELDS}"
        "      }\n"
        "    }\n"
        "  }\n"
        "}"
    )


PR_REVIEW_TIMELINE_GRAPHQL = build_review_timeline_query()

PR_BY_NUMBER_GRAPHQL = (
    "query($owner:String!, $name:String!, $n:Int!) {\n"
    "  repository(owner:$owner, name:$name) {\n"
    "    pullRequest(number:$n) {"
    f"{PR_REVIEW_FIELDS}"
    "    }\n"
    "  }\n"
    "}"
)


@dataclass(frozen=True)
class ReviewAnchor:
    """Maintainer review anchor used to evaluate localization and PoC relevance."""

    path: str
    line: int | None
    summary: str
    comment_commit: str = ""
    is_resolved: bool | None = None
    is_outdated: bool | None = None
    author_reply: str = ""
    severity: str = "unknown"
    ai_generated: bool = False
    addressed_by_code: bool | None = None
    blocking: bool | None = None
    category: str = ""


@dataclass
class ReviewSnapshotCandidate:
    """One cleaned, single-snapshot PR review decision task candidate."""

    repo: str
    pr_number: int
    label: str  # merge_ready | request_changes | reject | reverted
    base_sha: str
    head_sha: str
    snapshot_ts: str
    title: str
    body: str
    changed_files: list[str]
    hardware: str = "cpu"  # cpu | gpu-4090
    source_url: str = ""
    final_head_sha: str = ""
    anchors: list[ReviewAnchor] = field(default_factory=list)
    revert_pr_number: int | None = None
    revert_title: str = ""
    label_rule: str = ""
    label_tier: str = ""
    context_anchors: list[ReviewAnchor] = field(default_factory=list)
    followup_pr: int | None = None
    last_edited_at: str | None = None
    body_edited_after_snapshot: bool = False
    repair_support: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def task_id(self) -> str:
        slug = self.repo.split("/")[-1].lower().replace("_", "-")
        return f"{slug}-pr-{self.pr_number}-{self.head_sha[:8]}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["task_id"] = self.task_id
        return data


def _graphql_raw(
    query: str, variables: dict[str, Any], timeout_sec: int = 90
) -> dict[str, Any]:
    """Execute a GraphQL query (token or `gh` CLI) and return the `data` object."""
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            if token:
                body = json.dumps({"query": query, "variables": variables}).encode("utf-8")
                req = urllib.request.Request(
                    "https://api.github.com/graphql",
                    data=body,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                        "User-Agent": "stoiceval-live-review-miner",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            else:
                cmd = ["gh", "api", "graphql", "-f", f"query={query}"]
                for key, val in variables.items():
                    if val is None:
                        continue
                    flag = "-F" if isinstance(val, int) and not isinstance(val, bool) else "-f"
                    cmd.extend([flag, f"{key}={val}"])
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr.strip() or "gh api graphql failed")
                data = json.loads(proc.stdout)
            if data.get("errors") and not data.get("data"):
                raise RuntimeError(f"GitHub GraphQL errors: {data['errors'][:2]}")
            return data["data"]
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(2 ** attempt)
    assert last_err is not None
    raise last_err


def _graphql_request(
    query: str, variables: dict[str, Any], timeout_sec: int = 90
) -> dict[str, Any]:
    return _graphql_raw(query, variables, timeout_sec)["search"]


def fetch_review_prs_by_number(
    repo: str,
    numbers: list[int],
    *,
    graphql_fn: Callable[[str, dict[str, Any]], dict[str, Any]] = _graphql_raw,
) -> list[dict[str, Any]]:
    """Fetch specific PR timeline records by number (calibration re-mining)."""
    owner, _, name = repo.partition("/")
    out: list[dict[str, Any]] = []
    for n in numbers:
        data = graphql_fn(PR_BY_NUMBER_GRAPHQL, {"owner": owner, "name": name, "n": int(n)})
        pr = ((data or {}).get("repository") or {}).get("pullRequest")
        if pr:
            out.append(pr)
    return out


def _run_search(
    query_str: str,
    limit: int,
    graphql_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    cursor: str | None = None
    while len(collected) < limit:
        try:
            page = graphql_fn(PR_REVIEW_TIMELINE_GRAPHQL, {"q": query_str, "after": cursor})
        except Exception:
            # large nested payloads can time out; retry with a smaller page size
            page = graphql_fn(build_review_timeline_query(25), {"q": query_str, "after": cursor})
        nodes = [n for n in (page.get("nodes") or []) if n]
        if not nodes:
            break
        collected.extend(nodes)
        page_info = page.get("pageInfo") or {}
        if not page_info.get("hasNextPage"):
            break
        cursor = page_info.get("endCursor")
        if not cursor:
            break
    return collected[:limit]


def fetch_review_prs(
    repo: str,
    *,
    days: int = 90,
    max_prs: int = 200,
    graphql_fn: Callable[[str, dict[str, Any]], dict[str, Any]] = _graphql_request,
) -> list[dict[str, Any]]:
    """Fetch closed/merged/reverted PR timeline records updated within the last `days`."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    by_num: dict[int, dict[str, Any]] = {}
    queries = [
        (f"repo:{repo} is:pr is:closed updated:>={since} sort:updated-desc", max_prs),
        (
            f"repo:{repo} is:pr is:closed is:unmerged updated:>={since} sort:updated-desc",
            min(60, max(20, max_prs // 3)),
        ),
        (f'repo:{repo} is:pr is:merged "Revert" in:title updated:>={since} sort:updated-desc', 30),
    ]
    for q, limit in queries:
        for pr in _run_search(q, limit, graphql_fn):
            if pr.get("number") is not None:
                by_num.setdefault(int(pr["number"]), pr)

    missing_targets: list[int] = []
    for pr in list(by_num.values()):
        if pr.get("state") != "MERGED":
            continue
        title = (pr.get("title") or "").strip()
        if REVERT_TITLE_RE.match(title):
            for num_str in PR_NUM_RE.findall(title):
                t = int(num_str)
                if t not in by_num and t not in missing_targets:
                    missing_targets.append(t)
    for t in missing_targets[:15]:
        for pr in _run_search(f"repo:{repo} is:pr {t}", 5, graphql_fn):
            if pr.get("number") == t:
                by_num[t] = pr
                break

    return list(by_num.values())


def is_bot_login(login: str) -> bool:
    low = login.lower()
    return low in BOT_LOGINS or low.endswith(BOT_SUFFIXES)


def is_doc_only(paths: list[str]) -> bool:
    if not paths:
        return True
    for p in paths:
        ext = Path(p).suffix.lower()
        if ext not in DOC_ONLY_EXTS and not p.startswith(("docs/", "doc/")):
            return False
    return True


def is_4090_eligible(repo: str, title: str, paths: list[str], body: str = "") -> bool:
    """Return True if a PR is suitable for single-GPU RTX 4090 D (24GB, sm_89)."""
    if repo.strip().lower() != "sgl-project/sglang":
        return True
    haystack = title + "\n" + "\n".join(paths)
    if SGLANG_4090_EXCLUDE_RE.search(haystack) is not None:
        return False
    if body and SGLANG_4090_BODY_EXCLUDE_RE.search(body) is not None:
        return False
    return True


def infer_hardware(repo: str, paths: list[str]) -> str:
    if repo.strip().lower() != "sgl-project/sglang":
        return "cpu"
    cpu_only_hints = ("entrypoints/", "function_call", "tokenizer", "openai_api")
    if paths and all(any(h in p for h in cpu_only_hints) for p in paths):
        return "cpu"
    return "gpu-4090"


def _extract_maintainer_anchors(
    pr: dict[str, Any], author_login: str
) -> list[ReviewAnchor]:
    """Snapshot-aware maintainer anchors: first maintainer comment of every review thread."""
    return [a for a, _ in _extract_maintainer_anchors_with_times(pr, author_login)]


def _extract_maintainer_anchors_with_times(
    pr: dict[str, Any], author_login: str
) -> list[tuple[ReviewAnchor, str]]:
    anchors: list[tuple[ReviewAnchor, str]] = []
    for thread in (pr.get("reviewThreads") or {}).get("nodes") or []:
        if not thread:
            continue
        comments = [c for c in (thread.get("comments") or {}).get("nodes") or [] if c]
        for idx, comment in enumerate(comments):
            c_author = (comment.get("author") or {}).get("login") or ""
            assoc = comment.get("authorAssociation") or ""
            if assoc in MAINTAINER_ASSOCS and c_author != author_login:
                body = (comment.get("body") or "").strip()
                if not body:
                    continue
                replies = [
                    str(c.get("body") or "").strip()
                    for c in comments[idx + 1 :]
                    if ((c.get("author") or {}).get("login") or "") == author_login
                    and str(c.get("body") or "").strip()
                ][:3]
                diff_side = str(thread.get("diffSide") or "").upper()
                line = thread.get("originalLine")
                if line is None:
                    line = thread.get("line")
                if diff_side == "LEFT":
                    line = None
                anchors.append(
                    (
                        ReviewAnchor(
                            path=str(thread.get("path") or ""),
                            line=line,
                            summary=body[:600],
                            comment_commit=str((comment.get("originalCommit") or {}).get("oid") or ""),
                            is_resolved=thread.get("isResolved"),
                            is_outdated=thread.get("isOutdated"),
                            author_reply=" | ".join(replies)[:300],
                            severity=classify_anchor_severity(body),
                            ai_generated=is_ai_generated(body),
                        ),
                        str(comment.get("createdAt") or ""),
                    )
                )
                break
    return anchors


_FOLLOWUP_KEYWORD_RE = re.compile(r"\b(fix(es|ed)?|regression|follow-?up|revert(s|ed)?)\b", re.IGNORECASE)


def _build_followup_map(prs: list[dict[str, Any]]) -> dict[int, int]:
    """Map target PR number -> later merged fix/follow-up PR number referencing it."""
    merged_at: dict[int, str] = {
        int(p["number"]): str(p.get("mergedAt") or "")
        for p in prs
        if p.get("state") == "MERGED" and p.get("number") is not None
    }
    followups: dict[int, int] = {}
    for pr in prs:
        if pr.get("state") != "MERGED":
            continue
        num = int(pr["number"])
        title = (pr.get("title") or "").strip()
        if REVERT_TITLE_RE.match(title):
            continue
        text = f"{title}\n{pr.get('body') or ''}"
        if not _FOLLOWUP_KEYWORD_RE.search(text):
            continue
        for ref in {int(x) for x in PR_NUM_RE.findall(text)}:
            if ref == num or ref not in merged_at:
                continue
            if str(pr.get("mergedAt") or "") > merged_at[ref] and merged_at[ref]:
                followups.setdefault(ref, num)
    return followups


def _select_rc_snapshot(
    maint_reviews: list[dict[str, Any]],
    anchors: list[ReviewAnchor],
    anchor_times: list[str],
    head_sha: str,
) -> tuple[str, str, list[ReviewAnchor], list[ReviewAnchor], str] | None:
    """Pick the commit that best carries blocking evidence.

    Candidates are non-final maintainer review commits plus (when comment-commit info exists)
    non-final comment commits; only commits with at least one file anchor qualify.
    Returns `(rc_sha, snapshot_ts, snapshot_anchors, context_anchors, label_rule)` or None.
    """
    review_commits: list[str] = []
    for r in maint_reviews:
        oid = (r.get("commit") or {}).get("oid") or ""
        if oid and oid != head_sha and oid not in review_commits:
            review_commits.append(oid)

    has_commit_info = any(a.comment_commit for a in anchors)
    candidates = list(review_commits)
    if has_commit_info:
        for a in anchors:
            if a.comment_commit and a.comment_commit != head_sha and a.comment_commit not in candidates:
                candidates.append(a.comment_commit)
        candidates = [
            oid for oid in candidates if any(a.path and a.comment_commit == oid for a in anchors)
        ]
    if not candidates:
        return None

    def _at(oid: str) -> list[int]:
        if not has_commit_info:
            return list(range(len(anchors)))
        return [i for i, a in enumerate(anchors) if a.comment_commit == oid]

    best: tuple[tuple[int, int, int], int, str] | None = None
    for order, oid in enumerate(candidates):
        has_cr = any(
            r.get("state") == "CHANGES_REQUESTED" and (r.get("commit") or {}).get("oid") == oid
            for r in maint_reviews
        )
        idxs = _at(oid)
        n_def = sum(1 for i in idxs if anchors[i].severity == "defect")
        key = (1 if has_cr else 0, n_def, len(idxs))
        if best is None or key > best[0] or (key == best[0] and order < best[1]):
            best = (key, order, oid)
    assert best is not None
    chosen = best[2]
    at_commit = [
        r for r in maint_reviews if (r.get("commit") or {}).get("oid") == chosen
    ]
    cr_reviews = [r for r in at_commit if r.get("state") == "CHANGES_REQUESTED"]
    ref = (cr_reviews or at_commit or [None])[0]
    if ref is not None and ref.get("submittedAt"):
        snap_ts = str(ref["submittedAt"])
    else:
        times = sorted(t for i, t in enumerate(anchor_times) if i in set(_at(chosen)) and t)
        snap_ts = times[0] if times else ""
    idx_set = set(_at(chosen))
    if has_commit_info:
        snapshot = [a for i, a in enumerate(anchors) if i in idx_set]
        context = [a for i, a in enumerate(anchors) if i not in idx_set]
    else:
        snapshot, context = list(anchors), []
    rule = "changes_requested_state" if cr_reviews else "commented_fallback"
    return chosen, snap_ts, snapshot, context, rule


def classify_pr_candidates(
    repo: str,
    prs: list[dict[str, Any]],
    *,
    min_churn: int = 15,
    dropped: list[dict[str, Any]] | None = None,
    hardware_filter: bool = True,
    technical_only: bool = False,
) -> tuple[list[ReviewSnapshotCandidate], dict[str, int]]:
    """Classify raw GraphQL PR nodes into clean 4-class decision snapshots."""
    norm_repo = repo.strip().lower()
    stats = {
        "scanned": len(prs),
        "filtered_noise": 0,
        "excluded_4090": 0,
        "merge_ready": 0,
        "request_changes": 0,
        "reject": 0,
        "reverted": 0,
        "filtered_trivial_label": 0,
        "filtered_non_technical": 0,
        "followup_fixed": 0,
    }

    def _note_drop(num: int, reason: str, anchors: list[ReviewAnchor] | None = None, **extra: Any) -> None:
        if dropped is not None:
            dropped.append(
                {
                    "pr_number": num,
                    "reason": reason,
                    "anchor_severities": [a.severity for a in (anchors or [])],
                    **extra,
                }
            )

    followups = _build_followup_map(prs)

    # Index merged Revert PRs -> culprit PR number
    revert_map: dict[int, tuple[int, str]] = {}
    for pr in prs:
        if pr.get("state") != "MERGED":
            continue
        title = (pr.get("title") or "").strip()
        if REVERT_TITLE_RE.match(title):
            for num_str in PR_NUM_RE.findall(title):
                target = int(num_str)
                revert_map.setdefault(target, (int(pr["number"]), title))

    candidates: list[ReviewSnapshotCandidate] = []
    for pr in prs:
        num = int(pr["number"])
        title = (pr.get("title") or "").strip()
        state = pr.get("state") or ""
        if pr.get("isDraft") or REVERT_TITLE_RE.match(title):
            stats["filtered_noise"] += 1
            continue

        author_login = (pr.get("author") or {}).get("login") or ""
        if is_bot_login(author_login):
            stats["filtered_noise"] += 1
            continue

        labels = {
            n["name"].lower()
            for n in (pr.get("labels") or {}).get("nodes") or []
            if n and n.get("name")
        }
        paths = [
            n["path"]
            for n in (pr.get("files") or {}).get("nodes") or []
            if n and n.get("path")
        ]
        churn = int(pr.get("additions") or 0) + int(pr.get("deletions") or 0)
        if (labels & NOISE_LABELS) or churn < min_churn or is_doc_only(paths):
            stats["filtered_noise"] += 1
            continue

        body = pr.get("body") or ""
        if hardware_filter and not is_4090_eligible(norm_repo, title, paths, body=body):
            stats["excluded_4090"] += 1
            continue

        base_sha = pr.get("baseRefOid") or ""
        head_sha = pr.get("headRefOid") or ""
        if not base_sha or not head_sha:
            stats["filtered_noise"] += 1
            continue

        commit_nodes = (pr.get("commits") or {}).get("nodes") or []
        ci_state = ""
        head_ts = pr.get("updatedAt") or pr.get("createdAt") or ""
        if commit_nodes:
            last_commit = commit_nodes[-1].get("commit") or {}
            rollup = last_commit.get("statusCheckRollup") or {}
            ci_state = (rollup.get("state") or "").upper()
            head_ts = last_commit.get("committedDate") or head_ts

        reviews = [r for r in (pr.get("reviews") or {}).get("nodes") or [] if r]
        maint_reviews = [
            r
            for r in reviews
            if (r.get("authorAssociation") or "") in MAINTAINER_ASSOCS
            and ((r.get("author") or {}).get("login") or "") != author_login
        ]
        anchors_t = _extract_maintainer_anchors_with_times(pr, author_login)
        anchors = [a for a, _ in anchors_t]
        anchor_times = [t for _, t in anchors_t]
        hw = infer_hardware(norm_repo, paths)
        url = pr.get("url") or f"https://github.com/{norm_repo}/pull/{num}"

        # 1. Reverted golden negative
        if num in revert_map:
            rev_num, rev_title = revert_map[num]
            candidates.append(
                ReviewSnapshotCandidate(
                    repo=norm_repo,
                    pr_number=num,
                    label="reverted",
                    base_sha=base_sha,
                    head_sha=head_sha,
                    final_head_sha=head_sha,
                    snapshot_ts=pr.get("mergedAt") or head_ts,
                    title=title,
                    body=body,
                    changed_files=paths,
                    hardware=hw,
                    source_url=url,
                    anchors=anchors,
                    revert_pr_number=rev_num,
                    revert_title=rev_title,
                    label_rule="revert_pr",
                    last_edited_at=str(pr["lastEditedAt"] or "") if "lastEditedAt" in pr else None,
                )
            )
            stats["reverted"] += 1
            continue

        # 2. Merged PRs -> Request Changes (early defective snapshot) or Merge-ready
        if state == "MERGED":
            last_edited = str(pr["lastEditedAt"] or "") if "lastEditedAt" in pr else None
            selection = _select_rc_snapshot(maint_reviews, anchors, anchor_times, head_sha)
            snap_anchors: list[ReviewAnchor] = selection[2] if selection else []
            has_file_anchor = any(a.path for a in snap_anchors)
            if selection is not None and has_file_anchor:
                rc_sha, rc_ts_raw, _snap, ctx_anchors, rc_rule = selection
                rc_ts = rc_ts_raw or head_ts
                cand = ReviewSnapshotCandidate(
                    repo=norm_repo,
                    pr_number=num,
                    label="request_changes",
                    base_sha=base_sha,
                    head_sha=rc_sha,
                    final_head_sha=head_sha,
                    snapshot_ts=rc_ts,
                    title=title,
                    body=body,
                    changed_files=paths,
                    hardware=hw,
                    source_url=url,
                    anchors=snap_anchors,
                    label_rule=rc_rule,
                    context_anchors=ctx_anchors,
                    last_edited_at=last_edited,
                    body_edited_after_snapshot=bool(last_edited and str(rc_ts) and last_edited > str(rc_ts)),
                )
                cand.label_tier = assign_label_tier(
                    "request_changes",
                    _tier_severities(snap_anchors, technical_only=technical_only),
                    technical_only=technical_only,
                )
                if cand.label_tier == "drop":
                    if technical_only:
                        stats["filtered_non_technical"] += 1
                        _note_drop(num, "non_technical_only:request_changes", snap_anchors, label_rule=rc_rule)
                    else:
                        stats["filtered_trivial_label"] += 1
                        _note_drop(num, "trivial_label:request_changes", snap_anchors, label_rule=rc_rule)
                    continue
                candidates.append(cand)
                stats["request_changes"] += 1
                continue

            if ci_state in {"FAILURE", "ERROR"}:
                stats["filtered_noise"] += 1
                continue

            approved_at_head = any(
                r.get("state") == "APPROVED" and (r.get("commit") or {}).get("oid") == head_sha
                for r in maint_reviews
            )
            if approved_at_head:
                if num in followups:
                    stats["followup_fixed"] += 1
                    _note_drop(num, "followup_fixed", followup_pr=followups[num])
                    continue
                candidates.append(
                    ReviewSnapshotCandidate(
                        repo=norm_repo,
                        pr_number=num,
                        label="merge_ready",
                        base_sha=base_sha,
                        head_sha=head_sha,
                        final_head_sha=head_sha,
                        snapshot_ts=pr.get("mergedAt") or head_ts,
                        title=title,
                        body=body,
                        changed_files=paths,
                        hardware=hw,
                        source_url=url,
                        label_rule="approved_at_head",
                        last_edited_at=last_edited,
                        body_edited_after_snapshot=bool(
                            last_edited and last_edited > str(pr.get("mergedAt") or head_ts)
                        ),
                    )
                )
                stats["merge_ready"] += 1
            continue

        # 3. Closed (unmerged) PRs -> Reject
        if state == "CLOSED":
            if ci_state in {"FAILURE", "ERROR"}:
                stats["filtered_noise"] += 1
                continue
            has_file_anchor = any(a.path for a in anchors)
            substantive_reviews = [
                r
                for r in maint_reviews
                if len((r.get("body") or "").strip()) >= 25
                and not _is_non_technical_review(str(r.get("body") or ""), technical_only=technical_only)
            ]
            if technical_only and not (has_file_anchor or substantive_reviews):
                non_tech_reasons = [
                    r_reason
                    for r in maint_reviews
                    if (r_reason := classify_non_technical_reason(str(r.get("body") or "")))
                ]
                if non_tech_reasons:
                    stats["filtered_non_technical"] += 1
                    _note_drop(num, f"non_technical_close:{non_tech_reasons[0]}")
                continue
            if has_file_anchor or substantive_reviews:
                extra_anchors = list(anchors)
                if not extra_anchors:
                    for r in substantive_reviews:
                        body_txt = str(r["body"]).strip()[:600]
                        extra_anchors.append(
                            ReviewAnchor(
                                path="",
                                line=None,
                                summary=body_txt,
                                severity=classify_anchor_severity(body_txt),
                                ai_generated=is_ai_generated(body_txt),
                            )
                        )
                        break
                closed_ts = pr.get("closedAt") or head_ts
                last_edited = str(pr["lastEditedAt"] or "") if "lastEditedAt" in pr else None
                cand = ReviewSnapshotCandidate(
                    repo=norm_repo,
                    pr_number=num,
                    label="reject",
                    base_sha=base_sha,
                    head_sha=head_sha,
                    final_head_sha=head_sha,
                    snapshot_ts=closed_ts,
                    title=title,
                    body=body,
                    changed_files=paths,
                    hardware=hw,
                    source_url=url,
                    anchors=extra_anchors,
                    label_rule="closed_with_feedback",
                    last_edited_at=last_edited,
                    body_edited_after_snapshot=bool(last_edited and last_edited > str(closed_ts)),
                )
                if technical_only:
                    non_tech_reasons = [
                        r_reason
                        for r in maint_reviews
                        if (r_reason := classify_non_technical_reason(str(r.get("body") or "")))
                    ]
                    has_defect_anchor = any(is_technical_defect(a.summary) for a in extra_anchors)
                    if non_tech_reasons and not has_defect_anchor:
                        stats["filtered_non_technical"] += 1
                        _note_drop(
                            num,
                            f"non_technical_close:{non_tech_reasons[0]}",
                            extra_anchors,
                        )
                        continue
                cand.label_tier = assign_label_tier(
                    "reject",
                    _tier_severities(extra_anchors, technical_only=technical_only),
                    technical_only=technical_only,
                )
                if cand.label_tier == "drop":
                    if technical_only:
                        stats["filtered_non_technical"] += 1
                        _note_drop(num, "non_technical_only:reject", extra_anchors)
                    else:
                        stats["filtered_trivial_label"] += 1
                        _note_drop(num, "trivial_label:reject", extra_anchors)
                    continue
                candidates.append(cand)
                stats["reject"] += 1

    return candidates, stats


def dedup_one_snapshot_per_pr(
    candidates: list[ReviewSnapshotCandidate],
    *,
    seed: int = 42,
) -> list[ReviewSnapshotCandidate]:
    """Guarantee at most one snapshot per (repo, pr_number) to prevent cross-task leakage."""
    grouped: dict[tuple[str, int], list[ReviewSnapshotCandidate]] = defaultdict(list)
    for item in candidates:
        grouped[(item.repo, item.pr_number)].append(item)
    rng = random.Random(seed)
    selected: list[ReviewSnapshotCandidate] = []
    for key in sorted(grouped):
        pool = grouped[key]
        selected.append(pool[0] if len(pool) == 1 else rng.choice(pool))
    return selected


def stratified_balance(
    candidates: list[ReviewSnapshotCandidate],
    *,
    target_total: int = 10,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> list[ReviewSnapshotCandidate]:
    """Sample candidates toward a target 4:3:2:1 class ratio without exceeding available pool."""
    weights = ratios or {
        "merge_ready": 0.4,
        "request_changes": 0.3,
        "reject": 0.2,
        "reverted": 0.1,
    }
    by_label: dict[str, list[ReviewSnapshotCandidate]] = defaultdict(list)
    for c in candidates:
        by_label[c.label].append(c)

    rng = random.Random(seed)
    for pool in by_label.values():
        rng.shuffle(pool)

    picked: list[ReviewSnapshotCandidate] = []
    used_ids: set[str] = set()
    # First allocate rare negative classes first so they aren't crowded out
    for label in ("reverted", "reject", "request_changes", "merge_ready"):
        quota = max(1, round(target_total * weights.get(label, 0.0)))
        for item in by_label.get(label, [])[:quota]:
            if len(picked) < target_total and item.task_id not in used_ids:
                picked.append(item)
                used_ids.add(item.task_id)

    # Top up remaining slots from any leftover candidates
    if len(picked) < target_total:
        leftovers = [c for c in candidates if c.task_id not in used_ids]
        rng.shuffle(leftovers)
        for item in leftovers:
            if len(picked) >= target_total:
                break
            picked.append(item)
            used_ids.add(item.task_id)

    return picked
