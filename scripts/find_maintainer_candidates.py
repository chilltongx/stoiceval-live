"""Mine revert leads, follow-up regression fix chains, and same-issue multi-PR bundles.

Preserves backward-compatible default behavior (`python scripts/find_maintainer_candidates.py *.jsonl`
emitting explicit revert leads), while adding:
  - `--chains`: mine `PR-1 -> PR-2` follow-up regression fixes, revert chains, and same-issue
    multi-PR bundles from local JSONL files or live GitHub GraphQL (`--mine-gh --days 60`).
  - Automatic cross-file quality grading (`Tier-S` / `Tier-A` / `Tier-B`) checking untouched
    cross-file fixes, test inclusion in `PR-2`, submodule coupling, and 4090 hardware compatibility.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Iterable

DEFAULT_7_REPOS: tuple[str, ...] = (
    "tobymao/sqlglot",
    "marimo-team/marimo",
    "sgl-project/sglang",
    "triton-lang/triton",
    "astral-sh/ruff",
    "pola-rs/polars",
    "duckdb/duckdb",
)

DOC_EXTS: frozenset[str] = frozenset(
    {".md", ".rst", ".txt", ".png", ".jpg", ".jpeg", ".svg", ".gif", ".ipynb", ".lock"}
)

CODE_SRC_EXTS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".rs",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".hxx",
        ".cu",
        ".cuh",
        ".td",
        ".mlir",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".sql",
    }
)

SGLANG_4090_EXCLUDE_RE = re.compile(
    r"(sm90|sm100|sm103|hopper|blackwell|h100|h200|b200|b300|gb200|gb300|wgmma|"
    r"deepep|mnnvl|disaggregat|rocm|hip|ascend|npu|tpu|xpu|mi300|gfx942|gfx950|flashmla)",
    re.IGNORECASE,
)

# Follow-up / regression fix signals referencing an earlier PR
FOLLOWUP_SIGNAL_RE = re.compile(
    r"\b("
    r"follow[- ]?up(?:\s+(?:to|of|for|from|on))?"
    r"|regression(?:\s+(?:in|from|introduced\s+by|caused\s+by|after))?"
    r"|broke(?:n)?\s+(?:in|by)"
    r"|introduced\s+(?:in|by)"
    r"|caused\s+by"
    r"|missed\s+(?:in|by|from)"
    r"|leftover\s+from"
    r"|oversight\s+in"
    r"|fix(?:es|ed)?\s+(?:bug|issue|regression|crash|panic|error|failure|breakage)?\s*(?:in|from|after|introduced\s+in)"
    r"|after\s+#\d+"
    r")\b",
    re.IGNORECASE,
)

# Direct causal PR link phrases (high precision)
CAUSAL_PR_LINK_RE = re.compile(
    r"(?:"
    r"(?:follow[- ]?up\s*(?:to|of|for|from|on)?|regression\s*(?:in|from|introduced\s+by|caused\s+by|after)|"
    r"introduced\s+(?:in|by)|caused\s+by|broke(?:n)?\s+(?:in|by)|missed\s+(?:in|by|from)|"
    r"leftover\s+from|fix(?:es|ed)?\s+(?:a\s+)?(?:bug|regression|issue|crash|panic|error|breakage)?\s*(?:in|from|after))\s*"
    r"(?:PR\s*)?(?:#(\d+)\b|https?://github\.com/[^/\s]+/[^/\s]+/pull/(\d+))"
    r")",
    re.IGNORECASE,
)

ISSUE_LINK_RE = re.compile(
    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?|part\s+of|relates?\s+to|related\s+to|towards?|address(?:es|ed)?|refs?)\s+"
    r"(?:issue\s*)?(?:#(\d+)\b|https?://github\.com/[^/\s]+/[^/\s]+/issues/(\d+))",
    re.IGNORECASE,
)

GENERIC_REF_RE = re.compile(r"(?:#(\d+)\b|https?://github\.com/([^/\s]+/[^/\s]+)/(pull|issues)/(\d+))")

NON_CODE_CHORE_RE = re.compile(
    r"^(?:chore|docs?|ci|build|style|release|bump)\b",
    re.IGNORECASE,
)

BACKPORT_RE = re.compile(
    r"\b(?:backport|cherry[- ]?pick(?:ed|ing)?|batch\s+the\s+ready\s+to\s+merge)\b",
    re.IGNORECASE,
)

FIX_SEMANTICS_RE = re.compile(
    r"\b(?:fix(?:e[sd]|ing)?|bug|regress(?:ion)?|broke(?:n)?|crash(?:e[sd])?|panic|error|fail(?:ure|s|ed)?|"
    r"missed|oversight|correct|prevent|avoid|handle|wrong|invalid|leak|deadlock|race|overflow|"
    r"preserve|reject|guard|restore|enforce)\b",
    re.IGNORECASE,
)

GRAPHQL_MERGED_PRS_QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: MERGED, orderBy: {field: UPDATED_AT, direction: DESC}, first: 50, after: $cursor) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        number
        title
        body
        url
        createdAt
        updatedAt
        mergedAt
        baseRefName
        baseRefOid
        headRefOid
        mergeCommit { oid }
        additions
        deletions
        changedFiles
        author { login }
        closingIssuesReferences(first: 10) {
          nodes {
            number
            title
            url
          }
        }
        files(first: 60) {
          nodes {
            path
          }
        }
      }
    }
  }
}
"""


def leads(rows: Iterable[dict[str, Any]]):
    """Legacy entrypoint: link explicit revert titles to earlier PRs in mined JSONL."""
    row_list = list(rows)
    index = {(r["repo"], int(r["number"])): r for r in row_list if "repo" in r and "number" in r}
    for r in row_list:
        if not re.search(r"\brevert\b", r.get("title", ""), re.I):
            continue
        for number in set(re.findall(r"#(\d+)\b", r.get("title", ""))):
            original = index.get((r["repo"], int(number)))
            if original and str(original.get("merged_at", "")) < str(r.get("merged_at", "")):
                yield {
                    "status": "unverified",
                    "candidate": original["url"],
                    "base": original["base_commit"],
                    "head": original["head_commit"],
                    "followup": r["url"],
                }


def classify_paths(paths: Iterable[str]) -> tuple[list[str], list[str]]:
    """Split changed file paths into `(src_files, test_files)`, ignoring docs/CI/configs."""
    src_files: list[str] = []
    test_files: list[str] = []
    for raw in paths:
        p = str(raw).strip()
        while p.startswith("./"):
            p = p[2:]
        if not p:
            continue
        low = p.lower()
        name = Path(low).name
        ext = Path(low).suffix
        if low.startswith(
            (
                ".github/",
                "github/",
                "docs/",
                "doc/",
                "examples/",
                "benchmark",
                "benches/",
                "scripts/ci/",
                "data/",
                "frontend/benchmarks/",
            )
        ):
            continue
        is_test = (
            low.endswith((".test", ".slt", ".snap", ".mdtest"))
            or "/test/" in f"/{low}"
            or "/tests/" in f"/{low}"
            or "/testing/" in f"/{low}"
            or "/__tests__/" in f"/{low}"
            or "/__mocks__/" in f"/{low}"
            or "/e2e-tests/" in f"/{low}"
            or "/snapshots/" in f"/{low}"
            or "/mdtest/" in f"/{low}"
            or "resources/mdtest/" in low
            or name in {"tests.rs", "test.rs", "conftest.py"}
            or name.startswith(("test_", "bench_"))
            or name.endswith(
                (
                    "_test.py",
                    "_test.rs",
                    "_test.cpp",
                    "_test.cc",
                    ".test.ts",
                    ".test.tsx",
                    ".spec.ts",
                    ".spec.tsx",
                )
            )
        )
        if is_test:
            test_files.append(p)
            continue
        if ext in DOC_EXTS or ext not in CODE_SRC_EXTS:
            continue
        src_files.append(p)
    return src_files, test_files


def submodule_prefixes(paths: Iterable[str], depth: int = 3) -> set[str]:
    out: set[str] = set()
    for raw in paths:
        parts = [seg for seg in str(raw).strip().lstrip("./").split("/") if seg]
        if not parts:
            continue
        d = min(len(parts) - 1, depth) if "." in parts[-1] else min(len(parts), depth)
        if d > 0:
            out.add("/".join(parts[:d]))
    return out


def is_4090_compatible(repo: str, pr: dict[str, Any]) -> bool:
    if repo.lower() != "sgl-project/sglang":
        return True
    blob = f"{pr.get('title', '')}\n{' '.join(pr.get('src_files') or [])}"
    return not bool(SGLANG_4090_EXCLUDE_RE.search(blob))


def fetch_repo_merged_prs_gh(repo: str, *, days: int = 60, max_pages: int = 120) -> list[dict[str, Any]]:
    """Fetch merged PRs in the last `days` via `gh api graphql` (read-only)."""
    owner, name = repo.split("/", 1)
    cutoff_dt = datetime.now(timezone.utc) - timedelta(days=days)
    cutoff_iso = cutoff_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    collected: list[dict[str, Any]] = []
    cursor: str | None = None

    for _ in range(max_pages):
        cmd = [
            "gh",
            "api",
            "graphql",
            "-f",
            f"query={GRAPHQL_MERGED_PRS_QUERY}",
            "-f",
            f"owner={owner}",
            "-f",
            f"name={name}",
        ]
        if cursor:
            cmd.extend(["-f", f"cursor={cursor}"])

        proc = None
        for attempt in range(3):
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
            if proc.returncode == 0:
                break
            time.sleep(2 * (attempt + 1))
        if proc is None or proc.returncode != 0:
            err = (proc.stderr if proc else "unknown")[:300]
            print(f"[warn] gh graphql failed on {repo}: {err}", file=sys.stderr)
            break

        payload = json.loads(proc.stdout)
        pr_conn = (((payload.get("data") or {}).get("repository") or {}).get("pullRequests") or {})
        nodes = pr_conn.get("nodes") or []
        if not nodes:
            break

        stop_early = False
        for node in nodes:
            if not isinstance(node, dict):
                continue
            updated_at = str(node.get("updatedAt") or "")
            merged_at = str(node.get("mergedAt") or "")
            if updated_at and updated_at < cutoff_iso:
                stop_early = True
                break
            if not merged_at or merged_at < cutoff_iso:
                continue
            file_paths = [
                str(f["path"])
                for f in ((node.get("files") or {}).get("nodes") or [])
                if isinstance(f, dict) and f.get("path")
            ]
            src_files, test_files = classify_paths(file_paths)
            closing_issues = [
                {"number": int(iss["number"]), "title": str(iss.get("title") or ""), "url": str(iss.get("url") or "")}
                for iss in ((node.get("closingIssuesReferences") or {}).get("nodes") or [])
                if isinstance(iss, dict) and iss.get("number")
            ]
            author_login = str(((node.get("author") or {}).get("login")) or "")
            if author_login.endswith("[bot]") or author_login in {"dependabot", "renovate", "github-actions"}:
                continue
            collected.append(
                {
                    "repo": repo,
                    "number": int(node["number"]),
                    "title": str(node.get("title") or ""),
                    "body": str(node.get("body") or ""),
                    "url": str(node.get("url") or ""),
                    "author": author_login,
                    "created_at": str(node.get("createdAt") or ""),
                    "merged_at": merged_at,
                    "base_ref": str(node.get("baseRefName") or ""),
                    "base_commit": str(node.get("baseRefOid") or ""),
                    "head_commit": str(node.get("headRefOid") or ""),
                    "merge_commit": str(((node.get("mergeCommit") or {}).get("oid")) or ""),
                    "additions": int(node.get("additions") or 0),
                    "deletions": int(node.get("deletions") or 0),
                    "changed_files": int(node.get("changedFiles") or len(file_paths)),
                    "files": file_paths,
                    "src_files": src_files,
                    "test_files": test_files,
                    "closing_issues": closing_issues,
                }
            )

        page_info = pr_conn.get("pageInfo") or {}
        if stop_early or not page_info.get("hasNextPage"):
            break
        cursor = page_info.get("endCursor")

    collected.sort(key=lambda r: (r["merged_at"], r["number"]))
    return collected


def normalize_existing_row(row: dict[str, Any]) -> dict[str, Any]:
    raw_paths = list(row.get("files") or []) or [*(row.get("src_files") or []), *(row.get("test_files") or [])]
    src, tst = classify_paths(raw_paths)
    return {
        "repo": str(row.get("repo") or ""),
        "number": int(row["number"]),
        "title": str(row.get("title") or ""),
        "body": str(row.get("body") or ""),
        "url": str(row.get("url") or ""),
        "author": str(row.get("author") or ""),
        "created_at": str(row.get("created_at") or ""),
        "merged_at": str(row.get("merged_at") or ""),
        "base_ref": str(row.get("base_ref") or ""),
        "base_commit": str(row.get("base_commit") or ""),
        "head_commit": str(row.get("head_commit") or ""),
        "merge_commit": str(row.get("merge_commit") or ""),
        "additions": int(row.get("additions") or 0),
        "deletions": int(row.get("deletions") or 0),
        "changed_files": int(row.get("changed_files") or (len(src) + len(tst))),
        "src_files": src,
        "test_files": tst,
        "closing_issues": list(row.get("closing_issues") or []),
    }


def _extract_causal_pr_targets(repo: str, pr: dict[str, Any], known_pr_nums: set[int]) -> set[int]:
    """Extract earlier PR numbers that `pr` explicitly fixes/follows up on."""
    title = pr.get("title") or ""
    body = (pr.get("body") or "")[:4000]
    text = f"{title}\n{body}"
    targets: set[int] = set()

    # 1. Explicit causal phrases in title or body
    for m in CAUSAL_PR_LINK_RE.finditer(text):
        num = int(m.group(1) or m.group(2))
        if num in known_pr_nums and num != pr["number"]:
            targets.add(num)

    # 2. Title contains a follow-up / regression / fix keyword AND references `#num` of a known PR
    if FOLLOWUP_SIGNAL_RE.search(title) or re.search(r"\bfix(?:es|ed)?\b", title, re.I):
        for m in GENERIC_REF_RE.finditer(title):
            if m.group(1):
                num = int(m.group(1))
                if num in known_pr_nums and num != pr["number"]:
                    targets.add(num)
            elif m.group(3) == "pull" and (m.group(2) or "").lower() == repo.lower():
                num = int(m.group(4))
                if num in known_pr_nums and num != pr["number"]:
                    targets.add(num)

    # 3. Body line with follow-up/regression signal + explicit PR URL or known PR #num
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith(">"):
            continue
        if FOLLOWUP_SIGNAL_RE.search(s):
            for m in GENERIC_REF_RE.finditer(s):
                if m.group(1):
                    num = int(m.group(1))
                    if num in known_pr_nums and num != pr["number"]:
                        targets.add(num)
                elif m.group(3) == "pull" and (m.group(2) or "").lower() == repo.lower():
                    num = int(m.group(4))
                    if num in known_pr_nums and num != pr["number"]:
                        targets.add(num)
    return targets


def _extract_linked_issues(repo: str, pr: dict[str, Any], known_pr_nums: set[int]) -> dict[int, str]:
    """Return `{issue_number: issue_title}` linked to this PR (excluding numbers known to be PRs)."""
    issues: dict[int, str] = {}
    for iss in pr.get("closing_issues") or []:
        if isinstance(iss, dict) and iss.get("number"):
            inum = int(iss["number"])
            if inum not in known_pr_nums:
                issues[inum] = str(iss.get("title") or "")
    text = f"{pr.get('title', '')}\n{(pr.get('body') or '')[:3000]}"
    for m in ISSUE_LINK_RE.finditer(text):
        inum = int(m.group(1) or m.group(2))
        if inum not in known_pr_nums and inum not in issues:
            issues[inum] = ""
    return issues


def _grade_pair_quality(repo: str, pr1: dict[str, Any], pr2: dict[str, Any], kind: str) -> dict[str, Any]:
    s1 = set(pr1.get("src_files") or [])
    s2 = set(pr2.get("src_files") or [])
    t1 = set(pr1.get("test_files") or [])
    t2 = set(pr2.get("test_files") or [])

    union_src = s1 | s2
    untouched_fixed_by_pr2 = sorted(s2 - s1)
    overlap_src = sorted(s1 & s2)
    mods1 = submodule_prefixes(s1, depth=3)
    mods2 = submodule_prefixes(s2, depth=3)
    shared_mods = sorted(mods1 & mods2)

    pr1_lines = int(pr1.get("additions") or 0) + int(pr1.get("deletions") or 0)
    pr2_lines = int(pr2.get("additions") or 0) + int(pr2.get("deletions") or 0)
    hw_ok = is_4090_compatible(repo, pr1) and is_4090_compatible(repo, pr2)
    pr2_is_fix_like = bool(
        FIX_SEMANTICS_RE.search(pr2.get("title", ""))
        or re.search(
            r"\b(regression|broke(?:n)?|caused\s+by|introduced\s+(?:in|by)|missed\s+in|oversight\s+in)\b",
            (pr2.get("body") or "")[:1500],
            re.I,
        )
    )

    is_cross_file = len(union_src) >= 2
    has_untouched_caller_fix = len(untouched_fixed_by_pr2) >= 1 and len(s1) >= 1
    has_submodule_affinity = bool(overlap_src or shared_mods)
    pr2_has_tests = len(t2) >= 1
    bounded_size = 1 <= len(s1) <= 15 and 1 <= len(s2) <= 12 and pr1_lines <= 2000 and pr2_lines <= 1200

    # Quality Tier assignment
    if (
        hw_ok
        and is_cross_file
        and pr2_has_tests
        and len(s2) >= 1
        and bounded_size
        and has_submodule_affinity
        and (kind == "followup_regression_fix" or (kind == "same_issue_chain" and pr2_is_fix_like))
    ):
        tier = "Tier-S"
    elif (
        hw_ok
        and is_cross_file
        and len(s1) >= 1
        and len(s2) >= 1
        and (pr2_has_tests or kind in {"followup_regression_fix", "followup_extension", "same_issue_chain"})
    ):
        tier = "Tier-A"
    elif hw_ok and len(s1) >= 1 and (len(s2) >= 1 or kind == "explicit_revert"):
        tier = "Tier-B"
    else:
        tier = "Tier-C"

    return {
        "tier": tier,
        "hw_4090_ok": hw_ok,
        "is_cross_file": is_cross_file,
        "has_untouched_caller_fix": has_untouched_caller_fix,
        "has_submodule_affinity": has_submodule_affinity,
        "pr2_has_tests": pr2_has_tests,
        "pr2_is_fix_like": pr2_is_fix_like,
        "bounded_size": bounded_size,
        "pr1_src_count": len(s1),
        "pr1_test_count": len(t1),
        "pr2_src_count": len(s2),
        "pr2_test_count": len(t2),
        "union_src_count": len(union_src),
        "overlap_src_files": overlap_src[:8],
        "untouched_files_fixed_in_pr2": untouched_fixed_by_pr2[:8],
        "shared_submodules": shared_mods[:6],
        "pr1_lines": pr1_lines,
        "pr2_lines": pr2_lines,
    }


def mine_chains_for_repo(repo: str, prs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mine `followup_regression_fix`, `explicit_revert`, and `same_issue_multi_pr` chains."""
    ordered = sorted(prs, key=lambda r: (r["merged_at"], r["number"]))
    by_num = {r["number"]: r for r in ordered}
    known_nums = set(by_num.keys())

    chains: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()

    # 1. Explicit Revert & Follow-up Regression Fix / Extension chains (`PR-1 -> PR-2`)
    for pr2 in ordered:
        title2 = pr2.get("title") or ""
        if BACKPORT_RE.search(title2):
            continue
        if NON_CODE_CHORE_RE.search(title2) and not FOLLOWUP_SIGNAL_RE.search(title2):
            continue
        is_revert = bool(re.search(r"\brevert\b", title2, re.I))
        if is_revert:
            ref_nums = {int(n) for n in re.findall(r"#(\d+)\b", f"{title2}\n{(pr2.get('body') or '')[:1000]}") if int(n) in known_nums}
            for n1 in sorted(ref_nums):
                pr1 = by_num[n1]
                if n1 == pr2["number"] or pr1["merged_at"] >= pr2["merged_at"] or not pr1["src_files"]:
                    continue
                if pr1.get("base_ref") and pr2.get("base_ref") and pr1["base_ref"] != pr2["base_ref"]:
                    continue
                if (n1, pr2["number"]) in seen_pairs:
                    continue
                seen_pairs.add((n1, pr2["number"]))
                q = _grade_pair_quality(repo, pr1, pr2, "explicit_revert")
                chains.append(
                    {
                        "repo": repo,
                        "kind": "explicit_revert",
                        "issue_number": None,
                        "pr1_number": pr1["number"],
                        "pr1_title": pr1["title"],
                        "pr1_url": pr1["url"],
                        "pr1_merged_at": pr1["merged_at"],
                        "pr1_base_commit": pr1["base_commit"],
                        "pr1_head_commit": pr1["head_commit"],
                        "pr1_src_files": pr1["src_files"],
                        "pr2_number": pr2["number"],
                        "pr2_title": pr2["title"],
                        "pr2_url": pr2["url"],
                        "pr2_merged_at": pr2["merged_at"],
                        "pr2_head_commit": pr2["head_commit"],
                        "pr2_src_files": pr2["src_files"],
                        "pr2_test_files": pr2["test_files"],
                        "quality": q,
                    }
                )
            continue

        if not pr2["src_files"]:
            continue
        targets = _extract_causal_pr_targets(repo, pr2, known_nums)
        is_fix_followup = bool(
            FIX_SEMANTICS_RE.search(title2)
            or re.search(
                r"\b(regression|broke(?:n)?|caused\s+by|introduced\s+(?:in|by)|missed\s+in|oversight\s+in)\b",
                (pr2.get("body") or "")[:1500],
                re.I,
            )
        )
        chain_kind = "followup_regression_fix" if is_fix_followup else "followup_extension"
        for n1 in sorted(targets):
            pr1 = by_num[n1]
            # A genuine follow-up PR-2 must be opened after PR-1 (`number > pr1.number`) and merged after PR-1
            if pr2["number"] <= pr1["number"] or pr1["merged_at"] >= pr2["merged_at"] or not pr1["src_files"]:
                continue
            if pr1.get("base_ref") and pr2.get("base_ref") and pr1["base_ref"] != pr2["base_ref"]:
                continue
            if re.search(r"\brevert\b", pr1["title"], re.I) or BACKPORT_RE.search(pr1["title"]):
                continue
            if (n1, pr2["number"]) in seen_pairs:
                continue
            seen_pairs.add((n1, pr2["number"]))
            q = _grade_pair_quality(repo, pr1, pr2, chain_kind)
            chains.append(
                {
                    "repo": repo,
                    "kind": chain_kind,
                    "issue_number": None,
                    "pr1_number": pr1["number"],
                    "pr1_title": pr1["title"],
                    "pr1_url": pr1["url"],
                    "pr1_merged_at": pr1["merged_at"],
                    "pr1_base_commit": pr1["base_commit"],
                    "pr1_head_commit": pr1["head_commit"],
                    "pr1_src_files": pr1["src_files"],
                    "pr2_number": pr2["number"],
                    "pr2_title": pr2["title"],
                    "pr2_url": pr2["url"],
                    "pr2_merged_at": pr2["merged_at"],
                    "pr2_head_commit": pr2["head_commit"],
                    "pr2_src_files": pr2["src_files"],
                    "pr2_test_files": pr2["test_files"],
                    "quality": q,
                }
            )

    # 2. Same-Issue Multi-PR Bundles (`Issue #X -> [PR-1, PR-2, ...]`)
    by_issue: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    issue_titles: dict[int, str] = {}
    for pr in ordered:
        if not pr["src_files"] or re.search(r"\brevert\b", pr["title"], re.I) or BACKPORT_RE.search(pr["title"]):
            continue
        linked = _extract_linked_issues(repo, pr, known_nums)
        for inum, ititle in linked.items():
            by_issue[inum].append(pr)
            if ititle and not issue_titles.get(inum):
                issue_titles[inum] = ititle

    issue_bundles: list[dict[str, Any]] = []
    for inum, group in sorted(by_issue.items()):
        dedup_prs = list({p["number"]: p for p in group}.values())
        dedup_prs.sort(key=lambda r: (r["merged_at"], r["number"]))
        if len(dedup_prs) < 2 or len(dedup_prs) > 8:
            continue
        all_src = set().union(*(set(p["src_files"]) for p in dedup_prs))
        all_tst = set().union(*(set(p["test_files"]) for p in dedup_prs))
        hw_all = all(is_4090_compatible(repo, p) for p in dedup_prs)
        issue_bundles.append(
            {
                "repo": repo,
                "issue_number": inum,
                "issue_title": issue_titles.get(inum, ""),
                "pr_count": len(dedup_prs),
                "total_distinct_src_files": len(all_src),
                "total_distinct_test_files": len(all_tst),
                "hw_4090_ok": hw_all,
                "prs": [
                    {
                        "number": p["number"],
                        "title": p["title"],
                        "merged_at": p["merged_at"],
                        "src_count": len(p["src_files"]),
                        "test_count": len(p["test_files"]),
                        "src_files": p["src_files"][:8],
                    }
                    for p in dedup_prs
                ],
            }
        )
        # Also extract consecutive `(PR-k -> PR-(k+1))` pairs inside the same issue if not already recorded
        for idx in range(len(dedup_prs) - 1):
            pr1, pr2 = dedup_prs[idx], dedup_prs[idx + 1]
            if pr1.get("base_ref") and pr2.get("base_ref") and pr1["base_ref"] != pr2["base_ref"]:
                continue
            if (pr1["number"], pr2["number"]) in seen_pairs:
                continue
            seen_pairs.add((pr1["number"], pr2["number"]))
            q = _grade_pair_quality(repo, pr1, pr2, "same_issue_chain")
            chains.append(
                {
                    "repo": repo,
                    "kind": "same_issue_chain",
                    "issue_number": inum,
                    "issue_title": issue_titles.get(inum, ""),
                    "pr1_number": pr1["number"],
                    "pr1_title": pr1["title"],
                    "pr1_url": pr1["url"],
                    "pr1_merged_at": pr1["merged_at"],
                    "pr1_base_commit": pr1["base_commit"],
                    "pr1_head_commit": pr1["head_commit"],
                    "pr1_src_files": pr1["src_files"],
                    "pr2_number": pr2["number"],
                    "pr2_title": pr2["title"],
                    "pr2_url": pr2["url"],
                    "pr2_merged_at": pr2["merged_at"],
                    "pr2_head_commit": pr2["head_commit"],
                    "pr2_src_files": pr2["src_files"],
                    "pr2_test_files": pr2["test_files"],
                    "quality": q,
                }
            )

    tier_rank = {"Tier-S": 0, "Tier-A": 1, "Tier-B": 2, "Tier-C": 3}
    chains.sort(
        key=lambda c: (
            tier_rank.get(c["quality"]["tier"], 9),
            0 if c["quality"]["has_untouched_caller_fix"] else 1,
            -c["quality"]["union_src_count"],
            c["pr2_merged_at"],
        )
    )
    return {
        "repo": repo,
        "total_merged_prs": len(ordered),
        "chains": chains,
        "issue_bundles": issue_bundles,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="*", help="Existing mined JSONL files")
    parser.add_argument("--chains", action="store_true", help="Mine follow-up regression chains & same-issue multi-PR bundles")
    parser.add_argument("--mine-gh", action="store_true", help="Fetch merged PRs live from GitHub GraphQL via `gh`")
    parser.add_argument("--repo", action="append", default=[], help="Target owner/repo (default: all 7 target repos)")
    parser.add_argument("--days", type=int, default=60, help="Lookback window in days for --mine-gh (default: 60)")
    parser.add_argument("--max-pages", type=int, default=120, help="Max GraphQL pages (50 PRs/page) per repo")
    parser.add_argument("--workers", type=int, default=4, help="Parallel repo workers for --mine-gh")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to write raw JSONLs and mined chain reports")
    args = parser.parse_args(argv)

    # Preserve exact original CLI behavior when invoked solely with positional JSONL paths
    if not args.chains and not args.mine_gh:
        if not args.inputs:
            parser.error("Provide input JSONL files, or pass --chains / --mine-gh")
        for path in args.inputs:
            with path.open(encoding="utf-8") as stream:
                for lead in leads([json.loads(ln) for ln in stream if ln.strip()]):
                    print(json.dumps(lead, ensure_ascii=False))
        return 0

    by_repo_prs: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    if args.mine_gh:
        repos = tuple(args.repo) if args.repo else DEFAULT_7_REPOS
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(repos)))) as pool:
            fut_map = {
                pool.submit(fetch_repo_merged_prs_gh, r, days=args.days, max_pages=args.max_pages): r
                for r in repos
            }
            for fut in concurrent.futures.as_completed(fut_map):
                r = fut_map[fut]
                rows = fut.result()
                by_repo_prs[r] = rows
                print(f"[mine-gh] {r}: fetched {len(rows)} merged non-bot PRs ({args.days}d)", file=sys.stderr)
    else:
        for path in args.inputs:
            for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                norm = normalize_existing_row(json.loads(ln))
                if norm["repo"]:
                    by_repo_prs[norm["repo"]].append(norm)

    if args.out_dir:
        raw_dir = args.out_dir / "raw_prs"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for r, rows in sorted(by_repo_prs.items()):
            out_jl = raw_dir / f"{r.replace('/', '_')}.jsonl"
            out_jl.write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + ("\n" if rows else ""),
                encoding="utf-8",
            )

    all_chains: list[dict[str, Any]] = []
    all_bundles: list[dict[str, Any]] = []
    repo_summaries: dict[str, Any] = {}

    cutoff_30d = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")

    for r in sorted(by_repo_prs):
        res = mine_chains_for_repo(r, by_repo_prs[r])
        chains = res["chains"]
        bundles = res["issue_bundles"]
        all_chains.extend(chains)
        all_bundles.extend(bundles)

        tiers_60d = collections.Counter(c["quality"]["tier"] for c in chains)
        chains_30d = [c for c in chains if c["pr1_merged_at"] >= cutoff_30d and c["pr2_merged_at"] >= cutoff_30d]
        tiers_30d = collections.Counter(c["quality"]["tier"] for c in chains_30d)
        kinds_60d = collections.Counter(c["kind"] for c in chains)
        kinds_30d = collections.Counter(c["kind"] for c in chains_30d)
        untouched_s_60d = sum(
            1 for c in chains if c["quality"]["tier"] == "Tier-S" and c["quality"]["has_untouched_caller_fix"]
        )
        untouched_s_30d = sum(
            1 for c in chains_30d if c["quality"]["tier"] == "Tier-S" and c["quality"]["has_untouched_caller_fix"]
        )
        prs_list = by_repo_prs[r]
        prs_30d_count = sum(1 for p in prs_list if p["merged_at"] >= cutoff_30d)
        bundles_30d_count = sum(
            1 for b in bundles if all(p["merged_at"] >= cutoff_30d for p in b["prs"])
        )
        repo_summaries[r] = {
            "merged_prs_scanned_60d": res["total_merged_prs"],
            "merged_prs_scanned_30d": prs_30d_count,
            "oldest_merged_at": prs_list[0]["merged_at"] if prs_list else None,
            "newest_merged_at": prs_list[-1]["merged_at"] if prs_list else None,
            "total_chains_60d": len(chains),
            "total_chains_30d": len(chains_30d),
            "tiers_60d": dict(tiers_60d),
            "tiers_30d": dict(tiers_30d),
            "kinds_60d": dict(kinds_60d),
            "kinds_30d": dict(kinds_30d),
            "tier_s_untouched_caller_fixes_60d": untouched_s_60d,
            "tier_s_untouched_caller_fixes_30d": untouched_s_30d,
            "same_issue_multi_pr_bundles_60d": len(bundles),
            "same_issue_multi_pr_bundles_30d": bundles_30d_count,
        }

    all_chains_30d = [c for c in all_chains if c["pr1_merged_at"] >= cutoff_30d and c["pr2_merged_at"] >= cutoff_30d]
    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lookback_days": args.days if args.mine_gh else None,
        "total_merged_prs_scanned_60d": sum(s["merged_prs_scanned_60d"] for s in repo_summaries.values()),
        "total_merged_prs_scanned_30d": sum(s["merged_prs_scanned_30d"] for s in repo_summaries.values()),
        "total_chains_60d": len(all_chains),
        "total_chains_30d": len(all_chains_30d),
        "kinds_60d": dict(collections.Counter(c["kind"] for c in all_chains)),
        "kinds_30d": dict(collections.Counter(c["kind"] for c in all_chains_30d)),
        "total_tier_s_60d": sum(1 for c in all_chains if c["quality"]["tier"] == "Tier-S"),
        "total_tier_s_30d": sum(1 for c in all_chains_30d if c["quality"]["tier"] == "Tier-S"),
        "total_tier_s_untouched_caller_60d": sum(
            1
            for c in all_chains
            if c["quality"]["tier"] == "Tier-S" and c["quality"]["has_untouched_caller_fix"]
        ),
        "total_tier_s_untouched_caller_30d": sum(
            1
            for c in all_chains_30d
            if c["quality"]["tier"] == "Tier-S" and c["quality"]["has_untouched_caller_fix"]
        ),
        "total_tier_a_60d": sum(1 for c in all_chains if c["quality"]["tier"] == "Tier-A"),
        "total_tier_a_30d": sum(1 for c in all_chains_30d if c["quality"]["tier"] == "Tier-A"),
        "total_tier_b_60d": sum(1 for c in all_chains if c["quality"]["tier"] == "Tier-B"),
        "total_same_issue_bundles_60d": len(all_bundles),
        "total_same_issue_bundles_30d": sum(s["same_issue_multi_pr_bundles_30d"] for s in repo_summaries.values()),
        "by_repo": repo_summaries,
        "top_tier_s_samples": [c for c in all_chains if c["quality"]["tier"] == "Tier-S"][:50],
        "chains": all_chains,
        "issue_bundles": all_bundles,
    }

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "chains_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({k: v for k, v in report.items() if k not in {"chains", "issue_bundles", "top_tier_s_samples"}}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
