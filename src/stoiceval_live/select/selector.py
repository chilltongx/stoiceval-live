"""AST-based PR nomination, difficulty floor filtering, and screening cache."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable
from urllib.parse import quote

from stoiceval_live.config import EngineConfig, RepoProfile
from stoiceval_live.utils import file_lock
from stoiceval_live.watch.github import github_rest_get

FIX_SIGNAL = re.compile(
    r"\b(bug|bugfix|fix(?:es|ed)?|regression|incorrect|crash(?:es)?|broken)\b", re.I
)
EXCLUDED_SECURITY = re.compile(
    r"\b(security|cve|ghsa|exploit|malicious|ssrf|xss|arbitrary code|injection|"
    r"vulnerability|denial.of.service|sandbox escape|auth bypass)\b",
    re.I,
)
STATE_TOPIC = re.compile(
    r"\b(?:race|deadlock|retry|retries|replay|drain|shutdown|teardown|lifecycle|"
    r"reconnect\w*|cancel\w*|stale|pending|evict\w*|out.of.order|write.back|"
    r"streaming|tool.call|persist\w*|backpressure|cleanup)\b",
    re.I,
)
HARD_FEATURE = re.compile(
    r"\b(?:add|support|implement|introduce|refactor|contract|protocol|architecture|"
    r"scheduler|cache|router|executor|sandbox|memory|tool|agent|batch(?:es)?|"
    r"stream(?:ing)?|async|concurrent|graph|workflow|mcp|provider|"
    r"planner|state|fallback|routing|multi)\b",
    re.I,
)
NON_CODE_TITLE = re.compile(
    r"^\s*(?:\[(?:docs?|chore|ci|build|deps?|style|lint|release)\]|"
    r"(?:docs?|chore|ci|build|style|lint|deps?)(?:\([^)]*\))?:|"
    r"bump\s+|release\s+v?\d|merge\s+branch\b)",
    re.I,
)
NON_CODE_LABELS = frozenset({"documentation", "docs", "chore", "ci", "dependencies", "typo"})


def is_non_code_pr(pr: dict[str, Any]) -> bool:
    title = str(pr.get("title") or "")
    if NON_CODE_TITLE.search(title):
        return True
    labels = {
        str(lbl["name"]).lower()
        for lbl in (pr.get("labels") or {}).get("nodes", [])
    }
    return bool(labels and labels.issubset(NON_CODE_LABELS))


def eligible_closing_issue(repo: str, pr: dict[str, Any]) -> dict[str, Any] | None:
    refs = pr.get("closingIssuesReferences") or {"nodes": [], "pageInfo": {}}
    issues = [
        issue
        for issue in refs.get("nodes") or []
        if (issue.get("repository") or {}).get("nameWithOwner", "").lower() == repo.lower()
    ]
    if len(issues) != 1 or (refs.get("pageInfo") or {}).get("hasNextPage"):
        return None
    if is_non_code_pr(pr):
        return None
    labels = [
        v["name"]
        for item in (pr, issues[0])
        for v in (item.get("labels") or {}).get("nodes", [])
    ]
    text = " ".join([str(pr.get("title") or ""), str(issues[0].get("title") or ""), *labels])
    if EXCLUDED_SECURITY.search(text):
        return None
    return issues[0]


def is_eligible_unlinked_pr(pr: dict[str, Any]) -> bool:
    refs = pr.get("closingIssuesReferences") or {"nodes": [], "pageInfo": {}}
    if refs.get("nodes") or (refs.get("pageInfo") or {}).get("hasNextPage"):
        return False
    if is_non_code_pr(pr):
        return False
    labels = [lbl["name"] for lbl in (pr.get("labels") or {}).get("nodes", [])]
    text = " ".join([str(pr.get("title") or ""), *labels])
    if EXCLUDED_SECURITY.search(text):
        return False
    return bool(FIX_SIGNAL.search(text) or STATE_TOPIC.search(text) or HARD_FEATURE.search(text))


def added_patch_lines(patch: str) -> list[int]:
    at = 0
    lines: list[int] = []
    for line in patch.splitlines():
        if line.startswith("@@"):
            m = re.search(r"\+(\d+)", line)
            if m:
                at = int(m.group(1))
        elif line.startswith("+"):
            lines.append(at)
            at += 1
        elif line.startswith(" "):
            at += 1
    return lines


def _has_skip_decorator(node: ast.AST) -> bool:
    for dec in getattr(node, "decorator_list", ()):
        text = ast.unparse(dec).lower()
        if any(
            tok in text
            for tok in (
                "mark.skip",
                "skipif",
                "unittest.skip",
                "requires_",
                "skip_if",
                "pytest.skip",
                "xfail",
            )
        ):
            return True
    return False


def extract_pytest_nodes(path: str, source_text: str, patch: str) -> tuple[list[str], list[str]]:
    """Map added lines in a test diff to exact pytest node IDs (selected, control)."""
    changed = set(added_patch_lines(patch))
    tree = ast.parse(source_text)
    selected: list[str] = []
    selected_skipped: list[str] = []
    control: list[str] = []
    for item in tree.body:
        class_skipped = isinstance(item, ast.ClassDef) and _has_skip_decorator(item)
        methods = (
            [(item, "")]
            if not isinstance(item, ast.ClassDef)
            else [
                (member, item.name + "::")
                for member in item.body
                if item.name.startswith("Test")
            ]
        )
        for node, prefix in methods:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not node.name.startswith("test_"):
                continue
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            end_line = node.end_lineno or node.lineno
            selector = f"{path}::{prefix}{node.name}"
            is_skipped = class_skipped or _has_skip_decorator(node)
            if any(first <= ln <= end_line for ln in changed):
                (selected_skipped if is_skipped else selected).append(selector)
            elif not is_skipped:
                control.append(selector)
    if not selected and selected_skipped:
        selected = selected_skipped
    return selected, control


def extract_problem_description(body: str, *, has_issue: bool) -> str | None:
    cleaned = (body or "").replace("\r\n", "\n")
    section = re.search(
        r"^#{1,3}\s+(?:Description|Problem|Bug Description|Symptoms|Motivation|"
        r"User-visible behavior|Summary|Overview|Background|Context)\s*$"
        r"([\s\S]*?)(?=^#{1,3} |\Z)",
        cleaned,
        re.M | re.I,
    )
    if section and section.group(1).strip():
        return section.group(1).strip().split("\n\n")[0]
    if has_issue and cleaned.strip():
        return cleaned.strip().split("\n\n")[0]
    for para in cleaned.strip().split("\n\n"):
        text = para.strip()
        if len(text) >= 40 and not text.startswith(("<!--", "- [", "* [", "## ")):
            return text
    return None


def _list_pr_files(
    root: str,
    number: int,
    expected_total: int | None,
    api_fn: Callable[[str], Any],
) -> list[dict[str, Any]]:
    files = list(api_fn(f"{root}/pulls/{number}/files?per_page=100"))
    page = 2
    while (
        len(files) >= 100
        and (expected_total is None or len(files) < expected_total)
        and page <= 10
    ):
        batch = api_fn(f"{root}/pulls/{number}/files?per_page=100&page={page}")
        if not batch:
            break
        files.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return files


def _fetch_test_content(
    root: str,
    path: str,
    meta: dict[str, Any],
    api_fn: Callable[[str], Any],
) -> dict[str, Any]:
    merge_sha = str(meta.get("merge_commit_sha") or "")
    head_sha = str((meta.get("head") or {}).get("sha") or "")
    refs = [r for r in dict.fromkeys([merge_sha, head_sha]) if r]
    last_exc: Exception | None = None
    for ref in refs:
        try:
            return api_fn(f"{root}/contents/{quote(path)}?ref={ref}")
        except Exception as exc:
            last_exc = exc
    if last_exc is not None:
        raise last_exc
    raise ValueError(f"No git ref available for {path}")


def _infer_added_modules(
    code_entries: list[dict[str, Any]],
    strip_prefixes: tuple[str, ...],
) -> list[str]:
    added: list[str] = []
    for entry in code_entries:
        if entry.get("status") != "added":
            continue
        rel = str(entry["filename"])
        for pref in strip_prefixes:
            norm = pref.rstrip("/") + "/"
            if rel.startswith(norm):
                rel = rel[len(norm) :]
                break
        if rel.endswith("/__init__.py"):
            mod = rel[: -len("/__init__.py")].replace("/", ".")
        elif rel.endswith(".py"):
            mod = rel[:-3].replace("/", ".")
        else:
            continue
        if mod and not mod.endswith(".__init__") and mod not in added:
            added.append(mod)
    return added[:6]


def build_proposal(
    profile: RepoProfile,
    pr: dict[str, Any],
    issue: dict[str, Any] | None,
    *,
    config: EngineConfig,
    api_fn: Callable[[str], Any] = github_rest_get,
) -> dict[str, Any] | None:
    """Inspect a candidate PR via GitHub REST API and return a task recipe if qualified."""
    repo = profile.repo
    number = int(pr["number"])
    root = f"repos/{repo}"
    meta = api_fn(f"{root}/pulls/{number}")
    if not meta.get("merged_at"):
        return None
    ticket = api_fn(f"{root}/issues/{issue['number']}") if issue is not None else meta
    combined_text = " ".join(
        [
            str(ticket.get("title") or ""),
            str(ticket.get("body") or ""),
            str(meta.get("title") or ""),
            str(meta.get("body") or ""),
        ]
    )
    if EXCLUDED_SECURITY.search(combined_text):
        return None

    files = _list_pr_files(root, number, meta.get("changed_files"), api_fn)
    code_entries = [
        f
        for f in files
        if str(f["filename"]).endswith(".py")
        and not str(f["filename"]).startswith(
            ("tests/", "test/", "docs/", "examples/", "scripts/", "benchmarks/")
        )
        and "/tests/" not in str(f["filename"])
        and "/test/" not in str(f["filename"])
    ]
    code_paths = [str(f["filename"]) for f in code_entries]
    source_prefix = profile.source_prefix
    allowed = profile.allowed_prefixes
    if code_paths and profile.alt_source_prefixes:
        for alt in profile.alt_source_prefixes:
            if all(p.startswith(alt) for p in code_paths):
                source_prefix = alt
                allowed = (alt,)
                break
    if not code_paths or not all(p.startswith(allowed) for p in code_paths):
        return None

    tests: list[str] = []
    checks: list[str] = []
    regressions: list[str] = []
    test_changes = 0
    for f in files:
        path = str(f["filename"])
        if not path.startswith(profile.test_prefix):
            continue
        if profile.skipped_test_prefixes and path.startswith(profile.skipped_test_prefixes):
            continue
        if (
            not Path(path).name.startswith("test_")
            or not path.endswith(".py")
            or f.get("status") == "removed"
            or "patch" not in f
        ):
            continue
        raw = _fetch_test_content(root, path, meta, api_fn)
        if not raw.get("content"):
            continue
        decoded = base64.b64decode(raw["content"]).decode("utf-8", errors="replace")
        selected, controls = extract_pytest_nodes(path, decoded, str(f["patch"]))
        if selected:
            tests.append(path)
            checks.extend(selected)
            regressions.extend(controls[:1])
            test_changes += int(f.get("changes") or 0)
    if not checks:
        return None

    code_changes = sum(int(f.get("changes") or 0) for f in code_entries)
    passes_code_floor = (
        len(code_paths) >= config.min_code_files and code_changes >= config.min_code_changes
    ) or (len(code_paths) == 1 and code_changes >= config.min_single_file_changes)
    passes_test_floor = len(checks) >= 2 or test_changes >= config.min_test_changes
    if not (passes_code_floor and passes_test_floor):
        return None

    desc = extract_problem_description(
        str(ticket.get("body") or ""), has_issue=issue is not None
    )
    if not desc:
        return None
    prompt = f"{ticket['title']}\n\n{desc[:3500]}"
    if re.search(r"github\.com/[^/]+/[^/]+/(pull|commit)/", prompt):
        return None

    all_test_paths = list(tests)
    if profile.include_support_files:
        support = [
            str(f["filename"])
            for f in files
            if str(f["filename"]).startswith(profile.test_prefix)
            and not (
                profile.skipped_test_prefixes
                and str(f["filename"]).startswith(profile.skipped_test_prefixes)
            )
            and str(f["filename"]).endswith(profile.support_file_suffixes)
            and f.get("status") != "removed"
        ]
        all_test_paths = list(dict.fromkeys([*tests, *support]))

    recipe: dict[str, Any] = {
        "id": f"{repo.split('/')[1]}-{number}",
        "repo": repo,
        "number": number,
        "merge_commit": meta["merge_commit_sha"],
        "instruction": prompt,
        "source_glob": source_prefix + "**",
        "test_paths": all_test_paths,
        "checks": checks + regressions[:1],
        "python_roots": list(profile.python_roots),
        "pytest_args": list(profile.pytest_args),
        "hardware": profile.hardware,
        "timeout_sec": max(profile.timeout_sec, 240 if len(checks) >= 15 else profile.timeout_sec),
        "difficulty": {
            "changed_files": meta.get("changed_files") or len(files),
            "code_files": len(code_paths),
            "code_changes": code_changes,
            "test_changes": test_changes,
            "checks": len(checks),
        },
    }
    if issue is not None:
        recipe["issue"] = int(issue["number"])

    added_mods = _infer_added_modules(
        code_entries,
        (*profile.python_roots, "src", "python"),
    )
    if added_mods:
        recipe["required_modules"] = added_mods
    return recipe


def selector_cache_key(profile: RepoProfile, config: EngineConfig) -> str:
    payload = {
        "profile": profile.to_dict(),
        "min_code_files": config.min_code_files,
        "min_code_changes": config.min_code_changes,
        "min_single_file_changes": config.min_single_file_changes,
        "min_test_changes": config.min_test_changes,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def nominate_from_queue(
    db: sqlite3.Connection,
    window: dict[str, Any],
    *,
    config: EngineConfig,
    known: set[tuple[str, int]] | None = None,
    per_repo: int = 1,
    max_inspect_per_repo: int = 20,
    api_fn: Callable[[str], Any] = github_rest_get,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Screen queued PRs in `window`, caching decisions in `live_screened`."""
    known_pairs = known or set()
    db_file = Path(db.execute("PRAGMA database_list").fetchone()[2])
    recipes: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

    for repo in window["repositories"]:
        profile = config.repo_profiles.get(repo.lower())
        if profile is None:
            continue
        lock_key = hashlib.sha256(repo.encode("utf-8")).hexdigest()[:16]
        with file_lock(db_file.with_suffix(f".selector-{lock_key}.lock")):
            sel_key = selector_cache_key(profile, config)
            condition = "repo=? AND merged_at BETWEEN ? AND ?"
            params: list[Any] = [repo.lower(), window["since"], window["until"]]
            if "new_rows" in window and repo in window["new_rows"]:
                condition += " AND rowid>? AND rowid<=?"
                params.extend(window["new_rows"][repo])
            rows = db.execute(
                f"SELECT source FROM candidates WHERE {condition} "
                "ORDER BY merged_at DESC, number DESC",
                params,
            ).fetchall()

            selected_count = 0
            inspected = 0
            for row in rows:
                if selected_count >= per_repo or inspected >= max_inspect_per_repo:
                    break
                pr = json.loads(row[0])
                pr_num = int(pr["number"])
                if (repo.lower(), pr_num) in known_pairs:
                    continue
                cached = db.execute(
                    "SELECT recipe FROM live_screened WHERE repo=? AND number=? AND selector=?",
                    (repo.lower(), pr_num, sel_key),
                ).fetchone()
                if cached is None:
                    issue = eligible_closing_issue(repo.lower(), pr)
                    recipe = None
                    err_msg = None
                    if issue is not None or is_eligible_unlinked_pr(pr):
                        inspected += 1
                        try:
                            recipe = build_proposal(
                                profile, pr, issue, config=config, api_fn=api_fn
                            )
                        except Exception as exc:
                            err_msg = str(exc)
                    if err_msg is not None:
                        trace.append(
                            {
                                "repo": repo.lower(),
                                "number": pr_num,
                                "selected": False,
                                "error": err_msg,
                            }
                        )
                        continue
                    with db:
                        db.execute(
                            "INSERT OR REPLACE INTO live_screened VALUES(?, ?, ?, ?)",
                            (repo.lower(), pr_num, sel_key, json.dumps(recipe)),
                        )
                else:
                    recipe = json.loads(cached[0])
                trace.append(
                    {"repo": repo.lower(), "number": pr_num, "selected": bool(recipe)}
                )
                if recipe:
                    recipes.append(recipe)
                    selected_count += 1
    return recipes, trace
