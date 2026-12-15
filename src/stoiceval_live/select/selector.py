"""Multi-language PR nomination, task-mode classification, difficulty filtering, and screening cache."""

from __future__ import annotations

import base64
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any
from urllib.parse import quote

from stoiceval_live.config import EngineConfig, RepoProfile
from stoiceval_live.runtime.runners import (
    PytestRunner,
    added_patch_lines,
    get_runner,
)
from stoiceval_live.utils import file_lock
from stoiceval_live.watch.github import github_rest_get

TASK_MODES = ("feature_contract", "bugfix_symptom", "perf_or_refactor")

FIX_SIGNAL = re.compile(
    r"\b(bug|bugfix|fix(?:es|ed)?|regression|incorrect|crash(?:es)?|broken)\b", re.I
)
PERF_REFACTOR_SIGNAL = re.compile(
    r"\b(perf(?:ormance)?|optimi[sz](?:e|ation|ing)?|faster|speedup|latency|"
    r"memory|allocat\w*|refactor(?:ing)?|rewrite|consolidate|decouple)\b",
    re.I,
)
EXCLUDED_SECURITY = re.compile(
    r"\b(cve-\d+|cve\b|ghsa|exploit|malicious|ssrf|xss|rce|arbitrary code|"
    r"(?:sql|command|code|prompt|ldap|xpath|template)\s+injection|"
    r"vulnerability|denial.of.service|sandbox escape|auth(?:entication|orization)? bypass|"
    r"privilege escalation)\b",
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

__all__ = [
    "TASK_MODES",
    "added_patch_lines",
    "build_proposal",
    "eligible_closing_issue",
    "extract_problem_description",
    "extract_pytest_nodes",
    "infer_task_mode",
    "is_eligible_unlinked_pr",
    "is_non_code_pr",
    "nominate_from_queue",
    "selector_cache_key",
]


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
    return bool(
        FIX_SIGNAL.search(text)
        or STATE_TOPIC.search(text)
        or HARD_FEATURE.search(text)
        or PERF_REFACTOR_SIGNAL.search(text)
    )


def extract_pytest_nodes(path: str, source_text: str, patch: str) -> tuple[list[str], list[str]]:
    """Map added lines in a Python test diff to exact pytest node IDs (selected, control)."""
    return PytestRunner().extract_test_nodes(path, source_text, patch)


def infer_task_mode(
    *,
    title: str,
    labels: list[str] | set[str],
    body: str = "",
    added_modules: list[str] | None = None,
) -> str:
    """Classify a candidate PR into `bugfix_symptom`, `perf_or_refactor`, or `feature_contract`."""
    lower_labels = {str(lbl).strip().lower() for lbl in labels}
    header_text = f"{title} {' '.join(sorted(lower_labels))}"
    full_text = f"{header_text} {body[:1200]}"

    has_bug_label = bool(lower_labels & {"bug", "bugfix", "regression", "defect"})
    has_feature_label = bool(lower_labels & {"feature", "enhancement", "new feature"})
    has_perf_label = bool(lower_labels & {"performance", "perf", "refactor", "refactoring"})

    if added_modules and not has_bug_label and not FIX_SIGNAL.search(header_text):
        return "feature_contract"
    if has_bug_label or (
        FIX_SIGNAL.search(header_text) and not has_feature_label
    ):
        return "bugfix_symptom"
    if has_perf_label or (
        PERF_REFACTOR_SIGNAL.search(header_text) and not has_feature_label
    ):
        return "perf_or_refactor"
    if STATE_TOPIC.search(header_text) and FIX_SIGNAL.search(full_text):
        return "bugfix_symptom"
    return "feature_contract"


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


def _adaptive_timeout_sec(
    profile: RepoProfile, *, num_checks: int, code_changes: int
) -> int:
    repo = profile.repo.lower()
    if repo == "marimo-team/marimo":
        base = 360 if (num_checks >= 8 or code_changes >= 200) else 240
    elif repo == "sgl-project/sglang":
        if profile.hardware == "gpu-4090":
            base = 420 if (num_checks >= 8 or code_changes >= 200) else 360
        else:
            base = 300 if (num_checks >= 10 or code_changes >= 200) else 240
    elif repo == "tobymao/sqlglot":
        base = 240 if (num_checks >= 15 or code_changes >= 200) else 180
    else:
        base = 240 if num_checks >= 15 else (180 if code_changes >= 200 else 120)
    return max(profile.timeout_sec, base)


def _extract_required_exports(
    code_entries: list[dict[str, Any]],
    combined_test_patch: str,
    profile: RepoProfile,
) -> list[list[str]]:
    if not combined_test_patch or profile.runner != "pytest":
        return []
    exports: list[list[str]] = []
    seen: set[tuple[str, str]] = set()
    def_re = re.compile(r"^\+(?:async\s+)?(?:def|class)\s+([A-Za-z][A-Za-z0-9_]*)\b", re.MULTILINE)
    for f in code_entries:
        patch = str(f.get("patch") or "")
        if not patch:
            continue
        rel = str(f.get("filename") or "")
        for root in profile.python_roots:
            rp = root.rstrip("/") + "/"
            if rel.startswith(rp):
                rel = rel[len(rp):]
                break
        if rel.endswith("/__init__.py"):
            mod = rel[: -len("/__init__.py")].replace("/", ".")
        elif rel.endswith(".py"):
            mod = rel[:-3].replace("/", ".")
        else:
            continue
        if not mod:
            continue
        for sym in def_re.findall(patch):
            if sym.startswith("_"):
                continue
            if re.search(rf"\b{re.escape(sym)}\b", combined_test_patch):
                pair = (mod, sym)
                if pair not in seen:
                    seen.add(pair)
                    exports.append([mod, sym])
                    if len(exports) >= 10:
                        return exports
    return exports


def build_proposal(
    profile: RepoProfile,
    pr: dict[str, Any],
    issue: dict[str, Any] | None,
    *,
    config: EngineConfig,
    api_fn: Callable[[str], Any] = github_rest_get,
) -> dict[str, Any] | None:
    """Inspect a candidate PR via GitHub REST API and return a multi-language task recipe."""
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

    adapter = get_runner(profile.runner)
    files = _list_pr_files(root, number, meta.get("changed_files"), api_fn)

    # Multi-language source matching (respecting primary globs or alt_source_prefixes)
    candidate_globs = profile.effective_source_globs()
    source_prefix = profile.source_prefix
    code_entries = [
        f
        for f in files
        if profile.is_source_file(str(f["filename"]), allowed_globs=candidate_globs)
    ]
    if not code_entries and profile.alt_source_prefixes:
        for alt in profile.alt_source_prefixes:
            alt_globs = (alt.rstrip("/") + "/**",)
            alt_entries = [
                f
                for f in files
                if profile.is_source_file(str(f["filename"]), allowed_globs=alt_globs)
            ]
            if alt_entries:
                code_entries = alt_entries
                candidate_globs = alt_globs
                source_prefix = alt
                break

    # Reject PRs that mix unrelated non-test source files outside the selected globs
    unscoped_non_test = [
        f
        for f in files
        if not profile.matches_test_path(str(f["filename"]))
        and profile.is_source_file(str(f["filename"]), allowed_globs=("**",))
        and f not in code_entries
    ]
    if not code_entries or unscoped_non_test:
        return None
    code_paths = [str(f["filename"]) for f in code_entries]

    tests: list[str] = []
    f2p_checks: list[str] = []
    layer1_p2p: list[str] = []
    test_changes = 0
    for f in files:
        path = str(f["filename"])
        if not profile.matches_test_path(path):
            continue
        if f.get("status") == "removed" or "patch" not in f:
            continue
        raw = _fetch_test_content(root, path, meta, api_fn)
        if not raw.get("content"):
            continue
        decoded = base64.b64decode(raw["content"]).decode("utf-8", errors="replace")
        selected, controls = adapter.extract_test_nodes(path, decoded, str(f["patch"]))
        if selected:
            tests.append(path)
            f2p_checks.extend(selected)
            # Keep ALL non-skipped same-file control tests (Layer 1) instead of controls[:1]
            layer1_p2p.extend(controls)
            test_changes += int(f.get("changes") or 0)
    if not f2p_checks:
        return None

    code_changes = sum(int(f.get("changes") or 0) for f in code_entries)
    passes_code_floor = (
        len(code_paths) >= config.min_code_files and code_changes >= config.min_code_changes
    ) or (len(code_paths) == 1 and code_changes >= config.min_single_file_changes)
    passes_test_floor = len(f2p_checks) >= 2 or test_changes >= config.min_test_changes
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

    p2p_initial = (
        list(dict.fromkeys(layer1_p2p))[: config.max_p2p_checks]
        if config.enable_p2p_regression
        else []
    )
    added_mods = (
        _infer_added_modules(code_entries, (*profile.python_roots, "src", "python"))
        if profile.runner == "pytest"
        else []
    )
    labels = [
        str(lbl["name"])
        for item in (pr, issue or {})
        for lbl in (item.get("labels") or {}).get("nodes", [])
    ]
    task_mode = infer_task_mode(
        title=f"{ticket.get('title') or ''} {meta.get('title') or ''}",
        labels=labels,
        body=str(ticket.get("body") or meta.get("body") or ""),
        added_modules=added_mods,
    )

    recipe: dict[str, Any] = {
        "id": f"{repo.split('/')[1]}-{number}",
        "repo": repo,
        "number": number,
        "merge_commit": meta["merge_commit_sha"],
        "instruction": prompt,
        "runner": profile.runner,
        "task_mode": task_mode,
        "source_glob": source_prefix.rstrip("/") + "/**" if source_prefix not in ("", ".") else "**",
        "source_globs": list(candidate_globs),
        "excluded_source_globs": list(profile.excluded_source_globs),
        "build_cmd": list(profile.build_cmd),
        "test_prefix": profile.test_prefix,
        "skipped_test_prefixes": list(profile.skipped_test_prefixes),
        "test_paths": all_test_paths,
        "f2p_checks": list(dict.fromkeys(f2p_checks)),
        "p2p_checks": p2p_initial,
        "checks": list(dict.fromkeys([*f2p_checks, *p2p_initial])),
        "python_roots": list(profile.python_roots),
        "pytest_args": list(profile.pytest_args),
        "hardware": profile.hardware,
        "timeout_sec": _adaptive_timeout_sec(
            profile,
            num_checks=len(f2p_checks),
            code_changes=code_changes,
        ),
        "difficulty": {
            "changed_files": meta.get("changed_files") or len(files),
            "code_files": len(code_paths),
            "code_changes": code_changes,
            "test_changes": test_changes,
            "checks": len(f2p_checks),
            "p2p_layer1_checks": len(p2p_initial),
        },
    }
    if issue is not None:
        recipe["issue"] = int(issue["number"])
    if added_mods:
        recipe["required_modules"] = added_mods
    req_exports = _extract_required_exports(
        code_entries,
        "\n".join(str(f.get("patch") or "") for f in files if f.get("filename") in set(all_test_paths)),
        profile,
    )
    if req_exports:
        recipe["required_exports"] = req_exports
    return recipe


def selector_cache_key(profile: RepoProfile, config: EngineConfig) -> str:
    payload = {
        "profile": profile.to_dict(),
        "min_code_files": config.min_code_files,
        "min_code_changes": config.min_code_changes,
        "min_single_file_changes": config.min_single_file_changes,
        "min_test_changes": config.min_test_changes,
        "enable_p2p_regression": config.enable_p2p_regression,
        "max_p2p_checks": config.max_p2p_checks,
        "selector_schema_version": 2,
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
